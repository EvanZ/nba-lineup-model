"""S3 inputs, immutable initialization JSON, and ratings failure/recovery records."""

import json
import re
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256

import boto3
from botocore.exceptions import ClientError
from dagster import AssetKey, ConfigurableResource, DagsterEventType
from pydantic import PrivateAttr

from ...utils import DATA_BUCKET, ERRORS_PREFIX, PACIFIC, load_prior_repairs
from ..utils import MODEL_VERSION, json_bytes, source_references, validate_initialization


class RatingsArchive(ConfigurableResource):
    season: str
    model_version: str = MODEL_VERSION
    bucket: str = DATA_BUCKET
    _client: object = PrivateAttr(default=None)

    def setup_for_execution(self, context) -> None:
        self._client = boto3.client("s3")

    def _s3(self):
        return self._client if self._client is not None else boto3.client("s3")

    @property
    def prefix(self) -> str:
        source_references(self.season, self.model_version)
        return f"lake/artifacts/player_ratings/season={self.season}/model_version={self.model_version}/priors/"

    def _read(self, key: str) -> tuple[bytes, str]:
        response = self._s3().get_object(Bucket=self.bucket, Key=key)
        with closing(response["Body"]) as stream:
            return stream.read(), response["ETag"]

    def read_sources(self) -> dict[str, bytes]:
        blobs = {}
        client = self._s3()
        for name, reference in source_references(self.season, self.model_version).items():
            bucket, key = reference["uri"].removeprefix("s3://").split("/", 1)
            with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as stream:
                raw = stream.read()
            if sha256(raw).hexdigest() != reference["sha256"]:
                raise ValueError(f"The {name} checksum differs from the approved input.")
            blobs[name] = raw
        return blobs

    def selection(self) -> tuple[dict | None, str | None]:
        try:
            raw, etag = self._read(self.prefix+"latest.json")
        except ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
                return None, None
            raise
        pointer = json.loads(raw)
        digest = pointer["sha256"]
        if (pointer.get("schema_version") != 1 or pointer.get("season") != self.season
                or pointer.get("model_version") != self.model_version
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or pointer["uri"] != f"s3://{self.bucket}/{self.prefix}{digest}.json"):
            raise ValueError("Invalid accepted ratings initialization selection.")
        return {"uri": pointer["uri"], "sha256": digest}, etag

    def _immutable(self, key: str, raw: bytes) -> None:
        try:
            self._s3().put_object(
                Bucket=self.bucket, Key=key, Body=raw, ContentType="application/json", IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"412", "PreconditionFailed"}:
                raise
        saved, _ = self._read(key)
        if saved != raw:
            raise ValueError("S3 read-back differs from the immutable ratings artifact.")

    def save_priors(self, record: dict, *, prior: dict | None, expected_etag: str | None) -> dict:
        validate_initialization(record, self.season, self.model_version)
        raw = json_bytes(record)
        digest = sha256(raw).hexdigest()
        reference = {"uri": f"s3://{self.bucket}/{self.prefix}{digest}.json", "sha256": digest}
        if prior is not None and prior != reference:
            raise ValueError(
                "Different ratings initialization is already selected. "
                "Replacing it requires an approved model-version/replay decision."
            )
        self._immutable(self.prefix+digest+".json", raw)
        if prior == reference:
            current, etag = self.selection()
            if current != prior or etag != expected_etag:
                raise ValueError("The initialization selection changed during this run.")
            return {**reference, "reused": True}
        if prior is not None or expected_etag is not None:
            raise ValueError("Invalid initialization publication state.")
        pointer = {"schema_version": 1, "season": self.season, "model_version": self.model_version, **reference}
        try:
            self._s3().put_object(
                Bucket=self.bucket, Key=self.prefix+"latest.json", Body=json_bytes(pointer),
                ContentType="application/json", IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response["Error"]["Code"] in {"412", "PreconditionFailed"}:
                raise ValueError("Another run selected initialization during this run; reload and retry.") from error
            raise
        selected, _ = self.selection()
        if selected != reference:
            raise ValueError("Ratings initialization selection failed read-back verification.")
        return {**reference, "reused": False}

    def save_event(self, *, run_id: str, message: str, inputs: dict, original: dict | None = None,
                   stage: str = "player_rating_priors", day: str | None = None) -> dict:
        if stage not in {"player_rating_priors", "player_ratings", "player_game_history"}:
            raise ValueError("Unknown ratings stage.")
        now = datetime.now(UTC)
        status = "recovered" if original else "failed"
        event_id = sha256(json_bytes([run_id, stage, status, original])).hexdigest()
        event = {
            "schema_version": 1, "event_id": event_id, "pipeline": "ratings",
            "stage": stage, "season": self.season, "model_version": self.model_version,
            "status": status, "timestamp": now.isoformat(), "dagster_run_id": run_id,
            "message": message, "input": inputs,
        }
        if day is not None:
            event["game_date_pacific"] = day
            if stage == "player_ratings":
                event["observed_through_game_date_pacific"] = str(date.fromisoformat(day)-timedelta(days=1))
        if original:
            event["original_failure"] = original
        suffix = "recovery" if original else "failure"
        key = (f"{ERRORS_PREFIX}/pipeline=ratings/season={self.season}/"
               f"occurred_date_pacific={now.astimezone(PACIFIC).date()}/{event_id}.{suffix}.json")
        raw = json_bytes(event)
        self._immutable(key, raw)
        return {"uri": f"s3://{self.bucket}/{key}", "sha256": sha256(raw).hexdigest()}

    def parent_failure(self, context, *, stage: str = "player_rating_priors", day: str | None = None) -> dict | None:
        parent_id = context.run.parent_run_id
        if not parent_id:
            return None
        job = {"player_rating_priors": "initialize_player_ratings", "player_ratings": "update_player_ratings",
               "player_game_history": "publish_player_game_history"}[stage]
        parent = context.instance.get_run_by_id(parent_id)
        if (parent is None or (parent.job_name != job and AssetKey(stage) not in (parent.asset_selection or set()))
                or parent.status.value != "FAILURE"):
            return None
        records = context.instance.get_records_for_run(
            parent_id, of_type=DagsterEventType.STEP_FAILURE,
        ).records
        for record in reversed(records):
            event = record.event_log_entry.dagster_event
            if event.step_key != stage:
                continue
            failure = event.event_specific_data.user_failure_data
            if not failure or "ratings_failure" not in failure.metadata:
                continue
            reference = failure.metadata["ratings_failure"].value
            prefix = f"s3://{self.bucket}/{ERRORS_PREFIX}/pipeline=ratings/season={self.season}/"
            if not reference["uri"].startswith(prefix) or not reference["uri"].endswith(".failure.json"):
                raise ValueError("Failure reference is outside this ratings pipeline/season.")
            raw, _ = self._read(reference["uri"].removeprefix(f"s3://{self.bucket}/"))
            source = json.loads(raw)
            if (sha256(raw).hexdigest() != reference["sha256"] or source.get("status") != "failed"
                    or source.get("dagster_run_id") != parent_id or source.get("pipeline") != "ratings"
                    or source.get("stage") != stage or source.get("season") != self.season
                    or source.get("game_date_pacific") != day
                    or source.get("model_version") != self.model_version):
                raise ValueError("Failure record does not match this failed parent run.")
            return reference
        return None

    @property
    def state_prefix(self) -> str:
        return self.prefix.removesuffix("priors/")

    def _reference_json(self, reference: dict, prefix: str) -> dict:
        digest = reference["sha256"]
        expected = f"s3://{self.bucket}/{prefix}{digest}.json"
        if (reference["uri"] != expected or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid canonical ratings input reference.")
        raw, _ = self._read(prefix+digest+".json")
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Saved ratings input differs from its recorded checksum.")
        return json.loads(raw)

    def load_priors(self) -> tuple[dict, dict]:
        reference, _ = self.selection()
        if reference is None:
            raise FileNotFoundError("Run initialize_player_ratings before the daily update.")
        record = self._reference_json(reference, self.prefix)
        validate_initialization(record, self.season, self.model_version)
        return record, reference

    def _date_selection(self, prefix: str, day: str, *, optional: bool = False) -> tuple[dict | None, str | None]:
        from datetime import date
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("Invalid ratings partition date.")
        try:
            raw, etag = self._read(prefix+"latest.json")
        except ClientError as error:
            if optional and error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
                return None, None
            raise
        pointer = json.loads(raw)
        if pointer.get("season") != self.season or pointer.get("game_date_pacific") != day:
            raise ValueError("Selected ratings input has a different season/date.")
        return {"uri": pointer["uri"], "sha256": pointer["sha256"]}, etag

    def state_selection(self, day: str) -> tuple[dict | None, str | None]:
        return self._date_selection(self.state_prefix+f"game_date_pacific={day}/", day, optional=True)

    def state(self, day: str) -> tuple[dict | None, dict | None, str | None]:
        from ..utils import validate_state
        reference, etag = self.state_selection(day)
        if reference is None:
            return None, None, None
        record = self._reference_json(reference, self.state_prefix+f"game_date_pacific={day}/")
        # Old effective-date pointers remain archived, but are not completed states.
        from datetime import date, timedelta
        if (record.get("date_contract") is None
                and record.get("game_date_pacific") == day
                and record.get("observed_through_game_date_pacific") == str(date.fromisoformat(day)-timedelta(days=1))):
            return None, None, None
        validate_state(record, self.season)
        if record["game_date_pacific"] != day:
            raise ValueError("Selected ratings state belongs to a different partition.")
        return record, reference, etag

    def read_state(self, reference: dict, *, effective_date: str, observed_through: str) -> dict:
        """Read a forecast's immutable source, preserving its recorded old or new date meaning."""
        from datetime import date, timedelta
        from ..utils import validate_state
        match = re.fullmatch(re.escape(f"s3://{self.bucket}/{self.state_prefix}")+
                             r"game_date_pacific=(\d{4}-\d{2}-\d{2})/[a-f0-9]{64}\.json", reference["uri"])
        if match is None:
            raise ValueError("Invalid pinned ratings path.")
        day = match.group(1)
        record = self._reference_json(reference, self.state_prefix+f"game_date_pacific={day}/")
        validate_state(record, self.season, allow_legacy_effective_date=True)
        if (record["game_date_pacific"] != day
                or record["observed_through_game_date_pacific"] != observed_through
                or str(date.fromisoformat(observed_through)+timedelta(days=1)) != effective_date):
            raise ValueError("Pinned ratings dates differ from the saved forecast.")
        return record

    def read_priors(self, reference: dict) -> dict:
        """Read the exact initialization already recorded by a saved rating state."""
        record = self._reference_json(reference, self.prefix)
        validate_initialization(record, self.season, self.model_version)
        return record

    def load_repairs(self, day: str) -> tuple[dict, dict | None]:
        return load_prior_repairs(self._s3(), bucket=self.bucket, key=self.prefix+"repairs.json",
                                  season=self.season, model_version=self.model_version, day=day,
                                  value_field="starting_nail")

    def day_inputs(self, day: str) -> tuple[dict, dict]:
        records, references = {}, {}
        for name, root in (("stints", "stints"), ("rosters", "rosters")):
            prefix = f"lake/artifacts/{root}/season={self.season}/game_date_pacific={day}/"
            reference, _ = self._date_selection(prefix, day)
            record = self._reference_json(reference, prefix)
            if record.get("season") != self.season or record.get("game_date_pacific") != day:
                raise ValueError(f"The accepted {name} artifact has the wrong season/date.")
            records[name], references[name] = record, reference
        return records, references

    def verify_selections(self, day: str, inputs: dict) -> None:
        from datetime import date, timedelta
        _, reference = self.load_priors()
        if reference != inputs["priors"]:
            raise ValueError("Ratings initialization changed during this run.")
        if self.load_repairs(day)[1] != inputs.get("prior_repairs"):
            raise ValueError("Starting-rating repairs changed during this run.")
        observed_day = day
        for name in ("stints", "rosters"):
            if inputs[name] is None:
                continue
            prefix = f"lake/artifacts/{name}/season={self.season}/game_date_pacific={observed_day}/"
            reference, _ = self._date_selection(prefix, observed_day)
            if reference != inputs[name]:
                raise ValueError(f"Accepted {name} changed during this run; rerun the date.")
        if inputs["parent"] is not None:
            reference, _ = self.state_selection(str(date.fromisoformat(day)-timedelta(days=1)))
            if reference != inputs["parent"]:
                raise ValueError("The accepted ratings predecessor changed during this run.")

    def save_state(self, record: dict, *, prior: dict | None, expected_etag: str | None) -> dict:
        from ..utils import validate_state
        validate_state(record, self.season)
        prefix = self.state_prefix+f"game_date_pacific={record['game_date_pacific']}/"
        raw = json_bytes(record); digest = sha256(raw).hexdigest()
        reference = {"uri": f"s3://{self.bucket}/{prefix}{digest}.json", "sha256": digest}
        self._immutable(prefix+digest+".json", raw)
        current, etag = self.state_selection(record["game_date_pacific"])
        if current != prior or etag != expected_etag:
            raise ValueError("The accepted ratings date changed during this run.")
        if reference == prior:
            return {**reference, "reused": True}
        pointer = {"schema_version": 1, "season": self.season, "model_version": self.model_version,
                   "game_date_pacific": record["game_date_pacific"], **reference}
        condition = {"IfMatch": expected_etag} if expected_etag else {"IfNoneMatch": "*"}
        try:
            self._s3().put_object(Bucket=self.bucket, Key=prefix+"latest.json",
                                         Body=json_bytes(pointer), ContentType="application/json", **condition)
        except ClientError as error:
            if error.response["Error"]["Code"] in {"412", "PreconditionFailed"}:
                raise ValueError("A competing ratings run advanced this date; reload and retry.") from error
            raise
        selected, _ = self.state_selection(record["game_date_pacific"])
        if selected != reference:
            raise ValueError("Ratings date selection failed read-back verification.")
        return {**reference, "reused": False}

    def recover_replayed_stints(self, *, day, prior, record, run_id):
        """Close a partial-slate alert only after both accepted model chains include its games."""
        from ...minutes.resources import MinutesArchive
        from ...play_by_play.resources import NBAPlayByPlayArchive

        previous = self.read_state(prior, effective_date=str(day+timedelta(days=1)), observed_through=str(day))
        failures = previous["validation"].get("stint_failures", {})
        if not failures:
            return []
        minutes, minutes_ref, _ = MinutesArchive(season=self.season, bucket=self.bucket).state(str(day))
        if minutes is None:
            return []
        verified = set(record["included_game_ids"]) & set(minutes["included_game_ids"])
        archive = NBAPlayByPlayArchive(bucket=self.bucket)
        recovered = []
        for affected_day, failure in failures.items():
            original = archive.read_failure(failure, season=self.season, day=affected_day, stage="nba_stints")
            event = json.loads(self._read(failure["uri"].removeprefix(f"s3://{self.bucket}/"))[0])
            if not set(event["failed_games"]) <= verified:
                continue
            recovered.append(archive.save_error_event(
                season=self.season, day=affected_day, stage="nba_stints", run_id=run_id,
                message=f"Repaired stints and replayed minutes and ratings through {day}.",
                schedule=None, failed_games={}, original_failure=original,
                inputs={"player_ratings": self.state_selection(str(day))[0], "player_minutes": minutes_ref},
            ))
        return recovered

    def save_replacement_warning(self, *, day: str, run_id: str, player: dict, inputs: dict) -> dict:
        now = datetime.now(UTC)
        event_id = sha256(json_bytes([run_id, "player_ratings", "replacement_initialization", player["player_id"]])).hexdigest()
        label = player.get("player_name") or f"NBA player {player['player_id']}"
        message = (f"{label} (NBA ID {player['player_id']}) initialized for ratings effective {day}; "
                   f"assigned replacement starting NAIL {player['starting_nail']}. Review this player.")
        event = {
            "schema_version": 1, "event_id": event_id, "pipeline": "ratings", "stage": "player_ratings",
            "season": self.season, "model_version": self.model_version, "status": "warning",
            "warning_type": "replacement_initialization", "timestamp": now.isoformat(),
            "dagster_run_id": run_id, "game_date_pacific": day,
            "observed_through_game_date_pacific": str(date.fromisoformat(day)-timedelta(days=1)),
            "player_id": player["player_id"], "player_name": player.get("player_name"),
            "starting_nail": player["starting_nail"], "forecast_source": player["forecast_source"],
            "initialization": player["initialization"],
            "message": message, "input": inputs,
        }
        key = (f"{ERRORS_PREFIX}/pipeline=ratings/season={self.season}/"
               f"occurred_date_pacific={now.astimezone(PACIFIC).date()}/{event_id}.warning.json")
        raw = json_bytes(event); self._immutable(key, raw)
        return {"uri": f"s3://{self.bucket}/{key}", "sha256": sha256(raw).hexdigest()}

    @property
    def history_root(self) -> str:
        return f"lake/artifacts/player_game_history/season={self.season}/model_version={self.model_version}/"

    def history_prefix(self, player_id: int) -> str:
        if isinstance(player_id, bool) or not isinstance(player_id, int) or player_id <= 0:
            raise ValueError("Invalid history NBA player ID.")
        return self.history_root+f"player_id={player_id}/"

    def history_games(self, state, games, predictions, nba_schedule):
        """Read final game observations and attach available accepted forecast evidence."""
        from ...predictions.utils import postgame_prediction_unavailable_reason
        from ..utils import game_history_details
        day = state["game_date_pacific"]
        if {g["game_id"] for g in games} != set(state["validation"]["expected_game_ids"]):
            raise ValueError("Official game coverage differs from the saved ratings slate.")
        stints = self._reference_json(state["inputs"]["stints"], f"lake/artifacts/stints/season={self.season}/game_date_pacific={day}/")
        if stints.get("season") != self.season or stints.get("game_date_pacific") != day:
            raise ValueError("Pinned stints have a different season/date.")
        from math import isfinite
        missing = set(state["validation"].get("missing_game_ids", []))
        if missing != set(stints.get("validation", {}).get("missing_game_ids", [])):
            raise ValueError("Pinned stints and ratings disagree on excluded games.")
        games = [g for g in games if g["game_id"] not in missing]
        scheduled = {g["game_id"]: g for g in games}
        exposure = {gid: {} for gid in scheduled}
        observed = set()
        for row in stints["rows"]:
            gid = row["game_id"]
            if gid not in scheduled:
                raise ValueError("Pinned stints include a game outside the official slate.")
            observed.add(gid)
            weight = row["possessions"]
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight) or weight < 0:
                raise ValueError("Invalid pinned stint possession exposure.")
            ids = row["home_player_ids"]+row["away_player_ids"]
            if len(ids) != 10 or len(set(ids)) != 10:
                raise ValueError("Invalid pinned five-player stint lineups.")
            for side in ("home", "away"):
                if row[side+"_team_id"] != scheduled[gid][side+"_team_id"]:
                    raise ValueError("Pinned stint team differs from the official schedule.")
                for pid in row[side+"_player_ids"]:
                    exposure[gid][pid] = exposure[gid].get(pid, 0)+weight
        if observed != set(scheduled):
            raise ValueError("Pinned stints do not cover the complete ratings slate.")
        details, selections = {}, {}
        for game in games:
            gid = game["game_id"]
            pointer, _ = predictions.selection(day, gid, actual_minutes=True)
            actual_ref = {k: pointer[k] for k in ("uri", "sha256")} if pointer else None
            sources = {"actual_minutes": actual_ref}
            if pointer is not None:
                actual = predictions.load(pointer, actual_minutes=True)
                prediction_ref = actual["inputs"]["prediction"]
                prediction = predictions.load(prediction_ref)
                box_ref = actual["inputs"]["box_score"]
            else:
                actual = None
                selected, _ = predictions.selection(day, gid)
                prediction_ref = {k: selected[k] for k in ("uri", "sha256")} if selected else None
                sources["prediction"] = prediction_ref
                prediction = predictions.load(prediction_ref) if prediction_ref else None
                if postgame_prediction_unavailable_reason(prediction, game, nba_schedule) is not None:
                    prediction_ref, prediction = None, None
                box_ref = stints["inputs"]["games"][gid]["box_score"]
            prefix = f"lake/raw/cdn/boxscore/season={self.season}/game_id={gid}/"
            box = self._reference_json(box_ref, prefix)["game"]
            if box_ref["metadata_uri"] != f"s3://{self.bucket}/{prefix}{box_ref['sha256']}.meta.json":
                raise ValueError("Pinned box sidecar escapes its canonical game path.")
            raw, _ = self._read(box_ref["metadata_uri"].removeprefix(f"s3://{self.bucket}/"))
            if sha256(raw).hexdigest() != box_ref["metadata_sha256"]:
                raise ValueError("Pinned box sidecar failed checksum verification.")
            selections[(day, gid)] = sources
            inputs = {"actual_minutes": actual_ref, "prediction": prediction_ref, "box_score": box_ref}
            for pid, value in game_history_details(game, actual, prediction, box, exposure[gid], inputs).items():
                details.setdefault(pid, []).append(value)
        return details, selections

    def assert_history_games_current(self, references, predictions):
        for (day, gid), sources in references.items():
            for name, reference in sources.items():
                selected, _ = predictions.selection(day, gid, actual_minutes=name == "actual_minutes")
                current = {k: selected[k] for k in ("uri", "sha256")} if selected else None
                if current != reference:
                    raise ValueError("Accepted game selection changed during history publication; rerun the latest history head.")

    def history_chain(self, day: str, *, first_date: str) -> list[tuple[dict, dict]]:
        """Load only the head's exact parent chain; no rating calculations."""
        from ..utils import validate_state
        current, reference, _ = self.state(day)
        if current is None:
            raise FileNotFoundError(f"No accepted completed-date player_ratings for {day}.")
        priors_ref = current["inputs"]["priors"]
        if self.selection()[0] != priors_ref:
            raise ValueError("Ratings head does not use the accepted initialization.")
        priors = self._reference_json(priors_ref, self.prefix)
        validate_initialization(priors, self.season, self.model_version)
        first, expected = date.fromisoformat(first_date), date.fromisoformat(day)
        chain = []
        while expected >= first:
            validate_state(current, self.season)
            if (current["game_date_pacific"] != str(expected)
                    or current["model_version"] != self.model_version
                    or current["inputs"]["priors"] != priors_ref
                    or current["settings"] != priors["settings"]
                    or any(current[k] != priors[k] for k in ("model_id", "model_run_id"))):
                raise ValueError("Ratings lineage has incompatible dates, model or initialization.")
            if self.state_selection(str(expected))[0] != reference:
                raise ValueError(f"The {expected} parent differs from its accepted selection; finish the ratings correction first.")
            # Discard regression matrices after validation; the history contains
            # copied player scalars and provenance, not another model state.
            compact = {k: current[k] for k in (
                "season", "model_version", "model_id", "model_run_id", "game_date_pacific",
                "observed_through_game_date_pacific", "effective_from_game_date_pacific",
                "date_contract", "calculation_contract", "players", "inputs",
            )}
            compact["validation"] = {key: current["validation"][key] for key in
                ("expected_game_ids", "missing_game_ids", "unresolved_game_ids") if key in current["validation"]}
            chain.append((compact, reference))
            parent = current["inputs"]["parent"]
            if expected == first:
                if parent is not None:
                    raise ValueError("The opening ratings state has an unexpected predecessor.")
                chain.reverse()
                return chain
            if parent is None:
                raise ValueError("Ratings lineage is missing a predecessor before season start.")
            expected -= timedelta(days=1)
            reference = parent
            current = self._reference_json(parent, self.state_prefix+f"game_date_pacific={expected}/")
        raise ValueError("History date is before the configured season start.")

    def assert_history_sources_current(self, chain: list[tuple[dict, dict]]) -> None:
        if self.selection()[0] != chain[0][0]["inputs"]["priors"]:
            raise ValueError("Ratings initialization changed during history publication.")
        for record, reference in chain:
            if self.state_selection(record["game_date_pacific"])[0] != reference:
                raise ValueError("Ratings selection changed during history publication; rerun this date.")

    def history_selection(self, player_id: int) -> tuple[dict | None, str | None]:
        prefix = self.history_prefix(player_id)
        try:
            raw, etag = self._read(prefix+"latest.json")
        except ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
                return None, None
            raise
        index = json.loads(raw)
        if (index.get("schema_version") != 1 or index.get("artifact_kind") != "player_game_history_index"
                or index.get("season") != self.season or index.get("model_version") != self.model_version
                or index.get("player_id") != player_id):
            raise ValueError("Invalid accepted player-history index identity.")
        points = index["points"]
        days = [point["game_date_pacific"] for point in points]
        if days != sorted(set(days)) or any(day > index["through_game_date_pacific"] for day in days):
            raise ValueError("Invalid accepted game-history chronology.")
        if index["last_game"] != (points[-1] if points else None):
            raise ValueError("Invalid accepted last-game reference.")
        for point in points:
            day, digest = point["game_date_pacific"], point["sha256"]
            if (date.fromisoformat(day).isoformat() != day or not re.fullmatch("[a-f0-9]{64}", digest)
                    or point["uri"] != f"s3://{self.bucket}/{prefix}game_date_pacific={day}/{digest}.json"):
                raise ValueError("Accepted game point is outside its canonical player/date path.")
            source = point["source_ratings"]
            if (not re.fullmatch("[a-f0-9]{64}", source["sha256"])
                    or source["uri"] != f"s3://{self.bucket}/{self.state_prefix}game_date_pacific={day}/{source['sha256']}.json"):
                raise ValueError("Accepted game point has an invalid ratings source.")
        starting, current = index["starting_point"], index["current"]
        if (starting["kind"] not in {"opening_prior", "introduced_prior"}
                or starting["initialization"]["input"] != index["initialization_input"]
                or starting["first_state_date"] > index["through_game_date_pacific"]
                or any(day < starting["first_state_date"] for day in days)):
            raise ValueError("Invalid accepted game-history initialization.")
        if (current["source_ratings"] != index["source_ratings"]
                or current["game_date_pacific"] != index["through_game_date_pacific"]):
            raise ValueError("Current game-history scalar differs from its exact ratings head.")
        return index, etag

    def history_inventory(self) -> set[str]:
        keys = set()
        for page in self._s3().get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.history_root):
            keys.update(row["Key"] for row in page.get("Contents", []) if row["Key"].endswith(".json"))
        return keys

    def history_record_reference(self, record: dict) -> dict:
        digest = sha256(json_bytes(record)).hexdigest()
        key = self.history_prefix(record["player_id"])+f"game_date_pacific={record['game_date_pacific']}/{digest}.json"
        return {"uri": f"s3://{self.bucket}/{key}", "sha256": digest}

    def save_history_record(self, record: dict, *, accepted: dict | None = None, known_keys: set[str] | None = None) -> tuple[dict, bool]:
        reference = self.history_record_reference(record)
        key = reference["uri"].removeprefix(f"s3://{self.bucket}/")
        if (accepted is not None and known_keys is not None and key in known_keys
                and {k: accepted[k] for k in ("uri", "sha256")} == reference):
            # A verified accepted index already seals this immutable record. Reuse
            # its exact reference rather than rewriting/rereading the whole season.
            return reference, True
        self._immutable(key, json_bytes(record))
        return reference, False

    def save_history_index(self, index: dict, *, prior: dict | None, expected_etag: str | None) -> dict:
        key = self.history_prefix(index["player_id"])+"latest.json"
        if prior is not None and prior["through_game_date_pacific"] > index["through_game_date_pacific"]:
            raw = json_bytes(prior)
            return {"uri": f"s3://{self.bucket}/{key}", "sha256": sha256(raw).hexdigest(), "status": "preserved_newer"}
        raw = json_bytes(index)
        if prior == index:
            return {"uri": f"s3://{self.bucket}/{key}", "sha256": sha256(raw).hexdigest(), "status": "reused"}
        condition = {"IfMatch": expected_etag} if expected_etag is not None else {"IfNoneMatch": "*"}
        self._s3().put_object(Bucket=self.bucket, Key=key, Body=raw, ContentType="application/json", **condition)
        actual, _ = self._read(key)
        if actual != raw:
            raise ValueError("Player history index failed read-back verification.")
        return {"uri": f"s3://{self.bucket}/{key}", "sha256": sha256(raw).hexdigest(), "status": "published"}
