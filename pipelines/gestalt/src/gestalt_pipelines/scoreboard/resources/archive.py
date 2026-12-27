"""Fetch and publish the official NBA CDN scoreboard."""

import base64
import json
from contextlib import closing
from datetime import date, datetime
from hashlib import sha256

import boto3
import requests
from botocore.exceptions import ClientError
from dagster import ConfigurableResource

from ..utils import parse_scoreboard

from ...utils import DATA_BUCKET, ERRORS_PREFIX, PACIFIC

SCOREBOARD_URL = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"


class NBAScoreboardArchive(ConfigurableResource):
    bucket: str = DATA_BUCKET

    def fetch(self) -> bytes:
        with requests.get(
            SCOREBOARD_URL,
            headers={"User-Agent": "nba-gestalt/1.0", "Referer": "https://www.nba.com/"},
            timeout=30, allow_redirects=False,
        ) as response:
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError(f"Unexpected NBA CDN scoreboard status {response.status_code}.")
            return response.content

    def publish(self, season: str, game_date: date, payload: bytes, fetched_at: datetime) -> dict[str, str]:
        key = f"lake/raw/cdn/scoreboard/season={season}/game_date_pacific={game_date}/latest.json"
        checksum = sha256(payload)
        boto3.client("s3").put_object(
            Bucket=self.bucket, Key=key, Body=payload, ContentType="application/json",
            ChecksumAlgorithm="SHA256",
            ChecksumSHA256=base64.b64encode(checksum.digest()).decode("ascii"),
            Metadata={"source-url": SCOREBOARD_URL, "fetched-at": fetched_at.isoformat(), "sha256": checksum.hexdigest()},
        )
        return {"uri": f"s3://{self.bucket}/{key}", "sha256": checksum.hexdigest()}

    def report_coverage(
        self, *, season: str, day: date, captured_at: datetime, run_id: str,
        schedule: dict, scoreboard: dict, membership: dict[str, list[str]],
    ) -> dict | None:
        """Record the first discrepancy for a slate and link its first verified recovery."""
        client = boto3.client("s3")
        occurred = captured_at.astimezone(PACIFIC).date()
        root = f"{ERRORS_PREFIX}/pipeline=scoreboard/season={season}/"
        failure_id = sha256(f"{season}:{day}:nba_scoreboard:coverage".encode()).hexdigest()

        def key(when, event_id, kind):
            return f"{root}occurred_date_pacific={when}/{event_id}.{kind}.json"

        def read(path):
            try:
                response = client.get_object(Bucket=self.bucket, Key=path)
            except ClientError as error:
                if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
                    return None
                raise
            with closing(response["Body"]) as body:
                event = body.read()
            return {"uri": f"s3://{self.bucket}/{path}", "sha256": sha256(event).hexdigest()}

        dates = sorted({day, occurred})
        original = next((ref for when in dates if (ref := read(key(when, failure_id, "failure")))), None)
        if any(membership.values()):
            if original:
                return original
            event_id, kind, status = failure_id, "failure", "failed"
            message = (
                f"NBA scoreboard and saved schedule disagree for {day}. "
                f"Missing games {membership['missing_game_ids']}. "
                f"Unexpected games {membership['unexpected_game_ids']}. "
                "The verified NBA scoreboard was saved."
            )
        elif original:
            event_id = sha256(f"{failure_id}:recovery".encode()).hexdigest()
            kind, status = "recovery", "recovered"
            prior = next((ref for when in dates if (ref := read(key(when, event_id, kind)))), None)
            if prior:
                return prior
            message = f"The published NBA scoreboard now matches the saved schedule for {day}."
        else:
            return None

        record = {
            "schema_version": 1, "pipeline": "scoreboard", "stage": "nba_scoreboard",
            "season": season, "game_date_pacific": str(day), "status": status,
            "timestamp": captured_at.isoformat(), "event_id": event_id, "dagster_run_id": run_id,
            "message": message, "details": membership,
            "input": {"schedule": schedule, "scoreboard": scoreboard},
        }
        if kind == "recovery":
            record["original_failure"] = original
        path = key(occurred, event_id, kind)
        payload = json.dumps(record, sort_keys=True).encode()
        checksum = sha256(payload)
        try:
            client.put_object(
                Bucket=self.bucket, Key=path, Body=payload, ContentType="application/json",
                IfNoneMatch="*", ChecksumAlgorithm="SHA256",
                ChecksumSHA256=base64.b64encode(checksum.digest()).decode("ascii"),
            )
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"412", "PreconditionFailed"}:
                raise
            # Another poll may already have recorded this slate's first incident.
            reference = read(path)
            if reference is None:
                raise
            return reference
        reference = read(path)
        if reference is None or reference["sha256"] != checksum.hexdigest():
            raise ValueError("Scoreboard coverage event failed read-back verification.")
        return reference

    def load(self, season: str, game_date: date) -> tuple[dict, dict] | None:
        key = f"lake/raw/cdn/scoreboard/season={season}/game_date_pacific={game_date}/latest.json"
        try:
            response = boto3.client("s3").get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey"}:
                return None
            raise
        with closing(response["Body"]) as stream:
            payload = stream.read()
        if sha256(payload).hexdigest() != response.get("Metadata", {}).get("sha256"):
            raise ValueError(f"Scoreboard checksum failed at s3://{self.bucket}/{key}.")
        board = parse_scoreboard(payload)
        if board["gameDate"] != game_date.isoformat():
            raise ValueError("Stored scoreboard belongs to a different date.")
        return board, {
            "uri": f"s3://{self.bucket}/{key}", "sha256": sha256(payload).hexdigest(),
            "fetched_at": response.get("Metadata", {}).get("fetched-at"),
        }

    def read_latest(self, season: str, game_date: date) -> dict | None:
        saved = self.load(season, game_date)
        return saved[0] if saved else None
