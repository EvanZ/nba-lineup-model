import json
from datetime import UTC, date, datetime
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from gestalt_pipelines.definitions import defs
from gestalt_pipelines.resources import NBAScheduleResource
from gestalt_pipelines.scoreboard.assets import capture
from gestalt_pipelines.scoreboard.resources import NBAScoreboardArchive, archive

DAY = date(2026, 11, 10)
FETCHED_AT = datetime(2026, 11, 11, 1, 5, tzinfo=UTC)
GAME_ID = "0022600211"


@pytest.fixture
def scoreboard_job(monkeypatch):
    scheduled = [{"game_id": GAME_ID, "home_team_id": 1, "away_team_id": 2, "game_time_utc": datetime(2026, 11, 11, 3, tzinfo=UTC)}]
    game = {
        "gameId": GAME_ID, "gameStatus": 2, "period": 1, "gameClock": "PT05M20.00S",
        "homeTeam": {"teamId": 1, "score": 16}, "awayTeam": {"teamId": 2, "score": 12},
    }
    board = {"gameDate": DAY.isoformat(), "games": [game]}
    clock = SimpleNamespace(now=lambda _: FETCHED_AT)
    writes, objects = [], {}

    def put_object(**kwargs):
        key = kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and key in objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        objects[key] = kwargs["Body"]
        writes.append(kwargs)

    def get_object(**kwargs):
        key = kwargs["Key"]
        if key not in objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": BytesIO(objects[key])}

    def payload():
        return json.dumps({"scoreboard": board}).encode()

    def games_for_date(self, day, *, allow_empty):
        assert day == DAY and allow_empty
        return scheduled, {"uri": "s3://schedule/immutable.json", "sha256": "verified"}

    monkeypatch.setattr(capture, "datetime", clock)
    monkeypatch.setattr(NBAScheduleResource, "games_for_date", games_for_date)
    monkeypatch.setattr(NBAScoreboardArchive, "fetch", lambda _: payload())
    client = SimpleNamespace(put_object=put_object, get_object=get_object)
    monkeypatch.setattr(archive.boto3, "client", lambda _: client)
    return defs.resolve_job_def("capture_nba_scoreboard"), board, scheduled, payload, writes, objects, clock


def test_manual_job_publishes_original_official_bytes(scoreboard_job):
    job, _, _, payload, writes, _, _ = scoreboard_job
    expected = payload()
    result = job.execute_in_process(partition_key=str(DAY))
    assert result.success
    [saved] = writes
    assert saved["Bucket"] == "nba-gestalt-data"
    assert saved["Key"] == "lake/raw/cdn/scoreboard/season=2026-27/game_date_pacific=2026-11-10/latest.json"
    assert saved["Body"] == expected
    assert saved["Metadata"]["fetched-at"] == FETCHED_AT.isoformat()
    assert saved["Metadata"]["sha256"] == sha256(expected).hexdigest()
    event = result.get_asset_materialization_events()[0]
    assert event.event_specific_data.materialization.metadata["live_game_count"].value == 1


def test_mismatched_slate_keeps_the_raw_board_reports_once_and_recovers(scoreboard_job):
    job, board, scheduled, payload, writes, objects, clock = scoreboard_job
    new_game = {
        "gameId": "0022601227", "gameStatus": 2, "period": 1, "gameClock": "",
        "homeTeam": {"teamId": 1610612755, "teamTricode": "PHI", "score": 0},
        "awayTeam": {"teamId": 1610612765, "teamTricode": "DET", "score": 0},
    }
    board["games"].append(new_game)
    missing_id = "0022601228"
    scheduled.append({"game_id": missing_id, "home_team_id": 3, "away_team_id": 4, "game_time_utc": datetime(2026, 11, 11, 3, tzinfo=UTC)})
    result = job.execute_in_process(partition_key=str(DAY))
    body, alert = writes
    assert body["Body"] == payload()
    metadata = result.get_asset_materialization_events()[0].event_specific_data.materialization.metadata
    assert metadata["coverage"].value == {
        "missing_game_ids": [missing_id], "unexpected_game_ids": [new_game["gameId"]],
    }
    path = alert["Key"]
    assert path.startswith("lake/artifacts/errors/pipeline=scoreboard/season=2026-27/occurred_date_pacific=2026-11-10/")
    assert path.endswith(".failure.json")
    event = json.loads(objects[path])
    assert event["status"] == "failed" and event["details"] == metadata["coverage"].value

    clock.now = lambda _: datetime(2026, 11, 11, 8, 0, tzinfo=UTC)
    assert job.execute_in_process(partition_key=str(DAY)).success
    assert [write["Key"] for write in writes].count(path) == 1
    scheduled[1] = {"game_id": new_game["gameId"], "home_team_id": 1610612755, "away_team_id": 1610612765, "game_time_utc": datetime(2026, 11, 11, 3, tzinfo=UTC)}
    assert job.execute_in_process(partition_key=str(DAY)).success
    recovery = writes[-1]
    assert "occurred_date_pacific=2026-11-11/" in recovery["Key"]
    assert recovery["Key"].endswith(".recovery.json")
    assert json.loads(recovery["Body"])["original_failure"] == {
        "uri": "s3://nba-gestalt-data/" + path, "sha256": sha256(objects[path]).hexdigest(),
    }


@pytest.mark.parametrize("fault", ["duplicate", "team", "date", "status"])
def test_structurally_invalid_scoreboard_still_fails_before_publication(scoreboard_job, fault):
    job, board, _, _, writes, _, _ = scoreboard_job
    if fault == "duplicate":
        board["games"].append(board["games"][0])
    elif fault == "team":
        board["games"][0]["homeTeam"]["teamId"] = 3
    elif fault == "date":
        board["gameDate"] = "2026-11-11"
    else:
        board["games"][0]["gameStatus"] = "2"
    assert not job.execute_in_process(partition_key=str(DAY), raise_on_error=False).success
    assert not writes
