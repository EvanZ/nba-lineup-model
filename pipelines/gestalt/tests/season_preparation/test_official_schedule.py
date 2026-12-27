import json
from hashlib import sha256

import pytest

from gestalt_pipelines.definitions import defs
from gestalt_pipelines.season_preparation.assets import official_schedule


@pytest.mark.parametrize("season, succeeds", [("2026-27", True), ("2025-26", False)])
@pytest.mark.parametrize("staged", [False, True])
def test_schedule_job_publishes_only_validated_original_bytes(monkeypatch, tmp_path, season, succeeds, staged):
    payload = json.dumps({"leagueSchedule": {
        "seasonYear": season, "leagueId": "00",
        "gameDates": [{"gameDate": "11/08/2026", "games": [{
            "gameId": "0022600200", "gameStatus": 1,
            "gameDateTimeUTC": "2026-11-09T01:00:00Z",
            "homeTeam": {"teamId": 1, "teamTricode": "BOS"},
            "awayTeam": {"teamId": 2, "teamTricode": "NYK"},
            "broadcasters": {"nationalBroadcasters": [{"broadcasterDisplay": "ESPN"}]},
        }, {
            "gameId": "0022601201", "gameStatus": 1,
            "homeTeam": {"teamId": 0}, "awayTeam": {"teamId": 0},
        }]}],
    }}).encode()
    published = []

    def publish(resource, raw, *, fetched_at):
        assert resource.season == "2026-27"
        assert fetched_at.utcoffset().total_seconds() == 0
        published.append(raw)
        return {"uri": "s3://fixture/schedule.json", "sha256": "fixture"}

    run_config = {}
    if staged:
        candidate = tmp_path / "candidate.json"
        candidate.write_bytes(payload)
        run_config = {"ops": {"nba_season_schedule": {"config": {
            "candidate_path": str(candidate), "expected_sha256": sha256(payload).hexdigest(),
        }}}}

    def fetch():
        assert not staged, "An approved schedule should be published from the staged bytes."
        return payload

    monkeypatch.setattr(official_schedule, "_fetch_schedule", fetch)
    monkeypatch.setattr(official_schedule.NBAScheduleResource, "publish", publish)
    result = defs.resolve_job_def("capture_nba_season_schedule").execute_in_process(
        run_config=run_config, raise_on_error=False,
    )
    assert result.success is succeeds
    assert published == ([payload] if succeeds else [])
    if succeeds:
        [event] = result.get_asset_materialization_events()
        assert event.event_specific_data.materialization.metadata["assigned_game_count"].value == 1


def test_schedule_job_rejects_a_staged_checksum_mismatch(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_bytes(b"changed bytes")

    def publish(*args, **kwargs):
        pytest.fail("A candidate with the wrong checksum must never be published.")

    monkeypatch.setattr(official_schedule.NBAScheduleResource, "publish", publish)
    result = defs.resolve_job_def("capture_nba_season_schedule").execute_in_process(
        run_config={"ops": {"nba_season_schedule": {"config": {
            "candidate_path": str(candidate), "expected_sha256": "0" * 64,
        }}}},
        raise_on_error=False,
    )

    assert not result.success
    error = result.failure_data_for_node("nba_season_schedule").error
    assert "differs from the approved checksum" in error.cause.message
