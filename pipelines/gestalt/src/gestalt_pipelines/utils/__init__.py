"""Shared NBA pipeline utilities and constants."""

import re
from datetime import date, timedelta
from zoneinfo import ZoneInfo

from .coverage import model_coverage, verified_game_ids, verified_stint_games
from .prior_repairs import load_prior_repairs

NBA_TEAM_IDS = tuple(range(1610612737, 1610612767))
PACIFIC = ZoneInfo("America/Los_Angeles")
EASTERN = ZoneInfo("America/New_York")
DATA_BUCKET = "nba-gestalt-data"
ERRORS_PREFIX = "lake/artifacts/errors"

__all__ = ["NBA_TEAM_IDS", "PACIFIC", "EASTERN", "DATA_BUCKET", "ERRORS_PREFIX", "load_prior_repairs",
           "model_coverage", "verified_game_ids", "verified_stint_games"]


COMPLETED_GAME_DATE_CONTRACT = "completed_game_date_v1"


def forecast_observed_date(game_day: date, today: date) -> date:
    """Historical games use D−1; tomorrow's provisional forecast uses today's available state."""
    return min(game_day, today)-timedelta(days=1)


__all__ += ["COMPLETED_GAME_DATE_CONTRACT", "forecast_observed_date"]


def is_draft_only_trade(row: dict) -> bool:
    """Identify an official draft-consideration trade that has no player."""
    return (
        row.get("Transaction_Type") == "Trade"
        and str(row.get("PLAYER_ID")) in {"0", "0.0"}
        and re.fullmatch(
            r"[^.]+ received draft consideration from [^.]+\.?",
            row.get("TRANSACTION_DESCRIPTION") or "",
            re.IGNORECASE,
        ) is not None
    )


__all__ += ["is_draft_only_trade"]
