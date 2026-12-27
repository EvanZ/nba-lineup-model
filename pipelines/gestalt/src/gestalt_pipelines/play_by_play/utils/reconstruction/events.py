from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


from .event_schema import Event

NBA_CLOCK_RE = re.compile(r"^PT(?:(?P<minutes>\d+)M)?(?P<seconds>\d+(?:\.\d+)?)S$")
REGULATION_PERIOD_SECONDS = 12 * 60
OVERTIME_PERIOD_SECONDS = 5 * 60


def period_duration_seconds(period: int) -> int:
    if period < 1:
        raise ValueError(f"period must be positive, got {period}")
    return REGULATION_PERIOD_SECONDS if period <= 4 else OVERTIME_PERIOD_SECONDS


def completed_period_seconds(period: int) -> int:
    regulation_periods = min(period - 1, 4)
    overtime_periods = max(period - 5, 0)
    return (
        regulation_periods * REGULATION_PERIOD_SECONDS
        + overtime_periods * OVERTIME_PERIOD_SECONDS
    )


def parse_nba_clock(clock: str) -> float:
    match = NBA_CLOCK_RE.fullmatch(clock)
    if match is None:
        raise ValueError(f"Invalid NBA clock value: {clock!r}")
    minutes = int(match.group("minutes") or 0)
    seconds = float(match.group("seconds"))
    return minutes * 60 + seconds


def format_game_clock(seconds_remaining: float) -> str:
    if seconds_remaining < 0:
        raise ValueError("seconds_remaining must be non-negative")
    minutes, seconds = divmod(seconds_remaining, 60)
    return f"{int(minutes):02d}:{seconds:05.2f}"


def canonical_events(payload: Mapping[str, Any]) -> list[Event]:
    """Convert NBA ``game.actions`` records into a canonical ordered event stream."""

    game = payload.get("game")
    if not isinstance(game, Mapping):
        raise ValueError("Expected payload['game'] to be an object")

    game_id = game.get("gameId")
    if not isinstance(game_id, str) or not game_id:
        raise ValueError("Expected payload['game']['gameId'] to be a non-empty string")

    source_actions = game.get("actions")
    if not isinstance(source_actions, list):
        raise ValueError("Expected payload['game']['actions'] to be a list")

    actions: list[Mapping[str, Any]] = []
    for action in source_actions:
        if not isinstance(action, Mapping):
            raise ValueError("Expected every play-by-play action to be an object")
        actions.append(action)

    actions.sort(key=lambda action: _required_int(action, "orderNumber"))
    order_counts = Counter(_required_int(action, "orderNumber") for action in actions)
    repeated_orders = {order for order, count in order_counts.items() if count > 1}
    if repeated_orders:
        action_ids: set[tuple[int, int]] = set()
        game_times: set[tuple[int, int, float]] = set()
        for action in actions:
            order = _required_int(action, "orderNumber")
            if order not in repeated_orders:
                continue
            identity = (order, _required_int(action, "actionNumber"))
            game_time = (order, _required_int(action, "period"), parse_nba_clock(_required_str(action, "clock")))
            if identity in action_ids or game_time in game_times:
                raise ValueError(f"Ambiguous duplicate orderNumber {order} in game {game_id}")
            action_ids.add(identity)
            game_times.add(game_time)

    source_order_repaired = bool(repeated_orders) or _has_late_source_correction(actions)
    if source_order_repaired:
        actions = sorted(actions, key=_semantic_action_sort_key)

    events: list[Event] = []
    previous_home_score = 0
    previous_away_score = 0
    previous_elapsed_game_seconds: float | None = None

    for event_index, action in enumerate(actions):
        period = _required_int(action, "period")
        source_clock = _required_str(action, "clock")
        seconds_remaining = parse_nba_clock(source_clock)
        duration = period_duration_seconds(period)
        flags: list[str] = []
        if seconds_remaining > duration:
            flags.append("clock_exceeds_period_duration")

        home_score = _score(action.get("scoreHome"), previous_home_score)
        away_score = _score(action.get("scoreAway"), previous_away_score)
        if home_score < previous_home_score or away_score < previous_away_score:
            flags.append("negative_score_delta")
            # Semantically reordered CDN corrections can expose stale score
            # snapshots on substitutions or reviews. Canonical game score is
            # monotonic; clamping prevents the next action from counting the
            # already-recorded point a second time while retaining the flag.
            home_score = max(home_score, previous_home_score)
            away_score = max(away_score, previous_away_score)
        home_delta = home_score - previous_home_score
        away_delta = away_score - previous_away_score

        elapsed_game_seconds = completed_period_seconds(period) + max(
            duration - seconds_remaining,
            0,
        )
        if (
            previous_elapsed_game_seconds is not None
            and elapsed_game_seconds < previous_elapsed_game_seconds
        ):
            flags.append("nonmonotonic_source_clock")
            elapsed_game_seconds = previous_elapsed_game_seconds

        order_number = _required_int(action, "orderNumber")
        action_number = _required_int(action, "actionNumber")
        event_id = f"{game_id}:{order_number}"
        if order_number in repeated_orders:
            event_id += f":{action_number}"
        if source_order_repaired:
            flags.append("source_order_repaired")
        event = Event(
            game_id=game_id,
            event_id=event_id,
            event_index=event_index,
            source_action_number=action_number,
            # A late CDN correction can carry an orderNumber allocated after
            # the game ended even though its period/clock belongs much earlier.
            # Lineup reconstruction requires this field to be monotonic, so an
            # anomalous stream receives a deterministic semantic sequence. The
            # original orderNumber remains recoverable from event_id.
            source_order_number=(event_index + 1 if source_order_repaired else order_number),
            period=period,
            period_type=str(action.get("periodType") or ""),
            source_clock=source_clock,
            clock=format_game_clock(seconds_remaining),
            seconds_remaining_period=seconds_remaining,
            elapsed_game_seconds=elapsed_game_seconds,
            event_type=_required_str(action, "actionType"),
            event_subtype=_optional_str(action.get("subType")),
            descriptor=_optional_str(action.get("descriptor")),
            team_id=_positive_int_or_none(action.get("teamId")),
            team_tricode=_optional_str(action.get("teamTricode")),
            player_id=_positive_int_or_none(action.get("personId")),
            related_player_ids=_int_tuple(action.get("personIdsFilter")),
            qualifiers=_str_tuple(action.get("qualifiers")),
            source_possession_team_id=_positive_int_or_none(action.get("possession")),
            score_home=home_score,
            score_away=away_score,
            score_home_delta=home_delta,
            score_away_delta=away_delta,
            is_field_goal=bool(action.get("isFieldGoal", 0)),
            shot_result=_optional_str(action.get("shotResult")),
            description=_optional_str(action.get("description")),
            validation_flags=tuple(flags),
        )
        events.append(event)
        previous_home_score = home_score
        previous_away_score = away_score
        previous_elapsed_game_seconds = elapsed_game_seconds

    return _restore_missing_period_starts(events)


def _restore_missing_period_starts(events: list[Event]) -> list[Event]:
    """Use a full-clock substitution batch between consecutive period boundaries."""
    starts = {e.period for e in events if e.event_type == "period" and e.event_subtype == "start"}
    ends = {e.period for e in events if e.event_type == "period" and e.event_subtype == "end"}
    repaired = []
    for index, event in enumerate(events):
        repaired.append(event)
        if (event.event_type != "substitution" or event.period in starts
                or event.period not in ends or event.period - 1 not in ends
                or event.seconds_remaining_period != period_duration_seconds(event.period)):
            continue
        following = events[index + 1]
        if following.period != event.period or following.seconds_remaining_period >= event.seconds_remaining_period:
            continue
        repaired.append(Event(
            game_id=event.game_id, event_id=f"{event.game_id}:inferred-start:{event.period}",
            event_index=index + 1, source_action_number=0, source_order_number=event.source_order_number + 1,
            period=event.period, period_type=event.period_type, source_clock=event.source_clock,
            clock=event.clock, seconds_remaining_period=event.seconds_remaining_period,
            elapsed_game_seconds=event.elapsed_game_seconds, event_type="period", event_subtype="start",
            score_home=event.score_home, score_away=event.score_away, score_home_delta=0, score_away_delta=0,
            validation_flags=("inferred_period_start",),
        ))
        starts.add(event.period)
    if len(repaired) == len(events):
        return events
    return [e.model_copy(update={"event_index": i, "source_order_number": i + 1})
            for i, e in enumerate(repaired)]


def _has_late_source_correction(actions: Sequence[Mapping[str, Any]]) -> bool:
    """Detect CDN inserts that appear after their period has already closed."""

    highest_period = 0
    ended_periods: set[int] = set()
    for action in actions:
        period = _required_int(action, "period")
        action_type = str(action.get("actionType") or "").casefold()
        subtype = str(action.get("subType") or "").casefold()
        is_period_end = action_type == "period" and subtype == "end"
        positive_clock_after_end = (
            period in ended_periods
            and not is_period_end
            and parse_nba_clock(_required_str(action, "clock")) > 0
        )
        if period < highest_period or positive_clock_after_end:
            return True
        highest_period = max(highest_period, period)
        if is_period_end:
            ended_periods.add(period)
    return False


def _semantic_action_sort_key(action: Mapping[str, Any]) -> tuple[int, float, int, int, int]:
    """Order CDN actions by basketball time, including late source corrections."""

    period = _required_int(action, "period")
    clock = parse_nba_clock(_required_str(action, "clock"))
    action_type = str(action.get("actionType") or "").casefold()
    subtype = str(action.get("subType") or "").casefold()
    # Preserve action-number semantics at a period boundary, except that a
    # period-end marker must remain after a late scoring correction at 0:00.
    boundary_priority = int(action_type == "period" and subtype == "end")
    return (
        period,
        -clock,
        boundary_priority,
        _required_int(action, "orderNumber"),
        _required_int(action, "actionNumber"),
    )








def _required_int(value: Mapping[str, Any], field: str) -> int:
    raw_value = value.get(field)
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        raise ValueError(f"Expected integer {field}, got {raw_value!r}")
    return raw_value


def _required_str(value: Mapping[str, Any], field: str) -> str:
    raw_value = value.get(field)
    if not isinstance(raw_value, str) or not raw_value:
        raise ValueError(f"Expected non-empty string {field}, got {raw_value!r}")
    return raw_value


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _positive_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected positive integer identifier, got {value!r}")
    if value == 0:
        return None
    return value if value > 0 else None


def _int_tuple(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"Expected integer identifier list, got {value!r}")
    return tuple(item for item in value if item > 0)


def _str_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value)


def _score(value: Any, default: int) -> int:
    if value in (None, ""):
        return default
    score = int(value)
    if score < 0:
        raise ValueError(f"Scores must be non-negative, got {score}")
    return score
