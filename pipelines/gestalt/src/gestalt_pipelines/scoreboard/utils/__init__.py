"""Validate official NBA scoreboard responses."""

import json
import re

from ...utils import NBA_TEAM_IDS


def _official_fields(pairs: list[tuple]) -> dict:
    for key, value in pairs:
        field = key.casefold()
        if "espn" in field or (
            field in {"source", "source_url", "provider"}
            and isinstance(value, str)
            and "espn" in value.casefold()
        ):
            raise ValueError("Prohibited basketball source in NBA scoreboard.")
    return dict(pairs)


def validate_games(games: object, scheduled: list[dict]) -> list[dict]:
    if not isinstance(games, list) or any(
        not isinstance(game, dict) or not isinstance(game.get("gameId"), str)
        or not re.fullmatch(r"[0-9]{10}", game["gameId"]) for game in games
    ):
        raise ValueError("NBA scoreboard has invalid game rows.")

    expected = {game["game_id"]: game for game in scheduled}
    actual = {game["gameId"]: game for game in games}
    if len(actual) != len(games):
        raise ValueError("NBA scoreboard contains duplicate game IDs.")
    for game_id, game in actual.items():
        if (
            type(game.get("gameStatus")) is not int or game["gameStatus"] not in {1, 2, 3}
            or type(game.get("period")) is not int or game["period"] < 0
            or not isinstance(game.get("gameClock"), str)
        ):
            raise ValueError(f"Invalid scoreboard status, clock, or period for {game_id}.")
        for side in ("home", "away"):
            team = game.get(f"{side}Team")
            if not isinstance(team, dict) or type(team.get("teamId")) is not int:
                raise ValueError(f"Invalid scoreboard {side} team for {game_id}.")
            if game_id in expected:
                scheduled_game = expected[game_id]
                tricode = scheduled_game.get(f"{side}_team_tricode")
                if team["teamId"] != scheduled_game[f"{side}_team_id"] or (
                    tricode is not None and team.get("teamTricode") != tricode
                ):
                    raise ValueError(f"Scoreboard {side} team differs from the official schedule for {game_id}.")
            elif team["teamId"] not in NBA_TEAM_IDS or not re.fullmatch(r"[A-Z]{3}", team.get("teamTricode") or ""):
                raise ValueError(f"Invalid NBA {side} team for unexpected game {game_id}.")
            if type(team.get("score")) is not int or team["score"] < 0:
                raise ValueError(f"Invalid {side} score for {game_id}.")
        if game["homeTeam"]["teamId"] == game["awayTeam"]["teamId"]:
            raise ValueError(f"Scoreboard repeats the same team for {game_id}.")
    return games


def coverage(games: list[dict], scheduled: list[dict]) -> dict[str, list[str]]:
    expected = {game["game_id"] for game in scheduled}
    actual = {game["gameId"] for game in games}
    return {"missing_game_ids": sorted(expected - actual), "unexpected_game_ids": sorted(actual - expected)}


def parse_scoreboard(payload: bytes) -> dict:
    document = json.loads(payload, object_pairs_hook=_official_fields)
    board = document.get("scoreboard") if isinstance(document, dict) else None
    if not isinstance(board, dict) or not isinstance(board.get("gameDate"), str):
        raise ValueError("NBA scoreboard is missing its game date.")
    return board
