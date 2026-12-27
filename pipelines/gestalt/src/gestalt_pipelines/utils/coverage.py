"""Account for every scheduled game, including explicitly rejected games."""


def verified_game_ids(validation: dict, expected: list[str]) -> set[str]:
    processed = validation["processed_game_ids"]
    missing = validation.get("missing_game_ids", [])
    if (validation["expected_game_ids"] != sorted(expected)
            or len(set(expected)) != len(expected)
            or processed != sorted(set(processed))
            or missing != sorted(set(missing))
            or set(processed) & set(missing)
            or set(processed) | set(missing) != set(expected)
            or validation["complete"] is not (not missing)
            or (missing and not processed)):
        raise ValueError("Game coverage must account for the complete expected slate.")
    return set(processed)


def verified_stint_games(stints: dict, expected: list[str]) -> set[str]:
    validation = stints["validation"]
    processed = verified_game_ids(validation, expected)
    missing = set(validation.get("missing_game_ids", []))
    failures = validation.get("failed_games", {})
    if (set(failures) != missing
            or any(not failure.get("message") for failure in failures.values())
            or {row["game_id"] for row in stints["rows"]} != processed
            or ("games" in validation and set(validation["games"]) != processed)):
        raise ValueError("Stint rows and failures must account for the complete expected slate.")
    return processed


def model_coverage(stints: dict, parent: dict | None) -> dict:
    """Carry unresolved gaps through later dates until a corrected replay replaces them."""
    validation = stints["validation"]
    result = {key: validation[key] for key in ("complete", "expected_game_ids", "processed_game_ids")}
    missing = validation.get("missing_game_ids", [])
    prior = parent["validation"].get("unresolved_game_ids", []) if parent else []
    if missing:
        result["missing_game_ids"] = missing
    if missing or prior:
        result["unresolved_game_ids"] = sorted(set(prior) | set(missing))
        failures = dict(parent["validation"].get("stint_failures", {})) if parent else {}
        if missing and "failure" in validation:
            failures[stints["game_date_pacific"]] = validation["failure"]
        if failures:
            result["stint_failures"] = failures
    return result
