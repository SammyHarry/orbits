"""Benchmark result helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class EconomySnapshot:
    production: int
    ships: int


def make_roster(subject: object, opponent: object, player_count: int = 2) -> list[object]:
    if player_count not in (2, 4):
        raise ValueError("Orbit Wars local benchmarks support 2 or 4 players")
    return [subject] + [opponent] * (player_count - 1)


def summarize_rewards(rewards: Iterable[float | int]) -> dict[str, float | int]:
    values = list(rewards)
    games = len(values)
    wins = sum(1 for value in values if value > 0)
    losses = sum(1 for value in values if value < 0)
    draws = games - wins - losses
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / games if games else 0.0,
    }


def first_planet_gain_step(steps: Iterable[Any], player: int = 0) -> int | None:
    """Return first step where player owns more planets than at game start."""

    return first_planet_gain_steps(steps).get(player)


def first_planet_gain_steps(steps: Iterable[Any]) -> dict[int, int | None]:
    """Return first owned-planet-gain step for every player in the replay."""

    entries = list(steps)
    if not entries:
        return {}

    player_count = len(entries[0]) if isinstance(entries[0], list) else 0
    initial = {player: _owned_planet_count(_observation_for_player(entries[0], player), player) for player in range(player_count)}
    first_steps: dict[int, int | None] = {player: None for player in range(player_count)}
    for step_index, step in enumerate(entries[1:], start=1):
        for player in range(player_count):
            if first_steps[player] is not None:
                continue
            if _owned_planet_count(_observation_for_player(step, player), player) > initial[player]:
                first_steps[player] = step_index
    return first_steps


def first_capture_delta_vs_fastest(steps: Iterable[Any], player: int = 0) -> int | None:
    """Return player first-capture step minus fastest opponent first-capture step."""

    gains = first_planet_gain_steps(steps)
    ours = gains.get(player)
    opponents = [step for owner, step in gains.items() if owner != player and step is not None]
    if ours is None or not opponents:
        return None
    return ours - min(opponents)


def summarize_steps(values: Iterable[int | None]) -> dict[str, float | int]:
    raw = list(values)
    captured = [value for value in raw if value is not None]
    return {
        "count": len(raw),
        "hit_rate": len(captured) / len(raw) if raw else 0.0,
        "avg": sum(captured) / len(captured) if captured else 0.0,
    }


def player_economy_snapshot(steps: Iterable[Any], player: int = 0, step_index: int = 50) -> EconomySnapshot | None:
    """Return owned production and total ships at a benchmark step or final state."""

    entries = list(steps)
    if step_index < 0 or not entries:
        return None

    observation = _observation_for_player(entries[min(step_index, len(entries) - 1)], player)
    planets = _field(observation, "planets", []) or []
    fleets = _field(observation, "fleets", []) or []
    production = 0
    ships = 0
    for planet in planets:
        if int(_row_value(planet, 1, -1)) != player:
            continue
        ships += int(_row_value(planet, 5, 0))
        production += int(_row_value(planet, 6, 0))
    for fleet in fleets:
        if int(_row_value(fleet, 1, -1)) == player:
            ships += int(_row_value(fleet, 6, 0))
    return EconomySnapshot(production=production, ships=ships)


def _observation_for_player(step: Any, player: int) -> Any:
    player_state = step[player]
    if isinstance(player_state, dict):
        return player_state.get("observation", {})
    return getattr(player_state, "observation", {})


def _owned_planet_count(observation: Any, player: int) -> int:
    planets = _field(observation, "planets", []) or []
    return sum(1 for planet in planets if int(_row_value(planet, 1, -1)) == player)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _row_value(row: Any, index: int, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(index, row.get(str(index), default))
    try:
        return row[index]
    except (IndexError, KeyError, TypeError):
        return default
