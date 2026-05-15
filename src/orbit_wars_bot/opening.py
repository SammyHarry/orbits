"""Opening-column generation for offline analysis and future policy gates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .game import GameState, Planet, distance, fleet_speed, safe_intercept_angle
from .heuristic import launch_is_likely_to_hit_target
from .planning import CombatForecast


@dataclass(frozen=True)
class OpeningColumn:
    source_id: int
    target_id: int
    ships: int
    angle: float
    score: float
    target_owner: int
    target_ships: int
    target_production: int
    distance: float
    travel_turns: float
    capture_sized: bool


def generate_opening_columns(
    state: GameState,
    forecast: CombatForecast | None = None,
    *,
    include_enemy_targets: bool = False,
    include_partial_targets: bool = True,
    require_likely_hit: bool = False,
    max_target_ships: int = 40,
    max_distance: float = 95.0,
    source_reserve: int = 0,
) -> list[OpeningColumn]:
    """Generate promising early launch columns from the continuous action space.

    Each column is a concrete launch: source, target, ship count, angle, and
    score. The generator intentionally turns infinite angle/ship choices into a
    compact set of exact-capture and partial-pressure candidates that can be
    ranked or selected under source/target constraints.
    """

    forecast = forecast or CombatForecast(state, horizon=100)
    columns: list[OpeningColumn] = []
    for source in state.my_planets:
        budget = forecast.safe_spend_limit(source, reserve_margin=source_reserve)
        for target in state.planets:
            if target.id == source.id or target.owner == state.player:
                continue
            if target.id in state.comet_planet_ids:
                continue
            if target.owner != -1 and not include_enemy_targets:
                continue
            if target.ships > max_target_ships:
                continue
            dist = distance(source.position, target.position)
            if dist > max_distance:
                continue
            for ships in _opening_ship_counts(
                state,
                forecast,
                source,
                target,
                budget,
                include_partial_targets=include_partial_targets,
            ):
                angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
                if angle is None:
                    continue
                if require_likely_hit and not launch_is_likely_to_hit_target(state, source, target, ships):
                    continue
                travel_turns = dist / max(0.1, fleet_speed(ships))
                capture_sized = ships > target.ships if target.owner != state.player else False
                columns.append(
                    OpeningColumn(
                        source_id=source.id,
                        target_id=target.id,
                        ships=ships,
                        angle=angle,
                        score=_opening_column_score(state, target, ships, dist, travel_turns, capture_sized),
                        target_owner=target.owner,
                        target_ships=target.ships,
                        target_production=target.production,
                        distance=dist,
                        travel_turns=travel_turns,
                        capture_sized=capture_sized,
                    )
                )
    columns.sort(key=lambda column: (-column.score, column.source_id, column.target_id))
    return columns


def select_opening_columns(
    columns: list[OpeningColumn],
    *,
    max_columns: int = 1,
) -> list[OpeningColumn]:
    """Greedily select non-conflicting columns from generated candidates."""

    selected: list[OpeningColumn] = []
    used_sources: set[int] = set()
    used_targets: set[int] = set()
    for column in sorted(columns, key=lambda item: (-item.score, item.source_id, item.target_id)):
        if len(selected) >= max_columns:
            break
        if column.source_id in used_sources or column.target_id in used_targets:
            continue
        selected.append(column)
        used_sources.add(column.source_id)
        used_targets.add(column.target_id)
    return selected


def optimize_opening_columns(
    columns: list[OpeningColumn],
    *,
    max_columns: int = 2,
    max_candidates: int = 80,
) -> list[OpeningColumn]:
    """Select the highest-scoring non-conflicting subset of opening columns."""

    if max_columns <= 0:
        return []
    ordered = sorted(columns, key=lambda item: (-item.score, item.source_id, item.target_id))[:max_candidates]
    best_score = 0.0
    best: tuple[OpeningColumn, ...] = ()
    for size in range(1, min(max_columns, len(ordered)) + 1):
        for combo in combinations(ordered, size):
            source_ids = {column.source_id for column in combo}
            if len(source_ids) != size:
                continue
            target_ids = {column.target_id for column in combo}
            if len(target_ids) != size:
                continue
            score = sum(column.score for column in combo)
            if score > best_score:
                best_score = score
                best = combo
    return list(best)


def _opening_ship_counts(
    state: GameState,
    forecast: CombatForecast,
    source: Planet,
    target: Planet,
    budget: int,
    *,
    include_partial_targets: bool,
) -> list[int]:
    if budget <= 0:
        return []
    if target.owner == -1:
        required = int(target.ships) + 1
    else:
        required = forecast.capture_ships_required(source, target, minimum=max(1, int(target.ships) + 1))

    counts: set[int] = set()
    if required <= budget and required <= source.ships:
        counts.add(required)
    if include_partial_targets and target.production >= 3:
        partial = min(source.ships, budget)
        if partial >= 6:
            counts.add(int(partial))
        half = min(source.ships, budget, max(6, source.ships // 2))
        if half >= 6:
            counts.add(int(half))
    return sorted(counts)


def _opening_column_score(
    state: GameState,
    target: Planet,
    ships: int,
    dist: float,
    travel_turns: float,
    capture_sized: bool,
) -> float:
    remaining_turns = max(1.0, 500.0 - state.step - travel_turns)
    value = target.production * remaining_turns
    if target.owner != -1:
        value *= 1.35
    if not target.is_orbiting:
        value *= 1.12
    if capture_sized:
        value *= 1.10
    else:
        pressure_fraction = min(1.0, ships / max(1.0, target.ships + 1.0))
        value *= 0.45 * pressure_fraction
    cost = ships + dist * 0.55 + travel_turns * 0.45 + 1.0
    return value / max(1.0, cost)
