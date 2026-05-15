"""Deterministic candidate scoring for the default agent."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .game import (
    CENTER,
    SUN_RADIUS,
    GameState,
    Planet,
    angle_between,
    distance,
    fleet_speed,
    first_planet_hit_on_ray,
    ray_board_exit_distance,
    ray_circle_distance,
    rotate_around_center,
    safe_intercept_angle,
    segment_intersects_circle,
)
from .graph_features import CandidateEdge, DecisionContext
from .phase import PhaseContext, phase_context

if TYPE_CHECKING:
    from .memory import OpponentProfiler
    from .planning import CombatForecast

MIN_ATTACK_SHIPS = 20


@dataclass(frozen=True)
class SelectedMove:
    source: Planet
    target: Planet
    angle: float
    ships: int
    score: float


def ships_required(target: Planet) -> int:
    return max(target.ships + 1, MIN_ATTACK_SHIPS)


def planned_ships_required(
    state: GameState,
    source: Planet,
    target: Planet,
    forecast: "CombatForecast | None" = None,
    profiler: "OpponentProfiler | None" = None,
) -> int:
    if forecast is None:
        required = ships_required(target)
    else:
        required = forecast.capture_ships_required(source, target, minimum=MIN_ATTACK_SHIPS)
    if profiler is None or target.owner != -1 or required <= target.ships:
        return required

    travel_turns = distance(source.position, target.position) / max(0.1, fleet_speed(required))
    margin = profiler.predicted_neutral_contest_margin(state, source, target, required, travel_turns)
    if margin <= 0.0:
        return required
    capped_margin = min(int(math.ceil(margin)), _predicted_contest_margin_cap(state, target))
    return required + max(0, capped_margin)


def score_candidate(
    state: GameState,
    source: Planet,
    candidate: CandidateEdge,
    forecast: "CombatForecast | None" = None,
    profiler: "OpponentProfiler | None" = None,
    phase: PhaseContext | None = None,
) -> float:
    target = candidate.target
    if target is None or target.owner == state.player:
        return 0.0
    phase = phase or phase_context(state)
    ships = planned_ships_required(state, source, target, forecast=forecast, profiler=profiler)
    if ships > source.ships:
        return -1e9
    if not launch_is_likely_to_hit_target(state, source, target, ships):
        return -1e9
    if launch_has_bad_blocker(state, source, target, ships):
        return -1e9

    speed = fleet_speed(ships)
    travel_turns = candidate.distance / max(speed, 0.1)
    remaining_turns = max(1.0, 500.0 - state.step - travel_turns)
    value = target.production * remaining_turns
    travel_penalty = 0.45 + phase.travel_urgency
    cost = ships + travel_turns * travel_penalty + 1.0

    if target.owner == -1:
        multiplier = 1.00 + 0.35 * phase.expansion + 0.12 * phase.contest
    else:
        multiplier = 1.45 + 0.45 * phase.attack + 0.25 * phase.endgame
    if not target.is_orbiting:
        multiplier *= 1.15
    if candidate.direct_path_hits_sun:
        multiplier *= 0.08
    if target.id in state.comet_planet_ids:
        multiplier *= 0.45
    if profiler is not None:
        # Avoid piles of ships that opponents are already racing toward unless
        # the target value is high enough to compensate.
        multiplier /= 1.0 + min(1.5, profiler.pressure_on_planet(target.id) / 80.0)
        if target.owner == -1:
            predicted_pressure = profiler.predicted_pressure_on_planet(state, target.id)
            multiplier /= 1.0 + 0.35 * predicted_pressure
        if target.owner not in (-1, state.player):
            multiplier *= 1.0 + min(0.35, profiler.player_stats(target.owner).aggression_rate * 0.35)

    return multiplier * value / cost


def choose_move(
    state: GameState,
    context: DecisionContext,
    forecast: "CombatForecast | None" = None,
    profiler: "OpponentProfiler | None" = None,
    max_ships: int | None = None,
    excluded_target_ids: set[int] | None = None,
) -> SelectedMove | None:
    best: tuple[float, CandidateEdge] | None = None
    phase = phase_context(state)
    excluded = excluded_target_ids or set()
    for candidate in context.candidates[1:]:
        if candidate.target is not None and candidate.target.id in excluded:
            continue
        if candidate.target is not None and max_ships is not None:
            ships = planned_ships_required(state, context.source, candidate.target, forecast=forecast, profiler=profiler)
            if ships > max_ships:
                continue
        score = score_candidate(state, context.source, candidate, forecast=forecast, profiler=profiler, phase=phase)
        if best is None or score > best[0]:
            best = (score, candidate)

    if best is None or best[0] <= 0.0 or best[1].target is None:
        return None

    target = best[1].target
    ships = planned_ships_required(state, context.source, target, forecast=forecast, profiler=profiler)
    angle = safe_intercept_angle(context.source, target, ships, state.angular_velocity)
    if angle is None:
        return None
    return SelectedMove(source=context.source, target=target, angle=angle, ships=ships, score=best[0])


def launch_is_likely_to_hit_target(state: GameState, source: Planet, target: Planet, ships: int) -> bool:
    """Conservative safety gate for moving targets aimed at their current position."""

    angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
    if angle is None:
        return False
    travel_turns = distance(source.position, target.position) / max(0.1, fleet_speed(ships))
    if target.id in state.comet_planet_ids:
        return travel_turns <= 2.0
    if not target.is_orbiting or abs(state.angular_velocity) < 1e-9:
        return True

    predicted = rotate_around_center(target.position, state.angular_velocity * travel_turns)
    tolerance = max(0.75, target.radius * 0.75)
    return _ray_passes_near_point(source.position, angle, predicted, tolerance)


def launch_has_bad_blocker(state: GameState, source: Planet, target: Planet, ships: int) -> bool:
    """Return true when a nearer static collision would waste this launch."""

    angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
    if angle is None:
        return True
    hit = first_planet_hit_on_ray(state, source, angle)
    if hit is None or hit[0].id == target.id:
        return False
    blocker = hit[0]
    if blocker.is_orbiting and abs(state.angular_velocity) > 1e-9:
        return False
    if blocker.owner == state.player:
        return True
    if blocker.id in state.comet_planet_ids:
        return True
    return ships <= blocker.ships


def launch_has_moving_blocker_before_target(
    state: GameState,
    source: Planet,
    target: Planet,
    ships: int,
    angle: float | None = None,
) -> bool:
    if abs(state.angular_velocity) < 1e-9:
        return False
    if angle is None:
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
    if angle is None:
        return True
    speed = max(0.1, fleet_speed(ships))
    target_eta = distance(source.position, target.position) / speed
    target_distance = distance(source.position, target.position)
    max_tick = min(80, max(1, int(math.ceil(target_eta)) + 1))
    previous = source.position
    for tick in range(1, max_tick + 1):
        current = (
            source.x + math.cos(angle) * speed * tick,
            source.y + math.sin(angle) * speed * tick,
        )
        for blocker in state.planets:
            if blocker.id in (source.id, target.id):
                continue
            if not blocker.is_orbiting:
                continue
            blocker_position = rotate_around_center(blocker.position, state.angular_velocity * tick)
            segment_blocked = segment_intersects_circle(previous, current, blocker_position, blocker.radius)
            ray_blocked = _ray_blocker_before_target(
                source.position,
                angle,
                blocker_position,
                blocker.radius + 1.0,
                target_distance,
            )
            if not segment_blocked and not ray_blocked:
                continue
            if blocker.owner == state.player:
                return True
            if blocker.id in state.comet_planet_ids:
                return True
            return ships <= blocker.ships
        previous = current
    return False


def _ray_blocker_before_target(
    start: tuple[float, float],
    angle: float,
    point: tuple[float, float],
    tolerance: float,
    target_distance: float,
) -> bool:
    sx, sy = start
    px, py = point
    dx = math.cos(angle)
    dy = math.sin(angle)
    vx = px - sx
    vy = py - sy
    along = vx * dx + vy * dy
    if along <= 0.0 or along >= target_distance:
        return False
    cross_track = abs(vx * dy - vy * dx)
    return cross_track <= tolerance


def _ray_passes_near_point(
    start: tuple[float, float],
    angle: float,
    point: tuple[float, float],
    tolerance: float,
) -> bool:
    sx, sy = start
    px, py = point
    dx = math.cos(angle)
    dy = math.sin(angle)
    vx = px - sx
    vy = py - sy
    along = vx * dx + vy * dy
    if along <= 0.0:
        return False
    if along > ray_board_exit_distance(start, angle):
        return False
    sun_distance = ray_circle_distance(start, angle, CENTER, SUN_RADIUS)
    if sun_distance is not None and sun_distance < along:
        return False
    cross_track = abs(vx * dy - vy * dx)
    return cross_track <= tolerance


def _predicted_contest_margin_cap(state: GameState, target: Planet) -> int:
    if state.step <= 60:
        return max(6, int(target.production) * 3)
    return max(4, int(target.production) * 2)
