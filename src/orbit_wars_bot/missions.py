"""Deterministic high-level missions for the submitted agent."""

from __future__ import annotations

import math
from typing import Any

from .game import (
    CENTER,
    GameState,
    Planet,
    SUN_RADIUS,
    angle_between,
    angle_reaches_target,
    distance,
    fleet_speed,
    ray_board_exit_distance,
    rotate_around_center,
    safe_intercept_angle,
)
from .heuristic import launch_has_bad_blocker, launch_has_moving_blocker_before_target, launch_is_likely_to_hit_target
from .phase import phase_context
from .planning import CombatForecast, CombatArrival, estimate_fleet_destination

HIGH_VALUE_MIN_PRODUCTION = 4
HIGH_VALUE_SOURCE_RESERVE = 10
HIGH_VALUE_MAX_STEP = 180
HIGH_VALUE_STATIC_DOMINANCE = 1.35
MIN_CONTESTED_ATTACK_SHIPS = 20
STATIC_VALUE_PLAYER_COUNT_MAX = 2
STATIC_VALUE_NEAREST_GARRISON_MARGIN = 5
STATIC_VALUE_SOURCE_RESERVE = 10
EARLY_TEMPO_MAX_STEP = 80
EARLY_TEMPO_SOURCE_MIN_SHIPS = 24
EARLY_TEMPO_SOURCE_MAX_SHIPS = 35
EARLY_TEMPO_TARGET_MAX_SHIPS = 18
EARLY_TEMPO_MIN_PRODUCTION = 2
EARLY_TEMPO_MAX_DISTANCE = 45.0
EARLY_TEMPO_ORBITING_MAX_ETA = 16.0
EARLY_TEMPO_MIN_SEND = 8
EARLY_TEMPO_MARGIN = 2
EARLY_TEMPO_RESERVE = 18
EARLY_PRESSURE_MAX_STEP = 4
EARLY_PRESSURE_SOURCE_MIN_SHIPS = 8
EARLY_PRESSURE_SOURCE_MAX_SHIPS = 16
EARLY_PRESSURE_SEND = 10
EARLY_PRESSURE_SOURCE_PRODUCTION_MIN = 2
EARLY_PRESSURE_TARGET_MIN_PRODUCTION = 5
EARLY_PRESSURE_TARGET_MAX_SHIPS = 20
EARLY_PRESSURE_MAX_DISTANCE = 28.0
EARLY_PRESSURE_ORBITING_MAX_ETA = 18.0
EARLY_EXACT_BANK_MAX_STEP = 35
EARLY_EXACT_BANK_SOURCE_PRODUCTION_MAX = 3
EARLY_EXACT_BANK_SOURCE_EXTRA_MAX = 3
EARLY_EXACT_BANK_MIN_TARGET_SHIPS = 13
EARLY_EXACT_BANK_MAX_TARGET_SHIPS = 20
EARLY_EXACT_BANK_MIN_PRODUCTION = 2
EARLY_EXACT_BANK_MAX_DISTANCE = 42.0
EARLY_EXACT_BANK_RESERVE = 0
FAST_EXACT_MAX_STEP = 35
FAST_EXACT_MAX_TARGET_SHIPS = 12
FAST_EXACT_MIN_PRODUCTION = 2
FAST_EXACT_MAX_DISTANCE = 35.0
FAST_EXACT_RESERVE = 5
FAST_EXACT_MAX_SOURCE_SHIPS = 23
FAST_EXACT_REQUIRE_ENEMY_LAUNCH_BEFORE_STEP = 8
FAST_EXACT_UNSIGNALED_MIN_PRODUCTION = 4
FAST_EXACT_UNSIGNALED_LOW_SOURCE_PRODUCTION = 1
FAST_EXACT_UNSIGNALED_MAX_TARGET_SHIPS = 10
FAST_EXACT_UNSIGNALED_MAX_DISTANCE = 55.0
FAST_EXACT_UNSIGNALED_RESERVE = 0
FAST_EXACT_ORBITING_MAX_ETA = 22.0
ELITE_ORBITING_EXACT_MAX_STEP = 25
ELITE_ORBITING_EXACT_SOURCE_PRODUCTION_MAX = 3
ELITE_ORBITING_EXACT_MIN_TARGET_PRODUCTION = 5
ELITE_ORBITING_EXACT_MIN_TARGET_SHIPS = 21
ELITE_ORBITING_EXACT_MAX_TARGET_SHIPS = 35
ELITE_ORBITING_EXACT_MAX_ETA = 8.0
ELITE_ORBITING_EXACT_MAX_DISTANCE = 28.0
ELITE_ORBITING_EXACT_RESERVE = 0
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_STEP = 60
TWO_PLAYER_ORBITING_BRIDGE_EXACT_SOURCE_PRODUCTION_MAX = 2
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MIN_PRODUCTION = 2
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MIN_TARGET_SHIPS = 15
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_TARGET_SHIPS = 25
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_DISTANCE = 38.0
TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_ETA = 20.0
TWO_PLAYER_ORBITING_BRIDGE_EXACT_RESERVE = 0
TWO_PLAYER_ORBITING_BRIDGE_EXACT_PRODUCTION_DEFICIT = 2
TWO_PLAYER_ORBITING_BRIDGE_EXACT_BAD_STATIC_MARGIN = 14
TWO_PLAYER_ORBITING_VALUE_EXACT_MIN_STEP = 18
TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_STEP = 110
TWO_PLAYER_ORBITING_VALUE_EXACT_MIN_PRODUCTION = 2
TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_TARGET_SHIPS = 32
TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_DISTANCE = 48.0
TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_ETA = 30.0
TWO_PLAYER_ORBITING_VALUE_EXACT_RESERVE = 0
TWO_PLAYER_ORBITING_VALUE_STATIC_DOMINANCE = 1.18
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_STEP = 8
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_SOURCE_PRODUCTION_MIN = 4
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MIN_PRODUCTION = 3
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_TARGET_SHIPS = 8
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_DISTANCE = 31.0
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_SEND = 18
TWO_PLAYER_CLOSE_ORBITING_PRESSURE_RESERVE = 0
TWO_PLAYER_PUBLIC_EXPANSION_MIN_STEP = 2
TWO_PLAYER_PUBLIC_EXPANSION_MAX_STEP = 5
TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND = 5
TWO_PLAYER_PUBLIC_EXPANSION_MAX_TARGET_TICKS = 60
TWO_PLAYER_PUBLIC_EXPANSION_SOURCE_PRODUCTION_MIN = 4
TWO_PLAYER_PUBLIC_EXPANSION_GATEWAY_DISTANCE = 16.0
TWO_PLAYER_PUBLIC_EXPANSION_GATEWAY_PRODUCTION_MAX = 1
TWO_PLAYER_PUBLIC_EXPANSION_MAX_MOVES = 8
TWO_PLAYER_PUBLIC_EXPANSION_COOP_MIN_TARGET_SHIPS = 20
TWO_PLAYER_PUBLIC_EXPANSION_COOP_SOURCE_CAP = 8
TWO_PLAYER_STATIC_GATEWAY_MIN_STEP = 20
TWO_PLAYER_STATIC_GATEWAY_MAX_STEP = 70
TWO_PLAYER_STATIC_GATEWAY_SOURCE_PRODUCTION_MIN = 4
TWO_PLAYER_STATIC_GATEWAY_PRODUCTION_MAX = 1
TWO_PLAYER_STATIC_GATEWAY_HOME_DISTANCE = 16.0
TWO_PLAYER_STATIC_GATEWAY_TARGET_MIN_PRODUCTION = 2
TWO_PLAYER_STATIC_GATEWAY_TARGET_MAX_DISTANCE = 30.0
TWO_PLAYER_STATIC_GATEWAY_READY_SHIPS = 27
TWO_PLAYER_STATIC_GATEWAY_STAGE_CHUNK = 24
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_STEP = 22
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_SOURCE_PRODUCTION_MIN = 4
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_TARGET_PRODUCTION_MAX = 1
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MIN_TARGET_SHIPS = 20
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_TARGET_SHIPS = 55
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_DISTANCE = 16.0
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_CHUNK = 24
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_FINISH_MAX = 8
TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_RESERVE = 0
FOUR_PLAYER_FAST_EXACT_MAX_STEP = 18
FOUR_PLAYER_FAST_EXACT_MAX_SOURCE_SHIPS = 23
FOUR_PLAYER_FAST_EXACT_MAX_TARGET_SHIPS = 14
FOUR_PLAYER_FAST_EXACT_MIN_PRODUCTION = 4
FOUR_PLAYER_FAST_EXACT_UNSIGNALED_SOURCE_PRODUCTION_MAX = 2
FOUR_PLAYER_FAST_EXACT_UNSIGNALED_MIN_PRODUCTION = 5
FOUR_PLAYER_FAST_EXACT_UNSIGNALED_MAX_TARGET_SHIPS = 10
FOUR_PLAYER_FAST_EXACT_MAX_DISTANCE = 34.0
FOUR_PLAYER_FAST_EXACT_ORBITING_MAX_ETA = 15.0
FOUR_PLAYER_FAST_EXACT_RESERVE = 0
FOUR_PLAYER_EXACT_BANK_MAX_STEP = 32
FOUR_PLAYER_EXACT_BANK_SOURCE_PRODUCTION_MAX = 2
FOUR_PLAYER_EXACT_BANK_SOURCE_EXTRA_MAX = 3
FOUR_PLAYER_EXACT_BANK_MIN_TARGET_SHIPS = 13
FOUR_PLAYER_EXACT_BANK_MAX_TARGET_SHIPS = 20
FOUR_PLAYER_EXACT_BANK_MIN_PRODUCTION = 4
FOUR_PLAYER_EXACT_BANK_MAX_DISTANCE = 34.0
FOUR_PLAYER_EXACT_BANK_RESERVE = 0
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_STEP = 18
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_SOURCE_PRODUCTION_MIN = 4
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_SOURCE_EXTRA_MAX = 4
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MIN_TARGET_SHIPS = 21
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_TARGET_SHIPS = 30
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MIN_PRODUCTION = 4
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_DISTANCE = 24.0
FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_RESERVE = 0
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_STEP = 8
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_SOURCE_PRODUCTION_MIN = 5
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MIN_PRODUCTION = 2
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_TARGET_SHIPS = 12
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_DISTANCE = 15.0
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_ETA = 6.0
FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_RESERVE = 0
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_STEP = 18
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_SOURCE_PRODUCTION_MIN = 4
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MIN_TARGET_SHIPS = 18
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_TARGET_SHIPS = 30
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MIN_PRODUCTION = 3
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_DISTANCE = 28.0
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_RESERVE = 0
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MAX_STEP = 12
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MIN_LAUNCH_SIZE = 20.0
FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MIN_PRODUCTION = 3.0
FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_STEP = 95
FOUR_PLAYER_PRODUCTIVE_RESPONSE_MIN_PRODUCTION = 4
FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_TARGET_SHIPS = 42
FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_DISTANCE = 46.0
FOUR_PLAYER_PRODUCTIVE_RESPONSE_ORBITING_MAX_ETA = 19.0
FOUR_PLAYER_PRODUCTIVE_RESPONSE_RESERVE = 4
FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_MAX_FIRST_NEUTRAL_STEP = 18
FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_SMALL_EXACT_AVG_SHIPS = 18.5
FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_ORBITING_AVG_SHIPS = 24.0
FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_MIN_PRODUCTION = 3.5
FOUR_PLAYER_PRODUCTIVE_STATIC_VALUE_MAX_STEP = 130
FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_STEP = 110
FOUR_PLAYER_PROFILED_EXACT_SWARM_MIN_PRODUCTION = 2
FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_TARGET_SHIPS = 28
FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_DISTANCE = 54.0
FOUR_PLAYER_PROFILED_EXACT_SWARM_ORBITING_MAX_ETA = 24.0
FOUR_PLAYER_PROFILED_EXACT_SWARM_RESERVE = 0
FOUR_PLAYER_PROFILED_EXACT_SWARM_MIN_ENEMY_NEUTRAL_LAUNCHES = 3
FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_AVG_LAUNCH = 24.0
FOUR_PLAYER_ORBITING_SWARM_MAX_STEP = 85
FOUR_PLAYER_ORBITING_SWARM_SOURCE_PRODUCTION_MAX = 3
FOUR_PLAYER_ORBITING_SWARM_MIN_PRODUCTION = 4
FOUR_PLAYER_ORBITING_SWARM_MAX_TARGET_SHIPS = 32
FOUR_PLAYER_ORBITING_SWARM_MAX_DISTANCE = 44.0
FOUR_PLAYER_ORBITING_SWARM_MAX_ETA = 18.0
FOUR_PLAYER_ORBITING_SWARM_RESERVE = 0
FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MAX_FIRST_NEUTRAL_STEP = 24
FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MIN_ORBITING_LAUNCHES = 2
FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MAX_AVG_LAUNCH = 30.0
FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MIN_CAPTURE_RATE = 0.55
FOUR_PLAYER_ORBITING_SWARM_BAD_STATIC_SHIP_MARGIN = 18
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_STEP = 45
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MIN_PRODUCTION = 3
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_TARGET_SHIPS = 20
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_DISTANCE = 36.0
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_ETA = 18.0
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_RESERVE = 0
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_STATIC_MIN_SHIPS = 55
FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_BAD_STATIC_MARGIN = 35
FOUR_PLAYER_CHEAP_TEMPO_MAX_STEP = 14
FOUR_PLAYER_CHEAP_TEMPO_SOURCE_PRODUCTION_MAX = 1
FOUR_PLAYER_CHEAP_TEMPO_SOURCE_MIN_SHIPS = 9
FOUR_PLAYER_CHEAP_TEMPO_SOURCE_MAX_SHIPS = 16
FOUR_PLAYER_CHEAP_TEMPO_TARGET_MAX_SHIPS = 10
FOUR_PLAYER_CHEAP_TEMPO_MAX_DISTANCE = 20.0
FOUR_PLAYER_CHEAP_TEMPO_MIN_SEND = 10
FOUR_PLAYER_CHEAP_TEMPO_RESERVE = 0
FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_STEP = 4
FOUR_PLAYER_LOW_SOURCE_EXACT_SOURCE_PRODUCTION_MAX = 1
FOUR_PLAYER_LOW_SOURCE_EXACT_MIN_PRODUCTION = 3
FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_TARGET_SHIPS = 12
FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_DISTANCE = 26.0
FOUR_PLAYER_LOW_SOURCE_EXACT_RESERVE = 0
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_STEP = 12
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_SOURCE_PRODUCTION_MAX = 1
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MIN_PRODUCTION = 3
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_TARGET_SHIPS = 14
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_DISTANCE = 24.0
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_ETA = 10.0
FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_RESERVE = 0
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_STEP = 25
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_SOURCE_PRODUCTION_MAX = 2
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MIN_TARGET_PRODUCTION = 5
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_TARGET_SHIPS = 30
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_DISTANCE = 24.0
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_ORBITING_MAX_ETA = 18.0
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_NEAREST_MIN_SHIPS = 40
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_SHIP_ADVANTAGE = 18
FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_RESERVE = 0
FOUR_PLAYER_STALLED_EXACT_MIN_STEP = 8
FOUR_PLAYER_STALLED_EXACT_MAX_STEP = 70
FOUR_PLAYER_STALLED_EXACT_SOURCE_PRODUCTION_MIN = 2
FOUR_PLAYER_STALLED_EXACT_MIN_PRODUCTION = 3
FOUR_PLAYER_STALLED_EXACT_MAX_TARGET_SHIPS = 14
FOUR_PLAYER_STALLED_EXACT_MAX_DISTANCE = 35.0
FOUR_PLAYER_STALLED_EXACT_RESERVE = 4
FOUR_PLAYER_STALLED_EXACT_MAX_AVG_ENEMY_LAUNCH = 18.0
ORBITING_BRIDGE_MAX_STEP = 20
ORBITING_BRIDGE_SOURCE_PRODUCTION_MAX = 2
ORBITING_BRIDGE_MIN_PRODUCTION = 5
ORBITING_BRIDGE_MAX_TARGET_SHIPS = 10
ORBITING_BRIDGE_MAX_ETA = 24.0
ORBITING_BRIDGE_RESERVE = 2
FOUR_PLAYER_LOW_THRESHOLD_STATIC_PRODUCTION_DEFICIT = 4
FOUR_PLAYER_LOW_THRESHOLD_STATIC_SOURCE_PRODUCTION_MAX = 2
FOUR_PLAYER_LOW_THRESHOLD_STATIC_MIN_SEND = 10
FOUR_PLAYER_LOW_THRESHOLD_STATIC_MIN_TARGET_PRODUCTION = 2
FOUR_PLAYER_LOW_THRESHOLD_STATIC_MAX_TARGET_SHIPS = 60
FOUR_PLAYER_LOW_THRESHOLD_STATIC_MAX_DISTANCE = 20.0
FOUR_PLAYER_EXACT_MAX_STEP = 12
FOUR_PLAYER_EXACT_MAX_SOURCE_SHIPS = 28
FOUR_PLAYER_EXACT_MIN_PRODUCTION = 4
FOUR_PLAYER_EXACT_MAX_TARGET_SHIPS = 16
FOUR_PLAYER_EXACT_MAX_DISTANCE = 38.0
MULTI_SOURCE_NEUTRAL_SWARM_MIN_STEP = 10
MULTI_SOURCE_NEUTRAL_SWARM_MIN_STEP_2P = 50
MULTI_SOURCE_NEUTRAL_SWARM_MIN_STEP_4P = 35
MULTI_SOURCE_NEUTRAL_SWARM_MAX_STEP = 150
MULTI_SOURCE_NEUTRAL_SWARM_MIN_MY_PLANETS = 2
MULTI_SOURCE_NEUTRAL_SWARM_MIN_PRODUCTION_2P = 4
MULTI_SOURCE_NEUTRAL_SWARM_MIN_PRODUCTION_4P = 3
MULTI_SOURCE_NEUTRAL_SWARM_MAX_TARGET_SHIPS_2P = 48
MULTI_SOURCE_NEUTRAL_SWARM_MAX_TARGET_SHIPS_4P = 42
MULTI_SOURCE_NEUTRAL_SWARM_MAX_DISTANCE_2P = 55.0
MULTI_SOURCE_NEUTRAL_SWARM_MAX_DISTANCE_4P = 48.0
MULTI_SOURCE_NEUTRAL_SWARM_MAX_ETA_2P = 30.0
MULTI_SOURCE_NEUTRAL_SWARM_MAX_ETA_4P = 24.0
MULTI_SOURCE_NEUTRAL_SWARM_MIN_SOURCE_SEND = 5
MULTI_SOURCE_NEUTRAL_SWARM_SOURCE_RESERVE_2P = 8
MULTI_SOURCE_NEUTRAL_SWARM_SOURCE_RESERVE_4P = 4
MULTI_SOURCE_NEUTRAL_SWARM_MAX_SOURCES = 3
MULTI_SOURCE_NEUTRAL_SWARM_ENEMY_REACTION_MARGIN = 2.0
SMALL_EXPANSION_MAX_STEP = 80
SMALL_EXPANSION_SOURCE_MAX_SHIPS = 32
SMALL_EXPANSION_MAX_TARGET_SHIPS = 12
SMALL_EXPANSION_MAX_DISTANCE = 35.0
SMALL_EXPANSION_MIN_SEND = 8
SMALL_EXPANSION_MARGIN = 2
SMALL_EXPANSION_RESERVE = 14
ADAPTIVE_RALLY_MIN_STEP = 100
ADAPTIVE_RALLY_MAX_STEP = 280
ADAPTIVE_RALLY_MIN_MY_PLANETS = 3
ADAPTIVE_RALLY_MIN_OPPONENT_LAUNCHES = 4
ADAPTIVE_RALLY_SIGNAL_THRESHOLD = 0.32
ADAPTIVE_RALLY_MAX_PRODUCTION_LEAD = -0.08
ADAPTIVE_RALLY_MAX_SHIP_LEAD = -0.10
ADAPTIVE_RALLY_PREDICTED_PRESSURE = 0.25
ADAPTIVE_RALLY_SOURCE_RESERVE = 14
ADAPTIVE_RALLY_MIN_SOURCE_SURPLUS = 22
ADAPTIVE_RALLY_MIN_SEND = 14
ADAPTIVE_RALLY_MAX_SEND = 42
FRONTIER_LOGISTICS_MIN_STEP = 55
FRONTIER_LOGISTICS_MAX_STEP = 360
FRONTIER_LOGISTICS_MIN_MY_PLANETS = 3
FRONTIER_LOGISTICS_SOURCE_RESERVE = 14
FRONTIER_LOGISTICS_MIN_SOURCE_SURPLUS = 18
FRONTIER_LOGISTICS_MAX_SEND = 48
FRONTIER_DEFENSE_MIN_SEND = 12
FRONTIER_DEFENSE_MARGIN = 6
FRONTIER_DEFENSE_WINDOW = 2.0
FRONTIER_DEFENSE_ETA_TOLERANCE = 1.0
FRONTIER_SUPPLY_MIN_STEP = 95
FRONTIER_SUPPLY_NEUTRAL_FRACTION_MAX = 0.20
FRONTIER_SUPPLY_FRONTIER_DISTANCE = 45.0
FRONTIER_SUPPLY_BACKLINE_MARGIN = 16.0
FRONTIER_SUPPLY_MIN_SEND = 14
FRONTIER_SUPPLY_TARGET_MIN_SHIPS = 24
FRONTIER_SUPPLY_TARGET_PRODUCTION_FACTOR = 7
FRONTIER_SUPPLY_FRIENDLY_ARRIVAL_WINDOW = 24.0
ECONOMY_FINISHER_MIN_STEP = 90
ECONOMY_FINISHER_MAX_STEP = 430
ECONOMY_FINISHER_MIN_PRODUCTION_RATIO = 1.35
ECONOMY_FINISHER_MIN_SHIP_RATIO = 1.08
ECONOMY_FINISHER_NEUTRAL_FRACTION_MAX = 0.12
ECONOMY_FINISHER_SOURCE_RESERVE = 10
ECONOMY_FINISHER_MIN_SPEND = 24
ECONOMY_FINISHER_MAX_MOVES = 4


def early_tempo_expansion_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """One safe early capture before the stronger static-half opening is ready."""

    if state.step > EARLY_TEMPO_MAX_STEP:
        return []
    if _observed_player_count(state) > 2:
        return []

    reserved_target_ids = _own_reserved_neutral_ids(state)
    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in reserved_target_ids
        and planet.id not in state.comet_planet_ids
        and planet.ships <= EARLY_TEMPO_TARGET_MAX_SHIPS
        and planet.production >= EARLY_TEMPO_MIN_PRODUCTION
    ]
    if not targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.ships < EARLY_TEMPO_SOURCE_MIN_SHIPS or source.ships > EARLY_TEMPO_SOURCE_MAX_SHIPS:
            continue
        for target in targets:
            ships = early_tempo_ships_required(target)
            if target.is_orbiting and not _early_orbiting_capture_is_safe(state, source, target, ships):
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=_early_tempo_reserve(source)):
                continue
            dist = distance(source.position, target.position)
            if dist > EARLY_TEMPO_MAX_DISTANCE:
                continue
            score = (target.production * 3.0 + 1.0) / max(1.0, ships + dist)
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def early_high_production_pressure_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Send immediate pressure into close elite neutrals when exact capture waits."""

    if state.step > EARLY_PRESSURE_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < EARLY_PRESSURE_SOURCE_PRODUCTION_MIN:
            continue
        if source.ships < EARLY_PRESSURE_SOURCE_MIN_SHIPS or source.ships > EARLY_PRESSURE_SOURCE_MAX_SHIPS:
            continue
        ships = min(source.ships, EARLY_PRESSURE_SEND)
        if ships > forecast.safe_spend_limit(source, reserve_margin=0):
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.production < EARLY_PRESSURE_TARGET_MIN_PRODUCTION:
                continue
            if target.ships <= ships or target.ships > EARLY_PRESSURE_TARGET_MAX_SHIPS:
                continue
            dist = distance(source.position, target.position)
            if dist > EARLY_PRESSURE_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if target.is_orbiting and eta > EARLY_PRESSURE_ORBITING_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 30.0 - target.ships * 0.8 - dist * 0.7
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def early_exact_bank_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Exact-capture the intended first neutral as soon as the bank reaches it."""

    if state.step > EARLY_EXACT_BANK_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []

    reserved_target_ids = _own_reserved_neutral_ids(state)
    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in reserved_target_ids
        and planet.id not in state.comet_planet_ids
        and not planet.is_orbiting
        and planet.production >= EARLY_EXACT_BANK_MIN_PRODUCTION
        and EARLY_EXACT_BANK_MIN_TARGET_SHIPS <= planet.ships <= EARLY_EXACT_BANK_MAX_TARGET_SHIPS
    ]
    if not targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > EARLY_EXACT_BANK_SOURCE_PRODUCTION_MAX:
            continue
        reachable = [target for target in targets if distance(source.position, target.position) <= EARLY_EXACT_BANK_MAX_DISTANCE]
        nearest = _closest_reachable(state, source, reachable)
        if nearest is None:
            continue
        target = _selective_value_static_target(state, source, nearest, reachable, source.ships)
        ships = int(target.ships) + 1
        if ships > source.ships:
            continue
        if source.ships > ships + EARLY_EXACT_BANK_SOURCE_EXTRA_MAX:
            continue
        if ships > forecast.safe_spend_limit(source, reserve_margin=EARLY_EXACT_BANK_RESERVE):
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        if launch_has_bad_blocker(state, source, target, ships):
            continue
        dist = distance(source.position, target.position)
        score = target.production * 18.0 - target.ships * 0.4 - dist * 0.35 + (2.0 if target.id == nearest.id else 0.0)
        if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
            best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def fast_productive_exact_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Very early exact capture for productive neutrals before half-send timing."""

    if state.step > FAST_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) > 2:
        return []
    enemy_has_launched = _enemy_has_launched(state)

    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in _own_reserved_neutral_ids(state)
        and planet.id not in state.comet_planet_ids
        and planet.ships <= FAST_EXACT_MAX_TARGET_SHIPS
        and planet.production >= FAST_EXACT_MIN_PRODUCTION
    ]
    if not targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.ships > FAST_EXACT_MAX_SOURCE_SHIPS:
            continue
        for target in targets:
            unsignaled = state.step < FAST_EXACT_REQUIRE_ENEMY_LAUNCH_BEFORE_STEP and not enemy_has_launched
            ships = target.ships + 1
            reserve = (
                FAST_EXACT_UNSIGNALED_RESERVE
                if unsignaled and _is_unsignaled_fast_exact_candidate(source, target)
                else FAST_EXACT_RESERVE
            )
            if unsignaled and reserve != FAST_EXACT_UNSIGNALED_RESERVE:
                continue
            if ships + reserve > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=reserve):
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            dist = distance(source.position, target.position)
            max_distance = FAST_EXACT_UNSIGNALED_MAX_DISTANCE if unsignaled else FAST_EXACT_MAX_DISTANCE
            if dist > max_distance:
                continue
            if target.is_orbiting and not _early_orbiting_capture_is_safe(
                state,
                source,
                target,
                ships,
                max_eta=FAST_EXACT_ORBITING_MAX_ETA,
            ):
                continue
            score = (target.production * 5.0) / max(1.0, ships + dist)
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def elite_orbiting_exact_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Exact-capture close production-5 orbiting neutrals once the bank reaches them."""

    if state.step > ELITE_ORBITING_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []

    reserved_target_ids = _own_reserved_neutral_ids(state)
    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > ELITE_ORBITING_EXACT_SOURCE_PRODUCTION_MAX:
            continue
        for target in state.neutral_planets:
            if target.id in reserved_target_ids or target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < ELITE_ORBITING_EXACT_MIN_TARGET_PRODUCTION:
                continue
            if not (ELITE_ORBITING_EXACT_MIN_TARGET_SHIPS <= target.ships <= ELITE_ORBITING_EXACT_MAX_TARGET_SHIPS):
                continue
            ships = int(target.ships) + 1
            if ships + ELITE_ORBITING_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=ELITE_ORBITING_EXACT_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > ELITE_ORBITING_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > ELITE_ORBITING_EXACT_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 28.0 - target.ships * 0.35 - eta * 2.0 - dist * 0.2
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def two_player_orbiting_bridge_exact_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Bridge through medium production-2 orbiting neutrals when static is a sink."""

    if state.step > TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []
    if _max_enemy_owned_production(state) < (
        _owned_production(state, state.player) + TWO_PLAYER_ORBITING_BRIDGE_EXACT_PRODUCTION_DEFICIT
    ):
        return []

    forecast = forecast or CombatForecast(state, horizon=90)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    static_targets = static_expansion_targets(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > TWO_PLAYER_ORBITING_BRIDGE_EXACT_SOURCE_PRODUCTION_MAX:
            continue
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=TWO_PLAYER_ORBITING_BRIDGE_EXACT_RESERVE,
        )
        if safe_limit <= 0:
            continue
        nearest_static = _closest_reachable(state, source, static_targets)
        for target in state.neutral_planets:
            if target.id in reserved_target_ids or target.id in state.comet_planet_ids:
                continue
            if _own_fleet_appears_aimed_at_orbiting_target(state, target):
                continue
            if not target.is_orbiting:
                continue
            if target.production < TWO_PLAYER_ORBITING_BRIDGE_EXACT_MIN_PRODUCTION:
                continue
            if not (
                TWO_PLAYER_ORBITING_BRIDGE_EXACT_MIN_TARGET_SHIPS
                <= target.ships
                <= TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_TARGET_SHIPS
            ):
                continue
            ships = int(target.ships) + 1
            if ships > safe_limit:
                continue
            if not _two_player_orbiting_bridge_should_override_static(source, nearest_static, target, ships):
                continue
            dist = distance(source.position, target.position)
            if dist > TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > TWO_PLAYER_ORBITING_BRIDGE_EXACT_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 18.0 - ships * 0.35 - eta * 1.3 - dist * 0.18
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def two_player_orbiting_value_exact_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Prefer productive moving neutrals when static edge targets are lower value."""

    if state.step < TWO_PLAYER_ORBITING_VALUE_EXACT_MIN_STEP or state.step > TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    static_targets = static_expansion_targets(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=TWO_PLAYER_ORBITING_VALUE_EXACT_RESERVE,
        )
        if safe_limit <= 0:
            continue
        nearest_static = _closest_reachable(state, source, static_targets)
        for target in state.neutral_planets:
            if target.id in reserved_target_ids or target.id in state.comet_planet_ids:
                continue
            if _own_fleet_appears_aimed_at_orbiting_target(state, target):
                continue
            if not target.is_orbiting:
                continue
            if target.production < TWO_PLAYER_ORBITING_VALUE_EXACT_MIN_PRODUCTION:
                continue
            if target.ships > TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_TARGET_SHIPS:
                continue
            ships = forecast.capture_ships_required(source, target, minimum=1)
            if ships > safe_limit:
                continue
            dist = distance(source.position, target.position)
            if dist > TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > TWO_PLAYER_ORBITING_VALUE_EXACT_MAX_ETA:
                continue
            if not _two_player_orbiting_value_should_override_static(state, source, nearest_static, target, ships, eta):
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = _two_player_orbiting_value_score(state, source, target, ships, eta)
            score += max(0.0, min(60.0, _nearest_enemy_distance(state, target)) - 24.0) * 0.08
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def two_player_close_orbiting_pressure_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Fast overfill into close productive orbiting neutrals from rich starts."""

    if state.step > TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < TWO_PLAYER_CLOSE_ORBITING_PRESSURE_SOURCE_PRODUCTION_MIN:
            continue
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=TWO_PLAYER_CLOSE_ORBITING_PRESSURE_RESERVE,
        )
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MIN_PRODUCTION:
                continue
            if target.ships > TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_TARGET_SHIPS:
                continue
            ships = max(TWO_PLAYER_CLOSE_ORBITING_PRESSURE_SEND, int(target.ships) + 1)
            if ships > safe_limit:
                continue
            dist = distance(source.position, target.position)
            if dist > TWO_PLAYER_CLOSE_ORBITING_PRESSURE_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            score = target.production * 20.0 - eta * 1.5 - dist * 0.25 - target.ships
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def two_player_public_expansion_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Public-bot-style 2p expansion for rich starts behind a static gateway."""

    if not _two_player_public_expansion_enabled(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    moves: list[list[float | int]] = []
    exhausted_source_ids: set[int] = set()
    en_route_by_target = _public_expansion_en_route_by_target(state)
    remaining_by_source = {
        source.id: forecast.safe_spend_limit(source, reserve_margin=0)
        for source in state.my_planets
    }

    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, planet.id)):
        if len(moves) >= TWO_PLAYER_PUBLIC_EXPANSION_MAX_MOVES:
            break
        if source.id in exhausted_source_ids:
            continue
        available = remaining_by_source.get(source.id, 0)
        if available < TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND:
            continue

        plan = _public_expansion_single_source_plan(
            state,
            source,
            available,
            en_route_by_target,
        )
        if plan is None:
            plan = _public_expansion_coop_plan(
                state,
                source,
                remaining_by_source,
                exhausted_source_ids,
                en_route_by_target,
            )
        if plan is None:
            continue

        for plan_source, angle, ships, target_id in plan:
            if len(moves) >= TWO_PLAYER_PUBLIC_EXPANSION_MAX_MOVES:
                break
            if ships <= 0 or ships > remaining_by_source.get(plan_source.id, 0):
                continue
            moves.append([plan_source.id, angle, int(ships)])
            remaining_by_source[plan_source.id] = remaining_by_source.get(plan_source.id, 0) - ships
            exhausted_source_ids.add(plan_source.id)
            en_route_by_target[target_id] = en_route_by_target.get(target_id, 0) + ships

    return moves


def two_player_close_static_sink_pressure_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Start staged pressure earlier into close static blockers from rich starts."""

    if state.step > TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_SOURCE_PRODUCTION_MIN:
            continue
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_RESERVE,
        )
        if safe_limit <= 0:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.is_orbiting:
                continue
            if target.production > TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_TARGET_PRODUCTION_MAX:
                continue
            if not (
                TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MIN_TARGET_SHIPS
                <= target.ships
                <= TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_TARGET_SHIPS
            ):
                continue
            dist = distance(source.position, target.position)
            if dist > TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_MAX_DISTANCE:
                continue
            ships = _two_player_static_sink_pressure_ships(state, forecast, source, target, safe_limit)
            if ships <= 0:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            score = source.production * 8.0 - target.production * 2.0 - eta - dist * 0.2
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def two_player_static_gateway_staging_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Use captured low-production gateways to reach valuable static planets."""

    if state.step < TWO_PLAYER_STATIC_GATEWAY_MIN_STEP or state.step > TWO_PLAYER_STATIC_GATEWAY_MAX_STEP:
        return []
    if _observed_player_count(state) != 2:
        return []

    forecast = forecast or CombatForecast(state, horizon=90)
    capture = _two_player_static_gateway_capture_move(state, forecast)
    if capture:
        return capture
    return _two_player_static_gateway_reinforcement_move(state, forecast)


def _two_player_static_sink_pressure_ships(
    state: GameState,
    forecast: CombatForecast,
    source: Planet,
    target: Planet,
    safe_limit: int,
) -> int:
    finish = forecast.capture_ships_required(source, target, minimum=1)
    if finish <= 0:
        return 0
    if finish <= TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_FINISH_MAX:
        return finish if finish <= safe_limit else 0
    chunk = min(TWO_PLAYER_CLOSE_STATIC_SINK_PRESSURE_CHUNK, finish)
    if chunk <= safe_limit and chunk <= source.ships:
        return chunk
    return 0


def _two_player_static_gateway_capture_move(
    state: GameState,
    forecast: CombatForecast,
) -> list[list[float | int]]:
    best: tuple[float, Planet, Planet, int, float] | None = None
    for gateway in _two_player_static_gateways(state):
        safe_limit = forecast.safe_spend_limit(gateway, reserve_margin=0)
        if safe_limit <= 0:
            continue
        for target in _two_player_gateway_targets(state, gateway):
            ships = forecast.capture_ships_required(gateway, target, minimum=1)
            if ships <= 0 or ships > safe_limit:
                continue
            angle = safe_intercept_angle(gateway, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, gateway, target, ships):
                continue
            if launch_has_bad_blocker(state, gateway, target, ships):
                continue
            score = _two_player_gateway_target_score(gateway, target, ships)
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, gateway, target, ships, angle)
    if best is None:
        return []
    _score, gateway, _target, ships, angle = best
    return [[gateway.id, angle, int(ships)]]


def _two_player_static_gateway_reinforcement_move(
    state: GameState,
    forecast: CombatForecast,
) -> list[list[float | int]]:
    best: tuple[float, Planet, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < TWO_PLAYER_STATIC_GATEWAY_SOURCE_PRODUCTION_MIN:
            continue
        safe_limit = forecast.safe_spend_limit(source, reserve_margin=0)
        if safe_limit < TWO_PLAYER_STATIC_GATEWAY_STAGE_CHUNK:
            continue
        for gateway in _two_player_static_gateways(state):
            if gateway.id == source.id:
                continue
            if distance(source.position, gateway.position) > TWO_PLAYER_STATIC_GATEWAY_HOME_DISTANCE:
                continue
            if gateway.ships + _own_incoming_ships(forecast, gateway.id, state.player) >= TWO_PLAYER_STATIC_GATEWAY_READY_SHIPS:
                continue
            target = _best_two_player_gateway_target(state, gateway)
            if target is None:
                continue
            angle = angle_between(source.position, gateway.position)
            if not angle_reaches_target(source, gateway, angle):
                continue
            ships = min(TWO_PLAYER_STATIC_GATEWAY_STAGE_CHUNK, safe_limit)
            score = _two_player_gateway_target_score(gateway, target, int(target.ships) + 1)
            score += max(0.0, TWO_PLAYER_STATIC_GATEWAY_READY_SHIPS - gateway.ships) * 0.05
            if best is None or score > best[0] or (score == best[0] and gateway.id < best[2].id):
                best = (score, source, gateway, target, ships, angle)
    if best is None:
        return []
    _score, source, _gateway, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def _two_player_static_gateways(state: GameState) -> list[Planet]:
    return [
        planet
        for planet in state.my_planets
        if not planet.is_orbiting
        and planet.production <= TWO_PLAYER_STATIC_GATEWAY_PRODUCTION_MAX
    ]


def _two_player_gateway_targets(state: GameState, gateway: Planet) -> list[Planet]:
    return [
        target
        for target in state.planets
        if target.owner != state.player
        and target.id not in state.comet_planet_ids
        and not target.is_orbiting
        and target.production >= TWO_PLAYER_STATIC_GATEWAY_TARGET_MIN_PRODUCTION
        and distance(gateway.position, target.position) <= TWO_PLAYER_STATIC_GATEWAY_TARGET_MAX_DISTANCE
    ]


def _best_two_player_gateway_target(state: GameState, gateway: Planet) -> Planet | None:
    targets = _two_player_gateway_targets(state, gateway)
    if not targets:
        return None
    return max(
        targets,
        key=lambda target: (
            _two_player_gateway_target_score(gateway, target, int(target.ships) + 1),
            -target.id,
        ),
    )


def _two_player_gateway_target_score(gateway: Planet, target: Planet, ships: int) -> float:
    dist = distance(gateway.position, target.position)
    eta = dist / max(0.1, fleet_speed(max(1, ships)))
    return target.production * 28.0 - target.ships * 0.45 - dist * 0.55 - eta


def _own_incoming_ships(forecast: CombatForecast, planet_id: int, player: int) -> int:
    return sum(arrival.ships for arrival in forecast.arrivals_for(planet_id) if arrival.owner == player)


def _two_player_public_expansion_enabled(state: GameState) -> bool:
    if state.step < TWO_PLAYER_PUBLIC_EXPANSION_MIN_STEP or state.step > TWO_PLAYER_PUBLIC_EXPANSION_MAX_STEP:
        return False
    if _observed_player_count(state) != 2:
        return False
    if any(fleet.owner == state.player for fleet in state.fleets):
        return False
    rich_sources = [
        source
        for source in state.my_planets
        if source.production >= TWO_PLAYER_PUBLIC_EXPANSION_SOURCE_PRODUCTION_MIN
    ]
    if not rich_sources:
        return False
    for source in rich_sources:
        for planet in state.planets:
            if planet.id == source.id or planet.is_orbiting:
                continue
            if planet.production > TWO_PLAYER_PUBLIC_EXPANSION_GATEWAY_PRODUCTION_MAX:
                continue
            if distance(source.position, planet.position) <= TWO_PLAYER_PUBLIC_EXPANSION_GATEWAY_DISTANCE:
                return True
    return False


def _public_expansion_single_source_plan(
    state: GameState,
    source: Planet,
    available: int,
    en_route_by_target: dict[int, int],
) -> list[tuple[Planet, float, int, int]] | None:
    for target in _public_expansion_ranked_targets(state, source):
        required = _public_expansion_base_ships(state, target, en_route_by_target)
        if required <= 0 or required > available:
            continue
        move = _public_expansion_move_for_target(state, source, target, required, available)
        if move is None:
            continue
        angle, ships = move
        return [(source, angle, ships, target.id)]
    return None


def _public_expansion_coop_plan(
    state: GameState,
    lead_source: Planet,
    remaining_by_source: dict[int, int],
    exhausted_source_ids: set[int],
    en_route_by_target: dict[int, int],
) -> list[tuple[Planet, float, int, int]] | None:
    if len(state.my_planets) <= 1:
        return None
    lead_available = remaining_by_source.get(lead_source.id, 0)
    if lead_available < TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND:
        return None

    for target in _public_expansion_ranked_targets(state, lead_source):
        if target.ships < TWO_PLAYER_PUBLIC_EXPANSION_COOP_MIN_TARGET_SHIPS:
            continue
        required = _public_expansion_base_ships(state, target, en_route_by_target)
        if required <= lead_available:
            continue
        candidate_sources = [
            source
            for source in sorted(state.my_planets, key=lambda planet: (distance(planet.position, target.position), planet.id))
            if source.id not in exhausted_source_ids
            and remaining_by_source.get(source.id, 0) >= TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND
        ]
        if lead_source not in candidate_sources:
            candidate_sources.insert(0, lead_source)
        candidate_sources = candidate_sources[:TWO_PLAYER_PUBLIC_EXPANSION_COOP_SOURCE_CAP]

        planned: list[tuple[Planet, float, int, int]] = []
        remainder = required
        for source in candidate_sources:
            available = remaining_by_source.get(source.id, 0)
            ships = min(available, remainder)
            if ships > 0:
                ships = min(available, max(ships, TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND))
            if ships <= 0:
                continue
            move = _public_expansion_move_for_target(state, source, target, ships, available)
            if move is None:
                continue
            angle, actual_ships = move
            planned.append((source, angle, actual_ships, target.id))
            remainder -= actual_ships
            if remainder <= 0:
                return planned
    return None


def _public_expansion_ranked_targets(state: GameState, source: Planet) -> list[Planet]:
    targets = [
        target
        for target in state.planets
        if target.owner != state.player and target.id not in state.comet_planet_ids
        and target.owner == -1
        and target.is_orbiting
        and target.production >= 3
        and target.ships <= 5
    ]
    return sorted(
        targets,
        key=lambda target: (_public_expansion_target_score(state, source, target), -target.id),
        reverse=True,
    )


def _public_expansion_target_score(state: GameState, source: Planet, target: Planet) -> float:
    required = max(TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND, int(target.ships) + 1)
    speed = max(0.1, fleet_speed(required))
    dist = distance(source.position, target.position)
    eta = dist / speed
    remaining_turns = max(1.0, 500.0 - state.step - eta)
    production_value = target.production * remaining_turns / (required + eta * 0.65 + dist * 0.08 + 1.0)
    enemy_bonus = 18.0 * target.production if target.owner not in (-1, state.player) else 0.0
    moving_bonus = 7.0 if target.is_orbiting and target.production >= 3 else 0.0
    static_gateway_penalty = 10.0 if not target.is_orbiting and target.production <= 1 and target.ships >= 20 else 0.0
    safety_bonus = max(0.0, min(70.0, _nearest_enemy_distance(state, target)) - 28.0) * 0.10
    return production_value + enemy_bonus + moving_bonus + safety_bonus - static_gateway_penalty


def _public_expansion_base_ships(
    state: GameState,
    target: Planet,
    en_route_by_target: dict[int, int],
) -> int:
    needed = int(target.ships) + 1
    if target.owner not in (-1, state.player):
        needed += 3 * int(target.production)
    en_route = en_route_by_target.get(target.id, 0)
    if len(state.my_planets) < len(state.planets) * 0.75 and en_route >= needed:
        return 0
    return max(TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND, needed - en_route)


def _public_expansion_move_for_target(
    state: GameState,
    source: Planet,
    target: Planet,
    base_ships: int,
    available: int,
) -> tuple[float, int] | None:
    ships = min(max(TWO_PLAYER_PUBLIC_EXPANSION_MIN_SEND, int(base_ships)), int(available))
    if ships <= 0:
        return None
    for _ in range(5):
        intercept = _public_style_intercept(state, source, target, ships)
        if intercept is None:
            return None
        angle, arrival_tick = intercept
        if target.owner not in (-1, state.player):
            updated = max(base_ships, int(target.ships) + 1 + int(math.ceil(arrival_tick * target.production)))
            if updated > available:
                return None
            if updated == ships:
                break
            ships = updated
            continue
        break
    intercept = _public_style_intercept(state, source, target, ships)
    if intercept is None:
        return None
    angle, _arrival_tick = intercept
    return angle, ships


def _public_style_intercept(
    state: GameState,
    source: Planet,
    target: Planet,
    ships: int,
) -> tuple[float, int] | None:
    speed = max(0.1, fleet_speed(ships))
    if target.is_orbiting and abs(state.angular_velocity) > 1e-9:
        for tick in range(1, TWO_PLAYER_PUBLIC_EXPANSION_MAX_TARGET_TICKS + 1):
            target_position = rotate_around_center(target.position, state.angular_velocity * tick)
            dx = target_position[0] - source.x
            dy = target_position[1] - source.y
            target_distance = math.hypot(dx, dy) - source.radius
            if abs(speed * tick - target_distance) > target.radius:
                continue
            angle = math.atan2(dy, dx)
            if _public_style_angle_hits_sun(source, speed, angle):
                continue
            if _public_style_first_hit(state, source, angle, ships, max_ticks=tick + 2) != target.id:
                continue
            return angle, tick
        return None

    angle = angle_between(source.position, target.position)
    if _public_style_angle_hits_sun(source, speed, angle):
        return None
    hit = _public_style_first_hit(state, source, angle, ships)
    if hit != target.id:
        return None
    eta = distance(source.position, target.position) / speed
    return angle, max(1, int(math.floor(eta)))


def _public_expansion_en_route_by_target(state: GameState) -> dict[int, int]:
    en_route: dict[int, int] = {}
    for fleet in state.fleets:
        if fleet.owner != state.player:
            continue
        source = Planet(
            id=fleet.from_planet_id,
            owner=state.player,
            x=fleet.x,
            y=fleet.y,
            radius=0.1,
            ships=fleet.ships,
            production=0,
        )
        target_id = _public_style_first_hit(state, source, fleet.angle, fleet.ships)
        if target_id is None:
            continue
        target = state.planets_by_id.get(target_id)
        if target is None or target.owner == state.player:
            continue
        en_route[target_id] = en_route.get(target_id, 0) + int(fleet.ships)
    return en_route


def _public_style_angle_hits_sun(source: Planet, speed: float, angle: float) -> bool:
    previous = source.position
    for tick in range(1, TWO_PLAYER_PUBLIC_EXPANSION_MAX_TARGET_TICKS + 1):
        current = (
            source.x + math.cos(angle) * speed * tick,
            source.y + math.sin(angle) * speed * tick,
        )
        if _segment_hits_circle(previous, current, CENTER, SUN_RADIUS):
            return True
        previous = current
    return False


def _public_style_first_hit(
    state: GameState,
    source: Planet,
    angle: float,
    ships: int,
    max_ticks: int | None = None,
) -> int | None:
    speed = max(0.1, fleet_speed(ships))
    limit = max(1, min(max_ticks or TWO_PLAYER_PUBLIC_EXPANSION_MAX_TARGET_TICKS, TWO_PLAYER_PUBLIC_EXPANSION_MAX_TARGET_TICKS))
    previous = source.position
    board_distance = ray_board_exit_distance(source.position, angle)
    travelled = 0.0
    for tick in range(1, limit + 1):
        travelled = speed * tick
        current = (
            source.x + math.cos(angle) * travelled,
            source.y + math.sin(angle) * travelled,
        )
        if travelled > board_distance:
            return None
        if _segment_hits_circle(previous, current, CENTER, SUN_RADIUS):
            return None
        hits: list[tuple[float, int]] = []
        for planet in state.planets:
            if planet.id == source.id:
                continue
            position = planet.position
            if planet.is_orbiting and abs(state.angular_velocity) > 1e-9:
                position = rotate_around_center(planet.position, state.angular_velocity * tick)
            if _segment_hits_circle(previous, current, position, planet.radius):
                hits.append((distance(previous, position), planet.id))
        if hits:
            return min(hits)[1]
        previous = current
    return None


def _segment_hits_circle(
    start: tuple[float, float],
    end: tuple[float, float],
    center: tuple[float, float],
    radius: float,
) -> bool:
    sx, sy = start
    ex, ey = end
    cx, cy = center
    dx = ex - sx
    dy = ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return distance(start, center) <= radius
    t = ((cx - sx) * dx + (cy - sy) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    closest = (sx + t * dx, sy + t * dy)
    return distance(closest, center) <= radius


def four_player_fast_productive_exact_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """4p port of the 2p fast exact opener for small productive neutrals."""

    if state.step > FOUR_PLAYER_FAST_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    enemy_has_launched = _enemy_has_launched(state)
    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.ships > FOUR_PLAYER_FAST_EXACT_MAX_SOURCE_SHIPS:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.production < FOUR_PLAYER_FAST_EXACT_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_FAST_EXACT_MAX_TARGET_SHIPS:
                continue
            if (
                not enemy_has_launched
                and (
                    target.production < FOUR_PLAYER_FAST_EXACT_UNSIGNALED_MIN_PRODUCTION
                    or target.ships > FOUR_PLAYER_FAST_EXACT_UNSIGNALED_MAX_TARGET_SHIPS
                    or source.production > FOUR_PLAYER_FAST_EXACT_UNSIGNALED_SOURCE_PRODUCTION_MAX
                )
            ):
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_FAST_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_FAST_EXACT_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_FAST_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if target.is_orbiting and eta > FOUR_PLAYER_FAST_EXACT_ORBITING_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 22.0 - target.ships * 0.55 - eta * 0.8 - dist * 0.12
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_exact_bank_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """4p exact-bank opener: launch when the first productive static is affordable."""

    if state.step > FOUR_PLAYER_EXACT_BANK_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    static_targets = static_expansion_targets(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_EXACT_BANK_SOURCE_PRODUCTION_MAX:
            continue
        reachable = [
            target
            for target in static_targets
            if target.owner == -1
            and target.id not in state.comet_planet_ids
            and target.production >= FOUR_PLAYER_EXACT_BANK_MIN_PRODUCTION
            and FOUR_PLAYER_EXACT_BANK_MIN_TARGET_SHIPS <= target.ships <= FOUR_PLAYER_EXACT_BANK_MAX_TARGET_SHIPS
            and distance(source.position, target.position) <= FOUR_PLAYER_EXACT_BANK_MAX_DISTANCE
        ]
        nearest = _closest_reachable(state, source, reachable)
        if nearest is None:
            continue
        target = _selective_value_static_target(state, source, nearest, reachable, source.ships)
        ships = int(target.ships) + 1
        if ships > source.ships:
            continue
        if source.ships > ships + FOUR_PLAYER_EXACT_BANK_SOURCE_EXTRA_MAX:
            continue
        if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_EXACT_BANK_RESERVE):
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        if launch_has_bad_blocker(state, source, target, ships):
            continue
        dist = distance(source.position, target.position)
        score = target.production * 18.0 - target.ships * 0.45 - dist * 0.3 + (2.0 if target.id == nearest.id else 0.0)
        if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
            best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_high_source_exact_bank_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """4p exact-bank opener for strong starts facing a close 20+ ship neutral."""

    if state.step > FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_SOURCE_PRODUCTION_MIN:
            continue
        for target in static_expansion_targets(state):
            if target.owner != -1:
                continue
            if target.id in state.comet_planet_ids:
                continue
            if target.production < FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MIN_PRODUCTION:
                continue
            if not (
                FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MIN_TARGET_SHIPS
                <= target.ships
                <= FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_TARGET_SHIPS
            ):
                continue
            ships = int(target.ships) + 1
            if ships > source.ships:
                continue
            if source.ships > ships + FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_SOURCE_EXTRA_MAX:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_HIGH_SOURCE_EXACT_BANK_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 20.0 + source.production * 2.0 - target.ships * 0.35 - dist * 0.55
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_high_source_close_orbiting_probe_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Fast exact opener from production-5 starts to close cheap orbiting neutrals."""

    if state.step > FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=70)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_SOURCE_PRODUCTION_MIN:
            continue
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_RESERVE,
        )
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships > safe_limit:
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > FOUR_PLAYER_HIGH_SOURCE_CLOSE_ORBITING_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 14.0 - target.ships * 0.35 - eta * 1.2 - dist * 0.3
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_reactive_high_source_exact_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Exact-capture big early neutrals after opponents reveal that opening."""

    if state.step > FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []
    if not _opponent_exact_high_garrison_opening_signal(profiler):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_SOURCE_PRODUCTION_MIN:
            continue
        for target in static_expansion_targets(state):
            if target.owner != -1:
                continue
            if target.id in state.comet_planet_ids:
                continue
            if target.production < FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MIN_PRODUCTION:
                continue
            if not (
                FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MIN_TARGET_SHIPS
                <= target.ships
                <= FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_TARGET_SHIPS
            ):
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_REACTIVE_HIGH_SOURCE_EXACT_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 24.0 + source.production * 1.5 - target.ships * 0.35 - dist * 0.55
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_productive_exact_response_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Mirror fast productive exact expanders after their profile is visible."""

    if state.step > FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if not _opponent_productive_exact_expansion_signal(profiler):
        return []

    forecast = forecast or CombatForecast(state, horizon=95)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    targets = [
        target
        for target in state.neutral_planets
        if target.id not in reserved_target_ids
        and target.id not in state.comet_planet_ids
        and target.production >= FOUR_PLAYER_PRODUCTIVE_RESPONSE_MIN_PRODUCTION
        and target.ships <= FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_TARGET_SHIPS
    ]
    if not targets:
        return []

    moves: list[list[float | int]] = []
    reserved_this_turn: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, -planet.production, planet.id)):
        available = [target for target in targets if target.id not in reserved_this_turn]
        best = _best_productive_exact_response_target(state, forecast, source, available)
        if best is None:
            continue
        _score, target, ships, angle = best
        moves.append([source.id, angle, int(ships)])
        reserved_this_turn.add(target.id)

    return moves


def four_player_profiled_exact_neutral_swarm_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Profile-gated 4p exact neutral expansion against fast exact swarms."""

    if state.step > FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if not _opponent_profiled_exact_swarm_signal(profiler):
        return []

    forecast = forecast or CombatForecast(state, horizon=100)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    targets = [
        target
        for target in state.neutral_planets
        if target.id not in reserved_target_ids
        and target.id not in state.comet_planet_ids
        and target.production >= FOUR_PLAYER_PROFILED_EXACT_SWARM_MIN_PRODUCTION
        and target.ships <= FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_TARGET_SHIPS
    ]
    if not targets:
        return []

    moves: list[list[float | int]] = []
    reserved_this_turn: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, -planet.production, planet.id)):
        available_targets = [target for target in targets if target.id not in reserved_this_turn]
        best = _best_profiled_exact_swarm_target(state, forecast, source, available_targets)
        if best is None:
            continue
        _score, target, ships, angle = best
        moves.append([source.id, angle, int(ships)])
        reserved_this_turn.add(target.id)

    return moves


def _opponent_profiled_exact_swarm_signal(profiler: Any | None) -> bool:
    if profiler is None:
        return False
    neutral_launches = 0
    capture_sized = 0
    ships = 0
    launches = 0
    orbiting_launches = 0
    first_neutral_ok = False
    for profile in getattr(profiler, "profiles", {}).values():
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is not None and first_neutral <= 8:
            first_neutral_ok = True
        neutral_launches += int(getattr(profile, "launches_toward_neutral", 0))
        capture_sized += int(getattr(profile, "capture_sized_neutral_launches", 0))
        ships += int(getattr(profile, "ships_launched", 0))
        launches += int(getattr(profile, "launches", 0))
        orbiting_launches += int(getattr(profile, "launches_toward_orbiting_neutral", 0))
    if not first_neutral_ok:
        return False
    if neutral_launches < FOUR_PLAYER_PROFILED_EXACT_SWARM_MIN_ENEMY_NEUTRAL_LAUNCHES:
        return False
    if launches <= 0 or ships / launches > FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_AVG_LAUNCH:
        return False
    if capture_sized / max(1, neutral_launches) < 0.55:
        return False
    return True if orbiting_launches > 0 else neutral_launches >= 5


def _best_profiled_exact_swarm_target(
    state: GameState,
    forecast: CombatForecast,
    source: Planet,
    targets: list[Planet],
) -> tuple[float, Planet, int, float] | None:
    best: tuple[float, Planet, int, float] | None = None
    safe_limit = forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_PROFILED_EXACT_SWARM_RESERVE)
    for target in targets:
        ships = int(target.ships) + 1
        if forecast.capture_ships_required(source, target, minimum=1) > ships:
            continue
        if ships > safe_limit:
            continue
        dist = distance(source.position, target.position)
        if dist > FOUR_PLAYER_PROFILED_EXACT_SWARM_MAX_DISTANCE:
            continue
        eta = dist / max(0.1, fleet_speed(ships))
        if target.is_orbiting and eta > FOUR_PLAYER_PROFILED_EXACT_SWARM_ORBITING_MAX_ETA:
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        if launch_has_bad_blocker(state, source, target, ships):
            continue
        remaining_turns = max(1.0, 500.0 - state.step - eta)
        orbiting_bonus = 1.35 if target.is_orbiting else 1.0
        low_bank_bonus = max(0.0, 16.0 - target.ships) * 0.18
        score = orbiting_bonus * target.production * remaining_turns / (ships + eta * 0.35 + 1.0)
        score += low_bank_bonus - dist * 0.025
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target, ships, angle)
    return best


def four_player_orbiting_swarm_exact_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Exact-capture orbiting neutrals after opponents reveal that swarm plan."""

    if state.step > FOUR_PLAYER_ORBITING_SWARM_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if not _opponent_orbiting_exact_swarm_signal(profiler):
        return []

    forecast = forecast or CombatForecast(state, horizon=95)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    static_targets = static_expansion_targets(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_ORBITING_SWARM_SOURCE_PRODUCTION_MAX:
            continue
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=FOUR_PLAYER_ORBITING_SWARM_RESERVE,
        )
        if safe_limit <= 0:
            continue
        nearest_static = _closest_reachable(state, source, static_targets)
        for target in state.neutral_planets:
            if target.id in reserved_target_ids:
                continue
            if target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_ORBITING_SWARM_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_ORBITING_SWARM_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if forecast.capture_ships_required(source, target, minimum=1) > ships:
                continue
            if ships > safe_limit:
                continue
            if not _orbiting_swarm_should_override_static(source, nearest_static, target, ships):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_ORBITING_SWARM_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > FOUR_PLAYER_ORBITING_SWARM_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue

            cheap_bonus = 7.0 if target.ships <= 10 else 0.0
            score = target.production * 18.0 + cheap_bonus - ships * 0.42 - eta * 1.25 - dist * 0.12
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_static_sink_orbiting_bridge_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Exact-capture cheap orbiting neutrals instead of feeding huge static sinks."""

    if state.step > FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []

    forecast = forecast or CombatForecast(state, horizon=85)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    static_targets = static_expansion_targets(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        safe_limit = forecast.safe_spend_limit(
            source,
            reserve_margin=FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_RESERVE,
        )
        if safe_limit <= 0:
            continue
        nearest_static = _closest_reachable(state, source, static_targets)
        if not _four_player_static_sink_is_bad_enough(nearest_static):
            continue
        for target in state.neutral_planets:
            if target.id in reserved_target_ids or target.id in state.comet_planet_ids:
                continue
            if _own_fleet_appears_aimed_at_orbiting_target(state, target):
                continue
            if not target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MIN_PRODUCTION:
                continue
            if target.production == 2 and target.ships > 10:
                continue
            if target.ships > FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships > safe_limit:
                continue
            assert nearest_static is not None
            if nearest_static.ships <= ships + FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_BAD_STATIC_MARGIN:
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 14.0 + max(0.0, 12.0 - target.ships) - ships * 0.25 - eta - dist * 0.12
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_exact_opening_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Early 4p exact capture of low-garrison productive neutrals.

    Public strong-agent replays show much faster 4p first useful captures than
    our static-half opener. Keep this narrow: one exact capture, before the
    half-send threshold, only when the neutral can actually be taken now.
    """

    if state.step > FOUR_PLAYER_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if not _enemy_has_launched(state):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in state.comet_planet_ids
        and not planet.is_orbiting
        and planet.production >= FOUR_PLAYER_EXACT_MIN_PRODUCTION
        and planet.ships <= FOUR_PLAYER_EXACT_MAX_TARGET_SHIPS
    ]
    if not targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.ships > FOUR_PLAYER_EXACT_MAX_SOURCE_SHIPS:
            continue
        for target in targets:
            ships = int(target.ships) + 1
            if ships > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=0):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_EXACT_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            score = target.production * 8.0 - target.ships * 0.45 - dist * 0.12 + (1.5 if not target.is_orbiting else 0.0)
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_low_source_exact_opening_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Immediate 4p exact capture from weak low-production starts.

    Some 4p maps start us on a production-1 orbiting planet with a nearby static
    production-3 neutral that can be captured with the initial garrison. Waiting
    for the static-half threshold loses roughly thirty turns on those maps.
    """

    if state.step > FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_LOW_SOURCE_EXACT_SOURCE_PRODUCTION_MAX:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_LOW_SOURCE_EXACT_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_LOW_SOURCE_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_LOW_SOURCE_EXACT_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_LOW_SOURCE_EXACT_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            if launch_has_moving_blocker_before_target(state, source, target, ships):
                continue
            score = target.production * 20.0 - target.ships * 0.4 - dist
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_low_source_orbiting_exact_opening_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Exact-capture close moving neutrals from production-1 4p starts."""

    if state.step > FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_SOURCE_PRODUCTION_MAX:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(
                source,
                reserve_margin=FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_RESERVE,
            ):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > FOUR_PLAYER_LOW_SOURCE_ORBITING_EXACT_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 15.0 - target.ships * 0.5 - eta
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_cheap_tempo_opening_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Immediate 4p capture of very close cheap neutrals from slow starts."""

    if state.step > FOUR_PLAYER_CHEAP_TEMPO_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_CHEAP_TEMPO_SOURCE_PRODUCTION_MAX:
            continue
        if source.ships < FOUR_PLAYER_CHEAP_TEMPO_SOURCE_MIN_SHIPS or source.ships > FOUR_PLAYER_CHEAP_TEMPO_SOURCE_MAX_SHIPS:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.is_orbiting:
                continue
            if target.ships > FOUR_PLAYER_CHEAP_TEMPO_TARGET_MAX_SHIPS:
                continue
            ships = max(FOUR_PLAYER_CHEAP_TEMPO_MIN_SEND, int(target.ships) + 1)
            if ships + FOUR_PLAYER_CHEAP_TEMPO_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_CHEAP_TEMPO_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_CHEAP_TEMPO_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 8.0 - dist * 0.7 - target.ships * 0.15
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_low_production_value_exact_opening_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Avoid grinding a huge nearby static neutral from low-production 4p starts."""

    if state.step > FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if not _enemy_has_launched(state):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    static_targets = static_expansion_targets(state)
    if not static_targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production > FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_SOURCE_PRODUCTION_MAX:
            continue
        nearest = _closest_reachable(state, source, static_targets)
        if nearest is None or nearest.owner != -1:
            continue
        if nearest.ships < FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_NEAREST_MIN_SHIPS:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if target.production < FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MIN_TARGET_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_TARGET_SHIPS:
                continue
            if target.ships + FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_SHIP_ADVANTAGE > nearest.ships:
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(
                source,
                reserve_margin=FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_RESERVE,
            ):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_MAX_DISTANCE:
                continue
            eta = dist / max(0.1, fleet_speed(ships))
            if target.is_orbiting and eta > FOUR_PLAYER_LOW_PRODUCTION_VALUE_EXACT_ORBITING_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 20.0 - target.ships * 0.35 - dist
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def orbiting_bridge_capture_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Capture a high-production moving neutral as a bridge from weak 4p starts."""

    if state.step > ORBITING_BRIDGE_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if any(fleet.owner == state.player for fleet in state.fleets):
        return []
    if _own_reserved_neutral_ids(state):
        return []

    forecast = forecast or CombatForecast(state, horizon=80)
    best: tuple[float, Planet, Planet, int, float] | None = None
    enemy_has_launched = _enemy_has_launched(state)
    for source in state.my_planets:
        if source.production > ORBITING_BRIDGE_SOURCE_PRODUCTION_MAX:
            continue
        if source.production > 1 and not enemy_has_launched:
            continue
        for target in state.neutral_planets:
            if target.id in state.comet_planet_ids:
                continue
            if not target.is_orbiting:
                continue
            if target.production < ORBITING_BRIDGE_MIN_PRODUCTION:
                continue
            if target.ships > ORBITING_BRIDGE_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships + ORBITING_BRIDGE_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=ORBITING_BRIDGE_RESERVE):
                continue
            dist = distance(source.position, target.position)
            eta = dist / max(0.1, fleet_speed(ships))
            if eta > ORBITING_BRIDGE_MAX_ETA:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 12.0 - eta * 1.3 - target.ships * 0.45
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def four_player_stalled_exact_followup_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Exact 4p neutral capture when static-half is stalled and we are behind."""

    if state.step < FOUR_PLAYER_STALLED_EXACT_MIN_STEP or state.step > FOUR_PLAYER_STALLED_EXACT_MAX_STEP:
        return []
    if _observed_player_count(state) != 4:
        return []
    if _average_enemy_launch_size(profiler) >= FOUR_PLAYER_STALLED_EXACT_MAX_AVG_ENEMY_LAUNCH:
        return []
    if _max_enemy_owned_production(state) <= _owned_production(state, state.player):
        return []
    static_targets = static_expansion_targets(state)
    if _static_half_expansion_moves_for_targets(state, static_targets):
        return []

    forecast = forecast or CombatForecast(state, horizon=90)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    best: tuple[float, Planet, Planet, int, float] | None = None
    for source in state.my_planets:
        if source.production < FOUR_PLAYER_STALLED_EXACT_SOURCE_PRODUCTION_MIN:
            continue
        for target in state.neutral_planets:
            if target.id in reserved_target_ids:
                continue
            if target.id in state.comet_planet_ids:
                continue
            if target.is_orbiting:
                continue
            if target.production < FOUR_PLAYER_STALLED_EXACT_MIN_PRODUCTION:
                continue
            if target.ships > FOUR_PLAYER_STALLED_EXACT_MAX_TARGET_SHIPS:
                continue
            ships = int(target.ships) + 1
            if ships + FOUR_PLAYER_STALLED_EXACT_RESERVE > source.ships:
                continue
            if ships > forecast.safe_spend_limit(source, reserve_margin=FOUR_PLAYER_STALLED_EXACT_RESERVE):
                continue
            dist = distance(source.position, target.position)
            if dist > FOUR_PLAYER_STALLED_EXACT_MAX_DISTANCE:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            score = target.production * 10.0 - ships * 0.5 - dist * 0.35 + source.production
            if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
                best = (score, source, target, ships, angle)

    if best is None:
        return []
    _, source, _target, ships, angle = best
    return [[source.id, angle, int(ships)]]


def multi_source_neutral_swarm_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Jointly capture a valuable neutral when no single source can afford it.

    This is a narrow column-generation-style mission: each candidate column is a
    concrete source-target launch, and the selector accepts the best compatible
    two/three-source package that flips one neutral.
    """

    if state.step < MULTI_SOURCE_NEUTRAL_SWARM_MIN_STEP or state.step > MULTI_SOURCE_NEUTRAL_SWARM_MAX_STEP:
        return []
    player_count = _observed_player_count(state)
    if player_count != 2:
        return []
    if state.step < MULTI_SOURCE_NEUTRAL_SWARM_MIN_STEP_2P:
        return []
    if len(state.my_planets) < MULTI_SOURCE_NEUTRAL_SWARM_MIN_MY_PLANETS:
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    reserved_target_ids = _own_reserved_neutral_ids(state)
    min_production = (
        MULTI_SOURCE_NEUTRAL_SWARM_MIN_PRODUCTION_4P
        if player_count == 4
        else MULTI_SOURCE_NEUTRAL_SWARM_MIN_PRODUCTION_2P
    )
    max_target_ships = (
        MULTI_SOURCE_NEUTRAL_SWARM_MAX_TARGET_SHIPS_4P
        if player_count == 4
        else MULTI_SOURCE_NEUTRAL_SWARM_MAX_TARGET_SHIPS_2P
    )
    targets = [
        target
        for target in state.neutral_planets
        if target.id not in reserved_target_ids
        and target.id not in state.comet_planet_ids
        and target.production >= min_production
        and target.ships <= max_target_ships
    ]
    if not targets:
        return []

    best_plan: tuple[float, list[tuple[Planet, Planet, int, float, float]]] | None = None
    for target in targets:
        plan = _multi_source_neutral_swarm_plan(state, forecast, target, player_count)
        if plan is None:
            continue
        score, moves = plan
        if best_plan is None or score > best_plan[0] or (score == best_plan[0] and target.id < best_plan[1][0][1].id):
            best_plan = (score, moves)

    if best_plan is None:
        return []
    return [[source.id, angle, int(ships)] for source, _target, ships, angle, _eta in best_plan[1]]


def _multi_source_neutral_swarm_plan(
    state: GameState,
    forecast: CombatForecast,
    target: Planet,
    player_count: int,
) -> tuple[float, list[tuple[Planet, Planet, int, float, float]]] | None:
    required = int(target.ships) + 1
    reserve = (
        MULTI_SOURCE_NEUTRAL_SWARM_SOURCE_RESERVE_4P
        if player_count == 4
        else MULTI_SOURCE_NEUTRAL_SWARM_SOURCE_RESERVE_2P
    )
    max_distance = (
        MULTI_SOURCE_NEUTRAL_SWARM_MAX_DISTANCE_4P
        if player_count == 4
        else MULTI_SOURCE_NEUTRAL_SWARM_MAX_DISTANCE_2P
    )
    max_eta = MULTI_SOURCE_NEUTRAL_SWARM_MAX_ETA_4P if player_count == 4 else MULTI_SOURCE_NEUTRAL_SWARM_MAX_ETA_2P

    candidates: list[tuple[float, Planet, int, float, float, float]] = []
    single_source_can_capture = False
    for source in state.my_planets:
        budget = forecast.safe_spend_limit(source, reserve_margin=reserve)
        if budget < MULTI_SOURCE_NEUTRAL_SWARM_MIN_SOURCE_SEND:
            continue
        dist = distance(source.position, target.position)
        if dist > max_distance:
            continue
        full_send = min(budget, required)
        if full_send >= required and _swarm_launch_is_valid(state, source, target, required, max_eta):
            single_source_can_capture = True
            break
        if full_send < MULTI_SOURCE_NEUTRAL_SWARM_MIN_SOURCE_SEND:
            continue
        if not _swarm_launch_is_valid(state, source, target, full_send, max_eta):
            continue
        eta = dist / max(0.1, fleet_speed(full_send))
        score = full_send + source.production * 1.2 - eta * 0.35 - dist * 0.04
        candidates.append((score, source, full_send, dist, eta, budget))

    if single_source_can_capture or len(candidates) < 2:
        return None

    candidates.sort(key=lambda row: (-row[0], row[1].id))
    selected: list[tuple[Planet, int, float, float]] = []
    total = 0
    for _score, source, full_send, _dist, _eta, _budget in candidates:
        remaining = required - total
        if remaining <= 0:
            break
        send = min(full_send, remaining)
        if send < MULTI_SOURCE_NEUTRAL_SWARM_MIN_SOURCE_SEND and total + full_send < required:
            continue
        angle = safe_intercept_angle(source, target, send, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, send):
            continue
        if launch_has_bad_blocker(state, source, target, send):
            continue
        eta = distance(source.position, target.position) / max(0.1, fleet_speed(send))
        if eta > max_eta:
            continue
        selected.append((source, send, angle, eta))
        total += send
        if len(selected) >= MULTI_SOURCE_NEUTRAL_SWARM_MAX_SOURCES:
            break

    if len(selected) < 2 or total < required:
        return None
    capture_eta = max(eta for _source, _send, _angle, eta in selected)
    if _enemy_reaches_neutral_first(state, target, capture_eta):
        return None

    moves = [(source, target, send, angle, eta) for source, send, angle, eta in selected]
    remaining_turns = max(1.0, 500.0 - state.step - capture_eta)
    static_bonus = 1.15 if not target.is_orbiting else 1.0
    source_count_penalty = 1.0 + 0.12 * (len(moves) - 2)
    score = static_bonus * target.production * remaining_turns / max(1.0, total + capture_eta * 0.45 + source_count_penalty)
    score -= _nearest_enemy_distance(state, target) * 0.02
    return score, moves


def _swarm_launch_is_valid(state: GameState, source: Planet, target: Planet, ships: int, max_eta: float) -> bool:
    angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
    if angle is None:
        return False
    eta = distance(source.position, target.position) / max(0.1, fleet_speed(ships))
    if eta > max_eta:
        return False
    if not launch_is_likely_to_hit_target(state, source, target, ships):
        return False
    return not launch_has_bad_blocker(state, source, target, ships)


def _enemy_reaches_neutral_first(state: GameState, target: Planet, capture_eta: float) -> bool:
    best_enemy_eta: float | None = None
    required = int(target.ships) + 1
    for enemy in state.enemy_planets:
        ships = min(int(enemy.ships), required)
        if ships <= 0:
            continue
        angle = safe_intercept_angle(enemy, target, ships, state.angular_velocity)
        if angle is None:
            continue
        eta = distance(enemy.position, target.position) / max(0.1, fleet_speed(ships))
        if best_enemy_eta is None or eta < best_enemy_eta:
            best_enemy_eta = eta
    return best_enemy_eta is not None and best_enemy_eta + MULTI_SOURCE_NEUTRAL_SWARM_ENEMY_REACTION_MARGIN < capture_eta


def early_tempo_ships_required(target: Planet) -> int:
    return max(EARLY_TEMPO_MIN_SEND, int(target.ships) + EARLY_TEMPO_MARGIN)


def _early_orbiting_capture_is_safe(
    state: GameState,
    source: Planet,
    target: Planet,
    ships: int,
    *,
    max_eta: float = EARLY_TEMPO_ORBITING_MAX_ETA,
) -> bool:
    eta = distance(source.position, target.position) / max(0.1, fleet_speed(ships))
    return eta <= max_eta and launch_is_likely_to_hit_target(state, source, target, ships)


def _early_tempo_reserve(source: Planet) -> int:
    if source.production >= 4:
        return max(12, int(source.production) * 2)
    return max(EARLY_TEMPO_RESERVE, int(source.production) * 4)


def _is_unsignaled_fast_exact_candidate(source: Planet, target: Planet) -> bool:
    min_production = FAST_EXACT_UNSIGNALED_MIN_PRODUCTION
    if source.production <= FAST_EXACT_UNSIGNALED_LOW_SOURCE_PRODUCTION and not target.is_orbiting:
        min_production = 3
    if target.production < min_production:
        return False
    if target.ships > FAST_EXACT_UNSIGNALED_MAX_TARGET_SHIPS:
        return False
    return target.ships + 1 <= source.ships


def small_neutral_expansion_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Cheap early neutral captures before the static-half opening is ready."""

    if state.step > SMALL_EXPANSION_MAX_STEP:
        return []

    reserved_target_ids = _own_reserved_neutral_ids(state)
    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in reserved_target_ids
        and planet.id not in state.comet_planet_ids
        and planet.ships <= SMALL_EXPANSION_MAX_TARGET_SHIPS
    ]
    if not targets:
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    moves: list[list[float | int]] = []
    reserved_this_turn: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.production, planet.id)):
        if source.ships > SMALL_EXPANSION_SOURCE_MAX_SHIPS:
            continue
        candidates = [target for target in targets if target.id not in reserved_this_turn]
        target = _best_small_neutral_target(source, candidates)
        if target is None:
            continue
        ships = small_neutral_ships_required(target)
        if ships > forecast.safe_spend_limit(source, reserve_margin=_small_expansion_reserve(source)):
            continue
        angle = angle_between(source.position, target.position)
        if not _mission_path_is_reachable(state, source, target, angle):
            continue
        moves.append([source.id, angle, int(ships)])
        reserved_this_turn.add(target.id)
    return moves


def small_neutral_ships_required(target: Planet) -> int:
    return max(SMALL_EXPANSION_MIN_SEND, int(target.ships) + SMALL_EXPANSION_MARGIN)


def _small_expansion_reserve(source: Planet) -> int:
    return max(SMALL_EXPANSION_RESERVE, int(source.production) * 4)


def _best_small_neutral_target(source: Planet, targets: list[Planet]) -> Planet | None:
    best: tuple[float, Planet] | None = None
    for target in targets:
        dist = distance(source.position, target.position)
        if dist > SMALL_EXPANSION_MAX_DISTANCE:
            continue
        ships = small_neutral_ships_required(target)
        score = (target.production * 3.0 + (1.0 if not target.is_orbiting else 0.0)) / max(1.0, ships + dist)
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target)
    return best[1] if best else None


def _own_reserved_neutral_ids(state: GameState) -> set[int]:
    target_ids: set[int] = set()
    for fleet in state.fleets:
        if fleet.owner != state.player:
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is not None and destination.planet.owner == -1:
            target_ids.add(destination.planet.id)
    return target_ids


def _enemy_has_launched(state: GameState) -> bool:
    return any(fleet.owner not in (-1, state.player) for fleet in state.fleets)


def contested_high_value_neutral_moves(state: GameState) -> list[list[float | int]]:
    """Experimental counter: overfill valuable neutrals with enemy fleets inbound."""

    if state.step > HIGH_VALUE_MAX_STEP:
        return []

    contested_target_ids = _enemy_contested_high_value_neutral_ids(state) - _own_reserved_high_value_neutral_ids(state)
    if not contested_target_ids:
        return []

    targets = [
        planet
        for planet in state.neutral_planets
        if planet.production >= HIGH_VALUE_MIN_PRODUCTION
        and not planet.is_orbiting
        and planet.id not in state.comet_planet_ids
        and planet.id in contested_target_ids
    ]
    if not targets:
        return []

    static_targets = static_expansion_targets(state)
    moves: list[list[float | int]] = []
    reserved_targets: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, planet.id)):
        available_targets = [target for target in targets if target.id not in reserved_targets]
        if not available_targets:
            break
        target = max(available_targets, key=lambda candidate: (_target_value_score(source, candidate), -candidate.id))
        if not _dominates_static_plan(source, target, static_targets):
            continue
        ships = contested_neutral_ships_required(target)
        if ships + HIGH_VALUE_SOURCE_RESERVE > source.ships:
            continue
        angle = angle_between(source.position, target.position)
        if not _mission_path_is_reachable(state, source, target, angle):
            continue
        moves.append([source.id, angle, int(ships)])
        reserved_targets.add(target.id)
    return moves


def adaptive_rally_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Reinforce owned frontier planets against observed/predicted pressure.

    This is intentionally narrow. It only activates after the opening, only in
    2p, and only after the opponent has shown a policy signal worth reacting to
    (direct attacks or self-rally behavior). The goal is to counter stronger
    ladder bots that consolidate before attacking without stealing ships from
    the proven early expansion missions.
    """

    if state.step < ADAPTIVE_RALLY_MIN_STEP or state.step > ADAPTIVE_RALLY_MAX_STEP:
        return []
    if _observed_player_count(state) > 2:
        return []
    if len(state.my_planets) < ADAPTIVE_RALLY_MIN_MY_PLANETS:
        return []
    phase = phase_context(state)
    if (
        phase.production_lead > ADAPTIVE_RALLY_MAX_PRODUCTION_LEAD
        and phase.ship_lead > ADAPTIVE_RALLY_MAX_SHIP_LEAD
    ):
        return []

    signal = _opponent_adaptive_signal(profiler)
    if signal < ADAPTIVE_RALLY_SIGNAL_THRESHOLD:
        return []

    forecast = forecast or CombatForecast(state, horizon=90)
    target = _adaptive_rally_target(state, forecast, profiler, signal)
    if target is None:
        return []

    source = _adaptive_rally_source(state, forecast, target)
    if source is None:
        return []

    pressure = _known_hostile_ships(forecast.arrivals_for(target.id), state.player)
    predicted = _predicted_pressure(profiler, state, target.id)
    target_floor = max(ADAPTIVE_RALLY_MIN_SEND, int(target.production * 5 + pressure * 0.55 + predicted * 24.0))
    ships = min(ADAPTIVE_RALLY_MAX_SEND, target_floor)
    available = forecast.safe_spend_limit(source, reserve_margin=ADAPTIVE_RALLY_SOURCE_RESERVE)
    ships = min(ships, available)
    if ships < ADAPTIVE_RALLY_MIN_SEND:
        return []

    angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
    if angle is None:
        return []
    return [[source.id, angle, int(ships)]]


def frontier_logistics_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    allow_passive_supply: bool = True,
) -> list[list[float | int]]:
    """Move safe backline surplus into threatened or under-garrisoned front planets."""

    if state.step < FRONTIER_LOGISTICS_MIN_STEP or state.step > FRONTIER_LOGISTICS_MAX_STEP:
        return []
    if len(state.my_planets) < FRONTIER_LOGISTICS_MIN_MY_PLANETS:
        return []
    player_count = _observed_player_count(state)
    if player_count > 2:
        return []

    forecast = forecast or CombatForecast(state, horizon=110)
    defense = _frontier_known_defense_move(state, forecast)
    if defense is not None:
        source, target, ships, angle = defense
        return [[source.id, angle, int(ships)]]

    if not allow_passive_supply:
        return []
    if state.step < FRONTIER_SUPPLY_MIN_STEP:
        return []
    if len(state.neutral_planets) / max(1, len(state.planets)) > FRONTIER_SUPPLY_NEUTRAL_FRACTION_MAX:
        return []

    supply = _frontier_supply_move(state, forecast)
    if supply is None:
        return []
    source, target, ships, angle = supply
    return [[source.id, angle, int(ships)]]


def _frontier_known_defense_move(
    state: GameState,
    forecast: CombatForecast,
) -> tuple[Planet, Planet, int, float] | None:
    best: tuple[float, Planet, Planet, int, float] | None = None
    for target in state.my_planets:
        if target.id in state.comet_planet_ids:
            continue
        need = _frontier_defense_need(state, forecast, target)
        if need is None:
            continue
        ships_needed, deadline_eta, hostile_ships = need
        source = _frontier_logistics_source(
            state,
            forecast,
            target,
            ships_needed,
            deadline_eta=deadline_eta,
            require_backline=False,
        )
        if source is None:
            continue
        angle = safe_intercept_angle(source, target, ships_needed, state.angular_velocity)
        if angle is None:
            continue
        source_eta = distance(source.position, target.position) / max(0.1, fleet_speed(ships_needed))
        score = hostile_ships * 1.4 + target.production * 2.2 - source_eta * 0.35 - target.ships * 0.03
        if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
            best = (score, source, target, ships_needed, angle)
    if best is None:
        return None
    _score, source, target, ships, angle = best
    return source, target, ships, angle


def _frontier_defense_need(
    state: GameState,
    forecast: CombatForecast,
    target: Planet,
) -> tuple[int, float, int] | None:
    arrivals = forecast.arrivals_for(target.id)
    hostile_arrivals = [arrival for arrival in arrivals if arrival.owner not in (-1, state.player)]
    if not hostile_arrivals:
        return None
    first_eta = min(arrival.eta for arrival in hostile_arrivals)
    window = first_eta + FRONTIER_DEFENSE_WINDOW
    hostile_ships = sum(arrival.ships for arrival in hostile_arrivals if arrival.eta <= window)
    friendly_ships = sum(arrival.ships for arrival in arrivals if arrival.owner == state.player and arrival.eta <= window)
    local_ships = target.ships + friendly_ships + int(first_eta) * target.production
    deficit = hostile_ships + FRONTIER_DEFENSE_MARGIN - local_ships
    if deficit <= 0:
        return None
    ships = min(FRONTIER_LOGISTICS_MAX_SEND, max(FRONTIER_DEFENSE_MIN_SEND, int(deficit)))
    return ships, first_eta, hostile_ships


def _frontier_supply_move(
    state: GameState,
    forecast: CombatForecast,
) -> tuple[Planet, Planet, int, float] | None:
    best: tuple[float, Planet, Planet, int, float] | None = None
    for target in state.my_planets:
        if target.id in state.comet_planet_ids:
            continue
        enemy_distance = _nearest_enemy_distance(state, target)
        if enemy_distance > FRONTIER_SUPPLY_FRONTIER_DISTANCE:
            continue
        desired = max(
            FRONTIER_SUPPLY_TARGET_MIN_SHIPS,
            int(target.production * FRONTIER_SUPPLY_TARGET_PRODUCTION_FACTOR + max(0.0, FRONTIER_SUPPLY_FRONTIER_DISTANCE - enemy_distance) * 0.25),
        )
        friendly_inbound = _frontier_friendly_inbound_ships(state, forecast, target)
        deficit = desired - (target.ships + friendly_inbound)
        if deficit < FRONTIER_SUPPLY_MIN_SEND:
            continue
        ships = min(FRONTIER_LOGISTICS_MAX_SEND, max(FRONTIER_SUPPLY_MIN_SEND, deficit))
        source = _frontier_logistics_source(
            state,
            forecast,
            target,
            ships,
            deadline_eta=None,
            require_backline=True,
        )
        if source is None:
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        source_enemy_distance = _nearest_enemy_distance(state, source)
        travel = distance(source.position, target.position)
        score = deficit + target.production * 1.8 + (source_enemy_distance - enemy_distance) * 0.2 - travel * 0.12
        if best is None or score > best[0] or (score == best[0] and target.id < best[2].id):
            best = (score, source, target, ships, angle)
    if best is None:
        return None
    _score, source, target, ships, angle = best
    return source, target, ships, angle


def _frontier_friendly_inbound_ships(
    state: GameState,
    forecast: CombatForecast,
    target: Planet,
) -> int:
    return sum(
        arrival.ships
        for arrival in forecast.arrivals_for(target.id)
        if arrival.owner == state.player and arrival.eta <= FRONTIER_SUPPLY_FRIENDLY_ARRIVAL_WINDOW
    )


def _frontier_logistics_source(
    state: GameState,
    forecast: CombatForecast,
    target: Planet,
    ships: int,
    deadline_eta: float | None,
    require_backline: bool,
) -> Planet | None:
    best: tuple[float, Planet] | None = None
    target_enemy_distance = _nearest_enemy_distance(state, target)
    for source in state.my_planets:
        if source.id == target.id or source.id in state.comet_planet_ids:
            continue
        source_enemy_distance = _nearest_enemy_distance(state, source)
        if require_backline and source_enemy_distance < target_enemy_distance + FRONTIER_SUPPLY_BACKLINE_MARGIN:
            continue
        available = forecast.safe_spend_limit(source, reserve_margin=_frontier_logistics_reserve(source))
        if available < ships or available < FRONTIER_LOGISTICS_MIN_SOURCE_SURPLUS:
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        travel = distance(source.position, target.position)
        eta = travel / max(0.1, fleet_speed(ships))
        if deadline_eta is not None and eta > deadline_eta + FRONTIER_DEFENSE_ETA_TOLERANCE:
            continue
        score = available * 0.4 + source.production * 1.4 + source_enemy_distance * 0.18 - eta * 1.2
        if best is None or score > best[0] or (score == best[0] and source.id < best[1].id):
            best = (score, source)
    return best[1] if best else None


def _frontier_logistics_reserve(source: Planet) -> int:
    return max(FRONTIER_LOGISTICS_SOURCE_RESERVE, int(source.production) * 3)


def economy_lead_finisher_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
) -> list[list[float | int]]:
    """Attack enemy planets once expansion has produced a decisive 2p lead."""

    if state.step < ECONOMY_FINISHER_MIN_STEP or state.step > ECONOMY_FINISHER_MAX_STEP:
        return []
    if _observed_player_count(state) > 2:
        return []
    if not state.enemy_planets or not state.my_planets:
        return []
    if len(state.neutral_planets) / max(1, len(state.planets)) > ECONOMY_FINISHER_NEUTRAL_FRACTION_MAX:
        return []

    my_production = sum(planet.production for planet in state.my_planets)
    enemy_production = sum(planet.production for planet in state.enemy_planets)
    if my_production < max(1.0, enemy_production * ECONOMY_FINISHER_MIN_PRODUCTION_RATIO):
        return []

    my_ships = _ships_for_owner(state, state.player)
    enemy_ships = sum(_ships_for_owner(state, owner) for owner in _enemy_owners(state))
    if my_ships < max(1.0, enemy_ships * ECONOMY_FINISHER_MIN_SHIP_RATIO):
        return []

    forecast = forecast or CombatForecast(state, horizon=100)
    reserved_targets = _own_reserved_enemy_target_ids(state)
    remaining_by_source = {
        source.id: forecast.safe_spend_limit(source, reserve_margin=_economy_finisher_reserve(source))
        for source in state.my_planets
    }
    moves: list[list[float | int]] = []
    targets_this_turn: set[int] = set()

    for source in sorted(state.my_planets, key=lambda planet: (-remaining_by_source.get(planet.id, 0), -planet.production, planet.id)):
        if len(moves) >= ECONOMY_FINISHER_MAX_MOVES:
            break
        available = remaining_by_source.get(source.id, 0)
        if available < ECONOMY_FINISHER_MIN_SPEND:
            continue
        candidate = _best_economy_finisher_target(state, forecast, source, available, reserved_targets | targets_this_turn)
        if candidate is None:
            continue
        target, ships, angle = candidate
        moves.append([source.id, angle, int(ships)])
        targets_this_turn.add(target.id)
        remaining_by_source[source.id] = available - ships
    return moves


def _best_economy_finisher_target(
    state: GameState,
    forecast: CombatForecast,
    source: Planet,
    available: int,
    reserved_target_ids: set[int],
) -> tuple[Planet, int, float] | None:
    best: tuple[float, Planet, int, float] | None = None
    for target in state.enemy_planets:
        if target.id in reserved_target_ids or target.id in state.comet_planet_ids:
            continue
        ships = forecast.capture_ships_required(source, target, minimum=ECONOMY_FINISHER_MIN_SPEND)
        if ships > available:
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        dist = distance(source.position, target.position)
        value = target.production * 10.0 + target.ships * 0.18 + (8.0 if not target.is_orbiting else 0.0)
        score = value / max(1.0, ships + dist * 0.55)
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target, ships, angle)
    if best is None:
        return None
    _score, target, ships, angle = best
    return target, ships, angle


def _economy_finisher_reserve(source: Planet) -> int:
    return max(ECONOMY_FINISHER_SOURCE_RESERVE, int(source.production) * 2)


def _own_reserved_enemy_target_ids(state: GameState) -> set[int]:
    target_ids: set[int] = set()
    for fleet in state.fleets:
        if fleet.owner != state.player:
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is not None and destination.planet.owner not in (-1, state.player):
            target_ids.add(destination.planet.id)
    return target_ids


def _ships_for_owner(state: GameState, owner: int) -> int:
    return sum(planet.ships for planet in state.planets if planet.owner == owner) + sum(
        fleet.ships for fleet in state.fleets if fleet.owner == owner
    )


def _owned_production(state: GameState, owner: int) -> int:
    return sum(planet.production for planet in state.planets if planet.owner == owner)


def _max_enemy_owned_production(state: GameState) -> int:
    return max((_owned_production(state, owner) for owner in _enemy_owners(state)), default=0)


def _average_enemy_launch_size(profiler: Any | None) -> float:
    if profiler is None:
        return 0.0
    profiles = getattr(profiler, "profiles", {})
    launches = sum(int(getattr(profile, "launches", 0)) for profile in profiles.values())
    if launches <= 0:
        return 0.0
    ships = sum(int(getattr(profile, "ships_launched", 0)) for profile in profiles.values())
    return ships / launches


def _enemy_owners(state: GameState) -> set[int]:
    owners = {planet.owner for planet in state.planets if planet.owner not in (-1, state.player)}
    owners.update(fleet.owner for fleet in state.fleets if fleet.owner not in (-1, state.player))
    return owners


def _enemy_contested_high_value_neutral_ids(state: GameState) -> set[int]:
    return _fleet_target_ids(state, friendly=False)


def _own_reserved_high_value_neutral_ids(state: GameState) -> set[int]:
    return _fleet_target_ids(state, friendly=True)


def _fleet_target_ids(state: GameState, friendly: bool) -> set[int]:
    target_ids: set[int] = set()
    for fleet in state.fleets:
        if (fleet.owner == state.player) != friendly:
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is None:
            continue
        target = destination.planet
        if (
            target.owner == -1
            and target.production >= HIGH_VALUE_MIN_PRODUCTION
            and not target.is_orbiting
            and target.id not in state.comet_planet_ids
        ):
            target_ids.add(target.id)
    return target_ids


def _opponent_adaptive_signal(profiler: Any | None) -> float:
    if profiler is None or profiler.total_enemy_launches() < ADAPTIVE_RALLY_MIN_OPPONENT_LAUNCHES:
        return 0.0
    signal = 0.0
    for profile in getattr(profiler, "profiles", {}).values():
        if profile.launches < 2:
            continue
        launch_size = min(1.0, profile.average_launch_size / 60.0)
        profile_signal = profile.aggression_rate * 0.95 + profile.reinforcement_rate * 0.75 + launch_size * 0.12
        signal = max(signal, profile_signal)
    return min(1.0, signal)


def _adaptive_rally_target(
    state: GameState,
    forecast: CombatForecast,
    profiler: Any | None,
    signal: float,
) -> Planet | None:
    best: tuple[float, Planet] | None = None
    for planet in state.my_planets:
        if planet.id in state.comet_planet_ids:
            continue
        hostile = _known_hostile_ships(forecast.arrivals_for(planet.id), state.player)
        observed_pressure = _observed_pressure(profiler, planet.id)
        predicted_pressure = _predicted_pressure(profiler, state, planet.id)
        frontier = _nearest_enemy_distance(state, planet) <= 45.0
        low_garrison = planet.ships <= max(22, planet.production * 7)
        threatened = hostile > 0 or observed_pressure > 0.0 or predicted_pressure >= ADAPTIVE_RALLY_PREDICTED_PRESSURE
        if not threatened and not (frontier and low_garrison and signal >= 0.46):
            continue
        keep = forecast.keep_needed(planet)
        vulnerability = max(0, keep.ships - planet.ships) + hostile * 0.7 + observed_pressure * 0.18 + predicted_pressure * 26.0
        score = vulnerability + planet.production * 2.4 + (8.0 if frontier else 0.0) - planet.ships * 0.08
        if best is None or score > best[0] or (score == best[0] and planet.id < best[1].id):
            best = (score, planet)
    return best[1] if best and best[0] > 0.0 else None


def _adaptive_rally_source(state: GameState, forecast: CombatForecast, target: Planet) -> Planet | None:
    best: tuple[float, Planet] | None = None
    for source in state.my_planets:
        if source.id == target.id or source.id in state.comet_planet_ids:
            continue
        available = forecast.safe_spend_limit(source, reserve_margin=ADAPTIVE_RALLY_SOURCE_RESERVE)
        if available < ADAPTIVE_RALLY_MIN_SOURCE_SURPLUS:
            continue
        angle = safe_intercept_angle(source, target, ADAPTIVE_RALLY_MIN_SEND, state.angular_velocity)
        if angle is None:
            continue
        dist = distance(source.position, target.position)
        score = available - dist * 0.25 + source.production * 1.5
        if best is None or score > best[0] or (score == best[0] and source.id < best[1].id):
            best = (score, source)
    return best[1] if best else None


def _known_hostile_ships(arrivals: list[CombatArrival], player: int) -> int:
    return sum(arrival.ships for arrival in arrivals if arrival.owner not in (-1, player))


def _observed_pressure(profiler: Any | None, planet_id: int) -> float:
    if profiler is None:
        return 0.0
    return float(profiler.pressure_on_planet(planet_id))


def _predicted_pressure(profiler: Any | None, state: GameState, planet_id: int) -> float:
    if profiler is None:
        return 0.0
    return float(profiler.predicted_pressure_on_planet(state, planet_id))


def _nearest_enemy_distance(state: GameState, planet: Planet) -> float:
    if not state.enemy_planets:
        return 999.0
    return min(distance(planet.position, enemy.position) for enemy in state.enemy_planets)


def contested_neutral_ships_required(target: Planet) -> int:
    expected_enemy_send = max(MIN_CONTESTED_ATTACK_SHIPS, target.ships + 1)
    return max(MIN_CONTESTED_ATTACK_SHIPS, int(target.ships + expected_enemy_send + 1))


def _dominates_static_plan(source: Planet, target: Planet, static_targets: list[Planet]) -> bool:
    nearest_static = _closest(source, static_targets)
    if nearest_static is None or nearest_static.id == target.id:
        return True
    if target.production >= nearest_static.production + 2:
        return True
    return _target_value_score(source, target) >= _target_value_score(source, nearest_static) * HIGH_VALUE_STATIC_DOMINANCE


def _target_value_score(source: Planet, target: Planet) -> float:
    ship_cost = max(MIN_CONTESTED_ATTACK_SHIPS, target.ships + 1)
    travel_cost = distance(source.position, target.position)
    static_bonus = 1.15 if not target.is_orbiting else 1.0
    return static_bonus * target.production / max(1.0, ship_cost + travel_cost)


def adaptive_static_expansion_moves(
    state: GameState,
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    """Static expansion tuned separately for 2-player and 4-player games."""

    targets = static_expansion_targets(state)
    if not targets:
        return []
    if _observed_player_count(state) <= STATIC_VALUE_PLAYER_COUNT_MAX:
        return _selective_value_static_half_moves(state, targets)
    return _four_player_static_half_expansion_moves_for_targets(state, targets, forecast=forecast, profiler=profiler)


def static_half_expansion_moves(state: GameState) -> list[list[float | int]]:
    """Official-starter-style static expansion mission.

    The current learned/heuristic planner is too conservative against the
    starter baseline. This mission deliberately sends half from owned planets
    toward the nearest static non-owned planet, which creates early map
    pressure and a stronger local baseline.
    """

    targets = static_expansion_targets(state)
    if not targets:
        return []
    return _static_half_expansion_moves_for_targets(state, targets)


def _static_half_expansion_moves_for_targets(state: GameState, targets: list[Planet]) -> list[list[float | int]]:
    moves: list[list[float | int]] = []
    for source in state.my_planets:
        ships = source.ships // 2
        if ships < 20:
            continue
        target = _closest_reachable(state, source, targets)
        if target is None:
            continue
        moves.append([source.id, angle_between(source.position, target.position), int(ships)])
    return moves


def _four_player_static_half_expansion_moves_for_targets(
    state: GameState,
    targets: list[Planet],
    forecast: CombatForecast | None = None,
    profiler: Any | None = None,
) -> list[list[float | int]]:
    moves: list[list[float | int]] = []
    cap_spend_for_pressure = forecast is not None and _use_forecast_static_spend_cap(state, profiler)
    productive_exact_signal = (
        state.step <= FOUR_PLAYER_PRODUCTIVE_STATIC_VALUE_MAX_STEP
        and _opponent_productive_exact_expansion_signal(profiler)
    )
    small_topup_enabled = _opponent_static_exact_topup_signal(profiler)
    reserved_neutral_targets = _own_reserved_neutral_ids(state) if productive_exact_signal else set()
    low_threshold_enabled = _max_enemy_owned_production(state) >= (
        _owned_production(state, state.player) + FOUR_PLAYER_LOW_THRESHOLD_STATIC_PRODUCTION_DEFICIT
    )
    for source in state.my_planets:
        ships = source.ships // 2
        if cap_spend_for_pressure:
            ships = min(ships, forecast.safe_spend_limit(source, reserve_margin=0))
        available_targets = _unreserved_static_targets(targets, reserved_neutral_targets) if productive_exact_signal else targets
        target = _closest_reachable(state, source, available_targets)
        if target is None:
            continue
        if productive_exact_signal:
            target = _selective_value_static_target(state, source, target, available_targets, ships)
            ships = _selective_static_ships_to_send(source, target, ships)
        if small_topup_enabled:
            ships = _four_player_static_capture_guard(state, forecast, source, target, ships)
        min_send = (
            FOUR_PLAYER_LOW_THRESHOLD_STATIC_MIN_SEND
            if low_threshold_enabled and _is_low_threshold_static_candidate(source, target)
            else 20
        )
        if ships < min_send:
            continue
        moves.append([source.id, angle_between(source.position, target.position), int(ships)])
        if productive_exact_signal and _neutral_capture_is_reserved(target, ships):
            reserved_neutral_targets.add(target.id)
    return moves


def _opponent_static_exact_topup_signal(profiler: Any | None) -> bool:
    return (
        _opponent_productive_exact_expansion_signal(profiler)
        or _opponent_profiled_exact_swarm_signal(profiler)
        or _opponent_exact_high_garrison_opening_signal(profiler)
    )


def _four_player_static_capture_guard(
    state: GameState,
    forecast: CombatForecast | None,
    source: Planet,
    target: Planet,
    ships: int,
) -> int:
    if target.owner != -1:
        return ships
    return _neutral_static_capture_or_soften(state, forecast, source, target, ships)


def _neutral_static_capture_or_soften(
    state: GameState,
    forecast: CombatForecast | None,
    source: Planet,
    target: Planet,
    ships: int,
) -> int:
    if ships > target.ships:
        return ships
    exact_capture = int(target.ships) + 1
    if exact_capture > ships + 3:
        return ships
    if exact_capture > source.ships:
        return ships if _neutral_softening_is_still_acceptable(state, target, ships) else 0
    if forecast is not None and exact_capture > forecast.safe_spend_limit(source, reserve_margin=0):
        return ships if _neutral_softening_is_still_acceptable(state, target, ships) else 0
    angle = angle_between(source.position, target.position)
    if not _mission_path_is_reachable(state, source, target, angle):
        return 0
    return exact_capture


def _neutral_softening_is_still_acceptable(state: GameState, target: Planet, ships: int) -> bool:
    return True


def _use_forecast_static_spend_cap(state: GameState, profiler: Any | None) -> bool:
    if profiler is None or _observed_player_count(state) != 4:
        return False
    if int(getattr(profiler, "total_enemy_launches", lambda: 0)()) < 10:
        return False
    for profile in getattr(profiler, "profiles", {}).values():
        if getattr(profile, "launches_toward_neutral", 0) < 2:
            continue
        if getattr(profile, "average_neutral_target_production", 0.0) < 3.5:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < 0.6:
            continue
        return True
    return False


def _opponent_exact_high_garrison_opening_signal(profiler: Any | None) -> bool:
    if profiler is None:
        return False
    for profile in getattr(profiler, "profiles", {}).values():
        if getattr(profile, "launches_toward_neutral", 0) < 1:
            continue
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is None or first_neutral > FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MAX_STEP:
            continue
        if getattr(profile, "average_launch_size", 0.0) < FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MIN_LAUNCH_SIZE:
            continue
        if getattr(profile, "average_neutral_target_production", 0.0) < FOUR_PLAYER_REACTIVE_HIGH_SOURCE_SIGNAL_MIN_PRODUCTION:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < 0.9:
            continue
        return True
    return False


def _opponent_productive_exact_expansion_signal(profiler: Any | None) -> bool:
    if profiler is None:
        return False
    for profile in getattr(profiler, "profiles", {}).values():
        if getattr(profile, "launches_toward_neutral", 0) < 1:
            continue
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is None or first_neutral > FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_MAX_FIRST_NEUTRAL_STEP:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < 0.75:
            continue

        average_launch = getattr(profile, "average_launch_size", 0.0)
        orbiting_launches = getattr(profile, "launches_toward_orbiting_neutral", 0)
        small_exact_signal = average_launch <= FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_SMALL_EXACT_AVG_SHIPS
        orbiting_exact_signal = (
            orbiting_launches > 0
            and average_launch <= FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_ORBITING_AVG_SHIPS
        )
        if not small_exact_signal and not orbiting_exact_signal:
            continue

        average_production = getattr(profile, "average_neutral_target_production", 0.0)
        high_production_launches = getattr(profile, "high_production_neutral_launches", 0)
        if (
            average_production < FOUR_PLAYER_PRODUCTIVE_RESPONSE_SIGNAL_MIN_PRODUCTION
            and high_production_launches < 1
        ):
            continue
        return True
    return False


def _opponent_orbiting_exact_swarm_signal(profiler: Any | None) -> bool:
    if profiler is None:
        return False
    for profile in getattr(profiler, "profiles", {}).values():
        if getattr(profile, "launches_toward_neutral", 0) < FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MIN_ORBITING_LAUNCHES:
            continue
        if (
            getattr(profile, "launches_toward_orbiting_neutral", 0)
            < FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MIN_ORBITING_LAUNCHES
        ):
            continue
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is None or first_neutral > FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MAX_FIRST_NEUTRAL_STEP:
            continue
        if getattr(profile, "average_launch_size", 0.0) > FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MAX_AVG_LAUNCH:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < FOUR_PLAYER_ORBITING_SWARM_SIGNAL_MIN_CAPTURE_RATE:
            continue
        return True
    return False


def _orbiting_swarm_should_override_static(
    source: Planet,
    nearest_static: Planet | None,
    target: Planet,
    ships: int,
) -> bool:
    if nearest_static is None:
        return True
    if nearest_static.owner != -1:
        return True
    if nearest_static.ships > ships + FOUR_PLAYER_ORBITING_SWARM_BAD_STATIC_SHIP_MARGIN:
        return True
    if nearest_static.production + 1 <= target.production:
        return True
    if nearest_static.production <= 2 and nearest_static.ships >= max(40, source.ships):
        return True
    return False


def _two_player_orbiting_bridge_should_override_static(
    source: Planet,
    nearest_static: Planet | None,
    target: Planet,
    ships: int,
) -> bool:
    if nearest_static is None:
        return True
    if nearest_static.owner != -1:
        return True
    if nearest_static.ships > ships + TWO_PLAYER_ORBITING_BRIDGE_EXACT_BAD_STATIC_MARGIN:
        return True
    if nearest_static.production <= target.production and nearest_static.ships > source.ships // 2:
        return True
    return False


def _two_player_orbiting_value_should_override_static(
    state: GameState,
    source: Planet,
    nearest_static: Planet | None,
    target: Planet,
    ships: int,
    eta: float,
) -> bool:
    if nearest_static is None:
        return True
    if nearest_static.owner != -1:
        if target.production <= 2 and source.production >= 4 and _owned_production(state, state.player) >= 24:
            return nearest_static.ships > ships + 10
        return target.production >= 4 or target.production > nearest_static.production
    if target.production <= nearest_static.production:
        return False
    if target.production <= 2 and source.production >= 4 and nearest_static.ships < ships + 10:
        return False
    if target.production >= 4:
        return True
    if nearest_static.production <= 1 and nearest_static.ships >= max(24, ships + 2):
        return True
    if nearest_static.production <= 2 and nearest_static.ships >= ships + 18:
        return True

    orbiting_value = _two_player_orbiting_value_score(state, source, target, ships, eta)
    static_dist = distance(source.position, nearest_static.position)
    static_ships = max(1, min(max(20, nearest_static.ships + 1), max(1, source.ships // 2)))
    static_eta = static_dist / max(0.1, fleet_speed(static_ships))
    static_value = _two_player_static_value_score(state, nearest_static, static_ships, static_eta)
    return (
        orbiting_value >= static_value * TWO_PLAYER_ORBITING_VALUE_STATIC_DOMINANCE
        and nearest_static.ships >= max(28, ships + 8)
    )


def _two_player_orbiting_value_score(
    state: GameState,
    source: Planet,
    target: Planet,
    ships: int,
    eta: float,
) -> float:
    remaining_turns = max(1.0, 500.0 - state.step - eta)
    bridge_bonus = 1.0 + max(0.0, source.orbital_radius - target.orbital_radius) / 140.0
    return bridge_bonus * target.production * remaining_turns / (ships + eta * 0.55 + 1.0)


def _two_player_static_value_score(
    state: GameState,
    target: Planet,
    ships: int,
    eta: float,
) -> float:
    remaining_turns = max(1.0, 500.0 - state.step - eta)
    ownership_bonus = 0.78 if target.owner not in (-1, state.player) else 1.0
    return ownership_bonus * target.production * remaining_turns / (ships + eta * 0.55 + 1.0)


def _four_player_static_sink_is_bad_enough(nearest_static: Planet | None) -> bool:
    return (
        nearest_static is not None
        and nearest_static.owner == -1
        and not nearest_static.is_orbiting
        and nearest_static.ships >= FOUR_PLAYER_STATIC_SINK_ORBITING_BRIDGE_STATIC_MIN_SHIPS
    )


def _own_fleet_appears_aimed_at_orbiting_target(state: GameState, target: Planet) -> bool:
    if not target.is_orbiting:
        return False
    for fleet in state.fleets:
        if fleet.owner != state.player or fleet.ships <= target.ships:
            continue
        pseudo_source = Planet(
            id=fleet.from_planet_id,
            owner=state.player,
            x=fleet.x,
            y=fleet.y,
            radius=0.1,
            ships=fleet.ships,
            production=0,
        )
        angle = safe_intercept_angle(pseudo_source, target, fleet.ships, state.angular_velocity)
        if angle is None:
            continue
        delta = abs((fleet.angle - angle + math.pi) % (2.0 * math.pi) - math.pi)
        if delta <= 0.10:
            return True
    return False


def _best_productive_exact_response_target(
    state: GameState,
    forecast: CombatForecast,
    source: Planet,
    targets: list[Planet],
) -> tuple[float, Planet, int, float] | None:
    best: tuple[float, Planet, int, float] | None = None
    reserve = max(FOUR_PLAYER_PRODUCTIVE_RESPONSE_RESERVE, int(source.production) * 2)
    safe_limit = forecast.safe_spend_limit(source, reserve_margin=reserve)
    for target in targets:
        ships = forecast.capture_ships_required(source, target, minimum=1)
        if ships > safe_limit:
            continue
        dist = distance(source.position, target.position)
        if dist > FOUR_PLAYER_PRODUCTIVE_RESPONSE_MAX_DISTANCE:
            continue
        eta = dist / max(0.1, fleet_speed(ships))
        if target.is_orbiting and eta > FOUR_PLAYER_PRODUCTIVE_RESPONSE_ORBITING_MAX_ETA:
            continue
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        if launch_has_bad_blocker(state, source, target, ships):
            continue

        remaining_turns = max(1.0, 500.0 - state.step - eta)
        orbiting_bonus = 1.25 if target.is_orbiting else 1.0
        frontier_bonus = max(0.0, 42.0 - _nearest_enemy_distance(state, target)) * 0.12
        score = orbiting_bonus * target.production * remaining_turns / (ships + eta * 0.35 + 1.0)
        score += frontier_bonus - dist * 0.04
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target, ships, angle)
    return best


def _is_low_threshold_static_candidate(source: Planet, target: Planet) -> bool:
    return (
        source.production <= FOUR_PLAYER_LOW_THRESHOLD_STATIC_SOURCE_PRODUCTION_MAX
        and target.owner == -1
        and not target.is_orbiting
        and target.production >= FOUR_PLAYER_LOW_THRESHOLD_STATIC_MIN_TARGET_PRODUCTION
        and target.ships <= FOUR_PLAYER_LOW_THRESHOLD_STATIC_MAX_TARGET_SHIPS
        and distance(source.position, target.position) <= FOUR_PLAYER_LOW_THRESHOLD_STATIC_MAX_DISTANCE
    )


def _selective_value_static_half_moves(state: GameState, targets: list[Planet]) -> list[list[float | int]]:
    moves: list[list[float | int]] = []
    reserved_neutral_targets = _own_reserved_neutral_ids(state)
    for source in state.my_planets:
        half_ships = source.ships // 2
        if half_ships < 20:
            continue
        available_targets = _unreserved_static_targets(targets, reserved_neutral_targets)
        nearest = _closest_reachable(state, source, available_targets)
        if nearest is None:
            continue
        target = _selective_value_static_target(state, source, nearest, available_targets, half_ships)
        ships = _selective_static_ships_to_send(source, target, half_ships)
        if ships <= 0:
            continue
        moves.append([source.id, angle_between(source.position, target.position), int(ships)])
        if _neutral_capture_is_reserved(target, ships):
            reserved_neutral_targets.add(target.id)
    return moves


def _unreserved_static_targets(targets: list[Planet], reserved_neutral_targets: set[int]) -> list[Planet]:
    return [target for target in targets if target.owner != -1 or target.id not in reserved_neutral_targets]


def _neutral_capture_is_reserved(target: Planet, ships: int) -> bool:
    return target.owner == -1 and ships > target.ships


def _selective_static_ships_to_send(source: Planet, target: Planet, half_ships: int) -> int:
    if target.owner == -1 and target.ships >= half_ships:
        exact_capture = int(target.ships) + 1
        if exact_capture + STATIC_VALUE_SOURCE_RESERVE <= source.ships:
            return exact_capture
        return 0
    if target.owner != -1 and target.ships >= half_ships:
        return 0
    return half_ships


def _selective_value_static_target(
    state: GameState,
    source: Planet,
    nearest: Planet,
    targets: list[Planet],
    ships: int,
) -> Planet:
    best = _best_value_static_target(state, source, targets)
    if best is None or best.id == nearest.id:
        return nearest
    if best.ships <= nearest.ships:
        return best
    if nearest.ships > ships + STATIC_VALUE_NEAREST_GARRISON_MARGIN:
        return best
    return nearest


def _best_value_static_target(state: GameState, source: Planet, targets: list[Planet]) -> Planet | None:
    best: tuple[float, Planet] | None = None
    for target in targets:
        angle = angle_between(source.position, target.position)
        if not _mission_path_is_reachable(state, source, target, angle):
            continue
        score = _static_selection_score(state, source, target)
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target)
    return best[1] if best else None


def _static_selection_score(state: GameState, source: Planet, target: Planet) -> float:
    ownership_bonus = 1.35 if target.owner not in (-1, state.player) else 1.0
    return ownership_bonus * target.production / max(1.0, target.ships + distance(source.position, target.position))


def has_static_expansion_targets(state: GameState) -> bool:
    return bool(static_expansion_targets(state))


def static_expansion_targets(state: GameState) -> list[Planet]:
    return [p for p in state.planets if p.owner != state.player and not p.is_orbiting]


def _observed_player_count(state: GameState) -> int:
    owners = {planet.owner for planet in state.initial_planets if planet.owner >= 0}
    owners.update(planet.owner for planet in state.planets if planet.owner >= 0)
    owners.update(fleet.owner for fleet in state.fleets if fleet.owner >= 0)
    return max(owners) + 1 if owners else 2


def _closest(source: Planet, targets: list[Planet]) -> Planet | None:
    if not targets:
        return None
    return min(targets, key=lambda target: (distance(source.position, target.position), target.id))


def _closest_reachable(state: GameState, source: Planet, targets: list[Planet]) -> Planet | None:
    reachable = [
        target
        for target in targets
        if _mission_path_is_reachable(state, source, target, angle_between(source.position, target.position))
    ]
    return _closest(source, reachable)


def _mission_path_is_reachable(state: GameState, source: Planet, target: Planet, angle: float) -> bool:
    return angle_reaches_target(source, target, angle)
