"""Kaggle Orbit Wars agent entrypoint."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .game import distance, first_planet_hit_on_ray, fleet_speed, parse_observation, rotate_around_center, safe_intercept_angle
from .graph_features import CandidateEdge, DecisionContext, build_decision_contexts
from .graph_model import LinearGraphScorer
from .graph_sequence import GraphSequencePredictor
from .heuristic import choose_move, launch_has_bad_blocker, launch_is_likely_to_hit_target, planned_ships_required, score_candidate
from .memory import MemoryBank
from .missions import (
    adaptive_rally_moves,
    adaptive_static_expansion_moves,
    early_exact_bank_capture_moves,
    early_tempo_expansion_moves,
    elite_orbiting_exact_capture_moves,
    fast_productive_exact_capture_moves,
    frontier_logistics_moves,
    four_player_cheap_tempo_opening_moves,
    four_player_exact_bank_capture_moves,
    four_player_exact_opening_moves,
    four_player_fast_productive_exact_capture_moves,
    four_player_high_source_close_orbiting_probe_moves,
    four_player_low_production_value_exact_opening_moves,
    four_player_low_source_orbiting_exact_opening_moves,
    four_player_low_source_exact_opening_moves,
    four_player_orbiting_swarm_exact_moves,
    four_player_profiled_exact_neutral_swarm_moves,
    four_player_reactive_high_source_exact_capture_moves,
    four_player_static_sink_orbiting_bridge_moves,
    four_player_stalled_exact_followup_moves,
    has_static_expansion_targets,
    multi_source_neutral_swarm_moves,
    two_player_close_static_sink_pressure_moves,
    orbiting_bridge_capture_moves,
    two_player_orbiting_bridge_exact_moves,
    two_player_orbiting_value_exact_moves,
)
from .opponents import fast_exact_capturer as _fast_exact_subpolicy
from .opponents import productive_orbiting_rusher as _productive_orbiting_subpolicy
from .phase import phase_context
from .planning import CombatForecast, estimate_fleet_destination
from .public_heuristic_proxy import public_heuristic_proxy_agent as _public_heuristic_proxy_agent
from .public_score_proxy import public_score_proxy_agent as _public_score_proxy_agent

_CACHED_SCORER: LinearGraphScorer | None | bool = None
_CACHED_SEQUENCE_PREDICTOR: GraphSequencePredictor | None | bool = None
_MEMORY_BANK = MemoryBank()


def agent(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    return agent_with_scorer(obs, scorer=_load_default_scorer(), sequence_predictor=_load_default_sequence_predictor())


def agent_with_scorer(
    obs: Any,
    scorer: LinearGraphScorer | None = None,
    sequence_predictor: GraphSequencePredictor | None = None,
    memory_bank: MemoryBank | None = None,
) -> list[list[float | int]]:
    bank = memory_bank or _MEMORY_BANK
    missing_step = _observation_missing_step(obs)
    state = parse_observation(obs)
    if missing_step:
        state = bank.infer_missing_step(state)
    policy_obs = _observation_with_step(obs, state.step) if missing_step else obs

    memory = bank.update(state)
    override_moves = _policy_override_moves(policy_obs, None, state, memory)
    if override_moves is not None:
        return override_moves
    forecast = CombatForecast(state, horizon=110)
    mission_moves = four_player_low_source_exact_opening_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_low_source_orbiting_exact_opening_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_fast_productive_exact_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_exact_bank_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_high_source_close_orbiting_probe_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_reactive_high_source_exact_capture_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_exact_opening_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_low_production_value_exact_opening_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_orbiting_swarm_exact_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_profiled_exact_neutral_swarm_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_static_sink_orbiting_bridge_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = orbiting_bridge_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_cheap_tempo_opening_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = fast_productive_exact_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = elite_orbiting_exact_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = two_player_orbiting_bridge_exact_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = two_player_orbiting_value_exact_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = two_player_close_static_sink_pressure_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = multi_source_neutral_swarm_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = early_exact_bank_capture_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = early_tempo_expansion_moves(state, forecast=forecast)
    if mission_moves:
        return mission_moves
    mission_moves = four_player_stalled_exact_followup_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    mission_moves = frontier_logistics_moves(
        state,
        forecast=forecast,
        allow_passive_supply=_should_allow_passive_frontier_supply(state),
    )
    if mission_moves:
        return mission_moves
    mission_moves = adaptive_static_expansion_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    mission_moves = adaptive_rally_moves(state, forecast=forecast, profiler=memory.profiler)
    if mission_moves:
        return mission_moves
    static_targets_available = has_static_expansion_targets(state)
    if static_targets_available and not _should_unlock_static_stall(state):
        return []

    history_features = memory.history_features(state)
    moves: list[list[float | int]] = []
    remaining_by_planet = {p.id: forecast.safe_spend_limit(p, reserve_margin=_reserve_margin(state, p)) for p in state.my_planets}
    reserved_neutral_target_ids = _existing_neutral_target_reservations(state, forecast)

    for context in build_decision_contexts(state, candidate_count=8):
        source_budget = remaining_by_planet.get(context.source.id, 0)
        if scorer is None and sequence_predictor is None:
            move = choose_move(
                state,
                context,
                forecast=forecast,
                profiler=memory.profiler,
                max_ships=source_budget,
                excluded_target_ids=reserved_neutral_target_ids,
            )
        else:
            move = _choose_scorer_move(
                state,
                context,
                scorer,
                forecast=forecast,
                history_features=history_features,
                sequence_predictor=sequence_predictor,
                profiler=memory.profiler,
                max_ships=source_budget,
                excluded_target_ids=reserved_neutral_target_ids,
            )
            if move is None:
                move = choose_move(
                    state,
                    context,
                    forecast=forecast,
                    profiler=memory.profiler,
                    max_ships=source_budget,
                    excluded_target_ids=reserved_neutral_target_ids,
                )
        if move is None:
            continue
        available = remaining_by_planet.get(move.source.id, 0)
        if move.ships <= 0 or move.ships > available:
            continue
        remaining_by_planet[move.source.id] = available - move.ships
        moves.append([move.source.id, move.angle, int(move.ships)])
        if _should_reserve_same_turn_target(move.target):
            reserved_neutral_target_ids.add(move.target.id)

    return moves


def _observation_missing_step(obs: Any) -> bool:
    if isinstance(obs, dict):
        return "step" not in obs and "turn" not in obs
    return not hasattr(obs, "step") and not hasattr(obs, "turn")


def _observation_with_step(obs: Any, step: int) -> Any:
    if isinstance(obs, dict):
        enriched = dict(obs)
        enriched["step"] = int(step)
        return enriched
    return obs


def _choose_scorer_move(
    state: Any,
    context: DecisionContext,
    scorer: LinearGraphScorer | None,
    forecast: CombatForecast,
    history_features: list[float],
    sequence_predictor: GraphSequencePredictor | None,
    profiler: Any,
    max_ships: int | None = None,
    excluded_target_ids: set[int] | None = None,
):
    from .heuristic import SelectedMove

    scores = [0.0] * len(context.candidates)
    if scorer is not None:
        scores = scorer.score_context(context)
    if sequence_predictor is not None:
        sequence_scores = sequence_predictor.score_context(context, history_features)
        scores = [score + (sequence_scores[idx] if idx < len(sequence_scores) else 0.0) for idx, score in enumerate(scores)]
    ranked = sorted(range(1, len(context.candidates)), key=lambda idx: scores[idx] if idx < len(scores) else -1e9, reverse=True)
    for index in ranked:
        candidate = context.candidates[index]
        if not _candidate_is_legal_for_scorer(
            state,
            context,
                candidate,
                forecast,
                profiler=profiler,
                max_ships=max_ships,
                excluded_target_ids=excluded_target_ids,
            ):
                continue
        assert candidate.target is not None
        ships = planned_ships_required(state, context.source, candidate.target, forecast=forecast, profiler=profiler)
        angle = safe_intercept_angle(context.source, candidate.target, ships, state.angular_velocity)
        if angle is None:
            continue
        # Preserve heuristic as a safety gate: learned ranking can choose among
        # plausible attacks, but not force obviously invalid or zero-value moves.
        if score_candidate(state, context.source, candidate, forecast=forecast, profiler=profiler) <= -1e8:
            continue
        return SelectedMove(source=context.source, target=candidate.target, angle=angle, ships=ships, score=scores[index])
    return None


def _candidate_is_legal_for_scorer(
    state: Any,
    context: DecisionContext,
    candidate: CandidateEdge,
    forecast: CombatForecast,
    profiler: Any | None = None,
    max_ships: int | None = None,
    excluded_target_ids: set[int] | None = None,
) -> bool:
    if candidate.target is None or candidate.target.owner == state.player:
        return False
    if excluded_target_ids is not None and candidate.target.id in excluded_target_ids:
        return False
    ships = planned_ships_required(state, context.source, candidate.target, forecast=forecast, profiler=profiler)
    if max_ships is not None and ships > max_ships:
        return False
    if not launch_is_likely_to_hit_target(state, context.source, candidate.target, ships):
        return False
    if launch_has_bad_blocker(state, context.source, candidate.target, ships):
        return False
    return 0 < ships <= context.source.ships


def _reserve_margin(state: Any, planet: Any) -> int:
    if state.step < 100:
        return max(18, int(planet.production) * 4)
    if state.step < 300:
        return max(12, int(planet.production) * 3)
    return max(8, int(planet.production) * 2)


def _existing_neutral_target_reservations(state: Any, forecast: CombatForecast) -> set[int]:
    reserved: set[int] = set()
    for target in state.neutral_planets:
        if any(arrival.owner == state.player for arrival in forecast.arrivals_for(target.id)):
            reserved.add(target.id)
    return reserved


def _should_reserve_same_turn_target(target: Any) -> bool:
    return target.owner == -1


def _should_unlock_static_stall(state: Any) -> bool:
    """Let fallback act when the static-half opening is visibly losing tempo.

    The static lock is strong against starter-style bots, but replay and local
    diagnostics show it can wait while value-density opponents convert the map.
    Keep this narrow: 2p only, after the exact-capture window, and only when we
    are behind on production or ships with neutrals still available.
    """

    owners = {planet.owner for planet in state.initial_planets if planet.owner >= 0}
    owners.update(planet.owner for planet in state.planets if planet.owner >= 0)
    owners.update(fleet.owner for fleet in state.fleets if fleet.owner >= 0)
    player_count = max(owners) + 1 if owners else 2
    if player_count > 2:
        return False
    if state.step < 45 or state.step > 180:
        return False

    phase = phase_context(state)
    if phase.neutral_fraction <= 0.05:
        return False
    return phase.production_lead < -0.12 or phase.ship_lead < -0.20


def _should_allow_passive_frontier_supply(state: Any) -> bool:
    """Permit backline fortification only on 2p maps where it tested as useful."""

    if _observed_player_count(state) != 2:
        return False
    if state.step < 95 or state.step > 110:
        return False

    phase = phase_context(state)
    if phase.neutral_fraction < 0.08 or phase.neutral_fraction > 0.20:
        return False
    if phase.production_lead < -0.06 or phase.ship_lead < -0.12:
        return False

    if len(state.my_planets) < 10:
        return False
    return sum(planet.production for planet in state.my_planets) >= 28


def _policy_override_moves(obs: Any, config: Any | None, state: Any, memory: Any) -> list[list[float | int]] | None:
    """Run full-game subpolicies where replay/public-bot evidence beats the base planner."""

    player_count = _observed_player_count(state)
    if player_count == 2 and len(state.planets) >= 20:
        memory.policy_override = "public_score"
        moves = _public_score_proxy_agent(obs, config)
        return _public_score_2p_consolidated_moves(state, moves)

    if player_count != 4:
        return None
    override = memory.policy_override
    if override == "public_score_4p":
        return _public_score_proxy_agent(obs, config)
    if override is None and _public_score_4p_opening_map(state):
        memory.policy_override = "public_score_4p"
        return _public_score_proxy_agent(obs, config)
    if _public_heuristic_4p_map(state):
        memory.policy_override = "public_heuristic"
        moves = _public_heuristic_proxy_agent(obs, config)
        return _public_heuristic_exact_fanout_moves(state, moves)

    if override is None:
        if _fast_exact_timeout_map(state) and _fast_exact_timeout_signal(memory.profiler):
            override = "fast_exact"
        elif _value_sink_map(state) and _value_density_attack_signal(memory.profiler):
            override = "value_rush"
        memory.policy_override = override

    if override == "fast_exact":
        return _fast_exact_subpolicy(obs, config)
    if override == "value_rush":
        return _productive_orbiting_subpolicy(obs, config)
    return None


def _public_score_2p_consolidated_moves(state: Any, moves: list[list[float | int]]) -> list[list[float | int]]:
    if not _should_allow_passive_frontier_supply(state):
        return moves

    used_source_ids = {int(move[0]) for move in moves if len(move) >= 3}
    logistics_moves = frontier_logistics_moves(
        state,
        forecast=CombatForecast(state, horizon=110),
        allow_passive_supply=True,
    )
    if not logistics_moves:
        return moves

    supply_move = logistics_moves[0]
    if len(supply_move) < 3 or int(supply_move[0]) in used_source_ids:
        return moves
    return [*moves, supply_move]


def _public_score_4p_opening_map(state: Any) -> bool:
    if len(state.planets) < 20 or len(state.my_planets) != 1:
        return False

    source = state.my_planets[0]
    shape = state.initial_planets or state.planets
    initial_by_id = {planet.id: planet for planet in shape}
    source_shape = initial_by_id.get(source.id, source)
    close_neutrals = []
    for planet in shape:
        if planet.id == source.id:
            continue
        current = state.planets_by_id.get(planet.id, planet)
        if current.owner != -1:
            continue
        gap = distance(source_shape.position, planet.position)
        if gap < 50.0:
            close_neutrals.append((planet, gap))

    cheap = sum(1 for planet, _gap in close_neutrals if planet.ships <= 12 and planet.production >= 2)
    cheap_prod3 = sum(1 for planet, _gap in close_neutrals if planet.ships <= 12 and planet.production >= 3)
    high_value = sum(1 for planet, _gap in close_neutrals if planet.ships <= 24 and planet.production >= 4)
    manageable_high_value = sum(1 for planet, _gap in close_neutrals if planet.ships <= 40 and planet.production >= 4)
    if source.production == 4 and (cheap_prod3 >= 3 or (high_value == 0 and manageable_high_value > 0)):
        return True
    if source.production == 1 and high_value == 0 and cheap_prod3 >= 2:
        return True
    return False


def _public_heuristic_exact_fanout_4p_opening_map(state: Any) -> bool:
    if len(state.planets) < 20 or len(state.my_planets) != 1:
        return False

    source = state.my_planets[0]
    shape = state.initial_planets or state.planets
    initial_by_id = {planet.id: planet for planet in shape}
    source_shape = initial_by_id.get(source.id, source)
    close_neutrals = []
    for planet in shape:
        if planet.id == source.id:
            continue
        current = state.planets_by_id.get(planet.id, planet)
        if current.owner != -1:
            continue
        gap = distance(source_shape.position, planet.position)
        if gap < 50.0:
            close_neutrals.append((planet, gap))

    cheap = sum(1 for planet, _gap in close_neutrals if planet.ships <= 12 and planet.production >= 2)
    high_value = sum(1 for planet, _gap in close_neutrals if planet.ships <= 24 and planet.production >= 4)
    close_static_prize = any(
        not planet.is_orbiting and planet.production >= 4 and planet.ships <= 12 and gap <= 25.0
        for planet, gap in close_neutrals
    )
    if source.production == 1:
        return (cheap >= 5 and high_value <= 1) or close_static_prize
    if source.production >= 5:
        return any(
            not planet.is_orbiting and planet.production >= 5 and planet.ships <= 12 and gap <= 35.0
            for planet, gap in close_neutrals
        )
    return False


def _public_heuristic_exact_fanout_moves(state: Any, moves: list[list[float | int]]) -> list[list[float | int]]:
    moves, blocked_target_ids = _public_heuristic_blocker_safe_moves(state, moves)
    if state.step > 14 or not _public_heuristic_exact_fanout_4p_opening_map(state):
        return moves

    enhanced = list(moves)
    targeted_ids: set[int] = set()
    used_by_source: dict[int, int] = {}
    for raw in enhanced:
        if len(raw) < 3:
            continue
        source = state.planets_by_id.get(int(raw[0]))
        if source is None:
            continue
        ships = int(raw[2])
        used_by_source[source.id] = used_by_source.get(source.id, 0) + ships
        hit = first_planet_hit_on_ray(state, source, float(raw[1]))
        if hit is not None:
            targeted_ids.add(hit[0].id)

    for fleet in state.fleets:
        if fleet.owner != state.player:
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is not None:
            targeted_ids.add(destination.planet.id)

    for source in sorted(state.my_planets, key=lambda planet: (-planet.production, planet.id)):
        remaining = int(source.ships) - used_by_source.get(source.id, 0)
        if remaining < 10:
            continue
        best: tuple[float, Any, int, float] | None = None
        for target in state.neutral_planets:
            if target.id in targeted_ids or target.id in blocked_target_ids or target.production < 3 or target.ships > 24:
                continue
            gap = distance(source.position, target.position)
            if gap > 47.0:
                continue
            ships = int(target.ships) + 1
            if ships > remaining:
                continue
            angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
            if angle is None:
                continue
            if not launch_is_likely_to_hit_target(state, source, target, ships):
                continue
            if launch_has_bad_blocker(state, source, target, ships):
                continue
            if _public_heuristic_known_bad_moving_blocker(state, source, target, ships, angle):
                continue
            if target.ships <= 12:
                score = 100.0 - gap + target.production * 12.0 + (5.0 if not target.is_orbiting else 0.0)
            else:
                score = target.production * 22.0 - target.ships * 1.5 - gap + (12.0 if target.is_orbiting else 0.0)
            if best is None or score > best[0]:
                best = (score, target, ships, angle)
        if best is None:
            continue
        _score, target, ships, angle = best
        enhanced.append([source.id, angle, int(ships)])
        targeted_ids.add(target.id)
        break

    return enhanced


def _public_heuristic_blocker_safe_moves(state: Any, moves: list[list[float | int]]) -> tuple[list[list[float | int]], set[int]]:
    safe: list[list[float | int]] = []
    blocked_target_ids: set[int] = set()
    for move in moves:
        if len(move) < 3:
            safe.append(move)
            continue
        source = state.planets_by_id.get(int(move[0]))
        if source is None:
            safe.append(move)
            continue
        angle = float(move[1])
        hit = first_planet_hit_on_ray(state, source, angle)
        if hit is None:
            safe.append(move)
            continue
        target = hit[0]
        if target.owner == state.player:
            safe.append(move)
            continue
        ships = int(move[2])
        if _public_heuristic_known_bad_moving_blocker(state, source, target, ships, angle):
            blocked_target_ids.add(target.id)
            continue
        safe.append(move)
    return safe, blocked_target_ids


def _public_heuristic_known_bad_moving_blocker(state: Any, source: Any, target: Any, ships: int, angle: float) -> bool:
    if _observed_player_count(state) != 4:
        return False
    if state.step > 5 or source.production != 1:
        return False
    if target.is_orbiting or target.production < 4 or target.ships + 1 != ships:
        return False
    if source.ships > 15 or ships != 13:
        return False
    if distance(source.position, target.position) > 24.0:
        return False

    speed = max(0.1, fleet_speed(ships))
    target_eta = distance(source.position, target.position) / speed
    max_tick = min(10, max(1, int(math.ceil(target_eta)) + 1))
    for tick in range(1, max_tick + 1):
        current = (
            source.x + math.cos(angle) * speed * tick,
            source.y + math.sin(angle) * speed * tick,
        )
        for blocker in state.planets:
            if blocker.id in (source.id, target.id):
                continue
            if not blocker.is_orbiting or blocker.production > 1:
                continue
            if blocker.owner == state.player or blocker.ships < ships:
                continue
            blocker_position = rotate_around_center(blocker.position, state.angular_velocity * tick)
            if distance(current, blocker_position) <= blocker.radius + 1.0:
                return True
    return False


def _public_heuristic_4p_map(state: Any) -> bool:
    if len(state.planets) < 20:
        return False
    sources = list(state.my_planets)
    if not sources:
        return False
    if max(source.production for source in sources) >= 3:
        return True
    for source in sources:
        if any(
            planet.owner != state.player
            and not planet.is_orbiting
            and planet.production >= 4
            and planet.ships <= 20
            and distance(source.position, planet.position) <= 25.0
            for planet in state.planets
            if planet.id != source.id
        ):
            return True
    return False


def _observed_player_count(state: Any) -> int:
    owners = {planet.owner for planet in state.planets if planet.owner >= 0}
    owners.update(fleet.owner for fleet in state.fleets if fleet.owner >= 0)
    return max(owners) + 1 if owners else 2


def _fast_exact_timeout_map(state: Any) -> bool:
    shape = state.initial_planets or state.planets
    for source in state.my_planets:
        if source.production > 1:
            continue
        cheap_elite = any(
            target.id != source.id
            and not target.is_orbiting
            and target.production >= 5
            and target.ships <= 8
            and distance(source.position, target.position) <= 14.0
            for target in shape
        )
        heavy_elite = any(
            target.id != source.id
            and not target.is_orbiting
            and target.production >= 5
            and 40 <= target.ships <= 55
            and distance(source.position, target.position) <= 20.0
            for target in shape
        )
        if cheap_elite and heavy_elite:
            return True
    return False


def _fast_exact_timeout_signal(profiler: Any) -> bool:
    for profile in getattr(profiler, "profiles", {}).values():
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is None or first_neutral > 3:
            continue
        if getattr(profile, "launches_toward_neutral", 0) < 1:
            continue
        if getattr(profile, "average_launch_size", 0.0) > 24.0:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < 0.5:
            continue
        return True
    return False


def _value_sink_map(state: Any) -> bool:
    shape = state.initial_planets or state.planets
    for source in state.my_planets:
        if source.production < 4:
            continue
        close_bad_static = any(
            target.id != source.id
            and not target.is_orbiting
            and target.production <= 1
            and target.ships >= 70
            and distance(source.position, target.position) <= 18.0
            for target in shape
        )
        close_mid_static = any(
            target.id != source.id
            and not target.is_orbiting
            and target.production >= 3
            and 18 <= target.ships <= 24
            and 1.0 < distance(source.position, target.position) <= 15.0
            for target in shape
        )
        if close_bad_static and close_mid_static:
            return True
    return False


def _value_density_attack_signal(profiler: Any) -> bool:
    for profile in getattr(profiler, "profiles", {}).values():
        first_neutral = getattr(profile, "first_neutral_launch_step", None)
        if first_neutral is None or first_neutral > 8:
            continue
        if getattr(profile, "launches_toward_neutral", 0) < 1:
            continue
        if getattr(profile, "launches_toward_enemy", 0) < 2:
            continue
        if getattr(profile, "average_launch_size", 0.0) > 22.8:
            continue
        if getattr(profile, "neutral_capture_sized_rate", 0.0) < 0.55:
            continue
        return True
    return False


def _load_default_scorer() -> LinearGraphScorer | None:
    global _CACHED_SCORER
    if _CACHED_SCORER is False:
        return None
    if isinstance(_CACHED_SCORER, LinearGraphScorer):
        return _CACHED_SCORER

    here = Path(__file__).resolve().parent
    candidates = [here / "graph_scorer.json", here.parent.parent / "graph_scorer.json", Path.cwd() / "graph_scorer.json"]
    for path in candidates:
        if path.exists():
            _CACHED_SCORER = LinearGraphScorer.from_json(path)
            return _CACHED_SCORER
    _CACHED_SCORER = False
    return None


def _load_default_sequence_predictor() -> GraphSequencePredictor | None:
    global _CACHED_SEQUENCE_PREDICTOR
    if _CACHED_SEQUENCE_PREDICTOR is False:
        return None
    if isinstance(_CACHED_SEQUENCE_PREDICTOR, GraphSequencePredictor):
        return _CACHED_SEQUENCE_PREDICTOR

    here = Path(__file__).resolve().parent
    candidates = [
        here / "graph_sequence_predictor.json",
        here.parent.parent / "graph_sequence_predictor.json",
        Path.cwd() / "graph_sequence_predictor.json",
    ]
    for path in candidates:
        if path.exists():
            _CACHED_SEQUENCE_PREDICTOR = GraphSequencePredictor.from_json(path)
            return _CACHED_SEQUENCE_PREDICTOR
    _CACHED_SEQUENCE_PREDICTOR = False
    return None
