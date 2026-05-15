"""Decision explanations for local debugging and replay analysis."""

from __future__ import annotations

from typing import Any

from .game import parse_observation
from .graph_features import build_decision_contexts
from .heuristic import planned_ships_required, score_candidate
from .memory import AgentMemory
from .missions import adaptive_static_expansion_moves, early_tempo_expansion_moves, has_static_expansion_targets
from .phase import phase_context
from .planning import CombatForecast


def explain_decision(obs: Any, candidate_count: int = 8) -> dict[str, Any]:
    """Explain which decision layer would act and why candidates score as they do."""

    state = parse_observation(obs)
    memory = AgentMemory().update(state)
    forecast = CombatForecast(state, horizon=110)
    phase = phase_context(state)

    early = early_tempo_expansion_moves(state, forecast=forecast)
    static = adaptive_static_expansion_moves(state)
    if early:
        layer = "early_tempo"
        moves = early
    elif static or has_static_expansion_targets(state):
        layer = "static_expansion"
        moves = static
    else:
        layer = "fallback"
        moves = []

    return {
        "step": state.step,
        "player": state.player,
        "layer": layer,
        "moves": moves,
        "phase": {
            "time": round(phase.time, 3),
            "expansion": round(phase.expansion, 3),
            "contest": round(phase.contest, 3),
            "attack": round(phase.attack, 3),
            "defense": round(phase.defense, 3),
            "endgame": round(phase.endgame, 3),
            "travel_urgency": round(phase.travel_urgency, 3),
        },
        "sources": _source_explanations(state, forecast, candidate_count, memory),
    }


def _source_explanations(state: Any, forecast: CombatForecast, candidate_count: int, memory: AgentMemory) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    phase = phase_context(state)
    for context in build_decision_contexts(state, candidate_count=candidate_count):
        candidates: list[dict[str, Any]] = []
        for index, candidate in enumerate(context.candidates):
            if candidate.target is None:
                candidates.append({"index": index, "target": None, "score": 0.0, "reason": "noop"})
                continue
            ships = planned_ships_required(state, context.source, candidate.target, forecast=forecast)
            score = score_candidate(state, context.source, candidate, forecast=forecast, phase=phase)
            candidates.append(
                {
                    "index": index,
                    "target": candidate.target.id,
                    "owner": candidate.target.owner,
                    "ships_required": ships,
                    "source_ships": context.source.ships,
                    "distance": round(candidate.distance, 2),
                    "score": round(score, 4),
                    "predicted_enemy_pressure": round(
                        memory.profiler.predicted_pressure_on_planet(state, candidate.target.id), 3
                    ),
                    "reason": _candidate_reason(score, ships, context.source.ships),
                }
            )
        rows.append({"source": context.source.id, "ships": context.source.ships, "candidates": candidates})
    return rows


def _candidate_reason(score: float, ships_required: int, source_ships: int) -> str:
    if ships_required > source_ships:
        return "insufficient_ships"
    if score <= -1e8:
        return "safety_or_value_reject"
    if score <= 0:
        return "non_positive_value"
    return "candidate"
