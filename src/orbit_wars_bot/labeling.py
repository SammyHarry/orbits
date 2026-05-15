"""Create imitation-learning examples from heuristic decisions."""

from __future__ import annotations

from typing import Any

from .game import GameState, parse_observation
from .graph_features import DecisionContext, build_decision_contexts
from .heuristic import score_candidate
from .training import TrainingExample


def examples_from_observation(obs: Any, candidate_count: int = 8) -> list[TrainingExample]:
    return examples_from_state(parse_observation(obs), candidate_count=candidate_count)


def examples_from_state(state: GameState, candidate_count: int = 8) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for context in build_decision_contexts(state, candidate_count=candidate_count):
        label_index = best_heuristic_index(state, context)
        examples.append(TrainingExample(candidate_features=[c.features for c in context.candidates], label_index=label_index))
    return examples


def best_heuristic_index(state: GameState, context: DecisionContext) -> int:
    if not context.candidates:
        return 0
    best_index = 0
    best_score = 0.0
    for index, candidate in enumerate(context.candidates[1:], start=1):
        score = score_candidate(state, context.source, candidate)
        if score > best_score:
            best_score = score
            best_index = index
    return best_index
