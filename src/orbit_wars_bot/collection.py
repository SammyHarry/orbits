"""Imitation data collection helpers."""

from __future__ import annotations

import math
from typing import Any, Iterable

from .game import angle_between
from .game import parse_observation
from .graph_features import build_decision_contexts
from .labeling import examples_from_observation
from .labeling import best_heuristic_index
from .memory import AgentMemory
from .graph_sequence import SequenceTrainingExample
from .replay import iter_replay_agent_steps
from .training import TrainingExample


def collect_examples_from_observations(observations: Iterable[Any], candidate_count: int = 8) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for obs in observations:
        examples.extend(examples_from_observation(obs, candidate_count=candidate_count))
    return examples


def collect_sequence_examples_from_observations(
    observations: Iterable[Any],
    candidate_count: int = 8,
) -> list[SequenceTrainingExample]:
    examples: list[SequenceTrainingExample] = []
    memory = AgentMemory()
    for obs in observations:
        state = parse_observation(obs)
        memory.update(state)
        history_features = memory.history_features(state)
        for context in build_decision_contexts(state, candidate_count=candidate_count):
            examples.append(
                SequenceTrainingExample(
                    history_features=history_features,
                    candidate_features=[candidate.features for candidate in context.candidates],
                    label_index=best_heuristic_index(state, context),
                )
            )
    return examples


def collect_action_sequence_examples_from_replay(
    replay: Any,
    candidate_count: int = 8,
    include_noop: bool = True,
    player_indices: set[int] | None = None,
) -> list[SequenceTrainingExample]:
    examples: list[SequenceTrainingExample] = []
    memories: dict[int, AgentMemory] = {}
    for row in iter_replay_agent_steps(replay):
        if player_indices is not None and row.player_index not in player_indices:
            continue
        obs = _observation_with_player(row.observation, row.player_index)
        state = parse_observation(obs)
        memory = memories.setdefault(state.player, AgentMemory())
        memory.update(state)
        history_features = memory.history_features(state)
        action_by_source = _action_by_source(row.action)

        for context in build_decision_contexts(state, candidate_count=candidate_count):
            label_index = _label_index_for_source_action(context, action_by_source.get(context.source.id))
            if label_index == 0 and not include_noop:
                continue
            examples.append(
                SequenceTrainingExample(
                    history_features=history_features,
                    candidate_features=[candidate.features for candidate in context.candidates],
                    label_index=label_index,
                )
            )
    return examples


def _observation_with_player(observation: Any, player_index: int) -> Any:
    if isinstance(observation, dict):
        copied = dict(observation)
        copied.setdefault("player", player_index)
        copied.setdefault("step", copied.get("turn", 0))
        return copied
    return observation


def _action_by_source(action: Any) -> dict[int, list[float | int]]:
    moves: dict[int, list[float | int]] = {}
    if not isinstance(action, list):
        return moves
    for move in action:
        if not isinstance(move, list) or len(move) < 3:
            continue
        try:
            source_id = int(move[0])
            ships = int(move[2])
        except (TypeError, ValueError):
            continue
        if ships <= 0:
            continue
        previous = moves.get(source_id)
        if previous is None or ships > int(previous[2]):
            moves[source_id] = move
    return moves


def _label_index_for_source_action(context: Any, move: list[float | int] | None) -> int:
    if move is None:
        return 0
    try:
        action_angle = float(move[1])
    except (TypeError, ValueError):
        return 0

    best_index = 0
    best_delta = math.inf
    for index, candidate in enumerate(context.candidates[1:], start=1):
        if candidate.target is None:
            continue
        target_angle = angle_between(context.source.position, candidate.target.position)
        delta = _angle_delta(action_angle, target_angle)
        if delta < best_delta:
            best_delta = delta
            best_index = index
    return best_index


def _angle_delta(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))
