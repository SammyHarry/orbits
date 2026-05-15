"""Compact graph-sequence scorer for offline opponent-model experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, Mapping

from .graph_features import DecisionContext


@dataclass(frozen=True)
class SequenceTrainingExample:
    history_features: list[float]
    candidate_features: list[list[float]]
    label_index: int


@dataclass(frozen=True)
class GraphSequencePredictor:
    """Serializable sequence-conditioned candidate scorer.

    This is a compact stand-in for a heavier GNN-RNN. Offline tooling can train
    richer models, then distill them into these sparse weights for Kaggle eval.
    """

    history_weights: Mapping[int, float] = field(default_factory=dict)
    candidate_weights: Mapping[int, float] = field(default_factory=dict)
    interaction_weights: Mapping[str, float] = field(default_factory=dict)
    bias: float = 0.0

    def score_context(self, context: DecisionContext, history_features: list[float]) -> list[float]:
        return self.score_features(history_features, [candidate.features for candidate in context.candidates])

    def score_features(self, history_features: list[float], candidate_features: list[list[float]]) -> list[float]:
        base = self.bias + _sparse_dot(history_features, self.history_weights)
        return [
            base + _sparse_dot(features, self.candidate_weights) + _interaction_dot(history_features, features, self.interaction_weights)
            for features in candidate_features
        ]

    @classmethod
    def from_json(cls, path: str | Path) -> "GraphSequencePredictor":
        data = json.loads(Path(path).read_text())
        return cls(
            history_weights=_parse_sparse_weights(data.get("history_weights", {})),
            candidate_weights=_parse_sparse_weights(data.get("candidate_weights", {})),
            interaction_weights=_parse_interaction_weights(data.get("interaction_weights", {})),
            bias=float(data.get("bias", 0.0)),
        )

    def to_json(self, path: str | Path) -> None:
        data = {
            "history_weights": {str(k): float(v) for k, v in self.history_weights.items()},
            "candidate_weights": {str(k): float(v) for k, v in self.candidate_weights.items()},
            "interaction_weights": {str(k): float(v) for k, v in self.interaction_weights.items()},
            "bias": float(self.bias),
        }
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def train_sequence_perceptron(
    examples: Iterable[SequenceTrainingExample],
    epochs: int = 5,
    learning_rate: float = 0.5,
) -> GraphSequencePredictor:
    rows = list(examples)
    history_weights: list[float] = []
    candidate_weights: list[float] = []
    interaction_weights: dict[str, float] = {}
    for row in rows:
        _ensure_len(history_weights, len(row.history_features))
        for features in row.candidate_features:
            _ensure_len(candidate_weights, len(features))

    for _ in range(max(1, epochs)):
        for row in rows:
            if not row.candidate_features:
                continue
            label = min(max(0, row.label_index), len(row.candidate_features) - 1)
            scores = _score_dense(row.history_features, row.candidate_features, history_weights, candidate_weights, interaction_weights)
            pred = max(range(len(scores)), key=lambda idx: scores[idx])
            if pred == label:
                continue
            _add_scaled(candidate_weights, row.candidate_features[label], learning_rate)
            _add_scaled(candidate_weights, row.candidate_features[pred], -learning_rate)
            _add_interactions(interaction_weights, row.history_features, row.candidate_features[label], learning_rate)
            _add_interactions(interaction_weights, row.history_features, row.candidate_features[pred], -learning_rate)

    return GraphSequencePredictor(
        history_weights={idx: value for idx, value in enumerate(history_weights) if abs(value) > 1e-12},
        candidate_weights={idx: value for idx, value in enumerate(candidate_weights) if abs(value) > 1e-12},
        interaction_weights={key: value for key, value in interaction_weights.items() if abs(value) > 1e-12},
    )


def read_sequence_jsonl(path: str | Path) -> list[SequenceTrainingExample]:
    examples: list[SequenceTrainingExample] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(
            SequenceTrainingExample(
                history_features=[float(v) for v in row["history_features"]],
                candidate_features=[[float(v) for v in features] for features in row["candidate_features"]],
                label_index=int(row["label_index"]),
            )
        )
    return examples


def write_sequence_jsonl(path: str | Path, examples: Iterable[SequenceTrainingExample]) -> None:
    with Path(path).open("w") as handle:
        for example in examples:
            handle.write(
                json.dumps(
                    {
                        "history_features": example.history_features,
                        "candidate_features": example.candidate_features,
                        "label_index": example.label_index,
                    }
                )
                + "\n"
            )


def _score_dense(
    history_features: list[float],
    candidate_features: list[list[float]],
    history_weights: list[float],
    candidate_weights: list[float],
    interaction_weights: Mapping[str, float],
) -> list[float]:
    base = _dense_dot(history_features, history_weights)
    return [
        base + _dense_dot(features, candidate_weights) + _interaction_dot(history_features, features, interaction_weights)
        for features in candidate_features
    ]


def _parse_sparse_weights(raw: Mapping[str | int, float]) -> dict[int, float]:
    return {int(k): float(v) for k, v in raw.items()}


def _parse_interaction_weights(raw: Mapping[str, float]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for key, value in raw.items():
        h_idx, c_idx = _parse_interaction_key(str(key))
        parsed[f"{h_idx}:{c_idx}"] = float(value)
    return parsed


def _sparse_dot(features: list[float], weights: Mapping[int, float]) -> float:
    return sum(features[index] * weight for index, weight in weights.items() if 0 <= index < len(features))


def _interaction_dot(history_features: list[float], candidate_features: list[float], weights: Mapping[str, float]) -> float:
    total = 0.0
    for key, weight in weights.items():
        h_idx, c_idx = _parse_interaction_key(key)
        if 0 <= h_idx < len(history_features) and 0 <= c_idx < len(candidate_features):
            total += history_features[h_idx] * candidate_features[c_idx] * weight
    return total


def _dense_dot(features: list[float], weights: list[float]) -> float:
    return sum(value * weights[index] for index, value in enumerate(features) if index < len(weights))


def _ensure_len(values: list[float], size: int) -> None:
    if size > len(values):
        values.extend([0.0] * (size - len(values)))


def _add_scaled(weights: list[float], features: list[float], scale: float) -> None:
    _ensure_len(weights, len(features))
    for index, value in enumerate(features):
        weights[index] += value * scale


def _add_interactions(weights: dict[str, float], history_features: list[float], candidate_features: list[float], scale: float) -> None:
    for h_idx, h_value in enumerate(history_features):
        if h_value == 0.0:
            continue
        for c_idx, c_value in enumerate(candidate_features):
            if c_value == 0.0:
                continue
            key = f"{h_idx}:{c_idx}"
            weights[key] = weights.get(key, 0.0) + scale * h_value * c_value


def _parse_interaction_key(key: str) -> tuple[int, int]:
    left, right = key.split(":", 1)
    return int(left), int(right)
