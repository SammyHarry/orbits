"""Offline graph-edge ranker for GNN-style augmented candidate rows."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, Mapping

from .training import TrainingExample


@dataclass(frozen=True)
class LinearGraphEdgeRanker:
    feature_weights: Mapping[int, float] = field(default_factory=dict)
    bias: float = 0.0

    def score_rows(self, rows: list[list[float]]) -> list[float]:
        return [self.bias + _sparse_dot(row, self.feature_weights) for row in rows]

    def best_index(self, rows: list[list[float]]) -> int:
        scores = self.score_rows(rows)
        if not scores:
            return 0
        return max(range(len(scores)), key=lambda index: scores[index])

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearGraphEdgeRanker":
        data = json.loads(Path(path).read_text())
        return cls(
            feature_weights={int(k): float(v) for k, v in data.get("feature_weights", {}).items()},
            bias=float(data.get("bias", 0.0)),
        )

    def to_json(self, path: str | Path) -> None:
        data = {
            "feature_weights": {str(k): float(v) for k, v in self.feature_weights.items()},
            "bias": float(self.bias),
        }
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def train_graph_edge_ranker(
    examples: Iterable[TrainingExample],
    epochs: int = 5,
    learning_rate: float = 0.5,
) -> LinearGraphEdgeRanker:
    rows = list(examples)
    weights: list[float] = []
    for example in rows:
        for features in example.candidate_features:
            if len(features) > len(weights):
                weights.extend([0.0] * (len(features) - len(weights)))

    for _ in range(max(1, epochs)):
        for example in rows:
            if not example.candidate_features:
                continue
            label = min(max(0, example.label_index), len(example.candidate_features) - 1)
            pred = _best_index(example.candidate_features, weights)
            if pred == label:
                continue
            _add_scaled(weights, example.candidate_features[label], learning_rate)
            _add_scaled(weights, example.candidate_features[pred], -learning_rate)

    sparse = {idx: value for idx, value in enumerate(weights) if abs(value) > 1e-12}
    return LinearGraphEdgeRanker(feature_weights=sparse)


def _best_index(candidate_features: list[list[float]], weights: list[float]) -> int:
    return max(range(len(candidate_features)), key=lambda idx: _dense_dot(candidate_features[idx], weights))


def _dense_dot(features: list[float], weights: list[float]) -> float:
    return sum(value * weights[idx] for idx, value in enumerate(features) if idx < len(weights))


def _sparse_dot(features: list[float], weights: Mapping[int, float]) -> float:
    return sum(features[index] * weight for index, weight in weights.items() if 0 <= index < len(features))


def _add_scaled(weights: list[float], features: list[float], scale: float) -> None:
    if len(features) > len(weights):
        weights.extend([0.0] * (len(features) - len(weights)))
    for idx, value in enumerate(features):
        weights[idx] += value * scale
