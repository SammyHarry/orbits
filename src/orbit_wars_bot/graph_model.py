"""Learned graph candidate scorer interfaces.

The default Kaggle agent does not depend on this module. It exists so training
experiments can export a tiny scorer without changing the rule-based execution
path that handles legality, ship counts, and geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

from .graph_features import DecisionContext


@dataclass(frozen=True)
class LinearGraphScorer:
    """Small serializable scorer for candidate-edge features.

    This is intentionally simple: trained tooling can export sparse feature
    weights as JSON, and the submission can use the same graph feature rows
    without importing heavy ML libraries.
    """

    self_weights: Mapping[int, float] = field(default_factory=dict)
    global_weights: Mapping[int, float] = field(default_factory=dict)
    candidate_weights: Mapping[int, float] = field(default_factory=dict)
    bias: float = 0.0

    def score_context(self, context: DecisionContext) -> list[float]:
        base = self.bias
        base += _sparse_dot(context.self_features, self.self_weights)
        base += _sparse_dot(context.global_features, self.global_weights)
        return [base + _sparse_dot(candidate.features, self.candidate_weights) for candidate in context.candidates]

    def best_candidate_index(self, context: DecisionContext) -> int:
        scores = self.score_context(context)
        if not scores:
            return 0
        return max(range(len(scores)), key=lambda idx: scores[idx])

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearGraphScorer":
        data = json.loads(Path(path).read_text())
        return cls(
            self_weights=_parse_sparse_weights(data.get("self_weights", {})),
            global_weights=_parse_sparse_weights(data.get("global_weights", {})),
            candidate_weights=_parse_sparse_weights(data.get("candidate_weights", {})),
            bias=float(data.get("bias", 0.0)),
        )

    def to_json(self, path: str | Path) -> None:
        data = {
            "self_weights": {str(k): float(v) for k, v in self.self_weights.items()},
            "global_weights": {str(k): float(v) for k, v in self.global_weights.items()},
            "candidate_weights": {str(k): float(v) for k, v in self.candidate_weights.items()},
            "bias": float(self.bias),
        }
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _parse_sparse_weights(raw: Mapping[str | int, float]) -> dict[int, float]:
    return {int(k): float(v) for k, v in raw.items()}


def _sparse_dot(features: list[float], weights: Mapping[int, float]) -> float:
    total = 0.0
    for index, weight in weights.items():
        if 0 <= index < len(features):
            total += features[index] * weight
    return total
