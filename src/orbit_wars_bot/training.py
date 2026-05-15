"""Small standard-library training helpers for candidate-edge scorers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from .graph_model import LinearGraphScorer


@dataclass(frozen=True)
class TrainingExample:
    candidate_features: list[list[float]]
    label_index: int


def train_candidate_perceptron(
    examples: Iterable[TrainingExample],
    epochs: int = 5,
    learning_rate: float = 0.5,
) -> LinearGraphScorer:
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
    return LinearGraphScorer(candidate_weights=sparse)


def read_training_jsonl(path: str | Path) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(
            TrainingExample(
                candidate_features=[[float(v) for v in features] for features in row["candidate_features"]],
                label_index=int(row["label_index"]),
            )
        )
    return examples


def write_training_jsonl(path: str | Path, examples: Iterable[TrainingExample]) -> None:
    with Path(path).open("w") as handle:
        for example in examples:
            handle.write(json.dumps({"candidate_features": example.candidate_features, "label_index": example.label_index}) + "\n")


def _best_index(candidate_features: list[list[float]], weights: list[float]) -> int:
    return max(range(len(candidate_features)), key=lambda idx: _dot(candidate_features[idx], weights))


def _dot(features: list[float], weights: list[float]) -> float:
    return sum(value * weights[idx] for idx, value in enumerate(features) if idx < len(weights))


def _add_scaled(weights: list[float], features: list[float], scale: float) -> None:
    if len(features) > len(weights):
        weights.extend([0.0] * (len(features) - len(weights)))
    for idx, value in enumerate(features):
        weights[idx] += value * scale
