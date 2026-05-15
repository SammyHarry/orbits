"""Small linear ranker for offline opening-column imitation experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .opening import OpeningColumn


FEATURE_NAMES = (
    "bias",
    "base_score",
    "production",
    "target_ships",
    "ships",
    "distance",
    "travel_turns",
    "capture_sized",
    "partial_pressure",
    "over_capture",
    "under_capture",
    "enemy_target",
)


@dataclass(frozen=True)
class OpeningRankingExample:
    columns: list[OpeningColumn]
    accepted_indices: set[int]


@dataclass
class LinearOpeningRanker:
    weights: dict[str, float] = field(default_factory=dict)

    def score(self, column: OpeningColumn) -> float:
        features = opening_column_features(column)
        return sum(features[name] * self.weights.get(name, 0.0) for name in FEATURE_NAMES)

    def ranked(self, columns: list[OpeningColumn]) -> list[OpeningColumn]:
        return sorted(columns, key=lambda column: (-self.score(column), column.source_id, column.target_id, column.ships))

    def to_json(self) -> dict[str, object]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "weights": {name: self.weights.get(name, 0.0) for name in FEATURE_NAMES},
        }

    @classmethod
    def from_json(cls, data: dict[str, object]) -> "LinearOpeningRanker":
        raw_weights = data.get("weights", {})
        if not isinstance(raw_weights, dict):
            return cls()
        return cls(weights={str(name): float(value) for name, value in raw_weights.items()})

    @classmethod
    def load(cls, path: str | Path) -> "LinearOpeningRanker":
        with Path(path).open() as handle:
            return cls.from_json(json.load(handle))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w") as handle:
            json.dump(self.to_json(), handle, indent=2, sort_keys=True)
            handle.write("\n")


@dataclass(frozen=True)
class RankerMetrics:
    examples: int
    top1: int
    top3: int
    mean_rank: float


def opening_column_features(column: OpeningColumn) -> dict[str, float]:
    required_for_neutral = column.target_ships + 1
    pressure_fraction = min(1.0, column.ships / max(1.0, float(required_for_neutral)))
    return {
        "bias": 1.0,
        "base_score": column.score / 100.0,
        "production": column.target_production / 5.0,
        "target_ships": column.target_ships / 100.0,
        "ships": column.ships / 100.0,
        "distance": column.distance / 150.0,
        "travel_turns": column.travel_turns / 100.0,
        "capture_sized": 1.0 if column.capture_sized else 0.0,
        "partial_pressure": 0.0 if column.capture_sized else pressure_fraction,
        "over_capture": max(0.0, column.ships - required_for_neutral) / 50.0,
        "under_capture": max(0.0, required_for_neutral - column.ships) / 100.0,
        "enemy_target": 1.0 if column.target_owner >= 0 else 0.0,
    }


def train_opening_ranker(
    examples: list[OpeningRankingExample],
    *,
    epochs: int = 40,
    learning_rate: float = 0.2,
) -> LinearOpeningRanker:
    ranker = LinearOpeningRanker(weights={"base_score": 1.0})
    trainable = [example for example in examples if example.columns and example.accepted_indices]
    for _ in range(max(0, epochs)):
        for example in trainable:
            ranked_indices = _ranked_indices(example.columns, ranker)
            predicted = ranked_indices[0]
            if predicted in example.accepted_indices:
                continue
            oracle = max(example.accepted_indices, key=lambda idx: ranker.score(example.columns[idx]))
            _add_scaled(ranker.weights, opening_column_features(example.columns[oracle]), learning_rate)
            _add_scaled(ranker.weights, opening_column_features(example.columns[predicted]), -learning_rate)
    return ranker


def evaluate_opening_ranker(examples: list[OpeningRankingExample], ranker: LinearOpeningRanker) -> RankerMetrics:
    ranks: list[int] = []
    for example in examples:
        if not example.columns or not example.accepted_indices:
            continue
        for rank, index in enumerate(_ranked_indices(example.columns, ranker), start=1):
            if index in example.accepted_indices:
                ranks.append(rank)
                break
    if not ranks:
        return RankerMetrics(examples=0, top1=0, top3=0, mean_rank=0.0)
    return RankerMetrics(
        examples=len(ranks),
        top1=sum(1 for rank in ranks if rank == 1),
        top3=sum(1 for rank in ranks if rank <= 3),
        mean_rank=sum(ranks) / len(ranks),
    )


def _ranked_indices(columns: list[OpeningColumn], ranker: LinearOpeningRanker) -> list[int]:
    return sorted(
        range(len(columns)),
        key=lambda index: (
            -ranker.score(columns[index]),
            columns[index].source_id,
            columns[index].target_id,
            columns[index].ships,
        ),
    )


def _add_scaled(weights: dict[str, float], features: dict[str, float], scale: float) -> None:
    for name, value in features.items():
        weights[name] = weights.get(name, 0.0) + value * scale
