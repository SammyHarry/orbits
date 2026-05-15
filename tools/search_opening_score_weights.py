#!/usr/bin/env python3
"""Grid-search small linear tweaks around the baseline opening-column score."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from orbit_wars_bot.opening_ranker import LinearOpeningRanker, evaluate_opening_ranker
from train_opening_ranker import _build_examples, _split_examples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "offline_models" / "opening_ranker_grid.json")
    parser.add_argument("--team", action="append", default=[])
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--label-mode", choices=("target", "exact-ship", "closest-ship"), default="target")
    parser.add_argument("--max-target-ships", type=int, default=100)
    parser.add_argument("--max-distance", type=float, default=150.0)
    parser.add_argument("--holdout-modulo", type=int, default=5)
    args = parser.parse_args()

    examples = _build_examples(
        args.paths,
        include_teams=set(args.team),
        winner_only=args.winner_only,
        label_mode=args.label_mode,
        include_enemy_targets=False,
        include_partial_targets=True,
        require_likely_hit=False,
        max_target_ships=args.max_target_ships,
        max_distance=args.max_distance,
    )
    if not examples:
        print("No examples found.")
        return 1
    train_examples, eval_examples = _split_examples(examples, args.holdout_modulo)
    if not train_examples:
        train_examples = examples
    if not eval_examples:
        eval_examples = examples

    baseline = LinearOpeningRanker(weights={"base_score": 1.0})
    baseline_train = evaluate_opening_ranker(train_examples, baseline)
    baseline_eval = evaluate_opening_ranker(eval_examples, baseline)
    best_ranker = baseline
    best_tuple = _objective_tuple(baseline_eval, baseline_train)

    for weights in _candidate_weights():
        ranker = LinearOpeningRanker(weights=weights)
        train = evaluate_opening_ranker(train_examples, ranker)
        eval_metrics = evaluate_opening_ranker(eval_examples, ranker)
        key = _objective_tuple(eval_metrics, train)
        if key > best_tuple:
            best_tuple = key
            best_ranker = ranker

    best_train = evaluate_opening_ranker(train_examples, best_ranker)
    best_eval = evaluate_opening_ranker(eval_examples, best_ranker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_ranker.save(args.output)

    print(f"examples={len(examples)} train={len(train_examples)} eval={len(eval_examples)} output={args.output}")
    _print_metrics("baseline_train", baseline_train)
    _print_metrics("best_train", best_train)
    _print_metrics("baseline_eval", baseline_eval)
    _print_metrics("best_eval", best_eval)
    print("weights=" + " ".join(f"{name}:{value:.3f}" for name, value in sorted(best_ranker.weights.items()) if abs(value) > 1e-9))
    return 0


def _candidate_weights() -> list[dict[str, float]]:
    candidates: list[dict[str, float]] = []
    for production, ships, target_ships, distance, under_capture, over_capture, partial_pressure in product(
        (-0.20, 0.0, 0.20),
        (-0.30, -0.15, 0.0, 0.15, 0.30),
        (-0.30, -0.15, 0.0, 0.15, 0.30),
        (-0.20, 0.0, 0.20),
        (-0.30, -0.15, 0.0, 0.15, 0.30),
        (-0.20, 0.0, 0.20),
        (-0.30, -0.15, 0.0, 0.15, 0.30),
    ):
        candidates.append(
            {
                "base_score": 1.0,
                "production": production,
                "ships": ships,
                "target_ships": target_ships,
                "distance": distance,
                "under_capture": under_capture,
                "over_capture": over_capture,
                "partial_pressure": partial_pressure,
            }
        )
    return candidates


def _objective_tuple(eval_metrics: object, train_metrics: object) -> tuple[float, float, float, float, float, float]:
    return (
        float(eval_metrics.top3),
        float(eval_metrics.top1),
        -float(eval_metrics.mean_rank),
        float(train_metrics.top3),
        float(train_metrics.top1),
        -float(train_metrics.mean_rank),
    )


def _print_metrics(name: str, metrics: object) -> None:
    print(
        f"{name}: examples={metrics.examples} top1={metrics.top1} "
        f"top3={metrics.top3} mean_rank={metrics.mean_rank:.2f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
