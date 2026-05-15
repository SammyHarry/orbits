#!/usr/bin/env python3
"""Train a small linear ranker for replay-derived opening columns."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.opening import OpeningColumn, generate_opening_columns
from orbit_wars_bot.opening_ranker import (
    LinearOpeningRanker,
    OpeningRankingExample,
    evaluate_opening_ranker,
    train_opening_ranker,
)
from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import _decision_observation_for_action, _target_category_and_planet, _valid_move


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "offline_models" / "opening_ranker.json")
    parser.add_argument("--team", action="append", default=[], help="Only analyze this exact team name; repeatable")
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--label-mode", choices=("target", "exact-ship", "closest-ship"), default="target")
    parser.add_argument("--include-enemy-targets", action="store_true")
    parser.add_argument("--no-partial-targets", action="store_true")
    parser.add_argument("--require-likely-hit", action="store_true")
    parser.add_argument("--max-target-ships", type=int, default=100)
    parser.add_argument("--max-distance", type=float, default=150.0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--holdout-modulo", type=int, default=5, help="Every Nth example is evaluation-only; 0 trains/evaluates on all")
    args = parser.parse_args()

    examples = _build_examples(
        args.paths,
        include_teams=set(args.team),
        winner_only=args.winner_only,
        label_mode=args.label_mode,
        include_enemy_targets=args.include_enemy_targets,
        include_partial_targets=not args.no_partial_targets,
        require_likely_hit=args.require_likely_hit,
        max_target_ships=args.max_target_ships,
        max_distance=args.max_distance,
    )
    if not examples:
        print("No trainable opening examples found.")
        return 1

    train_examples, eval_examples = _split_examples(examples, args.holdout_modulo)
    if not train_examples:
        train_examples = examples
    if not eval_examples:
        eval_examples = examples

    baseline = LinearOpeningRanker(weights={"base_score": 1.0})
    ranker = train_opening_ranker(train_examples, epochs=args.epochs, learning_rate=args.learning_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ranker.save(args.output)

    print(f"examples={len(examples)} train={len(train_examples)} eval={len(eval_examples)} output={args.output}")
    _print_metrics("baseline_train", evaluate_opening_ranker(train_examples, baseline))
    _print_metrics("trained_train", evaluate_opening_ranker(train_examples, ranker))
    _print_metrics("baseline_eval", evaluate_opening_ranker(eval_examples, baseline))
    _print_metrics("trained_eval", evaluate_opening_ranker(eval_examples, ranker))
    print("weights=" + " ".join(f"{name}:{value:.3f}" for name, value in sorted(ranker.weights.items()) if abs(value) > 1e-9))
    return 0


def _build_examples(
    paths: list[str],
    *,
    include_teams: set[str],
    winner_only: bool,
    label_mode: str,
    include_enemy_targets: bool,
    include_partial_targets: bool,
    require_likely_hit: bool,
    max_target_ships: int,
    max_distance: float,
) -> list[OpeningRankingExample]:
    examples: list[OpeningRankingExample] = []
    for path in _iter_replay_paths(paths):
        replay = load_replay(path)
        steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
        if not isinstance(steps, list) or not steps:
            continue
        team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
        final = steps[-1] if isinstance(steps[-1], list) else []
        player_count = len(steps[0]) if isinstance(steps[0], list) else 0
        for player in range(player_count):
            team = team_names[player] if player < len(team_names) else ""
            reward = _reward(final, player)
            if include_teams and team not in include_teams:
                continue
            if winner_only and (reward is None or float(reward) <= 0.0):
                continue
            first = _first_action(steps, player)
            if first is None:
                continue
            step_index, valid_moves = first
            state = parse_observation(_decision_observation_for_action(steps, step_index, player, valid_moves))
            columns = generate_opening_columns(
                state,
                include_enemy_targets=include_enemy_targets,
                include_partial_targets=include_partial_targets,
                require_likely_hit=require_likely_hit,
                max_target_ships=max_target_ships,
                max_distance=max_distance,
            )
            for move in valid_moves:
                accepted = _accepted_indices(state, columns, move, label_mode)
                if accepted:
                    examples.append(OpeningRankingExample(columns=columns, accepted_indices=accepted))
    return examples


def _accepted_indices(state: Any, columns: list[OpeningColumn], move: Any, label_mode: str) -> set[int]:
    source_id = int(move[0])
    ships = int(move[2])
    _category, target = _target_category_and_planet(state, source_id, float(move[1]))
    if target is None:
        return set()
    matches = [
        index
        for index, column in enumerate(columns)
        if column.source_id == source_id and column.target_id == target.id
    ]
    if label_mode == "target":
        return set(matches)
    exact = {index for index in matches if columns[index].ships == ships}
    if exact or label_mode == "exact-ship":
        return exact
    if not matches:
        return set()
    best_delta = min(abs(columns[index].ships - ships) for index in matches)
    return {index for index in matches if abs(columns[index].ships - ships) == best_delta}


def _split_examples(
    examples: list[OpeningRankingExample],
    holdout_modulo: int,
) -> tuple[list[OpeningRankingExample], list[OpeningRankingExample]]:
    if holdout_modulo <= 1:
        return examples, examples
    train: list[OpeningRankingExample] = []
    eval_rows: list[OpeningRankingExample] = []
    for index, example in enumerate(examples):
        if index % holdout_modulo == holdout_modulo - 1:
            eval_rows.append(example)
        else:
            train.append(example)
    return train, eval_rows


def _iter_replay_paths(paths: list[str]) -> list[Path]:
    replay_paths: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            replay_paths.extend(sorted(path.glob("*.json")))
        else:
            replay_paths.append(path)
    return replay_paths


def _first_action(steps: list[Any], player: int) -> tuple[int, list[Any]] | None:
    for step_index, step in enumerate(steps):
        if not isinstance(step, list) or player >= len(step) or not isinstance(step[player], dict):
            continue
        action = step[player].get("action")
        if not isinstance(action, list):
            continue
        valid_moves = [move for move in action if _valid_move(move)]
        if valid_moves:
            return step_index, valid_moves
    return None


def _reward(final: list[Any], player: int) -> float | int | None:
    if player >= len(final) or not isinstance(final[player], dict):
        return None
    return final[player].get("reward")


def _print_metrics(name: str, metrics: Any) -> None:
    print(
        f"{name}: examples={metrics.examples} top1={metrics.top1} "
        f"top3={metrics.top3} mean_rank={metrics.mean_rank:.2f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
