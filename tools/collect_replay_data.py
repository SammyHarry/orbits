#!/usr/bin/env python3
"""Collect sequence-conditioned training examples from Kaggle replay JSON."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.collection import collect_action_sequence_examples_from_replay, collect_sequence_examples_from_observations
from orbit_wars_bot.graph_sequence import write_sequence_jsonl
from orbit_wars_bot.replay import load_replay, observations_from_replay


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON file(s) or directories containing .json replays")
    parser.add_argument("--output", default="sequence_examples.jsonl")
    parser.add_argument("--player-index", type=int, default=None, help="Only collect observations for one replay seat")
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--heuristic-labels", action="store_true", help="Use heuristic labels instead of replay action labels")
    parser.add_argument("--drop-noop", action="store_true", help="Drop no-op source decisions when using action labels")
    parser.add_argument("--winner-only", action="store_true", help="Only collect action labels from winning seats")
    parser.add_argument("--exclude-team", action="append", default=[], help="Skip action labels for this exact team name; may be repeated")
    args = parser.parse_args()

    examples = []
    for path in _iter_replay_paths(args.paths):
        replay = load_replay(path)
        if args.heuristic_labels:
            observations = observations_from_replay(replay, player_index=args.player_index)
            examples.extend(collect_sequence_examples_from_observations(observations, candidate_count=args.candidate_count))
            print(f"replay={path} observations={len(observations)} examples={len(examples)}")
        else:
            player_indices = _selected_player_indices(replay, winner_only=args.winner_only, exclude_teams=set(args.exclude_team))
            replay_examples = collect_action_sequence_examples_from_replay(
                replay,
                candidate_count=args.candidate_count,
                include_noop=not args.drop_noop,
                player_indices=player_indices,
            )
            if args.player_index is not None:
                # Player filtering for action labels is applied by filtering
                # observations first in the heuristic path; keep the default
                # action path simple and explicit.
                print("--player-index is ignored for action labels; use --heuristic-labels for filtered observation labels", file=sys.stderr)
            examples.extend(replay_examples)
            print(f"replay={path} action_examples={len(replay_examples)} examples={len(examples)}")

    write_sequence_jsonl(args.output, examples)
    print(f"Wrote {len(examples)} examples to {args.output}")
    return 0


def _selected_player_indices(replay: object, winner_only: bool, exclude_teams: set[str]) -> set[int] | None:
    if not winner_only and not exclude_teams:
        return None
    if not isinstance(replay, dict):
        return None
    steps = replay.get("steps") or []
    final = steps[-1] if steps else []
    teams = ((replay.get("info") or {}).get("TeamNames") or [])
    selected: set[int] = set()
    for idx, row in enumerate(final):
        if not isinstance(row, dict):
            continue
        if winner_only and row.get("reward") != 1:
            continue
        if idx < len(teams) and teams[idx] in exclude_teams:
            continue
        selected.add(idx)
    return selected


def _iter_replay_paths(paths: list[str]) -> list[Path]:
    replay_paths: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            replay_paths.extend(sorted(path.glob("*.json")))
        else:
            replay_paths.append(path)
    return replay_paths


if __name__ == "__main__":
    raise SystemExit(main())
