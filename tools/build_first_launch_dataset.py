#!/usr/bin/env python3
"""Build JSONL rows for first-launch choices from Kaggle replay files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import first_launch_examples_from_replay


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories containing .json replays")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "first_launch_dataset.jsonl")
    parser.add_argument("--winner-only", action="store_true", help="Keep only winning seats")
    parser.add_argument("--include-unknown", action="store_true", help="Keep first launches whose ray target cannot be inferred")
    parser.add_argument("--exclude-team", action="append", default=[], help="Skip this exact team name; may be repeated")
    parser.add_argument("--team", action="append", default=[], help="Keep only this exact team name; may be repeated")
    parser.add_argument("--player-index", type=int, action="append", default=[], help="Keep only this player index; may be repeated")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    player_indices = set(args.player_index) if args.player_index else None
    include_teams = set(args.team) if args.team else None
    exclude_teams = set(args.exclude_team)
    for path in _iter_replay_paths(args.paths):
        replay = load_replay(path)
        replay_rows = first_launch_examples_from_replay(
            replay,
            replay_id=path.stem,
            winner_only=args.winner_only,
            include_unknown=args.include_unknown,
            exclude_teams=exclude_teams,
            include_teams=include_teams,
            player_indices=player_indices,
        )
        rows.extend(replay_rows)
        print(f"replay={path} first_launch_rows={len(replay_rows)} total={len(rows)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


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
