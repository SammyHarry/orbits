#!/usr/bin/env python3
"""Summarize replay policy timing and launch behavior."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import summarize_replay_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "replay_policy_summary.csv")
    args = parser.parse_args()

    rows = []
    for path in _iter_paths(args.paths):
        replay = load_replay(path)
        for summary in summarize_replay_policy(replay, replay_id=path.stem):
            rows.append(
                {
                    "replay_id": summary.replay_id,
                    "player": summary.player,
                    "team": summary.team,
                    "reward": summary.reward,
                    "first_launch_step": _format_optional(summary.first_launch_step),
                    "first_capture_step": _format_optional(summary.first_capture_step),
                    "first_capture_delta": _format_optional(summary.first_capture_delta),
                    "launches": summary.launches,
                    "ships_launched": summary.ships_launched,
                    "neutral_launches": summary.neutral_launches,
                    "enemy_launches": summary.enemy_launches,
                    "own_launches": summary.own_launches,
                    "unknown_launches": summary.unknown_launches,
                    "expansion_rate": f"{summary.expansion_rate:.3f}",
                    "aggression_rate": f"{summary.aggression_rate:.3f}",
                    "reinforcement_rate": f"{summary.reinforcement_rate:.3f}",
                    "first_launch_category": summary.first_launch_category,
                    "first_launch_ships": _format_optional(summary.first_launch_ships),
                    "first_launch_target_owner": _format_optional(summary.first_launch_target_owner),
                    "first_launch_target_ships": _format_optional(summary.first_launch_target_ships),
                    "first_launch_target_production": _format_optional(summary.first_launch_target_production),
                    "first_launch_distance": "" if summary.first_launch_distance is None else f"{summary.first_launch_distance:.2f}",
                    "first_launch_capture_sized": "" if summary.first_launch_capture_sized is None else str(int(summary.first_launch_capture_sized)),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "replay_id",
        "player",
        "team",
        "reward",
        "first_launch_step",
        "first_capture_step",
        "first_capture_delta",
        "launches",
        "ships_launched",
        "neutral_launches",
        "enemy_launches",
        "own_launches",
        "unknown_launches",
        "expansion_rate",
        "aggression_rate",
        "reinforcement_rate",
        "first_launch_category",
        "first_launch_ships",
        "first_launch_target_owner",
        "first_launch_target_ships",
        "first_launch_target_production",
        "first_launch_distance",
        "first_launch_capture_sized",
    ]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
    _print_brief(rows)
    return 0


def _iter_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            out.extend(sorted(path.glob("*.json")))
        else:
            out.append(path)
    return out


def _format_optional(value: int | None) -> str:
    return "" if value is None else str(value)


def _print_brief(rows: list[dict[str, object]]) -> None:
    ours = [row for row in rows if row["team"] == "Sam Harrington"]
    winners = [row for row in rows if row["reward"] == 1 and row["team"] != "Sam Harrington"]
    for label, subset in (("ours", ours), ("winning_opponents", winners)):
        launch_steps = [int(row["first_launch_step"]) for row in subset if row["first_launch_step"] != ""]
        capture_steps = [int(row["first_capture_step"]) for row in subset if row["first_capture_step"] != ""]
        deltas = [int(row["first_capture_delta"]) for row in subset if row["first_capture_delta"] != ""]
        print(
            f"{label}: count={len(subset)} "
            f"avg_first_launch={_avg(launch_steps):.1f} "
            f"avg_first_capture={_avg(capture_steps):.1f} "
            f"avg_capture_delta={_avg(deltas):.1f}"
        )


def _avg(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
