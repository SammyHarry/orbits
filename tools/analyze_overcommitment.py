#!/usr/bin/env python3
"""Find same-step duplicate neutral-target launches in replay files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import target_overcommitment_rows_from_replay


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "overcommitment.csv")
    parser.add_argument("--team", action="append", default=[], help="Only analyze this exact team name; repeatable")
    parser.add_argument("--max-step", type=int, default=120)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    include_teams = set(args.team)
    for path in _iter_paths(args.paths):
        rows.extend(
            target_overcommitment_rows_from_replay(
                load_replay(path),
                replay_id=path.stem,
                max_step=args.max_step,
                include_teams=include_teams or None,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "replay_id",
        "player",
        "player_count",
        "team",
        "reward",
        "step",
        "target_id",
        "target_ships",
        "target_production",
        "launches",
        "source_count",
        "ships_sent",
        "capture_required",
        "capture_sized_launches",
        "has_single_sufficient_launch",
        "overfill_ships",
        "overfill_ratio",
        "source_ids",
        "ship_counts",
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


def _print_brief(rows: list[dict[str, object]]) -> None:
    if not rows:
        print("overcommit_rows=0")
        return
    overfill = [int(row["overfill_ships"]) for row in rows]
    print(
        f"overcommit_rows={len(rows)} "
        f"total_overfill={sum(overfill)} "
        f"avg_overfill={sum(overfill) / len(overfill):.1f}"
    )
    by_team: dict[str, int] = {}
    for row in rows:
        team = str(row["team"])
        by_team[team] = by_team.get(team, 0) + 1
    for team, count in sorted(by_team.items(), key=lambda item: (-item[1], item[0]))[:10]:
        print(f"team={team or '<unknown>'} rows={count}")


if __name__ == "__main__":
    raise SystemExit(main())
