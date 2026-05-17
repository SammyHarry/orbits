#!/usr/bin/env python3
"""Summarize replay opponent archetypes and loss modes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import opponent_profile_rows_from_replay


FIELDNAMES = [
    "replay_id",
    "player",
    "player_count",
    "team",
    "reward",
    "archetype",
    "opening_archetype",
    "loss_mode",
    "first_launch_step",
    "first_neutral_launch_step",
    "first_enemy_launch_step",
    "first_capture_step",
    "first_capture_delta",
    "launches",
    "ships_launched",
    "average_launch_size",
    "neutral_launches",
    "enemy_launches",
    "own_launches",
    "unknown_launches",
    "expansion_rate",
    "aggression_rate",
    "reinforcement_rate",
    "capture_sized_neutral_launches",
    "neutral_capture_sized_rate",
    "high_production_neutral_launches",
    "orbiting_neutral_launches",
    "average_neutral_target_production",
    "opening_launches",
    "opening_neutral_launches",
    "opening_enemy_launches",
    "opening_own_launches",
    "opening_capture_sized_neutral_launches",
    "opening_high_production_neutral_launches",
    "opening_orbiting_neutral_launches",
    "opening_expansion_rate",
    "opening_aggression_rate",
    "opening_reinforcement_rate",
    "opening_average_neutral_target_production",
    "planets_20",
    "production_20",
    "ships_20",
    "best_opponent_planets_20",
    "best_opponent_production_20",
    "best_opponent_ships_20",
    "planets_50",
    "production_50",
    "ships_50",
    "best_opponent_planets_50",
    "best_opponent_production_50",
    "best_opponent_ships_50",
    "planets_100",
    "production_100",
    "ships_100",
    "best_opponent_planets_100",
    "best_opponent_production_100",
    "best_opponent_ships_100",
    "final_planets",
    "final_production",
    "final_ships",
    "max_planets",
    "max_production",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "opponent_profiles.csv")
    parser.add_argument("--team", action="append", default=[], help="Only include this exact team name; repeatable")
    args = parser.parse_args()

    include_teams = set(args.team)
    rows: list[dict[str, object]] = []
    for path in _iter_paths(args.paths):
        replay_rows = opponent_profile_rows_from_replay(load_replay(path), replay_id=path.stem)
        if include_teams:
            replay_rows = [row for row in replay_rows if row.get("team") in include_teams]
        rows.extend(replay_rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.output}")
    _print_brief(rows)
    return 0


def _iter_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            out.extend(sorted(path.glob("*.json")))
        else:
            out.append(path)
    return out


def _print_brief(rows: list[dict[str, object]]) -> None:
    if not rows:
        print("profile_rows=0")
        return
    wins = sum(1 for row in rows if _reward(row) > 0)
    losses = sum(1 for row in rows if _reward(row) < 0)
    print(f"profile_rows={len(rows)} wins={wins} losses={losses}")
    for label in ("opening_archetype", "archetype", "loss_mode"):
        counts: dict[str, int] = {}
        for row in rows:
            key = str(row.get(label) or "")
            counts[key] = counts.get(key, 0) + 1
        top = ", ".join(f"{key}:{count}" for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:8])
        print(f"{label}s {top}")
    for row in rows:
        team = str(row.get("team") or "")
        if "Sam" not in team:
            continue
        print(
            "sam "
            f"replay={row.get('replay_id')} reward={row.get('reward')} "
            f"mode={row.get('loss_mode')} opening={row.get('opening_archetype')} archetype={row.get('archetype')} "
            f"first_capture={row.get('first_capture_step')} delta={row.get('first_capture_delta')} "
            f"prod50={row.get('production_50')}/{row.get('best_opponent_production_50')}"
        )


def _reward(row: dict[str, object]) -> float:
    raw = row.get("reward")
    return float(raw) if isinstance(raw, (float, int)) else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
