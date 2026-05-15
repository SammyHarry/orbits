#!/usr/bin/env python3
"""Group replay first launches by map signature and player slot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import first_launch_examples_from_replay


@dataclass(frozen=True)
class OpeningPlan:
    replay_id: str
    player: int
    player_count: int
    team: str
    reward: float | int | None
    map_signature: str
    step: int
    plan_signature: str
    target_signature: str
    moves: int
    ships: int
    neutral_moves: int
    enemy_moves: int
    own_moves: int
    capture_sized_moves: int

    @property
    def won(self) -> bool:
        return self.reward is not None and float(self.reward) > 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "map_opening_summary.csv")
    parser.add_argument("--team", action="append", default=[], help="Only analyze this exact team name; repeatable")
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--include-unknown", action="store_true")
    parser.add_argument("--min-examples", type=int, default=1)
    args = parser.parse_args()

    plans: list[OpeningPlan] = []
    include_teams = set(args.team)
    for path in _iter_paths(args.paths):
        replay = load_replay(path)
        rows = first_launch_examples_from_replay(
            replay,
            replay_id=path.stem,
            winner_only=args.winner_only,
            include_unknown=args.include_unknown,
            include_teams=include_teams or None,
        )
        plans.extend(_plans_from_rows(rows))

    output_rows = _summary_rows(plans, min_examples=args.min_examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "map_signature",
        "player_count",
        "player",
        "examples",
        "wins",
        "avg_reward",
        "teams",
        "top_plan",
        "top_plan_count",
        "top_plan_wins",
        "top_plan_avg_reward",
        "top_win_plan",
        "top_win_plan_count",
        "top_win_plan_avg_reward",
        "top_win_step_avg",
        "top_win_ships_avg",
        "top_win_target_signature",
    ]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} map-slot rows to {args.output}")
    _print_brief(plans, output_rows)
    return 0


def _plans_from_rows(rows: list[dict[str, object]]) -> list[OpeningPlan]:
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["replay_id"]), int(row["player"]))].append(row)

    plans: list[OpeningPlan] = []
    for (_replay_id, _player), group in grouped.items():
        group.sort(key=lambda row: (int(row["launch_ordinal"]), int(row["source_id"] or -1)))
        first = group[0]
        move_tokens = []
        target_tokens = []
        ships = 0
        category_counts = Counter()
        capture_sized_moves = 0
        for row in group:
            source_id = _optional_int(row.get("source_id"))
            target_id = _optional_int(row.get("target_id"))
            target_category = str(row.get("target_category") or "unknown")
            move_ships = int(row.get("ships") or 0)
            capture_sized = bool(row.get("capture_sized"))
            ships += move_ships
            category_counts[target_category] += 1
            capture_sized_moves += int(capture_sized)
            target_label = "?" if target_id is None else str(target_id)
            source_label = "?" if source_id is None else str(source_id)
            move_tokens.append(f"{source_label}>{target_category}:{target_label}:{move_ships}")
            target_tokens.append(f"{source_label}>{target_category}:{target_label}")
        plans.append(
            OpeningPlan(
                replay_id=str(first["replay_id"]),
                player=int(first["player"]),
                player_count=int(first["player_count"]),
                team=str(first.get("team") or ""),
                reward=_optional_float(first.get("reward")),
                map_signature=str(first["map_signature"]),
                step=int(first["step"]),
                plan_signature=";".join(move_tokens),
                target_signature=";".join(target_tokens),
                moves=len(group),
                ships=ships,
                neutral_moves=category_counts["neutral"],
                enemy_moves=category_counts["enemy"],
                own_moves=category_counts["own"],
                capture_sized_moves=capture_sized_moves,
            )
        )
    return plans


def _summary_rows(plans: list[OpeningPlan], min_examples: int) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, int], list[OpeningPlan]] = defaultdict(list)
    for plan in plans:
        grouped[(plan.map_signature, plan.player_count, plan.player)].append(plan)

    rows: list[dict[str, object]] = []
    for (map_signature, player_count, player), group in sorted(grouped.items()):
        if len(group) < min_examples:
            continue
        rewards = [float(plan.reward) for plan in group if plan.reward is not None]
        top_plan = _most_common_plan(group, winners_only=False)
        top_win_plan = _most_common_plan(group, winners_only=True)
        top_win_group = [plan for plan in group if top_win_plan is not None and plan.plan_signature == top_win_plan]
        rows.append(
            {
                "map_signature": map_signature,
                "player_count": player_count,
                "player": player,
                "examples": len(group),
                "wins": sum(1 for plan in group if plan.won),
                "avg_reward": f"{_avg(rewards):.3f}" if rewards else "",
                "teams": " | ".join(sorted({plan.team for plan in group if plan.team})),
                "top_plan": top_plan or "",
                "top_plan_count": _count_plan(group, top_plan),
                "top_plan_wins": _count_plan_wins(group, top_plan),
                "top_plan_avg_reward": _plan_avg_reward(group, top_plan),
                "top_win_plan": top_win_plan or "",
                "top_win_plan_count": _count_plan(group, top_win_plan),
                "top_win_plan_avg_reward": _plan_avg_reward(group, top_win_plan),
                "top_win_step_avg": f"{_avg([plan.step for plan in top_win_group]):.1f}" if top_win_group else "",
                "top_win_ships_avg": f"{_avg([plan.ships for plan in top_win_group]):.1f}" if top_win_group else "",
                "top_win_target_signature": _most_common_target_signature(top_win_group),
            }
        )
    return rows


def _most_common_plan(group: list[OpeningPlan], winners_only: bool) -> str | None:
    plans = [plan.plan_signature for plan in group if not winners_only or plan.won]
    if not plans:
        return None
    return Counter(plans).most_common(1)[0][0]


def _most_common_target_signature(group: list[OpeningPlan]) -> str:
    if not group:
        return ""
    return Counter(plan.target_signature for plan in group).most_common(1)[0][0]


def _count_plan(group: list[OpeningPlan], plan_signature: str | None) -> int:
    if plan_signature is None:
        return 0
    return sum(1 for plan in group if plan.plan_signature == plan_signature)


def _count_plan_wins(group: list[OpeningPlan], plan_signature: str | None) -> int:
    if plan_signature is None:
        return 0
    return sum(1 for plan in group if plan.plan_signature == plan_signature and plan.won)


def _plan_avg_reward(group: list[OpeningPlan], plan_signature: str | None) -> str:
    if plan_signature is None:
        return ""
    rewards = [float(plan.reward) for plan in group if plan.plan_signature == plan_signature and plan.reward is not None]
    return f"{_avg(rewards):.3f}" if rewards else ""


def _iter_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            out.extend(sorted(path.glob("*.json")))
        else:
            out.append(path)
    return out


def _optional_float(value: Any) -> float | int | None:
    if value in (None, ""):
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


def _avg(values: list[float | int]) -> float:
    return sum(values) / len(values) if values else 0.0


def _print_brief(plans: list[OpeningPlan], rows: list[dict[str, object]]) -> None:
    print(f"plans={len(plans)} map_slots={len(rows)}")
    repeated = [row for row in rows if int(row["examples"]) > 1]
    print(f"repeated_map_slots={len(repeated)}")
    for row in sorted(repeated, key=lambda item: (int(item["examples"]), int(item["wins"])), reverse=True)[:8]:
        print(
            "map_slot="
            f"{row['map_signature']} p{row['player_count']} slot{row['player']} "
            f"examples={row['examples']} wins={row['wins']} "
            f"top_win={row['top_win_plan']}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
