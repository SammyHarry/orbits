#!/usr/bin/env python3
"""Compare replay first launches against generated opening columns."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.opening import OpeningColumn, generate_opening_columns
from orbit_wars_bot.opening_ranker import LinearOpeningRanker
from orbit_wars_bot.replay import load_replay
from orbit_wars_bot.replay_analysis import _decision_observation_for_action, _target_category_and_planet, _valid_move


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Replay JSON files or directories")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "opening_column_analysis.csv")
    parser.add_argument("--team", action="append", default=[], help="Only analyze this exact team name; repeatable")
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--include-enemy-targets", action="store_true")
    parser.add_argument("--no-partial-targets", action="store_true")
    parser.add_argument("--require-likely-hit", action="store_true")
    parser.add_argument("--ranker", type=Path, help="Optional opening ranker JSON to order generated columns")
    parser.add_argument("--max-target-ships", type=int, default=40)
    parser.add_argument("--max-distance", type=float, default=95.0)
    args = parser.parse_args()

    include_teams = set(args.team)
    ranker = LinearOpeningRanker.load(args.ranker) if args.ranker else None
    rows: list[dict[str, object]] = []
    for path in _iter_replay_paths(args.paths):
        replay = load_replay(path)
        rows.extend(
            _rows_for_replay(
                replay,
                replay_id=path.stem,
                include_teams=include_teams,
                winner_only=args.winner_only,
                include_enemy_targets=args.include_enemy_targets,
                include_partial_targets=not args.no_partial_targets,
                require_likely_hit=args.require_likely_hit,
                ranker=ranker,
                max_target_ships=args.max_target_ships,
                max_distance=args.max_distance,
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
        "candidate_count",
        "actual_source_id",
        "actual_ships",
        "actual_target_category",
        "actual_target_id",
        "actual_target_owner",
        "actual_target_ships",
        "actual_target_production",
        "actual_capture_sized",
        "actual_rank",
        "actual_score",
        "actual_ship_rank",
        "actual_ship_score",
        "closest_ship_count",
        "closest_ship_delta",
        "closest_ship_rank",
        "closest_ship_score",
        "best_source_id",
        "best_target_id",
        "best_ships",
        "best_score",
        "best_target_owner",
        "best_target_ships",
        "best_target_production",
        "best_capture_sized",
        "best_distance",
        "best_travel_turns",
    ]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
    _print_brief(rows)
    return 0


def _rows_for_replay(
    replay: Any,
    replay_id: str,
    include_teams: set[str],
    winner_only: bool,
    include_enemy_targets: bool,
    include_partial_targets: bool,
    require_likely_hit: bool,
    ranker: LinearOpeningRanker | None,
    max_target_ships: int,
    max_distance: float,
) -> list[dict[str, object]]:
    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    if not isinstance(steps, list) or not steps:
        return []
    team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
    final = steps[-1] if isinstance(steps[-1], list) else []
    player_count = len(steps[0]) if isinstance(steps[0], list) else 0
    rows: list[dict[str, object]] = []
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
        observation = _decision_observation_for_action(steps, step_index, player, valid_moves)
        state = parse_observation(observation)
        columns = generate_opening_columns(
            state,
            include_enemy_targets=include_enemy_targets,
            include_partial_targets=include_partial_targets,
            require_likely_hit=require_likely_hit,
            max_target_ships=max_target_ships,
            max_distance=max_distance,
        )
        if ranker is not None:
            columns = ranker.ranked(columns)
        for move in valid_moves:
            rows.append(_row_for_move(replay_id, player, player_count, team, reward, step_index, state, columns, move))
    return rows


def _row_for_move(
    replay_id: str,
    player: int,
    player_count: int,
    team: str,
    reward: float | int | None,
    step_index: int,
    state: Any,
    columns: list[OpeningColumn],
    move: Any,
) -> dict[str, object]:
    source_id = int(move[0])
    ships = int(move[2])
    category, target = _target_category_and_planet(state, source_id, float(move[1]))
    actual_rank, actual_score = _rank_for_actual(columns, source_id, target.id if target is not None else None)
    actual_ship_rank, actual_ship_score = _rank_for_actual_ship(
        columns,
        source_id,
        target.id if target is not None else None,
        ships,
    )
    closest = _closest_ship_column(columns, source_id, target.id if target is not None else None, ships)
    best = columns[0] if columns else None
    return {
        "replay_id": replay_id,
        "player": player,
        "player_count": player_count,
        "team": team,
        "reward": "" if reward is None else reward,
        "step": step_index,
        "candidate_count": len(columns),
        "actual_source_id": source_id,
        "actual_ships": ships,
        "actual_target_category": category,
        "actual_target_id": "" if target is None else target.id,
        "actual_target_owner": "" if target is None else target.owner,
        "actual_target_ships": "" if target is None else target.ships,
        "actual_target_production": "" if target is None else target.production,
        "actual_capture_sized": "" if target is None or target.owner == player else int(ships > target.ships),
        "actual_rank": "" if actual_rank is None else actual_rank,
        "actual_score": "" if actual_score is None else f"{actual_score:.4f}",
        "actual_ship_rank": "" if actual_ship_rank is None else actual_ship_rank,
        "actual_ship_score": "" if actual_ship_score is None else f"{actual_ship_score:.4f}",
        "closest_ship_count": "" if closest is None else closest.ships,
        "closest_ship_delta": "" if closest is None else abs(closest.ships - ships),
        "closest_ship_rank": "" if closest is None else _rank_of_column(columns, closest),
        "closest_ship_score": "" if closest is None else f"{closest.score:.4f}",
        "best_source_id": "" if best is None else best.source_id,
        "best_target_id": "" if best is None else best.target_id,
        "best_ships": "" if best is None else best.ships,
        "best_score": "" if best is None else f"{best.score:.4f}",
        "best_target_owner": "" if best is None else best.target_owner,
        "best_target_ships": "" if best is None else best.target_ships,
        "best_target_production": "" if best is None else best.target_production,
        "best_capture_sized": "" if best is None else int(best.capture_sized),
        "best_distance": "" if best is None else f"{best.distance:.2f}",
        "best_travel_turns": "" if best is None else f"{best.travel_turns:.2f}",
    }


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


def _rank_for_actual(columns: list[OpeningColumn], source_id: int, target_id: int | None) -> tuple[int | None, float | None]:
    if target_id is None:
        return None, None
    for rank, column in enumerate(columns, start=1):
        if column.source_id == source_id and column.target_id == target_id:
            return rank, column.score
    return None, None


def _rank_for_actual_ship(
    columns: list[OpeningColumn],
    source_id: int,
    target_id: int | None,
    ships: int,
) -> tuple[int | None, float | None]:
    if target_id is None:
        return None, None
    for rank, column in enumerate(columns, start=1):
        if column.source_id == source_id and column.target_id == target_id and column.ships == ships:
            return rank, column.score
    return None, None


def _closest_ship_column(
    columns: list[OpeningColumn],
    source_id: int,
    target_id: int | None,
    ships: int,
) -> OpeningColumn | None:
    if target_id is None:
        return None
    matches = [column for column in columns if column.source_id == source_id and column.target_id == target_id]
    if not matches:
        return None
    return min(matches, key=lambda column: (abs(column.ships - ships), -column.score))


def _rank_of_column(columns: list[OpeningColumn], wanted: OpeningColumn) -> int | None:
    for rank, column in enumerate(columns, start=1):
        if column == wanted:
            return rank
    return None


def _iter_replay_paths(paths: list[str]) -> list[Path]:
    replay_paths: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            replay_paths.extend(sorted(path.glob("*.json")))
        else:
            replay_paths.append(path)
    return replay_paths


def _reward(final: list[Any], player: int) -> float | int | None:
    if player >= len(final) or not isinstance(final[player], dict):
        return None
    return final[player].get("reward")


def _print_brief(rows: list[dict[str, object]]) -> None:
    ranked = [int(row["actual_rank"]) for row in rows if row["actual_rank"] != ""]
    top1 = sum(1 for rank in ranked if rank == 1)
    top3 = sum(1 for rank in ranked if rank <= 3)
    print(f"ranked={len(ranked)} top1={top1} top3={top3} total={len(rows)}")


if __name__ == "__main__":
    raise SystemExit(main())
