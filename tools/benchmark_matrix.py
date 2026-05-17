#!/usr/bin/env python3
"""Run a compact benchmark matrix against built-in and zoo opponents."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent
from orbit_wars_bot.benchmark import (
    first_capture_delta_vs_fastest,
    first_planet_gain_step,
    make_roster,
    player_economy_snapshot,
    summarize_rewards,
    summarize_steps,
)
from orbit_wars_bot.opponents import get_opponent
from kaggle_import import load_orbit_wars_make
from parallelism import auto_batch_size, batches

DEFAULT_OPPONENTS = [
    "starter",
    "random",
    "zoo:starter_static_half",
    "zoo:nearest_sniper",
    "zoo:nearest_reserved",
    "zoo:nearest_avoid_sun",
    "zoo:value_density",
    "zoo:fast_exact_capturer",
    "zoo:productive_orbiting_rusher",
    "zoo:reinforcement_consolidator",
    "zoo:previous_nearest_static_v1",
    "zoo:previous_adaptive_static_v2",
    "zoo:previous_reachable_static_v3",
]
SNAPSHOT_STEPS = (50, 100, 200)


@dataclass(frozen=True)
class MatrixJob:
    combo_index: int
    players: int
    opponent: str
    seed: int


@dataclass(frozen=True)
class MatrixResult:
    combo_index: int
    seed: int
    reward: float | int | None
    first_capture_step: int | None
    first_capture_delta: int | None
    production_by_step: dict[int, int | None]
    ships_by_step: dict[int, int | None]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--players", type=int, nargs="+", choices=(2, 4), default=[2, 4])
    parser.add_argument("--opponents", nargs="+", default=DEFAULT_OPPONENTS)
    parser.add_argument("--jobs", type=int, default=_default_jobs(), help="Parallel game workers. Use 1 for deterministic single-process runs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Games per worker task. Defaults to an automatic size.")
    parser.add_argument("--save-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--no-save", action="store_true", help="Print results only; do not write run CSV files.")
    args = parser.parse_args()
    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    try:
        _load_kaggle_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    saved_rows: list[dict[str, str | int | float]] = []
    combos = [(player_count, opponent_name) for player_count in args.players for opponent_name in args.opponents]
    results_by_combo = _run_matrix(combos, args.seed_start, args.games, args.jobs, args.batch_size)

    snapshot_columns = ",".join(f"avg_production_{step},avg_ships_{step}" for step in SNAPSHOT_STEPS)
    print(
        "players,opponent,games,wins,losses,draws,win_rate,"
        f"first_capture_rate,avg_first_capture_step,avg_first_capture_delta,{snapshot_columns}"
    )
    for combo_index, (player_count, opponent_name) in enumerate(combos):
        results = sorted(results_by_combo[combo_index], key=lambda result: result.seed)
        rewards = [result.reward for result in results]
        first_capture_steps = [result.first_capture_step for result in results]
        first_capture_deltas = [result.first_capture_delta for result in results]
        production_by_step: dict[int, list[int | None]] = {step: [] for step in SNAPSHOT_STEPS}
        ships_by_step: dict[int, list[int | None]] = {step: [] for step in SNAPSHOT_STEPS}
        for result in results:
            for step in SNAPSHOT_STEPS:
                production_by_step[step].append(result.production_by_step[step])
                ships_by_step[step].append(result.ships_by_step[step])
        summary = summarize_rewards(rewards)
        timing = summarize_steps(first_capture_steps)
        deltas = summarize_steps(first_capture_deltas)
        economy_fields: list[str] = []
        economy_row: dict[str, str] = {}
        for step in SNAPSHOT_STEPS:
            production = summarize_steps(production_by_step[step])
            ships = summarize_steps(ships_by_step[step])
            economy_fields.extend([f"{production['avg']:.1f}", f"{ships['avg']:.1f}"])
            economy_row[f"avg_production_{step}"] = f"{production['avg']:.1f}"
            economy_row[f"avg_ships_{step}"] = f"{ships['avg']:.1f}"
        print(
            f"{player_count},{opponent_name},{summary['games']},{summary['wins']},"
            f"{summary['losses']},{summary['draws']},{summary['win_rate']:.3f},"
            f"{timing['hit_rate']:.3f},{timing['avg']:.1f},{deltas['avg']:.1f},"
            f"{','.join(economy_fields)}"
        )
        saved_rows.append(
            {
                "timestamp": timestamp,
                "run_id": run_id,
                "seed_start": args.seed_start,
                "seed_end": args.seed_start + args.games - 1,
                "players": player_count,
                "opponent": opponent_name,
                "games": summary["games"],
                "wins": summary["wins"],
                "losses": summary["losses"],
                "draws": summary["draws"],
                "win_rate": f"{summary['win_rate']:.3f}",
                "first_capture_rate": f"{timing['hit_rate']:.3f}",
                "avg_first_capture_step": f"{timing['avg']:.1f}",
                "avg_first_capture_delta": f"{deltas['avg']:.1f}",
                **economy_row,
            }
        )
    if not args.no_save:
        output_path = _write_results(args.save_dir, run_id, saved_rows)
        print(f"saved={output_path}", file=sys.stderr)
    return 0


def _run_matrix(
    combos: list[tuple[int, str]],
    seed_start: int,
    games: int,
    jobs: int,
    batch_size: int | None = None,
) -> dict[int, list[MatrixResult]]:
    game_jobs = [
        MatrixJob(combo_index=combo_index, players=players, opponent=opponent, seed=seed_start + offset)
        for combo_index, (players, opponent) in enumerate(combos)
        for offset in range(games)
    ]
    results_by_combo: dict[int, list[MatrixResult]] = {index: [] for index in range(len(combos))}
    if jobs == 1 or len(game_jobs) <= 1:
        for result in _run_game_batch(game_jobs):
            results_by_combo[result.combo_index].append(result)
        return results_by_combo

    game_batches = batches(game_jobs, batch_size or _default_batch_size(game_jobs, jobs))
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for result_batch in executor.map(_run_game_batch, game_batches):
            for result in result_batch:
                results_by_combo[result.combo_index].append(result)
    return results_by_combo


def _run_game_job(job: MatrixJob) -> MatrixResult:
    make = _load_kaggle_make()
    opponent = get_opponent(job.opponent)
    return _run_game_job_with(make, opponent, job)


def _run_game_batch(game_jobs: list[MatrixJob]) -> list[MatrixResult]:
    make = _load_kaggle_make()
    opponents: dict[str, object] = {}
    results: list[MatrixResult] = []
    for job in game_jobs:
        opponent = opponents.get(job.opponent)
        if opponent is None:
            opponent = get_opponent(job.opponent)
            opponents[job.opponent] = opponent
        results.append(_run_game_job_with(make, opponent, job))
    return results


def _run_game_job_with(make, opponent, job: MatrixJob) -> MatrixResult:
    env = make("orbit_wars", configuration={"seed": job.seed}, debug=False)
    env.run(make_roster(agent, opponent, player_count=job.players))
    production_by_step: dict[int, int | None] = {}
    ships_by_step: dict[int, int | None] = {}
    for step in SNAPSHOT_STEPS:
        snapshot = player_economy_snapshot(env.steps, player=0, step_index=step)
        production_by_step[step] = snapshot.production if snapshot is not None else None
        ships_by_step[step] = snapshot.ships if snapshot is not None else None
    return MatrixResult(
        combo_index=job.combo_index,
        seed=job.seed,
        reward=env.steps[-1][0].reward,
        first_capture_step=first_planet_gain_step(env.steps, player=0),
        first_capture_delta=first_capture_delta_vs_fastest(env.steps, player=0),
        production_by_step=production_by_step,
        ships_by_step=ships_by_step,
    )


def _default_batch_size(game_jobs: list[MatrixJob], jobs: int) -> int:
    expensive_prefixes = ("submission:", "archive:", "file:", "external:")
    if any(job.opponent.startswith(expensive_prefixes) for job in game_jobs):
        return auto_batch_size(len(game_jobs), jobs)
    return 1


def _load_kaggle_make():
    return load_orbit_wars_make()


def _write_results(save_dir: Path, run_id: str, rows: list[dict[str, str | int | float]]) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_dir / f"benchmark_matrix_{run_id}.csv"
    latest_path = save_dir / "latest_benchmark_matrix.csv"
    fieldnames = [
        "timestamp",
        "run_id",
        "seed_start",
        "seed_end",
        "players",
        "opponent",
        "games",
        "wins",
        "losses",
        "draws",
        "win_rate",
        "first_capture_rate",
        "avg_first_capture_step",
        "avg_first_capture_delta",
    ]
    for step in SNAPSHOT_STEPS:
        fieldnames.extend([f"avg_production_{step}", f"avg_ships_{step}"])
    for path in (output_path, latest_path):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return output_path


def _default_jobs() -> int:
    cpu_count = os.cpu_count() or 2
    return max(1, min(8, cpu_count - 1))


if __name__ == "__main__":
    raise SystemExit(main())
