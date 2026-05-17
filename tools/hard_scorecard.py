#!/usr/bin/env python3
"""Run a harder Orbit Wars scorecard with explicit aspirational targets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from typing import Iterable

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

SNAPSHOT_STEPS = (50, 100, 200)
PROFILE_CHOICES = ("smoke", "gauntlet", "hard", "elite", "v40", "v43")


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    players: int
    opponent: str
    seeds: tuple[int, ...]
    target_wins: int
    target_avg_delta: float | None = None


@dataclass(frozen=True)
class GameJob:
    spec_index: int
    players: int
    opponent: str
    seed: int


@dataclass(frozen=True)
class GameResult:
    spec_index: int
    seed: int
    reward: float | int | None
    first_capture_step: int | None
    first_capture_delta: int | None
    production_by_step: dict[int, int | None]
    ships_by_step: dict[int, int | None]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILE_CHOICES, default="smoke")
    parser.add_argument("--suite", action="append", default=None, help="Run only suites whose name contains this text. May be repeated.")
    parser.add_argument("--max-seeds-per-suite", type=int, default=None, help="Cap each selected suite to its first N seeds for quick iteration.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=_default_jobs(), help="Parallel game workers. Use 1 for deterministic single-process runs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Games per worker task. Defaults to an automatic size that reuses imports without starving workers.")
    parser.add_argument("--fail-on-target", action="store_true", help="Exit non-zero when any aspirational target is missed.")
    args = parser.parse_args()
    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    try:
        _load_kaggle_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    specs = _filtered_suite_specs(args.profile, args.suite, args.max_seeds_per_suite)
    if not specs:
        print("No suites selected.", file=sys.stderr)
        return 2
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results_by_spec = _run_specs(specs, args.jobs, args.batch_size)
    rows = []
    for spec_index, spec in enumerate(specs):
        results = sorted(results_by_spec[spec_index], key=lambda result: result.seed)
        rewards = [result.reward for result in results]
        first_capture_steps = [result.first_capture_step for result in results]
        first_capture_deltas = [result.first_capture_delta for result in results]
        production_by_step: dict[int, list[int | None]] = {step: [] for step in SNAPSHOT_STEPS}
        ships_by_step: dict[int, list[int | None]] = {step: [] for step in SNAPSHOT_STEPS}
        for result in results:
            for step in SNAPSHOT_STEPS:
                production_by_step[step].append(result.production_by_step[step])
                ships_by_step[step].append(result.ships_by_step[step])
        rows.append(_row_for_suite(timestamp, args.profile, spec, rewards, first_capture_steps, first_capture_deltas, production_by_step, ships_by_step))

    _write(rows, args.output)
    _print_summary(rows)
    failed = [row for row in rows if row["passed"] != "1"]
    return 1 if failed and args.fail_on_target else 0


def _suite_specs(profile: str) -> list[SuiteSpec]:
    if profile == "v40":
        seeds = tuple(range(620, 640))
        v40_archive = ROOT / "submissions" / "v40_all2p_proxy_narrow_moving_blocker.tar.gz"
        v40 = f"submission:{v40_archive}"
        return [
            SuiteSpec("2p_v40_oos", 2, v40, seeds, 11),
            SuiteSpec("4p_v40_oos", 4, v40, seeds, 11),
        ]
    if profile == "v43":
        seeds = tuple(range(620, 640))
        v43_archive = ROOT / "submissions" / "v43_publicscore4p_plus_exactfanout_elite285_public79.tar.gz"
        v43 = f"submission:{v43_archive}"
        return [
            SuiteSpec("2p_v43_oos", 2, v43, seeds, 11),
            SuiteSpec("4p_v43_oos", 4, v43, seeds, 11),
        ]
    if profile == "smoke":
        return [
            SuiteSpec("4p_guardrail_static_smoke", 4, "zoo:starter_static_half", (600, 606, 612, 618), 4),
            SuiteSpec("4p_loss_bank_value_density", 4, "zoo:value_density", (600, 606, 611, 612, 614), 3, 8.0),
            SuiteSpec("4p_loss_bank_fast_exact", 4, "zoo:fast_exact_capturer", (603, 606, 612, 615, 618), 3, 8.0),
            SuiteSpec("4p_loss_bank_reinforcement", 4, "zoo:reinforcement_consolidator", (603, 606, 608, 615, 618), 4, 8.0),
            SuiteSpec("2p_fast_exact_smoke", 2, "zoo:fast_exact_capturer", (600, 603, 606, 612, 618), 4, 3.0),
        ]
    if profile == "gauntlet":
        return [
            SuiteSpec("2p_orbiting_rusher_tempo", 2, "zoo:productive_orbiting_rusher", (600, 603, 606, 609, 612, 615, 618), 7, 1.0),
            SuiteSpec("4p_guardrail_static_smoke", 4, "zoo:starter_static_half", (600, 606, 612, 618), 4),
            SuiteSpec("4p_value_density_loss_bank", 4, "zoo:value_density", (600, 611, 612, 614, 618), 3, 6.0),
            SuiteSpec("4p_nearest_loss_bank", 4, "zoo:nearest_sniper", (600, 603, 605, 608, 609), 4, 6.0),
            SuiteSpec("4p_fast_exact_loss_bank", 4, "zoo:fast_exact_capturer", (605, 612, 613, 615, 618), 3, 6.0),
            SuiteSpec("4p_orbiting_rusher_loss_bank", 4, "zoo:productive_orbiting_rusher", (600, 606, 611, 612, 614, 618), 4, 6.0),
            SuiteSpec("4p_reinforcement_loss_bank", 4, "zoo:reinforcement_consolidator", (603, 606, 608, 615, 618), 4, 8.0),
        ]
    if profile == "elite":
        out_of_sample = tuple(range(620, 640))
        return [
            SuiteSpec("2p_static_guardrail_oos", 2, "zoo:starter_static_half", out_of_sample, 20),
            SuiteSpec("2p_value_density_oos", 2, "zoo:value_density", out_of_sample, 20, 1.0),
            SuiteSpec("2p_fast_exact_oos", 2, "zoo:fast_exact_capturer", out_of_sample, 20, 2.0),
            SuiteSpec("2p_orbiting_rusher_oos", 2, "zoo:productive_orbiting_rusher", out_of_sample, 20, 1.0),
            SuiteSpec("2p_reinforcement_oos", 2, "zoo:reinforcement_consolidator", out_of_sample, 20, 2.0),
            SuiteSpec("2p_previous_guardrail_oos", 2, "zoo:previous_reachable_static_v3", out_of_sample, 20),
            SuiteSpec("4p_static_guardrail_oos", 4, "zoo:starter_static_half", out_of_sample, 20),
            SuiteSpec("4p_previous_guardrail_oos", 4, "zoo:previous_reachable_static_v3", out_of_sample, 20),
            SuiteSpec("4p_value_density_oos", 4, "zoo:value_density", out_of_sample, 18, 6.0),
            SuiteSpec("4p_fast_exact_oos", 4, "zoo:fast_exact_capturer", out_of_sample, 18, 6.0),
            SuiteSpec("4p_orbiting_rusher_oos", 4, "zoo:productive_orbiting_rusher", out_of_sample, 18, 6.0),
            SuiteSpec("4p_reinforcement_oos", 4, "zoo:reinforcement_consolidator", out_of_sample, 19, 6.0),
            SuiteSpec("4p_nearest_oos", 4, "zoo:nearest_sniper", out_of_sample, 19, 8.0),
            SuiteSpec("4p_value_density_loss_bank_perfect", 4, "zoo:value_density", (600, 606, 611, 612, 614, 618), 6, 4.0),
            SuiteSpec("4p_fast_exact_loss_bank_perfect", 4, "zoo:fast_exact_capturer", (605, 612, 613, 615, 618), 5, 4.0),
            SuiteSpec("4p_orbiting_rusher_loss_bank_perfect", 4, "zoo:productive_orbiting_rusher", (600, 606, 611, 612, 614, 618), 6, 4.0),
            SuiteSpec("4p_reinforcement_loss_bank_perfect", 4, "zoo:reinforcement_consolidator", (603, 606, 608, 615, 618), 5, 6.0),
            SuiteSpec("4p_nearest_loss_bank_perfect", 4, "zoo:nearest_sniper", (600, 603, 605, 608, 609), 5, 4.0),
        ]
    seeds = tuple(range(600, 620))
    return [
        SuiteSpec("2p_starter_guardrail", 2, "starter", seeds, 20),
        SuiteSpec("2p_static_guardrail", 2, "zoo:starter_static_half", seeds, 20),
        SuiteSpec("2p_value_density_hard", 2, "zoo:value_density", seeds, 20, 1.0),
        SuiteSpec("2p_fast_exact_hard", 2, "zoo:fast_exact_capturer", seeds, 18, 2.0),
        SuiteSpec("2p_orbiting_rusher_hard", 2, "zoo:productive_orbiting_rusher", seeds, 20, 1.0),
        SuiteSpec("2p_reinforcement_hard", 2, "zoo:reinforcement_consolidator", seeds, 20, 2.0),
        SuiteSpec("2p_nearest_guardrail", 2, "zoo:nearest_sniper", seeds, 20),
        SuiteSpec("2p_previous_guardrail", 2, "zoo:previous_reachable_static_v3", seeds, 20),
        SuiteSpec("4p_starter_guardrail", 4, "starter", seeds, 20),
        SuiteSpec("4p_static_guardrail", 4, "zoo:starter_static_half", seeds, 20),
        SuiteSpec("4p_value_density_hard", 4, "zoo:value_density", seeds, 17, 8.0),
        SuiteSpec("4p_fast_exact_hard", 4, "zoo:fast_exact_capturer", seeds, 15, 6.0),
        SuiteSpec("4p_orbiting_rusher_hard", 4, "zoo:productive_orbiting_rusher", seeds, 16, 6.0),
        SuiteSpec("4p_reinforcement_hard", 4, "zoo:reinforcement_consolidator", seeds, 18, 6.0),
        SuiteSpec("4p_nearest_hard", 4, "zoo:nearest_sniper", seeds, 18, 10.0),
        SuiteSpec("4p_previous_guardrail", 4, "zoo:previous_reachable_static_v3", seeds, 20),
        SuiteSpec("4p_loss_bank_value_density", 4, "zoo:value_density", (600, 606, 611, 612, 614), 3, 8.0),
        SuiteSpec("4p_loss_bank_fast_exact", 4, "zoo:fast_exact_capturer", (603, 606, 612, 615, 618), 3, 8.0),
        SuiteSpec("4p_loss_bank_reinforcement", 4, "zoo:reinforcement_consolidator", (603, 606, 608, 615, 618), 4, 8.0),
    ]


def _filtered_suite_specs(profile: str, suite_filters: list[str] | None, max_seeds_per_suite: int | None) -> list[SuiteSpec]:
    specs = _suite_specs(profile)
    if suite_filters:
        filters = tuple(value.lower() for value in suite_filters)
        specs = [spec for spec in specs if any(value in spec.name.lower() for value in filters)]
    if max_seeds_per_suite is not None:
        if max_seeds_per_suite < 1:
            raise SystemExit("--max-seeds-per-suite must be >= 1")
        specs = [
            SuiteSpec(
                name=spec.name,
                players=spec.players,
                opponent=spec.opponent,
                seeds=spec.seeds[:max_seeds_per_suite],
                target_wins=min(spec.target_wins, max_seeds_per_suite),
                target_avg_delta=spec.target_avg_delta,
            )
            for spec in specs
        ]
    return specs


def _run_specs(specs: list[SuiteSpec], jobs: int, batch_size: int | None = None) -> dict[int, list[GameResult]]:
    game_jobs = [
        GameJob(spec_index=spec_index, players=spec.players, opponent=spec.opponent, seed=seed)
        for spec_index, spec in enumerate(specs)
        for seed in spec.seeds
    ]
    results_by_spec: dict[int, list[GameResult]] = {index: [] for index in range(len(specs))}
    if jobs == 1 or len(game_jobs) <= 1:
        for result in _run_game_batch(game_jobs):
            results_by_spec[result.spec_index].append(result)
        return results_by_spec

    game_batches = batches(game_jobs, batch_size or _default_batch_size(game_jobs, jobs))
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for result_batch in executor.map(_run_game_batch, game_batches):
            for result in result_batch:
                results_by_spec[result.spec_index].append(result)
    return results_by_spec


def _run_game_job(job: GameJob) -> GameResult:
    make = _load_kaggle_make()
    opponent = get_opponent(job.opponent)
    return _run_game_job_with(make, opponent, job)


def _run_game_batch(game_jobs: list[GameJob]) -> list[GameResult]:
    make = _load_kaggle_make()
    opponents: dict[str, object] = {}
    results: list[GameResult] = []
    for job in game_jobs:
        opponent = opponents.get(job.opponent)
        if opponent is None:
            opponent = get_opponent(job.opponent)
            opponents[job.opponent] = opponent
        results.append(_run_game_job_with(make, opponent, job))
    return results


def _run_game_job_with(make, opponent, job: GameJob) -> GameResult:
    env = make("orbit_wars", configuration={"seed": job.seed}, debug=False)
    env.run(make_roster(agent, opponent, player_count=job.players))
    production_by_step: dict[int, int | None] = {}
    ships_by_step: dict[int, int | None] = {}
    for step in SNAPSHOT_STEPS:
        snapshot = player_economy_snapshot(env.steps, player=0, step_index=step)
        production_by_step[step] = snapshot.production if snapshot is not None else None
        ships_by_step[step] = snapshot.ships if snapshot is not None else None
    return GameResult(
        spec_index=job.spec_index,
        seed=job.seed,
        reward=env.steps[-1][0].reward,
        first_capture_step=first_planet_gain_step(env.steps, player=0),
        first_capture_delta=first_capture_delta_vs_fastest(env.steps, player=0),
        production_by_step=production_by_step,
        ships_by_step=ships_by_step,
    )


def _default_batch_size(game_jobs: list[GameJob], jobs: int) -> int:
    expensive_prefixes = ("submission:", "archive:", "file:", "external:")
    if any(job.opponent.startswith(expensive_prefixes) for job in game_jobs):
        return auto_batch_size(len(game_jobs), jobs)
    return 1


def _load_kaggle_make():
    return load_orbit_wars_make()


def _row_for_suite(
    timestamp: str,
    profile: str,
    spec: SuiteSpec,
    rewards: list[float | int | None],
    first_capture_steps: list[int | None],
    first_capture_deltas: list[int | None],
    production_by_step: dict[int, list[int | None]],
    ships_by_step: dict[int, list[int | None]],
) -> dict[str, str | int]:
    summary = summarize_rewards(rewards)
    timing = summarize_steps(first_capture_steps)
    deltas = summarize_steps(first_capture_deltas)
    passed_wins = int(summary["wins"] >= spec.target_wins)
    passed_delta = int(spec.target_avg_delta is None or deltas["avg"] <= spec.target_avg_delta)
    row: dict[str, str | int] = {
        "timestamp": timestamp,
        "profile": profile,
        "suite": spec.name,
        "players": spec.players,
        "opponent": spec.opponent,
        "seeds": _format_seeds(spec.seeds),
        "games": summary["games"],
        "wins": summary["wins"],
        "losses": summary["losses"],
        "draws": summary["draws"],
        "target_wins": spec.target_wins,
        "win_gap": int(summary["wins"]) - spec.target_wins,
        "win_rate": f"{summary['win_rate']:.3f}",
        "first_capture_rate": f"{timing['hit_rate']:.3f}",
        "avg_first_capture_step": f"{timing['avg']:.1f}",
        "avg_first_capture_delta": f"{deltas['avg']:.1f}",
        "target_avg_delta": "" if spec.target_avg_delta is None else f"{spec.target_avg_delta:.1f}",
        "delta_gap": "" if spec.target_avg_delta is None else f"{spec.target_avg_delta - deltas['avg']:.1f}",
        "passed_wins": str(passed_wins),
        "passed_delta": str(passed_delta),
        "passed": str(int(passed_wins and passed_delta)),
    }
    for step in SNAPSHOT_STEPS:
        production = summarize_steps(production_by_step[step])
        ships = summarize_steps(ships_by_step[step])
        row[f"avg_production_{step}"] = f"{production['avg']:.1f}"
        row[f"avg_ships_{step}"] = f"{ships['avg']:.1f}"
    return row


def _write(rows: list[dict[str, str | int]], output: Path | None) -> None:
    fieldnames = [
        "timestamp",
        "profile",
        "suite",
        "players",
        "opponent",
        "seeds",
        "games",
        "wins",
        "losses",
        "draws",
        "target_wins",
        "win_gap",
        "win_rate",
        "first_capture_rate",
        "avg_first_capture_step",
        "avg_first_capture_delta",
        "target_avg_delta",
        "delta_gap",
        "passed_wins",
        "passed_delta",
        "passed",
    ]
    for step in SNAPSHOT_STEPS:
        fieldnames.extend([f"avg_production_{step}", f"avg_ships_{step}"])
    if output is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    latest = output.parent / "latest_hard_scorecard.csv"
    with latest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


def _print_summary(rows: list[dict[str, str | int]]) -> None:
    wins = sum(int(row["wins"]) for row in rows)
    games = sum(int(row["games"]) for row in rows)
    target_wins = sum(int(row["target_wins"]) for row in rows)
    failed = [row for row in rows if row["passed"] != "1"]
    print(f"scorecard_wins={wins}/{games} target_wins={target_wins}/{games} failed_suites={len(failed)}/{len(rows)}")
    for row in failed:
        print(
            f"FAIL {row['suite']}: wins={row['wins']}/{row['games']} "
            f"target={row['target_wins']} avg_delta={row['avg_first_capture_delta']} "
            f"target_delta={row['target_avg_delta']}"
        )


def _format_seeds(seeds: Iterable[int]) -> str:
    values = tuple(seeds)
    if not values:
        return ""
    if values == tuple(range(values[0], values[-1] + 1)):
        return f"{values[0]}-{values[-1]}"
    return " ".join(str(seed) for seed in values)


def _default_jobs() -> int:
    cpu_count = os.cpu_count() or 2
    return max(1, min(8, cpu_count - 1))


if __name__ == "__main__":
    raise SystemExit(main())
