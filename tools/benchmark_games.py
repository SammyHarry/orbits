#!/usr/bin/env python3
"""Run per-game Orbit Wars diagnostics for one opponent."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent
from orbit_wars_bot.benchmark import first_capture_delta_vs_fastest, first_planet_gain_step, make_roster
from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.opponents import get_opponent
from kaggle_import import load_orbit_wars_make


@dataclass(frozen=True)
class GameJob:
    players: int
    opponent: str
    seed: int


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=600)
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--opponent", default="zoo:value_density")
    parser.add_argument("--jobs", type=int, default=_default_jobs(), help="Parallel game workers. Use 1 for deterministic single-process runs.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    try:
        _load_kaggle_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    jobs = [GameJob(args.players, args.opponent, args.seed_start + offset) for offset in range(args.games)]
    rows = _run_jobs(jobs, args.jobs)

    _write(rows, args.output)
    return 0


def _run_jobs(jobs: list[GameJob], workers: int) -> list[dict[str, object]]:
    if workers == 1 or len(jobs) <= 1:
        return [_run_game_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return sorted(executor.map(_run_game_job, jobs), key=lambda row: int(row["seed"]))


def _run_game_job(job: GameJob) -> dict[str, object]:
    make = _load_kaggle_make()
    opponent = get_opponent(job.opponent)
    env = make("orbit_wars", configuration={"seed": job.seed}, debug=False)
    env.run(make_roster(agent, opponent, player_count=job.players))
    reward = env.steps[-1][0].reward
    return {
        "seed": job.seed,
        "reward": reward,
        "first_capture_step": first_planet_gain_step(env.steps, player=0),
        "first_capture_delta": first_capture_delta_vs_fastest(env.steps, player=0),
        "final_step": len(env.steps) - 1,
        **_player_trajectory_summary(env.steps, player=0),
    }


def _write(rows: list[dict[str, object]], output: Path | None) -> None:
    fieldnames = [
        "seed",
        "reward",
        "first_capture_step",
        "first_capture_delta",
        "final_step",
        "max_planets",
        "max_production",
        "final_planets",
        "final_production",
        "final_ships",
    ]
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
        print(f"Wrote {len(rows)} rows to {output}")


def _player_trajectory_summary(steps: list[object], player: int) -> dict[str, int]:
    max_planets = 0
    max_production = 0
    final_planets = 0
    final_production = 0
    final_ships = 0
    for step in steps:
        if not isinstance(step, list) or player >= len(step):
            continue
        observation = step[player].get("observation", {}) if isinstance(step[player], dict) else {}
        state = parse_observation({**observation, "player": player} if isinstance(observation, dict) else observation)
        planets = [planet for planet in state.planets if planet.owner == player]
        fleets = [fleet for fleet in state.fleets if fleet.owner == player]
        production = sum(planet.production for planet in planets)
        ships = sum(planet.ships for planet in planets) + sum(fleet.ships for fleet in fleets)
        max_planets = max(max_planets, len(planets))
        max_production = max(max_production, production)
        final_planets = len(planets)
        final_production = production
        final_ships = ships
    return {
        "max_planets": max_planets,
        "max_production": max_production,
        "final_planets": final_planets,
        "final_production": final_production,
        "final_ships": final_ships,
    }


def _load_kaggle_make():
    return load_orbit_wars_make()


def _default_jobs() -> int:
    cpu_count = os.cpu_count() or 2
    return max(1, min(8, cpu_count - 1))


if __name__ == "__main__":
    raise SystemExit(main())
