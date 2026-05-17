#!/usr/bin/env python3
"""Run the current agent against downloaded public leaderboard bots."""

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
from orbit_wars_bot.benchmark import first_capture_delta_vs_fastest, first_planet_gain_step, make_roster, summarize_rewards
from orbit_wars_bot.opponents import external_file_bot
from kaggle_import import load_orbit_wars_make
from parallelism import auto_batch_size, batches

DEFAULT_BOTS = (
    Path("/Users/samharrington/Downloads/[LB]_[SCORE]_[1101+].ipynb"),
    Path("/Users/samharrington/Downloads/1103-peaking-bot.ipynb"),
    Path("/Users/samharrington/Downloads/lb-highest-1000-search-learned-value-function.ipynb"),
    Path("/Users/samharrington/Downloads/orbit_wars_heuristic_agent_scored_1000.py"),
    Path("/Users/samharrington/Downloads/orbit-wars-1000-public-score-agent.ipynb"),
)


@dataclass(frozen=True)
class GameJob:
    bot_path: Path
    players: int
    seed: int


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot", action="append", type=Path, default=None, help="Downloaded .py/.ipynb bot path. May be repeated.")
    parser.add_argument("--players", type=int, nargs="+", choices=(2, 4), default=[2])
    parser.add_argument("--seeds", default="620-624", help="Seed list/range, for example 620-624 or 620,623,638.")
    parser.add_argument("--jobs", type=int, default=_default_jobs())
    parser.add_argument("--batch-size", type=int, default=None, help="Games per worker task. Defaults to an automatic size.")
    parser.add_argument("--target-wins", type=int, default=None, help="Total win target across all games.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fail-on-target", action="store_true")
    args = parser.parse_args()

    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    try:
        load_orbit_wars_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    bot_paths = tuple(path.expanduser().resolve() for path in (args.bot or DEFAULT_BOTS))
    missing = [path for path in bot_paths if not path.exists()]
    if missing:
        print("Missing leaderboard bot files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 2

    seeds = tuple(_parse_seed_spec(args.seeds))
    if not seeds:
        print("No seeds selected.", file=sys.stderr)
        return 2

    rows = _run_jobs(
        [GameJob(bot_path=bot, players=players, seed=seed) for bot in bot_paths for players in args.players for seed in seeds],
        args.jobs,
        args.batch_size,
    )
    output = args.output or _default_output_path()
    _write(rows, output)
    wins = _print_summary(rows, args.target_wins)
    if args.fail_on_target and args.target_wins is not None and wins < args.target_wins:
        return 1
    return 0


def _run_jobs(jobs: list[GameJob], workers: int, batch_size: int | None = None) -> list[dict[str, object]]:
    if workers == 1 or len(jobs) <= 1:
        return _run_game_batch(jobs)
    job_batches = batches(jobs, batch_size or auto_batch_size(len(jobs), workers))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return sorted(
            (row for row_batch in executor.map(_run_game_batch, job_batches) for row in row_batch),
            key=lambda row: (str(row["bot"]), int(row["players"]), int(row["seed"])),
        )


def _run_game_job(job: GameJob) -> dict[str, object]:
    make = load_orbit_wars_make()
    opponent = external_file_bot(job.bot_path)
    return _run_game_job_with(make, opponent, job)


def _run_game_batch(jobs: list[GameJob]) -> list[dict[str, object]]:
    make = load_orbit_wars_make()
    opponents: dict[Path, object] = {}
    rows: list[dict[str, object]] = []
    for job in jobs:
        opponent = opponents.get(job.bot_path)
        if opponent is None:
            opponent = external_file_bot(job.bot_path)
            opponents[job.bot_path] = opponent
        rows.append(_run_game_job_with(make, opponent, job))
    return rows


def _run_game_job_with(make, opponent, job: GameJob) -> dict[str, object]:
    env = make("orbit_wars", configuration={"seed": job.seed}, debug=False)
    env.run(make_roster(agent, opponent, player_count=job.players))
    reward = env.steps[-1][0].reward
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bot": job.bot_path.name,
        "bot_path": str(job.bot_path),
        "players": job.players,
        "seed": job.seed,
        "reward": reward,
        "result": _result_label(reward),
        "first_capture_step": first_planet_gain_step(env.steps, player=0),
        "first_capture_delta": first_capture_delta_vs_fastest(env.steps, player=0),
        "final_step": len(env.steps) - 1,
    }


def _write(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "bot",
        "bot_path",
        "players",
        "seed",
        "reward",
        "result",
        "first_capture_step",
        "first_capture_delta",
        "final_step",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    latest = output.parent / "latest_leaderboard_bot_scorecard.csv"
    with latest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


def _print_summary(rows: list[dict[str, object]], target_wins: int | None) -> int:
    rewards = [_reward_for_summary(row["reward"]) for row in rows]
    total = summarize_rewards(rewards)
    target = "" if target_wins is None else f" target_wins={target_wins}/{total['games']}"
    print(
        f"leaderboard_scorecard wins={total['wins']}/{total['games']} "
        f"losses={total['losses']} draws={total['draws']} win_rate={total['win_rate']:.3f}{target}"
    )
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        grouped.setdefault((str(row["bot"]), int(row["players"])), []).append(_reward_for_summary(row["reward"]))
    for (bot, players), values in sorted(grouped.items()):
        summary = summarize_rewards(values)
        print(f"{bot} {players}p: wins={summary['wins']}/{summary['games']} losses={summary['losses']} draws={summary['draws']}")
    return int(total["wins"])


def _parse_seed_spec(raw: str) -> Iterable[int]:
    for part in raw.replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            step = 1 if end >= start else -1
            yield from range(start, end + step, step)
        else:
            yield int(part)


def _result_label(reward: float | int | None) -> str:
    if reward is None:
        return "draw"
    if reward > 0:
        return "win"
    if reward < 0:
        return "loss"
    return "draw"


def _reward_for_summary(reward: object) -> float:
    if isinstance(reward, (float, int)):
        return float(reward)
    return 0.0


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return ROOT / "runs" / f"leaderboard_bot_scorecard_{stamp}.csv"


def _default_jobs() -> int:
    cpu_count = os.cpu_count() or 2
    return max(1, min(5, cpu_count - 1))


if __name__ == "__main__":
    raise SystemExit(main())
