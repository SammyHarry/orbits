#!/usr/bin/env python3
"""Benchmark the current agent against archived submission packages.

The Kaggle submission archives contain an ``orbit_wars_bot`` package. Importing
multiple archives directly in one process is unsafe because Python will reuse
the first package name it sees. This tool extracts each archive, copies the bot
package under a unique module name, and imports that renamed package so the
current source can be compared against real archived behavior.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent as current_agent
from orbit_wars_bot.benchmark import (
    first_capture_delta_vs_fastest,
    first_planet_gain_step,
    player_economy_snapshot,
    summarize_rewards,
)
from kaggle_import import load_orbit_wars_make
from parallelism import auto_batch_size, batches

SNAPSHOT_STEPS = (50, 100, 200)
DEFAULT_ARCHIVES = (
    ("v15", ROOT / "submissions" / "v15_no_sequence_predictor_static_reactive.tar.gz"),
    ("v20", ROOT / "submissions" / "v20_fast_exact_orbit_eta22_candidate.tar.gz"),
)


@dataclass(frozen=True)
class ArchiveSpec:
    tag: str
    path: Path


@dataclass(frozen=True)
class ArchiveGameJob:
    timestamp: str
    archive: ArchiveSpec
    players: int
    seed: int
    seat: int


_ARCHIVE_AGENT_CACHE: dict[tuple[str, str], Callable] = {}
_ARCHIVE_CACHE_DIR: Path | None = None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        action="append",
        default=None,
        metavar="TAG=PATH",
        help="Archived submission tar.gz to benchmark against. May be repeated.",
    )
    parser.add_argument("--players", type=int, nargs="+", choices=(2, 4), default=[2, 4])
    parser.add_argument("--seeds", default="600-609", help="Seed list or range, for example 600-609 or 600,603,606.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=_default_jobs(), help="Parallel game workers. Use 1 for serial execution.")
    parser.add_argument("--batch-size", type=int, default=None, help="Games per worker task. Defaults to an automatic size.")
    args = parser.parse_args()
    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    try:
        make = load_orbit_wars_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    archives = _archive_specs(args.archive)
    seeds = tuple(_parse_seed_spec(args.seeds))
    if not seeds:
        print("No seeds selected.", file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.jobs == 1:
        rows: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory(prefix="orbit_archive_gate_") as tmp:
            tmp_path = Path(tmp)
            for archive in archives:
                opponent = _load_archive_agent(archive, tmp_path)
                for players in args.players:
                    rows.extend(_run_archive_suite(make, timestamp, archive, opponent, players, seeds))
    else:
        rows = _run_archive_jobs(timestamp, archives, tuple(args.players), seeds, args.jobs, args.batch_size)

    output = args.output or _default_output_path()
    _write(rows, output)
    _print_summary(rows)
    return 0


def _archive_specs(raw_specs: list[str] | None) -> list[ArchiveSpec]:
    if raw_specs is None:
        return [ArchiveSpec(tag, path) for tag, path in DEFAULT_ARCHIVES]
    specs = []
    for raw in raw_specs:
        if "=" not in raw:
            raise SystemExit(f"Archive must be TAG=PATH: {raw}")
        tag, path = raw.split("=", 1)
        clean_tag = _safe_module_suffix(tag)
        if not clean_tag:
            raise SystemExit(f"Archive tag must contain a letter or number: {tag}")
        specs.append(ArchiveSpec(clean_tag, Path(path).expanduser().resolve()))
    return specs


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


def _load_archive_agent(archive: ArchiveSpec, tmp_path: Path) -> Callable:
    if not archive.path.exists():
        raise SystemExit(f"Archive not found: {archive.path}")

    extract_dir = tmp_path / f"extract_{archive.tag}"
    package_name = f"orbit_wars_bot_archive_{archive.tag}"
    package_dir = tmp_path / package_name
    with tarfile.open(archive.path, "r:gz") as tar:
        try:
            tar.extractall(extract_dir, filter="data")
        except TypeError:
            tar.extractall(extract_dir)

    source_package = extract_dir / "orbit_wars_bot"
    if not source_package.is_dir():
        raise SystemExit(f"Archive does not contain orbit_wars_bot/: {archive.path}")
    shutil.copytree(source_package, package_dir)

    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    module = importlib.import_module(f"{package_name}.agent")
    archive_agent = getattr(module, "agent", None)
    if archive_agent is None:
        raise SystemExit(f"Archive package does not expose agent(): {archive.path}")
    return archive_agent


def _run_archive_suite(
    make: Callable,
    timestamp: str,
    archive: ArchiveSpec,
    opponent_agent: Callable,
    players: int,
    seeds: tuple[int, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for seat in range(players):
            roster = [opponent_agent] * players
            roster[seat] = current_agent
            env = make("orbit_wars", configuration={"seed": seed}, debug=False)
            env.run(roster)
            rows.append(_row_for_game(timestamp, archive, players, seed, seat, env.steps))
    return rows


def _run_archive_jobs(
    timestamp: str,
    archives: tuple[ArchiveSpec, ...] | list[ArchiveSpec],
    players_values: tuple[int, ...],
    seeds: tuple[int, ...],
    jobs: int,
    batch_size: int | None = None,
) -> list[dict[str, object]]:
    game_jobs = [
        ArchiveGameJob(timestamp=timestamp, archive=archive, players=players, seed=seed, seat=seat)
        for archive in archives
        for players in players_values
        for seed in seeds
        for seat in range(players)
    ]
    game_batches = batches(game_jobs, batch_size or auto_batch_size(len(game_jobs), jobs))
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        return sorted(
            (row for row_batch in executor.map(_run_archive_job_batch, game_batches) for row in row_batch),
            key=lambda row: (str(row["archive"]), int(row["players"]), int(row["seed"]), int(row["seat"])),
        )


def _run_archive_game_job(job: ArchiveGameJob) -> dict[str, object]:
    make = load_orbit_wars_make()
    return _run_archive_game_job_with(make, job)


def _run_archive_job_batch(game_jobs: list[ArchiveGameJob]) -> list[dict[str, object]]:
    make = load_orbit_wars_make()
    return [_run_archive_game_job_with(make, job) for job in game_jobs]


def _run_archive_game_job_with(make: Callable, job: ArchiveGameJob) -> dict[str, object]:
    opponent_agent = _load_archive_agent_cached(job.archive)
    roster = [opponent_agent] * job.players
    roster[job.seat] = current_agent
    env = make("orbit_wars", configuration={"seed": job.seed}, debug=False)
    env.run(roster)
    return _row_for_game(job.timestamp, job.archive, job.players, job.seed, job.seat, env.steps)


def _load_archive_agent_cached(archive: ArchiveSpec) -> Callable:
    global _ARCHIVE_CACHE_DIR
    key = (archive.tag, str(archive.path))
    cached = _ARCHIVE_AGENT_CACHE.get(key)
    if cached is not None:
        return cached
    if _ARCHIVE_CACHE_DIR is None:
        _ARCHIVE_CACHE_DIR = Path(tempfile.mkdtemp(prefix="orbit_archive_gate_worker_"))
    agent = _load_archive_agent(archive, _ARCHIVE_CACHE_DIR)
    _ARCHIVE_AGENT_CACHE[key] = agent
    return agent


def _row_for_game(
    timestamp: str,
    archive: ArchiveSpec,
    players: int,
    seed: int,
    seat: int,
    steps: list[object],
) -> dict[str, object]:
    reward = steps[-1][seat].reward
    snapshots = {
        step: player_economy_snapshot(steps, player=seat, step_index=step)
        for step in SNAPSHOT_STEPS
    }
    row: dict[str, object] = {
        "timestamp": timestamp,
        "archive": archive.tag,
        "archive_path": str(archive.path),
        "players": players,
        "seed": seed,
        "seat": seat,
        "reward": reward,
        "result": _result_label(reward),
        "first_capture_step": first_planet_gain_step(steps, player=seat),
        "first_capture_delta": first_capture_delta_vs_fastest(steps, player=seat),
        "final_step": len(steps) - 1,
    }
    for step, snapshot in snapshots.items():
        row[f"production_{step}"] = "" if snapshot is None else snapshot.production
        row[f"ships_{step}"] = "" if snapshot is None else snapshot.ships
    return row


def _result_label(reward: float | int | None) -> str:
    if reward is None:
        return "draw"
    if reward > 0:
        return "win"
    if reward < 0:
        return "loss"
    return "draw"


def _write(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "archive",
        "archive_path",
        "players",
        "seed",
        "seat",
        "reward",
        "result",
        "first_capture_step",
        "first_capture_delta",
        "final_step",
    ]
    for step in SNAPSHOT_STEPS:
        fieldnames.extend([f"production_{step}", f"ships_{step}"])
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    latest = output.parent / "latest_archive_gate.csv"
    with latest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


def _print_summary(rows: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, int], list[float | int]] = {}
    for row in rows:
        key = (str(row["archive"]), int(row["players"]))
        grouped.setdefault(key, []).append(_reward_for_summary(row["reward"]))

    for (archive, players), rewards in sorted(grouped.items()):
        summary = summarize_rewards(rewards)
        print(
            f"archive_gate current_vs_{archive}_{players}p: "
            f"wins={summary['wins']}/{summary['games']} "
            f"losses={summary['losses']} draws={summary['draws']} "
            f"win_rate={summary['win_rate']:.3f}"
        )


def _default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return ROOT / "runs" / f"archive_gate_{stamp}.csv"


def _default_jobs() -> int:
    cpu_count = os.cpu_count() or 2
    return max(1, min(8, cpu_count - 1))


def _reward_for_summary(reward: object) -> float:
    if isinstance(reward, (float, int)):
        return float(reward)
    return 0.0


def _safe_module_suffix(raw: str) -> str:
    chars = [char.lower() if char.isalnum() else "_" for char in raw]
    suffix = "".join(chars).strip("_")
    if suffix and suffix[0].isdigit():
        suffix = f"v{suffix}"
    return suffix


if __name__ == "__main__":
    raise SystemExit(main())
