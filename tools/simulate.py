#!/usr/bin/env python3
"""Run a local Orbit Wars match if kaggle-environments is installed."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent
from kaggle_import import load_orbit_wars_make


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opponent", default="random", help="Kaggle opponent name or agent path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()

    try:
        make = load_orbit_wars_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    opponents = [args.opponent] if args.players == 2 else [args.opponent, args.opponent, args.opponent]
    env = make("orbit_wars", configuration={"seed": args.seed}, debug=True)
    env.run([agent, *opponents])
    for idx, state in enumerate(env.steps[-1]):
        print(f"Player {idx}: reward={state.reward} status={state.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
