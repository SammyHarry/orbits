#!/usr/bin/env python3
"""Run a small local benchmark batch against a Kaggle built-in opponent."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent
from orbit_wars_bot.benchmark import make_roster, summarize_rewards
from orbit_wars_bot.opponents import get_opponent
from kaggle_import import load_orbit_wars_make


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--opponent", default="random")
    parser.add_argument("--players", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()

    try:
        make = load_orbit_wars_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    rewards = []
    for offset in range(args.games):
        seed = args.seed_start + offset
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run(make_roster(agent, get_opponent(args.opponent), player_count=args.players))
        reward = env.steps[-1][0].reward
        rewards.append(reward)
        print(f"seed={seed} reward={reward}")

    summary = summarize_rewards(rewards)
    print(
        "games={games} wins={wins} losses={losses} draws={draws} win_rate={win_rate:.3f}".format(
            **summary
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
