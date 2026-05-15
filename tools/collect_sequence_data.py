#!/usr/bin/env python3
"""Collect sequence-conditioned examples from local Orbit Wars games."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.agent import agent
from orbit_wars_bot.collection import collect_sequence_examples_from_observations
from orbit_wars_bot.graph_sequence import write_sequence_jsonl
from kaggle_import import load_orbit_wars_make


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="sequence_examples.jsonl")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--opponent", default="random")
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=20000)
    args = parser.parse_args()

    try:
        make = load_orbit_wars_make()
    except ImportError:
        print('Missing dependency: pip install "kaggle-environments>=1.28.0"', file=sys.stderr)
        return 2

    examples = []

    for offset in range(args.games):
        if len(examples) >= args.max_examples:
            break
        seed = args.seed_start + offset
        observations: list[Any] = []

        def recording_agent(obs: Any, config: Any | None = None):
            observations.append(obs)
            return agent(obs, config)

        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([recording_agent, args.opponent])
        game_examples = collect_sequence_examples_from_observations(observations, candidate_count=args.candidate_count)
        examples.extend(game_examples)
        if len(examples) > args.max_examples:
            del examples[args.max_examples :]
        print(f"game={offset + 1} seed={seed} observations={len(observations)} examples={len(examples)}")

    write_sequence_jsonl(args.output, examples)
    print(f"Wrote {len(examples)} examples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
