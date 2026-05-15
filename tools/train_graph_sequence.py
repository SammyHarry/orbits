#!/usr/bin/env python3
"""Train a compact sequence-conditioned candidate scorer from JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.graph_sequence import read_sequence_jsonl, train_sequence_perceptron


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", help="Path to sequence JSONL examples")
    parser.add_argument("--output", default="graph_sequence_predictor.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    args = parser.parse_args()

    examples = read_sequence_jsonl(args.examples)
    if not examples:
        print("No sequence examples found", file=sys.stderr)
        return 2

    predictor = train_sequence_perceptron(examples, epochs=args.epochs, learning_rate=args.learning_rate)
    predictor.to_json(args.output)
    print(f"Wrote {args.output} from {len(examples)} sequence examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
