#!/usr/bin/env python3
"""Train a lightweight candidate-edge scorer from JSONL examples.

Expected JSONL row format:
{"candidate_features": [[...], [...]], "label_index": 1}

This is deliberately small and dependency-free. It gives us an immediate learned
ranking loop before moving to PyTorch/GNN experiments.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.training import read_training_jsonl, train_candidate_perceptron


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", help="Path to JSONL training examples")
    parser.add_argument("--output", default="graph_scorer.json", help="Output JSON weights")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    args = parser.parse_args()

    examples = read_training_jsonl(args.examples)
    if not examples:
        print("No training examples found", file=sys.stderr)
        return 2

    scorer = train_candidate_perceptron(examples, epochs=args.epochs, learning_rate=args.learning_rate)
    scorer.to_json(args.output)
    print(f"Wrote {args.output} from {len(examples)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
