#!/usr/bin/env python3
"""Train an offline graph-augmented edge ranker from JSONL examples."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.graph_edge_model import train_graph_edge_ranker
from orbit_wars_bot.training import read_training_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", help="Path to graph edge JSONL training examples")
    parser.add_argument("--output", default="graph_edge_ranker.json", help="Output JSON weights")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    args = parser.parse_args()

    examples = read_training_jsonl(args.examples)
    if not examples:
        print("No training examples found", file=sys.stderr)
        return 2

    ranker = train_graph_edge_ranker(examples, epochs=args.epochs, learning_rate=args.learning_rate)
    ranker.to_json(args.output)
    print(f"Wrote {args.output} from {len(examples)} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
