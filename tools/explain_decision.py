#!/usr/bin/env python3
"""Explain the local agent decision for an observation JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.diagnostics import explain_decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("observation", help="Path to a JSON observation object")
    parser.add_argument("--candidate-count", type=int, default=8)
    args = parser.parse_args()

    obs = json.loads(Path(args.observation).read_text())
    print(json.dumps(explain_decision(obs, candidate_count=args.candidate_count), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
