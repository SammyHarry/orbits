#!/usr/bin/env python3
"""Download Kaggle Orbit Wars replay JSON once Kaggle auth is configured."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-id", action="append", default=[], help="Episode id to download; may be repeated")
    parser.add_argument("--output-dir", default="replays")
    args = parser.parse_args()

    kaggle = _find_kaggle_cli()
    if kaggle is None:
        print(
            "Kaggle CLI is not available. Install it with `python -m pip install kaggle` "
            "and authenticate with `kaggle auth login` or an API token.",
            file=sys.stderr,
        )
        return 2

    if not args.episode_id:
        print("Pass at least one --episode-id. List episodes with `kaggle competitions episodes <SUBMISSION_ID>`.", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for episode_id in args.episode_id:
        cmd = [kaggle, "competitions", "replay", str(episode_id), "-p", str(output_dir)]
        print(" ".join(cmd))
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print("Replay download failed. Confirm you joined Orbit Wars and authenticated Kaggle CLI.", file=sys.stderr)
            return result.returncode
    return 0


def _find_kaggle_cli() -> str | None:
    path = shutil.which("kaggle")
    if path is not None:
        return path
    sibling = Path(sys.executable).with_name("kaggle")
    if sibling.exists():
        return str(sibling)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
