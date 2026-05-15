#!/usr/bin/env python3
"""Create a Kaggle-ready tar.gz with main.py and orbit_wars_bot at archive root."""

from __future__ import annotations

from pathlib import Path
import io
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_wars_bot.submission import submission_manifest

OUTPUT = ROOT / "submission.tar.gz"


def main() -> None:
    with tarfile.open(OUTPUT, "w:gz") as tar:
        for arcname, path in submission_manifest(ROOT):
            data = path.read_bytes()
            info = tarfile.TarInfo(arcname)
            stat = path.stat()
            info.size = len(data)
            info.mode = stat.st_mode
            info.mtime = stat.st_mtime
            tar.addfile(info, io.BytesIO(data))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
