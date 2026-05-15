"""Lightweight Kaggle environment loading for local Orbit Wars tools."""

from __future__ import annotations

import contextlib
import io
import os
from typing import Callable


def load_orbit_wars_make() -> Callable:
    """Import kaggle_environments while registering only Orbit Wars.

    Recent kaggle-environments releases import all bundled environments at
    package import time. Some unrelated LLM environments pull in heavy
    dependencies, which makes local scorecards slow or appear hung. These tools
    only need Orbit Wars, so temporarily filter the env directory listing.
    """

    original_listdir = os.listdir

    def orbit_wars_only(path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> list[str]:
        entries = original_listdir(path)
        normalized = os.fsdecode(path)
        env_suffix = os.path.join("kaggle_environments", "envs")
        if normalized.endswith(env_suffix):
            return [entry for entry in entries if entry == "orbit_wars"]
        return entries

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        os.listdir = orbit_wars_only
        try:
            from kaggle_environments import make
        finally:
            os.listdir = original_listdir

    return make
