from __future__ import annotations

import sys
from pathlib import Path

try:
    from orbit_wars_bot.agent import agent
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from orbit_wars_bot.agent import agent

__all__ = ["agent"]
