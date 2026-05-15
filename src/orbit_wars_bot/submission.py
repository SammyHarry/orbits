"""Submission bundle manifest helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

RUNTIME_MODULES = (
    "__init__.py",
    "agent.py",
    "game.py",
    "graph_features.py",
    "graph_model.py",
    "graph_sequence.py",
    "heuristic.py",
    "memory.py",
    "missions.py",
    "opponents.py",
    "phase.py",
    "planning.py",
    "public_heuristic_proxy.py",
    "public_score_proxy.py",
    "submission.py",
)


def submission_manifest(root: str | Path) -> Iterator[tuple[str, Path]]:
    root_path = Path(root)
    yield "main.py", root_path / "main.py"

    package_dir = root_path / "src" / "orbit_wars_bot"
    for filename in RUNTIME_MODULES:
        path = package_dir / filename
        if path.exists():
            yield str(Path("orbit_wars_bot") / filename), path

    scorer_path = root_path / "graph_scorer.json"
    if scorer_path.exists():
        yield "orbit_wars_bot/graph_scorer.json", scorer_path

    sequence_path = root_path / "graph_sequence_predictor.json"
    if sequence_path.exists():
        yield "orbit_wars_bot/graph_sequence_predictor.json", sequence_path
