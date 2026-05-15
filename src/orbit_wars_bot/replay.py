"""Utilities for reading Kaggle replay JSON files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class ReplayAgentStep:
    step_index: int
    player_index: int
    observation: Any
    action: Any
    reward: float | int | None = None
    status: str | None = None


def load_replay(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def iter_replay_agent_steps(replay: Any) -> Iterator[ReplayAgentStep]:
    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    for step_index, step in enumerate(steps or []):
        if not isinstance(step, list):
            continue
        for player_index, agent_state in enumerate(step):
            if not isinstance(agent_state, dict):
                continue
            yield ReplayAgentStep(
                step_index=step_index,
                player_index=player_index,
                observation=agent_state.get("observation", {}),
                action=agent_state.get("action"),
                reward=agent_state.get("reward"),
                status=agent_state.get("status"),
            )


def observations_from_replay(replay: Any, player_index: int | None = None) -> list[Any]:
    return [
        row.observation
        for row in iter_replay_agent_steps(replay)
        if row.observation is not None and (player_index is None or row.player_index == player_index)
    ]
