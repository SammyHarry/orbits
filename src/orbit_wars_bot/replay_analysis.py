"""Replay-level opponent policy summaries."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

from .benchmark import first_capture_delta_vs_fastest, first_planet_gain_step
from .game import GameState, Planet, distance, parse_observation, ray_board_exit_distance, ray_circle_distance


@dataclass(frozen=True)
class ReplayPolicySummary:
    replay_id: str
    player: int
    team: str
    reward: float | int | None
    first_launch_step: int | None
    first_capture_step: int | None
    first_capture_delta: int | None
    launches: int
    ships_launched: int
    neutral_launches: int
    enemy_launches: int
    own_launches: int
    unknown_launches: int
    first_launch_category: str
    first_launch_ships: int | None
    first_launch_target_owner: int | None
    first_launch_target_ships: int | None
    first_launch_target_production: int | None
    first_launch_distance: float | None
    first_launch_capture_sized: bool | None

    @property
    def expansion_rate(self) -> float:
        return self.neutral_launches / self.launches if self.launches else 0.0

    @property
    def aggression_rate(self) -> float:
        return self.enemy_launches / self.launches if self.launches else 0.0

    @property
    def reinforcement_rate(self) -> float:
        return self.own_launches / self.launches if self.launches else 0.0


def first_launch_examples_from_replay(
    replay: Any,
    replay_id: str = "",
    winner_only: bool = False,
    include_unknown: bool = False,
    exclude_teams: set[str] | None = None,
    include_teams: set[str] | None = None,
    player_indices: set[int] | None = None,
) -> list[dict[str, object]]:
    """Build one JSON-serializable row per move in each player's first launch step."""

    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    if not isinstance(steps, list) or not steps:
        return []

    team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
    final = steps[-1] if isinstance(steps[-1], list) else []
    player_count = len(steps[0]) if isinstance(steps[0], list) else 0
    rows: list[dict[str, object]] = []
    for player in range(player_count):
        team = team_names[player] if player < len(team_names) else ""
        reward = _reward(final, player)
        if player_indices is not None and player not in player_indices:
            continue
        if winner_only and not _winning_reward(reward):
            continue
        if exclude_teams and team in exclude_teams:
            continue
        if include_teams and team not in include_teams:
            continue
        rows.extend(
            _first_launch_rows_for_player(
                steps,
                replay_id=replay_id,
                player=player,
                player_count=player_count,
                team=team,
                reward=reward,
                include_unknown=include_unknown,
            )
        )
    return rows


def target_overcommitment_rows_from_replay(
    replay: Any,
    replay_id: str = "",
    max_step: int = 120,
    include_teams: set[str] | None = None,
    player_indices: set[int] | None = None,
) -> list[dict[str, object]]:
    """Find same-step duplicate launches into the same neutral target."""

    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    if not isinstance(steps, list) or not steps:
        return []

    team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
    final = steps[-1] if isinstance(steps[-1], list) else []
    player_count = len(steps[0]) if isinstance(steps[0], list) else 0
    rows: list[dict[str, object]] = []
    for player in range(player_count):
        team = team_names[player] if player < len(team_names) else ""
        if player_indices is not None and player not in player_indices:
            continue
        if include_teams and team not in include_teams:
            continue
        for step_index, step in enumerate(steps):
            if step_index > max_step:
                break
            if not isinstance(step, list) or player >= len(step) or not isinstance(step[player], dict):
                continue
            action = step[player].get("action")
            if not isinstance(action, list):
                continue
            valid_moves = [move for move in action if _valid_move(move)]
            if len(valid_moves) < 2:
                continue
            observation = _decision_observation_for_action(steps, step_index, player, valid_moves)
            state = parse_observation(observation)
            grouped: dict[int, list[tuple[int, int, Planet]]] = {}
            for move in valid_moves:
                source_id = int(move[0])
                ships = int(move[2])
                category, target = _target_category_and_planet(state, source_id, float(move[1]))
                if category != "neutral" or target is None:
                    continue
                grouped.setdefault(target.id, []).append((source_id, ships, target))
            for target_id, launches in grouped.items():
                if len({source_id for source_id, _ships, _target in launches}) < 2:
                    continue
                target = launches[0][2]
                ships_sent = sum(ships for _source_id, ships, _target in launches)
                capture_required = int(target.ships) + 1
                capture_sized_launches = sum(1 for _source_id, ships, _target in launches if ships >= capture_required)
                rows.append(
                    {
                        "replay_id": replay_id,
                        "player": player,
                        "player_count": player_count,
                        "team": team,
                        "reward": _reward(final, player),
                        "step": step_index,
                        "target_id": target_id,
                        "target_ships": target.ships,
                        "target_production": target.production,
                        "launches": len(launches),
                        "source_count": len({source_id for source_id, _ships, _target in launches}),
                        "ships_sent": ships_sent,
                        "capture_required": capture_required,
                        "capture_sized_launches": capture_sized_launches,
                        "has_single_sufficient_launch": int(capture_sized_launches > 0),
                        "overfill_ships": max(0, ships_sent - capture_required),
                        "overfill_ratio": ships_sent / max(1, capture_required),
                        "source_ids": " ".join(str(source_id) for source_id, _ships, _target in launches),
                        "ship_counts": " ".join(str(ships) for _source_id, ships, _target in launches),
                    }
                )
    return rows


def summarize_replay_policy(replay: Any, replay_id: str = "") -> list[ReplayPolicySummary]:
    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    if not isinstance(steps, list) or not steps:
        return []

    team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
    final = steps[-1] if isinstance(steps[-1], list) else []
    player_count = len(steps[0]) if isinstance(steps[0], list) else 0
    rows: list[ReplayPolicySummary] = []
    for player in range(player_count):
        launch_stats = _launch_stats(steps, player)
        rows.append(
            ReplayPolicySummary(
                replay_id=replay_id,
                player=player,
                team=team_names[player] if player < len(team_names) else "",
                reward=_reward(final, player),
                first_launch_step=launch_stats["first_launch_step"],
                first_capture_step=first_planet_gain_step(steps, player=player),
                first_capture_delta=first_capture_delta_vs_fastest(steps, player=player),
                launches=launch_stats["launches"],
                ships_launched=launch_stats["ships_launched"],
                neutral_launches=launch_stats["neutral_launches"],
                enemy_launches=launch_stats["enemy_launches"],
                own_launches=launch_stats["own_launches"],
                unknown_launches=launch_stats["unknown_launches"],
                first_launch_category=str(launch_stats["first_launch_category"] or ""),
                first_launch_ships=launch_stats["first_launch_ships"],
                first_launch_target_owner=launch_stats["first_launch_target_owner"],
                first_launch_target_ships=launch_stats["first_launch_target_ships"],
                first_launch_target_production=launch_stats["first_launch_target_production"],
                first_launch_distance=launch_stats["first_launch_distance"],
                first_launch_capture_sized=launch_stats["first_launch_capture_sized"],
            )
        )
    return rows


def _first_launch_rows_for_player(
    steps: list[Any],
    replay_id: str,
    player: int,
    player_count: int,
    team: str,
    reward: float | int | None,
    include_unknown: bool,
) -> list[dict[str, object]]:
    for step_index, step in enumerate(steps):
        if not isinstance(step, list) or player >= len(step) or not isinstance(step[player], dict):
            continue
        action = step[player].get("action")
        if not isinstance(action, list) or not action:
            continue
        valid_moves = [move for move in action if _valid_move(move)]
        if not valid_moves:
            continue
        observation = _decision_observation_for_action(steps, step_index, player, valid_moves)
        state = parse_observation(observation)
        map_signature = _map_signature(observation)
        rows = []
        for launch_ordinal, move in enumerate(valid_moves):
            source_id = int(move[0])
            angle = float(move[1])
            ships = int(move[2])
            source = state.planets_by_id.get(source_id)
            category, target = _target_category_and_planet(state, source_id, angle)
            if target is None and not include_unknown:
                continue
            rows.append(
                _first_launch_row(
                    replay_id=replay_id,
                    player=player,
                    player_count=player_count,
                    team=team,
                    reward=reward,
                    map_signature=map_signature,
                    step_index=step_index,
                    launch_ordinal=launch_ordinal,
                    source=source,
                    angle=angle,
                    ships=ships,
                    category=category,
                    target=target,
                )
            )
        return rows
    return []


def _first_launch_row(
    replay_id: str,
    player: int,
    player_count: int,
    team: str,
    reward: float | int | None,
    map_signature: str,
    step_index: int,
    launch_ordinal: int,
    source: Planet | None,
    angle: float,
    ships: int,
    category: str,
    target: Planet | None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "replay_id": replay_id,
        "player": player,
        "player_count": player_count,
        "team": team,
        "reward": reward,
        "map_signature": map_signature,
        "step": step_index,
        "launch_ordinal": launch_ordinal,
        "source_id": source.id if source else None,
        "source_x": source.x if source else None,
        "source_y": source.y if source else None,
        "source_ships": source.ships if source else None,
        "source_production": source.production if source else None,
        "angle": angle,
        "ships": ships,
        "target_category": category,
        "target_id": target.id if target else None,
        "target_owner": target.owner if target else None,
        "target_x": target.x if target else None,
        "target_y": target.y if target else None,
        "target_ships": target.ships if target else None,
        "target_production": target.production if target else None,
        "target_is_orbiting": target.is_orbiting if target else None,
        "capture_sized": ships > target.ships if target is not None and target.owner != player else None,
    }
    if source is not None and target is not None:
        row["distance"] = distance(source.position, target.position)
    else:
        row["distance"] = None
    return row


def _launch_stats(steps: list[Any], player: int) -> dict[str, int | None]:
    stats: dict[str, int | None] = {
        "first_launch_step": None,
        "launches": 0,
        "ships_launched": 0,
        "neutral_launches": 0,
        "enemy_launches": 0,
        "own_launches": 0,
        "unknown_launches": 0,
        "first_launch_category": "",
        "first_launch_ships": None,
        "first_launch_target_owner": None,
        "first_launch_target_ships": None,
        "first_launch_target_production": None,
        "first_launch_distance": None,
        "first_launch_capture_sized": None,
    }
    for step_index, step in enumerate(steps):
        if not isinstance(step, list) or player >= len(step) or not isinstance(step[player], dict):
            continue
        action = step[player].get("action")
        if not isinstance(action, list) or not action:
            continue
        valid_moves = [move for move in action if _valid_move(move)]
        if not valid_moves:
            continue
        observation = _decision_observation_for_action(steps, step_index, player, valid_moves)
        state = parse_observation(observation)
        for move in valid_moves:
            if stats["first_launch_step"] is None:
                stats["first_launch_step"] = step_index
            stats["launches"] = int(stats["launches"] or 0) + 1
            stats["ships_launched"] = int(stats["ships_launched"] or 0) + int(move[2])
            category, target = _target_category_and_planet(state, int(move[0]), float(move[1]))
            if stats["first_launch_step"] == step_index and stats["first_launch_ships"] is None:
                _record_first_launch_details(stats, state, int(move[0]), int(move[2]), category, target)
            key = f"{category}_launches" if category in {"neutral", "enemy", "own"} else "unknown_launches"
            stats[key] = int(stats[key] or 0) + 1
    return stats


def _target_category(state: GameState, source_id: int, angle: float) -> str:
    category, _target = _target_category_and_planet(state, source_id, angle)
    return category


def _target_category_and_planet(state: GameState, source_id: int, angle: float) -> tuple[str, Planet | None]:
    source = state.planets_by_id.get(source_id)
    if source is None:
        return "unknown", None
    target = _first_ray_planet(state, source, angle)
    if target is None:
        return "unknown", None
    if target.owner == -1:
        return "neutral", target
    if target.owner == state.player:
        return "own", target
    return "enemy", target


def _record_first_launch_details(
    stats: dict[str, int | float | str | bool | None],
    state: GameState,
    source_id: int,
    ships: int,
    category: str,
    target: Planet | None,
) -> None:
    stats["first_launch_category"] = category
    stats["first_launch_ships"] = ships
    if target is None:
        return
    source = state.planets_by_id.get(source_id)
    stats["first_launch_target_owner"] = target.owner
    stats["first_launch_target_ships"] = target.ships
    stats["first_launch_target_production"] = target.production
    stats["first_launch_distance"] = distance(source.position, target.position) if source else None
    stats["first_launch_capture_sized"] = ships > target.ships if target.owner != state.player else None


def _first_ray_planet(state: GameState, source: Planet, angle: float) -> Planet | None:
    exit_distance = ray_board_exit_distance(source.position, angle)
    best: tuple[float, Planet] | None = None
    for planet in state.planets:
        if planet.id == source.id:
            continue
        hit = ray_circle_distance(source.position, angle, planet.position, planet.radius)
        if hit is None or hit > exit_distance:
            continue
        if best is None or hit < best[0]:
            best = (hit, planet)
    return best[1] if best else None


def _valid_move(move: Any) -> bool:
    if not isinstance(move, list) or len(move) < 3:
        return False
    try:
        return int(move[2]) > 0 and isinstance(float(move[1]), float)
    except (TypeError, ValueError):
        return False


def _decision_observation_for_action(
    steps: list[Any],
    step_index: int,
    player: int,
    moves: list[Any],
) -> dict[str, Any]:
    current = _observation_dict(steps, step_index, player)
    if step_index > 0:
        previous = _observation_dict(steps, step_index - 1, player)
        if _moves_are_affordable(previous, player, moves):
            return previous
    return current


def _observation_dict(steps: list[Any], step_index: int, player: int) -> dict[str, Any]:
    if step_index < 0 or step_index >= len(steps):
        return {"player": player}
    step = steps[step_index]
    if not isinstance(step, list) or player >= len(step) or not isinstance(step[player], dict):
        return {"player": player}
    observation = dict(step[player].get("observation") or {})
    observation.setdefault("player", player)
    return observation


def _moves_are_affordable(observation: dict[str, Any], player: int, moves: list[Any]) -> bool:
    state = parse_observation(observation)
    required_by_source: dict[int, int] = {}
    for move in moves:
        source_id = int(move[0])
        required_by_source[source_id] = required_by_source.get(source_id, 0) + int(move[2])
    for source_id, ships in required_by_source.items():
        source = state.planets_by_id.get(source_id)
        if source is None or source.owner != player or source.ships < ships:
            return False
    return True


def _reward(final: list[Any], player: int) -> float | int | None:
    if player >= len(final) or not isinstance(final[player], dict):
        return None
    return final[player].get("reward")


def _winning_reward(reward: float | int | None) -> bool:
    if reward is None:
        return False
    return float(reward) > 0.0


def _map_signature(observation: Any) -> str:
    planets = observation.get("initial_planets") or observation.get("planets") or []
    normalized = []
    for row in planets:
        normalized.append(
            [
                int(row[0]),
                int(row[1]),
                round(float(row[2]), 3),
                round(float(row[3]), 3),
                round(float(row[4]), 3),
                int(row[5]),
                int(row[6]),
            ]
        )
    normalized.sort(key=lambda row: row[0])
    payload = json.dumps(normalized, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
