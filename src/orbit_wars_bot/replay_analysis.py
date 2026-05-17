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


def opponent_profile_rows_from_replay(
    replay: Any,
    replay_id: str = "",
    snapshot_steps: tuple[int, ...] = (20, 50, 100),
) -> list[dict[str, object]]:
    """Return replay rows that combine opponent archetype and loss-mode signals."""

    steps = replay.get("steps", replay) if isinstance(replay, dict) else replay
    if not isinstance(steps, list) or not steps:
        return []

    team_names = ((replay.get("info") or {}).get("TeamNames") or []) if isinstance(replay, dict) else []
    final = steps[-1] if isinstance(steps[-1], list) else []
    player_count = len(steps[0]) if isinstance(steps[0], list) else 0
    launch_stats = {player: _opponent_profile_launch_stats(steps, player) for player in range(player_count)}
    opening_launch_stats = {
        player: _opponent_profile_launch_stats(steps, player, max_step=40) for player in range(player_count)
    }
    first_captures = {player: first_planet_gain_step(steps, player=player) for player in range(player_count)}
    snapshots = {
        player: {step: _economy_at_step(steps, player, step) for step in snapshot_steps}
        for player in range(player_count)
    }
    final_economies = {player: _economy_at_step(steps, player, len(steps) - 1) for player in range(player_count)}
    max_economies = {player: _max_economy(steps, player) for player in range(player_count)}

    rows: list[dict[str, object]] = []
    for player in range(player_count):
        stats = launch_stats[player]
        opening_stats = opening_launch_stats[player]
        row: dict[str, object] = {
            "replay_id": replay_id,
            "player": player,
            "player_count": player_count,
            "team": team_names[player] if player < len(team_names) else "",
            "reward": _reward(final, player),
            "archetype": _launch_archetype(stats, len(steps) - 1),
            "opening_archetype": _opening_launch_archetype(opening_stats, min(40, len(steps) - 1)),
            "first_launch_step": stats["first_launch_step"],
            "first_neutral_launch_step": stats["first_neutral_launch_step"],
            "first_enemy_launch_step": stats["first_enemy_launch_step"],
            "first_capture_step": first_captures[player],
            "first_capture_delta": first_capture_delta_vs_fastest(steps, player=player),
            "launches": stats["launches"],
            "ships_launched": stats["ships_launched"],
            "average_launch_size": _safe_rate(stats["ships_launched"], stats["launches"]),
            "neutral_launches": stats["neutral_launches"],
            "enemy_launches": stats["enemy_launches"],
            "own_launches": stats["own_launches"],
            "unknown_launches": stats["unknown_launches"],
            "expansion_rate": _safe_rate(stats["neutral_launches"], stats["launches"]),
            "aggression_rate": _safe_rate(stats["enemy_launches"], stats["launches"]),
            "reinforcement_rate": _safe_rate(stats["own_launches"], stats["launches"]),
            "capture_sized_neutral_launches": stats["capture_sized_neutral_launches"],
            "neutral_capture_sized_rate": _safe_rate(stats["capture_sized_neutral_launches"], stats["neutral_launches"]),
            "high_production_neutral_launches": stats["high_production_neutral_launches"],
            "orbiting_neutral_launches": stats["orbiting_neutral_launches"],
            "average_neutral_target_production": _safe_rate(
                stats["neutral_target_production"],
                stats["neutral_launches"],
            ),
            "opening_launches": opening_stats["launches"],
            "opening_neutral_launches": opening_stats["neutral_launches"],
            "opening_enemy_launches": opening_stats["enemy_launches"],
            "opening_own_launches": opening_stats["own_launches"],
            "opening_capture_sized_neutral_launches": opening_stats["capture_sized_neutral_launches"],
            "opening_high_production_neutral_launches": opening_stats["high_production_neutral_launches"],
            "opening_orbiting_neutral_launches": opening_stats["orbiting_neutral_launches"],
            "opening_expansion_rate": _safe_rate(opening_stats["neutral_launches"], opening_stats["launches"]),
            "opening_aggression_rate": _safe_rate(opening_stats["enemy_launches"], opening_stats["launches"]),
            "opening_reinforcement_rate": _safe_rate(opening_stats["own_launches"], opening_stats["launches"]),
            "opening_average_neutral_target_production": _safe_rate(
                opening_stats["neutral_target_production"],
                opening_stats["neutral_launches"],
            ),
        }
        for step in snapshot_steps:
            economy = snapshots[player][step]
            row[f"planets_{step}"] = economy["planets"]
            row[f"production_{step}"] = economy["production"]
            row[f"ships_{step}"] = economy["ships"]
            row[f"best_opponent_planets_{step}"] = _best_opponent_snapshot(snapshots, player, step, "planets")
            row[f"best_opponent_production_{step}"] = _best_opponent_snapshot(snapshots, player, step, "production")
            row[f"best_opponent_ships_{step}"] = _best_opponent_snapshot(snapshots, player, step, "ships")
        row["final_planets"] = final_economies[player]["planets"]
        row["final_production"] = final_economies[player]["production"]
        row["final_ships"] = final_economies[player]["ships"]
        row["max_planets"] = max_economies[player]["planets"]
        row["max_production"] = max_economies[player]["production"]
        row["loss_mode"] = _loss_mode(row, snapshot_steps)
        rows.append(row)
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


def _opponent_profile_launch_stats(
    steps: list[Any],
    player: int,
    max_step: int | None = None,
) -> dict[str, int | None]:
    stats: dict[str, int | None] = {
        "first_launch_step": None,
        "first_neutral_launch_step": None,
        "first_enemy_launch_step": None,
        "first_own_launch_step": None,
        "launches": 0,
        "ships_launched": 0,
        "neutral_launches": 0,
        "enemy_launches": 0,
        "own_launches": 0,
        "unknown_launches": 0,
        "capture_sized_neutral_launches": 0,
        "high_production_neutral_launches": 0,
        "orbiting_neutral_launches": 0,
        "neutral_target_production": 0,
    }
    for step_index, step in enumerate(steps):
        if max_step is not None and step_index > max_step:
            break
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
            ships = int(move[2])
            category, target = _target_category_and_planet(state, int(move[0]), float(move[1]))
            if stats["first_launch_step"] is None:
                stats["first_launch_step"] = step_index
            stats["launches"] = int(stats["launches"] or 0) + 1
            stats["ships_launched"] = int(stats["ships_launched"] or 0) + ships
            key = f"{category}_launches" if category in {"neutral", "enemy", "own"} else "unknown_launches"
            stats[key] = int(stats[key] or 0) + 1
            first_key = f"first_{category}_launch_step"
            if first_key in stats and stats[first_key] is None:
                stats[first_key] = step_index
            if category != "neutral" or target is None:
                continue
            stats["neutral_target_production"] = int(stats["neutral_target_production"] or 0) + target.production
            if ships > target.ships:
                stats["capture_sized_neutral_launches"] = int(stats["capture_sized_neutral_launches"] or 0) + 1
            if target.production >= 4:
                stats["high_production_neutral_launches"] = int(stats["high_production_neutral_launches"] or 0) + 1
            if target.is_orbiting:
                stats["orbiting_neutral_launches"] = int(stats["orbiting_neutral_launches"] or 0) + 1
    return stats


def _launch_archetype(stats: dict[str, int | None], final_step: int) -> str:
    launches = int(stats["launches"] or 0)
    if launches == 0:
        return "conservative_base_builder" if final_step >= 55 else "unknown"

    neutral_launches = int(stats["neutral_launches"] or 0)
    enemy_launches = int(stats["enemy_launches"] or 0)
    own_launches = int(stats["own_launches"] or 0)
    average_launch_size = _safe_rate(stats["ships_launched"], launches)
    expansion_rate = _safe_rate(neutral_launches, launches)
    aggression_rate = _safe_rate(enemy_launches, launches)
    reinforcement_rate = _safe_rate(own_launches, launches)
    neutral_capture_rate = _safe_rate(stats["capture_sized_neutral_launches"], neutral_launches)
    average_neutral_production = _safe_rate(stats["neutral_target_production"], neutral_launches)
    first_neutral = stats["first_neutral_launch_step"]
    first_enemy = stats["first_enemy_launch_step"]

    if launches >= 5 and average_launch_size <= 24.0 and aggression_rate >= 0.45:
        return "swarm_pressure"
    if enemy_launches >= 2 and (aggression_rate >= 0.35 or first_enemy is not None and first_enemy <= 30):
        return "aggressor"
    if own_launches >= 2 and reinforcement_rate >= 0.35:
        return "reinforcement_consolidator"
    if (
        neutral_launches >= 1
        and expansion_rate >= 0.60
        and first_neutral is not None
        and first_neutral <= 8
        and neutral_capture_rate >= 0.60
        and average_launch_size <= 32.0
    ):
        return "fast_exact_capturer"
    if neutral_launches >= 2 and expansion_rate >= 0.55 and average_neutral_production >= 3.5:
        return "value_density_expander"
    if final_step >= 70 and launches <= 2:
        return "conservative_base_builder"
    if launches < 2:
        return "unknown"
    return "mixed"


def _opening_launch_archetype(stats: dict[str, int | None], final_step: int) -> str:
    launches = int(stats["launches"] or 0)
    if launches == 0:
        return "conservative_base_builder" if final_step >= 40 else "unknown"

    neutral_launches = int(stats["neutral_launches"] or 0)
    enemy_launches = int(stats["enemy_launches"] or 0)
    own_launches = int(stats["own_launches"] or 0)
    average_launch_size = _safe_rate(stats["ships_launched"], launches)
    expansion_rate = _safe_rate(neutral_launches, launches)
    aggression_rate = _safe_rate(enemy_launches, launches)
    reinforcement_rate = _safe_rate(own_launches, launches)
    neutral_capture_rate = _safe_rate(stats["capture_sized_neutral_launches"], neutral_launches)
    average_neutral_production = _safe_rate(stats["neutral_target_production"], neutral_launches)
    first_neutral = stats["first_neutral_launch_step"]
    first_enemy = stats["first_enemy_launch_step"]

    if own_launches >= 2 and reinforcement_rate >= 0.30:
        return "reinforcement_consolidator"
    if (
        neutral_launches >= 1
        and expansion_rate >= 0.55
        and first_neutral is not None
        and first_neutral <= 15
        and neutral_capture_rate >= 0.55
        and average_launch_size <= 35.0
    ):
        return "fast_exact_capturer"
    if neutral_launches >= 2 and expansion_rate >= 0.55 and neutral_capture_rate < 0.50:
        return "soft_neutral_expander"
    if neutral_launches >= 2 and expansion_rate >= 0.55 and average_neutral_production >= 3.0:
        return "value_density_expander"
    if launches >= 5 and average_launch_size <= 24.0 and aggression_rate >= 0.45:
        return "swarm_pressure"
    if enemy_launches >= 2 and (aggression_rate >= 0.35 or first_enemy is not None and first_enemy <= 25 and enemy_launches >= 4):
        return "aggressor"
    if final_step >= 40 and launches <= 2:
        return "conservative_base_builder"
    if launches < 2:
        return "unknown"
    return "mixed"


def _loss_mode(row: dict[str, object], snapshot_steps: tuple[int, ...]) -> str:
    reward = row.get("reward")
    if isinstance(reward, (float, int)) and reward > 0:
        return "win"

    if 50 in snapshot_steps:
        if int(row.get("production_50") or 0) <= int(row.get("best_opponent_production_50") or 0) - 5:
            return "production_deficit_50"
        if int(row.get("planets_50") or 0) <= int(row.get("best_opponent_planets_50") or 0) - 2:
            return "planet_deficit_50"

    first_capture_delta = row.get("first_capture_delta")
    if isinstance(first_capture_delta, int) and first_capture_delta > 6:
        return "slow_opening"
    if row.get("first_capture_step") is None:
        return "no_capture"

    if 100 in snapshot_steps:
        if int(row.get("production_100") or 0) <= int(row.get("best_opponent_production_100") or 0) - 8:
            return "production_deficit_100"
        if int(row.get("ships_100") or 0) * 10 <= int(row.get("best_opponent_ships_100") or 0) * 7:
            return "ship_deficit_100"

    if int(row.get("final_planets") or 0) == 0:
        return "eliminated"
    if (
        int(row.get("launches") or 0) >= 10
        and float(row.get("aggression_rate") or 0.0) >= 0.55
        and float(row.get("reinforcement_rate") or 0.0) < 0.10
    ):
        return "over_attack"
    return "midgame_loss"


def _economy_at_step(steps: list[Any], player: int, step_index: int) -> dict[str, int]:
    if not steps:
        return {"planets": 0, "production": 0, "ships": 0}
    observation = _observation_dict(steps, min(max(0, step_index), len(steps) - 1), player)
    state = parse_observation(observation)
    planets = [planet for planet in state.planets if planet.owner == player]
    fleets = [fleet for fleet in state.fleets if fleet.owner == player]
    return {
        "planets": len(planets),
        "production": sum(planet.production for planet in planets),
        "ships": sum(planet.ships for planet in planets) + sum(fleet.ships for fleet in fleets),
    }


def _max_economy(steps: list[Any], player: int) -> dict[str, int]:
    best = {"planets": 0, "production": 0, "ships": 0}
    for step_index in range(len(steps)):
        economy = _economy_at_step(steps, player, step_index)
        best["planets"] = max(best["planets"], economy["planets"])
        best["production"] = max(best["production"], economy["production"])
        best["ships"] = max(best["ships"], economy["ships"])
    return best


def _best_opponent_snapshot(
    snapshots: dict[int, dict[int, dict[str, int]]],
    player: int,
    step: int,
    field_name: str,
) -> int:
    values = [
        economy_by_step[step][field_name]
        for owner, economy_by_step in snapshots.items()
        if owner != player and step in economy_by_step
    ]
    return max(values) if values else 0


def _safe_rate(numerator: int | None | object, denominator: int | None | object) -> float:
    try:
        den = int(denominator or 0)
        if den <= 0:
            return 0.0
        return float(numerator or 0) / den
    except (TypeError, ValueError):
        return 0.0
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
