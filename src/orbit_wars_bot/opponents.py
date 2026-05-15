"""Local opponent zoo for repeatable benchmarks."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Callable

from .game import (
    GameState,
    Planet,
    angle_between,
    angle_hits_sun,
    angle_reaches_target,
    distance,
    fleet_speed,
    parse_observation,
    safe_intercept_angle,
)
from .heuristic import launch_is_likely_to_hit_target, ships_required
from .missions import static_expansion_targets, static_half_expansion_moves
from .planning import estimate_fleet_destination

Opponent = Callable[[Any, Any | None], list[list[float | int]]]


def starter_static_half(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    return static_half_expansion_moves(parse_observation(obs))


def nearest_sniper(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    return _nearest_capture_moves(state, reserved_target_ids=set(), avoid_sun=False)


def nearest_reserved(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    return _nearest_capture_moves(state, reserved_target_ids=_own_reserved_target_ids(state), avoid_sun=False)


def nearest_avoid_sun(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    return _nearest_capture_moves(state, reserved_target_ids=set(), avoid_sun=True)


def value_density(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    targets = _targets(state)
    moves: list[list[float | int]] = []
    for source in state.my_planets:
        if not targets:
            continue
        target = max(targets, key=lambda t: (_value_density(source, t), -t.id))
        ships = ships_required(target)
        if ships <= source.ships:
            moves.append([source.id, angle_between(source.position, target.position), int(ships)])
    return moves


def fast_exact_capturer(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    """Replay-inspired fast expander that sends exact neutral capture amounts."""

    state = parse_observation(obs)
    return _exact_neutral_capture_moves(state)


def reinforcement_consolidator(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    """Replay-inspired opponent that stacks a front-line owned planet."""

    state = parse_observation(obs)
    moves = _frontier_reinforcement_moves(state)
    if moves:
        return moves
    exact = _exact_neutral_capture_moves(state)
    return exact if exact else value_density(obs, config)


def productive_orbiting_rusher(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    """Top-public proxy that snowballs high-production moving neutrals early."""

    state = parse_observation(obs)
    moves = _productive_orbiting_exact_moves(state)
    return moves if moves else value_density(obs, config)


def previous_nearest_static_v1(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    moves = _legacy_nearest_static_half_moves(state, require_reachable=False)
    return moves if moves or static_expansion_targets(state) else nearest_reserved(obs, config)


def previous_adaptive_static_v2(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    moves = _legacy_adaptive_static_half_moves(state, require_reachable=False)
    return moves if moves or static_expansion_targets(state) else nearest_reserved(obs, config)


def previous_reachable_static_v3(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    state = parse_observation(obs)
    moves = _legacy_adaptive_static_half_moves(state, require_reachable=True)
    return moves if moves or static_expansion_targets(state) else nearest_reserved(obs, config)


def external_file_bot(path: str | Path) -> Opponent:
    """Load a local Python/notebook agent as a benchmark opponent.

    The wrapper keeps one module instance per player so stateful public bots do
    not reset each other when used as all three opponents in 4p games.
    """

    source_path = Path(path).expanduser()
    modules_by_player: dict[int, Any] = {}
    last_step_by_player: dict[int, int] = {}

    def opponent(obs: Any, config: Any | None = None) -> list[list[float | int]]:
        state = parse_observation(obs)
        player = state.player
        last_step = last_step_by_player.get(player)
        if player not in modules_by_player or last_step is not None and state.step < last_step:
            modules_by_player[player] = _load_external_agent_module(source_path)
        last_step_by_player[player] = state.step
        agent_fn = getattr(modules_by_player[player], "agent")
        try:
            return agent_fn(obs, config)
        except TypeError:
            return agent_fn(obs)

    return opponent


def archived_submission_bot(path: str | Path) -> Opponent:
    """Load a Kaggle submission tarball as a benchmark opponent."""

    archive_path = Path(path).expanduser()
    modules_by_player: dict[int, Any] = {}
    last_step_by_player: dict[int, int] = {}

    def opponent(obs: Any, config: Any | None = None) -> list[list[float | int]]:
        state = parse_observation(obs)
        player = state.player
        last_step = last_step_by_player.get(player)
        if player not in modules_by_player or last_step is not None and state.step < last_step:
            modules_by_player[player] = _load_archived_submission_module(archive_path)
        last_step_by_player[player] = state.step
        agent_fn = getattr(modules_by_player[player], "agent")
        try:
            return agent_fn(obs, config)
        except TypeError:
            return agent_fn(obs)

    return opponent


def _load_external_agent_module(path: Path) -> Any:
    source = _repair_external_agent_source(_external_agent_source(path))
    literal_agent_source = _agent_source_literal(source)
    if literal_agent_source is not None and not _has_top_level_agent_function(source):
        source = literal_agent_source
    temp_dir = Path(tempfile.mkdtemp(prefix="orbit_external_bot_"))
    module_path = temp_dir / "external_agent.py"
    module_path.write_text(source)
    module_name = f"orbit_external_agent_{abs(hash((str(path), id(module_path))))}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load external bot from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "agent") and isinstance(getattr(module, "agent_source", None), str):
        nested_path = temp_dir / "agent_source.py"
        nested_path.write_text(str(module.agent_source))
        nested_spec = importlib.util.spec_from_file_location(f"{module_name}_source", nested_path)
        if nested_spec is None or nested_spec.loader is None:
            raise ImportError(f"could not load agent_source from {path}")
        nested = importlib.util.module_from_spec(nested_spec)
        sys.modules[f"{module_name}_source"] = nested
        nested_spec.loader.exec_module(nested)
        module = nested
    if not hasattr(module, "agent"):
        raise AttributeError(f"external bot has no agent function: {path}")
    return module


def _load_archived_submission_module(path: Path) -> Any:
    temp_dir = Path(tempfile.mkdtemp(prefix="orbit_submission_bot_"))
    with tarfile.open(path, "r:gz") as tar:
        tar.extractall(temp_dir, filter="data")
    module_path = temp_dir / "main.py"
    if not module_path.exists():
        raise FileNotFoundError(f"submission archive has no main.py: {path}")
    package_name = f"_orbit_archived_submission_{abs(hash((str(path), str(temp_dir))))}"
    package_dir = temp_dir / "orbit_wars_bot"
    main_source = module_path.read_text()
    if package_dir.exists():
        package_dir.rename(temp_dir / package_name)
        main_source = main_source.replace("orbit_wars_bot", package_name)
        module_path = temp_dir / f"{package_name}_main.py"
        module_path.write_text(main_source)

    module_name = f"{package_name}_main"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load archived submission from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(temp_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(temp_dir))
        except ValueError:
            pass
    if not hasattr(module, "agent"):
        raise AttributeError(f"archived submission has no agent function: {path}")
    return module


def _agent_source_literal(source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "agent_source" for target in node.targets):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return node.value.value
    return None


def _has_top_level_agent_function(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name == "agent" for node in tree.body)


def _repair_external_agent_source(source: str) -> str:
    # One downloaded 1103 notebook has a stray empty if before the real margin
    # assignment. Keep the repair exact so unrelated bots are not rewritten.
    broken_line = "    if target.owner == -1:    # simplified margin calculation, just a basic buffer"
    source = "\n".join(line for line in source.splitlines() if line != broken_line) + "\n"
    source = source.replace(
        'missions.append(Mission(kind="swarm", score=pair_score, target_id=target_id, turns=joint_turn, options=[first, second]))    missions.sort(key=lambda item: -item.score)',
        'missions.append(Mission(kind="swarm", score=pair_score, target_id=target_id, turns=joint_turn, options=[first, second]))\n    missions.sort(key=lambda item: -item.score)',
    )
    return source


def _external_agent_source(path: Path) -> str:
    if path.suffix == ".ipynb":
        notebook = json.loads(path.read_text())
        candidates: list[str] = []
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            cleaned = _strip_notebook_magic(source)
            if "def agent" in cleaned or "agent_source" in cleaned:
                candidates.append(cleaned)
        if not candidates:
            raise ValueError(f"notebook has no agent code cell: {path}")
        return max(candidates, key=len)
    return _strip_notebook_magic(path.read_text())


def _strip_notebook_magic(source: str) -> str:
    lines = source.splitlines()
    for index, line in enumerate(lines):
        if line.lstrip().startswith("%%writefile"):
            lines = lines[index + 1 :]
            break
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if line.lstrip().startswith("%"):
            continue
        if stripped in {"import numpy as np", "import numpy"}:
            continue
        if stripped == "import kaggle_environments.envs.orbit_wars.orbit_wars as ow":
            cleaned.extend(
                [
                    "from collections import namedtuple as _external_namedtuple",
                    "_ExternalPlanet = _external_namedtuple('Planet', ['id', 'owner', 'x', 'y', 'radius', 'ships', 'production'])",
                    "_ExternalFleet = _external_namedtuple('Fleet', ['id', 'owner', 'x', 'y', 'angle', 'from_planet_id', 'ships'])",
                    "class _ExternalOW:",
                    "    Planet = _ExternalPlanet",
                    "    Fleet = _ExternalFleet",
                    "ow = _ExternalOW()",
                ]
            )
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip() + "\n"


def _legacy_nearest_static_half_moves(state: GameState, require_reachable: bool) -> list[list[float | int]]:
    targets = static_expansion_targets(state)
    moves: list[list[float | int]] = []
    for source in state.my_planets:
        ships = source.ships // 2
        if ships < 20:
            continue
        target = _closest_static(source, targets, require_reachable=require_reachable)
        if target is None:
            continue
        moves.append([source.id, angle_between(source.position, target.position), int(ships)])
    return moves


def _legacy_adaptive_static_half_moves(state: GameState, require_reachable: bool) -> list[list[float | int]]:
    targets = static_expansion_targets(state)
    if _observed_player_count(state) > 2:
        return _legacy_nearest_static_half_moves(state, require_reachable=require_reachable)

    moves: list[list[float | int]] = []
    for source in state.my_planets:
        ships = source.ships // 2
        if ships < 20:
            continue
        nearest = _closest_static(source, targets, require_reachable=require_reachable)
        if nearest is None:
            continue
        target = _legacy_selective_value_static_target(state, source, nearest, targets, ships, require_reachable=require_reachable)
        moves.append([source.id, angle_between(source.position, target.position), int(ships)])
    return moves


def _legacy_selective_value_static_target(
    state: GameState,
    source: Planet,
    nearest: Planet,
    targets: list[Planet],
    ships: int,
    require_reachable: bool,
) -> Planet:
    best = _legacy_best_value_static_target(state, source, targets, require_reachable=require_reachable)
    if best is None or best.id == nearest.id:
        return nearest
    if best.ships <= nearest.ships:
        return best
    if nearest.ships > ships + 5:
        return best
    return nearest


def _legacy_best_value_static_target(
    state: GameState,
    source: Planet,
    targets: list[Planet],
    require_reachable: bool,
) -> Planet | None:
    best: tuple[float, Planet] | None = None
    for target in targets:
        angle = angle_between(source.position, target.position)
        if require_reachable and not angle_reaches_target(source, target, angle):
            continue
        ownership_bonus = 1.35 if target.owner not in (-1, state.player) else 1.0
        score = ownership_bonus * target.production / max(1.0, target.ships + distance(source.position, target.position))
        if best is None or score > best[0] or (score == best[0] and target.id < best[1].id):
            best = (score, target)
    return best[1] if best else None


def _closest_static(source: Planet, targets: list[Planet], require_reachable: bool) -> Planet | None:
    candidates = [
        target
        for target in targets
        if not require_reachable or angle_reaches_target(source, target, angle_between(source.position, target.position))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda target: (distance(source.position, target.position), target.id))


def _observed_player_count(state: GameState) -> int:
    owners = {planet.owner for planet in state.initial_planets if planet.owner >= 0}
    owners.update(planet.owner for planet in state.planets if planet.owner >= 0)
    owners.update(fleet.owner for fleet in state.fleets if fleet.owner >= 0)
    return max(owners) + 1 if owners else 2


def _nearest_capture_moves(
    state: GameState,
    reserved_target_ids: set[int],
    avoid_sun: bool,
) -> list[list[float | int]]:
    targets = _targets(state)
    moves: list[list[float | int]] = []
    local_reserved = set(reserved_target_ids)
    for source in state.my_planets:
        available = [target for target in targets if target.id not in local_reserved]
        if not available:
            continue
        target = min(available, key=lambda t: (distance(source.position, t.position), t.id))
        ships = ships_required(target)
        if ships > source.ships:
            continue
        angle = angle_between(source.position, target.position)
        if avoid_sun and angle_hits_sun(source, angle):
            continue
        moves.append([source.id, angle, int(ships)])
        local_reserved.add(target.id)
    return moves


def _targets(state: GameState) -> list[Planet]:
    return [planet for planet in state.planets if planet.owner != state.player]


def _exact_neutral_capture_moves(state: GameState) -> list[list[float | int]]:
    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in _own_reserved_target_ids(state)
        and planet.id not in state.comet_planet_ids
    ]
    moves: list[list[float | int]] = []
    reserved: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, planet.id)):
        candidates = [target for target in targets if target.id not in reserved and target.ships + 1 <= source.ships]
        ranked = _ranked_exact_targets(state, source, candidates)
        if not ranked:
            continue
        target, ships, angle = ranked[0]
        moves.append([source.id, angle, int(ships)])
        reserved.add(target.id)
    return moves


def _ranked_exact_targets(
    state: GameState,
    source: Planet,
    targets: list[Planet],
) -> list[tuple[Planet, int, float]]:
    ranked: list[tuple[float, Planet, int, float]] = []
    for target in targets:
        ships = int(target.ships) + 1
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        dist = distance(source.position, target.position)
        value = (target.production * 6.0 + max(0, 12 - target.ships)) / max(1.0, ships + dist)
        static_bonus = 0.25 if not target.is_orbiting else 0.0
        ranked.append((value + static_bonus, target, ships, angle))
    ranked.sort(key=lambda row: (-row[0], row[1].id))
    return [(target, ships, angle) for _score, target, ships, angle in ranked]


def _productive_orbiting_exact_moves(state: GameState) -> list[list[float | int]]:
    targets = [
        planet
        for planet in state.neutral_planets
        if planet.id not in _own_reserved_target_ids(state)
        and planet.id not in state.comet_planet_ids
    ]
    moves: list[list[float | int]] = []
    reserved: set[int] = set()
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, -planet.production, planet.id)):
        candidates = [target for target in targets if target.id not in reserved and target.ships + 1 <= source.ships]
        ranked = _ranked_productive_orbiting_targets(state, source, candidates)
        if not ranked:
            continue
        target, ships, angle = ranked[0]
        moves.append([source.id, angle, int(ships)])
        reserved.add(target.id)
    return moves


def _ranked_productive_orbiting_targets(
    state: GameState,
    source: Planet,
    targets: list[Planet],
) -> list[tuple[Planet, int, float]]:
    ranked: list[tuple[float, Planet, int, float]] = []
    for target in targets:
        ships = int(target.ships) + 1
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            continue
        if not launch_is_likely_to_hit_target(state, source, target, ships):
            continue
        travel_turns = distance(source.position, target.position) / max(0.1, fleet_speed(ships))
        remaining_turns = max(1.0, 500.0 - state.step - travel_turns)
        orbiting_bonus = 1.35 if target.is_orbiting else 1.0
        low_bank_bonus = max(0.0, 20.0 - target.ships) * 0.08
        score = orbiting_bonus * target.production * remaining_turns / (ships + travel_turns * 0.35 + 1.0)
        ranked.append((score + low_bank_bonus, target, ships, angle))
    ranked.sort(key=lambda row: (-row[0], row[1].id))
    return [(target, ships, angle) for _score, target, ships, angle in ranked]


def _frontier_reinforcement_moves(state: GameState) -> list[list[float | int]]:
    if len(state.my_planets) < 2:
        return []
    target = _frontier_stack_target(state)
    if target is None:
        return []

    moves: list[list[float | int]] = []
    for source in sorted(state.my_planets, key=lambda planet: (-planet.ships, planet.id)):
        if source.id == target.id:
            continue
        reserve = max(18, source.production * 4)
        surplus = source.ships - reserve
        if surplus < 18:
            continue
        ships = max(12, surplus // 2)
        angle = safe_intercept_angle(source, target, ships, state.angular_velocity)
        if angle is None:
            angle = angle_between(source.position, target.position)
        moves.append([source.id, angle, int(ships)])
    return moves


def _frontier_stack_target(state: GameState) -> Planet | None:
    if not state.my_planets:
        return None
    return max(state.my_planets, key=lambda planet: (_frontier_score(state, planet), -planet.id))


def _frontier_score(state: GameState, planet: Planet) -> float:
    enemy_distance = _nearest_distance(planet, state.enemy_planets)
    neutral_distance = _nearest_distance(planet, state.neutral_planets)
    enemy_pressure = 80.0 / max(1.0, enemy_distance) if enemy_distance is not None else 0.0
    expansion_front = 20.0 / max(1.0, neutral_distance) if neutral_distance is not None else 0.0
    return planet.production * 1.5 + enemy_pressure + expansion_front


def _nearest_distance(source: Planet, targets: list[Planet]) -> float | None:
    if not targets:
        return None
    return min(distance(source.position, target.position) for target in targets)


def _own_reserved_target_ids(state: GameState) -> set[int]:
    reserved: set[int] = set()
    for fleet in state.fleets:
        if fleet.owner != state.player:
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is not None and destination.planet.owner != state.player:
            reserved.add(destination.planet.id)
    return reserved


def _value_density(source: Planet, target: Planet) -> float:
    ship_cost = ships_required(target)
    travel = distance(source.position, target.position)
    ownership_bonus = 1.0 if target.owner == -1 else 1.35
    static_bonus = 1.15 if not target.is_orbiting else 1.0
    return ownership_bonus * static_bonus * target.production / max(1.0, ship_cost + travel)


OPPONENTS: dict[str, Opponent] = {
    "starter_static_half": starter_static_half,
    "nearest_sniper": nearest_sniper,
    "nearest_reserved": nearest_reserved,
    "nearest_avoid_sun": nearest_avoid_sun,
    "value_density": value_density,
    "fast_exact_capturer": fast_exact_capturer,
    "reinforcement_consolidator": reinforcement_consolidator,
    "productive_orbiting_rusher": productive_orbiting_rusher,
    "previous_nearest_static_v1": previous_nearest_static_v1,
    "previous_adaptive_static_v2": previous_adaptive_static_v2,
    "previous_reachable_static_v3": previous_reachable_static_v3,
}


def get_opponent(name: str) -> str | Opponent:
    if name.startswith("file:"):
        return external_file_bot(name.removeprefix("file:"))
    if name.startswith("external:"):
        return external_file_bot(name.removeprefix("external:"))
    if name.startswith("submission:"):
        return archived_submission_bot(name.removeprefix("submission:"))
    if name.startswith("archive:"):
        return archived_submission_bot(name.removeprefix("archive:"))
    if name.startswith("zoo:"):
        key = name.split(":", 1)[1]
        if key not in OPPONENTS:
            raise KeyError(f"Unknown opponent zoo entry: {key}")
        return OPPONENTS[key]
    return name
