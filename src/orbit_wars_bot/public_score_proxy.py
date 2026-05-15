"""Stateful public-score style expansion policy for narrow 2p overrides."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .game import Fleet, GameState, Planet, field, fleet_speed, parse_observation

MIN_SHIPS_MINE_ATTACK = 5
MIN_SHIPS_TARGET_COOP_ATTACK = 20
COOP_PLANET_CAP = 8
MAX_TICKS = 60


@dataclass
class _FleetPlan:
    source_id: int
    target: Planet
    angle: float
    ships: int
    arrive_tick: int


@dataclass
class _ReinforcementPlan:
    source_id: int
    target: Planet
    angle: float
    ships: int
    arrive_tick: int


class PublicScoreProxy:
    def __init__(self) -> None:
        self._last_step: int | None = None
        self._fleet_plans: list[_FleetPlan] = []
        self._reinforcement_plans: list[_ReinforcementPlan] = []
        self._moving_planet_ids: set[int] = set()

    def __call__(self, obs: Any, config: Any | None = None) -> list[list[float | int]]:
        state = parse_observation(obs)
        if self._last_step is not None and state.step < self._last_step:
            self._reset()
        self._last_step = state.step

        if state.step < 2:
            return []
        if state.step == 2 or not self._moving_planet_ids:
            self._fill_moving_planets(state)

        self._update_fleet_plans(state.fleets)
        self._update_reinforcement_plans()
        under_attack = self._planets_under_attack(state)
        exhausted: set[int] = set()
        moves: list[list[float | int]] = []

        for move in self._reinforcement_moves(state, under_attack, exhausted):
            moves.append(move)

        targets = [planet for planet in state.planets if planet.owner != state.player and planet.id not in state.comet_planet_ids]
        if not targets:
            return moves

        for source in sorted(state.my_planets, key=lambda planet: planet.ships, reverse=True):
            if source.id in exhausted or source.ships < MIN_SHIPS_MINE_ATTACK:
                continue
            for target in self._candidate_targets(source, targets)[:3]:
                available = self._available_ships(source, under_attack)
                if available < MIN_SHIPS_MINE_ATTACK:
                    continue
                if self._target_already_covered(state, target):
                    continue
                needed = int(target.ships) + 1
                if target.owner != -1:
                    needed += 3 * int(target.production)
                en_route = sum(plan.ships for plan in self._fleet_plans if plan.target.id == target.id)
                base_ships = max(MIN_SHIPS_MINE_ATTACK, needed - en_route)

                if available >= base_ships:
                    plan = self._single_attack_plan(state, source, target, base_ships, available)
                    if plan is None:
                        continue
                    angle, ships, arrive_tick = plan
                    moves.append([source.id, angle, int(ships)])
                    exhausted.add(source.id)
                    self._fleet_plans.append(_FleetPlan(source.id, target, angle, ships, arrive_tick))
                    continue

                if len(state.my_planets) <= 1 or target.ships < MIN_SHIPS_TARGET_COOP_ATTACK:
                    continue
                coop = self._coop_attack_plan(state, source, target, base_ships, available, under_attack, exhausted)
                if coop is None:
                    continue
                for coop_source, angle, ships, arrive_tick in coop:
                    moves.append([coop_source.id, angle, int(ships), int(arrive_tick)])
                    exhausted.add(coop_source.id)
                    self._fleet_plans.append(_FleetPlan(coop_source.id, target, angle, ships, arrive_tick))
                break

        return moves

    def _reset(self) -> None:
        self._fleet_plans.clear()
        self._reinforcement_plans.clear()
        self._moving_planet_ids.clear()

    def _fill_moving_planets(self, state: GameState) -> None:
        initial = {planet.id: planet for planet in state.initial_planets}
        for planet in state.planets:
            original = initial.get(planet.id)
            if original is None:
                continue
            if (planet.x, planet.y) != (original.x, original.y):
                self._moving_planet_ids.add(planet.id)

    def _candidate_targets(self, source: Planet, targets: list[Planet]) -> list[Planet]:
        return sorted(targets, key=lambda target: self._custom_score(source, target), reverse=True)

    def _custom_score(self, source: Planet, target: Planet) -> float:
        dist = _distance(source.position, target.position)
        min_ships = int(target.ships) + 1
        speed = fleet_speed(max(1, min_ships))
        eta = dist / max(0.1, speed)
        enemy_produced = eta * target.production if target.owner != -1 else 0.0
        enemy_bonus = target.production if target.owner != -1 else 0.0
        total_ships = min_ships + enemy_produced
        return (100.0 - dist) + 15.0 * target.production + 10.0 * enemy_bonus - 0.7 * total_ships - 2.0 * eta

    def _target_already_covered(self, state: GameState, target: Planet) -> bool:
        if len(state.my_planets) >= len(state.planets) * 0.75:
            return False
        needed = int(target.ships) + 1
        if target.owner != -1:
            needed += 3 * int(target.production)
        en_route = sum(plan.ships for plan in self._fleet_plans if plan.target.id == target.id)
        return en_route >= needed

    def _single_attack_plan(
        self,
        state: GameState,
        source: Planet,
        target: Planet,
        base_ships: int,
        available: int,
    ) -> tuple[float, int, int] | None:
        ships = int(base_ships)
        for _ in range(5):
            angle, arrive_tick = self._find_angle_to_planet(source, target, ships, state.angular_velocity)
            if angle is None or arrive_tick is None:
                return None
            updated = base_ships
            if target.owner != -1:
                updated = base_ships + int(arrive_tick * target.production)
            if updated > available:
                return None
            if updated == ships:
                return angle, ships, arrive_tick
            ships = updated
        angle, arrive_tick = self._find_angle_to_planet(source, target, ships, state.angular_velocity)
        if angle is None or arrive_tick is None:
            return None
        return angle, ships, arrive_tick

    def _coop_attack_plan(
        self,
        state: GameState,
        lead: Planet,
        target: Planet,
        base_ships: int,
        lead_available: int,
        under_attack: dict[int, list[tuple[Fleet, int]]],
        exhausted: set[int],
    ) -> list[tuple[Planet, float, int, int]] | None:
        candidates = [lead]
        candidates.extend(
            planet
            for planet in sorted(state.my_planets, key=lambda planet: (_distance(planet.position, target.position), planet.id))
            if planet.id not in exhausted and planet.id != lead.id
        )
        planned_sources: list[tuple[Planet, int]] = []
        total = 0
        for source in candidates[:COOP_PLANET_CAP]:
            available = lead_available if source.id == lead.id else self._available_ships(source, under_attack)
            if available < MIN_SHIPS_MINE_ATTACK:
                continue
            planned_sources.append((source, available))
            total += available
            if total >= base_ships:
                break
        if total < base_ships:
            return None

        remainder = base_ships
        planned: list[tuple[Planet, float, int, int]] = []
        for source, available in planned_sources:
            ships = min(available, remainder)
            if ships > 0:
                ships = min(available, max(ships, MIN_SHIPS_MINE_ATTACK))
            if ships <= 0:
                continue
            angle, arrive_tick = self._find_angle_to_planet(source, target, ships, state.angular_velocity, moving=False)
            remainder -= ships
            if angle is None or arrive_tick is None:
                continue
            planned.append((source, angle, ships, arrive_tick))
            if remainder <= 0:
                return planned
        return None

    def _reinforcement_moves(
        self,
        state: GameState,
        under_attack: dict[int, list[tuple[Fleet, int]]],
        exhausted: set[int],
    ) -> list[list[float | int]]:
        moves: list[list[float | int]] = []
        for planet in state.my_planets:
            attacks = sorted(under_attack.get(planet.id, []), key=lambda item: item[1])
            if not attacks:
                continue
            available = planet.ships
            previous_tick = 0
            needed: tuple[int, int] | None = None
            incoming = sorted(
                [plan for plan in self._reinforcement_plans if plan.target.id == planet.id],
                key=lambda plan: plan.arrive_tick,
            )
            incoming_index = 0
            for fleet, tick in attacks:
                available += (tick - previous_tick) * planet.production
                while incoming_index < len(incoming) and incoming[incoming_index].arrive_tick <= tick:
                    available += incoming[incoming_index].ships
                    incoming_index += 1
                available -= fleet.ships
                previous_tick = tick
                if available < 0:
                    needed = (max(MIN_SHIPS_MINE_ATTACK, abs(available)), tick)
                    break
            if needed is None:
                continue
            if any(plan.target.id == planet.id and plan.arrive_tick >= 0 for plan in self._reinforcement_plans):
                continue
            ships_needed, needed_by = needed
            for source in sorted(state.my_planets, key=lambda item: (_distance(item.position, planet.position), item.id)):
                if source.id == planet.id or source.id in exhausted:
                    continue
                available_source = self._available_ships(source, under_attack)
                ships = max(MIN_SHIPS_MINE_ATTACK, ships_needed)
                if available_source < ships:
                    continue
                angle, arrive_tick = self._find_angle_to_planet(source, planet, ships, state.angular_velocity)
                if angle is None or arrive_tick is None or arrive_tick > needed_by:
                    continue
                moves.append([source.id, angle, int(ships)])
                exhausted.add(source.id)
                self._reinforcement_plans.append(_ReinforcementPlan(source.id, planet, angle, ships, arrive_tick))
                break
        return moves

    def _available_ships(self, planet: Planet, under_attack: dict[int, list[tuple[Fleet, int]]]) -> int:
        available = planet.ships
        if planet.id in under_attack:
            available = max(0, available - sum(fleet.ships for fleet, _tick in under_attack[planet.id]))
        reserved = sum(plan.ships for plan in self._reinforcement_plans if plan.source_id == planet.id)
        return max(0, available - reserved)

    def _update_fleet_plans(self, fleets: list[Fleet]) -> None:
        for plan in self._fleet_plans[:]:
            found = any(fleet.from_planet_id == plan.source_id and abs(fleet.angle - plan.angle) < 1e-6 for fleet in fleets)
            if found:
                plan.arrive_tick = max(0, plan.arrive_tick - 1)
            else:
                self._fleet_plans.remove(plan)

    def _update_reinforcement_plans(self) -> None:
        for plan in self._reinforcement_plans[:]:
            plan.arrive_tick -= 1
            if plan.arrive_tick <= 0:
                self._reinforcement_plans.remove(plan)

    def _planets_under_attack(self, state: GameState) -> dict[int, list[tuple[Fleet, int]]]:
        under_attack: dict[int, list[tuple[Fleet, int]]] = {}
        seen: set[tuple[int, int]] = set()
        trajectories = {
            planet.id: _planet_trajectory(planet, state.angular_velocity)
            for planet in state.my_planets
            if planet.id in self._moving_planet_ids
        }
        for fleet in state.fleets:
            if fleet.owner == state.player:
                continue
            speed = fleet_speed(fleet.ships)
            previous = (fleet.x, fleet.y)
            for tick in range(1, MAX_TICKS + 1):
                current = (fleet.x + math.cos(fleet.angle) * speed * tick, fleet.y + math.sin(fleet.angle) * speed * tick)
                for planet in state.my_planets:
                    position = trajectories.get(planet.id, [planet.position] * MAX_TICKS)[tick - 1]
                    if _collides(previous, current, position, planet.radius) and (planet.id, fleet.id) not in seen:
                        under_attack.setdefault(planet.id, []).append((fleet, tick))
                        seen.add((planet.id, fleet.id))
                previous = current
        return under_attack

    def _find_angle_to_planet(
        self,
        source: Planet,
        target: Planet,
        ships: int,
        angular_velocity: float,
        moving: bool | None = None,
    ) -> tuple[float | None, int | None]:
        speed = fleet_speed(ships)
        if moving is None:
            moving = target.id in self._moving_planet_ids
        if moving:
            for tick, (tx, ty) in enumerate(_planet_trajectory(target, angular_velocity), start=1):
                dx = tx - source.x
                dy = ty - source.y
                target_distance = math.hypot(dx, dy) - source.radius
                if abs(speed * tick - target_distance) > target.radius:
                    continue
                angle = math.atan2(dy, dx)
                if _sun_collision(source, speed, angle):
                    return None, None
                return angle, tick
            return None, None

        angle = math.atan2(target.y - source.y, target.x - source.x)
        if _sun_collision(source, speed, angle):
            return None, None
        dist = _distance(source.position, target.position)
        return angle, math.floor(dist / max(0.1, speed))


_PROXY = PublicScoreProxy()


def public_score_proxy_agent(obs: Any, config: Any | None = None) -> list[list[float | int]]:
    return _PROXY(obs, config)


def _planet_trajectory(planet: Planet, angular_velocity: float) -> list[tuple[float, float]]:
    angle = math.atan2(planet.y - 50.0, planet.x - 50.0)
    radius = math.hypot(planet.x - 50.0, planet.y - 50.0)
    return [
        (50.0 + radius * math.cos(angle + angular_velocity * tick), 50.0 + radius * math.sin(angle + angular_velocity * tick))
        for tick in range(1, MAX_TICKS + 1)
    ]


def _sun_collision(source: Planet, speed: float, angle: float) -> bool:
    previous = source.position
    for tick in range(1, MAX_TICKS + 1):
        current = (source.x + math.cos(angle) * speed * tick, source.y + math.sin(angle) * speed * tick)
        if _collides(previous, current, (50.0, 50.0), 10.0):
            return True
        previous = current
    return False


def _collides(
    start: tuple[float, float],
    end: tuple[float, float],
    center: tuple[float, float],
    radius: float,
) -> bool:
    x1, y1 = start
    x2, y2 = end
    cx, cy = center
    vx = x2 - x1
    vy = y2 - y1
    wx = cx - x1
    wy = cy - y1
    length_sq = vx * vx + vy * vy
    if length_sq == 0.0:
        return (x1 - cx) ** 2 + (y1 - cy) ** 2 <= radius * radius
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / length_sq))
    closest = (x1 + t * vx, y1 + t * vy)
    return (closest[0] - cx) ** 2 + (closest[1] - cy) ** 2 <= radius * radius


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
