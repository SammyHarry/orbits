"""Forward-looking combat and ship-reserve planning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .game import BOARD_SIZE, CENTER, SUN_RADIUS, Fleet, GameState, Planet, distance, fleet_speed


@dataclass(frozen=True)
class FleetDestination:
    fleet: Fleet
    planet: Planet
    eta: float
    distance: float


@dataclass(frozen=True)
class CombatArrival:
    owner: int
    ships: int
    eta: float
    fleet_id: int


@dataclass(frozen=True)
class KeepNeeded:
    ships: int
    is_doomed: bool = False
    loss_turn: int | None = None


def estimate_fleet_destination(state: GameState, fleet: Fleet) -> FleetDestination | None:
    """Estimate which static planet a fleet ray will hit first.

    The real environment also accounts for moving planets and comets. This
    intentionally conservative estimator is fast and good enough for defense
    reserves, where missing a threat is worse than modeling every orbital edge.
    """

    start = (fleet.x, fleet.y)
    sun_distance = _ray_circle_distance(start, fleet.angle, CENTER, SUN_RADIUS)
    board_distance = _ray_board_exit_distance(start, fleet.angle)
    best: tuple[float, Planet] | None = None
    for planet in state.planets:
        if planet.id == fleet.from_planet_id:
            continue
        hit_distance = _ray_circle_distance(start, fleet.angle, planet.position, planet.radius)
        if hit_distance is None:
            continue
        if hit_distance > board_distance:
            continue
        if sun_distance is not None and sun_distance < hit_distance:
            continue
        if best is None or hit_distance < best[0]:
            best = (hit_distance, planet)

    if best is None:
        return None
    hit_distance, planet = best
    speed = max(0.1, fleet_speed(fleet.ships))
    return FleetDestination(fleet=fleet, planet=planet, eta=hit_distance / speed, distance=hit_distance)


def keep_needed_for_planet(state: GameState, planet: Planet, horizon: int = 110) -> KeepNeeded:
    return CombatForecast(state, horizon=horizon).keep_needed(planet)


class CombatForecast:
    """Approximate per-planet future ownership under known incoming fleets."""

    def __init__(self, state: GameState, horizon: int = 110):
        self.state = state
        self.horizon = max(1, int(horizon))
        self._arrivals_by_planet = self._build_arrivals()

    def arrivals_for(self, planet_id: int) -> list[CombatArrival]:
        return list(self._arrivals_by_planet.get(planet_id, []))

    def keep_needed(self, planet: Planet) -> KeepNeeded:
        if planet.owner != self.state.player:
            return KeepNeeded(ships=0)

        full_loss = self._loss_turn(planet, planet.ships)
        if full_loss is not None:
            return KeepNeeded(ships=planet.ships, is_doomed=True, loss_turn=full_loss)

        low = 0
        high = planet.ships
        while low < high:
            mid = (low + high) // 2
            if self._loss_turn(planet, mid) is None:
                high = mid
            else:
                low = mid + 1
        return KeepNeeded(ships=low)

    def surplus_ships(self, planet: Planet, reserve_margin: int = 0) -> int:
        needed = self.keep_needed(planet)
        if needed.is_doomed:
            return max(0, planet.ships)
        return max(0, planet.ships - needed.ships - max(0, reserve_margin))

    def source_survives_after_spend(self, planet: Planet, spend: int, reserve_margin: int = 0) -> bool:
        if planet.owner != self.state.player:
            return False
        spend = max(0, int(spend))
        reserve = max(0, int(reserve_margin))
        if spend + reserve > planet.ships:
            return False
        return self._loss_turn(planet, planet.ships - spend - reserve) is None

    def safe_spend_limit(self, planet: Planet, reserve_margin: int = 0) -> int:
        if planet.owner != self.state.player:
            return 0
        if not self.source_survives_after_spend(planet, 0, reserve_margin=0):
            return max(0, planet.ships)

        low = 0
        high = max(0, planet.ships - max(0, int(reserve_margin)))
        while low < high:
            mid = (low + high + 1) // 2
            if self.source_survives_after_spend(planet, mid, reserve_margin=reserve_margin):
                low = mid
            else:
                high = mid - 1
        return low

    def capture_ships_required(self, source: Planet, target: Planet, minimum: int = 20) -> int:
        if target.owner == self.state.player:
            return 0

        required = max(1, target.ships + 1)
        for _ in range(4):
            travel_turns = distance(source.position, target.position) / max(0.1, fleet_speed(required))
            owner_at_arrival, ships_at_arrival = self.planet_state_at(target, travel_turns)
            if owner_at_arrival == source.owner:
                return 0
            required = ships_at_arrival + 1
        return max(minimum, int(required))

    def planet_state_at(self, planet: Planet, turns: float) -> tuple[int, int]:
        """Approximate owner and garrison after known arrivals before ``turns``.

        This differs from the older capture sizing logic in one important way:
        if an enemy fleet captures a neutral before our fleet arrives, the planet
        starts producing for that enemy during the remaining travel time.
        """

        owner = planet.owner
        ships = planet.ships
        arrivals = self.arrivals_for(planet.id)
        index = 0
        whole_turns = max(0, int(math.floor(turns)))

        for turn in range(1, whole_turns + 1):
            if owner >= 0:
                ships += planet.production

            turn_arrivals: list[CombatArrival] = []
            while index < len(arrivals) and arrivals[index].eta <= turn:
                if arrivals[index].eta > turn - 1:
                    turn_arrivals.append(arrivals[index])
                index += 1
            if turn_arrivals:
                owner, ships = _resolve_planet_combat(owner, ships, turn_arrivals)

        partial_arrivals: list[CombatArrival] = []
        while index < len(arrivals) and arrivals[index].eta <= turns:
            partial_arrivals.append(arrivals[index])
            index += 1
        if partial_arrivals:
            owner, ships = _resolve_planet_combat(owner, ships, partial_arrivals)
        return owner, ships

    def _build_arrivals(self) -> dict[int, list[CombatArrival]]:
        arrivals: dict[int, list[CombatArrival]] = {}
        for fleet in self.state.fleets:
            destination = estimate_fleet_destination(self.state, fleet)
            if destination is None or destination.eta > self.horizon:
                continue
            arrivals.setdefault(destination.planet.id, []).append(
                CombatArrival(owner=fleet.owner, ships=fleet.ships, eta=destination.eta, fleet_id=fleet.id)
            )
        for planet_arrivals in arrivals.values():
            planet_arrivals.sort(key=lambda arrival: (arrival.eta, arrival.fleet_id))
        return arrivals

    def _loss_turn(self, planet: Planet, initial_ships: int) -> int | None:
        owner = planet.owner
        ships = max(0, int(initial_ships))
        arrivals = self.arrivals_for(planet.id)
        index = 0

        for turn in range(1, self.horizon + 1):
            if owner >= 0:
                ships += planet.production

            turn_arrivals: list[CombatArrival] = []
            while index < len(arrivals) and arrivals[index].eta <= turn:
                if arrivals[index].eta > turn - 1:
                    turn_arrivals.append(arrivals[index])
                index += 1

            if turn_arrivals:
                owner, ships = _resolve_planet_combat(owner, ships, turn_arrivals)
            if owner != self.state.player:
                return turn
        return None


def _resolve_planet_combat(owner: int, garrison: int, arrivals: Iterable[CombatArrival]) -> tuple[int, int]:
    attacking: dict[int, int] = {}
    for arrival in arrivals:
        attacking[arrival.owner] = attacking.get(arrival.owner, 0) + arrival.ships
    if not attacking:
        return owner, garrison

    ranked = sorted(attacking.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) >= 2:
        if ranked[0][1] == ranked[1][1]:
            return owner, garrison
        surviving_owner = ranked[0][0]
        surviving_ships = ranked[0][1] - ranked[1][1]
    else:
        surviving_owner, surviving_ships = ranked[0]

    if surviving_ships <= 0:
        return owner, garrison
    if surviving_owner == owner:
        return owner, garrison + surviving_ships
    if surviving_ships > garrison:
        return surviving_owner, surviving_ships - garrison
    return owner, garrison - surviving_ships


def _ray_circle_distance(
    start: tuple[float, float],
    angle: float,
    center: tuple[float, float],
    radius: float,
) -> float | None:
    sx, sy = start
    cx, cy = center
    dx = math.cos(angle)
    dy = math.sin(angle)
    ox = sx - cx
    oy = sy - cy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius * radius
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    t1 = (-b - root) / 2.0
    t2 = (-b + root) / 2.0
    candidates = [t for t in (t1, t2) if t > 1e-6]
    if not candidates:
        return None
    return min(candidates)


def _ray_board_exit_distance(start: tuple[float, float], angle: float) -> float:
    sx, sy = start
    dx = math.cos(angle)
    dy = math.sin(angle)
    distances: list[float] = []
    if dx > 1e-9:
        distances.append((BOARD_SIZE - sx) / dx)
    elif dx < -1e-9:
        distances.append((0.0 - sx) / dx)
    if dy > 1e-9:
        distances.append((BOARD_SIZE - sy) / dy)
    elif dy < -1e-9:
        distances.append((0.0 - sy) / dy)
    positives = [d for d in distances if d > 0]
    return min(positives) if positives else BOARD_SIZE * 2.0
