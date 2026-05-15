"""Core Orbit Wars data structures and geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

BOARD_SIZE = 100.0
CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_SHIP_SPEED = 6.0


@dataclass(frozen=True)
class Planet:
    id: int
    owner: int
    x: float
    y: float
    radius: float
    ships: int
    production: int

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def orbital_radius(self) -> float:
        return distance(self.position, CENTER)

    @property
    def is_orbiting(self) -> bool:
        return self.orbital_radius + self.radius < ROTATION_RADIUS_LIMIT


@dataclass(frozen=True)
class Fleet:
    id: int
    owner: int
    x: float
    y: float
    angle: float
    from_planet_id: int
    ships: int


@dataclass(frozen=True)
class GameState:
    player: int
    planets: list[Planet]
    fleets: list[Fleet]
    angular_velocity: float
    step: int
    initial_planets: list[Planet]
    comet_planet_ids: set[int]

    @property
    def planets_by_id(self) -> dict[int, Planet]:
        return {p.id: p for p in self.planets}

    @property
    def my_planets(self) -> list[Planet]:
        return [p for p in self.planets if p.owner == self.player]

    @property
    def enemy_planets(self) -> list[Planet]:
        return [p for p in self.planets if p.owner not in (-1, self.player)]

    @property
    def neutral_planets(self) -> list[Planet]:
        return [p for p in self.planets if p.owner == -1]


def field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def fleet_speed(ships: int, max_speed: float = MAX_SHIP_SPEED) -> float:
    if ships <= 0:
        return 0.0
    if ships <= 1:
        return 1.0
    ratio = min(1.0, math.log(max(ships, 1)) / math.log(1000.0))
    return 1.0 + (max_speed - 1.0) * (ratio**1.5)


def segment_intersects_circle(
    start: tuple[float, float],
    end: tuple[float, float],
    center: tuple[float, float],
    radius: float,
) -> bool:
    sx, sy = start
    ex, ey = end
    cx, cy = center
    dx = ex - sx
    dy = ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return distance(start, center) <= radius
    t = ((cx - sx) * dx + (cy - sy) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    closest = (sx + t * dx, sy + t * dy)
    return distance(closest, center) <= radius


def path_hits_sun(source: Planet, target: Planet) -> bool:
    return segment_intersects_circle(source.position, target.position, CENTER, SUN_RADIUS)


def angle_hits_sun(source: Planet, angle: float, travel: float = BOARD_SIZE * 2.0) -> bool:
    end = (source.x + math.cos(angle) * travel, source.y + math.sin(angle) * travel)
    return segment_intersects_circle(source.position, end, CENTER, SUN_RADIUS)


def angle_reaches_target(source: Planet, target: Planet, angle: float) -> bool:
    """Return true only if this ray hits target before sun or board exit."""

    hit_distance = ray_circle_distance(source.position, angle, target.position, target.radius)
    if hit_distance is None:
        return False
    exit_distance = ray_board_exit_distance(source.position, angle)
    if hit_distance > exit_distance:
        return False
    sun_distance = ray_circle_distance(source.position, angle, CENTER, SUN_RADIUS)
    return sun_distance is None or hit_distance < sun_distance


def angle_hits_target_first(state: GameState, source: Planet, target: Planet, angle: float) -> bool:
    """Return true only if the launch ray's first planet collision is target.

    The environment resolves collision against any planet along the segment, not
    just the intended destination. The lower-level angle_reaches_target helper
    guards sun and board exit, but it intentionally has no full-board context;
    this helper adds the missing blocker check for launch decisions.
    """

    hit = first_planet_hit_on_ray(state, source, angle)
    return hit is not None and hit[0].id == target.id


def first_planet_hit_on_ray(state: GameState, source: Planet, angle: float) -> tuple[Planet, float] | None:
    """Return the first planet hit by a ray before sun or board exit."""

    board_distance = ray_board_exit_distance(source.position, angle)
    sun_distance = ray_circle_distance(source.position, angle, CENTER, SUN_RADIUS)
    best: tuple[Planet, float] | None = None
    for planet in state.planets:
        if planet.id == source.id:
            continue
        hit_distance = ray_circle_distance(source.position, angle, planet.position, planet.radius)
        if hit_distance is None or hit_distance > board_distance:
            continue
        if sun_distance is not None and sun_distance < hit_distance:
            continue
        if best is None or hit_distance < best[1] or (hit_distance == best[1] and planet.id < best[0].id):
            best = (planet, hit_distance)
    return best


def first_blocker_distance_before(
    state: GameState,
    source: Planet,
    target: Planet,
    angle: float,
    max_distance: float,
) -> float | None:
    """Return distance to a non-target planet blocking an intended moving hit."""

    board_distance = ray_board_exit_distance(source.position, angle)
    if board_distance < max_distance:
        return board_distance
    sun_distance = ray_circle_distance(source.position, angle, CENTER, SUN_RADIUS)
    if sun_distance is not None and sun_distance < max_distance:
        return sun_distance
    best: float | None = None
    for planet in state.planets:
        if planet.id in (source.id, target.id):
            continue
        hit_distance = ray_circle_distance(source.position, angle, planet.position, planet.radius)
        if hit_distance is None or hit_distance >= max_distance:
            continue
        if best is None or hit_distance < best:
            best = hit_distance
    return best


def safe_angle(source: Planet, target: Planet) -> float | None:
    direct = angle_between(source.position, target.position)
    if angle_reaches_target(source, target, direct):
        return direct

    return None


def safe_intercept_angle(source: Planet, target: Planet, ships: int, angular_velocity: float) -> float | None:
    """Return a launch angle that hits a static or orbiting target approximation."""

    direct = safe_angle(source, target)
    if direct is not None and (not target.is_orbiting or abs(angular_velocity) < 1e-9):
        return direct
    if not target.is_orbiting or ships <= 0 or abs(angular_velocity) < 1e-9:
        return direct

    speed = max(0.1, fleet_speed(ships))
    travel_turns = distance(source.position, target.position) / speed
    for _ in range(8):
        predicted_x, predicted_y = rotate_around_center(target.position, angular_velocity * travel_turns)
        travel_turns = distance(source.position, (predicted_x, predicted_y)) / speed

    predicted = Planet(
        id=target.id,
        owner=target.owner,
        x=predicted_x,
        y=predicted_y,
        radius=target.radius,
        ships=target.ships,
        production=target.production,
    )
    angle = angle_between(source.position, predicted.position)
    return angle if angle_reaches_target(source, predicted, angle) else None


def rotate_around_center(point: tuple[float, float], angle: float) -> tuple[float, float]:
    px, py = point
    cx, cy = CENTER
    dx = px - cx
    dy = py - cy
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)


def ray_circle_distance(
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
    candidates = [t for t in ((-b - root) / 2.0, (-b + root) / 2.0) if t > 1e-6]
    return min(candidates) if candidates else None


def ray_board_exit_distance(start: tuple[float, float], angle: float) -> float:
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
    positives = [dist for dist in distances if dist > 0.0]
    return min(positives) if positives else BOARD_SIZE * 2.0


def parse_planets(rows: Iterable[Iterable[Any]]) -> list[Planet]:
    planets = [Planet(int(r[0]), int(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]), int(r[6])) for r in rows]
    return sorted(planets, key=lambda p: p.id)


def parse_fleets(rows: Iterable[Iterable[Any]]) -> list[Fleet]:
    fleets = [Fleet(int(r[0]), int(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]), int(r[6])) for r in rows]
    return sorted(fleets, key=lambda f: f.id)


def parse_observation(obs: Any) -> GameState:
    planets = parse_planets(field(obs, "planets", []) or [])
    initial_rows = field(obs, "initial_planets", None)
    initial_planets = parse_planets(initial_rows or field(obs, "planets", []) or [])
    return GameState(
        player=int(field(obs, "player", 0)),
        planets=planets,
        fleets=parse_fleets(field(obs, "fleets", []) or []),
        angular_velocity=float(field(obs, "angular_velocity", 0.0) or 0.0),
        step=int(field(obs, "step", field(obs, "turn", 0)) or 0),
        initial_planets=initial_planets,
        comet_planet_ids={int(x) for x in (field(obs, "comet_planet_ids", []) or [])},
    )
