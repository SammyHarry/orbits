"""Continuous game-phase signals for strategy blending."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .game import GameState, distance
from .planning import estimate_fleet_destination


@dataclass(frozen=True)
class PhaseContext:
    time: float
    neutral_fraction: float
    ship_lead: float
    production_lead: float
    enemy_pressure: float
    expansion: float
    contest: float
    attack: float
    defense: float
    endgame: float
    travel_urgency: float


def phase_context(state: GameState) -> PhaseContext:
    """Build smooth phase weights from time, map state, and visible pressure."""

    time = _clamp(state.step / 500.0)
    planet_count = max(1, len(state.planets))
    neutral_fraction = len(state.neutral_planets) / planet_count

    my_ships = _ships_for_owner(state, state.player)
    enemy_owners = sorted({p.owner for p in state.planets if p.owner not in (-1, state.player)})
    enemy_owners.extend(owner for owner in {f.owner for f in state.fleets} if owner not in (-1, state.player, *enemy_owners))
    strongest_enemy_ships = max((_ships_for_owner(state, owner) for owner in enemy_owners), default=0)
    ship_lead = _clamp_signed((my_ships - strongest_enemy_ships) / max(1.0, my_ships + strongest_enemy_ships))

    my_production = sum(p.production for p in state.my_planets)
    strongest_enemy_production = max(
        (sum(p.production for p in state.planets if p.owner == owner) for owner in enemy_owners),
        default=0,
    )
    production_lead = _clamp_signed(
        (my_production - strongest_enemy_production) / max(1.0, my_production + strongest_enemy_production)
    )

    enemy_pressure = _enemy_pressure(state)
    expansion = _clamp(_sigmoid((0.42 - time) * 10.0) * (0.35 + 0.65 * neutral_fraction) * (1.0 - 0.45 * enemy_pressure))
    contest = _clamp(_sigmoid((time - 0.18) * 10.0) * _sigmoid((0.72 - time) * 8.0))
    attack = _clamp(_sigmoid((time - 0.30) * 8.0) * (0.85 + 0.25 * max(0.0, ship_lead + production_lead)))
    defense = _clamp(0.15 + 0.85 * enemy_pressure + 0.20 * max(0.0, -ship_lead))
    endgame = _clamp(_sigmoid((time - 0.68) * 12.0))
    travel_urgency = _clamp(0.20 + 0.35 * contest + 0.35 * endgame + 0.20 * defense)

    return PhaseContext(
        time=time,
        neutral_fraction=neutral_fraction,
        ship_lead=ship_lead,
        production_lead=production_lead,
        enemy_pressure=enemy_pressure,
        expansion=expansion,
        contest=contest,
        attack=attack,
        defense=defense,
        endgame=endgame,
        travel_urgency=travel_urgency,
    )


def _ships_for_owner(state: GameState, owner: int) -> int:
    return sum(p.ships for p in state.planets if p.owner == owner) + sum(f.ships for f in state.fleets if f.owner == owner)


def _enemy_pressure(state: GameState) -> float:
    if not state.my_planets:
        return 1.0

    pressure = 0.0
    for fleet in state.fleets:
        if fleet.owner in (-1, state.player):
            continue
        destination = estimate_fleet_destination(state, fleet)
        if destination is not None and destination.planet.owner == state.player:
            pressure += min(1.0, fleet.ships / 80.0) * max(0.2, 1.0 - destination.eta / 120.0)

    for enemy in state.enemy_planets:
        nearest = min(distance(enemy.position, mine.position) for mine in state.my_planets)
        if nearest <= 22.0:
            pressure += (22.0 - nearest) / 80.0

    return _clamp(pressure)


def _sigmoid(value: float) -> float:
    if value >= 40.0:
        return 1.0
    if value <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _clamp_signed(value: float) -> float:
    return max(-1.0, min(1.0, value))
