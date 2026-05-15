"""Graph-style feature generation for Orbit Wars decisions."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .game import GameState, Planet, angle_between, distance, path_hits_sun

CANDIDATE_FEATURE_COUNT = 18


@dataclass(frozen=True)
class CandidateEdge:
    target: Planet | None
    features: list[float]
    distance: float
    angle: float
    direct_path_hits_sun: bool


@dataclass(frozen=True)
class DecisionContext:
    source: Planet
    self_features: list[float]
    global_features: list[float]
    candidates: list[CandidateEdge]


def _clip(value: float, scale: float) -> float:
    return max(-1.0, min(1.0, value / scale))


def global_features(state: GameState) -> list[float]:
    my_planets = state.my_planets
    enemy_planets = state.enemy_planets
    neutral_planets = state.neutral_planets
    my_ships = sum(p.ships for p in my_planets) + sum(f.ships for f in state.fleets if f.owner == state.player)
    enemy_ships = sum(p.ships for p in enemy_planets) + sum(f.ships for f in state.fleets if f.owner not in (-1, state.player))
    return [
        state.step / 500.0,
        len(my_planets) / 40.0,
        len(enemy_planets) / 40.0,
        len(neutral_planets) / 40.0,
        my_ships / 1000.0,
        enemy_ships / 1000.0,
        len([f for f in state.fleets if f.owner == state.player]) / 100.0,
        len([f for f in state.fleets if f.owner not in (-1, state.player)]) / 100.0,
    ]


def self_features(state: GameState, source: Planet) -> list[float]:
    return [
        source.x / 100.0,
        source.y / 100.0,
        source.radius / 4.0,
        source.ships / 250.0,
        source.production / 5.0,
        1.0 if source.is_orbiting else 0.0,
        len(state.my_planets) / 40.0,
        len(state.enemy_planets) / 40.0,
        len(state.neutral_planets) / 40.0,
        sum(p.production for p in state.my_planets) / 50.0,
    ]


def noop_candidate() -> CandidateEdge:
    return CandidateEdge(target=None, features=[0.0] * CANDIDATE_FEATURE_COUNT, distance=0.0, angle=0.0, direct_path_hits_sun=False)


def candidate_features(state: GameState, source: Planet, target: Planet) -> CandidateEdge:
    dist = distance(source.position, target.position)
    angle = angle_between(source.position, target.position)
    hits_sun = path_hits_sun(source, target)
    is_mine = 1.0 if target.owner == state.player else 0.0
    is_neutral = 1.0 if target.owner == -1 else 0.0
    is_enemy = 1.0 if target.owner not in (-1, state.player) else 0.0
    features = [
        is_mine,
        is_neutral,
        is_enemy,
        target.x / 100.0,
        target.y / 100.0,
        _clip(target.x - source.x, 100.0),
        _clip(target.y - source.y, 100.0),
        dist / 150.0,
        target.radius / 4.0,
        target.ships / 250.0,
        target.production / 5.0,
        1.0 if target.is_orbiting else 0.0,
        1.0 if hits_sun else 0.0,
        source.ships / 250.0,
        math.sin(angle),
        math.cos(angle),
        1.0 if target.id in state.comet_planet_ids else 0.0,
        max(0.0, source.ships - target.ships) / 250.0,
    ]
    return CandidateEdge(target=target, features=features, distance=dist, angle=angle, direct_path_hits_sun=hits_sun)


def build_decision_contexts(state: GameState, candidate_count: int = 8) -> list[DecisionContext]:
    contexts: list[DecisionContext] = []
    count = max(1, candidate_count)
    g_features = global_features(state)
    for source in state.my_planets:
        targets = [p for p in state.planets if p.id != source.id]
        targets.sort(key=lambda p: (distance(source.position, p.position), 0 if p.owner != state.player else 1, p.id))
        candidates = [noop_candidate()]
        for target in targets[: count - 1]:
            candidates.append(candidate_features(state, source, target))
        while len(candidates) < count:
            candidates.append(noop_candidate())
        contexts.append(DecisionContext(source=source, self_features=self_features(state, source), global_features=g_features, candidates=candidates))
    return contexts
