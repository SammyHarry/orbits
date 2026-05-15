"""GNN-ready graph snapshots and graph-augmented edge examples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .game import GameState, Planet, parse_observation
from .graph_features import CANDIDATE_FEATURE_COUNT, build_decision_contexts, global_features
from .labeling import best_heuristic_index
from .planning import CombatForecast
from .training import TrainingExample

NODE_FEATURE_COUNT = 12
EDGE_EXTRA_FEATURE_COUNT = 4


@dataclass(frozen=True)
class GraphNode:
    planet_id: int
    features: list[float]


@dataclass(frozen=True)
class GraphActionEdge:
    source_id: int
    target_id: int
    source_index: int
    target_index: int
    candidate_index: int
    features: list[float]
    is_valid: bool


@dataclass(frozen=True)
class GraphSnapshot:
    player: int
    step: int
    nodes: list[GraphNode]
    action_edges: list[GraphActionEdge]
    global_features: list[float]


def build_graph_snapshot(
    state: GameState,
    candidate_count: int = 8,
    forecast: CombatForecast | None = None,
    source_budgets: dict[int, int] | None = None,
) -> GraphSnapshot:
    """Build a graph where valid actions are directed source-target edges."""

    forecast = forecast or CombatForecast(state, horizon=110)
    g_features = global_features(state)
    nodes = [GraphNode(planet_id=planet.id, features=planet_node_features(state, planet)) for planet in state.planets]
    node_index = {node.planet_id: index for index, node in enumerate(nodes)}
    node_features_by_id = {node.planet_id: node.features for node in nodes}
    budgets = source_budgets or {planet.id: planet.ships for planet in state.my_planets}

    action_edges: list[GraphActionEdge] = []
    for context in build_decision_contexts(state, candidate_count=candidate_count):
        source_features = node_features_by_id[context.source.id]
        budget = max(0, int(budgets.get(context.source.id, context.source.ships)))
        for candidate_index, candidate in enumerate(context.candidates[1:], start=1):
            if candidate.target is None:
                continue
            target = candidate.target
            target_features = node_features_by_id[target.id]
            ships = forecast.capture_ships_required(context.source, target, minimum=1) if target.owner != state.player else 0
            is_valid = (
                target.owner != state.player
                and not candidate.direct_path_hits_sun
                and 0 < ships <= budget
                and ships <= context.source.ships
            )
            features = graph_edge_features(
                context.global_features,
                source_features,
                target_features,
                candidate.features,
                is_valid=is_valid,
                ships=ships,
                budget=budget,
            )
            action_edges.append(
                GraphActionEdge(
                    source_id=context.source.id,
                    target_id=target.id,
                    source_index=node_index[context.source.id],
                    target_index=node_index[target.id],
                    candidate_index=candidate_index,
                    features=features,
                    is_valid=is_valid,
                )
            )
    return GraphSnapshot(player=state.player, step=state.step, nodes=nodes, action_edges=action_edges, global_features=g_features)


def planet_node_features(state: GameState, planet: Planet) -> list[float]:
    is_mine = 1.0 if planet.owner == state.player else 0.0
    is_neutral = 1.0 if planet.owner == -1 else 0.0
    is_enemy = 1.0 if planet.owner not in (-1, state.player) else 0.0
    features = [
        is_mine,
        is_neutral,
        is_enemy,
        planet.x / 100.0,
        planet.y / 100.0,
        planet.radius / 4.0,
        planet.ships / 250.0,
        planet.production / 5.0,
        1.0 if planet.is_orbiting else 0.0,
        1.0 if planet.id in state.comet_planet_ids else 0.0,
        len(state.my_planets) / 40.0,
        len(state.enemy_planets) / 40.0,
    ]
    return features


def graph_edge_features(
    g_features: list[float],
    source_features: list[float],
    target_features: list[float],
    candidate_features: list[float],
    is_valid: bool,
    ships: int,
    budget: int,
) -> list[float]:
    return (
        list(g_features)
        + list(source_features)
        + list(target_features)
        + list(candidate_features)
        + [
            1.0 if is_valid else 0.0,
            ships / 250.0,
            budget / 250.0,
            max(0, budget - ships) / 250.0,
        ]
    )


def graph_edge_examples_from_observations(observations: Iterable[Any], candidate_count: int = 8) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for obs in observations:
        state = parse_observation(obs)
        examples.extend(graph_edge_examples_from_state(state, candidate_count=candidate_count))
    return examples


def graph_edge_examples_from_state(state: GameState, candidate_count: int = 8) -> list[TrainingExample]:
    snapshot = build_graph_snapshot(state, candidate_count=candidate_count)
    feature_len = _graph_edge_feature_len(snapshot)
    edge_features = {(edge.source_id, edge.candidate_index): edge.features for edge in snapshot.action_edges}
    examples: list[TrainingExample] = []
    for context in build_decision_contexts(state, candidate_count=candidate_count):
        rows = [[0.0] * feature_len]
        for candidate_index in range(1, candidate_count):
            rows.append(edge_features.get((context.source.id, candidate_index), [0.0] * feature_len))
        examples.append(TrainingExample(candidate_features=rows, label_index=best_heuristic_index(state, context)))
    return examples


def _graph_edge_feature_len(snapshot: GraphSnapshot) -> int:
    if snapshot.action_edges:
        return len(snapshot.action_edges[0].features)
    return len(snapshot.global_features) + NODE_FEATURE_COUNT * 2 + CANDIDATE_FEATURE_COUNT + EDGE_EXTRA_FEATURE_COUNT
