"""Reset-safe per-game memory and opponent profiling."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

from .game import Fleet, GameState, Planet, distance, fleet_speed, safe_intercept_angle
from .heuristic import ships_required
from .planning import estimate_fleet_destination

ARCHETYPE_UNKNOWN = "unknown"
ARCHETYPE_FAST_EXACT_CAPTURER = "fast_exact_capturer"
ARCHETYPE_VALUE_DENSITY_EXPANDER = "value_density_expander"
ARCHETYPE_AGGRESSOR = "aggressor"
ARCHETYPE_REINFORCEMENT_CONSOLIDATOR = "reinforcement_consolidator"
ARCHETYPE_SWARM_PRESSURE = "swarm_pressure"
ARCHETYPE_CONSERVATIVE_BASE_BUILDER = "conservative_base_builder"
ARCHETYPE_MIXED = "mixed"
ARCHETYPE_FEATURE_ORDER = [
    ARCHETYPE_FAST_EXACT_CAPTURER,
    ARCHETYPE_VALUE_DENSITY_EXPANDER,
    ARCHETYPE_AGGRESSOR,
    ARCHETYPE_REINFORCEMENT_CONSOLIDATOR,
    ARCHETYPE_SWARM_PRESSURE,
    ARCHETYPE_CONSERVATIVE_BASE_BUILDER,
]


@dataclass
class PlayerProfile:
    owner: int
    launches: int = 0
    ships_launched: int = 0
    launches_toward_me: int = 0
    launches_toward_neutral: int = 0
    launches_toward_own: int = 0
    launches_toward_enemy: int = 0
    source_counts: dict[int, int] = field(default_factory=dict)
    target_counts: dict[int, int] = field(default_factory=dict)
    first_launch_step: int | None = None
    first_neutral_launch_step: int | None = None
    first_attack_step: int | None = None
    first_reinforcement_step: int | None = None
    neutral_target_production: int = 0
    capture_sized_neutral_launches: int = 0
    launches_toward_orbiting_neutral: int = 0
    high_production_neutral_launches: int = 0

    @property
    def aggression_rate(self) -> float:
        return self.launches_toward_me / self.launches if self.launches else 0.0

    @property
    def expansion_rate(self) -> float:
        return self.launches_toward_neutral / self.launches if self.launches else 0.0

    @property
    def reinforcement_rate(self) -> float:
        return self.launches_toward_own / self.launches if self.launches else 0.0

    @property
    def average_launch_size(self) -> float:
        return self.ships_launched / self.launches if self.launches else 0.0

    @property
    def average_neutral_target_production(self) -> float:
        return self.neutral_target_production / self.launches_toward_neutral if self.launches_toward_neutral else 0.0

    @property
    def neutral_capture_sized_rate(self) -> float:
        return self.capture_sized_neutral_launches / self.launches_toward_neutral if self.launches_toward_neutral else 0.0

    def archetype(self, step: int | None = None) -> str:
        if self.launches == 0:
            return ARCHETYPE_CONSERVATIVE_BASE_BUILDER if step is not None and step >= 55 else ARCHETYPE_UNKNOWN

        if self.launches >= 5 and self.average_launch_size <= 24.0 and self.aggression_plus_contest_rate >= 0.45:
            return ARCHETYPE_SWARM_PRESSURE
        if self.launches_toward_me >= 2 and (self.aggression_rate >= 0.35 or self.first_attack_step is not None and self.first_attack_step <= 30):
            return ARCHETYPE_AGGRESSOR
        if self.launches_toward_own >= 2 and self.reinforcement_rate >= 0.35:
            return ARCHETYPE_REINFORCEMENT_CONSOLIDATOR
        if (
            self.launches_toward_neutral >= 1
            and self.expansion_rate >= 0.60
            and self.first_neutral_launch_step is not None
            and self.first_neutral_launch_step <= 8
            and self.neutral_capture_sized_rate >= 0.60
            and self.average_launch_size <= 32.0
        ):
            return ARCHETYPE_FAST_EXACT_CAPTURER
        if self.launches_toward_neutral >= 2 and self.expansion_rate >= 0.55 and self.average_neutral_target_production >= 3.5:
            return ARCHETYPE_VALUE_DENSITY_EXPANDER
        if step is not None and step >= 70 and self.launches <= 2:
            return ARCHETYPE_CONSERVATIVE_BASE_BUILDER
        if self.launches < 2:
            return ARCHETYPE_UNKNOWN
        return ARCHETYPE_MIXED

    @property
    def aggression_plus_contest_rate(self) -> float:
        return (self.launches_toward_me + self.launches_toward_enemy) / self.launches if self.launches else 0.0


@dataclass
class OpponentProfiler:
    player: int
    profiles: dict[int, PlayerProfile] = field(default_factory=dict)
    planet_pressure: dict[int, float] = field(default_factory=dict)

    def observe_new_enemy_fleet(self, state: GameState, fleet: Fleet) -> None:
        if fleet.owner in (-1, self.player):
            return
        profile = self.profiles.setdefault(fleet.owner, PlayerProfile(owner=fleet.owner))
        profile.launches += 1
        profile.ships_launched += fleet.ships
        if profile.first_launch_step is None:
            profile.first_launch_step = state.step
        profile.source_counts[fleet.from_planet_id] = profile.source_counts.get(fleet.from_planet_id, 0) + 1

        destination = estimate_fleet_destination(state, fleet)
        if destination is None:
            return

        target = destination.planet
        profile.target_counts[target.id] = profile.target_counts.get(target.id, 0) + 1
        self.planet_pressure[target.id] = self.planet_pressure.get(target.id, 0.0) + fleet.ships
        if target.owner == self.player:
            profile.launches_toward_me += 1
            if profile.first_attack_step is None:
                profile.first_attack_step = state.step
        elif target.owner == -1:
            profile.launches_toward_neutral += 1
            profile.neutral_target_production += target.production
            if target.is_orbiting:
                profile.launches_toward_orbiting_neutral += 1
            if target.production >= 4:
                profile.high_production_neutral_launches += 1
            if fleet.ships > target.ships:
                profile.capture_sized_neutral_launches += 1
            if profile.first_neutral_launch_step is None:
                profile.first_neutral_launch_step = state.step
        elif target.owner == fleet.owner:
            profile.launches_toward_own += 1
            if profile.first_reinforcement_step is None:
                profile.first_reinforcement_step = state.step
        else:
            profile.launches_toward_enemy += 1

    def player_stats(self, owner: int) -> PlayerProfile:
        return self.profiles.setdefault(owner, PlayerProfile(owner=owner))

    def total_enemy_launches(self) -> int:
        return sum(profile.launches for profile in self.profiles.values())

    def pressure_on_planet(self, planet_id: int) -> float:
        return self.planet_pressure.get(planet_id, 0.0)

    def archetype_counts(self, state: GameState) -> dict[str, int]:
        counts: dict[str, int] = {}
        for profile in self.profiles.values():
            archetype = profile.archetype(step=state.step)
            counts[archetype] = counts.get(archetype, 0) + 1
        return counts

    def dominant_archetype(self, state: GameState) -> str:
        if not self.profiles:
            return ARCHETYPE_CONSERVATIVE_BASE_BUILDER if state.step >= 55 else ARCHETYPE_UNKNOWN
        ranked = sorted(
            self.profiles.values(),
            key=lambda profile: (profile.launches, profile.ships_launched, -profile.owner),
            reverse=True,
        )
        return ranked[0].archetype(step=state.step)

    def predicted_pressure_on_planet(self, state: GameState, planet_id: int) -> float:
        """Predict near-term enemy interest in a planet from graph-edge scores.

        This is a distilled, pure-Python stand-in for a GNN-RNN policy model:
        planets are graph nodes, possible launches are directed edges, and the
        per-opponent profile is the recurrent state summarizing recent policy.
        """

        target = state.planets_by_id.get(planet_id)
        if target is None:
            return 0.0

        pressure = 0.0
        for source in state.enemy_planets:
            if source.owner == target.owner:
                continue
            required = _opponent_ships_required(target)
            if required > source.ships:
                continue
            predicted = self._predicted_target_for_source(state, source)
            if predicted is None or predicted.id != planet_id:
                continue
            pressure += min(1.0, required / max(1.0, source.ships)) * _edge_confidence(source, target)
        return min(1.0, pressure)

    def predicted_neutral_contest_margin(
        self,
        state: GameState,
        source: Planet,
        target: Planet,
        our_ships: int,
        our_eta: float,
        *,
        response_window: float = 2.0,
    ) -> float:
        """Estimate extra ships needed when an opponent likely races a neutral.

        This predicts immediate enemy launches from their current planets. It
        accounts for whether the enemy would land before us, in the same
        arrival turn, or shortly after us. The return value is intentionally an
        expected margin, not a full worst-case reserve.
        """

        if target.owner != -1 or our_ships <= target.ships:
            return 0.0

        our_turn = _arrival_turn(our_eta)
        margin = 0.0
        for enemy_source in state.enemy_planets:
            if enemy_source.owner == target.owner:
                continue
            predicted = self._predicted_target_for_source(state, enemy_source)
            if predicted is None or predicted.id != target.id:
                continue
            enemy_ships = _opponent_expected_launch_ships(self.player_stats(enemy_source.owner), target, enemy_source.ships)
            if enemy_ships <= target.ships:
                continue
            if safe_intercept_angle(enemy_source, target, enemy_ships, state.angular_velocity) is None:
                continue
            enemy_eta = distance(enemy_source.position, target.position) / max(0.1, fleet_speed(enemy_ships))
            if enemy_eta > our_eta + response_window:
                continue

            enemy_turn = _arrival_turn(enemy_eta)
            needed = _neutral_contest_margin(target, our_ships, enemy_ships, our_turn, enemy_turn)
            if needed <= 0:
                continue
            confidence = _contest_confidence(state, self, enemy_source, target, enemy_eta, our_eta, response_window)
            margin += needed * confidence
        return margin

    def _predicted_target_for_source(self, state: GameState, source: Planet) -> Planet | None:
        targets = [planet for planet in state.planets if planet.owner != source.owner and planet.id != source.id]
        legal_targets = [target for target in targets if _opponent_ships_required(target) <= source.ships]
        if not legal_targets:
            return None
        return max(legal_targets, key=lambda target: (_opponent_edge_score(state, self, source, target), -target.id))

    def history_features(self, state: GameState) -> list[float]:
        launches = self.total_enemy_launches()
        ships = sum(profile.ships_launched for profile in self.profiles.values())
        toward_me = sum(profile.launches_toward_me for profile in self.profiles.values())
        toward_neutral = sum(profile.launches_toward_neutral for profile in self.profiles.values())
        toward_own = sum(profile.launches_toward_own for profile in self.profiles.values())
        avg_size = ships / launches if launches else 0.0
        max_pressure = max((self.pressure_on_planet(p.id) for p in state.my_planets), default=0.0)
        enemy_fleets = [f for f in state.fleets if f.owner not in (-1, state.player)]
        my_fleets = [f for f in state.fleets if f.owner == state.player]
        enemy_prod = sum(p.production for p in state.enemy_planets)
        my_prod = sum(p.production for p in state.my_planets)
        dominant_archetype = self.dominant_archetype(state)
        return [
            min(1.0, launches / 50.0),
            min(1.0, ships / 500.0),
            toward_me / launches if launches else 0.0,
            toward_neutral / launches if launches else 0.0,
            min(1.0, avg_size / 100.0),
            min(1.0, max_pressure / 100.0),
            min(1.0, len(enemy_fleets) / 50.0),
            min(1.0, len(my_fleets) / 50.0),
            min(1.0, enemy_prod / 50.0),
            min(1.0, my_prod / 50.0),
            toward_own / launches if launches else 0.0,
        ] + [1.0 if dominant_archetype == archetype else 0.0 for archetype in ARCHETYPE_FEATURE_ORDER]


def _opponent_edge_score(state: GameState, profiler: OpponentProfiler, source: Planet, target: Planet) -> float:
    profile = profiler.player_stats(source.owner)
    expansion = profile.expansion_rate if profile.launches else 0.55
    aggression = profile.aggression_rate if profile.launches else 0.20
    if target.owner == -1:
        owner_weight = 0.80 + 0.70 * expansion
    elif target.owner == state.player:
        owner_weight = 0.65 + 0.90 * aggression
    else:
        owner_weight = 0.55
    static_bonus = 1.15 if not target.is_orbiting else 1.0
    repeat_bonus = 1.0 + min(0.35, profile.target_counts.get(target.id, 0) * 0.07)
    cost = _opponent_ships_required(target) + distance(source.position, target.position)
    return owner_weight * static_bonus * repeat_bonus * target.production / max(1.0, cost)


def _edge_confidence(source: Planet, target: Planet) -> float:
    cost = _opponent_ships_required(target) + distance(source.position, target.position)
    return min(1.0, max(0.0, target.production * 18.0 / max(1.0, cost)))


def _opponent_ships_required(target: Planet) -> int:
    if target.owner == -1:
        return max(1, int(target.ships) + 1)
    return ships_required(target)


def _opponent_expected_launch_ships(profile: PlayerProfile, target: Planet, available: int) -> int:
    required = _opponent_ships_required(target)
    if available < required:
        return 0
    expected = required
    if profile.launches and profile.average_launch_size > required + 2.0 and profile.neutral_capture_sized_rate < 0.75:
        expected = int(round(profile.average_launch_size))
    return max(required, min(int(available), expected))


def _arrival_turn(eta: float) -> int:
    return max(1, int(math.ceil(max(0.0, eta) - 1e-9)))


def _neutral_contest_margin(
    target: Planet,
    our_ships: int,
    enemy_ships: int,
    our_turn: int,
    enemy_turn: int,
) -> int:
    if enemy_turn == our_turn:
        return max(0, int(target.ships) + enemy_ships + 1 - our_ships)
    if enemy_turn < our_turn:
        enemy_garrison = max(0, enemy_ships - int(target.ships))
        produced = max(0, our_turn - enemy_turn) * int(target.production)
        return max(0, enemy_garrison + produced + 1 - our_ships)

    our_garrison = max(0, our_ships - int(target.ships))
    produced = max(0, enemy_turn - our_turn) * int(target.production)
    return max(0, enemy_ships + 1 - (our_garrison + produced))


def _contest_confidence(
    state: GameState,
    profiler: OpponentProfiler,
    source: Planet,
    target: Planet,
    enemy_eta: float,
    our_eta: float,
    response_window: float,
) -> float:
    profile = profiler.player_stats(source.owner)
    if profile.launches:
        expansion = profile.expansion_rate
        fast_exact = profile.neutral_capture_sized_rate
        profile_weight = 0.45 + 0.35 * expansion + 0.20 * fast_exact
    else:
        profile_weight = 0.55 if state.step <= 35 else 0.35
    timing = 1.0
    if enemy_eta > our_eta:
        timing = max(0.0, 1.0 - (enemy_eta - our_eta) / max(0.1, response_window)) * 0.7
    return min(0.95, _edge_confidence(source, target) * profile_weight * timing)


@dataclass
class AgentMemory:
    game_key: tuple | None = None
    last_step: int | None = None
    previous_state: GameState | None = None
    seen_fleet_ids: set[int] = field(default_factory=set)
    profiler: OpponentProfiler = field(default_factory=lambda: OpponentProfiler(player=0))
    policy_override: str | None = None

    def update(self, state: GameState) -> "AgentMemory":
        key = _game_key(state)
        if self._should_reset(state, key):
            self._reset(state, key)
            return self

        for fleet in state.fleets:
            if fleet.id in self.seen_fleet_ids:
                continue
            self.seen_fleet_ids.add(fleet.id)
            self.profiler.observe_new_enemy_fleet(state, fleet)

        self.previous_state = state
        self.last_step = state.step
        return self

    def history_features(self, state: GameState) -> list[float]:
        return self.profiler.history_features(state)

    def _should_reset(self, state: GameState, key: tuple) -> bool:
        if self.game_key is None or self.game_key != key:
            return True
        return self.last_step is not None and state.step <= self.last_step

    def _reset(self, state: GameState, key: tuple) -> None:
        self.game_key = key
        self.last_step = state.step
        self.previous_state = state
        self.seen_fleet_ids = {fleet.id for fleet in state.fleets}
        self.profiler = OpponentProfiler(player=state.player)
        self.policy_override = None


@dataclass
class MemoryBank:
    memories: dict[int, AgentMemory] = field(default_factory=dict)

    def infer_missing_step(self, state: GameState) -> GameState:
        memory = self.memories.get(state.player)
        if memory is None or memory.game_key != _game_key(state) or memory.last_step is None:
            return state
        return replace(state, step=memory.last_step + 1)

    def update(self, state: GameState) -> AgentMemory:
        memory = self.memories.setdefault(state.player, AgentMemory())
        return memory.update(state)


def _game_key(state: GameState) -> tuple:
    initial = state.initial_planets or state.planets
    planet_signature = tuple(
        (p.id, p.owner, round(p.x, 2), round(p.y, 2), round(p.radius, 2), p.production)
        for p in initial
        if p.id not in state.comet_planet_ids
    )
    return (state.player, round(state.angular_velocity, 5), planet_signature)
