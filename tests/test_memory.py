import math
import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.memory import (
    ARCHETYPE_AGGRESSOR,
    ARCHETYPE_FAST_EXACT_CAPTURER,
    ARCHETYPE_FEATURE_ORDER,
    ARCHETYPE_REINFORCEMENT_CONSOLIDATOR,
    AgentMemory,
)


class MemoryTests(unittest.TestCase):
    def test_memory_resets_when_step_rewinds_between_games(self):
        memory = AgentMemory()
        first = parse_observation(
            {
                "player": 0,
                "step": 12,
                "planets": [[1, 0, 10.0, 10.0, 1.0, 40, 1]],
                "fleets": [[99, 1, 20.0, 10.0, math.pi, 2, 15]],
            }
        )
        second = parse_observation(
            {
                "player": 0,
                "step": 1,
                "planets": [[1, 0, 90.0, 90.0, 1.0, 40, 1]],
                "fleets": [],
            }
        )

        memory.update(first)
        memory.update(second)

        self.assertEqual(memory.last_step, 1)
        self.assertEqual(memory.seen_fleet_ids, set())
        self.assertEqual(memory.profiler.total_enemy_launches(), 0)

    def test_memory_does_not_reset_when_comet_enters_initial_planets(self):
        memory = AgentMemory()
        initial = parse_observation(
            {
                "player": 0,
                "step": 48,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "initial_planets": [
                    [1, 0, 10.0, 10.0, 1.0, 10, 1],
                    [2, 1, 30.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        before_comet = parse_observation(
            {
                "player": 0,
                "step": 49,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "initial_planets": [
                    [1, 0, 10.0, 10.0, 1.0, 10, 1],
                    [2, 1, 30.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [[99, 1, 20.0, 10.0, math.pi, 2, 15]],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 50,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                    [100, -1, 50.0, 5.0, 1.0, 1, 1],
                ],
                "initial_planets": [
                    [1, 0, 10.0, 10.0, 1.0, 10, 1],
                    [2, 1, 30.0, 10.0, 1.0, 10, 1],
                    [100, -1, 50.0, 5.0, 1.0, 1, 1],
                ],
                "comet_planet_ids": [100],
                "fleets": [[99, 1, 20.0, 10.0, math.pi, 2, 15]],
                "angular_velocity": 0.0,
            }
        )

        memory.update(initial)
        memory.update(before_comet)
        memory.update(after)

        self.assertEqual(memory.last_step, 50)
        self.assertEqual(memory.profiler.total_enemy_launches(), 1)

    def test_profiler_observes_new_enemy_launches_and_target_pressure(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 1,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "fleets": [],
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 25, 1],
                ],
                "fleets": [[77, 1, 28.9, 10.0, math.pi, 2, 15]],
            }
        )

        memory.update(before)
        memory.update(after)

        self.assertEqual(memory.profiler.total_enemy_launches(), 1)
        self.assertGreater(memory.profiler.pressure_on_planet(1), 0.0)
        self.assertGreater(memory.profiler.player_stats(1).aggression_rate, 0.0)

    def test_profiler_separates_enemy_self_reinforcement_from_attacks(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 10,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                    [3, 1, 45.0, 10.0, 1.0, 12, 3],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 11,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 25, 1],
                    [3, 1, 45.0, 10.0, 1.0, 12, 3],
                ],
                "fleets": [[78, 1, 31.1, 10.0, 0.0, 2, 15]],
                "angular_velocity": 0.0,
            }
        )

        memory.update(before)
        memory.update(after)

        profile = memory.profiler.player_stats(1)
        self.assertGreater(profile.reinforcement_rate, 0.0)
        self.assertEqual(profile.aggression_rate, 0.0)
        self.assertEqual(profile.expansion_rate, 0.0)

    def test_profiler_predicts_likely_enemy_graph_target(self):
        memory = AgentMemory()
        state = parse_observation(
            {
                "player": 0,
                "step": 20,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 90.0, 90.0, 1.0, 70, 3],
                    [3, -1, 75.0, 90.0, 2.6, 8, 5],
                    [4, -1, 20.0, 10.0, 1.0, 8, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        memory.update(state)

        rich_pressure = memory.profiler.predicted_pressure_on_planet(state, 3)
        weak_pressure = memory.profiler.predicted_pressure_on_planet(state, 4)

        self.assertGreater(rich_pressure, 0.0)
        self.assertEqual(weak_pressure, 0.0)

    def test_profiler_predicts_exact_neutral_pressure_below_twenty_ships(self):
        memory = AgentMemory()
        state = parse_observation(
            {
                "player": 0,
                "step": 8,
                "planets": [
                    [1, 0, 10.0, 90.0, 1.0, 40, 1],
                    [2, 1, 80.0, 80.0, 1.0, 8, 1],
                    [3, -1, 70.0, 80.0, 1.0, 5, 5],
                    [4, -1, 20.0, 90.0, 1.0, 5, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        memory.update(state)

        pressure = memory.profiler.predicted_pressure_on_planet(state, 3)

        self.assertGreater(pressure, 0.0)

    def test_profiler_estimates_neutral_race_margin_before_arrival(self):
        memory = AgentMemory()
        state = parse_observation(
            {
                "player": 0,
                "step": 8,
                "planets": [
                    [1, 0, 10.0, 50.0, 1.0, 30, 1],
                    [2, 1, 40.0, 50.0, 1.0, 6, 1],
                    [3, -1, 50.0, 50.0, 1.0, 5, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        memory.update(state)
        source = state.planets_by_id[1]
        target = state.planets_by_id[3]
        our_ships = 6
        our_eta = 40.0 / 2.0

        margin = memory.profiler.predicted_neutral_contest_margin(state, source, target, our_ships, our_eta)

        self.assertGreater(margin, 0.0)

    def test_profiler_classifies_fast_exact_capturer(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 3,
                "planets": [
                    [1, 0, 90.0, 90.0, 1.0, 30, 1],
                    [2, 1, 10.0, 10.0, 1.0, 20, 1],
                    [3, -1, 30.0, 10.0, 1.0, 5, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 4,
                "planets": [
                    [1, 0, 90.0, 90.0, 1.0, 30, 1],
                    [2, 1, 10.0, 10.0, 1.0, 14, 1],
                    [3, -1, 30.0, 10.0, 1.0, 5, 4],
                ],
                "fleets": [[70, 1, 11.0, 10.0, 0.0, 2, 6]],
                "angular_velocity": 0.0,
            }
        )

        memory.update(before)
        memory.update(after)

        profile = memory.profiler.player_stats(1)
        self.assertEqual(profile.archetype(step=after.step), ARCHETYPE_FAST_EXACT_CAPTURER)
        self.assertEqual(memory.profiler.dominant_archetype(after), ARCHETYPE_FAST_EXACT_CAPTURER)
        features = memory.history_features(after)
        fast_exact_index = 11 + ARCHETYPE_FEATURE_ORDER.index(ARCHETYPE_FAST_EXACT_CAPTURER)
        self.assertEqual(features[fast_exact_index], 1.0)

    def test_profiler_counts_productive_orbiting_neutral_launches(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 8,
                "planets": [
                    [1, 0, 80.0, 80.0, 1.0, 30, 1],
                    [2, 1, 20.0, 20.0, 1.0, 20, 1],
                    [3, -1, 40.0, 40.0, 2.6, 5, 5],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 9,
                "planets": [
                    [1, 0, 80.0, 80.0, 1.0, 30, 1],
                    [2, 1, 20.0, 20.0, 1.0, 14, 1],
                    [3, -1, 40.0, 40.0, 2.6, 5, 5],
                ],
                "fleets": [[70, 1, 21.0, 21.0, math.pi / 4, 2, 6]],
                "angular_velocity": 0.0,
            }
        )

        memory.update(before)
        memory.update(after)

        profile = memory.profiler.player_stats(1)
        self.assertEqual(profile.launches_toward_orbiting_neutral, 1)
        self.assertEqual(profile.high_production_neutral_launches, 1)
        self.assertEqual(profile.capture_sized_neutral_launches, 1)

    def test_profiler_classifies_aggressor_after_repeated_attacks(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 9,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 60, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        first = parse_observation(
            {
                "player": 0,
                "step": 10,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 60, 1],
                ],
                "fleets": [[71, 1, 29.0, 10.0, math.pi, 2, 20]],
                "angular_velocity": 0.0,
            }
        )
        second = parse_observation(
            {
                "player": 0,
                "step": 11,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "fleets": [
                    [71, 1, 29.0, 10.0, math.pi, 2, 20],
                    [72, 1, 28.0, 10.0, math.pi, 2, 20],
                ],
                "angular_velocity": 0.0,
            }
        )

        memory.update(before)
        memory.update(first)
        memory.update(second)

        self.assertEqual(memory.profiler.player_stats(1).archetype(step=second.step), ARCHETYPE_AGGRESSOR)

    def test_profiler_classifies_reinforcement_consolidator(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 39,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 80, 1],
                    [3, 1, 45.0, 10.0, 1.0, 10, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )
        first = parse_observation(
            {
                "player": 0,
                "step": 40,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 80, 1],
                    [3, 1, 45.0, 10.0, 1.0, 10, 4],
                ],
                "fleets": [[73, 1, 31.0, 10.0, 0.0, 2, 20]],
                "angular_velocity": 0.0,
            }
        )
        second = parse_observation(
            {
                "player": 0,
                "step": 41,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, 1, 30.0, 10.0, 1.0, 60, 1],
                    [3, 1, 45.0, 10.0, 1.0, 10, 4],
                ],
                "fleets": [
                    [73, 1, 31.0, 10.0, 0.0, 2, 20],
                    [74, 1, 32.0, 10.0, 0.0, 2, 20],
                ],
                "angular_velocity": 0.0,
            }
        )

        memory.update(before)
        memory.update(first)
        memory.update(second)

        self.assertEqual(memory.profiler.player_stats(1).archetype(step=second.step), ARCHETYPE_REINFORCEMENT_CONSOLIDATOR)


if __name__ == "__main__":
    unittest.main()
