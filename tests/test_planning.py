import math
import unittest

from orbit_wars_bot.agent import agent_with_scorer
from orbit_wars_bot.game import first_planet_hit_on_ray, parse_observation
from orbit_wars_bot.memory import MemoryBank
from orbit_wars_bot.planning import CombatForecast, estimate_fleet_destination, keep_needed_for_planet


class PlanningTests(unittest.TestCase):
    def test_estimate_fleet_destination_hits_planet_on_ray(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "fleets": [[77, 1, 28.9, 10.0, math.pi, 2, 15]],
            }
        )

        destination = estimate_fleet_destination(state, state.fleets[0])

        self.assertIsNotNone(destination)
        self.assertEqual(destination.planet.id, 1)

    def test_keep_needed_reserves_ships_against_incoming_enemy(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "fleets": [[77, 1, 28.9, 10.0, math.pi, 2, 25]],
            }
        )

        needed = keep_needed_for_planet(state, state.planets_by_id[1], horizon=20)

        self.assertGreaterEqual(needed.ships, 10)
        self.assertFalse(needed.is_doomed)

    def test_agent_does_not_spend_ships_needed_for_defense(self):
        obs = {
            "player": 0,
            "step": 10,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 30, 1],
                [2, 1, 30.0, 10.0, 1.0, 40, 1],
                [3, -1, 10.0, 20.0, 1.0, 10, 3],
            ],
            "fleets": [[77, 1, 28.9, 10.0, math.pi, 2, 25]],
        }

        moves = agent_with_scorer(obs, scorer=None)

        self.assertEqual(moves, [])

    def test_agent_chooses_affordable_candidate_when_best_target_exceeds_safe_budget(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 35.0, 50.0, 1.0, 100, 1],
                [2, -1, 35.0, 65.0, 2.6, 50, 5],
                [3, -1, 20.0, 50.0, 1.0, 5, 1],
                [4, 1, 80.0, 80.0, 1.0, 50, 1],
            ],
            "fleets": [[77, 1, 35.0, 62.0, -math.pi / 2, 4, 55]],
            "angular_velocity": 0.0,
        }

        moves = agent_with_scorer(obs, scorer=None, sequence_predictor=None)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi)
        self.assertEqual(moves[0][2], 20)

    def test_agent_fallback_does_not_duplicate_same_turn_neutral_capture(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 90, 3],
                [2, 0, 10.0, 20.0, 1.0, 90, 3],
                [3, -1, 20.0, 15.0, 2.6, 5, 5],
                [4, -1, 10.0, 35.0, 2.6, 5, 4],
                [5, 1, 55.0, 55.0, 1.0, 90, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 3],
                [5, 1, 55.0, 55.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = agent_with_scorer(obs, scorer=None, sequence_predictor=None, memory_bank=MemoryBank())
        state = parse_observation(obs)
        target_ids = []
        for source_id, angle, _ships in moves:
            hit = first_planet_hit_on_ray(state, state.planets_by_id[int(source_id)], float(angle))
            if hit is not None:
                target_ids.append(hit[0].id)

        self.assertEqual(len(moves), 2)
        self.assertEqual(set(target_ids), {3, 4})

    def test_forecast_marks_planet_doomed_when_current_garrison_cannot_hold(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 10, 1],
                    [2, 1, 30.0, 10.0, 1.0, 40, 1],
                ],
                "fleets": [[77, 1, 28.9, 10.0, math.pi, 2, 40]],
            }
        )

        needed = CombatForecast(state, horizon=20).keep_needed(state.planets_by_id[1])

        self.assertTrue(needed.is_doomed)
        self.assertEqual(needed.ships, 10)

    def test_capture_sizing_counts_enemy_capture_production_before_arrival(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 5.0, 50.0, 1.0, 100, 1],
                    [2, -1, 50.0, 50.0, 1.0, 10, 3],
                    [3, 1, 45.0, 45.0, 1.0, 20, 1],
                ],
                "fleets": [[77, 1, 45.0, 50.0, 0.0, 3, 15]],
                "angular_velocity": 0.0,
            }
        )

        required = CombatForecast(state, horizon=30).capture_ships_required(
            state.planets_by_id[1],
            state.planets_by_id[2],
            minimum=1,
        )

        self.assertGreater(required, 26)


if __name__ == "__main__":
    unittest.main()
