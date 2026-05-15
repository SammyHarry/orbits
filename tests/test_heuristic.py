import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.graph_features import candidate_features
from orbit_wars_bot.heuristic import launch_has_bad_blocker, score_candidate
from orbit_wars_bot.memory import AgentMemory


class HeuristicTests(unittest.TestCase):
    def test_score_candidate_rejects_orbiting_target_that_moves_off_launch_ray(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 20.0, 20.0, 1.0, 60, 1],
                [2, -1, 60.0, 50.0, 1.0, 5, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.05,
        }
        state = parse_observation(obs)
        source = state.planets_by_id[1]
        target = state.planets_by_id[2]

        score = score_candidate(state, source, candidate_features(state, source, target))

        self.assertLess(score, -1e8)

    def test_score_candidate_allows_static_target_on_safe_ray(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 20.0, 20.0, 1.0, 60, 1],
                [2, -1, 90.0, 20.0, 1.0, 5, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.05,
        }
        state = parse_observation(obs)
        source = state.planets_by_id[1]
        target = state.planets_by_id[2]

        score = score_candidate(state, source, candidate_features(state, source, target))

        self.assertGreater(score, 0.0)

    def test_score_candidate_rejects_uncapturable_intervening_planet(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 90.0, 1.0, 30, 1],
                [2, -1, 40.0, 90.0, 5.0, 60, 1],
                [3, -1, 70.0, 90.0, 1.0, 5, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }
        state = parse_observation(obs)
        source = state.planets_by_id[1]
        target = state.planets_by_id[3]

        score = score_candidate(state, source, candidate_features(state, source, target))

        self.assertLess(score, -1e8)

    def test_bad_blocker_allows_capturable_intervening_planet(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 90.0, 1.0, 80, 1],
                [2, -1, 40.0, 90.0, 5.0, 5, 1],
                [3, -1, 70.0, 90.0, 1.0, 5, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }
        state = parse_observation(obs)

        self.assertFalse(launch_has_bad_blocker(state, state.planets_by_id[1], state.planets_by_id[3], 20))

    def test_score_candidate_discounts_predicted_contested_neutral(self):
        obs = {
            "player": 0,
            "step": 80,
            "planets": [
                [1, 0, 10.0, 90.0, 1.0, 100, 1],
                [2, 1, 90.0, 90.0, 1.0, 100, 3],
                [3, -1, 75.0, 90.0, 2.6, 8, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }
        state = parse_observation(obs)
        source = state.planets_by_id[1]
        target = state.planets_by_id[3]
        candidate = candidate_features(state, source, target)
        memory = AgentMemory()
        memory.update(state)

        plain = score_candidate(state, source, candidate)
        predicted = score_candidate(state, source, candidate, profiler=memory.profiler)

        self.assertGreater(plain, predicted)


if __name__ == "__main__":
    unittest.main()
