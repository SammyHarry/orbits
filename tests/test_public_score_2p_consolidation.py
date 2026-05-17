import unittest
import importlib

from orbit_wars_bot.game import first_planet_hit_on_ray, parse_observation
from orbit_wars_bot.memory import MemoryBank

agent_module = importlib.import_module("orbit_wars_bot.agent")


def _midgame_consolidation_obs():
    planets = [
        [1, 0, 55.0, 80.0, 1.0, 8, 4],
        [2, 0, 20.0, 80.0, 1.0, 90, 3],
        [3, 0, 15.0, 65.0, 1.0, 14, 3],
        [4, 0, 12.0, 82.0, 1.0, 14, 3],
        [5, 0, 18.0, 92.0, 1.0, 14, 3],
        [6, 0, 30.0, 70.0, 1.0, 14, 3],
        [7, 0, 28.0, 88.0, 1.0, 14, 3],
        [8, 0, 38.0, 75.0, 1.0, 14, 3],
        [9, 0, 34.0, 95.0, 1.0, 14, 3],
        [10, 0, 8.0, 72.0, 1.0, 14, 3],
        [11, 1, 75.0, 80.0, 1.0, 60, 1],
        [12, 1, 84.0, 76.0, 1.0, 28, 1],
        [13, 1, 88.0, 88.0, 1.0, 28, 1],
        [14, 1, 78.0, 62.0, 1.0, 28, 1],
        [15, 1, 92.0, 70.0, 1.0, 28, 1],
        [16, 1, 90.0, 95.0, 1.0, 28, 1],
        [17, 1, 72.0, 55.0, 1.0, 28, 1],
        [18, 1, 96.0, 82.0, 1.0, 28, 1],
        [19, -1, 45.0, 92.0, 1.0, 20, 2],
        [20, -1, 50.0, 66.0, 1.0, 20, 2],
    ]
    return {
        "player": 0,
        "step": 100,
        "planets": planets,
        "fleets": [],
        "initial_planets": planets,
        "angular_velocity": 0.0,
    }


class PublicScore2pConsolidationTests(unittest.TestCase):
    def test_public_score_override_appends_unused_backline_frontier_supply(self):
        obs = _midgame_consolidation_obs()
        original_public_score = agent_module._public_score_proxy_agent
        agent_module._public_score_proxy_agent = lambda _obs, _config: [[3, 0.0, 5]]
        try:
            moves = agent_module.agent_with_scorer(
                obs,
                scorer=None,
                sequence_predictor=None,
                memory_bank=MemoryBank(),
            )
        finally:
            agent_module._public_score_proxy_agent = original_public_score

        self.assertEqual(len(moves), 2)
        self.assertEqual(moves[0], [3, 0.0, 5])
        self.assertEqual(moves[1][0], 2)
        self.assertGreaterEqual(moves[1][2], 14)

        state = parse_observation(obs)
        hit = first_planet_hit_on_ray(state, state.planets_by_id[2], float(moves[1][1]))
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].id, 1)


if __name__ == "__main__":
    unittest.main()
