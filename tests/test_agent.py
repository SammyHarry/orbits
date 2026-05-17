import math
import unittest

from orbit_wars_bot.agent import agent, agent_with_scorer
from orbit_wars_bot.game import CENTER, angle_reaches_target, parse_observation, segment_intersects_circle
from orbit_wars_bot.memory import MemoryBank


class AgentTests(unittest.TestCase):
    def test_agent_returns_legal_capture_move_for_near_neutral(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 50, 1],
                [2, -1, 30.0, 30.0, 1.7, 12, 3],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(len(moves), 1)
        from_id, angle, ships = moves[0]
        self.assertEqual(from_id, 1)
        state = parse_observation(obs)
        self.assertTrue(angle_reaches_target(state.planets_by_id[1], state.planets_by_id[2], angle))
        self.assertEqual(ships, 20)

    def test_agent_avoids_direct_sun_crossing_angle_when_possible(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 20.0, 50.0, 1.0, 80, 1],
                [2, -1, 80.0, 50.0, 1.0, 10, 4],
                [3, -1, 20.0, 65.0, 1.0, 12, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)
        state = parse_observation(obs)
        source = state.planets_by_id[moves[0][0]]
        angle = moves[0][1]
        end = (source.x + math.cos(angle) * 100.0, source.y + math.sin(angle) * 100.0)

        self.assertFalse(segment_intersects_circle((source.x, source.y), end, CENTER, 10.0))

    def test_agent_keeps_early_local_reserve(self):
        obs = {
            "player": 0,
            "step": 10,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 25, 1],
                [2, -1, 20.0, 10.0, 1.0, 10, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(moves, [])

    def test_agent_keeps_small_neutral_experiment_disabled_by_default(self):
        obs = {
            "player": 0,
            "step": 5,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 24, 3],
                [2, -1, 18.0, 10.0, 1.0, 3, 1],
                [3, -1, 80.0, 80.0, 2.6, 30, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(moves, [])

    def test_agent_uses_early_tempo_expansion_before_static_half(self):
        obs = {
            "player": 0,
            "step": 18,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 30, 1],
                [2, -1, 25.0, 95.0, 1.0, 10, 2],
                [3, 1, 90.0, 5.0, 1.0, 30, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 1],
                [3, 1, 90.0, 5.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(moves, [[1, 0.0, 12]])

    def test_agent_waits_during_static_half_expansion_cooldown(self):
        obs = {
            "player": 0,
            "step": 17,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 39, 1],
                [2, -1, 80.0, 90.0, 1.0, 5, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(moves, [])

    def test_agent_uses_static_half_expansion_mission(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 60, 1],
                [2, -1, 80.0, 90.0, 1.0, 10, 1],
                [3, -1, 20.0, 20.0, 1.0, 10, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi)
        self.assertEqual(moves[0][2], 30)

    def test_agent_uses_selective_static_value_target_in_2p(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 1],
                [2, -1, 80.0, 90.0, 1.0, 5, 1],
                [3, -1, 70.0, 95.0, 2.6, 5, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = agent(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(5.0, -20.0))
        self.assertEqual(moves[0][2], 35)

    def test_agent_infers_missing_step_for_nonzero_player_observations(self):
        base_obs = {
            "player": 1,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 1],
                [2, 1, 10.0, 10.0, 1.0, 10, 1],
                [3, -1, 20.0, 10.0, 1.0, 5, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 1],
                [2, 1, 10.0, 10.0, 1.0, 10, 1],
                [3, -1, 20.0, 10.0, 1.0, 5, 2],
            ],
            "angular_velocity": 0.0,
        }
        memory_bank = MemoryBank()

        agent_with_scorer(base_obs, scorer=None, sequence_predictor=None, memory_bank=memory_bank)
        agent_with_scorer(base_obs, scorer=None, sequence_predictor=None, memory_bank=memory_bank)

        self.assertEqual(memory_bank.memories[1].last_step, 1)


if __name__ == "__main__":
    unittest.main()
