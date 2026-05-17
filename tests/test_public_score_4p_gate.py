import math
import unittest

from orbit_wars_bot.agent import (
    _public_heuristic_exact_fanout_4p_opening_map,
    _public_heuristic_exact_fanout_moves,
    _public_score_4p_opening_map,
)
from orbit_wars_bot.game import first_planet_hit_on_ray, parse_observation


def _obs(planets, initial_planets=None, step=0, player=0):
    return {
        "player": player,
        "step": step,
        "planets": planets,
        "fleets": [],
        "initial_planets": initial_planets if initial_planets is not None else planets,
        "angular_velocity": 0.03,
    }


class PublicScore4pGateTests(unittest.TestCase):
    def test_gate_matches_sparse_prod4_fanout_map_with_neutral_initial_owners(self):
        planets = [
            [4, 0, 97.2, 64.9, 2.4, 10, 4],
            [5, 1, 35.1, 97.2, 2.4, 10, 4],
            [6, 2, 64.9, 2.8, 2.4, 10, 4],
            [7, 3, 2.8, 35.1, 2.4, 10, 4],
            [0, -1, 89.3, 89.2, 2.1, 5, 3],
            [10, -1, 97.6, 34.8, 2.1, 9, 3],
            [16, -1, 66.4, 83.9, 2.1, 9, 3],
            [18, -1, 83.9, 33.6, 2.1, 9, 3],
            [12, -1, 69.6, 71.5, 2.4, 22, 4],
            [14, -1, 71.5, 30.4, 2.4, 22, 4],
            [1, -1, 10.8, 89.3, 2.1, 5, 3],
            [2, -1, 89.2, 10.7, 2.1, 5, 3],
            [3, -1, 10.7, 10.8, 2.1, 5, 3],
            [8, -1, 65.2, 97.6, 2.1, 9, 3],
            [9, -1, 2.4, 65.2, 2.1, 9, 3],
            [11, -1, 34.8, 2.4, 2.1, 9, 3],
            [13, -1, 28.5, 69.6, 2.4, 22, 4],
            [15, -1, 30.4, 28.5, 2.4, 22, 4],
            [17, -1, 16.1, 66.4, 2.1, 9, 3],
            [19, -1, 33.6, 16.1, 2.1, 9, 3],
        ]
        initial = [[p[0], -1, *p[2:]] for p in planets]

        self.assertTrue(_public_score_4p_opening_map(parse_observation(_obs(planets, initial))))

    def test_gate_rejects_sparse_prod4_map_without_cheap_or_reachable_value_targets(self):
        planets = [
            [0, -1, 97.51885263746107, 63.363958509183874, 2.386294361119891, 70, 4],
            [1, -1, 36.636041490816126, 97.51885263746107, 2.386294361119891, 70, 4],
            [2, -1, 63.363958509183874, 2.481147362538934, 2.386294361119891, 70, 4],
            [3, -1, 2.481147362538934, 36.636041490816126, 2.386294361119891, 70, 4],
            [4, -1, 85.71778002959924, 86.15792102375835, 1.6931471805599454, 75, 2],
            [5, -1, 13.842078976241652, 85.71778002959924, 1.6931471805599454, 75, 2],
            [6, -1, 86.15792102375835, 14.28221997040076, 1.6931471805599454, 75, 2],
            [7, -1, 14.28221997040076, 13.842078976241652, 1.6931471805599454, 75, 2],
            [8, -1, 59.49499802626704, 98.09027139942305, 1.6931471805599454, 21, 2],
            [9, -1, 1.9097286005769547, 59.49499802626704, 1.6931471805599454, 21, 2],
            [10, -1, 98.09027139942305, 40.50500197373296, 1.6931471805599454, 21, 2],
            [11, -1, 40.50500197373296, 1.9097286005769547, 1.6931471805599454, 21, 2],
            [12, 0, 66.10152461567029, 69.44565811892207, 2.386294361119891, 10, 4],
            [13, 1, 30.55434188107793, 66.10152461567029, 2.386294361119891, 10, 4],
            [14, 2, 69.44565811892207, 33.898475384329714, 2.386294361119891, 10, 4],
            [15, 3, 33.898475384329714, 30.55434188107793, 2.386294361119891, 10, 4],
            [16, -1, 85.65990625326894, 65.7041936217825, 1.0, 8, 1],
            [17, -1, 34.295806378217506, 85.65990625326894, 1.0, 8, 1],
            [18, -1, 65.7041936217825, 14.340093746731057, 1.0, 8, 1],
            [19, -1, 14.340093746731057, 34.295806378217506, 1.0, 8, 1],
            [20, -1, 71.59848123784754, 79.47825189850005, 1.0, 29, 1],
            [21, -1, 20.521748101499952, 71.59848123784754, 1.0, 29, 1],
            [22, -1, 79.47825189850005, 28.401518762152463, 1.0, 29, 1],
            [23, -1, 28.401518762152463, 20.521748101499952, 1.0, 29, 1],
        ]
        initial = [
            [planet_id, -1, x, y, radius, 29 if planet_id in (12, 13, 14, 15) else ships, production]
            for planet_id, _owner, x, y, radius, ships, production in planets
        ]

        self.assertFalse(_public_score_4p_opening_map(parse_observation(_obs(planets, initial, player=2))))

    def test_gate_rejects_dynamic_midgame_switch_after_extra_planet(self):
        planets = [
            [0, 0, 95.8, 82.4, 2.4, 10, 4],
            [3, 1, 4.2, 17.6, 2.4, 10, 4],
            [6, 2, 97.6, 34.4, 2.4, 10, 4],
            [9, 3, 65.6, 2.4, 2.4, 10, 4],
            [20, 0, 68.3, 83.1, 2.1, 5, 3],
            [28, -1, 93.9, 93.1, 1.0, 24, 1],
            [8, -1, 85.8, 87.4, 1.0, 51, 1],
            [4, -1, 65.6, 97.6, 2.4, 23, 4],
            [12, -1, 78.9, 65.5, 1.0, 29, 1],
            [16, -1, 71.4, 72.5, 1.0, 13, 1],
            [24, -1, 77.3, 92.3, 1.7, 26, 2],
            [1, -1, 4.2, 82.4, 2.4, 23, 4],
            [2, -1, 34.4, 97.6, 2.4, 23, 4],
            [5, -1, 17.6, 95.8, 1.0, 24, 1],
            [7, -1, 2.4, 65.6, 2.4, 23, 4],
            [10, -1, 97.6, 34.4, 2.4, 23, 4],
            [11, -1, 65.6, 2.4, 2.4, 23, 4],
            [13, -1, 21.1, 65.5, 1.0, 29, 1],
            [14, -1, 28.6, 72.5, 1.0, 13, 1],
            [15, -1, 22.7, 92.3, 1.7, 26, 2],
        ]
        initial = [[p[0], -1, *p[2:]] for p in planets]

        self.assertFalse(_public_score_4p_opening_map(parse_observation(_obs(planets, initial, step=25))))

    def test_low_production_dense_frontier_uses_exact_fanout_not_public_score(self):
        planets = [
            [28, 0, 75.5, 71.9, 1.0, 10, 1],
            [29, 1, 28.1, 75.5, 1.0, 10, 1],
            [30, 2, 71.9, 24.5, 1.0, 10, 1],
            [31, 3, 24.5, 28.1, 1.0, 10, 1],
            [12, -1, 66.7, 78.0, 1.7, 7, 2],
            [24, -1, 83.9, 65.1, 1.7, 12, 2],
            [20, -1, 83.7, 84.5, 2.4, 16, 4],
            [0, -1, 97.8, 71.9, 2.1, 21, 3],
            [8, -1, 68.5, 94.5, 2.1, 62, 3],
            [4, -1, 79.7, 95.9, 2.1, 43, 3],
            [16, -1, 93.2, 92.7, 1.7, 9, 2],
            [14, -1, 78.0, 33.3, 1.7, 7, 2],
            [25, -1, 34.9, 83.9, 1.7, 12, 2],
            [10, -1, 94.5, 31.5, 2.1, 62, 3],
            [1, -1, 28.1, 97.8, 2.1, 21, 3],
            [2, -1, 15.5, 83.7, 2.4, 16, 4],
            [3, -1, 4.1, 79.7, 2.1, 43, 3],
            [5, -1, 5.5, 68.5, 2.1, 62, 3],
            [6, -1, 16.1, 34.9, 1.7, 12, 2],
            [7, -1, 31.5, 5.5, 2.1, 62, 3],
        ]
        initial = [[p[0], -1, *p[2:]] for p in planets]
        state = parse_observation(_obs(planets, initial))

        self.assertFalse(_public_score_4p_opening_map(state))
        self.assertTrue(_public_heuristic_exact_fanout_4p_opening_map(state))

    def test_low_production_close_static_prize_gets_exact_overlay(self):
        planets = [
            [1, 0, 70.0, 72.0, 1.0, 13, 1],
            [2, 1, 25.0, 72.0, 1.0, 10, 1],
            [3, 2, 72.0, 25.0, 1.0, 10, 1],
            [4, 3, 25.0, 25.0, 1.0, 10, 1],
            [5, -1, 80.0, 90.0, 2.4, 12, 4],
            [6, -1, 82.0, 82.0, 1.0, 17, 1],
            [7, -1, 64.0, 82.0, 1.0, 21, 2],
            [8, -1, 90.0, 70.0, 1.7, 44, 4],
            [9, -1, 92.0, 30.0, 2.1, 8, 3],
            [10, -1, 70.0, 92.0, 1.7, 20, 3],
            [11, -1, 55.0, 95.0, 1.0, 29, 1],
            [12, -1, 20.0, 90.0, 1.0, 17, 1],
            [13, -1, 10.0, 70.0, 1.7, 30, 2],
            [14, -1, 10.0, 35.0, 2.4, 23, 4],
            [15, -1, 28.0, 10.0, 1.0, 20, 1],
            [16, -1, 50.0, 8.0, 2.1, 9, 3],
            [17, -1, 74.0, 12.0, 1.7, 18, 2],
            [18, -1, 95.0, 50.0, 1.0, 26, 1],
            [19, -1, 40.0, 96.0, 2.1, 35, 3],
            [20, -1, 96.0, 40.0, 1.0, 14, 1],
        ]
        initial = [[p[0], -1, *p[2:]] for p in planets]
        state = parse_observation(_obs(planets, initial, step=12))

        self.assertTrue(_public_heuristic_exact_fanout_4p_opening_map(state))
        moves = _public_heuristic_exact_fanout_moves(state, [])

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 13)
        source = state.planets_by_id[1]
        hit = first_planet_hit_on_ray(state, source, float(moves[0][1]))
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].id, 5)
        self.assertTrue(math.isfinite(float(moves[0][1])))

    def test_high_production_source_grabs_cheap_static_prize(self):
        planets = [
            [1, 0, 70.0, 72.0, 1.0, 20, 5],
            [2, 1, 25.0, 72.0, 1.0, 10, 5],
            [3, 2, 72.0, 25.0, 1.0, 10, 5],
            [4, 3, 25.0, 25.0, 1.0, 10, 5],
            [5, -1, 86.0, 86.0, 2.4, 10, 5],
            [6, -1, 88.0, 78.0, 1.0, 19, 1],
            [7, -1, 62.0, 84.0, 1.0, 21, 2],
            [8, -1, 90.0, 70.0, 1.7, 44, 4],
            [9, -1, 92.0, 30.0, 2.1, 8, 3],
            [10, -1, 70.0, 92.0, 1.7, 20, 3],
            [11, -1, 55.0, 95.0, 1.0, 29, 1],
            [12, -1, 20.0, 90.0, 1.0, 17, 1],
            [13, -1, 10.0, 70.0, 1.7, 30, 2],
            [14, -1, 10.0, 35.0, 2.4, 23, 4],
            [15, -1, 28.0, 10.0, 1.0, 20, 1],
            [16, -1, 50.0, 8.0, 2.1, 9, 3],
            [17, -1, 74.0, 12.0, 1.7, 18, 2],
            [18, -1, 95.0, 50.0, 1.0, 26, 1],
            [19, -1, 40.0, 96.0, 2.1, 35, 3],
            [20, -1, 96.0, 40.0, 1.0, 14, 1],
        ]
        initial = [[p[0], -1, *p[2:]] for p in planets]
        state = parse_observation(_obs(planets, initial, step=2))

        self.assertTrue(_public_heuristic_exact_fanout_4p_opening_map(state))
        moves = _public_heuristic_exact_fanout_moves(state, [])

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 11)
        hit = first_planet_hit_on_ray(state, state.planets_by_id[1], float(moves[0][1]))
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].id, 5)


if __name__ == "__main__":
    unittest.main()
