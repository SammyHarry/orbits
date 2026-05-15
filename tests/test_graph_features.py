import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.graph_features import build_decision_contexts


class GraphFeatureTests(unittest.TestCase):
    def test_builds_candidate_edges_with_noop_first(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 1],
                    [2, -1, 20.0, 10.0, 1.7, 12, 3],
                    [3, 1, 90.0, 90.0, 1.0, 25, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        contexts = build_decision_contexts(state, candidate_count=4)

        self.assertEqual(len(contexts), 1)
        ctx = contexts[0]
        self.assertEqual(ctx.source.id, 1)
        self.assertIsNone(ctx.candidates[0].target)
        self.assertEqual(ctx.candidates[1].target.id, 2)
        self.assertGreater(len(ctx.self_features), 5)
        self.assertEqual(len(ctx.candidates), 4)
        self.assertEqual(len(ctx.candidates[1].features), len(ctx.candidates[2].features))

    def test_flags_candidate_when_direct_path_hits_sun(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 20.0, 50.0, 1.0, 60, 1],
                    [2, -1, 80.0, 50.0, 1.0, 10, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        contexts = build_decision_contexts(state, candidate_count=2)

        self.assertTrue(contexts[0].candidates[1].direct_path_hits_sun)


if __name__ == "__main__":
    unittest.main()
