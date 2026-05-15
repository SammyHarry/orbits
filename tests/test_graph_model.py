import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.graph_features import build_decision_contexts
from orbit_wars_bot.graph_model import LinearGraphScorer


class GraphModelTests(unittest.TestCase):
    def test_linear_scorer_ranks_candidates_from_feature_weights(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                    [3, -1, 30.0, 10.0, 2.6, 10, 5],
                ],
                "fleets": [],
            }
        )
        context = build_decision_contexts(state, candidate_count=4)[0]
        # Candidate feature index 10 is target production normalized by 5.
        scorer = LinearGraphScorer(candidate_weights={10: 10.0})

        best = scorer.best_candidate_index(context)

        self.assertEqual(context.candidates[best].target.id, 3)


if __name__ == "__main__":
    unittest.main()
