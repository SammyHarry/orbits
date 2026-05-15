import unittest

from orbit_wars_bot.agent import agent_with_scorer
from orbit_wars_bot.graph_model import LinearGraphScorer


class LearnedPolicyTests(unittest.TestCase):
    def test_agent_with_scorer_prefers_scorer_ranked_candidate(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 80.0, 80.0, 1.0, 100, 1],
                [2, -1, 70.0, 80.0, 1.0, 10, 1],
                [3, -1, 80.0, 70.0, 2.6, 10, 5],
            ],
            "fleets": [],
        }
        scorer = LinearGraphScorer(candidate_weights={10: -10.0})

        moves = agent_with_scorer(obs, scorer=scorer)

        self.assertEqual(len(moves), 1)
        # Negative production weight should choose the lower-production nearest candidate.
        self.assertAlmostEqual(moves[0][1], 3.141592653589793)
        self.assertEqual(moves[0][2], 20)


if __name__ == "__main__":
    unittest.main()
