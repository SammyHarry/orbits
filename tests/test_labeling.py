import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.labeling import examples_from_state


class LabelingTests(unittest.TestCase):
    def test_examples_label_highest_heuristic_candidate(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                    [3, -1, 21.0, 10.0, 2.6, 10, 5],
                ],
                "fleets": [],
            }
        )

        examples = examples_from_state(state, candidate_count=4)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].label_index, 2)
        self.assertEqual(len(examples[0].candidate_features), 4)


if __name__ == "__main__":
    unittest.main()
