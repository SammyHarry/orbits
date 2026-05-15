import unittest

from orbit_wars_bot.collection import collect_examples_from_observations, collect_sequence_examples_from_observations


class CollectionTests(unittest.TestCase):
    def test_collect_examples_from_observations_flattens_owned_planet_decisions(self):
        observations = [
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [],
            },
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, 0, 20.0, 10.0, 1.0, 30, 1],
                    [3, -1, 30.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [],
            },
        ]

        examples = collect_examples_from_observations(observations, candidate_count=4)

        self.assertEqual(len(examples), 3)
        self.assertTrue(all(len(example.candidate_features) == 4 for example in examples))

    def test_collect_sequence_examples_adds_history_features(self):
        observations = [
            {
                "player": 0,
                "step": 1,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [],
            },
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [[5, 1, 30.0, 10.0, 3.14159, 9, 15]],
            },
        ]

        examples = collect_sequence_examples_from_observations(observations, candidate_count=4)

        self.assertEqual(len(examples), 2)
        self.assertTrue(all(example.history_features for example in examples))
        self.assertTrue(any(example.history_features[0] > 0.0 for example in examples))


if __name__ == "__main__":
    unittest.main()
