import unittest

from orbit_wars_bot.training import TrainingExample, train_candidate_perceptron


class TrainingTests(unittest.TestCase):
    def test_perceptron_learns_feature_that_separates_label(self):
        examples = [
            TrainingExample(candidate_features=[[0.0, 0.0], [0.0, 1.0], [0.0, 0.2]], label_index=1),
            TrainingExample(candidate_features=[[0.0, 0.1], [0.0, 0.9], [0.0, 0.3]], label_index=1),
        ]

        scorer = train_candidate_perceptron(examples, epochs=8, learning_rate=1.0)
        scores = [sum(row[i] * scorer.candidate_weights.get(i, 0.0) for i in range(len(row))) for row in examples[0].candidate_features]

        self.assertEqual(max(range(len(scores)), key=lambda idx: scores[idx]), 1)
        self.assertGreater(scorer.candidate_weights[1], 0.0)


if __name__ == "__main__":
    unittest.main()
