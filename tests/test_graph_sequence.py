import tempfile
import unittest
from pathlib import Path

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.graph_features import build_decision_contexts
from orbit_wars_bot.graph_sequence import (
    GraphSequencePredictor,
    SequenceTrainingExample,
    train_sequence_perceptron,
)


class GraphSequenceTests(unittest.TestCase):
    def test_sequence_predictor_round_trips_json_and_scores_history_features(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 100, 1],
                    [2, -1, 20.0, 10.0, 1.0, 10, 1],
                ],
                "fleets": [],
            }
        )
        context = build_decision_contexts(state, candidate_count=2)[0]
        predictor = GraphSequencePredictor(history_weights={0: 2.0}, candidate_weights={1: 1.0})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            predictor.to_json(path)
            loaded = GraphSequencePredictor.from_json(path)

        scores = loaded.score_context(context, history_features=[0.5])

        self.assertEqual(len(scores), 2)
        self.assertGreater(scores[1], scores[0])

    def test_sequence_predictor_uses_history_candidate_interactions(self):
        predictor = GraphSequencePredictor(interaction_weights={"0:1": 2.0})

        scores = predictor.score_features([1.0], [[1.0, 0.0], [0.0, 1.0]])

        self.assertLess(scores[0], scores[1])

    def test_sequence_perceptron_learns_candidate_and_history_weights(self):
        examples = [
            SequenceTrainingExample(history_features=[1.0], candidate_features=[[0.0, 0.0], [0.0, 1.0]], label_index=1),
            SequenceTrainingExample(history_features=[0.8], candidate_features=[[0.0, 0.1], [0.0, 0.9]], label_index=1),
        ]

        predictor = train_sequence_perceptron(examples, epochs=6, learning_rate=1.0)
        scores = predictor.score_features([1.0], [[0.0, 0.0], [0.0, 1.0]])

        self.assertEqual(max(range(len(scores)), key=lambda idx: scores[idx]), 1)
        self.assertGreater(predictor.candidate_weights[1], 0.0)

    def test_sequence_perceptron_learns_history_conditioned_preference(self):
        examples = [
            SequenceTrainingExample(history_features=[1.0], candidate_features=[[1.0, 0.0], [0.0, 1.0]], label_index=0),
            SequenceTrainingExample(history_features=[0.0], candidate_features=[[1.0, 0.0], [0.0, 1.0]], label_index=1),
        ]

        predictor = train_sequence_perceptron(examples, epochs=8, learning_rate=1.0)

        self.assertEqual(max(range(2), key=lambda idx: predictor.score_features([1.0], [[1.0, 0.0], [0.0, 1.0]])[idx]), 0)
        self.assertEqual(max(range(2), key=lambda idx: predictor.score_features([0.0], [[1.0, 0.0], [0.0, 1.0]])[idx]), 1)


if __name__ == "__main__":
    unittest.main()
