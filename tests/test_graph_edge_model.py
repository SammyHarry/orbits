import tempfile
import unittest
from pathlib import Path

from orbit_wars_bot.graph_edge_model import LinearGraphEdgeRanker, train_graph_edge_ranker
from orbit_wars_bot.training import TrainingExample


class GraphEdgeModelTests(unittest.TestCase):
    def test_train_graph_edge_ranker_learns_labeled_edge(self):
        examples = [
            TrainingExample(candidate_features=[[0.0, 0.0], [0.0, 1.0]], label_index=1),
            TrainingExample(candidate_features=[[0.0, 1.0], [0.0, 0.0]], label_index=0),
        ]

        ranker = train_graph_edge_ranker(examples, epochs=5, learning_rate=0.5)

        self.assertEqual(ranker.best_index([[0.0, 0.0], [0.0, 1.0]]), 1)

    def test_graph_edge_ranker_round_trips_json(self):
        ranker = LinearGraphEdgeRanker(feature_weights={1: 2.5}, bias=-0.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "edge_ranker.json"
            ranker.to_json(path)
            loaded = LinearGraphEdgeRanker.from_json(path)

        self.assertEqual(loaded.best_index([[0.0, 0.0], [0.0, 1.0]]), 1)


if __name__ == "__main__":
    unittest.main()
