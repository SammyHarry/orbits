import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.graph_features import CANDIDATE_FEATURE_COUNT
from orbit_wars_bot.graph_snapshot import build_graph_snapshot, graph_edge_examples_from_observations


class GraphSnapshotTests(unittest.TestCase):
    def test_build_graph_snapshot_creates_nodes_and_action_edges(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 35.0, 50.0, 1.0, 60, 1],
                    [2, -1, 35.0, 65.0, 2.6, 10, 5],
                    [3, 0, 20.0, 50.0, 1.0, 30, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        snapshot = build_graph_snapshot(state, candidate_count=3)

        self.assertEqual(len(snapshot.nodes), 3)
        self.assertEqual(snapshot.nodes[0].planet_id, 1)
        self.assertTrue(snapshot.action_edges)
        self.assertEqual(snapshot.action_edges[0].source_id, 1)
        self.assertEqual(snapshot.action_edges[0].target_id, 2)
        self.assertGreater(len(snapshot.action_edges[0].features), CANDIDATE_FEATURE_COUNT)

    def test_graph_snapshot_marks_owned_target_invalid(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 35.0, 50.0, 1.0, 60, 1],
                    [2, 0, 35.0, 65.0, 1.0, 10, 1],
                    [3, -1, 20.0, 50.0, 1.0, 10, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        snapshot = build_graph_snapshot(state, candidate_count=3)
        by_target = {edge.target_id: edge for edge in snapshot.action_edges if edge.source_id == 1}

        self.assertFalse(by_target[2].is_valid)
        self.assertTrue(by_target[3].is_valid)

    def test_graph_edge_examples_use_augmented_candidate_rows(self):
        observations = [
            {
                "player": 0,
                "planets": [
                    [1, 0, 35.0, 50.0, 1.0, 60, 1],
                    [2, -1, 35.0, 65.0, 2.6, 10, 5],
                    [3, -1, 20.0, 50.0, 1.0, 10, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        ]

        examples = graph_edge_examples_from_observations(observations, candidate_count=4)

        self.assertEqual(len(examples), 1)
        self.assertEqual(len(examples[0].candidate_features), 4)
        self.assertGreater(len(examples[0].candidate_features[1]), CANDIDATE_FEATURE_COUNT)


if __name__ == "__main__":
    unittest.main()
