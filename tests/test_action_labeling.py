import math
import unittest

from orbit_wars_bot.collection import collect_action_sequence_examples_from_replay


class ActionLabelingTests(unittest.TestCase):
    def test_replay_actions_label_matching_source_candidate(self):
        replay = {
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 10.0, 10.0, 1.0, 50, 1],
                                [2, -1, 20.0, 10.0, 1.0, 10, 1],
                                [3, -1, 10.0, 20.0, 1.0, 10, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 20]],
                    }
                ]
            ]
        }

        examples = collect_action_sequence_examples_from_replay(replay, candidate_count=4)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].label_index, 1)

    def test_replay_missing_source_action_labels_noop(self):
        replay = {
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 10.0, 10.0, 1.0, 50, 1],
                                [2, -1, 20.0, 10.0, 1.0, 10, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                    }
                ]
            ]
        }

        examples = collect_action_sequence_examples_from_replay(replay, candidate_count=3)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].label_index, 0)

    def test_replay_action_angle_can_label_non_nearest_candidate(self):
        replay = {
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 10.0, 10.0, 1.0, 50, 1],
                                [2, -1, 20.0, 10.0, 1.0, 10, 1],
                                [3, -1, 10.0, 30.0, 1.0, 10, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, math.pi / 2.0, 20]],
                    }
                ]
            ]
        }

        examples = collect_action_sequence_examples_from_replay(replay, candidate_count=4)

        self.assertEqual(examples[0].label_index, 2)

    def test_replay_action_collection_can_filter_players(self):
        replay = {
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [[1, 0, 10.0, 10.0, 1.0, 50, 1], [2, -1, 20.0, 10.0, 1.0, 10, 1]],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 20]],
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 1,
                            "planets": [[3, 1, 90.0, 90.0, 1.0, 50, 1], [4, -1, 80.0, 90.0, 1.0, 10, 1]],
                            "fleets": [],
                        },
                        "action": [[3, math.pi, 20]],
                    },
                ]
            ]
        }

        examples = collect_action_sequence_examples_from_replay(replay, candidate_count=3, player_indices={1})

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].label_index, 1)


if __name__ == "__main__":
    unittest.main()
