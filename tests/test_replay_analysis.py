import math
import unittest

from orbit_wars_bot.replay_analysis import (
    first_launch_examples_from_replay,
    opponent_profile_rows_from_replay,
    summarize_replay_policy,
    target_overcommitment_rows_from_replay,
)


class ReplayAnalysisTests(unittest.TestCase):
    def test_summarize_replay_policy_counts_launch_categories_and_timing(self):
        replay = {
            "info": {"TeamNames": ["Me", "Them"]},
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 0,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 0,
                    },
                ],
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 8]],
                        "reward": 0,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 0,
                    },
                ],
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 2,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, 0, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[2, 0.0, 3]],
                        "reward": 1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 2,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, 0, 10.0, 0.0, 1.0, 5, 1],
                                [3, 1, 20.0, 0.0, 1.0, 20, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[3, 3.141592653589793, 9]],
                        "reward": -1,
                    },
                ],
            ],
        }

        rows = summarize_replay_policy(replay, replay_id="episode-x")
        ours = rows[0]

        self.assertEqual(ours.replay_id, "episode-x")
        self.assertEqual(ours.team, "Me")
        self.assertEqual(ours.reward, 1)
        self.assertEqual(ours.first_launch_step, 1)
        self.assertEqual(ours.first_capture_step, 2)
        self.assertEqual(ours.launches, 2)
        self.assertEqual(ours.neutral_launches, 1)
        self.assertEqual(ours.enemy_launches, 1)
        self.assertEqual(ours.first_launch_category, "neutral")
        self.assertEqual(ours.first_launch_ships, 8)
        self.assertEqual(ours.first_launch_target_owner, -1)
        self.assertEqual(ours.first_launch_target_ships, 5)
        self.assertEqual(ours.first_launch_target_production, 1)
        self.assertTrue(ours.first_launch_capture_sized)

    def test_first_launch_examples_from_replay_records_first_step_moves(self):
        replay = {
            "info": {"TeamNames": ["Winner", "Other"]},
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 4],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 0,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 4],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 0,
                    },
                ],
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 4],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 6]],
                        "reward": 1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 20, 1],
                                [2, -1, 10.0, 0.0, 1.0, 5, 4],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": -1,
                    },
                ],
            ],
        }

        rows = first_launch_examples_from_replay(replay, replay_id="episode-y", winner_only=True)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["replay_id"], "episode-y")
        self.assertEqual(rows[0]["team"], "Winner")
        self.assertEqual(rows[0]["step"], 1)
        self.assertEqual(rows[0]["source_id"], 1)
        self.assertEqual(rows[0]["target_id"], 2)
        self.assertEqual(rows[0]["target_category"], "neutral")
        self.assertEqual(rows[0]["target_production"], 4)
        self.assertEqual(rows[0]["ships"], 6)
        self.assertTrue(rows[0]["capture_sized"])
        self.assertIn("map_signature", rows[0])

    def test_target_overcommitment_rows_detect_duplicate_neutral_launches(self):
        replay = {
            "info": {"TeamNames": ["Me", "Them"]},
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 20.0, 5.0, 3.0, 5, 4],
                                [4, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, math.atan2(5.0, 20.0), 6], [2, math.atan2(-5.0, 20.0), 6]],
                        "reward": 1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 20.0, 5.0, 3.0, 5, 4],
                                [4, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": -1,
                    },
                ]
            ],
        }

        rows = target_overcommitment_rows_from_replay(replay, replay_id="episode-z")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["replay_id"], "episode-z")
        self.assertEqual(rows[0]["team"], "Me")
        self.assertEqual(rows[0]["target_id"], 3)
        self.assertEqual(rows[0]["source_count"], 2)
        self.assertEqual(rows[0]["ships_sent"], 12)
        self.assertEqual(rows[0]["capture_required"], 6)
        self.assertEqual(rows[0]["capture_sized_launches"], 2)
        self.assertEqual(rows[0]["has_single_sufficient_launch"], 1)
        self.assertEqual(rows[0]["overfill_ships"], 6)

    def test_opponent_profile_rows_classify_fast_exact_opening(self):
        replay = {
            "info": {"TeamNames": ["Fast", "Slow"]},
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 10.0, 0.0, 1.0, 5, 4],
                                [4, -1, 10.0, 10.0, 1.0, 6, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 10.0, 0.0, 1.0, 5, 4],
                                [4, -1, 10.0, 10.0, 1.0, 6, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": -1,
                    },
                ],
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 10.0, 0.0, 1.0, 5, 4],
                                [4, -1, 10.0, 10.0, 1.0, 6, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 6], [2, 0.0, 7]],
                        "reward": 1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 1,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 30, 1],
                                [2, 0, 0.0, 10.0, 1.0, 30, 1],
                                [3, -1, 10.0, 0.0, 1.0, 5, 4],
                                [4, -1, 10.0, 10.0, 1.0, 6, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": -1,
                    },
                ],
            ],
        }

        rows = opponent_profile_rows_from_replay(replay, replay_id="episode-fast")

        self.assertEqual(rows[0]["archetype"], "fast_exact_capturer")
        self.assertEqual(rows[0]["opening_archetype"], "fast_exact_capturer")
        self.assertEqual(rows[0]["capture_sized_neutral_launches"], 2)
        self.assertEqual(rows[0]["high_production_neutral_launches"], 2)
        self.assertEqual(rows[0]["loss_mode"], "win")

    def test_opponent_profile_rows_label_production_deficit_loss(self):
        def step(step_index):
            planets = [
                [1, 0, 0.0, 0.0, 1.0, 20, 2],
                [2, 1, 20.0, 0.0, 1.0, 20, 8],
            ]
            return [
                {
                    "observation": {"player": 0, "step": step_index, "planets": planets, "fleets": []},
                    "action": [],
                    "reward": -1,
                },
                {
                    "observation": {"player": 1, "step": step_index, "planets": planets, "fleets": []},
                    "action": [],
                    "reward": 1,
                },
            ]

        replay = {"info": {"TeamNames": ["Ours", "Them"]}, "steps": [step(i) for i in range(60)]}

        rows = opponent_profile_rows_from_replay(replay, replay_id="episode-loss")

        self.assertEqual(rows[0]["team"], "Ours")
        self.assertEqual(rows[0]["production_50"], 2)
        self.assertEqual(rows[0]["best_opponent_production_50"], 8)
        self.assertEqual(rows[0]["loss_mode"], "production_deficit_50")

    def test_opponent_profile_rows_classify_soft_neutral_opening(self):
        replay = {
            "info": {"TeamNames": ["Soft", "Other"]},
            "steps": [
                [
                    {
                        "observation": {
                            "player": 0,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 40, 1],
                                [2, 0, 0.0, 10.0, 1.0, 40, 1],
                                [3, -1, 20.0, 0.0, 1.0, 30, 4],
                                [4, -1, 20.0, 10.0, 1.0, 30, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [[1, 0.0, 12], [2, 0.0, 12]],
                        "reward": -1,
                    },
                    {
                        "observation": {
                            "player": 1,
                            "step": 0,
                            "planets": [
                                [1, 0, 0.0, 0.0, 1.0, 40, 1],
                                [2, 0, 0.0, 10.0, 1.0, 40, 1],
                                [3, -1, 20.0, 0.0, 1.0, 30, 4],
                                [4, -1, 20.0, 10.0, 1.0, 30, 4],
                                [5, 1, 80.0, 80.0, 1.0, 30, 1],
                            ],
                            "fleets": [],
                        },
                        "action": [],
                        "reward": 1,
                    },
                ]
            ],
        }

        rows = opponent_profile_rows_from_replay(replay, replay_id="episode-soft")

        self.assertEqual(rows[0]["opening_archetype"], "soft_neutral_expander")


if __name__ == "__main__":
    unittest.main()
