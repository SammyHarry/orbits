import unittest

from orbit_wars_bot.benchmark import (
    first_capture_delta_vs_fastest,
    first_planet_gain_step,
    first_planet_gain_steps,
    make_roster,
    player_economy_snapshot,
    summarize_rewards,
    summarize_steps,
)


class BenchmarkTests(unittest.TestCase):
    def test_summarize_rewards_counts_wins_losses_and_draws(self):
        summary = summarize_rewards([1, -1, 0, 1])

        self.assertEqual(summary["games"], 4)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["losses"], 1)
        self.assertEqual(summary["draws"], 1)
        self.assertEqual(summary["win_rate"], 0.5)

    def test_make_roster_repeats_opponent_for_player_count(self):
        roster = make_roster("agent", "opponent", player_count=4)

        self.assertEqual(roster, ["agent", "opponent", "opponent", "opponent"])

    def test_first_planet_gain_step_detects_first_capture(self):
        steps = [
            [{"observation": {"planets": [[1, 0], [2, -1]]}}],
            [{"observation": {"planets": [[1, 0], [2, -1]]}}],
            [{"observation": {"planets": [[1, 0], [2, 0]]}}],
        ]

        self.assertEqual(first_planet_gain_step(steps), 2)

    def test_first_capture_delta_compares_against_fastest_opponent(self):
        steps = [
            [
                {"observation": {"planets": [[1, 0], [2, 1], [3, -1], [4, -1]]}},
                {"observation": {"planets": [[1, 0], [2, 1], [3, -1], [4, -1]]}},
            ],
            [
                {"observation": {"planets": [[1, 0], [2, 1], [3, -1], [4, -1]]}},
                {"observation": {"planets": [[1, 0], [2, 1], [3, 1], [4, -1]]}},
            ],
            [
                {"observation": {"planets": [[1, 0], [2, 1], [3, 1], [4, 0]]}},
                {"observation": {"planets": [[1, 0], [2, 1], [3, 1], [4, 0]]}},
            ],
        ]

        self.assertEqual(first_planet_gain_steps(steps), {0: 2, 1: 1})
        self.assertEqual(first_capture_delta_vs_fastest(steps), 1)

    def test_summarize_steps_ignores_missing_captures_for_average(self):
        summary = summarize_steps([4, None, 8])

        self.assertEqual(summary["count"], 3)
        self.assertAlmostEqual(summary["hit_rate"], 2 / 3)
        self.assertEqual(summary["avg"], 6)

    def test_player_economy_snapshot_counts_owned_production_and_ships(self):
        steps = [
            [
                {
                    "observation": {
                        "planets": [[1, 0, 0, 0, 1, 10, 2], [2, 1, 0, 0, 1, 20, 5]],
                        "fleets": [],
                    }
                }
            ],
            [
                {
                    "observation": {
                        "planets": [[1, 0, 0, 0, 1, 12, 2], [2, 0, 0, 0, 1, 8, 5]],
                        "fleets": [[10, 0, 0, 0, 0, 1, 7], [11, 1, 0, 0, 0, 2, 9]],
                    }
                }
            ],
        ]

        snapshot = player_economy_snapshot(steps, player=0, step_index=1)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.production, 7)
        self.assertEqual(snapshot.ships, 27)

    def test_player_economy_snapshot_uses_final_state_for_ended_games(self):
        steps = [
            [{"observation": {"planets": [[1, 0, 0, 0, 1, 10, 2]], "fleets": []}}],
            [{"observation": {"planets": [[1, 0, 0, 0, 1, 12, 3]], "fleets": []}}],
        ]

        snapshot = player_economy_snapshot(steps, player=0, step_index=200)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.production, 3)
        self.assertEqual(snapshot.ships, 12)


if __name__ == "__main__":
    unittest.main()
