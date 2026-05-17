import unittest

import hard_scorecard


class HardScorecardProfileTests(unittest.TestCase):
    def test_v40_profile_uses_archived_submission_baseline(self):
        specs = hard_scorecard._suite_specs("v40")

        self.assertIn("v40", hard_scorecard.PROFILE_CHOICES)
        self.assertEqual([spec.name for spec in specs], ["2p_v40_oos", "4p_v40_oos"])
        self.assertTrue(all(spec.opponent.startswith("submission:") for spec in specs))
        self.assertTrue(all("v40_all2p_proxy_narrow_moving_blocker.tar.gz" in spec.opponent for spec in specs))

    def test_v43_profile_uses_best_live_archived_submission_baseline(self):
        specs = hard_scorecard._suite_specs("v43")

        self.assertIn("v43", hard_scorecard.PROFILE_CHOICES)
        self.assertEqual([spec.name for spec in specs], ["2p_v43_oos", "4p_v43_oos"])
        self.assertTrue(all(spec.opponent.startswith("submission:") for spec in specs))
        self.assertTrue(all("v43_publicscore4p_plus_exactfanout_elite285_public79.tar.gz" in spec.opponent for spec in specs))

    def test_filtered_suite_specs_selects_targeted_suites_and_caps_seeds(self):
        specs = hard_scorecard._filtered_suite_specs("elite", ["4p_nearest"], 2)

        self.assertEqual([spec.name for spec in specs], ["4p_nearest_oos", "4p_nearest_loss_bank_perfect"])
        self.assertTrue(all(len(spec.seeds) == 2 for spec in specs))
        self.assertTrue(all(spec.target_wins == 2 for spec in specs))

    def test_default_batch_size_keeps_zoo_games_fine_grained(self):
        jobs = [
            hard_scorecard.GameJob(spec_index=0, players=4, opponent="zoo:value_density", seed=seed)
            for seed in range(600, 608)
        ]

        self.assertEqual(hard_scorecard._default_batch_size(jobs, 4), 1)

    def test_default_batch_size_batches_submission_opponents(self):
        jobs = [
            hard_scorecard.GameJob(spec_index=0, players=4, opponent="submission:/tmp/bot.tar.gz", seed=seed)
            for seed in range(600, 640)
        ]

        self.assertGreater(hard_scorecard._default_batch_size(jobs, 2), 1)


if __name__ == "__main__":
    unittest.main()
