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


if __name__ == "__main__":
    unittest.main()
