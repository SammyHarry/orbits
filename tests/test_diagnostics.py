import unittest

from orbit_wars_bot.diagnostics import explain_decision


class DiagnosticsTests(unittest.TestCase):
    def test_explain_decision_reports_phase_and_layer(self):
        obs = {
            "player": 0,
            "step": 18,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 30, 1],
                [2, -1, 25.0, 95.0, 1.0, 10, 2],
                [3, 1, 90.0, 5.0, 1.0, 30, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 1],
                [3, 1, 90.0, 5.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        explanation = explain_decision(obs)

        self.assertEqual(explanation["layer"], "early_tempo")
        self.assertEqual(explanation["moves"], [[1, 0.0, 12]])
        self.assertIn("phase", explanation)
        self.assertGreaterEqual(len(explanation["sources"]), 1)
        candidate_rows = [candidate for source in explanation["sources"] for candidate in source["candidates"]]
        self.assertTrue(any("predicted_enemy_pressure" in candidate for candidate in candidate_rows if candidate["target"]))

    def test_explain_decision_marks_insufficient_ship_candidate(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 5, 1],
                [2, -1, 20.0, 10.0, 1.0, 30, 2],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        explanation = explain_decision(obs)
        reasons = [candidate["reason"] for source in explanation["sources"] for candidate in source["candidates"]]

        self.assertIn("insufficient_ships", reasons)


if __name__ == "__main__":
    unittest.main()
