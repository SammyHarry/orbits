import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.phase import phase_context


class PhaseTests(unittest.TestCase):
    def test_phase_context_favors_expansion_early_with_many_neutrals(self):
        obs = {
            "player": 0,
            "step": 25,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 30, 1],
                [2, 1, 90.0, 90.0, 1.0, 30, 1],
                [3, -1, 25.0, 10.0, 1.0, 5, 2],
                [4, -1, 75.0, 90.0, 1.0, 5, 2],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        phase = phase_context(parse_observation(obs))

        self.assertGreater(phase.expansion, phase.attack)
        self.assertLess(phase.endgame, 0.1)

    def test_phase_context_increases_endgame_and_travel_urgency_late(self):
        early_obs = {
            "player": 0,
            "step": 50,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 30, 1],
                [2, 1, 90.0, 90.0, 1.0, 30, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }
        late_obs = {**early_obs, "step": 430}

        early = phase_context(parse_observation(early_obs))
        late = phase_context(parse_observation(late_obs))

        self.assertGreater(late.endgame, early.endgame)
        self.assertGreater(late.travel_urgency, early.travel_urgency)

    def test_phase_context_detects_enemy_fleet_pressure(self):
        obs = {
            "player": 0,
            "step": 180,
            "planets": [
                [1, 0, 20.0, 20.0, 1.0, 30, 1],
                [2, 1, 35.0, 20.0, 1.0, 30, 1],
            ],
            "fleets": [[10, 1, 30.0, 20.0, 3.141592653589793, 2, 40]],
            "angular_velocity": 0.0,
        }

        phase = phase_context(parse_observation(obs))

        self.assertGreater(phase.enemy_pressure, 0.0)
        self.assertGreater(phase.defense, 0.15)

    def test_phase_context_preserves_negative_leads(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 20.0, 20.0, 1.0, 20, 1],
                [2, 1, 80.0, 80.0, 1.0, 80, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        phase = phase_context(parse_observation(obs))

        self.assertLess(phase.ship_lead, 0.0)
        self.assertLess(phase.production_lead, 0.0)
        self.assertGreater(phase.defense, 0.15)


if __name__ == "__main__":
    unittest.main()
