import math
import unittest

from orbit_wars_bot.game import (
    CENTER,
    Planet,
    angle_between,
    angle_hits_target_first,
    angle_reaches_target,
    fleet_speed,
    parse_observation,
    safe_intercept_angle,
    segment_intersects_circle,
)


class GameTests(unittest.TestCase):
    def test_fleet_speed_scales_with_ship_count(self):
        self.assertAlmostEqual(fleet_speed(1), 1.0)
        self.assertGreater(fleet_speed(500), 4.5)
        self.assertAlmostEqual(fleet_speed(1000), 6.0)
        self.assertAlmostEqual(fleet_speed(5000), 6.0)

    def test_segment_intersects_sun_for_center_crossing_path(self):
        self.assertTrue(segment_intersects_circle((20.0, 50.0), (80.0, 50.0), CENTER, 10.0))
        self.assertFalse(segment_intersects_circle((20.0, 20.0), (30.0, 20.0), CENTER, 10.0))

    def test_angle_reaches_target_rejects_sun_blocked_ray(self):
        source = Planet(1, 0, 20.0, 50.0, 1.0, 60, 1)
        target = Planet(2, -1, 80.0, 50.0, 1.0, 10, 4)

        self.assertFalse(angle_reaches_target(source, target, angle_between(source.position, target.position)))

    def test_angle_reaches_target_accepts_clear_ray(self):
        source = Planet(1, 0, 20.0, 50.0, 1.0, 60, 1)
        target = Planet(2, -1, 20.0, 70.0, 1.0, 10, 1)

        self.assertTrue(angle_reaches_target(source, target, angle_between(source.position, target.position)))

    def test_angle_hits_target_first_rejects_intervening_planet(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 60, 1],
                    [2, -1, 50.0, 10.0, 1.0, 10, 4],
                    [3, -1, 30.0, 10.0, 1.0, 5, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        source = state.planets_by_id[1]
        target = state.planets_by_id[2]
        angle = angle_between(source.position, target.position)

        self.assertTrue(angle_reaches_target(source, target, angle))
        self.assertFalse(angle_hits_target_first(state, source, target, angle))

    def test_angle_hits_target_first_accepts_clear_first_collision(self):
        state = parse_observation(
            {
                "player": 0,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 60, 1],
                    [2, -1, 50.0, 10.0, 1.0, 10, 4],
                    [3, -1, 30.0, 20.0, 1.0, 5, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        source = state.planets_by_id[1]
        target = state.planets_by_id[2]
        angle = angle_between(source.position, target.position)

        self.assertTrue(angle_hits_target_first(state, source, target, angle))

    def test_safe_intercept_angle_leads_orbiting_target(self):
        source = Planet(1, 0, 50.0, 20.0, 1.0, 30, 1)
        target = Planet(2, -1, 52.0, 20.0, 1.7, 5, 2)

        angle = safe_intercept_angle(source, target, ships=8, angular_velocity=0.01)

        self.assertIsNotNone(angle)
        self.assertGreater(angle, 0.0)

    def test_parse_observation_accepts_dict_and_sorts_planets(self):
        obs = {
            "player": 0,
            "planets": [
                [3, -1, 70.0, 60.0, 1.0, 15, 2],
                [1, 0, 10.0, 10.0, 1.0, 20, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.03,
            "step": 12,
        }

        state = parse_observation(obs)

        self.assertEqual(state.player, 0)
        self.assertEqual([p.id for p in state.planets], [1, 3])
        self.assertEqual(state.planets_by_id[1].owner, 0)
        self.assertEqual(state.step, 12)


if __name__ == "__main__":
    unittest.main()
