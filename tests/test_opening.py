import math
import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.opening import OpeningColumn, generate_opening_columns, optimize_opening_columns, select_opening_columns


class OpeningColumnTests(unittest.TestCase):
    def test_generate_opening_columns_prefers_close_productive_capture(self):
        state = parse_observation(
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 20, 3],
                    [2, -1, 22.0, 10.0, 1.0, 8, 4],
                    [3, -1, 90.0, 90.0, 1.0, 6, 5],
                    [4, 1, 80.0, 80.0, 1.0, 20, 3],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        columns = generate_opening_columns(state)

        self.assertGreaterEqual(len(columns), 1)
        self.assertEqual(columns[0].source_id, 1)
        self.assertEqual(columns[0].target_id, 2)
        self.assertEqual(columns[0].ships, 9)
        self.assertAlmostEqual(columns[0].angle, 0.0)
        self.assertTrue(columns[0].capture_sized)

    def test_generate_opening_columns_skips_enemy_targets_by_default(self):
        state = parse_observation(
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 40, 3],
                    [2, 1, 22.0, 10.0, 1.0, 8, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        self.assertEqual(generate_opening_columns(state), [])
        self.assertEqual(len(generate_opening_columns(state, include_enemy_targets=True, include_partial_targets=False)), 1)
        enemy_columns = generate_opening_columns(state, include_enemy_targets=True)
        self.assertEqual(len(enemy_columns), 3)
        self.assertEqual({column.ships for column in enemy_columns}, {20, 25, 40})

    def test_generate_opening_columns_can_emit_partial_pressure_column(self):
        state = parse_observation(
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 3],
                    [2, -1, 22.0, 10.0, 1.0, 45, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        exact_columns = generate_opening_columns(state, max_target_ships=60, include_partial_targets=False)
        partial_columns = generate_opening_columns(state, max_target_ships=60)

        self.assertEqual(exact_columns, [])
        self.assertGreaterEqual(len(partial_columns), 1)
        self.assertTrue(all(not column.capture_sized for column in partial_columns))

    def test_select_opening_columns_avoids_duplicate_sources_and_targets(self):
        state = parse_observation(
            {
                "player": 0,
                "step": 5,
                "planets": [
                    [1, 0, 10.0, 10.0, 1.0, 30, 3],
                    [2, 0, 10.0, 30.0, 1.0, 30, 3],
                    [3, -1, 20.0, 10.0, 1.0, 4, 4],
                    [4, -1, 20.0, 30.0, 1.0, 4, 4],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        selected = select_opening_columns(generate_opening_columns(state), max_columns=2)

        self.assertEqual(len(selected), 2)
        self.assertEqual(len({column.source_id for column in selected}), 2)
        self.assertEqual(len({column.target_id for column in selected}), 2)

    def test_optimize_opening_columns_finds_better_combination_than_greedy(self):
        blocking = _column(source_id=1, target_id=1, score=10.0)
        pair_a = _column(source_id=1, target_id=2, score=9.0)
        pair_b = _column(source_id=2, target_id=1, score=9.0)

        greedy = select_opening_columns([blocking, pair_a, pair_b], max_columns=2)
        optimized = optimize_opening_columns([blocking, pair_a, pair_b], max_columns=2)

        self.assertEqual(greedy, [blocking])
        self.assertEqual(set(optimized), {pair_a, pair_b})

    def test_generate_opening_columns_skips_sun_blocked_path(self):
        state = parse_observation(
            {
                "player": 0,
                "step": 2,
                "planets": [
                    [1, 0, 20.0, 50.0, 1.0, 40, 3],
                    [2, -1, 80.0, 50.0, 1.0, 8, 4],
                    [3, -1, 20.0, 70.0, 1.0, 8, 1],
                ],
                "fleets": [],
                "angular_velocity": 0.0,
            }
        )

        target_ids = {column.target_id for column in generate_opening_columns(state)}

        self.assertNotIn(2, target_ids)
        self.assertIn(3, target_ids)


def _column(source_id: int, target_id: int, score: float) -> OpeningColumn:
    return OpeningColumn(
        source_id=source_id,
        target_id=target_id,
        ships=10,
        angle=0.0,
        score=score,
        target_owner=-1,
        target_ships=9,
        target_production=3,
        distance=10.0,
        travel_turns=5.0,
        capture_sized=True,
    )


if __name__ == "__main__":
    unittest.main()
