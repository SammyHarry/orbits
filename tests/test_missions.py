import math
import unittest

from orbit_wars_bot.game import parse_observation
from orbit_wars_bot.memory import AgentMemory
from orbit_wars_bot.missions import (
    adaptive_rally_moves,
    adaptive_static_expansion_moves,
    contested_high_value_neutral_moves,
    early_exact_bank_capture_moves,
    early_high_production_pressure_moves,
    early_tempo_expansion_moves,
    economy_lead_finisher_moves,
    elite_orbiting_exact_capture_moves,
    fast_productive_exact_capture_moves,
    frontier_logistics_moves,
    four_player_cheap_tempo_opening_moves,
    four_player_exact_bank_capture_moves,
    four_player_exact_opening_moves,
    four_player_fast_productive_exact_capture_moves,
    four_player_high_source_exact_bank_capture_moves,
    four_player_high_source_close_orbiting_probe_moves,
    four_player_low_production_value_exact_opening_moves,
    four_player_low_source_orbiting_exact_opening_moves,
    four_player_low_source_exact_opening_moves,
    four_player_orbiting_swarm_exact_moves,
    four_player_productive_exact_response_moves,
    four_player_reactive_high_source_exact_capture_moves,
    four_player_static_sink_orbiting_bridge_moves,
    four_player_stalled_exact_followup_moves,
    multi_source_neutral_swarm_moves,
    orbiting_bridge_capture_moves,
    two_player_close_orbiting_pressure_moves,
    two_player_close_static_sink_pressure_moves,
    two_player_public_expansion_moves,
    two_player_static_gateway_staging_moves,
    small_neutral_expansion_moves,
    two_player_orbiting_bridge_exact_moves,
)


class _ExactExpansionProfile:
    first_neutral_launch_step = 3
    launches_toward_neutral = 2
    capture_sized_neutral_launches = 2
    ships_launched = 44
    launches = 2
    launches_toward_orbiting_neutral = 0
    average_launch_size = 22.0
    average_neutral_target_production = 4.0
    neutral_capture_sized_rate = 1.0
    high_production_neutral_launches = 1


class _ExactExpansionProfiler:
    profiles = {1: _ExactExpansionProfile()}


class MissionTests(unittest.TestCase):
    def test_small_neutral_expansion_sends_before_static_threshold(self):
        obs = {
            "player": 0,
            "step": 5,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 24, 3],
                [2, -1, 18.0, 10.0, 1.0, 3, 1],
                [3, -1, 80.0, 80.0, 2.6, 30, 5],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = small_neutral_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 8]])

    def test_small_neutral_expansion_skips_when_static_half_ready(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 60, 3],
                [2, -1, 18.0, 10.0, 1.0, 3, 1],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = small_neutral_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_small_neutral_expansion_skips_own_reserved_target(self):
        obs = {
            "player": 0,
            "step": 6,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 24, 3],
                [2, -1, 18.0, 10.0, 1.0, 3, 1],
                [3, -1, 10.0, 20.0, 1.0, 3, 1],
            ],
            "fleets": [[9, 0, 14.0, 10.0, 0.0, 1, 8]],
            "angular_velocity": 0.0,
        }

        moves = small_neutral_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi / 2)
        self.assertEqual(moves[0][2], 8)

    def test_multi_source_neutral_swarm_combines_sources_for_large_neutral(self):
        obs = {
            "player": 0,
            "step": 55,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 24, 2],
                [2, 0, 10.0, 25.0, 1.0, 24, 2],
                [3, 1, 90.0, 90.0, 1.0, 30, 2],
                [6, -1, 40.0, 17.0, 1.0, 29, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [3, 1, 90.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = multi_source_neutral_swarm_moves(parse_observation(obs))

        self.assertEqual({move[0] for move in moves}, {1, 2})
        self.assertEqual(sum(int(move[2]) for move in moves), 30)

    def test_multi_source_neutral_swarm_skips_when_single_source_can_capture(self):
        obs = {
            "player": 0,
            "step": 55,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 40, 2],
                [2, 0, 10.0, 25.0, 1.0, 20, 2],
                [3, 1, 90.0, 90.0, 1.0, 30, 2],
                [6, -1, 40.0, 17.0, 1.0, 29, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [3, 1, 90.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = multi_source_neutral_swarm_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_multi_source_neutral_swarm_skips_enemy_reaction_win(self):
        obs = {
            "player": 0,
            "step": 55,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 24, 2],
                [2, 0, 10.0, 25.0, 1.0, 24, 2],
                [3, 1, 45.0, 17.0, 1.0, 50, 2],
                [6, -1, 40.0, 17.0, 1.0, 29, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [3, 1, 45.0, 17.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = multi_source_neutral_swarm_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_tempo_expansion_sends_capture_sized_fleet_before_static_half(self):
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

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 12]])

    def test_adaptive_static_expansion_uses_exact_capture_when_half_would_undersend(self):
        obs = {
            "player": 0,
            "step": 45,
            "planets": [
                [1, 0, 10.0, 98.0, 1.0, 70, 4],
                [2, -1, 35.0, 98.0, 1.0, 40, 5],
                [3, 1, 90.0, 10.0, 1.0, 70, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 98.0, 1.0, 10, 4],
                [3, 1, 90.0, 10.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 41]])

    def test_adaptive_static_expansion_skips_neutral_when_exact_capture_breaks_reserve(self):
        obs = {
            "player": 0,
            "step": 45,
            "planets": [
                [1, 0, 10.0, 98.0, 1.0, 48, 4],
                [2, -1, 35.0, 98.0, 1.0, 40, 5],
                [3, 1, 90.0, 10.0, 1.0, 48, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 98.0, 1.0, 10, 4],
                [3, 1, 90.0, 10.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_static_expansion_sends_small_exact_topup_against_exact_expanders(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [14, 0, 74.0, 42.0, 2.3, 42, 4],
                [2, 1, 20.0, 50.0, 1.0, 20, 2],
                [3, 2, 80.0, 50.0, 1.0, 20, 2],
                [4, 3, 50.0, 80.0, 1.0, 20, 2],
                [10, -1, 98.0, 40.0, 1.6, 21, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [14, 0, 74.0, 42.0, 2.3, 10, 4],
                [2, 1, 20.0, 50.0, 1.0, 10, 2],
                [3, 2, 80.0, 50.0, 1.0, 10, 2],
                [4, 3, 50.0, 80.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs), profiler=_ExactExpansionProfiler())

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 14)
        self.assertEqual(moves[0][2], 22)

    def test_four_player_static_expansion_keeps_large_static_pressure_when_exact_is_not_affordable(self):
        obs = {
            "player": 0,
            "step": 11,
            "planets": [
                [15, 0, 5.0, 10.0, 1.0, 40, 1],
                [2, 1, 20.0, 20.0, 1.0, 20, 2],
                [3, 2, 5.0, 95.0, 1.0, 20, 2],
                [4, 3, 95.0, 95.0, 1.0, 20, 2],
                [7, -1, 25.0, 5.0, 1.0, 44, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [15, 0, 5.0, 10.0, 1.0, 10, 1],
                [2, 1, 20.0, 20.0, 1.0, 10, 2],
                [3, 2, 5.0, 95.0, 1.0, 10, 2],
                [4, 3, 95.0, 95.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 15)
        self.assertEqual(moves[0][2], 20)

    def test_four_player_static_expansion_exact_selected_target_also_covers_smaller_blocker(self):
        obs = {
            "player": 0,
            "step": 25,
            "planets": [
                [15, 0, 10.0, 20.0, 1.0, 60, 1],
                [2, 1, 20.0, 50.0, 1.0, 20, 2],
                [3, 2, 80.0, 50.0, 1.0, 20, 2],
                [4, 3, 50.0, 80.0, 1.0, 20, 2],
                [19, -1, 40.0, 20.0, 2.5, 29, 1],
                [6, -1, 90.0, 20.0, 1.0, 44, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [15, 0, 10.0, 20.0, 1.0, 10, 1],
                [2, 1, 20.0, 50.0, 1.0, 10, 2],
                [3, 2, 80.0, 50.0, 1.0, 10, 2],
                [4, 3, 50.0, 80.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 15)
        self.assertEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 30)

    def test_fast_productive_exact_capture_sends_before_large_reserve_tempo(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 14, 4],
                [2, -1, 30.0, 95.0, 1.7, 7, 3],
                [3, 1, 90.0, 5.0, 1.0, 14, 4],
            ],
            "fleets": [[9, 1, 80.0, 5.0, math.pi, 3, 8]],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 8]])

    def test_fast_productive_exact_capture_waits_before_enemy_launch_signal(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 14, 4],
                [2, -1, 30.0, 95.0, 1.7, 7, 3],
                [3, 1, 90.0, 5.0, 1.0, 14, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_fast_productive_exact_capture_allows_low_source_production_three_target(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 14, 1],
                [2, -1, 30.0, 95.0, 1.7, 7, 3],
                [3, 1, 90.0, 5.0, 1.0, 14, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 1],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 8]])

    def test_fast_productive_exact_capture_allows_elite_unsignaled_high_value_neutral(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [2, -1, 40.0, 95.0, 2.6, 9, 5],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 10)

    def test_early_high_production_pressure_sends_before_exact_bank(self):
        obs = {
            "player": 0,
            "step": 0,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [2, -1, 24.0, 95.0, 2.6, 16, 5],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_high_production_pressure_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 10)

    def test_early_high_production_pressure_skips_large_bank_target(self):
        obs = {
            "player": 0,
            "step": 0,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [2, -1, 24.0, 95.0, 2.6, 29, 5],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_high_production_pressure_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_exact_bank_capture_sends_all_when_capture_bank_reached(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 19, 3],
                [2, -1, 28.0, 95.0, 1.7, 18, 2],
                [3, 1, 90.0, 5.0, 1.0, 19, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 19]])

    def test_early_exact_bank_capture_waits_until_capture_bank_reached(self):
        obs = {
            "player": 0,
            "step": 8,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 18, 3],
                [2, -1, 28.0, 95.0, 1.7, 18, 2],
                [3, 1, 90.0, 5.0, 1.0, 18, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_exact_bank_capture_skips_after_first_launch(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 19, 3],
                [2, -1, 28.0, 95.0, 1.7, 18, 2],
                [3, 1, 90.0, 5.0, 1.0, 19, 3],
            ],
            "fleets": [[9, 0, 14.0, 95.0, 0.0, 1, 6]],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 3],
                [3, 1, 90.0, 5.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_exact_bank_capture_skips_high_production_source(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 19, 4],
                [2, -1, 28.0, 95.0, 1.7, 18, 2],
                [3, 1, 90.0, 5.0, 1.0, 19, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_fast_productive_exact_capture_allows_medium_eta_orbiting_target(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 12.0, 20.0, 1.0, 14, 4],
                [2, -1, 50.0, 20.0, 1.7, 7, 4],
                [3, 1, 90.0, 80.0, 1.0, 14, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 12.0, 20.0, 1.0, 10, 4],
                [3, 1, 90.0, 80.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 8]])

    def test_fast_productive_exact_capture_skips_production_one_bait(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 14, 4],
                [2, -1, 30.0, 95.0, 1.0, 7, 1],
                [3, 1, 90.0, 5.0, 1.0, 14, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 4],
                [3, 1, 90.0, 5.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_elite_orbiting_exact_capture_takes_close_production_five_bank(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [16, 0, 75.0, 75.8, 1.0, 34, 2],
                [19, 1, 20.0, 30.0, 1.0, 34, 2],
                [12, -1, 69.0, 80.0, 2.4, 30, 5],
                [4, -1, 93.1, 78.5, 2.4, 11, 3],
            ],
            "fleets": [[1, 0, 85.0, 60.0, 0.0, 16, 14]],
            "initial_planets": [
                [16, 0, 82.0, 66.3, 1.0, 10, 2],
                [19, 1, 18.0, 33.7, 1.0, 10, 2],
            ],
            "angular_velocity": 0.04,
        }

        moves = elite_orbiting_exact_capture_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 16)
        self.assertEqual(moves[0][2], 31)

    def test_elite_orbiting_exact_capture_skips_low_production_or_static_targets(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [16, 0, 75.0, 75.8, 1.0, 34, 2],
                [19, 1, 20.0, 30.0, 1.0, 34, 2],
                [12, -1, 69.0, 80.0, 2.4, 30, 4],
                [4, -1, 93.1, 78.5, 2.4, 30, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [16, 0, 82.0, 66.3, 1.0, 10, 2],
                [19, 1, 18.0, 33.7, 1.0, 10, 2],
            ],
            "angular_velocity": 0.04,
        }

        moves = elite_orbiting_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_two_player_orbiting_bridge_exact_takes_moving_target_over_static_sink(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [4, 0, 80.0, 80.0, 1.0, 59, 2],
                [19, 1, 15.0, 20.0, 1.0, 40, 5],
                [0, -1, 83.0, 80.0, 1.0, 48, 2],
                [16, -1, 64.0, 70.0, 2.4, 20, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [4, 0, 80.0, 80.0, 1.0, 10, 2],
                [19, 1, 15.0, 20.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.04,
        }

        moves = two_player_orbiting_bridge_exact_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 4)
        self.assertEqual(moves[0][2], 21)

    def test_two_player_orbiting_bridge_exact_requires_production_deficit(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [4, 0, 80.0, 80.0, 1.0, 59, 2],
                [19, 1, 15.0, 20.0, 1.0, 40, 3],
                [0, -1, 83.0, 80.0, 1.0, 48, 2],
                [16, -1, 64.0, 70.0, 2.4, 20, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [4, 0, 80.0, 80.0, 1.0, 10, 2],
                [19, 1, 15.0, 20.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.04,
        }

        moves = two_player_orbiting_bridge_exact_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_two_player_close_static_sink_pressure_starts_rich_source_gateway_wave(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 26, 4],
                [3, 1, 4.2, 17.6, 2.4, 26, 4],
                [8, -1, 85.8, 87.4, 1.0, 51, 1],
                [4, -1, 65.6, 97.6, 2.4, 23, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_close_static_sink_pressure_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 0)
        self.assertEqual(moves[0][2], 24)

    def test_two_player_close_static_sink_pressure_finishes_after_incoming_waves(self):
        obs = {
            "player": 0,
            "step": 14,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 18, 4],
                [3, 1, 4.2, 17.6, 2.4, 50, 4],
                [8, -1, 85.8, 87.4, 1.0, 27, 1],
            ],
            "fleets": [[90, 0, 90.0, 85.0, 2.677945044588987, 0, 24]],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_close_static_sink_pressure_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 0)
        self.assertLessEqual(moves[0][2], 8)

    def test_two_player_close_orbiting_pressure_overfills_fast_productive_target(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 18, 4],
                [3, 1, 4.2, 17.6, 2.4, 18, 4],
                [20, -1, 68.3, 83.1, 2.1, 5, 3],
                [8, -1, 85.8, 87.4, 1.0, 51, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_close_orbiting_pressure_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 0)
        self.assertEqual(moves[0][2], 18)

    def test_two_player_close_orbiting_pressure_waits_until_fast_intercept_budget(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 14, 4],
                [3, 1, 4.2, 17.6, 2.4, 14, 4],
                [20, -1, 68.3, 83.1, 2.1, 5, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_close_orbiting_pressure_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_two_player_public_expansion_hits_seed620_moving_production_target_early(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [0, 0, 95.75370506731973, 82.36911263837496, 2.386294361119891, 18, 4],
                [3, 1, 4.2462949326802715, 17.630887361625042, 2.386294361119891, 18, 4],
                [4, -1, 65.58210902019184, 97.59995465909556, 2.386294361119891, 23, 4],
                [8, -1, 85.7796839380931, 87.38995012463218, 1.0, 51, 1],
                [12, -1, 78.43306050037438, 66.37781129106419, 1.0, 29, 1],
                [14, -1, 66.37781129106419, 21.56693949962562, 1.0, 29, 1],
                [16, -1, 70.72842582953065, 73.12996810085299, 1.0, 13, 1],
                [18, -1, 73.12996810085299, 29.271574170469354, 1.0, 13, 1],
                [20, -1, 67.26553632254166, 83.64052968028531, 2.09861228866811, 5, 3],
                [22, -1, 83.64052968028531, 32.73446367745832, 2.09861228866811, 5, 3],
                [24, -1, 77.33396988067078, 92.3292665832248, 1.6931471805599454, 26, 2],
                [28, -1, 93.93497811555513, 93.12664346959167, 1.0, 24, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.75370506731973, 82.36911263837496, 2.386294361119891, 10, 4],
                [3, 1, 4.2462949326802715, 17.630887361625042, 2.386294361119891, 10, 4],
                [4, -1, 65.58210902019184, 97.59995465909556, 2.386294361119891, 23, 4],
                [8, -1, 85.7796839380931, 87.38995012463218, 1.0, 51, 1],
                [12, -1, 78.92060589517162, 65.50065117212255, 1.0, 29, 1],
                [14, -1, 65.50065117212255, 21.07939410482838, 1.0, 29, 1],
                [16, -1, 71.42605971344696, 72.485262437264, 1.0, 13, 1],
                [18, -1, 72.485262437264, 28.57394028655304, 1.0, 13, 1],
                [20, -1, 68.28620915086321, 83.0968055341607, 2.09861228866811, 5, 3],
                [22, -1, 83.0968055341607, 31.713790849136785, 2.09861228866811, 5, 3],
                [24, -1, 77.33396988067078, 92.3292665832248, 1.6931471805599454, 26, 2],
                [28, -1, 93.93497811555513, 93.12664346959167, 1.0, 24, 1],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_public_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 0)
        self.assertEqual(moves[0][2], 6)
        self.assertAlmostEqual(moves[0][1], -1.8256131761393906)

    def test_two_player_static_gateway_staging_reinforces_owned_blocker_for_next_capture(self):
        obs = {
            "player": 0,
            "step": 25,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 27, 4],
                [3, 1, 4.2, 17.6, 2.4, 21, 4],
                [8, 0, 85.8, 87.4, 1.0, 1, 1],
                [22, 0, 86.8, 58.6, 2.1, 19, 3],
                [24, -1, 77.3, 92.3, 1.7, 26, 2],
                [28, 0, 93.9, 93.1, 1.0, 12, 1],
                [4, -1, 65.6, 97.6, 2.4, 23, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_static_gateway_staging_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 0)
        self.assertEqual(moves[0][2], 24)
        self.assertAlmostEqual(moves[0][1], math.atan2(87.4 - 82.4, 85.8 - 95.8))

    def test_two_player_static_gateway_staging_spends_gateway_on_valuable_static(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [0, 0, 95.8, 82.4, 2.4, 29, 4],
                [3, 1, 4.2, 17.6, 2.4, 17, 4],
                [8, 0, 85.8, 87.4, 1.0, 32, 1],
                [22, 0, 85.1, 64.1, 2.1, 37, 3],
                [24, -1, 77.3, 92.3, 1.7, 26, 2],
                [28, 0, 93.9, 93.1, 1.0, 18, 1],
                [4, -1, 65.6, 97.6, 2.4, 23, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 95.8, 82.4, 2.4, 10, 4],
                [3, 1, 4.2, 17.6, 2.4, 10, 4],
            ],
            "angular_velocity": 0.03058537644047283,
        }

        moves = two_player_static_gateway_staging_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 8)
        self.assertEqual(moves[0][2], 27)
        self.assertAlmostEqual(moves[0][1], math.atan2(92.3 - 87.4, 77.3 - 85.8))

    def test_four_player_fast_productive_exact_capture_ports_2p_elite_opener(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [2, 1, 90.0, 10.0, 1.0, 10, 2],
                [3, 2, 10.0, 90.0, 1.0, 10, 2],
                [4, 3, 90.0, 90.0, 1.0, 10, 2],
                [5, -1, 24.0, 10.0, 2.6, 9, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [2, 1, 90.0, 10.0, 1.0, 10, 2],
                [3, 2, 10.0, 90.0, 1.0, 10, 2],
                [4, 3, 90.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 10]])

    def test_four_player_fast_productive_exact_capture_skips_unsignaled_prod_four(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [2, 1, 90.0, 10.0, 1.0, 10, 2],
                [3, 2, 10.0, 90.0, 1.0, 10, 2],
                [4, 3, 90.0, 90.0, 1.0, 10, 2],
                [5, -1, 24.0, 10.0, 2.4, 9, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 2],
                [2, 1, 90.0, 10.0, 1.0, 10, 2],
                [3, 2, 10.0, 90.0, 1.0, 10, 2],
                [4, 3, 90.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_fast_productive_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_bank_capture_sends_when_bank_reaches_static_prize(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [1, 0, 10.0, 98.0, 1.0, 19, 2],
                [2, 1, 90.0, 10.0, 1.0, 19, 2],
                [3, 2, 10.0, 90.0, 1.0, 19, 2],
                [4, 3, 90.0, 90.0, 1.0, 19, 2],
                [5, -1, 28.0, 98.0, 2.4, 18, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 98.0, 1.0, 10, 2],
                [2, 1, 90.0, 10.0, 1.0, 10, 2],
                [3, 2, 10.0, 90.0, 1.0, 10, 2],
                [4, 3, 90.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 19]])

    def test_four_player_exact_bank_capture_skips_production_three_source(self):
        obs = {
            "player": 0,
            "step": 9,
            "planets": [
                [1, 0, 10.0, 98.0, 1.0, 19, 3],
                [2, 1, 90.0, 10.0, 1.0, 19, 3],
                [3, 2, 10.0, 90.0, 1.0, 19, 3],
                [4, 3, 90.0, 90.0, 1.0, 19, 3],
                [5, -1, 28.0, 98.0, 2.4, 18, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 98.0, 1.0, 10, 3],
                [2, 1, 90.0, 10.0, 1.0, 10, 3],
                [3, 2, 10.0, 90.0, 1.0, 10, 3],
                [4, 3, 90.0, 90.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_high_source_exact_bank_captures_close_large_productive_static(self):
        obs = {
            "player": 0,
            "step": 5,
            "planets": [
                [1, 0, 61.3, 97.1, 1.0, 30, 4],
                [2, 1, 3.0, 61.3, 1.0, 30, 4],
                [3, 2, 38.7, 3.0, 1.0, 30, 4],
                [4, 3, 97.1, 38.7, 1.0, 30, 4],
                [16, -1, 76.9, 90.9, 2.4, 27, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 61.3, 97.1, 1.0, 10, 4],
                [2, 1, 3.0, 61.3, 1.0, 10, 4],
                [3, 2, 38.7, 3.0, 1.0, 10, 4],
                [4, 3, 97.1, 38.7, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_high_source_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 28)

    def test_four_player_high_source_exact_bank_waits_until_exact_bank(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [1, 0, 61.3, 97.1, 1.0, 27, 4],
                [2, 1, 3.0, 61.3, 1.0, 27, 4],
                [3, 2, 38.7, 3.0, 1.0, 27, 4],
                [4, 3, 97.1, 38.7, 1.0, 27, 4],
                [16, -1, 76.9, 90.9, 2.4, 27, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 61.3, 97.1, 1.0, 10, 4],
                [2, 1, 3.0, 61.3, 1.0, 10, 4],
                [3, 2, 38.7, 3.0, 1.0, 10, 4],
                [4, 3, 97.1, 38.7, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_high_source_exact_bank_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_high_source_close_orbiting_probe_takes_nearby_small_target(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [24, 0, 70.0, 70.0, 1.0, 15, 5],
                [1, 1, 10.0, 10.0, 1.0, 15, 5],
                [2, 2, 90.0, 10.0, 1.0, 15, 5],
                [3, 3, 10.0, 90.0, 1.0, 15, 5],
                [12, -1, 61.0, 62.0, 2.4, 11, 2],
                [8, -1, 75.0, 70.0, 1.0, 44, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [24, 0, 70.0, 70.0, 1.0, 10, 5],
                [1, 1, 10.0, 10.0, 1.0, 10, 5],
                [2, 2, 90.0, 10.0, 1.0, 10, 5],
                [3, 3, 10.0, 90.0, 1.0, 10, 5],
            ],
            "angular_velocity": 0.04,
        }

        moves = four_player_high_source_close_orbiting_probe_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 24)
        self.assertEqual(moves[0][2], 12)

    def test_four_player_high_source_close_orbiting_probe_skips_static_targets(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [24, 0, 70.0, 70.0, 1.0, 15, 5],
                [1, 1, 10.0, 10.0, 1.0, 15, 5],
                [2, 2, 90.0, 10.0, 1.0, 15, 5],
                [3, 3, 10.0, 90.0, 1.0, 15, 5],
                [12, -1, 61.0, 62.0, 2.4, 13, 2],
                [8, -1, 95.0, 70.0, 1.0, 11, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [24, 0, 70.0, 70.0, 1.0, 10, 5],
                [1, 1, 10.0, 10.0, 1.0, 10, 5],
                [2, 2, 90.0, 10.0, 1.0, 10, 5],
                [3, 3, 10.0, 90.0, 1.0, 10, 5],
            ],
            "angular_velocity": 0.04,
        }

        moves = four_player_high_source_close_orbiting_probe_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_reactive_high_source_exact_uses_enemy_exact_signal(self):
        obs = {
            "player": 0,
            "step": 7,
            "planets": [
                [1, 0, 61.3, 97.1, 1.0, 38, 4],
                [2, 1, 3.0, 61.3, 1.0, 38, 4],
                [3, 2, 38.7, 3.0, 1.0, 38, 4],
                [4, 3, 97.1, 38.7, 1.0, 38, 4],
                [16, -1, 76.9, 90.9, 2.4, 27, 4],
            ],
            "fleets": [[20, 1, 3.0, 61.3, 0.0, 2, 28]],
            "initial_planets": [
                [1, 0, 61.3, 97.1, 1.0, 10, 4],
                [2, 1, 3.0, 61.3, 1.0, 10, 4],
                [3, 2, 38.7, 3.0, 1.0, 10, 4],
                [4, 3, 97.1, 38.7, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }
        profile = type(
            "Profile",
            (),
            {
                "launches_toward_neutral": 1,
                "first_neutral_launch_step": 6,
                "average_launch_size": 28.0,
                "average_neutral_target_production": 4.0,
                "neutral_capture_sized_rate": 1.0,
            },
        )()
        profiler = type("Profiler", (), {"profiles": {1: profile}})()

        moves = four_player_reactive_high_source_exact_capture_moves(parse_observation(obs), profiler=profiler)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 28)

    def test_four_player_reactive_high_source_exact_requires_signal(self):
        obs = {
            "player": 0,
            "step": 7,
            "planets": [
                [1, 0, 61.3, 97.1, 1.0, 38, 4],
                [2, 1, 3.0, 61.3, 1.0, 38, 4],
                [3, 2, 38.7, 3.0, 1.0, 38, 4],
                [4, 3, 97.1, 38.7, 1.0, 38, 4],
                [16, -1, 76.9, 90.9, 2.4, 27, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 61.3, 97.1, 1.0, 10, 4],
                [2, 1, 3.0, 61.3, 1.0, 10, 4],
                [3, 2, 38.7, 3.0, 1.0, 10, 4],
                [4, 3, 97.1, 38.7, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_reactive_high_source_exact_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_productive_exact_response_follows_small_orbiting_signal(self):
        obs = {
            "player": 0,
            "step": 22,
            "planets": [
                [1, 0, 80.0, 90.0, 1.0, 46, 2],
                [2, 1, 10.0, 10.0, 1.0, 30, 3],
                [3, 2, 90.0, 10.0, 1.0, 30, 3],
                [4, 3, 10.0, 90.0, 1.0, 30, 3],
                [5, -1, 65.0, 75.0, 2.4, 20, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 90.0, 1.0, 10, 2],
                [2, 1, 10.0, 10.0, 1.0, 10, 3],
                [3, 2, 90.0, 10.0, 1.0, 10, 3],
                [4, 3, 10.0, 90.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }
        profile = type(
            "Profile",
            (),
            {
                "launches_toward_neutral": 1,
                "first_neutral_launch_step": 9,
                "average_launch_size": 12.0,
                "average_neutral_target_production": 5.0,
                "neutral_capture_sized_rate": 1.0,
                "launches_toward_orbiting_neutral": 1,
                "high_production_neutral_launches": 1,
            },
        )()
        profiler = type("Profiler", (), {"profiles": {1: profile}})()

        moves = four_player_productive_exact_response_moves(parse_observation(obs), profiler=profiler)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 21)

    def test_four_player_productive_exact_response_requires_profile_signal(self):
        obs = {
            "player": 0,
            "step": 22,
            "planets": [
                [1, 0, 80.0, 90.0, 1.0, 46, 2],
                [2, 1, 10.0, 10.0, 1.0, 30, 3],
                [3, 2, 90.0, 10.0, 1.0, 30, 3],
                [4, 3, 10.0, 90.0, 1.0, 30, 3],
                [5, -1, 65.0, 75.0, 2.4, 20, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 90.0, 1.0, 10, 2],
                [2, 1, 10.0, 10.0, 1.0, 10, 3],
                [3, 2, 90.0, 10.0, 1.0, 10, 3],
                [4, 3, 10.0, 90.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_productive_exact_response_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_orbiting_swarm_exact_overrides_bad_static_sink_after_signal(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 70.0, 80.0, 1.0, 24, 3],
                [2, 1, 10.0, 10.0, 1.0, 30, 3],
                [3, 2, 90.0, 10.0, 1.0, 30, 3],
                [4, 3, 10.0, 90.0, 1.0, 30, 3],
                [5, -1, 73.0, 80.0, 1.0, 80, 1],
                [6, -1, 56.0, 55.0, 2.4, 6, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 80.0, 1.0, 10, 3],
                [2, 1, 10.0, 10.0, 1.0, 10, 3],
                [3, 2, 90.0, 10.0, 1.0, 10, 3],
                [4, 3, 10.0, 90.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }
        profile = type(
            "Profile",
            (),
            {
                "launches_toward_neutral": 3,
                "first_neutral_launch_step": 8,
                "average_launch_size": 16.0,
                "neutral_capture_sized_rate": 0.67,
                "launches_toward_orbiting_neutral": 2,
            },
        )()
        profiler = type("Profiler", (), {"profiles": {1: profile}})()

        moves = four_player_orbiting_swarm_exact_moves(parse_observation(obs), profiler=profiler)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 7)

    def test_four_player_orbiting_swarm_exact_requires_profile_signal(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 70.0, 80.0, 1.0, 24, 3],
                [2, 1, 10.0, 10.0, 1.0, 30, 3],
                [3, 2, 90.0, 10.0, 1.0, 30, 3],
                [4, 3, 10.0, 90.0, 1.0, 30, 3],
                [5, -1, 73.0, 80.0, 1.0, 80, 1],
                [6, -1, 56.0, 55.0, 2.4, 6, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 80.0, 1.0, 10, 3],
                [2, 1, 10.0, 10.0, 1.0, 10, 3],
                [3, 2, 90.0, 10.0, 1.0, 10, 3],
                [4, 3, 10.0, 90.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_orbiting_swarm_exact_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_static_sink_orbiting_bridge_takes_cheap_moving_neutral(self):
        obs = {
            "player": 0,
            "step": 18,
            "planets": [
                [4, 0, 70.0, 80.0, 1.0, 41, 4],
                [16, 0, 70.0, 70.0, 1.0, 34, 3],
                [1, 1, 5.0, 5.0, 1.0, 30, 4],
                [2, 2, 90.0, 10.0, 1.0, 30, 4],
                [3, 3, 10.0, 90.0, 1.0, 30, 4],
                [8, -1, 90.0, 80.0, 1.0, 75, 1],
                [20, -1, 60.0, 62.0, 2.4, 6, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [4, 0, 70.0, 80.0, 1.0, 10, 4],
                [1, 1, 5.0, 5.0, 1.0, 10, 4],
                [2, 2, 90.0, 10.0, 1.0, 10, 4],
                [3, 3, 10.0, 90.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.04,
        }

        moves = four_player_static_sink_orbiting_bridge_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][2], 7)

    def test_four_player_static_sink_orbiting_bridge_requires_bad_static_sink(self):
        obs = {
            "player": 0,
            "step": 18,
            "planets": [
                [4, 0, 70.0, 80.0, 1.0, 41, 4],
                [1, 1, 5.0, 5.0, 1.0, 30, 4],
                [2, 2, 90.0, 10.0, 1.0, 30, 4],
                [3, 3, 10.0, 90.0, 1.0, 30, 4],
                [8, -1, 90.0, 80.0, 1.0, 30, 1],
                [20, -1, 60.0, 62.0, 2.4, 6, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [4, 0, 70.0, 80.0, 1.0, 10, 4],
                [1, 1, 5.0, 5.0, 1.0, 10, 4],
                [2, 2, 90.0, 10.0, 1.0, 10, 4],
                [3, 3, 10.0, 90.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.04,
        }

        moves = four_player_static_sink_orbiting_bridge_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_cheap_tempo_captures_near_small_neutral_from_loss_log_shape(self):
        obs = {
            "player": 1,
            "step": 1,
            "planets": [
                [0, 0, 67.3, 98.8, 1.0, 10, 1],
                [1, 1, 1.2, 67.3, 1.0, 10, 1],
                [2, 2, 98.8, 32.7, 1.0, 10, 1],
                [3, 3, 32.7, 1.2, 1.0, 10, 1],
                [17, -1, 10.2, 80.7, 1.0, 8, 1],
                [25, -1, 14.7, 65.7, 2.4, 23, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 67.3, 98.8, 1.0, 10, 1],
                [1, 1, 1.2, 67.3, 1.0, 10, 1],
                [2, 2, 98.8, 32.7, 1.0, 10, 1],
                [3, 3, 32.7, 1.2, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_cheap_tempo_opening_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(13.4, 9.0))
        self.assertEqual(moves[0][2], 10)

    def test_four_player_exact_opening_takes_low_garrison_productive_neutral(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 13, 3],
                [2, 1, 90.0, 10.0, 1.0, 13, 3],
                [3, 2, 10.0, 90.0, 1.0, 13, 3],
                [4, 3, 90.0, 90.0, 1.0, 13, 3],
                [5, -1, 24.0, 10.0, 2.4, 12, 4],
                [6, -1, 80.0, 80.0, 2.6, 8, 5],
            ],
            "fleets": [[10, 1, 88.0, 10.0, math.pi, 2, 8]],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 13]])

    def test_four_player_exact_opening_skips_signaled_production_three_target(self):
        obs = {
            "player": 0,
            "step": 3,
            "planets": [
                [1, 0, 80.0, 80.0, 1.0, 12, 1],
                [2, 1, 20.0, 20.0, 1.0, 12, 1],
                [3, 2, 80.0, 20.0, 1.0, 12, 1],
                [4, 3, 20.0, 80.0, 1.0, 12, 1],
                [5, -1, 95.0, 80.0, 1.0, 9, 3],
            ],
            "fleets": [[10, 1, 22.0, 20.0, 0.0, 2, 10]],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_opening_keeps_production_three_gate_early(self):
        obs = {
            "player": 0,
            "step": 7,
            "planets": [
                [1, 0, 80.0, 80.0, 1.0, 12, 1],
                [2, 1, 20.0, 20.0, 1.0, 12, 1],
                [3, 2, 80.0, 20.0, 1.0, 12, 1],
                [4, 3, 20.0, 80.0, 1.0, 12, 1],
                [5, -1, 95.0, 80.0, 1.0, 9, 3],
            ],
            "fleets": [[10, 1, 22.0, 20.0, 0.0, 2, 10]],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_opening_waits_for_enemy_launch_signal(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 80.0, 80.0, 1.0, 12, 1],
                [2, 1, 20.0, 20.0, 1.0, 12, 1],
                [3, 2, 80.0, 20.0, 1.0, 12, 1],
                [4, 3, 20.0, 80.0, 1.0, 12, 1],
                [5, -1, 95.0, 80.0, 1.0, 9, 3],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_low_source_exact_opening_captures_near_static_prod_three(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 72.0, 79.0, 1.0, 10, 1],
                [2, 1, 20.0, 72.0, 1.0, 10, 1],
                [3, 2, 79.0, 28.0, 1.0, 10, 1],
                [4, 3, 28.0, 21.0, 1.0, 10, 1],
                [5, -1, 75.0, 92.0, 2.1, 9, 3],
                [6, -1, 86.0, 94.0, 2.4, 18, 4],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 72.0, 79.0, 1.0, 10, 1],
                [2, 1, 20.0, 72.0, 1.0, 10, 1],
                [3, 2, 79.0, 28.0, 1.0, 10, 1],
                [4, 3, 28.0, 21.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_source_exact_opening_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 10)

    def test_four_player_low_source_exact_opening_skips_high_production_source(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 72.0, 79.0, 1.0, 18, 4],
                [2, 1, 20.0, 72.0, 1.0, 18, 4],
                [3, 2, 79.0, 28.0, 1.0, 18, 4],
                [4, 3, 28.0, 21.0, 1.0, 18, 4],
                [5, -1, 75.0, 92.0, 2.1, 9, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 72.0, 79.0, 1.0, 10, 4],
                [2, 1, 20.0, 72.0, 1.0, 10, 4],
                [3, 2, 79.0, 28.0, 1.0, 10, 4],
                [4, 3, 28.0, 21.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_source_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_low_source_orbiting_exact_captures_near_prod_three(self):
        obs = {
            "player": 0,
            "step": 6,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 16, 1],
                [2, 1, 35.0, 65.0, 1.0, 16, 1],
                [3, 2, 65.0, 65.0, 1.0, 16, 1],
                [4, 3, 35.0, 35.0, 1.0, 16, 1],
                [5, -1, 65.0, 50.0, 2.1, 14, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 35.0, 65.0, 1.0, 10, 1],
                [3, 2, 65.0, 65.0, 1.0, 10, 1],
                [4, 3, 35.0, 35.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_source_orbiting_exact_opening_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 15)

    def test_four_player_low_source_orbiting_exact_waits_for_exact_bank(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 14, 1],
                [2, 1, 35.0, 65.0, 1.0, 14, 1],
                [3, 2, 65.0, 65.0, 1.0, 14, 1],
                [4, 3, 35.0, 35.0, 1.0, 14, 1],
                [5, -1, 65.0, 50.0, 2.1, 14, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 35.0, 65.0, 1.0, 10, 1],
                [3, 2, 65.0, 65.0, 1.0, 10, 1],
                [4, 3, 35.0, 35.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_source_orbiting_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_orbiting_bridge_captures_high_production_moving_neutral_from_weak_start(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
            ],
            "angular_velocity": 0.01,
        }

        moves = orbiting_bridge_capture_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 7)

    def test_orbiting_bridge_skips_strong_source_start(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 4],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 4],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
            ],
            "angular_velocity": 0.01,
        }

        moves = orbiting_bridge_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_orbiting_bridge_allows_production_two_source_for_small_moving_prize(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 12, 2],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 9, 5],
            ],
            "fleets": [
                [10, 1, 22.0, 50.0, 0.0, 2, 10],
            ],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 2],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 9, 5],
            ],
            "angular_velocity": 0.01,
        }

        moves = orbiting_bridge_capture_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 10)

    def test_orbiting_bridge_waits_for_signal_from_production_two_source(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 12, 2],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 9, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 2],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 9, 5],
            ],
            "angular_velocity": 0.01,
        }

        moves = orbiting_bridge_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_orbiting_bridge_skips_uncapturable_blocker(self):
        obs = {
            "player": 0,
            "step": 1,
            "planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
                [6, -1, 65.0, 59.0, 5.0, 20, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 50.0, 1.0, 10, 1],
                [2, 1, 20.0, 50.0, 1.0, 10, 1],
                [3, 2, 50.0, 20.0, 1.0, 10, 1],
                [4, 3, 50.0, 80.0, 1.0, 10, 1],
                [5, -1, 50.0, 68.0, 2.6, 6, 5],
                [6, -1, 65.0, 59.0, 5.0, 20, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = orbiting_bridge_capture_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_stalled_exact_followup_captures_when_enemy_production_ahead(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 70.0, 78.0, 1.0, 12, 1],
                [2, 0, 76.0, 91.0, 2.1, 16, 3],
                [3, 1, 20.0, 70.0, 2.6, 30, 5],
                [4, 2, 78.0, 25.0, 1.0, 30, 4],
                [5, 3, 25.0, 22.0, 1.0, 30, 4],
                [6, -1, 88.0, 91.0, 2.1, 11, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 78.0, 1.0, 10, 1],
                [3, 1, 20.0, 70.0, 2.6, 10, 5],
                [4, 2, 78.0, 25.0, 1.0, 10, 4],
                [5, 3, 25.0, 22.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_stalled_exact_followup_moves(parse_observation(obs))

        self.assertEqual(moves, [[2, 0.0, 12]])

    def test_four_player_stalled_exact_followup_skips_when_not_behind_production(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 70.0, 78.0, 1.0, 12, 3],
                [2, 0, 76.0, 91.0, 2.1, 16, 3],
                [3, 1, 20.0, 70.0, 2.1, 30, 3],
                [4, 2, 78.0, 25.0, 1.0, 30, 3],
                [5, 3, 25.0, 22.0, 1.0, 30, 3],
                [6, -1, 88.0, 91.0, 2.1, 11, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 78.0, 1.0, 10, 3],
                [3, 1, 20.0, 70.0, 2.1, 10, 3],
                [4, 2, 78.0, 25.0, 1.0, 10, 3],
                [5, 3, 25.0, 22.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_stalled_exact_followup_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_stalled_exact_followup_skips_large_enemy_launch_profile(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 70.0, 78.0, 1.0, 12, 1],
                [2, 0, 76.0, 91.0, 2.1, 16, 3],
                [3, 1, 20.0, 70.0, 2.6, 30, 5],
                [4, 2, 78.0, 25.0, 1.0, 30, 4],
                [5, 3, 25.0, 22.0, 1.0, 30, 4],
                [6, -1, 88.0, 91.0, 2.1, 11, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 78.0, 1.0, 10, 1],
                [3, 1, 20.0, 70.0, 2.6, 10, 5],
                [4, 2, 78.0, 25.0, 1.0, 10, 4],
                [5, 3, 25.0, 22.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }
        profile = type("Profile", (), {"launches": 1, "ships_launched": 20})()
        profiler = type("Profiler", (), {"profiles": {1: profile}})()

        moves = four_player_stalled_exact_followup_moves(parse_observation(obs), profiler=profiler)

        self.assertEqual(moves, [])

    def test_four_player_stalled_exact_followup_skips_when_static_half_can_move(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 70.0, 78.0, 1.0, 12, 1],
                [2, 0, 76.0, 91.0, 2.1, 40, 3],
                [3, 1, 20.0, 70.0, 2.6, 30, 5],
                [4, 2, 78.0, 25.0, 1.0, 30, 4],
                [5, 3, 25.0, 22.0, 1.0, 30, 4],
                [6, -1, 88.0, 91.0, 2.1, 11, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 70.0, 78.0, 1.0, 10, 1],
                [3, 1, 20.0, 70.0, 2.6, 10, 5],
                [4, 2, 78.0, 25.0, 1.0, 10, 4],
                [5, 3, 25.0, 22.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_stalled_exact_followup_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_opening_skips_large_source(self):
        obs = {
            "player": 0,
            "step": 6,
            "planets": [
                [1, 0, 80.0, 80.0, 1.0, 34, 4],
                [2, 1, 20.0, 20.0, 1.0, 34, 4],
                [3, 2, 80.0, 20.0, 1.0, 34, 4],
                [4, 3, 20.0, 80.0, 1.0, 34, 4],
                [5, -1, 95.0, 80.0, 1.0, 14, 4],
            ],
            "fleets": [[10, 1, 22.0, 20.0, 0.0, 2, 20]],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_opening_skips_unsignaled_long_target(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 40.0, 80.0, 1.0, 12, 1],
                [2, 1, 20.0, 20.0, 1.0, 12, 1],
                [3, 2, 80.0, 20.0, 1.0, 12, 1],
                [4, 3, 20.0, 80.0, 1.0, 12, 1],
                [5, -1, 95.0, 80.0, 1.0, 9, 3],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_four_player_exact_opening_skips_two_player_games(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 13, 3],
                [2, 1, 90.0, 90.0, 1.0, 13, 3],
                [5, -1, 24.0, 10.0, 2.4, 12, 4],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }

        moves = four_player_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_tempo_expansion_can_capture_productive_neutral_with_smaller_source(self):
        obs = {
            "player": 0,
            "step": 16,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 26, 1],
                [2, -1, 25.0, 95.0, 1.7, 5, 2],
                [3, 1, 90.0, 5.0, 1.0, 26, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 1],
                [3, 1, 90.0, 5.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [[1, 0.0, 8]])

    def test_early_tempo_expansion_uses_lower_reserve_from_high_production_source(self):
        obs = {
            "player": 0,
            "step": 4,
            "planets": [
                [1, 0, 85.0, 90.0, 1.0, 30, 5],
                [2, -1, 62.5, 97.0, 2.6, 16, 5],
                [3, 1, 15.0, 10.0, 1.0, 30, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 85.0, 90.0, 1.0, 10, 5],
                [3, 1, 15.0, 10.0, 1.0, 10, 5],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 18)

    def test_early_tempo_expansion_skips_low_production_small_neutral(self):
        obs = {
            "player": 0,
            "step": 16,
            "planets": [
                [1, 0, 10.0, 95.0, 1.0, 26, 1],
                [2, -1, 25.0, 95.0, 1.0, 5, 1],
                [3, 1, 90.0, 5.0, 1.0, 26, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 95.0, 1.0, 10, 1],
                [3, 1, 90.0, 5.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_tempo_expansion_allows_very_close_productive_orbiting_neutral(self):
        obs = {
            "player": 0,
            "step": 10,
            "planets": [
                [1, 0, 50.0, 20.0, 1.0, 26, 1],
                [2, -1, 52.0, 20.0, 1.7, 5, 2],
                [3, 1, 90.0, 90.0, 1.0, 26, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 50.0, 20.0, 1.0, 10, 1],
                [3, 1, 90.0, 90.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.01,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertGreater(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 8)

    def test_early_tempo_expansion_leads_productive_orbiting_neutral(self):
        obs = {
            "player": 0,
            "step": 16,
            "planets": [
                [1, 0, 80.0, 72.0, 1.0, 26, 1],
                [2, -1, 66.0, 77.0, 1.7, 6, 5],
                [3, 1, 20.0, 28.0, 1.0, 26, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 72.0, 1.0, 10, 1],
                [3, 1, 20.0, 28.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.03,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertEqual(moves[0][2], 8)

    def test_early_tempo_expansion_skips_long_orbiting_neutral(self):
        obs = {
            "player": 0,
            "step": 10,
            "planets": [
                [1, 0, 30.0, 30.0, 1.0, 26, 1],
                [2, -1, 60.0, 50.0, 1.7, 5, 2],
                [3, 1, 90.0, 90.0, 1.0, 26, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 30.0, 30.0, 1.0, 10, 1],
                [3, 1, 90.0, 90.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.04,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_early_tempo_expansion_waits_when_static_half_is_close(self):
        obs = {
            "player": 0,
            "step": 17,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 39, 1],
                [2, -1, 80.0, 90.0, 1.0, 5, 1],
                [3, 1, 10.0, 10.0, 1.0, 39, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 1],
                [3, 1, 10.0, 10.0, 1.0, 10, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = early_tempo_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_adaptive_static_expansion_selects_value_target_in_2p_when_nearest_is_hardened(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 1],
                [2, 1, 10.0, 10.0, 1.0, 70, 1],
                [3, -1, 80.0, 90.0, 1.0, 30, 1],
                [4, -1, 70.0, 95.0, 2.6, 5, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 1],
                [2, 1, 10.0, 10.0, 1.0, 10, 1],
                [3, -1, 80.0, 90.0, 1.0, 30, 1],
                [4, -1, 70.0, 95.0, 2.6, 5, 5],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(5.0, -20.0))
        self.assertEqual(moves[0][2], 35)

    def test_adaptive_static_expansion_reserves_same_turn_neutral_capture(self):
        obs = {
            "player": 0,
            "step": 45,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 2],
                [2, 0, 90.0, 80.0, 1.0, 70, 2],
                [3, -1, 80.0, 90.0, 1.0, 5, 5],
                [4, -1, 99.0, 65.0, 1.0, 5, 4],
                [5, 1, 10.0, 10.0, 1.0, 70, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 2],
                [5, 1, 10.0, 10.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 2)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi)
        self.assertEqual(moves[1][0], 2)
        self.assertAlmostEqual(moves[1][1], math.atan2(-15.0, 9.0))

    def test_adaptive_static_expansion_keeps_nearest_target_in_4p(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 1],
                [2, 1, 10.0, 10.0, 1.0, 70, 1],
                [3, 2, 90.0, 10.0, 1.0, 70, 1],
                [4, 3, 10.0, 90.0, 1.0, 70, 1],
                [5, -1, 80.0, 90.0, 1.0, 30, 1],
                [6, -1, 70.0, 95.0, 2.6, 5, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 90.0, 90.0, 1.0, 10, 1],
                [2, 1, 10.0, 10.0, 1.0, 10, 1],
                [3, 2, 90.0, 10.0, 1.0, 10, 1],
                [4, 3, 10.0, 90.0, 1.0, 10, 1],
                [5, -1, 80.0, 90.0, 1.0, 30, 1],
                [6, -1, 70.0, 95.0, 2.6, 5, 5],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi)
        self.assertEqual(moves[0][2], 35)

    def test_adaptive_static_expansion_allows_low_4p_threshold_when_behind(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 80.0, 96.0, 1.0, 20, 2],
                [2, 1, 10.0, 10.0, 1.0, 70, 8],
                [3, 2, 90.0, 10.0, 1.0, 70, 4],
                [4, 3, 10.0, 90.0, 1.0, 70, 4],
                [5, -1, 68.0, 96.0, 1.0, 48, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 96.0, 1.0, 10, 2],
                [2, 1, 10.0, 10.0, 1.0, 10, 8],
                [3, 2, 90.0, 10.0, 1.0, 10, 4],
                [4, 3, 10.0, 90.0, 1.0, 10, 4],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi)
        self.assertEqual(moves[0][2], 10)

    def test_adaptive_static_expansion_keeps_4p_threshold_when_not_behind(self):
        obs = {
            "player": 0,
            "step": 20,
            "planets": [
                [1, 0, 80.0, 96.0, 1.0, 20, 2],
                [2, 1, 10.0, 10.0, 1.0, 70, 2],
                [3, 2, 90.0, 10.0, 1.0, 70, 2],
                [4, 3, 10.0, 90.0, 1.0, 70, 2],
                [5, -1, 68.0, 96.0, 1.0, 48, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 80.0, 96.0, 1.0, 10, 2],
                [2, 1, 10.0, 10.0, 1.0, 10, 2],
                [3, 2, 90.0, 10.0, 1.0, 10, 2],
                [4, 3, 10.0, 90.0, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_low_production_value_exact_avoids_huge_static_grind(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 93.0, 72.6, 1.0, 32, 2],
                [2, 1, 27.4, 93.0, 1.0, 24, 2],
                [3, 2, 72.6, 7.0, 1.0, 24, 2],
                [4, 3, 7.0, 27.4, 1.0, 24, 2],
                [5, -1, 90.7, 83.8, 2.4, 57, 4],
                [6, -1, 96.6, 61.5, 2.6, 25, 5],
            ],
            "fleets": [
                [101, 1, 27.4, 93.0, -0.5, 2, 26],
            ],
            "initial_planets": [
                [1, 0, 93.0, 72.6, 1.0, 10, 2],
                [2, 1, 27.4, 93.0, 1.0, 10, 2],
                [3, 2, 72.6, 7.0, 1.0, 10, 2],
                [4, 3, 7.0, 27.4, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_production_value_exact_opening_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(61.5 - 72.6, 96.6 - 93.0))
        self.assertEqual(moves[0][2], 26)

    def test_low_production_value_exact_keeps_normal_static_when_nearest_is_light(self):
        obs = {
            "player": 0,
            "step": 12,
            "planets": [
                [1, 0, 93.0, 72.6, 1.0, 32, 2],
                [2, 1, 27.4, 93.0, 1.0, 24, 2],
                [3, 2, 72.6, 7.0, 1.0, 24, 2],
                [4, 3, 7.0, 27.4, 1.0, 24, 2],
                [5, -1, 90.7, 83.8, 2.4, 30, 4],
                [6, -1, 96.6, 61.5, 2.6, 25, 5],
            ],
            "fleets": [
                [101, 1, 27.4, 93.0, -0.5, 2, 26],
            ],
            "initial_planets": [
                [1, 0, 93.0, 72.6, 1.0, 10, 2],
                [2, 1, 27.4, 93.0, 1.0, 10, 2],
                [3, 2, 72.6, 7.0, 1.0, 10, 2],
                [4, 3, 7.0, 27.4, 1.0, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_production_value_exact_opening_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_low_production_value_exact_allows_short_orbiting_prize(self):
        obs = {
            "player": 0,
            "step": 16,
            "planets": [
                [1, 0, 82.0, 66.3, 1.7, 36, 2],
                [2, 1, 33.7, 82.0, 1.7, 24, 2],
                [3, 2, 66.3, 18.0, 1.7, 24, 2],
                [4, 3, 18.0, 33.7, 1.7, 24, 2],
                [5, -1, 84.1, 91.1, 2.4, 69, 4],
                [6, -1, 73.8, 74.4, 2.6, 30, 5],
            ],
            "fleets": [
                [101, 1, 33.7, 82.0, -0.5, 2, 31],
            ],
            "initial_planets": [
                [1, 0, 82.0, 66.3, 1.7, 10, 2],
                [2, 1, 33.7, 82.0, 1.7, 10, 2],
                [3, 2, 66.3, 18.0, 1.7, 10, 2],
                [4, 3, 18.0, 33.7, 1.7, 10, 2],
            ],
            "angular_velocity": 0.0,
        }

        moves = four_player_low_production_value_exact_opening_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(74.4 - 66.3, 73.8 - 82.0))
        self.assertEqual(moves[0][2], 31)

    def test_adaptive_static_expansion_skips_sun_blocked_nearest_target(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 20.0, 50.0, 1.0, 70, 1],
                [2, 1, 80.0, 80.0, 1.0, 70, 1],
                [3, -1, 80.0, 50.0, 1.0, 5, 5],
                [4, -1, 20.0, 90.0, 1.0, 5, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 20.0, 50.0, 1.0, 10, 1],
                [2, 1, 80.0, 80.0, 1.0, 10, 1],
                [3, -1, 80.0, 50.0, 1.0, 5, 5],
                [4, -1, 20.0, 90.0, 1.0, 5, 1],
            ],
            "angular_velocity": 0.0,
        }

        moves = adaptive_static_expansion_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi / 2)
        self.assertEqual(moves[0][2], 35)

    def test_four_player_static_half_uses_value_target_after_productive_exact_signal(self):
        obs = {
            "player": 0,
            "step": 34,
            "planets": [
                [1, 0, 80.0, 90.0, 1.0, 60, 2],
                [2, 1, 10.0, 10.0, 1.0, 30, 3],
                [3, 2, 90.0, 10.0, 1.0, 30, 3],
                [4, 3, 10.0, 90.0, 1.0, 30, 3],
                [5, -1, 78.0, 88.0, 1.0, 80, 1],
                [6, -1, 95.0, 70.0, 1.0, 20, 5],
            ],
            "initial_planets": [
                [1, 0, 80.0, 90.0, 1.0, 10, 2],
                [2, 1, 10.0, 10.0, 1.0, 10, 3],
                [3, 2, 90.0, 10.0, 1.0, 10, 3],
                [4, 3, 10.0, 90.0, 1.0, 10, 3],
            ],
            "fleets": [],
            "angular_velocity": 0.0,
        }
        profile = type(
            "Profile",
            (),
            {
                "launches_toward_neutral": 1,
                "first_neutral_launch_step": 9,
                "average_launch_size": 12.0,
                "average_neutral_target_production": 5.0,
                "neutral_capture_sized_rate": 1.0,
                "launches_toward_orbiting_neutral": 0,
                "high_production_neutral_launches": 1,
            },
        )()
        profiler = type("Profiler", (), {"profiles": {1: profile}})()

        moves = adaptive_static_expansion_moves(parse_observation(obs), profiler=profiler)

        self.assertEqual(len(moves), 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(70.0 - 90.0, 95.0 - 80.0))

    def test_contested_high_value_neutral_overfills_against_enemy_fleet(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 1],
                [2, -1, 80.0, 90.0, 1.0, 5, 1],
                [3, -1, 70.0, 95.0, 2.6, 5, 5],
                [4, 1, 50.0, 95.0, 1.0, 40, 1],
            ],
            "fleets": [
                [10, 1, 60.0, 95.0, 0.0, 4, 20],
            ],
            "angular_velocity": 0.0,
        }

        moves = contested_high_value_neutral_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.atan2(5.0, -20.0))
        self.assertEqual(moves[0][2], 26)

    def test_contested_high_value_neutral_skips_when_own_fleet_inbound(self):
        obs = {
            "player": 0,
            "step": 31,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 70, 1],
                [2, -1, 80.0, 90.0, 1.0, 5, 1],
                [3, -1, 70.0, 95.0, 2.6, 5, 5],
                [4, 1, 50.0, 95.0, 1.0, 40, 1],
            ],
            "fleets": [
                [10, 1, 60.0, 95.0, 0.0, 4, 20],
                [11, 0, 80.0, 92.5, math.atan2(2.5, -10.0), 1, 26],
            ],
            "angular_velocity": 0.0,
        }

        moves = contested_high_value_neutral_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_frontier_logistics_reinforces_planet_before_hostile_arrival(self):
        obs = {
            "player": 0,
            "step": 100,
            "planets": [
                [1, 0, 20.0, 85.0, 1.0, 8, 2],
                [2, 0, 20.0, 65.0, 1.0, 80, 3],
                [3, 0, 10.0, 65.0, 1.0, 24, 1],
                [4, 1, 80.0, 85.0, 1.0, 60, 3],
            ],
            "fleets": [
                [10, 1, 60.0, 85.0, math.pi, 4, 42],
            ],
            "initial_planets": [
                [1, 0, 20.0, 85.0, 1.0, 10, 2],
                [4, 1, 80.0, 85.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 2)
        self.assertAlmostEqual(moves[0][1], math.pi / 2)
        self.assertGreaterEqual(moves[0][2], 12)

    def test_frontier_logistics_sends_backline_surplus_to_underfortified_front(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 55.0, 80.0, 1.0, 8, 4],
                [2, 0, 20.0, 80.0, 1.0, 90, 3],
                [3, 0, 15.0, 65.0, 1.0, 40, 1],
                [4, 1, 75.0, 80.0, 1.0, 60, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [2, 0, 20.0, 80.0, 1.0, 10, 3],
                [4, 1, 75.0, 80.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 2)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertGreaterEqual(moves[0][2], 14)

    def test_frontier_logistics_counts_friendly_inbound_supply(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 55.0, 80.0, 1.0, 8, 4],
                [2, 0, 20.0, 80.0, 1.0, 90, 3],
                [3, 0, 15.0, 65.0, 1.0, 40, 1],
                [4, 1, 75.0, 80.0, 1.0, 60, 3],
            ],
            "fleets": [
                [10, 0, 40.0, 80.0, 0.0, 2, 30],
            ],
            "initial_planets": [
                [2, 0, 20.0, 80.0, 1.0, 10, 3],
                [4, 1, 75.0, 80.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_frontier_logistics_can_disable_passive_supply(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 55.0, 80.0, 1.0, 8, 4],
                [2, 0, 20.0, 80.0, 1.0, 90, 3],
                [3, 0, 15.0, 65.0, 1.0, 40, 1],
                [4, 1, 75.0, 80.0, 1.0, 60, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [2, 0, 20.0, 80.0, 1.0, 10, 3],
                [4, 1, 75.0, 80.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs), allow_passive_supply=False)

        self.assertEqual(moves, [])

    def test_frontier_logistics_keeps_passive_supply_disabled_in_4p(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 55.0, 80.0, 1.0, 8, 4],
                [2, 0, 20.0, 80.0, 1.0, 90, 3],
                [3, 0, 15.0, 65.0, 1.0, 40, 1],
                [4, 1, 75.0, 80.0, 1.0, 60, 3],
                [5, 2, 75.0, 20.0, 1.0, 60, 3],
                [6, 3, 20.0, 20.0, 1.0, 60, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [2, 0, 20.0, 80.0, 1.0, 10, 3],
                [4, 1, 75.0, 80.0, 1.0, 10, 3],
                [5, 2, 75.0, 20.0, 1.0, 10, 3],
                [6, 3, 20.0, 20.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_frontier_logistics_keeps_known_defense_disabled_in_4p(self):
        obs = {
            "player": 0,
            "step": 100,
            "planets": [
                [1, 0, 20.0, 85.0, 1.0, 8, 2],
                [2, 0, 20.0, 65.0, 1.0, 80, 3],
                [3, 0, 10.0, 65.0, 1.0, 24, 1],
                [4, 1, 80.0, 85.0, 1.0, 60, 3],
                [5, 2, 80.0, 20.0, 1.0, 60, 3],
                [6, 3, 20.0, 20.0, 1.0, 60, 3],
            ],
            "fleets": [
                [10, 1, 60.0, 85.0, math.pi, 4, 42],
            ],
            "initial_planets": [
                [1, 0, 20.0, 85.0, 1.0, 10, 2],
                [4, 1, 80.0, 85.0, 1.0, 10, 3],
                [5, 2, 80.0, 20.0, 1.0, 10, 3],
                [6, 3, 20.0, 20.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_frontier_logistics_skips_when_source_cannot_beat_attack_eta(self):
        obs = {
            "player": 0,
            "step": 100,
            "planets": [
                [1, 0, 20.0, 50.0, 1.0, 8, 1],
                [2, 0, 95.0, 95.0, 1.0, 90, 3],
                [3, 0, 90.0, 95.0, 1.0, 40, 1],
                [4, 1, 80.0, 50.0, 1.0, 60, 3],
            ],
            "fleets": [
                [10, 1, 24.0, 50.0, math.pi, 4, 42],
            ],
            "initial_planets": [
                [1, 0, 20.0, 50.0, 1.0, 10, 1],
                [4, 1, 80.0, 50.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = frontier_logistics_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_adaptive_rally_reinforces_owned_planet_under_profiled_attack_when_behind(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 108,
                "planets": [
                    [1, 0, 10.0, 90.0, 1.0, 90, 3],
                    [2, 0, 42.0, 90.0, 1.0, 11, 4],
                    [3, 0, 20.0, 78.0, 1.0, 24, 1],
                    [4, 1, 62.0, 90.0, 1.0, 80, 3],
                    [5, 1, 78.0, 90.0, 1.0, 30, 7],
                ],
                "fleets": [],
                "initial_planets": [
                    [1, 0, 10.0, 90.0, 1.0, 10, 3],
                    [4, 1, 62.0, 90.0, 1.0, 10, 3],
                ],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 109,
                "planets": [
                    [1, 0, 10.0, 90.0, 1.0, 90, 3],
                    [2, 0, 42.0, 90.0, 1.0, 11, 4],
                    [3, 0, 20.0, 78.0, 1.0, 24, 1],
                    [4, 1, 62.0, 90.0, 1.0, 54, 3],
                    [5, 1, 78.0, 90.0, 1.0, 30, 7],
                ],
                "fleets": [
                    [100, 1, 60.9, 90.0, math.pi, 4, 26],
                    [101, 1, 76.9, 90.0, math.pi, 5, 14],
                    [102, 1, 75.8, 90.0, math.pi, 5, 14],
                    [103, 1, 74.7, 90.0, math.pi, 5, 14],
                ],
                "initial_planets": [
                    [1, 0, 10.0, 90.0, 1.0, 10, 3],
                    [4, 1, 62.0, 90.0, 1.0, 10, 3],
                ],
                "angular_velocity": 0.0,
            }
        )
        memory.update(before)
        memory.update(after)

        moves = adaptive_rally_moves(after, profiler=memory.profiler)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertGreaterEqual(moves[0][2], 14)

    def test_adaptive_rally_skips_profiled_attack_while_not_behind(self):
        memory = AgentMemory()
        before = parse_observation(
            {
                "player": 0,
                "step": 108,
                "planets": [
                    [1, 0, 10.0, 90.0, 1.0, 90, 3],
                    [2, 0, 42.0, 90.0, 1.0, 11, 4],
                    [3, 0, 20.0, 78.0, 1.0, 24, 1],
                    [4, 1, 62.0, 90.0, 1.0, 80, 3],
                    [5, 1, 78.0, 90.0, 1.0, 30, 1],
                ],
                "fleets": [],
                "initial_planets": [
                    [1, 0, 10.0, 90.0, 1.0, 10, 3],
                    [4, 1, 62.0, 90.0, 1.0, 10, 3],
                ],
                "angular_velocity": 0.0,
            }
        )
        after = parse_observation(
            {
                "player": 0,
                "step": 109,
                "planets": [
                    [1, 0, 10.0, 90.0, 1.0, 90, 3],
                    [2, 0, 42.0, 90.0, 1.0, 11, 4],
                    [3, 0, 20.0, 78.0, 1.0, 24, 1],
                    [4, 1, 62.0, 90.0, 1.0, 54, 3],
                    [5, 1, 78.0, 90.0, 1.0, 30, 1],
                ],
                "fleets": [
                    [100, 1, 60.9, 90.0, math.pi, 4, 26],
                    [101, 1, 76.9, 90.0, math.pi, 5, 14],
                    [102, 1, 75.8, 90.0, math.pi, 5, 14],
                    [103, 1, 74.7, 90.0, math.pi, 5, 14],
                ],
                "initial_planets": [
                    [1, 0, 10.0, 90.0, 1.0, 10, 3],
                    [4, 1, 62.0, 90.0, 1.0, 10, 3],
                ],
                "angular_velocity": 0.0,
            }
        )
        memory.update(before)
        memory.update(after)

        moves = adaptive_rally_moves(after, profiler=memory.profiler)

        self.assertEqual(moves, [])

    def test_economy_lead_finisher_attacks_enemy_when_expansion_is_done(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 130, 10],
                [2, 0, 10.0, 30.0, 1.0, 90, 8],
                [3, 1, 35.0, 10.0, 1.0, 20, 5],
                [4, 1, 80.0, 80.0, 1.0, 25, 3],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 10],
                [4, 1, 80.0, 80.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = economy_lead_finisher_moves(parse_observation(obs))

        self.assertGreaterEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertGreaterEqual(moves[0][2], 24)

    def test_economy_lead_finisher_skips_when_neutrals_remain(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 130, 10],
                [2, 0, 10.0, 30.0, 1.0, 90, 8],
                [3, 1, 35.0, 10.0, 1.0, 20, 5],
                [4, 1, 80.0, 80.0, 1.0, 25, 3],
                [5, -1, 50.0, 50.0, 1.0, 10, 2],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 10],
                [4, 1, 80.0, 80.0, 1.0, 10, 3],
            ],
            "angular_velocity": 0.0,
        }

        moves = economy_lead_finisher_moves(parse_observation(obs))

        self.assertEqual(moves, [])

    def test_economy_lead_finisher_skips_four_player_games(self):
        obs = {
            "player": 0,
            "step": 120,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 130, 10],
                [2, 1, 35.0, 10.0, 1.0, 20, 5],
                [3, 2, 80.0, 10.0, 1.0, 20, 5],
                [4, 3, 80.0, 80.0, 1.0, 20, 5],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 10.0, 10.0, 1.0, 10, 10],
                [2, 1, 35.0, 10.0, 1.0, 10, 5],
                [3, 2, 80.0, 10.0, 1.0, 10, 5],
                [4, 3, 80.0, 80.0, 1.0, 10, 5],
            ],
            "angular_velocity": 0.0,
        }

        moves = economy_lead_finisher_moves(parse_observation(obs))

        self.assertEqual(moves, [])


if __name__ == "__main__":
    unittest.main()
