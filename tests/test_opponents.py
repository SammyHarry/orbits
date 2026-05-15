import math
import json
import tarfile
import tempfile
from pathlib import Path
import unittest

from orbit_wars_bot.opponents import (
    archived_submission_bot,
    external_file_bot,
    fast_exact_capturer,
    get_opponent,
    nearest_reserved,
    previous_adaptive_static_v2,
    previous_reachable_static_v3,
    productive_orbiting_rusher,
    reinforcement_consolidator,
    starter_static_half,
    value_density,
)


class OpponentZooTests(unittest.TestCase):
    def test_starter_static_half_targets_closest_static_planet(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 90.0, 90.0, 1.0, 50, 1],
                [2, -1, 80.0, 90.0, 1.0, 10, 1],
                [3, -1, 20.0, 20.0, 1.0, 10, 1],
            ],
            "fleets": [],
        }

        moves = starter_static_half(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 3.141592653589793)
        self.assertEqual(moves[0][2], 25)

    def test_get_opponent_resolves_zoo_name(self):
        self.assertIs(get_opponent("zoo:starter_static_half"), starter_static_half)
        self.assertIs(get_opponent("zoo:previous_adaptive_static_v2"), previous_adaptive_static_v2)
        self.assertIs(get_opponent("zoo:fast_exact_capturer"), fast_exact_capturer)
        self.assertIs(get_opponent("zoo:productive_orbiting_rusher"), productive_orbiting_rusher)
        self.assertEqual(get_opponent("starter"), "starter")

    def test_external_file_bot_loads_python_agent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bot.py"
            path.write_text("def agent(obs, config=None):\n    return [[7, 0.25, 9]]\n")

            bot = external_file_bot(path)

            self.assertEqual(bot({"player": 0, "planets": [], "fleets": []}), [[7, 0.25, 9]])

    def test_external_file_bot_loads_notebook_writefile_agent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bot.ipynb"
            notebook = {
                "cells": [
                    {"cell_type": "code", "source": ["print('ignore')\n"]},
                    {
                        "cell_type": "code",
                        "source": [
                            "%%writefile submission.py\n",
                            "def agent(obs):\n",
                            "    return [[3, 0.5, 11]]\n",
                        ],
                    },
                ]
            }
            path.write_text(json.dumps(notebook))

            bot = get_opponent(f"file:{path}")

            self.assertEqual(bot({"player": 0, "planets": [], "fleets": []}), [[3, 0.5, 11]])

    def test_archived_submission_bot_loads_tarball_main_agent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "src"
            source.mkdir()
            (source / "main.py").write_text("def agent(obs, config=None):\n    return [[5, 0.75, 13]]\n")
            path = root / "submission.tar.gz"
            with tarfile.open(path, "w:gz") as tar:
                tar.add(source / "main.py", arcname="main.py")

            bot = get_opponent(f"submission:{path}")

            self.assertEqual(bot({"player": 0, "planets": [], "fleets": []}), [[5, 0.75, 13]])
            self.assertEqual(archived_submission_bot(path)({"player": 1, "planets": [], "fleets": []}), [[5, 0.75, 13]])

    def test_archived_submission_bot_isolates_packaged_orbit_wars_bot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "src" / "orbit_wars_bot"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            (package / "agent.py").write_text("def agent(obs, config=None):\n    return [[8, 0.125, 21]]\n")
            (root / "src" / "main.py").write_text("from orbit_wars_bot.agent import agent\n")
            path = root / "submission.tar.gz"
            with tarfile.open(path, "w:gz") as tar:
                tar.add(root / "src" / "main.py", arcname="main.py")
                tar.add(package, arcname="orbit_wars_bot")

            bot = archived_submission_bot(path)

            self.assertEqual(bot({"player": 0, "planets": [], "fleets": []}), [[8, 0.125, 21]])

    def test_nearest_reserved_skips_target_already_attacked_by_own_fleet(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 50, 1],
                [2, -1, 20.0, 10.0, 1.0, 5, 1],
                [3, -1, 10.0, 20.0, 1.0, 5, 1],
            ],
            "fleets": [
                [10, 0, 15.0, 10.0, 0.0, 1, 20],
            ],
        }

        moves = nearest_reserved(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 1.5707963267948966)

    def test_value_density_prefers_higher_production_target(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 60, 1],
                [2, -1, 20.0, 10.0, 1.0, 5, 1],
                [3, -1, 30.0, 10.0, 2.6, 5, 5],
            ],
            "fleets": [],
        }

        moves = value_density(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 20)

    def test_fast_exact_capturer_sends_target_ships_plus_one(self):
        obs = {
            "player": 0,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 20, 1],
                [2, -1, 20.0, 10.0, 1.0, 5, 3],
                [3, -1, 80.0, 90.0, 1.0, 1, 1],
            ],
            "fleets": [],
        }

        moves = fast_exact_capturer(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 6)

    def test_reinforcement_consolidator_stacks_frontier_planet(self):
        obs = {
            "player": 0,
            "step": 40,
            "planets": [
                [1, 0, 10.0, 10.0, 1.0, 80, 1],
                [2, 0, 30.0, 10.0, 1.0, 20, 3],
                [3, 1, 45.0, 10.0, 1.0, 40, 2],
            ],
            "fleets": [],
        }

        moves = reinforcement_consolidator(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertGreaterEqual(moves[0][2], 12)

    def test_productive_orbiting_rusher_prefers_high_production_exact_capture(self):
        obs = {
            "player": 0,
            "step": 2,
            "planets": [
                [1, 0, 10.0, 50.0, 1.0, 19, 1],
                [2, -1, 20.0, 50.0, 1.0, 18, 5],
                [3, -1, 90.0, 90.0, 1.0, 1, 1],
            ],
            "fleets": [],
        }

        moves = productive_orbiting_rusher(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)
        self.assertEqual(moves[0][2], 19)

    def test_previous_adaptive_static_v2_can_choose_sun_blocked_value_target(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 1.0, 50.0, 1.0, 70, 1],
                [2, 1, 99.0, 99.0, 1.0, 70, 1],
                [3, -1, 99.0, 50.0, 1.0, 10, 5],
                [4, -1, 1.0, 99.0, 1.0, 45, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 1.0, 50.0, 1.0, 10, 1],
                [2, 1, 99.0, 99.0, 1.0, 10, 1],
            ],
        }

        moves = previous_adaptive_static_v2(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], 0.0)

    def test_previous_reachable_static_v3_skips_sun_blocked_target(self):
        obs = {
            "player": 0,
            "step": 30,
            "planets": [
                [1, 0, 1.0, 50.0, 1.0, 70, 1],
                [2, 1, 99.0, 99.0, 1.0, 70, 1],
                [3, -1, 99.0, 50.0, 1.0, 10, 5],
                [4, -1, 1.0, 99.0, 1.0, 45, 1],
            ],
            "fleets": [],
            "initial_planets": [
                [1, 0, 1.0, 50.0, 1.0, 10, 1],
                [2, 1, 99.0, 99.0, 1.0, 10, 1],
            ],
        }

        moves = previous_reachable_static_v3(obs)

        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][0], 1)
        self.assertAlmostEqual(moves[0][1], math.pi / 2)


if __name__ == "__main__":
    unittest.main()
