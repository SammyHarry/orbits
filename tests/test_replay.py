import json
import tempfile
import unittest
from pathlib import Path

from orbit_wars_bot.replay import iter_replay_agent_steps, load_replay


class ReplayTests(unittest.TestCase):
    def test_load_replay_extracts_agent_observations_and_actions(self):
        replay = {
            "steps": [
                [
                    {"observation": {"player": 0, "step": 0}, "action": []},
                    {"observation": {"player": 1, "step": 0}, "action": []},
                ],
                [
                    {"observation": {"player": 0, "step": 1}, "action": [[1, 0.0, 20]]},
                    {"observation": {"player": 1, "step": 1}, "action": []},
                ],
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.json"
            path.write_text(json.dumps(replay))

            loaded = load_replay(path)
            rows = list(iter_replay_agent_steps(loaded))

        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2].player_index, 0)
        self.assertEqual(rows[2].observation["step"], 1)
        self.assertEqual(rows[2].action, [[1, 0.0, 20]])


if __name__ == "__main__":
    unittest.main()
