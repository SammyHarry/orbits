import tempfile
from pathlib import Path
import unittest

from orbit_wars_bot.submission import submission_manifest


class SubmissionTests(unittest.TestCase):
    def test_manifest_includes_graph_scorer_and_sequence_predictor_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.py").write_text("from orbit_wars_bot import agent\n")
            package = root / "src" / "orbit_wars_bot"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            (package / "agent.py").write_text("")
            (root / "graph_scorer.json").write_text("{}\n")
            (root / "graph_sequence_predictor.json").write_text("{}\n")

            manifest = dict(submission_manifest(root))

            self.assertIn("main.py", manifest)
            self.assertIn("orbit_wars_bot/agent.py", manifest)
            self.assertIn("orbit_wars_bot/graph_scorer.json", manifest)
            self.assertIn("orbit_wars_bot/graph_sequence_predictor.json", manifest)


if __name__ == "__main__":
    unittest.main()
