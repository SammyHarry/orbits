import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from leaderboard_bot_scorecard import DEFAULT_BOTS, GameJob, _run_jobs


def _enabled() -> bool:
    return os.getenv("ORBIT_WARS_RUN_LEADERBOARD_TESTS", "").lower() in {"1", "true", "yes"}


@unittest.skipUnless(_enabled(), "set ORBIT_WARS_RUN_LEADERBOARD_TESTS=1 to run downloaded leaderboard bot matches")
class LeaderboardBotScorecardTests(unittest.TestCase):
    def test_current_agent_against_downloaded_1000_plus_bots(self):
        bot_paths = tuple(_bot_paths())
        missing = [path for path in bot_paths if not path.exists()]
        if missing:
            self.skipTest("missing downloaded leaderboard bots: " + ", ".join(str(path) for path in missing))

        seeds = tuple(_seeds())
        jobs = [GameJob(bot_path=bot, players=2, seed=seed) for bot in bot_paths for seed in seeds]
        rows = _run_jobs(jobs, workers=int(os.getenv("ORBIT_WARS_LEADERBOARD_JOBS", "1")))
        wins = sum(1 for row in rows if isinstance(row["reward"], (float, int)) and row["reward"] > 0)
        target = int(os.getenv("ORBIT_WARS_LEADERBOARD_TARGET_WINS", "0"))

        summary = ", ".join(f"{row['bot']} seed {row['seed']} -> {row['result']}" for row in rows)
        self.assertGreaterEqual(wins, target, f"wins={wins}/{len(rows)} target={target}; {summary}")


def _bot_paths() -> list[Path]:
    raw = os.getenv("ORBIT_WARS_LEADERBOARD_BOTS")
    if not raw:
        return list(DEFAULT_BOTS)
    return [Path(part).expanduser() for part in raw.split(os.pathsep) if part]


def _seeds() -> list[int]:
    raw = os.getenv("ORBIT_WARS_LEADERBOARD_SEEDS", "620")
    seeds: list[int] = []
    for part in raw.replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            step = 1 if end >= start else -1
            seeds.extend(range(start, end + step, step))
        else:
            seeds.append(int(part))
    return seeds


if __name__ == "__main__":
    unittest.main()
