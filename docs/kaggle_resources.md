# Kaggle Resources

Current account state:

- Kaggle CLI OAuth works for `samharrington1`.
- `orbit-wars` entry is accepted.
- Current known submission: `52435633` (`hybrid planning profiler sequence v1`), submitted 2026-05-07 UTC.
- Official competition kit is downloaded under `kaggle-data/orbit-wars/` and ignored by git.

Useful commands:

```bash
.venv/bin/kaggle competitions list -s "orbit wars"
.venv/bin/kaggle competitions files orbit-wars
.venv/bin/kaggle competitions download orbit-wars -p kaggle-data --force
.venv/bin/kaggle competitions leaderboard orbit-wars -s
.venv/bin/kaggle kernels list --competition orbit-wars --page-size 20
```

After a submission exists:

```bash
.venv/bin/kaggle competitions submissions orbit-wars
.venv/bin/kaggle competitions episodes <SUBMISSION_ID>
.venv/bin/kaggle competitions replay <EPISODE_ID> -p replays
.venv/bin/kaggle competitions logs <EPISODE_ID> 0 -p logs
python3 tools/collect_replay_data.py replays --output sequence_examples.jsonl
python3 tools/train_graph_sequence.py sequence_examples.jsonl --output graph_sequence_predictor.json
python3 tools/export_submission.py
```

Public notebook themes pulled into ignored `kaggle-data/kernels/`:

- `woosungyoon/how-to-create-a-baseline`: baseline/tutorial missions, static aiming, submit workflow.
- `melccoro/orbit-wars-step-by-step-agent-dev-ablation`: nearest capture, in-flight target reservation, sun-avoid filters, value/distance target selection, comet/defense ablations.
- `pascalledesma/orbitwork-v14`: larger hybrid planner with mission priorities, reinforcement, defense, capture, attack, and comet handling.
- `konbu17/orbit-wars-rule-base-ml-shot-validator-hybrid`: rule-base + ML shot-validator hybrid, candidate-shot validation before launch.
- `karnakbaevarthur/orbit-wars-2026-neural-network`: neural-network/PPO experiment, useful only as offline inspiration unless distilled into small JSON weights.
- Replay download and replay-to-pandas utilities: useful for imitation/RL datasets.

Local opponent zoo entries derived from the public notebook patterns:

```bash
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:starter_static_half
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:nearest_sniper
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:nearest_reserved
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:nearest_avoid_sun
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:value_density
PYTHONPATH=src python3 tools/benchmark.py --opponent zoo:productive_orbiting_rusher
PYTHONPATH=src python3 tools/benchmark_matrix.py --games 10 --seed-start 500 --players 2 4 --jobs 8
PYTHONPATH=src python3 tools/hard_scorecard.py --profile gauntlet --jobs 8
```

Recent benchmark note:

- Proactive or reactive high-value neutral contest missions hurt the starter/static-half matchup on seeds `500-509`.
- Keep those missions experimental until an opponent-profile gate can distinguish value-density behavior without firing against starter-like agents.

Known access limits:

- `kaggle competitions topics --competition orbit-wars` currently returns `403` for discussion topic API access even after joining.
- Public kernels and leaderboard are available through the CLI.
- Episode/replay mining requires at least one submission ID.
