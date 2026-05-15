# Orbit Wars Bot

Repo for Kaggle Orbit Wars experiments. The current submission path is a deterministic heuristic baseline with graph-style candidate features. The learning path is set up so a model can rank candidate launch edges later while the rule code still handles legality, ship counts, and geometry.

## Structure

- `main.py` - Kaggle entrypoint exporting `agent`.
- `src/orbit_wars_bot/game.py` - observation parsing, models, speed, and geometry helpers.
- `src/orbit_wars_bot/graph_features.py` - turns each owned planet into graph candidate rows.
- `src/orbit_wars_bot/heuristic.py` - baseline target scoring and ship-count rules.
- `src/orbit_wars_bot/planning.py` - forward combat forecast, fleet destination estimates, and keep-needed reserves.
- `src/orbit_wars_bot/memory.py` - reset-safe per-game memory and opponent profiling.
- `src/orbit_wars_bot/missions.py` - deterministic high-level missions such as starter-style static expansion.
- `src/orbit_wars_bot/opponents.py` - local opponent zoo for repeatable benchmarks.
- `src/orbit_wars_bot/agent.py` - default agent orchestration.
- `src/orbit_wars_bot/graph_model.py` - lightweight learned scorer interface.
- `src/orbit_wars_bot/graph_sequence.py` - compact sequence-conditioned scorer for offline opponent-model experiments.
- `tools/simulate.py` - local match runner when `kaggle-environments` is installed.
- `tools/export_submission.py` - creates a Kaggle-ready `submission.tar.gz`.
- `ORBIT_WARS_CONTEXT.md` - competition and rule notes.

## Local Commands

Run unit tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Install local package for scripts:

```bash
python3 -m pip install -e .
```

Run a local game after installing `kaggle-environments`:

```bash
python3 tools/simulate.py --opponent random --seed 42
```

Run a small seed-batch benchmark:

```bash
python3 tools/benchmark.py --games 10 --opponent random
python3 tools/benchmark.py --games 20 --seed-start 500 --opponent starter
python3 tools/benchmark.py --games 10 --opponent zoo:value_density
python3 tools/benchmark_matrix.py --games 10 --seed-start 500 --players 2 4 --jobs 8
```

The benchmark matrix reports first-capture timing plus average owned production
and total ships at steps 50, 100, and 200, using final state when a game ends earlier.
`tools/benchmark_matrix.py`, `tools/benchmark_games.py`, and
`tools/hard_scorecard.py` default to parallel workers; pass `--jobs 1` when
debugging a single deterministic run.

Run the harder submit-gate scorecard:

```bash
python3 tools/hard_scorecard.py --profile smoke --output runs/hard_scorecard_smoke.csv --jobs 8
python3 tools/hard_scorecard.py --profile gauntlet --output runs/hard_scorecard_gauntlet.csv --jobs 8
python3 tools/hard_scorecard.py --profile hard --output runs/hard_scorecard_hard.csv --jobs 8
python3 tools/hard_scorecard.py --profile elite --output runs/hard_scorecard_elite.csv --jobs 8
```

The scorecard uses aspirational targets and is allowed to be red. `pytest`
remains for deterministic invariants; this tool is for finding the gap to the
leaderboard and deciding whether a candidate deserves a submission.
The `gauntlet` profile is a faster submit filter built from known loss-bank
seeds and the `zoo:productive_orbiting_rusher` top-public proxy.
The `elite` profile is intentionally harder and may be red. It combines
out-of-sample seeds `620-639` with perfect-score targets on the known 4p loss
banks. Use it after a candidate already passes smoke, gauntlet, and the archive
gate.

Compare the current source against archived submission packages:

```bash
python3 tools/archive_gate.py --players 2 4 --seeds 600-609
```

This imports archived bots under unique package names, avoiding Python module
cache collisions with the current `orbit_wars_bot` source.

Create submission bundle:

```bash
python3 tools/export_submission.py
```

Collect heuristic-labeled imitation examples after installing `kaggle-environments`:

```bash
python3 tools/collect_imitation_data.py --games 20 --output imitation_examples.jsonl
```

Train a lightweight scorer and include it in the next submission bundle:

```bash
python3 tools/train_graph_scorer.py imitation_examples.jsonl --output graph_scorer.json
python3 tools/export_submission.py
```

If `graph_scorer.json` exists at the repo root, the export tool bundles it as `orbit_wars_bot/graph_scorer.json` and the agent loads it automatically.

Download public replays after Kaggle auth is configured:

```bash
kaggle auth login
kaggle competitions episodes <SUBMISSION_ID>
python3 tools/download_kaggle_replays.py --episode-id <EPISODE_ID> --output-dir replays
```

Collect local or replay-derived sequence examples and train the compact opponent/strategy predictor:

```bash
# Local rollout data:
python3 tools/collect_sequence_data.py --games 20 --output sequence_examples.jsonl

# Or Kaggle replay data:
python3 tools/collect_replay_data.py replays --output sequence_examples.jsonl

python3 tools/train_graph_sequence.py sequence_examples.jsonl --output graph_sequence_predictor.json
python3 tools/export_submission.py
```

If `graph_sequence_predictor.json` exists at the repo root, the export tool bundles it as `orbit_wars_bot/graph_sequence_predictor.json` and the agent combines it with the heuristic/scorer ranking.

Collect and train graph-augmented edge-ranker experiments:

```bash
python3 tools/collect_graph_edge_data.py --games 20 --opponent zoo:value_density --output graph_edge_examples.jsonl
python3 tools/train_graph_edge_ranker.py graph_edge_examples.jsonl --output graph_edge_ranker.json
```

`graph_edge_ranker.json` is currently an offline experiment artifact. It is not bundled into the submission until a runtime integration beats the benchmark matrix.

Build first-launch rows from public replay files for opening-book and imitation analysis:

```bash
python3 tools/build_first_launch_dataset.py replays/top_public --winner-only --exclude-team "Sam Harrington" --output runs/top_public_first_launches.jsonl
```

Find inefficient same-step duplicate neutral launches:

```bash
python3 tools/analyze_overcommitment.py replays/top_public --max-step 120 --output runs/top_public_overcommitment.csv
```

Analyze replay first launches as generated opening columns:

```bash
python3 tools/analyze_opening_columns.py replays/top_public --winner-only --max-target-ships 100 --max-distance 150 --output runs/opening_column_analysis.csv
```

This turns the large launch space into ranked source-target-ship columns. By
default it includes exact captures plus partial pressure launches against
valuable high-production targets. Add `--no-partial-targets` for exact-capture
only analysis, or `--require-likely-hit` to use the stricter runtime-style
orbiting-target filter.

Group first launches by exact map signature and player slot:

```bash
python3 tools/analyze_map_openings.py replays/top_public --winner-only --output runs/map_opening_summary.csv
```

This is for map-book and opening diagnostics. Most public replay maps are unique,
so exact signatures are mainly useful for replay review and for building feature
clusters before any runtime opening book.

Search small replay-imitation tweaks around the baseline opening-column score:

```bash
python3 tools/search_opening_score_weights.py replays/top_public --winner-only --output runs/offline_models/opening_ranker_grid.json
python3 tools/analyze_opening_columns.py replays/top_public --winner-only --max-target-ships 100 --max-distance 150 --ranker runs/offline_models/opening_ranker_grid.json --output runs/opening_column_analysis_ranked.csv
```

Submit the generated tarball:

```bash
kaggle competitions submit orbit-wars -f submission.tar.gz -m "heuristic graph scaffold v0"
```

## Current Agent

The baseline is intentionally conservative:

- Parses dict or object observations.
- Uses a 2p capture-aware static opener: half-send when it captures, exact-send when half would weaken a neutral, and skip when neither is safe.
- Lets the very early 2p exact-capture opener take medium-ETA orbiting production targets when the intercept remains inside the stricter hit-safety gate.
- Keeps the starter-style static half-expansion in 4p where broad tempo changes have regressed local guardrails, with a narrow enemy-signaled exact opener for production-4+ static neutrals.
- Adds a narrow 4p low-source exact opener for production-1 starts that can immediately capture a nearby static production-3 neutral.
- Adds a narrow 4p low-source orbiting exact opener for production-1 starts that would otherwise wait for a 20-ship half-send while a close production-3 moving neutral is capturable.
- Adds a narrow 4p stalled exact follow-up: when static-half has no legal launch and an enemy is ahead on production, exactly capture nearby static productive neutrals instead of waiting for a 20-ship half-send, unless the opponent profile is already showing large value-density waves.
- Adds a narrow 4p orbiting-bridge opener for weak low-production starts: exact-capture nearby high-production moving neutrals when the intercept is short and not blocked by an unsafe foreground planet; production-2 sources require an enemy launch signal.
- Adds a narrow 2p low-source opener that can take production-3 static neutrals before an enemy launch signal when the source itself is only production 1.
- Adds a narrow 2p early pressure opener that sends 10 ships immediately into close production-5 neutrals with modest garrisons when the normal exact-capture/static opener would otherwise wait.
- Adds a narrow 2p exact-bank opener for the first launch: if a low/medium-production source has just enough ships to capture a modest static neutral, it sends `target.ships + 1` immediately instead of waiting for a 20-ship or half-send threshold.
- Allows a narrow 2p fallback unlock only when the static opener is stalled and phase signals say we are already behind.
- Builds candidate target edges for each owned planet.
- Scores neutral and enemy planets by production value, travel cost, ownership, static/orbiting status, comet penalty, and sun-risk penalty.
- Uses a 110-turn combat forecast to reserve `keep_needed` ships for defense before spending surplus.
- Uses source-specific safe spend limits so an unaffordable high-value target cannot block a smaller safe capture.
- Uses reset-safe opponent memory to profile launch volume, aggression, neutral expansion, and pressure on planets.
- Classifies visible opponent behavior into deterministic archetypes such as fast exact capturer, aggressor, and consolidator for replay analysis and future policy switches.
- Sends a planned capture amount that accounts for target production during travel, with `20` as the minimum attack size.
- Uses intercept aiming for orbiting targets and a safe fallback angle when a direct high-value shot crosses the sun.

This is not expected to beat strong public agents yet. Its purpose is to provide a clean substrate for testing geometry, feature generation, and learned candidate ranking.

## Opponent Zoo

The local zoo mirrors public-notebook agent families without depending on those notebooks at runtime:

- `zoo:starter_static_half` - official-starter-style static target expansion.
- `zoo:nearest_sniper` - nearest non-owned target capture.
- `zoo:nearest_reserved` - nearest capture while skipping targets already attacked by own fleets.
- `zoo:nearest_avoid_sun` - nearest capture with direct sun-crossing shots filtered out.
- `zoo:value_density` - production/value over distance and ship cost.
- `zoo:fast_exact_capturer` - immediate exact neutral captures using target ships plus one.
- `zoo:reinforcement_consolidator` - stacks ships onto a front-line owned planet after expansion.

`missions.contested_high_value_neutral_moves` is kept as an experimental counter for value-density-style attacks, but it is not enabled in the default agent because local benchmarks showed it damaged the starter matchup more than it helped.

`missions.frontier_logistics_moves` is also experimental. It implements the
frontline/backline idea: match known hostile inbound fleets from a closer safe
source, and optionally move surplus from backline planets to under-garrisoned
frontier planets. It is not enabled in the default agent yet because passive
fortification over-defended 4p starter/static games and active-only defense was
a local wash.

`opening.generate_opening_columns` is an offline column-generation experiment:
it turns the continuous launch action space into a compact list of
source-target-ship columns, including exact captures and optional partial
pressure launches. `opening.optimize_opening_columns` can then solve a small
non-conflicting set-packing selection over those columns. Both are currently
used for replay analysis and small guarded opener tests; broad runtime column
policies still need benchmark proof before submission.

## Graph-Learning Direction

Recommended next stage:

1. Generate decision rows from many seeded games.
2. Label candidates using the heuristic or stronger rollouts.
3. Train an edge scorer over `self_features + global_features + candidate_features`.
4. Train a first lightweight scorer with `tools/train_graph_scorer.py examples.jsonl --output graph_scorer.json`.
5. Export small JSON weights or a compact PyTorch state dict.
6. Keep deterministic execution for ship counts, sun avoidance, and validity checks.

GNN-RL experiment to try later:

- Reference: [Using Graph Neural Networks in Reinforcement Learning: A Practical Guide](https://iclr-blogposts.github.io/2026/blog/2026/rl-with-gnns/).
- Treat planets/comets as nodes and candidate launches as directed edges.
- Use edge features for distance, travel time, required ships, production value, sun risk, owner relation, enemy pressure, and duplicate-target pressure.
- Use invalid-action masks rather than learning penalties for illegal or unsafe launches.
- Train offline first as an edge-ranker from heuristic/self-play/replay labels, then distill into compact JSON weights for the submission.
- Do not make full online PPO the next step; it is likely slower and less reliable than improving the masked planner plus offline ranking.
