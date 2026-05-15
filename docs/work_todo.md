# Orbit Wars Work / To-Do List

Last reviewed: 2026-05-08

## Current State

- [x] Repo scaffold exists with `main.py`, package code under `src/orbit_wars_bot/`, tools, docs, and `unittest` coverage.
- [x] Kaggle-ready entrypoint exports `agent`.
- [x] Deterministic baseline handles observation parsing, geometry, sun checks, candidate generation, heuristic target scoring, and ship-count planning.
- [x] Opening mission uses adaptive static-half expansion: selective value targeting in 2-player games, nearest-static behavior in 4-player games.
- [x] Defensive planning reserves source ships with a 110-turn combat forecast and source-specific safe spend limits.
- [x] Reset-safe memory/profiling tracks enemy launch volume, aggression, expansion, and planet pressure.
- [x] Local opponent zoo exists for repeatable benchmarks against starter, nearest, reserved, avoid-sun, and value-density styles.
- [x] Imitation/scorer pipeline exists: collect examples, train `graph_scorer.json`, bundle it automatically, and use heuristic safety fallback at runtime.
- [x] Sequence-conditioned scorer pipeline exists: collect replay/local sequence examples, train `graph_sequence_predictor.json`, bundle it automatically, and combine it with candidate scoring.
- [x] Graph snapshot / graph-edge ranker experiment exists offline, but is not integrated into the submitted runtime.
- [x] `submission.tar.gz` currently bundles the package plus `graph_scorer.json` and `graph_sequence_predictor.json`.
- [x] Latest checked Kaggle submission is `52439134`, `adaptive 2p static opener v2`, complete with public score `698.4`.

## Immediate Review Items

- [ ] Decide whether the current default should stay as adaptive static opener plus scorer/sequence predictor, or whether the scorer should be disabled for a control submission.
- [ ] Compare the currently bundled `submission.tar.gz` against the exact source tree before the next submit, since all source files are still untracked in Git.
- [ ] Decide whether ignored artifacts `graph_scorer.json` and `graph_sequence_predictor.json` should stay ignored or be committed as reproducible submitted weights.
- [ ] Decide whether to commit the repo now as the baseline checkpoint before more experiments.

## High-Priority Engineering Work

- [ ] Add neutral safety labels: safe, contested, unsafe, based on our arrival, enemy reaction time, and post-capture garrison.
- [ ] Add explicit reinforcement / redistribution moves so surplus ships can move from safe rear planets to front or high-value influence points.
- [ ] Add mission categories before generic capture: defend/rescue, redistribute/supply, safe neutral, contested neutral with anti-snipe overfill, enemy attack, and finishing attack.
- [ ] Improve source-specific surplus under candidate outgoing moves instead of relying only on static reserve plus known incoming fleets.
- [ ] Add phase/map characterization features for opening, midgame, endgame, sun occlusion, static clusters, rich neutral distance, and contested central planets.
- [ ] Use opponent profiling to shift thresholds instead of enabling contested-neutral logic globally.

## Benchmark / Experiment Work

- [ ] Run a broader benchmark matrix before any new submission: at minimum seeds `500-509` and `600-619`, 2-player and 4-player, against starter/static, nearest variants, and value-density.
- [ ] Save benchmark CSVs with the submission/message they correspond to so results can be traced later.
- [ ] Build a control matrix comparing: heuristic only, heuristic plus graph scorer, heuristic plus sequence predictor, and both predictors.
- [ ] Tune heuristic constants by seed-batch benchmarks instead of one-off coefficient edits.
- [ ] Keep small-neutral and contested-high-value missions as opt-in experiments until they stop regressing starter/static-half matchups.
- [ ] Use replay-derived examples to train sequence/action labels, then compare against heuristic-labeled local examples.
- [ ] Try graph-edge ranker runtime integration only after the offline `graph_edge_ranker.json` improves the benchmark matrix.

## Submission / Kaggle Work

- [ ] Check public leaderboard/submission table after each submit and record submission id, message, score, and bundle contents.
- [ ] Mine episodes/replays from strong and weak matchups, especially losses against value-density or public hybrid planners.
- [ ] Keep the submission path dependency-free during evaluation; optional PyTorch/Numpy should remain training-only.
- [ ] Do not use network access during evaluated episodes.
- [ ] Preserve daily submission slots for benchmarked candidates only.

## Cleanup / Repo Hygiene

- [ ] Make the first Git commit once the baseline checkpoint is approved.
- [ ] Consider adding a generated-artifact manifest or README note explaining which ignored JSON files were used for a given submission.
- [ ] Remove or archive stale local logs/replays/runs when they are no longer needed.
- [ ] Keep `ORBIT_WARS_CONTEXT.md` updated with exact benchmark dates, seed ranges, and submission ids.
- [ ] Keep tests focused; run the unit suite only when changes are complex enough to justify it, per project instructions.
