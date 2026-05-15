# Orbit Wars Big-Jump Game Plan

Updated: 2026-05-08

## Current Diagnosis

The local heuristics are good enough to beat starter-style bots, but leaderboard movement shows we are not learning the strongest opponent policies yet. v6 added safer timing and phase infrastructure, but it did not outperform v3/v4 materially on public score. That means the next jump should come from better information and policy adaptation, not another small threshold tweak.

## Core Principles

- Keep deterministic safety gates: legality, sun/board safety, ship reserves, no obvious moving-target misses.
- Learn ranking and thresholds offline, then distill into compact pure-Python JSON weights.
- Separate policy questions from mechanics: first decide what protocol is active, then decide target/source/ship count.
- Use continuous phase weights, not hard stage cliffs. Early/mid/late are signals, not separate codebases.
- Benchmark every runtime behavior against previous submissions and opponent zoo before submission.

## Big-Jump Tracks

### 1. Opponent Policy Modeling

Goal: learn what strong opponents do before and after our current first capture.

Implementation steps:

1. Download all available replays for our submissions once Kaggle episode access works.
2. Build action-labeled examples from replay winners, excluding our team name.
3. Train sequence-conditioned candidate rankers from those examples.
4. Distill to `graph_sequence_predictor.json` only if it improves the benchmark matrix.
5. Add opponent clusters from memory: fast-expander, value-density, sniper, aggressive attacker, turtle/producer.

Success metric:

- Improves against `zoo:value_density` and `zoo:previous_reachable_static_v3` without dropping starter/static below current baseline.

### 2. Explainable Decisions

Goal: know why each local decision happened so we can fix policy errors instead of guessing.

Implementation steps:

1. Add a trace utility that reports selected mission, phase weights, candidate scores, required ships, travel, and rejection reasons.
2. Run traces on loss seeds and replay snapshots.
3. Tag bad decisions as one of: late expansion, bad target value, unsafe target, weak defense, over-reserve, long-travel waste, duplicate target, missed counterattack.
4. Convert the repeated tags into tests or benchmark assertions.

Success metric:

- Every failed local seed has a concrete failure category, not just a final loss.

### 3. First Useful Capture Optimization

Goal: improve opening tempo without donating partial attacks.

Current implementation:

- `tools/benchmark_matrix.py` now reports `first_capture_rate` and `avg_first_capture_step`.

Next implementation:

1. Compare our first capture step against opponents in the same game, not only absolute step.
2. Add a `first_capture_delta` metric: our first gain step minus fastest opponent gain step.
3. Tune exact-capture opener only on productive static neutrals.
4. Reject any opener that improves first-capture timing but lowers win rate in 4p.

Success metric:

- Faster 2p first capture while preserving current 4p baseline.

### 4. Phase-Aware Protocol Blending

Current implementation:

- `PhaseContext` outputs continuous `expansion`, `contest`, `attack`, `defense`, `endgame`, and `travel_urgency` weights.
- Fallback scoring uses these weights for neutral/enemy priority and travel penalty.

Next implementation:

1. Add phase weights to graph candidate features so learned rankers can use them.
2. Use phase to tune reserves continuously instead of hard `step < 100`, `step < 300` cutoffs.
3. Only add reinforcement protocol after it is delayed behind static opener and gated by phase/ETA. The first broad reinforcement attempt regressed 4p and was removed.

Success metric:

- No baseline regression; better late-game survival in traced losses.

### 5. Forward Simulation / Counter-Capture Planning

Goal: stop taking planets that are immediately cheap for opponents to steal.

Implementation steps:

1. Estimate enemy reaction time to each neutral target.
2. Score post-capture garrison after our arrival.
3. Penalize captures where opponent can arrive soon with a smaller or equal fleet.
4. Overfill only high-value contested neutrals where post-capture survival is worth it.

Success metric:

- Better results against value-density/sniper opponents.

### 6. Offline Learning Pipeline

Goal: make learning real but still submission-safe.

Pipeline:

1. `download_kaggle_replays.py` -> replay JSONs.
2. `collect_sequence_data.py` / `collect_replay_data.py` -> JSONL examples.
3. Train compact sequence/edge rankers.
4. Run local matrix including previous-model opponents.
5. Export JSON model into submission only if it passes benchmark gates.

Hard rule:

- No heavy runtime PyTorch/GNN in Kaggle episodes. Use GPU only offline; submit distilled JSON weights.

## Submission Gate

Submit only if:

- Full tests pass.
- 2p/4p smoke matrix does not regress starter/static/previous-v3.
- At least one target metric improves: public-score proxy, value-density win rate, previous-v3 win rate, first-capture delta, or traced failure category.

