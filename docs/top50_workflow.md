# Orbit Wars Top-50 Workflow

Current target: top 50 is roughly 1200+ public score as of May 10, 2026. Our best current public submission is v15 at 687.7 in the May 11 00:46 UTC Kaggle CLI poll. The goal is not one clever patch. We need a repeatable improvement system that finds and validates policy changes faster than manual replay watching.

## Core Principle

Use a strong deterministic bot as the spine, then add learned/adaptive pieces only when they are:

- Distilled into small submission-safe artifacts.
- Measurably better in a local ladder.
- Confirmed against public replay symptoms.
- Easy to disable if they regress.

Do not ship opaque ML directly into the agent unless it improves the benchmark matrix and replay-derived metrics.

## What Strong Bot Competitors Usually Do

Patterns from similar contests:

- Build a deterministic planner first, because it is debuggable and fast.
- Use replays to discover opponent archetypes and failure modes.
- Maintain a local opponent zoo and self-play ladder.
- Tune many constants automatically rather than by intuition.
- Use ML as an advisor or ranker, not as the entire policy, unless the environment is built for large-scale RL.
- Track first useful objective timing, not only final win/loss.
- Keep a submission rollback ladder because public ratings are noisy.

## Immediate Diagnosis From Our Data

Recent public replay summaries:

- v14 launched earlier than v8 but captured later relative to opponents.
- v14 first-capture delta: +7.4.
- v8 first-capture delta: -3.0.
- The rejected graph-sequence predictor created some low-quality early/fallback launches.
- v15 is the current public-score leader in our submission ladder. Later v16-v20 submissions have not beaten it after settling.

Current conclusion:

- v15 has the best public score so far in our submission ladder: `52522105`, public score `687.7` in the May 11 00:46 UTC poll.
- v8 remains close at `682.2`, while v16 is `634.4`, v17 is `612.7`, v18 is `577.5`, and v20 is `602.1` in later polling.
- The early reads for v16-v18 and v20 were misleading/noisy; after more games they remained below v15.
- The local default runtime is v15-shaped guardrails plus post-v15 local fixes, so do not assume the current tarball reproduces any live submission until it is freshly exported.
- v8 remains a useful replay-behavior baseline for first-capture timing.
- The next work should focus on public replay imitation and local opponent zoo quality, not adding another generic planner branch.

## Daily Workflow

### 1. Pull Public Signals

Run after each submission has enough games:

```bash
.venv/bin/kaggle competitions submissions orbit-wars | head -12
.venv/bin/kaggle competitions episodes <SUBMISSION_ID> -v > runs/kaggle_recent/<tag>_episodes.csv
```

Download a fixed sample:

```bash
mkdir -p replays/<tag>
tail -n +2 runs/kaggle_recent/<tag>_episodes.csv | head -20 | cut -d, -f1 | while read episode; do
  .venv/bin/kaggle competitions replay "$episode" -p replays/<tag> -q
done
```

Summarize:

```bash
PYTHONPATH=src .venv/bin/python tools/analyze_replays.py replays/<tag> --output runs/kaggle_recent/replay_policy_summary_<tag>.csv
```

Track:

- Public score.
- First launch step.
- First capture step.
- First capture delta.
- Expansion/aggression/reinforcement rates.
- First launch target production, ships, and distance.
- Win/loss split by 2p vs 4p when detectable.

### 2. Promote/Demote Candidates

Keep three active baselines:

- `public_best`: current highest public score, currently live v15.
- `local_best`: best hard matrix candidate, currently v13/v15 family.
- `experimental`: current patch under test.

Promotion rule:

- A candidate must beat or tie local hard matrix.
- It must improve at least one replay symptom.
- It must not add unexplained public-risk behavior.

Demotion rule:

- If public score falls and replay metrics worsen, archive the artifact and remove it from the active package.

### 3. Improve Local Opponent Zoo

The local zoo is currently too weak. Build these archetypes from public replay summaries:

- Fast exact capturer: first launch step 1-5, exact neutral captures.
- High aggression attacker: many enemy-target launches after first expansion.
- Reinforcement/consolidator: high own-launch rate, builds front-line stacks.
- Value-density expander: production-over-cost target selection.
- Swarm pressure bot: many 20-ship attacks from every planet.
- Conservative base-builder: low expansion, high reserve, then late attack.

Each zoo bot should be deterministic and fast.

Validation matrix should include:

- 2p and 4p.
- 20 fixed seeds for quick hard matrix.
- 100+ seeds for promotion candidates.
- Self-play against previous submitted versions.

### 4. Mine Replays Into Tests

Every public loss should produce at least one of:

- A unit test for geometry/collision/planning.
- A local scenario fixture.
- A zoo opponent behavior.
- A metric in benchmark output.

Important scenario types:

- Slow first capture.
- Fleet sent but neutral not captured.
- Early home planet over-drained.
- Ships sent through sun or into non-target planet.
- Capturing low-production planet while high-production exact target exists.
- Losing production-heavy planet to obvious inbound attack.
- Failing to contest a high-production neutral that opponents consistently take.

### 5. Parameter Search

Use genetic/random search for constants, not full strategy training.

Tune:

- Early exact target max ships.
- Production thresholds.
- Reserve margins.
- Distance thresholds.
- 2p vs 4p opener split.
- Rally thresholds.
- Attack/consolidation phase weights.

Fitness should combine:

- Win rate.
- First capture delta.
- Production at step 50/100.
- Final ship count.
- Timeout/error rate.

Run parameter sweeps locally first, then only submit compact winners.

### 6. ML/RL Track

Use ML in three controlled ways:

- Imitation ranker: learn top-public first target choices from replay data.
- Opponent classifier: identify fast-expander, aggressor, consolidator, or turtle within the first 30 turns.
- Policy switcher: choose between existing deterministic sub-policies based on map + opponent signals.

Avoid for now:

- End-to-end GNN-RNN controlling launches.
- Heavy RL inside the submission.
- Any predictor that can override legality and capture-quality gates.

Allowed submission shape:

- Pure Python.
- Small JSON weights.
- Learned model can rank candidates, but deterministic safety and capture gates decide legality.

### 7. Unique High-Upside Experiments

Prioritize these:

- Counterfactual replay engine: replay a public loss, replace only our first 3 launches, estimate better openings.
- Opening book by map signature: hash initial map geometry into a small set of opening plans.
- Opponent archetype switch: after first enemy launch wave, classify and switch reserves/aggression.
- Frontier pressure map: score planets by incoming enemy routes and nearby production, then attack or reinforce.
- Delayed-combo capture: coordinate two sources to arrive at the same target when exact single-source capture is impossible.
- Comet opportunism module: only take comets when path and lifetime imply positive value; otherwise ignore.
- Public-top imitation set: turn first launches from top-50 replays into target-selection labels.

## Submission Discipline

Use at most two live submissions:

- One stable recovery candidate.
- One experimental candidate.

Before submit:

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src .venv/bin/python tools/benchmark_matrix.py --games 20 --seed-start 600 --players 2 4 --opponents starter zoo:starter_static_half zoo:value_density zoo:fast_exact_capturer zoo:reinforcement_consolidator zoo:nearest_sniper zoo:previous_reachable_static_v3
PYTHONPATH=src .venv/bin/python tools/export_submission.py
tar -tzf submission.tar.gz | sort | grep -E 'main.py|graph|orbit_wars_bot'
```

Do not submit:

- New ML weights without replay-metric improvement.
- Broad opener changes that only improve one local opponent but regress starter/static baselines.
- Any candidate with worse first-capture delta than the public-best baseline in replay analysis.

## Next Implementation Queue

1. Rebuild exact v15 as `public_best` branch/package for a reliable fallback.
2. Add a public-replay first-launch dataset builder.
3. Build fast exact capturer and reinforcement/consolidator zoo opponents from top-public summaries. Done: `zoo:fast_exact_capturer`, `zoo:reinforcement_consolidator`.
4. Add benchmark metrics for production and ships at steps 50, 100, 200. Done in `tools/benchmark_matrix.py`.
5. Add random/genetic tuner for opening constants using local matrix plus first-capture delta.
6. Add deterministic opponent archetype classifier. Done in `memory.OpponentProfiler`.
7. Add opening-book candidate generated from public replay target choices.
8. Only then retry ML as a gated candidate ranker.

## Current Tooling Notes

- Kaggle CLI is available in `.venv` and can list submissions.
- May 13 v37 checkpoint:
  - Submitted `52630123` as `v37 4p policy switches gauntlet 36 of 37`; first completed public score was `624.9`, so treat it as early/noisy and compare again after normalization.
  - Current settled live leader is v35 at `710.2` in the May 13 19:33 EDT CLI poll; v36 had normalized to `658.1`.
  - Source validation: `runs/hard_scorecard_v37_policy_switches_gauntlet.csv` scored `36/37` with all gauntlet suites passing. Remaining gauntlet loss is `4p_orbiting_rusher_loss_bank` seed `612`.
  - 2p archive gate remains unchanged at `95/120`: v15 `33/40`, v20 `34/40`, v28 `28/40` in `runs/archive_gate_v37_policy_switches_vs_v15_v20_v28_2p_600_619.csv`.
  - Portfolio probe over existing zoo/archive policies can independently recover at most `+19` on the losing seed/seat pairs, which caps that approach at `114/120`; exceeding `115/120` needs new 2p behavior, not only a selector over previous agents.
  - Active source changes: a 4p profiled exact-neutral swarm mission, a full-game fast-exact subpolicy switch for the seed-613-style prod-1/prod-5 timeout map, and a full-game value-rush switch for the seed-612-style low-production static sink map after value-density opponents show early enemy attacks.
- May 13/14 v38 contest-margin checkpoint:
  - Implemented forecasted neutral-race sizing. `CombatForecast.capture_ships_required` now simulates known arrivals through our ETA, including the case where an enemy captures a neutral before we land and produces before our fleet arrives.
  - Added `OpponentProfiler.predicted_neutral_contest_margin` and wired fallback/scorer ship sizing to add a capped expected margin when an enemy source is likely to reach the same neutral before, during, or just after us.
  - Validation: focused planning/memory tests pass; smoke `runs/hard_scorecard_v38_contest_margin_smoke.csv` scored `24/24`; gauntlet rerun `runs/hard_scorecard_v38_contest_margin_rerun_gauntlet.csv` scored `36/37` with all suites passing.
  - 2p archive gate improved to `97/120`: v15 `33/40`, v20 `35/40`, v28 `29/40` in `runs/archive_gate_v38_contest_margin_vs_v15_v20_v28_2p_600_619.csv`.
  - Exported as `submission.tar.gz`, archived as `submissions/v38_contest_margin_arrival_forecast_candidate.tar.gz`, and submitted to Kaggle as `52631249` with initial status `PENDING`.
  - Rejected follow-up: loosening the 4p exact-swarm/static-sink override improved the remaining orbiting-rusher seed `612` survival time but regressed gauntlet to `28/37`, so it was reverted.
- May 14 v39 safe-orbiting-value checkpoint:
  - Added a gated 2p passive frontier supply window: steps `95-110`, neutral fraction `0.08-0.20`, not behind on production/ships, at least 10 owned planets, and at least 28 owned production. This keeps the seed-602/605 backline-fortification gains without the raw passive-supply regressions.
  - Added `two_player_orbiting_value_exact_moves`, a midgame exact-capture bridge for productive orbiting neutrals when static/edge targets are lower-value or heavy sinks. The final guard specifically blocks production-4 sources from spending large packets on production-2 spinners when the nearby enemy/static target is not a real sink.
  - This implements the user-observed "stop staying on edges too much" behavior while treating planets farther from enemy planets as safer expansion, not less valuable.
  - Validation: focused planning/memory tests pass; smoke `runs/hard_scorecard_orbiting_value_enemy_static_guard_smoke.csv` scored `24/24`; gauntlet `runs/hard_scorecard_orbiting_value_enemy_static_guard_gauntlet.csv` scored `36/37` with all suites passing.
  - 2p archive gate reached the target `115/120`: v15 `36/40`, v20 `40/40`, v28 `39/40` in `runs/archive_gate_orbiting_value_enemy_static_guard_vs_v15_v20_v28_2p_600_619.csv`.
  - Exported as `submission.tar.gz` and archived as `submissions/v39_safe_orbiting_value_archive115_candidate.tar.gz`. Kaggle CLI upload attempts hung without returning a submission id, so there is no confirmed live v39 submission yet.
  - Rejected follow-ups: broad orbiting-value scored only `96/120` by over-chasing low-value spinners, and a production-total gate preserved seed 602 but broke the good low-production spinner bridge maps.
- `competitions episodes` currently returns `401 Unauthorized`; use existing replay folders until auth is fixed.
- `runs/top_public_first_launches.jsonl` contains winner-only first-launch rows from the existing top-public replay sample.
- User-added leaderboard logs are summarized in `runs/kaggle_recent/replay_policy_summary_top_leader_added.csv`.
  - `bowwowforeach` appears in all 8 logs and wins 6 of them.
  - Their first launches average step 3.6 and are usually capture-sized neutral launches.
  - Their winning games show early production snowballing: examples hit production 40-57 by step 50 and 67-88 by step 100 in strong 2p wins.
  - A copied narrow 4p production-3 opener looked plausible locally but v17 failed publicly, so it is no longer active.
- `runs/kaggle_recent/bowwowforeach_first_launches.jsonl` contains 8 first-launch rows from those logs.
- `runs/kaggle_recent/bowwowforeach_opening_columns.csv` analyzes those logs with generated opening columns.
- Exact-capture-only generated columns were too narrow because strong players sometimes open with non-capturing pressure into high-production neutrals.
- Relaxed partial-pressure column outputs:
  - `runs/kaggle_recent/top_public_opening_columns_relaxed_partial.csv`: top-public winner rows were 18/24 source-target ranked, 11/24 top-1, 14/24 top-3; 12/24 were exact ship-count matches and 15/24 were within 2 ships.
  - `runs/kaggle_recent/all_added_opening_columns_relaxed_partial.csv`: user-added leaderboard rows were 19/20 source-target ranked, 15/20 top-1/top-3, and 18/20 exact ship-count matches.
  - `runs/kaggle_recent/bowwowforeach_opening_columns_relaxed_partial.csv`: `bowwowforeach` rows were 7/8 source-target ranked, 5/8 top-1/top-3, and all 7 ranked rows had exact ship-count columns.
- Constrained opening-score search:
  - `runs/offline_models/opening_ranker_grid_target.json` improves top-public winner ordering to 18/24 ranked, 12/24 top-1, 15/24 top-3 in `runs/kaggle_recent/top_public_opening_columns_grid_target.csv`.
  - It does not improve user-added or `bowwowforeach` rows, so treat it as an offline scorer tweak, not a runtime-ready policy.
- `opening.optimize_opening_columns` now solves a small non-conflicting set-packing problem over generated columns, which is the right shape for testing multi-launch openings before any runtime integration.
- This supports column generation as an offline opening-ranker and counterfactual search path, but not yet a runtime policy.
- Current local default runtime is v15-shaped guardrails plus the safe post-v15 fixes:
  - Strict 4p opener guardrails are active.
  - The failed v18 production-3 4p opener is reverted after public score `577.5` in the May 11 00:46 UTC poll.
  - A narrow 2p production-3 exact opener is active only for low-production sources and static targets; broad production-3 unlocks regressed starter/static guardrails.
  - The 2p fast-exact opener now has a separate orbiting-target ETA gate of `22` turns, while the later early-tempo orbiting gate remains `16`.
  - A narrow 2p early-pressure opener is active when a close production-5 neutral has too many ships for an immediate exact capture but a 10-ship launch can start pressure before the static/exact bank is ready.
  - A narrow 2p exact-bank opener is active for the first launch only: on production-3-or-lower starts, if a modest static neutral needs ships+1 and the source has just reached that count, send exactly that capture amount instead of waiting for 20 or half-send.
  - A narrow 4p production-1-source exact opener is active only for nearby static production-3 neutrals in the first four steps.
  - A narrow 4p production-1-source orbiting exact opener is active for close production-3 moving neutrals with target ships <= 14, covering v25 replay cases where the old runtime waited for a 20-ship half-send.
  - A narrow 4p stalled exact follow-up is active only when static-half has no legal launch and an enemy is already ahead on owned production.
  - A narrow 4p orbiting-bridge opener is active for weak low-production starts and high-production moving neutrals, with intercept and blocker gates.
  - The 2p economy finisher, broad production-3 4p opener, contested neutral counter, and frontier logistics are tested/offline only.
  - Harder local scorecard:
  - Added `tools/hard_scorecard.py` with smoke, gauntlet, hard, and elite profiles.
  - This is intentionally stricter than unit tests and may fail; use it as the submit gate and as the map/opponent gap finder.
  - It includes guardrails plus loss-bank seeds where the current bot underperforms strong local opponents.
  - `gauntlet` is the preferred fast submit filter: it adds known 4p value-density/nearest/fast-exact loss banks and a `zoo:productive_orbiting_rusher` proxy for high-production moving-planet snowball play.
  - `elite` is the post-v39 stretch gate: out-of-sample seeds `620-639` plus perfect-score targets on known 4p loss banks. It is expected to be red; use it to choose the next improvement target, not as a submit blocker until the archive gate is already strong.
  - Current v39 elite baseline: `runs/hard_scorecard_v39_elite_baseline.csv` scored `270/287` against target `279/287`, with six failed suites.
  - Elite failure seed files:
    - `runs/elite_fail_2p_value_density_oos_620_639.csv`: seed `628`.
    - `runs/elite_fail_2p_fast_exact_oos_620_639.csv`: seeds `626`, `638`.
    - `runs/elite_fail_2p_orbiting_rusher_oos_620_639.csv`: seeds `636`, `638`.
    - `runs/elite_fail_4p_static_guardrail_oos_620_639.csv`: seeds `627`, `635`.
    - `runs/elite_fail_4p_previous_guardrail_oos_620_639.csv`: seeds `627`, `635`.
    - `runs/elite_fail_4p_orbiting_rusher_loss_bank_perfect.csv`: seed `612`.
  - `tools/hard_scorecard.py`, `tools/benchmark_matrix.py`, and `tools/benchmark_games.py` now accept `--jobs`; use `--jobs 8` for fast local scoring and `--jobs 1` when debugging one trace.
  - Current v28-shaped baseline on gauntlet: `runs/hard_scorecard_gauntlet_current.csv`, `21/37` wins against target `29/37`, failed `5/7` suites in about 23 seconds with `--jobs 8`.
- User-added v28 logs, May 11:
  - Policy summary saved to `runs/user_added_v28_two_logs_policy.csv`.
  - `episode-76306853`: 2p Sam win; first launch step 6, first capture step 12.
  - `episode-76307050`: 4p Sam loss; first launch step 31 and first capture step 36, while the winner launched at step 1 and captured at step 8.
  - The 4p loss shape was a production-1 start with a nearby 8-ship static neutral at distance about 16.2; the current local agent now sends 10 ships immediately on that observation.
- 4p v25-style early ports:
  - Added a guarded 4p fast exact productive opener for very small production-5 neutrals from low-production starts.
  - Added a guarded 4p exact-bank opener for production-2-or-lower starts and static production-4+ targets with 13-20 ships.
  - Added a guarded 4p cheap-tempo opener for production-1 starts and very close static neutrals with <=10 ships, matching the user-added 4p loss log.
  - Tightened the exact-bank port away from production-3 starts after it caused a seed-601 regression against the submitted v28 archive.
  - Validation after tightening: `runs/hard_scorecard_smoke_4p_v25_ports_tight.csv` scored `18/24`, `runs/hard_scorecard_gauntlet_4p_v25_ports_tight.csv` scored `21/37`, `runs/archive_gate_4p_v25_ports_tight_vs_v28_600_609.csv` scored `40/40`, and `runs/benchmark_matrix_20260511_155025.csv` scored `137/140` over the compact 2p/4p matrix.
- Same-turn duplicate neutral targeting fix:
  - User replay review found early games where several owned planets all launched at the same new neutral target.
  - Added neutral target reservations to the 2p selective static path and generic fallback, including neutrals already targeted by our in-flight fleets.
  - Do not apply this to the 4p static-half mission: an initial broad version regressed 4p starter/previous-static to `1/10`.
  - Narrowed version benchmark: `runs/benchmark_matrix_20260510_225733.csv`, 10 games per row, `68/70` 2p wins and `59/70` 4p wins; starter/static guardrails stayed clean.
- Overcommitment replay metric:
  - `tools/analyze_overcommitment.py` detects same-step duplicate neutral launches and distinguishes combined captures from waste where at least one launch was already individually sufficient.
  - Top-public sample: `runs/kaggle_recent/top_public_overcommitment.csv`, 97 duplicate-neutral rows, 17 individually sufficient rows.
  - User-added leaderboard sample: `runs/kaggle_recent/leader_added_overcommitment.csv`, 3 duplicate-neutral rows, 1 individually sufficient row.
  - Our recent v8/v10/v14 replay sample: `runs/kaggle_recent/ours_recent_overcommitment.csv`, 49 duplicate-neutral rows, 42 individually sufficient rows, which supports the user's diagnosis.
- Planet radius / blocker fix:
  - Planet radius is correlated with production by the environment (`radius = 1 + ln(production)`), but production should still be read from the explicit `production` field.
  - Added a narrow blocker gate for fallback/scorer moves: reject a candidate when the launch ray would first hit our own planet or a static non-owned blocker that the chosen fleet cannot capture.
  - Deliberately did not require the intended target to be first hit in all cases, because hitting a capturable foreground planet can be useful and the earlier broad target-first gate regressed local guardrails.
  - Benchmark after this narrow gate: `runs/benchmark_matrix_20260510_230856.csv`, 10 games per row, `68/70` 2p wins and `59/70` 4p wins; starter/static guardrails stayed clean.
- 4p early-tempo experiment:
  - Per-seed diagnostics show slow-start losses remain concentrated in 4p, especially value-density seeds `600`, `606`, `611`, `612`, `614` and nearest/fast-exact seed `606`.
  - A very narrow unsignaled 4p exact opener (first 4 turns, static neutral, production 4+, exact capture, distance <= 30) improved first-capture timing but regressed starter/static/previous-static from `10/10` to `8/10` in `runs/benchmark_matrix_20260510_231918.csv`, so it was reverted.
  - A broader unsignaled static-column opener also regressed starter/static/previous guardrails to `9/10` in `runs/benchmark_matrix_20260510_234125.csv`, so it was reverted.
  - Enemy-signaled production-3 exact opener kept 4p starter/static/previous guardrails clean and improved reinforcement-consolidator from `15/20` to `17/20`; 4p hard matrix was `121/140` in `runs/benchmark_matrix_20260510_235248.csv`, but public v18 later polled at only `577.5`, so it is rejected and reverted.
  - Next 4p work should be opponent-conditioned or map-feature based; clean exact-capture availability is not enough as a no-signal trigger.
- 4p orbiting-bridge experiment:
  - User map review suggested high-production moving planets are useful expansion bridges because they produce while drifting toward contested clusters.
  - Added `missions.orbiting_bridge_capture_moves` as a guarded version of that idea: 4p only, early only, weak production-1 source only, high-production orbiting neutral, short ETA, exact capture, no own duplicate reservation, and no unsafe blocker.
  - Smoke scorecard improved from `8/24` after the 2p low-source fix to `11/24` in `runs/hard_scorecard_smoke_orbiting_bridge_blocker.csv`; guardrail row stayed clean.
  - 4p 20-game hard matrix improved to `123/140` in `runs/benchmark_matrix_20260511_005952.csv` while starter/static/previous-static guardrails stayed `60/60`.
  - This is promising enough to keep locally, but not yet proven publicly.
- 2p medium-ETA orbiting exact experiment:
  - Top replay rows include exact captures of valuable orbiting neutrals that are farther than the previous fast-exact orbiting ETA gate.
  - Added `FAST_EXACT_ORBITING_MAX_ETA = 22.0` only for `fast_productive_exact_capture_moves`; `early_tempo_expansion_moves` keeps the older `16.0` ETA limit.
  - Corrected smoke scorecard improved to `12/24` in `runs/hard_scorecard_smoke_fast_exact_orbit_eta22_corrected.csv`; the 2p fast-exact smoke row now passes.
  - 2p 20-game matrix `runs/benchmark_matrix_20260511_020158.csv`: starter/static/value/reinforcement/nearest/previous stayed `20/20`; fast-exact improved from `16/20` to `17/20`.
  - 4p quick matrix `runs/benchmark_matrix_20260511_020405.csv` matched the prior `63/70` shape, as expected because this gate is 2p-only.
- 4p low-source exact experiment:
  - Loss replay inspection showed maps where our production-1 starting planet had a nearby static production-3 neutral capturable with the initial garrison, but the static-half rule waited until roughly step 31.
  - Added `missions.four_player_low_source_exact_opening_moves`: 4p only, first four steps, source production <= 1, static neutral production >= 3, target ships <= 12, distance <= 26, exact capture, no own fleet/reservation, and blocker/hit-safety gates.
  - Smoke scorecard improved from `12/24` to `13/24` in `runs/hard_scorecard_smoke_low_source_4p_exact.csv`; the extra win came from the 4p reinforcement loss bank.
  - 4p quick matrix improved from `63/70` to `64/70` in `runs/benchmark_matrix_20260511_041543.csv` while starter/static/previous guardrails stayed `30/30`.
  - 4p 20-game matrix `runs/benchmark_matrix_20260511_041824.csv` stayed `123/140` overall with guardrails still `60/60`; keep this as a timing/coverage improvement, not a standalone submit reason.
- 4p stalled exact follow-up experiment:
  - Action traces showed many turns after a small exact capture where a source could exactly take a nearby 12-18 ship productive static neutral, but static-half waited for a 20-ship half-send.
  - Added `missions.four_player_stalled_exact_followup_moves`: 4p only, steps 8-70, static-half currently has no legal launch, an enemy has strictly more owned production, average observed enemy launch size < 18, source production >= 2, static neutral production >= 3, target ships <= 14, distance <= 35, exact capture with reserve 4 and blocker/hit-safety gates.
  - Smoke scorecard improved to `15/24` in `runs/hard_scorecard_smoke_4p_stalled_exact_followup.csv`.
  - 4p quick matrix `runs/benchmark_matrix_20260511_045625.csv` stayed `64/70` and kept starter/static/previous guardrails at `30/30`.
  - Initial target-ships <= 17 version had mixed 20-game results in `runs/benchmark_matrix_20260511_045906.csv`: fast-exact improved `13->14`, reinforcement improved `16->17`, value-density fell `16->14`, guardrails remained `60/60`.
  - Narrowing the target cap to 14 kept the hard-bank gain and improved the quick matrix to `33/35` in prototype while restoring the value-density quick row.
  - Adding the average enemy launch-size gate restored value-density to `16/20` and produced a 4p 20-game prototype of `125/140`: starter/static/previous `60/60`, value-density `16/20`, fast-exact `14/20`, reinforcement `17/20`, nearest `18/20`.
- 4p orbiting bridge and low-threshold static experiments:
  - Broadened `missions.orbiting_bridge_capture_moves` to allow production-2 sources and target ships <= 10, but only after an enemy launch signal for production-2 sources. This keeps quiet starter-style maps on the old timing while still taking small moving production-5 prizes against fast expanders.
  - Added a production-deficit variant of 4p static-half expansion: when the strongest enemy is at least 4 owned production ahead, production-1/2 sources may use a 10-ship minimum against nearby productive static neutrals instead of waiting for the normal 20-ship half-send.
  - Tightened that low-threshold target cap from 70 ships to 60 ships. Smoke improved from `16/24` to `17/24` in `runs/hard_scorecard_smoke_low_threshold_static_ships60.csv`, with the extra win in the reinforcement loss bank.
  - Public v25 (`52546243`, `v25 4p low-threshold static ships60`) later polled at `642.9`, still below v15, so the low-threshold static variant is now disabled in runtime despite the local smoke improvement.
  - Rejected broader versions: unconditional 4p same-turn neutral reservation collapsed guardrails to `1/5`; broad near-exact static opening regressed the guardrail smoke row; ungated low-threshold static lost a starter/static seed; blocker-aware 4p static targeting collapsed the smoke guardrail to `1/4`; an opponent-conditioned 60-ship cap did not fire early enough and fell back to `16/24`.
  - Current actual-code 4p split matrix is still `127/140`: `runs/benchmark_matrix_20260511_123419.csv` for seeds 600-609 plus `runs/benchmark_matrix_20260511_124837.csv` for seeds 610-619. Guardrails stay `60/60`; value-density `15/20`, fast-exact `17/20`, reinforcement `18/20`, nearest `17/20`.
- Archive gate and v25 replay-driven early launch fixes:
  - Added `tools/archive_gate.py` to benchmark current source against archived submission packages without Python package-name collisions. Baseline after v25 rollback was strong in 4p against archives but weak in 2p versus public-best v15: current vs v15 `11/20`, current vs v20 `18/20`, current 4p vs v15/v20 `40/40` each on seeds 600-609 with seat rotation.
  - User-added v25 logs are summarized in `runs/kaggle_recent/replay_policy_summary_v25_added.csv` and `runs/kaggle_recent/v25_added_first_launches.jsonl`. In those four logs our average first launch was `10.8` and average first capture `20.2`, while winning opponents averaged first launch `8.0` and first capture `14.5`.
  - `episode-76302825` showed the clearest 4p miss: our production-1 home waited until step 31 to send 20 ships, while another player exact-captured a close production-3 orbiting neutral with 15 ships at step 9. The new 4p low-source orbiting exact opener makes the current agent launch 15 ships from the same replay observation at step 5.
  - Added `missions.early_high_production_pressure_moves`: 2p only, first four steps, source production >= 2, no own fleet launched, close production-5 neutral, target ships 11-20, send up to 10 ships with hit/blocker gates. This improved archive current-vs-v15 2p from `11/20` to `13/20` while preserving current-vs-v20 2p at `18/20`.
  - Added `missions.early_exact_bank_capture_moves`: 2p only, step <= 35, no own fleet launched, source production <= 3, static neutral production >= 2, target ships 13-20, send `target.ships + 1` as soon as the source can afford it with zero reserve. This addresses the "18-ship target should launch 19 immediately" behavior.
  - Ungated exact-bank improved current-vs-v15 2p to `18/20` but dropped current-vs-v20 2p to `13/20`; adding the production <= 3 gate kept current-vs-v15 at `18/20` and recovered current-vs-v20 to `17/20` in `runs/archive_gate_early_exact_bank_prod3_2p_600_609.csv`.
  - Added `missions.four_player_low_source_orbiting_exact_opening_moves`: 4p only, step <= 12, production-1 source, no own fleet/reservation, close orbiting neutral production >= 3, target ships <= 14, exact capture, ETA <= 10, hit/blocker gates. Archive 4p stayed `40/40` versus v15 and `40/40` versus v20.
  - Validation: `156 passed`; smoke `runs/hard_scorecard_smoke_early_pressure_orbit_exact.csv` and `runs/hard_scorecard_smoke_early_exact_bank.csv` stayed `15/24`; archive gates `runs/archive_gate_early_pressure_2p_600_609.csv`, `runs/archive_gate_early_exact_bank_prod3_2p_600_609.csv`, and `runs/archive_gate_orbit_exact_4p_600_609.csv`; quick matrix `runs/benchmark_matrix_20260511_143850.csv` improved to `135/140` across 2p/4p seeds 600-609, with clean starter/static guardrails.
- 2026-05-11 local benchmark loader fix:
  - `kaggle_environments` now imports unrelated LLM environments at package import time, making local scorecards appear hung.
  - Added `tools/kaggle_import.py` and wired benchmark/archive/data tools through `load_orbit_wars_make()`, which temporarily filters Kaggle's env registry import to `orbit_wars` only.
  - This reduced smoke/gauntlet turnaround back to seconds and does not affect submission code.
  - Current stable validation after reverting risky experiments: `164 tests OK`; smoke `runs/hard_scorecard_stable_after_reverts_smoke.csv` scored `18/24` with only 4p value-density failing; gauntlet `runs/hard_scorecard_stable_after_reverts_gauntlet.csv` scored `22/37`; archive gate `runs/archive_gate_stable_after_reverts_vs_v28_600_609.csv` scored current vs v28 `40/40` in 4p.
- 2026-05-11 profiler-preserving static spend cap:
  - Found that `AgentMemory` reset when comet planets appeared in `initial_planets`, erasing opponent profiles around step 50. `_game_key` now ignores `state.comet_planet_ids`, with a regression test in `tests/test_memory.py`.
  - Added a profiler-gated 4p static-half spend cap: when enemies have shown capture-sized neutral expansion into average production >= 3.5 targets, static-half caps sends by `CombatForecast.safe_spend_limit` so attacked front planets stop spending themselves empty.
  - This is deliberately not global: global forecast capping improved one value-density seed but broke static-half guardrails, and lowering the profiler production threshold to 3.0 broke static seed 611.
  - Accepted validation: `165 tests OK`; smoke `runs/hard_scorecard_profiled_static_cap_final_smoke.csv` scored `19/24`; gauntlet `runs/hard_scorecard_profiled_static_cap_memory_fix_gauntlet.csv` scored `23/37`; value-density 4p seeds 600-619 improved to `16/20` in `runs/value_density_profiled_static_cap_memory_fix_600_619.csv`; 4p static-half guardrail stayed `20/20` in `runs/static_profiled_static_cap_memory_fix_600_619.csv`; compact matrix `runs/benchmark_matrix_20260511_165101.csv` scored `137/140`; archive gate `runs/archive_gate_profiled_static_cap_vs_v28_4p_600_609.csv` stayed current vs v28 `40/40`.
  - Rejected follow-up: moving `adaptive_rally_moves` before static expansion kept smoke/gauntlet flat but regressed 4p value-density seed 615 in the 20-game row, so it was reverted.
- 2026-05-11 profile-gated 4p high-garrison exact opener:
  - The earlier broad high-source exact opener was too risky, but seed 600 showed the useful narrow case: value-density opponents revealed exact 28-ship captures into 27-ship production-4 neutrals while our high-production source waited and sent repeated 20-ish partials.
  - Added `missions.four_player_reactive_high_source_exact_capture_moves`: 4p only, first launch only, step <= 18, source production >= 4, static neutral production >= 3, target ships 18-30, distance <= 28, exact capture, and only after the profiler sees an early capture-sized neutral launch of average size >= 20 into average production >= 3 targets.
  - This flips 4p value-density seed 600 from loss to win and moves the 20-game value-density row from `16/20` to `17/20` in `runs/value_density_reactive_high_exact_600_619.csv`; static-half guardrail stays `20/20` in `runs/static_reactive_high_exact_600_619.csv`.
  - Accepted validation: `167 tests OK`; smoke `runs/hard_scorecard_reactive_high_exact_final_smoke.csv` scored `20/24` with no failed suites; gauntlet `runs/hard_scorecard_reactive_high_exact_final_gauntlet.csv` scored `24/37`; compact matrix `runs/benchmark_matrix_20260511_170000.csv` scored `138/140`; archive gate `runs/archive_gate_reactive_high_exact_vs_v28_4p_600_609.csv` stayed current vs v28 `40/40`.
  - Submitted to Kaggle as `v29 reactive high-garrison exact opener`; archived locally as `submissions/v29_reactive_high_garrison_exact_candidate.tar.gz`.
  - Rejected follow-ups in this pass: a profile-gated low-value static-trap reroute still flipped `starter_static_half` seed 612 to a loss, and a profile-gated 4p known-defense mission did not flip nearest losses while shortening one loss. Both were reverted.
- 2026-05-11 post-v29 2p elite orbiting exact candidate:
  - Seed 618 against `zoo:productive_orbiting_rusher` showed the user-described moving-planet issue: at step 12 our source could exact-capture a close production-5 orbiting neutral with 31 ships, but existing 2p exact openers ignored high-garrison moving targets.
  - Added `missions.elite_orbiting_exact_capture_moves`: 2p only, step <= 25, source production <= 3, orbiting neutral production >= 5, target ships 21-35, distance <= 28, ETA <= 8, exact capture, no existing friendly neutral reservation, and hit/blocker/forecast safety gates.
  - This flips 2p orbiting-rusher seed 618 from loss to win; the 20-game row improves from `18/20` to `19/20` in `runs/orbiting_rusher_2p_elite_orbiting_exact_600_619.csv`; hard gauntlet improves from `24/37` to `25/37` in `runs/hard_scorecard_elite_orbiting_exact_gauntlet.csv`.
  - Accepted local checks so far: `169 tests OK`; smoke `runs/hard_scorecard_elite_orbiting_exact_smoke.csv` stays `20/24`; compact matrix with the orbiting-rusher row included scored `156/160` in `runs/benchmark_matrix_20260512_005301.csv`.
  - Rejected follow-up: extending unsignaled fast-exact to close production-2 static targets improved timing on seed 615 but did not flip it, and traded 2p fast-exact gains for reinforcement regression; reverted.
- 2026-05-12 post-v29 4p productive-rusher static value candidate:
  - Added profiler counters for early neutral launches into orbiting and high-production planets, then used that signal to make 4p static-half target selection value-aware through step 130 instead of nearest-only.
  - This directly addresses the 4p productive-rusher failure mode where we captured a good first planet, then spent repeated 20-ship packets into production-1/2 static sinks while opponents raced production-4/5 planets.
  - Validation: `173 tests OK`; 4p productive-orbiting rusher improves from `11/20` to `17/20` in `runs/orbiting_rusher_4p_static_value_no_exact_response_600_619.csv`; 4p value-density improves from `17/20` to `19/20` in `runs/value_density_4p_static_value_no_exact_response_600_619.csv`; 4p fast-exact holds at `17/20` in `runs/fast_exact_4p_static_value_no_exact_response_600_619.csv`; static guardrail stays `20/20`.
  - Hard scorecards: smoke `runs/hard_scorecard_static_value_no_exact_response_smoke.csv` stays `20/24`; gauntlet `runs/hard_scorecard_static_value_no_exact_response_gauntlet.csv` improves from `25/37` to `28/37`.
  - Compact matrix with productive-rusher included: `runs/benchmark_matrix_20260512_011203.csv`.
  - Rejected follow-up: a standalone profiled 4p exact-response mission was redundant after the static target selector; leaving it unwired preserved the same win counts with less policy surface.
- 2026-05-12 orbiting bridge/static-sink candidate:
  - Added three narrow bridge missions: a profile-gated 4p orbiting exact response for opponents that repeatedly exact-capture high-production orbiting neutrals, a 2p production-deficit bridge that takes production-2 orbiting neutrals instead of large static sinks, and a 4p static-sink bridge that takes production-3+ orbiting neutrals when the nearest static neutral is a huge sink.
  - Validation: `179 tests OK`; compact matrix improves to `307/320` in `runs/benchmark_matrix_20260512_014325.csv` from `303/320` before this pass. Key row moves: 2p fast-exact `17/20 -> 19/20`, 4p nearest `17/20 -> 18/20`, 4p fast-exact `17/20 -> 18/20`; starter/static/previous guardrails remain clean.
  - Hard scorecards: smoke improves to `21/24` in `runs/hard_scorecard_orbiting_swarm_bridge_static_sink_smoke.csv`; gauntlet improves to `31/37` in `runs/hard_scorecard_orbiting_swarm_bridge_static_sink_gauntlet.csv`.
  - Exported as `submission.tar.gz` and archived as `submissions/v31_orbiting_swarm_bridge_static_sink_candidate.tar.gz`. Kaggle upload attempt failed with `401 Unauthorized`, so this candidate is ready locally but not live-submitted yet.
- 2026-05-12 v32 static-sink margin35 candidate:
  - Tightened the 4p static-sink bridge by lowering the bad-static margin from 42 to 35 after seed 612 showed a reachable production-3 orbiting neutral blocked by a 58-ship static sink.
  - Validation: `179 tests OK`; smoke `runs/hard_scorecard_static_sink_margin35_smoke.csv` improves to `22/24`; gauntlet `runs/hard_scorecard_static_sink_margin35_gauntlet.csv` improves to `32/37`; compact matrix `runs/benchmark_matrix_20260512_015118.csv` improves to `308/320`. 4p fast-exact is now `19/20` over seeds 600-619 with 4p starter/static/previous guardrails still clean.
  - Exported and archived as `submissions/v32_static_sink_margin35_candidate.tar.gz`; submitted to Kaggle as `52561424`, message `v32 static sink margin35`. Public score completed at `600.0`, so the local hard scorecard is not a sufficient public proxy.
- 2026-05-12 v33 high-source close-orbiting candidate:
  - Added `four_player_high_source_close_orbiting_probe_moves`: production-5 4p starts can exact-capture a very close low-garrison orbiting neutral before waiting for the static-half threshold.
  - Validation: `181 tests OK`; smoke `runs/hard_scorecard_high_source_close_orbiting_smoke.csv` stays `22/24`; gauntlet `runs/hard_scorecard_high_source_close_orbiting_gauntlet.csv` improves to `33/37` with no failed suites; compact matrix `runs/benchmark_matrix_20260512_015929.csv` improves to `309/320`. 4p nearest improves to `19/20`; guardrails remain clean.
  - Exported and archived as `submissions/v33_high_source_close_orbiting_candidate.tar.gz`, but not submitted because v32 public score regressed. Archive gate against public-best family is now the better next filter.
  - Archive gate for current v33 source: `runs/archive_gate_v33_vs_v15_v20_v28_600_619.csv`; current beats v15 head-to-head (`32/40` 2p, `76/80` 4p) but is weak in 2p versus v20 (`19/40`) and v28 (`20/40`). Next work should target 2p midgame robustness against v20/v28-style archives rather than more zoo-only opener tuning.
- 2026-05-12 v34 rally-behind gate candidate:
  - Removed `early_high_production_pressure_moves` from the live agent order after archive ablations showed it was neutral versus v15/v20 and +1 versus v28 in 2p over seeds 600-619.
  - Added a 2p adaptive-rally economy gate: rally only runs when we are actually behind on production or ships. Replay traces of v20 losses showed equal-economy rallying starting around step 119, followed by midgame collapse; the gate keeps rally as a comeback/defense tool instead of a symmetric-war default.
  - Validation: `182 tests OK`; archive gate `runs/archive_gate_rally_behind_gate_vs_v15_v20_v28_2p_600_619.csv` keeps v15 at `32/40`, improves v20 from `19/40` to `25/40`, and improves v28 from `20/40`/`21/40` to `23/40`.
  - Local gates stay at v33 levels: smoke `runs/hard_scorecard_rally_behind_gate_smoke.csv` `22/24` with zero failed suites; gauntlet `runs/hard_scorecard_rally_behind_gate_gauntlet.csv` `33/37` with zero failed suites; compact matrix `runs/benchmark_matrix_20260512_034719.csv` `309/320`.
  - Exported as `submission.tar.gz`, archived locally as `submissions/v34_rally_behind_gate_no_early_pressure_candidate.tar.gz`, and submitted to Kaggle as `52564319`.
- 2026-05-13 v35 4p production-2 cheap-tempo candidate:
  - Found a repeated 4p slow-start shape on seed 615: production-2 home with 10 ships and a close static production-2 neutral with 10 ships. The old 4p cheap-tempo opener only allowed production-1 sources, so we waited for static-half banking and first-captured around step 30 while opponents captured by step 8.
  - Widened `four_player_cheap_tempo_opening_moves` to source production <= 2 and target ships <= 12, with a new target production >= 2 guard so the extra early spend only goes into useful planets.
  - Rejected broader 2p static-neutral-first, enemy-static penalty, and bridge-deficit variants: they improved archive slices but regressed the 2p local matrix from `157/160` to `144-154/160`.
  - Validation from `/tmp` package runs due local cloud-placeholder stalls: 4p local matrix improves from `152/160` to `154/160`; 2p local matrix remains `157/160`; combined compact matrix is therefore `311/320` versus v34 `309/320`.
  - 4p archive gate stays clean: v35 goes `80/80` versus each of v15, v20, and v28 over seeds 600-619 with seat rotation.
  - Exported as `submission.tar.gz`, archived as `submissions/v35_4p_prod2_cheap_tempo_candidate.tar.gz`, and submitted to Kaggle as `52624283`.
  - Public score initially completed at `600.0` versus v34 `686.6`, then normalized upward to `658.3`; still a clear public regression. Active source was restored before continuing.
  - Public scores can move for about an hour after upload. Do not treat a new score as final until it has been rechecked about 60 minutes after the submission timestamp.
- 2026-05-13 v35 replay `episode-76474326` against 780-ish `daanouni bilal`:
  - This was a v35 2p loss as player 1 on seed `116810347`. The v35 change was 4p-only, so this replay exercises the same 2p policy as v34. Our opener was not the issue: both players launched at step 1, we captured first at step 4, and the opponent first captured at step 8.
  - The loss developed after step 40. Economy snapshots: step 40 opponent/us production `37/35`, step 50 `50/40`, step 60 `51/41`, step 80 `66/30`, step 100 `83/9`.
  - The opponent launched more total ships and used much more logistics: opponent `158` launches / `4590` ships with `42` own-planet launches; us `109` launches / `3034` ships with only `16` own-planet launches.
  - Main failure mode: 2p `adaptive_static_expansion_moves` dominates midgame after the opening and repeatedly half-sends into enemy static planets. In this replay it produced same-turn concentration such as step 47 sending `128` ships from four sources into one enemy production-4 planet, and step 51 sending `68` ships into one production-5 plus `78` into one production-4.
  - Tested 2p same-turn enemy-target reservation variants. Broad reservation scored `155/160` on the 2p local matrix; narrowed high-production/step-gated variants also topped out at `155/160` versus v34 baseline `157/160`. Rejected for now. The next better fix needs an opponent/map trigger or a defense/logistics replacement, not a blanket target cap.
- 2026-05-13 v36 active frontier defense candidate:
  - Wired existing `frontier_logistics_moves` before `adaptive_static_expansion_moves`, but with `allow_passive_supply=False`. This only adds known-inbound 2p defense before static expansion can spend the source empty; passive backline supply remains disabled because earlier broad versions overfit.
  - Replay motivation: `episode-76474326` showed a stronger bot using substantially more own-planet logistics while our static layer kept attacking into enemy front planets. The accepted wiring does not try to imitate passive supply; it only handles visible incoming threats.
  - Local 2p matrix improves from v34 `157/160` to `158/160`: productive-orbiting rusher becomes `20/20`, with starter/static/previous guardrails clean.
  - Clean-source validation after removing stale `__pycache__` files: gauntlet `runs/hard_scorecard_v36_clean_source_gauntlet.csv` scored `33/37` with zero failed suites.
  - Clean-source 2p archive proxy improves sharply: v36 scores v15 `33/40`, v20 `34/40`, v28 `28/40` over seeds 600-619 with seat rotation, compared with v34 `32/40`, `25/40`, `23/40`.
  - Rejected follow-ups: narrow 4p sink-escape exact captures flipped reinforcement seed 615 but added a fast-exact loss, and the high-source orbiting sink escape did not flip seed 612; passive 2p supply scored `99/120` in-sample but regressed the out-of-sample archive slice from active `34/60` to passive `31/60`.
  - Rebuilt `submission.tar.gz` from `tools/export_submission.py` so the archive contains only source `.py` files and no `__pycache__`; archived as `submissions/v36_2p_active_frontier_defense_candidate.tar.gz`; not submitted yet.
- Rejected 2026-05-11 4p high-source and static-selector experiments:
  - A high-source exact-bank opener for close 21-30 ship productive neutrals improved first-capture timing on seed 600 but still lost value-density and regressed the 4p static guardrail, so it is no longer wired into `agent.py`.
  - A 4p same-turn static neutral reservation matched the user's duplicate-target diagnosis but regressed the 4p static guardrail to `2/4`; reverted.
  - A target-first blocker gate for static-half avoided foreground-planet collisions but also regressed the 4p static guardrail to `2/4`; reverted. Keep blocker safety in fallback/scorer and exact missions only.
  - A low-value static trap selector for huge production-1/2 neutrals did not improve value-density and regressed the 4p static guardrail; reverted.
  - Enabling known-inbound frontier defense in 4p regressed the 4p static guardrail and did not improve value-density; reverted.
- Rejected 4p static inbound-reservation experiment:
  - A narrow-looking rule to skip static neutral targets with sufficient own inbound ships still collapsed 4p starter and previous-static guardrails to `2/10` in `runs/benchmark_matrix_20260511_014623.csv`.
  - Reverted it. The repeated-launch waste is real, but changing 4p static target selection needs an opponent-conditioned trigger rather than a global reservation rule.
- Rejected 4p static-stall unlock experiment:
  - Letting fallback act in 4p when static-half had no legal launch improved the hard loss bank from `4/15` to `6/15` for the `behind_any` trigger, but quick guardrails collapsed from `32/35` to `25/35`.
  - Rejected. The fallback scorer needs a sharper opponent/map trigger before it can override the 4p static lock.
- Frontier/backline logistics experiment:
  - Implemented as `missions.frontier_logistics_moves`.
  - Full passive fortification badly regressed 4p starter/static guardrails (`7/20` from `20/20`), so it is not enabled.
  - Active known-inbound defense recovered 4p but was a 2p local wash, moving one win from value-density to reinforcement. Keep it as a tested module until replay losses justify a narrower runtime trigger.
- Latest safe public-best-shaped matrix: `runs/benchmark_matrix_20260510_202037.csv`.
  - 2p rows: 126/140 wins across the listed hard opponents.
  - 4p rows: 121/140 wins across the listed hard opponents.
  - Guardrail rows stayed clean: 2p starter/static 40/40 and 4p starter/static/previous-static 60/60.
  - Main remaining weakness: 4p versus fast exact/value-density-style pressure.
