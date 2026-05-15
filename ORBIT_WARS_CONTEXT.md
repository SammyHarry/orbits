# Orbit Wars Context

This file is the local reference for the Kaggle Orbit Wars competition work in this repo.

## Competition Snapshot

- Competition: Kaggle Orbit Wars, a featured simulation competition.
- Goal: Write an AI bot for a 2-player or 4-player free-for-all continuous-space RTS.
- Start date: April 16, 2026.
- Entry/team merger deadline: June 16, 2026 at 11:59 PM UTC.
- Final submission deadline: June 23, 2026 at 11:59 PM UTC.
- Post-deadline evaluation: June 24, 2026 to approximately July 8, 2026, or until leaderboard convergence.
- Submissions: up to 5 per day. Kaggle evaluates submitted agents in ladder episodes and shows the best scoring bot on the leaderboard.
- Prize structure: top 10 places, $5,000 each.

## Core Game Rules

- Board: 100x100 continuous 2D space, origin at top-left.
- Sun: centered at `(50, 50)`, radius `10`. Fleets whose path crosses the sun are destroyed.
- Game length: 500 turns unless elimination occurs first.
- Winner: player with the highest total ships on owned planets plus active fleets.
- Symmetry: planets and comets are placed with 4-fold mirror symmetry around the center.
- Player starts: each player starts with one home planet with 10 ships.

## Planets

Observation row format:

```python
[id, owner, x, y, radius, ships, production]
```

- `owner`: player id `0-3`, or `-1` for neutral.
- `production`: integer `1-5`; owned planets generate this many ships each turn.
- `radius`: `1 + ln(production)`.
- Map size: 20-40 planets, arranged as 5-10 symmetric groups of 4.
- Static planets: farther from the sun; do not rotate.
- Orbiting planets: inner planets rotate around the sun at `angular_velocity` from the observation.
- Use `initial_planets` and `angular_velocity` to predict orbiting planet positions.

## Fleets

Observation row format:

```python
[id, owner, x, y, angle, from_planet_id, ships]
```

Fleet speed:

```python
speed = 1.0 + (maxSpeed - 1.0) * (log(ships) / log(1000)) ** 1.5
```

- Default `maxSpeed` is `6.0`.
- One ship moves at 1 unit/turn.
- Large fleets move faster, approaching 6 units/turn.
- Fleets travel in a straight line from the launch angle.
- Fleet removal conditions: out of bounds, crosses the sun, or collides with a planet/comet.
- Collision detection is continuous along the whole movement segment, not only at the endpoint.

## Actions

Agent return format:

```python
[[from_planet_id, direction_angle, num_ships], ...]
```

- `direction_angle`: radians, where `0` points right and `pi / 2` points down.
- Can only launch from owned planets.
- Cannot launch more ships than the planet currently has.
- Multiple launches from one or more owned planets are allowed in the same turn.
- Return `[]` to take no action.

## Comets

- Spawn steps: 50, 150, 250, 350, 450.
- Spawn in symmetric groups of 4, one per quadrant.
- Act like temporary planets: capturable, produce ships, can launch fleets while present.
- Radius: `1.0`.
- Production: `1` ship/turn when owned.
- Default comet speed: `4.0` units/turn.
- Departing comets are removed before fleet launch, so the agent cannot launch from a comet on its expiration turn.
- Use `comets`, `path_index`, `paths`, and `comet_planet_ids` from the observation to predict them.

## Turn Order

1. Remove expired comets.
2. Spawn scheduled comet groups.
3. Process player fleet launches.
4. Apply production to owned planets and comets.
5. Move fleets and queue collisions.
6. Rotate orbiting planets and move comets; moving bodies can sweep fleets into combat.
7. Resolve queued planet combats.

## Combat Notes

- Arriving fleets are grouped by owner and summed.
- The largest attacking force fights the second largest; only the difference can survive.
- If the surviving force owns the planet, it reinforces the garrison.
- If the surviving force is hostile, it fights the garrison; surplus captures the planet.
- If top attacking forces tie, all attacking ships are destroyed.
- Score margin in an episode does not affect rating updates; only win/loss/draw matters.

## Observation Fields

Expected fields:

```python
planets             # list of planet/comet rows
fleets              # list of fleet rows
player              # current player id
angular_velocity    # orbit speed for inner planets
initial_planets     # starting planet rows
comets              # active comet group data
comet_planet_ids    # ids of planets that are comets
remainingOverageTime
```

Convenience imports:

```python
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT
```

## Local Setup Commands

Install environment:

```bash
pip install "kaggle-environments>=1.28.0"
```

Run a local match:

```bash
python - <<'PY'
from kaggle_environments import make

env = make("orbit_wars", configuration={"seed": 42}, debug=True)
env.run(["main.py", "random"])
for i, s in enumerate(env.steps[-1]):
    print(f"Player {i}: reward={s.reward}, status={s.status}")
PY
```

Submit a single-file agent:

```bash
kaggle competitions submit orbit-wars -f main.py -m "message here"
```

Submit a bundled agent:

```bash
tar -czf submission.tar.gz main.py helper.py model_weights.pkl
kaggle competitions submit orbit-wars -f submission.tar.gz -m "message here"
```

## Strategy Implications To Reuse Later

- Account for travel time: target garrison may grow while the fleet is in transit.
- Avoid direct launch paths that intersect the sun.
- Avoid duplicate over-attacks where several planets send too many ships to one target.
- Prefer high-production low-garrison targets early, but account for distance and safety.
- Predict orbiting planet positions before aiming, especially for longer trips.
- Track enemy fleets so defense and counter-captures use expected future garrisons, not current garrisons.
- Comets can be opportunistic, but they disappear and only produce 1 ship/turn.
- In a rating system based only on win/loss/draw, robust survival and conversion to wins matters more than point margin.

## Research and Prior-Art Notes

Research date: May 8, 2026.

Closest predecessor: Orbit Wars is a continuous-space, rotating/sun-obstacle successor to Planet Wars/Galcon-style games. Public Orbit Wars summaries describe it as building on the 2010 Planet Wars challenge, so Planet Wars papers and post-mortems are the most relevant prior art. Do not copy active competition code; use public prior art only for high-level strategy and evaluation ideas.

Useful sources:

- Orbit Wars public competition summary: https://www.competehub.dev/en/competitions/kaggleorbit-wars
- Simon M. Lucas, "Game AI Research with Fast Planet Wars Variants" (2018): https://arxiv.org/abs/1806.08544
- Simon M. Lucas et al., "Efficient Evolutionary Methods for Game Agent Optimisation: Model-Based is Best" (2019): https://arxiv.org/abs/1901.00723
- Gabor Melis, "Planet Wars Post-Mortem" (2010): https://quotenil.com/planet-wars-post-mortem.html
- Jay Scott, "Planet Wars strategy" / oddshrimp notes: https://satirist.org/ai/planetwars/strategy.html
- Baldominos Gomez et al., "Planet Wars: an Approach Using Ant Colony Optimization" (2018): https://hdl.handle.net/10016/49453
- Fernandez-Ares et al., "Optimizing player behavior in a real-time strategy game using evolutionary algorithms" (2011): https://doi.org/10.1109/CEC.2011.5949863
- Fernandez-Ares et al., "Adaptive bots for real-time strategy games via map characterization" (2012): https://doi.org/10.1109/CIG.2012.6374185
- Ziolko and Kruk, "Automatic reasoning in the Planet Wars game" (2013): https://journals.umcs.pl/ai/article/view/3339
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning" (2019): https://www.nature.com/articles/s41586-019-1724-z
- Samvelyan et al., "The StarCraft Multi-Agent Challenge" (2019): https://arxiv.org/abs/1902.04043
- ICLR Blogposts 2026, "Using Graph Neural Networks in Reinforcement Learning: A Practical Guide": https://iclr-blogposts.github.io/2026/blog/2026/rl-with-gnns/

What has worked before:

- Forward futures and surplus are central. The Planet Wars winner evaluated "full attack futures" and computed per-planet surplus: ships that can leave without invalidating future orders or causing loss under known/possible attacks. The current `CombatForecast.keep_needed` is a good first step, but the next useful upgrade is source-specific surplus under candidate outgoing moves, not only static reserve.
- Sniping-aware neutral expansion matters. Strong Planet Wars agents learned that taking a neutral with minimum force can be bad if the opponent can immediately recapture after the neutral defense has been depleted. Classify targets as safe, contested, or unsafe by comparing our arrival, enemy reaction time, and post-capture garrison.
- Ship redistribution is not optional. Multiple papers and post-mortems call out rebalancing/supply movement from safe rear planets to front or high-value influence points. This repo currently launches mostly conquest moves; add explicit reinforcement/redistribution moves before spending all surplus on captures.
- Expansion, defense, and attack need phase/map conditioning. Genetic/evolutionary Planet Wars work improved rule bots by tuning parameters offline, then selecting parameter sets by map geometry such as base distance and dispersion. For Orbit Wars, use opening/midgame/endgame plus geometry features: sun occlusion, orbiting planet density, safe static clusters, starting distance to rich neutrals, and number of contested central planets.
- Model-based tuning is a practical win. Fast Planet Wars variants showed that rapid rollouts enable noisy parameter optimization, and later work found model-based optimizers such as NTBEA/SMAC stronger than naive/random evolutionary search. This suggests tuning heuristic weights, mission priorities, reserve margins, and neutral-safety thresholds over many seeds before investing in heavy RL.
- Rolling-horizon/evolutionary planning can beat shallow MCTS in fast Planet Wars variants. Orbit Wars has larger geometry complexity, so a small candidate-set rolling horizon over mission templates may be more practical than generic tree search over raw launches.
- Long moves have high opportunity cost. Oddshrimp notes call out cross moves/cross attacks as suspicious because ships in flight cannot respond. Add an opportunity-cost penalty for long travel, especially when a closer source could cover the same goal or when a long fleet weakens a front.
- Aggression/greed balance is opponent- and map-dependent. Prior bots failed when they were globally too greedy or too aggressive. Keep opponent profiling, but use it to shift thresholds: punish greedy enemies by earlier attack/tacking; punish aggressive enemies by sniping their neutral captures and maintaining front reserves.
- Multi-agent deep RL results from StarCraft are relevant mainly as direction, not near-term implementation. AlphaStar-style league/self-play plus imitation learning works at scale, and SMAC/GNN work supports graph representations for multi-agent coordination. For this repo, keep the lightweight graph scorer as an imitation/ranking layer around deterministic legality, combat, and geometry safeguards.
- The ICLR GNN-RL practical guide is directly relevant to the Orbit Wars learning track because it emphasizes graph observations, variable-size inputs, dynamic action spaces, edges-as-actions, and invalid-action masking. Map Orbit Wars as: planet/comet nodes, possible launch edges, edge features for distance/travel/sun risk/required ships/enemy pressure, and hard masks for illegal or strategically unsafe moves. Use this first as an offline candidate edge-ranker or opponent-behavior model, not as an online PPO controller in the submitted agent.

Concrete backlog implied by the research:

- Add mission categories before generic capture: defend/rescue, redistribute/supply, safe neutral, contested neutral with anti-snipe overfill, enemy attack, finishing attack.
- Add neutral safety labels based on enemy reaction and post-capture garrison.
- Add a front/influence model that decides where spare ships should be positioned, not just which planet to attack.
- Add map characterization features and phase-specific heuristic weights.
- Tune heuristic constants through seed-batch self-play/benchmarking instead of hand-editing one coefficient at a time.
- Use replay/imitation examples for candidate ranking, but keep hand-coded safety gates for sun avoidance, ship reserve, duplicate over-attack, and comet expiry.
- Try a GNN-RL-inspired edge-policy experiment: build graph snapshots, train an offline GNN/edge scorer on heuristic/self-play/replay labels, then distill it into compact JSON weights before submission. The submitted bot should continue to use deterministic masks and planners for legality, ship counts, defense reserves, and sun avoidance.
- Keep `graph_edge_ranker.json` offline until benchmarked. The first implementation exports graph-augmented rows and a pure-Python linear edge ranker, but runtime integration should only happen after it improves the benchmark matrix without regressing starter/static-half matchups.

## Latest Local Benchmark Notes

Updated May 8, 2026:

- Submitted `submission.tar.gz` as `52439134` with message `adaptive 2p static opener v2` at `2026-05-08 02:27:51.310000`; initial status was `PENDING`.
- Submitted `submission.tar.gz` as `52439742` with message `reachable launch safety gate v3` at `2026-05-08 02:52:38.503000`; initial status was `PENDING`.
- Before v3, submission `52439134` had reached public score `625.4`; previous `52437628` had reached `529.5`.
- v3 adds a hard launch legality gate: a move ray must hit the intended target before the sun or board exit. This prevents static/fallback launches from wasting ships into the sun or void. Local benchmark slices matched v2: seeds 500-509 key matrix and seeds 600-619 key matrix showed no measurable regression.
- Added local 2p-only early-tempo candidate after replay analysis showed a common loss mode: strong opponents launch on steps 1-6 while our v2/v3 opening can wait until step 9 or, in episode `76068947`, step 31. On that exact replay observation, the local candidate would launch at step 18 with an 8-ship capture-sized fleet.
- The 2p-only tempo candidate benchmarked well locally and is not submitted yet. Seeds 600-619: 2p starter/static moved to 18/20, value-density improved to 12/20, nearest-sniper improved to 20/20; 4p stayed at baseline because the mission is gated off for 4p. Self-opponent seeds 600-619: 2p vs previous v2/v3 approximations 15/20, 4p vs previous v1/v2/v3 20/20.
- Do not enable naive 4p tempo. Scratch variants regressed badly: naive 4p tempo dropped starter/static/self-opponent to around 6/10 on seeds 500-509 and 13/20 on seeds 600-619; stricter variants still damaged starter/static. Keep 4p baseline unless a separate benchmark-backed rule emerges.
- Added archived local opponents to benchmark against previous submitted behaviors: `zoo:previous_nearest_static_v1`, `zoo:previous_adaptive_static_v2`, and `zoo:previous_reachable_static_v3`.
- Current local v5 candidate is: v3 reachable launch safety + 2p-only early tempo + previous-model benchmark harness. It is not submitted.
- Submitted v5 as `52440984` with message `v5 2p tempo safety selfbench` at `2026-05-08 03:48:34.337000`; initial status was `PENDING`.
- Rejected static capture top-up. Replay inspection found static-half can send too few ships into hardened neutrals, but a generic top-up regressed local benchmark slices, especially 4p starter and 2p self-opponent comparisons. Leave this out unless a narrower benchmark-backed version is found.
- Current submitted results checked after v3 episodes: `52439742` score `608.9`, `52439134` score `593.8`, `52437628` score `508.8`, `52435633` score `452.9`.
- Small-neutral opening was tested and rejected as a default mission. It launched faster, but the 5-seed zoo slice fell to 40% vs starter/static-half and 20% vs value-density in both 2p and 4p. Keep it as an opt-in experiment only.
- The current default uses an adaptive static opener. In 2p it switches from nearest-static to value-static only when the nearest target is inefficient: the value target has no larger garrison than nearest, or nearest has more than the current half-fleet plus a small margin. In 4p it keeps the nearest-static baseline.
- Seeds 500-509, 10 games/opponent: 2p value-density improved from 3/10 to 7/10 while starter/static/nearest stayed at 10/10. 4p stayed effectively baseline: starter/static/random/reserved/avoid-sun at 10/10, nearest-sniper 9/10, value-density 7/10.
- Seeds 600-619, key opponents: adaptive and baseline both scored 17/20 vs 2p starter/static; adaptive improved 2p value-density from 5/20 to 9/20. 4p was unchanged on starter/static/value-density.
- Do not submit a GNN/RNN-heavy runtime model. If using Kaggle GPU, use it only for offline training/experiments, then distill to compact JSON weights for pure-Python inference.

## Compliance Notes

- Do not use network ingress or egress during an evaluated episode.
- Do not privately share competition code outside the Kaggle team during the competition.
- Publicly shared competition code must be shared through Kaggle competition forums/notebooks under a permissive open-source-compatible license.
- External data/tools must be reasonably accessible to all participants and comply with competition rules.

### May 8, 2026 v6 Local Experiments

- User-visible issue: our bot sometimes appears to wait several turns before making the same opening decision that stronger opponents make earlier, and sometimes launches at moving/orbiting targets that miss and fly off-screen.
- Rejected a strict no-under-send static opener. It correctly avoided sending 20 into a 23-ship neutral, but local benchmark regressed: seeds 500-509 fell to 2p `2/10` vs archived v3 and 4p `7/10` vs starter. The partial static-half pressure is ugly but currently buys tempo.
- Rejected a broad fallback unlock after static opener skip. It was worse: seeds 500-509 dropped to 2p `0/10` vs archived v3 and 4p `3/10` vs starter.
- Rejected an early 20-ship partial-pressure rule for medium productive neutrals. It made decisions earlier but regressed the larger seed-600 benchmark: 2p starter/static `16/20`, archived v3 `9/20`, worse than v5.
- Accepted dynamic target safety in fallback scoring. `launch_is_likely_to_hit_target` now rejects comet targets unless very near and rejects orbiting targets whose predicted future position is off the current launch ray. This targets the visible ships-flying-into-space failure mode without touching the static opener.
- Accepted safer exact-capture tempo tweak. Early tempo now starts at source ships `24` instead of `28`, but only targets static neutral planets with production `>=2`, and still sends capture-sized fleets only. This speeds up some 2p captures without weakening neutrals for opponents.
- Current local benchmark with dynamic safety + exact-capture tempo, seeds 600-619, 20 games/opponent:
  - 2p: starter `18/20`, starter_static_half `18/20`, value_density `12/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `15/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `11/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- This matches the strong v5 baseline while addressing two concrete behavior complaints. Do not submit unless explicitly asked.

### May 8, 2026 v6 Final Pre-Submit Notes

- Added `PhaseContext` continuous strategy weights in `src/orbit_wars_bot/phase.py`: expansion, contest, attack, defense, endgame, travel urgency, plus pressure/lead signals. This is now plugged into fallback candidate scoring so neutral/enemy priorities and travel penalty blend smoothly instead of using only hard time stages.
- Added first useful capture timing to `tools/benchmark_matrix.py`: every benchmark row now includes `first_capture_rate` and `avg_first_capture_step`, based on the first step where player 0 owns more planets than at game start. This supports tuning openings by first capture timing, not only win rate.
- Tried and rejected a defensive reinforcement mission that sent to owned planets under forecasted attack. It passed tests but regressed the 4p smoke benchmark badly (`4/10` vs starter/static/previous v3), so it was removed before submission. Keep reinforcement as a future phase-aware idea, but it must not run before the static opener without a much tighter trigger.
- Final v6 smoke benchmark, seeds 500-509, 10 games/opponent:
  - 2p: starter `10/10`, starter_static_half `10/10`, value_density `7/10`, nearest_sniper `10/10`, previous_reachable_static_v3 `8/10`, avg first capture step `25.4`.
  - 4p: starter `10/10`, starter_static_half `10/10`, value_density `7/10`, nearest_sniper `9/10`, previous_reachable_static_v3 `10/10`, avg first capture step about `35-37`.
- Tests before submit: `70 passed`.

### May 8, 2026 Big-Jump Planning Notes

- v6 completed at public score `559.8`, below v3 (`591.7` at the latest check) and not a meaningful ladder jump. Treat v6 as infrastructure, not a breakthrough.
- Added `docs/big_jump_game_plan.md` with the next strategy program: opponent policy modeling, explainable decisions, first-capture optimization, phase-aware protocol blending, counter-capture planning, and offline learning/distillation.
- Added `src/orbit_wars_bot/diagnostics.py` and `tools/explain_decision.py` to explain local decisions by layer, phase weights, candidate scores, required ships, and rejection reasons.
- Added competitive first-capture timing to `tools/benchmark_matrix.py`: `avg_first_capture_delta` is our first capture step minus fastest opponent first capture step. Positive means we are slower.
- Collected 6,297 winner action-sequence examples from existing replays, excluding team `Sam Harrington`, and trained a local `graph_sequence_predictor.json`. It benchmarked neutral on the 10-game smoke slice because static missions dominate early behavior; do not assume this is a winning learned policy yet. Next learning work should make replay policy influence mission choice or post-static fallback situations.
- A tiny 2-game value-density timing check showed `avg_first_capture_delta=9.0`, confirming the opening tempo problem can be measured directly.

### May 8, 2026 Replay Policy Analysis Follow-Up

- Moved root `graph_sequence_predictor.json` to `runs/offline_models/graph_sequence_predictor_replay_winners_20260508.json` so it will not auto-load or be bundled accidentally. Future learned sequence models should stay offline until explicitly promoted.
- Added `src/orbit_wars_bot/replay_analysis.py` and `tools/analyze_replays.py` for replay policy summaries: first launch, first capture, first-capture delta, launch volume, ships launched, neutral/enemy/own target mix.
- Current downloaded replay aggregate:
  - Our rows: avg first launch `19.1`, avg first capture `48.0`, avg capture delta `+11.1`.
  - Winning opponents: avg first launch `6.9`, avg first capture `16.1`, avg capture delta `-4.4`.
  - Winning opponents show lower pure aggression and higher reinforcement/rally rate than us: they are not simply attacking more; they act earlier and redistribute more intelligently.
- Leaderboard top on May 8, 2026 is already `1600+`, so local starter/static benchmarks are only guardrails. The real target should be replay-derived winner behavior and policy adaptation.
- Tried a tightly gated early tempo expansion extension that allows very close productive orbiting neutral captures when ETA <= 2 and the moving-target safety gate says the launch should still hit. It passes tests and is neutral on smoke seeds; keep as safe coverage but do not treat it as a breakthrough.
- Export check after moving the sequence predictor: `graph_sequence_predictor.json` is no longer bundled. `graph_scorer.json` is still bundled and has been part of the existing learned fallback path.

### May 8, 2026 Opening Policy Iteration

- Extended replay policy analysis with first-launch details: category, ships, target owner/ships/production/distance, and whether first launch was capture-sized.
- Replay first-launch detail finding: winning opponents often either send small exact captures very early or aim at targets our current-ray analyzer marks `unknown`, likely future/intercept shots. This motivated moving-target intercept work.
- Added approximate orbiting target intercept support with `safe_intercept_angle` in `game.py`, wired into fallback scorer/scorer legality and early tempo. This lets the bot lead close orbiting targets instead of only aiming at current position.
- Added a tightly gated 2p adaptive fast exact-capture mission: capture-sized only, productive neutral only, low target ships, small source reserve, source ships <=23, and before step 8 it requires visible enemy launch pressure. This is meant to respond to fast opponents rather than always racing low-skill slow bots.
- Benchmark result for adaptive fast exact-capture + intercept, seeds 600-619: 2p starter/static `18/20`, value-density `13/20`, nearest `20/20`, previous-v3 `14/20`; 4p starter/static/value-density/nearest/previous-v3 `20/20`, `20/20`, `11/20`, `17/20`, `20/20`. This improves value-density but slightly regresses previous-v3 compared with the prior local candidate.
- Added `tools/benchmark_games.py` for per-seed diagnostics. On 2p value-density seeds 600-619, losses averaged max production `27.7` and max planets `9.3`; wins averaged max production `72.0` and max planets `28.2`. Current losses are not only first-capture timing; they are weak midgame production conversion and eventual elimination.
- Rejected a broader 2p high-production static target preference. It dropped smoke results against starter/static and previous-v3, so it was reverted.
- Tests after current kept changes: `80 passed`. Export check: no `graph_sequence_predictor.json` bundled.

### May 8, 2026 Capture-Aware Opening Update

- Added a narrow 2p static-stall unlock in `agent.py`: if static targets exist but the static-half mission has no move, fallback is allowed only after step 45, before step 180, with neutrals remaining, and only when production or ship lead is negative. This keeps the broad fallback unlock rejected above out of 4p and out of healthy openings.
- Fixed the user-observed neutral weakening problem in the 2p selective static opener. If half-send would fail to capture a neutral static target, the bot now sends exact capture size when it can keep a 10-ship reserve; otherwise it skips instead of donating a softened planet to the opponent. Enemy-owned static targets are skipped when half-send would not beat the current garrison.
- Expanded early productive orbiting-neutral capture from ETA `<=2` to ETA `<=16`, backed by `safe_intercept_angle`. This targets winner replay behavior where strong bots appear to lead moving targets instead of waiting for static-only openings.
- Hard matrix after capture-aware static + orbiting intercept, seeds 600-619, 20 games/opponent:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `17/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `18/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Per-seed value-density improvements: previous hard losses seed `600`, `606`, and `612` are now wins. Remaining 2p value-density losses on seeds 600-619 are `611`, `616`, and `618`.
- Tests after kept changes: `83 passed`.

### May 8, 2026 Signed Phase Fix

- Fixed `PhaseContext.ship_lead` and `production_lead` to preserve negative values. They were incorrectly clamped to `0..1`, which meant the static-stall unlock condition could never see that we were behind, and defense weighting from negative ship lead never activated.
- Added a regression test to ensure negative lead values survive and increase defense weighting.
- Hard matrix after signed phase fix, seeds 600-619, 20 games/opponent:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `18/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `18/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Remaining 2p value-density losses after signed phase are `611` and `616`; seed `618` flipped back to a win.
- Tried a medium-garrison high-production exact-capture mission. It flipped seed `611` but broke seed `601`, leaving hard value-density at `18/20` with extra complexity, so it was reverted.
- Tests after kept signed-phase changes: `84 passed`. Rebuilt `submission.tar.gz`; `graph_sequence_predictor.json` remains excluded.

### May 8, 2026 Lightweight Opponent Policy Predictor

- Added a pure-Python opponent policy predictor to `OpponentProfiler`. It is a distilled GNN-RNN-style approximation: planets are graph nodes, possible enemy launches are directed edges, and observed opponent expansion/aggression/repeated target counts are the sequence state.
- Runtime usage is deliberately small: fallback candidate scoring discounts neutral targets that the predictor thinks an enemy is likely to race. It does not override static/opening missions.
- Added diagnostics output `predicted_enemy_pressure` per candidate so replay/loss analysis can show when the policy model expects an opponent contest.
- Hard matrix with predictor stayed benchmark-neutral versus the signed-phase candidate, seeds 600-619:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `18/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `18/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- This is infrastructure for policy adaptation, not a standalone score jump yet. Next useful step is to calibrate the predictor weights from replays rather than hand-tuning the fallback penalty.
- Tests after predictor changes: `86 passed`. Rebuilt `submission.tar.gz`; `graph_sequence_predictor.json` remains excluded.

### May 9-10, 2026 v8 Submission and Ladder Replay Review

- Saved v7 bundle as `submissions/v7_capture_static_orbit_signed_phase_policy_hook.tar.gz`.
- Added a high-production early-tempo reserve tweak: source planets with production `>=4` use a lower exact-capture reserve (`max(12, production * 2)`) so rich home planets can make the capture-sized neutral moves seen in winner replay openings.
- Smoke before submission, seeds 500-509, 10 games/opponent:
  - 2p: starter `10/10`, starter_static_half `10/10`, value_density `10/10`, nearest_sniper `10/10`, previous_reachable_static_v3 `10/10`.
  - 4p: starter `10/10`, starter_static_half `10/10`, value_density `7/10`, nearest_sniper `9/10`, previous_reachable_static_v3 `10/10`.
- Submitted v8 as `52488252` with message `v8 high prod tempo policy predictor`. It completed successfully and reached public score `690.5` at the latest check, the best score so far.
- Saved v8 bundle as `submissions/v8_high_prod_tempo_policy_predictor_52488252.tar.gz`.
- Hard local matrix for submitted v8, seeds 600-619, 20 games/opponent:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `18/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `18/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Downloaded eight recent v8 ladder replays to `replays/v8` and summarized them in `runs/replay_policy_summary_v8_ladder.csv`.
- v8 ladder replay sample: our rows were 4 wins / 4 losses, avg first launch `11.2`, avg first capture `18.6`, avg first-capture delta `-2.3`. Winning opponents averaged first launch `3.5`, first capture `18.5`, delta `-0.2`.
- Ladder loss signal: strong opponents reinforce/rally heavily. Several winning opponents show reinforcement rates around `0.33-0.49`, while our losses often remain more attack-heavy or stall in 4p low-production starts.
- Tried a narrow 4p low-production exact-capture opener to address a ladder 4p stall. It regressed smoke guardrails: 4p starter/static/previous-v3 dropped to `9/10` and 4p value_density dropped to `6/10`, so it was reverted.
- Tests after reverting the rejected 4p opener: `87 passed`.

### May 10, 2026 Top Public Replay Mining and Adaptive v9 Candidate

- Pulled current public leaderboard snapshot to `kaggle-data/leaderboard/orbit-wars.zip`. Top score at pull time: `bowwowforeach` `1717.4`; v8 remains our best submitted score at `690.5`.
- Crawled the public episode graph starting from our v8 submission `52488252`. The crawl discovered public episodes involving top teams including `bowwowforeach`, `flg`, `Ebi`, `Vadasz`, `Shun_PI`, `Erfan Eshratifar`, `kovi`, `Ousagi`, `sash`, `lookaside`, `ShunkiKyoya`, and `ymg_aq`. Kaggle returned `429 Too Many Requests` after about 9k discovered episodes, so future crawls should rate-limit and resume from cached metadata.
- Downloaded 24 selected top-team public replays to `replays/top_public` and summarized them in `runs/replay_policy_summary_top_public.csv`.
- Top public replay signal: winning top-team rows averaged first launch `5.2`, first capture `11.4`, and showed heavy own-planet reinforcement/rally behavior. Most first launches targeted neutral planets, and 13/18 known neutral first launches were capture-sized.
- Trained a compact `GraphSequencePredictor` from 15,034 winner action-sequence examples extracted from top public replays. It passed tests but regressed smoke (`2p value_density` from `10/10` to `9/10`), so `graph_sequence_predictor.json` was removed and is not bundled. Keep `runs/top_public_graph_sequence_predictor.json` as an offline experiment artifact only.
- Added opponent profiling support for enemy self-reinforcement: `PlayerProfile.launches_toward_own` and `reinforcement_rate`. This lets the planner distinguish direct attacks, neutral expansion, and rally/consolidation policies.
- Added a tightly gated `adaptive_rally_moves` mission. It activates only in 2p, after step `100`, with at least 3 owned planets, and only when the opponent profile shows enough attack/rally signal plus a vulnerable owned frontier planet. A broader step-70 version caused a real seed-501 regression and was tightened.
- Added a top-replay-inspired unsignaled exact-capture exception: before step 8, the bot may launch without waiting for an enemy signal only for very high-production (`>=4`), low-garrison (`<=10`) neutral targets that can be captured exactly. This matches observed top opening behavior while avoiding broad low-value early sends.
- Hard matrix after adaptive rally + unsignaled high-value exact capture, seeds 600-619, 20 games/opponent:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `19/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `19/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Compared with v8, this improves 2p value-density from `18/20` to `19/20` and improves hard-set average first capture from `16.1` to `14.8`, with 4p unchanged.
- Tests after kept changes: `90 passed`. `graph_sequence_predictor.json` remains excluded.

### May 10, 2026 v10 Production-Aware 4p Opening Candidate

- Confirmed production is tracked directly on every `Planet` as `planet.production` and used in phase lead, graph features, target scoring, combat forecast growth, and mission gates.
- Remaining v9 hard losses were concentrated in 4p value-density/nearest games with slow first captures. Top public replay split showed top 4p winners average first launch `6.42`, first capture `10.83`, and high reinforcement rate `0.416`.
- Added `four_player_fast_exact_capture_moves`: a narrow 4p-only exact-capture opener for nearby productive neutrals. Gates: first 8 steps only, target production `>=3`, target ships `<=9`, distance `<=30`, exact capture only, no comets, safe/intercept angle required. This deliberately avoids the earlier rejected low-production 4p opener.
- Wired the 4p exact opener after 2p fast exact and before other missions.
- Raised the source-garrison cap to allow first actionable observations after home-planet production, but this did not change the hard matrix relative to the initial 4p opener candidate.
- Hard matrix after the 4p production-aware opener, seeds 600-619, 20 games/opponent:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `19/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `19/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `13/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Compared with v9, this improves 4p value-density from `12/20` to `13/20` and improves 4p avg first capture from `26.2` to `20.9`, with 2p unchanged.
- Tests after kept changes: `92 passed`.

### May 10, 2026 v11 Adaptive Production-Leader Candidate

- Pulled current leaderboard: top score at check time was `bowwowforeach` `1729.2`; v10 submission `52502302` was still pending at the start of this iteration.
- Re-analyzed top public replay rows split by player count:
  - 2p top winners: avg first launch `4.0`, first capture `11.92`, expansion rate `0.246`, aggression `0.209`, reinforcement `0.311`.
  - 4p top winners: avg first launch `6.42`, first capture `10.83`, expansion rate `0.070`, aggression `0.316`, reinforcement `0.416`.
- Tried a direct 4p reinforcement mission against known inbound enemy fleets. It failed smoke badly (`4p starter/static/previous-v3` dropped from `10/10` to `4/10`), so it was reverted.
- Tried a 4p high-production static exact-capture rule. It regressed smoke (`4p starter/static/previous-v3` dropped to `7/10`, value-density to `6/10`), so it was reverted.
- Added rare adaptive production-leader pressure missions:
  - `four_player_leader_pressure_moves`: in 4p, if a production leader is far ahead, attack one of that leader's valuable planets when the source can safely afford exact capture.
  - `two_player_comeback_attack_moves`: in 2p, if static expansion is falling behind a production leader, attack high-production enemy planets when the source has safe surplus.
- These missions passed smoke and hard matrix with no regression, but did not improve the 600-619 hard results. Treat this as an adaptability candidate, not a proven score jump.
- Hard matrix after v11 adaptive pressure candidate, seeds 600-619:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `19/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `19/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `13/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Tests after kept v11 candidate: `94 passed`.

### May 10, 2026 Public v10 Regression and Rollback

- v10 submission `52502302` completed at public score `507.7`, much worse than v8 (`682.2` at the same check). Treat v10's 4p production exact opener as rejected despite local hard-matrix improvement.
- Downloaded v10 public/validation replays to `replays/v10_bad` and summarized them in `runs/replay_policy_summary_v10_bad.csv`.
- v10 bad-replay sample: our avg first launch `18.5`, avg first capture `32.2`, avg capture delta `+13.5`; winning opponents avg first launch `2.3`, first capture `7.3`, delta `-3.3`. One v10 loss had first launch `31` and first capture `84`, confirming the real ladder punished slow opening behavior that local tests did not expose.
- Tried two additional adaptive ideas after v10:
  - Direct 4p reinforcement against known inbound fleets: rejected, smoke dropped 4p starter/static/previous-v3 to `4/10`.
  - 4p exact static high-production capture: rejected, smoke dropped 4p starter/static/previous-v3 to `7/10` and value-density to `6/10`.
- Tried rare production-leader pressure missions for 4p and 2p. They passed smoke and hard matrix but were hard-matrix neutral, so they were removed from the active rollback to keep the bot simpler until there is replay evidence they help.
- Active workspace and `submission.tar.gz` are now rolled back to the safer v9-style candidate: v8 plus 2p unsignaled high-value exact capture, reinforcement-rate profiling, and narrowly gated 2p adaptive rally. No 4p exact opener and no leader-pressure missions.
- Rollback hard matrix, seeds 600-619:
  - 2p: starter `20/20`, starter_static_half `20/20`, value_density `19/20`, nearest_sniper `20/20`, previous_reachable_static_v3 `19/20`.
  - 4p: starter `20/20`, starter_static_half `20/20`, value_density `12/20`, nearest_sniper `17/20`, previous_reachable_static_v3 `20/20`.
- Saved rollback bundle as `submissions/v9_rollback_after_v10_public_regression.tar.gz`. Do not submit v10/v11-style 4p opener again without stronger public replay evidence.

## 2026-05-10 v12 Candidate: Reactive 4p Exact Opener

Implemented a narrow 4-player exact-capture opener based on top-public replay timing:

- Fires only in 4p, only through step 12, only after an enemy fleet is visible.
- Targets neutral production >= 4, garrison <= 16, distance <= 38.
- Sends exactly `target.ships + 1`, with normal safe-spend and intercept gates.
- Leaves slow starter/static openings on the prior static-half protocol.

Rejected variants before this:

- Strict target-first collision gating in live policy: kept helper/tests, disabled behavior because it cost hard-matrix wins.
- Unconditional 4p exact opener: improved value-density but regressed starter/static badly.
- Reactive 4p exact through step 24: improved value-density but caused a late interference loss on seed 602.

Validation:

- `PYTHONPATH=src pytest -q`: 94 passed.
- Hard matrix `runs/benchmark_matrix_20260510_045948.csv`, seeds 600-619:
  - 2p starter 20/20, static-half 20/20, value-density 19/20, nearest-sniper 20/20, previous-v3 19/20.
  - 4p starter 20/20, static-half 20/20, value-density 16/20, nearest-sniper 17/20, previous-v3 20/20.
- Compared to rollback hard matrix `runs/benchmark_matrix_20260510_042327.csv`, the main gain is 4p value-density 12/20 -> 16/20 with no starter/static/previous-v3 regression.

Packaged as `submissions/v12_reactive_4p_exact_opener.tar.gz`. Not submitted yet.

## 2026-05-10 v13 Candidate: Static-Only Reactive 4p Exact Opener

Continuation after v12:

- Kept the reactive 4p exact opener but restricted it to static neutral planets only.
- Added an own-fleet gate during the step <= 12 exact window to prevent duplicate early exact launches while a prior exact fleet is still active.
- Motivation: seed 606 showed orbiting exact captures can miss or arrive too late under the real swept moving-planet collision rules. Static-only keeps the local value-density gain without trusting the weak orbiting intercept approximation.

Rejected during this iteration:

- 4p emergency defense/reinforcement based on CombatForecast doomed planets. Smoke regressed starter/static/previous-v3 and did not improve value-density.
- Fast-opponent anti-donation static target switching. It improved value-density smoke but collapsed starter/previous-v3, so it was reverted.
- Single-fleet orbiting exact retry. Same win count as static-only but worse capture timing, so rejected.

Validation:

- `PYTHONPATH=src pytest -q`: 94 passed.
- Hard matrix `runs/benchmark_matrix_20260510_052055.csv`, seeds 600-619:
  - 2p starter 20/20, static-half 20/20, value-density 19/20, nearest-sniper 20/20, previous-v3 19/20.
  - 4p starter 20/20, static-half 20/20, value-density 16/20, nearest-sniper 17/20, previous-v3 20/20.
- Compared to rollback hard matrix `runs/benchmark_matrix_20260510_042327.csv`, main gain remains 4p value-density 12/20 -> 16/20 with no core baseline regression.

Packaged as `submissions/v13_static_only_reactive_4p_exact.tar.gz`. Not submitted yet.

## 2026-05-10 v14 Candidate: Static Reactive + Distilled Graph-Sequence Predictor

Continuation after v13:

- Trained `graph_sequence_predictor.json` from `runs/top_public_sequence_examples.jsonl` using the compact perceptron sequence model.
- The model is a small JSON distilled from public replay sequence examples and is loaded by the existing agent fallback/scorer path. No network/runtime dependency is added.
- Export manifest includes `orbit_wars_bot/graph_sequence_predictor.json` in `submission.tar.gz`.

Rejected during this iteration:

- 4p unsignaled exact opener variants. They kept value-density/nearest wins roughly unchanged but regressed safe 4p starter/static/previous-v3 rows, so they were removed.
- Higher reactive 4p exact source ceiling (`28 -> 48`). It improved timing but dropped 4p value-density hard wins from `16/20` to `14/20`, so it was reverted.
- Target-first blocked-ray legality gates. Full mission-level gating collapsed 4p starter/previous-v3 smoke to `1/10`; fallback-only gating dropped 2p value-density smoke without 4p gain, so it was reverted.

Validation:

- `PYTHONPATH=src pytest -q`: 94 passed.
- Hard matrix `runs/benchmark_matrix_20260510_060313.csv`, seeds 600-619:
  - 2p starter 20/20, static-half 20/20, value-density 19/20, nearest-sniper 20/20, previous-v3 19/20.
  - 4p starter 20/20, static-half 20/20, value-density 16/20, nearest-sniper 17/20, previous-v3 20/20.
- Compared to v13, win counts are neutral; this is an adaptive/public-replay candidate rather than a locally proven matrix improvement.

Packaged as `submissions/v14_static_reactive_plus_sequence_predictor.tar.gz`. Not submitted yet.

## 2026-05-10 v15 Candidate: Remove Public-Regressing Sequence Predictor

Pulled recent Kaggle status and episodes after v14:

- v14 `52504803` completed at public score `609.7`.
- v10 `52502302` is currently `648.2`.
- v8 `52488252` remains best known public score at `682.2`.
- Saved recent episode lists under `runs/kaggle_recent/` for v14, v10, and v8.
- Downloaded 12 recent public replays each to `replays/recent_v14`, `replays/recent_v10`, and `replays/recent_v8`.
- Replay summaries:
  - v14 ours: avg first launch `9.6`, first capture `20.2`, capture delta `+7.4`.
  - v10 ours: avg first launch `11.2`, first capture `23.4`, capture delta `+7.6`.
  - v8 ours: avg first launch `10.9`, first capture `19.3`, capture delta `-3.0`.

Conclusion:

- v14 went backward because the distilled sequence predictor produced some low-quality early/fallback launches that did not convert into fast captures on the real ladder.
- Moved `graph_sequence_predictor.json` to `runs/kaggle_recent/graph_sequence_predictor_v14_rejected.json` so it is not included in new submissions.
- Re-tested target-first fallback safety without the predictor; it still cost a 2p value-density smoke win and was reverted.

Validation:

- `PYTHONPATH=src pytest -q`: 94 passed.
- Hard matrix `runs/benchmark_matrix_20260510_164331.csv`, seeds 600-619:
  - 2p starter 20/20, static-half 20/20, value-density 19/20, nearest-sniper 20/20, previous-v3 19/20.
  - 4p starter 20/20, static-half 20/20, value-density 16/20, nearest-sniper 17/20, previous-v3 20/20.

Packaged as `submissions/v15_no_sequence_predictor_static_reactive.tar.gz`. Not submitted yet.
