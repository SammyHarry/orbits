# Orbit Wars Repo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a usable Python repository for Orbit Wars with a Kaggle-ready baseline agent and a graph-learning scaffold.

**Architecture:** Keep rule-critical geometry, observation parsing, candidate generation, and policy selection in small modules. The Kaggle `agent` uses deterministic heuristics by default and can later swap in a learned graph scorer without changing action legality and geometry safeguards.

**Tech Stack:** Python standard library for the submission path; optional PyTorch/Numpy for training experiments; `unittest` for lightweight local tests.

---

## File Map

- `main.py`: Kaggle entrypoint exporting `agent(obs, config=None)`.
- `src/orbit_wars_bot/game.py`: data models, observation parsing, geometry, speed, and safety helpers.
- `src/orbit_wars_bot/graph_features.py`: converts observations into graph-style node and candidate edge features.
- `src/orbit_wars_bot/heuristic.py`: deterministic candidate scoring and ship-count selection.
- `src/orbit_wars_bot/agent.py`: orchestrates parsing, candidate scoring, and move emission.
- `src/orbit_wars_bot/graph_model.py`: optional PyTorch graph candidate scorer scaffold for future imitation/RL.
- `tools/simulate.py`: local Kaggle environment smoke-run helper.
- `tools/export_submission.py`: creates a tarball with `main.py` and package files.
- `tests/test_game.py`: geometry and parsing behavior.
- `tests/test_graph_features.py`: graph candidate generation behavior.
- `tests/test_agent.py`: move legality and basic strategy behavior.

## Tasks

### Task 1: Core Tests

- [x] Write failing `unittest` tests for fleet speed, sun intersection, observation parsing, candidate feature generation, and agent move validity.
- [x] Run tests and verify they fail because modules do not exist yet.

### Task 2: Core Implementation

- [x] Implement `game.py`, `graph_features.py`, `heuristic.py`, `agent.py`, and package exports.
- [x] Run focused unit tests and fix minimal failures.

### Task 3: Repo Tooling

- [x] Add `README.md`, `pyproject.toml`, `tools/simulate.py`, and `tools/export_submission.py`.
- [x] Add optional `graph_model.py` scaffold that is not required by `main.py`.

### Task 4: Verification

- [x] Run `python3 -m unittest discover -s tests -v`.
- [ ] Do not run Kaggle environment matches unless the dependency is already installed or specifically needed.


### Task 5: Imitation Learning Loop

- [x] Add heuristic-labeled examples from decision contexts.
- [x] Add scorer-aware agent path with heuristic safety fallback.
- [x] Add dependency-free data collection and scorer training CLIs.
- [x] Update submission export to include `graph_scorer.json` when present.
