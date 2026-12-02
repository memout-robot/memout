# Code Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put a clean, documented, offline-verified reproduction version of both evaluated benchmark paths on local main.

**Architecture:** Merge the two frozen evaluation branches into an isolated release branch. Preserve existing model/skill implementations; make the release surface a small portable sweep plus clear setup/results documentation.

**Tech Stack:** Python, existing argparse runners, pytest, uv, Git.

**Spec:** `docs/superpowers/specs/2026-12-01-code-release-design.md`

## Global Constraints

- No model, task-note, memory, or robot-skill retuning; no paid API evaluation.
- Keep historical worktrees and raw data; preserve existing command compatibility.
- English code, comments, READMEs, configs, and commit messages.
- No website deployment, visibility change, invented license/citation, or push.
- Merge locally to main only after fresh full-suite and review evidence.

## Review Focus

1. Shared contact-sheet changes must not change the original fixed RoboMME renderer.
2. Verified execution needs an output directory the episode runner can create itself.
3. Resume must preserve failed/incomplete attempts rather than silently paying again.
4. Published rates must disclose RMBench's three actual-seed mismatches.
5. Optional simulator dependencies and credentials must not be required for dry runs.

### Task 1: Integrate frozen implementations

**Files:** Existing files from `eval/robomme-heldout-20261022` and `eval/rmbench-heldout-20261022`.

**Interfaces:** Produces a combined tree with original benchmark APIs and tests preserved.

- [ ] Run the original main offline tests as a baseline.
- [ ] Merge both frozen branches, resolving only real integration conflicts.
- [ ] Verify fixed-renderer behavior and retained implementation provenance.
- [ ] Run `.venv/bin/python -m pytest -q`.
  Expected: all collected offline tests pass; no API or simulator run.
- [ ] Commit the integration.

### Task 2: Make the release reproducible

**Files:** `scripts/run_robomme_sweep.py`, `tests/test_robomme_release_sweep.py`, `README.md`, `scripts/README.md`, `docs/REPRODUCING.md`, `docs/RESULTS.md`, `docs/results/heldout_20261022.json`, `pyproject.toml`, `.gitignore`.

**Interfaces:** New sweep delegates to unchanged `run_multichoice_episode.py`; RMBench reuses its existing sweep/config. Produces zero-cost dry-run plans and a documented release surface.

- [ ] Write failing behavior tests for exact held-out command plans, no-write/no-API dry runs, preserved failed/interrupted attempts, and incompatible resume refusal.
- [ ] Run the focused tests and verify expected RED before implementation.
- [ ] Implement the smallest portable sweep needed; do not modify frozen episode/motion methods.
- [ ] Update install/dev metadata, ignore incidental credentials, and replace the stale top-level README with verified reproduction guidance.
- [ ] Export small result aggregates without secrets, raw prompts, traces or local paths; document strict-pairing limits and source versions.
- [ ] Run full offline tests, every documented dry-run, package build and secret/artifact checks.
  Expected: green tests, expected 320 RoboMME cells per model and 100 RMBench cells per mode, no output or API side effects from dry-run planning.
- [ ] Commit the cleanup and reproduction surface.

### Task 3: Review and merge locally

**Files:** Final combined release and review evidence.

**Interfaces:** Consumes verified release; produces tested local main.

- [ ] Request one fresh-context read-only whole-branch review.
- [ ] Fix important findings with RED/GREEN regression tests; rerun full suite.
- [ ] Verify local main has not changed unexpectedly, then merge the release.
- [ ] Rerun the full suite on the actual merged main and inspect git status.
  Expected: clean tested main, original experiment branches/data intact, no push.
