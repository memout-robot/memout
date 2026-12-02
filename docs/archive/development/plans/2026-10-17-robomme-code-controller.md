# RoboMME Generated Controller Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. The user authorized iterative development and requires a pause before formal testing.

**Goal:** Run Astra-generated numerical robot controllers on development episodes.

**Architecture:** A host process owns RoboMME and model credentials. A bubblewrap
worker executes frozen Python through a numerical RPC contract. Fresh observations
are allowlisted and evaluator outcomes remain host-only.

**Tech Stack:** Python 3.11, NumPy, OpenCV, bubblewrap, existing API model/cache.

**Spec:** `docs/superpowers/specs/2026-10-17-robomme-code-controller-design.md`

## Global Constraints

- Only train/val development runs; stop before formal evaluation.
- New branch; preserve existing runners and upstream simulator.
- Astra writes task code; no hand-authored task-level policy.
- No oracle action API, actor state, segmentation, reward or subgoal leakage.
- Full attempts and costs retained; code frozen before motion.

## Review Focus

- A nested upstream observation/info must not leak privileged fields.
- NaN, wrong-shape, excessive or unknown RPC input must fail before motion.
- Generated code cannot read host credentials/source or use network.
- Infinite code or ended episodes must stop with artifacts intact.
- No development result is reported as formal testing.

### Task 1: Numerical API and isolated execution

Files: `src/robomem/code_controller/{contract,worker,sandbox}.py`,
`tests/test_code_controller.py`.

- [x] Test extraction, public observation filtering, RPC validation, process
  execution and timeout/isolation with real subprocesses.
- [x] Implement frozen-code parsing/hash, strictly numerical API and bubblewrap.
- [x] Run offline tests; inspect trace/error outputs.

### Task 2: RoboMME adapter and development entrypoint

Files: `src/robomem/code_controller/{robomme_backend,prompt}.py`,
`scripts/run_code_controller_episode.py`.

- [x] Test numeric target validation/interpolation and prompt image parity.
- [x] Implement public ee_pose adapter, generation/cache/artifacts and video.
- [x] Reject test split; no model access inside the worker.

### Task 3: Astra development probes and handoff

- [x] Run val pick/place/counting and video-memory probes with full records.
- [x] Diagnose failures, fix generic infrastructure/documentation and retest.
- [x] Run regression checks; document results, costs and remaining limitations.
- [x] Commit candidate and stop for the user's formal-test command.

## Completion record

Implementation commit: `962dc25`. Regression: 267 tests and 5 subtests pass.
Development: 31 attempts, 28 Astra generations, 18 distinct val scenes across
16 families, all with eventual development success; total reported cost $8.7264775.
Three attempts are explicit exact-code infrastructure replays. No task controller
was hand-edited. Formal testing remains disabled and has not started.

Report: `docs/ROBOMME_CODE_CONTROLLER_DEVELOPMENT_20261017.md`.
