# Public Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Implement inline; one fresh read-only review before local merge.

**Goal:** Separate public reproduction entrypoints from development history without retuning the evaluated method.

**Architecture:** Move early scripts and dated records, extract immutable task names, update roots/imports and current documentation. Preserve formal CLI paths and frozen runtime code.

**Tech Stack:** Python, pytest, Markdown, Git.

**Spec:** `docs/archive/development/specs/2026-12-01-public-layout-design.md`

## Global Constraints

- Preserve evaluated episode runners, notes, prompts, memory, skills and result values.
- Preserve raw runs and old evaluation worktrees.
- English code, comments, configs and current documentation.
- No paid calls, simulator installation, push or website action.
- Historical tool paths intentionally move; document replacement paths.

## Review Focus

1. Moved scripts must resolve repository roots independently of the caller's cwd.
2. Legacy sweeps must still dispatch the original native episode runner.
3. Shared task order and condition labels must remain exactly unchanged and hashed.
4. Archive links must resolve; archived commands must be labeled historical.
5. Launcher/data-root cleanup must fail before creating artifacts when unconfigured.

### Task 1: Separate historical tools

**Files:** `scripts/legacy/*.py`, `scripts/diagnostics/*.py`, `scripts/_robomme_tasks.py`, `scripts/run_robomme_sweep.py`, `scripts/run_code_controller_sweep.py`, `scripts/run_gpu.sbatch`, `scripts/build_task_pack.py`, focused tests.

**Interfaces:** Produces shared `TASKS`/`MODES`, current-root dispatch from moved legacy tools, and machine-independent path requirements.

- [x] Write failing subprocess tests for moved CLI help outside the checkout, shared metadata/fingerprint, and legacy dispatch to the actual native runner.
- [x] Move twelve early scripts and update source bootstrap/dispatch paths without policy changes.
- [x] Remove personal absolute launcher/data fallbacks; verify missing configuration creates no artifacts.
- [x] Run focused tests, full suite and whitespace checks; commit.

### Task 2: Organize docs and review integration

**Files:** `docs/archive/`, `docs/README.md`, `docs/ARCHITECTURE.md`, `scripts/README.md`, `configs/README.md`, `CONTRIBUTING.md`, root README and live links.

**Interfaces:** Consumes Task 1 layout; produces navigable release docs, retained historical snapshots and verified local main.

- [x] Archive dated reports and completed plans/specs, preserving their content.
- [x] Write current indexes and migration table; update live links and examples.
- [x] Check local Markdown links, documented dry-run plans, package build, source preservation and credential/artifact patterns.
- [x] Obtain one fresh-context read-only review; fix important findings with behavior regressions where applicable.
- [x] Merge locally to main and verify actual main; do not push.
