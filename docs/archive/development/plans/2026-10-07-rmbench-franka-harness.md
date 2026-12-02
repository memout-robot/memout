# RMBench Dual-Franka Harness Initial Cycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first operational RMBench dual-Franka path while preserving the existing RoboMME model and memory protocol, ending with a privilege-audited `observe_and_pickup` pilot.

**Architecture:** The `robomem` package owns canonical observations, memory rendering, model decisions, semantic grounding, generic skill state machines, traces, and run manifests. A thin XPolicyLab shim forwards public RMBench observations into that runtime and returns short end-effector action chunks. The initial cycle implements only the capabilities needed for `observe_and_pickup`; later tasks extend the generic skill backend without changing the memory contract.

**Tech Stack:** Python 3.11 core package; Python 3.10 RMBench/XPolicyLab runtime; NumPy, OpenCV, PyYAML; PyTorch/Transformers-backed Grounding DINO and SAM 2 as optional perception dependencies; RoboTwin/RMBench CuRobo and XPolicyLab for simulation and actions.

**Spec:** `docs/superpowers/specs/2026-10-07-rmbench-franka-harness-design.md`

## Global Constraints

- Preserve fresh, stateless model API calls at every decision boundary.
- Preserve one explicit `MemoryPayload` slot; no component may inject history elsewhere.
- Support exactly `no_memory`, `symbolic_memory`, and `symbolic_visual_memory` in this cycle.
- Render visual memory as at most 24 time-ordered frames in a 6-by-4 contact sheet using the shared implementation.
- Permit task-specific prompt notes, but prohibit task-specific coordinates, trajectories, or task-named skills.
- Do not expose RMBench actor handles, actor poses, mesh/actor segmentation, stage counters, success flags, or evaluator predicates to policy code.
- Use `RMBENCH_ROOT`, `ROBOMEM_RUN_ROOT`, and existing `~/.config/robomem/env` loading; commit no machine-specific paths or secrets.
- Keep external RMBench and XPolicyLab source trees unmodified; install the thin shim from this repository through a reversible symlink or copy command.
- Keep Grounding DINO, SAM 2, Torch, CuRobo, and simulator dependencies out of the core install and import them lazily.
- First embodiment is RMBench `dual_franka`, action type `ee`, RGB-D enabled.
- The initial acceptance task is `observe_and_pickup`; the remaining scheduled RMBench tasks require later plans.

## Review Focus

- Missing Franka assets must produce a precise preflight failure without partially modifying the RMBench checkout; covered by Task 1 preflight tests.
- A multi-view observation with absent depth or calibration must remain inspectable but reject 3D grounding with a stable failure code; covered by Tasks 3 and 6.
- History must not leak through `last_result`, robot state, prompt notes, or XPolicyLab state when `no_memory` is selected; covered by Tasks 4, 5, and 8.
- Single-arm, malformed, or stale XPolicyLab observations must be rejected or normalized deterministically instead of silently swapping left/right arms; covered by Tasks 3 and 8.
- An ambiguous or unreachable target must return a structured result and trigger a new model decision, never access simulator actors or guess a trajectory; covered by Tasks 6, 7, and 8.

---

## File Structure

### Core contracts and shared method

- `src/robomem/core/skill.py`: semantic targets, skill requests/results, failure codes, and canonical memory events.
- `src/robomem/core/types.py`: backward-compatible multi-view/depth/calibration fields on `Observation`.
- `src/robomem/memory/episode_history.py`: the three explicit memory modes and canonical event storage.
- `src/robomem/perception/contact_sheet.py`: shared 24-frame, 6-by-4 renderer extracted from the RoboMME runner.
- `src/robomem/policy/skill_policy.py`: benchmark-independent model prompt construction and JSON skill parsing.

### RMBench-specific adapter and execution

- `src/robomem/envs/rmbench_observation.py`: XPolicyLab public observation normalization.
- `src/robomem/perception/rgbd.py`: depth lifting and masked point-cloud geometry.
- `src/robomem/perception/grounding.py`: grounder protocol, public RGB-D result types, and composition.
- `src/robomem/perception/hf_grounder.py`: lazy Grounding DINO and SAM 2 backend.
- `src/robomem/skills/base.py`: action-chunk and state-machine protocols.
- `src/robomem/skills/franka.py`: dual-Franka reach, grasp, lift, release, and verification state machines.
- `src/robomem/integrations/rmbench_runtime.py`: episode lifecycle joining model, memory, grounder, executor, tracing, and artifacts.
- `src/robomem/policy/rmbench_prompt_notes.py`: goal clarification for supported RMBench tasks without motor logic.

### Official protocol and operations

- `integrations/xpolicylab/AgenticRoboMem/`: thin XPolicyLab policy package and deploy configuration.
- `scripts/install_rmbench_integration.py`: reversible, path-independent shim installation.
- `scripts/check_rmbench_env.py`: read-only dependency, asset, Vulkan, camera, and config preflight.
- `scripts/run_rmbench_eval.py`: official evaluator launcher and resumable manifest owner.
- `configs/rmbench/franka_demo_clean.yaml`: non-destructive task-config template enabling Franka RGB-D.
- `configs/rmbench/agentic_policy.yaml`: model, memory, grounding, skill, and artifact defaults.

### Tests and fixtures

- `tests/test_skill_contract.py`
- `tests/test_rmbench_observation.py`
- `tests/test_memory_parity.py`
- `tests/test_skill_policy.py`
- `tests/test_rgbd_grounding.py`
- `tests/test_franka_skills.py`
- `tests/test_rmbench_runtime.py`
- `tests/test_rmbench_install.py`

---

### Task 1: RMBench/Franka Preflight and Portable Path Resolution

**Files:**
- Create: `scripts/check_rmbench_env.py`
- Create: `configs/rmbench/franka_demo_clean.yaml`
- Test: `tests/test_rmbench_preflight.py`

**Interfaces:**
- Consumes: `robomem.core.runtime.load_env_file()` and `first_existing_path()`.
- Produces: `resolve_rmbench_root(explicit: str | None) -> Path`, `inspect_rmbench(root: Path) -> dict`, and CLI JSON with `ready`, `missing`, `versions`, and `paths`.

- [ ] **Step 1: Write failing preflight tests**

  Add tests asserting that `resolve_rmbench_root()` honors an explicit argument before
  `RMBENCH_ROOT`, rejects a directory without `scripts/eval_policy_xpolicylab.py`, and that
  `inspect_rmbench()` reports missing `assets/embodiments/franka-panda/config.yml` without
  creating files. Assert the config template selects `embodiment: [franka-panda]`, enables
  RGB/depth/endpose/qpos, disables actor/mesh segmentation, and retains third-view video.

- [ ] **Step 2: Run the tests and confirm the expected import/file failures**

  Run: `python tests/test_rmbench_preflight.py`

  Expected: FAIL because the preflight module and config do not exist.

- [ ] **Step 3: Implement the read-only preflight and config template**

  The CLI must load `~/.config/robomem/env`, inspect rather than install, and print a command
  the operator can use to obtain missing official assets. It must report Python, CUDA,
  Vulkan visibility, RMBench/XPolicyLab commits, CuRobo importability, Franka asset presence,
  and the ten scheduled task names. Never invoke a downloader from this command.

- [ ] **Step 4: Run the focused preflight tests**

  Run: `python tests/test_rmbench_preflight.py`

  Expected: PASS using temporary fake RMBench trees; the real local tree may still report
  `ready=false` because Franka assets are absent.

- [ ] **Step 5: Commit**

  ```bash
  git add scripts/check_rmbench_env.py configs/rmbench/franka_demo_clean.yaml tests/test_rmbench_preflight.py
  git commit -m "feat: add RMBench Franka preflight"
  ```

### Task 2: Canonical Skill and Event Contracts

**Files:**
- Create: `src/robomem/core/skill.py`
- Modify: `src/robomem/core/types.py`
- Test: `tests/test_skill_contract.py`

**Interfaces:**
- Consumes: no RMBench imports.
- Produces: `ArmName`, `SkillName`, `SkillStatus`, `FailureCode`, `SemanticTarget`,
  `SkillRequest.from_dict()`, `SkillResult`, and `CanonicalEvent.from_result()`.

- [ ] **Step 1: Write failing contract tests**

  Assert valid parsing for `grasp`, `observe`, and `done`; reject unknown/task-named skills,
  invalid arms, non-finite numeric parameters, and missing semantic targets for target-bound
  skills. Assert `CanonicalEvent.render()` is stable, count-preserving, JSON-serializable,
  and omits backend-private metadata.

- [ ] **Step 2: Run the tests and confirm missing contract failures**

  Run: `python tests/test_skill_contract.py`

  Expected: FAIL because `robomem.core.skill` does not exist.

- [ ] **Step 3: Implement immutable dataclass contracts**

  `ArmName` is `left|right|both|auto`; `SkillStatus` is
  `running|succeeded|failed|rejected`; and `SkillName` is the vocabulary in the spec.
  `FailureCode` includes `INVALID_REQUEST`, `AMBIGUOUS_TARGET`, `TARGET_NOT_FOUND`,
  `MISSING_DEPTH`, `MISSING_CALIBRATION`, `UNREACHABLE_TARGET`, `COLLISION_ONLY`,
  `PLANNING_FAILED`, `EXECUTION_TIMEOUT`, `GRASP_NOT_ESTABLISHED`, `OBJECT_SLIPPED`,
  `CONTACT_NOT_ESTABLISHED`, and `UNVERIFIED_EFFECT`. `SkillRequest.from_dict(raw: dict)
  -> SkillRequest` owns validation. `CanonicalEvent` contains only decision index, skill,
  arm, semantic target, public parameters, status, effects, failure code, and agent record.

- [ ] **Step 4: Extend `Observation` without breaking existing callers**

  Add defaulted `views`, `depth`, and `camera` dictionaries after existing fields. Existing
  `rgb` and `wrist` fields remain supported and no existing constructor changes are required.

- [ ] **Step 5: Run focused and existing type consumers**

  Run: `python tests/test_skill_contract.py && python tests/test_event_log.py`

  Expected: PASS.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/core/skill.py src/robomem/core/types.py tests/test_skill_contract.py
  git commit -m "feat: define benchmark-independent skill contracts"
  ```

### Task 3: Public XPolicyLab Observation Normalization

**Files:**
- Create: `src/robomem/envs/rmbench_observation.py`
- Create: `tests/test_rmbench_observation.py`

**Interfaces:**
- Consumes: XPolicyLab-shaped dictionaries only; no imports from RMBench task classes.
- Produces: `normalize_xpolicy_observation(raw: Mapping, episode_id: str, step: int) -> Observation`
  and `validate_dual_franka_observation(obs: Observation) -> list[str]`.

- [ ] **Step 1: Create a synthetic public-observation fixture and failing tests**

  Build a synthetic public observation containing RGB head/left/right views, metric depth,
  public intrinsics/extrinsics, two 7-value TCP poses, gripper states, and joint states.
  Tests assert RGB is not channel
  swapped, calibration is copied, instruction and frequency survive, and left/right state is
  not reordered. Add cases for missing depth, stale/malformed shapes, and a single-arm input.

- [ ] **Step 2: Run tests and confirm missing normalizer failure**

  Run: `python tests/test_rmbench_observation.py`

  Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement normalization and validation**

  Map `cam_head`, `cam_left_wrist`, `cam_right_wrist`, and `cam_third_view` to canonical
  names. Preserve XPolicyLab RGB arrays exactly. Record missing optional fields in
  `obs.meta["warnings"]`; report missing grounding-critical fields from the validator.

- [ ] **Step 4: Run focused tests**

  Run: `python tests/test_rmbench_observation.py`

  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add src/robomem/envs/rmbench_observation.py tests/test_rmbench_observation.py
  git commit -m "feat: normalize public RMBench observations"
  ```

### Task 4: Shared Contact Sheet and Explicit Memory Modes

**Files:**
- Create: `src/robomem/perception/contact_sheet.py`
- Create: `src/robomem/memory/episode_history.py`
- Modify: `scripts/run_multichoice_episode.py`
- Test: `tests/test_memory_parity.py`

**Interfaces:**
- Consumes: `CanonicalEvent`, canonical rendered RGB frames, and `MemoryStore`.
- Produces: `render_contact_sheet(frames, cols=6, rows=4) -> np.ndarray`,
  `MemoryMode`, and `EpisodeHistory.read() -> MemoryPayload`.

- [ ] **Step 1: Write failing parity and isolation tests**

  Assert the shared renderer uses the same 24 `np.linspace` indices, ordering, frame labels,
  dimensions, and RGB output as the current RoboMME helper. For one normalized history,
  assert `no_memory` returns no text/images, `symbolic_memory` returns only canonical event
  text, and `symbolic_visual_memory` returns the same text plus one contact sheet. Assert
  repeated events remain repeated.

- [ ] **Step 2: Run tests and confirm missing implementation failures**

  Run: `python tests/test_memory_parity.py`

  Expected: FAIL because shared history/renderer modules do not exist.

- [ ] **Step 3: Implement the shared renderer and memory store**

  `EpisodeHistory.record(event, rendered_frame)` is the only history ingest path.
  `read()` must not call a model. Store frames in RGB and render text from
  `CanonicalEvent.render()`.

- [ ] **Step 4: Replace the RoboMME script-local contact-sheet implementation**

  Import the shared function without changing current output filenames, sampling, labels,
  or visual content. Do not fold existing structured `action_history` into a different
  representation in this task.

- [ ] **Step 5: Run parity and existing prompt tests**

  Run: `python tests/test_memory_parity.py && python tests/test_model_policy.py`

  Expected: PASS and byte-equivalent contact-sheet structure for fixture frames.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/perception/contact_sheet.py src/robomem/memory/episode_history.py scripts/run_multichoice_episode.py tests/test_memory_parity.py
  git commit -m "refactor: share memory history rendering across benchmarks"
  ```

### Task 5: Benchmark-Independent Skill Policy

**Files:**
- Create: `src/robomem/policy/skill_policy.py`
- Create: `src/robomem/policy/rmbench_prompt_notes.py`
- Test: `tests/test_skill_policy.py`

**Interfaces:**
- Consumes: `Model`, current `Observation`, immediate `SkillResult | None`,
  `MemoryPayload`, skill capability schemas, and task/prompt note.
- Produces: `render_skill_messages(...) -> list[dict]`,
  `parse_skill_response(text: str) -> SkillRequest`, and
  `decide_skill(model: Model, ..., cache: DiskCache | None) -> tuple[SkillRequest, ModelResponse]`.

- [ ] **Step 1: Write failing prompt and parser tests**

  Assert semantic `grasp` output parses without pixels; optional spatial hints parse;
  invalid skills/arms are rejected; current head and wrist images are attached; memory text
  and memory images appear only in the named memory section; and changing from
  `symbolic_memory` to `no_memory` changes no other prompt content. Assert only the last
  immediate result is included.

- [ ] **Step 2: Run tests and confirm missing policy failure**

  Run: `python tests/test_skill_policy.py`

  Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement prompt rendering, parsing, and cached model call**

  Reuse `encode_png`, `extract_json`, and the content-addressed model cache. The base system
  prompt describes world axes, dual arms, capabilities, structured failures, and one-skill
  decisions. Put the `observe_and_pickup` semantic clarification in the prompt-note module,
  with no coordinates or motor sequence.

- [ ] **Step 4: Add one schema-only correction retry**

  Retry only malformed JSON/schema responses. The correction request contains the invalid
  response and schema error but no new scene or history information.

- [ ] **Step 5: Run focused and provider request-body tests**

  Run: `python tests/test_skill_policy.py && python tests/test_api_model.py`

  Expected: PASS.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/policy/skill_policy.py src/robomem/policy/rmbench_prompt_notes.py tests/test_skill_policy.py
  git commit -m "feat: add semantic skill decision policy"
  ```

### Task 6: RGB-D Geometry and Semantic Grounding

**Files:**
- Create: `src/robomem/perception/rgbd.py`
- Create: `src/robomem/perception/grounding.py`
- Create: `src/robomem/perception/hf_grounder.py`
- Modify: `pyproject.toml`
- Test: `tests/test_rgbd_grounding.py`

**Interfaces:**
- Consumes: `Observation`, `SemanticTarget`, and selected camera name.
- Produces: `GroundingBackend.segment(query, rgb) -> list[MaskProposal]`,
  `ground_target(obs, target, backend) -> GroundedTarget`, and stable `FailureCode` values.

- [ ] **Step 1: Write failing synthetic-geometry tests**

  Test depth lifting with known intrinsics/extrinsics, invalid/zero depth removal, masked
  centroid/extents, robust median surface point, and finite uncertainty. Add a fake
  segmentation backend returning zero, one, and multiple proposals. Assert missing depth or
  calibration returns `MISSING_DEPTH`, ambiguity returns `AMBIGUOUS_TARGET`, and no proposal
  returns `TARGET_NOT_FOUND`.

- [ ] **Step 2: Run tests and confirm missing geometry/grounder failures**

  Run: `python tests/test_rgbd_grounding.py`

  Expected: FAIL because the modules do not exist.

- [ ] **Step 3: Implement dependency-free RGB-D geometry and grounder composition**

  Keep matrix conventions explicit and validate units. `GroundedTarget` contains semantic
  query, source camera, mask bounding box, world centroid, top surface, extents, principal
  axes, confidence, and uncertainty; it contains no actor identifiers.

- [ ] **Step 4: Add lazy Hugging Face Grounding DINO and SAM 2 backend**

  Add a `rmbench-perception` optional dependency group rather than core dependencies.
  Import Torch/Transformers only when constructing `HFGrounder`. Configuration specifies
  model IDs and device. Initialization errors name the missing extra and checkpoint.

- [ ] **Step 5: Run synthetic tests without heavy dependencies**

  Run: `python tests/test_rgbd_grounding.py`

  Expected: PASS without importing Torch or downloading checkpoints.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/perception/rgbd.py src/robomem/perception/grounding.py src/robomem/perception/hf_grounder.py pyproject.toml tests/test_rgbd_grounding.py
  git commit -m "feat: add public RGB-D semantic grounding"
  ```

### Task 7: Dual-Franka Skill State Machines

**Files:**
- Create: `src/robomem/skills/__init__.py`
- Create: `src/robomem/skills/base.py`
- Create: `src/robomem/skills/franka.py`
- Test: `tests/test_franka_skills.py`

**Interfaces:**
- Consumes: `SkillRequest`, `GroundedTarget`, canonical dual-arm state, and fresh observations.
- Produces: `ActionChunk`, `SkillMachine.start(...)`, `SkillMachine.advance(obs)`, and
  `SkillResult`; supports `observe`, `reach`, `grasp`, `lift`, `release`, and `done`.

- [ ] **Step 1: Write failing state-machine tests with a fake motion backend**

  Assert top-down grasp phases are pre-grasp, approach, close, lift, and verify; every phase
  emits a bounded short chunk; the idle arm is held at its observed pose; `arm=auto` chooses
  the reachable lower-cost arm; no reachable arm returns `UNREACHABLE_TARGET`; and attachment
  verification uses gripper/object motion observations rather than evaluator state.

- [ ] **Step 2: Run tests and confirm missing skill failures**

  Run: `python tests/test_franka_skills.py`

  Expected: FAIL because the skills package does not exist.

- [ ] **Step 3: Implement backend protocols and deterministic state machines**

  `MotionBackend.plan_pose(arm, target_pose, current_state) -> ActionChunk | FailureCode`
  is injected. Keep pose quaternion order and frame named in types. Gripper normalization is
  isolated in the embodiment backend. Clamp all Cartesian increments and chunk lengths.

- [ ] **Step 4: Implement public-observation verification**

  A grasp succeeds only if finger closure is consistent with an object between the fingers
  and the same grounded target moves with the TCP during the lift. Return `OBJECT_SLIPPED`,
  `GRASP_NOT_ESTABLISHED`, or `UNVERIFIED_EFFECT` explicitly.

- [ ] **Step 5: Run focused tests**

  Run: `python tests/test_franka_skills.py`

  Expected: PASS using fake kinematics and saved observations only.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/skills tests/test_franka_skills.py
  git commit -m "feat: add dual-Franka grasp skill state machines"
  ```

### Task 8: RMBench Runtime and Memory-Isolation Gate

**Files:**
- Create: `src/robomem/integrations/__init__.py`
- Create: `src/robomem/integrations/rmbench_runtime.py`
- Test: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: normalized observations, `Model`, `EpisodeHistory`, grounder, skill-machine
  factory, `DiskCache`, and `TraceWriter`.
- Produces: `RMBenchPolicyRuntime.prepare_case()`, `update_obs()`, `get_action()`, `reset()`,
  and `trial_end()`.

- [ ] **Step 1: Write failing lifecycle tests with fake model/grounder/executor**

  Test reset/prepare/update/get-action ordering, queued short chunks, a model call only at
  skill boundaries, one canonical event per completed skill, correction retry, structured
  failure feedback, and terminal summary. Test interruption/reconstruction from an existing
  episode directory.

- [ ] **Step 2: Add strict memory-isolation assertions**

  Capture complete requests for all three modes. After replacing the explicit memory
  section with a sentinel, assert requests are identical. Assert `no_memory` has no earlier
  targets/actions in any other field and that immediate feedback disappears after one
  decision.

- [ ] **Step 3: Run tests and confirm missing runtime failure**

  Run: `python tests/test_rmbench_runtime.py`

  Expected: FAIL because the runtime does not exist.

- [ ] **Step 4: Implement the lifecycle, artifacts, and trace events**

  Save exact request/response JSON, current rendered images, memory text/sheets, grounding
  results, skill transitions, and summary counters using atomic writes where summaries are
  replaced. Do not record secrets or raw provider authorization data.

- [ ] **Step 5: Run focused tests**

  Run: `python tests/test_rmbench_runtime.py`

  Expected: PASS.

- [ ] **Step 6: Commit**

  ```bash
  git add src/robomem/integrations tests/test_rmbench_runtime.py
  git commit -m "feat: add RMBench agent runtime"
  ```

### Task 9: Thin XPolicyLab Shim and Reversible Installation

**Files:**
- Create: `integrations/xpolicylab/AgenticRoboMem/__init__.py`
- Create: `integrations/xpolicylab/AgenticRoboMem/model.py`
- Create: `integrations/xpolicylab/AgenticRoboMem/deploy.yml`
- Create: `scripts/install_rmbench_integration.py`
- Test: `tests/test_rmbench_install.py`

**Interfaces:**
- Consumes: XPolicyLab `ModelTemplate`, model config, and `RMBenchPolicyRuntime`.
- Produces: XPolicyLab `Model` methods `update_obs`, `get_action`, `reset`, optional
  `prepare_case`, and `trial_end`; installer CLI `--rmbench-root`, `--mode symlink|copy`, and
  `--remove`.

- [ ] **Step 1: Write failing install and shim delegation tests**

  Using a temporary fake XPolicyLab tree, assert installation lands only at
  `XPolicyLab/policy/AgenticRoboMem`, refuses to overwrite unrelated content, is idempotent,
  and `--remove` deletes only a matching managed installation. With a fake runtime, assert
  every shim method delegates without changing observations or action dictionaries.

- [ ] **Step 2: Run tests and confirm missing installer/shim failures**

  Run: `python tests/test_rmbench_install.py`

  Expected: FAIL because the integration package and installer do not exist.

- [ ] **Step 3: Implement the thin shim and deployment config**

  Resolve the importable `agentic-robo-mem` root through an explicit deploy key or
  `AGENTIC_ROBO_MEM_ROOT`, not relative parent counts. Preserve XPolicyLab RGB arrays and
  action key names. `policy_name` must equal `AgenticRoboMem`; retain protocol/host/port keys.

- [ ] **Step 4: Implement reversible installation**

  Default to a relative symlink where possible; copy mode records a manifest with source
  commit and file hashes. Refuse broad deletion and validate the exact target before remove.

- [ ] **Step 5: Run focused tests**

  Run: `python tests/test_rmbench_install.py`

  Expected: PASS.

- [ ] **Step 6: Commit**

  ```bash
  git add integrations/xpolicylab/AgenticRoboMem scripts/install_rmbench_integration.py tests/test_rmbench_install.py
  git commit -m "feat: add XPolicyLab AgenticRoboMem shim"
  ```

### Task 10: Configured Evaluation Launcher and Resumable Artifacts

**Files:**
- Create: `configs/rmbench/agentic_policy.yaml`
- Create: `scripts/run_rmbench_eval.py`
- Create: `tests/test_rmbench_manifest.py`
- Modify: `scripts/README.md`

**Interfaces:**
- Consumes: preflight report, RMBench root, task, seeds, model/provider/reasoning settings,
  memory mode, run root, and official `eval_policy_xpolicylab.py` CLI.
- Produces: immutable `manifest.json`, per-attempt logs, official evaluator subprocess, and
  resumable aggregate summary.

- [ ] **Step 1: Write failing manifest and command-construction tests**

  Assert paths come from config/env, secrets are absent, completed seeds are skipped, an
  interrupted attempt is recovered, changed model/memory/embodiment settings reject resume,
  and the official command selects `AgenticRoboMem`, `franka`, `ee`, and the generated task
  config. Assert only `observe_and_pickup` is accepted in the initial-cycle config.

- [ ] **Step 2: Run tests and confirm missing launcher failures**

  Run: `python tests/test_rmbench_manifest.py`

  Expected: FAIL because the launcher/config do not exist.

- [ ] **Step 3: Implement config loading, snapshotting, and subprocess construction**

  Reuse `load_env_file`, `load_config`, and existing attempt-ledger semantics. Install the
  task-config file under a run-scoped name or validated managed location without editing
  RMBench's `demo_clean.yml`. Sequential execution is the default to avoid Vulkan contention.

- [ ] **Step 4: Document workstation and cluster commands**

  Include preflight, shim install, one fake/dry-run command, one single-seed simulator
  command, resume, and cleanup. Reference environment variables, never local absolute paths.

- [ ] **Step 5: Run focused tests**

  Run: `python tests/test_rmbench_manifest.py`

  Expected: PASS without launching the simulator or network.

- [ ] **Step 6: Commit**

  ```bash
  git add configs/rmbench/agentic_policy.yaml scripts/run_rmbench_eval.py tests/test_rmbench_manifest.py scripts/README.md
  git commit -m "feat: add resumable RMBench evaluation launcher"
  ```

### Task 11: Local Environment Gate and `observe_and_pickup` Pilot

**Files:**
- Modify only if evidence requires: files owned by Tasks 1, 3, 6, 7, 8, 9, or 10
- Create at runtime: `${ROBOMEM_RUN_ROOT}/rmbench_franka_observe_pickup/...`
- Create: `docs/RMBENCH_INITIAL_PILOT.md`

**Interfaces:**
- Consumes: completed Tasks 1-10 and official RMBench assets/runtime.
- Produces: environment report, dry-run trace, bounded-motion trace, grasp trace, fixed-seed
  pilot artifacts, and a subsystem-classified failure report.

- [ ] **Step 1: Run read-only preflight**

  Run: `python scripts/check_rmbench_env.py --json`

  Expected: either `ready=true`, or a precise list of missing official Franka assets and
  runtime dependencies. Resolve only through documented official installers/downloads.

- [ ] **Step 2: Install the shim and run a no-simulator dry run**

  Run the installer against `$RMBENCH_ROOT`, then exercise runtime lifecycle with the dummy
  model, fixture observation, fake grounder, and fake motion backend.

  Expected: a complete artifact directory with no model/network/simulator call.

- [ ] **Step 3: Run one bounded dual-Franka motion smoke check**

  Use no task actor information. Command a small safe-height left-arm displacement, hold the
  right arm, return to home, then repeat with arms swapped.

  Expected: both arms move in the declared frame and quaternion convention without collision,
  timeout, channel swap, or gripper inversion.

- [ ] **Step 4: Run one perception-and-grasp probe**

  Save RGB-D inputs, Grounding DINO proposals, SAM 2 mask, lifted cloud, selected arm,
  planned poses, action chunks, and verification observations.

  Expected: either a verified lift or a structured failure trace containing no private task
  state. Do not tune a seed-specific coordinate.

- [ ] **Step 5: Run a small fixed-seed `observe_and_pickup` pilot**

  Start with one seed in `symbolic_visual_memory`. After the full trace passes audit, run the
  same small seed set under all three memory modes. This is a pipeline pilot, not a reported
  benchmark result.

- [ ] **Step 6: Audit artifacts and classify failures**

  Inspect exact model requests for history leakage and scan grounding/skill files for actor
  names, task stage, success flags, or ground-truth poses. Classify each failure as model,
  memory, grounding, planning, dynamics, verification, or infrastructure.

- [ ] **Step 7: Write the pilot report**

  Record commits, environment, assets, model settings, seeds, outcomes, costs, timing,
  failure classes, known limitations, and whether Franka is ready for the next task plan.

- [ ] **Step 8: Run the full local verification set**

  Run each standalone test file added above plus the existing core/model/memory tests. Do not
  run the full simulator sweep.

  Expected: all tests pass; simulator evidence is linked from the pilot report.

- [ ] **Step 9: Commit the pilot report**

  Any code adjustment discovered by the pilot first returns to its owning task's focused
  failing test, implementation, verification, and commit cycle. Once those fixes are
  committed, commit the evidence report separately:

  ```bash
  git add docs/RMBENCH_INITIAL_PILOT.md
  git commit -m "docs: report initial RMBench Franka pilot"
  ```

---

## Deferred Follow-up Plans

After this plan is accepted and the initial pilot passes, write separate implementation plans
for:

1. reusable `transport/place/press` skills and the four simpler state-memory tasks;
2. swap/ranking/cover task composition and count-preserving memory evaluation;
3. pose-aware T-block placement and guarded battery insertion;
4. ALOHA execution-backend portability and direct official-baseline comparison;
5. the full fixed-seed model-by-memory experimental matrix.
