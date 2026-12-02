# RMBench All-Task Dual-Franka Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the public-observation dual-Franka harness to all ten official RMBench tasks and run one fixed seed three independent times per task, targeting 30/30 official evaluator success without task-specific motor policies or private simulator state.

**Architecture:** Move task-independent manipulation phases behind a reusable `ManipulationSkillMachine` and a Franka execution backend, then add destination grounding, guarded contact, pose estimation, and insertion as generic components. RMBench remains a thin observation/evaluator adapter; all historical task facts continue to reach the model only through the existing `MemoryPayload`.

**Tech Stack:** Python 3.11+ core package, Python 3.10 RMBench simulator, NumPy, OpenCV, Grounding DINO, SAM2, SAPIEN/RoboTwin CuRobo, XPolicyLab WebSocket integration, pytest.

**Spec:** `docs/superpowers/specs/2026-10-08-rmbench-all-task-franka-design.md`

## Global Constraints

- The evaluated task set is exactly `battery_try`, `blocks_ranking_try`, `cover_blocks`, `observe_and_pickup`, `place_block_mat`, `press_button`, `put_back_block`, `rearrange_blocks`, `swap_T`, and `swap_blocks` from the pinned RMBench checkout.
- Only public RGB, depth, calibration, task instruction, and robot state may influence policy actions. Actor handles/poses, privileged segmentation, stage counters, reward, and evaluator success are prohibited.
- No class, skill, or executor branch may encode an RMBench task name, a seed-specific coordinate, or a task-specific trajectory.
- Task-specific prompt notes may explain semantics and reference frames but not motor solutions.
- Every model decision is a fresh provider request. Historical task facts enter only through `MemoryPayload`.
- The existing `no_memory`, `symbolic_memory`, and `symbolic_visual_memory` rendering and serialization remain unchanged.
- RoboMME must not import or initialize RMBench-only perception/execution components and must remain behaviorally identical under its regression fixtures.
- Core unit tests use `/home/feiyang/miniforge3/envs/memvla/bin/python`; simulator commands use `/home/feiyang/miniforge3/envs/RMBench/bin/python` on this workstation. Paths remain environment/config values and are never committed.
- Provider credentials remain in `~/.config/robomem/env`; no secret value enters a manifest, trace, or commit.
- Each production behavior change follows a witnessed RED → GREEN cycle. Every phase ends with the full unit suite and the explicit RoboMME isolation subset.
- Official episodes are immutable evidence. Infrastructure retries append attempts; evaluator failures are never deleted or silently rerun as if they had not occurred.

## Review Focus

1. A held-object track must stay attached to its concrete arm across sequential dual-arm actions and must be cleared only for the arm that releases; Task 4 adds cross-arm persistence tests.
2. Free-region selection near workspace or support-plane boundaries must reject partial footprints instead of clipping them into apparently valid poses; Task 5 adds containment and edge tests.
3. A press with no publicly observable state change must record `CONTACT_UNVERIFIED`, never success inferred from the command; Task 9 adds an uninstrumented-contact test.
4. Orientation estimation must distinguish 180-degree-symmetric grasps from endpoint-sensitive objects; Task 12 tests both symmetry classes and rejects ambiguous endpoints.
5. Repeating one benchmark seed three times must create distinct runtime/evaluator artifact roots and resume at `(task, seed, repetition)` granularity; Task 2 adds collision and resume tests.

---

## Phase A — Portable Architecture and Experiment Runner

### Task 1: Extend Generic Skill Contracts Without Changing Existing Requests

**Files:**
- Modify: `src/robomem/core/skill.py`
- Create: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/__init__.py`
- Test: `tests/test_skill_contract.py`
- Create: `tests/test_manipulation_contract.py`

**Interfaces:**
- Consumes: existing `SkillRequest`, `SkillResult`, `SemanticTarget`, and `FailureCode`.
- Produces: `TargetRole`, `role_for_request(request: SkillRequest) -> TargetRole`, `ManipulationLimits`, and `validate_manipulation_request(request: SkillRequest, limits: ManipulationLimits) -> None`.

- [ ] **Step 1: Write failing contract tests**

Add tests asserting that existing request JSON still round-trips unchanged, skill-derived default roles are object/surface/part as specified, an explicit `constraints.target_role` accepts only `object|surface|region|part`, and non-finite/negative distance, angle, clearance, or contact increments are rejected. Assert the new stable failure codes from Spec §10 are serializable.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_contract.py tests/test_manipulation_contract.py`

Expected: FAIL because the new roles, validator, and failure codes do not exist.

- [ ] **Step 3: Implement the minimal contracts**

Add `TargetRole` and the eight failure codes to `core/skill.py`. In `skills/manipulation.py`, add the frozen `ManipulationLimits` dataclass, the skill-to-default-role mapping, and bounds validation. Do not add task names or change `SemanticTarget.to_dict()` for existing requests.

- [ ] **Step 4: Verify GREEN and compatibility**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_contract.py tests/test_manipulation_contract.py tests/test_skill_policy.py tests/test_memory_parity.py`

Expected: PASS with current prompt and memory fixtures unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/core/skill.py src/robomem/skills/manipulation.py src/robomem/skills/__init__.py tests/test_skill_contract.py tests/test_manipulation_contract.py
git commit -m "feat: define portable manipulation contracts"
```

### Task 2: Add Task × Seed × Repetition Evaluation Identity

**Files:**
- Modify: `scripts/run_rmbench_eval.py`
- Create: `scripts/run_rmbench_sweep.py`
- Modify: `configs/rmbench/agentic_policy.yaml`
- Create: `configs/rmbench/all_tasks.yaml`
- Modify: `tests/test_rmbench_manifest.py`
- Create: `tests/test_rmbench_sweep.py`

**Interfaces:**
- Consumes: existing `prepare_run`, `run_evaluation`, evaluator command builder, and policy-server config.
- Produces: `OFFICIAL_TASKS`, `EpisodeKey(task: str, seed: int, repetition: int)`, `iter_episode_keys(tasks, seeds, repetitions)`, and a supervised sequential sweep entry point.

- [ ] **Step 1: Write failing identity and resume tests**

Test that all and only the ten pinned task names validate; repetitions are positive integers; three repetitions of seed 0 produce three distinct evaluator and policy roots; completed keys are skipped independently; changing tasks/repetitions rejects incompatible resume; and two keys can never resolve to the same directory. Include a fake policy-server process test that is terminated on evaluator failure.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_rmbench_manifest.py tests/test_rmbench_sweep.py`

Expected: FAIL because only `observe_and_pickup` is accepted and no repetition-aware sweep exists.

- [ ] **Step 3: Implement the runner**

Remove `SUPPORTED_TASK`; validate against `OFFICIAL_TASKS`. Add immutable episode-key path construction and aggregate status keyed by task/seed/repetition. `run_rmbench_sweep.py` must start one policy server per repetition with a repetition-specific `ROBOMEM_RUN_ROOT`, wait for the configured port, execute tasks sequentially, stop the server in `finally`, and preserve append-only attempt ledgers. Keep the single-task launcher backward compatible.

- [ ] **Step 4: Verify GREEN and dry-run portability**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_rmbench_manifest.py tests/test_rmbench_sweep.py tests/test_rmbench_install.py tests/test_rmbench_preflight.py`

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python scripts/run_rmbench_sweep.py --config configs/rmbench/all_tasks.yaml --dry-run`

Expected: PASS; dry-run lists 30 unique keys and contains no absolute committed path or secret.

- [ ] **Step 5: Commit**

```bash
git add scripts/run_rmbench_eval.py scripts/run_rmbench_sweep.py configs/rmbench/agentic_policy.yaml configs/rmbench/all_tasks.yaml tests/test_rmbench_manifest.py tests/test_rmbench_sweep.py
git commit -m "feat: orchestrate repeated RMBench task sweeps"
```

### Task 3: Separate the Generic Manipulation Machine From Franka Execution

**Files:**
- Modify: `src/robomem/skills/base.py`
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/franka.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Create: `tests/test_manipulation_skills.py`
- Modify: `tests/test_franka_skills.py`
- Modify: `tests/test_rmbench_isolation.py`

**Interfaces:**
- Consumes: `MotionBackend`, `GripperBackend`, `TargetTracker`, `ActionChunk`, `PoseTarget`, and the working grasp state machine.
- Produces: `ExecutionBackend` protocol, benchmark-independent `ManipulationSkillMachine`, and `FrankaExecutionBackend`; preserves `FrankaSkillMachine(...)` as a compatibility constructor.

- [ ] **Step 1: Write failing architecture and golden-parity tests**

Add a task-name-free fake execution backend and prove `observe/reach/grasp/lift/release/done` can run through `ManipulationSkillMachine`. Feed identical observations and target geometry to the old-compatible `FrankaSkillMachine` entry point and the new generic machine plus Franka backend; assert identical phases, commands, active arm, results, and refinement boundaries. Assert importing RoboMME does not import the new RMBench bootstrap.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_isolation.py`

Expected: FAIL because the generic machine and execution backend do not exist.

- [ ] **Step 3: Extract without behavior changes**

Move phase orchestration, result construction, target tracking, and verification into `ManipulationSkillMachine`. Put Franka pose conventions, chunk bounding, idle-arm preservation, gripper commands, and top-down tool profiles in `FrankaExecutionBackend`. Keep the current constructor and exported class as a thin compatibility wrapper so bootstrap/config callers do not change behavior.

- [ ] **Step 4: Verify GREEN and full existing grasp coverage**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py tests/test_rmbench_isolation.py`

Expected: PASS with the existing seed-100000 grasp path semantically unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/base.py src/robomem/skills/manipulation.py src/robomem/skills/franka.py src/robomem/integrations/rmbench_bootstrap.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_isolation.py
git commit -m "refactor: separate manipulation from Franka execution"
```

### Task 4: Persist One Held-Object Track Per Arm

**Files:**
- Modify: `src/robomem/perception/target_track.py`
- Modify: `src/robomem/skills/base.py`
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `tests/test_target_track.py`
- Modify: `tests/test_manipulation_skills.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: `TargetTrack`, concrete `ArmName`, runtime persistence, and completed grasp/release results.
- Produces: `HeldObjectRegistry.get/set/clear`, `active_tracks: Mapping[ArmName, TargetTrack]`, and JSON round-trip in runtime state.

- [ ] **Step 1: Write failing per-arm state tests**

Test left grasp then right grasp, left release while right remains attached, scene rewind invalidation, resume round-trip, rejection of `AUTO/BOTH` registry keys, and independent appearance paths. Assert registry operations do not create canonical memory events by themselves.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_target_track.py tests/test_manipulation_skills.py tests/test_rmbench_runtime.py`

Expected: FAIL because runtime stores only one active track.

- [ ] **Step 3: Implement arm-keyed transient state**

Add `HeldObjectRegistry` with immutable snapshots and explicit arm operations. Runtime assigns a lifted track after verified grasp, provides the selected arm's track to transport/place/rotate/insert, clears only after verified release/place, persists both arm slots, and invalidates stale tracks on episode/observation rewind. Do not serialize registry contents into memory text.

- [ ] **Step 4: Verify GREEN and memory isolation**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_target_track.py tests/test_manipulation_skills.py tests/test_rmbench_runtime.py tests/test_memory_parity.py`

Expected: PASS; memory events change only when a skill completes.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/perception/target_track.py src/robomem/skills/base.py src/robomem/skills/manipulation.py src/robomem/integrations/rmbench_runtime.py tests/test_target_track.py tests/test_manipulation_skills.py tests/test_rmbench_runtime.py
git commit -m "feat: track held objects per arm"
```

## Phase B — Destination Grounding, Transport, and Place

### Task 5: Ground Surfaces and Collision-Clear Free Regions

**Files:**
- Create: `src/robomem/perception/destination.py`
- Modify: `src/robomem/perception/rgbd.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Create: `tests/test_destination_grounding.py`
- Modify: `tests/test_rgbd_grounding.py`

**Interfaces:**
- Consumes: canonical RGB-D/calibration views, `SemanticTarget`, `TargetRole`, `GroundedTarget`, and held-object extents.
- Produces: `GroundedDestination`, `DestinationGrounder.ground(observation, target, role, footprint_xy_m)`, and `FreeRegionEstimator.estimate(observation, spatial_hint, footprint_xy_m, margin_m)`.

- [ ] **Step 1: Write failing synthetic geometry tests**

Use calibrated synthetic depth scenes to test visible surface centroids, support-plane normals, obstacle dilation by held footprint, left/right/center spatial hints, between-landmark regions, no-free-region failure, and full-footprint containment. Include Review Focus coverage: a footprint crossing a support/workspace edge is rejected rather than clipped.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_destination_grounding.py tests/test_rgbd_grounding.py`

Expected: FAIL because destination and free-region types do not exist.

- [ ] **Step 3: Implement destination geometry**

Add frozen `GroundedDestination` fields for role, center, normal, tangent axes, extents, footprint bounds, camera, uncertainty, and diagnostics. Surface/part roles reuse public masks and depth; region roles fit the support plane, derive height-based occupancy, apply footprint/margin dilation, and select a feasible semantic patch. Raise `GroundingError` with the new stable codes.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_destination_grounding.py tests/test_rgbd_grounding.py tests/test_rmbench_observation.py`

Expected: PASS without importing RMBench or a simulator.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/perception/destination.py src/robomem/perception/rgbd.py src/robomem/integrations/rmbench_bootstrap.py tests/test_destination_grounding.py tests/test_rgbd_grounding.py
git commit -m "feat: ground placement surfaces and free regions"
```

### Task 6: Generalize Wrist Refinement to Pre-Contact Targets

**Files:**
- Modify: `src/robomem/skills/base.py`
- Modify: `src/robomem/perception/wrist_refinement.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `tests/test_wrist_refinement.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: current pregrasp refinement, `TargetTrack`, `GroundedDestination`, and selected arm.
- Produces: `RefinementPurpose`, `PrecontactRefinementRequest`, `PrecontactRefinementFeedback`, and backward-compatible grasp aliases.

- [ ] **Step 1: Write failing purpose-specific refinement tests**

Test grasp/place/press/insert ROI construction, active-wrist selection, destination rather than object identity for place/press/insert, symmetric versus directed yaw correction, purpose-specific translation bounds, and rejection before any contact motion when public inputs are missing.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_wrist_refinement.py tests/test_rmbench_runtime.py`

Expected: FAIL because refinement is grasp-only.

- [ ] **Step 3: Implement generic refinement plumbing**

Generalize request/feedback types around a purpose enum while preserving existing grasp behavior and artifacts. Runtime saves purpose-specific source images, masks, projections, corrections, and failure diagnostics under the decision directory. Identity confirmation remains required for object reacquisition; destination refinement uses geometric consistency and the semantic target.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_wrist_refinement.py tests/test_target_confirmation.py tests/test_rmbench_runtime.py tests/test_franka_skills.py`

Expected: PASS with existing grasp refinement unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/base.py src/robomem/perception/wrist_refinement.py src/robomem/integrations/rmbench_runtime.py tests/test_wrist_refinement.py tests/test_rmbench_runtime.py
git commit -m "feat: refine generic precontact targets"
```

### Task 7: Implement Transport and Place State Machines

**Files:**
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/franka.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Modify: `tests/test_manipulation_skills.py`
- Modify: `tests/test_franka_skills.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: selected arm's held track, `GroundedDestination`, execution backend, and precontact refinement.
- Produces: bounded `transport` and `place` phases plus public `PlaceVerifier` effects.

- [ ] **Step 1: Write failing phase and failure tests**

Assert transport performs safe lift then lateral motion without release; place pauses once at pre-place, applies wrist correction, descends, opens, retreats, and verifies support/containment plus loss of TCP following. Test missing held object, destination too small, unreachable path, out-of-bounds refinement, object slip, failed containment, and idle-arm preservation.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py`

Expected: FAIL because transport/place are not implemented.

- [ ] **Step 3: Implement minimal state machines**

Add `transport` phases `safe_lift -> transit -> preplace` and `place` phases `refine -> descend -> open_settle -> retreat -> verify`. Metric plans come only from held track and destination geometry. A verified place clears only the selected arm's registry entry and records bounded public effects.

- [ ] **Step 4: Verify GREEN and capability exposure**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py tests/test_skill_policy.py`

Expected: PASS; bootstrap advertises transport/place only when configured implementation exists.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/manipulation.py src/robomem/skills/franka.py src/robomem/integrations/rmbench_runtime.py src/robomem/integrations/rmbench_bootstrap.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py
git commit -m "feat: execute verified transport and place skills"
```

### Task 8: Add Placement-Task Semantics and Simulator Gate

**Files:**
- Modify: `src/robomem/policy/rmbench_prompt_notes.py`
- Modify: `tests/test_skill_policy.py`
- Modify: `docs/RMBENCH_INITIAL_PILOT.md`

**Interfaces:**
- Consumes: generic grasp/transport/place capabilities and canonical memory events.
- Produces: semantic-only notes for `place_block_mat` and `cover_blocks`; simulator evidence for the first placement family.

- [ ] **Step 1: Write failing prompt privilege tests**

Assert notes explain original-location memory, cover state/order semantics, and stopping conditions while containing no numeric world coordinates, arm-specific trajectory, actor name, private stage field, or prescribed action list. Assert all model-visible task history still appears only in `MemoryPayload`.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_policy.py tests/test_memory_parity.py tests/test_rmbench_isolation.py`

Expected: FAIL because the three task notes are absent.

- [ ] **Step 3: Add semantic notes and task configs**

Describe the correct meaning of green-mat visits, returning to the visually remembered original mat, cover closure state, and red/green/blue reopening order. Do not prescribe exact skill sequences; the model remains responsible for progress.

- [ ] **Step 4: Run deterministic and simulator gates**

Run focused unit tests, then run one offline public-observation replay for place. Run one monitored official seed for `place_block_mat`; only after success run one seed for `cover_blocks`. Save exact commands, commits, task configs, costs, videos, and failure classification in the pilot document.

Expected: each task reaches at least one official evaluator success before Phase C. If a task fails, stop at this task and diagnose; do not weaken privilege boundaries.

- [ ] **Step 5: Commit evidence**

```bash
git add src/robomem/policy/rmbench_prompt_notes.py tests/test_skill_policy.py docs/RMBENCH_INITIAL_PILOT.md
git commit -m "docs: validate RMBench placement task family"
```

## Phase C — Press and Staged Rearrangement

### Task 9: Implement One-Event Guarded Press

**Files:**
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/franka.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Modify: `tests/test_manipulation_skills.py`
- Modify: `tests/test_franka_skills.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: part-role `GroundedDestination`, surface normal, selected arm, precontact refinement, and motion/step limits.
- Produces: `press` phases `approach -> refine -> increment -> retract -> verify`, exactly one canonical event per request.

- [ ] **Step 1: Write failing guarded-contact tests**

Test normal-aligned approach, millimetre-bounded increments, maximum displacement/step timeout, retract after success/failure, idle-arm hold, no hidden repetition counter, and exactly one event. Include Review Focus coverage: with commanded motion but no public state change, return `CONTACT_UNVERIFIED` rather than success.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py`

Expected: FAIL because press is unsupported.

- [ ] **Step 3: Implement guarded press**

Add configured pre-contact clearance, increment, maximum travel, settle, and retraction limits. Observable button displacement or appearance change may verify contact; otherwise return `CONTACT_UNVERIFIED` with `contact_attempted=true`. Never inspect articulation joint values.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py tests/test_rmbench_isolation.py`

Expected: PASS and one press request produces one memory event.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/manipulation.py src/robomem/skills/franka.py src/robomem/integrations/rmbench_runtime.py src/robomem/integrations/rmbench_bootstrap.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py
git commit -m "feat: add guarded visual press skill"
```

### Task 10: Add Multi-Stage Task Semantics and Validate Press/Rearrangement

**Files:**
- Modify: `src/robomem/policy/rmbench_prompt_notes.py`
- Modify: `tests/test_skill_policy.py`
- Modify: `docs/RMBENCH_INITIAL_PILOT.md`

**Interfaces:**
- Consumes: place, free-region, press, and canonical event memory.
- Produces: semantic notes and monitored successes for `press_button`, `put_back_block`, `rearrange_blocks`, `swap_blocks`, and `blocks_ranking_try`.

- [ ] **Step 1: Write failing semantics tests**

Assert notes explain card-derived press counts, the put-back stage boundary, single-confirmation semantics, current-order reasoning, temporary free space, and required final confirmation. Assert notes do not encode swap sequences, world coordinates, concrete arm trajectories, or private stage variables.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_policy.py tests/test_memory_parity.py`

Expected: FAIL because notes are absent.

- [ ] **Step 3: Implement notes and prompt schema examples**

Add concise task semantics and generic examples of one press event and one semantic free-region placement. Keep progress counting in canonical memory and avoid an executor counter.

- [ ] **Step 4: Run simulator gates in increasing complexity**

Run one monitored seed in order: `press_button`, `put_back_block`, `rearrange_blocks`, `swap_blocks`, then `blocks_ranking_try`. Diagnose each failure class before continuing. Record evidence and costs in the pilot document.

Expected: each task obtains one official evaluator success without task-named execution logic.

- [ ] **Step 5: Commit evidence**

```bash
git add src/robomem/policy/rmbench_prompt_notes.py tests/test_skill_policy.py docs/RMBENCH_INITIAL_PILOT.md
git commit -m "docs: validate staged RMBench task family"
```

## Phase D — Pose-Aware Dual-Arm Manipulation

### Task 11: Add Generic Shape and Slot Pose Types

**Files:**
- Create: `src/robomem/perception/pose_estimators.py`
- Modify: `src/robomem/perception/target_track.py`
- Create: `tests/test_pose_estimators.py`
- Modify: `tests/test_target_track.py`

**Interfaces:**
- Consumes: masks, calibrated RGB-D points, `GroundedTarget`, and semantic endpoint/slot part queries.
- Produces: `OrientedObjectPose`, `SlotFrame`, `PlanarAsymmetricPoseEstimator`, `AxisEndpointPoseEstimator`, and `SlotFrameEstimator`.

- [ ] **Step 1: Write failing synthetic pose tests**

Test T-like contours at multiple yaw angles, contour noise, mirrored branches, long-axis endpoints with distinct appearance, indistinguishable endpoints, slots at oblique camera angles, uncertainty propagation, and invalid/missing depth. Assert no estimator accepts actor geometry or task names.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_pose_estimators.py tests/test_target_track.py`

Expected: FAIL because pose estimators do not exist.

- [ ] **Step 3: Implement dependency-light estimators**

Use mask moments/contours and public 3D points. Planar-asymmetric output includes directed yaw and branch confidence; endpoint output includes axis, endpoint labels, and confidence; slot output includes center, insertion axis, opening extents, and uncertainty. Reject low-confidence direction instead of choosing an arbitrary sign.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_pose_estimators.py tests/test_target_track.py tests/test_rgbd_grounding.py`

Expected: PASS across symmetric and directed cases.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/perception/pose_estimators.py src/robomem/perception/target_track.py tests/test_pose_estimators.py tests/test_target_track.py
git commit -m "feat: estimate generic asymmetric and slot poses"
```

### Task 12: Implement Rotate and Aligned Place

**Files:**
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/franka.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Modify: `tests/test_manipulation_skills.py`
- Modify: `tests/test_franka_skills.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: selected arm's held track, `OrientedObjectPose`, destination orientation, and purpose-aware wrist refinement.
- Produces: bounded `rotate` and orientation-constrained `place` with post-motion public verification.

- [ ] **Step 1: Write failing orientation tests**

Test quaternion targets, per-step angular bounds, preserving grasp attachment, 180-degree symmetry for ordinary blocks, directed yaw for asymmetric objects, dual-arm sequential occupancy, refinement rejection, and post-place angle tolerance. Include Review Focus coverage: an endpoint-sensitive object with ambiguous sign must return `ORIENTATION_AMBIGUOUS` rather than apply the symmetric shortcut.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py`

Expected: FAIL because rotate/aligned place are unsupported.

- [ ] **Step 3: Implement bounded orientation execution**

Add backend angular limits and task-independent semantic orientation relations. Rotate at safe clearance, reacquire through the wrist, then allow aligned place only when estimated residuals are within configured translation/yaw bounds. Support one held track per arm; do not add a two-target task macro.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_pose_estimators.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py`

Expected: PASS with ordinary grasp/place behavior unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/manipulation.py src/robomem/skills/franka.py src/robomem/integrations/rmbench_runtime.py src/robomem/integrations/rmbench_bootstrap.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_rmbench_runtime.py
git commit -m "feat: rotate and align held objects"
```

### Task 13: Add Swap-T Semantics and Simulator Gate

**Files:**
- Modify: `src/robomem/policy/rmbench_prompt_notes.py`
- Modify: `tests/test_skill_policy.py`
- Modify: `docs/RMBENCH_INITIAL_PILOT.md`

**Interfaces:**
- Consumes: per-arm tracks, rotate, aligned place, and memory of both original poses.
- Produces: semantic-only `swap_T` note and one monitored official success.

- [ ] **Step 1: Write failing prompt and dual-arm memory tests**

Assert the note explains identity-preserving exchange of initial poses and orientation matching, while prescribing no synchronized trajectory or fixed arm. Feed two grasp/place event histories and assert both remain distinguishable in symbolic and visual memory.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_policy.py tests/test_memory_parity.py tests/test_rmbench_runtime.py`

Expected: FAIL because `swap_T` semantics are absent.

- [ ] **Step 3: Add the semantic note**

Clarify that each T-block must occupy the other's initial pose and match the remembered target orientation; let the model choose sequential or dual-arm skill composition from current reachability.

- [ ] **Step 4: Run the monitored simulator gate**

Run one fixed seed and require source/destination pose artifacts, per-arm track artifacts, bounded rotation evidence, official video, and evaluator success. If it fails, classify identity, pose, planning, dynamics, or verification before changing code.

- [ ] **Step 5: Commit evidence**

```bash
git add src/robomem/policy/rmbench_prompt_notes.py tests/test_skill_policy.py docs/RMBENCH_INITIAL_PILOT.md
git commit -m "docs: validate pose-aware T-block swap"
```

## Phase E — Guarded Insertion

### Task 14: Implement Conservative Insert

**Files:**
- Modify: `src/robomem/skills/manipulation.py`
- Modify: `src/robomem/skills/franka.py`
- Modify: `src/robomem/perception/wrist_refinement.py`
- Modify: `src/robomem/integrations/rmbench_runtime.py`
- Modify: `src/robomem/integrations/rmbench_bootstrap.py`
- Modify: `tests/test_manipulation_skills.py`
- Modify: `tests/test_franka_skills.py`
- Modify: `tests/test_wrist_refinement.py`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: held `OrientedObjectPose`, `SlotFrame`, active wrist RGB-D, and bounded Franka motion.
- Produces: `insert` phases `standoff -> refine -> align -> guarded_advance -> verify -> retreat_on_failure`.

- [ ] **Step 1: Write failing insertion tests**

Test alignment tolerances, small incremental advance, maximum travel/steps, missing force feedback, visible progress, no progress, object slip, geometry loss, conservative success, and safe retreat. Verify no evaluator result or slot actor pose can change a skill result.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_pose_estimators.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_wrist_refinement.py tests/test_rmbench_runtime.py`

Expected: FAIL because insert is unsupported.

- [ ] **Step 3: Implement guarded insertion**

Require high-confidence endpoint and slot frames, align at standoff, then advance along the slot axis in configured increments. Verify progress from public TCP/object/occlusion geometry. Return `INSERTION_NO_PROGRESS`, `OBJECT_SLIPPED`, or `CONTACT_UNVERIFIED` conservatively and retreat when safe.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_pose_estimators.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_wrist_refinement.py tests/test_rmbench_runtime.py tests/test_rmbench_isolation.py`

Expected: PASS with bounded motion and no private-state dependency.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/skills/manipulation.py src/robomem/skills/franka.py src/robomem/perception/wrist_refinement.py src/robomem/integrations/rmbench_runtime.py src/robomem/integrations/rmbench_bootstrap.py tests/test_manipulation_skills.py tests/test_franka_skills.py tests/test_wrist_refinement.py tests/test_rmbench_runtime.py
git commit -m "feat: add guarded visual insertion"
```

### Task 15: Add Battery Semantics and Simulator Gate

**Files:**
- Modify: `src/robomem/policy/rmbench_prompt_notes.py`
- Modify: `tests/test_skill_policy.py`
- Modify: `docs/RMBENCH_INITIAL_PILOT.md`

**Interfaces:**
- Consumes: endpoint orientation, slot insertion, dashboard visual observation, and memory of attempted combinations.
- Produces: semantic-only `battery_try` note and one monitored official success.

- [ ] **Step 1: Write failing trial-and-error memory tests**

Assert the note explains that polarity combinations must be inferred through observable outcomes and remembered across attempts, without giving the correct combination or metric slot poses. Build event histories for two attempted combinations and assert the next request receives both only through `MemoryPayload`.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_skill_policy.py tests/test_memory_parity.py tests/test_rmbench_runtime.py`

Expected: FAIL because battery semantics are absent.

- [ ] **Step 3: Add the semantic note**

Clarify endpoint direction, the two visible slots, dashboard feedback, and the need to remember attempted polarity states. Do not reveal the sampled combination or specify a search sequence.

- [ ] **Step 4: Run the monitored simulator gate**

Run one fixed seed and require endpoint/slot artifacts, bounded insertion attempts, explicit memory of failed combinations, official video, and evaluator success. Record public-observation limitations if dashboard state cannot be resolved reliably.

- [ ] **Step 5: Commit evidence**

```bash
git add src/robomem/policy/rmbench_prompt_notes.py tests/test_skill_policy.py docs/RMBENCH_INITIAL_PILOT.md
git commit -m "docs: validate guarded battery insertion"
```

## Phase F — Privilege Audit and 30-Episode Evaluation

### Task 16: Automate Privilege and Cross-Benchmark Isolation Audits

**Files:**
- Create: `scripts/audit_rmbench_policy_boundary.py`
- Create: `tests/test_rmbench_privilege_audit.py`
- Modify: `tests/test_rmbench_isolation.py`
- Modify: `tests/test_memory_parity.py`

**Interfaces:**
- Consumes: repository source, saved model requests/events, and fake observations containing forbidden private fields.
- Produces: machine-readable audit report with source and artifact checks.

- [ ] **Step 1: Write failing audit tests**

Inject actor poses, stage IDs, reward, success, private segmentation, and evaluator data into fake adapter inputs; assert none reach grounding parameters, skill requests, memory, or model messages. Scan generic skill/perception modules for RMBench task names/imports and committed machine paths. Assert RoboMME messages/actions remain byte-for-byte fixture-equivalent after importing every new module.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_rmbench_privilege_audit.py tests/test_rmbench_isolation.py tests/test_memory_parity.py`

Expected: FAIL because no complete audit exists.

- [ ] **Step 3: Implement the audit command**

Add deterministic source, configuration, and artifact checks. The command exits non-zero and names the exact path/key on violation. It never opens credentials or scans outside the repository/run root supplied by the caller.

- [ ] **Step 4: Verify GREEN and the full suite**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python scripts/audit_rmbench_policy_boundary.py --run-root <pilot-run-root>`

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q`

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_rmbench_isolation.py tests/test_robomme_embodiment.py tests/test_robomme_geometry.py tests/test_robomme_labels.py tests/test_swingx_policy.py tests/test_model_policy.py tests/test_memory_parity.py`

Expected: audit exit 0, full suite PASS, explicit RoboMME subset PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/audit_rmbench_policy_boundary.py tests/test_rmbench_privilege_audit.py tests/test_rmbench_isolation.py tests/test_memory_parity.py
git commit -m "test: audit RMBench policy privilege boundaries"
```

### Task 17: Run and Report the Fixed-Seed 30-Episode Sweep

**Files:**
- Create: `scripts/summarize_rmbench_sweep.py`
- Create: `tests/test_rmbench_summary.py`
- Create: `docs/RMBENCH_ALL_TASK_RESULTS.md`

**Interfaces:**
- Consumes: immutable task/seed/repetition summaries, runtime usage, traces, and official evaluator outcomes.
- Produces: per-task and aggregate success, Wilson intervals, tokens, cost, latency, simulator wall time, action/decision counts, and failure taxonomy.

- [ ] **Step 1: Write failing aggregation tests**

Use synthetic results containing success, evaluator failure, infrastructure retry, missing episode, and duplicated key. Assert infrastructure attempts remain separate from policy denominator, official failures remain in the denominator, duplicates/missing keys reject finalization, Wilson intervals are correct, and totals preserve exact provider usage.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q tests/test_rmbench_summary.py`

Expected: FAIL because no all-task summarizer exists.

- [ ] **Step 3: Implement the summarizer**

Add a read-only command that validates the expected 30 keys, classifies failures from saved evidence, writes JSON/CSV/Markdown summaries, and never mutates episode artifacts. Include model and simulator efficiency fields required for the paper.

- [ ] **Step 4: Verify, run, and monitor the official sweep**

Run focused and full unit suites, then:

`PYTHONPATH=src /home/feiyang/miniforge3/envs/RMBench/bin/python scripts/run_rmbench_sweep.py --config configs/rmbench/all_tasks.yaml --tasks all --seeds 0 --repetitions 3`

Monitor each task/repetition to official completion. Do not leave an unobserved background process. Afterward run the privilege audit and summarizer against the completed root. Require 30 recorded official outcomes; target 30/30 success, and report any lower result without deletion or substitution.

- [ ] **Step 5: Write results and commit**

Document exact commits, configs, seed mapping, per-task results, costs, timing, failures, and limitations in `docs/RMBENCH_ALL_TASK_RESULTS.md`.

```bash
git add scripts/summarize_rmbench_sweep.py tests/test_rmbench_summary.py docs/RMBENCH_ALL_TASK_RESULTS.md
git commit -m "docs: report full RMBench Franka evaluation"
```

### Task 18: Final Branch Verification and Review

**Files:**
- Modify only if verification reveals a documented defect; follow a new RED → GREEN cycle for every correction.

**Interfaces:**
- Consumes: completed Tasks 1–17 and all official artifacts.
- Produces: a review-ready branch with reproducible evidence.

- [ ] **Step 1: Run static and repository checks**

Run `git diff --check`, `/home/feiyang/miniforge3/envs/memvla/bin/python -m compileall -q src scripts integrations`, inspect `git status --short`, and verify no secret, `/home/` path, task-named motor policy, or unmanaged RMBench checkout edit appears in the branch diff.

- [ ] **Step 2: Run full and isolation suites**

Run the full pytest suite and explicit RoboMME isolation subset with the configured test Python. Both must pass from a clean tree.

- [ ] **Step 3: Re-run reproducibility checks**

Run an all-task dry-run from repository configuration, validate 30 unique keys, run the privilege audit on final artifacts, and regenerate the summary into a temporary directory; compare it with the committed report inputs.

- [ ] **Step 4: Request independent whole-branch review**

Review against the spec with focus on private-state leakage, hidden semantic state, genericity, action safety, immutable episode accounting, and RoboMME isolation. Address every Critical/Important finding through test-first fixes.

- [ ] **Step 5: Final verification commit if needed**

If review required no fixes, leave the branch unchanged. Otherwise commit only the reviewed fixes and repeat Steps 1–3 before integration.
