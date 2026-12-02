# RMBench Wrist RGB-D Grasp Refinement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lock one globally acquired target and grasp hypothesis, confirm its identity at pre-grasp, and apply a bounded metric correction from the active Franka wrist RGB-D before approach and lift verification.

**Architecture:** Add benchmark-independent target-track, local-refinement, and semantic-confirmation contracts, then opt RMBench's Franka runtime into them. GPT handles identity only; calibrated head/wrist RGB-D owns metric geometry. RoboMME stays on its existing path and gains regression/isolation gates before any simulator claim.

**Tech Stack:** Python 3.11+, NumPy, OpenCV, Hugging Face Grounding DINO + SAM2, XPolicyLab WebSocket adapter, SAPIEN/RMBench, pytest.

**Spec:** `docs/superpowers/specs/2026-10-08-rmbench-wrist-rgbd-grasp-refinement-design.md`

## Global Constraints

- GPT must not output pixels, Cartesian offsets, poses, trajectories, or joint values.
- Initial global acquisition uses only public calibrated RGB-D; no actor IDs, evaluator state, oracle poses, or task-specific waypoints.
- After a target is locked, refinement is local to its wrist projection and cannot silently choose another object.
- Initial correction limits are exactly 0.03 m translation and 15 degrees yaw, both configurable.
- Raw oblique wrist depth is never interpreted as vertical clearance; geometry is transformed into the world frame first.
- Wrist refinement is disabled unless the RMBench adapter/config explicitly enables it.
- Do not modify RoboMME prompts, memory semantics, controller behavior, defaults, dependencies, or result formats.
- `EpisodeHistory` continues to contain one canonical event per completed high-level skill; pre-grasp confirmation is a subdecision, not a memory event.
- RMBench-only Torch/Transformers/SAM2 imports remain lazy or adapter-local.
- Unit-test Python is selected with `ROBOMEM_TEST_PYTHON`; use `/home/feiyang/miniforge3/envs/memvla/bin/python` on this workstation.
- Simulator Python is selected with `RMBENCH_PYTHON`; use `/home/feiyang/miniforge3/envs/RMBench/bin/python` on this workstation.
- Every task follows red-green-refactor and ends with a focused commit.

## Review Focus

- A projected target behind the wrist camera or outside the image must return a structured reacquisition failure, never an invalid ROI; Task 3 tests this.
- A local SAM2 mask that touches/escapes the projection ROI or lacks valid depth must be rejected without motion; Task 3 tests this.
- A resumed episode with a serialized track but a changed scene/observation identity must invalidate the track rather than reuse stale geometry; Task 6 tests this.
- A semantic confirmation containing coordinates, unknown fields, or contradictory booleans must fail schema validation; Task 4 tests this.
- Exhausting model-call, token, or USD budget during a pre-grasp confirmation must terminate new API calls and preserve partial artifacts; Task 6 tests this.

---

### Task 0: Preserve the validated WebSocket fix and establish a clean baseline

**Files:**
- Modify: `integrations/xpolicylab/AgenticRoboMem/model.py:57-70` (already present in the working tree)
- Modify: `tests/test_rmbench_install.py:184-225` (already present in the working tree)
- Test: existing focused suites listed below

**Interfaces:**
- Consumes: current XPolicyLab `Model.prepare_case(case_meta)` lifecycle.
- Produces: a JSON-serializable `str` episode directory response and a clean branch for feature work.

- [ ] **Step 1: Re-run the regression that reproduced the msgpack failure**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_install.py::test_shim_delegates_lifecycle_normalizes_without_mutation_and_restores_wire_pose_order`

Expected: `1 passed`; the returned prepared-case value is the literal string `"episode"` and is JSON serializable.

- [ ] **Step 2: Run all RMBench-focused unit tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_observation.py tests/test_rgbd_grounding.py tests/test_franka_skills.py tests/test_skill_policy.py tests/test_rmbench_runtime.py tests/test_rmbench_install.py tests/test_rmbench_manifest.py tests/test_rmbench_preflight.py`

Expected: `76 passed` before new feature tests are added.

- [ ] **Step 3: Run the existing RoboMME-focused baseline**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_robomme_embodiment.py tests/test_robomme_geometry.py tests/test_robomme_labels.py tests/test_swingx_policy.py tests/test_model_policy.py tests/test_memory_parity.py`

Expected: PASS with no changed expectations.

- [ ] **Step 4: Commit only the existing WebSocket fix**

```bash
git add integrations/xpolicylab/AgenticRoboMem/model.py tests/test_rmbench_install.py
git commit -m "fix: serialize RMBench prepare-case response"
```

### Task 1: Pin the RoboMME isolation boundary

**Files:**
- Create: `tests/test_rmbench_isolation.py`
- Test: `tests/test_rmbench_isolation.py`

**Interfaces:**
- Consumes: existing RoboMME policy/controller modules and the RMBench bootstrap module.
- Produces: regression gates proving RMBench opt-in cannot alter or eagerly initialize the RoboMME path.

- [ ] **Step 1: Write baseline isolation tests with their test-local fixtures**

Add tests named:

- `test_importing_rmbench_tracking_does_not_import_torch_or_transformers`
- `test_robomme_model_message_is_identical_before_and_after_rmbench_import`
- `test_robomme_controller_output_is_identical_before_and_after_rmbench_import`

Use fixed synthetic frames/state and compare literal normalized messages/actions. Keep
all snapshot fixtures in this test file; do not modify RoboMME production code or prompts.

- [ ] **Step 2: Run the new tests and capture the green pre-feature boundary**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_isolation.py`

Expected: PASS. These tests capture the pre-feature RoboMME boundary without requiring future symbols.

- [ ] **Step 3: Commit the isolation contract**

```bash
git add tests/test_rmbench_isolation.py
git commit -m "test: pin RoboMME isolation from RMBench refinement"
```

### Task 2: Add persistent target tracks and global-acquisition quality gates

**Files:**
- Create: `src/robomem/perception/target_track.py`
- Create: `tests/test_target_track.py`
- Modify: `src/robomem/core/skill.py:44-58`
- Modify: `src/robomem/perception/grounding.py:32-44`

**Interfaces:**
- Consumes: `SemanticTarget`, `ArmName`, `GroundedTarget`, and public image dimensions.
- Produces: `TrackState`, `TargetTrack`, `GroundingQualityConfig`, `assess_global_grounding(...)`, and stable failure codes used by Tasks 5-7.

- [ ] **Step 1: Write failing value/quality tests**

Add literal tests for:

- `TargetTrack.to_dict()` / `TargetTrack.from_dict()` preserving semantic target, arm, observation identity, geometry, grasp pose, pre-grasp pose, state, and diagnostics;
- `TargetTrack` rejecting non-finite arrays, invalid quaternion shapes, empty IDs, and a refined state without an arm/pose;
- `assess_global_grounding(target, image_shape, config)` rejecting an empty/near-full-image box, non-finite geometry, excessive uncertainty, and dominant support spill;
- a small valid object mask being accepted without any category- or task-specific size prior.

- [ ] **Step 2: Run tests to verify missing symbols fail**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_target_track.py`

Expected: collection FAIL because `robomem.perception.target_track` does not exist.

- [ ] **Step 3: Implement the target-track contract**

Create:

```python
class TrackState(str, Enum): ...

@dataclass(frozen=True)
class TargetTrack:
    track_id: str
    semantic_target: SemanticTarget
    grounding: GroundedTarget
    source_observation_id: str
    source_observation_version: int
    state: TrackState
    appearance_image_path: str | None = None
    active_arm: ArmName | None = None
    grasp_position_m: np.ndarray | None = None
    grasp_quaternion_xyzw: np.ndarray | None = None
    pregrasp_position_m: np.ndarray | None = None
    pregrasp_quaternion_xyzw: np.ndarray | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TargetTrack": ...
    def with_grasp_plan(...) -> "TargetTrack": ...
```

Add `GLOBAL_GROUNDING_LOW_QUALITY`, `TARGET_NOT_VISIBLE_IN_WRIST`, `TARGET_IDENTITY_REJECTED`, `LOCAL_REFINEMENT_AMBIGUOUS`, `LOCAL_CORRECTION_OUT_OF_BOUNDS`, and `BUDGET_EXHAUSTED` to `FailureCode`.

Implement `GroundingQualityConfig` with configurable `max_mask_fraction` and `max_uncertainty_m`; it must not contain object-category dimensions.

- [ ] **Step 4: Run target-track and existing skill-contract tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_target_track.py tests/test_skill_contract.py tests/test_rgbd_grounding.py`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/perception/target_track.py src/robomem/core/skill.py src/robomem/perception/grounding.py tests/test_target_track.py
git commit -m "feat: add persistent grasp target tracks"
```

### Task 3: Implement calibrated local wrist RGB-D refinement

**Files:**
- Create: `src/robomem/perception/wrist_refinement.py`
- Create: `tests/test_wrist_refinement.py`
- Modify: `src/robomem/perception/hf_grounder.py:108-138`
- Modify: `src/robomem/perception/rgbd.py:32-185`

**Interfaces:**
- Consumes: `Observation`, `TargetTrack`, public wrist intrinsics/extrinsics/depth, and a local box-prompt segmentation backend.
- Produces: `LocalMaskBackend`, `WristRefinementConfig`, `WristRefinement`, `project_world_points(...)`, and `WristRGBDRefiner.refine(...)` for Task 6.

- [ ] **Step 1: Write failing projection and refinement tests**

Tests must cover:

- calibrated world-to-wrist projection and camera-to-world round trip;
- a camera-to-world convention producing the same world result;
- a target behind the camera and a projection outside the image returning `TARGET_NOT_VISIBLE_IN_WRIST`;
- the selected arm mapping to exactly `left_wrist` or `right_wrist`;
- local box prompting without a Grounding DINO text-detection call;
- connected-component selection nearest the projected support;
- rejection of masks escaping the ROI, empty masks, missing depth/calibration, and depthless masks;
- oblique depth producing correct world-frame height rather than raw optical-axis range;
- acceptance at 0.03 m / 15 degrees and rejection immediately above either bound;
- symmetric principal axes comparing yaw modulo 180 degrees.

- [ ] **Step 2: Run the new tests and verify missing symbols fail**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_wrist_refinement.py`

Expected: collection FAIL because the module does not exist.

- [ ] **Step 3: Expose SAM2 box prompting without detector reuse**

Add:

```python
def segment_box(self, rgb: np.ndarray, box_xyxy: np.ndarray) -> MaskProposal: ...
```

to `HFGrounder`. It may call the existing SAM2 processor/model but must not call `_detect`.

- [ ] **Step 4: Implement the local refinement module**

Use exact public interfaces:

```python
@dataclass(frozen=True)
class WristRefinement:
    grounded_target: GroundedTarget
    camera: str
    roi_bbox_xyxy: tuple[int, int, int, int]
    translation_m: np.ndarray
    yaw_delta_rad: float
    diagnostics: dict[str, Any]

class WristRGBDRefiner:
    def refine(
        self,
        observation: Observation,
        track: TargetTrack,
        arm: ArmName,
    ) -> WristRefinement: ...
```

Projection uses the track's 3D extent/principal axes to form an uncertainty-padded ROI. Refinement lifts only the accepted local mask through wrist depth, estimates world geometry, and raises `GroundingError` with the new stable failure codes on rejection.

- [ ] **Step 5: Run focused perception tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_wrist_refinement.py tests/test_rgbd_grounding.py tests/test_rmbench_observation.py`

Expected: PASS and the lazy-import assertion remains green.

- [ ] **Step 6: Commit**

```bash
git add src/robomem/perception/wrist_refinement.py src/robomem/perception/hf_grounder.py src/robomem/perception/rgbd.py tests/test_wrist_refinement.py
git commit -m "feat: refine grasp geometry from wrist RGB-D"
```

### Task 4: Add the restricted GPT semantic-confirmation gate

**Files:**
- Create: `src/robomem/policy/target_confirmation.py`
- Create: `tests/test_target_confirmation.py`

**Interfaces:**
- Consumes: model, semantic target, original target image, current head image, active wrist image, arm name, and immediate result.
- Produces: `TargetConfirmation`, `render_confirmation_messages(...)`, `parse_confirmation_response(...)`, and `confirm_target(...)` for Task 6.

- [ ] **Step 1: Write failing schema/message tests**

Cover exact parsing of `target_confirmed`, `grasp_part`, `reacquire`, and `reason`; reject coordinate-like keys, unknown fields, non-booleans, and `target_confirmed=true` combined with `reacquire=true`. Assert the prompt labels original/head/active-wrist images separately, asks no metric question, and excludes `EpisodeHistory` content.

- [ ] **Step 2: Run tests to verify the module is missing**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_target_confirmation.py`

Expected: collection FAIL.

- [ ] **Step 3: Implement confirmation parsing and one schema-only retry**

```python
@dataclass(frozen=True)
class TargetConfirmation:
    target_confirmed: bool
    grasp_part: str | None
    reacquire: bool
    reason: str

def confirm_target(...) -> tuple[TargetConfirmation, ModelResponse]: ...
```

Use the existing `ask(...)`, PNG encoding, disk cache, and one correction-call pattern. No confirmation response becomes a canonical event by itself.

- [ ] **Step 4: Run confirmation and existing policy tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_target_confirmation.py tests/test_skill_policy.py tests/test_memory_parity.py`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/robomem/policy/target_confirmation.py tests/test_target_confirmation.py
git commit -m "feat: add semantic pregrasp confirmation"
```

### Task 5: Make Franka grasp pause at pre-grasp and accept one refined target

**Files:**
- Modify: `src/robomem/skills/base.py:95-126`
- Modify: `src/robomem/skills/franka.py:53-654`
- Modify: `tests/test_franka_skills.py`

**Interfaces:**
- Consumes: `TargetTrack`, `WristRefinement`, and `TargetConfirmation` from Tasks 2-4.
- Produces: `PregraspRefinementRequest`, `PregraspRefinementFeedback`, `RefinableSkillMachine`, and a Franka state machine that cannot approach/close before accepted feedback.

- [ ] **Step 1: Write failing state-machine tests**

Add tests for:

- `grasp` creating and moving to the globally locked pre-grasp pose;
- `advance()` returning one `PregraspRefinementRequest` after fresh pre-grasp observation;
- no close command emitted before feedback;
- rejected identity and every local-refinement failure producing the specified failure code without closing;
- accepted feedback updating the track and planning approach from the refined pose;
- correction at clearance preceding descent;
- the active wrist matching the selected arm and the idle arm remaining held;
- the existing close-settle/lift/verification behavior remaining intact;
- post-lift verification trying the active wrist near the expected world position before
  falling back to the head view;
- legacy non-grasp skills behaving exactly as before.

- [ ] **Step 2: Run targeted tests and verify expected failures**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_franka_skills.py`

Expected: FAIL because the refinement interaction types/states are missing.

- [ ] **Step 3: Add the interaction contract**

Define immutable `PregraspRefinementRequest` and `PregraspRefinementFeedback` types in `skills/base.py`. Broaden `SkillMachine.start(...)` so its target argument is `GroundedTarget | TargetTrack | None`, then add a runtime-checkable `RefinableSkillMachine` protocol with:

```python
@property
def active_track(self) -> TargetTrack | None: ...

def apply_pregrasp_refinement(
    self,
    feedback: PregraspRefinementFeedback,
    observation: Observation,
) -> ActionChunk | SkillResult: ...
```

- [ ] **Step 4: Update `FrankaSkillMachine`**

Preserve the global target and computed poses in a `TargetTrack`. Change the grasp phases to `pre_grasp -> await_refinement -> correction -> approach -> close -> lift`. A second feedback for one grasp is rejected. Existing `observe`, `reach`, `lift`, `release`, and `done` paths remain unchanged.

- [ ] **Step 5: Run Franka and core contract tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_franka_skills.py tests/test_skill_contract.py`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/robomem/skills/base.py src/robomem/skills/franka.py tests/test_franka_skills.py
git commit -m "feat: gate Franka approach on wrist refinement"
```

### Task 6: Orchestrate confirmation, refinement, persistence, artifacts, and budgets

**Files:**
- Modify: `src/robomem/integrations/rmbench_runtime.py:96-498`
- Modify: `src/robomem/core/budget.py:8-27`
- Modify: `tests/test_rmbench_runtime.py`

**Interfaces:**
- Consumes: all Tasks 2-5 interfaces, `Budget`, model/cache, and the current public observation.
- Produces: runtime handling of `PregraspRefinementRequest`, persisted `active_track`, complete subdecision artifacts, and bounded model usage.

- [ ] **Step 1: Write failing orchestration tests**

Cover:

- a refinement request causing exactly one confirmation call and one active-wrist refinement;
- accepted results returning feedback to the same machine without adding a memory event;
- rejection/failure completing exactly one canonical grasp event;
- global grounding/track artifacts and `refinement/{request, response, projection, mask, geometry, correction}.json|png` being written;
- the source head crop being saved beneath `tracks/<track_id>/appearance.png` and referenced by `appearance_image_path`;
- track serialization/resume and invalidation on episode/observation identity mismatch;
- a follow-up compatible grasp reusing a track while an incompatible semantic target reacquires;
- model-call/token/USD limits blocking both high-level and confirmation API calls;
- partial summary/artifacts persisting with `BUDGET_EXHAUSTED`;
- private observation/evaluator fields never reaching confirmation or memory.

- [ ] **Step 2: Run runtime tests and verify expected failures**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_runtime.py`

Expected: FAIL on missing constructor dependencies and interaction handling.

- [ ] **Step 3: Extend runtime construction and state**

Add optional constructor parameters:

```python
confirmation_policy: Callable[..., tuple[TargetConfirmation, ModelResponse]] | None = None
wrist_refiner: WristRGBDRefiner | None = None
grounding_quality: GroundingQualityConfig | None = None
budget: Budget | None = None
```

When any is absent, old runtime behavior remains available; Task 7 opts RMBench into the complete path. After global quality acceptance, create the acquired track and save its source head crop before starting the machine. Store the machine's enriched `active_track` outside `EpisodeHistory` after every transition.

- [ ] **Step 4: Handle refinement interactions and account for every model call**

Reuse `_ArtifactModel` so confirmation calls increment the same token/cost summary. Persist the subdecision beneath the current high-level decision directory and feed a single `PregraspRefinementFeedback` to the running machine.

- [ ] **Step 5: Enforce budgets before provider calls**

Add cumulative `latency_s` to the runtime summary, then use `Budget.exceeded(...)` with
`model_calls`, total tokens, total USD cost, and elapsed inline latency. On breach, make
the runtime terminal, write `termination_reason`, and emit no further provider call.

- [ ] **Step 6: Run runtime, memory, and privacy tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_runtime.py tests/test_memory_parity.py tests/test_skill_policy.py`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/robomem/integrations/rmbench_runtime.py src/robomem/core/budget.py tests/test_rmbench_runtime.py
git commit -m "feat: orchestrate bounded pregrasp refinement"
```

### Task 7: Opt RMBench in without changing RoboMME

**Files:**
- Modify: `src/robomem/integrations/rmbench_bootstrap.py:121-189`
- Modify: `configs/rmbench/agentic_policy.yaml:25-57`
- Modify: `src/robomem/policy/rmbench_prompt_notes.py:10-18`
- Modify: `scripts/run_rmbench_offline_probe.py`
- Modify: `tests/test_rmbench_isolation.py`
- Modify: `tests/test_rmbench_manifest.py`
- Modify: `tests/test_rmbench_preflight.py`

**Interfaces:**
- Consumes: the completed runtime/refiner/confirmation contracts.
- Produces: an explicit RMBench-only `wrist_rgbd_refinement` configuration and portable launcher/probe snapshots.

- [ ] **Step 1: Write failing config/bootstrap tests**

Assert that `build_runtime` constructs wrist refinement only when:

```yaml
grasp_refinement:
  mode: wrist_rgbd
```

is present. Pin defaults: 0.03 m maximum translation, 15 degree maximum yaw, active-arm wrist only, and explicit model/cost limits. Assert no new option appears in RoboMME configs.
Extend `tests/test_rmbench_isolation.py` with
`test_wrist_refinement_is_absent_without_explicit_rmbench_config` at this point, when
the opt-in factory exists.

- [ ] **Step 2: Run bootstrap/isolation tests and verify the opt-in test fails**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_isolation.py tests/test_rmbench_manifest.py tests/test_rmbench_preflight.py`

Expected: FAIL because bootstrap does not yet construct the refiner.

- [ ] **Step 3: Wire the RMBench-only implementation**

Parse `grasp_refinement` only inside `rmbench_bootstrap.py`. Construct the lazy `HFGrounder`, `WristRGBDRefiner`, confirmation callable, global quality config, and runtime `Budget`. Update the RMBench prompt note to tell GPT that `grasp` owns pre-grasp through lift and that a separate `reach` is unnecessary.

- [ ] **Step 4: Update the offline probe and immutable manifest**

Snapshot all refinement settings and hashes in probe/evaluation artifacts. Extend the deterministic offline semantic policy so it can answer the confirmation schema without importing or calling an API.

- [ ] **Step 5: Run all focused RMBench and isolation tests**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_isolation.py tests/test_rmbench_manifest.py tests/test_rmbench_preflight.py tests/test_rmbench_observation.py tests/test_rgbd_grounding.py tests/test_target_track.py tests/test_wrist_refinement.py tests/test_target_confirmation.py tests/test_franka_skills.py tests/test_skill_policy.py tests/test_rmbench_runtime.py tests/test_rmbench_install.py`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/robomem/integrations/rmbench_bootstrap.py configs/rmbench/agentic_policy.yaml src/robomem/policy/rmbench_prompt_notes.py scripts/run_rmbench_offline_probe.py tests/test_rmbench_isolation.py tests/test_rmbench_manifest.py tests/test_rmbench_preflight.py
git commit -m "feat: enable wrist refinement for RMBench Franka"
```

### Task 8: Verify cross-benchmark compatibility and the simulator acceptance gate

**Files:**
- Modify: `docs/RMBENCH_INITIAL_PILOT.md`
- Create: immutable run artifacts under `runs/` (not committed unless repository policy says otherwise)

**Interfaces:**
- Consumes: the complete implementation.
- Produces: fresh unit/regression evidence, one deterministic simulator result, then one live GPT-6 evaluator result.

- [ ] **Step 1: Run the full repository suite**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q`

Expected: all tests pass. Report any unrelated pre-existing failure by name; do not hide or alter it.

- [ ] **Step 2: Run explicit RoboMME regression and lazy-import gates**

Run: `$ROBOMEM_TEST_PYTHON -m pytest -q tests/test_rmbench_isolation.py tests/test_robomme_embodiment.py tests/test_robomme_geometry.py tests/test_robomme_labels.py tests/test_swingx_policy.py tests/test_model_policy.py tests/test_memory_parity.py`

Expected: PASS with identical pinned messages/actions and no Torch/Transformers initialization from the RoboMME path.

- [ ] **Step 3: Run compile/config checks**

Run: `$ROBOMEM_TEST_PYTHON -m compileall -q src scripts integrations && git diff --check && $ROBOMEM_TEST_PYTHON scripts/run_rmbench_eval.py --dry-run`

Expected: exit 0; dry-run selects `observe_and_pickup`, Franka EE actions, GPT-6 Astra, and wrist refinement.

- [ ] **Step 4: Run the deterministic fixed-seed simulator probe**

Run: `RMBENCH_ROOT=/home/feiyang/repos/RMBench PYTHONPATH=src $RMBENCH_PYTHON scripts/run_rmbench_offline_probe.py --run-root runs/rmbench_wrist_refinement_offline --seed 100000 --query "slender white elongated object with a darker gray section and a small orange marking near one end" --spatial-hint "center-left on the table, just right of the black rectangular object with a gold design" --record "The displayed target is a slender white object with gray and orange end details."`

Expected: the correct object visibly moves with the TCP, the grasp event is `succeeded`, `object_attached=true`, and evaluator success is true. Inspect the saved global mask, wrist ROI/mask, correction, and video before proceeding. If this gate fails, stop and diagnose it before any live API call.

- [ ] **Step 5: Run one live GPT-6 seed with active monitoring**

Start the policy server and official evaluator using the documented two-process commands, a new immutable run root, and seed index `0`. Stop on budget exhaustion rather than allowing an unbounded retry loop.

Expected: official RMBench evaluator success, a bounded correction within configured limits, and no more than the configured model-call/USD budget.

- [ ] **Step 6: Update the pilot report with measured evidence**

Record repository commits, masks/pose correction, evaluator result, model calls, tokens, USD cost, simulator actions, warnings, and limitations. Label this a one-seed engineering validation, not a benchmark score.

- [ ] **Step 7: Commit documentation only**

```bash
git add docs/RMBENCH_INITIAL_PILOT.md
git commit -m "docs: report wrist-refined RMBench grasp pilot"
```
