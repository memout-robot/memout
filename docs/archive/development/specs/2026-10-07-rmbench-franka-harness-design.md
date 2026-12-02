# RMBench Dual-Franka Harness Adaptation Design

## 1. Goal

Port the existing training-free RoboMME agent and memory harness to RMBench while
preserving the model-facing memory method. The first supported embodiment is RMBench's
dual-Franka configuration. Benchmark-specific code may translate observations and execute
generic skills, but it must not contain task solutions or expose simulator-private state to
the agent.

The adaptation is successful when the same model providers, memory implementations,
memory serialization, visual-history budget, decision loop, tracing, and ablation protocol
can drive RoboMME and RMBench through different execution backends.

## 2. Current Repository Facts

- RoboMME uses a single Franka Panda with a fixed downward tool orientation and
  `pd_ee_delta_pos` control.
- The completed RoboMME evaluation path currently uses an official high-level
  `multi_choice` planner. It sends a current image, structured action history, an optional
  6-by-4 control-history contact sheet, and task-specific notes to a fresh model request at
  each decision.
- `src/robomem/envs/rmbench.py` is currently a stub.
- The local RMBench checkout recommends XPolicyLab for new policies. XPolicyLab provides
  decoded RGB observations, optional depth and camera calibration, dual-arm state, and
  joint or end-effector action chunks.
- RMBench's `franka.yml` describes `dual_franka`: two 7-DoF Franka arms and two grippers.
  It is not controller-compatible with RoboMME's single-arm environment.
- The downloaded RMBench dataset and available embodiment assets are currently ALOHA-only.
  Franka assets must be obtained and validated before simulator work begins. The method is
  training-free, so Franka demonstration datasets are not required for the first milestone.
- The current RMBench checkout schedules ten task entries, despite earlier paper-facing
  descriptions referring to nine. Experiments must record the RMBench commit and enumerate
  the exact evaluated tasks instead of reporting only a task count.

## 3. Scope

### In scope

- A benchmark-independent skill request/result contract.
- A dual-Franka RMBench observation and execution adapter.
- RGB-D object grounding using only policy-visible observations and calibration.
- A fixed model-facing memory interface shared with RoboMME.
- Thin XPolicyLab integration with all method logic remaining in this repository.
- Task-specific prompt notes that clarify goals without encoding trajectories.
- Closed-loop skill verification, structured failure results, tracing, resumable runs, and
  model/time/cost accounting.
- Paired no-memory, symbolic-memory, and symbolic-plus-visual-memory conditions.
- Later ALOHA execution support as a portability and official-setting check.

### Out of scope for the first implementation cycle

- Training or fine-tuning a VLA.
- Matching the RMBench leaderboard before the dual-Franka path is validated.
- Real-robot deployment.
- Cross-episode semantic-memory learning.
- Simulator actor handles, ground-truth object poses, ground-truth segmentation, task stage
  variables, success flags, or seed-specific coordinates as agent inputs.
- Task-named skills such as `solve_swap_blocks` or hard-coded task trajectories.

## 4. Method-Fidelity Contract

The action interface may vary across embodiments. The memory interface, representation,
serialization, budget, and ablation protocol must remain fixed across benchmarks.

### Preserved exactly

- Each decision is a fresh API request. No condition depends on hidden chat-session state.
- The same GPT-6 and OpenRouter/Opus model providers, reasoning options, token limits,
  request cache, and cost accounting are available.
- Model inputs have stable sections: system prompt, task instruction, current observation,
  current robot state, immediate previous outcome, memory payload, and action schema.
- Model outputs are validated JSON.
- Task-specific notes are allowed and are versioned in the run artifacts.
- Every model-visible image and memory text payload is saved exactly as sent.
- Every action, skill result, latency, token count, cost, frame, video, and terminal outcome
  is written to a resumable run directory.
- Matched ablations use identical task seeds, model configuration, task prompt, current
  observation renderer, perception backend, and skill executor.

### Preserved semantically

- RoboMME's task-provided demonstration contact sheet remains task context. RMBench does
  not provide an expert demonstration at inference, so earlier observations from the same
  episode enter the ordinary memory payload instead of a demonstration slot.
- RoboMME's official high-level choices become a fixed, benchmark-independent skill
  vocabulary because RMBench does not provide an equivalent public oracle planner.
- Pixel selection is not part of the memory method. RMBench actions identify semantic
  objects and parts; the perception backend grounds them into masks and 3D poses.
- RoboMME single-arm state becomes explicit dual-arm state. Arm selection is an execution
  parameter, not task memory.

### Prohibited leakage

- An adapter must not branch on a task name to execute a solution.
- A skill backend must not read an RMBench actor pose, object identity, private stage
  counter, or success predicate to select or parameterize an action.
- Only the official evaluator may read benchmark success state to terminate and score an
  episode. That result is logged after the policy decision path; it is not model context.
- A perception or executor component must not inject historical information outside the
  `MemoryPayload` slot.
- Immediate feedback contains only the last completed skill result. It is replaced at the
  next decision rather than accumulated as a second history channel.

## 5. Architecture

```text
RMBench evaluator / XPolicyLab
        |
        | current public observation
        v
Thin XPolicyLab shim
        |
        v
RMBenchObservationAdapter ----> canonical Observation
        |                              |
        |                              +--> shared MemoryStore.write/read
        |                              |
        v                              v
Current-view renderer          frozen MemoryPayload renderer
        |                              |
        +--------------+---------------+
                       v
              shared model decision loop
                       |
                       v
                  SkillRequest
                       |
             semantic target grounding
                       |
             dual-Franka skill executor
                       |
          short end-effector action chunks
                       |
                public observations
                       |
              SkillResult + verifier
                       |
             trace and memory event update
```

The method implementation lives in `agentic-robo-mem`. The XPolicyLab adapter is a thin
shim that implements `update_obs`, `get_action`, `reset`, `prepare_case`, and `trial_end`.
It does not own prompts, memory, perception policy, task logic, or experiment state.

The source of truth for the shim lives under this repository's `integrations/` directory.
A path-aware setup command installs or links it into a user-specified RMBench checkout via
`RMBENCH_ROOT`; no workstation or cluster path is committed.

## 6. Canonical Interfaces

### Observation

The existing `Observation` remains backward compatible. RMBench adds a typed multi-view
extension containing:

- named RGB views (`head`, `left_wrist`, `right_wrist`, and optional `third_view`);
- corresponding depth maps when available;
- camera intrinsic and extrinsic matrices supplied through the public observation;
- left and right end-effector poses, gripper states, and optional joint state;
- task instruction, episode ID, decision index, and simulator step index.

Memory implementations consume the canonical observation and remain unaware of XPolicyLab
field names.

### Skill request

```json
{
  "skill": "grasp",
  "arm": "auto",
  "target": {
    "query": "green block",
    "part": "body",
    "spatial_hint": "leftmost"
  },
  "parameters": {},
  "constraints": {
    "approach": "top",
    "keep_upright": true
  }
}
```

The initial vocabulary is:

```text
observe, reach, grasp, lift, transport, place, release,
move_relative, rotate, push, pull, press, insert, wait, done
```

`arm` is `left`, `right`, `both`, or `auto`. `auto` uses reachability, collision status,
current grasp state, and path cost; it never uses a task-name lookup.

### Skill result

```json
{
  "status": "failed",
  "skill": "grasp",
  "arm": "right",
  "observed_effects": {
    "object_attached": false,
    "target_pose_changed": true
  },
  "failure_code": "OBJECT_SLIPPED",
  "message": "Target moved but did not remain between the fingers."
}
```

Statuses are `running`, `succeeded`, `failed`, and `rejected`. Stable failure codes cover
invalid requests, ambiguous grounding, missing depth, unreachable targets, collision-only
paths, execution timeouts, failed grasps, slips, failed contact, and unverified effects.

## 7. Memory Contract and Ablations

All history reaches the model through one `MemoryPayload` slot:

```python
MemoryPayload(
    text=structured_event_history,
    images=memory_contact_sheets,
    meta=memory_metadata,
)
```

The same serializer is used for normalized RoboMME and RMBench events. Each event records
decision index, skill, arm, semantic target, parameters relevant to the model, observed
outcome, and any agent-authored memory record. Benchmark-native action dictionaries and
simulator-private values are not serialized.

The visual representation preserves the current RoboMME control-history method: up to 24
uniformly sampled, time-ordered RGB frames rendered as a 6-by-4 contact sheet. Sampling,
ordering, labels, image dimensions, and maximum sheet count are configuration shared by all
benchmarks. Multi-view RMBench frames are first rendered by the fixed current-observation
renderer; the memory system samples those rendered frames rather than receiving extra raw
views.

Three conditions are explicit:

| Condition | Historical event text | Historical images | Current observation |
| --- | --- | --- | --- |
| `no_memory` | no | no | yes |
| `symbolic_memory` | yes | no | yes |
| `symbolic_visual_memory` | yes | yes | yes |

The existing RoboMME `control-history=none` condition corresponds to
`symbolic_memory`, not true `no_memory`, because it retains structured action history. The
new names prevent that distinction from being obscured in reports.

## 8. Perception and Grounding

The model selects a semantic target and optional part/spatial qualifier. It is not required
to emit pixels. A shared grounder resolves the request using only public RGB-D observations:

1. Grounding DINO proposes boxes for the semantic query.
2. SAM 2 refines the selected proposal into a mask.
3. Depth and public calibration lift masked pixels into the robot/world frame.
4. Robust statistics estimate position, dimensions, support surface, and uncertainty.
5. PCA or template-free geometric fitting supplies simple orientation estimates for blocks.
6. Tasks requiring keyed 6D alignment, such as T-block placement and battery insertion,
   activate a later `PoseEstimator` backend. The first candidate is masked RGB-D geometric
   fitting; a CAD-based estimator is admissible only if its object models are declared
   policy inputs available equally to every evaluated method.

The first milestone uses top-down tabletop objects and requires only centroid, surface
height, extents, and reachability. If grounding is ambiguous, the skill is rejected with
candidate summaries and the agent may issue `observe` or refine its semantic query.

No actor segmentation or mesh segmentation from RMBench is enabled in evaluation configs.

## 9. Dual-Franka Execution

The first backend uses RMBench `dual_franka` with end-effector-pose actions and depth
enabled. Motion generation is separated into:

- free-space motion: collision-aware planner supplied by the RoboTwin/RMBench stack;
- gripper actuation: embodiment-specific normalized gripper commands;
- contact skills: short parameterized state machines with intermediate observations;
- verification: observable geometric and gripper effects, not evaluator success flags.

A grasp is decomposed into pre-grasp, approach, close, lift, and attachment verification.
A place is decomposed into safe-height transport, descent, release, retreat, and target-region
verification. Press and insert use small guarded increments and stop on verified effect,
timeout, or loss of valid geometry.

Only short action chunks are returned to XPolicyLab. The policy receives fresh observations
between chunks, allowing collision, slip, and stale-grounding checks without invoking the
language model at control frequency. The model is called at skill boundaries or after a
skill failure.

## 10. Task Coverage

The current checkout contains ten scheduled tasks. They are introduced by required
execution capability rather than by writing ten policies:

1. `observe_and_pickup`: observe, ground, grasp, lift; validates early visual memory.
2. `place_block_mat`: grasp, transport, place; validates original-location memory.
3. `rearrange_blocks` and `put_back_block`: place plus press; validates staged state.
4. `swap_blocks`: repeated transport through a free temporary region.
5. `swap_T`: dual-arm coordination and orientation-aware placement.
6. `press_button`: counted press events and confirmation.
7. `blocks_ranking_try`: repeated swaps, ordering state, and confirmation.
8. `cover_blocks`: containment/visibility changes and ordered uncovering.
9. `battery_try`: keyed pose estimation and constrained insertion.

Task-specific prompts may state the intended task semantics, coordinate conventions, and
valid stopping condition. They may not prescribe exact coordinates, arm trajectories, or a
seed-specific action sequence.

## 11. Runtime State Machine

At reset, the policy clears episode-local state, initializes the selected memory store, and
records the task and seed. Each policy cycle then:

1. normalizes and saves the current public observation;
2. completes or verifies any active skill chunk;
3. emits the next queued low-level action chunk if the skill is still running;
4. at a decision boundary, writes the normalized observation and completed event to memory;
5. renders and saves the exact current-observation and memory inputs;
6. calls the configured model once and validates its JSON skill request;
7. grounds the target and checks skill preconditions;
8. initializes the skill state machine and emits its first short action chunk;
9. records all transitions in the append-only trace;
10. on official episode termination, records evaluator success only in the final summary.

Malformed model output is retried once with a schema-only correction prompt. Grounding and
planning failures return structured results to the next ordinary decision. Simulator or
renderer failures before the first action do not consume an experimental episode; repeated
environment failures abort the job with a resumable manifest.

## 12. Artifacts and Reproducibility

Each episode directory contains:

```text
config.snapshot.yaml
prompt_version.json
summary.json
trace.jsonl
requests/decision_NNN.json
responses/decision_NNN.json
current/decision_NNN.png
memory/decision_NNN.txt
memory/decision_NNN_sheet_00.png
grounding/decision_NNN.json
skills/skill_NNN.jsonl
video/episode.mp4
```

The summary records repository commits for both projects, task, seed, embodiment, action
type, memory condition, model/provider/reasoning configuration, decision and control-step
counts, token usage, cost, wall time, retry counts, and official outcome.

Secrets remain in `~/.config/robomem/env`. Workstation and cluster paths are supplied through
`RMBENCH_ROOT`, `ROBOMEM_RUN_ROOT`, and optional model/perception checkpoint variables. No
absolute repository or dataset path is committed.

## 13. Phased Delivery

### Phase 0: environment gate

- Acquire the missing Franka embodiment assets.
- Add a non-destructive dual-Franka evaluation config with RGB, depth, camera calibration,
  end-effector state, and third-view video.
- Confirm reset, render, dual-arm state, a bounded Cartesian move, and safe return-to-home.
- Record Vulkan/CuRobo versions and a workstation/cluster environment report.

This phase may reveal that the published Franka asset or planner support is incomplete. If
so, the architecture remains unchanged, and ALOHA becomes the temporary execution backend
while Franka support is repaired separately.

### Phase 1: contracts and official protocol shim

- Add canonical multi-view observations, skill requests/results, failure codes, and memory
  events.
- Add the thin XPolicyLab policy shim and path-independent setup/launch commands.
- Add request/response validation and artifact layout without implementing task skills.

### Phase 2: first closed-loop skill path

- Implement RGB-D grounding, dual-arm reachability selection, top-down grasp, lift, release,
  and verification.
- Run `observe_and_pickup` as the first end-to-end task.
- Verify that the exact model-visible memory payload is saved and that no private state
  crosses the adapter boundary.

### Phase 3: shared harness parity

- Connect the existing model providers, caching, prompt notes, memory modes, contact-sheet
  renderer, traces, cost accounting, retry behavior, and resumable manifests.
- Produce matched `no_memory`, `symbolic_memory`, and `symbolic_visual_memory` runs on the
  first task before expanding task coverage.

### Phase 4: reusable skill coverage

- Add place/transport, press, rotate, guarded contact, and constrained insertion in that
  order.
- Expand through the task groups in Section 10. New task support must normally be a prompt
  note plus composition of existing skills. A new low-level skill requires a separate
  generality justification and tests on more than one applicable scene.

### Phase 5: evaluation and portability

- Run fixed-seed pilot evaluations before full sweeps.
- Report failures as reasoning, memory, grounding, planning, dynamics, verification, or
  infrastructure failures.
- Add an ALOHA execution backend without changing the agent or memory layers.
- Use ALOHA results for direct comparison with official RMBench results; report dual-Franka
  results as a separate embodiment setting.

## 14. Verification Strategy

No tests or simulator runs are part of writing this design. During implementation, each
phase has its own evidence gate:

- contract tests validate JSON schemas, arm conventions, failure codes, and rejection of
  task-named skills;
- memory parity tests feed identical normalized events from both benchmarks and assert
  identical text and contact-sheet structure;
- ablation-isolation tests assert that prompt requests differ only in `MemoryPayload`;
- observation tests validate RGB order, depth units, intrinsics/extrinsics, and pose
  conventions against saved fixtures;
- executor tests use synthetic geometry before simulator smoke tests;
- privilege audits instrument adapter access and ensure actor poses and task-stage fields do
  not enter prompts, memory, grounding, or skill parameters;
- integration tests exercise XPolicyLab reset/update/get-action lifecycle and resumability;
- simulator gates progress from bounded motion to one grasp, one complete seed, a small
  fixed-seed pilot, and only then a multi-task sweep.

## 15. Acceptance Criteria

The first implementation cycle is complete when:

1. A clean workstation or cluster checkout can locate RMBench through configuration rather
   than hard-coded paths and install the thin XPolicyLab shim.
2. The dual-Franka environment exposes public RGB-D observations and executes bounded
   end-effector chunks without accessing task actors in policy code.
3. `observe_and_pickup` completes the entire agent-grounder-skill-verifier loop on a fixed
   pilot set, with every model-visible input and output saved.
4. RoboMME and RMBench use the same memory renderer and event schema, and parity tests show
   identical serialization for identical normalized histories.
5. The three memory conditions are distinguishable only by the explicit memory payload.
6. A privilege audit finds no simulator-private state in model requests, memory artifacts,
   grounding results, or skill parameters.
7. The run can be interrupted and resumed without rerunning completed episodes.
8. A failure report classifies unsuccessful episodes by subsystem rather than collapsing all
   failures into policy failure.

Full ten-task performance and the ALOHA portability result are subsequent milestones, not
requirements for declaring the initial adapter path operational.
