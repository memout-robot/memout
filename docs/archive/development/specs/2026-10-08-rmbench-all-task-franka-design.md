# RMBench All-Task Dual-Franka Adaptation Design

Date: 2026-10-08

Status: approved in conversation; awaiting written-spec review

Related design: `docs/superpowers/specs/2026-10-07-rmbench-franka-harness-design.md`

## 1. Goal

Extend the public-observation RMBench adapter from `observe_and_pickup` to all ten
tasks in the checked-out RMBench task list, using the dual-Franka embodiment. The
agent must retain the existing model-facing memory method and choose generic robot
skills at semantic boundaries. Perception and execution may adapt to the robot and
simulator, but they must not encode task solutions or consume benchmark-private state.

The final experiment uses one fixed seed per task and three independent repetitions,
for 30 official evaluator episodes. The target is 30/30 success. Any failure remains
in the reported result and is repaired only through benchmark-independent perception,
execution, verification, or correct task semantics—not through oracle state or
seed-specific trajectories.

## 2. Scope

### In scope

- All ten tasks listed by the current RMBench checkout:
  `battery_try`, `blocks_ranking_try`, `cover_blocks`,
  `observe_and_pickup`, `place_block_mat`, `press_button`,
  `put_back_block`, `rearrange_blocks`, `swap_T`, and `swap_blocks`.
- The RMBench dual-Franka end-effector action path.
- Benchmark-independent manipulation skill state machines.
- Public head and wrist RGB-D grounding, target tracking, local refinement, and
  observable-effect verification.
- Semantic task notes that describe correct task meaning without prescribing poses,
  trajectories, or seed-specific action sequences.
- Reproducible fixed-seed, repeated evaluation with separate artifacts per repetition.
- Continuous regression and isolation gates for the existing RoboMME implementation.

### Deferred

- ALOHA execution support.
- Training or fine-tuning a VLA.
- Direct comparison with RMBench's ALOHA leaderboard numbers.
- Force/torque control that is not exposed by the public policy interface.
- General mobile manipulation or non-tabletop embodiments.

## 3. Design Principles

1. **Skills are not RMBench tasks.** No executor API or class may be named after an
   RMBench task or branch on a task name to choose motor behavior.
2. **Memory has one explicit channel.** Historical task facts enter the model only
   through `MemoryPayload`; execution state cannot become a hidden semantic memory.
3. **Geometry comes from public observations.** The policy path may use public RGB,
   depth, calibration, and robot state, but not actor handles, actor poses, privileged
   segmentation, task stages, reward, or success predicates.
4. **The model decides at skill boundaries.** GPT selects semantic targets, constraints,
   task progress, and the next skill. A deterministic controller owns bounded motor
   chunks and may observe between chunks without calling the model at control frequency.
5. **Verification is observable.** A skill succeeds only when its intended geometric or
   contact effect is visible in public observations. Official evaluator success is used
   only for final scoring.
6. **Robot and benchmark concerns remain separate.** A later benchmark using Franka
   should reuse the skill executor; a later ALOHA adapter should reuse the agent,
   memory, grounding contracts, and skill state machines.

## 4. Layered Architecture

```text
Task instruction + current public observation + MemoryPayload
                              |
                              v
                    Model skill decision
                              |
                              v
                     SkillRequest contract
                              |
                +-------------+-------------+
                |                           |
                v                           v
      Semantic/region grounding      Active object track
                |                           |
                +-------------+-------------+
                              v
                 ManipulationSkillMachine
                              |
                              v
                  FrankaExecutionBackend
                              |
                              v
               short dual-arm EE action chunks
                              |
                              v
              public-observation effect verifier
                              |
                              v
              SkillResult -> canonical memory event
```

### 4.1 Benchmark-independent manipulation layer

`ManipulationSkillMachine` owns the state transitions for:

- `observe`
- `reach`
- `grasp`
- `lift`
- `transport`
- `place`
- `release`
- `move_relative`
- `rotate`
- `push`
- `pull`
- `press`
- `insert`
- `wait`
- `done`

It consumes grounded geometry, an embodiment execution interface, current public robot
state, and public observations. It does not import RMBench or inspect a task name.

### 4.2 Embodiment layer

`FrankaExecutionBackend` owns:

- dual-arm pose and gripper conventions;
- safe-height Cartesian interpolation and planner delegation;
- per-arm reachability and path-cost estimates;
- normalized gripper commands;
- workspace, increment, velocity, and step limits;
- preserving the non-commanded arm in every wire action.

Arm `auto` is resolved from public reachability, collision feasibility, current arm
occupancy, and path cost. It never uses a task lookup table.

### 4.3 Benchmark adapter layer

The RMBench/XPolicyLab adapter owns only:

- normalization of public observation fields;
- lifecycle translation (`prepare_case`, `update_obs`, `get_action`, `trial_end`);
- installation and path resolution;
- official evaluator launch and outcome collection;
- task-specific semantic prompt-note selection.

It does not own skill logic, perception policy, memory, or task progress.

## 5. Skill and Target Contracts

The existing `SkillRequest` remains JSON-compatible. Its `target` keeps the semantic
query, optional part, and spatial hint. The request gains structured, public fields only
where a generic skill needs them:

- `parameters.distance_m`: bounded translation or insertion distance;
- `parameters.angle_deg`: bounded object-relative rotation;
- `constraints.approach`: `top`, `side`, or `axis`;
- `constraints.orientation`: `keep`, `align_target`, or a semantic relation;
- `constraints.clearance_m`: bounded safe-height preference;
- `constraints.contact_axis`: semantic axis such as `down` or `into_target`;
- `constraints.release`: whether placement ends with release;
- `constraints.verification`: required observable effect class.

Numeric world coordinates, pixels, object IDs, actor names, and evaluator fields are not
accepted from task notes. Internally derived metric geometry is saved in grounding and
skill artifacts, not memory text.

Grounding distinguishes four target roles without adding benchmark task concepts:

1. `object`: a manipulable item such as a block, cover, T-shape, or battery;
2. `surface`: a visible mat, tray, or support area;
3. `region`: free space satisfying a semantic spatial constraint;
4. `part`: an actionable subpart such as a button cap, endpoint, slot, or opening.

## 6. Perception Components

### 6.1 Object and surface grounding

The existing Grounding DINO, SAM2, depth, and calibration pipeline remains the default.
It produces a mask, robust 3D centroid, top surface, extents, principal axes,
uncertainty, and source-camera metadata. Same-category ambiguity is resolved through
semantic appearance, spatial hints, and active-track proximity; unresolved ambiguity is
returned to the model as a structured failure.

### 6.2 Destination grounding

`DestinationGrounder` resolves surfaces and regions:

- visible mats, trays, covers, slots, and buttons use detector/segmenter masks;
- the support plane comes from public depth and calibration;
- obstacles are projected onto the support plane and dilated by the held object's
  footprint plus a safety margin;
- free-region queries choose a feasible patch inside the semantic region rather than a
  hard-coded coordinate;
- destination feasibility includes containment, reachability, and approach clearance.

The model chooses the semantic destination. The grounder chooses metric geometry within
that destination.

### 6.3 Generic pose-estimation plugins

Shape reasoning is expressed as reusable geometric plugins:

- `PlanarAsymmetricPoseEstimator`: estimates yaw and asymmetric branch direction from
  mask contours and RGB-D geometry, applicable to T-shapes and similar objects;
- `AxisEndpointPoseEstimator`: estimates a long axis and distinguishes visually different
  endpoints, applicable to batteries, plugs, and tools;
- `SlotFrameEstimator`: estimates an opening center, insertion axis, width, depth, and
  uncertainty from a segmented receiving geometry;
- `FreeRegionEstimator`: finds collision-clear tabletop regions for temporary placement.

Plugins are selected by requested geometric constraints and observable shape, not by
RMBench task name. If the required orientation or endpoint cannot be established, the
request fails before contact.

### 6.4 Wrist refinement

The existing active-wrist RGB-D refinement is generalized from grasp to place, press,
and insert:

- head RGB-D acquires the global target and approach pose;
- the controller moves only to a bounded pre-contact pose;
- the active wrist reacquires the target or part inside a predicted ROI;
- semantic identity confirmation prevents switching to a nearby instance;
- translation and yaw corrections are clipped by skill-specific bounds;
- missing, ambiguous, or out-of-bounds corrections stop the skill safely.

## 7. Generic Execution State Machines

### 7.1 Transport and place

`transport` requires an attached active object track for the selected arm and a grounded
destination. It lifts to a safe height, moves laterally through collision-checked chunks,
and stops at a pre-place pose. `place` performs wrist refinement, checks footprint
containment, descends, releases, retreats, and verifies that the object is supported inside
the destination and no longer follows the TCP.

The executor may retain the selected arm's active track and current geometric plan during this skill. It
may not remember why the destination was selected or infer the task's next stage.

### 7.2 Press

`press` targets a visible actionable part. It approaches along the estimated surface
normal, performs bounded incremental contact, retracts, and verifies a public visual or
geometric state change when one is observable. With no public force or joint-position
feedback, the controller may report `contact_attempted=true` but must not claim verified
contact solely from the command. One `press` request executes exactly one press and becomes
one canonical event, so the model and memory—not a hidden counter—own task-level press
counts.

### 7.3 Rotate

`rotate` changes the orientation of an attached object within collision and wrist limits.
The desired relation is semantic (`align with slot`, `match remembered orientation`, or
`flip endpoint direction`); the pose estimator converts it to a bounded quaternion target.
The post-motion wrist observation verifies the resulting orientation before another skill
can depend on it.

### 7.4 Insert

`insert` requires an attached object, an estimated object axis, and a grounded slot frame.
It aligns at a safe standoff, refines both frames with wrist RGB-D, then advances in small
guarded increments. Progress is inferred from TCP motion, visible object motion,
occlusion/containment, and residual alignment. It stops on verified insertion, geometry
loss, lack of progress, object slip, or the configured displacement/step budget.

Because public force sensing is unavailable, insertion success must remain conservative.
The official evaluator may score the final state, but it cannot feed back into the skill.

## 8. Memory and State Boundary

The executor may store only transient physical state needed to finish the active skill:

- one active object track and appearance crop per occupied arm;
- grounded source and destination geometry;
- current pre-contact/contact phase;
- bounded motion and retry budgets;
- per-arm occupancy;
- the latest public-observation verification result.

The following facts are semantic task history and must be recorded as canonical events and
recovered through `MemoryPayload`:

- which object was previously moved;
- an object's original semantic location;
- which target positions have been visited;
- the number and order of button presses;
- which covers were closed or opened and in what order;
- swap and ranking progress;
- attempted battery orientations and observed dashboard outcomes;
- whether a multi-stage instruction has advanced.

Each model decision remains a fresh API request. No experiment relies on server-side chat
session state. `no_memory`, `symbolic_memory`, and `symbolic_visual_memory` continue to
differ only in the explicit `MemoryPayload` slot.

## 9. Task Coverage by Capability

| Task | Required generic capabilities | Memory-critical fact |
| --- | --- | --- |
| `observe_and_pickup` | observe, grasp, lift | hidden target identity |
| `place_block_mat` | grasp, transport, place | original block-to-mat association |
| `put_back_block` | place, press | original mat and stage transition |
| `cover_blocks` | repeated place | cover state and color-ordered reopening |
| `press_button` | press | card-indicated counts and completed presses |
| `rearrange_blocks` | place, press | intermediate arrangement and single press |
| `swap_blocks` | place, free region, press | original tray occupancy and swap stage |
| `blocks_ranking_try` | place, free region, press | current ordering and attempts |
| `swap_T` | dual-arm grasp, rotate, aligned place | both original poses and identities |
| `battery_try` | endpoint pose, rotate, insert | attempted polarity combinations |

Task prompt notes may clarify reference frames, the meaning of the visible cards or
dashboard, ordering rules, and valid completion semantics. They may not contain metric
poses, arm trajectories, seed-specific object identities, or a hidden action sequence.

## 10. Failure Handling

All failures terminate the current skill at a safe boundary and return a stable code to
the next model decision. Additional codes cover:

- `DESTINATION_NOT_FOUND`
- `DESTINATION_TOO_SMALL`
- `NO_FREE_REGION`
- `OBJECT_NOT_ATTACHED`
- `PLACE_NOT_CONTAINED`
- `ORIENTATION_AMBIGUOUS`
- `ALIGNMENT_OUT_OF_BOUNDS`
- `INSERTION_NO_PROGRESS`
- `CONTACT_UNVERIFIED`

The runtime permits one schema-only retry for malformed model output. It does not silently
substitute a different target, task-specific action, or privileged pose. Repeated
infrastructure failures abort a resumable run without counting as policy failures;
completed official episodes are never erased or automatically rerun.

Failure reports classify each unsuccessful episode as reasoning/memory, grounding/identity,
pose estimation, motion planning, grasp/place/contact dynamics, verification, or
infrastructure. Classification evidence points to saved model requests, grounding,
skill transitions, public frames, and evaluator outcome.

## 11. Evaluation and Artifacts

The launcher accepts the official ten-task list and an explicit repetition count. A run
identity includes task, benchmark seed, and repetition index. The same benchmark seed is
used for all three repetitions of a task, while model calls and simulator processes are
fresh. Repetitions never masquerade as different seeds and never overwrite one another.

Each episode preserves:

- exact current and memory images shown to the model;
- exact structured memory text and metadata;
- model request, response, reasoning configuration, usage, latency, and cost;
- source and destination grounding masks and RGB-D geometry;
- pose-estimator and wrist-refinement diagnostics;
- every skill transition and emitted action chunk;
- canonical events and runtime state;
- official evaluator output and video;
- repository commits, configuration hashes, task, seed, and repetition.

The final aggregate reports per-task and overall success, Wilson confidence intervals,
tokens, model cost, model latency, simulator wall time, action counts, decision counts,
and failure classes.

## 12. Delivery Phases

### Phase A: portable architecture and experiment runner

- Split generic manipulation orchestration from the Franka execution backend without
  changing current grasp behavior.
- Generalize target roles and destination grounding contracts.
- Add task × seed × repetition manifests and launcher support.
- Preserve `observe_and_pickup` success and all RoboMME isolation tests.

### Phase B: transport, place, and free regions

- Implement destination grounding, held-object transport, place refinement, release, and
  containment verification.
- Validate `place_block_mat`, then `put_back_block` and `cover_blocks` as their additional
  requirements become available.

### Phase C: press and staged rearrangement

- Implement guarded press and per-event logging.
- Validate `press_button`, `rearrange_blocks`, `swap_blocks`, and
  `blocks_ranking_try`.

### Phase D: pose-aware manipulation

- Add planar-asymmetric pose estimation, attached-object rotation, and aligned placement.
- Validate `swap_T` without task-named trajectories.

### Phase E: guarded insertion

- Add endpoint and slot-frame estimation plus conservative insertion verification.
- Validate `battery_try`.

### Phase F: fixed-seed evaluation

- Run each task once as a monitored smoke test.
- Run the same seed three independent times per task.
- Diagnose and repair general failures without altering completed raw evidence.
- Produce the final 30-episode aggregate and limitations report.

## 13. Verification Strategy

Every production change follows test-first development. Verification progresses from
cheap deterministic evidence to the official simulator:

1. contract tests for request fields, target roles, bounds, and failure codes;
2. synthetic RGB-D tests for surfaces, free regions, object footprints, asymmetric
   orientation, endpoint direction, and slot frames;
3. deterministic state-machine tests for every success and safe-failure transition;
4. observation-replay tests proving no actor, stage, reward, or success field is accessed;
5. XPolicyLab lifecycle, resume, and artifact tests;
6. memory parity and ablation-isolation tests;
7. full RoboMME regression tests after each phase;
8. one simulator skill smoke test before any task-level API run;
9. one fixed-seed official task run before three repetitions;
10. the final 30-episode evaluation only after all task-family gates pass.

The simulator acceptance sequence for a new skill is: bounded motion, target acquisition,
pre-contact refinement, physical effect, public verification, one task seed, then repeated
evaluation. A failed gate stops expansion until its cause is classified.

## 14. Acceptance Criteria

The all-task dual-Franka adaptation is complete when:

1. all ten official tasks launch through the common RMBench runner without unsupported
   skill or task restrictions;
2. no policy component reads actor handles or poses, privileged segmentation, task stage,
   reward, or evaluator success when choosing or executing actions;
3. all task actions are compositions of the generic skill vocabulary;
4. the model-facing memory modes and serialization remain unchanged across RoboMME and
   RMBench;
5. every task has one monitored official-evaluator success before the repeated sweep;
6. the fixed-seed three-repetition experiment produces 30 independently preserved official
   outcomes, targeting 30/30 success;
7. any result below 30/30 is reported with artifacts and a failure classification rather
   than hidden, discarded, or replaced by a privileged workaround;
8. the complete project suite, the RoboMME regression subset, memory parity tests, and the
   privilege audit pass on the final branch;
9. the branch remains path-portable between workstation and cluster through configuration;
10. ALOHA remains deferred without introducing an interface that prevents its later
    addition as a separate execution backend.
