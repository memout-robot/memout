# RMBench Dual-Franka Initial Pilot

Date: 2026-10-08
Implementation branch: `feat/rmbench-franka-harness`

## Outcome

The workstation can run RMBench's dual-Franka simulation, public RGB-D perception,
and the AgenticRoboMem closed-loop harness. The earlier dependency/asset blocker is
resolved. A fixed-seed `observe_and_pickup` diagnostic now reaches both a successful
canonical grasp event and RMBench evaluator success with an offline, deterministic
three-decision policy and no API calls. A separately monitored live GPT-6 Astra run
on the same seed also reaches RMBench evaluator success.

The subsequent all-task branch also reaches an official fixed-seed success on
`place_block_mat`. Its `cover_blocks` work remains diagnostic: the best monitored
rollout covered all three blocks and removed and parked the red cover, but no rollout
completed the full evaluator task. The placement evidence is reported separately
below so partial execution is not confused with a benchmark success.

This is an implementation pilot, not a benchmark score. It covers one seed and one
task. The offline diagnostic hard-codes semantic decisions to isolate the simulator,
perception, skill, and memory plumbing; the live run validates their model-facing
composition once, but is not a reliability estimate.

## Pinned checkouts and environment

- Agentic harness implementation commit used by the live run: `7344b24`
- RMBench: `7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7`
- XPolicyLab: `fa431ecd893ee706883e64fe5fe1464ec8cd928d`
- Environment: `/home/feiyang/miniforge3/envs/RMBench`
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Torch: 2.7.1+cu128; CUDA runtime reported by Torch: 12.8
- SAPIEN: 3.0.0b1; MPLib: 0.2.1; cuRobo: 0.7.8
- Open3D: 0.18.0; Transformers: 4.57.6; torchvision: 0.22.1+cu128

The XPolicyLab installation is a relative managed symlink whose resolved target is:

```text
/home/feiyang/repos/agentic-robo-mem/integrations/xpolicylab/AgenticRoboMem
```

## Resolved integration failures

### Franka embodiment composition

`embodiment: [franka-panda]` tells RMBench to load one dual-arm URDF. Franka Panda
is a single-arm asset, which led the environment to look for nonexistent left/right
cuRobo configs. The isolated task config now uses the official composition form:

```yaml
embodiment: [franka-panda, franka-panda, 0.8]
```

The upstream `demo_clean.yml` remains untouched.

### Public observation normalization

SAPIEN 3 publishes camera extrinsics as a 3x4 `[R|t]` matrix in this path. The
normalizer previously required 4x4 and rejected valid observations. It now pads the
homogeneous row explicitly and keeps the world-to-camera convention recorded.

Robot actions now use the public `ee_pose` action coordinate when present. The raw
TCP pose is retained as observation data but is not silently reused as an EE action.

### Same-category instance grounding

On seed 100000, the task target is a slim light-gray stapler among multiple
staplers. A category-only query at the previous threshold selected the wrong blue
instance. The adapter now:

- retains lower-confidence proposals with `box_threshold: 0.15`;
- accepts semantic, resolution-independent region hints such as `lower-left`;
- tells the high-level policy to remember appearance and instance location, not
  merely the category name;
- uses a predicted public world position for post-motion re-identification instead
  of reusing a stale image-region hint.

No model emits pixels or actor IDs. Grounding remains Grounding DINO + SAM2 + public
depth/calibration.

### RGB-D grasp geometry

SAM2 sometimes included a large patch of the supporting table. Geometry estimation
now removes a dominant low horizontal plane only when it occupies most mask points,
has a large planar footprint, and expands well beyond the upper object points on
both XY axes. Planar centroids use the cleaned silhouette bounds rather than a
view-density-biased surface median.

The grasp pose uses the target's public RGB-D principal axis, the RMBench Franka
top-down orientation, a small generic tilt, and a configurable tool-contact offset.
These are embodiment parameters, not task waypoints.

### Wrist refinement and target visibility

The first wrist-refinement attempt projected the locked 3-D uncertainty volume into
almost the entire 320x240 wrist image. SAM2 then returned the table and arm as one
component. The accepted path now:

- caps the local ROI rather than allowing near-camera uncertainty to become a
  full-frame prompt;
- gives SAM2 the projected target point together with the local box;
- intersects the SAM proposal with public RGB-D points consistent with the locked
  target's world position and height before accepting geometry;
- makes one bounded, calibration-derived view-alignment move at pre-grasp so the
  target appears beside the wrist gripper rather than behind it; and
- returns to the locked grasp plan after refinement, so the observation offset does
  not become a task-specific grasp waypoint.

The alignment target is a normalized wrist-image anchor mirrored across the two
arms. It is an RMBench camera/embodiment setting, not an object coordinate. The
successful run used a 10 cm maximum observation translation, followed by a bounded
local correction of about 1.2 cm and 3.3 degrees.

### Gripper dynamics

One close command supplied too few simulator physics steps: the lift began before
the fingers physically settled. Closing is now held for 40 bounded control steps,
split into chunks of at most eight. The final execution parameters are explicit in
`configs/rmbench/agentic_policy.yaml`.

The earlier final approach also closed with 2 cm of clearance still remaining. For
the RMBench Franka profile the close pose now uses zero residual approach clearance;
the 12 cm tool-contact offset still keeps the end-effector body above the object.
This was the physical cause of the otherwise-correct white-pen grasp missing.

## Simulator evidence

### Dual-arm motion smoke

Artifact:

```text
runs/rmbench_franka_motion_smoke/seed_100000/summary.json
```

Both arms moved +2 cm in Z and returned. End-effector position errors were
0.99-1.22 mm. The idle-arm motion was at most 0.039 mm, and no task failure flag was
raised.

The harness creates bounded Cartesian EE commands; each command is executed by
RMBench's official `take_action(..., action_type="ee")` path, which invokes the
installed motion-planning stack. The local interpolation layer itself does not
claim independent collision awareness.

### Fixed-seed closed-loop diagnostic

Clean wrist-refined artifact:

```text
runs/rmbench_wrist_refinement_offline/seed_100000_20261008-152416--0400/
```

The repository now includes a public-observation-only reproduction driver. From
the AgenticRoboMem checkout, run:

```bash
RMBENCH_ROOT=/path/to/RMBench \
PYTHONPATH=src \
/path/to/rmbench-env/bin/python scripts/run_rmbench_offline_probe.py \
  --run-root runs/rmbench_offline_probe \
  --seed 100000 \
  --query "white pen" \
  --spatial-hint "center-left on the table, just right of the black rectangular object with a gold design" \
  --record "The displayed target is a slender white object with gray and orange end details."
```

Replace `/path/to/rmbench-env/bin/python` with the Python executable from the installed
RMBench environment. Each invocation creates a timestamped directory containing a
task-config and resolved-policy hashes/snapshots, repository commits and dirty
status, a local adapter source-tree digest, exact semantic inputs, runtime trace,
public initial/post-lift grounding geometry, canonical events, and
`probe_result.json`.

The offline policy issued `observe`, `grasp`, and `done`. The run emitted 56
simulator actions, made three high-level decisions plus one schema-constrained
semantic confirmation, used zero API tokens, and cost USD 0.00. The grasp event is
`succeeded` with `object_attached=true`, and RMBench's evaluator also reports
success. Public post-lift tracking found the candidate 3.36 cm from the position
predicted by TCP motion; the measured target and TCP vertical motions were 5.72 cm
and 5.23 cm, respectively.

The final local correction artifact records a 1.24 cm translation and a 3.30 degree
yaw adjustment. All global masks, the pre-grasp alignment, fresh confirmation
images, wrist ROI/mask/geometry, correction, canonical events, and summary are
preserved under the run directory.

### Monitored live GPT-6 validation

Policy artifact:

```text
runs/rmbench_live_gpt6_wrist_memoryfix_20261008/observe_and_pickup/100000/
```

Official evaluator video and result:

```text
/home/feiyang/repos/RMBench/eval_result/observe_and_pickup/AgenticRoboMem/
  agentic_robomem_d36764d6c95c/default/2026-10-08_15-39-31_481486/
```

GPT-6 Astra first described the shelf target as a slender white pen-like object with
tan/orange and dark-gray end details. Its first coarse `observe` request was
ambiguous to Grounding DINO, after which it supplied the more precise semantic hint
`top-center, the single object on the raised wooden shelf`. It then requested a
top-down grasp of the matching table object.

The pre-grasp identity gate compares the same visual-memory contact sheet seen by
the high-level policy with an enlarged crop of the globally locked current
candidate. The head and wrist views remain separate context images. This fixed the
earlier false rejection caused by comparing a tiny 21x36 crop against an occluded
wrist view. The gate confirmed the match, and the local wrist RGB-D stage applied a
1.22 cm translation and 3.35 degree yaw correction before approach and close.

RMBench reports `1/1` success for seed 100000. The runtime emitted 55 bounded
actions and made four model calls, including the restricted identity-confirmation
call. Usage was 24,653 input tokens and 415 output tokens, with 41.41 seconds of
recorded model latency and USD 0.31276 total API cost. The evaluator terminated the
episode immediately on success, before a separate high-level `done` decision or
post-lift canonical grasp verification was needed. The complete evaluator video is
`episode0.mp4` (115,833 bytes).

SAPIEN repeatedly logs OIDN CUDA `invalid handle` warnings on this workstation, but
Vulkan rendering, RGB/depth capture, planning, and control complete. The warnings
are currently non-blocking.

## Placement-family expansion

Date: 2026-10-09

Implementation branch: `feat/rmbench-all-tasks`

Implementation base before the placement changes: `723be6f`

This phase added benchmark-independent transport/place execution, surface/part/free-
region destination grounding, segmented Cartesian transit, purpose-specific wrist
refinement, containment verification, and task-level semantic notes. The model still
chooses semantic targets and skills; calibrated public RGB-D code supplies geometry,
and neither the task notes nor model responses contain world coordinates or private
simulator state.

### Official `place_block_mat` seed

Artifact:

```text
runs/rmbench_task8_ordinal_bound_20261008/
  rmbench_task8_place_no_expert_diagnostic/
```

Seed 100000 reached official evaluator success (`1/1`). The policy issued 17
successful skills and 810 bounded simulator actions across 24 model calls. Usage was
218,521 input tokens and 1,620 output tokens, with 206.55 seconds of recorded model
latency and USD 2.789055 total API cost. This is one engineering seed, not a task
success-rate estimate.

### `cover_blocks` diagnostic boundary

No `cover_blocks` run reached an official evaluator success, so none is reported as
one. Seven monitored diagnostic attempts cost USD 10.098804 in total. The most
informative artifacts are:

```text
runs/rmbench_task8_cover_handle_fallback_official_20261008/
runs/rmbench_task8_cover_rebaseline_official_20261009/
```

The handle-fallback run completed all three covering operations and then grasped,
transported, and placed the red cover onto central free tabletop. It stopped while
trying to reacquire the green cover. The final rebaseline run completed the first two
cover placements but failed to establish a robust grasp on the third lid; it was
stopped after the bounded diagnostic retries rather than being allowed to loop.

These runs isolated four generic execution faults and corresponding fixes:

1. Long transit was incorrectly judged against a single motion chunk. Transit now
   replans through bounded Cartesian segments while preserving the same destination.
2. A failed grasp left a stale active track that could be reused by a later request.
   `OBJECT_SLIPPED` and other failed-grasp retreats now invalidate that arm's track.
3. Raised lid handles can have a dense top estimate collapsed onto the centroid.
   The grasp anchor now applies a bounded extent-derived fallback only in that
   degenerate geometry case.
4. A lid clipped by the wrist-image boundary could be aligned using a biased projected
   centroid and then refined against stale pre-alignment geometry. Boundary-touching
   masks now use their observed image center for the bounded view alignment, and the
   runtime regrounds from the active wrist RGB-D before the final correction.

A submission-time safety review then found four additional fail-open paths. The
reviewed implementation now (a) reuses a transport destination only when its
semantic instance qualifier is compatible, (b) rejects a place request that conflicts
with the latest successful transport, (c) applies the configured total translation
and yaw limits to both rebaselining and the final refined geometry relative to the
original lock, so two individually valid corrections cannot exceed the cumulative
bound, and
(d) propagates an out-of-bounds place observation instead of replacing it with a
successful zero correction. Successful-grasp retreat also preserves the grasp
orientation, so the measured world-frame TCP-to-object offset remains valid for the
subsequent transport/place transaction.

The remaining blocker is not high-level cover-order understanding. It is robust
pregrasp localization of the third lid when the RMBench wrist camera sees it at the
image edge behind the robot head. Depending on the view, the public perception gate
returns `OBJECT_SLIPPED`, `LOCAL_REFINEMENT_AMBIGUOUS`, or
`LOCAL_CORRECTION_OUT_OF_BOUNDS`. The placement-family gate therefore remains open;
Phase C results must not imply that `cover_blocks` has passed.

### Verification commands

The official runs were launched from this worktree with the following command shape
(the two YAML files differ only in task/name and the recorded placement parameters):

```bash
AGENTIC_ROBO_MEM_ROOT=/home/feiyang/repos/agentic-robo-mem/.worktrees/rmbench-all-tasks \
PYTHONPATH=/home/feiyang/repos/agentic-robo-mem/.worktrees/rmbench-all-tasks/src \
/home/feiyang/miniforge3/envs/RMBench/bin/python -u scripts/run_rmbench_sweep.py \
  --config runs/task8_place_no_expert_diagnostic.yaml \
  --rmbench-root /home/feiyang/repos/RMBench \
  --run-root runs/rmbench_task8_ordinal_bound_20261008
```

For `cover_blocks`, substitute `runs/task8_cover_no_expert_diagnostic.yaml` and
the selected diagnostic run root. Each evaluator artifact contains the effective
`task_config.yml` and `manifest.json`; the latter records `expert_check: false`, so
the `no_expert_diagnostic` name is literal rather than an undocumented evaluator
mode. The successful place manifest records base commit
`723be6f90e4fa12c70fb60a3e9025dfd024a545a`, RMBench commit
`7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7`, and configuration hashes. The branch
had uncommitted placement changes during that rollout and the old manifest did not
persist their source-tree digest; therefore that artifact is valid outcome evidence
but is not bit-for-bit source reproducible. The commit containing this report is the
first reviewable source snapshot after those diagnostics.

The current placement implementation was checked with:

```bash
PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q
git diff --check
```

The latest full unit-test run reported 414 passing tests. A fresh verification is
required after documentation changes and before the branch is merged.

## Privacy boundary

Formal model requests, memory inputs, grounding, and skill execution use only the
XPolicyLab public observation: RGB, depth, calibration, robot state, and language.
Actor IDs, private task stages, ground-truth object poses, and evaluator state are
not provided to the policy or memory harness.

During root-cause diagnosis only, temporary scripts inspected the evaluator's
target actor after the rollout to distinguish a physical failure from a public
perception failure. Those values never entered a model request or control decision,
and the temporary scripts have been removed. Accordingly, the diagnostic artifacts
must not be presented as a privilege-blind benchmark result; the clean runtime path
itself remains public-observation-only.

## Remaining limitations

1. `observe_and_pickup` and `place_block_mat` each have one successful fixed seed;
   `cover_blocks` has only partial diagnostic rollouts. No result establishes
   benchmark-wide reliability.
2. One live GPT-6 seed per successful task does not establish reliability. A
   multi-seed run must still measure how often the model emits the short
   detector-facing noun phrase, appearance record, and usable semantic region hint.
3. Grounding DINO/SAM2 can still miss or confuse a grasped, occluded object. The
   successful seed used nearest-reference tracking with an 8 cm attachment
   tolerance; this setting needs multi-seed calibration and should not be interpreted
   as a benchmark-wide guarantee.
4. XPolicyLab exposes a commanded normalized gripper value, not independently
   measured finger separation. Public object/TCP motion is therefore the current
   attachment check.
5. The bounded interpolation layer relies on RMBench's execution planner and has not
   been validated across contact-rich insertion or the full task set. The monitored
   `cover_blocks` failures show that edge-occluded wrist localization is still brittle.
6. `pytorch3d` is absent, but the task config has `pointcloud: false`; this is not a
   blocker for the current RGB-D path.

## Next experiment gate

Before reporting RMBench results, run a small multi-seed `observe_and_pickup` pilot
and report confidence intervals rather than treating the successful engineering
seed as a score. Preserve exact model requests, public grounding artifacts,
canonical events, environment outcomes, token usage, latency, and cost. Only after
that passes should benchmark-wide scores be reported. Transport/place now have one
official placement seed, but `cover_blocks` must reach a clean official success before
the placement family is considered validated or Phase C evidence is interpreted as
an end-to-end all-task result.
