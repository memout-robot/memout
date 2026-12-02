# RoboMME generated controller development protocol

## Intent and authorization

The user authorized iterative implementation and development testing on RoboMME,
with a mandatory pause before formal evaluation. Work lives on
`feat/robomme-code-controller`, based on `e4630eb`. Existing runners are preserved.
The user explicitly requested development to proceed without intermediate approvals.

## Protocol

GPT-6 Astra receives the official goal variants, a 24-frame demonstration contact
sheet when present, the initial front image, public robot state and numerical API
documentation. It generates `controller.py` with `main(robot, memory)`. Each run
freezes this program before motion; its hash, prompt, response and usage are saved.
There are no model calls during program execution. Syntax/API failures and execution
feedback may inform a subsequent **development** attempt, all retained separately.
The implementing agent changes only generic harness/API documentation and plumbing;
it does not supply a hand-written task policy or repair Astra's task code by hand.

Development uses the official `val` split, episodes 0 and 1 initially. The CLI accepts
only `train` and `val`. Formal testing is deliberately unavailable until the user
authorizes it and a protocol is frozen. Val performance is development evidence,
not a held-out success-rate claim. Costs include failed attempts and generation.

## Public backend

Use `BenchmarkEnvBuilder(action_space='ee_pose')`: the official wrapper performs
numerical IK and one control step, without invoking the multi-choice oracle policy.
Expose only front/wrist RGB-D, camera intrinsics and world-to-camera extrinsics,
measured joints, measured TCP position/RPY, finger positions and local step count.
Explicitly exclude segmentation, actor identities/poses, oracle subgoals, rewards,
success flags and evaluator state. Goals are read once at reset. The backend may
stop an ended episode, but does not return the success/failure reason to the program.

The numerical operations are `observe()`, `step_pose(position,rpy,gripper)` and
`move_pose(position,rpy=None,gripper=1,max_steps=80,tolerance=0.006)`.
`move_pose` implements generic bounded Cartesian interpolation and measured arrival
checking. It does not detect objects, choose grasps, generate task stages or count
task repetitions. Geometry helpers perform only calibrated ray/depth arithmetic.
No grasp/place/task-level skills are exposed. Robot-specific frames and limits are
documented; RGB-D surface points must not be represented as object-center ground truth.

## Execution isolation

Run the generated controller in a separate CPU Python process under bubblewrap.
Bind only system/standard Python libraries, NumPy/OpenCV, a read-only controller/input
directory and a writable scratch directory. Unshare network and other namespaces;
clear environment variables. Hide repository source, simulator source, datasets,
credentials and other episodes. Communicate via a line-oriented JSON pipe with an
allowlist of numerical operations. All validation remains in the parent robot
service. Refuse operation if isolation cannot be established. Enforce deadlines,
step/call budgets, finite numeric targets and joint/workspace constraints.

## Evidence and limitations

Save controller source/hash, complete model messages/response, public observation
snapshots, numerical action trace, errors, continuous control video, split/seed,
generation/execution timing and usage. The contact sheet uses the existing renderer.
Code can maintain in-episode Python state, which is an explicit external memory.

Removing the oracle and removing online model feedback are two changes; this is a
combined generated-control condition, not an isolated causal test of code syntax.
Raw RGB-D and calibration access must be disclosed beside the existing baseline.
Control-history-frame ablation is not identified when there is only one initial
model call; do not label the new condition with the old history-ablation names.

## Development exit

Verify isolation and API contracts offline, then run Astra-generated controllers on
simple pick/place/counting and a video-memory task on val. Inspect failure traces
and improve generic documentation/backend only. Report successes and unresolved
failures, freeze a candidate commit, and stop before formal testing.
