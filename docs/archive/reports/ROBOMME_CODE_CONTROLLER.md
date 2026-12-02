# RoboMME generated controller development

This branch implements the per-episode code condition discussed with the user.
GPT-6 Astra writes a frozen `main(robot, memory)` program. The program performs
perception and control through a numerical API, with no model calls during motion.
The user authorized development attempts and requested a stop before formal testing.

## Run a development episode

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_gpu.sbatch \
  scripts/run_code_controller_episode.py \
  --task VideoPlaceOrder --split val --episode 0 \
  --out runs/my_code_development/VideoPlaceOrder/attempt01
```

The output directory must be new. Development uses `train` or `val`.
Following the user's authorization on 2026-10-17, `test` requires `--formal`;
formal runs reject both feedback and replay before creating artifacts.

## Authorized formal evaluation

```bash
ROBOMME_ENV=/home/feiyang/repos/memprobe/external/robomme/.venv \
CUDA_VISIBLE_DEVICES=0 bash scripts/run_gpu.sbatch \
  scripts/run_code_controller_sweep.py --out runs/code_controller_formal_20261017 \
  --provider openrouter
```

The default is all 16 tasks, official test episodes 0–9, one fresh Astra generation
per episode. The prompt and control implementation are unchanged from development
checkpoint `515fdb7`. Limits remain 14,000 output tokens, 1,300 control steps and
180 seconds of controller execution. No explicit reasoning setting is requested.
There is no repair, feedback, best-of selection, replay or cross-episode skill
transfer. Every ordinary unsuccessful controller counts as a non-success.

The sweep freezes source hashes and configuration in `manifest.json`, writes
`progress.json` every 10 seconds, saves separate per-episode logs, and preserves
all completed cells on resume. Source or configuration drift rejects a resume.
Infrastructure errors stop the sweep without retry; interrupted cells are retained
as infrastructure failures rather than silently restarted. A per-episode outer
900-second wall-clock watchdog includes reset, generation, execution and recording.

This is held out from this code-controller development's val scenes, not a claim
that these official test seeds have never been used by earlier oracle baselines.

`--feedback-run <prior-directory>` generates a new version from the original code,
execution diagnostics and a final public image. This is explicitly a development
attempt, with a new model call and cost. It is not part of the proposed one-shot
formal condition. `--replay-run <prior-directory>` re-executes the exact generated
code for the same task/split/episode/model after infrastructure changes, without a
new API request. Every attempt and its provenance remain separate.

## Interface and isolation

The host creates the official `ee_pose` environment. Its only use of a planner
class is numerical inverse kinematics from explicit TCP targets and measured robot
joints. No multi-choice policy is instantiated for control. The benchmark may
still use its normal demonstration-generation machinery during reset; this provides
the same demonstration evidence as the earlier experiment.

The program can call `observe`, `step_pose`, `move_pose` and `pixel_to_world`.
`move_pose` is generic measured Cartesian interpolation; it does not choose a
grasp, object, task stage, placement site, or completion rule. The agent owns these
decisions. It receives RGB-D, calibration and measured joint/TCP/finger state.
The observation allowlist excludes segmentation, actor poses/IDs, grounded
subgoals, rewards and evaluator labels. The final evaluator outcome stays in the
host's summary.

Bubblewrap isolates filesystem, network and processes. The worker receives the
standard Python library, NumPy, OpenCV and their binary dependencies, the frozen
controller and read-only inputs, a read-only current-observation channel, and a
scratch directory. It cannot read the repository, RoboMME/ManiSkill packages,
datasets, credentials or other attempts. Failure to establish isolation aborts
execution. The host validates numeric requests and enforces step/time budgets.

## Artifacts

- `config.json`, `implementation.json`: protocol and implementation fingerprints.
- `model_input.json`, `model_response.json`, `model_response.txt`: complete generation evidence.
- `controller.py`: frozen generated source; SHA-256 is in `summary.json`.
- `initial_observation.npz`, `final_observation.npz`, PNG previews and demonstration sheet.
- `actions.jsonl`: every executed numerical action and measured TCP pose.
- `execution/rpc.jsonl`, `stderr.log`, `inputs/`: worker requests, errors and frozen runtime.
- `execution/observations/*.npz`: exact public observations returned to the program.
- `episode.mp4`: demonstration followed by every control frame.
- `summary.json`: actual evaluator outcome, model usage/cost and timing.

The first development runs preceded complete per-RPC observation archiving and
implementation fingerprints. Their original artifacts are preserved, and replays
can validate their frozen code with the final harness. Earlier sandbox versions
exposed the Python environment's package tree, although RoboMME source and simulator
state were absent. The final sandbox narrows this to NumPy/OpenCV only.

## Interpretation

This is a combined removal of semantic oracle skills and online model feedback,
not a pure representation-only ablation. Each episode's code can encode facts
inferred by Astra from its input sheet and keep in-episode Python state. This is
external memory. The model initially sees the same 24-frame demonstration sheet
and current front frame as the old protocol, while the program obtains calibrated
RGB-D and robot state during execution. These extra control capabilities must be
disclosed.

One generation call can still consume thousands of output tokens and take longer
than several short action decisions. Report generation and execution costs
separately, include failed development attempts, and do not claim cost reduction
from model-call count alone. Development successes after repair are not one-shot
held-out success rates. The authorized formal protocol is documented above.
