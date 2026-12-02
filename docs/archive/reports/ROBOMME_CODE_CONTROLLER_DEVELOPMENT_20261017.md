# RoboMME code controller: development report, 2026-10-17

## Status

Development is finished for this checkpoint. Formal evaluation has NOT started.
The implementation is on `feat/robomme-code-controller`, isolated from `main`,
with implementation commit `962dc25`. No existing tracked runner or benchmark
source was changed.

All 16 task families have a successful controller on val episode 0 after development.
Two additional scenes, PickXtimes val/1 and VideoPlaceOrder val/1, also succeeded.
These are **18 development scenes with eventual success**, not a held-out success
rate. Prompt/API documentation evolved during development and several scenes
received model-generated repairs.

## Accounting

- 31 retained attempts: 28 paid Astra generations and 3 infrastructure replays.
- Model: `openai/gpt-6-astra`; reasoning request omitted, as in the GPT baseline.
- Total reported input tokens: 128,339; output tokens: 142,449.
- Total provider-reported cost, including failed generations: **$8.7264775**.
- Median generation latency: **74.77 seconds**.
- Successful execution latency: **1.62–22.37 seconds**, including local RPC and
  recording overhead, excluding generation and simulator reset.
- Controller execution made zero model calls in every attempt.
- Formal test runs: **0**.

The first recorded attempts on val/0 succeeded in 9/16 families. One of the seven
non-successes was a zero-motion infrastructure failure: PickXtimes's first generated
program succeeded unchanged after the worker launcher was repaired. Six other
families needed code revisions. These counts describe a changing development
harness and must not be presented as a frozen first-shot model result.

## Task coverage

“Generations” counts paid code versions. “Attempts” also counts exact-code replays.
The final columns describe the latest retained run for that val/0 scene.

| Task | First recorded attempt | Generations | Attempts | Eventual development outcome | Latest steps | Execution seconds |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| BinFill | non-success | 2 | 2 | success | 745 | 11.00 |
| ButtonUnmask | non-success | 2 | 2 | success | 377 | 5.98 |
| ButtonUnmaskSwap | non-success | 3 | 3 | success | 947 | 22.37 |
| InsertPeg | non-success | 2 | 2 | success | 433 | 5.99 |
| MoveCube | success | 1 | 1 | success | 477 | 5.89 |
| PatternLock | success | 1 | 1 | success | 127 | 1.62 |
| PickHighlight | success | 1 | 1 | success | 596 | 17.17 |
| PickXtimes | non-success | 1 | 3 | success | 919 | 14.25 |
| RouteStick | success | 1 | 1 | success | 250 | 3.34 |
| StopCube | success | 1 | 1 | success | 419 | 9.89 |
| SwingXtimes | non-success | 3 | 3 | success | 949 | 11.73 |
| VideoPlaceButton | success | 1 | 1 | success | 240 | 3.99 |
| VideoPlaceOrder | success | 1 | 2 | success | 233 | 3.40 |
| VideoRepick | non-success | 3 | 3 | success | 373 | 5.82 |
| VideoUnmask | success | 1 | 1 | success | 165 | 2.30 |
| VideoUnmaskSwap | success | 1 | 1 | success | 139 | 3.18 |

PickXtimes val/1 needed a second generation after a tuple-indexing bug. Its repaired
controller succeeded in 512 steps, 6.26 seconds. VideoPlaceOrder val/1 succeeded
on its first generation in 273 steps, 3.53 seconds.

## What failed and what changed

| Case | Observed failure | Development repair |
| --- | --- | --- |
| Initial PickXtimes val/0 infrastructure | Host and worker argument versions differed during an in-flight generation; zero physics steps | Freeze a copy of the worker with each execution; replay the exact Astra source, with no new model call |
| PickXtimes val/1 | Generated tuple indexing raised TypeError before motion | Astra rewrote its code from the original source and traceback |
| InsertPeg | Controller returned after a long Cartesian reach stopped short | Astra repaired the controller using numerical trace and final public image; insertion then succeeded |
| SwingXtimes | First code selected a flat surface as the cube; second selected robot geometry as the stop button and hit IK failure | Astra repaired visual filtering/target selection; third program completed swings, release and stop |
| ButtonUnmask | Generated hold helper called tolist on a Python list | Astra repaired the helper and completed the task |
| VideoRepick | Runtime demonstration tracking failed under occlusion; a second version rejected a visually correct site due to its segmentation | Clarified per-episode compilation and generic visual validation; Astra's third version completed the task |
| BinFill | First program stopped at its two-cube verification stage before pressing stop | Astra revised its perception/verification code from trace and image feedback; second version succeeded |
| ButtonUnmaskSwap | First version looked for colored covers after white covers appeared; second tracked the swap and uncovered the correct cube but failed parking IK | Astra used step-by-step observations and revised numerical motion/recovery; third version succeeded |

No task controller was edited by the implementing agent. Every generated
`controller.py` was checked against its original Astra response or declared replay
source, and all saved controller SHA-256 values match.

Generic infrastructure improvements included strict observation/RPC allowlists,
real filesystem/network isolation, a CPU-only NumPy/OpenCV worker environment,
frozen worker copies, bounded motion interpolation, geometry calculations using
the latest cached observation, exact public observation snapshots, full control
videos, and separate logging of rejected IK requests versus executed physics steps.

## Protocol interpretation

The compiler sees official goal variants, the existing 24-frame chronological
demonstration contact sheet when applicable, the current front RGB image, robot
state and numerical API documentation. It may encode facts inferred from those
images in the episode's code. The code can observe calibrated RGB-D and measured
robot state, run CPU perception, and maintain Python state.

The control backend uses the official numerical ee_pose/IK interface. It does
not invoke the official multi-choice policy or expose task objects, segmentation,
oracle subgoals, rewards or evaluator outcomes to the controller. The official
benchmark's demonstration generation during reset is retained.

Development feedback contains the earlier source, error/measurement trace, final
public image and post-run outcome. This feedback is **development-only**; it is
not part of the proposed fresh one-generation-per-test-episode condition. Reusing
a repaired val controller on its own val scene is not held-out evaluation.

This combined condition changes both the semantic action interface and the use
of online model feedback. It therefore cannot isolate the causal effect of code
representation alone. Access to RGB-D/calibration and executable in-episode state
must be reported. A single large code-generation call is not automatically cheaper
than several short semantic decisions; generation dominates the observed latency.

## Evidence and verification

Artifacts: `runs/code_controller_dev_20261017/` within this worktree.
`development_summary.json` records every retained attempt, selected measurements,
code hashes and costs. Task directories contain original prompts, replies, frozen
code, public images, numerical traces, videos and summaries. Early attempts lack
some later archival fields; their original evidence was retained unchanged.
The exact-code PickXtimes and VideoPlaceOrder replays verified the tightened
sandbox and recording path without another paid generation.

The regression suite passed **267 tests and 5 subtests**, including all 252
pre-existing tests. Fifteen new tests exercise numerical contracts, data filtering,
real subprocess isolation, network/package exclusion, timeouts, frozen observations,
IK accounting, untrusted worker metadata and the formal-test gate. Ruff's F checks
and git whitespace checks passed.

Before formal testing, freeze one generation prompt/API version, fix any allowed
pre-motion repair rule, and choose matched test episodes and resource budgets.
The current CLI accepts only train/val and rejects test before creating a run.
The user must give the formal-test command before this gate is changed.
