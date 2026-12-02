# Developer-driven RoboMME skills: acceptance before further evaluation

## Authority and scope

The user explicitly instructed the coding agent to drive the simulator itself,
repair skills without further GPT/Opus calls, work autonomously overnight, and
leave an explicit acceptance result. Formal evaluation requires the user's next
authorization. This instruction replaces the previous per-episode generation
workflow for development. No subagents and no model API calls are allowed here.

Branch: `feat/robomme-verified-skills`, starting at `0af2be8`. Main, RMBench and the
old code-controller branch/results must remain unchanged. Existing test results
are diagnostic evidence, not new development successes or fresh held-out tests.

## Design

Reuse the public numerical robot service, RGB-D/calibration allowlist, sandbox and
artifact recorder. Add an explicitly local-program development entrypoint. Bundle
reusable CPU-only perception/motion/contact/grasp/place skills with a developer
program into the frozen sandbox source. Local programs may run only train/val;
they record zero model calls and their coding-agent provenance. No task oracle,
segmentation labels, actor poses, reward or evaluator state enter the program.

Separate free-space arrival from contact: contact can prevent exact Cartesian
arrival without indicating a failed interaction. Occlusion is not evidence that
a previously observed static target ceased to exist. Skills keep measured targets
and return explicit diagnostics rather than silently discarding them. RGB-D color
components remain general geometric proposals, not task-ground-truth objects.

Task rehearsal programs are compositions with public instructions and observations;
they are not general robot skills. Any developer-interpreted memory/target must be
identified as such. Passing a rehearsal does not measure the future evaluated
model's ability to select the target. Learned constants and threshold limitations
must be disclosed; do not label untested skills verified.

## Acceptance contract

1. No paid model calls; local-run artifacts must explicitly show model_calls=0.
2. Original regression suite and sandbox/observation safety checks remain green.
3. All changed primitives get behavioral regressions and actual simulator evidence.
4. Frozen skill code gets multi-seed, unattended local rehearsal, without editing
   that skill between cells. Report exact task/split/seed, skill hash, successes,
   failures, video/log paths and limits. Retain earlier failed development attempts.
5. Enumerate coverage for all 16 families: verified primitives/compositions versus
   not verified. Acceptance is NOT PASS if required skill coverage is missing.
6. No claim of 100% reliability from finite tests. An acceptance table must separate
   software gates, manipulation checks, task outcomes and semantic-memory checks.
7. Formal evaluation remains unrun pending user review, even after local acceptance.

## Grasp clearance refinement after v5 failure

BinFill/val46 has a correct target position (front/wrist agree), but its chosen
closing axis points into a neighboring cube. Aperture alone is insufficient.
Use observed top-face rectangle width/length to propose both pinch axes only when
they fit this gripper; choose their nearest pi-equivalent orientation. Rank
openings/axes using observed depth points intersecting conservative finger volumes.
No object identities, task labels, actor state or semantic oracle may be used.

For a near-target descent collision only, retract vertically and try at most the
second feasible axis using retained target geometry. Never reinterpret a stalled
descent as success. Do not retry a large pose divergence or change explicit rpy;
after closure/lift errors preserve candidate grasp state as before. Test every
rule with synthetic numeric fixtures and the exact failed physical scenes.

## Reference

Numerical motion refinement after v7/v8: seeded MPlib IK can fall back to an
unsorted random-restart solution, so the opt-in host adapter selects the nearest
valid bounded-arm solution. TCP-nearest pi symmetry alone is still insufficient
near a wrist limit. A geometry-only `check_pose` RPC dry-runs robot-model screw
kinematics before an automatic jaw approach; no actor state, point-cloud scene,
task label or semantic action is consumed. The caller supplies the full pose.
Try the pi-equivalent grasp before actuation if the local path fails; never flip
explicit insertion/rod rpy. Check again after a descent-retry changes the joint
seed. False is not proof of global unreachability, and True is not scene clearance.

RAX's exploration → compile → unattended rehearsal → held-out evaluation lifecycle:
https://github.com/robot-agent-exploration/rax/tree/robodojo-behavior/native

Our initial paid one-shot condition omitted skill accumulation and robust rehearsal;
its 68/160 result is retained, not rewritten as a skill-library evaluation.
