# GPT-6 verified-skills evaluation: authorized adaptive protocol

User authorized execution on 2026-10-18, after the frozen local acceptance. The
additional instruction explicitly allows model object/memory mistakes but does
not accept bugs in developer-written physical skills. No new memory input is
introduced: original chronological 24-frame demonstration and initial RGB remain.

## Execution

- GPT-6 Astra, OpenRouter, provider-default reasoning, one generation per cell.
- 16 tasks, test episodes0–9, sequential task batches in canonical TASKS order.
- Skill library enabled; 14000 output-token ceiling,2000 physics steps,240s
  execution deadline. Numerical IK/screw preflight only, no semantic task Oracle.
- Root: `runs/verified_skills_gpt6_adaptive_20261018/`; task batches under
  `v001/<task>/`. Every batch has a frozen source manifest; changes require a NEW
  batch directory/version. Main and RMBench remain untouched.
- Baseline: root main-worktree `runs/robomme_gpt6_repaired_prompts_paired_10eps_20261012/`,
  GPT-6 contact-sheet condition:152/160. Compare matched task/episode outcomes.
  Historical baseline differs in action interface, prompts, call granularity and
  control-history availability; this is not an otherwise-identical isolated
  causal ablation of Oracle access.

## Guard and attribution

Pause on EVERY non-success, before spending tokens on another episode. Inspect
the generated program, demonstration/current/final images, full control video,
RGB-D geometry, TCP/joint/finger observations, numerical commands and host-only
diagnostics. Never infer root cause only from final success/failure.

1. `model_semantic`: wrong object, remembered end/side, order or count, with valid
   physical execution. Count as a MODEL FAILURE, do not inject the correct answer.
2. `model_program`: unsupported API or invalid caller-specified geometry. Preserve
   failure and explain precisely why the documented contract was violated; do
   not use this attribution to excuse a correct-call skill failure.
3. `skill_execution` / `skill_perception`: valid intended target/call but wrong
   geometry, grasp, collision, IK discontinuity, held-state or release behavior.
   Block evaluation; reproduce, fix the root cause and validate BEFORE next task.
4. `infrastructure`: API/process/renderer/data setup error. Block separately; a
   replacement is an explicitly recorded additional attempt, never a silent retry.
5. `unresolved`: remain blocked until evidence supports an attribution.

Only host-written review records that match the failed controller SHA, include
evidence, explicitly allow continuation, and classify a MODEL error can release
the guard. Original summary, success flag, cost and attempted episode are retained.
The same episode is never regenerated merely to obtain a successful outcome.

## Repair and data validity

- Keep first-attempt outcomes and post-repair outcomes separate. Test-feedback
  repairs make the overall process ADAPTIVE, not untouched held-out evaluation.
- Task-only prompt changes: verify other tasks' rendered inputs are byte-identical
  and common control source is unchanged before retaining their results.
- Shared perception/control/API changes: conservatively flag every dependent
  completed task as pending validation. Re-execute frozen original model programs
  locally (no model call) where allowed and compare outcomes AND action/observation
  traces. Identical traces support reuse; changed behavior requires fresh affected
  task evaluation or an explicitly labeled separate-version result.
- An unchanged success rate alone does NOT prove no effect. If independence or
  behavioral equivalence cannot be established, rerun affected data. Do not merge
  a mixed-version aggregate into a single frozen-policy claim.
- After fixing the active skill failure, proceed to the next task as requested;
  track incomplete/invalidated tasks for later completion, not as full10-episode
  results. Keep shared memory inputs unchanged; no semantic memory summaries or
  episode-answer hints may be introduced as a skill repair.
