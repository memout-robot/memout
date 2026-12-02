# Frozen held-out-instance results

These are the historical October 22–23, 2026 measurements, not a new experiment
performed during release cleanup. The run contains 940 final episode records:
640 RoboMME and 300 RMBench. Small machine-readable aggregates, usage totals and
actual-seed mismatches are in [heldout_20261022.json](results/heldout_20261022.json).
Raw images, prompts, model responses, videos and traces are not bundled in Git.

## Scope and provenance

Task notes, skills, prompts, memory construction and budgets were frozen before
evaluating official RoboMME test episodes 10–19 and RMBench seed indices 10–19.
Instances 0–9 had been used during development. This tests new instances within
familiar task families; it is not generalization to unseen tasks. RoboMME 10–19
also has more medium/hard instances than 0–9. No held-out task-note ablation was
run: all conditions below retain the frozen full notes.

| Component | Historical revision |
| --- | --- |
| RoboMME evaluated branch | `1c50315f67aa95c643ab68291c41293783859075` |
| Underlying numerical-skill method | `4ec466b38e8478b239f2a2747749e4db595a0368` |
| RMBench evaluated branch | `2dacd0dfc58577e6abe0769a2575e8f1028cf141` (implementation matches `b27e671`) |
| RMBench upstream | `7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7` |
| XPolicyLab upstream | `fa431ecd893ee706883e64fe5fe1464ec8cd928d` |

The later RoboMME commit adds an unused interface-only notes config; this
experiment selects `configs/robomme/repaired_prompt_notes_20261012.json`, SHA-256
`9282856b7abbff9ed8cec3bf5d9f382d9db06ef048d57f98f1d7240690193b07`.
Vendor Git IDs alone do not describe the complete historical environment: local
adapter/config files were also frozen by hashes in the raw run artifacts.
The release preserves these benchmark implementations and adds a portable sweep,
documentation and offline verification; it does not retune the method.

## RoboMME

Each call is stateless and reconstructs the model input. Both conditions retain
the current RGB, official instruction/goal, interface, full task notes, textual
action history, and a 24-frame demonstration contact sheet when a demo exists.
`contact-sheet` adds a chronological 6×4 sheet uniformly sampled from all prior
control motion frames; `none` removes only that sheet. Neither is a full-video
stream, and `none` is not memoryless. Actions change subsequent observations and
episode length; paired conditions do not replay identical trajectories.

Both models use OpenRouter, temperature 0, 3,000 maximum output tokens per call,
30 decisions per episode, and 1,300 physics steps. GPT-6 Astra has no explicit
reasoning setting; Opus 5.5 requests `reasoning: {enabled: true}` without an effort
setting. GPT still has reported reasoning tokens. This is not a controlled
reasoning-effort comparison between models.

| Condition | Development 0–9 | Held-out 10–19 |
| --- | ---: | ---: |
| GPT-6 Astra, contact sheet | 153/160 (95.625%) | 147/160 (91.875%) |
| GPT-6 Astra, none | 130/160 (81.250%) | 122/160 (76.250%) |
| Opus 5.5, contact sheet | 142/160 (88.750%) | 134/160 (83.750%) |
| Opus 5.5, none | 116/160 (72.500%) | 111/160 (69.375%) |

Every task cell below has denominator 10.

| Task | GPT sheet | GPT none | Opus sheet | Opus none |
| --- | ---: | ---: | ---: | ---: |
| BinFill | 9 | 9 | 8 | 8 |
| ButtonUnmask | 10 | 1 | 10 | 4 |
| ButtonUnmaskSwap | 10 | 1 | 10 | 3 |
| InsertPeg | 10 | 10 | 8 | 8 |
| MoveCube | 9 | 10 | 8 | 8 |
| PatternLock | 10 | 9 | 10 | 10 |
| PickHighlight | 10 | 4 | 8 | 5 |
| PickXtimes | 10 | 10 | 10 | 10 |
| RouteStick | 8 | 8 | 4 | 4 |
| StopCube | 3 | 2 | 4 | 0 |
| SwingXtimes | 10 | 10 | 10 | 10 |
| VideoPlaceButton | 10 | 10 | 8 | 6 |
| VideoPlaceOrder | 8 | 8 | 8 | 8 |
| VideoRepick | 10 | 10 | 8 | 7 |
| VideoUnmask | 10 | 10 | 10 | 10 |
| VideoUnmaskSwap | 10 | 10 | 10 | 10 |

Control-history gains are +15.625 and +14.375 percentage points. Paired by task and
episode, GPT has 120 both-success, 27 sheet-only, 2 none-only and 11 neither;
Opus has 107, 27, 4 and 22 respectively. Two-sided exact McNemar p-values are
1.6242e-6 and 3.3953e-5, without task-cluster or multiple-comparison correction.

The evaluated model selects JSON actions/points, not arbitrary Python. The
`verified-skills` executor replaces official semantic solve closures but retains
simulator-geometry grounding, official option metadata and numerical IK. Official
reset/demo generation also remains. This is not pure-RGB or fully oracle-free
control. Iterative coding-agent skill development was inspired by RAX; the
evaluation itself retains the original multi-turn agent interface.

All non-successes remain in the denominator; no automatic episode retry was used.
By condition, success/native-fail/error/budget-ongoing counts are 147/8/3/2,
122/35/3/0, 134/20/4/2 and 111/48/1/0. BinFill episode 19 reaches the physics cap
in all conditions; RouteStick also has physics-cap errors. Opus sheet PickHighlight
15 and 19 hit the existing held-object button guard. StopCube sheet episodes 16
and 18 exhaust 30 decisions in both models. Its fixed 10-step wait avoids the
official Oracle's hidden event-time truncation, so timing and decision budget
remain confounds for memory claims. The historical host audit passed 638/640;
the two exceptions were those dispatch guards, with physical continuity passing.
Audit success does not prove every skill's semantics correct.

## RMBench

The full sweep is **ALOHA-agilex**, GPT-6 Astra only, with OpenRouter reasoning
effort `medium`. Each call has a 3,000-token output cap. Per-episode safety budgets
are 200,000 tokens, $5 and 1,200 seconds of model latency. Call caps are 40 for
`blocks_ranking_try`, 20 for `press_button`, and plan length + 2 for the others.
All conditions use point targets, harness arm selection, disabled grasp refinement,
30 Hz evaluation, `instruction_type: seen`, two execution retries and the same
frozen prompts/skills. The official expert feasibility check remains on; the
agent does not directly invoke the expert to solve its task.

`symbolic_visual_memory` supplies textual events and historical images;
`symbolic_memory` supplies textual events only; `no_memory` supplies neither.
Current observation and task/interface information remain. No-history model input
does not imply a stateless low-level robot controller.

| Condition | Development 0–9 | Held-out 100 indices | Common 97 actual scenes |
| --- | ---: | ---: | ---: |
| Symbolic + visual | 93/100 | 97/100 | 94/97 |
| Symbolic | 91/100 | 95/100 | 93/97 |
| No memory | 0/100 | 0/100 | 0/97 |

Development visual runs primarily used `4ab8b8f` with later hang reruns; symbolic
used `b27e671`. Runtime/hang recovery and call-cap versions differ across those
historical cohorts. The +4 successes are not a controlled causal improvement.

| Task | Symbolic + visual | Symbolic | No memory |
| --- | ---: | ---: | ---: |
| battery_try | 9 | 7 | 0 |
| blocks_ranking_try | 10 | 10 | 0 |
| cover_blocks | 9 | 10 | 0 |
| observe_and_pickup | 10 | 9 | 0 |
| place_block_mat | 10 | 10 | 0 |
| press_button | 10 | 10 | 0 |
| put_back_block | 10 | 10 | 0 |
| rearrange_blocks | 10 | 10 | 0 |
| swap_T | 9 | 9 | 0 |
| swap_blocks | 10 | 10 | 0 |

Index is not actual seed: the official candidate sequence starts at
`100000 * (index + 1)` and may advance. Three nominally paired indices differ:

| Task/index | Symbolic + visual seed | Symbolic seed | No-memory seed |
| --- | ---: | ---: | ---: |
| battery_try / 12 | 1300002 | 1300000 | 1300000 |
| observe_and_pickup / 17 | 1800001 | 1800000 | 1800001 |
| swap_T / 18 | 1900000 | 1900001 | 1900002 |

The common-97 table is a post-hoc sensitivity analysis, not a silent change of
the primary denominator. On those scenes visual versus symbolic has 92 both
successes, 2 visual-only, 1 symbolic-only and 2 neither (exact McNemar p=1.0).
This neither proves equivalence nor shows historical images universally useless.
The seed shifts are compatible with feasibility/recovery behavior; the exact
reason for every skipped candidate was not established.

All 300 final evaluator processes exited normally, including task failures.
Four hung attempts were quarantined and retried under the existing timeout/retry
rule: visual `swap_T/18` once, symbolic `battery_try/17` once, and no-memory
`cover_blocks/12` twice. The 1,200-second timeout permits at most two extra hang
retries. Semantic failure is not a reason to rerun for score. The hang root causes
were not established. Whole-episode hang retries and skill retries are distinct.

## Computation and cost

Final episode aggregates record 5,469 model calls/responses, 9,758,287 input and
726,640 output tokens, and $114.2202675. Twelve saved API responses from quarantined
attempts add $0.2165175, giving $114.436785 in known recorded charges. These are
recorded provider-usage costs, not a reconciled invoice; unreturned responses may
be missing. Do not sum cached RMBench trace-event costs as new charges.
Per-condition totals are supplied in the JSON export.

The historical run lasted about 6 h 47 min (October 22 17:43:45 UTC to October 23
00:30:56 UTC), using four workers on two shared NVIDIA RTX PRO 6000 Blackwell GPUs.
This is observed end-to-end throughput, not an exclusive-hardware latency benchmark.
The portable release sweep is sequential, so this duration is not its ETA.
