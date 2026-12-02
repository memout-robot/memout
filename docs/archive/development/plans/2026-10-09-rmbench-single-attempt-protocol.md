# RMBench Single-Attempt Protocol Implementation Record

Date: 2026-10-09

Branch: `feat/rmbench-single-attempt` (from `feat/rmbench-all-tasks` at `8f73f2d`)

Spec: `docs/superpowers/specs/2026-10-09-rmbench-single-attempt-protocol-design.md`

**Goal:** Make the RMBench agent a high-level planner with memory. One model call per
decision, output `{skill, point, record}`; the harness turns the pixel into geometry,
chooses the arm, executes, retries execution failures itself, and ends the episode on
a semantic failure. The legacy text-query pipeline stays intact as ablation arm A.

## What changed

| Area | Files | Change |
| --- | --- | --- |
| Target type | `src/robomem/core/skill.py` | `SemanticTarget.point` (row, col); `query` optional when a point exists; `label` for artifacts; `FailureCode.POINT_OFF_OBJECT`; `CanonicalEvent.render_compact()` |
| Point grounding | `src/robomem/perception/grounding.py`, `hf_grounder.py` | `ground_target` takes the point path when `target.point` is set: depth check, `backend.segment_point` (SAM2 single positive point, smallest well-scoring mask), mask must contain the pixel, plane-only masks become `POINT_OFF_OBJECT`. `HFGrounderConfig.detector_model=None` skips Grounding DINO |
| Model interface | `src/robomem/policy/skill_policy.py`, `rmbench_prompt_notes.py` | `POINT_SYSTEM_PROMPT`, `render_point_messages` (head image + memory slot only), `parse_point_response` (strict schema, no arm/query/constraints, point required only for grasp/transport/place), `decide_point_skill`; `note_for_task(task, "point")` returns semantic-only notes |
| Protocol | `src/robomem/integrations/rmbench_protocol.py` (new) | `ProtocolConfig` (`single_attempt`, `execution_retries`, `target_spec`, `arm_selection`), `classify_failure`, `PLAN_LENGTHS`, `max_model_calls_for` |
| Runtime | `src/robomem/integrations/rmbench_runtime.py` | Point-mode decision path; harness arm selection; targets tracked for the held-object registry without refinement; `_complete_single_attempt` (execution retry via `_retry_request`, planning termination, `events/NNNN_failed.json`, `attempt_NN.json`); `failure_class` / `termination_reason` / `plan_length` / `max_model_calls` / `decisions_made` / `execution_retries_used` in the summary; head-only memory frames; per-episode call cap in `effective_budget()`; destination reuse by point-in-mask and surface→part fallback |
| Skill machine | `src/robomem/skills/manipulation.py` | `precontact_refinement=False` sends grasp straight from the locked pre-grasp plan to approach and place from `pre_place` to `place_correction` / `descend`, never emitting a refinement request |
| Memory | `src/robomem/perception/contact_sheet.py`, `memory/episode_history.py` | `render_adaptive_contact_sheet` (only existing frames, width cap, point markers); `EpisodeHistory(sheet_layout, sheet_max_width, text_style)` |
| Bootstrap / config | `src/robomem/integrations/rmbench_bootstrap.py`, `scripts/run_rmbench_eval.py` | `decision_protocol`, `memory`, `grasp_refinement.mode: disabled`, budget independent of refinement, `ROBOMEM_CACHE_ROOT` / `cache_root`, machine flag |
| Sweep | `scripts/run_rmbench_sweep.py` | `protocol_metrics`: failure-class counts, planning-correct / end-to-end / execution-conditioned rates with Wilson intervals, calls and cost |
| Configs | `configs/rmbench/all_tasks_no_refinement.yaml` (B), `configs/rmbench/all_tasks_point.yaml` (C) | `all_tasks.yaml` is unchanged and remains arm A |
| Tests | `tests/test_single_attempt_protocol.py` | 27 tests covering the items above; the existing 424 tests are unchanged and green |

The config key is `decision_protocol`, not `protocol`: the top-level `protocol: ws` key
is XPolicyLab's wire protocol.

## Decisions made while implementing

- The legacy pipeline is kept behind `decision_protocol.target_spec: query` because the
  ablation in spec section 8.1 needs it as arm A. No legacy behavior changed; the full
  pre-existing suite passes untouched.
- Identity confirmation is not invoked in point mode (spec section 10, pending review).
- The per-task call cap is derived in `RMBenchPolicyRuntime.prepare_case`, not in the
  bootstrap: the policy server is built once per repetition and only learns the task per
  episode.
- Place reuses the transport destination when the new point falls inside the cached
  destination mask (plus 2 px); a point elsewhere is grounded fresh instead of being
  rejected, because in point mode that is the planner's decision to make.
- A pointed-at destination that is smaller than the held object (a lid over a block)
  falls back from `surface` to `part` instead of failing with `DESTINATION_TOO_SMALL`.
- Tasks without a registered plan length (`press_button`, `battery_try`, …) keep the
  configured `max_model_calls`; their skills are not implemented yet anyway.

## Verified

- `PYTHONPATH=src /home/feiyang/miniforge3/envs/memvla/bin/python -m pytest -q`: 451 passed.
- `git diff --check`: clean.
- SAM2 point prompts on the real head images from
  `runs/rmbench_task8_ordinal_bound_20261008/.../place_block_mat/100000/decisions/`
  (RMBench env, GPU): pointing at the red block gives bbox `[47,137,69,157]`, identical
  to the Grounding DINO result of that run; pointing at the green mat gives a 36x34 px
  mat; pointing at bare table gives the whole table, which the geometry gate rejects.
- `run_rmbench_sweep.py --config configs/rmbench/all_tasks_point.yaml --dry-run` plans
  30 episodes; `build_runtime` on all three configs yields the intended protocol,
  budget, memory layout and refinement flags.

## Live pilots (GPT-6 Astra via OpenRouter, seed 100000, `observe_and_pickup`)

| Run | Embodiment | Calls | Input tokens | Cost | Evaluator |
| --- | --- | --- | --- | --- | --- |
| `runs/rmbench_point_pilot_20261009` | dual Franka | 2 | 1,238 | $0.023 | 1/1 |
| `runs/rmbench_aloha_point_pilot_20261009` | ALOHA (official) | 3 | 2,020 | $0.027 | 0/1 |
| `runs/rmbench_aloha_point_pilot_v2_20261009` | ALOHA (official) | 2 | 1,221 | $0.019 | 1/1 |

The first ALOHA run exposed three embodiment assumptions, fixed in `4d54a35`: the lift
accepted whatever fraction of one command the arm delivered (3.8 cm of 10 cm), the
success retreat returned to the low ALOHA rest pose, and the shim returned an empty
chunk after `done`, which the evaluator rejects. The second ALOHA run lifted the bell
with the official expert check enabled. For comparison the same seed under arm A on
Franka used 3-4 calls and $0.21.

RMBench's official embodiment is `aloha-agilex`; the Franka composition is a
non-official variant and its numbers are not comparable with the leaderboard.

### `place_block_mat` on ALOHA (seed 100000, official expert check on)

| Run | Outcome | Calls | Cost | What it exposed |
| --- | --- | --- | --- | --- |
| `rmbench_aloha_place_pilot_20261009` | execution failure at decision 2 | 3 | $0.04 | place verification re-segmented the planner's stale pixel and found the empty blue mat (`88babdb`: project the expected position) |
| `…_v2` | execution failure at decision 3 | 4 | $0.05 | post-lift tracking segmented the gripper (`57e73d9`: object-sized box prompt) |
| `…_v3` | execution failure at decision 2 | 3 | $0.04 | the held block is fully hidden by the gripper (`289fa18`: verify by the vacated origin) |
| `…_v4` | execution failure at decision 7 | 8 | $0.10 | the harness grasped with the left arm an object whose destination only the right arm reaches; a released off-target place was re-placed with an empty gripper (`da54a1c`: `next_point`, size-aware tracking, regrasp recovery) |
| `…_v5` | **evaluator 1/1** | 12 | $0.23 | 11 decisions + done, zero retries, 16,093 input tokens, 689 actions |

For the same seed under arm A on Franka the successful run needed 24 calls,
218,521 input tokens and $2.79. Per-call input grew from 621 to 1,868 tokens
over the episode as the compact memory text accumulated.

Every fix above is embodiment- or perception-side; the model's requests were
correct from the first ALOHA run onward, including the recorded origin mats.

### `cover_blocks` on ALOHA (seed 100000)

`runs/rmbench_aloha_cover_pilot_20261009`: execution failure at decision 0, three
calls, $0.04. The model pointed at the leftmost lid's knob (`[126,96]`, with the
green block as `next_point`); SAM2 segments the knob alone (102 px, score 0.89)
and the whole lid only at score 0.05. The first attempt grounded the knob but the
approach never converged (13 single-step approach chunks, "execution backend may
have rejected the EE goal"); the two retries re-grounded after the retreat and
got the whole table (`GLOBAL_GROUNDING_LOW_QUALITY`). Lid grasping on ALOHA is
the open execution problem the Franka branch also left open; it is not a
planning or memory failure. Retry groundings are now kept as
`grounding_attempt_NN.json` so the failing attempt's geometry survives.

### `press` skill and `press_button` on ALOHA (seed 100000)

`press` was added (`959cd27`): the planner points at a button, the machine hovers
above it with a closed gripper, pushes, lifts off and retreats. Six live runs were
needed to make it robust on ALOHA; every fix came from replaying the benchmark's
own expert press and its recorded demo (`data/demo_clean/press_button`) in the
simulator:

| Run | Outcome | What it exposed |
| --- | --- | --- |
| v1 | presses only on the third attempt | tilted top-down orientation and a modelled contact 6 cm too low: ALOHA's closed fingertips reach ~18.5 cm below the end effector, not 12.5 (`74e03e6`: vertical tool, contact measured by the first stall, 3 cm descent steps) |
| v2 | 4/5 presses first try, fails on the right button | plan cost chose the left arm for a right-side button (`1abc8ae`: arm by nearest base) |
| v3 | right arm chosen, hover never converges | left arm parked above the middle button blocked the path (`de0e770`: retreat to the pre-skill pose after a press) |
| v4 | same | the retreat was commanded with the vertical orientation, which CuRobo cannot reach at the rest position (`58b5a95`: retreat with the start orientation; arm positions traced per chunk) |
| v5 | same | the hover approach was chopped into 4 cm hops and CuRobo stalled 3 cm short of the goal from an awkward intermediate configuration (`9bd7b1f`: free-space press legs go to the goal in one command) |
| v6 | **evaluator 1/1**, 6 calls, $0.089, zero retries | model read "1" and "3", pressed left once, middle three times, right once |

The evaluator counts a press inside its own observation hook and then pulls
the cap back 2 mm, so a public reading of the cap after the fact underestimates
the travel; our stall-based criterion is consistent with what the evaluator
counts.

### Bare-table destinations: `put_back_block` and `rearrange_blocks` on ALOHA (seed 100000)

`runs/rmbench_aloha_press_tasks_20261009` ran the four tasks that `press` unlocks.
The first two exposed the same perception hole: a place point on bare table.

| Task | Outcome | Calls | Cost | What it exposed |
| --- | --- | --- | --- | --- |
| `put_back_block` | execution failure at decision 1 | 2 | $0.021 | the model pointed at the table centre; SAM2 returned the whole table, the plane filter kept 27 noise pixels at the far-left edge, and the "destination" became a 6 x 3 cm patch there that the right arm could not reach |
| `rearrange_blocks` | evaluator 0/1, `done` after 9 decisions | 9 | $0.157 | the between-mats place also segmented the whole table, whose centroid happened to be the table centre; the block landed about 12 cm from the mat line. The model saw this and re-grasped it (one execution retry), but the second place point now lay in the right arm's shadow, and the shadow's centroid was 5 cm off the mat line |
| `blocks_ranking_try` | planning failure at decision 2 | 3 | $0.031 | pressed first to test the initial order, then moved the blue block to a "temporary front position" on bare table: the first attempt drifted like `put_back_block`, the re-grounding after the retreat kept a thin residual whose normal was not upward (`DESTINATION_NOT_FOUND`) |
| `swap_blocks` (seed 100001, the expert check rejected 100000) | execution failure at decision 0 | 1 | $0.010 | the 3 cm block on a tray was grounded correctly; the approach stalled 2.6 mm above its goal, outside the 2 mm tolerance, with the jaws already around the block. Fingers of this length touch the tray before the modelled contact for an object this short (`a36b730`: a stall within 8 mm of the goal closes) |

The model's plans were right in all four runs (pick, place, press once, pick,
place, done, with the origin facts recorded; a press-first probe of the initial
order in `blocks_ranking_try`; the three-move swap through the empty tray). Two
grounding rules fix the bare-table hole (`33c7522`):

- `grounding.py`: a point segment wider than 15 cm on both axes with fewer than
  10 % of its pixels more than 1.2 cm off its own plane is support surface,
  whatever the plane filter leaves behind. It fails with `POINT_OFF_OBJECT`, which
  is a planning failure for a grasp and a free region around the pixel for a
  place or transport.
- `rmbench_runtime.py`: a grounded destination with less than 1.2 cm of height
  whose centre is more than 2.5 cm from where the pixel lands on the support is
  re-anchored at the pixel through the free-region estimator. A mat the planner
  points near the middle of keeps its centroid; a shadow or texture patch does not;
  an object top (a block to stack on) is never re-anchored.

With the three fixes in the server (`33c7522`, `a36b730`) the same four tasks were
rerun as `runs/rmbench_aloha_press_tasks_v2_20261009` (same seeds, official expert
check on):

| Task | Evaluator | Calls | Cost | Retries | Notes |
| --- | --- | --- | --- | --- | --- |
| `put_back_block` | **1/1** | 5 | $0.066 | 0 | the centre point became a free region 5 mm from the task's hidden centre pose |
| `rearrange_blocks` | **1/1** | 5 | $0.070 | 0 | the between-mats point became a free region 1.5 cm from the slot |
| `swap_blocks` (seed 100001) | **1/1** | 7 | $0.100 | 1 | all three tray grasps closed from the stalled approach; one pre-place correction retried |
| `blocks_ranking_try` | **1/1** | 27 | $0.746 | 1 | press-check, then four rearrangements, each recorded as rejected before the next; 53,882 input tokens over 1,434 actions |

Four of four, 44 calls, $0.98 in total. Every decision in `blocks_ranking_try`
carried the list of rejected orders forward in its record, which is the memory
behaviour the task exists to test. Its 27 calls are the task's own trial count,
not retries: the sweep used one execution retry across the four episodes.

### `rotate` skill and `swap_T` on ALOHA (seeds 100000 and 200000)

`rotate` was added (`e2104da`): the planner points at an object, or at the spot
an object was picked up from, and the harness turns the held object to that
orientation; `degrees` turns it by a plain angle. The reference heading comes
from a directed planar heading of the segment (toward a T-block's stem), every
grasp records its object's origin position and heading, and the machine moves
the arm back above its grasp point before rolling the wrist. Five single-seed
pilots were needed to get the task's third skill to execute:

| Run | Seed | Outcome | What it exposed |
| --- | --- | --- | --- |
| v1 | 100000 | execution at decision 1 | the buffer spot lay 55 cm from the arm's rest; CuRobo cannot reach past ~0.55 m (`a31de3e`: `UNREACHABLE_TARGET` gate at `arm_reach_m`, prompt describes the reach) |
| v2 | 100000 | execution at decision 3 | the model pointed 46 rows below the blue T, at its shadow, and the harness grounded the flat patch as an object (`3bee3f9`: a grasp segment under 8 mm above the surrounding table is `POINT_OFF_OBJECT`) |
| v3 | 100000 | execution at decision 2 | the left arm was chosen for a block on the right because the destination lay on the left, and never reached its pre-grasp (`1a6fb01`: a stalled pre-grasp retries with the other arm) |
| v3 | 200000 | execution at decision 3, **first rotate reached** | SAM2's smallest well-scoring mask was half the blue T and its skewness pointed the heading 180 degrees off (delta 128 degrees for a true 52); a large wrist roll at the folded rest pose stopped 15 degrees short (`10a2adf`: masks keep the best candidate unless a smaller one scores within 15 %, headings come from which half of the outline is narrower, rotation happens above the grasp point where every roll from -128 to +130 degrees landed exactly) |
| v4 | 100000 | execution at decision 2 | the failing arm stayed parked over the block; the retry's grounding segmented that gripper and sent the other arm into it (`6d458f8`: a pre-grasp that runs out of replans retreats first) |
| v4 | 200000 | execution at decision 4 | **rotate succeeded** (delta -56 degrees against a true -53); the free region for the buffer drifted 5 cm from the pointed pixel, the model re-grasped the block with the right arm and then asked it to place 50 cm away (`edac727`: reach gate 0.42 m, the prompt says each arm covers its own side and the middle, swap_T plan length 13) |
| v5 | both | planning (`UNREACHABLE_TARGET`) at decision 3 | the model still moved the far block straight across in one grasp, against the prompt's handoff rule |

Checking the model's responses for v5 showed zero reasoning tokens in every
call: OpenRouter's `reasoning: {enabled: true}` leaves `gpt-6-astra` without
reasoning, while `{effort: medium}` reasons (45 tokens on a one-line probe,
143 at `high`). Every pilot in this record up to here ran without model
reasoning (`effe27f` switches the ALOHA point config to `effort: medium`;
the A/B configs keep the old key until the ablation is planned).

With reasoning on, nine more pilots on the same two seeds reached the task's
first pass. The planner's decisions were essentially the same in every run
(red aside, blue rotated into red's spot, red rotated into blue's spot, done);
what changed each time was something in the harness's execution or perception:

| Run | Outcome | What it exposed |
| --- | --- | --- |
| v6 | planning on both seeds | the planner still carried a block straight across the table, with reasoning on and the prompt's hand-over rule in front of it; a reasoning replay of the same request planned the same move (`3d91312`: the harness hands the object over itself, through a free patch in the middle, when no arm reaches both the object and its next_point) |
| v7 | seed 100000: 7 skills and both hand-overs executed, out of the evaluator's 600 steps during the last place | forty settle steps per grasp and place plus 4 cm hops on every leg (`1857928`: twelve settle steps, free-space legs as single planner commands; also a 40 px coordinate grid on the prompt image after the blue block had been pointed at ~50 rows too low three times, and a place at a vacated origin restored to the recorded position after the free-region estimator drifted 4 cm from it) |
| v8 | both seeds: all twelve skills within 181 and 301 steps, evaluator 0/2 | the planner rotated by its own estimate of 35 degrees (true 23.5; `d61866f`: point for a reference orientation), and the T-block slid in the fingers during the roll: legs without an explicit gripper command echoed the measured finger width and took the clamping force off (`57a9fa7`: clamp while holding) |
| v9, v10 | both seeds: the block set aside vanished behind the arm | the clamp rule still saw the held track after the release, so the retreat closed the fingers and dragged the block to the arm's rest (`4f3a3f0`); two radius changes to a free-region arm-shadow exclusion (`6b5496d`, `8c18093`) chased that phantom and stay in as a harmless rule |
| v11 | seed 100000: last place swept the block 13 cm | the retreat lifted one 4 cm hop before moving sideways (`6619515`: lift to full clearance first) |
| v12 | seed 100000: full plan, 0/1; seed 200000: transport on an arm | the vacated origin's pixel was covered by the arm holding the other block and the destination was grounded 20 cm up (`6b3587f`: a pointed destination more than 8 cm above the table is traced along the camera ray to the table) |
| v13 | seed 100000: a shadow patch with a sideways normal ended the episode | (`3f90e84`: table-level patches are free regions); the grasp centroid moved to the top face after a probe showed it 0.2-0.4 cm from the true centre against 0.9-1.1 cm for the silhouette bounds, first with the top quartile (`e1e107a`, which leaned 2.6 cm toward the far, noisier side) then with an 8 mm band (`3f90e84`) |
| v14 | **seed 200000: evaluator 1/1**, 8 calls, 170 steps, zero retries, $0.15; seed 100000: hand-over regrasp missed the stem | (`6cc08d2`: regrasp where the place observed the block and search the depth image around it; a failed hand-over step resumes from that step rather than repeating the model's grasp) |

The first passing swap_T episode: grasp, place, grasp (with a right-to-left
hand-over), rotate +59 degrees against a true +53, place onto the restored
origin, grasp, rotate -58.5, place, done. `final_check.json` now records, at
the end of every episode, what public perception finds at each recorded origin.

Three more rounds brought the second seed through and fixed what each exposed:

| Run | Outcome | What it exposed |
| --- | --- | --- |
| v15 | **seed 100000: 1/1** (10 calls, 231 steps); seed 200000: full plan, 0/1 | the place at the blue block's origin matched the hand-over set-down 7 cm away: origins were matched most recent first within half the block's 12.5 cm length (`1d87ca8`: nearest origin within min(half extent, 3 cm) + 2 cm, set-down spots recorded as internal and never matched) |
| v16 | **seed 100000: 1/1** (8 calls, 169 steps); seed 200000: block lost on the last place | the place from the rotate hover corrected across 15 cm in bounded hops, each re-planning an arching path and taking its first 4 cm; the arm climbed 20 cm, swung, and the block slipped out (`33ebbc5`: a place more than 6 cm from its destination lifts, crosses in one leg and hovers first, as a transport does) |
| v17 | **seed 200000: 1/1** (8 calls, 154 steps, $0.16); seed 100000: a hand-over regrasp closed on nothing and the retries could not find the block again (`5875be8`: 24 px depth search, fall back to the projection, every hand-over failure retried) |

Each seed has now passed twice on the harness as of `5875be8`.

### Eight tasks, two seeds, on the swap_T harness

`runs/rmbench_aloha_eight_tasks_v2_20261010` (reasoning on, 24 settle steps,
single-command legs, retries re-pointed at the object; a first attempt at
twelve settle steps was stopped after three first-attempt grasp slips in four
episodes, none of which the old forty steps had ever shown):

| Task | 100000 | 200000 | Calls | Steps | Notes |
| --- | --- | --- | --- | --- | --- |
| observe_and_pickup | 1 | 1 | 2, 2 | 32, 31 | |
| place_block_mat | 1 | 1 | 12, 12 | 361, 362 | zero retries on both |
| press_button | 1 | 1 | 6, 12 | 55, 126 | |
| put_back_block | 1 | 1 | 5, 5 | 116, 117 | |
| rearrange_blocks | 1 | 1 | 6, 6 | 117, 118 | |
| swap_blocks | 1 (seed 100001) | 0 | 7, 5 | 264, 226 | the hand-over set the carried block down 6 cm from the block already in the middle tray and the regrasp knocked it away (`181bab6`: 6 cm clearance around a set-down) |
| blocks_ranking_try | 1 | 0 | 24, 28 | 646, 824 | seed 200000 ran out of the 72k token budget one press short of its fifth arrangement, with no repeated trial (`a512c55`: 200k) |
| swap_T | 0 | 1 | 8, 8 | 263, 237 | a slipped regrasp pushed the blue block aside and the retry's depth search picked the red block 24 px away (`174a753`: regrasp candidates are grounded and matched to the carried object's extents and heading) |

13 of 16; every failure was in the harness or its budget. Rerun on the fixed
code (`runs/rmbench_aloha_regression_fixups_20261010`): swap_blocks 200000
1/1 (7 calls, zero retries), blocks_ranking_try 200000 1/1 (29 calls, $1.03),
swap_T 100000 0/1 (a destination grounded on the arm where the depth under the
pixel was missing; `2b75aed` traces an elevated destination down to the table).

### swap_T placement precision (v18-v27)

With the hand-over and perception fixes in, swap_T passes about half its
single-seed runs; the rest end with one block 2.5-3.5 cm from its target,
outside the task's 2.5 cm. The harness's own place-time observation puts the
object 1-2 cm from the centre and it settles further once the arm withdraws.
What was added, each after a run that showed the need:

| Commit | Change |
| --- | --- |
| `8d7e27f` | a place seen off its centre fails as uncontained and is picked up and placed again (the existing released-place recovery) |
| `44c8dfc`, `f27fd08` | the strict bound (1.2 cm) applies where an object is put back on a recorded origin or on a surface; a free patch the planner merely pointed at accepts 2.5 cm; the last allowed re-place accepts 2.5 cm rather than ending the episode |
| `51e15a1` | hand-over set-downs are parking spots: exempt from the centre check, resumed with the regrasp once released, and kept within 6 cm of the middle |
| `9a566f4` | the 25 cm arm-shadow exclusion (added while chasing the dragged block) had been moving the planner's parking spots by 8 cm; it is 12 cm now, and a region place within the centre tolerance counts as contained even when the observed outline spills past the visible table edge |
| `1621a69`, `27bfa90` | recovery regrasps record internal origins (a re-place had converged on the misplaced spot) and re-parameterised retries complete the model's own request |
| `d8e01c4` | a vacated origin is judged by height: a table-level shadow, or the gripper hovering over the origin, no longer reads as the object still lying there |
| `6fb4819` | every origin match, not only an overridden centre, selects the strict bound |

Runs v18-v26 on seeds 100000/200000: 1/1, 0/1, 0/1, 1/1, 1/1, 0/1, 0/1,
0/1, 1/1 for seed 100000 and 0/1, 1/1, 0/1, 1/1, 0/1, 1/1, 0/1, 0/1, 0/1 for
seed 200000 (each 0/1 is a distinct harness defect listed above, fixed before
the next run). **v27 (`6fb4819`): 2/2** -- seed 100000 in 8 calls, 239 steps and
no retries; seed 200000 in 8 calls, 302 steps and one re-place that the strict
bound triggered. `runs/rmbench_aloha_swap_T_v27_20261010`.

Residual risk: the harness judges a place from its own observation, which is
1-2 cm from where the block settles once the arm withdraws, and the task
allows 2.5 cm; a wrist-camera check before release or a closed-loop nudge would
be the next step if swap_T proves flaky over more seeds.

All seven earlier tasks must be rerun on this harness before anything else:
single-command legs, twelve settle steps, the clamp and release rules, the
top-face centroid, the arm-shadow exclusion and the grid all touch them.

### cover_blocks on ALOHA (dev pilots v1-v16, 2026-10-10)

cover_blocks needs a 12 x 12 x 10.5 cm lid grasped by its small top handle,
lowered over a 4 cm block, then lifted off and put back where it stood. The
planner's plan was right from the first pilot; sixteen pilots fixed the
harness, each change after the run that showed it:

| Commit | Change |
| --- | --- |
| `2bf029e` | a grasp segment floating 2 cm above the table grows to the smallest SAM2 candidate reaching the table; a tall box's top is floored at its 95th percentile height; a held object wider and taller than the block it is pointed at is placed over it, on the table |
| `72b7699` | the prompt asks to point at the middle of an object's body |
| `233214b` | enclosing destinations carry table support; point-grounded objects are centred at top less half height |
| `b39e6df`, `842adae`, `69d6139` | transits come down to the hover, retry 3 cm lower when the arm does not follow, and tall objects hover with their top at most 15 cm over the destination (ALOHA cannot reach 1.07 m in front) |
| `38f981a` | websocket keepalive off: a slow simulator step let the server's 20 s ping close the socket and the evaluator waited forever |
| `c86a139`, `6a3989a`, `5c8828e`, `1cbda65` | a lid handle grows to the lid (or its body is extended to the table), and the grasp centres on the handle on top and takes its axes |
| `d80913e` | objects taller than 7 cm wait lifted over their grasp point instead of hanging at the rest position |
| `f52b62b` | a place that opened the gripper frees its arm even when it failed |
| `04452ac`, `e584850` | place verification looks at the object's middle height and ignores candidates whose top does not stand as high as the object |
| `1850870` | the post-release lift retries lower when the full clearance is out of reach |

v16: **2/2** (seeds 100000 and 200000, 12 calls each, $0.29 each).

Fixes from the running 8 x 10 eval (frozen at `2f849a3`), applied in the dev
branch: named `{row, col}` points against row/column swaps
(`562b017`), flat objects close from a stalled approach, arm switching
only to an arm that reaches (`f181618`), press hovers retry lower (`260d60b`),
hand-over set-downs keep clearance while both arms reach (`6a17ca9`), and a
failed rollout ends at once instead of idling to the step limit (`73ba421`).

### battery_try on ALOHA (dev pilots v1-v7, 2026-10-10)

The task note now states the rule plainly: the slot holds two batteries side by
side, each can lie either way round, and the dashboard needle swings over only
for the right pair of directions; the task is done when both lie in the slot and
the needle has swung. The planner records the combinations it has tried. No
`insert` skill was needed: grasp, `rotate` and `place` at a slot channel cover it.

| pilot | outcome | cause and fix |
| --- | --- | --- |
| v2 | planning | a seated battery could not be regrasped beside its neighbour; close across the long axis when the sides are crowded (`d21bed6`) |
| v3 | planning | rotate turned 87 degrees: the swapped grasp axes were used as the geometric axes; kept apart (`53e2358`) |
| v4 | execution | place verification rejected a seated battery as a flat patch; the flat filter now applies to regions only (`e5aebe7`) |
| v5 | evaluator fail | the right combination swung the needle, but battery A rested tilted on a wall and fell out; channels are centred between their walls (`a65ba31`) |
| v6 | planning | the recovery re-place re-grounded its destination with the battery lying in it and got the whole tray; the re-place now reuses the destination grounded before the miss (`4a328f4`) |
| v7 | **pass** | seeds 100000, 200000, 300000: 3/3 (9, 12 and 15 calls; $0.20, $0.29, $0.41) |

Rotate with a slot as reference aligns long axes (`5a85972`): a channel has no
front, so the held battery's long axis turns onto the channel's, and turning
end for end is an explicit 180-degree request.

The 8 x 10 eval frozen at `2f849a3` hung at `blocks_ranking_try` seed 600000:
that commit still used the websocket keepalive, which closed the socket and
left the evaluator in CLOSE-WAIT. The hung process could not be stopped from
the session, so a fresh 10 x 10 eval of all ten tasks started on `4a328f4`
(`runs/rmbench_aloha_eval10_4a328f4`, port 6001, otherwise the ALOHA point
config). Partial results of the frozen run: observe_and_pickup 7/10,
place_block_mat 9/10, press_button 10/10, put_back_block 10/10,
rearrange_blocks 6/10, swap_blocks 5/10, blocks_ranking_try 5/5 before the hang.

### 10 x 10 eval on `4a328f4` (2026-10-10)

`runs/rmbench_aloha_eval10_4a328f4` in the detached worktree
`.worktrees/rmbench-eval-4a328f4`: ten tasks, seed indices 0-9, ALOHA point
config on port 6001. Model calls cost $40 (cost_usd summed over the episodes).

| task | success | failures |
| --- | --- | --- |
| observe_and_pickup | 8/10 | wrong object picked (planning); a 1 cm vial missed while a black finger in the wrist view passed lift verification |
| place_block_mat | 10/10 | |
| press_button | 10/10 | |
| put_back_block | 10/10 | |
| rearrange_blocks | 10/10 | |
| swap_blocks | 5/10 | four hand-over set-downs 4-5 cm from the block in the middle tray (block lost); one set-down 1.4 cm off the other block's x, which the evaluator's two-blocks check (`|dx| < 3 cm` at equal height, any y) fails for good |
| blocks_ranking_try | 6/10 | pre-grasp stalled 2 cm short; final press read as stalled far above (observation one chunk behind); two places at the centre of a 10 x 26 cm merged surface, 8 cm off the row, so all six orders tested out of line (then the 20 min seed timeout); one server hang (timeout) |
| swap_T | 8/10 | partial T mask left the origin without a heading (rotate reference missing); pointed free region 16 cm away and out of reach |
| cover_blocks | 2/10 | the middle lid lands 2.5-2.9 cm off its block in most seeds (passes were within 1.8 cm); a lid that pivoted (rose 5 of 10 cm) passed lift verification; an empty-gripper re-place after a failed recovery regrasp; one episode with all places precise still failed (unexplained, see below) |
| battery_try | 3/10 | twice an empty-gripper re-place after a failed recovery regrasp; needle latched while a battery was held or lay tilted, and the planner credited the wrong arrangement (twice); a merged tray-plus-dashboard surface put a place 6 cm from the bay, out of reach; a battery knocked out of the slot; one server hang |

Fixes on the dev branch, not yet evaluated except where noted:

| commit | fix |
| --- | --- |
| `e056cae`, `b86e775`, `bb4774a` | hand-over set-downs: only spots both arms reach, clearance narrows 6/4.5/3/2 cm, the object's own row before any spot off it; an unseen set-down is followed by the regrasp, not another set-down |
| `c3af3a4` | a stalled pre-grasp over a near-square object (sides within 1.35:1 and 7 cm) tries the quarter turn |
| `fc7b47b` | a press checks a far stall once more before failing |
| `00bca5d`, `44ba4a8` | a place on a surface longer than 18 cm, or with more than 3 cm of relief, goes to the pointed spot |
| `9ac4edd` | a pointed free region is searched within the holding arm's reach |
| `8af170e` | a grasp is verified only if the object rises at least 60% of the lift (of 487 candidate-verified grasps in both evals only the pivoting lid falls below) |
| `bbd32ac` | a cover over an object takes a 1.5 cm centre bound (the loose 3 cm bound is for free patches) |
| `ae70ed3` | a failed recovery regrasp is retried before the place, never a place with an empty gripper |
| `6937c7a`, `1278351` | battery_try note: the needle reacts to directions wherever the batteries are and stays over; the left battery belongs in the left half |

A seat-height check for covers (`ab6ead6`) was reverted: the observed lid
centroid heights are bimodal from partial views (0.79 or 0.83 m for seated
lids in passing episodes), while the observed tops all stood at the seated
0.842 m.

Not fixed: the 1 cm vial (wrist-view false positive, about 1 in 100 grasps);
swap_T heading of a partially segmented T; cover_blocks seed 1000000 (the
evaluator needs every intermediate cover state registered, and a cover even
1 mm high makes the state undefined; not confirmed); two server hangs where
the policy server received an observation and never replied, with both
processes idle and nothing in the server log.

### Second and third evals (2026-10-10/11)

**Orphaned evaluator workers.** The sweep's per-seed wall-clock timeout
killed only the evaluator's main process. Its multiprocessing simulator
workers kept running and stayed connected to the policy server, feeding it
observations from the timed-out episode in the middle of the next one (a
swap_T episode was planned on a blocks_ranking_try scene). The two "server
hangs" of the first eval, and the hang of the frozen `2f849a3` eval, fit
this. Fixed in `c3fd264` (the evaluator runs in its own process group,
stopped on timeout) and `eda1182` (stopping a sweep stops its server and
evaluator group). Episodes that ran while an orphan was connected are not
counted below.

Second eval, `44ba4a8` (`runs/rmbench_aloha_eval10_44ba4a8`):

| task | success | notes |
| --- | --- | --- |
| swap_blocks | **10/10** | was 5/10; the hand-over fixes hold |
| swap_T | 8/10 | seed 100000 ran on an orphan's blocks scene; seed 700000 again a partial T mask (reproducible) |
| blocks_ranking_try | invalid | `00bca5d` put blocks 1.4 cm outward of their origins, gaps past the 13 cm limit; orphans connected |

The sweep was stopped during cover_blocks, whose re-places still re-grounded
their destination (see `693c29c`).

Third eval, `eda1182` (`runs/rmbench_aloha_eval10_eda1182`), per-seed
wall clock raised to 2700 s because a full six-order blocks_ranking_try
search takes over 20 minutes (the benchmark's own step limit still applies):

| task | success | failures |
| --- | --- | --- |
| blocks_ranking_try | **9/10** | a stalled recovery regrasp retried with the same arm (`d0f91ba`) |
| cover_blocks | 4/10 | four times a lid put back at the centre of a flat shadow patch 4-6 cm from its origin (`3ae0469`); twice the right arm's approach to the middle lid rejected three times (`964ef4b`; once on a rotated lid whose mask took in its shadow, not fixed) |
| battery_try | 6/10 | the empty bay grounded as the whole tray, twice (`c168dbf`); the bay rejected as not upward-facing (`1c3e565`); the planner read the needle as swung for the starting directions, which the task never accepts |

Fixes between the evals:

| commit | fix |
| --- | --- |
| `603c2a0` | a pointed spot on a surface inside a vacated origin restores the origin |
| `947263f` | an unseen place is followed by a pick-up near its destination, never a place with an empty gripper |
| `693c29c` | a re-place reuses the missed place's destination whichever arm holds the object |
| `f531cc8` | a centred place on a pointed surface spot counts whatever the merged segment's bounds |
| `d0f91ba`, `964ef4b` | a retried recovery regrasp chooses its arm again; an approach that never converges also switches arms |
| `3ae0469` | a part segment centred more than 2.5 cm from the vacated origin it was pointed in gives way to the origin |
| `c168dbf`, `1c3e565` | a surface with more than 1.2 cm of relief (one-plane mats and trays show at most 2 mm) places at the pointed spot, centred between channel walls; so does a low floor rejected for a sideways normal |

Final eval on `1c3e565` (`runs/rmbench_aloha_final_1c3e565`): cover_blocks
**4/10**, battery_try **6/10**. Regression on `47ce287`, three seeds each
(`runs/rmbench_aloha_reg3_47ce287`): observe_and_pickup 2/3 (the same
wrong-object seed as before), place_block_mat 3/3, press_button 3/3,
put_back_block 3/3, rearrange_blocks 3/3, swap_blocks 3/3,
blocks_ranking_try 3/3, swap_T 2/3, cover_blocks 0/3, battery_try 3/3.

Fixes after `1c3e565`: `2f969fb` (a pointed spot in a vacated origin always
restores it on the part path), `facf720` (point grounding falls back to a
SAM candidate that contains the pixel), `629a40f` (a restored origin's
support covers the object it held), `47ce287` (the last attempt of any
place takes the 2.5 cm final bound).

### Where each task stands (2026-10-11)

| task | best 10-seed result | commit |
| --- | --- | --- |
| observe_and_pickup | 8/10 | `4a328f4` |
| place_block_mat | 10/10 | `4a328f4` |
| press_button | 10/10 | `4a328f4` |
| put_back_block | 10/10 | `4a328f4` |
| rearrange_blocks | 10/10 | `4a328f4` |
| swap_blocks | 10/10 | `44ba4a8` |
| blocks_ranking_try | 9/10 | `eda1182` |
| swap_T | 8/10 (8/9 without the orphan-contaminated seed) | `44ba4a8` |
| battery_try | 6/10 | `eda1182`, `1c3e565` |
| cover_blocks | 4/10 | `eda1182`, `1c3e565` |

Model-call cost of all evals of this round: $76.6; dev pilots: $5.0.

### Open problems

- **cover_blocks, the middle lid in the left arm.** Whenever the left arm
  carries the middle lid (x near 0), the lid lands 2.5-11 cm off although
  the wrist reaches its commanded release exactly; the evaluator video
  shows the lid swinging in the gripper. The right arm places the same lid
  within 0.7 cm. Handle axes are detected (`track.json`), so both arms close
  across the same handle axis up to the 180-degree choice. With the
  top-down tilt set to 0 neither arm reaches the middle lid's pre-grasp.
  The cause is not found; the next step is a sim probe of the lid's pose in
  each arm's grip after lift.
- **cover_blocks, blocks dragged by slipping lid grasps** (seen in a video):
  two slipping grasps of a lid dragged its block out from under it.
- **battery_try**: a battery lying across the wall between the two bays
  cannot be regrasped by either arm; the right arm's transit with a rotated
  battery fails repeatedly; the planner twice misread the needle or the
  validity of a trial.
- **swap_T seed 700000**: the red T is segmented partially at its origin,
  so the origin has no heading for a later rotate (reproducible).
- **swap_T seed 200000 (regression)**: a blue T reported grasped and
  handed over had not moved; later steps reported success on the wrong T.
- **observe_and_pickup**: a 1 cm vial missed while a black finger in the
  wrist view passed lift verification (about one grasp in a hundred).

### 仿真回放定位的修复（2026-10-11，第二轮）

方法：用脚本模型（按原评测的决策文本逐条回放）驱动真实的 `build_runtime`，
在仿真里每步记录盖子与夹爪的特权位姿（仅诊断用，策略不读）。回放 reg3
cover_blocks 300000 的 12 个决策，复现了左臂放中间盖子偏 2.3 cm 和揭盖时
偏 7.8 cm 两个现象。

- `9c66870` **抓持偏移随手腕转动**。左臂接近中间盖子时停在离指令朝向约 8°
  处，抓起后的后撤又到达指令朝向；物体挂在法兰下方 12 cm 的指尖上，手腕一转
  盖子就横移 1.7 cm，放置按旧偏移计算于是偏 2.3 cm。battery_try 里 rotate
  半圈后偏心夹持的电池同理（第一次放置普遍偏 1.9-2.7 cm）。现在抬起时记录手腕
  朝向，放置开始时把偏移旋转到当前朝向。回放中同一放置误差 0.4 cm。
- `4ab8b8f` **正方形把手按面夹**。正方形轮廓的协方差是圆的，PCA 主轴方向随机；
  盖子的方形把手算出的方向偏了 11°，手指先碰两条棱，盖子绕棱摆到 16-25°，
  松手后滑出 7.8 cm。近正方形轮廓改用最小外接矩形的边方向。回放中盖子倾斜
  不超过 4°，放回原位误差 0.5 cm，三块盖子全部归位。
- 试过把抓取点下移到把手中部（最多 1.5 cm），接近不收敛（手指到不了），已撤回。
- `99e5707` **抬起验证比对颜色**。候选物与抓取前目标的平均 RGB 距离超过 90
  （真抓住约 29，黑手指对小瓶约 169）就丢弃该候选，退回头部相机或原位已空的
  判断。针对 observe_and_pickup 500000，可能也覆盖 swap_T 200000 的假抓取。
- `6314ac6` **局部掩码让位给整体**。swap_T 700000 的红 T，SAM2 最小的近优掩码
  只是一根横杆（0.69），整个 T 是 0.74；没有朝向时，改取包含该像素、面积不超过
  2.5 倍、顶高一致且有朝向的候选。探针确认该种子会取到整个 T。

随后在 `4ab8b8f` 上冻结代码，启动 10 任务 x 10 种子的跑分（两个并行 sweep，
GPU 0/1，端口 6002/6003）。

## Not yet done

- [ ] Spec section 8.1 ablation (A / B / C on seed 100000 plus four new seeds for
      `observe_and_pickup` and `place_block_mat`), on ALOHA, reported in
      `docs/RMBENCH_INITIAL_PILOT.md`.
- [ ] Reflect `next_point`, the recovery queue and the vacated-origin check in
      the spec (sections 3, 4.1 and 5.2).
- [ ] Decide whether identity confirmation returns in some form (spec section 10).
- [x] `put_back_block`, `rearrange_blocks`, `swap_blocks` and
      `blocks_ranking_try` pass on ALOHA (see above).
- [x] `swap_T` passes on both pilot seeds in one run (v27).
- [x] The three regression failures rerun on the fixed code (2/3; the swap_T miss led to v18-v27).
- [x] `battery_try` (v7, 3/3) and `cover_blocks` (v16, 2/2) pass on ALOHA dev pilots.
- [ ] A multi-seed sweep of all eight tasks on `6fb4819` or later, then the A/B/C ablation.
- [x] Lid grasping for `cover_blocks` (knob geometry, see above).

## 记忆消融：文字记忆 vs. 文字加画面（2026-10-12）

seeds 0–9，10 个任务，每格 100 局，ALOHA-agilex，规划器 `openai/gpt-6-astra`。

| 条件 | 提交 | 成功 | 花费 |
| --- | --- | --- | --- |
| `symbolic_visual_memory`（文字事件记录 + 历史画面） | 4ab8b8f（两局卡死在 e772e01 上重跑） | 93/100 | $23.2 |
| `symbolic_memory`（只有文字事件记录） | b27e671 | 91/100 | $16.97 |
| `no_memory`（不给任何历史） | f75f017（38 局）+ b27e671（62 局） | 0/100 | $15.62 + $14.40（f75f017 那次约 $11 浪费在无上限循环） |

配对：只有画面组成功 6 局，只有文字组成功 4 局，精确 McNemar p=0.75。差异集中在
observe_and_pickup（9/10 vs 7/10）和 cover_blocks（8/10 vs 7/10），都在随机波动范围内。

结论：RMBench 需要的记忆是"自己做过什么"的文字日志（`no_memory` 一步一调用、看不到自己的动作，
完全失败），历史画面没有可测的边际作用。RoboMME 上同样的对照为 +15.6 个百分点（p≈1e-5），集中在
需要记住瞬时视觉线索的任务。`symbolic_memory` 对应 RoboMME 实验里的 `none` 条件。

局限：每任务 10 局；seeds 0–9 在修 bug 时被反复分析过，正式结论需在未见过的种子上复跑两种条件。

评测工具改动：
- f75f017：超时的局杀掉 evaluator、重启策略服务器、挪开半截策略目录后重跑（最多 2 次）。
- b27e671：blocks_ranking_try / press_button 的调用上限 40 / 20（高于记忆基线的最大值 36 / 12）；
  超时前 5 分钟内策略 trace 仍在写入的局算作超时失败，不重跑。
- symbolic_memory 运行中 cover_blocks 300000 卡死一次，自动重跑后正常完成。卡在模拟器一侧，策略没有
  进行中的调用；日志里的 OIDN 报错在所有正常局中同样出现，不是原因，根因未明。

`no_memory` 补完后为 0/100：十个任务全部 0/10。press_button 与 blocks_ranking_try 每局都用满调用上限
（20 / 40 次），其余任务多在第 2–3 步就去抓已经拿在手里或已经移走的物体。补跑中有 1 次卡死，自动重跑。
