# Adaptive formal evaluation: failure and repair ledger

This records first attempts, not post-hoc replacement successes. Formal root:
`runs/verified_skills_gpt6_adaptive_20261018/`. Main/RMBench are unchanged.

## v001 / VideoUnmask / test003

First attempt: failure, 193 physical steps, $0.1936175, controller
`1c8c80b32fa63a275520f25648ded5171f020b312bbd959d3895b7a2589b3d57`.
Correctly remembered and lifted the green cover. Failed while trying to park it
at caller-chosen `[0.24,-0.22,0.23]`, before attempting the red cover.
At failure TCP was `[0.1616914,-0.1632401,0.2194629]`, fingers remained closed on
the cover, and the attempted next IK step was rejected before physical actuation.
Public RGB shows the exposed green cube. Recorded motion was smooth (maximum
translation 8.0813mm/frame, rotation .0238903rad/frame), without a grasp drop.

Independent robot-URDF-only IK with the measured joints and actual Panda base
`[-.615,0,0]` could not solve the parking target over 100 starts (best residual
85.213mm). Nearby parking alternatives solve, but none were substituted into the
formal program. Attribution: `model_program`, caller-selected infeasible parking
without documented recovery; keep the failed episode and original cost.

### Separate developer bug discovered while diagnosing

`check_robot_pose` previously trusted MPlib screw `status=Success`. The returned
path for the unreachable parking target actually ended 83.034mm from the target.
Even feasible original preflights had 10.9–14.1mm integration residuals with
MPlib's default .1rad joint integration step. This is a real numerical API bug,
not an excuse to reclassify it as an agent memory failure.

Repair: integrate with .01rad joint steps, explicitly compute final robot-model
FK, transform the caller's pose into the robot base frame, and reject endpoints
beyond 3mm or .03rad. Invalid/non-unit quaternion output is rejected. Preserve
measured finger joints when assembling terminal arm configuration; do not move
the environment, read actor state, substitute targets, or call a semantic planner.
These are stricter than physical `Skills.move` arrival tolerances (6mm/.09rad).
The check remains a local numerical path check, not proof of global reachability
or scene collision clearance. Smaller integration can also reject a path formerly
accepted, so prior successes cannot automatically be retained.

Software regressions first reproduced the defect (wrong XYZ/orientation and
invalid quaternion accepted), then passed after the fix. Full software suite:
351 passed, 19 subtests. Three original successful controllers are replayed with
zero model calls in a separate `diagnostic_replay` stage. Compare model inputs,
frozen controller hashes and physical traces before deciding data reuse; changed
behavior requires separately labeled new-version evaluation. Diagnostic replay
never becomes another formal success or removes the first-attempt failure.

Replay results: all three still succeeded. test000 and test001 have byte-identical
model inputs, frozen controllers, physical commands, and every saved public RGB-D,
calibration, joint, finger and TCP observation (excluding changed preflight metadata).
Those two outcomes are eligible for reuse with this evidence. test002 changes its
selected jaw orientation after a stricter local-path rejection, despite identical
success and 140 steps. It is NOT eligible for unchanged-policy reuse and needs
separately labeled new-version evaluation. Evidence is retained under
`regressions/v002/reuse_audit.json`; original first attempts stay untouched.

## v002 / VideoUnmaskSwap / test000

First attempt: failure, 164 steps, $0.1669675, controller
`bbc62ac19bc89ee132f331742c5bc91c31a7065a24ecd5fe3d9a53e31c27cc82`.
Green cover correctly lifted, green cube exposed; no observed drop. Caller chose
parking `[.18,-.23,.22]` with measured yaw about .75965rad. Independent robot-only
IK (100 starts, actual base/current joints) found no solution, best residual
26.944mm. Nearby alternative positions had 39/37 valid solutions but were not
injected into the formal policy. Next IK step rejected before actuation; max
measured frame translation 7.91479mm, rotation .04777413rad, nearest-joint delta
.36610432rad. Full evidence in `v002/reviews/VideoUnmaskSwap/`.

Attribution: `model_program`, no parking feasibility check/recovery. No skill
source changes for this episode. This is still a formal failure, not a pass or
"infrastructure-only exclusion". Move on to VideoRepick using the same frozen
v002 implementation; the unfinished Swap family stays explicitly pending.

## v002_next_tasks / VideoRepick / test000

First attempt: official failure at step116, $0.2455425, controller
`f0635b4da3f5343726263e65dca64445009bb2a2fdb693e8256c4536d14ed99b`.
GPT explicitly selected the middle cube near `[116,104]`, but after the later
demonstration swap the required cube was near `[140,82]` (host-only evaluator
diagnostic, not model input). Geometry proposals and final RGB confirm that the
skill picked the middle cube that GPT requested, not some other cube. Evaluator
fails precisely during that wrong-object lift; source predicate rejects pickup
of non-target cubes. No IK error or drop recorded.

Attribution: `model_semantic`, identity tracking through the video swap. This is
the kind of model error the user permits; no hidden target correction, memory
addition or skill change. Preserve first-attempt failure and continue remaining
seeds after the documented host review releases the guard.

### VideoRepick / test005

Same semantic failure family: model explicitly assumes the later shuffle returns
the target to the rear/upper-middle position, chooses the smallest pixel row,
and successfully grasps that requested upper cube. The actual required cube is
at `[90,105]` after swapping (host-only diagnostic), still visible on the table
in the final RGB. Official failure occurs during the wrong-object lift, step113;
no IK rejection or drop. Attribution `model_semantic`, retain failure and
$0.2202175, no hidden answer correction or source change.

## Post-fix physical regression (v002)

Completed 2026-10-18 15:13 EDT: **39/39 physical checks pass**, zero model calls,
zero API cost. This is developer control validation, NOT evaluated-model memory
success: 16 motion probes (one per environment family), 11 historical failure
seeds and 12 explicitly supplied-semantic controls. The latter two groups yield
23 official task successes, not 39 memory-task successes.

Independent artifact audit: **39/39 evidence passes**, exact manifest coverage,
no source drift; 11,776 control steps and 14,374 full-video frames. Checks include
controller/source hashes, continuous action-step coverage, complete 20fps videos,
positive-allowlisted public observations, original memory fields, saved model-input
image equality and matching execution budgets. Evidence:
`regressions/v002/physical_rechecks/{manifest,progress,audit}.json`.

This validates the repaired implementation on those recorded cases, not arbitrary
future generated programs or all unseen contact configurations. New formal failures
still trigger diagnosis and cannot be excused solely by this regression score.

## First completed formal family

VideoRepick test0–9 under the same v002 source and prompts: **8/10 successes**,
versus historical Oracle condition 10/10. Failures are test000 and test005 above;
both model identity-tracking errors, no observed incorrect execution of the
requested grasp. No re-generation or hidden answer correction. Therefore do not
claim this condition matches Oracle performance even though its physical-control
regressions pass. Continue VideoPlaceButton with the same failure guard.

## v002_next_tasks / VideoPlaceButton / test000

Model-program perception guard failure before actuation: two observes, zero
physical steps. GPT's own `find_rings` detects the three correct magenta rings,
then rejects all because measured diameters 77.49–79.02mm exceed its invented
75mm maximum. Two also exceed its invented 250-pixel area maximum (262/288).
The provided `world_cloud` helper supplies calibrated geometry, not these
thresholds; observed dimensions are consistent with target geometry. No motion
skill was called. Retain failure and $0.18203; do not patch the generated code
and replace the first attempt. No common source change; resume after review.

### VideoPlaceButton / test001

Independent mask reproduction distinguishes the second case: all three candidate
regions pass the model's bbox/area filters (areas280/325/443), but their measured
XY extents 78.008/78.492/78.937mm exceed the same invented75mm maximum. All three
are therefore discarded before any robot motion. Attribution `model_program`,
retain $0.1853425 failure. Exact saved-input measurements are in
`v002_next_tasks/reviews/VideoPlaceButton/test001_proposals.json`.

### VideoPlaceButton / test002

Reproduced from saved public RGB-D after the guard paused at15:26EDT. All four
ring regions are detected, but spans77.344/78.813/79.094/79.192mm exceed the
generated75mm cap; the fourth additionally exceeds area350 (391 pixels). Other
bbox/height conditions pass. Two observes, zero physical steps, no supplied
motion/grasp skill called. Attribution `model_program`; original $0.18118 failure
retained. Evidence: `reviews/VideoPlaceButton/test002_proposals.json`.

### VideoPlaceButton / test003

Different generated-program error: `components` returns12 connected color
regions, three concentric colored regions at each of four marker centers. All12
pass GPT's size/area filter, but its code requires exactly4 without consolidating
concentric components. The API promises geometric proposals, not one object per
connected region. Zero actuation; attribution `model_program`, $0.1701925 failure
retained, no source change.

Additional zero-API replay of v001 VideoUnmask test003 under v002 confirms exact
equality of the full physical action trace and every saved public physical
observation, same controller/input, same193-step failure. Its original failed
outcome is eligible for cross-version reuse; `regressions/v002/reuse_audit.json`
now includes that evidence. This does not convert it to a success.

### VideoPlaceButton / test007

Generated area cap350 rejects the visible lower-left ring; three smaller rings
remain, followed by an exact-count4 guard. Saved-input diagnostic measurements
are in `reviews/VideoPlaceButton/test007_proposals.json`. Zero physics steps,
attribution `model_program`, original $0.1814925 failure retained, no source
change or target correction.

### VideoPlaceButton / test008

Same generated area-cap error, independently reproduced on this saved input:
`markers` retains two small rings (249/268 pixels) and discards the larger front
ring via area<=350, then requires three. Zero actuation, `model_program` failure,
$0.1684425 retained. Measurements: `reviews/VideoPlaceButton/test008_proposals.json`.

## VideoPlaceButton completed family

test0–9: **4/10 successes**, versus historical Oracle10/10. The six failures
(0,1,2,3,7,8) all have zero physical steps, attributable to generated perception
guards/region counting as diagnosed above. All four cases entering physical
manipulation completed successfully under the same frozen implementation.
This does NOT establish that the other six would succeed if their guards were
removed: latent target-identity or execution errors have not been tested. No
generated code or shared prompt was corrected and rescored. Continue VideoPlaceOrder.

## VideoPlaceOrder / test003

Generated area cap350 discards the visible target region near its own expected
pixel[121,132]; only distant small rings remain, so nearest-target association
fails. Exact mask/guard reconstruction is saved in
`reviews/VideoPlaceOrder/test003_proposals.json`. Two observes, zero physics;
`model_program` failure, $0.167205 retained. This does not establish whether its
unexecuted chronological target interpretation was correct. No source change.

### VideoPlaceOrder / test006

Four low marker regions are detected but discarded by generated XY spread<=75mm
before any physical action. Saved-input mask/guard reproduction:
`reviews/VideoPlaceOrder/test006_proposals.json`. Zero steps, `model_program`,
$0.177955 retained; no source or prompt change.

## VideoPlaceOrder completed family

test0–9: **8/10 successes**, historical Oracle10/10. The two failures (3,6) are
the zero-actuation generated perception guards above. Eight physical manipulation
attempts succeeded under the same frozen skill/control source; do not infer
counterfactual success for the unexecuted cases. Continue BinFill.

## Historical demonstration image integrity

Read-only comparison of the first33 completed formal demo contact sheets against
the historical Oracle `contact-sheet` condition finds **33/33 pixel-identical**.
Evidence: `historical_demo_sheet_audit.json`. This verifies those memory images,
not identity of prompts, action interfaces, call granularity or control history;
the overall conditions remain non-isolated. Later cases still need auditing.

## BinFill / test000

First attempt failed after277 steps, $0.2000425, while checking its deposit. This
is NOT evidence that `Skills.place` missed the bin: host-only official stage
transitions are pickup(step1)→deposit(step122)→press button(step227). Deposit was
already accepted before the generated program returned failure.

Read-only source confirms successful deposits increment the color counter and
move that cube out of the scene to[10,10,0]. Dynamic mode separately reveals later
cubes on a schedule. Final red cubes outside the bin therefore do not identify
the deposited cube. GPT's program uses "any nearby red outside, none inside" as
a failed-deposit condition without identity association and never presses stop.
Initial/final public images and observed release opening .079985m agree with
this diagnosis. Attribution `model_program`, invalid generated postcondition;
do not inject hidden counters/deletion behavior or claim untested button success.
Preserve first failure; no shared physical skill change is indicated.

### BinFill / test002

Same successful-deposit deletion misunderstood by a different generated check.
Official stages: first green pickup(step1)→deposit(step129)→second green pickup
(step236). Program requires at least3 green pixels inside the bin after release
and stops when the deposited cube is removed. Its own measurements show source
vacant, release validated and bin alignment error3.500mm. Four-green task stops
after one accepted deposit, not an observed failed physical deposit.
`model_program`, original316-step $0.2232425 failure retained, no source change.

### BinFill / test004

Official accepted deposit atstep221 (pickup1→deposit118→button221), but program
rejects because other green proposals are outside and none inside. It does not
associate those proposals with its selected source. Validated release opening
.0799853m; successful-deposit removal explains missing contents. Original269-step
$0.1833425 failed task retained (`model_program`); no tested button completion,
hidden-state hint or source change.

### BinFill / test006

First blue deposit accepted atstep187 (pickup1→deposit119→second pickup187).
Generated check requires≥5 visible bin-blue pixels and≤12 old-source pixels;
measured values0/0 fail only the visibility requirement. Carried blue was seen
(207 pixels), selected source becomes vacant, and accepted deposit is removed.
Original284-step $0.2217925 task failure retained as `model_program`; no source
change or hidden-state hint.

### BinFill / test009

Both required deposits accepted: pickup1→deposit114→pickup194→deposit385→button485.
Program records two valid releases and vacant sources, then wrongly requires no
other green cube outside the bin. Goal asks for two deposits, not clearing all
distractors. It stops without pressing the button. Original582-step $0.2641425
`model_program` failure retained; no dynamics repair or hidden-state hint.

## BinFill completed family (original v002 task prompt)

test0–9: **5/10 successes**. All five failures (0,2,4,6,9) occurred AFTER official
accepted deposits, due to generated visibility/distractor postconditions; none
provides evidence of an unsuccessful requested physical deposit. They remain
failed tasks, not excluded from the denominator. A task-only environment-rule
clarification was proposed asynchronously but was NOT implemented. The user
subsequently restricted changes to our planner adaptation and explicitly forbade
memory-harness improvements. The clarification proposal is withdrawn; source,
prompts, memory inputs and generated agent programs remain unchanged.

## Repair boundary confirmed by the user

Only our planner / low-level motion implementation may be repaired, after
evidence establishes a defect under a valid requested operation. Do not improve
the memory harness, historical frames, summaries, prompts, target selection,
agent-generated perception thresholds, counting or postcondition logic to rescue
agent failures. Preserve first-attempt failures and their costs. For a planner
repair, verify the fix and rerun affected experiments; reuse unaffected results
only with explicit evidence. Host-only diagnostic truth must never be added to
the agent inputs.

## PickXtimes / test001

Zero-actuation generated perception-count error: three raw connected purple
regions share one marker center (nested bbox20x16,12x9,4x3 near[140,93]). Code
requires exactly one region and falsely declares ambiguity, without consolidating
concentric color regions. Public initial RGB has one target marker.
`model_program`, original $0.188355 failure retained, no source/prompt change.

### PickXtimes / test004

Zero-actuation generated component-selection/guard failure. Nearest-centroid
selection picks the innermost 7-pixel target region (span12.452x9.070mm), then
rejects it for not spanning12mm on both axes. Outer marker span75.293x77.711mm is
present in the same observation. Exact reproduction and component measurements
are saved in `reviews/PickXtimes/test004_proposals.json`; initial RGB confirms
one concentric marker. Original $0.2171925 failure retained (`model_program`).
No planner, prompt, generated-program or memory change.

## PickXtimes completed family

test0–9: **8/10 successes**, historical Oracle10/10. Both failures (1,4)
occur before any actuation and are the generated concentric-region counting /
selection mistakes documented above. All eight physically attempted cases
complete successfully under the frozen planner/skills. The two unexecuted
cases remain failures; no counterfactual success is inferred. Continue MoveCube.

## MoveCube / test000

Zero-step generated target-size ceiling rejects the sole correctly localized
purple ring: width75.362mm / length79.266mm exceed its75mm limits. Initial RGB
and exact saved-RGBD reproduction (`reviews/MoveCube/test000_proposals.json`)
confirm the ring proposal; red cube passes its separate geometry filter. No
motion or planner call. Original $0.178155 task failure retained as
`model_program`; no memory, prompt, perception-program or planner change.

### MoveCube / test001 and evaluation hold

Zero-actuation generated ring-count failure. Three nested purple regions have
bboxes[103,90,20,17],[107,93,12,10],[111,96,4,3]; the program requires exactly
one connected component and exits before motion. Original $0.2661675 failed
outcome retained. Host review deliberately has `resume_evaluation=false`.

The user clarified that memory must not be improved and work must be confined
to planner adaptation. The generated-controller sweep remains stopped, with
no further paid calls authorized by this review. Its results stay a separate
combined generated-control condition, not a planner-only comparison.

## Interface audit after planner-only scope clarification

Read-only inspection establishes the following:

- Historical `scripts/run_multichoice_episode.py` asks Astra for JSON choice
  plus optional point on EVERY decision, retaining chronological demo/control
  contact sheets and textual action history. MoveCube test000 needed2 calls.
- `scripts/run_code_controller_episode.py` instead asks for one frozen program
  and makes no online model calls. Matching demonstration contact-sheet pixels
  alone does NOT establish matched memory exposure over later decisions.
- The official `OraclePlannerDemonstrationWrapper._apply_position_target`
  calls `choice_action_mapping.select_target_with_pixel`. That matcher reads
  candidate actors' true positions and projects them to the camera, rather than
  segmenting public RGB-D. Parameter-free options also capture fixed simulator
  objects in `vqa_options.py`; some actions use additional hidden task fields.
- `get_vqa_options` includes solve closures that call official semantic skills.
  Reusing those solve closures while replacing numerical IK would still call
  the Oracle policy and would NOT satisfy a custom-skill execution claim.

A replacement must preserve the original multi-turn model/memory interface,
dispatch only to our own skills, and explicitly declare whether official
truth-grounding is retained for a motion-only ablation or replaced with RGB-D
for an end-to-end no-object-truth condition. These are distinct protocols.
At that checkpoint the grounding choice had been requested, and no replacement
implementation or paid evaluation had started. The user subsequently resolved
the scope as described below; memory modules and vendor code remain unchanged.

## Approved correction: RAX-inspired development, ORIGINAL agent evaluation

The user clarified that RAX inspiration belongs to the skill DEVELOPMENT process,
not to changing the evaluated agent into a one-shot program generator. Preserve
the existing multi-turn JSON action/pixel loop and original memory; substitute
only our executor. New code lives in `robomme_skill_actions.py` and
`robomme_skill_executor.py`, enabled by `--executor verified-skills`. The original
Oracle executor remains the default. New formal test runs require explicit
`--formal` and refuse pre-existing output directories before touching artifacts.

Official target matching and simulator geometry privilege are retained and
disclosed. Official control `solve` closures are intercepted and NEVER executed;
numeric IK, official reset/demos and host-only evaluation remain. No task answer,
correct sequence/count or future event time is passed to the model or CPU skills.

The repaired task notes from the Oct12 baseline were not in the old main runner's
default four-note dictionary. They are now an OPTIONAL frozen configuration,
copied verbatim from the old records:16 task entries,558 decision rows checked,
zero conflicts/mismatches. This restores a prior experimental setting; no new
instruction was invented. Both executors accept the same notes file. The default
notes and memory renderer remain unchanged. A simulated two-decision API test
checks exact equality of both model requests across executor flags for identical
observations/history/notes, including the second control-history image.

### New-adapter development failures and fixes (zero API)

- Articulated buttons were initially treated as rigid Actors, causing a geometry
  exception at VideoRepick's final button action. Reproduced in a regression test;
  now measure the articulation's physical links. The complete3-pick/put/button
  replay then succeeds. Failed v004/v005 artifacts remain.
- The original public pick action opens the previous grasp before acquisition.
  Our lower-level Skills correctly forbids silently losing held state; the
  multi-choice adapter now explicitly lowers/releases the previous object before
  a successive pick. ButtonUnmaskSwap's consecutive picks pass without changing
  the model action sequence or injecting a target hint.
- The tool-push primitive initially left the tool held after pushing the cube
  onto its marker. The original action contract finishes with an open hand.
  Added regression tests and release at the low push pose BEFORE retreat; tool
  and closed-gripper push controls now succeed. v007 MoveCube/test001 remains an
  unsuccessful control; it was not overwritten/rescored.
- A fixed100-step replacement for StopCube's privileged wait made some desired
  contact times unissuable;20 steps still missed the valid window in a second
  timing control. A functional timing-resolution regression fails at20 and passes
  at10 steps. Our wait is now a fixed10 steps without task-dependent clipping.
  The original Oracle reads `steps_press`, which encodes the requested visit.
  DO NOT reproduce that answer lookup. Both explicit developer timing controls
  (test0 and1) now succeed at277/207 physics steps, with20/13 chosen commands.
  They are actuator controllability checks, NOT agent timing/memory successes.

### Verification cohorts and limits

`runs/planner_adapter_development_20261018/v007_matrix` retained15/16 successful
frozen historical-command task replays; StopCube failed because its old command
sequence relied on the removed privileged timing. Initial images/demo sheets in
the first15 completed cases are pixel-identical to the historical baseline.
Additional controls cover both insertion sides and all three MoveCube manners.

The v010 acceptance dispatcher was explicitly stopped after the second timing
control exposed the20-step quantization issue. Its six completed successful
controls were reconciled after the in-flight children finished; no artifacts
were deleted. Final validation is a NEW frozen v012 cohort with40 controls,
two base cases per family plus geometry/action branches and long-count cases.
StopCube uses separately labeled developer-supplied timing sequences. At this
entry the v012 cohort is in progress; do not read this paragraph as a passing
claim. All these controls have0 model calls/$0 and are separate from formal
GPT evaluation. Full coverage/stability must be reported only after checking
the final progress and artifact/source audit.

### Important: native task success did NOT pass the physical safety audit

v012 completed40/40 native task successes, but that is NOT a passing readiness
result. A frame-level audit found PickXtimes/test007 step797 had a134.001mm
TCP jump; the chosen IK branch changed by4.474rad norm (episode maximum4.683rad).
The environment had not reset: this occurred during the final button action,
after five successful pick/place cycles. The original raw40 success flags remain
unchanged, but `audit.json` explicitly marks physical safety and readiness FAILED.

Root cause: after repeated pi-symmetric cube grasps the wrist yaw was3.317rad.
Our button action unnecessarily forced absolute yaw0. The shortest Cartesian
rotation pushed the bounded Panda wrist toward a different IK branch; merely
sorting valid IK solutions by distance did not help when ALL were distant.

Fixes in the NEW adapter only (not legacy/RMBench/shared memory):

- Empty-hand button approach/contact preserves current wrist heading while
  keeping the downward approach. No task-specific correct object or event hint.
- `GuardedBackend` bounds each CONTROL-STEP joint-solution delta to0.25rad norm
  BEFORE actuation. Far-only "Success" results are rejected, never teleported.
  Bounded joint differences are not wrapped modulo2pi. Guard wrapping is scoped
  to one actuator step and restored in `finally`; whole-path screw preflights
  remain unrestricted by this per-step bound.
- Regression tests first reproduced the unwanted yaw reset and far-only IK
  acceptance, then passed with the fixes.

The zero-API v013 reproduction still solves PickXtimes/test007, now with maximum
TCP step6.106mm and maximum IK delta0.123605rad, with no rejected commands.
Because these are shared executor changes, final acceptance is a NEW v014
40-control cohort, not reuse of v012's native success aggregate. Its manifest
predeclares TCP-step<=40mm and IK-step<=0.25rad checks. Each completed case is
checked immediately and any task OR physical-sanity failure stops the dispatcher.
At this entry v014 is still running. No formal model evaluation has resumed.

## Final readiness result: v014 PASS, formal evaluation still on hold

Verified on2026-10-18 EDT (2026-10-19 UTC):

- **40/40 native task controls AND40/40 frame-level physical audits pass**,
  covering all16 families with at least2 cases each.38 controls replay frozen
  historical GPT action choices;2 StopCube controls explicitly supply timing.
  These are developer execution checks, NOT fresh GPT task/memory scores.
- All15 numerical operations, all8 PatternLock directions, all4 RouteStick
  actions and all5 MoveCube action labels (three manipulation manners) covered.
  Includes five repeated pickups and five-cube deposits, both insertion sides.
- **14,445 physics steps /16,977 video frames** retained. Maximum measured TCP
  translation per step, including the initial-to-first-step transition, is
  **10.558mm**; maximum selected IK arm-joint delta norm is **0.156151rad**.
  Predeclared limits40mm /0.25rad are satisfied. No rejected-actuation trace,
  missing control frames, source drift, model API calls or API costs.
- The separate auditor, `scripts/audit_multichoice_skills.py`, verifies source
  and command hashes, nonformal provenance, native outcomes, public snapshots,
  every physics step, dispatch coverage and20fps video completeness. It correctly
  rejects the old v012 cohort (39/40 physical evidence passes despite40 native
  successes), demonstrating that success flags cannot waive the physical check.
- **383 software tests +23 subtests pass**; RuffF and `git diff --check` pass.
  XML: `v014_acceptance/software_tests.xml`. Exact input audit:40/40 initial RGB
  and demonstration images/presence match the historical baseline. This verifies
  those images, NOT equality of subsequent trajectories or full historical prompts.

Evidence root:
`runs/planner_adapter_development_20261018/v014_acceptance/` contains
`manifest.json`, `progress.json`, `audit.json`, `initial_image_audit.json` and
per-case videos/actions/public observations. `readiness.json` records the gate.
No old failed controller, score, video or attempted episode was overwritten.

### What is ready, and what this does NOT claim

The original multi-turn Agent interface is connected to our executor. Use the
same frozen notes file and control-history option with either executor. No memory
module, contact-sheet renderer, extra summary, episode answer or model API behavior
was improved. The task notes are the prior archived configuration, not new edits.
Default Oracle runs and RMBench remain unchanged; the new executor is opt-in.

Simulator target/candidate geometry and the official demonstration/reset remain
privileged, as in the baseline. Official control solve closures are NOT called.
StopCube's privileged event-time clamp is NOT retained: fixed10-step waits may
increase decision/API cost and change timing outcomes, even though the Agent and
memory interface are unchanged. Do not describe this as a perfectly isolated
numerical-IK-only ablation or as end-to-end oracle-free perception.

This is sufficient to START a guarded formal evaluation, not proof of zero bugs
or100% model performance. A correct-target execution/planning failure must still
pause evaluation for diagnosis/repair; an Agent target/order/count mistake stays
a counted failure without memory/prompt rescue. Development used previously seen
test scenes, so future scores must be labeled adaptive/post-repair, not untouched
held-out results. **No new formal GPT evaluation has been launched; awaiting the
user's release.** Work remains on the isolated development branch, not main.
