# RoboMME verified skills implementation plan

> Execute directly in this session using executing-plans and TDD. User explicitly
> requested autonomous developer execution, no subagents and no paid model calls;
> do not add approval handoffs or a separate reviewer API call.

**Goal:** Repair and physically validate reusable skills before another evaluation.
**Architecture:** Local developer program → frozen bundled skills → existing sandbox
→ public numerical robot service. Preserve the model-driven runner's old defaults.
**Tech stack:** Python, NumPy, OpenCV, SAPIEN/RoboMME, bubblewrap, pytest.
**Spec:** `docs/superpowers/specs/2026-10-18-robomme-verified-skills-design.md`

## Constraints and review focus

- No GPT/Opus or subagent calls, no formal/test executions, no Oracle task actions.
- Preserve demonstration input and observation filtering; no hidden target shortcuts.
- Contact versus failed free-space arrival; gripper state across retries; occlusion
  after approach; stale geometry after moving objects; consistent robot/image left.
- Acceptance must disclose failed or missing coverage rather than promote one seed.

## Task 1: Local developer execution

- [x] RED: CLI rejects local test/formal/replay/feedback combinations; local source
  loads/bundles without constructing a provider/model. Test with no credential.
- [x] GREEN: `--local-program` runs train/val only, writes source provenance,
  zero usage and full existing artifacts. Implement `bundle_local_program(path)`.
- [x] Run targeted and complete suites; commit entrypoint and tests.

## Task 2: Reusable public skills

- [x] RED: calibrated geometry, permissive low-saturation color proposals, static
  target retention, bounded measured motion, contact not mistaken for free-space
  arrival, preserved gripper state; invalid/no-progress actions fail explicitly.
- [x] GREEN: `skills.py` exports CPU-only public geometry/perception helpers and
  `Skills(robot)` methods observe/move/hold/touch/pick/place with diagnostics.
- [x] Use local programs to reproduce and repair actual motion/contact failures.
- [x] Add a regression for each discovered generic bug; retain all run artifacts.

## Task 3: Frozen rehearsal and acceptance

- [x] Compose skills into developer rehearsal programs; record where task selection
  or demonstration interpretation came from, separately from primitive correctness.
- [x] Freeze code; run unattended train/val multi-seed cells, not paid evaluations.
- [x] Record per-skill and all-16-family coverage; report exact non-successes.
- [x] Run full suite, source/secret/oracle boundary review and git whitespace check.
- [x] Commit changes; write `docs/ROBOMME_VERIFIED_SKILLS_ACCEPTANCE_20261018.md`
  with PASS/FAIL/NOT VERIFIED gates, costs (zero API), seed/hash/video evidence.
- [x] Stop before formal evaluation; user will decide tomorrow.

## Ledger

- Scope ruling: user's explicit overnight/autonomous instruction supersedes skill
  approval handoffs and final-review delegation. Execute directly, no extra calls.
- Baseline checkpoint: original formal run is complete, 68/160, $42.6809125;
  formal service inactive. No runtime method modifications were made to that run.
- Task 1 complete: local execution/bundling, explicit coding-agent provenance,
  no provider construction for local programs, and locked skill-library test gate.
- Task 2 candidate implemented: measured motion/contact/top-face yaw/metric RGB-D,
  public PointTracker, explicit rod/box geometry, bounded insertion, numerical arcs
  and path tracing. Software regressions were observed RED before GREEN.
- Development physical evidence: six core task families have val 0–9 rounds at
  10/10; InsertPeg val0/3, PatternLock val0/3 and RouteStick val3 have successful
  executions. PatternLock/RouteStick val3 task parameters used host-only diagnostic
  feedback; these are supplied-semantics control checks, not memory evaluation.
- Task 3 in progress: freeze candidate and run 133-item independent val acceptance
  via `scripts/run_skill_acceptance.py`: 48 probes (val10–12), 70 task compositions
  (val10–19), 15 supplied-semantics repeat checks. No code edits during the batch.
- Final acceptance report: `docs/ROBOMME_VERIFIED_SKILLS_ACCEPTANCE_20261018.md`.
  Default artifact root: `runs/verified_skills_acceptance_20261018`.
  Any failure or missing required artifact keeps the overall gate FAIL.
- Candidate v1 completed 130/133, FAIL. Original failures retained: BinFill/11
  (1300-step developer budget), ButtonUnmaskSwap/11 (empty identity + joined side
  surfaces), StopCube/18 (closure delay during early requested passage). All three
  passed repaired r9 regression, not counted as independent generalization.
- Boundary fault injection found and fixed: jammed release, destructive second
  pick, lost candidate after lift failure, and accidental yaw reset during place.
  Regression suite now 309 tests and 11 subtests PASS; Ruff F and diff checks PASS.
- Added supplied-semantics action checks for remaining six families and InsertPeg
  val4 palette/opposite face. All pass development; MoveCube r10 occlusion failure
  remains, repaired r11 succeeded using saturated-red tabletop geometry.
- Candidate v2 protocol: 48 probes on val20–22, 70 task compositions on val20–29,
  36 repeated supplied-semantics checks = 154. Freeze commit before running into
  NEW root `runs/verified_skills_acceptance_v2_20261018`; no source edits mid-batch.
- Candidate v2 completed 152/154, FAIL: only BinFill val20/23, image-connected
  surfaces incorrectly merged. Provisional metric proposals passed both retained
  failed seeds. Independent audit confirmed exact jobs/source/input/observation
  boundaries; the zero-step failure correctly failed full-control video evidence.
- Candidate v3: use metric proposals for BinFill, recommend geometry-first multi-
  object association and persistent Skills state in API docs. Freeze and run
  159 checks in `runs/verified_skills_acceptance_v3_20261018`: new val30–39 task
  seeds, 48 probes, 36 supplied-semantics repeats and five known failed regressions.
  Auditor is separate and read-only with respect to robot/model execution.
- Candidate v3 interrupted deliberately after 16 successful probes, BEFORE task
  compositions: interface audit caught hardcoded 1300/180 prompt budget despite
  the verified 2000/240 runtime. No source edits occurred while its service ran.
  Fix prompt runtime injection and skill-only defaults, preserve legacy defaults.
  Candidate v4 repeats full 159-item protocol in NEW v4 output root, val30–39 task
  cases remain unused for development. Disclose repeated primitive probes.
- Candidate v4 completed 157/159, FAIL; artifact audit 159/159 but controls failed
  ButtonUnmask/39 (long canonical wrist rotation), PickHighlight/38 (full aperture
  hits neighbor). Public-geometry prototypes isolated nearest pi jaw symmetry and
  aperture preshaping; yaw-only does not fix highlight, aperture-only does.
- Add RED regressions before shared pick changes; preserve explicit rpy and allow
  explicit approach aperture. Recheck exact failed seeds with production examples.
  Candidate v5 will freeze full 161-item protocol, new task val40–49, and all seven
  failed-seed regressions, into NEW `runs/verified_skills_acceptance_v5_20261018`.
- Unconditional pre-shaping caused isolated-cover regression in r12; revised it
  to require positive visible nearby-obstacle depth. Keep full opening otherwise,
  including missing depth. r13 production programs passed exact ButtonUnmask/39
  and PickHighlight/38 failures (672/549 steps). 323 tests + 11 subtests PASS.
- Candidate v5 stopped after 104 completed / 103 passes; BinFill/46 has accurate
  front/wrist position but the pinch axis points into the neighbor. Preserve
  termination metadata and failed frozen control, not a completed acceptance.
- Shared geometric grasp candidates now expose measured top width/length, rank
  feasible pinch axes and aperture by observed finger-volume points then yaw,
  and allow at most one local pre-closure retract/alternate-axis retry. Explicit
  rpy is preserved; large divergence/lift errors are not swallowed. r14 checks:
  Bin46, Button39, Highlight38, Bin23, Insert3, Swing4 all PASS. 327 tests + 11 subtests.
- Candidate v6 final ENGINEERING REGRESSION (not held-out memory evidence): all
  50 val episodes for 7 compositions =350, 48 probes, 36 supplied-semantics checks,
  8 known-failure repeats =442. Interleave families per episode, regressions first.
  PickHighlight's validation-only bounded repeat now respects 1850/2000-step budget
  rather than the obsolete 1120-step cap; its interpreter is not in model memory.
- ACTIVE frozen v6: commit `983db1c2146578c19ce61a3dc128278333b7531c`, service
  `robomem-skill-acceptance-v6-20261018.service`, root
  `runs/verified_skills_acceptance_v6_20261018`, started 2026-10-18 about 04:41 EDT.
  Do not edit hashed source while running. Eight failed-seed regressions and all
  48 probes have already passed; continue monitoring until all 442 finish.
  `software-tests.xml` records 327 tests / 11 subtests PASS on this frozen source.
- Remaining completion actions: inspect ALL failures; only if complete run
  `python scripts/audit_skill_acceptance.py runs/verified_skills_acceptance_v6_20261018`,
  require exact source/manifest/image/budget/video/public-observation/zero-usage
  evidence; finalize per-family PASS/FAIL/NOT VERIFIED report, rerun relevant final
  verification, commit documentation. No formal API evaluation or push/merge.
- Read-only midrun audit: first 198 cells have complete evidence, zero source
  drift; every core family has one controller hash across episodes.
- Additional physical fault injection (outside 442): force known-colliding first
  grasp axis for BinFill/46, then unmodified shared pick recovery executes after
  3.34 cm descent stall, retracts and switches axis. Official success at905steps;
  normal candidate order718steps. Evidence root
  `runs/verified_skills_extra_20261018/forced_physical_retry/diagnostic/BinFill/val046_rep0`.
- v6 running has BinFill/val30 failure during PRE-GRASP HOVER (open fingers), not
  lift. Equal-clearance axes ranked by minimum TCP yaw chose a numerically unstable
  long axis; short axis first passed developer probe770steps. New RED tests ask
  to retain default short pinch on clearance ties and record/abort hover errors.
- Rejected generic hover-retry prototype: IK instability moved target~6.7cm; blind
  stale-coordinate recovery empty-grasped and correctly failed finger-width check.
  Do NOT implement the speculative hover-auto-recovery test; revised it to require
  abort without unsafe second axis. Preserve local descent-only recovery/safety.
- Wait for frozen v6 to finish/audit before any hashed-source edits. Then fix only
  clearance-tie ranking, approach-error diagnostics, add Bin30 to failed regressions,
  run production focused checks and NEW full-v7 regression. Formal still forbidden.
- v6 complete:441/442, FAIL, only BinFill/30. Independent artifact audit442/442,
  exact manifest coverage and source hashes match; cannot label control PASS.
- Revised candidate ranking: collisions first, retain default narrow pinch on ties,
  then pi-equivalent yaw choice. Do NOT add unsafe hover auto-retry. Record
  approach-stage errors and abort. Added red/green safety regressions; video audit
  now checks writer-reported total frames exactly, not only minimum control length.
- r15 production focused checks PASS: Bin30/769steps, Bin46/718, Button39/672,
  Highlight38/461. 331 tests and11subtests PASS, Ruff F and diff check PASS.
- Freeze v7 and run NEW `runs/verified_skills_acceptance_v7_20261018`, full 443:
  350 core task val0–49,48probes,36supplied-semantics,9known-failure repeats.
  New Bin30 repeat runs FIRST. No source edits during the batch; no model API.
- ACTIVE v7 frozen commit `f8486448cce9753ee90c0b4821ba60897abdd4c4`, service
  `robomem-skill-acceptance-v7-20261018.service`, root
  `runs/verified_skills_acceptance_v7_20261018`, started about05:41EDT.
  Nine failed-seed regressions all passed;48probes all passed; full350-core-cell
  +36supplied-semantic checks remain in progress. NO hashed-source edits now.
  Frozen-source `software-tests.xml` records331tests/11subtests PASS.
- Read requesting-code-review skill and its full reviewer template. Per user's
  no-extra-agent/model policy, perform direct read-only self-review, not delegation.
  Reviewed complete runner diff, acceptance coordinator, auditor, public API and
  isolation path. Final report must distinguish skill execution PASS from unrun
  model-generation/memory accuracy. Stay on new branch, do not merge/push/evaluate.
- v7 STOPPED after observed PickXtimes/3 hover failure; last completed110/111 pass,
  termination.json preserves the stop. No source edits until the unit was inactive.
- Root-cause diagnostic called the original MPlib IK unchanged and reproduced
  exactly849steps. At498 first solution distance6.323rad vs nearest1.156; at751
  first6.281vs nearest0.131. Vendor numerical wrapper blindly takes unsorted first.
- TDD added nearest-valid-arm-solution ordering, bounded Panda joints not periodic,
  invalid-output rejection, finger independence, old-backend opt-out and explicit
  verified opt-in. Original defaults/vendor files unchanged. No semantic planner.
- r16 production focused PASS: PickX3/1012steps,Bin30/769,Bin46/718,Button39/583.
  Whole suite338tests/11subtests PASS; RuffF/diffcheck PASS.
- Freeze NEW v8 with444checks (add PickX3 to failed regressions). Run from scratch,
  no hashed-source edits while active; audit full outputs before any PASS claim.
- v8 STOPPED at121/122 after PickXtimes/8 hover failure703steps; all original
  evidence and termination.json retained. Source edits only after unit inactive.
- At original step503, wristq7=2.646rad. No-actuation screw diagnostic fails for
  yaw=-pi and succeeds for pi-equivalent0 at3.506estimated seconds. This is local
  robot kinematics, not hidden actor state or a semantic Oracle call.
- TDD new check_pose bounded-geometry-only RPC; explicitrpy required, legacy
  disabled, no physics step, no task info. Worker receives only pose_check scalars.
  Automatic pick preflights original/pi-equivalent poses before actuation; checks
  again from current joints after local descent retry. All-unreachable aborts
  without motion; explicit rod/insertion rpy is not silently flipped.
- Initial r17 focused physical checks6/6 PASS: Pick8/796,Pick3/927,Button39/583,
  Bin30/769,Bin46/718,Highlight38/461. r18 repeats after final retry-seed cleanup
  and includes explicit InsertPeg3 and Swing4 before freezing full v9/445checks.
- r18 final shared implementation8/8 PASS: Pick8/796,Pick3/927,Button39/583,
  Bin30/769,Bin46/718,Highlight38/461,Insert3/364,Swing4/394. Additional software
  guards ensure explicit rod rpy bypasses automatic flipping and local descent
  retries preflight from the NEW actual joint seed, not cached old feasibility.
- Freeze v9, full445:350core,48probes,36supplied-semantics,11failed regressions.
  Source unchanged during full batch; no paid API, subagents or formal/test runs.
- FINAL v9 PASS: frozen d53e11f0f64480e9a97adf5c47d0a75919fcfd76, full445/445,
  core350/350 (7families x50), probes48/48, supplied36/36, failedregressions11/11.
  All397 non-probe cells official-success; raw445 includes repeated/probe cells,
  unique(task,episode)=381, not445 independent memory episodes.
- Full independent artifact audit445/445 PASS, exactmanifestcoverage and no source
  drift;204083video frames,88686public snapshots checked. Source stays frozen.
- Post-batch physical fault injection also PASS at905steps: force known blocked
  axis in Bin46, local3.34cm stall, measured retreat, NEW-seed preflight, second
  axis reached; stderr confirms actual recovery. Separate from445normalchecks.
  Direct audit_cell integrity checks all PASS for this extra, no extra model call.
- Fresh final software345tests/11subtests PASS (final-software-tests.xml), RuffF
  and whitespace PASS. API0; formal/test NOTRUN/locked. All acceptance processes
  exited; retain branch/worktree, no merge or push, await user's evaluation approval.
