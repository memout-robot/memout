# Wrist RGB-D Grasp Refinement Design

Date: 2026-10-08
Status: proposed for implementation
Scope: benchmark-independent grasp harness with an RMBench dual-Franka adapter

## Goal

Make a grasp use one stable object identity and one persistent grasp hypothesis from
initial observation through contact. The policy identifies the object semantically;
calibrated RGB-D computes and refines all metric quantities. After the robot moves to
a pre-grasp pose, the active arm's wrist RGB-D performs a bounded local correction
before the final approach.

Success means that the fixed `observe_and_pickup` seed can complete a live GPT-6
rollout without actor IDs, evaluator state, task-specific waypoints, or GPT-generated
pixels/coordinates. The design must remain reusable by another benchmark adapter that
provides calibrated RGB-D and end-effector state.

## Non-goals

- GPT does not output pixels, Cartesian offsets, poses, trajectories, or joint values.
- The local wrist refinement does not perform a new whole-image open-vocabulary
  search or silently select a different object.
- The change does not add task-specific object dimensions, locations, or oracle poses.
- The harness does not claim that its bounded Cartesian interpolation is independently
  collision-aware.
- This design covers grasp acquisition and verification, not insertion, pushing, or
  other contact-rich skills.
- The change does not alter RoboMME prompts, memory semantics, control behavior,
  experiment defaults, or previously recorded result formats.

## RoboMME isolation and compatibility

RoboMME is an existing experimental track and must remain behaviorally unchanged.
Wrist RGB-D refinement is opt-in through the RMBench adapter/configuration; adding the
new generic interfaces must not activate them for another benchmark implicitly.

- Existing RoboMME entry points and configurations continue to instantiate their
  current policy, grounding, memory, and controller components.
- No RoboMME task prompt or task-specific correction is modified as part of this work.
- `EpisodeHistory` retains its existing public behavior and ablation semantics.
- Generic tracking/refinement types may be shared, but RMBench-specific cameras,
  coordinate conventions, and Franka parameters stay behind the RMBench adapter.
- Imports required only for RMBench perception must remain lazy or adapter-local so a
  RoboMME run does not acquire new runtime dependencies.
- Implementation commits keep RMBench changes separable from unrelated RoboMME work.
- Before the RMBench simulator acceptance run, the existing RoboMME-focused tests and
  prompt/config regression tests must pass unchanged. Any RoboMME result difference is
  a release blocker unless separately reviewed and explicitly approved.

## Current failure

The current runtime grounds every target-bearing skill independently. In the live
GPT-6 pilot, a `reach` localized the intended slender white object correctly and moved
the left arm close to it. A following `grasp` discarded that localization and ran
Grounding DINO plus SAM2 again on the changed head view. The arm and table contaminated
the new mask: the estimated object extent grew from approximately
`4.6 x 8.0 x 9.5 cm` to `10.8 x 10.5 x 16.6 cm`. The resulting grasp point missed even
though GPT had preserved the correct object identity.

The current gripper state is commanded state rather than measured finger separation,
so a successful close cannot be inferred from proprioception alone. Public visual
tracking after lift remains necessary.

## Design principles

1. Acquire globally once, then track locally.
2. Preserve object identity separately from geometric estimates.
3. Treat the initial pose as a hypothesis with uncertainty, not a disposable point.
4. Use GPT for semantic confirmation and calibrated RGB-D for metric correction.
5. Bound every correction; a large disagreement triggers reacquisition rather than a
   large last-moment motion.
6. Keep policy-visible inputs and memory benchmark-independent and privilege-free.

## Components

### TargetTrack

A new benchmark-independent value object persists across compatible skills:

- stable track identifier;
- semantic query, optional part, appearance description, and coarse spatial hint;
- source camera and observation version;
- RGB-D mask bounding box and optional compact appearance crop;
- world centroid, top surface, extents, principal axes, and uncertainty;
- grasp position and orientation in the world frame;
- pre-grasp position and orientation in the world frame;
- lifecycle state: `acquired`, `pregrasp`, `refined`, `contact`, `lifted`, or `invalid`;
- provenance and quality diagnostics for every geometric update.

The track is serializable into runtime state. It is operational state, not agent memory:
the memory ablations continue to control only canonical event text and event images.

### GlobalTargetAcquirer

The existing head-camera Grounding DINO + SAM2 + RGB-D pipeline becomes the global
acquirer. It creates a `TargetTrack` and the complete grasp hypothesis before motion.

Acquisition must pass benchmark-independent quality gates:

- non-empty valid depth and calibration;
- finite geometry and uncertainty;
- mask not equal to, or nearly equal to, the whole image;
- no implausibly dominant support-plane footprint;
- a unique proposal under the supplied semantic/spatial description;
- a reachable pre-grasp for at least one permitted arm.

Failure returns structured evidence to GPT for a refined semantic description. It does
not move the robot using a low-quality pose.

### WristLocalRefiner

At pre-grasp, the active wrist camera performs local refinement:

1. Project the locked world-frame target and its uncertainty into the current wrist
   image using that frame's intrinsics and dynamic extrinsics.
2. Form a padded region of interest around the projected support.
3. Prompt SAM2 locally with the projected point/box. Do not run a new unconstrained
   full-frame instance search.
4. Prefer the connected component containing, or closest to, the projected point and
   reject masks that escape the local region.
5. Lift the local mask through wrist depth into world coordinates.
6. Estimate a refined centroid, top surface, principal direction, and uncertainty.
7. Compute `delta_xyz` and `delta_yaw` relative to the locked grasp hypothesis.
8. Accept only bounded corrections. Initial configurable limits are 3 cm translation
   and 15 degrees yaw; tests and pilot evidence may tighten them.

The wrist view is oblique. Raw wrist depth is never interpreted as vertical clearance.
All points are transformed into the world frame before height or pose calculations.

### Semantic confirmation gate

Once the robot reaches pre-grasp, GPT receives:

- the original target memory image and text description;
- the current head image;
- the active wrist image, explicitly labeled;
- the previous skill result;
- no metric coordinates from which it is expected to invent a correction.

It returns only a schema-constrained decision:

```json
{
  "target_confirmed": true,
  "grasp_part": "middle section",
  "reacquire": false,
  "reason": "appearance matches the locked target"
}
```

This call may confirm identity, reject it, request reacquisition, or refine the semantic
part. It cannot select a new distant instance or provide a motion offset. The result is
logged as a grasp subdecision and included in the eventual canonical grasp event; it
does not become a separate memory event.

## End-to-end flow

1. The runtime receives current multi-view public RGB-D, calibration, language, and
   robot state.
2. GPT emits one semantic `grasp` request. The prompt tells it that `grasp` owns the
   full pre-grasp/approach/close/lift sequence; a separate `reach` is unnecessary.
3. `GlobalTargetAcquirer` grounds the target in the head camera, validates quality,
   computes the grasp/pre-grasp poses, selects the shortest reachable arm, and creates
   `TargetTrack`.
4. The Franka skill moves to the locked pre-grasp pose in bounded Cartesian chunks.
5. On a fresh observation, GPT performs the semantic confirmation gate.
6. If confirmed, `WristLocalRefiner` uses the selected arm's wrist RGB-D to compute a
   bounded metric correction. If rejected, missing, ambiguous, or out of bounds, the
   arm backs out or holds safely and returns `REACQUIRE_TARGET`.
7. The skill applies the accepted correction at clearance, approaches the corrected
   grasp pose, closes for the configured settling steps, and lifts.
8. Verification searches first in the active wrist view and then in the head view,
   always near the expected tracked world position. It succeeds only if target motion
   is consistent with TCP motion within the configured tolerance.
9. One canonical event records acquisition quality, confirmation, wrist correction,
   execution, and verification. The event and post-skill frame enter memory according
   to the selected memory ablation.

## Track reuse and invalidation

- A `grasp` immediately following a compatible `reach` may reuse the existing track,
  but the preferred prompt emits `grasp` directly so one state machine owns the full
  sequence.
- Compatibility requires normalized semantic identity and overlapping appearance/part
  constraints; a spatial hint alone is insufficient.
- Robot motion does not invalidate a world-frame track. Missing calibration, a scene
  reset, a contradictory semantic confirmation, or a local correction beyond bounds
  does invalidate it.
- An invalid track can only be replaced through a new global acquisition from a safe
  pose.

## Failure handling

- `GLOBAL_GROUNDING_LOW_QUALITY`: do not move; ask for a refined description.
- `TARGET_NOT_VISIBLE_IN_WRIST`: hold at pre-grasp, optionally check the other public
  view for diagnosis, then back out/reacquire.
- `TARGET_IDENTITY_REJECTED`: back out and reacquire.
- `LOCAL_REFINEMENT_AMBIGUOUS`: back out and reacquire.
- `LOCAL_CORRECTION_OUT_OF_BOUNDS`: back out and reacquire; never clip a large error
  into an apparently safe command.
- `UNREACHABLE_TARGET`: report before approach and allow GPT to choose another arm or
  request reacquisition.
- `OBJECT_SLIPPED` / `UNVERIFIED_EFFECT`: report public verification evidence without
  inventing gripper contact.

The runtime also needs a configurable high-level decision/cost budget so a failed
rollout cannot make unbounded API calls. Exhaustion terminates the policy cleanly and
preserves partial artifacts.

## Interfaces and expected code changes

- Add benchmark-independent `TargetTrack`, acquisition, and refinement interfaces
  under `robomem.perception` or a focused tracking module.
- Extend the RMBench runtime state to persist the active track separately from
  `EpisodeHistory`.
- Extend `FrankaSkillMachine` with pre-grasp confirmation/refinement states and a
  structured request back to the runtime for semantic confirmation.
- Generalize grounding from a fixed `head` camera to an explicit calibrated view.
- Implement the RMBench wrist refiner using existing `left_wrist` / `right_wrist` RGB,
  depth, intrinsics, and extrinsics.
- Add prompt/schema support for the restricted semantic confirmation response.
- Preserve complete artifacts: global mask/geometry, wrist projection and ROI, local
  mask/geometry, correction, confirmation response, executed poses, and verification.
- Add decision and USD/token budgets to the runtime configuration.

## Testing

### Unit tests

- project a world target into synthetic wrist calibration and recover it through depth;
- select the local component nearest the projected support;
- reject full-frame, boundary-escaping, empty, and depthless masks;
- accept bounded translation/yaw corrections and reject out-of-bounds corrections;
- verify that oblique wrist depth is transformed to world height correctly;
- preserve, serialize, restore, reuse, and invalidate `TargetTrack` correctly;
- ensure semantic confirmation cannot carry metric coordinates;
- ensure memory modes receive the same canonical event boundary as before;
- terminate at the configured decision/cost budget.

### State-machine tests

- `acquire -> pregrasp -> confirm -> refine -> approach -> close -> lift -> verify`;
- each failure path holds or backs out without closing;
- no full-frame detector call occurs after a track is locked;
- only the selected arm's wrist drives local correction;
- the idle arm remains held.

### Cross-benchmark regression tests

- run the existing RoboMME-focused suite without changing its expected outputs;
- verify that importing and running the RoboMME path does not initialize RMBench
  detectors, SAM2, wrist refinement, or Franka components;
- snapshot representative RoboMME model messages and controller outputs before and
  after the RMBench implementation and require semantic equivalence;
- verify that all new refinement behavior remains disabled when the RMBench opt-in
  configuration is absent.

### Simulator acceptance

1. Reproduce the fixed seed with an offline deterministic semantic policy.
2. Confirm the wrist-refined pose physically lifts the correct target.
3. Run one live GPT-6 seed and require RMBench evaluator success.
4. Inspect saved global/wrist masks and the correction magnitude.
5. Only after the single-seed gate passes, expand to multiple seeds.

## Rollout and reporting

The first result is an engineering validation, not a benchmark score. Report the
global acquisition quality, wrist correction magnitude, number of GPT calls, token and
USD cost, simulator actions, grasp verification result, and official evaluator result.
Keep failed attempts and infrastructure errors separate from policy failures.
