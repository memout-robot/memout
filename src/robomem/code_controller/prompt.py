"""Task-independent API documentation for generated RoboMME programs."""

import json

from robomem.policy.model_policy import encode_png


API_DOCUMENTATION = """Write a complete executable Python controller defining main(robot, memory).
This controller is generated for THIS SINGLE EPISODE, using the supplied images.
Use your visual reasoning now to infer the required demonstration facts and targets.
You may encode those inferred facts as constants in your code for this episode;
there is no requirement to reconstruct an entire demonstration tracker at runtime.
Use live observations to ground current geometry and verify effects. Prefer a small,
clear program to unnecessary general-purpose machinery for unseen episodes.
It runs once, frozen, without further model calls. You own perception, target
selection, grasp geometry, motion stages, task-state tracking and visual checks.
You may import numpy, cv2, math and standard CPU Python libraries. No simulator,
network, ground-truth state or task-level action API is accessible.

Numerical robot API:
- robot.observe() -> dict of numpy arrays, without advancing physics.
- robot.step_pose(position, rpy, gripper=1) -> dict; one physics/control step.
- robot.move_pose(position, rpy=None, gripper=1, max_steps=80, tolerance=0.006)
  -> dict; generic Cartesian interpolation in <=1.5 cm and <=0.12 rad increments,
  with numerical IK at each step. Stops on measured arrival after at least 8 steps,
  or max_steps. Check returned eef yourself: returning does not certify arrival.
  rpy=None preserves measured orientation at call start. No obstacle/semantic planner.
  It returns the FINAL observation only. For brief visual events, use step_pose in
  a loop, inspect each observation, and retain the relevant evidence in local state.
- robot.pixel_to_world(col, row, camera='front', z_plane=None) -> xyz meters.
  Back-projects observed depth (surface point), or intersects the pixel ray with
  the explicit horizontal z_plane. This neither segments nor identifies objects.

Observations: front_rgb, wrist_rgb (RGB uint8 HxWx3); front_depth, wrist_depth
(millimeters HxWx1); front_intrinsic, wrist_intrinsic (3x3); front_extrinsic,
wrist_extrinsic (3x4 world-to-camera [R|t]); eef (world xyz meters + XYZ RPY radians),
joints (7 radians), fingers (two actual finger joint openings meters), step.
No success flag or oracle subgoal is returned. Ended episodes stop on the host.
An IK rejection happens before a physics step. Preserve the grasp, inspect measured
state, and try a different nearby position/orientation or an intermediate pose;
blindly repeating an infeasible target is not recovery.

Frames: world +x forward from robot, +y robot-left, +z upward. In the fixed front
image, image-left corresponds to world-right (-y). RPY uses XYZ rotation in radians.
Gripper +1 opens; -1 closes. Typical initial downward TCP orientation is
[-pi,0,0]. Table plane z=0. TCP is the robot's panda_hand_tcp reference:
between fingertips for the gripper, or the tip reference for the fixed stick
embodiment. The fixed stick has no actuated gripper and ignores gripper commands.
TCP is not the wrist camera center. Depth returns visible surfaces, not object centers.
Workspace bounds: x,y in [-0.65,0.65], z in [-0.025,0.8] meters.
Budget: {physics_step_budget} physics steps and {controller_timeout_s} seconds of controller runtime. Respect it.
Gripper closure and release need physical settling; use held pose calls as needed.
Prefer safe approach, descent, closure, lift and retreat with measured checks.
Long reaches may exhaust a short max_steps budget before arrival. Compare measured
position to the goal, and continue in bounded segments when progress is visible.
Structure code as stages returning measured checks. Log failed preconditions and
return a dictionary containing ok, stage, reason and measured values; do not
silently return or suppress an exception with no diagnostic explanation.
Validate visual components using their hue/saturation, spatial extent and observed
height above the support surface; broad channel ratios alone can merge an object
with a similarly colored support surface. Log candidate measurements on failure.
If a target is occluded after approach, already measured static geometry can remain
useful; do not mistake missing pixels for an object moving. Re-localize moved objects.

Memory: memory['demonstration_sheet'] is the SAME sparse chronological 6x4
contact sheet attached here, when a demonstration is present. memory['goal_variants']
is a numpy string array containing the official instructions. Python local state
may track facts inside this episode. Each run starts with a new empty workspace.
The initial contact sheet and current front image are the model's only visual
inputs. Any later perception must be implemented by your code on robot.observe().
Return Python code only, preferably a single python fenced block.
"""


def render_code_messages(goals, public, demo_sheet=None, feedback=None, feedback_image=None,
                         *, max_steps=1300, timeout_s=180):
    state = {"goal_variants": goals, "initial_eef": public["eef"].tolist(),
             "initial_fingers": public.get("fingers", []).tolist(),
             "image_size": list(public["front_rgb"].shape[:2]),
             "front_intrinsic": public["front_intrinsic"].tolist(),
             "front_extrinsic": public["front_extrinsic"].tolist()}
    documentation=API_DOCUMENTATION.replace("{physics_step_budget}",str(max_steps)).replace(
        "{controller_timeout_s}",f"{timeout_s:g}")
    content = [{"type": "text", "text": documentation + "\n" + json.dumps(state)}]
    if feedback is not None:
        content.append({"type": "text", "text": "DEVELOPMENT ONLY: prior attempt feedback\n" + feedback})
    if demo_sheet is not None:
        content.append({"type": "text", "text": "DEMONSTRATION MEMORY (chronological contact sheet):"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64,"+encode_png(demo_sheet)}})
    content.append({"type": "text", "text": "CURRENT FRONT IMAGE:"})
    content.append({"type": "image_url", "image_url": {
        "url": "data:image/png;base64,"+encode_png(public["front_rgb"])}})
    if feedback_image is not None:
        content.append({"type": "text", "text": "DEVELOPMENT ONLY: final public frame of the prior attempt:"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64,"+encode_png(feedback_image)}})
    return [{"role": "user", "content": content}]
