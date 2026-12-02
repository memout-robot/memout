"""Opt-in skill interface. It changes available control code, not memory images."""

from .prompt import render_code_messages


SKILL_API = """
SKILL-ENABLED CONDITION: reuse the frozen CPU-only public_skills module. Do not
reimplement motion/contact/grasp helpers from scratch. These functions are not
task policies; you still choose objects, interpret the demonstration, supply
explicit measured geometric targets and maintain task state in Python.

from public_skills import (Skills, components, metric_components, world_cloud,
                          PointTracker, robot_side_order, arc_waypoints, trace_path,
                          rod_candidates, box_candidates, advance_contact, insert_rod,
                          grasp_candidates, DOWN)

s = Skills(robot, observer=None)
robot.check_pose(xyz, rpy) performs a NO-ACTUATION robot-model screw-path check
from current measured joints. Returns {feasible: bool, duration: estimated path
seconds}; duration is NOT measured execution/wall time.
It uses only robot kinematics/limits/self-collision, NOT actor poses or scene
geometry. False means this local path failed, not global unreachability; True is
NOT scene collision clearance. No semantic goal or target is chosen for you.
Keep ONE persistent Skills instance for the program; recreating it loses local
grasp state. Refresh with s.observe(). For multiple rigid objects start with
metric_components: image adjacency does not imply a single physical instance.
- s.obs: latest public observation; s.observe() refreshes without stepping physics.
- s.move(xyz, rpy=None, gripper=None, max_steps=240, tolerance=0.006): measured
  free-space motion with bounded continuation. None gripper preserves the previous
  command, never silently opens a grasp. It raises on stalled/non-arrived motion.
- s.hold(steps=10, gripper=None): hold measured pose; every frame reaches observer.
  For a held object, use s.release/s.place to open with validation; directly opening
  via hold or raw robot calls is not a verified release and bypasses state checks.
- s.touch(surface_xyz, depth=0.018, travel_steps=40, hold_steps=12,
  rpy=None, observer=None, prepared=False): approach and close fingers, bounded downward stroke.
  Contact may stop Cartesian arrival. Returns contact_candidate/effect_verified/
  measured_z/xy_error; contact_candidate ALONE does not certify button activation.
  The optional observer callback can verify public visual effects during the stroke.
  For timed events, prepare an aligned nearby hover and close the fingers BEFORE
  waiting, then use prepared=True for a short stroke without a hidden approach or
  12-step closure delay. An invalid prepared pose is rejected before motion.
- s.pick(target, grasp_z=None, lift_z=0.16, rpy=None, approach_opening=None): top-down grasp of an explicit
  point/proposal, not a semantic object name. Uses observed grasp_yaw when supplied
  by a proposal; for unspecified rpy, chooses its pi-symmetric jaw pose nearest the
  current yaw. When measured top-face width/length permit BOTH pinch axes inside
  this Panda adapter's 80 mm aperture, ranks both axes and available openings by
  conservative observed finger-volume depth intersections. On equal scores keeps
  the measured short pinch; a smaller TCP yaw change does NOT prove joint-space
  reachability. Each axis still chooses the nearest pi-equivalent orientation.
  An explicit rpy is honored unchanged (important for rod/end transforms).
  For automatic jaw poses, preflights each geometric candidate and its pi-symmetric
  alternative BEFORE any approach. Uses the first locally reachable orientation;
  if none pass, stops without moving. TCP-nearest yaw alone can violate joint
  continuity. An explicit rpy is never silently flipped by this preflight.
  With observed nearby obstacle depth it considers extent + 12 mm clearance as
  well as full opening; partial extent alone must not narrow an isolated grasp.
  Fully spread fingers can hit a neighboring object during descent. Override
  approach_opening in meters, e.g. 0.08 for uncertain/partial geometry; this heuristic
  is not a collision-free grasp planner. Checks finger-width evidence after lift. That evidence alone is
  not proof of object identity; use observations and known target history as well.
  Refuses another pick while s.held exists. If lift fails, retains a grasp candidate
  with lift_verified=False; preserve it for recovery instead of silently reopening.
  A LOCAL pre-closure descent stall may retract vertically and try at most the
  second feasible axis, retaining the known target even if occluded. Large IK
  divergence and post-closure/lift failures are NOT masked by retry.
  Hover/approach failures abort with stage='approach': instability can move objects,
  so old geometry must not be blindly reused after such a failure. Returned
  approach_attempts and s.last_grasp_attempts retain candidate/error diagnostics.
- s.release(steps=16): explicitly open and REQUIRE measured finger opening. On
  failure, retain uncertain held state and restore closure; raises instead of
  claiming release. On success returns released/observed_opening/required_opening.
- s.place(xy, release_z=0.07, retreat_z=0.16): release a previously held object at
  explicit coordinates/height and retreat. Set release_z above receptacle walls.
  Occlusion/disappearance after release is not by itself evidence of failure.
  Uses measured s.release internally before clearing held state.
- components(observation, color, z_range=(0.003,0.4), min_area=6, camera='front'):
  RGB-D color/geometry proposals, each with position (top-surface xyz), extent,
  top, area, pixel=[col,row], bbox, grasp_yaw, grasp_width and grasp_length (measured
  top-face rectangle, meters; not a ground-truth object model). Colors: red/green/blue/purple/
  pink/yellow/cream/neutral. Optional mask=HxW boolean replaces color selection.
  These are NOT object ground truth. Adjacent same-color items may merge; reject
  unsuitable geometry or change the view rather than blindly choose largest area.
- metric_components(...) has the same main proposal fields and color/mask arguments,
  but clusters in metric world XY using depth; use it to split image-adjacent
  surfaces at different depths. It is still a geometric proposal, not object truth.
- grasp_candidates(observation, target, grasp_z, rpy=None, approach_opening=None):
  inspect the same at-most-two-axis geometric pinch plan used by pick. Each entry
  includes orientation, approach_opening, collision_points and clearance_observed.
  Zero observed collisions is NOT a collision-free guarantee, especially when
  clearance_observed=False or geometry is occluded. No task answer is selected.
- world_cloud(observation, camera='front'): calibrated HxWx3 visible surface points.
- robot_side_order(proposals): robot-right first, i.e. negative world y first;
  it is NOT the image-rightmost proposal.
- PointTracker({name: initial_xy}, max_displacement=0.06): public geometric
  association with positions/velocities/matches. update(list_of_xy) keeps targets
  across missing observations. It needs frame-by-frame visible motion; it cannot
  resolve arbitrary fully occluded swaps. Initialize names from your visual facts.
  register(unique_name, xy) registers newly observed unlabeled objects too. Track
  all visible objects participating in a swap, not only the requested colored ones.
- arc_waypoints(center_xyz, radius, start_angle, sweep_angle, spacing=0.008): explicit
  XY circle points. Positive sweep is counterclockwise in WORLD XY viewed from +z;
  angles are radians. This is not an obstacle planner or a semantic route action.
- trace_path(s, Nx3_waypoints, rpy=None, tolerance=0.006): measured waypoint following.
  You own clearance. Raised markers require their measured surface XY, not a ray
  intersection with the table. Use tighter tolerance for small target regions.
- rod_candidates(observation): geometric slender-rod proposals from RGB-D, including
  axis, length, width and two measured end positions/colors. Assumes horizontal
  rods on this adapter's z=0 support; do not treat partial geometry as ground truth.
- box_candidates(observation): raised tan top-face fits with center/top and four
  geometric face positions/outward vectors. This does NOT identify a remembered
  insertion side or locate a hidden hole.
- advance_contact(s, displacement_xyz, rpy=None, samples=24, steps_per_sample=5,
  confirmation=None): bounded arbitrary-direction stroke; reports achieved,
  blocked, goal_reached and effect_verified separately.
- insert_rod(s, rod_proposal, grasp_end_index, entry_xyz, inward_xy,
  confirmation=None, stand_off=0.025, depth=0.030, lift_z=0.20): top-down grasp of
  an explicit horizontal rod/end, rotation and bounded horizontal insertion search.
  YOU supply the observed entry/hole and remembered side; there is no task oracle.
  It reports visual verification only if confirmation(public_obs) returns true.

Register s.observer BEFORE movement when transient events matter. With an observer,
s.move streams each physics step instead of discarding intermediate images. You
can keep observed event facts in local Python state; no new model calls are made.
Retain previously measured static geometry through approach occlusion. Re-measure
objects that visibly move. No task-level oracle or hidden actor/evaluator API exists.
The same original chronological 24-frame demonstration and current RGB are supplied;
this interface does not add a new memory image, transcript, or retrieved episode.
"""

TASK_NOTES = {
    "SwingXtimes": "Right means ROBOT right (negative world y, image left). Visit right then left per repetition; release the cube before stopping.",
    "InsertPeg": "Interpret remembered insertion side in world/robot coordinates, not image left/right. Choose the remembered peg AND grasped end before controlling it.",
    "RouteStick": "Translate remembered left/right in the robot/world frame. Do not reverse a demonstrated clockwise/counterclockwise arc when translating a side word.",
    "VideoPlaceOrder": "The requested ordinal refers to chronological placements in the demonstration, not a spatial ordering of targets.",
    "PickHighlight": "The cue is a transient WHITE AREA ON THE TABLE around a highlighted cube, not necessarily the cube turning white. Observe it during approach, before it disappears. Do not confuse white spill from a neighboring disk with a highlight around the cube itself.",
    "StopCube": "Do not assume the moving cube is green: appearance varies. Prepare the button hover/closed gripper before waiting for the requested passage, then perform a short prepared contact stroke.",
    "PatternLock": "Grid markers are raised, not points on the bare table. Use measured marker geometry and a suitably tight arrival tolerance. Distinguish the demonstrated pattern from final robot reset motions.",
}


def render_skill_messages(task, goals, public, demo_sheet=None, feedback=None, feedback_image=None,
                          *, max_steps=2000, timeout_s=240):
    messages = render_code_messages(goals, public, demo_sheet, feedback, feedback_image,
                                    max_steps=max_steps,timeout_s=timeout_s)
    messages[0]["content"][0]["text"] += "\n" + SKILL_API
    if task in TASK_NOTES:
        messages[0]["content"][0]["text"] += "\nTask-language clarification: " + TASK_NOTES[task]
    return messages
