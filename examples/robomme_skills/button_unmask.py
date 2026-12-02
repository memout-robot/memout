"""Developer task composition using public frame-by-frame geometric identity.

Instructions select colors; identity is initialized from the initial public RGB-D
and follows visible cover motion. No actor identities or swap schedule is read.
"""
import re
import numpy as np
from public_skills import Skills, components, PointTracker, robot_side_order


def main(robot, memory):
    skill = Skills(robot)
    goal = str(memory["goal_variants"][0])
    requested = re.findall(r"hiding the (red|blue|green) cube", goal)
    if not requested:
        raise RuntimeError("No public requested cube colors: "+goal)
    initial = {}
    for color in ("red", "green", "blue"):
        cubes = [p for p in components(skill.obs, color) if 0.015 < p["top"] < 0.065
                 and max(p["extent"][:2]) < 0.075]
        if len(cubes) != 1:
            raise RuntimeError(f"initial identity ambiguous for {color}: {cubes}")
        initial[color] = cubes[0]["position"][:2]
    buttons = [p for p in components(skill.obs, "neutral", z_range=(0.005, 0.08))
               if 0.02 < p["top"] < 0.045 and 0.035 < max(p["extent"][:2]) < 0.09]
    if len(buttons) not in {1, 2}:
        raise RuntimeError(f"ambiguous buttons: {buttons}")
    buttons = robot_side_order(buttons)
    tracker = PointTracker(initial)
    stable = [0]
    surface_z = [None]
    def track(observation):
        height=surface_z[0]
        # Top faces, not adjoining side walls, carry separate geometric identities.
        z_range=(0.042,0.12) if height is None else (height-0.015,height+0.020)
        covers = [p for p in components(observation, "neutral", z_range=z_range, min_area=12)
                  if 0.025 < max(p["extent"][:2]) < 0.105]
        if height is None and len(covers)>=len(initial):
            surface_z[0]=float(np.median([p["top"] for p in covers]))
            for p in covers:
                xy=np.array(p["position"][:2])
                if min(np.linalg.norm(xy-q) for q in tracker.positions.values())>0.04:
                    tracker.register("unassigned_"+str(len(tracker.positions)),xy)
        before = {k: v.copy() for k, v in tracker.positions.items()}
        tracker.update([p["position"][:2] for p in covers])
        drift = max(np.linalg.norm(tracker.positions[k]-before[k]) for k in before)
        stable[0] = stable[0]+1 if drift < 0.0015 and len(tracker.matches) == len(tracker.positions) else 0
    skill.observer = track
    print({"initial": initial, "requested": requested, "buttons": buttons}, flush=True)
    for button in buttons:
        skill.touch(button["position"])
        up = skill.obs["eef"][:3].copy()
        up[2] = 0.20
        skill.move(up)
    # Wait for observed motion to settle, without using privileged simulator time.
    for _ in range(300):
        if stable[0] >= 65:
            break
        skill.hold(1)
    if stable[0] < 65:
        raise RuntimeError(f"identity tracking did not settle: {tracker.positions}")
    skill.observer = None
    print({"tracked_positions": {k:v.tolist() for k,v in tracker.positions.items()},
           "last_matches": tracker.matches}, flush=True)
    for index, color in enumerate(requested):
        covers = [p for p in components(skill.obs, "neutral", z_range=(0.04, 0.12))
                  if 0.03 < max(p["extent"][:2]) < 0.105]
        if not covers:
            raise RuntimeError("No cover proposals after masking")
        selected = min(covers, key=lambda p: np.linalg.norm(
            np.array(p["position"][:2])-tracker.positions[color]))
        if np.linalg.norm(np.array(selected["position"][:2])-tracker.positions[color]) > 0.065:
            raise RuntimeError("Tracked target not grounded in a current cover")
        print({"pick": color, "proposal": selected}, flush=True)
        skill.pick(selected, grasp_z=selected["top"]-0.025, lift_z=0.20)
        if index < len(requested)-1:
            occupied = list(tracker.positions.values())+[p["position"][:2] for p in buttons]
            sites = [[x,y] for x in (-0.25,-0.10,0.05) for y in (-0.28,0.28,0)]
            parking = max(sites, key=lambda p: min(np.linalg.norm(np.array(p)-q) for q in occupied))
            skill.place(parking, release_z=0.09, retreat_z=0.20)
    return {"ok": True, "requested": requested, "tracked":
            {k:v.tolist() for k,v in tracker.positions.items()}}
