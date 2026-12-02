"""Developer rehearsal: public goal → numeric skill composition, no task oracle.

This task-specific composition is not itself a generic manipulation skill.
"""
import re
from public_skills import Skills, components, robot_side_order, DOWN


def main(robot, memory):
    skill = Skills(robot)
    goal = " ".join(str(s) for s in memory["goal_variants"])
    color = re.search(r"(red|green|blue) cube", goal).group(1)
    counts = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    match = re.search(r"motion (\w+) times", goal)
    count_word = match.group(1) if match else "one"
    count = int(count_word) if count_word.isdigit() else counts[count_word]
    cubes = [p for p in components(skill.obs, color) if 0.02 < p["top"] < 0.08
             and max(p["extent"][:2]) < 0.09]
    if len(cubes) != 1:
        raise RuntimeError(f"ambiguous cube proposals: {cubes}")
    neutral = components(skill.obs, "neutral", z_range=(-0.005, 0.08))
    print({"neutral": neutral, "cube": cubes, "goal": goal}, flush=True)
    features = [p for p in neutral if 0.02 < max(p["extent"][:2]) < 0.11]
    if len(features) != 3:
        raise RuntimeError(f"need three measured markers/button, got {features}")
    button = max(features, key=lambda p: p["top"])
    right, left = robot_side_order([p for p in features if p is not button])
    skill.pick(cubes[0])
    for _ in range(count):
        for target in (right, left):
            skill.move([*target["position"][:2], 0.10], DOWN)
            skill.hold(8)
    # Release without an extra target re-entry or unnecessarily low collision pose.
    skill.place(left["position"][:2], release_z=0.07)
    press = skill.touch(button["position"])
    return {"ok": True, "cycles": count, "press": press,
            "targets_robot_right_left": [right["position"], left["position"]]}
