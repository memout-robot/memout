"""Developer composition: explicit public color/count and repeated pick/place."""
import re
import numpy as np
from public_skills import Skills, components


def main(robot, memory):
    skill = Skills(robot)
    goal = " ".join(str(g) for g in memory["goal_variants"])
    color = re.search(r"(red|green|blue) cube", goal).group(1)
    numbers = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6}
    match = re.search(r"action (\w+) times", goal)
    word = match.group(1) if match else "one"
    count = int(word) if word.isdigit() else numbers[word]
    neutral = components(skill.obs, "neutral", z_range=(-0.005,0.08))
    features = [p for p in neutral if 0.025 < max(p["extent"][:2]) < 0.10]
    buttons = [p for p in features if p["top"] > 0.02]
    targets = [p for p in features if p["top"] < 0.02]
    if len(buttons)!=1 or not targets:
        raise RuntimeError(f"need one public target and button: {features}")
    # A circular marker's white rim and center can be separate components.
    target, button = max(targets, key=lambda p:p["area"]), buttons[0]
    for index in range(count):
        cubes = [p for p in components(skill.obs, color) if 0.025 < p["top"] < 0.08
                 and max(p["extent"][:2]) < 0.065]
        if not cubes:
            raise RuntimeError(f"cube absent before repetition {index}")
        cube = min(cubes, key=lambda p: max(p["extent"][:2]))
        skill.pick(cube)
        skill.place(target["position"][:2], release_z=0.07)
        # Look from away from the placed cube before re-segmenting it.
        hover = skill.obs["eef"][:3].copy()
        hover[:2] = np.asarray(button["position"][:2])
        hover[2] = 0.20
        skill.move(hover)
    skill.touch(button["position"])
    return {"ok": True, "repetitions": count}
