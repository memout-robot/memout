"""Developer composition: measured colored cubes → measured bin opening → stop.

No requirement that a deposited object remain visible: visibility is not a
generic release postcondition (a receptacle can occlude/remove it).
"""
import re
import numpy as np
from public_skills import Skills, metric_components as components


def main(robot, memory):
    skill = Skills(robot)
    goal = str(memory["goal_variants"][0])
    numbers = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    requested = re.findall(r"(a|one|two|three|four|five|\d+) (red|green|blue) cubes?", goal)
    if not requested:
        raise RuntimeError("No public color/count request in instruction: "+goal)
    neutral = components(skill.obs, "neutral", z_range=(-0.005, 0.10))
    buttons = [p for p in neutral if 0.03 < max(p["extent"][:2]) < 0.09
               and 0.02 < p["top"] < 0.05]
    openings = components(skill.obs, mask=skill.obs["front_rgb"].max(axis=2) < 70,
                          z_range=(-0.01, 0.09), min_area=30)
    openings = [p for p in openings if 0.035 < max(p["extent"][:2]) < 0.15]
    if len(buttons) != 1 or len(openings) != 1:
        raise RuntimeError(f"ambiguous receptacle/button: {openings}, {buttons}")
    opening, button = openings[0], buttons[0]
    print({"goal": goal, "opening": opening, "button": button}, flush=True)
    releases = []
    for word, color in requested:
        count = int(word) if word.isdigit() else numbers[word]
        for _ in range(count):
            skill.observe()
            cubes = [p for p in components(skill.obs, color) if 0.025 < p["top"] < 0.08
                     and max(p["extent"][:2]) < 0.065
                     and np.linalg.norm(np.array(p["position"][:2])-opening["position"][:2]) > 0.07]
            if not cubes:
                raise RuntimeError(f"no tabletop {color} cube proposal")
            cube = min(cubes, key=lambda p: max(p["extent"][:2]))
            print({"selected_cube": cube, "color": color}, flush=True)
            skill.pick(cube, lift_z=0.20)
            release = skill.place(opening["position"][:2], release_z=0.20, retreat_z=0.20)
            releases.append({"color": color, **release})
            clear = np.asarray(opening["position"], dtype=float)
            clear[0] -= 0.10
            clear[2] = 0.20
            skill.move(clear)
            skill.hold(12)
    press = skill.touch(button["position"])
    return {"ok": True, "releases": releases, "press": press}
