"""Supplied-semantics CONTROL check: val/0 picked identity is now the rear cube.

Correspondence read from archived public demonstration/development controller;
not an evaluated model result. Current geometry is still measured from RGB-D.
"""
import numpy as np
from public_skills import Skills, components


def main(robot,memory):
    skill=Skills(robot)
    cubes=[p for p in components(skill.obs,"red") if .025<p["top"]<.065
           and max(p["extent"][:2])<.075]
    cube=min(cubes,key=lambda p:np.linalg.norm(np.array(p["pixel"])-[117,78]))
    buttons=[p for p in components(skill.obs,"neutral",z_range=(.02,.05))
             if .035<max(p["extent"][:2])<.10]
    if len(buttons)!=1:
        raise RuntimeError("ambiguous observed stop button")
    skill.pick(cube,lift_z=.20)
    skill.place(cube["position"][:2],release_z=.07,retreat_z=.20)
    skill.touch(buttons[0]["position"])
    return {"developer_supplied_semantics":True}
