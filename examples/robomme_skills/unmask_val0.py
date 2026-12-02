"""Supplied-semantics CONTROL check, val/0 only; not model memory performance.

The green-cube container is image-right in the archived public demonstration.
Pixel is a developer-selected visual fact, not an actor pose or simulator label.
"""
import numpy as np
from public_skills import Skills, components


def main(robot,memory):
    skill=Skills(robot)
    covers=[p for p in components(skill.obs,"neutral",z_range=(.06,.10))
            if .035<max(p["extent"][:2])<.10]
    target=min(covers,key=lambda p:np.linalg.norm(np.array(p["pixel"])-[180,127]))
    skill.pick(target,grasp_z=target["top"]-.025,lift_z=.20)
    return {"developer_supplied_semantics":True,"selected_pixel":target["pixel"]}
