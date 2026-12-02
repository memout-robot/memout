"""Supplied-semantics CONTROL check, val/0: rightmost ring was before button.

Chronology read from archived public demonstration; no automatic memory claim.
"""
from public_skills import Skills, components


def main(robot,memory):
    skill=Skills(robot)
    rings=[p for p in components(skill.obs,"purple",z_range=(.003,.02))
           if .05<max(p["extent"][:2])<.10 and p["area"]>30]
    target=max(rings,key=lambda p:p["pixel"][0])
    cubes=[p for p in components(skill.obs,"red") if .025<p["top"]<.065
           and max(p["extent"][:2])<.075]
    if len(cubes)!=1:
        raise RuntimeError("ambiguous observed red cube")
    skill.pick(cubes[0],lift_z=.20)
    skill.place(target["position"][:2],release_z=.06,retreat_z=.20)
    skill.hold(12)
    return {"developer_supplied_semantics":True,"target":target["pixel"]}
