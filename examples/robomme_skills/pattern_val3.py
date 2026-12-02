"""DEV ONLY: val/3 arguments refined from public video AND host task diagnostics.
Explicit waypoint selection isolates the skill; this is NOT a model memory score.
"""
import numpy as np
from public_skills import Skills, trace_path, components


def main(robot,memory):
    skill=Skills(robot)
    pixels=np.array([[128,82],[152,83],[181,103],[157,126],[128,126],
                     [98,126],[128,103],[101,103]],dtype=float)
    rgb=skill.obs["front_rgb"].astype(int)
    red=(rgb[...,0]>190)&(rgb[...,1]<85)&(rgb[...,2]<95)
    proposals=(components(skill.obs,"neutral",z_range=(.002,.03),min_area=3)
               +components(skill.obs,mask=red,z_range=(.002,.03),min_area=3))
    points=np.array([min(proposals,key=lambda q:np.linalg.norm(np.array(q["pixel"])-p))["position"]
                     for p in pixels])
    points[:,:2]+=skill.obs["eef"][:2]-points[0,:2]
    points[:,2]=skill.obs["eef"][2]
    result=trace_path(skill,points[1:],tolerance=.003)
    skill.hold(8)
    return {**result,"developer_interpreted_memory":True}
