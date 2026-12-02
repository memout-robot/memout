"""DEV ONLY: public val/3 demonstration interpreted by the coding agent.
Development feedback refined the signs: cyan +pi, then purple -pi,+pi,+pi,+pi.
Task interpretation here is not a generic skill or a model memory score.
"""
import math
import cv2
import numpy as np
from public_skills import Skills, components, arc_waypoints, trace_path


def main(robot,memory):
    skill=Skills(robot)
    hsv=cv2.cvtColor(skill.obs["front_rgb"],cv2.COLOR_RGB2HSV)
    masks=[(hsv[...,0]>75)&(hsv[...,0]<110)&(hsv[...,1]>50),
           (hsv[...,0]>130)&(hsv[...,0]<175)&(hsv[...,1]>50)]
    poles=[]
    for mask in masks:
        found=[p for p in components(skill.obs,mask=mask,z_range=(.03,.2),min_area=15)
               if max(p["extent"][:2])<.09]
        if not found:
            raise RuntimeError("Measured demonstrated pole missing")
        poles.append(max(found,key=lambda p:p["area"]))
    for pole,sweep in ((poles[0],math.pi),(poles[1],-math.pi),
                       (poles[1],math.pi),(poles[1],math.pi),(poles[1],math.pi)):
        center=np.array(pole["position"])
        center[2]=skill.obs["eef"][2]
        radial=skill.obs["eef"][:2]-center[:2]
        radius=float(np.linalg.norm(radial))
        if not .04<radius<.15:
            raise RuntimeError(f"unsafe/unvalidated observed arc radius {radius}")
        start=math.atan2(radial[1],radial[0])
        points=arc_waypoints(center,radius,start,sweep,spacing=.015)
        print({"pole":pole,"radius":radius,"sweep":sweep},flush=True)
        trace_path(skill,points[1:],tolerance=.004)
    skill.hold(8)
    return {"developer_interpreted_memory":True,"explicit_arcs_completed":True}
