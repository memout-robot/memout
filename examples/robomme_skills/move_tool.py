"""Developer tool-push composition, public RGB-D only; NOT model memory accuracy.

The demonstrated manner (use the salmon bar, not direct cube grasp) is supplied
by the developer. All motion uses shared numeric skills, not semantic policies.
"""
import math
import numpy as np
from public_skills import Skills, components, rod_candidates, DOWN


def main(robot,memory):
    skill=Skills(robot)
    rods=rod_candidates(skill.obs)
    if len(rods)!=1:
        raise RuntimeError(f"ambiguous observed pushing tool: {rods}")
    tool=rods[0]
    rings=[p for p in components(skill.obs,"purple",z_range=(.003,.02))
           if .05<max(p["extent"][:2])<.10]
    target=max(rings,key=lambda p:p["area"])
    goal=np.array(target["position"][:2])
    def cube():
        rgb=skill.obs["front_rgb"].astype(float)
        # The pushing tool is salmon too. Separate saturated red BEFORE grouping
        # visible surfaces, not after merging a raised tool and tabletop cube.
        mask=(rgb[...,0]>90)&(rgb[...,1]<.4*rgb[...,0])&(rgb[...,2]<.4*rgb[...,0])
        proposals=[p for p in components(skill.obs,mask=mask,z_range=(.025,.065))
                   if .025<p["top"]<.065
                   and max(p["extent"][:2])<.075]
        if len(proposals)!=1:
            raise RuntimeError("pushed cube is not uniquely observed")
        return proposals[0]
    block=cube()
    axis=np.array(tool["axis"])
    offset=.29*tool["length"]
    grasp=np.array(tool["position"])
    grasp[:2]-=offset*axis
    orientation=DOWN.copy()
    orientation[2]=math.atan2(axis[1],axis[0])
    skill.pick(grasp,grasp_z=grasp[2],lift_z=.16,rpy=orientation)
    push_z=max(.008,grasp[2]+.0015)
    errors=[]
    for attempt in range(4):
        current=np.array(block["position"][:2])
        delta=goal-current
        distance=float(np.linalg.norm(delta))
        errors.append(distance)
        if distance<.014:
            break
        direction=delta/distance
        axis=np.array([direction[1],-direction[0]])
        if axis[0]<0:
            axis=-axis
        orientation[2]=math.atan2(axis[1],axis[0])
        start=current-direction*(.025+tool["width"]/2+.024)-offset*axis
        high=skill.obs["eef"][:3].copy()
        high[2]=.16
        skill.move(high)
        skill.move(np.r_[start,.16],orientation)
        skill.move(np.r_[start,push_z],orientation,tolerance=.005)
        for progress in np.arange(.009,distance+.024+.009,.009):
            skill.move(np.r_[start+direction*min(progress,distance+.024),push_z],
                       orientation,tolerance=.0045,max_steps=120)
            try:
                observed=cube()
            except RuntimeError:
                continue  # Tool occlusion does not erase the last measured cube.
            error=goal-np.array(observed["position"][:2])
            if np.linalg.norm(error)<.011 or np.dot(error,direction)<-.004:
                break
        high=skill.obs["eef"][:3].copy()
        high[2]=.16
        skill.move(high)
        block=cube()
    current=np.array(block["position"][:2])
    parking=current+np.array([-.18,0])-offset*axis
    skill.place(parking,release_z=.025,retreat_z=.20)
    return {"developer_supplied_semantics":True,"errors":errors,
            "final_visual_error":float(np.linalg.norm(current-goal))}
