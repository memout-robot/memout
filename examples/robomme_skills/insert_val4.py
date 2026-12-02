"""Supplied-semantics CONTROL check, val/4 only: middle rod, green end, +y side.

Developer interpreted public demonstration and refined side with host diagnostics.
This checks a third palette/opposite insertion direction, not model memory.
"""
import numpy as np
from public_skills import Skills, rod_candidates, box_candidates, insert_rod


def main(robot,memory):
    skill=Skills(robot)
    rods=sorted(rod_candidates(skill.obs),key=lambda p:p["pixel"][0])
    boxes=box_candidates(skill.obs)
    if len(rods)!=3 or len(boxes)!=1:
        raise RuntimeError("ambiguous observed rods/box")
    rod=rods[1]
    index=min(range(2),key=lambda i:np.linalg.norm(np.array(rod["ends"][i]["rgb"])-[123,148,138]))
    box=boxes[0]
    face=max(box["faces"],key=lambda p:p["outward"][1])
    entry=np.r_[face["position"],box["top"]/2]
    def confirmed(o):
        ext,k=o["front_extrinsic"],o["front_intrinsic"]
        camera=ext[:,:3] @ np.r_[box["center"],box["top"]]+ext[:,3]
        pixel=k @ camera
        col,row=np.rint(pixel[:2]/pixel[2]).astype(int)
        patch=o["front_rgb"][max(0,row-10):row+11,max(0,col-10):col+11].astype(float)
        return int(((patch[...,0]>165)&(patch[...,1]<85)&(patch[...,2]<85)).sum())>=3
    return insert_rod(skill,rod,index,entry,-np.array(face["outward"]),confirmation=confirmed)
