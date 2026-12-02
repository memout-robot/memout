"""DEV ONLY: coding agent read val/0 demo: rightmost peg, green end, image-left side.
This isolates skill correctness with developer-interpreted memory, not a memory score.
Do not pass these episode facts to a future evaluated model.
"""
import numpy as np
from public_skills import Skills, rod_candidates, box_candidates, insert_rod


def main(robot, memory):
    skill=Skills(robot)
    rods=rod_candidates(skill.obs)
    boxes=box_candidates(skill.obs)
    if not rods or len(boxes)!=1:
        raise RuntimeError(f"rod/box perception failed: {rods}, {boxes}")
    rod=max(rods,key=lambda p:p["pixel"][0])
    index=min(range(2),key=lambda i:np.linalg.norm(np.array(rod["ends"][i]["rgb"])-[160,190,110]))
    box=boxes[0]
    face=min(box["faces"],key=lambda p:p["outward"][1])
    entry=np.r_[face["position"],box["top"]/2]
    def confirmed(o):
        ext,k=o["front_extrinsic"],o["front_intrinsic"]
        camera=ext[:,:3] @ np.r_[box["center"],box["top"]]+ext[:,3]
        pixel=k @ camera
        col,row=np.rint(pixel[:2]/pixel[2]).astype(int)
        patch=o["front_rgb"][max(0,row-10):row+11,max(0,col-10):col+11].astype(float)
        return int(((patch[...,0]>165)&(patch[...,1]<85)&(patch[...,2]<85)).sum())>=3
    print({"rod":rod,"grasp_end":index,"face":face,"entry":entry.tolist()},flush=True)
    result=insert_rod(skill,rod,index,entry,-np.asarray(face["outward"]),confirmation=confirmed)
    return {**result,"developer_interpreted_memory":True}
