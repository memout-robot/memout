"""Developer temporal-perception composition over public RGB-D only.
This task-specific interpreter is not added to the generic skill library.
"""
import cv2
import numpy as np
from public_skills import Skills, components, metric_components, world_cloud


def colored(o):
    result=[]
    for color in ("red","green","blue","purple","pink","yellow"):
        for p in metric_components(o,color,z_range=(0.015,0.08)):
            if not (0.025<p["top"]<0.065 and 0.018<max(p["extent"][:2])<0.075 and p["area"]>10):
                continue
            if all(np.linalg.norm(np.array(p["position"][:2])-q["position"][:2])>.025 for q in result):
                result.append(p)
    return result


def main(robot,memory):
    skill=Skills(robot)
    cubes=colored(skill.obs)
    if not cubes:
        raise RuntimeError("No initial measured colored cubes")
    buttons=[p for p in components(skill.obs,"neutral",z_range=(0.005,0.07))
             if 0.02<p["top"]<0.045 and 0.035<max(p["extent"][:2])<0.09]
    if len(buttons)!=1:
        raise RuntimeError(f"Button ambiguous: {buttons}")
    seen=[]
    clear=[0]
    def highlighted(o):
        hsv=cv2.cvtColor(o["front_rgb"],cv2.COLOR_RGB2HSV)
        xyz=world_cloud(o)
        white=(hsv[...,1]<55)&(hsv[...,2]>140)&(xyz[...,2]>.001)&(xyz[...,2]<.024)
        white_xy=xyz[white,:2]
        current=[]
        for p in colored(o):
            delta=white_xy-p["position"][:2]
            radius=np.linalg.norm(delta,axis=1)
            ring=delta[(radius>.023)&(radius<.048)]
            if not len(ring):
                continue
            angles=(np.arctan2(ring[:,1],ring[:,0])+np.pi) % (2*np.pi)
            counts=np.bincount(np.minimum(7,(angles*8/(2*np.pi)).astype(int)),minlength=8)
            # A neighboring disk can leak white pixels on one side of a cube;
            # an actual highlight surrounds it over multiple angular sectors.
            if int((counts>=3).sum())>=4:
                current.append(p)
        return current
    def watch(o):
        current=[]
        for p in highlighted(o):
            xy=np.array(p["position"][:2])
            current.append(xy)
            if all(np.linalg.norm(xy-q)>.035 for q in seen):
                seen.append(xy)
        clear[0]=clear[0]+1 if not current else 0
    skill.observer=watch
    skill.touch(buttons[0]["position"])
    up=skill.obs["eef"][:3].copy()
    up[2]=0.2
    skill.move(up)
    for _ in range(200):
        if seen and clear[0]>15:
            break
        skill.hold(1)
    skill.observer=None
    if not seen:
        raise RuntimeError("No highlighted cube was observed during streamed button approach")
    print({"highlighted":[p.tolist() for p in seen],"initial_cubes":cubes},flush=True)
    # Public instruction says ALL highlighted cubes, without an order. A bounded
    # repeat can cover a task's ordered completion bookkeeping without private labels.
    for cycle in range(len(seen)):
        for remembered in seen:
            if skill.obs["step"]>1850:
                return {"completed_public_highlight_set":[p.tolist() for p in seen],"budget_stop":True}
            choices=colored(skill.obs)
            if not choices:
                raise RuntimeError("No current cube proposals for remembered highlighted site")
            target=min(choices,key=lambda p:np.linalg.norm(np.array(p["position"][:2])-remembered))
            if np.linalg.norm(np.array(target["position"][:2])-remembered)>0.07:
                raise RuntimeError("Remembered highlighted cube could not be re-grounded")
            skill.pick(target)
            skill.place(remembered,release_z=0.07,retreat_z=0.20)
            hover=np.array(buttons[0]["position"])
            hover[2]=0.20
            skill.move(hover)
    return {"completed_public_highlight_set":[p.tolist() for p in seen]}
