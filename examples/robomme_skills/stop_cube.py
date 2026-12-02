"""Developer temporal-control composition; no model or privileged target state."""
import re
import numpy as np
from public_skills import Skills, components, DOWN


def main(robot,memory):
    skill=Skills(robot)
    goal=" ".join(str(g) for g in memory["goal_variants"])
    ordinals={"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6}
    match=re.search(r"(first|second|third|fourth|fifth|sixth) (?:time|visit)",goal)
    wanted=ordinals[match.group(1)] if match else 1
    neutral=components(skill.obs,"neutral",z_range=(-0.005,0.08))
    features=[p for p in neutral if 0.025<max(p["extent"][:2])<0.10]
    buttons=[p for p in features if p["top"]>0.028 and max(p["extent"][:2])>0.055]
    pads=[p for p in features if p["top"]<0.025]
    if len(buttons)!=1 or not pads:
        raise RuntimeError(f"target/button ambiguous: {features}")
    button=buttons[0]
    target=max(pads,key=lambda p:p["area"])
    center=np.array(target["position"][:2])
    observed={"visits":0,"inside":False,"xy":None,"velocity":np.zeros(2),"step":0}
    def track(o):
        cubes=[p for p in components(o,mask=np.ones(o["front_rgb"].shape[:2],dtype=bool),
                                    z_range=(0.025,0.085)) if 0.025<p["top"]<0.085
               and 0.018<max(p["extent"][:2])<0.070 and p["area"]>25
               and np.linalg.norm(np.array(p["position"][:2])-button["position"][:2])>0.065]
        if not cubes:
            return
        if observed["xy"] is None:
            cube=max(cubes,key=lambda p:p["area"])
        else:
            dt=max(1,int(o["step"])-observed["step"])
            predicted=observed["xy"]+observed["velocity"]*dt
            cube=min(cubes,key=lambda p:np.linalg.norm(np.array(p["position"][:2])-predicted))
            if np.linalg.norm(np.array(cube["position"][:2])-predicted)>0.08:
                return
        xy=np.array(cube["position"][:2])
        if observed["xy"] is not None:
            dt=max(1,int(o["step"])-observed["step"])
            observed["velocity"]=(xy-observed["xy"])/dt
        distance=np.linalg.norm(xy-center)
        if not observed["inside"] and distance<0.027:
            observed["visits"]+=1
            observed["inside"]=True
        elif observed["inside"] and distance>0.045:
            observed["inside"]=False
        observed.update(xy=xy,step=int(o["step"]))
    skill.observer=track
    track(skill.obs)
    ready=np.array(button["position"])
    ready[2]+=0.018
    # Empty-hand closure runs during approach, not after the target has passed.
    skill.move(ready,DOWN,gripper=-1)
    print({"wanted":wanted,"target":target,"button":button,
           "visits_when_prepared":observed["visits"]},flush=True)
    for _ in range(900):
        xy=observed["xy"]
        predicted=(xy+observed["velocity"]*4) if xy is not None else np.array([10.,10.])
        on_requested=(observed["visits"]==wanted and observed["inside"])
        imminent=(observed["visits"]==wanted-1 and not observed["inside"]
                  and np.linalg.norm(predicted-center)<0.022)
        if on_requested or imminent:
            print({"trigger":int(skill.obs["step"]),"visits":observed["visits"],
                   "xy":None if xy is None else xy.tolist(),
                   "predicted":predicted.tolist()},flush=True)
            skill.touch(button["position"],prepared=True,travel_steps=7,hold_steps=7)
            skill.hold(8)
            return {"attempted_requested_visit":wanted,"observed_visits":observed["visits"]}
        if observed["visits"]>wanted:
            raise RuntimeError("Requested passage missed before button contact")
        skill.hold(1)
    raise RuntimeError("No bounded visible requested target passage")
