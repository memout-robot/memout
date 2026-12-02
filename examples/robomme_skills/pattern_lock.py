"""Developer rehearsal composition, including a task-specific public-demo decoder.
The decoder is NOT installed in the generic skill library or future model memory.
"""
import numpy as np
from public_skills import Skills, components, trace_path


def main(robot,memory):
    skill=Skills(robot)
    rgb=skill.obs["front_rgb"].astype(int)
    red=(rgb[...,0]>190)&(rgb[...,1]<85)&(rgb[...,2]<95)
    neutral=components(skill.obs,"neutral",z_range=(0.002,0.030),min_area=3)
    marked=components(skill.obs,mask=red,z_range=(0.002,0.030),min_area=3)
    candidates=sorted(neutral+marked,key=lambda p:-p["area"])
    markers=[]
    for p in candidates:
        if not 0.008<max(p["extent"][:2])<0.06:
            continue
        if all(np.linalg.norm(np.array(p["pixel"])-q["pixel"])>5 for q in markers):
            markers.append(p)
    if len(markers)<5 or not marked:
        raise RuntimeError(f"insufficient public grid proposals: {markers}")
    pixels=np.array([p["pixel"] for p in markers])
    start=int(np.argmin(np.linalg.norm(pixels-np.array(marked[0]["pixel"]),axis=1)))
    sheet=memory["demonstration_sheet"]
    height,width=sheet.shape[0]//4,sheet.shape[1]//6
    path=[start]
    previous={start}
    for frame in range(23):
        row,col=divmod(frame,6)
        image=sheet[row*height:(row+1)*height,col*width:(col+1)*width].astype(int)
        mask=(image[...,0]>190)&(image[...,1]<85)&(image[...,2]<95)
        active=set()
        for index,(x,y) in enumerate(pixels):
            x,y=int(round(x)),int(round(y))
            patch=mask[max(0,y-4):y+5,max(0,x-4):x+5]
            if int(patch.sum())>=4:
                active.add(index)
        if not active:
            continue
        fresh=active-previous
        if len(fresh)>1:
            ordered=sorted(fresh,key=lambda i:np.linalg.norm(pixels[i]-pixels[path[-1]]))
        else:
            ordered=list(fresh)
        for index in ordered:
            if index!=path[-1]:
                path.append(index)
        previous=active
    # Use measured marker surface geometry, not a ray intersection with the
    # table plane: raised markers otherwise acquire >1 cm projection bias.
    points=np.array([markers[index]["position"] for index in path])
    points[:,:2]+=skill.obs["eef"][:2]-points[0,:2]
    points[:,2]=skill.obs["eef"][2]
    print({"decoded_pixel_path":pixels[path].tolist(),"points":points.tolist()},flush=True)
    result=trace_path(skill,points[1:],tolerance=0.003)
    skill.hold(8)
    return {"public_demo_decoded":True,**result}
