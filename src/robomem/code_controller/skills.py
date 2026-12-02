"""Public RGB-D and numerical skills. No benchmark, task state or oracle imports.

Bundled by value into development programs. Passing software tests alone does
not verify these skills: see the explicit simulator acceptance report.
"""

import math
import cv2
import numpy as np


DOWN = np.array([-math.pi, 0., 0.])


def world_cloud(observation, camera="front"):
    depth = np.asarray(observation[camera+"_depth"], dtype=float).squeeze()*0.001
    row, col = np.indices(depth.shape)
    k = np.asarray(observation[camera+"_intrinsic"])
    ext = np.asarray(observation[camera+"_extrinsic"])
    rays = np.stack(((col-k[0, 2])/k[0, 0], (row-k[1, 2])/k[1, 1],
                     np.ones_like(depth)), axis=-1)
    return (rays*depth[..., None]-ext[:, 3]) @ ext[:, :3]


def color_mask(rgb, color):
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[..., i] for i in range(3)]
    ranges = {"red": (0, 12), "green": (32, 95), "blue": (95, 135),
              "purple": (125, 175), "pink": (140, 179), "yellow": (15, 40)}
    if color in {"white", "gray", "neutral"}:
        return (s < 75) & (v > 100)
    if color == "cream":
        return (h >= 12) & (h <= 45) & (s > 15) & (v > 110)
    low, high = ranges[color]
    hue = (h >= low) & (h <= high)
    if color == "red":
        hue |= h >= 172
    return hue & (s > 35) & (v > 35)


def components(observation, color=None, *, mask=None, z_range=(0.003, 0.4),
               min_area=6, camera="front"):
    """Color proposals with metric extents; geometry is measured, never object truth."""
    xyz = world_cloud(observation, camera)
    mask = color_mask(observation[camera+"_rgb"], color) if mask is None else mask.copy()
    depth = np.asarray(observation[camera+"_depth"]).squeeze()
    mask = mask & (depth > 0) & np.isfinite(xyz).all(axis=2)
    mask &= (xyz[..., 2] >= z_range[0]) & (xyz[..., 2] <= z_range[1])
    mask &= (np.abs(xyz[..., :2]) < 0.6).all(axis=2)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    proposals = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        points = xyz[labels == label]
        low, high = np.percentile(points, [3, 97], axis=0)
        top = float(np.percentile(points[:, 2], 90))
        upper = points[points[:, 2] >= top-0.006]
        xy = (np.percentile(upper[:, :2], 5, axis=0)+np.percentile(upper[:, :2], 95, axis=0))/2
        grasp_yaw = 0.0
        grasp_width=grasp_length=0.0
        if len(upper) >= 5:
            rect = cv2.minAreaRect((upper[:, :2]*1000).astype(np.float32))
            corners = cv2.boxPoints(rect)/1000
            sides = [corners[1]-corners[0], corners[2]-corners[1]]
            closing = min(sides, key=np.linalg.norm)
            grasp_width,grasp_length=sorted(float(np.linalg.norm(side)) for side in sides)
            grasp_yaw = (math.atan2(float(closing[1]), float(closing[0]))+math.pi) % math.pi-math.pi/2
        proposals.append({"position": [*xy.tolist(), top], "top": top,
                          "extent": (high-low).tolist(), "area": area,
                          "grasp_yaw": grasp_yaw,
                          "grasp_width":grasp_width,"grasp_length":grasp_length,
                          "pixel": centers[label].tolist(), "bbox": stats[label, :4].tolist()})
    return sorted(proposals, key=lambda p: -p["area"])


def robot_side_order(objects):
    """Robot-right is negative world y, independently of image projection."""
    return sorted(objects, key=lambda p: p["position"][1])


def metric_components(observation, color=None, *, mask=None, z_range=(0.003,0.4),
                      min_area=6, camera="front", resolution=0.003):
    """Cluster observed colored surfaces in WORLD XY rather than image adjacency.

    A depth discontinuity can separate surfaces that touch/overlap in the image.
    This is geometric clustering, not semantic or oracle instance segmentation.
    """
    if not 0.001<=resolution<=0.02:
        raise ValueError("metric proposal resolution must be in [0.001,0.02] meters")
    xyz=world_cloud(observation,camera)
    selected=color_mask(observation[camera+"_rgb"],color) if mask is None else np.asarray(mask,dtype=bool).copy()
    selected &= (np.asarray(observation[camera+"_depth"]).squeeze()>0)&np.isfinite(xyz).all(axis=2)
    selected &= (xyz[...,2]>=z_range[0])&(xyz[...,2]<=z_range[1])
    selected &= (np.abs(xyz[...,:2])<0.64).all(axis=2)
    rows,cols=np.where(selected)
    if not len(rows):
        return []
    points=xyz[rows,cols]
    cells=np.floor((points[:,:2]+0.65)/resolution).astype(int)+1
    size=int(math.ceil(1.3/resolution))+3
    grid=np.zeros((size,size),dtype=np.uint8)
    grid[cells[:,0],cells[:,1]]=1
    grown=cv2.dilate(grid,np.ones((3,3),np.uint8))
    _,labels=cv2.connectedComponents(grown,8)
    groups=labels[cells[:,0],cells[:,1]]
    result=[]
    for group in np.unique(groups):
        chosen=groups==group
        if int(chosen.sum())<min_area:
            continue
        pts=points[chosen]
        low,high=np.percentile(pts,[3,97],axis=0)
        top=float(np.percentile(pts[:,2],90))
        upper=pts[pts[:,2]>=top-.006]
        xy=(np.percentile(upper[:,:2],5,axis=0)+np.percentile(upper[:,:2],95,axis=0))/2
        rect=cv2.minAreaRect((upper[:,:2]*1000).astype(np.float32))
        corners=cv2.boxPoints(rect)/1000
        sides=(corners[1]-corners[0],corners[2]-corners[1])
        side=min(sides,key=np.linalg.norm)
        grasp_width,grasp_length=sorted(float(np.linalg.norm(v)) for v in sides)
        yaw=(math.atan2(float(side[1]),float(side[0]))+math.pi)%math.pi-math.pi/2
        rr,cc=rows[chosen],cols[chosen]
        result.append({"position":[*xy.tolist(),top],"top":top,"extent":(high-low).tolist(),
                       "area":int(chosen.sum()),"grasp_yaw":yaw,
                       "grasp_width":grasp_width,"grasp_length":grasp_length,
                       "pixel":[float(np.mean(cc)),float(np.mean(rr))],
                       "bbox":[int(cc.min()),int(rr.min()),int(np.ptp(cc))+1,int(np.ptp(rr))+1],
                       "source":"metric_rgbd"})
    return sorted(result,key=lambda p:-p["area"])


def rod_candidates(observation, *, camera="front", z_range=(0.004,0.05)):
    """Slender colored rigid-surface proposals, independent of task identity."""
    rgb = observation[camera+"_rgb"]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cloud = world_cloud(observation, camera)
    mask = ((hsv[...,1] > 18) & (hsv[...,2] > 50)
            & (cloud[...,2] > z_range[0]) & (cloud[...,2] < z_range[1]))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask,8)
    result = []
    for index in range(1,count):
        if stats[index, cv2.CC_STAT_AREA] < 20:
            continue
        region = labels == index
        points = cloud[region]
        points = points[(points[:,2]>z_range[0]) & (points[:,2]<z_range[1])]
        if len(points)<10:
            continue
        center = np.median(points[:,:2],axis=0)
        _, vectors = np.linalg.eigh(np.cov(points[:,:2].T))
        axis = vectors[:,-1]
        along = (points[:,:2]-center) @ axis
        perpendicular = np.array([-axis[1],axis[0]])
        across = (points[:,:2]-center) @ perpendicular
        low, high = np.percentile(along,[1,99])
        width = float(np.percentile(across,95)-np.percentile(across,5))
        length = float(high-low)
        if not 0.035 < length < 0.20 or not 0.004 < width < 0.035 or length/width < 2:
            continue
        top = float(np.percentile(points[:,2],90))
        ends = []
        all_points = cloud[region]
        all_along = (all_points[:,:2]-center) @ axis
        for sign, projection in ((-1,low),(1,high)):
            end_mask = region.copy()
            cutoff = np.percentile(all_along, 28 if sign<0 else 72)
            end_mask[region] = all_along<=cutoff if sign<0 else all_along>=cutoff
            end_points = cloud[end_mask]
            xy = np.median(end_points[:,:2],axis=0)
            colors = np.median(rgb[end_mask],axis=0)
            ends.append({"position": [*xy.tolist(), top/2], "rgb":colors.tolist(),
                         "projection":float(projection), "sign":sign})
        result.append({"position":[*center.tolist(),top/2],"axis":axis.tolist(),
                       "length":length,"width":width,"top":top,"ends":ends,
                       "pixel":centers[index].tolist()})
    return result


def box_candidates(observation, *, camera="front"):
    """Fit raised tan top faces and expose all four possible approach faces."""
    rgb = observation[camera+"_rgb"]
    xyz = world_cloud(observation,camera)
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask = ((hsv[...,0]>=12)&(hsv[...,0]<=45)&(hsv[...,1]>15)&(hsv[...,2]>100)
            &(xyz[...,2]>0.035)&(xyz[...,2]<0.16))
    count,labels,stats,centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    result=[]
    for index in range(1,count):
        if stats[index,cv2.CC_STAT_AREA]<35:
            continue
        points=xyz[labels==index]
        top=float(np.percentile(points[:,2],90))
        upper=points[points[:,2]>top-0.004]
        if len(upper)<10:
            continue
        corners=cv2.boxPoints(cv2.minAreaRect((upper[:,:2]*1000).astype(np.float32)))/1000
        center=corners.mean(axis=0)
        edges=[corners[1]-corners[0],corners[2]-corners[1]]
        sizes=[np.linalg.norm(edge) for edge in edges]
        if not all(0.025<size<0.18 for size in sizes):
            continue
        faces=[]
        for edge,size in zip(edges,sizes):
            for sign in (-1,1):
                outward=sign*edge/size
                faces.append({"outward":outward.tolist(),
                              "position":(center+outward*size/2).tolist()})
        result.append({"center":center.tolist(),"top":top,"faces":faces,
                       "pixel":centers[index].tolist()})
    return result


def advance_contact(skill, displacement, *, rpy=None, samples=24, steps_per_sample=5,
                    confirmation=None):
    """Measured bounded contact stroke; blockage and visual success are distinct."""
    displacement=np.asarray(displacement,dtype=float)
    distance=float(np.linalg.norm(displacement))
    if displacement.shape!=(3,) or not np.isfinite(displacement).all() or distance<=0:
        raise ValueError("contact displacement must be a finite nonzero xyz vector")
    direction=displacement/distance
    start=skill.obs["eef"][:3].copy()
    orientation=skill.obs["eef"][3:6].copy() if rpy is None else np.asarray(rpy)
    previous=0.0
    stagnant=0
    achieved=0.0
    verified=False
    for fraction in np.linspace(1/samples,1,samples):
        target=start+fraction*displacement
        for _ in range(steps_per_sample):
            skill._update(skill.robot.step_pose(target,orientation,skill.gripper))
            achieved=float(np.dot(skill.obs["eef"][:3]-start,direction))
            if confirmation is not None and confirmation(skill.obs):
                verified=True
                break
        if verified:
            break
        stagnant=stagnant+1 if achieved-previous<0.0002 else 0
        previous=achieved
        if stagnant>=3:
            break
    reached=achieved>=distance-0.006
    return {"achieved":achieved,"requested":distance,"goal_reached":bool(reached),
            "blocked":bool(not reached and not verified),"effect_verified":verified}


def insert_rod(skill, rod, grasp_end_index, entry_xyz, inward_xy, *, confirmation=None,
               stand_off=0.025, depth=0.030, lift_z=0.20):
    """Top-down grasp and horizontal insertion at an EXPLICIT observed entry.

    The caller supplies the rod/end/entry/side; this function cannot choose the
    remembered task answer. It assumes a slender horizontal rod on a known
    support, with access for a top-down pinch. It is not a general 6D grasp model.
    No box-center/hole-position assumption or benchmark evaluation is embedded.
    """
    grasp=rod["ends"][grasp_end_index]
    free=rod["ends"][1-grasp_end_index]
    axis=np.asarray(rod["axis"])*free["sign"]
    point=np.asarray(grasp["position"],dtype=float)
    inward=np.asarray(inward_xy,dtype=float)
    norm=float(np.linalg.norm(inward))
    entry=np.asarray(entry_xyz,dtype=float)
    if inward.shape!=(2,) or norm<1e-8 or entry.shape!=(3,) or not np.isfinite(entry).all():
        raise ValueError("insertion needs an explicit finite entry xyz and nonzero inward xy")
    inward=inward/norm
    reach=(free["projection"]-np.dot(point[:2]-rod["position"][:2],rod["axis"]))*free["sign"]
    yaw=(math.atan2(axis[1],axis[0])+math.pi/2) % math.pi-math.pi/2
    grasp_rpy=DOWN.copy()
    grasp_rpy[2]=yaw
    skill.pick(point,grasp_z=point[2],lift_z=lift_z,rpy=grasp_rpy)
    turn=math.atan2(axis[0]*inward[1]-axis[1]*inward[0],np.dot(axis,inward))
    insertion_rpy=grasp_rpy.copy()
    insertion_rpy[2]=(yaw+turn+math.pi) % (2*math.pi)-math.pi
    skill.move(skill.obs["eef"][:3],insertion_rpy)
    alignment=entry.copy()
    alignment[:2]-=inward*(reach+stand_off)
    high=alignment.copy()
    high[2]=lift_z
    skill.move(high,insertion_rpy)
    attempts=[]
    # A bounded vertical search is explicit; exhausted search never claims success.
    initial_step=int(skill.obs["step"])
    for dz in (0,0.003,-0.003,0.006,-0.006,0.009,-0.009):
        if int(skill.obs["step"])-initial_step>850:
            break
        ready=alignment.copy()
        ready[2]+=dz
        retract=skill.obs["eef"][:3].copy()
        retract[:2]=alignment[:2]
        skill.move(retract,insertion_rpy)
        skill.move(ready,insertion_rpy)
        result=advance_contact(skill,np.r_[inward*(stand_off+depth),0],rpy=insertion_rpy,
                               samples=28,steps_per_sample=3,confirmation=confirmation)
        attempts.append({"dz":dz,**result})
        if result["effect_verified"]:
            skill.hold(10)
            return {"effect_verified":True,"attempts":attempts}
    return {"effect_verified":False,"attempts":attempts}


def arc_waypoints(center_xyz, radius, start_angle, sweep_angle, spacing=0.008):
    """Explicit XY-plane circular geometry, not an obstacle or task planner."""
    center=np.asarray(center_xyz,dtype=float)
    values=np.r_[center,radius,start_angle,sweep_angle,spacing]
    if center.shape!=(3,) or not np.isfinite(values).all() or radius<=0 or spacing<=0:
        raise ValueError("arc requires a finite center, positive radius and spacing")
    count=max(2,int(math.ceil(abs(sweep_angle)*radius/spacing))+1)
    if count>500:
        raise ValueError("arc exceeds bounded waypoint count")
    angles=np.linspace(start_angle,start_angle+sweep_angle,count)
    return center+np.column_stack((radius*np.cos(angles),radius*np.sin(angles),np.zeros(count)))


def trace_path(skill, waypoints, *, rpy=None, tolerance=0.006):
    """Follow caller-specified Cartesian points; caller owns obstacle clearance."""
    points=np.asarray(waypoints,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)==0 or not np.isfinite(points).all():
        raise ValueError("path must be a nonempty finite Nx3 array")
    for point in points:
        skill.move(point,rpy,tolerance=tolerance)
    return {"waypoints_reached":len(points),"final_eef":skill.obs["eef"].tolist()}


def _grasp_aperture(observation, point, extent, grasp_z):
    """Panda pre-shaping only with positive observed neighborhood evidence.

    A cropped target extent is not reliable enough to shrink every grasp. Keep
    the established full opening for isolated/occluded/uncertain scenes. This
    conservative depth-ring heuristic is not a collision-free grasp planner.
    """
    if (extent.shape!=(3,) or not np.isfinite(extent).all() or min(extent[:2])<=0
            or "front_depth" not in observation):
        return .08
    xyz=world_cloud(observation)
    distance=np.linalg.norm(xyz[...,:2]-point[:2],axis=2)
    inner=.5*np.linalg.norm(extent[:2])+.012
    nearby=((np.asarray(observation["front_depth"]).squeeze()>0)
            &(distance>inner)&(distance<.065)&np.isfinite(xyz).all(axis=2)
            &(xyz[...,2]>max(.003,grasp_z-.005))&(xyz[...,2]<point[2]+.02))
    if int(nearby.sum())<4:
        return .08
    return float(np.clip(min(extent[:2])+.012,.03,.08))


def _finger_collision_count(points, point, grasp_z, yaw, opening):
    """Conservative Panda finger-volume depth intersections, not scene truth."""
    if points is None:
        return 0
    delta=points[...,:2]-point[:2]
    closing=np.array([math.sin(yaw),-math.cos(yaw)])
    along=np.abs(delta @ closing)
    across=np.abs(delta @ np.array([math.cos(yaw),math.sin(yaw)]))
    # Finger thickness + a pose/point-cloud uncertainty margin. Include target
    # surfaces too: an aperture colliding with the target should not score clear.
    collision=((along>opening/2-.004)&(along<opening/2+.024)&(across<.020)
               &(points[...,2]>max(.003,grasp_z-.005))&(points[...,2]<point[2]+.030))
    return int(collision.sum())


def grasp_candidates(observation, target, grasp_z, *, rpy=None, approach_opening=None):
    """At most two public-geometry pinch axes, with observed clearance scores.

    No semantic target selection. Missing depth means UNKNOWN clearance (reported
    separately), not guaranteed free space. Explicit orientation/aperture win.
    """
    proposal=target if isinstance(target,dict) else {}
    point=np.asarray(proposal.get("position",target),dtype=float)
    current=float(observation["eef"][5])
    axes=[]
    if rpy is not None:
        axes=[(np.asarray(rpy,dtype=float).copy(),"explicit",0.)]
    else:
        base=float(proposal.get("grasp_yaw",0))
        options=[(base,"short",float(proposal.get("grasp_width",0)))]
        length=float(proposal.get("grasp_length",0))
        if .008<options[0][2]<=length and length+.012<=.08:
            options.append((base+math.pi/2,"long",length))
        for yaw,name,width in options:
            orientation=DOWN.copy()
            orientation[2]=current+(yaw-current+math.pi/2)%math.pi-math.pi/2
            axes.append((orientation,name,width))
    points=None
    if "front_depth" in observation:
        cloud=world_cloud(observation)
        valid=(np.asarray(observation["front_depth"]).squeeze()>0)&np.isfinite(cloud).all(axis=2)
        points=cloud[valid]
    opening=approach_opening
    if opening is None:
        opening=_grasp_aperture(observation,point,np.asarray(proposal.get("extent",[])),grasp_z)
    if not np.isfinite(opening) or not .01<=opening<=.08:
        raise ValueError("approach opening must be in [0.01,0.08] meters for this gripper")
    result=[]
    for orientation,name,width in axes:
        aperture=float(opening if approach_opening is not None else max(opening,min(.08,width+.012)))
        apertures=[aperture] if approach_opening is not None else sorted({aperture,.08})
        options=[]
        for aperture in apertures:
            score=_finger_collision_count(points,point,grasp_z,orientation[2],aperture)
            options.append({"orientation":orientation.copy(),"axis":name,
                            "approach_opening":aperture,"collision_points":score,
                            "clearance_observed":points is not None})
        result.append(min(options,key=lambda p:(p["collision_points"],-p["approach_opening"])))
    # Preserve the measured narrow pinch on clearance ties. A smaller TCP yaw
    # change is not a joint-space reachability metric and can select a bad wrist
    # branch near workspace limits. Initially switch only for better clearance;
    # local descent recovery can still try the remaining feasible axis.
    return sorted(result,key=lambda p:(p["collision_points"],p["axis"]!="short",abs(
        (p["orientation"][2]-current+math.pi)%(2*math.pi)-math.pi)))


class PointTracker:
    """Small public geometric tracker; missing observations never delete a target.

    Identity is initialized by the caller's observations, not simulator actor IDs.
    Frame-by-frame small displacements are required; this is not a hidden-state
    recovery oracle and cannot resolve genuinely invisible/perceptually aliased swaps.
    """
    def __init__(self, positions, max_displacement=0.06):
        self.positions = {name: np.asarray(xy, dtype=float)[:2].copy()
                          for name, xy in positions.items()}
        self.velocities = {name: np.zeros(2) for name in positions}
        self.max_displacement = max_displacement
        self.matches = {}

    def register(self, name, position):
        """Register a newly visible object, including objects without semantic labels."""
        xy=np.asarray(position,dtype=float)
        if name in self.positions or xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError("new track needs a unique name and finite xy")
        self.positions[name]=xy.copy()
        self.velocities[name]=np.zeros(2)

    def update(self, candidates):
        points = [np.asarray(p, dtype=float)[:2] for p in candidates]
        edges = sorted((float(np.linalg.norm(p-(xy+self.velocities[name]))), name, index)
                       for name, xy in self.positions.items() for index, p in enumerate(points))
        matches, used = {}, set()
        for distance, name, index in edges:
            if distance > self.max_displacement or name in matches or index in used:
                continue
            matches[name] = index
            used.add(index)
        for name in self.positions:
            if name in matches:
                delta = points[matches[name]]-self.positions[name]
                self.velocities[name] = 0.6*delta+0.4*self.velocities[name]
                self.positions[name] = points[matches[name]].copy()
            else:
                self.velocities[name] *= 0.5
        self.matches = matches
        return self.positions


class Skills:
    def __init__(self, robot, observer=None):
        self.robot = robot
        self.observer = observer
        self.gripper = 1
        self.obs = None
        self.held = None
        self.observe()

    def _update(self, observation):
        self.obs = observation
        if self.observer is not None:
            self.observer(observation)
        return observation

    def observe(self):
        return self._update(self.robot.observe())

    def hold(self, steps=10, gripper=None):
        if gripper is not None:
            self.gripper = gripper
        pose = np.asarray(self.obs["eef"], dtype=float).copy()
        for _ in range(steps):
            self._update(self.robot.step_pose(pose[:3], pose[3:6], self.gripper))
        return self.obs

    def move(self, position, rpy=None, gripper=None, max_steps=240, tolerance=0.006):
        target = np.asarray(position, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("move needs a finite xyz target")
        orientation = np.asarray(self.obs["eef"][3:6] if rpy is None else rpy)
        new_gripper_command=gripper is not None and gripper!=self.gripper
        if gripper is not None:
            self.gripper = gripper
        initial_step = int(self.obs.get("step", 0))
        angle = (self.obs["eef"][3:6]-orientation+math.pi) % (2*math.pi)-math.pi
        if (not new_gripper_command and np.linalg.norm(self.obs["eef"][:3]-target)<=tolerance
                and np.linalg.norm(angle)<0.08):
            return self.obs
        previous = float(np.linalg.norm(self.obs["eef"][:3]-target)+0.05*np.linalg.norm(angle))
        stagnant = 0
        while int(self.obs.get("step", 0))-initial_step < max_steps:
            remaining = max_steps-(int(self.obs.get("step", 0))-initial_step)
            if self.observer is None:
                self._update(self.robot.move_pose(target, orientation, self.gripper,
                                                  max_steps=min(40, remaining), tolerance=tolerance))
            else:
                # A batched move returns only its final frame. Stream numerical
                # steps when an observer needs brief highlights or moving targets.
                for _ in range(min(40, remaining)):
                    current = self.obs["eef"]
                    delta = target-current[:3]
                    delta *= min(1, 0.015/max(np.linalg.norm(delta), 1e-9))
                    angle = (orientation-current[3:6]+math.pi) % (2*math.pi)-math.pi
                    angle *= min(1, 0.12/max(np.linalg.norm(angle), 1e-9))
                    self._update(self.robot.step_pose(current[:3]+delta, current[3:6]+angle, self.gripper))
                    remaining_angle = (self.obs["eef"][3:6]-orientation+math.pi) % (2*math.pi)-math.pi
                    if (np.linalg.norm(self.obs["eef"][:3]-target) <= tolerance
                            and np.linalg.norm(remaining_angle) < 0.09):
                        break
            error = float(np.linalg.norm(self.obs["eef"][:3]-target))
            angle = (self.obs["eef"][3:6]-orientation+math.pi) % (2*math.pi)-math.pi
            if error <= tolerance and np.linalg.norm(angle) < 0.09:
                return self.obs
            metric = error+0.05*float(np.linalg.norm(angle))
            stagnant = stagnant+1 if previous-metric < 0.0005 else 0
            if stagnant >= 2:
                raise RuntimeError(f"free-space motion stalled: error={error:.4f}, target={target.tolist()}")
            previous = metric
        raise RuntimeError(f"free-space motion budget exhausted: error={previous:.4f}")

    def touch(self, surface, *, depth=0.018, travel_steps=40, hold_steps=12,
              rpy=None, observer=None, prepared=False):
        """Bounded contact stroke; a stalled TCP is not a verified task effect."""
        surface = np.asarray(surface, dtype=float)
        orientation = DOWN.copy() if rpy is None else np.asarray(rpy)
        if (surface.shape!=(3,) or not np.isfinite(surface).all()
                or not 0<=depth<=0.05 or not 1<=travel_steps<=200 or not 0<=hold_steps<=80):
            raise ValueError("contact needs finite xyz and bounded depth/step counts")
        ready = surface.copy()
        ready[2] += 0.075
        if prepared:
            if (self.gripper!=-1 or np.linalg.norm(self.obs["eef"][:2]-surface[:2])>0.015
                    or not surface[2]-0.005<=self.obs["eef"][2]<=surface[2]+0.09):
                raise ValueError("prepared contact requires closed gripper and aligned nearby hover")
        else:
            self.move(ready, orientation)
            self.hold(12, gripper=-1)
        start = self.obs["eef"][:3].copy()
        goal = surface.copy()
        goal[2] -= depth
        verified = False
        for alpha in np.linspace(0, 1, travel_steps):
            target = start*(1-alpha)+goal*alpha
            self._update(self.robot.step_pose(target, orientation, self.gripper))
            if observer is not None:
                verified = bool(observer(self.obs)) or verified
        # Hold the requested contact pose rather than backing off to the lagged pose.
        for _ in range(hold_steps):
            self._update(self.robot.step_pose(goal, orientation, self.gripper))
            if observer is not None:
                verified = bool(observer(self.obs)) or verified
        measured = self.obs["eef"][:3]
        return {"measured_z": float(measured[2]), "requested_z": float(goal[2]),
                "contact_candidate": bool(measured[2]-goal[2] > 0.003),
                "effect_verified": verified, "xy_error": float(np.linalg.norm(measured[:2]-surface[:2]))}

    def pick(self, target, *, grasp_z=None, lift_z=0.16, rpy=None, approach_opening=None):
        """Top-down grasp of an explicit measured target; never selects a task object."""
        if self.held is not None:
            raise RuntimeError("an existing held grasp must be explicitly released before another pick")
        point = np.asarray(target["position"] if isinstance(target, dict) else target, dtype=float)
        orientation = DOWN.copy() if rpy is None else np.asarray(rpy)
        if rpy is None:
            yaw=float(target.get("grasp_yaw",0)) if isinstance(target,dict) else 0.
            current=float(self.obs["eef"][5])
            # Parallel jaws have pi-symmetric grasp geometry. Do not force a long
            # wrist turn merely because perception canonicalized yaw to [-pi/2,pi/2].
            orientation[2]=current+(yaw-current+math.pi/2)%math.pi-math.pi/2
        if point.shape!=(3,) or not np.isfinite(point).all():
            raise ValueError("pick needs a finite xyz target")
        grasp_z = max(0.015, point[2]-0.020) if grasp_z is None else grasp_z
        if (orientation.shape!=(3,) or not np.isfinite(orientation).all()
                or not np.isfinite([grasp_z,lift_z]).all() or lift_z<=grasp_z):
            raise ValueError("pick needs finite orientation and lift above grasp")
        candidates=grasp_candidates(self.obs,target,grasp_z,rpy=rpy,approach_opening=approach_opening)
        attempts=[]
        self.last_grasp_attempts=attempts
        self.last_pose_checks=[]
        high_z=max(lift_z,point[2]+.08)
        for index,candidate in enumerate(candidates):
            if rpy is None:
                # Recheck from current joints on EVERY attempted axis; a local
                # descent retry has a different seed than the initial approach.
                base=candidate["orientation"].copy()
                alternative=base.copy()
                alternative[2]+=math.pi if base[2]<self.obs["eef"][5] else -math.pi
                feasible=None
                for orientation in (base,alternative):
                    check=self.robot.check_pose([point[0],point[1],high_z],orientation)
                    self.last_pose_checks.append({"orientation":orientation.tolist(),**check})
                    if check["feasible"]:
                        feasible={**candidate,"orientation":orientation,
                                  "kinematic_preflight":check}
                        break
                if feasible is None:
                    continue
                candidate=feasible
            orientation=candidate["orientation"]
            approach_opening=candidate["approach_opening"]
            command=2*float(approach_opening)/.08-1
            try:
                self.move([point[0],point[1],high_z],orientation,gripper=command)
                self.hold(8,gripper=command)
            except RuntimeError as exc:
                attempts.append({**candidate,"stage":"approach","error":str(exc)})
                # IK instability can strike/move objects even at a high TCP.
                # Never blindly reuse stale geometry after this kind of failure.
                raise
            try:
                self.move([point[0],point[1],grasp_z],orientation,tolerance=.008)
            except RuntimeError as exc:
                attempts.append({**candidate,"error":str(exc)})
                angle=(self.obs["eef"][3:6]-orientation+math.pi)%(2*math.pi)-math.pi
                local=(np.linalg.norm(self.obs["eef"][:3]-[point[0],point[1],grasp_z])<.08
                       and np.linalg.norm(self.obs["eef"][:2]-point[:2])<.035
                       and np.linalg.norm(angle)<.25 and self.obs["eef"][2]>grasp_z-.015)
                if index+1==len(candidates) or not local:
                    raise
                # Retain known target geometry through occlusion. Only a local
                # pre-closure collision can retry; never mask a large IK divergence.
                retreat=self.obs["eef"][:3].copy()
                retreat[2]=high_z
                self.move(retreat,self.obs["eef"][3:6].copy())
                continue
            attempts.append({**candidate,"reached":True})
            break
        else:
            raise RuntimeError(f"No reachable automatic jaw pose before approach: {self.last_pose_checks}")
        self.hold(16, gripper=-1)
        opening = float(np.sum(self.obs.get("fingers", [float("nan")])))
        if not np.isfinite(opening) or not 0.009<=opening<=0.078:
            raise RuntimeError(f"grasp lacks finger-width evidence: opening={opening:.4f}")
        # Preserve a measured candidate even if the following lift/IK fails.
        self.held = {"target": point.copy(), "grasp_z": grasp_z, "opening": opening,
                     "orientation": orientation.copy(), "lift_verified": False,
                     "approach_opening":float(approach_opening),"approach_attempts":attempts}
        self.move([point[0], point[1], lift_z], orientation)
        self.hold(8)
        opening = float(np.sum(self.obs.get("fingers", [0, 0])))
        if not np.isfinite(opening) or opening < 0.009 or opening > 0.078:
            self.held["grasp_uncertain"]=True
            raise RuntimeError(f"grasp lacks finger-width evidence: opening={opening:.4f}")
        self.held.update(opening=opening,lift_verified=True)
        return self.held

    def release(self, *, steps=16):
        """Require measured opening before discarding held/candidate grasp state.

        Opening is actuator evidence, not proof of object identity or task success.
        A failed opening retains uncertain grasp state and restores closure command.
        """
        if not isinstance(steps,int) or not 1<=steps<=80:
            raise ValueError("release steps must be an integer in [1,80]")
        required=max(.065,min(.079,(self.held or {}).get("opening",0)+.002))
        self.hold(steps,gripper=1)
        opening=float(np.sum(self.obs.get("fingers",[float("nan")])) )
        if not np.isfinite(opening) or opening<required:
            if self.held is not None:
                self.held["release_uncertain"]=True
            self.hold(4,gripper=-1)
            raise RuntimeError(f"release lacks measured opening: {opening:.4f} < {required:.4f}")
        self.held=None
        return {"released":True,"observed_opening":opening,"required_opening":required}

    def place(self, xy, *, release_z=0.07, retreat_z=0.16):
        """Release at explicit coordinates; post-release visibility is not mandatory."""
        if self.held is None:
            raise RuntimeError("place requires a previously verified grasp")
        # Preserve the CURRENT carried orientation; the caller may have rotated
        # the object since acquisition. Grasp-frame metadata is not a reset pose.
        orientation = np.asarray(self.obs["eef"][3:6],dtype=float).copy()
        self.move([xy[0], xy[1], retreat_z], orientation)
        self.move([xy[0], xy[1], release_z], orientation, tolerance=0.008)
        result=self.release()
        self.move([xy[0], xy[1], retreat_z], orientation)
        return {**result, "position": [float(xy[0]), float(xy[1]), release_z]}
