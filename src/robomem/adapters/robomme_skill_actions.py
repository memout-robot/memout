"""Our numerical skills behind the ORIGINAL multi-choice decision interface.

Inputs are explicitly grounded geometry, not actor objects, goals, demonstrations
or evaluator state. The caller retains the baseline's simulator grounding
privilege; this is a motion/skill replacement, NOT end-to-end oracle-free vision.
"""
from __future__ import annotations

import math
import numpy as np

from ..code_controller.skills import Skills, DOWN, trace_path, advance_contact


def proposal_from_box(center, vertices, axes, extents):
    """Convert already-grounded geometry to the public numerical skill contract."""
    center = np.asarray(center, dtype=float).reshape(3)
    vertices = np.asarray(vertices, dtype=float)
    axes = np.asarray(axes, dtype=float).reshape(3, 3)
    extents = np.asarray(extents, dtype=float).reshape(3)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError('Grounded box needs finite vertices')
    if not np.isfinite(np.r_[center, vertices.ravel(), axes.ravel(), extents]).all():
        raise ValueError('Grounded box needs finite geometry')
    horizontal = sorted(range(3), key=lambda i: abs(axes[2, i]))[:2]
    short, long = sorted(horizontal, key=lambda i: extents[i])
    closing = axes[:2, short]
    yaw = (math.atan2(closing[1], closing[0]) + math.pi) % math.pi - math.pi / 2
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return {'center': center.tolist(), 'position': [*center[:2], float(high[2])],
            'top': float(high[2]), 'extent': (high-low).tolist(),
            'grasp_width': float(extents[short]), 'grasp_length': float(extents[long]),
            'grasp_yaw': yaw, 'source': 'retained_baseline_simulator_grounding'}


def route_waypoints(start, end, radius, *, clockwise):
    """Explicit endpoint-to-endpoint planar bend; no hidden route/task selection."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end[:2]-start[:2]
    distance = float(np.linalg.norm(delta))
    if start.shape != (3,) or end.shape != (3,) or not np.isfinite(np.r_[start,end,radius]).all():
        raise ValueError('Route requires finite endpoints and radius')
    if not 0 < radius <= .25:
        raise ValueError('Route radius is outside supported bounds')
    if distance < 1e-6:
        return np.array([start, end])
    normal = np.array([-delta[1], delta[0]])/distance
    control = (start[:2]+end[:2])/2 + (1 if clockwise else -1)*radius*normal
    t = np.linspace(0, 1, max(20, int(math.ceil((distance+2*radius)/.008))))
    xy = (1-t[:, None])**2*start[:2] + 2*(1-t[:, None])*t[:, None]*control + t[:, None]**2*end[:2]
    z = start[2] + t*(end[2]-start[2])
    return np.column_stack((xy, z))


def command_spec(task, label, selected, scene, read_geometry, tcp):
    """Translate the chosen public action, NEVER infer its correct task answer.

    Only the baseline's candidate/fixed-target geometry is accessed. Do not read
    goals, demonstrated order, required repetitions, task stages, obj_flag,
    insert_target or StopCube.steps_press here.
    """
    def fixed(*names):
        for name in names:
            value = getattr(scene, name, None)
            if value is not None:
                return read_geometry(value)
        raise ValueError('Missing fixed scene geometry: '+str(names))

    def chosen():
        if selected is None:
            raise ValueError('Action requires its original grounded pixel target')
        return read_geometry(selected)

    if task in {'VideoUnmask', 'VideoUnmaskSwap'}:
        if label == 'a':
            return 'pick_cover', {'selected': chosen()}
        if label == 'b':
            return 'put_down', {}
    if task in {'VideoRepick', 'PickHighlight'}:
        if label == ('a' if task == 'VideoRepick' else 'b'):
            return 'pick', {'selected': chosen()}
        if label == ('b' if task == 'VideoRepick' else 'c'):
            return 'put_down', {}
        if label == ('c' if task == 'VideoRepick' else 'a'):
            return 'press', {'target': fixed('button_left', 'button')}
    if task in {'VideoPlaceButton', 'VideoPlaceOrder', 'PickXtimes', 'BinFill', 'SwingXtimes'}:
        if label == 'a':
            return 'pick', {'selected': chosen()}
        if label == 'b':
            if task == 'BinFill':
                return 'place_bin', {'target': fixed('board_with_hole')}
            if task == 'PickXtimes':
                return 'place', {'target': fixed('target')}
            return ('hover_target' if task == 'SwingXtimes' else 'place'), {'target': chosen()}
        if task == 'SwingXtimes' and label == 'c':
            return 'put_down', {}
        if label == ('d' if task == 'SwingXtimes' else 'c'):
            return 'press', {'target': fixed('button', 'button_left')}
    if task in {'ButtonUnmask', 'ButtonUnmaskSwap'}:
        swap = task == 'ButtonUnmaskSwap'
        if label == 'a':
            return 'press', {'target': fixed('button_left', 'button')}
        if swap and label == 'b':
            return 'press', {'target': fixed('button_right')}
        if label == ('c' if swap else 'b'):
            return 'pick_cover', {'selected': chosen()}
        if label == ('d' if swap else 'c'):
            return 'put_down', {}
    if task == 'StopCube':
        if label == 'b':
            return 'wait', {}
        if label in {'a', 'c'}:
            return ('prepare_press' if label == 'a' else 'press'), {'target': fixed('button')}
    if task == 'MoveCube':
        if label == 'a':
            return 'pick_rod', {'selected': fixed('grasp_target')}
        if label == 'd':
            return 'pick', {'selected': fixed('cube')}
        if label == 'e':
            return 'place', {'target': fixed('goal_site')}
        if label in {'b', 'c'}:
            return ('tool_push' if label == 'b' else 'push'), {
                'cube': fixed('cube'), 'target': fixed('goal_site'),
                'refresh_cube': lambda: read_geometry(scene.cube)}
    if task == 'InsertPeg':
        if label == 'a':
            return 'pick_rod', {'selected': chosen()}
        if label in {'b', 'c'}:
            return 'insert', {'box': fixed('box'), 'side': -1 if label == 'b' else 1}
    if task == 'PatternLock' and label in 'abcdefgh' and len(label) == 1:
        directions = [(1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)]
        direction = np.array(directions[ord(label)-ord('a')], dtype=float)
        targets = getattr(scene, 'targets_grid', None)
        if targets is None:
            targets = getattr(scene, 'buttons_grid', None)
        if not targets:
            raise ValueError('No grounded grid targets')
        geometries = [read_geometry(x) for x in targets]
        reference = min(geometries, key=lambda g: np.linalg.norm(np.array(g['center'][:2])-tcp[:2]))
        candidates = []
        for g in geometries:
            delta = np.array(g['center'][:2])-reference['center'][:2]
            distance = float(np.linalg.norm(delta))
            if distance < 1e-5 or distance > .20:
                continue
            if any(direction[i] and delta[i]*direction[i] <= 1e-6 for i in range(2)):
                continue
            candidates.append((-float(np.dot(delta/distance, direction/np.linalg.norm(direction))), distance, g))
        if not candidates:
            raise ValueError('No grid neighbour in the chosen direction')
        return 'grid_move', {'target': min(candidates, key=lambda x: x[:2])[2]}
    if task == 'RouteStick' and label in {'a', 'b', 'c', 'd'}:
        grid = scene.buttons_grid
        indices = getattr(scene, 'route_button_indices', [0,2,4,6,8])
        candidates = [(i, read_geometry(grid[i])) for i in indices]
        ref_i, _ = min(candidates, key=lambda item: np.linalg.norm(np.array(item[1]['center'][:2])-tcp[:2]))
        left = label in {'a', 'c'}
        eligible = [(i, g) for i, g in candidates if (i > ref_i if left else i < ref_i)]
        if not eligible:
            raise ValueError('No route target on the chosen side')
        _, target = min(eligible, key=lambda item: abs(item[0]-ref_i))
        return 'route', {'target': target, 'radius': float(getattr(scene, 'swing_radius', .1)),
                         'clockwise': label in {'a', 'b'}}
    raise ValueError(f'Unsupported task/action pair: {task}/{label}')


class ActionSkills:
    """Persistent actuator/grasp state across separate GPT action decisions.

    No model, task solver, goal decoder or semantic-memory mechanism lives here.
    """
    def __init__(self, robot):
        self.skill = Skills(robot)
        self.picked_geometry = None
        self.grasp_rpy = None

    def _held_rod(self):
        if (self.skill.held is None or self.picked_geometry is None
                or 'rod_axis' not in self.picked_geometry or 'free_reach' not in self.picked_geometry):
            raise ValueError('This action requires a previously held rod and its grasp geometry')
        return self.picked_geometry

    def _insert(self, geometry):
        rod = self._held_rod()
        s = self.skill
        box = geometry['box']
        axes = np.asarray(box['axes'], dtype=float)
        extents = np.asarray(box['box_extents'], dtype=float)
        horizontal = sorted(range(3), key=lambda i: abs(axes[2, i]))[:2]
        hole_axis = max(horizontal, key=lambda i: extents[i])
        outward = axes[:2, hole_axis].copy()
        outward /= np.linalg.norm(outward)
        side = geometry['side']
        if side not in (-1, 1):
            raise ValueError('Insertion side must be explicit world-right/left')
        if outward[1]*side < 0:
            outward *= -1
        inward = -outward
        entry = np.asarray(box['center'], dtype=float).copy()
        entry[:2] += outward*extents[hole_axis]/2
        axis = np.asarray(rod['rod_axis'], dtype=float)
        turn = math.atan2(axis[0]*inward[1]-axis[1]*inward[0], np.dot(axis, inward))
        orientation = self.grasp_rpy.copy()
        orientation[2] += turn
        reach = float(rod['free_reach'])
        alignment = entry.copy()
        alignment[:2] -= inward*(reach+.025)
        high = alignment.copy()
        high[2] = .20
        s.move([*s.obs['eef'][:2], .20])
        s.move(high, orientation)
        attempts = []
        initial_step = int(s.obs['step'])
        for dz in (0, .003, -.003, .006, -.006, .009, -.009):
            if int(s.obs['step'])-initial_step > 850:
                break
            ready = alignment.copy()
            ready[2] += dz
            retract = s.obs['eef'][:3].copy()
            retract[:2] = alignment[:2]
            s.move(retract, orientation)
            s.move(ready, orientation)
            result = advance_contact(s, np.r_[inward*.055, 0.], rpy=orientation,
                                     samples=28, steps_per_sample=3)
            attempts.append({'dz': dz, **result})
        return {'entry': entry.tolist(), 'inward': inward.tolist(), 'attempts': attempts,
                'effect_verified': False}  # Only the external evaluator can certify task success.

    def _push(self, geometry, *, tool):
        s = self.skill
        rod = self._held_rod() if tool else None
        if not tool and s.held is not None:
            raise ValueError('Gripper push requires an empty hand, not an implicit release')
        target = np.asarray(geometry['target']['center'], dtype=float)[:2]
        block = geometry['cube']
        refresh = geometry['refresh_cube']
        errors = []
        for attempt in range(4):
            current = np.asarray(block['center'], dtype=float)
            delta = target-current[:2]
            distance = float(np.linalg.norm(delta))
            errors.append(distance)
            if distance < .012:
                break
            direction = delta/distance
            half_width = max(.016, min(.03, max(block['extent'][:2])/2))
            if tool:
                working_axis = np.array([direction[1], -direction[0]])
                if working_axis[0] < 0:
                    working_axis *= -1
                original_axis = np.asarray(rod['rod_axis'])
                turn = math.atan2(original_axis[0]*working_axis[1]-original_axis[1]*working_axis[0],
                                  np.dot(original_axis, working_axis))
                orientation = self.grasp_rpy.copy()
                orientation[2] += turn
                lever = .65*float(rod['free_reach'])
                thickness = float(rod['grasp_width'])/2
                start = current[:2]-direction*(half_width+thickness+.020)-working_axis*lever
                height = max(.009, float(s.held['grasp_z'])+.0015)
            else:
                orientation = DOWN.copy()
                orientation[2] = math.atan2(direction[1], direction[0])
                # Parallel jaws permit pi symmetry; choose the nearby wrist pose.
                orientation[2] = s.obs['eef'][5]+(orientation[2]-s.obs['eef'][5]+math.pi/2)%math.pi-math.pi/2
                start = current[:2]-direction*(half_width+.030)
                height = max(.012, float(current[2]))
            s.move([*s.obs['eef'][:2], .16])
            s.move([*start, .16], orientation, gripper=-1)
            s.move([*start, height], orientation, tolerance=.005)
            advance = distance+.035
            for progress in np.arange(.008, advance+.008, .008):
                s.move([*(start+direction*min(float(progress), advance)), height], orientation,
                       tolerance=.0045, max_steps=120)
                block = refresh()
                error = target-np.asarray(block['center'])[:2]
                if np.linalg.norm(error) < .011 or np.dot(error, direction) < -.004:
                    break
            block = refresh()
            finished = np.linalg.norm(np.asarray(block['center'])[:2]-target) < .012 or attempt == 3
            if finished:
                # Both public push actions include opening at completion.
                # Release at the validated low push pose BEFORE retreat, not
                # by dropping a held tool from transport height.
                s.release()
                self.picked_geometry = None
            s.move([*s.obs['eef'][:2], .16], orientation)
            if finished:
                break
        final_error = float(np.linalg.norm(np.asarray(block['center'])[:2]-target))
        if s.gripper != 1:
            s.release()
            self.picked_geometry = None
        return {'errors': errors, 'final_error': final_error, 'effect_verified': final_error < .012}

    def execute(self, operation, geometry):
        s = self.skill
        s.observe()
        if operation in {'pick', 'pick_cover', 'pick_rod'}:
            target = geometry['selected']
            center = np.asarray(target['center'], dtype=float)
            if s.held is not None:
                # The original public pick action starts by opening the hand.
                # Honor that action contract without silently erasing a grasp:
                # explicitly lower/release the previous object before acquisition.
                s.place(s.obs['eef'][:2].copy(), release_z=.07, retreat_z=.20)
            grasp_z = float(center[2]) + (.01 if operation == 'pick_cover' else 0.)
            result = s.pick(target, grasp_z=max(.009, grasp_z),
                            lift_z=.20 if operation == 'pick_cover' else .16)
            self.picked_geometry = target
            self.grasp_rpy = s.obs['eef'][3:6].copy()
            return result
        if operation in {'place', 'place_bin', 'put_down'}:
            xy = (s.obs['eef'][:2] if operation == 'put_down' else
                  np.asarray(geometry['target']['position'], dtype=float)[:2])
            result = s.place(xy, release_z=.20 if operation == 'place_bin' else .07,
                             retreat_z=.20 if operation == 'place_bin' else .16)
            self.picked_geometry = None
            if operation == 'place_bin':
                s.move([xy[0]-.10, xy[1], .20])
                s.hold(12)
            return result
        if operation == 'hover_target':
            target = geometry['target']['position']
            return s.move([target[0], target[1], .10])
        if operation in {'press', 'prepare_press'}:
            if s.held is not None:
                raise ValueError('Button contact requires releasing the held object first')
            point = np.asarray(geometry['target']['position'], dtype=float)
            # An empty parallel-jaw fist has no required absolute heading for
            # vertical button contact. Resetting yaw to0 can force a different
            # Panda joint branch after repeated pi-symmetric grasps.
            orientation = DOWN.copy()
            orientation[2] = s.obs['eef'][5]
            if operation == 'prepare_press':
                point[2] += .018
                return s.move(point, orientation, gripper=-1)
            prepared = (s.gripper == -1 and np.linalg.norm(s.obs['eef'][:2]-point[:2]) < .015
                        and point[2]-.005 <= s.obs['eef'][2] <= point[2]+.09)
            return s.touch(point, prepared=prepared, rpy=orientation,
                           travel_steps=7 if prepared else 40,
                           hold_steps=7 if prepared else 12)
        if operation == 'wait':
            # Half a simulation second at this adapter's 20 Hz control rate.
            # Coarser jumps can make valid timed commands unissuable. Never
            # clamp this wait to a hidden required visit or task deadline.
            return s.hold(10)
        if operation == 'grid_move':
            point = np.asarray(geometry['target']['center'], dtype=float).copy()
            point[2] = s.obs['eef'][2]
            s.move(point, tolerance=.003)
            return s.hold(8)
        if operation == 'route':
            target = np.asarray(geometry['target']['center'], dtype=float).copy()
            target[2] = s.obs['eef'][2]
            path = route_waypoints(s.obs['eef'][:3], target, geometry['radius'],
                                   clockwise=geometry['clockwise'])
            result = trace_path(s, path[1:], tolerance=.004)
            s.hold(8)
            return result
        if operation == 'insert':
            return self._insert(geometry)
        if operation in {'push', 'tool_push'}:
            return self._push(geometry, tool=operation == 'tool_push')
        raise ValueError(f'Unsupported numerical skill operation: {operation}')
