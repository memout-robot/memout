"""Opt-in execution hook. Original model/memory/grounding code stays in charge.

Official option metadata and target geometry are retained, but their solve
closures are NEVER invoked. Numerical robot IK is not a semantic Oracle policy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from .robomme_skill_actions import ActionSkills, command_spec, proposal_from_box
from ..code_controller.contract import validate_call
from ..code_controller.robomme_backend import RoboMMEBackend
from ..code_controller.sandbox import StopExecution


def bounded_ik(original, diagnostics, max_delta=.25):
    """Per-CONTROL-STEP guard, not a global reachability/preflight constraint.

    Sorting solutions is insufficient when every returned joint branch is far
    away. Reject before actuator stepping rather than teleporting to that branch.
    Panda joints are bounded: differences must NOT be modulo2pi.
    """
    def solve(goal, current, *args, **kwargs):
        status, solutions = original(goal, current, *args, **kwargs)
        if status != 'Success' or not len(solutions):
            return status, solutions
        q = np.asarray(current, dtype=float).reshape(-1)
        near = [s for s in solutions if np.linalg.norm(np.asarray(s)[:7]-q[:7]) <= max_delta]
        if not near:
            diagnostics.update(joint_jump_rejected=True, joint_step_limit=max_delta,
                               rejected_min_delta=min(float(np.linalg.norm(np.asarray(s)[:7]-q[:7])) for s in solutions))
            return 'RejectedDiscontinuousIK', []
        return status, near
    return solve


class GuardedBackend(RoboMMEBackend):
    """Guard only actuator steps; do not restrict whole-path screw preflights."""
    def _step(self, position, rpy, gripper):
        from ..code_controller.numerical_ik import pose_wrapper
        planner = pose_wrapper(self.env)._ee_pose_planner.planner
        original = planner.IK
        planner.IK = bounded_ik(original, self.ik_diagnostics)
        try:
            return super()._step(position, rpy, gripper)
        finally:
            planner.IK = original


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def ground_actor(actor):
    """Existing simulator geometry privilege, not an inferred task answer."""
    from sapien import physx
    from mani_skill.utils.geometry.trimesh_utils import get_component_mesh, merge_meshes
    # Buttons are ARTICULATIONS, not rigid Actors. Their root object has no
    # entity.find_component_by_type; measure their physical links instead.
    objects = [link._objs[0] for link in actor.get_links()] if hasattr(actor, 'get_links') else [actor._objs[0]]
    bodies = [obj if isinstance(obj, physx.PhysxRigidBaseComponent) else
              obj.find_component_by_type(physx.PhysxRigidBaseComponent) for obj in objects]
    center = _array(actor.pose.p).reshape(-1, 3)[0]
    meshes = [get_component_mesh(body, to_world_frame=True) for body in bodies if body is not None]
    mesh = merge_meshes([m for m in meshes if m is not None])
    if mesh is None:
        # Some visual-only target markers have no collision surface. Their
        # explicit actor origin remains the baseline's grounded target point.
        return {'center': center.tolist(), 'position': center.tolist(), 'top': float(center[2]),
                'source': 'retained_baseline_simulator_grounding', 'has_shape': False}
    obb = mesh.bounding_box_oriented
    box = obb.primitive
    result = proposal_from_box(center, obb.vertices, box.transform[:3, :3], box.extents)
    result['axes'] = box.transform[:3, :3].tolist()
    result['box_extents'] = box.extents.tolist()
    articulation = getattr(actor, 'articulation', None)
    if articulation is not None:
        others = [link for link in articulation.links if link is not actor]
        if len(others) == 1:
            other = others[0]
            other_center = _array(other.pose.p).reshape(-1, 3)[0]
            axis = other_center[:2]-center[:2]
            length = float(np.linalg.norm(axis))
            if length > 1e-6:
                axis /= length
                other_mesh = get_component_mesh(other._objs[0], to_world_frame=True)
                reach = float(np.max((other_mesh.vertices[:, :2]-center[:2]) @ axis))
                result.update(rod_axis=axis.tolist(), free_reach=reach)
    return result


class NumericalRobot:
    """Only the existing numerical contract is exposed to our CPU skills."""
    def __init__(self, backend):
        self.backend = backend

    def observe(self):
        return self.backend.observe()

    def check_pose(self, position, rpy):
        args = validate_call('check_pose', {'position': np.asarray(position).tolist(),
                                          'rpy': np.asarray(rpy).tolist()})
        o = self.backend.dispatch('check_pose', args)
        return {'feasible': bool(o['pose_check'][0]), 'duration': float(o['pose_check'][1])}

    def step_pose(self, position, rpy, gripper=1):
        args = validate_call('step_pose', {'position': np.asarray(position).tolist(),
                             'rpy': np.asarray(rpy).tolist(), 'gripper': float(gripper)})
        return self.backend.dispatch('step_pose', args)

    def move_pose(self, position, rpy=None, gripper=1, max_steps=80, tolerance=.006):
        args = validate_call('move_pose', {'position': np.asarray(position).tolist(),
            'rpy': None if rpy is None else np.asarray(rpy).tolist(), 'gripper': float(gripper),
            'max_steps': max_steps, 'tolerance': tolerance})
        return self.backend.dispatch('move_pose', args)


class SkillExecutorHook:
    def __init__(self, wrapper, backend, actions, out, *, geometry_reader=ground_actor):
        self.wrapper, self.backend, self.actions = wrapper, backend, actions
        self.read_geometry = geometry_reader
        self.selected = None
        self.original_execute = wrapper._execute_selected_option
        self.original_ground = wrapper._apply_position_target
        self.log = (Path(out)/'skill_actions.jsonl').open('x')
        wrapper._apply_position_target = self.capture_target
        wrapper._execute_selected_option = self.execute_selected

    def capture_target(self, selected_target, option, target_pixel):
        self.original_ground(selected_target, option, target_pixel)
        self.selected = selected_target.get('obj')

    def execute_selected(self, option_idx, solve_options):
        option = solve_options[option_idx]
        start = len(self.backend.motion)
        self.backend.started = time.monotonic()  # Model thinking is not robot execution time.
        operation, geometry = command_spec(
            self.wrapper.env_id, option['label'], self.selected,
            self.wrapper.env.unwrapped, self.read_geometry, self.actions.skill.obs['eef'][:3])
        row = {'choice': option['label'], 'action': option['action'], 'operation': operation,
               'start_step': self.backend.steps, 'oracle_solve_called': False,
               'grounding': 'retained_baseline_simulator_geometry'}
        try:
            self.actions.execute(operation, geometry)
        except StopExecution:
            if not self.backend.ended:
                raise
        except BaseException as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            row.update(end_step=self.backend.steps, frames=len(self.backend.motion)-start)
            self.log.write(json.dumps(row)+'\n')
            self.log.flush()
        obs = dict(self.backend.obs)
        obs['front_rgb_list'] = self.backend.motion[start:]
        return obs, 0., self.backend.ended, False, dict(self.backend.info)

    def close(self):
        self.wrapper._apply_position_target = self.original_ground
        self.wrapper._execute_selected_option = self.original_execute
        self.log.close()


def install_skill_executor(env, obs, info, out, *, max_steps=1300):
    """Attach after the original reset; never reset or regenerate the demo."""
    from robomme.env_record_wrapper.EndeffectorDemonstrationWrapper import EndeffectorDemonstrationWrapper
    wrapper = env
    while not hasattr(type(wrapper), '_execute_selected_option'):
        wrapper = vars(wrapper).get('env')
        if wrapper is None:
            raise ValueError('Expected the original multi-choice wrapper')
    numerical = EndeffectorDemonstrationWrapper(wrapper.env, action_repr='rpy')
    backend = GuardedBackend(numerical, obs, info, Path(out), max_steps=max_steps,
                              timeout_s=240, continuous_ik=True)
    hook = SkillExecutorHook(wrapper, backend, ActionSkills(NumericalRobot(backend)), out)
    return hook
