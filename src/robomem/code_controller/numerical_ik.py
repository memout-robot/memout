"""Opt-in continuity selection for robot-only MPlib numerical IK.

MPlib returns the successful seeded solve followed by random-restart solutions,
not a distance-sorted list. When the seeded solve fails, blindly taking index 0
can command a different Panda joint branch. Keep all vendor wrappers, limits,
collision checks and failure handling; reorder their already-valid solutions.
This module reads no scene actors, task state, goals, or demonstration contents.
"""
from __future__ import annotations

import numpy as np


def order_nearest_solutions(solutions, current):
    current = np.asarray(current, dtype=float).reshape(-1)
    if len(current) < 7 or not np.isfinite(current).all():
        raise ValueError("Invalid observed arm configuration")
    def distance(q):
        q = np.asarray(q, dtype=float).reshape(-1)
        if len(q) < 7 or not np.isfinite(q).all():
            raise ValueError("Invalid numerical IK solution")
        # These are bounded Panda revolute joints, not periodic coordinates.
        return float(np.linalg.norm(q[:7] - current[:7]))
    return sorted(solutions, key=distance)


def pose_wrapper(env):
    from robomme.env_record_wrapper.EndeffectorDemonstrationWrapper import EndeffectorDemonstrationWrapper
    wrapper = env
    while not isinstance(wrapper, EndeffectorDemonstrationWrapper):
        wrapper = vars(wrapper).get("env")
        if wrapper is None:
            raise RuntimeError("Verified skills require the numerical ee-pose wrapper")
    return wrapper


def check_robot_pose(env, position, rpy):
    """Dry-run screw kinematics using ONLY robot URDF/current joints, no scene.

    The caller supplies the complete pose. This neither selects a target nor
    executes anything. Infeasible means this local screw path failed, not proof
    that no global collision-free joint path exists.
    """
    solver = pose_wrapper(env)._ee_pose_planner
    if solver is None:
        raise RuntimeError("Numerical IK adapter is not initialized")
    sr,sp,sy=np.sin(np.asarray(rpy,dtype=float)/2)
    cr,cp,cy=np.cos(np.asarray(rpy,dtype=float)/2)
    quaternion=np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                         cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])
    qpos=solver.robot.get_qpos().cpu().numpy()[0].copy()
    planner=solver.planner
    goal_world=np.r_[position,quaternion]
    # MPlib integrates a linearized twist; its default 0.1-radian joint step
    # accumulates centimetre-scale FK error even on feasible paths. Use a
    # smaller integration step AND check the actual endpoint, not its label.
    result=planner.plan_screw(goal_world,qpos.copy(),qpos_step=.01,
        time_step=solver.base_env.control_timestep,use_point_cloud=False,use_attach=False)
    if result.get('status')!='Success':
        return np.array([0.,0.])
    path=np.asarray(result.get('position',[]),dtype=float)
    duration=float(result.get('duration',float('nan')))
    if path.ndim!=2 or path.shape[1]!=7 or not len(path) or not np.isfinite(path).all():
        raise RuntimeError("Invalid numerical kinematic path")
    if not np.isfinite(duration) or duration<0:
        raise RuntimeError("Invalid numerical kinematic duration")
    terminal=qpos.copy()
    terminal[planner.move_group_joint_indices]=path[-1]
    planner.pinocchio_model.compute_forward_kinematics(terminal)
    endpoint=np.asarray(planner.pinocchio_model.get_link_pose(
        planner.link_name_2_idx[planner.move_group]),dtype=float)
    goal=np.asarray(planner.transform_goal_to_wrt_base(goal_world),dtype=float)
    if (endpoint.shape!=(7,) or goal.shape!=(7,) or not np.isfinite(endpoint).all()
            or not np.isfinite(goal).all()):
        return np.array([0.,0.])
    norms=np.array([np.linalg.norm(endpoint[3:]),np.linalg.norm(goal[3:])])
    if np.any(np.abs(norms-1)>1e-3):
        return np.array([0.,0.])
    angle=2*np.arccos(np.clip(abs(np.dot(endpoint[3:],goal[3:])/np.prod(norms)),0,1))
    # Stricter than Skills.move's measured 6 mm / .09 rad arrival tolerances.
    if np.linalg.norm(endpoint[:3]-goal[:3])>.003 or angle>.03:
        return np.array([0.,0.])
    return np.array([1.,duration])


def install_nearest_ik(env):
    """Patch only this episode's numerical solver, never global/vendor code."""
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.examples.motionplanning.panda.motionplanner_stick import PandaStickMotionPlanningSolver
    wrapper=pose_wrapper(env)
    # Same robot-only initialization as the vendor's lazy initializer. Outer
    # FailAwareWrapper and inner demonstration/evaluation wrappers stay intact.
    if wrapper._ee_pose_planner is None:
        no_gripper = wrapper.env.unwrapped.spec.id in wrapper._EE_POSE_7D_ENV_IDS
        cls = PandaStickMotionPlanningSolver if no_gripper else PandaArmMotionPlanningSolver
        extra = {"joint_vel_limits": 0.3} if no_gripper else {}
        wrapper._ee_pose_planner = cls(
            wrapper.env, debug=False, vis=False,
            base_pose=wrapper.env.unwrapped.agent.robot.pose,
            visualize_target_grasp_pose=False, print_env_info=False, **extra)
    planner = wrapper._ee_pose_planner.planner
    original = planner.IK
    diagnostics = {}

    def continuous_ik(goal, current, *args, **kwargs):
        status, solutions = original(goal, current, *args, **kwargs)
        ordered = order_nearest_solutions(solutions, current)
        diagnostics.clear()
        if ordered:
            distances = [float(np.linalg.norm(np.asarray(q)[:7]-np.asarray(current)[:7]))
                         for q in solutions]
            diagnostics.update(solution_count=len(solutions), first_delta=distances[0],
                               selected_delta=min(distances),
                               selected_original_index=int(np.argmin(distances)))
        return status, ordered

    planner.IK = continuous_ik
    return diagnostics
