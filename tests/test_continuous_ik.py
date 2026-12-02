"""Numerical IK continuity, independent of benchmark semantics or simulator."""
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace
from pathlib import Path
import tempfile
import numpy as np

from robomem.code_controller.numerical_ik import order_nearest_solutions, check_robot_pose
from robomem.code_controller.robomme_backend import RoboMMEBackend
from robomem.code_controller.contract import validate_call


class ContinuousIKTests(unittest.TestCase):
    def test_pose_check_uses_robot_only_and_does_not_step_the_environment(self):
        q=np.zeros((1,9))
        tensor=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:q))
        planner=Mock()
        planner.plan_screw.return_value={'status':'Success','position':np.zeros((2,7)),
                                        'duration':1.5}
        planner.move_group_joint_indices=list(range(7))
        planner.move_group='tcp'
        planner.link_name_2_idx={'tcp':8}
        planner.transform_goal_to_wrt_base.side_effect=lambda pose:pose.copy()
        planner.pinocchio_model.get_link_pose.return_value=np.array([.1,0,.2,0,-1,0,0])
        solver=SimpleNamespace(planner=planner,robot=SimpleNamespace(get_qpos=lambda:tensor),
                               base_env=SimpleNamespace(control_timestep=.05))
        env=Mock()
        with patch('robomem.code_controller.numerical_ik.pose_wrapper',
                   return_value=SimpleNamespace(_ee_pose_planner=solver)):
            result=check_robot_pose(env,[.1,0,.2],[-np.pi,0,0])
        np.testing.assert_allclose(result,[1,1.5])
        pose=planner.plan_screw.call_args.args[0]
        np.testing.assert_allclose(pose,[.1,0,.2,0,-1,0,0],atol=1e-10)
        self.assertEqual(planner.plan_screw.call_args.kwargs,
                         {'time_step':.05,'qpos_step':.01,
                          'use_point_cloud':False,'use_attach':False})
        env.step.assert_not_called()
        np.testing.assert_array_equal(q,np.zeros((1,9)))

    def test_success_label_cannot_hide_inaccurate_terminal_pose(self):
        # External planner can label an integrated screw path successful even
        # when its actual FK endpoint misses the requested pose by centimetres.
        for endpoint in ([.017,0,.2,0,-1,0,0],  # measured 83 mm false positive
                         [.1,0,.2,1,0,0,0],   # correct XYZ, wrong orientation
                         [.1,0,.2,0,0,0,0]):  # invalid quaternion
            with self.subTest(endpoint=endpoint):
                q=np.zeros((1,9))
                tensor=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:q))
                planner=Mock()
                planner.plan_screw.return_value={'status':'Success',
                    'position':np.zeros((2,7)),'duration':1.5}
                planner.move_group_joint_indices=list(range(7))
                planner.move_group='tcp'
                planner.link_name_2_idx={'tcp':8}
                planner.transform_goal_to_wrt_base.side_effect=lambda pose:pose.copy()
                planner.pinocchio_model.get_link_pose.return_value=np.array(endpoint)
                solver=SimpleNamespace(planner=planner,
                    robot=SimpleNamespace(get_qpos=lambda:tensor),
                    base_env=SimpleNamespace(control_timestep=.05))
                env=Mock()
                with patch('robomem.code_controller.numerical_ik.pose_wrapper',
                           return_value=SimpleNamespace(_ee_pose_planner=solver)):
                    np.testing.assert_array_equal(
                        check_robot_pose(env,[.1,0,.2],[-np.pi,0,0]),[0.,0.])
                env.step.assert_not_called()

    def test_terminal_pose_check_uses_base_frame_and_preserves_fingers(self):
        q=np.array([[0.,0,0,0,0,0,0,.02,.03]])
        tensor=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:q))
        planner=Mock()
        planner.plan_screw.return_value={'status':'Success',
            'position':np.full((2,7),.1),'duration':1.5}
        planner.move_group_joint_indices=list(range(7))
        planner.move_group='tcp'
        planner.link_name_2_idx={'tcp':8}
        planner.transform_goal_to_wrt_base.return_value=np.array([.715,0,.2,0,-1,0,0])
        # q and -q represent the same orientation.
        planner.pinocchio_model.get_link_pose.return_value=np.array([.715,0,.2,0,1,0,0])
        solver=SimpleNamespace(planner=planner,robot=SimpleNamespace(get_qpos=lambda:tensor),
            base_env=SimpleNamespace(control_timestep=.05))
        with patch('robomem.code_controller.numerical_ik.pose_wrapper',
                   return_value=SimpleNamespace(_ee_pose_planner=solver)):
            np.testing.assert_allclose(check_robot_pose(object(),[.1,0,.2],[-np.pi,0,0]),[1,1.5])
        planner.pinocchio_model.compute_forward_kinematics.assert_called_once()
        np.testing.assert_allclose(
            planner.pinocchio_model.compute_forward_kinematics.call_args.args[0],
            [.1,.1,.1,.1,.1,.1,.1,.02,.03])
        np.testing.assert_array_equal(q[0],[0,0,0,0,0,0,0,.02,.03])

    def test_pose_check_does_not_consume_a_physics_step_or_expose_task_info(self):
        env=Mock()
        with tempfile.TemporaryDirectory() as directory:
            with patch('robomem.code_controller.numerical_ik.install_nearest_ik',return_value={}):
                backend=RoboMMEBackend(env,{'eef_state_list':[np.zeros(6)]},{'task_secret':42},
                                       Path(directory),continuous_ik=True)
            try:
                with patch('robomem.code_controller.numerical_ik.check_robot_pose',
                           return_value=np.array([1.,2.])):
                    obs=backend.dispatch('check_pose',{'position':[0,0,.2],'rpy':[0,0,0]})
                self.assertEqual(backend.steps,0)
                self.assertEqual(set(obs),{'eef','step','pose_check'})
                env.step.assert_not_called()
            finally:
                backend.close()

    def test_check_pose_is_bounded_geometry_only_not_a_semantic_query(self):
        args=validate_call('check_pose',{'position':[.1,0,.2],'rpy':[-np.pi,0,0]})
        self.assertEqual(set(args),{'position','rpy'})
        for extra in ({'target_actor':'cube'},{'gripper':1},{'oracle':True}):
            with self.assertRaises(ValueError):
                validate_call('check_pose',{'position':[.1,0,.2],'rpy':[0,0,0],**extra})
        with self.assertRaises(ValueError):
            validate_call('check_pose',{'position':[.1,0,.2]})

    def test_legacy_backend_does_not_install_new_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('robomem.code_controller.numerical_ik.install_nearest_ik') as install:
                backend = RoboMMEBackend(object(), {}, {}, Path(directory))
                backend.close()
                install.assert_not_called()

    def test_verified_backend_explicitly_installs_episode_local_solver(self):
        marker = {'selected_delta': 0.05}
        env = object()
        with tempfile.TemporaryDirectory() as directory:
            with patch('robomem.code_controller.numerical_ik.install_nearest_ik',
                       return_value=marker) as install:
                backend = RoboMMEBackend(env, {}, {}, Path(directory), continuous_ik=True)
                try:
                    install.assert_called_once_with(env)
                    self.assertIs(backend.ik_diagnostics, marker)
                finally:
                    backend.close()

    def test_nearest_valid_arm_solution_precedes_random_restart_branch(self):
        current = np.zeros(9)
        far, near = current.copy(), current.copy()
        far[6] = -5.5
        near[:7] = 0.1
        solutions = [far, near]
        ordered = order_nearest_solutions(solutions, current)
        self.assertIs(ordered[0], near)
        self.assertIs(solutions[0], far)  # Do not mutate MPlib results.

    def test_panda_limits_are_not_periodic_shortcuts(self):
        current = np.zeros(9)
        current[6] = 2.8
        across_limit, same_branch = current.copy(), current.copy()
        across_limit[6], same_branch[6] = -2.8, 2.1
        self.assertIs(order_nearest_solutions([across_limit, same_branch], current)[0],
                      same_branch)

    def test_finger_configuration_does_not_choose_arm_branch(self):
        current = np.zeros(9)
        a, b = current.copy(), current.copy()
        a[7:] = 100
        b[0] = 0.1
        self.assertIs(order_nearest_solutions([b, a], current)[0], a)

    def test_ties_are_stable_and_empty_results_remain_empty(self):
        a, b = np.zeros(7), np.zeros(7)
        self.assertIs(order_nearest_solutions([a, b], a)[0], a)
        self.assertEqual(order_nearest_solutions([], a), [])

    def test_invalid_numerical_solutions_fail_closed(self):
        with self.assertRaises(ValueError):
            order_nearest_solutions([np.full(7, np.nan)], np.zeros(7))
        with self.assertRaises(ValueError):
            order_nearest_solutions([np.zeros(6)], np.zeros(7))
