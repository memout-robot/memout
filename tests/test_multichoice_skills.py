"""Planner replacement must not change model decisions or invoke Oracle skills."""
import importlib
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
import tempfile
import importlib.util
import copy
from unittest.mock import patch
import types
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_verified_skills import KinematicRobot


class ActuatorRobot(KinematicRobot):
    def __init__(self):
        super().__init__()
        self.command = 1

    def observe(self):
        o = super().observe()
        o["fingers"] = np.full(2, .04 if self.command > 0 else .02)
        return o

    def step_pose(self, position, rpy, gripper=1):
        self.command = gripper
        return super().step_pose(position, rpy, gripper)


def cube(x=0., y=0.):
    return {"position": [x, y, .04], "center": [x, y, .02],
            "extent": [.04, .04, .04], "top": .04,
            "grasp_width": .04, "grasp_length": .04, "grasp_yaw": 0.}


class MultiChoiceSkillTests(unittest.TestCase):
    def module(self):
        name = 'robomem.adapters.robomme_skill_actions'
        self.assertIsNotNone(importlib.util.find_spec(name),
                             'multi-choice to our numeric skills adapter is missing')
        return importlib.import_module(name)

    def test_pick_place_keeps_one_grasp_across_separate_agent_decisions(self):
        m = self.module()
        robot = ActuatorRobot()
        executor = m.ActionSkills(robot)
        executor.execute('pick', {'selected': cube(.04, -.04)})
        self.assertIsNotNone(executor.skill.held)
        executor.execute('place', {'target': cube(-.06, .03)})
        self.assertIsNone(executor.skill.held)
        self.assertGreater(sum(robot.observe()['fingers']), .065)
        self.assertLess(np.linalg.norm(robot.position[:2] - [-.06, .03]), .006)

    def test_pick_uses_given_target_instead_of_choosing_another_object(self):
        executor = self.module().ActionSkills(ActuatorRobot())
        executor.execute('pick', {'selected': cube(-.10, .08)})
        np.testing.assert_allclose(executor.skill.held['target'][:2], [-.10, .08])

    def test_successive_pick_actions_explicitly_release_previous_grasp_before_next(self):
        executor = self.module().ActionSkills(ActuatorRobot())
        executor.execute('pick_cover', {'selected': cube(-.08, 0.)})
        previous = executor.skill.held
        executor.execute('pick_cover', {'selected': cube(.08, .03)})
        self.assertIsNot(executor.skill.held, previous)
        np.testing.assert_allclose(executor.skill.held['target'][:2], [.08, .03])

    def test_unknown_action_never_falls_back_to_an_oracle_or_moves(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            executor.execute('oracle_fallback', {})
        self.assertEqual(robot.step, 0)

    def test_missing_explicit_target_fails_before_motion(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        with self.assertRaises((ValueError, KeyError)):
            executor.execute('pick', {})
        self.assertEqual(robot.step, 0)

    def test_obb_geometry_keeps_supplied_center_and_metric_top(self):
        m = self.module()
        vertices = np.array([[x, y, z] for x in [-.02, .02]
                             for y in [-.01, .01] for z in [0., .04]])
        g = m.proposal_from_box([.1, -.2, .02], vertices + [.1, -.2, 0.],
                                np.eye(3), [.04, .02, .04])
        np.testing.assert_allclose(g['center'], [.1, -.2, .02])
        np.testing.assert_allclose(g['position'], [.1, -.2, .04])
        self.assertAlmostEqual(g['grasp_width'], .02)
        self.assertAlmostEqual(g['grasp_length'], .04)

    def test_route_geometry_reaches_requested_target_on_requested_side(self):
        points = self.module().route_waypoints([0., 0., .07], [.1, 0., .07],
                                               .06, clockwise=True)
        np.testing.assert_allclose(points[0], [0, 0, .07])
        np.testing.assert_allclose(points[-1], [.1, 0, .07])
        self.assertGreater(points[len(points)//2, 1], .02)
        other = self.module().route_waypoints([0., 0., .07], [.1, 0., .07],
                                              .06, clockwise=False)
        self.assertLess(other[len(other)//2, 1], -.02)

    def test_dispatch_uses_only_selected_geometry_not_goal_answers(self):
        m = self.module()
        self.assertTrue(hasattr(m, 'command_spec'), 'explicit action dispatch is missing')
        class Scene:
            cube = 'cube'
            target = 'target'
            button = 'button'
            def __getattr__(self, name):
                raise AssertionError('Undeclared scene read: '+name)
        op, geo = m.command_spec('PickXtimes', 'a', 'chosen', Scene(),
                                 lambda actor: {'actor': actor}, [0, 0, .2])
        self.assertEqual(op, 'pick')
        self.assertEqual(geo, {'selected': {'actor': 'chosen'}})
        op, geo = m.command_spec('PickXtimes', 'b', None, Scene(),
                                 lambda actor: {'actor': actor}, [0, 0, .2])
        self.assertEqual((op, geo), ('place', {'target': {'actor': 'target'}}))

    def test_grid_direction_comes_from_command_not_demonstration_or_task_stage(self):
        m = self.module()
        self.assertTrue(hasattr(m, 'command_spec'), 'explicit action dispatch is missing')
        markers = [cube(x, y) for x in [0, .08] for y in [0, .08]]
        scene = SimpleNamespace(targets_grid=markers)
        op, geo = m.command_spec('PatternLock', 'a', None, scene, lambda x: x,
                                 [0, 0, .07])
        self.assertEqual(op, 'grid_move')
        np.testing.assert_allclose(geo['target']['center'][:2], [.08, 0])

    def test_stopcube_wait_never_reads_privileged_required_event_time(self):
        m = self.module()
        self.assertTrue(hasattr(m, 'command_spec'), 'explicit action dispatch is missing')
        class NoSceneReads:
            def __getattr__(self, name):
                raise AssertionError('Wait must not read '+name)
        self.assertEqual(m.command_spec('StopCube', 'b', None, NoSceneReads(),
                                        lambda x: x, [0, 0, .07]), ('wait', {}))

    def test_wait_is_bounded_and_does_not_clamp_to_task_events(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        executor.execute('wait', {})
        self.assertGreater(robot.step, 0)
        self.assertLessEqual(robot.step, 20)

    def test_wait_resolution_can_issue_press_within_valid_timing_window(self):
        # A measured 88-step preparation and 9-step contact delay: with fixed
        # 20-step waits all possible contact times miss the [207,213] window.
        # This is actuator controllability, not a policy/memory success test.
        robot = ActuatorRobot()
        robot.step = 88
        executor = self.module().ActionSkills(robot)
        reachable = False
        for _ in range(30):
            contact = robot.step+9
            if 207 <= contact <= 213:
                reachable = True
                break
            if contact > 213:
                break
            executor.execute('wait', {})
        self.assertTrue(reachable, 'wait quantization makes a valid timed command unissuable')

    def test_button_contact_preserves_empty_wrist_heading_after_repeated_picks(self):
        class HeadingRobot(ActuatorRobot):
            def __init__(self):
                super().__init__()
                self.rpy[2] = 3.317
                self.headings = []
            def step_pose(self, position, rpy, gripper=1):
                result = super().step_pose(position, rpy, gripper)
                self.headings.append(float(self.rpy[2]))
                return result
        for operation in ['prepare_press', 'press']:
            with self.subTest(operation=operation):
                robot = HeadingRobot()
                executor = self.module().ActionSkills(robot)
                executor.execute(operation, {'target': cube()})
                self.assertTrue(robot.headings)
                self.assertLess(max(abs(yaw-3.317) for yaw in robot.headings), .01)

    def test_joint_guard_rejects_far_only_success_before_actuation(self):
        m = importlib.import_module('robomem.adapters.robomme_skill_executor')
        self.assertTrue(hasattr(m, 'bounded_ik'), 'per-step discontinuous IK guard is missing')
        diagnostics = {}
        original = lambda goal, current: ('Success', [np.full(7, 1.7)])
        status, solutions = m.bounded_ik(original, diagnostics)(np.zeros(7), np.zeros(9))
        self.assertNotEqual(status, 'Success')
        self.assertEqual(solutions, [])
        self.assertTrue(diagnostics['joint_jump_rejected'])

    def test_joint_guard_preserves_near_solution_and_never_wraps_bounded_joints(self):
        m = importlib.import_module('robomem.adapters.robomme_skill_executor')
        self.assertTrue(hasattr(m, 'bounded_ik'), 'per-step discontinuous IK guard is missing')
        current = np.zeros(9)
        current[6] = 2.8
        near, far = current[:7].copy(), current[:7].copy()
        near[6], far[6] = 2.7, -2.8
        original = lambda goal, q: ('Success', [near, far])
        status, solutions = m.bounded_ik(original, {})(np.zeros(7), current)
        self.assertEqual(status, 'Success')
        self.assertEqual(len(solutions), 1)
        np.testing.assert_array_equal(solutions[0], near)

    def test_installed_hook_never_calls_official_solve_and_returns_dense_frames(self):
        name = 'robomem.adapters.robomme_skill_executor'
        self.assertIsNotNone(importlib.util.find_spec(name), 'executor hook is missing')
        module = importlib.import_module(name)
        class Wrapper:
            env_id = 'PickXtimes'
            env = SimpleNamespace(unwrapped=SimpleNamespace(target='target'))
            def _execute_selected_option(self, *args):
                raise AssertionError('Official skill executed')
            def _apply_position_target(self, selected, option, pixel):
                selected.update(obj='selected')
        class Backend:
            steps = 0
            ended = False
            motion = []
            obs = {'front_rgb_list': [np.zeros((2, 2, 3), dtype=np.uint8)]}
            info = {'status': 'ongoing'}
        class PhysicalActions:
            skill = SimpleNamespace(obs={'eef': np.array([0, 0, .2, 0, 0, 0])})
            def execute(self, operation, geometry):
                if operation != 'pick' or geometry != {'selected': {'actor': 'selected'}}:
                    raise AssertionError((operation, geometry))
                backend.steps += 2
                backend.motion.extend([np.ones((2, 2, 3), dtype=np.uint8)*i for i in [1, 2]])
                return {'held': True}
        backend = Backend()
        wrapper = Wrapper()
        with tempfile.TemporaryDirectory() as directory:
            hook = module.SkillExecutorHook(wrapper, backend, PhysicalActions(),
                                             Path(directory), geometry_reader=lambda x: {'actor': x})
            selected = {}
            option = {'label': 'a', 'action': 'pick up the cube', 'available': ['selected'],
                      'solve': lambda: (_ for _ in ()).throw(AssertionError('Oracle closure called'))}
            wrapper._apply_position_target(selected, option, [12, 13])
            obs, reward, ended, truncated, info = wrapper._execute_selected_option(0, [option])
            self.assertEqual(len(obs['front_rgb_list']), 2)
            self.assertEqual(int(obs['front_rgb_list'][-1][0, 0, 0]), 2)
            self.assertEqual(info['status'], 'ongoing')
            self.assertFalse(ended)
            hook.close()

    def test_local_replay_requires_explicit_diagnostic_permission_for_test_split(self):
        path = Path(__file__).resolve().parents[1]/'scripts/replay_multichoice_skills.py'
        self.assertTrue(path.exists(), 'zero-API motion replay entrypoint is missing')
        spec = importlib.util.spec_from_file_location('mc_replay', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        base = ['--task', 'MoveCube', '--episode', '0', '--commands-from', 'trace.jsonl',
                '--out', 'unused', '--split', 'test']
        with self.assertRaises(SystemExit):
            module.parse_args(base)
        args = module.parse_args([*base, '--diagnostic-replay'])
        self.assertTrue(args.diagnostic_replay)
        self.assertEqual(args.split, 'test')

    def test_executor_flag_preserves_both_multiturn_model_requests_byte_for_byte(self):
        # Catch conditional prompt/memory/history augmentation, extra model
        # calls, or switching the skills condition to one-shot code generation.
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('multichoice_runner', root/'scripts/run_multichoice_episode.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        captures = []
        options = [{'label': 'a', 'action': 'pick', 'need_parameter': False},
                   {'label': 'b', 'action': 'place', 'need_parameter': False}]
        class Env:
            def __init__(self): self.count = 0
            def reset(self):
                return {'front_rgb_list': [np.full((32,32,3), i, dtype=np.uint8) for i in [10,20]]}, {
                    'task_goal': ['remember the demonstration'], 'available_multi_choices': options}
            def step(self, action):
                self.count += 1
                expected = 'a' if self.count == 1 else 'b'
                if action != {'choice': expected}: raise AssertionError(action)
                return {'front_rgb_list': [np.full((32,32,3), self.count*30, dtype=np.uint8)]}, 0, self.count==2, False, {
                    'status': 'success' if self.count==2 else 'ongoing', 'success': self.count==2,
                    'available_multi_choices': options}
        class Builder:
            def __init__(self, **kwargs): pass
            def make_env_for_episode(self, *args, **kwargs): return Env()
        class Model:
            def generate(self, messages):
                captures.append(copy.deepcopy(messages))
                count = len(captures)
                return SimpleNamespace(text='{"choice":"'+('a' if count%2 else 'b')+'"}',
                    cost_usd=0, tokens_in=10, tokens_out=10, reasoning='', reasoning_details=[], reasoning_tokens=0)
        fake_package = types.ModuleType('robomme')
        fake_env = types.ModuleType('robomme.robomme_env')
        fake_wrapper = types.ModuleType('robomme.env_record_wrapper')
        fake_wrapper.BenchmarkEnvBuilder = Builder
        fake_hook = SimpleNamespace(close=lambda: None, backend=SimpleNamespace(close=lambda: None, steps=2))
        with tempfile.TemporaryDirectory() as directory:
            notes = Path(directory)/'archived_notes.json'
            notes.write_text(json.dumps({'MoveCube': 'a fixed archived task instruction'}))
            for executor in ['oracle', 'verified-skills']:
                argv = ['run_multichoice_episode.py', '--task', 'MoveCube', '--episode', '0',
                        '--out', str(Path(directory)/executor), '--no-video',
                        '--control-history', 'contact-sheet', '--task-notes-file', str(notes)]
                if executor != 'oracle': argv += ['--executor', executor, '--formal']
                with patch.dict(sys.modules, {'robomme': fake_package, 'robomme.robomme_env': fake_env,
                     'robomme.env_record_wrapper': fake_wrapper}), patch.object(sys, 'argv', argv), \
                     patch.object(runner, 'build_model', return_value=Model()), \
                     patch.object(runner, 'provider', return_value={}), \
                     patch('robomem.adapters.robomme_skill_executor.install_skill_executor', return_value=fake_hook):
                    runner.main()
        self.assertEqual(len(captures), 4)
        self.assertEqual(captures[:2], captures[2:])
        self.assertIn('a fixed archived task instruction', captures[0][0]['content'][0]['text'])

    def test_insert_does_not_choose_or_grasp_an_end_for_the_agent(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        with self.assertRaisesRegex(ValueError, 'held rod'):
            executor.execute('insert', {'box': cube(), 'side': -1})
        self.assertEqual(robot.step, 0)

    def test_insert_preserves_explicit_grasp_and_uses_requested_world_side(self):
        m = self.module()
        robot = ActuatorRobot()
        executor = m.ActionSkills(robot)
        rod = cube(-.1, 0.)
        rod.update(rod_axis=[1., 0.], free_reach=.12, grasp_width=.02, grasp_length=.08)
        executor.execute('pick_rod', {'selected': rod})
        original_grasp = executor.skill.held
        box = cube(0., .15)
        box.update(axes=[[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]],
                   box_extents=[.18, .08, .08])
        result = executor.execute('insert', {'box': box, 'side': -1})
        self.assertIs(executor.skill.held, original_grasp)
        self.assertLess(result['entry'][1], .15)
        np.testing.assert_allclose(result['inward'], [0., 1.])
        self.assertFalse(result['effect_verified'])

    def test_tool_push_requires_previously_held_tool_without_substituting_gripper(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        with self.assertRaisesRegex(ValueError, 'held rod'):
            executor.execute('tool_push', {'cube': cube(), 'target': cube(.1, 0)})
        self.assertEqual(robot.step, 0)

    def test_blocked_push_does_not_claim_verified_cube_movement(self):
        executor = self.module().ActionSkills(ActuatorRobot())
        block = cube()
        result = executor.execute('push', {'cube': block, 'target': cube(.10, 0),
                                           'refresh_cube': lambda: block})
        self.assertFalse(result['effect_verified'])
        self.assertGreater(result['final_error'], .09)

    def test_push_finishes_with_open_hand_as_original_action_contract_requires(self):
        robot = ActuatorRobot()
        executor = self.module().ActionSkills(robot)
        goal = cube(.10, 0)
        executor.execute('push', {'cube': cube(), 'target': goal, 'refresh_cube': lambda: goal})
        self.assertGreater(sum(robot.observe()['fingers']), .065)

    def test_tool_push_releases_tool_instead_of_leaving_implicit_cleanup_to_agent(self):
        executor = self.module().ActionSkills(ActuatorRobot())
        rod = cube(-.1, 0.)
        rod.update(rod_axis=[1., 0.], free_reach=.12, grasp_width=.02, grasp_length=.08)
        executor.execute('pick_rod', {'selected': rod})
        goal = cube(.10, 0)
        result = executor.execute('tool_push', {'cube': cube(), 'target': goal, 'refresh_cube': lambda: goal})
        self.assertTrue(result['effect_verified'])
        self.assertIsNone(executor.skill.held)

    def test_diagnostic_preserves_failure_reason_from_fail_aware_wrapper(self):
        path = Path(__file__).resolve().parents[1]/'scripts/replay_multichoice_skills.py'
        spec = importlib.util.spec_from_file_location('mc_replay_error', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, 'diagnostic_outcome'))
        result = module.diagnostic_outcome({'status': 'error', 'error_message': 'bad target geometry',
                                            'task_goal': 'not a diagnostic error'})
        self.assertEqual(result['error'], 'bad target geometry')
        self.assertNotIn('task_goal', result)

    def test_grounding_articulated_button_uses_link_surfaces_not_root_as_rigid_body(self):
        m = importlib.import_module('robomem.adapters.robomme_skill_executor')
        class Body:
            def __init__(self, low, high): self.low, self.high = low, high
        links = [SimpleNamespace(_objs=[Body(0., .01)]), SimpleNamespace(_objs=[Body(.02, .04)])]
        button = SimpleNamespace(_objs=[object()], get_links=lambda: links,
                                  pose=SimpleNamespace(p=np.array([[.1, -.1, 0.]])))
        def mesh(body, **kwargs):
            return SimpleNamespace(vertices=np.array([[x, y, z] for x in [.08, .12]
                 for y in [-.12, -.08] for z in [body.low, body.high]]))
        def merge(meshes):
            vertices = np.concatenate([x.vertices for x in meshes])
            return SimpleNamespace(bounding_box_oriented=SimpleNamespace(vertices=vertices,
                primitive=SimpleNamespace(transform=np.eye(4), extents=np.array([.04, .04, .04]))))
        fake_sapien = types.ModuleType('sapien')
        fake_sapien.physx = SimpleNamespace(PhysxRigidBaseComponent=Body)
        fake_mesh = types.ModuleType('mani_skill.utils.geometry.trimesh_utils')
        fake_mesh.get_component_mesh, fake_mesh.merge_meshes = mesh, merge
        with patch.dict(sys.modules, {'sapien': fake_sapien,
             'mani_skill.utils.geometry.trimesh_utils': fake_mesh}):
            g = m.ground_actor(button)
        np.testing.assert_allclose(g['center'], [.1, -.1, 0.])
        self.assertAlmostEqual(g['top'], .04)

    def test_verified_runner_refuses_existing_output_before_touching_artifacts(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('mc_existing_output', root/'scripts/run_multichoice_episode.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        package = types.ModuleType('robomme')
        env_module = types.ModuleType('robomme.robomme_env')
        wrapper = types.ModuleType('robomme.env_record_wrapper')
        class Builder:
            def __init__(self, **kwargs):
                raise AssertionError('Must refuse existing output BEFORE constructing simulator')
        wrapper.BenchmarkEnvBuilder = Builder
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory)/'actions.jsonl'
            marker.write_text('immutable prior actions\n')
            argv = ['run_multichoice_episode.py', '--task', 'MoveCube', '--out', directory,
                    '--executor', 'verified-skills', '--formal']
            with patch.dict(sys.modules, {'robomme': package, 'robomme.robomme_env': env_module,
                     'robomme.env_record_wrapper': wrapper}), patch.object(sys, 'argv', argv):
                with self.assertRaises(FileExistsError):
                    runner.main()
            self.assertEqual(marker.read_text(), 'immutable prior actions\n')

    def test_video_keeps_executed_frames_even_when_outer_wrapper_returns_empty_error_batch(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('mc_failed_video', root/'scripts/run_multichoice_episode.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        full_motion = [np.full((32,32,3), i, dtype=np.uint8) for i in [30,40]]
        options = [{'label': 'a', 'action': 'pick', 'need_parameter': False}]
        class Env:
            def reset(self):
                return {'front_rgb_list': [np.zeros((32,32,3),dtype=np.uint8)]}, {
                    'task_goal': ['pick'], 'available_multi_choices': options}
            def step(self, action):
                return {}, 0, True, False, {'status': 'error', 'error_message': 'physical action stalled'}
        class Builder:
            def __init__(self, **kwargs): pass
            def make_env_for_episode(self, *args, **kwargs): return Env()
        package = types.ModuleType('robomme')
        env_module = types.ModuleType('robomme.robomme_env')
        wrapper = types.ModuleType('robomme.env_record_wrapper')
        wrapper.BenchmarkEnvBuilder = Builder
        backend = SimpleNamespace(steps=2, motion=full_motion, close=lambda: None)
        hook = SimpleNamespace(backend=backend, close=lambda: None)
        response = SimpleNamespace(text='{"choice":"a"}', cost_usd=0, reasoning='',
            reasoning_details=[], reasoning_tokens=0, tokens_in=10, tokens_out=10)
        model = SimpleNamespace(generate=lambda messages: response)
        captured = []
        def video(out, demo, frames):
            captured.extend(frames)
            return 'captured full failed motion'
        with tempfile.TemporaryDirectory() as directory:
            argv = ['runner', '--task', 'MoveCube', '--out', str(Path(directory)/'new'),
                    '--executor', 'verified-skills', '--formal']
            with patch.dict(sys.modules, {'robomme': package, 'robomme.robomme_env': env_module,
                 'robomme.env_record_wrapper': wrapper}), patch.object(sys, 'argv', argv), \
                 patch.object(runner, 'build_model', return_value=model), \
                 patch.object(runner, 'provider', return_value={}), \
                 patch.object(runner, 'render_episode', side_effect=video), \
                 patch('robomem.adapters.robomme_skill_executor.install_skill_executor', return_value=hook):
                runner.main()
        self.assertEqual(len(captured), 2)
        self.assertTrue(np.array_equal(captured[-1], full_motion[-1]))


if __name__ == '__main__':
    unittest.main()
