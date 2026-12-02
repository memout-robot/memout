"""Regressions for developer execution and generic skills, not task success claims."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class VerifiedSkillTests(unittest.TestCase):
    def skills_module(self):
        path = ROOT / "src/robomem/code_controller/skills.py"
        self.assertTrue(path.exists(), "reusable public skill implementation is missing")
        spec = importlib.util.spec_from_file_location("public_skills", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def runner(self):
        spec = importlib.util.spec_from_file_location("local_runner", ROOT / "scripts/run_code_controller_episode.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_local_program_has_explicit_developer_provenance_and_no_model(self):
        args = self.runner().parse_args(["--task", "SwingXtimes", "--out", "unused",
                                         "--local-program", "program.py"])
        self.assertEqual(args.model, "local:codex-development")
        self.assertEqual(args.stage, "development")

    def test_local_program_cannot_be_used_for_formal_test_or_feedback(self):
        module = self.runner()
        for extra in (["--formal", "--split", "test"], ["--split", "test"],
                      ["--feedback-run", "old"], ["--replay-run", "old"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                module.parse_args(["--task", "SwingXtimes", "--out", "unused",
                                   "--local-program", "program.py", *extra])

    def test_skill_library_test_requires_explicit_formal_authorization(self):
        module = self.runner()
        args = module.parse_args(["--task", "SwingXtimes", "--out", "unused", "--skill-library"])
        self.assertTrue(args.skill_library)
        with self.assertRaises(SystemExit):
            module.parse_args(["--task", "SwingXtimes", "--out", "unused",
                               "--skill-library", "--split", "test"])
        approved=module.parse_args(["--task", "SwingXtimes", "--out", "unused",
                                   "--skill-library", "--formal", "--split", "test"])
        self.assertEqual(approved.stage,"formal")
        with self.assertRaises(SystemExit):
            module.parse_args(["--task", "SwingXtimes", "--out", "unused",
                               "--skill-library", "--formal", "--split", "test",
                               "--local-program","program.py"])

    def test_skill_runtime_defaults_match_verified_budget_without_changing_legacy(self):
        module=self.runner()
        base=["--task","SwingXtimes","--out","unused"]
        legacy=module.parse_args(base)
        enabled=module.parse_args([*base,"--skill-library"])
        explicit=module.parse_args([*base,"--skill-library","--max-steps","1600"])
        self.assertEqual((legacy.max_steps,legacy.timeout),(1300,180))
        self.assertEqual((enabled.max_steps,enabled.timeout),(2000,240))
        self.assertEqual(explicit.max_steps,1600)

    def test_test_scene_replay_requires_explicit_nonformal_diagnostic_stage(self):
        runner=self.runner()
        base=['--task','VideoUnmask','--out','unused','--split','test']
        args=runner.parse_args([*base,'--diagnostic-replay','--replay-run','prior'])
        self.assertEqual(args.stage,'diagnostic_replay')
        self.assertFalse(args.formal)
        for extra in (['--replay-run','prior'],['--diagnostic-replay'],
                      ['--diagnostic-replay','--replay-run','prior','--formal'],
                      ['--diagnostic-replay','--replay-run','prior','--feedback-run','prior'],
                      ['--diagnostic-replay','--replay-run','prior','--local-program','x.py']):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                runner.parse_args([*base,*extra])
        with self.assertRaises(SystemExit):
            runner.parse_args(['--task','VideoUnmask','--out','unused',
                               '--diagnostic-replay','--replay-run','prior'])

    def test_skill_prompt_keeps_the_same_memory_images_and_documents_only_public_skills(self):
        path = ROOT / "src/robomem/code_controller/skill_prompt.py"
        self.assertTrue(path.exists(), "skill-enabled prompt is missing")
        from robomem.code_controller.skill_prompt import render_skill_messages
        from robomem.code_controller.prompt import render_code_messages
        image = np.zeros((4,4,3), dtype=np.uint8)
        public = {"eef": np.zeros(6), "fingers": np.zeros(2), "front_rgb": image,
                  "front_intrinsic": np.eye(3), "front_extrinsic": np.eye(3,4)}
        baseline = render_code_messages(["public instruction"], public, image)
        enabled = render_skill_messages("SwingXtimes", ["public instruction"], public, image,
                                       max_steps=2000,timeout_s=240)
        images = lambda msgs: [p for p in msgs[0]["content"] if p["type"]=="image_url"]
        self.assertEqual(images(baseline), images(enabled))
        self.assertIn("public_skills", enabled[0]["content"][0]["text"])
        self.assertIn("negative world y", enabled[0]["content"][0]["text"])
        self.assertIn("Budget: 2000 physics steps and 240 seconds",enabled[0]["content"][0]["text"])
        self.assertNotIn("Budget: 1300",enabled[0]["content"][0]["text"])

    def test_local_bundle_contains_exact_skill_source_and_program_without_api(self):
        module = self.runner()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.py"
            path.write_text("from public_skills import Skills\ndef main(robot,memory): return Skills.__name__\n")
            source = module.bundle_local_program(path)
            namespace = {}
            exec(compile(source, "bundle.py", "exec"), namespace)
            self.assertEqual(namespace["main"](None, {}), "Skills")

    def test_move_continues_short_progressing_segments_preserving_grasp(self):
        module = self.skills_module()
        robot = KinematicRobot()
        skill = module.Skills(robot)
        skill.hold(2, gripper=-1)
        result = skill.move([0.12, 0, 0.2], max_steps=120)
        self.assertLess(np.linalg.norm(result["eef"][:3]-[0.12, 0, 0.2]), 0.007)
        self.assertTrue(all(grip == -1 for grip in robot.grips))

    def test_contact_stall_is_reported_without_claiming_verified_effect(self):
        module = self.skills_module()
        robot = KinematicRobot(floor=0.03)
        skill = module.Skills(robot)
        result = skill.touch([0, 0, 0.04], depth=0.025, travel_steps=35, hold_steps=5)
        self.assertTrue(result["contact_candidate"])
        self.assertFalse(result["effect_verified"])
        self.assertGreaterEqual(result["measured_z"], 0.03)

    def test_prepared_press_has_no_hidden_approach_or_closure_delay(self):
        module=self.skills_module()
        robot=KinematicRobot()
        robot.position=np.array([0.,0.,0.065])
        skill=module.Skills(robot)
        skill.hold(2,gripper=-1)
        before=robot.step
        skill.touch([0,0,0.04],prepared=True,travel_steps=6,hold_steps=3)
        self.assertEqual(robot.step-before,9)

    def test_unprepared_fast_press_rejects_before_motion(self):
        module=self.skills_module()
        robot=KinematicRobot()
        skill=module.Skills(robot)
        with self.assertRaisesRegex(ValueError,"prepared"):
            skill.touch([0.2,0.2,0.04],prepared=True)
        self.assertEqual(robot.step,0)

    def test_free_space_stall_is_not_reported_as_motion_success(self):
        module = self.skills_module()
        robot = KinematicRobot(floor=0.15)
        skill = module.Skills(robot)
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            skill.move([0, 0, 0.02], max_steps=100)

    def test_redundant_arrived_pose_does_not_spend_physics_steps(self):
        module=self.skills_module()
        robot=KinematicRobot()
        skill=module.Skills(robot)
        skill.move([0,0,.2])
        self.assertEqual(robot.step,0)

    def test_arrived_pose_with_new_gripper_command_is_still_executed(self):
        module=self.skills_module()
        robot=KinematicRobot()
        skill=module.Skills(robot)
        skill.move([0,0,.2],gripper=-1)
        self.assertGreater(robot.step,0)
        self.assertTrue(all(g==-1 for g in robot.grips))

    def test_jammed_release_never_clears_held_state_or_claims_success(self):
        module=self.skills_module()
        robot=KinematicRobot()  # constant measured opening models a jammed gripper
        skill=module.Skills(robot)
        skill.pick([.1,0,.04])
        with self.assertRaisesRegex(RuntimeError,"release"):
            skill.place([.05,.05])
        self.assertIsNotNone(skill.held)

    def test_second_pick_cannot_silently_open_an_existing_grasp(self):
        module=self.skills_module()
        robot=KinematicRobot()
        skill=module.Skills(robot)
        skill.pick([.1,0,.04])
        before=robot.step
        with self.assertRaisesRegex(RuntimeError,"held|grasp"):
            skill.pick([-.1,0,.04])
        self.assertEqual(robot.step,before)

    def test_failed_lift_preserves_known_grasp_for_recovery(self):
        class LiftFailure(KinematicRobot):
            def move_pose(self,position,rpy=None,gripper=1,**kwargs):
                if gripper==-1 and position[2]>.12:
                    raise RuntimeError("injected lift IK rejection")
                return super().move_pose(position,rpy,gripper,**kwargs)
        module=self.skills_module()
        skill=module.Skills(LiftFailure())
        with self.assertRaisesRegex(RuntimeError,"lift"):
            skill.pick([.1,0,.04])
        self.assertIsNotNone(skill.held)
        self.assertEqual(skill.gripper,-1)

    def test_successful_release_requires_measured_finger_opening(self):
        class OpeningRobot(KinematicRobot):
            def observe(self):
                result=super().observe()
                result["fingers"]=np.full(2,.04 if self.grips and self.grips[-1]==1 else .02)
                return result
        module=self.skills_module()
        skill=module.Skills(OpeningRobot())
        skill.pick([.1,0,.04])
        result=skill.place([.05,.05])
        self.assertTrue(result["released"])
        self.assertGreaterEqual(result["observed_opening"],.065)
        self.assertIsNone(skill.held)

    def test_place_does_not_silently_undo_rotation_of_a_carried_object(self):
        class OpeningRobot(KinematicRobot):
            def observe(self):
                result=super().observe()
                result["fingers"]=np.full(2,.04 if self.grips and self.grips[-1]==1 else .02)
                return result
        skill=self.skills_module().Skills(OpeningRobot())
        skill.pick([.1,0,.04])
        skill.move([.1,0,.16],[-np.pi,0,.8])
        skill.place([.05,.05])
        self.assertAlmostEqual(skill.obs["eef"][5],.8)

    def test_failed_lift_candidate_can_be_explicitly_released(self):
        class LiftFailure(KinematicRobot):
            def observe(self):
                result=super().observe()
                result["fingers"]=np.full(2,.04 if self.grips and self.grips[-1]==1 else .02)
                return result
            def move_pose(self,position,rpy=None,gripper=1,**kwargs):
                if gripper==-1 and position[2]>.12:
                    raise RuntimeError("injected lift IK rejection")
                return super().move_pose(position,rpy,gripper,**kwargs)
        skill=self.skills_module().Skills(LiftFailure())
        with self.assertRaisesRegex(RuntimeError,"lift"):
            skill.pick([.1,0,.04])
        self.assertFalse(skill.held["lift_verified"])
        self.assertTrue(skill.release()["released"])
        self.assertIsNone(skill.held)

    def test_robot_right_is_negative_world_y_not_image_right(self):
        module = self.skills_module()
        objects = [{"position": [0, 0.2, 0]}, {"position": [0, -0.2, 0]}]
        ordered = module.robot_side_order(objects)
        self.assertEqual(ordered[0]["position"], [0, -0.2, 0])

    def test_observer_receives_every_physics_step_during_free_space_motion(self):
        module = self.skills_module()
        robot = KinematicRobot()
        seen = []
        skill = module.Skills(robot, observer=lambda o: seen.append(o["step"]))
        skill.move([0.12, 0, 0.2])
        self.assertEqual(seen, list(range(robot.step+1)))

    def test_tracker_retains_occluded_identity_and_follows_smooth_swaps(self):
        module = self.skills_module()
        self.assertTrue(hasattr(module, "PointTracker"), "public identity tracker is missing")
        tracker = module.PointTracker({"red": [-0.1, 0], "blue": [0.1, 0]})
        tracker.update([])
        np.testing.assert_allclose(tracker.positions["red"], [-0.1, 0])
        for angle in np.linspace(0.05, np.pi, 50):
            red = np.array([-0.1*np.cos(angle), 0.07*np.sin(angle)])
            blue = -red
            tracker.update([blue, red])
        np.testing.assert_allclose(tracker.positions["red"], [0.1, 0], atol=0.003)
        np.testing.assert_allclose(tracker.positions["blue"], [-0.1, 0], atol=0.003)

    def test_tracker_can_register_a_new_unlabeled_visible_object_without_replacing_identity(self):
        tracker=self.skills_module().PointTracker({"red":[0.,0.]})
        tracker.register("unassigned",[.12,0.])
        tracker.update([[.01,0.],[.11,0.]])
        self.assertEqual(len(tracker.matches),2)
        np.testing.assert_allclose(tracker.positions["red"],[.01,0.])
        with self.assertRaises(ValueError):
            tracker.register("red",[.4,0.])

    def test_malformed_pick_target_is_rejected_before_robot_actuation(self):
        for target in ([0,0],[0,0,float("nan")]):
            robot=KinematicRobot()
            with self.subTest(target=target),self.assertRaises(ValueError):
                self.skills_module().Skills(robot).pick(target)
            self.assertEqual(robot.step,0)

    def test_top_face_proposes_gripper_alignment_from_metric_geometry(self):
        module = self.skills_module()
        mask = np.zeros((100,100), dtype=np.uint8)
        corners = cv2.boxPoints(((50,50), (40,20), 30)).astype(int)
        cv2.fillConvexPoly(mask, corners, 1)
        observation = {"front_rgb": np.repeat((mask*255)[..., None], 3, axis=2),
                       "front_depth": np.full((100,100), 1075),
                       "front_intrinsic": np.array([[1000.,0,50],[0,1000.,50],[0,0,1]]),
                       "front_extrinsic": np.column_stack((np.eye(3), [0,0,1]))}
        proposals = module.components(observation, "neutral")
        self.assertIn("grasp_yaw", proposals[0])
        self.assertGreater(proposals[0]["grasp_length"],proposals[0]["grasp_width"])
        error = (proposals[0]["grasp_yaw"]-np.pi/6+np.pi/2) % np.pi-np.pi/2
        self.assertLess(abs(error), 0.08)

    def test_grasp_uses_observed_face_alignment_instead_of_fixed_world_yaw(self):
        module = self.skills_module()
        robot = KinematicRobot()
        skill = module.Skills(robot)
        skill.pick({"position": [0.1,0,0.04], "grasp_yaw": 0.45})
        self.assertAlmostEqual(skill.obs["eef"][5], 0.45)

    def test_grasp_chooses_nearest_pi_symmetric_jaw_pose_after_previous_object(self):
        robot=KinematicRobot()
        robot.rpy[2]=-np.pi/2
        skill=self.skills_module().Skills(robot)
        result=skill.pick({"position":[.1,0,.04],"grasp_yaw":.99})
        self.assertAlmostEqual(result["orientation"][2],.99-np.pi)
        self.assertLess(abs(result["orientation"][2]+np.pi/2),np.pi/2)

    def test_explicit_grasp_orientation_is_not_silently_remapped_by_symmetry(self):
        robot=KinematicRobot()
        robot.rpy[2]=-np.pi/2
        skill=self.skills_module().Skills(robot)
        result=skill.pick([.1,0,.04],rpy=[-np.pi,0,.99])
        self.assertAlmostEqual(result["orientation"][2],.99)

    def test_grasp_preshapes_explicit_opening_before_descent(self):
        robot=KinematicRobot()
        skill=self.skills_module().Skills(robot)
        skill.pick({"position":[.1,0,.04],"extent":[.04,.045,.04],"grasp_yaw":0},
                   approach_opening=.052)
        before_close=robot.grips[:robot.grips.index(-1)]
        self.assertTrue(before_close)
        self.assertTrue(all(abs(value-.3)<1e-6 for value in before_close))

    def test_preshape_can_be_overridden_and_invalid_aperture_rejected_before_motion(self):
        target={"position":[.1,0,.04],"extent":[.04,.045,.04]}
        robot=KinematicRobot()
        self.skills_module().Skills(robot).pick(target,approach_opening=.08)
        self.assertTrue(all(g==1 for g in robot.grips[:robot.grips.index(-1)]))
        bad=KinematicRobot()
        with self.assertRaises(ValueError):
            self.skills_module().Skills(bad).pick(target,approach_opening=.10)
        self.assertEqual(bad.step,0)

    def test_default_aperture_is_full_without_observed_neighbor(self):
        module=self.skills_module()
        module.world_cloud=lambda o:np.array([[[.01,.01,.04],[-.01,-.01,.04]],
                                             [[.02,0,.04],[0,.02,.04]]])
        self.assertEqual(module._grasp_aperture({"front_depth":np.ones((2,2))},
                                              np.array([0,0,.04]),np.array([.04,.04,.04]),.02),.08)

    def test_observed_close_neighbor_enables_narrower_aperture(self):
        module=self.skills_module()
        module.world_cloud=lambda o:np.array([[[.055,0,.04],[.056,0,.04]],
                                             [[.057,.005,.04],[.058,-.005,.04]]])
        opening=module._grasp_aperture({"front_depth":np.ones((2,2))},
                                     np.array([0,0,.04]),np.array([.04,.04,.04]),.02)
        self.assertAlmostEqual(opening,.052)

    def test_grasp_uses_clear_orthogonal_axis_instead_of_pointing_fingers_at_neighbor(self):
        module=self.skills_module()
        module.world_cloud=lambda o:np.array([[[.045,0,.04],[.05,.005,.04]],
                                             [[.055,-.005,.04],[.06,0,.04]]])
        target={"position":[0,0,.04],"extent":[.04,.04,.04],"grasp_yaw":-np.pi/2,
                "grasp_width":.04,"grasp_length":.04}
        obs={"front_depth":np.ones((2,2)),"eef":np.array([0,0,.2,-np.pi,0,-1.5])}
        plan=module.grasp_candidates(obs,target,.02)
        self.assertAlmostEqual(plan[0]["orientation"][2],0.)
        self.assertEqual(plan[0]["collision_points"],0)
        self.assertGreater(plan[1]["collision_points"],0)

    def test_incomplete_or_too_wide_surface_does_not_enable_an_orthogonal_pinch(self):
        module=self.skills_module()
        obs={"eef":np.array([0,0,.2,-np.pi,0,0.])}
        for width,length in ((0.,.04),(.02,.09)):
            target={"position":[0,0,.04],"grasp_yaw":0,
                    "grasp_width":width,"grasp_length":length}
            self.assertEqual(len(module.grasp_candidates(obs,target,.02)),1)

    def test_equal_clearance_keeps_short_pinch_before_a_slightly_smaller_wrist_rotation(self):
        module=self.skills_module()
        obs={"eef":np.array([0,0,.2,-np.pi,0,-1.53])}
        target={"position":[-.095,.226,.041],"grasp_yaw":-.223,
                "grasp_width":.0388,"grasp_length":.0403}
        plan=module.grasp_candidates(obs,target,.021)
        self.assertEqual(plan[0]["axis"],"short")
        self.assertAlmostEqual(plan[0]["orientation"][2],-.223)

    def test_hover_ik_stall_aborts_without_grasp_or_unsafe_second_axis(self):
        class HoverIK(KinematicRobot):
            def move_pose(self,position,rpy=None,gripper=1,**kwargs):
                if gripper>0 and position[0]>.05 and position[2]>.12 and abs(np.sin(rpy[2]))<.1:
                    self.position=np.asarray(position).copy()
                    self.rpy=np.asarray(rpy)+[.3,.2,.4]
                    self.step+=8
                    self.grips.append(gripper)
                    return self.observe()
                return super().move_pose(position,rpy,gripper,**kwargs)
        skill=self.skills_module().Skills(HoverIK())
        target={"position":[.1,0,.04],"grasp_yaw":0,"grasp_width":.04,"grasp_length":.04}
        with self.assertRaisesRegex(RuntimeError,"stalled"):
            skill.pick(target)
        self.assertEqual(len(skill.last_grasp_attempts),1)
        self.assertEqual(skill.last_grasp_attempts[0]["stage"],"approach")
        self.assertIsNone(skill.held)

    def test_pi_equivalent_grasp_is_checked_before_any_unsafe_approach(self):
        class WristLimit(KinematicRobot):
            def check_pose(self,position,rpy):
                self.checked.append(float(rpy[2]))
                return {"feasible":abs(float(rpy[2]))<.1,"duration":1.}
        robot=WristLimit()
        robot.checked=[]
        robot.rpy=np.array([-np.pi,0,-1.60])
        skill=self.skills_module().Skills(robot)
        result=skill.pick({"position":[.01,-.1,.04],"grasp_yaw":0.})
        self.assertAlmostEqual(robot.checked[0],-np.pi)
        self.assertAlmostEqual(robot.checked[1],0.)
        self.assertAlmostEqual(result["orientation"][2],0.)
        self.assertTrue(result["lift_verified"])

    def test_all_unreachable_automatic_jaw_poses_fail_before_physics(self):
        class Unreachable(KinematicRobot):
            def check_pose(self,position,rpy):
                return {"feasible":False,"duration":0.}
        robot=Unreachable()
        skill=self.skills_module().Skills(robot)
        with self.assertRaisesRegex(RuntimeError,"reachable"):
            skill.pick({"position":[.1,0,.04],"grasp_yaw":0.})
        self.assertEqual(robot.step,0)
        self.assertIsNone(skill.held)

    def test_explicit_rod_orientation_never_uses_automatic_jaw_preflight(self):
        class Explicit(KinematicRobot):
            def check_pose(self,*args):
                raise AssertionError('explicit caller transform must not be flipped')
        orientation=np.array([-np.pi,0,.72])
        skill=self.skills_module().Skills(Explicit())
        result=skill.pick([.1,0,.04],rpy=orientation)
        np.testing.assert_allclose(result['orientation'],orientation)

    def test_failed_hover_below_object_clearance_never_rotates_into_contact(self):
        class UnsafeHover(KinematicRobot):
            def move_pose(self,position,rpy=None,gripper=1,**kwargs):
                self.position=np.array([.1,0,.02])
                self.step+=8
                return self.observe()
        skill=self.skills_module().Skills(UnsafeHover())
        target={"position":[.1,0,.04],"grasp_yaw":0,"grasp_width":.04,"grasp_length":.04}
        with self.assertRaisesRegex(RuntimeError,"stalled"):
            skill.pick(target)
        self.assertEqual(len(skill.last_grasp_attempts),1)
        self.assertIsNone(skill.held)

    def test_local_descent_collision_retracts_and_retries_known_target_on_second_axis(self):
        class FirstAxisBlocked(KinematicRobot):
            def check_pose(self,position,rpy):
                self.check_steps.append(self.step)
                return super().check_pose(position,rpy)
            def step_pose(self,position,rpy,gripper=1):
                self.floor=.06 if abs(np.sin(rpy[2]))<.1 else 0
                return super().step_pose(position,rpy,gripper)
        robot=FirstAxisBlocked()
        robot.check_steps=[]
        skill=self.skills_module().Skills(robot)
        result=skill.pick({"position":[.1,0,.04],"extent":[.04,.04,.04],"grasp_yaw":0,
                           "grasp_width":.04,"grasp_length":.04})
        self.assertTrue(result["lift_verified"])
        self.assertEqual(len(result["approach_attempts"]),2)
        self.assertIn("error",result["approach_attempts"][0])
        self.assertAlmostEqual(abs(result["orientation"][2]),np.pi/2)
        self.assertEqual(robot.check_steps[0],0)
        self.assertGreater(robot.check_steps[1],0)

    def test_observed_rotation_waits_for_orientation_even_when_xyz_is_reached(self):
        class SlowYaw(KinematicRobot):
            def step_pose(self, position, rpy, gripper=1):
                old = self.rpy.copy()
                super().step_pose(position, rpy, gripper)
                self.rpy = old+0.1*(np.asarray(rpy)-old)
                return self.observe()
        module = self.skills_module()
        skill = module.Skills(SlowYaw(), observer=lambda o: None)
        result = skill.move([0,0,0.2], [-np.pi,0,0.4], max_steps=120)
        self.assertLess(abs(result["eef"][5]-0.4), 0.09)


class KinematicRobot:
    def check_pose(self,position,rpy):
        return {"feasible":True,"duration":1.}

    """Deterministic short-step/contact fixture; simulator evidence is separate."""
    def __init__(self, floor=0):
        self.position = np.array([0., 0., 0.2])
        self.rpy = np.array([-np.pi, 0, 0])
        self.floor = floor
        self.grips = []
        self.step = 0

    def observe(self):
        return {"eef": np.r_[self.position, self.rpy], "step": self.step,
                "fingers": np.array([0.02, 0.02])}

    def step_pose(self, position, rpy, gripper=1):
        delta = np.asarray(position)-self.position
        self.position += delta*min(1, 0.006/max(np.linalg.norm(delta), 1e-9))
        self.position[2] = max(self.floor, self.position[2])
        self.rpy = np.asarray(rpy)
        self.grips.append(gripper)
        self.step += 1
        return self.observe()

    def move_pose(self, position, rpy=None, gripper=1, max_steps=80, tolerance=0.006):
        # Deliberately stops short to exercise continuation in the real Skills wrapper.
        for _ in range(min(8, max_steps)):
            self.step_pose(position, self.rpy if rpy is None else rpy, gripper)
        return self.observe()


if __name__ == "__main__":
    unittest.main()
