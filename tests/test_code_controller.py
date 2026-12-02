"""Behavioral checks for generated control code and its isolation boundary."""

import sys
import tempfile
import unittest
import subprocess
import importlib.util
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.code_controller.contract import extract_code, public_observation, validate_call
from robomem.code_controller.sandbox import StopExecution, run_controller
from robomem.code_controller.robomme_backend import RoboMMEBackend, interpolate_pose
from robomem.code_controller.prompt import render_code_messages


class ContractTests(unittest.TestCase):
    def test_prompt_uses_actual_execution_budget_not_a_hardcoded_legacy_limit(self):
        image=np.zeros((4,4,3),dtype=np.uint8)
        obs={"eef":np.zeros(6),"fingers":np.zeros(2),"front_rgb":image,"front_intrinsic":np.eye(3),
             "front_extrinsic":np.eye(3,4)}
        result=render_code_messages(["goal"],obs,max_steps=2100,timeout_s=230)
        self.assertIn("Budget: 2100 physics steps and 230 seconds",result[0]["content"][0]["text"])

    def test_host_task_diagnostics_are_recorded_but_never_returned_to_controller(self):
        import json
        class DiagnosticEnv:
            def step(self, action):
                return {"eef_state_list":[np.zeros(6)]},0,False,False,{
                    "status":"fail", "current_task_name":"private diagnostic marker"}
        with tempfile.TemporaryDirectory() as directory:
            backend=RoboMMEBackend(DiagnosticEnv(),{"eef_state_list":[np.zeros(6)]},{},Path(directory))
            try:
                returned=backend.dispatch("step_pose",{"position":[0,0,0.1],
                                           "rpy":[3.14,0,0],"gripper":1})
                self.assertNotIn("current_task_name",returned)
                record=json.loads((Path(directory)/"actions.jsonl").read_text())
                self.assertIn("host_only_diagnostics",record)
                self.assertEqual(record["host_only_diagnostics"]["current_task_name"],"private diagnostic marker")
            finally:
                backend.close()

    def test_formal_cli_accepts_test_and_labels_it_formal(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_code_controller_episode.py"
        spec = importlib.util.spec_from_file_location("code_episode", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = module.parse_args(["--task", "PickXtimes", "--split", "test",
                                  "--formal", "--out", "unused"])
        self.assertEqual(args.stage, "formal")

    def test_formal_cli_rejects_feedback_replay_and_validation_split(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_code_controller_episode.py"
        for extra in (["--split", "test", "--feedback-run", "old"],
                      ["--split", "test", "--replay-run", "old"],
                      ["--split", "val"]):
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "must-not-exist"
                result = subprocess.run([sys.executable, str(script), "--task", "PickXtimes",
                                         "--formal", "--out", str(target), *extra], capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(target.exists())

    def test_ik_rejection_is_not_counted_as_an_executed_physics_step(self):
        class RejectedIK:
            def step(self, action):
                return {}, 0, True, False, {"status": "error", "error_message": "IK failed"}
        with tempfile.TemporaryDirectory() as directory:
            backend = RoboMMEBackend(RejectedIK(), {"eef_state_list": [np.zeros(6)]},
                                     {}, Path(directory))
            try:
                with self.assertRaises(RuntimeError):
                    backend.dispatch("step_pose", {"position": [0, 0, 0.1],
                                                   "rpy": [3.14,0,0], "gripper": 1})
                self.assertEqual(backend.steps, 0)
                self.assertIn("IK failed", (Path(directory) / "actions.jsonl").read_text())
            finally:
                backend.close()

    def test_development_cli_refuses_test_split_before_creating_run(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "must-not-exist"
            script = Path(__file__).resolve().parents[1] / "scripts/run_code_controller_episode.py"
            result = subprocess.run([sys.executable, str(script), "--task", "PickXtimes",
                                     "--split", "test", "--out", str(target)], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(target.exists())

    def test_interpolation_bounds_translation_and_wraps_rotation(self):
        result = interpolate_pose([0, 0, 0.2, 3.1, 0, 0],
                                  [0.1, 0, 0.2], [-3.1, 0, 0])
        np.testing.assert_allclose(result[:3], [0.015, 0, 0.2])
        self.assertLess(abs(result[3]-3.1), 0.1)

    def test_fenced_code_compiles_but_missing_entrypoint_is_rejected(self):
        source = extract_code("```python\ndef main(robot, memory):\n    return 7\n```")
        self.assertIn("def main", source)
        with self.assertRaises(ValueError):
            extract_code("def another():\n    return 2")
        with self.assertRaises(SyntaxError):
            extract_code("def main(robot, memory)\n    pass")

    def test_observation_drops_privileged_fields_and_retains_measured_state(self):
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        obs = {"front_rgb_list": [rgb], "eef_state_list": [np.arange(6)],
               "segmentation": [np.ones((4, 4))], "actor_pose": [123]}
        info = {"success": True, "grounded_subgoal_online": "secret",
                "front_camera_intrinsic": np.eye(3)}
        result = public_observation(obs, info, 3)
        self.assertEqual(set(result), {"front_rgb", "eef", "front_intrinsic", "step"})
        self.assertEqual(result["step"], 3)
        self.assertEqual(result["eef"].tolist(), [0, 1, 2, 3, 4, 5])

    def test_bad_actions_are_rejected_before_robot_callback(self):
        for args in ({"position": [float("nan"), 0, 0.1]},
                     {"position": [0, 0]}, {"position": [2, 0, 0]},
                     {"position": [0, 0, 0.1], "oracle": "cube"},
                     {"position": [0, 0, 0.1], "max_steps": 10000}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                validate_call("move_pose", args)
        with self.assertRaises(ValueError):
            validate_call("grasp", {"object": "cube"})

    def test_prompt_uses_only_demo_and_current_front_visuals(self):
        from robomem.policy.model_policy import encode_png
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        obs = {"eef": np.zeros(6), "fingers": np.zeros(2), "front_rgb": image,
               "front_intrinsic": np.eye(3), "front_extrinsic": np.eye(3, 4),
               "wrist_rgb": np.ones((4, 4, 3), dtype=np.uint8)}
        messages = render_code_messages(["a public instruction"], obs, image)
        images = [x for x in messages[0]["content"] if x["type"] == "image_url"]
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0]["image_url"]["url"], "data:image/png;base64,"+encode_png(image))


class SandboxTests(unittest.TestCase):
    def run_program(self, source, timeout=5):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name)
        calls = []
        def dispatch(operation, arguments):
            calls.append((operation, arguments))
            return {"eef": np.array([0, 0, 0.2, 3.14, 0, 0]), "step": len(calls),
                    "front_depth": np.full((3,3),1000), "front_intrinsic": np.eye(3),
                    "front_extrinsic": np.eye(3,4),
                    **({"pose_check": np.array([1.,1.5])} if operation=="check_pose" else {})}
        result = run_controller(source, {}, dispatch, path, timeout_s=timeout)
        return result, calls, path

    def test_real_worker_executes_numeric_commands_and_returns_result(self):
        result, calls, path = self.run_program(
            "def main(robot, memory):\n"
            "    o = robot.observe()\n"
            "    robot.move_pose([0.1, 0, 0.2], gripper=-1)\n"
            "    return {'height': float(o['eef'][2])}\n")
        self.assertEqual(result["status"], "returned")
        self.assertEqual(result["result"], {"height": 0.2})
        self.assertEqual([x[0] for x in calls], ["observe", "move_pose"])
        with np.load(path / "observations/000001.npz", allow_pickle=False) as snapshot:
            self.assertEqual(float(snapshot["eef"][2]), 0.2)

    def test_real_worker_reads_geometry_only_pose_preflight(self):
        result,calls,_=self.run_program(
            "def main(robot,memory):\n"
            "    return robot.check_pose([.1,0,.2],[-3.14,0,0])\n")
        self.assertEqual(result['result'],{'feasible':True,'duration':1.5})
        self.assertEqual([r[0] for r in calls],['check_pose'])

    def test_repeated_geometry_uses_the_latest_observation_without_rpc(self):
        result, calls, _ = self.run_program(
            "def main(robot, memory):\n"
            "    robot.observe()\n"
            "    for _ in range(10): p=robot.pixel_to_world(1,1)\n"
            "    return p.tolist()\n")
        self.assertEqual(result["result"], [1,1,1])
        self.assertEqual(len(calls), 1)

    def test_filesystem_and_credentials_are_hidden(self):
        host_source = str(Path(__file__).resolve())
        source = ("import os, socket\n"
                  "def main(robot, memory):\n"
                  f"    visible = os.path.exists({host_source!r})\n"
                  "    return {'visible': visible, 'secret': os.getenv('ROBOMEM_TEST_SECRET')}\n")
        import os
        os.environ["ROBOMEM_TEST_SECRET"] = "must-not-leak"
        self.addCleanup(os.environ.pop, "ROBOMEM_TEST_SECRET", None)
        result, calls, _ = self.run_program(source)
        self.assertEqual(result["result"], {"visible": False, "secret": None})
        self.assertFalse(calls)

    def test_infinite_program_times_out_without_robot_actions(self):
        result, calls, _ = self.run_program("def main(robot, memory):\n    while True: pass\n", 1)
        self.assertEqual(result["status"], "timeout")
        self.assertFalse(calls)

    def test_worker_cannot_use_unknown_operations(self):
        result, calls, _ = self.run_program(
            "def main(robot, memory):\n    robot._call('oracle', {})\n")
        self.assertEqual(result["status"], "controller_error")
        self.assertFalse(calls)

    def test_worker_output_cannot_override_host_measurement_fields(self):
        result, _, _ = self.run_program(
            "import sys,json\n"
            "def main(robot,memory):\n"
            "    sys.__stdout__.write(json.dumps({'finished':True,'model_calls':999,'success':True})+'\\n')\n"
            "    sys.__stdout__.flush()\n")
        self.assertNotIn("model_calls", result)
        self.assertNotIn("success", result)

    def test_host_episode_stop_does_not_send_evaluator_feedback_to_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            def dispatch(*args):
                raise StopExecution("Episode ended")
            result = run_controller("def main(robot,memory): robot.observe()", {},
                                    dispatch, Path(directory), timeout_s=5)
            self.assertEqual(result["status"], "episode_ended")
            self.assertNotIn("result", result)


    def test_network_has_no_route_and_benchmark_source_is_hidden(self):
        source = (
            "import socket, importlib.util\n"
            "def main(robot, memory):\n"
            "    s=socket.socket(); s.settimeout(0.2)\n"
            "    reachable=s.connect_ex(('1.1.1.1',443)) == 0\n"
            "    s.close()\n"
            "    return {'network': reachable, 'benchmark': importlib.util.find_spec('robomme') is not None,"
            " 'simulator': importlib.util.find_spec('mani_skill') is not None}\n")
        result, _, _ = self.run_program(source)
        self.assertEqual(result["result"], {"network": False, "benchmark": False, "simulator": False})


if __name__ == "__main__":
    unittest.main()
