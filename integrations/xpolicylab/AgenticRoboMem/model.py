"""Thin XPolicyLab wire adapter; policy, memory, and skills live in robomem."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from XPolicyLab.model_template import ModelTemplate


def _load_object(dotted: str):
    module_name, separator, attribute = str(dotted).partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("runtime_factory must use 'module:function' syntax")
    return getattr(importlib.import_module(module_name), attribute)


def _configure_import_path(config: dict[str, Any]) -> Path:
    configured = config.get("agentic_robo_mem_root") or os.environ.get(
        "AGENTIC_ROBO_MEM_ROOT"
    )
    if not configured:
        raise RuntimeError(
            "set deploy key agentic_robo_mem_root or AGENTIC_ROBO_MEM_ROOT"
        )
    root = Path(str(configured)).expanduser().resolve()
    source = root / "src"
    if not (source / "robomem").is_dir():
        raise RuntimeError(f"agentic-robo-mem package not found under {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return root


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.repo_root = _configure_import_path(self.model_cfg)
        runtime = self.model_cfg.get("runtime")
        if runtime is None:
            factory_name = self.model_cfg.get("runtime_factory")
            if not factory_name:
                raise RuntimeError(
                    "deploy config must provide runtime_factory when no runtime is injected"
                )
            runtime = _load_object(factory_name)(self.model_cfg)
        self.runtime = runtime
        self.resume_episode = bool(self.model_cfg.get("resume_episode", False))
        self.case_meta: dict[str, Any] = {}
        self.episode_id = "unprepared"
        self.step = 0

    def prepare_case(self, case_meta=None):
        self.case_meta = dict(case_meta or {})
        task = str(self.case_meta.get("task_name") or self.model_cfg.get("task_name") or "")
        if not task:
            raise ValueError("prepare_case requires task_name")
        identity = self.case_meta.get("seed", self.case_meta.get("action_case_id", "episode"))
        self.episode_id = str(identity)
        return str(
            self.runtime.prepare_case(
                task,
                self.episode_id,
                resume=self.resume_episode,
            )
        )

    def reset(self):
        self.step = 0
        return self.runtime.reset()

    def update_obs(self, obs):
        from robomem.envs.rmbench_observation import normalize_xpolicy_observation

        normalized = normalize_xpolicy_observation(obs, self.episode_id, self.step)
        self.step += 1
        return self.runtime.update_obs(normalized)

    @staticmethod
    def _wire_action(step):
        from robomem.core.skill import ArmName

        output = {}
        for arm, prefix in ((ArmName.LEFT, "left"), (ArmName.RIGHT, "right")):
            if arm not in step.commands:
                raise ValueError(f"canonical action step is missing {arm.value} arm")
            command = step.commands[arm]
            position = np.asarray(command.pose.position_m, dtype=np.float32)
            quaternion = np.asarray(command.pose.quaternion_xyzw, dtype=np.float32)
            wire_quaternion = quaternion[[3, 0, 1, 2]]
            output[f"{prefix}_ee_pose"] = np.r_[position, wire_quaternion].astype(np.float32)
            output[f"{prefix}_ee_joint_state"] = np.array(
                [command.gripper], dtype=np.float32
            )
        return output

    @staticmethod
    def _hold_action(observation):
        """Repeat the current public end-effector poses and gripper commands.

        XPolicyLab's evaluator raises on an empty action chunk.  After the
        policy has declared the episode terminal (``done`` or a failure under
        the single-attempt protocol) the simulator must keep stepping until the
        benchmark's own success check or step limit ends the episode, so the
        policy holds still instead of returning nothing.
        """

        import numpy as np

        if observation is None or not isinstance(observation.state, dict):
            return None
        output = {}
        for prefix in ("left", "right"):
            arm_state = observation.state.get(prefix)
            if not isinstance(arm_state, dict):
                return None
            pose = arm_state.get("ee_pose", arm_state.get("tcp_pose"))
            gripper = arm_state.get("gripper")
            if pose is None or gripper is None:
                return None
            pose = np.asarray(pose, dtype=np.float32).reshape(-1)
            if pose.shape != (7,):
                return None
            # Observation poses are xyz + xyzw; the wire wants xyz + wxyz.
            wire = np.r_[pose[:3], pose[[6, 3, 4, 5]]].astype(np.float32)
            output[f"{prefix}_ee_pose"] = wire
            output[f"{prefix}_ee_joint_state"] = np.array([float(gripper)], dtype=np.float32)
        return output

    def get_action(self):
        from robomem.skills.base import ActionStep

        action = self.runtime.get_action()
        if action is None:
            summary = getattr(self.runtime, "summary", None) or {}
            if (
                getattr(self.runtime, "terminal", False)
                and summary.get("failure_class") not in (None, "none")
            ):
                # The episode ended in a failure: nothing can succeed any more,
                # so stop the evaluator at once instead of holding still until
                # its step limit.  An empty chunk ends the rollout through the
                # evaluator's own error path, which still reports the trial.
                return []
            hold = self._hold_action(getattr(self.runtime, "observation", None))
            return [] if hold is None else [hold]
        if isinstance(action, ActionStep):
            return [self._wire_action(action)]
        return action

    def trial_end(self, result=None):
        payload = dict(result or {})
        success = bool(payload.pop("success", False))
        return self.runtime.trial_end(success, info=payload)

    def on_trial_end(self, result=None):
        return self.trial_end(result)
