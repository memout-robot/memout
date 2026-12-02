"""Construct the configured RMBench runtime without importing RMBench itself."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..core.cache import DiskCache
from ..core.budget import Budget
from ..core.model import build_model
from ..core.runtime import load_env_file
from ..core.skill import ArmName, FailureCode
from ..memory.episode_history import EpisodeHistory
from ..perception.grounding import GroundingError, ground_target
from ..perception.destination import DestinationGrounder
from ..perception.hf_grounder import HFGrounder, HFGrounderConfig
from ..perception.target_track import GroundingQualityConfig
from ..perception.wrist_refinement import WristRGBDRefiner, WristRefinementConfig
from ..policy.target_confirmation import confirm_target
from ..skills.base import ActionChunk, ActionStep, ArmCommand, PoseTarget
from ..skills.franka import FrankaExecutionBackend
from ..skills.manipulation import ManipulationSkillMachine
from .rmbench_protocol import ProtocolConfig
from .rmbench_runtime import RMBenchPolicyRuntime


CAPABILITIES = {
    "observe": {"target": "optional"},
    "press": {"target": "required"},
    "rotate": {"target": "optional", "parameters": {"degrees": "turn seen from above"}},
    "reach": {"target": "required"},
    "grasp": {"target": "required", "constraints": {"approach": ["top"]}},
    "lift": {"parameters": {"distance_m": "positive metres"}},
    "transport": {
        "target": "required",
        "constraints": {"target_role": ["surface", "region"]},
    },
    "place": {
        "target": "required",
        "constraints": {"target_role": ["surface", "region"]},
    },
    "release": {"target": "forbidden"},
    "done": {"target": "forbidden"},
}


class BoundedLinearMotionBackend:
    """Small Cartesian interpolator used only after the environment gate passes.

    It does not claim collision awareness.  The preflight therefore still requires
    the RMBench/curobo stack before a simulator pilot is considered reportable.
    """

    def __init__(self, max_step_m: float = 0.04, max_steps: int = 8) -> None:
        self.max_step_m = float(max_step_m)
        self.max_steps = int(max_steps)

    def plan_pose(self, arm, target_pose, current_state):
        if target_pose.frame != "world":
            return FailureCode.INVALID_REQUEST
        try:
            arm_state = current_state[arm.value]
            pose_value = arm_state.get("ee_pose")
            if pose_value is None:
                pose_value = arm_state["tcp_pose"]
            raw_pose = np.asarray(pose_value, dtype=float)
            start = raw_pose[:3]
            gripper = float(arm_state["gripper"])
        except (KeyError, TypeError, ValueError):
            return FailureCode.INVALID_REQUEST
        delta = target_pose.position_m - start
        distance = float(np.linalg.norm(delta))
        steps = max(1, int(math.ceil(distance / self.max_step_m)))
        if steps > self.max_steps:
            return FailureCode.UNREACHABLE_TARGET
        actions = []
        for fraction in np.linspace(1.0 / steps, 1.0, steps):
            pose = PoseTarget(
                start + fraction * delta,
                target_pose.quaternion_xyzw,
                frame=target_pose.frame,
            )
            actions.append(ActionStep({arm: ArmCommand(pose, gripper)}))
        return ActionChunk(tuple(actions), phase="bounded_linear", cost=distance)


class RMBenchCuroboMotionBackend:
    """Delegate one world-frame EE goal to RMBench's environment-side planner.

    XPolicyLab's ``ee`` action path calls ``TASK_ENV.take_action(..., 'ee')``;
    RMBench then invokes the selected Franka arm's CuRobo planner.  Planning a
    second Cartesian interpolation inside this backend is both redundant and
    misleading because it cannot see CuRobo's result.  This backend therefore
    emits one endpoint for the current bounded request.  The generic skill
    machine still owns safety segmentation and public-state convergence checks.
    """

    def plan_pose(self, arm, target_pose, current_state):
        if arm not in (ArmName.LEFT, ArmName.RIGHT):
            return FailureCode.INVALID_REQUEST
        if target_pose.frame != "world":
            return FailureCode.INVALID_REQUEST
        try:
            arm_state = current_state[arm.value]
            pose_value = arm_state.get("ee_pose")
            if pose_value is None:
                pose_value = arm_state["tcp_pose"]
            raw_pose = np.asarray(pose_value, dtype=float)
            gripper = float(arm_state["gripper"])
        except (KeyError, TypeError, ValueError):
            return FailureCode.INVALID_REQUEST
        if (
            raw_pose.shape != (7,)
            or not np.all(np.isfinite(raw_pose))
            or not np.isfinite(gripper)
        ):
            return FailureCode.INVALID_REQUEST
        distance = float(np.linalg.norm(target_pose.position_m - raw_pose[:3]))
        return ActionChunk(
            (
                ActionStep(
                    {
                        arm: ArmCommand(
                            PoseTarget(
                                target_pose.position_m,
                                target_pose.quaternion_xyzw,
                                frame=target_pose.frame,
                            ),
                            gripper,
                        )
                    }
                ),
            ),
            phase="rmbench_curobo_ee_goal",
            cost=distance,
            meta={
                "delegate": "rmbench.take_action",
                "action_type": "ee",
                "planner": "curobo",
            },
        )


class RMBenchCommandedGripper:
    """RMBench command convention; attachment remains unverified from command state."""

    def open_command(self, arm: ArmName) -> float:
        return 1.0

    def close_command(self, arm: ArmName) -> float:
        return 0.0

    def object_between_fingers(self, arm, before_state, after_state) -> bool | None:
        # XPolicyLab currently publishes robot.get_*_gripper_val(), the command,
        # not measured finger separation.  Returning None prevents false success.
        return None


# A segment at an object's origin counts as the object only if its top lies
# within this band of the object's original top height.
ORIGIN_HEIGHT_BAND_M = 0.03


class RGBDTargetTracker:
    def __init__(
        self,
        grounder,
        camera: str = "head",
        reference_ambiguity_margin_m: float = 0.02,
    ) -> None:
        self.grounder = grounder
        self.camera = camera
        self.reference_ambiguity_margin_m = float(reference_ambiguity_margin_m)
        if (
            not np.isfinite(self.reference_ambiguity_margin_m)
            or self.reference_ambiguity_margin_m < 0.0
        ):
            raise ValueError(
                "reference_ambiguity_margin_m must be finite and non-negative"
            )

    def locate(
        self,
        observation,
        semantic_target,
        *,
        reference_world_m=None,
        reference_extents_m=None,
        camera=None,
    ):
        try:
            return ground_target(
                observation,
                semantic_target,
                self.grounder,
                camera=self.camera if camera is None else str(camera),
                reference_world_m=reference_world_m,
                reference_ambiguity_margin_m=self.reference_ambiguity_margin_m,
                reference_extents_m=reference_extents_m,
            )
        except GroundingError:
            return None

    def origin_vacated(
        self,
        observation,
        semantic_target,
        *,
        reference_world_m,
        reference_extents_m=None,
        tolerance_m: float = 0.04,
        camera=None,
    ):
        """True when nothing object-sized remains at the object's last position.

        Returns False when an object-like segment is still within ``tolerance_m``
        of the origin, True when the origin only shows support surface or a
        different object, and None when the camera cannot answer.
        """

        try:
            found = ground_target(
                observation,
                semantic_target,
                self.grounder,
                camera=self.camera if camera is None else str(camera),
                reference_world_m=reference_world_m,
                reference_ambiguity_margin_m=0.0,
                reference_extents_m=reference_extents_m,
            )
        except GroundingError as exc:
            if exc.code in (FailureCode.TARGET_NOT_FOUND, FailureCode.POINT_OFF_OBJECT):
                return True
            return None
        distance = float(
            np.linalg.norm(
                np.asarray(found.world_centroid, dtype=float)
                - np.asarray(reference_world_m, dtype=float)
            )
        )
        if reference_extents_m is not None:
            # What remains must stand as tall as the object did: a shadow at
            # table level, or the gripper and object hovering above the
            # origin, are not the object still lying there.
            extents = np.asarray(reference_extents_m, dtype=float).reshape(-1)
            if extents.shape[0] >= 3 and np.isfinite(extents[2]):
                expected_top = float(np.asarray(reference_world_m, dtype=float)[2]) + 0.5 * float(abs(extents[2]))
                if abs(float(found.top_surface[2]) - expected_top) > ORIGIN_HEIGHT_BAND_M:
                    return True
        return distance > float(tolerance_m)


def _configured_model(config: dict[str, Any]):
    if config.get("model_instance") is not None:
        return config["model_instance"]
    settings = dict(config.get("model") or {})
    backend = str(settings.pop("backend", "dummy"))
    settings.pop("provider", None)
    return build_model(backend=backend, **settings)


def _configured_grounder(config: dict[str, Any]):
    if config.get("grounder_instance") is not None:
        return config["grounder_instance"]
    settings = dict(config.get("perception") or {})
    return HFGrounder(HFGrounderConfig(**settings))


def _configured_destination_grounder(config: dict[str, Any], grounder):
    return DestinationGrounder(
        grounder,
        camera=str(config.get("grounding_camera", "head")),
        free_region_margin_m=float(config.get("free_region_margin_m", 0.005)),
    )


def _configured_budget(config: dict[str, Any], protocol: ProtocolConfig) -> Budget | None:
    """Per-episode provider limits from the ``budget`` section."""

    budget_settings = config.get("budget")
    if budget_settings is None:
        budget_settings = {}
    if not isinstance(budget_settings, dict):
        raise ValueError("budget must be an object")

    def optional(name: str, cast):
        value = budget_settings.get(name)
        return None if value is None else cast(value)

    # max_model_calls may stay None: under the single-attempt protocol the
    # runtime fills it per episode from the task's plan length.
    budget = Budget(
        max_steps=optional("max_steps", int),
        max_model_calls=optional("max_model_calls", int),
        max_tokens=optional("max_tokens", int),
        max_cost_usd=optional("max_cost_usd", float),
        max_latency_s=optional("max_latency_s", float),
    )
    if all(
        value is None
        for value in (
            budget.max_steps,
            budget.max_model_calls,
            budget.max_tokens,
            budget.max_cost_usd,
            budget.max_latency_s,
        )
    ) and not protocol.single_attempt:
        return None
    return budget


def _configured_memory(config: dict[str, Any], protocol: ProtocolConfig) -> EpisodeHistory:
    settings = dict(config.get("memory") or {})
    unknown = set(settings) - {"sheet_layout", "sheet_max_width", "text_style"}
    if unknown:
        raise ValueError(f"unknown memory keys: {sorted(unknown)}")
    default_layout = "adaptive" if protocol.points else "fixed"
    default_text = "compact" if protocol.points else "full"
    return EpisodeHistory(
        config.get("memory_mode", "symbolic_visual_memory"),
        sheet_layout=str(settings.get("sheet_layout", default_layout)),
        sheet_max_width=int(settings.get("sheet_max_width", 1536)),
        text_style=str(settings.get("text_style", default_text)),
    )


def _configured_refinement(config: dict[str, Any], grounder):
    settings = config.get("grasp_refinement")
    if not isinstance(settings, dict) or not settings:
        return None, None, None
    mode = str(settings.get("mode", "disabled")).strip().lower()
    if mode in ("", "disabled", "none"):
        return None, None, None
    if mode != "wrist_rgbd":
        raise ValueError("grasp_refinement.mode must be 'wrist_rgbd' or 'disabled'")
    if settings.get("active_wrist_only", True) is not True:
        raise ValueError("wrist_rgbd refinement requires active_wrist_only=true")

    refiner = WristRGBDRefiner(
        grounder,
        WristRefinementConfig(
            max_translation_m=float(settings.get("max_translation_m", 0.03)),
            max_yaw_delta_deg=float(settings.get("max_yaw_delta_deg", 15.0)),
            roi_padding_px=int(settings.get("roi_padding_px", 8)),
            max_roi_fraction=float(settings.get("max_roi_fraction", 0.75)),
            max_precontact_roi_fraction=float(
                settings.get("max_precontact_roi_fraction", 0.95)
            ),
            metric_gate_margin_m=float(
                settings.get("metric_gate_margin_m", 0.01)
            ),
            alignment_tolerance_px=float(
                settings.get("alignment_tolerance_px", 12.0)
            ),
            max_alignment_translation_m=float(
                settings.get("max_alignment_translation_m", 0.10)
            ),
            alignment_target_x_fraction=float(
                settings.get("alignment_target_x_fraction", 0.2)
            ),
            alignment_target_y_fraction=float(
                settings.get("alignment_target_y_fraction", 0.5)
            ),
            min_depth_points=int(settings.get("min_depth_points", 3)),
            boundary_margin_px=int(settings.get("boundary_margin_px", 0)),
            max_place_translation_m=float(
                settings.get("max_place_translation_m", 0.04)
            ),
            max_press_translation_m=float(
                settings.get("max_press_translation_m", 0.015)
            ),
            max_insert_translation_m=float(
                settings.get("max_insert_translation_m", 0.01)
            ),
        ),
    )
    quality = GroundingQualityConfig(
        max_mask_fraction=float(settings.get("max_mask_fraction", 0.85)),
        max_uncertainty_m=float(settings.get("max_uncertainty_m", 0.08)),
        max_support_spill_fraction=float(
            settings.get("max_support_spill_fraction", 0.90)
        ),
    )
    budget_settings = config.get("budget")
    if not isinstance(budget_settings, dict) or all(
        budget_settings.get(name) is None
        for name in ("max_model_calls", "max_tokens", "max_cost_usd", "max_latency_s")
    ):
        raise ValueError(
            "wrist_rgbd refinement requires a model-call, token, cost, or latency limit"
        )
    return confirm_target, refiner, quality


def build_runtime(config: dict[str, Any]) -> RMBenchPolicyRuntime:
    """Factory named by XPolicyLab deploy configs; secrets stay in environment."""

    load_env_file()
    run_root = config.get("run_root") or os.environ.get("ROBOMEM_RUN_ROOT")
    if not run_root:
        raise RuntimeError("set run_root in config or ROBOMEM_RUN_ROOT")
    run_root = Path(str(run_root)).expanduser().resolve()
    protocol = ProtocolConfig.from_config(config.get("decision_protocol"))
    model = _configured_model(config)
    grounder = _configured_grounder(config)
    destination_grounder = _configured_destination_grounder(config, grounder)
    motion = config.get("motion_instance") or RMBenchCuroboMotionBackend()
    gripper = config.get("gripper_instance") or RMBenchCommandedGripper()
    tracker = config.get("tracker_instance") or RGBDTargetTracker(
        grounder,
        reference_ambiguity_margin_m=float(
            config.get("reference_ambiguity_margin_m", 0.02)
        ),
    )
    # Content-addressed cache: shared across runs when ROBOMEM_CACHE_ROOT points
    # at netscratch, otherwise local to this run (replays still hit).
    cache_root = config.get("cache_root") or os.environ.get("ROBOMEM_CACHE_ROOT")
    cache = DiskCache(
        Path(str(cache_root)).expanduser().resolve() if cache_root else run_root / "cache"
    )
    confirmation_policy, wrist_refiner, grounding_quality = (
        _configured_refinement(config, grounder)
    )
    budget = _configured_budget(config, protocol)

    execution = FrankaExecutionBackend(
        motion=motion,
        gripper=gripper,
        max_chunk_steps=int(config.get("max_chunk_steps", 8)),
        max_phase_replans=int(config.get("max_phase_replans", 12)),
        max_cartesian_step_m=float(config.get("max_cartesian_step_m", 0.04)),
        close_settle_steps=int(config.get("close_settle_steps", 40)),
        free_space_single_command=bool(config.get("free_space_single_command", False)),
        pregrasp_clearance_m=float(config.get("pregrasp_clearance_m", 0.10)),
        approach_clearance_m=float(config.get("approach_clearance_m", 0.02)),
        tool_contact_offset_m=float(config.get("tool_contact_offset_m", 0.12)),
        top_down_tilt_rad=float(config.get("top_down_tilt_rad", 0.10)),
        lift_distance_m=float(config.get("lift_distance_m", 0.10)),
        attachment_tolerance_m=float(config.get("attachment_tolerance_m", 0.04)),
        minimum_lift_progress_m=float(
            config.get("minimum_lift_progress_m", 0.01)
        ),
        place_center_tolerance_m=(
            None
            if config.get("place_center_tolerance_m") is None
            else float(config["place_center_tolerance_m"])
        ),
        place_containment_tolerance_m=float(
            config.get("place_containment_tolerance_m", 0.005)
        ),
        press_clearance_m=float(config.get("press_clearance_m", 0.05)),
        press_depth_m=float(config.get("press_depth_m", 0.02)),
        minimum_press_depth_m=float(config.get("minimum_press_depth_m", 0.004)),
    )

    precontact_refinement = wrist_refiner is not None

    def skill_factory():
        return ManipulationSkillMachine(
            execution, tracker, precontact_refinement=precontact_refinement
        )

    return RMBenchPolicyRuntime(
        model=model,
        history=_configured_memory(config, protocol),
        grounder=grounder,
        skill_machine_factory=skill_factory,
        capabilities=CAPABILITIES,
        run_dir=run_root,
        cache=cache,
        confirmation_policy=confirmation_policy,
        wrist_refiner=wrist_refiner,
        grounding_quality=grounding_quality,
        destination_grounder=destination_grounder,
        budget=budget,
        protocol=protocol,
        arm_reach_m=(
            None if config.get("arm_reach_m") is None else float(config["arm_reach_m"])
        ),
    )


__all__ = [
    "BoundedLinearMotionBackend",
    "RMBenchCuroboMotionBackend",
    "RMBenchCommandedGripper",
    "RGBDTargetTracker",
    "_configured_destination_grounder",
    "build_runtime",
]
