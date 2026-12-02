"""Stateful RMBench policy runtime with an explicit, auditable memory slot."""

from __future__ import annotations

import faulthandler
import json
import re
from collections import deque
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2 as cv
import numpy as np

from ..core.cache import DiskCache
from ..core.budget import Budget, BudgetExceeded
from ..core.model import Model, ModelResponse
from ..core.skill import (
    ArmName,
    CanonicalEvent,
    FailureCode,
    SemanticTarget,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
    TargetRole,
)
from ..core.trace import TraceWriter
from ..core.types import MemoryPayload, Observation
from ..memory.episode_history import EpisodeHistory
from ..perception.grounding import GroundedTarget, GroundingBackend, GroundingError, ground_target
from ..perception.rgbd import lift_depth_to_world, project_world_to_pixel, yaw_delta_rad
from ..perception.destination import DestinationGrounder, GroundedDestination
from ..perception.target_track import (
    GroundingQualityConfig,
    HeldObjectRegistry,
    TargetTrack,
    TrackState,
    assess_global_grounding,
)
from ..perception.wrist_refinement import (
    RefinementPurpose,
    WristRGBDRefiner,
    WristRefinementConfig,
    symmetric_yaw_delta_rad,
    validate_correction,
)
from ..policy.target_confirmation import TargetConfirmation
from ..policy.rmbench_prompt_notes import note_for_task
from ..policy.skill_policy import (
    decide_point_skill,
    decide_skill,
    render_point_messages,
    render_skill_messages,
)
from ..skills.base import (
    ActionChunk,
    ActionStep,
    PrecontactRefinementFeedback,
    PrecontactRefinementRequest,
    PregraspRefinementFeedback,
    PregraspRefinementRequest,
    SkillMachine,
)
from ..skills.manipulation import ManipulationTarget, role_for_request
from .rmbench_protocol import (
    ProtocolConfig,
    classify_failure,
    max_model_calls_for,
    plan_length_for_task,
)


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "unnamed"


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return str(value)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    bgr = cv.cvtColor(np.asarray(rgb, dtype=np.uint8), cv.COLOR_RGB2BGR)
    if not cv.imwrite(str(temporary), bgr):
        raise RuntimeError(f"could not write image artifact {path}")
    temporary.replace(path)


def _read_rgb(path: Path) -> np.ndarray | None:
    bgr = cv.imread(str(path), cv.IMREAD_COLOR)
    return None if bgr is None else cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def _event_from_dict(raw: dict[str, Any]) -> CanonicalEvent:
    target = raw.get("target")
    return CanonicalEvent(
        decision=int(raw["decision"]),
        skill=SkillName(raw["skill"]),
        arm=ArmName(raw["arm"]),
        target=None if target is None else SemanticTarget.from_value(target),
        parameters=dict(raw.get("parameters") or {}),
        status=SkillStatus(raw["status"]),
        effects=dict(raw.get("effects") or {}),
        failure_code=(
            None if raw.get("failure_code") is None else FailureCode(raw["failure_code"])
        ),
        record=raw.get("record"),
    )


class _ArtifactModel(Model):
    """Transparent model proxy that saves the exact provider request and response."""

    def __init__(self, runtime: "RMBenchPolicyRuntime", decision_dir: Path) -> None:
        self.runtime = runtime
        self.base = runtime.model
        self.name = getattr(self.base, "name", "")
        self.decision_dir = decision_dir
        self.call_index = 1

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        index = self.call_index
        self.call_index += 1
        self.runtime._raise_if_budget_exceeded(self.decision_dir)
        _atomic_json(
            self.decision_dir / f"request_{index:02d}.json",
            {"messages": messages, "kwargs": kwargs},
        )
        response = self.base.generate(messages, tools=tools, **kwargs)
        _atomic_json(self.decision_dir / f"response_{index:02d}.json", asdict(response))
        summary = self.runtime.summary
        summary["model_calls"] += 1
        summary["tokens_in"] += int(response.tokens_in)
        summary["tokens_out"] += int(response.tokens_out)
        summary["cost_usd"] += float(response.cost_usd)
        summary["latency_s"] += float(response.latency_s)
        return response


# A grasp segment rising less than this above the table around it is a shadow
# or a mat, not an object; the ring of pixels this wide around its box is the
# table it stands on.
MIN_GRASPABLE_HEIGHT_M = 0.008
SUPPORT_RING_MARGIN_PX = 6

# A pixel whose depth lies within this band of the table height is the table;
# one rising more than OBJECT_MIN_HEIGHT_M above it shows an object.
SUPPORT_LEVEL_BAND_M = 0.012
OBJECT_MIN_HEIGHT_M = 0.015

# A pointed destination pixel whose depth lies this far above the table is an
# arm or a held object in the way, not a place to put anything.
OCCLUDER_MIN_HEIGHT_M = 0.08

# A set-down spot closer than this to an arm's rest position is hidden behind
# the arm in the head camera once the arm is back at rest.  Earlier values of
# 0.17 and 0.25 chased a block that had in fact been dragged by the retreat;
# at 0.25 the exclusion moved the planner's parking spots by 8 cm.
ARM_SHADOW_RADIUS_M = 0.12

# A regrasp candidate counts as the handed-over object when its planar extents
# agree within this fraction (plus 1 cm) and its heading within this angle;
# pixels this close to a rejected candidate belong to the same thing.
HANDOFF_MATCH_EXTENT_FRACTION = 0.3
HANDOFF_MATCH_HEADING_RAD = np.deg2rad(25.0)
HANDOFF_EXCLUDE_PX = 6

# The centre tolerance handed to the last allowed re-place of an off-centre
# object.
PLACE_FINAL_TOLERANCE_M = 0.025

# Clearance around a hand-over set-down, so the regrasping arm's open fingers
# do not land on a neighbour.
HANDOFF_CLEARANCE_M = 0.06
# Clearances tried in turn for a hand-over set-down, widest first.
HANDOFF_CLEARANCE_STEPS_M = (HANDOFF_CLEARANCE_M, 0.045, 0.03, 0.02)
# How far across the object's row a hand-over set-down may sit.
HANDOFF_ROW_BAND_M = 0.03

# A held object must exceed a pointed-at object by this much in width and
# height to be put over it rather than on top of it.
ENCLOSE_MARGIN_M = 0.02

# A channel destination is re-centred between raised walls found within
# WALL_SEARCH_M across it, at least WALL_MIN_HEIGHT_M above its floor, by at
# most MAX_WALL_RECENTRE_M.
WALL_SEARCH_M = 0.035
WALL_MIN_HEIGHT_M = 0.006
MAX_WALL_RECENTRE_M = 0.012

# An object whose long side exceeds its short side by this factor has an axis.
AXIS_MIN_RATIO = 1.25

# A pointed pixel this close to a recorded origin's footprint means that spot,
# and the free-region estimator's centre may differ from the origin by at most
# this before the origin's own position is used instead.
ORIGIN_MATCH_MARGIN_M = 0.02
ORIGIN_MATCH_MAX_HALF_M = 0.03
ORIGIN_RESTORE_TOLERANCE_M = 0.01

# A pointed-at destination segment this thin is support-level (mat, shadow,
# table).  Its centroid is trusted only this close to where the pixel lands.
FLAT_DESTINATION_MAX_HEIGHT_M = 0.012
FLAT_DESTINATION_MAX_CENTER_OFFSET_M = 0.025
# A pointed-at surface longer than this is somewhere to put things, not one
# thing's place: the object goes where the planner pointed on it.
LARGE_SURFACE_M = 0.18
# A pointed-at surface with more relief than this is several things merged.
COMPOSITE_SURFACE_RELIEF_M = 0.012
# A pointed spot this far above the table is still a low floor to place on.
POINTED_SPOT_MAX_RISE_M = 0.03
# A policy call this slow is taken for a hang and every thread stack is dumped.
HANG_DUMP_AFTER_S = 600.0


class RMBenchPolicyRuntime:
    """Own decisions and episode memory; expose only short canonical action steps."""

    def __init__(
        self,
        *,
        model: Model,
        history: EpisodeHistory,
        grounder: GroundingBackend,
        skill_machine_factory: Callable[[], SkillMachine],
        capabilities: Any,
        run_dir: str | Path,
        cache: DiskCache | None = None,
        trace: TraceWriter | None = None,
        grounding_camera: str = "head",
        confirmation_policy: Callable[..., tuple[TargetConfirmation, ModelResponse]]
        | None = None,
        wrist_refiner: WristRGBDRefiner | None = None,
        grounding_quality: GroundingQualityConfig | None = None,
        destination_grounder: DestinationGrounder | None = None,
        budget: Budget | None = None,
        protocol: ProtocolConfig | None = None,
        arm_reach_m: float | None = None,
    ) -> None:
        self.model = model
        self.protocol = protocol or ProtocolConfig()
        # Farthest a target may lie from an arm's rest position on the table
        # plane; None disables the check.  Beyond it the planner is asked for
        # the impossible and the episode ends as a planning failure instead
        # of burning execution retries on a pose CuRobo cannot reach.
        self.arm_reach_m = None if arm_reach_m is None else float(arm_reach_m)
        self.history = history
        self.grounder = grounder
        self.skill_machine_factory = skill_machine_factory
        self.capabilities = capabilities
        self.run_dir = Path(run_dir)
        self._hang_dump_file = None
        self.cache = cache
        self._provided_trace = trace
        self.trace = trace
        self._owns_trace = False
        self.grounding_camera = grounding_camera
        self.confirmation_policy = confirmation_policy
        self.wrist_refiner = wrist_refiner
        self.grounding_quality = grounding_quality
        self.destination_grounder = destination_grounder
        self.budget = budget
        self._refinement_enabled = all(
            item is not None
            for item in (
                self.confirmation_policy,
                self.wrist_refiner,
                self.grounding_quality,
            )
        )
        self.episode_dir = self.run_dir
        self.task = ""
        self.episode_id = ""
        self.observation: Observation | None = None
        self._observation_version = 0
        self._chunk_observation_version = -1
        self._queue: deque[ActionStep] = deque()
        self._machine: SkillMachine | None = None
        self._request: SkillRequest | None = None
        self._immediate_result: SkillResult | None = None
        self.active_track: TargetTrack | None = None
        self.held_objects = HeldObjectRegistry()
        self._transport_destinations: dict[
            ArmName, tuple[SemanticTarget, GroundedDestination]
        ] = {}
        self._arm_rest_positions: dict[ArmName, np.ndarray] = {}
        self._pending_transport_destination: tuple[
            ArmName, SemanticTarget, GroundedDestination
        ] | None = None
        # The destination of the latest place, kept so a recovery re-place
        # aims at what was grounded before the object covered it.
        self._placing_arm: ArmName | None = None
        self._last_place_destination: tuple[
            ArmName, SemanticTarget, GroundedDestination
        ] | None = None
        self._events: list[dict[str, Any]] = []
        self._retry_queue: deque[SkillRequest] = deque()
        self._recovery_requests: set[int] = set()
        # Arms whose plan did not reach the current decision's target; a retry
        # of the same decision picks the other arm when it is within reach.
        self._avoid_arms: set[ArmName] = set()
        # Harness steps that follow the model's grasp when no single arm
        # reaches both the object and its next_point: set the object down in
        # the middle and pick it up with the other arm.  They run after the
        # grasp succeeds, as recovery steps, and survive grasp retries.
        self._handoff_steps: list[SkillRequest] = []
        self._handoff_sequence: list[SkillRequest] = []
        self._handoff_world_m: np.ndarray | None = None
        self._handoff_object: GroundedTarget | None = None
        # Height of the table plane, learnt from the first free region; lets a
        # pointed pixel that an arm happens to cover be traced down to the
        # table instead of being grounded on the arm.
        self._support_z_m: float | None = None
        # Where every grasped object lay before it was lifted: position,
        # footprint and heading.  A later rotate may point at the vacated
        # spot and mean "the way that object lay there".
        self._origins: list[dict[str, Any]] = []
        self._model_request: SkillRequest | None = None
        self._attempts = 0
        self._avoid_arms.clear()
        self.decision = 0
        self.terminal = False
        self.summary: dict[str, Any] = {}
        self._fresh_summary()

    @property
    def active_tracks(self) -> Mapping[ArmName, TargetTrack]:
        return self.held_objects.active_tracks

    def _fresh_summary(self) -> None:
        self.summary = {
            "task": self.task,
            "episode_id": self.episode_id,
            "memory_mode": self.history.mode.value,
            "model": getattr(self.model, "name", ""),
            "model_calls": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd": 0.0,
            "latency_s": 0.0,
            "skills_completed": 0,
            "actions_emitted": 0,
            "terminal": False,
            "protocol": self.protocol.to_dict(),
            "failure_class": "none",
            "termination_reason": None,
            "plan_length": plan_length_for_task(self.task) if self.task else None,
            "max_model_calls": (
                None if self.effective_budget() is None else self.effective_budget().max_model_calls
            ),
            "decisions_made": 0,
            "execution_retries_used": 0,
        }

    def effective_budget(self) -> Budget | None:
        """The configured budget with the per-task call cap filled in.

        The policy server is built once per repetition, so the task is only
        known at ``prepare_case``; the single-attempt call cap (plan length
        plus slack) is therefore derived here rather than in the bootstrap.
        """

        derived = max_model_calls_for(self.protocol, self.task) if self.task else None
        if self.budget is None:
            return None if derived is None else Budget(max_model_calls=derived)
        if self.budget.max_model_calls is None and derived is not None:
            return replace(self.budget, max_model_calls=derived)
        return self.budget

    def _budget_limit(self) -> str | None:
        budget = self.effective_budget()
        if budget is None:
            return None
        return budget.exceeded(
            steps=int(self.summary.get("actions_emitted", 0)),
            model_calls=int(self.summary.get("model_calls", 0)),
            tokens=int(self.summary.get("tokens_in", 0))
            + int(self.summary.get("tokens_out", 0)),
            cost_usd=float(self.summary.get("cost_usd", 0.0)),
            latency_s=float(self.summary.get("latency_s", 0.0)),
        )

    def _terminate_budget(self, limit: str, directory: Path) -> None:
        self.terminal = True
        self.summary["terminal"] = True
        self.summary["failure_code"] = FailureCode.BUDGET_EXHAUSTED.value
        self.summary["failure_class"] = "budget"
        self.summary["termination_reason"] = f"budget:{limit}"
        _atomic_json(
            directory / "budget_exhausted.json",
            {
                "failure_code": FailureCode.BUDGET_EXHAUSTED.value,
                "limit": limit,
                "summary": self.summary,
            },
        )
        self._persist_state()

    def _raise_if_budget_exceeded(self, directory: Path) -> None:
        limit = self._budget_limit()
        if limit is None:
            return
        self._terminate_budget(limit, directory)
        raise BudgetExceeded(limit)

    def reset(self) -> None:
        self.history.reset()
        self.observation = None
        self._observation_version = 0
        self._chunk_observation_version = -1
        self._queue.clear()
        self._machine = None
        self._request = None
        self._immediate_result = None
        self.active_track = None
        self.held_objects.reset()
        self._transport_destinations.clear()
        self._arm_rest_positions.clear()
        self._pending_transport_destination = None
        self._last_place_destination = None
        self._events = []
        self._retry_queue.clear()
        self._recovery_requests.clear()
        self._origins = []
        self._handoff_steps = []
        self._handoff_sequence = []
        self._handoff_world_m = None
        self._handoff_object = None
        self._support_z_m = None
        self._attempts = 0
        self._avoid_arms.clear()
        self.decision = 0
        self.terminal = False
        self._fresh_summary()
        if self.task:
            self._persist_state()

    def prepare_case(self, task: str, episode_id: str, *, resume: bool = True) -> Path:
        if self._owns_trace and self.trace is not None:
            self.trace.close()
        self.trace = self._provided_trace
        self._owns_trace = False
        self.task = ""
        self.episode_id = ""
        self.reset()
        self.task = str(task)
        self.episode_id = str(episode_id)
        self.episode_dir = (
            self.run_dir / _safe_component(self.task) / _safe_component(self.episode_id)
        )
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self._fresh_summary()
        if self.trace is None:
            self.trace = TraceWriter(self.episode_dir)
            self._owns_trace = True
        state_path = self.episode_dir / "runtime_state.json"
        if resume and state_path.exists():
            self._restore(state_path)
        else:
            self._persist_state()
        self._trace("prepare_case", payload={"task": self.task, "episode_id": self.episode_id})
        return self.episode_dir

    def _restore(self, state_path: Path) -> None:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if raw.get("task") != self.task or raw.get("episode_id") != self.episode_id:
            raise ValueError(f"episode state identity mismatch in {state_path}")
        self.history.reset()
        self._events = list(raw.get("events") or [])
        for saved in self._events:
            event = _event_from_dict(saved["event"])
            frame_path = saved.get("frame")
            frame = None if not frame_path else _read_rgb(self.episode_dir / frame_path)
            self.history.record(event, frame)
        self.decision = int(raw.get("next_decision", len(self._events)))
        restored_summary = raw.get("summary")
        if isinstance(restored_summary, dict):
            self.summary.update(restored_summary)
        self.terminal = bool(raw.get("terminal", False))
        self.summary["terminal"] = self.terminal
        saved_track = raw.get("active_track")
        self.active_track = (
            TargetTrack.from_dict(saved_track)
            if isinstance(saved_track, dict)
            else None
        )
        self.held_objects = HeldObjectRegistry.from_dict(raw.get("active_tracks"))
        self._arm_rest_positions = {}
        saved_rest_positions = raw.get("arm_rest_positions") or {}
        if not isinstance(saved_rest_positions, Mapping):
            raise ValueError("arm_rest_positions must be an object")
        for arm_value, position in saved_rest_positions.items():
            arm = ArmName(str(arm_value))
            value = np.asarray(position, dtype=float)
            if (
                arm not in (ArmName.LEFT, ArmName.RIGHT)
                or value.shape != (3,)
                or not np.all(np.isfinite(value))
            ):
                raise ValueError("arm rest position must name one concrete arm and finite xyz")
            self._arm_rest_positions[arm] = value
        saved_origins = raw.get("origins") or []
        if not isinstance(saved_origins, list):
            raise ValueError("origins must be a list")
        self._origins = [dict(item) for item in saved_origins if isinstance(item, Mapping)]
        self._transport_destinations = {}
        saved_destinations = raw.get("transport_destinations") or {}
        if not isinstance(saved_destinations, Mapping):
            raise ValueError("transport_destinations must be an object")
        for arm_value, saved in saved_destinations.items():
            arm = ArmName(str(arm_value))
            if arm not in (ArmName.LEFT, ArmName.RIGHT) or not isinstance(saved, Mapping):
                raise ValueError("transport destination must name one concrete arm")
            target = SemanticTarget.from_value(saved.get("target"))
            destination = saved.get("destination")
            if not isinstance(destination, Mapping):
                raise ValueError("saved transport destination must be an object")
            self._transport_destinations[arm] = (
                target,
                GroundedDestination(**dict(destination)),
            )
        self._pending_transport_destination = None
        if (
            not self.active_tracks
            and self.active_track is not None
            and self.active_track.state is TrackState.LIFTED
            and self.active_track.active_arm in (ArmName.LEFT, ArmName.RIGHT)
        ):
            self.held_objects.set(self.active_track.active_arm, self.active_track)

    def _arm_hang_dump(self) -> None:
        """Dump every thread's stack if this call has not returned in time.

        Two eval episodes stalled with the policy thread parked on a lock and
        the server idle, and the stacks could not be read from outside.
        """

        if self._hang_dump_file is None:
            try:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                self._hang_dump_file = open(self.run_dir / "hang_stacks.log", "a", encoding="utf-8")
            except OSError:
                return
        faulthandler.dump_traceback_later(HANG_DUMP_AFTER_S, repeat=True, file=self._hang_dump_file)

    def update_obs(self, observation: Observation) -> None:
        self._arm_hang_dump()
        try:
            self._update_obs(observation)
        finally:
            faulthandler.cancel_dump_traceback_later()

    def _update_obs(self, observation: Observation) -> None:
        if not self.task:
            raise RuntimeError("prepare_case must be called before update_obs")
        if not isinstance(observation, Observation):
            raise TypeError("update_obs requires a normalized Observation")
        self.observation = observation
        self._observation_version += 1
        captured_rest_position = False
        for arm in (ArmName.LEFT, ArmName.RIGHT):
            if arm in self._arm_rest_positions:
                continue
            arm_state = observation.state.get(arm.value)
            if not isinstance(arm_state, Mapping):
                continue
            pose = arm_state.get("ee_pose", arm_state.get("tcp_pose"))
            value = np.asarray(pose, dtype=float) if pose is not None else np.array([])
            if value.shape == (7,) and np.all(np.isfinite(value)):
                self._arm_rest_positions[arm] = value[:3].copy()
                captured_rest_position = True
        changed = self.held_objects.invalidate_stale(
            observation.episode_id, int(observation.t)
        )
        if self.active_track is not None and self.active_track.state is not TrackState.INVALID:
            reason = None
            if observation.episode_id != self.active_track.source_observation_id:
                reason = "episode identity changed"
            elif int(observation.t) < self.active_track.source_observation_version:
                reason = "observation version rewound"
            if reason is not None:
                self.active_track = replace(
                    self.active_track,
                    state=TrackState.INVALID,
                    diagnostics={
                        **self.active_track.diagnostics,
                        "invalidation_reason": reason,
                    },
                )
                changed = True
        if changed or captured_rest_position:
            self._persist_state()
        self._trace(
            "observation",
            step=int(observation.t),
            payload={"views": sorted(observation.views), "episode_id": observation.episode_id},
        )

    def _trace(self, kind: str, **kwargs: Any) -> None:
        if self.trace is not None:
            self.trace.event(kind, **kwargs)

    def _render_memory_frame(self, observation: Observation) -> np.ndarray | None:
        views = observation.views
        if not views and observation.rgb is not None:
            views = {"head": observation.rgb}
        if self.protocol.points:
            head = views.get("head")
            return None if head is None else np.asarray(head, dtype=np.uint8).copy()
        available = [name for name in ("head", "left_wrist", "right_wrist") if name in views]
        if not available:
            return None
        reference = np.asarray(views[available[0]], dtype=np.uint8)
        height, width = reference.shape[:2]
        tiles = []
        for name in available:
            frame = np.asarray(views[name], dtype=np.uint8)
            if frame.shape[:2] != (height, width):
                frame = cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)
            tile = frame.copy()
            cv.putText(
                tile,
                name,
                (3, min(16, height - 1)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            tiles.append(tile)
        return np.hstack(tiles)

    def _save_decision_inputs(self, directory: Path, memory: MemoryPayload) -> None:
        assert self.observation is not None
        directory.mkdir(parents=True, exist_ok=True)
        for name, image in self.observation.views.items():
            _write_rgb(directory / f"current_{_safe_component(name)}.png", np.asarray(image))
        if memory.text is not None:
            (directory / "memory.txt").write_text(memory.text, encoding="utf-8")
        for index, image in enumerate(memory.images or []):
            _write_rgb(directory / f"memory_{index:02d}.png", np.asarray(image))
        _atomic_json(directory / "memory_meta.json", memory.meta)

    @staticmethod
    def _grounded_dict(target: GroundedTarget) -> dict[str, Any]:
        return {
            "query": target.query,
            "source_camera": target.source_camera,
            "mask_bbox_xyxy": target.mask_bbox_xyxy,
            "world_centroid": target.world_centroid,
            "top_surface": target.top_surface,
            "extents": target.extents,
            "principal_axes": target.principal_axes,
            "confidence": target.confidence,
            "uncertainty_m": target.uncertainty_m,
            "point_count": target.point_count,
            "mask_area_px": target.mask_area_px,
            "raw_point_count": target.raw_point_count,
            "heading_rad": target.heading_rad,
        }

    @staticmethod
    def _normalized_semantic(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(str(value).lower().split())
        return normalized or None

    @classmethod
    def _semantic_targets_match(
        cls, first: SemanticTarget, second: SemanticTarget
    ) -> bool:
        # A successful transport starts a physical transaction: the next place for
        # that arm must use exactly the destination that the arm approached.  Model
        # wording for the same destination's spatial hint is not stable across two
        # decisions, so query and part identify the destination class while the
        # per-arm, most-recent-transport cache supplies transaction identity.
        if not all(
            cls._normalized_semantic(getattr(first, field))
            == cls._normalized_semantic(getattr(second, field))
            for field in ("query", "part")
        ):
            return False
        first_hint = cls._normalized_semantic(first.spatial_hint)
        second_hint = cls._normalized_semantic(second.spatial_hint)
        if first_hint == second_hint:
            return True
        first_qualifier = cls._instance_qualifier(first_hint)
        second_qualifier = cls._instance_qualifier(second_hint)
        return first_qualifier is not None and first_qualifier == second_qualifier

    @staticmethod
    def _instance_qualifier(hint: str | None) -> str | None:
        if hint is None:
            return None
        for token in ("leftmost", "rightmost", "topmost", "bottommost"):
            if re.search(rf"\b{token}\b", hint):
                return token
        ordinal = re.search(
            r"\b(first|second|third|fourth|fifth|sixth)\b"
            r"(?:\s+[\w'-]+){0,5}\s+from\s+(?:the\s+)?"
            r"(left|right|top|bottom)\b",
            hint,
        )
        if ordinal is not None:
            return f"{ordinal.group(1)}_from_{ordinal.group(2)}"
        return None

    @staticmethod
    def _grounding_axis_yaw(target: GroundedTarget) -> float | None:
        extents = np.asarray(target.extents, dtype=float)
        planar = np.sort(np.abs(extents[:2]))
        if planar[1] <= 1e-9 or planar[1] / max(planar[0], 1e-9) < 1.2:
            return None
        axis = np.asarray(target.principal_axes, dtype=float)[0]
        if np.linalg.norm(axis[:2]) <= 1e-9:
            return None
        return float(np.arctan2(axis[1], axis[0]))

    def _track_is_compatible(self, target: SemanticTarget) -> bool:
        track = self.active_track
        if track is None or track.state in (TrackState.INVALID, TrackState.LIFTED):
            return False
        if self.observation is None:
            return False
        if track.source_observation_id != self.observation.episode_id:
            return False
        if track.source_observation_version > int(self.observation.t):
            return False
        if self._normalized_semantic(track.semantic_target.query) != self._normalized_semantic(
            target.query
        ):
            return False
        requested_part = self._normalized_semantic(target.part)
        tracked_part = self._normalized_semantic(track.semantic_target.part)
        if requested_part is not None and requested_part != tracked_part:
            return False
        requested_hint = self._normalized_semantic(target.spatial_hint)
        tracked_hint = self._normalized_semantic(track.semantic_target.spatial_hint)
        return requested_hint is None or requested_hint == tracked_hint

    def _capture_active_track(self) -> None:
        if self._machine is None:
            return
        track = getattr(self._machine, "active_track", None)
        if isinstance(track, TargetTrack):
            self.active_track = track
            track_dir = self.episode_dir / "tracks" / _safe_component(track.track_id)
            _atomic_json(track_dir / "track.json", track.to_dict())
            self._persist_state()

    def _decide(self) -> SkillRequest:
        assert self.observation is not None
        memory = self.history.read()
        directory = self.episode_dir / "decisions" / f"{self.decision:04d}"
        self._save_decision_inputs(directory, memory)
        prompt_note = note_for_task(self.task, self.protocol.target_spec)
        # The single-attempt protocol never shows the model a failure: a failed
        # skill either ends the episode or is re-executed without a decision.
        immediate = None if self.protocol.single_attempt else self._immediate_result
        if self.protocol.points:
            initial_messages = render_point_messages(
                task=self.task,
                observation=self.observation,
                memory=memory,
                prompt_note=prompt_note,
            )
        else:
            initial_messages = render_skill_messages(
                task=self.task,
                observation=self.observation,
                immediate_result=immediate,
                memory=memory,
                capabilities=self.capabilities,
                prompt_note=prompt_note,
            )
        _atomic_json(
            directory / "request_00.json",
            {"messages": initial_messages, "kwargs": {}},
        )
        proxy = _ArtifactModel(self, directory)
        if self.protocol.points:
            request, response = decide_point_skill(
                model=proxy,
                task=self.task,
                observation=self.observation,
                memory=memory,
                prompt_note=prompt_note,
                cache=self.cache,
            )
        else:
            request, response = decide_skill(
                model=proxy,
                task=self.task,
                observation=self.observation,
                immediate_result=immediate,
                memory=memory,
                capabilities=self.capabilities,
                prompt_note=prompt_note,
                cache=self.cache,
            )
        if self.protocol.harness_selects_arm and request.arm is not ArmName.AUTO:
            request = replace(request, arm=ArmName.AUTO)
        self._immediate_result = None
        _atomic_json(
            directory / "decision.json",
            {
                "request": {
                    "skill": request.skill.value,
                    "arm": request.arm.value,
                    "target": None if request.target is None else request.target.to_dict(),
                    "parameters": request.parameters,
                    "constraints": request.constraints,
                    "record": request.record,
                },
                "response": asdict(response),
            },
        )
        self._trace(
            "decision",
            step=self.decision,
            payload={"skill": request.skill.value, "arm": request.arm.value},
            tokens=response.tokens_in + response.tokens_out,
            latency_s=response.latency_s,
            cost_usd=response.cost_usd,
        )
        return request

    def _arm_positions(self) -> dict[str, list[float]]:
        positions: dict[str, list[float]] = {}
        if self.observation is None or not isinstance(self.observation.state, Mapping):
            return positions
        for arm in (ArmName.LEFT, ArmName.RIGHT):
            arm_state = self.observation.state.get(arm.value)
            if not isinstance(arm_state, Mapping):
                continue
            pose = arm_state.get("ee_pose", arm_state.get("tcp_pose"))
            if pose is None:
                continue
            value = np.asarray(pose, dtype=float).reshape(-1)
            if value.shape[0] >= 3:
                positions[arm.value] = [round(float(x), 4) for x in value[:3]]
        return positions

    def _enqueue(self, chunk: ActionChunk) -> None:
        self._queue.extend(chunk.steps)
        self._chunk_observation_version = self._observation_version
        last = chunk.steps[-1].commands if chunk.steps else {}
        commanded = {
            arm.value: [round(float(x), 4) for x in command.pose.position_m]
            for arm, command in last.items()
        }
        self._trace(
            "skill_transition",
            step=self.decision,
            payload={
                "phase": chunk.phase,
                "chunk_steps": len(chunk.steps),
                "arm_positions": self._arm_positions(),
                "commanded": commanded,
            },
        )

    def _terminate(self, failure_class: str, reason: str, result: SkillResult) -> None:
        self.terminal = True
        self.summary["terminal"] = True
        self.summary["failure_class"] = failure_class
        self.summary["termination_reason"] = reason
        self.summary["failure_code"] = (
            None if result.failure_code is None else result.failure_code.value
        )
        self.summary["failure_message"] = result.message
        self._machine = None
        self._request = None
        self._retry_queue.clear()
        self._recovery_requests.clear()
        self._pending_transport_destination = None
        self._persist_state()
        self._trace(
            "terminal",
            step=self.decision,
            payload={"failure_class": failure_class, "reason": reason},
        )

    def _complete_single_attempt(self, request: SkillRequest, result: SkillResult) -> None:
        """Failed skill under the single-attempt protocol: retry or terminate.

        Nothing here reaches the model or the memory.  A planning failure ends
        the episode; an execution failure re-runs the same request from fresh
        grounding up to ``execution_retries`` times, then ends the episode.
        """

        failure_class = classify_failure(result.failure_code)
        if (
            result.skill in (SkillName.PLACE, SkillName.RELEASE)
            and result.arm in (ArmName.LEFT, ArmName.RIGHT)
            and (result.observed_effects or {}).get("released_from_tcp") is True
        ):
            # The gripper opened: whatever happens next, this arm holds nothing.
            self.held_objects.clear(result.arm)
            self._transport_destinations.pop(result.arm, None)
        if (
            request.parameters.get("handoff_regrasp")
            or request.parameters.get("handoff_anchor_xy_m")
            or request.parameters.get("recovery_regrasp")
        ):
            # Hand-over and recovery steps are the harness's own; whatever code they fail
            # with, the planner did nothing wrong and the step is retried.
            failure_class = "execution"
        directory = self.episode_dir / "decisions" / f"{self.decision:04d}"
        attempt = {
            "attempt": self._attempts + 1,
            "status": result.status.value,
            "failure_code": None if result.failure_code is None else result.failure_code.value,
            "failure_class": failure_class,
            "message": result.message,
            "effects": _jsonable(result.observed_effects),
        }
        _atomic_json(directory / f"attempt_{self._attempts + 1:02d}.json", attempt)
        self._trace("attempt_failed", step=self.decision, payload=attempt)
        if failure_class == "execution" and self._attempts < self.protocol.execution_retries:
            self._attempts += 1
            if (
                request.skill in (SkillName.GRASP, SkillName.PRESS)
                and result.arm in (ArmName.LEFT, ArmName.RIGHT)
                and result.failure_code is FailureCode.EXECUTION_TIMEOUT
                and "did not converge" in str(result.message or "")
            ):
                # The arm never got to the target, at the pre-grasp or on the
                # approach (an approach goal the planner rejected three times
                # ended cover_blocks in the third eval): give the other arm a
                # turn before repeating a plan the planner cannot complete.
                self._avoid_arms.add(result.arm)
            self.summary["execution_retries_used"] += 1
            self._machine = None
            self._pending_transport_destination = None
            self._retry_queue.clear()
            original = self._original_request if self._original_request is not None else request
            recovery = self._recovery_plan(original, result)
            if recovery is None:
                self._terminate(
                    "execution",
                    f"execution:{result.failure_code.value if result.failure_code else 'unknown'}",
                    result,
                )
                return
            for step in recovery:
                # A re-pointed or re-parameterised retry of the model's own
                # request is still the model's request: it writes memory and
                # advances the decision.
                if step is not original and not step.parameters.get("model_request_retry"):
                    self._recovery_requests.add(id(step))
                self._retry_queue.append(step)
            self._persist_state()
            return
        original = self._original_request if self._original_request is not None else request
        event = CanonicalEvent.from_result(self.decision, original, result)
        _atomic_json(self.episode_dir / "events" / f"{self.decision:04d}_failed.json", event.to_dict())
        self._trace("canonical_event", step=self.decision, payload=event.to_dict())
        self.summary["decisions_made"] = self.decision + 1
        code = "unknown" if result.failure_code is None else result.failure_code.value
        self._terminate(failure_class, f"{failure_class}:{code}", result)

    @property
    def _original_request(self) -> SkillRequest | None:
        """The model's request behind the current (possibly recovery) request."""

        return getattr(self, "_model_request", None)

    def _recovery_plan(
        self, original: SkillRequest, result: SkillResult
    ) -> list[SkillRequest] | None:
        """Harness-only steps that re-execute the model's request after a failure.

        A failed place that already opened the gripper cannot simply be placed
        again: the object must be picked up from where it was observed first.
        Everything else is re-executed as is, from fresh grounding.
        """

        effects = result.observed_effects or {}
        failed = self._request if self._request is not None else original
        if failed.parameters.get("handoff_regrasp") or failed.parameters.get("handoff_anchor_xy_m"):
            # A hand-over step failed: resume the hand-over from that step,
            # never from the model's grasp that already succeeded before it.
            # A set-down that already let go of the object is done as far as
            # the hand-over cares; the object is where it was seen, so only
            # the regrasp remains.
            # A set-down that opened the gripper without the object being seen
            # afterwards still left it near the set-down spot: placing again
            # would only move an empty gripper, so the regrasp looks there.
            released = (
                failed.parameters.get("handoff_anchor_xy_m") is not None
                and effects.get("released_from_tcp") is True
            )
            if released and effects.get("observed_object_center_m") is not None:
                self._handoff_world_m = np.asarray(effects["observed_object_center_m"], dtype=float)
            regrasps = [s for s in self._handoff_sequence if s.parameters.get("handoff_regrasp")]
            if released or failed.parameters.get("handoff_regrasp"):
                return regrasps or [failed]
            return list(self._handoff_sequence) or [failed]
        if failed.parameters.get("recovery_regrasp") and original.skill is SkillName.PLACE:
            # The pick-up after a missed place failed: the object still lies
            # where it was seen, and the arm holds nothing, so the retry is
            # that pick-up again, from fresh grounding, then the place.
            # Placing straight away would only move an empty gripper.
            replaced = replace(
                original,
                parameters={
                    **original.parameters,
                    "reuse_place_destination": True,
                    "model_request_retry": True,
                },
            )
            if self._attempts >= self.protocol.execution_retries:
                replaced = replace(
                    replaced,
                    parameters={**replaced.parameters, "place_center_tolerance_m": PLACE_FINAL_TOLERANCE_M},
                )
            # the arm is chosen afresh: one that stalled gets avoided
            return [replace(failed, arm=ArmName.AUTO), replaced]
        if (
            original.skill is SkillName.PLACE
            and effects.get("released_from_tcp") is True
            and effects.get("observed_object_center_m") is None
        ):
            # The fingers opened but the object is not seen where it was put:
            # it lies near the destination if anywhere.  Look there in the
            # depth image; with nothing found, a place with an empty gripper
            # would only fail as the planner's mistake, so the episode ends
            # as an execution failure.
            last = self._last_place_destination
            if last is None:
                return None
            projected = self._pixel_for_world(np.asarray(last[2].center_m, dtype=float))
            pixel = self._pixel_on_object_near(projected, radius_px=24) if projected is not None else None
            if pixel is None:
                return None
            effects = {**effects, "observed_object_center_m": self._world_for_pixel(pixel)}
            if effects["observed_object_center_m"] is None:
                return None
        if (
            original.skill is SkillName.PLACE
            and effects.get("released_from_tcp") is True
            and effects.get("observed_object_center_m") is not None
        ):
            projected = self._pixel_for_world(effects["observed_object_center_m"])
            pixel = self._pixel_on_object_near(projected, radius_px=24) or projected
            if pixel is None:
                return None
            regrasp = SkillRequest(
                skill=SkillName.GRASP,
                arm=ArmName.AUTO,
                target=SemanticTarget("", point=pixel),
                parameters={
                    **(
                        {"next_point": list(original.target.point)}
                        if original.target is not None and original.target.point is not None
                        else {}
                    ),
                    "recovery_regrasp": True,
                },
            )
            # The re-place keeps the destination grounded before the first
            # attempt: with the object now lying in it, a fresh grounding at
            # the same pixel segments the object or a larger support around
            # it instead of the slot that was meant.
            replaced = replace(
                original,
                parameters={
                    **original.parameters,
                    "reuse_place_destination": True,
                    "model_request_retry": True,
                },
            )
            if self._attempts >= self.protocol.execution_retries:
                # The last allowed re-place: a near miss stands rather than
                # ending the episode over a centimetre.
                replaced = replace(
                    replaced,
                    parameters={
                        **replaced.parameters,
                        "place_center_tolerance_m": PLACE_FINAL_TOLERANCE_M,
                        "model_request_retry": True,
                    },
                )
            return [regrasp, replaced]
        if (
            original.skill is SkillName.GRASP
            and original.target is not None
            and original.target.point is not None
            and self.active_track is not None
        ):
            # A failed grasp can nudge the object; the planner's pixel then
            # shows the table or a mat.  Retry where the object was last seen,
            # confirmed by the depth image, so the retry is judged on the
            # object and not on the planner's now-stale pixel.
            last_seen = np.asarray(self.active_track.grounding.world_centroid, dtype=float)
            pixel = self._pixel_on_object_near(self._pixel_for_world(last_seen), radius_px=24)
            if pixel is not None and tuple(pixel) != tuple(original.target.point):
                return [
                    replace(
                        original,
                        target=replace(original.target, point=(int(pixel[0]), int(pixel[1]))),
                        parameters={
                            **original.parameters,
                            "retry_point_from": list(original.target.point),
                            "model_request_retry": True,
                        },
                    )
                ]
        if original.skill is SkillName.PLACE and self._attempts >= self.protocol.execution_retries:
            # The last allowed attempt of any place, like the last re-place:
            # a near miss stands (a battery 1.4 cm along its bay, inside the
            # benchmark's 2 cm, ended an episode on the 1.2 cm bound).
            return [
                replace(
                    original,
                    parameters={
                        **original.parameters,
                        "place_center_tolerance_m": PLACE_FINAL_TOLERANCE_M,
                        "model_request_retry": True,
                    },
                )
            ]
        return [original]

    def _pixel_for_world(self, position_m: Any) -> tuple[int, int] | None:
        assert self.observation is not None
        camera = self.grounding_camera
        calibration = self.observation.camera.get(camera)
        view = self.observation.views.get(camera)
        if not isinstance(calibration, dict) or view is None:
            return None
        try:
            row, col, depth = project_world_to_pixel(
                np.asarray(position_m, dtype=float),
                calibration["intrinsics"],
                calibration["extrinsics"],
                extrinsics_convention=str(
                    calibration.get("extrinsics_convention", "world_to_camera")
                ),
            )
        except (KeyError, ValueError):
            return None
        height, width = np.asarray(view).shape[:2]
        if not np.isfinite(row) or depth <= 0.0:
            return None
        row, col = int(round(row)), int(round(col))
        if not (0 <= row < height and 0 <= col < width):
            return None
        return row, col

    def _world_for_pixel(self, pixel: tuple[int, int]) -> np.ndarray | None:
        assert self.observation is not None
        camera = self.grounding_camera
        calibration = self.observation.camera.get(camera)
        depth = self.observation.depth.get(camera)
        if not isinstance(calibration, dict) or depth is None:
            return None
        mask = np.zeros(np.asarray(depth).shape[:2], dtype=bool)
        row, col = int(pixel[0]), int(pixel[1])
        if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
            return None
        mask[row, col] = True
        try:
            points = lift_depth_to_world(
                depth,
                calibration["intrinsics"],
                calibration["extrinsics"],
                mask=mask,
                depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
                extrinsics_convention=str(
                    calibration.get("extrinsics_convention", "world_to_camera")
                ),
            )
        except (KeyError, ValueError):
            return None
        return None if len(points) == 0 else np.asarray(points[0], dtype=float)

    def _reach_excess_m(self, arm: ArmName, *places: Any) -> float | None:
        """How far the farthest of ``places`` lies beyond ``arm``'s reach, or None."""

        if self.arm_reach_m is None:
            return None
        rest = self._arm_rest_positions.get(arm)
        if rest is None:
            return None
        base = np.asarray(rest, dtype=float)[:2]
        farthest = 0.0
        for place in places:
            if place is None:
                continue
            farthest = max(
                farthest, float(np.linalg.norm(base - np.asarray(place, dtype=float)[:2]))
            )
        return farthest - self.arm_reach_m if farthest > self.arm_reach_m else None

    def _unreachable(self, request: SkillRequest, arm: ArmName, excess_m: float, what: str) -> SkillResult:
        return SkillResult(
            status=SkillStatus.FAILED,
            skill=request.skill,
            arm=arm,
            failure_code=FailureCode.UNREACHABLE_TARGET,
            message=(
                f"{what} lies {excess_m * 100:.0f} cm beyond the {arm.value} arm's reach "
                f"of {self.arm_reach_m:.2f} m"
            ),
        )

    def _handoff_plan(
        self,
        request: SkillRequest,
        grasp_m: Any,
        destination_m: Any,
        directory: Path,
    ) -> tuple[SkillRequest, list[SkillRequest]] | None:
        """Split a grasp whose next_point no single arm reaches with the object.

        The arm nearest the object grasps it, sets it down on a free patch at
        the middle of the table on the object's own row, and the arm nearest
        the next_point picks it up from there.  The model asked where the
        object should go; which hands carry it there is the harness's job,
        like the choice of arm itself.
        """

        if destination_m is None or self.arm_reach_m is None:
            return None
        rests = {
            arm: self._arm_rest_positions.get(arm) for arm in (ArmName.LEFT, ArmName.RIGHT)
        }
        if any(value is None for value in rests.values()):
            return None

        def distance(arm: ArmName, place: Any) -> float:
            base = np.asarray(rests[arm], dtype=float)[:2]
            return float(np.linalg.norm(base - np.asarray(place, dtype=float)[:2]))

        grasp_arms = [arm for arm in rests if distance(arm, grasp_m) <= self.arm_reach_m]
        destination_arms = [
            arm for arm in rests if distance(arm, destination_m) <= self.arm_reach_m
        ]
        if not grasp_arms or not destination_arms:
            return None
        first_arm = min(grasp_arms, key=lambda arm: distance(arm, grasp_m))
        second_arm = min(destination_arms, key=lambda arm: distance(arm, destination_m))
        if first_arm is second_arm:
            return None
        bases = np.array([np.asarray(rests[arm], dtype=float)[:2] for arm in rests.values() and rests])
        anchor = np.array([float(np.mean(bases[:, 0])), float(np.asarray(grasp_m, dtype=float)[1])])
        if distance(first_arm, anchor) > self.arm_reach_m or distance(second_arm, anchor) > self.arm_reach_m:
            return None
        pixel = self._pixel_for_world(np.r_[anchor, float(np.asarray(grasp_m, dtype=float)[2])])
        if pixel is None:
            return None
        parameters = {k: v for k, v in request.parameters.items() if k != "next_point"}
        first = replace(request, arm=first_arm, parameters=parameters)
        set_down = SkillRequest(
            skill=SkillName.PLACE,
            arm=first_arm,
            target=SemanticTarget("", point=pixel),
            parameters={"handoff_anchor_xy_m": anchor.tolist()},
        )
        pick_up = SkillRequest(
            skill=SkillName.GRASP,
            arm=second_arm,
            target=SemanticTarget("", point=pixel),
            parameters={"handoff_regrasp": True},
        )
        _atomic_json(
            directory / "handoff.json",
            {
                "first_arm": first_arm.value,
                "second_arm": second_arm.value,
                "anchor_xy_m": anchor.tolist(),
                "anchor_pixel": list(pixel),
                "grasp_m": _jsonable(np.asarray(grasp_m)),
                "destination_m": _jsonable(np.asarray(destination_m)),
            },
        )
        return first, [set_down, pick_up]

    def _arm_for_reach(
        self, grasp_m: np.ndarray, destination_m: np.ndarray | None
    ) -> ArmName | None:
        """Pick the arm whose base is nearest to the farther of the two places.

        Both arms can usually reach the table centre, but only the arm on a
        destination's own side can carry an object there.  Rest positions stand
        in for arm bases; without a destination the machine's plan-cost choice
        is kept.
        """

        rests = {
            arm: self._arm_rest_positions.get(arm)
            for arm in (ArmName.LEFT, ArmName.RIGHT)
        }
        if any(value is None for value in rests.values()):
            return None
        scores = {}
        for arm, rest in rests.items():
            base = np.asarray(rest, dtype=float)[:2]
            reach = float(np.linalg.norm(base - np.asarray(grasp_m, dtype=float)[:2]))
            if destination_m is not None:
                reach = max(
                    reach,
                    float(np.linalg.norm(base - np.asarray(destination_m, dtype=float)[:2])),
                )
            scores[arm] = reach
        # Another arm gets a turn after a stalled pre-grasp only if it can
        # reach; otherwise the stalled arm simply tries again.
        candidates = {
            arm: score
            for arm, score in scores.items()
            if arm not in self._avoid_arms
            and (self.arm_reach_m is None or score <= self.arm_reach_m)
        } or scores
        return min(candidates, key=candidates.get)

    def _complete(self, request: SkillRequest, result: SkillResult) -> None:
        assert self.observation is not None
        self._capture_active_track()
        if self.protocol.single_attempt and result.status is not SkillStatus.SUCCEEDED:
            self._complete_single_attempt(request, result)
            return
        if id(request) in self._recovery_requests:
            # A harness recovery step succeeded: keep the physical bookkeeping
            # (held object, destination cache) but do not write memory or
            # advance the decision; the model's own request follows.
            self._recovery_requests.discard(id(request))
            self._apply_physical_effects(request, result)
            self._machine = None
            self._request = None
            self._pending_transport_destination = None
            self._persist_state()
            return
        self._attempts = 0
        self._avoid_arms.clear()
        self._apply_physical_effects(request, result)
        recorded = self._original_request if self._original_request is not None else request
        event = CanonicalEvent.from_result(self.decision, recorded, result)
        frame = self._render_memory_frame(self.observation)
        relative_frame = None
        if frame is not None:
            relative_frame = f"events/{self.decision:04d}_frame.png"
            _write_rgb(self.episode_dir / relative_frame, frame)
        self.history.record(event, frame)
        self._events.append({"event": event.to_dict(), "frame": relative_frame})
        self.summary["skills_completed"] += 1
        self.summary["decisions_made"] = self.decision + 1
        self._immediate_result = result
        self._trace("canonical_event", step=self.decision, payload=event.to_dict())
        self.decision += 1
        self._machine = None
        self._request = None
        self._pending_transport_destination = None
        if self._handoff_steps and result.status is SkillStatus.SUCCEEDED:
            for step in self._handoff_steps:
                self._recovery_requests.add(id(step))
                self._retry_queue.append(step)
        self._handoff_steps = []
        if result.skill is SkillName.DONE and result.status is SkillStatus.SUCCEEDED:
            self.terminal = True
            self.summary["terminal"] = True
        self._persist_state()

    def _apply_physical_effects(self, request: SkillRequest, result: SkillResult) -> None:
        if result.status is not SkillStatus.SUCCEEDED:
            return
        if (
            result.skill is SkillName.GRASP
            and result.observed_effects.get("object_attached") is True
            and result.arm in (ArmName.LEFT, ArmName.RIGHT)
            and self.active_track is not None
            and self.active_track.state is TrackState.LIFTED
            and self.active_track.active_arm is result.arm
        ):
            self.held_objects.set(result.arm, self.active_track)
            self._transport_destinations.pop(result.arm, None)
            grounding = self.active_track.grounding
            self._origins.append(
                {
                    "decision": self.decision,
                    "track_id": self.active_track.track_id,
                    "arm": result.arm.value,
                    "position_m": np.asarray(grounding.world_centroid, dtype=float).tolist(),
                    "extents_m": np.asarray(grounding.extents, dtype=float).tolist(),
                    "heading_rad": grounding.heading_rad,
                    "mask_bbox_xyxy": list(grounding.mask_bbox_xyxy),
                    # the median-based centroid of a tall box seen obliquely
                    # sits low; its top less its height is the table under it
                    "bottom_z": float(grounding.top_surface[2]) - float(abs(np.asarray(grounding.extents, dtype=float)[2])),
                    # A hand-over regrasp picks the object up from the harness's
                    # own set-down spot, and a recovery regrasp from where a
                    # place went wrong; neither is a place the planner pointed
                    # at, and a re-place that matched one would converge on the
                    # wrong spot.
                    "internal": bool(
                        request.parameters.get("handoff_regrasp")
                        or request.parameters.get("recovery_regrasp")
                    ),
                }
            )
        elif (
            result.skill is SkillName.ROTATE
            and result.observed_effects.get("rotated") is True
            and result.arm in (ArmName.LEFT, ArmName.RIGHT)
        ):
            held = self.held_objects.get(result.arm)
            new_heading = result.observed_effects.get("heading_rad")
            if held is not None and new_heading is not None:
                self.held_objects.set(
                    result.arm,
                    replace(held, grounding=replace(held.grounding, heading_rad=float(new_heading))),
                )
        elif (
            result.skill is SkillName.TRANSPORT
            and result.arm in (ArmName.LEFT, ArmName.RIGHT)
            and self._pending_transport_destination is not None
            and self._pending_transport_destination[0] is result.arm
        ):
            _, semantic_target, destination = self._pending_transport_destination
            self._transport_destinations[result.arm] = (
                semantic_target,
                destination,
            )
        elif result.skill in (SkillName.RELEASE, SkillName.PLACE) and result.arm in (
            ArmName.LEFT,
            ArmName.RIGHT,
        ):
            self.held_objects.clear(result.arm)
            self._transport_destinations.pop(result.arm, None)
            observed = result.observed_effects.get("observed_object_center_m")
            if request.parameters.get("handoff_anchor_xy_m") is not None and observed is not None:
                # Where the object was actually seen after the set-down beats
                # where the free region said it would go.
                self._handoff_world_m = np.asarray(observed, dtype=float)

    def _persist_state(self) -> None:
        if not self.task:
            return
        _atomic_json(
            self.episode_dir / "runtime_state.json",
            {
                "task": self.task,
                "episode_id": self.episode_id,
                "next_decision": self.decision,
                "terminal": self.terminal,
                "events": self._events,
                "summary": self.summary,
                "active_track": (
                    None if self.active_track is None else self.active_track.to_dict()
                ),
                "active_tracks": self.held_objects.to_dict(),
                "arm_rest_positions": {
                    arm.value: position.tolist()
                    for arm, position in self._arm_rest_positions.items()
                },
                "transport_destinations": {
                    arm.value: {
                        "target": target.to_dict(),
                        "destination": _jsonable(asdict(destination)),
                    }
                    for arm, (target, destination) in self._transport_destinations.items()
                },
                "origins": _jsonable(self._origins),
            },
        )
        _atomic_json(self.episode_dir / "summary.partial.json", self.summary)

    def _request_grounding_camera(self, request: SkillRequest) -> str:
        """Honor an explicit public wrist-view relation; otherwise keep head default."""

        hint = ""
        if request.target is not None and request.target.spatial_hint is not None:
            hint = " ".join(
                str(request.target.spatial_hint)
                .lower()
                .replace("_", " ")
                .replace("-", " ")
                .split()
            )
        named = [
            camera
            for phrase, camera in (
                ("left wrist", "left_wrist"),
                ("right wrist", "right_wrist"),
            )
            if phrase in hint
        ]
        return named[0] if len(named) == 1 else self.grounding_camera

    def _ground_or_fail(self, request: SkillRequest, directory: Path) -> GroundedTarget | SkillResult:
        assert self.observation is not None and request.target is not None
        camera = self._request_grounding_camera(request)
        try:
            grounded = ground_target(
                self.observation,
                request.target,
                self.grounder,
                camera=camera,
            )
        except GroundingError as exc:
            _atomic_json(
                directory / "grounding.json",
                {
                    "failure_code": exc.code.value,
                    "message": str(exc),
                    "source_camera": camera,
                },
            )
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=exc.code,
                message=str(exc),
            )
        _atomic_json(directory / "grounding.json", self._grounded_dict(grounded))
        if self._attempts:
            # Retries re-ground from a fresh observation; keep every attempt's
            # grounding instead of overwriting the one the failure happened with.
            _atomic_json(
                directory / f"grounding_attempt_{self._attempts + 1:02d}.json",
                self._grounded_dict(grounded),
            )
        return grounded

    def _height_above_support_m(self, grounded: GroundedTarget) -> float | None:
        """Top of the segment above the median depth of a ring around it.

        The ring is the support surface next to the object, whatever the
        viewpoint; the segment's own vertical extent would read zero for a
        block seen straight from above.
        """

        assert self.observation is not None
        camera = grounded.source_camera
        calibration = self.observation.camera.get(camera)
        depth = self.observation.depth.get(camera)
        if not isinstance(calibration, dict) or depth is None:
            return None
        depth = np.asarray(depth)
        rows, cols = depth.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in grounded.mask_bbox_xyxy)
        margin = SUPPORT_RING_MARGIN_PX
        ring = np.zeros((rows, cols), dtype=bool)
        ring[max(0, y1 - margin) : min(rows, y2 + margin + 1), max(0, x1 - margin) : min(cols, x2 + margin + 1)] = True
        ring[max(0, y1 - 1) : min(rows, y2 + 2), max(0, x1 - 1) : min(cols, x2 + 2)] = False
        if not np.any(ring):
            return None
        try:
            points = lift_depth_to_world(
                depth,
                calibration["intrinsics"],
                calibration["extrinsics"],
                mask=ring,
                depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
                extrinsics_convention=str(
                    calibration.get("extrinsics_convention", "world_to_camera")
                ),
            )
        except (KeyError, ValueError):
            return None
        points = np.asarray(points, dtype=float)
        if len(points) == 0:
            return None
        return float(grounded.top_surface[2]) - float(np.median(points[:, 2]))

    def _acquire_or_reuse_target(
        self,
        request: SkillRequest,
        directory: Path,
    ) -> GroundedTarget | TargetTrack | SkillResult:
        assert request.target is not None and self.observation is not None
        if (
            self._refinement_enabled
            and request.skill is SkillName.GRASP
            and self._track_is_compatible(request.target)
        ):
            assert self.active_track is not None
            _atomic_json(
                directory / "track.json",
                {"reused": True, "track": self.active_track.to_dict()},
            )
            return self.active_track

        grounded = self._ground_or_fail(request, directory)
        if isinstance(grounded, SkillResult):
            return grounded
        tracks_targets = self._refinement_enabled or self.protocol.points
        if not tracks_targets or request.skill is not SkillName.GRASP:
            return grounded

        try:
            if self.protocol.points:
                height = self._height_above_support_m(grounded)
                if height is not None and height < MIN_GRASPABLE_HEIGHT_M:
                    # A shadow or a mat under the pixel: nothing stands there
                    # for the jaws to close on, so the point missed the object.
                    raise GroundingError(
                        FailureCode.POINT_OFF_OBJECT,
                        f"the segment under the point rises only {height * 1000:.0f} mm "
                        "above the table; nothing there can be grasped",
                        diagnostics={"height_above_support_m": height},
                    )
            quality = self.grounding_quality or GroundingQualityConfig()
            source_camera = grounded.source_camera
            view = np.asarray(self.observation.views[source_camera])
            assess_global_grounding(grounded, view.shape, quality)
        except (GroundingError, KeyError) as exc:
            if isinstance(exc, GroundingError):
                code, message = exc.code, str(exc)
            else:
                code = FailureCode.GLOBAL_GROUNDING_LOW_QUALITY
                message = f"{grounded.source_camera}.rgb is unavailable"
            _atomic_json(
                directory / "track.json",
                {"failure_code": code.value, "message": message},
            )
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=code,
                message=message,
            )

        track_id = (
            f"{self.decision:04d}-{int(self.observation.t):06d}-"
            f"{_safe_component(request.target.label)}"
        )
        relative_appearance = Path("tracks") / track_id / "appearance.png"
        image = np.asarray(self.observation.views[grounded.source_camera])
        x1, y1, x2, y2 = grounded.mask_bbox_xyxy
        x1, x2 = max(0, x1), min(image.shape[1] - 1, x2)
        y1, y2 = max(0, y1), min(image.shape[0] - 1, y2)
        crop = image[y1 : y2 + 1, x1 : x2 + 1]
        appearance_path = None
        if crop.size:
            _write_rgb(self.episode_dir / relative_appearance, crop)
            appearance_path = relative_appearance.as_posix()
        track = TargetTrack(
            track_id=track_id,
            semantic_target=request.target,
            grounding=grounded,
            source_observation_id=self.observation.episode_id,
            source_observation_version=int(self.observation.t),
            state=TrackState.ACQUIRED,
            appearance_image_path=appearance_path,
            diagnostics={"global_grounding": _jsonable(self._grounded_dict(grounded))},
        )
        self.active_track = track
        _atomic_json(directory / "track.json", track.to_dict())
        _atomic_json(
            self.episode_dir / "tracks" / track_id / "track.json",
            track.to_dict(),
        )
        self._persist_state()
        return track

    def _held_track_for_request(
        self, request: SkillRequest
    ) -> TargetTrack | SkillResult:
        if request.arm in (ArmName.LEFT, ArmName.RIGHT):
            track = self.held_objects.get(request.arm)
            if track is not None and track.state is TrackState.LIFTED:
                return track
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=FailureCode.OBJECT_NOT_ATTACHED,
                message=f"{request.arm.value} arm has no verified held object",
            )
        if request.arm is ArmName.BOTH:
            return SkillResult(
                status=SkillStatus.REJECTED,
                skill=request.skill,
                arm=request.arm,
                failure_code=FailureCode.INVALID_REQUEST,
                message="transport/place require one arm",
            )
        lifted = [
            track
            for track in self.active_tracks.values()
            if track.state is TrackState.LIFTED
        ]
        if len(lifted) == 1:
            return lifted[0]
        failure = (
            FailureCode.OBJECT_NOT_ATTACHED
            if not lifted
            else FailureCode.INVALID_REQUEST
        )
        message = (
            "no arm has a verified held object"
            if not lifted
            else "arm must be specified when both arms hold objects"
        )
        return SkillResult(
            status=SkillStatus.FAILED,
            skill=request.skill,
            arm=request.arm,
            failure_code=failure,
            message=message,
        )

    def _ground_manipulation_target(
        self, request: SkillRequest, directory: Path
    ) -> ManipulationTarget | SkillResult:
        assert self.observation is not None and request.target is not None
        held = self._held_track_for_request(request)
        if isinstance(held, SkillResult):
            return held
        assert held.active_arm in (ArmName.LEFT, ArmName.RIGHT)
        cached = self._transport_destinations.get(held.active_arm)
        if (
            request.skill in (SkillName.TRANSPORT, SkillName.PLACE)
            and cached is not None
            and self._destination_targets_match(cached[0], cached[1], request.target)
            and (self.protocol.points or cached[1].role is role_for_request(request))
        ):
            destination = cached[1]
            if request.skill is SkillName.PLACE:
                destination = replace(
                    destination,
                    diagnostics={
                        **destination.diagnostics,
                        "locked_by_successful_transport": True,
                    },
                )
            artifact = _jsonable(asdict(destination))
            artifact["reused_from_transport"] = True
            _atomic_json(directory / "destination.json", artifact)
            return ManipulationTarget(
                held,
                destination,
                retreat_position_m=self._arm_rest_positions.get(held.active_arm),
            )
        if request.skill is SkillName.PLACE and cached is not None and not self.protocol.points:
            return SkillResult(
                status=SkillStatus.REJECTED,
                skill=request.skill,
                arm=held.active_arm,
                failure_code=FailureCode.INVALID_REQUEST,
                message=(
                    "place target differs from the destination of the last successful "
                    "transport; transport to the requested destination first"
                ),
            )
        if self.destination_grounder is None:
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=FailureCode.INVALID_REQUEST,
                message="destination grounding is not configured",
            )
        reused = self._last_place_destination
        if (
            request.skill is SkillName.PLACE
            and request.parameters.get("reuse_place_destination")
            and reused is not None
            # the destination is a place in the world: the recovery pick-up
            # may well be made by the other arm (cover_blocks, second eval)
            and self._destination_targets_match(reused[1], reused[2], request.target)
        ):
            destination = replace(
                reused[2],
                diagnostics={**reused[2].diagnostics, "reused_from_failed_place": True},
            )
            _atomic_json(directory / "destination.json", asdict(destination))
            return ManipulationTarget(
                held,
                destination,
                retreat_position_m=self._arm_rest_positions.get(held.active_arm),
            )
        try:
            destination = self._ground_destination(request, held)
        except (GroundingError, ValueError) as exc:
            code = (
                exc.code
                if isinstance(exc, GroundingError)
                else FailureCode.INVALID_REQUEST
            )
            _atomic_json(
                directory / "destination.json",
                {"failure_code": code.value, "message": str(exc)},
            )
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=code,
                message=str(exc),
            )
        _atomic_json(directory / "destination.json", asdict(destination))
        if held.active_arm in (ArmName.LEFT, ArmName.RIGHT):
            excess = self._reach_excess_m(held.active_arm, destination.center_m)
            if excess is not None:
                return self._unreachable(request, held.active_arm, excess, "the destination")
        if request.skill is SkillName.TRANSPORT:
            self._pending_transport_destination = (
                held.active_arm,
                request.target,
                destination,
            )
        if request.skill is SkillName.PLACE:
            self._last_place_destination = (held.active_arm, request.target, destination)
        return ManipulationTarget(
            held,
            destination,
            retreat_position_m=self._arm_rest_positions.get(held.active_arm),
        )

    def _ground_destination(
        self, request: SkillRequest, held: TargetTrack
    ) -> GroundedDestination:
        assert self.destination_grounder is not None
        assert self.observation is not None and request.target is not None
        footprint = np.asarray(held.grounding.extents[:2], dtype=float)
        role = role_for_request(request)
        self._placing_arm = held.active_arm
        occluded = self._occluded_table_point(request)
        if occluded is not None:
            # An arm (or the held object) covers the pixel: what the planner
            # means is the table spot under it, traced along the camera ray.
            free_regions = getattr(self.destination_grounder, "free_regions", None)
            if free_regions is not None:
                destination = self._region_at_anchor(occluded, footprint, free_regions)
                destination.diagnostics["occluded_pixel"] = list(request.target.point)
                return destination
        handoff_anchor = request.parameters.get("handoff_anchor_xy_m")
        if handoff_anchor is not None:
            # A harness handoff: the nearest free patch to the middle of the
            # table, whatever the pixel there shows.
            free_regions = getattr(self.destination_grounder, "free_regions", None)
            if free_regions is None:
                raise GroundingError(
                    FailureCode.NO_FREE_REGION, "free-region estimation is not configured"
                )
            # The other arm must get its open fingers around the object again,
            # so the set-down keeps a gripper's width clear of everything else:
            # 6 cm from a neighbouring block was close enough to knock it away.
            default_margin = float(getattr(self.destination_grounder, "free_region_margin_m", 0.005))
            anchor_xy = np.asarray(handoff_anchor, dtype=float)[:2]
            # Only spots both arms reach count, and the clearance narrows in
            # steps: dropping straight to the default margin once set a block
            # down 4 cm from its neighbour on a crowded swap_blocks table.
            rests = [
                np.asarray(self._arm_rest_positions[arm], dtype=float)[:2].tolist()
                for arm in (ArmName.LEFT, ArmName.RIGHT)
                if self._arm_rest_positions.get(arm) is not None
            ]
            reach = (
                {"reach_xy_m": rests, "reach_radius_m": self.arm_reach_m}
                if self.arm_reach_m is not None and len(rests) == 2
                else {}
            )
            # The set-down belongs on the object's own row: a spot behind or
            # in front of a neighbour is out of the way of neither arm's path
            # and lines the two objects up. The widest clearance on the row
            # wins; off the row is the last resort.
            destination = None
            off_row = None
            for margin in (*HANDOFF_CLEARANCE_STEPS_M, default_margin):
                try:
                    found = free_regions.estimate(
                        self.observation, None, footprint, max(default_margin, margin),
                        anchor_xy_m=anchor_xy, **self._arm_shadow_avoidance(), **reach,
                    )
                except GroundingError as exc:
                    if exc.code is not FailureCode.NO_FREE_REGION:
                        raise
                    continue
                if margin < HANDOFF_CLEARANCE_M:
                    found.diagnostics["handoff_clearance_relaxed"] = margin
                if abs(float(found.center_m[1]) - float(anchor_xy[1])) <= HANDOFF_ROW_BAND_M:
                    destination = found
                    break
                if off_row is None:
                    off_row = found
            if destination is None and off_row is not None:
                destination = off_row
                destination.diagnostics["handoff_off_row"] = True
            if destination is None:
                destination = free_regions.estimate(
                    self.observation, None, footprint, default_margin,
                    anchor_xy_m=anchor_xy, **self._arm_shadow_avoidance(),
                )
                destination.diagnostics["handoff_clearance_relaxed"] = default_margin
                destination.diagnostics["handoff_reach_relaxed"] = True
            height = float(abs(np.asarray(held.grounding.extents, dtype=float)[2]))
            self._handoff_world_m = np.asarray(destination.center_m, dtype=float) + np.array(
                [0.0, 0.0, 0.6 * height]
            )
            self._handoff_object = held.grounding
            self._support_z_m = float(destination.center_m[2])
            return destination
        try:
            destination = self.destination_grounder.ground(
                self.observation, request.target, role, footprint
            )
            traced = self._trace_elevated_destination(request, destination, footprint)
            if traced is not None:
                return traced
            return self._anchor_flat_destination(request, destination, footprint)
        except GroundingError as exc:
            # Under the point interface the planner points at *where* the held
            # object should go.  A pointed-at object smaller than the held one
            # (a lid over a block) is a part target, not a too-small surface.
            if (
                self.protocol.points
                and role is TargetRole.SURFACE
                and exc.code is FailureCode.DESTINATION_TOO_SMALL
            ):
                part = self.destination_grounder.ground(
                    self.observation, request.target, TargetRole.PART, footprint
                )
                enclosing = self._enclosing_destination(held, part, footprint)
                if enclosing is not None:
                    return enclosing
                anchor = self._world_for_pixel(request.target.point) if request.target.point is not None else None
                origin = self._origin_at(np.asarray(anchor[:2], dtype=float)) if anchor is not None else None
                if origin is not None:
                    origin_xy = np.asarray(origin["position_m"], dtype=float)[:2]
                    # The pointed spot is where an object stood, but the
                    # segment there is something else (lids went back
                    # 2-6 cm from where they stood, to the centre of a
                    # shadow patch): the vacated origin is the destination,
                    # held to the strict put-back bound.
                    center = np.array([origin_xy[0], origin_xy[1], float(part.center_m[2])])
                    half = 0.5 * np.abs(np.asarray(footprint, dtype=float).reshape(-1)[:2])
                    # the origin held this object, so its support covers the
                    # footprint whatever the narrower segment there showed
                    held_bounds = np.vstack((center[:2] - half - 0.01, center[:2] + half + 0.01))
                    segment_bounds = np.asarray(part.support_bounds_xy_m, dtype=float)
                    support = np.vstack(
                        (np.minimum(segment_bounds[0], held_bounds[0]), np.maximum(segment_bounds[1], held_bounds[1]))
                    )
                    return replace(
                        part,
                        role=TargetRole.REGION,
                        center_m=center,
                        support_bounds_xy_m=support,
                        footprint_bounds_xy_m=np.vstack((center[:2] - half, center[:2] + half)),
                        diagnostics={
                            **part.diagnostics,
                            "origin_matched": origin.get("decision"),
                            "origin_restored": origin.get("decision"),
                            "restored_from_part_center_m": [float(v) for v in part.center_m],
                        },
                    )
                return self._centred_between_walls(part)
            # A pointed-at spot on bare support surface is a free region
            # around that spot, not a missing object.  A table-level patch
            # whose noisy depth gave it a sideways normal (a shadow, a few
            # dozen pixels) is the same case.
            if (
                self.protocol.points
                and request.target.point is not None
                and (
                    exc.code is FailureCode.POINT_OFF_OBJECT
                    or (
                        exc.code is FailureCode.DESTINATION_NOT_FOUND
                        and self._pixel_on_support(request.target.point)
                    )
                )
            ):
                anchor = self._world_for_pixel(request.target.point)
                free_regions = getattr(self.destination_grounder, "free_regions", None)
                if anchor is not None and free_regions is not None:
                    return self._region_at_anchor(anchor[:2], footprint, free_regions)
            if (
                self.protocol.points
                and request.target.point is not None
                and exc.code is FailureCode.DESTINATION_NOT_FOUND
            ):
                # A narrow raised floor (a battery bay with one battery beside
                # it) can show a sideways normal in noisy depth; the planner
                # still pointed at where the object goes.  Take the pointed
                # spot, centred between walls when it lies in a channel.
                spot = self._pointed_spot_destination(request, footprint)
                if spot is not None:
                    return self._spot_centred_between_walls(spot, footprint)
            raise

    def _pointed_spot_destination(
        self, request: SkillRequest, footprint: np.ndarray
    ) -> GroundedDestination | None:
        assert request.target is not None and request.target.point is not None
        anchor = self._world_for_pixel(request.target.point)
        support_z = self._support_height_m()
        if anchor is None or support_z is None:
            return None
        if not 0.0 <= float(anchor[2]) - support_z <= POINTED_SPOT_MAX_RISE_M:
            return None
        half = 0.5 * np.abs(np.asarray(footprint, dtype=float).reshape(-1)[:2])
        center = np.asarray(anchor, dtype=float)
        bounds = np.vstack((center[:2] - half, center[:2] + half))
        return GroundedDestination(
            role=TargetRole.SURFACE,
            center_m=center,
            normal=np.array([0.0, 0.0, 1.0]),
            tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            extents_m=2.0 * half,
            footprint_bounds_xy_m=bounds,
            support_bounds_xy_m=bounds,
            source_camera=self.grounding_camera,
            uncertainty_m=0.005,
            diagnostics={"pointed_spot_on_surface": True, "from_unsupported_segment": True},
        )

    def _pixel_on_object_near(
        self,
        pixel: tuple[int, int] | None,
        radius_px: int = 12,
        step_px: int = 4,
        exclude_px: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        """The pixel itself if its depth rises above the table, else the nearest
        pixel within ``radius_px`` that does; None when nothing stands there.

        A set-down object's projected centre can miss a narrow part of it by
        a few pixels; the depth image says where the object actually is.
        """

        if pixel is None:
            return None
        support_z = self._support_height_m()
        if support_z is None:
            return pixel

        def height(candidate: tuple[int, int]) -> float | None:
            seen = self._world_for_pixel(candidate)
            return None if seen is None else float(seen[2]) - support_z

        excluded = [tuple(int(v) for v in item) for item in (exclude_px or [])]

        def near_excluded(candidate: tuple[int, int]) -> bool:
            return any(
                abs(candidate[0] - row) <= HANDOFF_EXCLUDE_PX and abs(candidate[1] - col) <= HANDOFF_EXCLUDE_PX
                for row, col in excluded
            )

        centre = height(pixel)
        if centre is not None and centre > OBJECT_MIN_HEIGHT_M and not near_excluded(tuple(pixel)):
            return pixel
        best, best_distance = None, None
        for drow in range(-radius_px, radius_px + 1, step_px):
            for dcol in range(-radius_px, radius_px + 1, step_px):
                candidate = (int(pixel[0]) + drow, int(pixel[1]) + dcol)
                if near_excluded(candidate):
                    continue
                value = height(candidate)
                if value is None or value <= OBJECT_MIN_HEIGHT_M or value > OCCLUDER_MIN_HEIGHT_M:
                    continue
                distance = abs(drow) + abs(dcol)
                if best_distance is None or distance < best_distance:
                    best, best_distance = candidate, distance
        return best

    def _write_handoff_regrasp_diagnostics(
        self, projected: tuple[int, int] | None, chosen: tuple[int, int] | None
    ) -> None:
        """Keep the view and the depth heights a regrasp chose from (diagnostic)."""

        if self.observation is None:
            return
        directory = self.episode_dir / "decisions" / f"{self.decision:04d}"
        index = self._attempts + 1
        support_z = self._support_height_m()
        heights = {}
        if projected is not None and support_z is not None:
            for drow in range(-24, 25, 8):
                for dcol in range(-24, 25, 8):
                    candidate = (int(projected[0]) + drow, int(projected[1]) + dcol)
                    seen = self._world_for_pixel(candidate)
                    heights[f"{candidate[0]},{candidate[1]}"] = (
                        None if seen is None else round(float(seen[2]) - support_z, 3)
                    )
        try:
            directory.mkdir(parents=True, exist_ok=True)
            view = self.observation.views.get(self.grounding_camera)
            if view is not None:
                _write_rgb(directory / f"handoff_regrasp_{index:02d}.png", np.asarray(view))
            _atomic_json(
                directory / f"handoff_regrasp_{index:02d}.json",
                _jsonable(
                    {
                        "projected": None if projected is None else list(projected),
                        "chosen": None if chosen is None else list(chosen),
                        "handoff_world_m": None if self._handoff_world_m is None else self._handoff_world_m.tolist(),
                        "support_z_m": support_z,
                        "heights_above_support_m": heights,
                        "arm_positions": {
                            arm.value: self._arm_position(arm) for arm in (ArmName.LEFT, ArmName.RIGHT)
                        },
                    }
                ),
            )
        except (OSError, TypeError, ValueError):
            pass

    def _arm_position(self, arm: ArmName) -> list[float] | None:
        assert self.observation is not None
        state = self.observation.state.get(arm.value) if isinstance(self.observation.state, dict) else None
        pose = None if not isinstance(state, dict) else state.get("ee_pose")
        return None if pose is None else [float(v) for v in np.asarray(pose, dtype=float)[:3]]

    def _locate_handoff_object(self, projected: tuple[int, int] | None) -> tuple[int, int] | None:
        """Pixel of the handed-over object near where it was set down.

        The nearest thing rising above the table is tried first; a failed
        regrasp can push the object aside, so the search widens, and every
        candidate is grounded and compared with the object that was carried:
        a neighbour of another size or heading is not it.  Falls back to the
        projection itself when nothing is seen, for the grounding to judge.
        """

        if projected is None:
            return None
        reference = self._handoff_object
        tried: list[tuple[int, int]] = []
        for radius in (24, 48):
            candidate = self._pixel_on_object_near(projected, radius_px=radius, exclude_px=tried)
            while candidate is not None:
                tried.append(candidate)
                if reference is None or self._matches_handoff_object(candidate, reference):
                    return candidate
                candidate = self._pixel_on_object_near(projected, radius_px=radius, exclude_px=tried)
        return projected

    def _matches_handoff_object(self, pixel: tuple[int, int], reference: GroundedTarget) -> bool:
        assert self.observation is not None
        try:
            grounded = ground_target(
                self.observation, SemanticTarget("", point=pixel), self.grounder, self.grounding_camera
            )
        except GroundingError:
            return False
        found = np.sort(np.abs(np.asarray(grounded.extents, dtype=float)[:2]))
        expected = np.sort(np.abs(np.asarray(reference.extents, dtype=float)[:2]))
        if np.any(expected <= 1e-6):
            return True
        if np.any(np.abs(found - expected) > HANDOFF_MATCH_EXTENT_FRACTION * expected + 0.01):
            return False
        if grounded.heading_rad is not None and reference.heading_rad is not None:
            delta = abs(yaw_delta_rad(float(reference.heading_rad), float(grounded.heading_rad)))
            if delta > HANDOFF_MATCH_HEADING_RAD:
                return False
        return True

    def _pixel_on_support(self, pixel: tuple[int, int]) -> bool:
        """Whether the pixel's depth lies at table level."""

        support_z = self._support_height_m()
        seen = self._world_for_pixel(pixel)
        if support_z is None or seen is None:
            return False
        return abs(float(seen[2]) - support_z) <= SUPPORT_LEVEL_BAND_M

    def _trace_elevated_destination(
        self, request: SkillRequest, destination: GroundedDestination, footprint: np.ndarray
    ) -> GroundedDestination | None:
        """A grounded destination far above the table is an arm in the way.

        The depth under the pointed pixel can be missing on the arm's dark
        surface, so the pre-grounding occlusion check does not always fire;
        the grounded segment's own height catches the rest.
        """

        if not self.protocol.points or request.target is None or request.target.point is None:
            return None
        support_z = self._support_height_m()
        if support_z is None:
            return None
        if float(destination.center_m[2]) - support_z <= OCCLUDER_MIN_HEIGHT_M:
            return None
        anchor = self._ray_to_support(request.target.point, support_z)
        free_regions = getattr(self.destination_grounder, "free_regions", None)
        if anchor is None or free_regions is None:
            return None
        traced = self._region_at_anchor(anchor, footprint, free_regions)
        traced.diagnostics["occluded_pixel"] = list(request.target.point)
        traced.diagnostics["occluder_center_m"] = [float(v) for v in destination.center_m]
        return traced

    def _centred_between_walls(self, part: GroundedDestination) -> GroundedDestination:
        """Centre a narrow channel destination between the walls beside it.

        The visible floor of a slot channel is biased by the walls that hide
        part of it from the head camera (5-7 mm outward for a battery bay),
        enough for a cylinder released over it to land on the wall and roll
        out.  The walls themselves are what the object must sit between: take
        the nearest raised points on each side across the channel and centre
        on the gap.
        """

        assert self.observation is not None
        extents = np.abs(np.asarray(part.extents_m, dtype=float))
        if extents.shape[0] < 2 or extents[0] <= 1e-6 or extents[1] <= 1e-6:
            return part
        long_axis = 1 if extents[1] >= extents[0] else 0
        across = 1 - long_axis
        if extents[long_axis] < 2.0 * extents[across]:
            return part  # not a channel
        camera = part.source_camera
        calibration = self.observation.camera.get(camera)
        depth = self.observation.depth.get(camera)
        if not isinstance(calibration, dict) or depth is None:
            return part
        try:
            cloud = lift_depth_to_world(
                depth, calibration["intrinsics"], calibration["extrinsics"],
                mask=np.ones(np.asarray(depth).shape[:2], dtype=bool),
                depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
                extrinsics_convention=str(calibration.get("extrinsics_convention", "world_to_camera")),
            )
        except (KeyError, ValueError):
            return part
        cloud = np.asarray(cloud, dtype=float)
        center = np.asarray(part.center_m, dtype=float)
        floor_z = float(center[2])
        along = np.abs(cloud[:, long_axis] - center[long_axis]) <= 0.4 * extents[long_axis]
        near = np.abs(cloud[:, across] - center[across]) <= WALL_SEARCH_M
        walls = cloud[along & near & (cloud[:, 2] > floor_z + WALL_MIN_HEIGHT_M) & (cloud[:, 2] < floor_z + 0.06)]
        if len(walls) < 10:
            return part
        offsets = walls[:, across] - center[across]
        lower, upper = offsets[offsets < -0.002], offsets[offsets > 0.002]
        if len(lower) < 3 or len(upper) < 3:
            return part
        inner_low, inner_high = float(np.quantile(lower, 0.9)), float(np.quantile(upper, 0.1))
        if not 0.008 <= inner_high - inner_low <= 0.08:
            return part
        shift = 0.5 * (inner_low + inner_high)
        if abs(shift) > MAX_WALL_RECENTRE_M:
            return part
        moved = center.copy()
        moved[across] += shift
        delta = np.zeros(2)
        delta[across] = shift
        return replace(
            part,
            center_m=moved,
            footprint_bounds_xy_m=np.asarray(part.footprint_bounds_xy_m, dtype=float) + delta,
            diagnostics={**part.diagnostics, "recentred_between_walls_m": float(shift)},
        )

    def _spot_centred_between_walls(
        self, spot: GroundedDestination, footprint: np.ndarray
    ) -> GroundedDestination:
        """Re-centre a pointed spot between channel walls, if it lies in one.

        The spot carries the merged surface's extents; the held object's
        footprint is the channel's shape, tried along either table axis.
        """

        sides = np.sort(np.abs(np.asarray(footprint, dtype=float).reshape(-1)[:2]))
        for shape in ((sides[0], sides[1]), (sides[1], sides[0])):
            trial = replace(spot, extents_m=np.array(shape, dtype=float))
            centred = self._centred_between_walls(trial)
            if "recentred_between_walls_m" in centred.diagnostics:
                return replace(centred, extents_m=spot.extents_m)
        return spot

    def _enclosing_destination(
        self, held: TargetTrack, part: GroundedDestination, footprint: np.ndarray
    ) -> GroundedDestination | None:
        """A held object wider and taller than the pointed-at one goes over it.

        A lid pointed at a block covers the block: its rim comes down on the
        table around it, so the destination is the table at the block's centre,
        not the block's top.  Anything that would not clear the object -- not
        wider on both axes, or not taller -- stays a part placement on top.
        """

        held_extents = np.abs(np.asarray(held.grounding.extents, dtype=float))
        part_extents = np.abs(np.asarray(part.extents_m, dtype=float))
        part_height = float(part.diagnostics.get("vertical_extent_m") or 0.0)
        if np.any(np.sort(held_extents[:2]) < np.sort(part_extents[:2]) + ENCLOSE_MARGIN_M):
            return None
        if float(held_extents[2]) < part_height + ENCLOSE_MARGIN_M:
            return None
        support_z = self._support_height_m()
        if support_z is None:
            support_z = float(part.center_m[2]) - part_height
        center = np.array([float(part.center_m[0]), float(part.center_m[1]), support_z])
        half = 0.5 * np.asarray(footprint, dtype=float)
        bounds = np.vstack((center[:2] - half, center[:2] + half))
        return replace(
            part,
            role=TargetRole.REGION,
            center_m=center,
            normal=np.array([0.0, 0.0, 1.0]),
            extents_m=np.asarray(footprint, dtype=float),
            footprint_bounds_xy_m=bounds,
            # the table around the enclosed object carries the rim
            support_bounds_xy_m=np.vstack((bounds[0] - ENCLOSE_MARGIN_M, bounds[1] + ENCLOSE_MARGIN_M)),
            diagnostics={**part.diagnostics, "enclosing": True, "enclosed_center_m": [float(v) for v in part.center_m]},
        )

    def _support_height_m(self) -> float | None:
        if self._support_z_m is not None:
            return self._support_z_m
        bottoms = []
        for origin in self._origins:
            if origin.get("bottom_z") is not None:
                bottoms.append(float(origin["bottom_z"]))
                continue
            position = np.asarray(origin.get("position_m", []), dtype=float)
            extents = np.asarray(origin.get("extents_m", []), dtype=float)
            if position.shape[0] >= 3 and extents.shape[0] >= 3:
                bottoms.append(float(position[2]) - 0.5 * float(abs(extents[2])))
        return min(bottoms) if bottoms else None

    def _occluded_table_point(self, request: SkillRequest) -> np.ndarray | None:
        """Table xy under a pointed pixel when something tall covers it, else None."""

        if not self.protocol.points or request.target is None or request.target.point is None:
            return None
        support_z = self._support_height_m()
        if support_z is None:
            return None
        seen = self._world_for_pixel(request.target.point)
        if seen is None or float(seen[2]) - support_z <= OCCLUDER_MIN_HEIGHT_M:
            return None
        return self._ray_to_support(request.target.point, support_z)

    def _ray_to_support(self, pixel: tuple[int, int], support_z: float) -> np.ndarray | None:
        """Intersect the camera ray through ``pixel`` with the plane z = support_z."""

        assert self.observation is not None
        camera = self.grounding_camera
        calibration = self.observation.camera.get(camera)
        depth = self.observation.depth.get(camera)
        if not isinstance(calibration, dict) or depth is None:
            return None
        shape = np.asarray(depth).shape[:2]
        row, col = int(pixel[0]), int(pixel[1])
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            return None
        scale = float(calibration.get("depth_scale_m", 0.001))
        points = []
        for metres in (0.5, 1.0):
            synthetic = np.zeros(shape, dtype=float)
            synthetic[row, col] = metres / scale
            mask = np.zeros(shape, dtype=bool)
            mask[row, col] = True
            try:
                lifted = lift_depth_to_world(
                    synthetic,
                    calibration["intrinsics"],
                    calibration["extrinsics"],
                    mask=mask,
                    depth_scale_m=scale,
                    extrinsics_convention=str(
                        calibration.get("extrinsics_convention", "world_to_camera")
                    ),
                )
            except (KeyError, ValueError):
                return None
            if len(lifted) == 0:
                return None
            points.append(np.asarray(lifted[0], dtype=float))
        near, far = points
        direction = far - near
        if abs(float(direction[2])) < 1e-9:
            return None
        t = (support_z - float(near[2])) / float(direction[2])
        hit = near + t * direction
        return np.array([float(hit[0]), float(hit[1])])

    def _region_at_anchor(
        self, anchor_xy: np.ndarray, footprint: np.ndarray, free_regions: Any
    ) -> GroundedDestination:
        """Free patch nearest a pointed spot; a vacated origin is restored exactly.

        When the pixel falls where a grasped object used to lie, the planner
        means "where that object was", and the recorded origin is a better
        centre than the free-region estimator's nearest candidate, which can
        drift several centimetres away from a neighbour's clearance.
        """

        assert self.destination_grounder is not None
        margin = float(getattr(self.destination_grounder, "free_region_margin_m", 0.005))
        origin = self._origin_at(np.asarray(anchor_xy, dtype=float))
        target_xy = (
            np.asarray(anchor_xy, dtype=float)[:2]
            if origin is None
            else np.asarray(origin["position_m"], dtype=float)[:2]
        )
        # Only patches the holding arm reaches: the nearest patch that fits a
        # 12 cm T-block once lay 16 cm from the pointed spot, past the arm.
        rest = self._arm_rest_positions.get(getattr(self, "_placing_arm", None))
        reach = (
            {"reach_xy_m": [np.asarray(rest, dtype=float)[:2].tolist()], "reach_radius_m": self.arm_reach_m}
            if rest is not None and self.arm_reach_m is not None
            else {}
        )
        try:
            destination = free_regions.estimate(
                self.observation, None, footprint, margin, anchor_xy_m=target_xy,
                **self._arm_shadow_avoidance(), **reach,
            )
        except GroundingError as exc:
            if exc.code is not FailureCode.NO_FREE_REGION or not reach:
                raise
            destination = free_regions.estimate(
                self.observation, None, footprint, margin, anchor_xy_m=target_xy,
                **self._arm_shadow_avoidance(),
            )
        self._support_z_m = float(destination.center_m[2])
        if origin is None:
            return destination
        # The place is a put-back whether or not the centre needs overriding:
        # precision is judged strictly there.
        destination.diagnostics["origin_matched"] = origin.get("decision")
        offset = float(np.linalg.norm(np.asarray(destination.center_m[:2]) - target_xy))
        if offset <= ORIGIN_RESTORE_TOLERANCE_M:
            return destination
        center = np.array([target_xy[0], target_xy[1], float(destination.center_m[2])])
        half = 0.5 * np.asarray(destination.extents_m, dtype=float)
        return replace(
            destination,
            center_m=center,
            footprint_bounds_xy_m=np.vstack((center[:2] - half, center[:2] + half)),
            diagnostics={
                **destination.diagnostics,
                "origin_restored": origin.get("decision"),
                "estimator_center_m": [float(v) for v in destination.center_m],
                "estimator_offset_m": offset,
            },
        )

    def _anchor_flat_destination(
        self,
        request: SkillRequest,
        destination: GroundedDestination,
        footprint: np.ndarray,
    ) -> GroundedDestination:
        """Keep a pointed-at flat patch only where the planner pointed.

        A mat is a flat segment whose centre is where the planner pointed; a
        shadow, a texture patch or the table is a flat segment whose centroid
        can be anywhere.  When the segment has no height and its centre is
        not where the pixel lands on the support, the pixel is the
        destination and the free-region estimator builds it there.
        """

        assert self.destination_grounder is not None
        assert request.target is not None
        if not self.protocol.points or request.target.point is None:
            return destination
        if destination.role is TargetRole.SURFACE:
            if float(np.max(np.abs(np.asarray(destination.extents_m, dtype=float)))) > LARGE_SURFACE_M:
                return self._pointed_spot_on_surface(request, destination, footprint)
            relief = destination.diagnostics.get("vertical_extent_m")
            if relief is not None and float(relief) > COMPOSITE_SURFACE_RELIEF_M:
                # Not one plane: a tray merged with the dashboard behind it
                # (7 cm of relief) put a battery's place 6 cm from the empty
                # bay that was pointed at, and a whole battery tray (2 cm of
                # relief) put one between its two bays.  The pointed spot is
                # the place, centred between walls when it is a channel.
                spot = self._pointed_spot_on_surface(request, destination, footprint, clamp=False)
                return self._spot_centred_between_walls(spot, footprint)
        height = destination.diagnostics.get("vertical_extent_m")
        if height is None or float(height) > FLAT_DESTINATION_MAX_HEIGHT_M:
            return destination
        anchor = self._world_for_pixel(request.target.point)
        free_regions = getattr(self.destination_grounder, "free_regions", None)
        if anchor is None or free_regions is None:
            return destination
        offset = float(np.linalg.norm(anchor[:2] - np.asarray(destination.center_m[:2])))
        if offset <= FLAT_DESTINATION_MAX_CENTER_OFFSET_M:
            return destination
        anchored = self._region_at_anchor(anchor[:2], footprint, free_regions)
        anchored.diagnostics["reanchored_from_center_m"] = [
            float(value) for value in destination.center_m
        ]
        anchored.diagnostics["reanchored_offset_m"] = offset
        return anchored

    def _pointed_spot_on_surface(
        self,
        request: SkillRequest,
        destination: GroundedDestination,
        footprint: np.ndarray,
        clamp: bool = True,
    ) -> GroundedDestination:
        """Move a large surface's place point to where the planner pointed.

        Its centre can lie a hand's width from the pointed spot (a 26 cm
        segment put a block 8 cm off the row of blocks_ranking_try).  The
        spot is kept inside the surface by half the held footprint.
        """

        assert request.target is not None and request.target.point is not None
        anchor = self._world_for_pixel(request.target.point)
        if anchor is None:
            return destination
        bounds = np.asarray(destination.support_bounds_xy_m, dtype=float)
        half = 0.5 * np.abs(np.asarray(footprint, dtype=float).reshape(-1)[:2])
        low, high = bounds[0] + half, bounds[1] - half
        centre = np.asarray(destination.center_m, dtype=float).copy()
        if clamp:
            xy = np.where(low <= high, np.clip(anchor[:2], low, high), 0.5 * (bounds[0] + bounds[1]))
        else:
            xy = np.asarray(anchor[:2], dtype=float)
        # A pointed spot where an object used to stand means that spot: the
        # pixel is only good to a centimetre or so, and blocks restored 1.4 cm
        # outward broke blocks_ranking_try's 13 cm spacing.
        origin = self._origin_at(np.asarray(anchor[:2], dtype=float))
        origin_diagnostics = {}
        if origin is not None:
            xy = np.asarray(origin["position_m"], dtype=float)[:2]
            origin_diagnostics = {
                "origin_matched": origin.get("decision"),
                "origin_restored": origin.get("decision"),
            }
        shift = xy - centre[:2]
        moved = float(np.linalg.norm(shift))
        centre[:2] = xy
        return replace(
            destination,
            center_m=centre,
            footprint_bounds_xy_m=np.asarray(destination.footprint_bounds_xy_m, dtype=float) + shift,
            diagnostics={
                **destination.diagnostics,
                "pointed_spot_on_surface": True,
                "moved_from_center_m": moved,
                **origin_diagnostics,
            },
        )

    def _arm_shadow_avoidance(self) -> dict[str, Any]:
        """Keyword arguments keeping free regions out of the arms' shadows.

        An object set down within ARM_SHADOW_RADIUS_M of an arm's rest
        position disappears behind that arm in the head camera once the arm
        returns; the planner then cannot find it again.
        """

        rests = [
            np.asarray(position, dtype=float)[:2].tolist()
            for arm, position in self._arm_rest_positions.items()
            if arm in (ArmName.LEFT, ArmName.RIGHT) and position is not None
        ]
        if not rests:
            return {}
        return {"avoid_xy_m": rests, "avoid_radius_m": ARM_SHADOW_RADIUS_M}

    def _origin_at(self, world_xy: np.ndarray) -> dict[str, Any] | None:
        """The nearest recorded origin whose footprint covers ``world_xy``.

        Harness-internal origins (hand-over set-downs) never match, and the
        footprint is capped: a 12 cm T-block's half length plus the margin
        once claimed a spot 7 cm away.
        """

        best, best_distance = None, None
        for origin in self._origins:
            if origin.get("internal"):
                continue
            position = np.asarray(origin.get("position_m", []), dtype=float)
            extents = np.asarray(origin.get("extents_m", []), dtype=float)
            if position.shape[0] < 2 or extents.shape[0] < 2:
                continue
            half = min(0.5 * float(np.max(np.abs(extents[:2]))), ORIGIN_MATCH_MAX_HALF_M)
            distance = float(np.linalg.norm(position[:2] - world_xy[:2]))
            if distance <= half + ORIGIN_MATCH_MARGIN_M and (
                best_distance is None or distance < best_distance
            ):
                best, best_distance = origin, distance
        return best

    def _prepare_rotate(
        self, request: SkillRequest, directory: Path
    ) -> tuple[SkillRequest, TargetTrack] | SkillResult:
        """Resolve a rotate request into the held track and a yaw delta.

        The reference orientation comes from ``degrees`` (a plain turn), from
        the recorded origin under the pointed pixel (the way the object that
        was picked up there lay) or, failing that, from the object grounded
        under the pixel now.  Headings are directed, so a T-block turned by
        180 degrees is not a match.
        """

        assert self.observation is not None
        held_arms = [
            arm for arm, track in self.active_tracks.items() if track is not None
        ]
        if len(held_arms) != 1:
            return SkillResult(
                status=SkillStatus.FAILED,
                skill=request.skill,
                arm=request.arm,
                failure_code=FailureCode.INVALID_REQUEST,
                message=(
                    "rotate needs exactly one held object; "
                    f"{len(held_arms)} arms hold something"
                ),
            )
        arm = held_arms[0]
        held = self.active_tracks[arm]
        diagnostics: dict[str, Any] = {
            "arm": arm.value,
            "held_heading_rad": held.grounding.heading_rad,
        }
        degrees = request.parameters.get("degrees")
        reference: float | None = None
        if degrees is not None:
            delta = float(np.deg2rad(float(degrees)))
            diagnostics["reference"] = "degrees"
        else:
            assert request.target is not None and request.target.point is not None
            anchor = self._world_for_pixel(request.target.point)
            origin = None if anchor is None else self._origin_at(anchor)
            if origin is not None:
                reference = origin.get("heading_rad")
                diagnostics["reference"] = "origin"
                diagnostics["origin"] = origin
                if reference is None:
                    return self._rotate_failure(
                        request, arm, directory, diagnostics,
                        FailureCode.POINT_OFF_OBJECT,
                        "the object that lay there has no distinguishable orientation",
                    )
            else:
                try:
                    grounded = ground_target(
                        self.observation,
                        request.target,
                        self.grounder,
                        self.grounding_camera,
                    )
                except GroundingError as exc:
                    diagnostics["grounding_error"] = {"code": exc.code.value, "message": str(exc)}
                    return self._rotate_failure(
                        request, arm, directory, diagnostics, exc.code, str(exc)
                    )
                reference = grounded.heading_rad
                diagnostics["reference"] = "current"
                diagnostics["reference_target"] = _jsonable(asdict(grounded))
                if reference is None:
                    # An undirected but elongated reference (a slot's channel)
                    # still names an axis: line the held object's long axis up
                    # with it the short way round.
                    ref_axis = self._axis_yaw(grounded)
                    held_axis = self._axis_yaw(held.grounding)
                    if ref_axis is None or held_axis is None:
                        return self._rotate_failure(
                            request, arm, directory, diagnostics,
                            FailureCode.POINT_OFF_OBJECT,
                            "the object under the point has no distinguishable orientation",
                        )
                    delta = symmetric_yaw_delta_rad(held_axis, ref_axis)
                    diagnostics["reference"] = "current_axis"
                    diagnostics["reference_heading_rad"] = ref_axis
                    diagnostics["held_axis_rad"] = held_axis
                    diagnostics["yaw_delta_rad"] = delta
                    _atomic_json(directory / "rotate.json", _jsonable(diagnostics))
                    parameters = dict(request.parameters)
                    parameters["yaw_delta_rad"] = float(delta)
                    return replace(request, arm=arm, parameters=parameters), held
            if held.grounding.heading_rad is None:
                return self._rotate_failure(
                    request, arm, directory, diagnostics,
                    FailureCode.INVALID_REQUEST,
                    "the held object has no distinguishable orientation",
                )
            delta = yaw_delta_rad(float(reference), float(held.grounding.heading_rad))
        diagnostics["reference_heading_rad"] = reference
        diagnostics["yaw_delta_rad"] = delta
        _atomic_json(directory / "rotate.json", _jsonable(diagnostics))
        parameters = dict(request.parameters)
        parameters["yaw_delta_rad"] = float(delta)
        if held.grounding.heading_rad is not None:
            parameters["heading_rad"] = float(
                (held.grounding.heading_rad + delta + np.pi) % (2 * np.pi) - np.pi
            )
        return replace(request, arm=arm, parameters=parameters), held

    @staticmethod
    def _axis_yaw(target: GroundedTarget) -> float | None:
        """Yaw of an elongated object's long axis (period pi), or None."""

        if getattr(target, "axis_yaw_rad", None) is not None:
            return float(target.axis_yaw_rad)
        extents = np.sort(np.abs(np.asarray(target.extents, dtype=float)[:2]))
        if extents[0] <= 1e-6 or extents[1] / extents[0] < AXIS_MIN_RATIO:
            return None
        axis = np.asarray(target.principal_axes, dtype=float)[0]
        if np.linalg.norm(axis[:2]) < 0.5:
            return None
        return float(np.arctan2(axis[1], axis[0]))

    def _rotate_failure(
        self,
        request: SkillRequest,
        arm: ArmName,
        directory: Path,
        diagnostics: dict[str, Any],
        code: FailureCode,
        message: str,
    ) -> SkillResult:
        diagnostics["failure_code"] = code.value
        diagnostics["message"] = message
        _atomic_json(directory / "rotate.json", _jsonable(diagnostics))
        return SkillResult(
            status=SkillStatus.FAILED,
            skill=request.skill,
            arm=arm,
            failure_code=code,
            message=message,
        )

    def _destination_targets_match(
        self,
        cached_target: SemanticTarget,
        cached_destination: GroundedDestination,
        requested: SemanticTarget,
    ) -> bool:
        if requested.point is None or cached_target.point is None:
            return self._semantic_targets_match(cached_target, requested)
        bbox = cached_destination.diagnostics.get("mask_bbox_xyxy")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return tuple(requested.point) == tuple(cached_target.point)
        x1, y1, x2, y2 = (int(value) for value in bbox)
        row, col = int(requested.point[0]), int(requested.point[1])
        margin = 2
        return (x1 - margin) <= col <= (x2 + margin) and (y1 - margin) <= row <= (y2 + margin)

    def _handle_refinement_request(
        self,
        interaction: PrecontactRefinementRequest,
    ) -> ActionChunk | SkillResult:
        assert self.observation is not None
        assert self._machine is not None
        directory = (
            self.episode_dir
            / "decisions"
            / f"{self.decision:04d}"
            / "refinement"
        )
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(
            directory / "request.json",
            {
                "purpose": interaction.purpose.value,
                "track": (
                    None if interaction.track is None else interaction.track.to_dict()
                ),
                "destination": (
                    _jsonable(asdict(interaction.target))
                    if isinstance(interaction.target, GroundedDestination)
                    else None
                ),
                "arm": interaction.arm.value,
                "active_wrist_camera": interaction.active_wrist_camera,
                "observation_id": interaction.observation_id,
                "observation_version": interaction.observation_version,
                "allow_view_alignment": interaction.allow_view_alignment,
            },
        )

        def apply(feedback: PrecontactRefinementFeedback) -> ActionChunk | SkillResult:
            method = getattr(self._machine, "apply_precontact_refinement", None)
            if not callable(method):
                method = getattr(self._machine, "apply_pregrasp_refinement", None)
            if not callable(method):
                return SkillResult(
                    status=SkillStatus.FAILED,
                    skill=self._request.skill,
                    arm=interaction.arm,
                    failure_code=FailureCode.INVALID_REQUEST,
                    message="skill machine cannot accept pregrasp refinement",
                )
            output = method(feedback, self.observation)
            self._capture_active_track()
            return output

        if not self._refinement_enabled:
            return apply(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(
                        False, None, True, "wrist refinement is not configured"
                    ),
                    failure_code=FailureCode.INVALID_REQUEST,
                    message="wrist refinement is not configured",
                )
            )

        if interaction.allow_view_alignment:
            align = getattr(self.wrist_refiner, "alignment", None)
            if callable(align):
                try:
                    alignment = align(
                        self.observation,
                        interaction.target,
                        interaction.arm,
                    )
                except GroundingError:
                    alignment = None
                if alignment is not None:
                    method = getattr(
                        self._machine, "apply_precontact_alignment", None
                    )
                    if (
                        not callable(method)
                        and interaction.purpose is RefinementPurpose.GRASP
                    ):
                        method = getattr(
                            self._machine, "apply_pregrasp_alignment", None
                        )
                    if not callable(method):
                        return apply(
                            PrecontactRefinementFeedback(
                                purpose=interaction.purpose,
                                failure_code=FailureCode.INVALID_REQUEST,
                                message="skill machine cannot align the wrist view",
                            )
                        )
                    _atomic_json(
                        directory / "alignment.json",
                        {
                            "camera": alignment.camera,
                            "translation_m": alignment.translation_m,
                            "projected_center_px": alignment.projected_center_px,
                            "desired_center_px": alignment.desired_center_px,
                        },
                    )
                    output = method(alignment.translation_m, self.observation)
                    self._capture_active_track()
                    return output

        if interaction.purpose is not RefinementPurpose.GRASP:
            wrist = self.observation.views.get(interaction.active_wrist_camera)
            head = self.observation.views.get("head")
            if wrist is None:
                return apply(
                    PrecontactRefinementFeedback(
                        purpose=interaction.purpose,
                        failure_code=FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                        message="active-wrist RGB is required before contact",
                    )
                )
            if head is not None:
                _write_rgb(directory / "current_head.png", np.asarray(head))
            _write_rgb(
                directory / f"active_{interaction.active_wrist_camera}.png",
                np.asarray(wrist),
            )
            try:
                assert self.wrist_refiner is not None
                refinement = self.wrist_refiner.refine(
                    self.observation,
                    interaction.target,
                    interaction.arm,
                    purpose=interaction.purpose,
                )
            except GroundingError as exc:
                _atomic_json(
                    directory / "correction.json",
                    {
                        "purpose": interaction.purpose.value,
                        "failure_code": exc.code.value,
                        "message": str(exc),
                        "diagnostics": exc.diagnostics,
                    },
                )
                return apply(
                    PrecontactRefinementFeedback(
                        purpose=interaction.purpose,
                        failure_code=exc.code,
                        message=str(exc),
                    )
                )
            _atomic_json(
                directory / "projection.json",
                {
                    "purpose": interaction.purpose.value,
                    "camera": refinement.camera,
                    "roi_bbox_xyxy": refinement.roi_bbox_xyxy,
                    "projected_center_px": refinement.diagnostics.get(
                        "projected_center_px"
                    ),
                },
            )
            mask = np.zeros(np.asarray(wrist).shape[:2], dtype=np.uint8)
            for row, col in refinement.diagnostics.get(
                "selected_mask_pixels_rc", []
            ):
                if 0 <= int(row) < mask.shape[0] and 0 <= int(col) < mask.shape[1]:
                    mask[int(row), int(col)] = 255
            if np.any(mask):
                _write_rgb(directory / "mask.png", np.repeat(mask[..., None], 3, axis=2))
            _atomic_json(
                directory / "geometry.json",
                {
                    "purpose": interaction.purpose.value,
                    "grounded_target": self._grounded_dict(
                        refinement.grounded_target
                    ),
                    "grounded_destination": (
                        None
                        if refinement.grounded_destination is None
                        else _jsonable(asdict(refinement.grounded_destination))
                    ),
                },
            )
            _atomic_json(
                directory / "correction.json",
                {
                    "purpose": interaction.purpose.value,
                    "translation_m": refinement.translation_m,
                    "yaw_delta_rad": refinement.yaw_delta_rad,
                    "diagnostics": refinement.diagnostics,
                },
            )
            return apply(
                PrecontactRefinementFeedback(
                    purpose=interaction.purpose,
                    refinement=refinement,
                )
            )

        refinement_track = interaction.track
        if not interaction.allow_view_alignment:
            try:
                rebased_grounding = ground_target(
                    self.observation,
                    interaction.track.semantic_target,
                    self.grounder,
                    camera=interaction.active_wrist_camera,
                    reference_world_m=interaction.track.grounding.world_centroid,
                    reference_ambiguity_margin_m=0.0,
                )
                assert self.grounding_quality is not None
                wrist_view = np.asarray(
                    self.observation.views[interaction.active_wrist_camera]
                )
                assess_global_grounding(
                    rebased_grounding,
                    wrist_view.shape,
                    self.grounding_quality,
                )
                translation = (
                    np.asarray(rebased_grounding.world_centroid, dtype=float)
                    - np.asarray(
                        interaction.track.grounding.world_centroid, dtype=float
                    )
                )
                original_yaw = self._grounding_axis_yaw(
                    interaction.track.grounding
                )
                rebased_yaw = self._grounding_axis_yaw(rebased_grounding)
                yaw_delta = (
                    0.0
                    if original_yaw is None or rebased_yaw is None
                    else symmetric_yaw_delta_rad(original_yaw, rebased_yaw)
                )
                config = getattr(
                    self.wrist_refiner,
                    "config",
                    WristRefinementConfig(),
                )
                validate_correction(
                    translation,
                    yaw_delta,
                    config,
                    purpose=RefinementPurpose.GRASP,
                )
            except GroundingError as exc:
                _atomic_json(
                    directory / "rebaseline.json",
                    {
                        "failure_code": exc.code.value,
                        "message": str(exc),
                        "source_camera": interaction.active_wrist_camera,
                        "diagnostics": exc.diagnostics,
                    },
                )
            else:
                diagnostics = dict(interaction.track.diagnostics)
                diagnostics["post_alignment_rebaseline"] = {
                    "source_camera": interaction.active_wrist_camera,
                    "observation_version": int(self.observation.t),
                }
                refinement_track = replace(
                    interaction.track,
                    grounding=rebased_grounding,
                    source_observation_id=self.observation.episode_id,
                    source_observation_version=int(self.observation.t),
                    diagnostics=diagnostics,
                )
                _atomic_json(
                    directory / "rebaseline.json",
                    {
                        "source_camera": interaction.active_wrist_camera,
                        "observation_version": int(self.observation.t),
                        "grounding": self._grounded_dict(rebased_grounding),
                    },
                )

        candidate = None
        if interaction.track.appearance_image_path:
            candidate = _read_rgb(
                self.episode_dir / interaction.track.appearance_image_path
            )
        memory = self.history.read()
        original_memory = (
            None
            if not memory.images
            else np.asarray(memory.images[0], dtype=np.uint8)
        )
        head = self.observation.views.get("head")
        wrist = self.observation.views.get(interaction.active_wrist_camera)
        if candidate is None or head is None or wrist is None:
            return apply(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(
                        False,
                        None,
                        True,
                        "required public confirmation image is unavailable",
                    ),
                    failure_code=FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                    message="candidate, head, and active-wrist images are required",
                )
            )

        if original_memory is not None:
            _write_rgb(directory / "original_memory.png", original_memory)
        _write_rgb(directory / "current_candidate.png", np.asarray(candidate))
        # Keep the legacy artifact name for old analysis scripts. It contains the
        # current grounded candidate, not the original memory observation.
        _write_rgb(directory / "original_target.png", np.asarray(candidate))
        _write_rgb(directory / "current_head.png", np.asarray(head))
        _write_rgb(
            directory / f"active_{interaction.active_wrist_camera}.png",
            np.asarray(wrist),
        )

        proxy = _ArtifactModel(self, directory)
        try:
            assert self.confirmation_policy is not None
            confirmation, response = self.confirmation_policy(
                model=proxy,
                semantic_target=refinement_track.semantic_target,
                original_memory_image=original_memory,
                current_candidate_image=candidate,
                current_head_image=head,
                active_wrist_image=wrist,
                arm=interaction.arm,
                immediate_result=self._immediate_result,
                cache=self.cache,
            )
        except BudgetExceeded as exc:
            return apply(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(
                        False, None, True, "model-call budget exhausted"
                    ),
                    failure_code=FailureCode.BUDGET_EXHAUSTED,
                    message=str(exc),
                )
            )
        except ValueError as exc:
            message = f"confirmation schema retry failed: {exc}"
            _atomic_json(
                directory / "confirmation_error.json",
                {
                    "failure_code": FailureCode.INVALID_REQUEST.value,
                    "message": message,
                },
            )
            return apply(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(False, None, True, message),
                    failure_code=FailureCode.INVALID_REQUEST,
                    message=message,
                )
            )
        _atomic_json(directory / "response.json", asdict(response))
        if not confirmation.target_confirmed or confirmation.reacquire:
            return apply(
                PregraspRefinementFeedback(
                    confirmation=confirmation,
                    failure_code=FailureCode.TARGET_IDENTITY_REJECTED,
                    message=confirmation.reason,
                )
            )

        try:
            assert self.wrist_refiner is not None
            refinement = self.wrist_refiner.refine(
                self.observation,
                refinement_track,
                interaction.arm,
            )
            total_translation = (
                np.asarray(
                    refinement.grounded_target.world_centroid,
                    dtype=float,
                )
                - np.asarray(
                    interaction.track.grounding.world_centroid,
                    dtype=float,
                )
            )
            original_yaw = self._grounding_axis_yaw(
                interaction.track.grounding
            )
            final_yaw = self._grounding_axis_yaw(
                refinement.grounded_target
            )
            total_yaw_delta = (
                0.0
                if original_yaw is None or final_yaw is None
                else symmetric_yaw_delta_rad(original_yaw, final_yaw)
            )
            config = getattr(
                self.wrist_refiner,
                "config",
                WristRefinementConfig(),
            )
            try:
                validate_correction(
                    total_translation,
                    total_yaw_delta,
                    config,
                    purpose=RefinementPurpose.GRASP,
                )
            except GroundingError as exc:
                exc.diagnostics["cumulative_from_original_lock"] = True
                raise
        except GroundingError as exc:
            diagnostics = dict(getattr(exc, "diagnostics", {}) or {})
            if diagnostics.get("roi_bbox_xyxy") is not None:
                _atomic_json(
                    directory / "projection.json",
                    {
                        "camera": diagnostics.get(
                            "camera", interaction.active_wrist_camera
                        ),
                        "roi_bbox_xyxy": diagnostics.get("roi_bbox_xyxy"),
                        "projected_center_px": diagnostics.get(
                            "projected_center_px"
                        ),
                    },
                )
            pixels = diagnostics.get("selected_mask_pixels_rc", [])
            mask = np.zeros(np.asarray(wrist).shape[:2], dtype=np.uint8)
            for pixel in pixels:
                try:
                    row, col = int(pixel[0]), int(pixel[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
                    mask[row, col] = 255
            if np.any(mask):
                _write_rgb(
                    directory / "mask.png",
                    np.repeat(mask[..., None], 3, axis=2),
                )
            _atomic_json(
                directory / "correction.json",
                {
                    "purpose": interaction.purpose.value,
                    "failure_code": exc.code.value,
                    "message": str(exc),
                    "diagnostics": diagnostics,
                },
            )
            return apply(
                PregraspRefinementFeedback(
                    confirmation=confirmation,
                    failure_code=exc.code,
                    message=str(exc),
                )
            )

        _atomic_json(
            directory / "projection.json",
            {
                "camera": refinement.camera,
                "roi_bbox_xyxy": refinement.roi_bbox_xyxy,
                "projected_center_px": refinement.diagnostics.get(
                    "projected_center_px"
                ),
            },
        )
        mask = np.zeros(np.asarray(wrist).shape[:2], dtype=np.uint8)
        for pixel in refinement.diagnostics.get("selected_mask_pixels_rc", []):
            try:
                row, col = int(pixel[0]), int(pixel[1])
            except (TypeError, ValueError, IndexError):
                continue
            if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
                mask[row, col] = 255
        if not np.any(mask):
            x1, y1, x2, y2 = refinement.grounded_target.mask_bbox_xyxy
            mask[max(y1, 0) : min(y2 + 1, mask.shape[0]), max(x1, 0) : min(x2 + 1, mask.shape[1])] = 255
        _write_rgb(directory / "mask.png", np.repeat(mask[..., None], 3, axis=2))
        _atomic_json(
            directory / "geometry.json",
            self._grounded_dict(refinement.grounded_target),
        )
        _atomic_json(
            directory / "correction.json",
            {
                "purpose": interaction.purpose.value,
                "translation_m": refinement.translation_m,
                "yaw_delta_rad": refinement.yaw_delta_rad,
                "diagnostics": refinement.diagnostics,
            },
        )
        return apply(
            PregraspRefinementFeedback(
                confirmation=confirmation,
                refinement=refinement,
            )
        )

    def get_action(self) -> ActionStep | None:
        self._arm_hang_dump()
        try:
            return self._get_action()
        finally:
            faulthandler.cancel_dump_traceback_later()

    def _get_action(self) -> ActionStep | None:
        if not self.task:
            raise RuntimeError("prepare_case must be called before get_action")
        if self.observation is None:
            raise RuntimeError("update_obs must provide a current observation before get_action")
        if self.terminal:
            return None

        for _ in range(100):
            if self._queue:
                budget = self.effective_budget()
                if (
                    budget is not None
                    and budget.max_steps is not None
                    and int(self.summary.get("actions_emitted", 0))
                    >= budget.max_steps
                ):
                    directory = (
                        self.episode_dir
                        / "decisions"
                        / f"{self.decision:04d}"
                    )
                    self._queue.clear()
                    self._terminate_budget("max_steps", directory)
                    return None
                action = self._queue.popleft()
                self.summary["actions_emitted"] += 1
                return action

            if self._machine is not None:
                if self._observation_version <= self._chunk_observation_version:
                    return None
                output = self._machine.advance(self.observation)
                self._capture_active_track()
                if isinstance(output, PregraspRefinementRequest):
                    output = self._handle_refinement_request(output)
                if isinstance(output, ActionChunk):
                    self._enqueue(output)
                    continue
                assert self._request is not None
                self._complete(self._request, output)
                if self.terminal:
                    return None
                continue

            if self._retry_queue:
                request = self._retry_queue.popleft()
                if request.parameters.get("handoff_regrasp"):
                    projected = (
                        None
                        if self._handoff_world_m is None
                        else self._pixel_for_world(self._handoff_world_m)
                    )
                    pixel = self._locate_handoff_object(projected)
                    self._write_handoff_regrasp_diagnostics(projected, pixel)
                    if pixel is None:
                        self._recovery_requests.discard(id(request))
                        self._complete(
                            request,
                            SkillResult(
                                status=SkillStatus.FAILED,
                                skill=request.skill,
                                arm=request.arm,
                                failure_code=FailureCode.PLANNING_FAILED,
                                message="the handed-over object is not visible where it was set down",
                            ),
                        )
                        if self.terminal:
                            return None
                        continue
                    resolved = replace(request, target=SemanticTarget("", point=pixel))
                    self._recovery_requests.discard(id(request))
                    self._recovery_requests.add(id(resolved))
                    request = resolved
            else:
                try:
                    request = self._decide()
                except BudgetExceeded:
                    return None
                self._model_request = request
            self._request = request
            decision_dir = self.episode_dir / "decisions" / f"{self.decision:04d}"
            grounded: GroundedTarget | TargetTrack | ManipulationTarget | None = None
            if request.skill is SkillName.ROTATE:
                prepared = self._prepare_rotate(request, decision_dir)
                if isinstance(prepared, SkillResult):
                    self._complete(request, prepared)
                    if self.terminal:
                        return None
                    continue
                request, grounded = prepared
                self._request = request
            elif request.skill in (SkillName.TRANSPORT, SkillName.PLACE):
                grounding = self._ground_manipulation_target(request, decision_dir)
                if isinstance(grounding, SkillResult):
                    self._complete(request, grounding)
                    if self.terminal:
                        return None
                    continue
                grounded = grounding
            elif request.target is not None:
                grounding = self._acquire_or_reuse_target(request, decision_dir)
                if isinstance(grounding, SkillResult):
                    self._complete(request, grounding)
                    if self.terminal:
                        return None
                    continue
                grounded = grounding

            if (
                request.skill in (SkillName.GRASP, SkillName.PRESS)
                and request.arm is ArmName.AUTO
                and self.protocol.harness_selects_arm
                and isinstance(grounded, (GroundedTarget, TargetTrack))
            ):
                grasp_m = (
                    grounded.grounding.world_centroid
                    if isinstance(grounded, TargetTrack)
                    else grounded.world_centroid
                )
                next_pixel = request.parameters.get("next_point")
                destination_m = (
                    None
                    if next_pixel is None
                    else self._world_for_pixel((int(next_pixel[0]), int(next_pixel[1])))
                )
                chosen = self._arm_for_reach(np.asarray(grasp_m, dtype=float), destination_m)
                excess = None if chosen is None else self._reach_excess_m(chosen, grasp_m, destination_m)
                handoff = None
                if excess is not None:
                    handoff = self._handoff_plan(request, grasp_m, destination_m, decision_dir)
                if handoff is not None:
                    request, self._handoff_steps = handoff
                    self._handoff_sequence = list(self._handoff_steps)
                    self._request = request
                    chosen, excess = request.arm, None
                if excess is not None:
                    assert chosen is not None
                    self._complete(
                        request,
                        self._unreachable(
                            request,
                            chosen,
                            excess,
                            "the target" if destination_m is None else "the target or its next_point",
                        ),
                    )
                    if self.terminal:
                        return None
                    continue
                if chosen is not None:
                    recovery = id(request) in self._recovery_requests
                    self._recovery_requests.discard(id(request))
                    request = replace(request, arm=chosen)
                    if recovery:
                        self._recovery_requests.add(id(request))
                    self._request = request
                    _atomic_json(
                        decision_dir / "arm_choice.json",
                        {
                            "arm": chosen.value,
                            "grasp_m": _jsonable(np.asarray(grasp_m)),
                            "next_point": None if next_pixel is None else list(next_pixel),
                            "destination_m": _jsonable(destination_m),
                            "avoided": sorted(arm.value for arm in self._avoid_arms),
                            "handoff": handoff is not None,
                        },
                    )
            self._machine = self.skill_machine_factory()
            output = self._machine.start(request, grounded, self.observation)
            self._capture_active_track()
            if isinstance(output, PregraspRefinementRequest):
                output = self._handle_refinement_request(output)
            if isinstance(output, ActionChunk):
                self._enqueue(output)
                continue
            self._complete(request, output)
            if self.terminal:
                return None
        raise RuntimeError("too many zero-action skill transitions in one policy cycle")

    def _write_final_check(self) -> None:
        """Diagnostic: what now lies at every recorded origin, by public perception.

        Written at the end of the episode as ``final_check.json``: for each
        spot an object was grasped from, the segment found there now, its
        centre and heading, and the offsets from the recorded origin.  The
        benchmark reports only pass or fail; this says which object sits
        where and by how much it misses, within the harness's own accuracy.
        """

        if self.observation is None or not self._origins:
            return
        checks = []
        for origin in self._origins:
            position = np.asarray(origin.get("position_m", []), dtype=float)
            if position.shape[0] < 3:
                continue
            entry: dict[str, Any] = {
                "decision": origin.get("decision"),
                "origin_position_m": position.tolist(),
                "origin_heading_rad": origin.get("heading_rad"),
            }
            pixel = self._pixel_for_world(position)
            entry["pixel"] = None if pixel is None else list(pixel)
            if pixel is not None:
                try:
                    grounded = ground_target(
                        self.observation,
                        SemanticTarget("", point=pixel),
                        self.grounder,
                        self.grounding_camera,
                    )
                    centre = np.asarray(grounded.world_centroid, dtype=float)
                    entry["found_center_m"] = centre.tolist()
                    entry["found_heading_rad"] = grounded.heading_rad
                    entry["found_extents_m"] = np.asarray(grounded.extents, dtype=float).tolist()
                    entry["position_offset_m"] = float(np.linalg.norm(centre[:2] - position[:2]))
                    if grounded.heading_rad is not None and origin.get("heading_rad") is not None:
                        entry["heading_offset_rad"] = yaw_delta_rad(
                            float(origin["heading_rad"]), float(grounded.heading_rad)
                        )
                except GroundingError as exc:
                    entry["grounding_error"] = {"code": exc.code.value, "message": str(exc)}
            checks.append(entry)
        try:
            _atomic_json(self.episode_dir / "final_check.json", _jsonable(checks))
        except (OSError, TypeError, ValueError):
            pass

    def trial_end(self, success: bool, info: dict[str, Any] | None = None) -> dict[str, Any]:
        self.terminal = True
        self.summary["terminal"] = True
        self.summary["evaluator_success"] = bool(success)
        if (
            self.protocol.single_attempt
            and not success
            and self.summary.get("failure_class") == "none"
        ):
            self.summary["failure_class"] = "planning"
            self.summary["termination_reason"] = "planning:evaluator_failed"
        self._write_final_check()
        for key, value in (info or {}).items():
            if key not in self.summary:
                self.summary[str(key)] = _jsonable(value)
        _atomic_json(self.episode_dir / "summary.json", self.summary)
        self._persist_state()
        self._trace(
            "trial_end",
            step=self.decision,
            payload={"evaluator_success": bool(success)},
        )
        return dict(self.summary)


__all__ = ["RMBenchPolicyRuntime"]
