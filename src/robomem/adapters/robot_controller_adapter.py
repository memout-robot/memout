"""Real-robot adapter. Implements the Policy contract of repos/robot-controller.

Contract (robot-controller policies.py:61):

    class Policy:
        def reset(self): ...
        def step(self, obs) -> dict | None | "end_episode"

`main.py` busy-waits on a fixed control period (0.1 s, 10 Hz) and calls step()
every tick; returning None skips the tick.

obs keys from real_env.get_obs():
    base_pose, arm_pos(3), arm_quat(4, xyzw), gripper_pos,
    arm_joint_position(6), arm_joint_velocity(6),
    base_image, left_image, right_image, camera_timestamps

The rate mismatch is the whole design problem here: the loop wants an action
every 100 ms and a GPT-6 call takes seconds. So the model emits sparse
waypoints and this adapter interpolates between them, which is the same split
as MemoryStore.read() (inline, microseconds) versus flush() (background,
seconds).

robot-controller already has this machinery -- RemotePolicyInterpolator
(policies.py:839) runs a background predict process and interpolates in the
foreground, and ik_solver.py does the inverse kinematics. Reuse it rather than
rebuilding it.

NOTE: do not reuse RemotePolicy._step's image encoding. It resizes to 84x84 and
round-trips RGB through cv.imencode as BGR. That is self-consistent for the
diffusion policy but gives a VLM colour-swapped thumbnails. Take frames
straight from obs instead.
"""

from __future__ import annotations

from typing import Any

from ..core.action import ActionSpace, build_action_space


class RoboMemPolicy:
    def __init__(
        self,
        memory: str = "",                  # name in the memory REGISTRY
        model: str = "",                   # GPT-6 endpoint / local VLM
        action_space: str = "relative",    # "relative" | "absolute"
        action_space_kwargs: dict | None = None,
        control_period: float = 0.1,       # must match the controller's loop
        cameras: tuple[str, ...] = ("left_image", "right_image"),
        **kwargs: Any,
    ) -> None:
        self.action_space: ActionSpace = build_action_space(
            action_space, **(action_space_kwargs or {})
        )
        self.control_period = control_period
        self.cameras = cameras
        raise NotImplementedError("TODO: memory, model and waypoint queue")

    def reset(self) -> None:
        """Episode boundary: clear memory, waypoint queue, trace."""
        raise NotImplementedError

    def step(self, obs: dict) -> dict | None | str:
        """Inline path only. Pop the next interpolated action; never call the model here."""
        raise NotImplementedError
