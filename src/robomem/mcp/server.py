"""MCP binding. The tool logic is in tools.py and has no MCP dependency.

    python -m robomem.mcp.server --fake

Scope: the deliberative channel an agent uses to look and to set goals. It is
not the control path. Whatever runs the robot -- a simulator step loop or the
real 10 Hz controller -- keeps running independently, consuming the waypoint
queue; nothing in that loop ever waits on an MCP call.
"""

from __future__ import annotations

import argparse
import json

from . import tools
from .backends import FakeBackend


def build_server(backend):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("robomem")

    @mcp.tool()
    def list_cameras() -> str:
        """List available camera names."""
        return json.dumps(tools.list_cameras(backend))

    @mcp.tool()
    def get_image(camera: str, max_side: int = tools.DEFAULT_MAX_SIDE) -> str:
        """Look now. Returns a base64 JPEG with its timestamp and age."""
        return json.dumps(tools.get_image(backend, camera, max_side))

    @mcp.tool()
    def get_image_at(camera: str, t: float,
                     max_side: int = tools.DEFAULT_MAX_SIDE) -> str:
        """Look back at a past moment. Reports how far off the frame landed."""
        return json.dumps(tools.get_image_at(backend, camera, t, max_side))

    @mcp.tool()
    def get_depth_at_pixel(camera: str, x: int, y: int) -> str:
        """Depth in metres at one pixel."""
        return json.dumps(tools.get_depth_at_pixel(backend, camera, x, y))

    @mcp.tool()
    def pixel_to_3d(camera: str, x: int, y: int) -> str:
        """Turn a point you identified in an image into a 3D target in the robot
        base frame. Prefer this over guessing coordinates: nothing in an image
        tells you where the base frame's origin is."""
        return json.dumps(tools.pixel_to_3d(backend, camera, x, y))

    @mcp.tool()
    def get_robot_state() -> str:
        """Current end-effector pose, gripper and timestamp."""
        return json.dumps(tools.get_robot_state(backend))

    @mcp.tool()
    def move_to(arm_pos_m: list[float] | None = None,
                d_pos_cm: list[float] | None = None,
                arm_rpy_deg: list[float] | None = None,
                d_rpy_deg: list[float] | None = None,
                gripper: str = "keep",
                frame: str = "base") -> str:
        """Enqueue one waypoint and return immediately.

        Give either an absolute target (arm_pos_m, metres, base frame) or a
        delta (d_pos_cm, centimetres). Rotations are roll/pitch/yaw degrees.
        gripper is "keep", "open", "close", or 0..1 closedness. The controller
        moves in a straight line between waypoints, so a sequence of these is
        the path you have chosen: put a waypoint wherever clearance matters.
        Motions are clamped for safety and the reply says if clamping occurred.
        """
        return json.dumps(tools.move_to(backend, arm_pos_m, d_pos_cm, arm_rpy_deg,
                                        d_rpy_deg, gripper, frame))

    @mcp.tool()
    def set_gripper(value: str) -> str:
        """Open or close the gripper without moving the arm."""
        return json.dumps(tools.set_gripper(backend, value))

    @mcp.tool()
    def get_motion_status() -> str:
        """Waypoint queue depth and whether the arm is still moving."""
        return json.dumps(tools.get_motion_status(backend))

    @mcp.tool()
    def stop() -> str:
        """Clear the waypoint queue and halt."""
        return json.dumps(tools.stop(backend))

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="run against FakeBackend")
    args = ap.parse_args()
    if not args.fake:
        raise NotImplementedError(
            "Only --fake works today. SimBackend needs mani_skill installed; "
            "RealBackend needs a waypoint queue and hand-eye calibration."
        )
    build_server(FakeBackend()).run()


if __name__ == "__main__":
    main()
