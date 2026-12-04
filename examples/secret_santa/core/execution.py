"""Streaming a planned trajectory to a robot."""

import time

import numpy as np

from core.planning import PlannedTrajectory, _min_jerk
from i2rt.robots.robot import Robot


def play(robot: Robot, traj: PlannedTrajectory, on_step=None) -> None:  # noqa: ANN001
    """Stream the trajectory at its own rate. Absolute-time pacing so a slow tick does not stretch the motion."""
    t0 = time.monotonic()
    for i, cmd in enumerate(traj.q):
        robot.command_joint_pos(cmd)
        if on_step is not None:
            on_step(i, cmd)
        delay = t0 + (i + 1) * traj.dt - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def ramp_to(robot: Robot, target: np.ndarray, seconds: float, hz: float = 50.0) -> None:
    """Joint-space min-jerk move from wherever the robot is to ``target`` (arm + gripper)."""
    start = np.array(robot.get_joint_pos(), dtype=float)
    n = max(int(seconds * hz), 2)
    for si in _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:]):
        robot.command_joint_pos(start + si * (target - start))
        time.sleep(1.0 / hz)
