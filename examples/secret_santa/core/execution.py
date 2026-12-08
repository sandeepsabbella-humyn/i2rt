"""Streaming a planned trajectory to a robot."""

import time

import numpy as np

from core.planning import PlannedTrajectory, smooth_progress
from i2rt.robots.robot import Robot


def play(
    robot: Robot,
    trajectory: PlannedTrajectory,
    on_step=None,  # noqa: ANN001
    playback_slowdown: float = 1.0,
) -> None:
    """Stream the trajectory at its own rate, or ``playback_slowdown`` times slower. Absolute-time pacing so a slow tick
    does not stretch the motion."""
    pace_seconds = trajectory.timestep_seconds * playback_slowdown
    start_time = time.monotonic()
    for step_index, command in enumerate(trajectory.joint_positions):
        robot.command_joint_pos(command)
        if on_step is not None:
            on_step(step_index, command)
        delay = start_time + (step_index + 1) * pace_seconds - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def ramp_to(robot: Robot, target: np.ndarray, seconds: float, rate_hz: float = 50.0) -> None:
    """Joint-space min-jerk move from wherever the robot is to ``target`` (arm + gripper)."""
    start = np.array(robot.get_joint_pos(), dtype=float)
    sample_count = max(int(seconds * rate_hz), 2)
    for progress in smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:]):
        robot.command_joint_pos(start + progress * (target - start))
        time.sleep(1.0 / rate_hz)
