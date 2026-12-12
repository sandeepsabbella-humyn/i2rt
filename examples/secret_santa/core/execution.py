"""Moving one robot to a pose. Plans are streamed by ``core.dual_hardware.play_together``, for one arm or two."""

import time
from typing import Callable, Optional

import numpy as np

from core.planning import smooth_progress
from i2rt.robots.robot import Robot


def ramp_to(
    robot: Robot,
    target: np.ndarray,
    seconds: float,
    rate_hz: float = 50.0,
    checkpoint: Optional[Callable[[], float]] = None,
) -> None:
    """Joint-space min-jerk move from wherever the robot is to ``target`` (arm + gripper). ``checkpoint`` is called
    before each row (``RunControl.checkpoint``: it may block to pause the move, or raise to stop it)."""
    start = np.array(robot.get_joint_pos(), dtype=float)
    sample_count = max(int(seconds * rate_hz), 2)
    for progress in smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:]):
        if checkpoint is not None:
            checkpoint()
        robot.command_joint_pos(start + progress * (target - start))
        time.sleep(1.0 / rate_hz)
