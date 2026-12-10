"""Joint-range and joint-speed checks on a finished plan, for every arm: the model's limits always, the rig's with real arms.

The planner checks the arm it solves for, but several trajectories never pass through it: arm B and the lone
``scene_2`` arm are sign-flipped copies of a planned arm, and the cooperative lift re-solves arm B row by row. A
sign flip keeps a symmetric range symmetric only; the YAM's joint 1 is not (``[-150, +180]`` deg). So every trajectory
that is about to run is checked here, whatever produced it.

The rig's range can be narrower than the model's: on the secret santa rig joint 1 was re-zeroed at "straight ahead",
which moved its real range to about ``[-241, +89]`` deg. ``MotorChainRobot`` clips commands to the model's limits only,
so nothing else stops a plan from driving that joint into its stop.
"""

from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from core.constants import ARM_DOFS

TOLERANCE_RADIANS = 1e-3


@lru_cache(maxsize=None)
def _model_joint_limits(xml_path: str) -> Tuple[Tuple[float, float], ...]:
    model = mujoco.MjModel.from_xml_path(xml_path)
    return tuple((float(low), float(high)) for low, high in model.jnt_range[:ARM_DOFS])


def model_joint_limits(xml_path: str) -> np.ndarray:
    """(6, 2) lower and upper limit of each arm joint, radians, from the arm's model."""
    return np.array(_model_joint_limits(xml_path))


def rig_joint_limits(model_limits: np.ndarray, joint1_range_degrees: Tuple[float, float]) -> np.ndarray:
    """The model's limits with joint 1 narrowed to the rig's real range (never widened past the model's)."""
    limits = model_limits.copy()
    low, high = np.radians(joint1_range_degrees)
    limits[0] = (max(limits[0, 0], low), min(limits[0, 1], high))
    return limits


def check_joint_limits(
    trajectories: Sequence[np.ndarray],
    labels: Sequence[Sequence[str]],
    arm_names: Sequence[str],
    timestep_seconds: float,
    limits: np.ndarray,
    max_joint_speed: Optional[float] = None,
) -> List[str]:
    """One message per arm joint that leaves ``limits`` (radians), naming its worst sample, and per arm that exceeds
    ``max_joint_speed`` (rad/s) between two samples. Empty when every trajectory stays inside."""
    failures: List[str] = []
    for trajectory, arm_labels, arm_name in zip(trajectories, labels, arm_names, strict=True):
        tag = f"{arm_name}: " if arm_name else ""
        joint_positions = np.asarray(trajectory, dtype=float)[:, :ARM_DOFS]
        overshoot = np.maximum(limits[:, 0] - joint_positions, joint_positions - limits[:, 1])
        for joint_index in np.flatnonzero(overshoot.max(axis=0) > TOLERANCE_RADIANS):
            row = int(np.argmax(overshoot[:, joint_index]))
            low, high = np.degrees(limits[joint_index])
            failures.append(
                f"{tag}joint {joint_index + 1} reaches {np.degrees(joint_positions[row, joint_index]):.1f} deg at "
                f"'{arm_labels[row]}' (t={row * timestep_seconds:.2f} s), outside [{low:.0f}, {high:.0f}] deg"
            )
        if max_joint_speed is not None and len(joint_positions) > 1:
            speeds = np.abs(np.diff(joint_positions, axis=0)) / timestep_seconds
            row, joint_index = np.unravel_index(int(np.argmax(speeds)), speeds.shape)
            if speeds[row, joint_index] > max_joint_speed:
                failures.append(
                    f"{tag}joint {joint_index + 1} needs {speeds[row, joint_index]:.2f} rad/s at "
                    f"'{arm_labels[row + 1]}', over the {max_joint_speed:.2f} rad/s limit"
                )
    return failures
