"""Cartesian waypoints -> a joint-space trajectory, by inverse kinematics."""

from dataclasses import dataclass
from typing import List, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from core.arm_profile import ArmProfile
from core.constants import SITE
from i2rt.robots.kinematics import Kinematics


@dataclass
class Waypoint:
    name: str
    position: np.ndarray
    rotation: np.ndarray  # 3x3 orientation of grasp_site in the base frame
    gripper_after: float  # Gripper command applied during the dwell at this waypoint (and held after)
    dwell_seconds: float = 0.0
    joint_space: bool = False
    """Reach this waypoint by a joint-space move (IK only at the end point) instead of a straight Cartesian line.
    Used for the big sweeps to and from the parked pose, which would pass near the shoulder singularity."""
    ik_seed: Optional[np.ndarray] = None
    """Seed for that end-point IK, to land on the right branch."""
    joint_positions: Optional[np.ndarray] = None
    """Exact joint target, when known (skips IK)."""


@dataclass
class PlannerConfig:
    control_hz: float = 50.0
    lin_speed: float = 0.12  # Cartesian speed, m/s
    ang_speed: float = 0.8  # Peak-ish angular speed, rad/s
    min_segment_seconds: float = 0.8
    joint_move_speed: float = 0.7  # Peak-ish joint speed for the joint-space sweeps to and from the parked pose, rad/s
    max_joint_speed: float = 1.5  # Hard limit on commanded joint speed, rad/s. Planning fails otherwise.
    ik_pos_tol: float = 1e-3
    ik_ori_tol: float = 1e-2


@dataclass
class PlannedTrajectory:
    joint_positions: np.ndarray  # (T, n_dofs) joint commands including the gripper as the last column
    labels: List[str]  # Waypoint name each sample is heading towards, for logging and viewing
    timestep_seconds: float


def smooth_progress(time_fraction: np.ndarray) -> np.ndarray:
    """Fraction of a move's distance covered after ``time_fraction`` of its time (both 0 to 1).

    The minimum-jerk curve: velocity and acceleration are zero at both ends, so a move starts and stops without a jolt.
    """
    return 10 * time_fraction**3 - 15 * time_fraction**4 + 6 * time_fraction**5


class IKPlanner:
    def __init__(self, profile: ArmProfile, config: PlannerConfig, site: str = SITE) -> None:
        self.profile = profile
        self.xml_path = profile.xml_path
        self.site = site
        self.planner_config = config
        self.kin = Kinematics(self.xml_path, site)
        model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.nq = int(model.nq)
        self.n_arm = 6
        self.limits = model.jnt_range[: self.n_arm].copy()

    def fk(self, arm_joint_positions: np.ndarray) -> np.ndarray:
        return self.kin.fk(self._pad(arm_joint_positions), self.site)

    def _pad(self, arm_joint_positions: np.ndarray) -> np.ndarray:
        """Kinematics wants a full model qpos; the finger slides do not move grasp_site."""
        full_joint_positions = np.zeros(self.nq)
        full_joint_positions[: self.n_arm] = arm_joint_positions[: self.n_arm]
        return full_joint_positions

    def solve(self, position: np.ndarray, rotation: np.ndarray, seed: np.ndarray) -> Optional[np.ndarray]:
        target = np.eye(4)
        target[:3, :3] = rotation
        target[:3, 3] = position
        solved, joint_positions = self.kin.ik(
            target,
            self.site,
            init_q=self._pad(seed),
            pos_threshold=self.planner_config.ik_pos_tol,
            ori_threshold=self.planner_config.ik_ori_tol,
            max_iters=400,
        )
        return np.array(joint_positions[: self.n_arm]) if solved else None

    def plan(
        self, waypoints: List[Waypoint], start_joint_positions: np.ndarray, table_floor_z: float
    ) -> PlannedTrajectory:
        """Interpolate between waypoints (straight line + slerp, min-jerk timing) and solve IK on every sample."""
        planner_config = self.planner_config
        timestep_seconds = 1.0 / planner_config.control_hz
        gripper = waypoints[0].gripper_after
        previous_joint_positions = np.array(start_joint_positions[: self.n_arm], dtype=float)
        start_pose = self.fk(previous_joint_positions)
        current_position, current_rotation = start_pose[:3, 3], start_pose[:3, :3]
        sample_rows: List[np.ndarray] = []
        labels: List[str] = []

        def append_sample(arm_joint_positions: np.ndarray, gripper_command: float, label: str) -> None:
            sample_rows.append(np.append(arm_joint_positions, gripper_command))
            labels.append(label)

        def append_dwell(waypoint: Waypoint, gripper_before: float) -> None:
            """Hold the last joints for the waypoint's ``dwell_seconds``, ramping the gripper to its new command."""
            if waypoint.dwell_seconds <= 0.0:
                return
            sample_count = max(int(np.ceil(waypoint.dwell_seconds / timestep_seconds)), 1)
            for gripper_command in np.linspace(gripper_before, waypoint.gripper_after, sample_count + 1)[1:]:
                append_sample(previous_joint_positions, float(gripper_command), f"{waypoint.name}:gripper")

        for waypoint in waypoints:
            if waypoint.joint_space:
                end_joint_positions = (
                    waypoint.joint_positions
                    if waypoint.joint_positions is not None
                    else self.solve(
                        waypoint.position,
                        waypoint.rotation,
                        waypoint.ik_seed if waypoint.ik_seed is not None else previous_joint_positions,
                    )
                )
                if end_joint_positions is None:
                    raise ValueError(f"{waypoint.name}: IK failed at {np.round(waypoint.position, 3)} (unreachable)")
                if np.any(end_joint_positions < self.limits[:, 0] - 1e-3) or np.any(
                    end_joint_positions > self.limits[:, 1] + 1e-3
                ):
                    raise ValueError(f"{waypoint.name}: joint-space target outside joint limits")
                duration_seconds = max(
                    float(np.max(np.abs(end_joint_positions - previous_joint_positions)))
                    / planner_config.joint_move_speed,
                    planner_config.min_segment_seconds,
                )
                sample_count = max(int(np.ceil(duration_seconds / timestep_seconds)), 2)
                segment_start_joint_positions = previous_joint_positions.copy()
                for progress in smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:]):
                    joint_positions = segment_start_joint_positions + progress * (
                        end_joint_positions - segment_start_joint_positions
                    )
                    if self.fk(joint_positions)[2, 3] < table_floor_z:
                        raise ValueError(
                            f"{waypoint.name}: joint-space path dips below the table floor {table_floor_z:.3f}"
                        )
                    if (
                        np.max(np.abs(joint_positions - previous_joint_positions)) / timestep_seconds
                        > planner_config.max_joint_speed
                    ):
                        raise ValueError(f"{waypoint.name}: joint-space move exceeds max_joint_speed")
                    append_sample(joint_positions, gripper, waypoint.name)
                    previous_joint_positions = joint_positions
                end_pose = self.fk(previous_joint_positions)
                current_position, current_rotation = end_pose[:3, 3], end_pose[:3, :3]
                append_dwell(waypoint, gripper)
                gripper = waypoint.gripper_after
                continue
            distance = float(np.linalg.norm(waypoint.position - current_position))
            angle = float(
                (Rotation.from_matrix(current_rotation).inv() * Rotation.from_matrix(waypoint.rotation)).magnitude()
            )
            if distance > 1e-6 or angle > 1e-6:
                duration_seconds = max(
                    distance / planner_config.lin_speed,
                    angle / planner_config.ang_speed,
                    planner_config.min_segment_seconds,
                )
                sample_count = max(int(np.ceil(duration_seconds / timestep_seconds)), 2)
                progress_curve = smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:])
                slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([current_rotation, waypoint.rotation])))
                for progress in progress_curve:
                    position = current_position + progress * (waypoint.position - current_position)
                    if position[2] < table_floor_z:
                        raise ValueError(
                            f"{waypoint.name}: path dips to z={position[2]:.3f} m, below the table floor {table_floor_z:.3f}"
                        )
                    joint_positions = self.solve(position, slerp([progress]).as_matrix()[0], previous_joint_positions)
                    if joint_positions is None:
                        raise ValueError(
                            f"{waypoint.name}: IK failed at {np.round(position, 3)} (unreachable or near a singularity)"
                        )
                    if np.any(joint_positions < self.limits[:, 0] - 1e-3) or np.any(
                        joint_positions > self.limits[:, 1] + 1e-3
                    ):
                        raise ValueError(
                            f"{waypoint.name}: IK solution outside joint limits at {np.round(position, 3)}"
                        )
                    if (
                        np.max(np.abs(joint_positions - previous_joint_positions)) / timestep_seconds
                        > planner_config.max_joint_speed
                    ):
                        raise ValueError(
                            f"{waypoint.name}: needs {np.max(np.abs(joint_positions - previous_joint_positions)) / timestep_seconds:.2f} rad/s on a joint at {np.round(position, 3)}; "
                            "slow the segment (lower lin_speed) or move the waypoint away from a singularity"
                        )
                    append_sample(joint_positions, gripper, waypoint.name)
                    previous_joint_positions = joint_positions
            current_position, current_rotation = waypoint.position, waypoint.rotation
            append_dwell(waypoint, gripper)
            gripper = waypoint.gripper_after
        return PlannedTrajectory(np.array(sample_rows), labels, timestep_seconds)
