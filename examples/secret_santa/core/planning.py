"""Cartesian waypoints -> a joint-space trajectory, by inverse kinematics."""

from dataclasses import dataclass
from typing import List, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from i2rt.robots.kinematics import Kinematics
from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml


@dataclass
class Waypoint:
    name: str
    pos: np.ndarray
    rot: np.ndarray
    """3x3 orientation of ``grasp_site`` in the base frame."""
    gripper_after: float
    """Gripper command applied during the dwell at this waypoint (and held after)."""
    dwell_s: float = 0.0
    joint_space: bool = False
    """Reach this waypoint by a joint-space move (IK only at the end point) instead of a straight Cartesian line.
    Used for the big sweeps to and from the parked pose, which would pass near the shoulder singularity."""
    ik_seed: Optional[np.ndarray] = None
    """Seed for that end-point IK, to land on the right branch."""
    q: Optional[np.ndarray] = None
    """Exact joint target, when known (skips IK)."""


@dataclass
class PlannerConfig:
    control_hz: float = 50.0
    lin_speed: float = 0.12
    """Peak-ish Cartesian speed, m/s. Kept slow: a person is within reach."""
    ang_speed: float = 0.8
    """Peak-ish angular speed, rad/s."""
    min_segment_s: float = 0.8
    joint_move_speed: float = 0.7
    """Peak-ish joint speed for the joint-space sweeps to and from the parked pose, rad/s."""
    max_joint_speed: float = 1.5
    """Hard limit on commanded joint speed, rad/s. Planning fails rather than exceeding it."""
    ik_pos_tol: float = 1e-3
    ik_ori_tol: float = 1e-2


@dataclass
class PlannedTrajectory:
    q: np.ndarray
    """(T, n_dofs) joint commands including the gripper as the last column."""
    labels: List[str]
    """Waypoint name each sample is heading towards, for logging and viewing."""
    dt: float


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class IKPlanner:
    def __init__(self, arm: ArmType, gripper: GripperType, cfg: PlannerConfig, site: str = "grasp_site") -> None:
        self.xml_path = combine_arm_and_gripper_xml(arm, gripper)
        self.site = site
        self.cfg = cfg
        self.kin = Kinematics(self.xml_path, site)
        model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.nq = int(model.nq)
        self.n_arm = 6
        self.limits = model.jnt_range[: self.n_arm].copy()

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return self.kin.fk(self._pad(q_arm), self.site)

    def _pad(self, q_arm: np.ndarray) -> np.ndarray:
        """Kinematics wants a full model qpos; the finger slides do not move grasp_site."""
        q = np.zeros(self.nq)
        q[: self.n_arm] = q_arm[: self.n_arm]
        return q

    def solve(self, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray) -> Optional[np.ndarray]:
        target = np.eye(4)
        target[:3, :3] = rot
        target[:3, 3] = pos
        ok, q = self.kin.ik(
            target,
            self.site,
            init_q=self._pad(seed),
            pos_threshold=self.cfg.ik_pos_tol,
            ori_threshold=self.cfg.ik_ori_tol,
            max_iters=400,
        )
        return np.array(q[: self.n_arm]) if ok else None

    def plan(self, waypoints: List[Waypoint], q_start: np.ndarray, table_floor_z: float) -> PlannedTrajectory:
        """Interpolate between waypoints (straight line + slerp, min-jerk timing) and solve IK on every sample."""
        c = self.cfg
        dt = 1.0 / c.control_hz
        gripper = waypoints[0].gripper_after
        q_prev = np.array(q_start[: self.n_arm], dtype=float)
        pose0 = self.fk(q_prev)
        cur_pos, cur_rot = pose0[:3, 3], pose0[:3, :3]
        rows: List[np.ndarray] = []
        labels: List[str] = []

        def emit(q_arm: np.ndarray, g: float, label: str) -> None:
            rows.append(np.append(q_arm, g))
            labels.append(label)

        for wp in waypoints:
            if wp.joint_space:
                q_end = (
                    wp.q
                    if wp.q is not None
                    else self.solve(wp.pos, wp.rot, wp.ik_seed if wp.ik_seed is not None else q_prev)
                )
                if q_end is None:
                    raise ValueError(f"{wp.name}: IK failed at {np.round(wp.pos, 3)} (unreachable)")
                if np.any(q_end < self.limits[:, 0] - 1e-3) or np.any(q_end > self.limits[:, 1] + 1e-3):
                    raise ValueError(f"{wp.name}: joint-space target outside joint limits")
                dur = max(float(np.max(np.abs(q_end - q_prev))) / c.joint_move_speed, c.min_segment_s)
                n = max(int(np.ceil(dur / dt)), 2)
                q_start_seg = q_prev.copy()
                for si in _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:]):
                    q = q_start_seg + si * (q_end - q_start_seg)
                    if self.fk(q)[2, 3] < table_floor_z:
                        raise ValueError(f"{wp.name}: joint-space path dips below the table floor {table_floor_z:.3f}")
                    if np.max(np.abs(q - q_prev)) / dt > c.max_joint_speed:
                        raise ValueError(f"{wp.name}: joint-space move exceeds max_joint_speed")
                    emit(q, gripper, wp.name)
                    q_prev = q
                end_pose = self.fk(q_prev)
                cur_pos, cur_rot = end_pose[:3, 3], end_pose[:3, :3]
                gripper = wp.gripper_after
                continue
            dist = float(np.linalg.norm(wp.pos - cur_pos))
            ang = float((Rotation.from_matrix(cur_rot).inv() * Rotation.from_matrix(wp.rot)).magnitude())
            if dist > 1e-6 or ang > 1e-6:
                dur = max(dist / c.lin_speed, ang / c.ang_speed, c.min_segment_s)
                n = max(int(np.ceil(dur / dt)), 2)
                s = _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:])
                slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([cur_rot, wp.rot])))
                for si in s:
                    pos = cur_pos + si * (wp.pos - cur_pos)
                    if pos[2] < table_floor_z:
                        raise ValueError(
                            f"{wp.name}: path dips to z={pos[2]:.3f} m, below the table floor {table_floor_z:.3f}"
                        )
                    q = self.solve(pos, slerp([si]).as_matrix()[0], q_prev)
                    if q is None:
                        raise ValueError(
                            f"{wp.name}: IK failed at {np.round(pos, 3)} (unreachable or near a singularity)"
                        )
                    if np.any(q < self.limits[:, 0] - 1e-3) or np.any(q > self.limits[:, 1] + 1e-3):
                        raise ValueError(f"{wp.name}: IK solution outside joint limits at {np.round(pos, 3)}")
                    if np.max(np.abs(q - q_prev)) / dt > c.max_joint_speed:
                        raise ValueError(
                            f"{wp.name}: needs {np.max(np.abs(q - q_prev)) / dt:.2f} rad/s on a joint at {np.round(pos, 3)}; "
                            "slow the segment (lower lin_speed) or move the waypoint away from a singularity"
                        )
                    emit(q, gripper, wp.name)
                    q_prev = q
            cur_pos, cur_rot = wp.pos, wp.rot
            if wp.dwell_s > 0.0:
                n = max(int(np.ceil(wp.dwell_s / dt)), 1)
                for g in np.linspace(gripper, wp.gripper_after, n + 1)[1:]:
                    emit(q_prev, float(g), f"{wp.name}:gripper")
            gripper = wp.gripper_after
        return PlannedTrajectory(np.array(rows), labels, dt)
