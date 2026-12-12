"""Carry the gift above a moving hand: the person leads, the arm follows. One control tick at a time.

``HandFollower.step`` takes the newest hand target (or None when there is no fresh one) and returns the arm's next
joint command. It does no I/O and never sleeps: the task calls it at ``control_hz`` and sends the command. Each tick:

1. **No fresh target** (none, or older than ``stale_after_seconds``): hold the last command. After
   ``give_up_after_seconds`` without one the status is ``LOST`` and the task backs out.
2. **Clamp** the target into the handover zone, a box in the arm base frame. A hand outside it is followed only to its
   edge.
3. **Smooth** it (first-order low-pass, ``smoothing_seconds``) and **limit the step** to ``max_speed`` m/s, so a
   detection jump or a fast hand never becomes a fast arm.
4. **Solve IK** for that point, warm-started from the last command, keeping the tool's orientation from the start of
   the follow (the gift stays level).
5. **Check** the solution against the joint limits (the rig's, which may be narrower than the model's) and the joint
   speed limit. Anything that fails holds the last command, with the reason as the status.
6. **Place** once the hand has been still for ``still_seconds_to_place`` and the arm has arrived above it: the task
   then lowers the gift onto the palm without the camera (a held gift hides the palm) and releases it.

Positions are metres in the arm base frame; the target is where ``grasp_site`` should go (the task adds the hover
height above the palm).
"""

import enum
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from core.planning import IKPlanner


class FollowStatus(enum.Enum):
    FOLLOWING = "following"
    HOLDING = "holding"
    """No fresh target this tick; the arm stays where it is."""
    REFUSED = "refused"
    """The next step would break a limit or has no IK solution; the arm stays where it is."""
    PLACE = "place"
    """The hand has been still long enough with the gift above it: lower the gift onto it."""
    LOST = "lost"
    """No usable target for too long: give up and back out."""


@dataclass
class FollowConfig:
    zone_min: Tuple[float, float, float] = (0.30, -0.25, 0.08)
    """Lower corner of the handover zone, base frame, metres. Its z must keep the gift above the table."""
    zone_max: Tuple[float, float, float] = (0.60, 0.25, 0.40)
    """Upper corner of the handover zone."""
    max_speed: float = 0.12
    """Fastest the tool may move while following, m/s."""
    smoothing_seconds: float = 0.15
    """Time constant of the low-pass filter on the target."""
    stale_after_seconds: float = 0.3
    """A target older than this counts as no target."""
    give_up_after_seconds: float = 3.0
    """Without a usable target for this long, the follow ends as LOST."""
    still_seconds_to_place: float = 5.0
    """The hand must be still this long before the gift is lowered onto it."""
    arrived_within_metres: float = 0.01
    """The tool counts as above the hand when this close to the target."""


@dataclass
class FollowStep:
    joint_command: np.ndarray
    """The 6 arm joints to command this tick (the last command again when holding or refused)."""
    status: FollowStatus
    reason: str = ""


class HandFollower:
    def __init__(
        self,
        planner: IKPlanner,
        start_joint_positions: np.ndarray,
        joint_limits: np.ndarray,
        max_joint_speed: float,
        timestep_seconds: float,
        config: FollowConfig,
        table_floor_z: float,
    ) -> None:
        zone_min, zone_max = np.asarray(config.zone_min, float), np.asarray(config.zone_max, float)
        if np.any(zone_min >= zone_max):
            raise ValueError(
                f"the handover zone needs min < max on every axis, got {config.zone_min} {config.zone_max}"
            )
        if zone_min[2] < table_floor_z:
            raise ValueError(
                f"the handover zone's floor z={zone_min[2]:.3f} m is below the table floor z={table_floor_z:.3f} m"
            )
        self._planner = planner
        self._config = config
        self._zone_min, self._zone_max = zone_min, zone_max
        self._joint_limits = np.asarray(joint_limits, float)
        self._max_joint_step = max_joint_speed * timestep_seconds
        self._timestep_seconds = timestep_seconds
        self._smoothing = timestep_seconds / (config.smoothing_seconds + timestep_seconds)
        self._command = np.array(start_joint_positions[:6], float)
        start_pose = planner.fk(self._command)
        self._rotation = start_pose[:3, :3].copy()
        self._tool_position = start_pose[:3, 3].copy()
        self._filtered_target = self._tool_position.copy()
        self._seconds_without_target = 0.0

    @property
    def tool_position(self) -> np.ndarray:
        """Where the last command puts the tool (grasp_site), base frame."""
        return self._tool_position.copy()

    def _hold(self, status: FollowStatus, reason: str) -> FollowStep:
        self._seconds_without_target += self._timestep_seconds
        if self._seconds_without_target >= self._config.give_up_after_seconds:
            return FollowStep(self._command.copy(), FollowStatus.LOST, reason)
        return FollowStep(self._command.copy(), status, reason)

    def step(
        self, target: Optional[np.ndarray], target_age_seconds: float = 0.0, hand_still_seconds: float = 0.0
    ) -> FollowStep:
        if target is None or target_age_seconds > self._config.stale_after_seconds:
            return self._hold(FollowStatus.HOLDING, "no fresh hand target")
        clamped = np.clip(np.asarray(target, float), self._zone_min, self._zone_max)
        self._filtered_target += self._smoothing * (clamped - self._filtered_target)
        offset = self._filtered_target - self._tool_position
        distance = float(np.linalg.norm(offset))
        max_step = self._config.max_speed * self._timestep_seconds
        next_position = self._tool_position + (offset if distance <= max_step else offset * (max_step / distance))

        solution = self._planner.solve(next_position, self._rotation, self._command)
        if solution is None:
            return self._hold(FollowStatus.REFUSED, f"no IK solution at {np.round(next_position, 3).tolist()}")
        lower, upper = self._joint_limits[:, 0], self._joint_limits[:, 1]
        if np.any(solution < lower) or np.any(solution > upper):
            joint = int(np.argmax(np.maximum(lower - solution, solution - upper))) + 1
            return self._hold(FollowStatus.REFUSED, f"joint {joint} would leave its limits")
        if np.max(np.abs(solution - self._command)) > self._max_joint_step:
            return self._hold(FollowStatus.REFUSED, "the step needs a joint faster than the speed limit")

        self._command = solution
        self._tool_position = next_position
        self._seconds_without_target = 0.0
        has_arrived = float(np.linalg.norm(clamped - self._tool_position)) <= self._config.arrived_within_metres
        if has_arrived and hand_still_seconds >= self._config.still_seconds_to_place:
            return FollowStep(self._command.copy(), FollowStatus.PLACE)
        return FollowStep(self._command.copy(), FollowStatus.FOLLOWING)
