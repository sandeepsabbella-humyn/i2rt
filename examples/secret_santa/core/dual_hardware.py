"""Two real YAMs, each on its own CAN bus, driven through planned trajectories on one clock.

Arm A (at +y) is the first channel and arm B (at -y) the second. Every scenario that runs on hardware goes through
``run_on_hardware``: open both robots, ramp both to the first pose of their plan, wait for the operator's Enter, play
both plans in lock-step, and return both to that pose before closing (``close()`` zeroes torque and the arm sags).
"""

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Deque, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from core.planning import smooth_progress
from core.safe_descent import DescentConfig, descend_to_home, stop_on_termination_signals
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.robot import Robot
from i2rt.robots.utils import ArmType, GripperType

PARK_RAMP_SECONDS = 3.0
RETREAT_GRIPPER_OPEN_SECONDS = 1.0
RAMP_RATE_HZ = 50.0


class ArmStalled(RuntimeError):
    """An arm joint stayed far from its command: it is blocked (a hard stop, a collision, the table)."""


class GripNotConfirmed(RuntimeError):
    """The arms reached the grip barrier and the grippers never settled on the object."""


@dataclass
class GripCheck:
    """What 'closed on the object' means for a real gripper, which reports one position per arm.

    The jaws must have stopped short of fully closed (something is between them) and stayed still. Unlike the
    simulation, a real gripper cannot say that both fingers touch, only that the jaws have stalled.
    """

    closed_margin: float = 0.05
    """The gripper position (0 = fully closed, 1 = open) must stay above this: at 0 the jaws closed on nothing."""
    settle_seconds: float = 0.3
    motion_tolerance: float = 0.005
    """The gripper position may move at most this much over ``settle_seconds``."""


@dataclass
class HardwareOptions:
    enabled: bool = False
    """Drive real arms over CAN instead of simulating. Arm A is the first channel, arm B the second."""
    channels: Optional[Tuple[str, ...]] = None
    """The CAN channel of each arm, left arm first. None: the scenario's own default (``can0`` for one arm, ``can0 can1``
    for two)."""
    sim_robots: bool = False
    """With --hardware.enabled: use kinematic SimRobots instead of the CAN bus, to rehearse this code path."""
    playback_slowdown: float = 1.0
    """Play the plan this many times slower (2 = half speed). Use 2 or more for the first run."""
    stall_lag_radians: float = 0.5
    """Stop the run if an arm joint stays this far from its command for ``stall_ticks`` in a row. The PD lag of a
    healthy arm is under 0.4 rad even at the dance's top speed; a joint pushing on a stop is far beyond it."""
    stall_ticks: int = 25
    joint1_range_deg: Tuple[float, float] = (-150.0, 85.0)
    """The real arms' safe joint-1 range, degrees. Joint 1 on this rig was re-zeroed at "straight ahead", which moved
    its real range to about [-241, +89]; +85 keeps a margin from the stop. With --hardware.enabled every plan is refused
    if it leaves this range (or the model's own limits). A factory-zeroed YAM: -150 180."""
    grip_check: GripCheck = field(default_factory=GripCheck)


@dataclass
class GripBarrier:
    trajectory_index: int
    """Row at which both arms wait."""
    condition: Callable[[], bool]
    timeout_seconds: float = 5.0
    describe: Callable[[], str] = lambda: ""
    """What the condition saw, for the failure message."""


def resolve_channels(options: HardwareOptions, arm_count: Optional[int]) -> Tuple[str, ...]:
    """The channel of each arm: as given, or the default for ``arm_count`` arms. A wrong count is refused."""
    if options.channels is None:
        assert arm_count in (1, 2), "give --hardware.channels for this many arms"
        return ("can0",) if arm_count == 1 else ("can0", "can1")
    if arm_count is not None and len(options.channels) != arm_count:
        raise SystemExit(f"--hardware.channels needs {arm_count} channel(s), one per arm; got {len(options.channels)}")
    return tuple(options.channels)


def require_yam(arm_type: str) -> None:
    if arm_type != "yam":
        raise SystemExit(f"--hardware.enabled drives YAM arms only; there is no {arm_type} driver in this demo")


def ramp_together(robots: Sequence[Robot], targets: Sequence[np.ndarray], seconds: float) -> None:
    """Joint-space min-jerk move of every robot, on one clock, from wherever each is to its target."""
    starts = [np.array(robot.get_joint_pos(), dtype=float) for robot in robots]
    sample_count = max(int(seconds * RAMP_RATE_HZ), 2)
    for progress in smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:]):
        for robot, start, target in zip(robots, starts, targets, strict=True):
            robot.command_joint_pos(start + progress * (np.asarray(target, dtype=float) - start))
        time.sleep(1.0 / RAMP_RATE_HZ)


def play_together(
    robots: Sequence[Robot],
    trajectories: Sequence[np.ndarray],
    timestep_seconds: float,
    playback_slowdown: float = 1.0,
    barrier: Optional[GripBarrier] = None,
    stall_lag_radians: Optional[float] = None,
    stall_ticks: int = 25,
    checkpoint: Optional[Callable[[], float]] = None,
) -> None:
    """Stream every trajectory (T x 7) at the same instant, one row per ``timestep_seconds * playback_slowdown``.

    ``checkpoint`` is called before each row (``RunControl.checkpoint``): it may block to pause the arms, which hold
    their last row, and returns how long it blocked so the schedule shifts by that much; it may raise to stop them.

    With a ``barrier``, both arms hold the barrier row until its condition is true, then carry on from that row, so
    nothing is skipped. Raises ``GripNotConfirmed`` if the condition stays false for the barrier's timeout. The
    schedule is absolute, so a slow tick does not stretch the motion.
    """
    row_count = len(trajectories[0])
    assert all(len(trajectory) == row_count for trajectory in trajectories), "the arms' plans must be the same length"
    pace_seconds = timestep_seconds * playback_slowdown
    start_time, held_seconds, barrier_passed = time.monotonic(), 0.0, barrier is None
    lagging_ticks = [0] * len(robots)
    row = 0
    while row < row_count:
        if checkpoint is not None:
            held_seconds += checkpoint()
        for robot, trajectory in zip(robots, trajectories, strict=True):
            robot.command_joint_pos(trajectory[row])
        if stall_lag_radians is not None:
            lagging_ticks = _update_stall_counts(
                robots, trajectories, row, lagging_ticks, stall_lag_radians, stall_ticks
            )
        if barrier is not None and not barrier_passed and row == barrier.trajectory_index:
            if barrier.condition():
                barrier_passed = True
            elif held_seconds >= barrier.timeout_seconds:
                raise GripNotConfirmed(f"grip not confirmed after {barrier.timeout_seconds:.1f} s{barrier.describe()}")
            else:
                held_seconds += pace_seconds
                time.sleep(max(start_time + held_seconds + row * pace_seconds - time.monotonic(), 0.0))
                continue
        row += 1
        delay = start_time + held_seconds + row * pace_seconds - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def _update_stall_counts(
    robots: Sequence[Robot],
    trajectories: Sequence[np.ndarray],
    row: int,
    lagging_ticks: List[int],
    stall_lag_radians: float,
    stall_ticks: int,
) -> List[int]:
    """Count, per arm, the consecutive ticks a joint has been far from its command; raise ``ArmStalled`` at the limit."""
    updated = []
    for index, (robot, trajectory, count) in enumerate(zip(robots, trajectories, lagging_ticks, strict=True)):
        lag = np.abs(np.asarray(robot.get_joint_pos(), dtype=float)[:6] - trajectory[row][:6])
        count = count + 1 if lag.max() > stall_lag_radians else 0
        if count >= stall_ticks:
            joint = int(np.argmax(lag)) + 1
            raise ArmStalled(f"arm {index}: joint {joint} is {np.degrees(lag.max()):.0f} deg from its command")
        updated.append(count)
    return updated


def retreat_along_plan(
    robots: Sequence[Robot],
    trajectories: Sequence[np.ndarray],
    from_row: int,
    timestep_seconds: float,
    playback_slowdown: float = 1.0,
) -> None:
    """Open the grippers where they are, then walk each arm back along its own checked path to the first row."""
    open_commands = [np.append(trajectory[from_row][:-1], 1.0) for trajectory in trajectories]
    ramp_together(robots, open_commands, RETREAT_GRIPPER_OPEN_SECONDS)
    reversed_trajectories = [trajectory[from_row::-1].copy() for trajectory in trajectories]
    for reversed_trajectory in reversed_trajectories:
        reversed_trajectory[:, -1] = 1.0
    play_together(robots, reversed_trajectories, timestep_seconds, playback_slowdown)


class GripMonitor:
    """Decides, from each gripper's recent positions, whether every jaw set has stopped on the object."""

    def __init__(self, robots: Sequence[Robot], grip_check: GripCheck) -> None:
        self.robots = robots
        self.grip_check = grip_check
        self._history: List[Deque[Tuple[float, float]]] = [deque() for _ in robots]

    def describe(self) -> str:
        """The latest gripper position per arm and how far it moved over the settle window."""
        readings = []
        for index, history in enumerate(self._history):
            if history:
                positions = [position for _, position in history]
                readings.append(
                    f"arm {index}: gripper {positions[-1]:.3f}, moved {max(positions) - min(positions):.3f}"
                )
        return f" ({'; '.join(readings)}; needs above {self.grip_check.closed_margin} and still)"

    def __call__(self) -> bool:
        now = time.monotonic()
        settled = []
        for robot, history in zip(self.robots, self._history, strict=True):
            history.append((now, float(np.asarray(robot.get_joint_pos())[-1])))
            while len(history) > 1 and history[1][0] <= now - self.grip_check.settle_seconds:
                history.popleft()  # keeps the newest sample at least one window old as the anchor
            positions = [position for _, position in history]
            has_seen_long_enough = now - history[0][0] >= self.grip_check.settle_seconds
            is_still = max(positions) - min(positions) <= self.grip_check.motion_tolerance
            settled.append(has_seen_long_enough and is_still and positions[-1] > self.grip_check.closed_margin)
        return all(settled)


@contextmanager
def open_robots(
    options: HardwareOptions,
    gripper: GripperType,
    descent: Optional[DescentConfig] = None,
    arm_count: Optional[int] = None,
) -> Iterator[List[Robot]]:
    """Open the robots, one per channel (``arm_count`` arms, or as many as ``--hardware.channels`` names). On every way
    out (normal end, an error, Ctrl-C, ``kill``) the arms descend to the home pose before their torque is released,
    because ``close()`` lets an arm fall."""
    robots: List[Robot] = []
    with stop_on_termination_signals():
        try:
            for channel in resolve_channels(options, arm_count):
                robots.append(
                    get_yam_robot(
                        channel=channel,
                        arm_type=ArmType.YAM,
                        gripper_type=gripper,
                        sim=options.sim_robots,
                        zero_gravity_mode=False,
                    )
                )
            yield robots
        finally:
            try:
                descend_to_home(robots, descent)
            finally:
                for robot in robots:
                    robot.close()


def run_on_hardware(
    options: HardwareOptions,
    gripper: GripperType,
    trajectories: Sequence[np.ndarray],
    timestep_seconds: float,
    needs_grip_confirmation: bool = False,
    barrier_row: Optional[int] = None,
    barrier_timeout_seconds: Optional[float] = None,
) -> bool:
    """Run both plans on the arms; True if the run completed. Both arms are ramped to the first pose of their plan,
    then (after Enter) play together; whatever ends the run, they descend to the home pose before release.

    With ``needs_grip_confirmation`` both arms hold at ``barrier_row`` until both grips are confirmed, and give up after
    ``barrier_timeout_seconds``. Both are required then: a default would silently override the scenario's flag."""
    if needs_grip_confirmation and (barrier_row is None or barrier_timeout_seconds is None):
        raise ValueError("needs_grip_confirmation needs barrier_row and barrier_timeout_seconds")
    rest_commands = [trajectory[0] for trajectory in trajectories]
    channels = resolve_channels(options, len(trajectories))
    with open_robots(options, gripper, arm_count=len(trajectories)) as robots:
        barrier = None
        if needs_grip_confirmation:
            assert barrier_row is not None and barrier_timeout_seconds is not None
            condition = (lambda: True) if options.sim_robots else GripMonitor(robots, options.grip_check)
            describe = (lambda: "") if options.sim_robots else condition.describe  # type: ignore[attr-defined]
            barrier = GripBarrier(barrier_row, condition, barrier_timeout_seconds, describe)
        completed = False
        try:
            ramp_together(robots, rest_commands, PARK_RAMP_SECONDS)
            input(
                f"Both arms are at their first pose on {channels}. Clear the workspace, hand on the power "
                "switch. Press Enter to start (Ctrl-C stops and lowers them): "
            )
            play_together(
                robots,
                trajectories,
                timestep_seconds,
                options.playback_slowdown,
                barrier,
                options.stall_lag_radians,
                options.stall_ticks,
            )
            completed = True
        except GripNotConfirmed as failure:
            print(f"FAIL: {failure}; opening the grippers and backing out along the plan")
            retreat_along_plan(robots, trajectories, barrier_row or 0, timestep_seconds, options.playback_slowdown)
        except ArmStalled as stall:
            print(f"FAIL: {stall}; stopping and lowering the arms")
        except KeyboardInterrupt:
            print("interrupted; lowering the arms")
    return completed
