"""The hardware layer against fake robots: both arms on one clock, the grip barrier, and the way out of a failed grip."""

import numpy as np
import pytest
from core.dual_hardware import (
    GripBarrier,
    GripCheck,
    GripMonitor,
    GripNotConfirmed,
    play_together,
    ramp_together,
    require_yam,
    retreat_along_plan,
)

from i2rt.robots.utils import GripperType

TIMESTEP_SECONDS = 0.001


class FakeRobot:
    def __init__(self, start: np.ndarray, gripper_reading: float = 0.4) -> None:
        self.commands: list = []
        self.position = np.array(start, dtype=float)
        self.gripper_reading = gripper_reading

    def command_joint_pos(self, command: np.ndarray) -> None:
        self.commands.append(np.array(command, dtype=float))
        self.position = np.array(command, dtype=float)

    def get_joint_pos(self) -> np.ndarray:
        reading = self.position.copy()
        reading[-1] = self.gripper_reading
        return reading


def make_trajectory(rows: int, offset: float) -> np.ndarray:
    trajectory = np.zeros((rows, 7))
    trajectory[:, 0] = offset + np.arange(rows)
    trajectory[:, 6] = 0.0
    return trajectory


def test_both_arms_get_every_row_in_order() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.zeros(7))]
    trajectories = [make_trajectory(20, 0.0), make_trajectory(20, 100.0)]
    play_together(robots, trajectories, TIMESTEP_SECONDS)
    for robot, trajectory in zip(robots, trajectories, strict=True):
        assert np.array_equal(np.array(robot.commands), trajectory)


def test_plans_of_different_length_are_refused() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.zeros(7))]
    with pytest.raises(AssertionError):
        play_together(robots, [make_trajectory(5, 0.0), make_trajectory(6, 0.0)], TIMESTEP_SECONDS)


def test_barrier_holds_until_the_condition_then_skips_no_row() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.zeros(7))]
    trajectories = [make_trajectory(10, 0.0), make_trajectory(10, 100.0)]
    polls = []

    def condition() -> bool:
        polls.append(len(robots[0].commands))
        return len(polls) >= 4

    play_together(robots, trajectories, TIMESTEP_SECONDS, barrier=GripBarrier(5, condition, timeout_seconds=1.0))
    assert len(polls) == 4
    sent = np.array(robots[0].commands)[:, 0]
    assert list(sent[:6]) == [0, 1, 2, 3, 4, 5]
    assert list(sent[-5:]) == [5, 6, 7, 8, 9]
    assert set(sent[5:-4]) <= {5.0}, "while holding, the barrier row is all that is sent"
    assert set(np.array(robots[1].commands)[:, 0]) == set(100.0 + np.arange(10))


def test_barrier_that_never_opens_raises_and_never_goes_past_the_barrier() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.zeros(7))]
    trajectories = [make_trajectory(10, 0.0), make_trajectory(10, 0.0)]
    with pytest.raises(GripNotConfirmed):
        play_together(robots, trajectories, TIMESTEP_SECONDS, barrier=GripBarrier(5, lambda: False, 0.02))
    assert max(np.array(robots[0].commands)[:, 0]) == 5.0


def test_retreat_opens_the_grippers_then_walks_back_along_the_plan() -> None:
    robots = [FakeRobot(make_trajectory(10, 0.0)[5]), FakeRobot(make_trajectory(10, 0.0)[5])]
    trajectories = [make_trajectory(10, 0.0), make_trajectory(10, 100.0)]
    retreat_along_plan(robots, trajectories, 5, TIMESTEP_SECONDS)
    commands = np.array(robots[0].commands)
    assert commands[-1][0] == 0.0 and commands[-1][6] == 1.0
    assert np.all(np.diff(commands[-6:, 0]) == -1.0)


def test_ramp_ends_on_the_target_for_every_robot() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.ones(7))]
    targets = [np.full(7, 0.5), np.full(7, -0.5)]
    ramp_together(robots, targets, 0.1)
    for robot, target in zip(robots, targets, strict=True):
        assert np.allclose(robot.commands[-1], target)


@pytest.mark.parametrize(
    ("gripper_reading", "expected"),
    [(0.4, True), (0.01, False)],
    ids=["stalled on an object", "closed on nothing"],
)
def test_grip_monitor_needs_a_still_gripper_that_is_not_fully_closed(gripper_reading: float, expected: bool) -> None:
    import time

    robots = [FakeRobot(np.zeros(7), gripper_reading), FakeRobot(np.zeros(7), gripper_reading)]
    monitor = GripMonitor(robots, GripCheck(settle_seconds=0.05))
    assert monitor() is False, "a single sample is not enough to call it settled"
    time.sleep(0.06)
    assert monitor() is expected


def test_grip_monitor_rejects_a_moving_gripper() -> None:
    import time

    robot = FakeRobot(np.zeros(7), 0.2)
    monitor = GripMonitor([robot], GripCheck(settle_seconds=0.05))
    monitor()
    time.sleep(0.06)
    robot.gripper_reading = 0.3
    assert monitor() is False


def test_only_yam_arms_are_driven() -> None:
    require_yam("yam")
    with pytest.raises(SystemExit):
        require_yam("piper")


class StuckRobot(FakeRobot):
    """Accepts commands but its joint 1 never moves, like an arm pushing on a hard stop."""

    def command_joint_pos(self, command: np.ndarray) -> None:
        self.commands.append(np.array(command, dtype=float))

    def get_joint_pos(self) -> np.ndarray:
        return np.zeros(7)


def test_a_stuck_joint_stops_the_run_before_the_plan_ends() -> None:
    from core.dual_hardware import ArmStalled

    healthy, stuck = FakeRobot(np.zeros(7)), StuckRobot(np.zeros(7))
    with pytest.raises(ArmStalled):
        play_together(
            [healthy, stuck],
            [make_trajectory(200, 0.0), make_trajectory(200, 0.0)],
            TIMESTEP_SECONDS,
            stall_lag_radians=5.0,
            stall_ticks=10,
        )
    assert len(stuck.commands) < 200


def test_a_healthy_arm_never_trips_the_stall_guard() -> None:
    robots = [FakeRobot(np.zeros(7)), FakeRobot(np.zeros(7))]
    play_together(
        robots,
        [make_trajectory(60, 0.0), make_trajectory(60, 0.0)],
        TIMESTEP_SECONDS,
        stall_lag_radians=0.5,
        stall_ticks=10,
    )
    assert len(robots[0].commands) == 60


class ClosableRobot(FakeRobot):
    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("barrier_timeout_seconds", [2.0, 7.0])
def test_real_arms_give_up_on_the_grip_after_the_barrier_timeout_asked_for(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, barrier_timeout_seconds: float
) -> None:
    """``--barrier-timeout-seconds`` reaches the real arms' barrier: it used to be dropped there, so they always gave up
    after the built-in 5 s. Fully closed grippers (0.0) never count as a grip, so the barrier never opens."""
    import time

    from core import dual_hardware
    from core.dual_hardware import HardwareOptions, run_on_hardware

    robots = [ClosableRobot(np.zeros(7), gripper_reading=0.0), ClosableRobot(np.zeros(7), gripper_reading=0.0)]
    queued = list(robots)
    monkeypatch.setattr(dual_hardware, "get_yam_robot", lambda **_: queued.pop(0))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    trajectories = [make_trajectory(20, 0.0), make_trajectory(20, 0.0)]
    completed = run_on_hardware(
        HardwareOptions(enabled=True),
        GripperType.LINEAR_4310,
        trajectories,
        timestep_seconds=0.01,
        needs_grip_confirmation=True,
        barrier_row=10,
        barrier_timeout_seconds=barrier_timeout_seconds,
    )
    assert completed is False
    assert f"grip not confirmed after {barrier_timeout_seconds:.1f} s" in capsys.readouterr().out
    assert all(robot.closed for robot in robots)


def test_grip_confirmation_without_a_timeout_is_refused() -> None:
    from core.dual_hardware import HardwareOptions, run_on_hardware

    with pytest.raises(ValueError, match="barrier_timeout_seconds"):
        run_on_hardware(
            HardwareOptions(enabled=True),
            GripperType.LINEAR_4310,
            [make_trajectory(5, 0.0)] * 2,
            timestep_seconds=0.01,
            needs_grip_confirmation=True,
            barrier_row=2,
        )
