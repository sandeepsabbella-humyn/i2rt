"""The single arm's real-arm path against a fake robot: the stall guard, and the way down whatever ends the run."""

import time
from typing import List, Optional

import numpy as np
import pytest
from core import dual_hardware
from core.dual_hardware import HardwareOptions
from core.planning import PlannedTrajectory
from perception.person_trigger_process import DetectorProcessError
from tasks.gift_handover import Args, _run_on_robot

from i2rt.robots.utils import GripperType

PARK_JOINTS = np.array([0.0, 0.6, 0.8, 0.2, 0.0, 0.0])
HOLDING = 0.3
"""Gripper reading while it holds the gift (0 = closed, 1 = open)."""


class FakeRobot:
    """Follows every command exactly, except a ``stuck_joint`` that stays where it started. Optionally raises
    KeyboardInterrupt (a Ctrl-C) on one command."""

    def __init__(self, stuck_joint: Optional[int] = None, interrupt_on_command: Optional[int] = None) -> None:
        self.position = np.append(PARK_JOINTS, 1.0)
        self.commands: List[np.ndarray] = []
        self.closed = False
        self._stuck_joint = stuck_joint
        self._stuck_value = self.position[stuck_joint] if stuck_joint is not None else None
        self._interrupt_on_command = interrupt_on_command

    def command_joint_pos(self, command: np.ndarray) -> None:
        if self._interrupt_on_command is not None and len(self.commands) == self._interrupt_on_command:
            self._interrupt_on_command = None
            raise KeyboardInterrupt
        self.commands.append(np.array(command, dtype=float))
        self.position = np.array(command, dtype=float)
        if self._stuck_joint is not None:
            self.position[self._stuck_joint] = self._stuck_value

    def get_joint_pos(self) -> np.ndarray:
        return self.position.copy()

    def close(self) -> None:
        self.closed = True


class OneShotTrigger:
    def __init__(self) -> None:
        self.closed = False

    def wait(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True


class TriggerWhoseDetectorDies(OneShotTrigger):
    def wait(self) -> bool:
        raise DetectorProcessError("the person detector process exited (code -9) while running wait")


def handover_trajectory() -> PlannedTrajectory:
    """Park, reach out with joint 2 by 1 rad, close the gripper on the gift and hold it there."""
    sample_count = 100
    joint_positions = np.repeat(np.append(PARK_JOINTS, 1.0)[None, :], sample_count, axis=0)
    joint_positions[:, 1] += np.linspace(0.0, 1.0, sample_count)
    joint_positions[sample_count // 2 :, 6] = HOLDING
    return PlannedTrajectory(joint_positions, ["carry"] * sample_count, 0.02)


@pytest.fixture
def robot_factory(monkeypatch: pytest.MonkeyPatch) -> List[FakeRobot]:
    """``get_yam_robot`` hands out the next queued fake robot; no time passes in sleeps; Enter is pressed."""
    queued: List[FakeRobot] = []
    monkeypatch.setattr(dual_hardware, "get_yam_robot", lambda **_: queued.pop(0))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    return queued


def run(robot: FakeRobot, robot_factory: List[FakeRobot], trigger: Optional[object] = None) -> bool:
    robot_factory.append(robot)
    args = Args(hardware=HardwareOptions(enabled=True, sim_robots=True), once=True)
    return _run_on_robot(args, GripperType.LINEAR_4310, PARK_JOINTS, handover_trajectory(), trigger)


def assert_lowered_holding(robot: FakeRobot, gripper: float) -> None:
    """Released at home (joints 1-6 at 0) with the gripper as it was: opening it would drop the gift."""
    assert robot.closed
    assert np.allclose(robot.commands[-1][:6], 0.0)
    assert robot.commands[-1][6] == pytest.approx(gripper)


def test_a_handover_ends_at_home_without_opening_the_gripper(robot_factory: List[FakeRobot]) -> None:
    robot = FakeRobot()
    assert run(robot, robot_factory) is True
    last_planned_row = max(
        index
        for index, command in enumerate(robot.commands)
        if np.allclose(command, handover_trajectory().joint_positions[-1])
    )
    assert all(command[6] == pytest.approx(HOLDING) for command in robot.commands[last_planned_row:])
    assert_lowered_holding(robot, HOLDING)


def test_a_stuck_joint_stops_the_handover_and_lowers_the_arm(robot_factory: List[FakeRobot]) -> None:
    robot = FakeRobot(stuck_joint=1)
    assert run(robot, robot_factory) is False
    last_planned_row = handover_trajectory().joint_positions[-1]
    assert not any(np.allclose(command, last_planned_row) for command in robot.commands)  # stopped before the end
    assert robot.closed and np.allclose(robot.commands[-1][[0, 2, 3, 4, 5]], 0.0)


def test_ctrl_c_mid_carry_lowers_the_arm_holding_the_gift(robot_factory: List[FakeRobot]) -> None:
    ramp_commands = 151 + 75  # the 3 s ramp to the look pose and the 1.5 s wrist ramp, at 50 Hz
    robot, trigger = FakeRobot(interrupt_on_command=ramp_commands + 80), OneShotTrigger()
    assert run(robot, robot_factory, trigger) is True
    assert trigger.closed
    assert_lowered_holding(robot, HOLDING)


def test_a_detector_that_dies_stops_the_run_and_lowers_the_arm(robot_factory: List[FakeRobot]) -> None:
    """The arm is at its look pose, gripper open, when the detector process dies: the error stops the run, and the arm
    still goes down before its torque is released."""
    robot, trigger = FakeRobot(), TriggerWhoseDetectorDies()
    with pytest.raises(DetectorProcessError, match="exited"):
        run(robot, robot_factory, trigger)
    assert trigger.closed
    assert_lowered_holding(robot, 1.0)
