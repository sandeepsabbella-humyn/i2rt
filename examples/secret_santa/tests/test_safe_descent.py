"""The descent that runs before a real arm's torque is cut: both arms reach home together, the gripper is left alone,
a robot that has gone silent does not stop the others, and a kill takes the same path as Ctrl-C."""

import os
import signal

import numpy as np
import pytest
from core.safe_descent import (
    HOME_ARM_JOINT_POSITIONS,
    DescentConfig,
    descend_to_home,
    descent_seconds,
    stop_on_termination_signals,
)

FAST = DescentConfig(minimum_seconds=0.02, settle_seconds=0.0, rate_hz=500.0)


class FakeRobot:
    def __init__(
        self, joint_positions: np.ndarray, fails_to_command: bool = False, fails_to_read: bool = False
    ) -> None:
        self.position = np.array(joint_positions, dtype=float)
        self.commands: list = []
        self.fails_to_command = fails_to_command
        self.fails_to_read = fails_to_read

    def get_joint_pos(self) -> np.ndarray:
        if self.fails_to_read:
            raise RuntimeError("no answer")
        return self.position.copy()

    def command_joint_pos(self, command: np.ndarray) -> None:
        if self.fails_to_command:
            raise RuntimeError("no answer")
        self.commands.append(np.array(command, dtype=float))
        self.position = np.array(command, dtype=float)


def raised_pose(gripper: float) -> np.ndarray:
    return np.array([0.6, 1.2, 0.9, -0.5, 0.3, -0.4, gripper])


def test_every_arm_ends_at_home_with_its_gripper_untouched() -> None:
    robots = [FakeRobot(raised_pose(0.3)), FakeRobot(raised_pose(0.8))]
    descend_to_home(robots, FAST)
    for robot, gripper in zip(robots, (0.3, 0.8), strict=True):
        assert np.allclose(robot.position[:6], HOME_ARM_JOINT_POSITIONS)
        assert all(command[6] == gripper for command in robot.commands)


def test_arms_move_together_one_command_each_per_tick() -> None:
    robots = [FakeRobot(raised_pose(0.5)), FakeRobot(raised_pose(0.5))]
    descend_to_home(robots, FAST)
    assert len(robots[0].commands) == len(robots[1].commands)


def test_the_descent_never_exceeds_the_speed_limit() -> None:
    config = DescentConfig(max_joint_speed=2.0, minimum_seconds=0.05, settle_seconds=0.0, rate_hz=500.0)
    robot = FakeRobot(raised_pose(0.5))
    descend_to_home([robot], config)
    steps = np.diff(np.vstack([raised_pose(0.5), *robot.commands]), axis=0)[:, :6]
    assert np.abs(steps).max() * config.rate_hz <= config.max_joint_speed * 1.05


def test_a_longer_way_takes_longer() -> None:
    config = DescentConfig()
    assert descent_seconds(1.5, config) > descent_seconds(0.5, config) >= config.minimum_seconds


@pytest.mark.parametrize("failure", ["fails_to_read", "fails_to_command"])
def test_a_silent_robot_does_not_stop_the_other_arm(failure: str) -> None:
    broken = FakeRobot(raised_pose(0.5), **{failure: True})
    healthy = FakeRobot(raised_pose(0.5))
    descend_to_home([broken, healthy], FAST)
    assert np.allclose(healthy.position[:6], HOME_ARM_JOINT_POSITIONS)


def test_nothing_to_do_when_no_robot_answers() -> None:
    descend_to_home([FakeRobot(raised_pose(0.5), fails_to_read=True)], FAST)


def test_ctrl_c_is_ignored_while_descending_and_restored_after() -> None:
    before = signal.getsignal(signal.SIGINT)
    seen = []

    class InterruptedRobot(FakeRobot):
        def command_joint_pos(self, command: np.ndarray) -> None:
            seen.append(signal.getsignal(signal.SIGINT))
            super().command_joint_pos(command)

    descend_to_home([InterruptedRobot(raised_pose(0.5))], FAST)
    assert set(seen) == {signal.SIG_IGN}
    assert signal.getsignal(signal.SIGINT) == before


def test_a_kill_becomes_a_keyboard_interrupt_so_the_finally_blocks_run() -> None:
    ran_finally = []
    with pytest.raises(KeyboardInterrupt):
        with stop_on_termination_signals():
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                ran_finally.append(True)
    assert ran_finally == [True]
    assert signal.getsignal(signal.SIGTERM) != signal.SIG_IGN


def test_keeping_the_base_rotation_folds_the_arm_without_turning_it_round() -> None:
    facing_backwards = np.array([3.05, 1.2, 0.9, -0.5, 0.3, -0.4, 0.5])
    robot = FakeRobot(facing_backwards)
    config = DescentConfig(minimum_seconds=0.02, settle_seconds=0.0, rate_hz=500.0, keep_base_rotation=True)
    descend_to_home([robot], config)
    assert np.allclose(robot.position[1:6], 0.0)
    assert robot.position[0] == 3.05
    assert all(command[0] == 3.05 for command in robot.commands)
