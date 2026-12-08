"""Controlled descent of real arms to the home pose before their torque is cut.

``robot.close()`` zeroes every motor's torque, so an arm still raised when it is released falls. Import
``descend_to_home`` and call it before ``close()`` (``core.dual_hardware.open_robots`` already does), and wrap the work
in ``stop_on_termination_signals`` so a ``kill`` takes the same path as Ctrl-C.

Home is every arm joint at 0, the folded pose a YAM rests in. The gripper is left where it is: opening it mid-carry
would drop what it holds. The move is a joint-space min-jerk ramp at a limited speed. It is not collision-checked,
because it has to work from any pose the run stopped in; every scenario's poses are folded-friendly, so the ramp runs
toward the base.
"""

import logging
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import FrameType
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from core.planning import smooth_progress
from i2rt.robots.robot import Robot

logger = logging.getLogger(__name__)

ARM_JOINT_COUNT = 6
HOME_ARM_JOINT_POSITIONS = np.zeros(ARM_JOINT_COUNT)
MIN_JERK_PEAK_TO_MEAN_SPEED = 1.875


@dataclass
class DescentConfig:
    max_joint_speed: float = 0.5
    """Peak joint speed of the descent, rad/s."""
    minimum_seconds: float = 2.0
    settle_seconds: float = 0.5
    """Hold at home this long, so the arm has stopped before the torque goes."""
    rate_hz: float = 50.0
    keep_base_rotation: bool = False
    """Fold joints 2-6 to home but leave joint 1 where it is, so an arm facing backwards descends still facing
    backwards instead of swinging round to face forward."""


def descent_seconds(travel_radians: float, config: DescentConfig) -> float:
    return max(travel_radians * MIN_JERK_PEAK_TO_MEAN_SPEED / config.max_joint_speed, config.minimum_seconds)


def descend_to_home(robots: Sequence[Robot], config: Optional[DescentConfig] = None) -> None:
    """Move every robot's arm joints to home on one clock, then hold. Never raises: a robot that cannot be read or
    commanded is skipped, so the others still come down and every caller can go on to ``close()``.

    Ctrl-C is ignored while it runs (when called from the main thread): a second interrupt must not leave an arm
    raised with its torque about to go.
    """
    config = config or DescentConfig()
    with _ignoring_interrupts():
        starts = {}
        for index, robot in enumerate(robots):
            try:
                starts[index] = np.array(robot.get_joint_pos(), dtype=float)
            except Exception as error:
                logger.error("descent: cannot read robot %d (%s); leaving it as it is", index, error)
        if not starts:
            return
        targets = {}
        for index, start in starts.items():
            home = HOME_ARM_JOINT_POSITIONS.copy()
            if config.keep_base_rotation:
                home[0] = start[0]
            targets[index] = np.concatenate([home, start[ARM_JOINT_COUNT:]])
        travel = max(
            float(np.max(np.abs(start[:ARM_JOINT_COUNT] - targets[index][:ARM_JOINT_COUNT])))
            for index, start in starts.items()
        )
        seconds = descent_seconds(travel, config)
        print(f"descending to the home pose over {seconds:.1f} s", flush=True)
        failed = set()
        for progress in smooth_progress(np.linspace(0.0, 1.0, max(int(seconds * config.rate_hz), 2) + 1)[1:]):
            for index, start in starts.items():
                if index in failed:
                    continue
                try:
                    robots[index].command_joint_pos(start + progress * (targets[index] - start))
                except Exception as error:
                    logger.error("descent: robot %d stopped answering (%s)", index, error)
                    failed.add(index)
            time.sleep(1.0 / config.rate_hz)
        time.sleep(config.settle_seconds)


@contextmanager
def _ignoring_interrupts() -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextmanager
def stop_on_termination_signals() -> Iterator[None]:
    """Make SIGTERM and SIGHUP (``kill``, a closed terminal) raise ``KeyboardInterrupt`` like Ctrl-C, so the
    ``finally`` blocks around the run, and with them the descent, execute."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def raise_keyboard_interrupt(signal_number: int, frame: Optional[FrameType]) -> None:
        raise KeyboardInterrupt(f"terminated by signal {signal_number}")

    handler: Callable[[int, Optional[FrameType]], None] = raise_keyboard_interrupt
    previous = {number: signal.signal(number, handler) for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for number, old_handler in previous.items():
            signal.signal(number, old_handler)
