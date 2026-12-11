"""The person trigger in its own process, driven with fake triggers: no camera or detector needed.

The fakes are module-level classes because the spawned child imports them by name.
"""

import os
import time
from pathlib import Path
from typing import Callable

import pytest
from perception.person_trigger import CameraPersonTrigger
from perception.person_trigger_process import DetectorProcessError, PersonTriggerProcess


class FakeTrigger:
    """Sees a person ``person_after_seconds`` after each wait starts (never, if negative). Writes ``closed_marker`` when
    closed, so the test can tell the child closed it."""

    def __init__(self, closed_marker: str, person_after_seconds: float = 0.0) -> None:
        self._closed_marker, self._person_after_seconds = closed_marker, person_after_seconds

    def wait(self, should_stop: Callable[[], bool]) -> bool:
        started = time.monotonic()
        while not should_stop():
            if 0.0 <= self._person_after_seconds <= time.monotonic() - started:
                return True
            time.sleep(0.01)
        return False

    def wait_clear(self, should_stop: Callable[[], bool]) -> None:
        return None

    def close(self) -> None:
        Path(self._closed_marker).write_text("closed")


class TriggerThatCannotOpenItsCamera:
    def __init__(self) -> None:
        raise RuntimeError("cannot open camera source 7")


class TriggerThatRaises(FakeTrigger):
    def wait(self, should_stop: Callable[[], bool]) -> bool:
        raise ValueError("the detector returned garbage")


class TriggerThatCrashes(FakeTrigger):
    def wait(self, should_stop: Callable[[], bool]) -> bool:
        os._exit(3)


def test_wait_returns_when_the_child_sees_a_person(tmp_path: Path) -> None:
    marker = tmp_path / "closed"
    trigger = PersonTriggerProcess(FakeTrigger, closed_marker=str(marker), person_after_seconds=0.2)
    try:
        assert trigger.wait() is True
        trigger.wait_clear()
        assert trigger.wait() is True  # it serves request after request
    finally:
        trigger.close()
    assert marker.read_text() == "closed"


def test_close_stops_a_wait_in_progress(tmp_path: Path) -> None:
    """Closing must not wait for a person: the child stops its wait and closes its camera."""
    marker = tmp_path / "closed"
    trigger = PersonTriggerProcess(FakeTrigger, closed_marker=str(marker), person_after_seconds=-1.0)
    trigger._to_child.send(("wait",))  # what wait() sends, without blocking the test on the reply
    time.sleep(0.3)
    started = time.monotonic()
    trigger.close()
    assert time.monotonic() - started < 2.0
    assert marker.read_text() == "closed"
    assert not trigger._process.is_alive()


def test_a_failure_to_start_is_raised_in_the_parent() -> None:
    with pytest.raises(DetectorProcessError, match="cannot open camera source 7"):
        PersonTriggerProcess(TriggerThatCannotOpenItsCamera)


def test_an_error_during_wait_is_raised_in_the_parent(tmp_path: Path) -> None:
    trigger = PersonTriggerProcess(TriggerThatRaises, closed_marker=str(tmp_path / "closed"))
    try:
        with pytest.raises(DetectorProcessError, match="the detector returned garbage"):
            trigger.wait()
    finally:
        trigger.close()


def test_a_crashed_child_is_reported_instead_of_waiting_forever(tmp_path: Path) -> None:
    trigger = PersonTriggerProcess(TriggerThatCrashes, closed_marker=str(tmp_path / "closed"))
    try:
        with pytest.raises(DetectorProcessError, match="exited"):
            trigger.wait()
    finally:
        trigger.close()


def test_the_camera_trigger_stops_waiting_when_asked() -> None:
    """``should_stop`` ends a wait even while the camera sends nothing, which is when closing matters most."""
    trigger = CameraPersonTrigger.__new__(CameraPersonTrigger)
    trigger._stamped_frame, trigger._frame_count, trigger._consumed_frame_count = None, 0, 0
    trigger._last_frame_time = trigger._last_restart = time.monotonic()
    trigger._stall_seconds, trigger._stalled, trigger._uses_ffmpeg = 3.0, False, False
    stop_after = time.monotonic() + 0.2
    assert trigger.wait(should_stop=lambda: time.monotonic() > stop_after) is False
    trigger.wait_clear(should_stop=lambda: True)
