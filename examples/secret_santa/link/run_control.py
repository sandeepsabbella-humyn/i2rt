"""Start, pause and stop an arm's task from outside it (the PC's browser UI, or Enter on the Jetson's terminal).

The task calls ``RunControl.checkpoint()`` before every row it sends to the arm. While paused, ``checkpoint`` blocks:
no new command is sent, so the arm holds the last one. A stop makes ``checkpoint`` raise ``RunStopped`` at the next
row, and the task brings the arm back to its waiting pose and waits for Start. None of this is a safety stop: the
hardware e-stop is.
"""

import threading
import time
from enum import Enum
from typing import Callable, Literal, Tuple

Action = Literal["start", "pause", "resume", "stop", "run_once"]
CHECK_SECONDS = 0.02


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # looked up at call time, so a test that replaces time.sleep reaches this too


class RunState(str, Enum):
    STOPPED = "stopped"
    """At the waiting pose, doing nothing until Start or Run once."""
    RUNNING = "running"
    PAUSED = "paused"
    """Holding wherever it was; Resume carries on from there, Stop ends the handover."""


class RunStopped(Exception):
    """Raised by ``checkpoint`` once a stop was asked for: the task unwinds to its waiting pose."""


class RunControl:
    """Thread-safe: the link's server thread calls ``command``, the task's thread calls the rest."""

    def __init__(self, running: bool = False, sleep: Callable[[float], None] = _sleep) -> None:
        self._lock = threading.Lock()
        self._state = RunState.RUNNING if running else RunState.STOPPED
        self._stop_requested = False
        self._once = False
        self._sleep = sleep
        self._clock = time.monotonic

    @property
    def state(self) -> RunState:
        with self._lock:
            return self._state

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def command(self, action: str) -> Tuple[bool, str]:
        """Apply one action. Returns (accepted, reason); a refused action changes nothing."""
        with self._lock:
            state = self._state
            if action in ("start", "run_once"):
                if state != RunState.STOPPED:
                    return False, f"already {state.value}"
                if self._stop_requested:
                    return False, "still stopping: wait until the arm is back at its waiting pose"
                self._state, self._once = RunState.RUNNING, action == "run_once"
            elif action == "pause":
                if state != RunState.RUNNING:
                    return False, f"cannot pause while {state.value}"
                self._state = RunState.PAUSED
            elif action == "resume":
                if state != RunState.PAUSED:
                    return False, f"cannot resume while {state.value}"
                self._state = RunState.RUNNING
            elif action == "stop":
                if state == RunState.STOPPED:
                    return False, "already stopped"
                self._state, self._stop_requested = RunState.STOPPED, True
            else:
                return False, f"unknown action {action!r}"
            return True, ""

    def checkpoint(self) -> float:
        """Call before each row sent to the arm. Blocks while paused; raises ``RunStopped`` after a stop. Returns how
        long it blocked, seconds, so a timed schedule can shift by that much."""
        started = self._clock()
        while True:
            with self._lock:
                if self._stop_requested:
                    raise RunStopped("stopped from the run control")
                if self._state != RunState.PAUSED:
                    return self._clock() - started
            self._sleep(CHECK_SECONDS)

    def stopped_and_settled(self) -> None:
        """The task calls this once the arm is back at its waiting pose after a stop: Start is accepted again."""
        with self._lock:
            self._stop_requested = False
            self._state = RunState.STOPPED

    def finished_handover(self) -> None:
        """The task calls this after each handover: a Run once stops here."""
        with self._lock:
            if self._once and self._state == RunState.RUNNING:
                self._state, self._once = RunState.STOPPED, False

    def wait_until_running(self) -> None:
        while self.state != RunState.RUNNING:
            self._sleep(CHECK_SECONDS)
