"""Run the camera person trigger in its own process, so the detector never shares a GIL with an arm's control thread.

In one process, YOLO's Python-side work and the frame reader hold the GIL often enough to delay the 1 kHz control
thread of ``MotorChainRobot``; on the Jetson that made motors fail to enable (see the CHANGELOG). A spawned process has
its own interpreter, so the arm's process only waits on a pipe, which releases the GIL.

The child builds the trigger from ``factory(**factory_kwargs)`` (``CameraPersonTrigger`` by default) and then serves one
request at a time. Messages, parent -> child::

    ("wait",)          run trigger.wait(); reply ("done", True) on a person, ("done", False) if stopped
    ("wait_clear",)    run trigger.wait_clear(); reply ("done", None)
    ("close",)         close the trigger and exit

and child -> parent: ``("ready",)`` once the trigger is built, ``("init_error", text)`` if building it raised, and
``("error", text)`` if a request raised. A request in progress stops as soon as anything arrives on the control pipe,
or the parent disappears, so closing never waits on a person walking past. The child ignores SIGINT: a Ctrl-C reaches
the parent, whose shutdown closes the child.
"""

import multiprocessing
import signal
import time
import traceback
from multiprocessing.connection import Connection
from typing import Any, Callable, Dict, Optional

_SPAWN = multiprocessing.get_context("spawn")  # never fork: the parent may already run CAN and control threads
_PARENT_POLL_SECONDS = 0.1
_CLOSE_TIMEOUT_SECONDS = 5.0


class DetectorProcessError(RuntimeError):
    """The detector process failed to start, raised, or exited."""


def _default_factory(**factory_kwargs: Any) -> Any:
    from perception.person_trigger import CameraPersonTrigger

    return CameraPersonTrigger(**factory_kwargs)


def _child_main(
    to_parent: Connection, from_parent: Connection, factory: Callable[..., Any], factory_kwargs: Dict[str, Any]
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        trigger = factory(**factory_kwargs)
    except BaseException:
        to_parent.send(("init_error", traceback.format_exc()))
        return
    to_parent.send(("ready",))
    try:
        while True:
            try:
                request = from_parent.recv()[0]
            except EOFError:  # the parent is gone
                return
            if request == "close":
                return
            try:
                result = getattr(trigger, request)(should_stop=from_parent.poll)
            except Exception:
                to_parent.send(("error", traceback.format_exc()))
                continue
            to_parent.send(("done", result))
    finally:
        trigger.close()


class PersonTriggerProcess:
    """``wait`` / ``wait_clear`` / ``close`` like ``CameraPersonTrigger``, with the trigger in a spawned process.

    Construction blocks until the child has built the trigger (opened the camera, loaded and warmed up the detector),
    at most ``start_timeout_seconds``, and re-raises its failure as ``DetectorProcessError``.
    """

    def __init__(
        self,
        factory: Callable[..., Any] = _default_factory,
        start_timeout_seconds: float = 300.0,
        **factory_kwargs: Any,
    ) -> None:
        self._to_child, child_from_parent = _SPAWN.Pipe()
        child_to_parent, self._from_child = _SPAWN.Pipe()
        self._process = _SPAWN.Process(
            target=_child_main,
            args=(child_to_parent, child_from_parent, factory, factory_kwargs),
            name="person-detector",
            daemon=True,
        )
        self._process.start()
        child_to_parent.close()
        child_from_parent.close()
        self._closed = False
        try:
            reply = self._receive(timeout_seconds=start_timeout_seconds, doing="starting")
        except BaseException:
            self.close()
            raise
        if reply[0] == "init_error":
            self.close()
            raise DetectorProcessError(f"the person detector failed to start:\n{reply[1]}")

    def _receive(self, timeout_seconds: Optional[float], doing: str) -> tuple:
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        while not self._from_child.poll(_PARENT_POLL_SECONDS):
            if not self._process.is_alive() and not self._from_child.poll():
                raise DetectorProcessError(
                    f"the person detector process exited (code {self._process.exitcode}) while {doing}"
                )
            if deadline is not None and time.monotonic() > deadline:
                raise DetectorProcessError(f"the person detector took over {timeout_seconds:.0f} s {doing}")
        try:
            return self._from_child.recv()
        except EOFError:
            raise DetectorProcessError(f"the person detector process exited while {doing}") from None

    def _request(self, request: str) -> Any:
        if self._closed:
            raise DetectorProcessError("the person detector is closed")
        self._to_child.send((request,))
        reply = self._receive(timeout_seconds=None, doing=f"running {request}")
        if reply[0] == "error":
            raise DetectorProcessError(f"the person detector raised during {request}:\n{reply[1]}")
        return reply[1]

    def wait(self) -> bool:
        return bool(self._request("wait"))

    def wait_clear(self) -> None:
        self._request("wait_clear")

    def close(self) -> None:
        """Ask the child to stop whatever it is doing and exit; terminate it if it has not within a few seconds."""
        if self._closed:
            return
        self._closed = True
        try:
            self._to_child.send(("close",))
        except (BrokenPipeError, OSError):
            pass
        self._process.join(_CLOSE_TIMEOUT_SECONDS)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(_CLOSE_TIMEOUT_SECONDS)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._to_child.close()
        self._from_child.close()
