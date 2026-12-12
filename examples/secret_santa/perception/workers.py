"""Two cameras on one PC: one process per arm's camera, each with its own share of the cores.

Each worker runs ``serve_camera`` for its arm: its own camera, detectors, CPU budget (``cpu_budget``) and link to its
arm's Jetson process. A worker hands the parent at most ten reports a second (``CameraReport``: the overlaid frame as
a JPEG, and the status) through a one-slot queue that keeps only the newest, so a slow reader (the browser UI) never
makes a worker wait or fall behind. Ctrl-C reaches every worker (they share the terminal); the parent then waits for
them to close their cameras.
"""

import multiprocessing
import queue
import sys
import time
from multiprocessing.process import BaseProcess
from typing import Callable, Dict, List, Optional

from core.prefixed_lines import PrefixedLines
from core.safe_descent import stop_on_termination_signals

from perception.perception_service import CameraReport, PerceptionArgs

SHUTDOWN_WAIT_SECONDS = 10.0


class NewestOnly:
    """A one-slot queue between processes: ``put`` replaces whatever is waiting. One writer, one reader."""

    def __init__(self, context: multiprocessing.context.BaseContext) -> None:
        self._queue = context.Queue(maxsize=1)

    def put(self, item: object) -> None:
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(item)
        except queue.Full:  # the reader has not taken the previous one yet, and it raced us: drop this one
            pass

    def take(self) -> Optional[object]:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None


def _worker_main(
    args: PerceptionArgs, camera_index: int, camera_count: int, reports: NewestOnly, stop: object
) -> None:
    side = args.arms[0]
    sys.stdout = PrefixedLines(sys.stdout, f"[{side:>5}] ")  # type: ignore[assignment]
    sys.stderr = PrefixedLines(sys.stderr, f"[{side:>5}] ")  # type: ignore[assignment]
    from perception.perception_service import serve_camera

    serve_camera(args, camera_index, camera_count, report=reports.put, should_stop=stop.is_set)  # type: ignore[attr-defined]


class CameraWorkers:
    """One spawned process per camera. ``latest(side)`` is that camera's newest report (None before the first)."""

    def __init__(self, cameras: List[PerceptionArgs]) -> None:
        context = multiprocessing.get_context("spawn")
        self._stop = context.Event()
        self._reports: Dict[str, NewestOnly] = {camera.arms[0]: NewestOnly(context) for camera in cameras}
        self._latest: Dict[str, Optional[CameraReport]] = {camera.arms[0]: None for camera in cameras}
        self.processes: List[BaseProcess] = [
            context.Process(
                target=_worker_main,
                args=(camera, index, len(cameras), self._reports[camera.arms[0]], self._stop),
                name=f"perception-{camera.arms[0]}",
            )
            for index, camera in enumerate(cameras)
        ]

    @property
    def sides(self) -> List[str]:
        return list(self._reports)

    def start(self) -> None:
        for process in self.processes:
            process.start()

    def latest(self, side: str) -> Optional[CameraReport]:
        newest = self._reports[side].take()
        if newest is not None:
            self._latest[side] = newest  # type: ignore[assignment]
        return self._latest[side]

    def any_alive(self) -> bool:
        return any(process.is_alive() for process in self.processes)

    def stop(self) -> int:
        """Ask every worker to stop, wait, and return the worse exit code."""
        self._stop.set()
        deadline = time.monotonic() + SHUTDOWN_WAIT_SECONDS
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=SHUTDOWN_WAIT_SECONDS)
        codes = [process.exitcode for process in self.processes]
        return max((abs(code) if code is not None else 1 for code in codes if code != 0), default=0)


def run_workers(cameras: List[PerceptionArgs], while_running: Optional[Callable[[CameraWorkers], None]] = None) -> int:
    """Run one worker per camera until they all exit or Ctrl-C. ``while_running`` (the browser UI) is called once the
    workers are started and should return when it is done; without it this just waits. Returns the exit code."""
    workers = CameraWorkers(cameras)
    with stop_on_termination_signals():  # a kill of this process stops the workers too, rather than orphaning them
        workers.start()
        try:
            if while_running is not None:
                while_running(workers)
            while workers.any_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("stopping the cameras ...", flush=True)
        return workers.stop()
