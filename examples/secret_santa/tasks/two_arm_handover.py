"""Two arms, each handing over on its own: one ``hand-handover`` process per arm, started and watched from here.

The Jetson sits between the arms. Each arm has its own person, wrist camera, CAN channel and link port, and picks
gifts from its outer side (the left arm from +y, the right from -y; see ``hand_handover.for_side``). Each process has
its own interpreter, so one arm's control thread never waits on the other's GIL, and one arm's fault stops only that
arm: the other carries on.

On real arms this asks for Enter once, when both arms are still at their look poses, and starts both; after that the
PC's browser UI starts, pauses and stops each arm. Ctrl-C reaches both processes (they share the terminal), and each
lowers its arm; a ``kill`` of this process is passed on to both. The exit code is the worse of the two.
"""

import multiprocessing
import sys
import time
from dataclasses import dataclass, field, replace
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Annotated, Dict, List, Optional, TextIO, Tuple

import numpy as np
import tyro
from core.dual_hardware import resolve_channels
from core.safe_descent import stop_on_termination_signals
from link.perception_client import JetsonLink
from link.protocol import SIDE_PORTS, Side

from tasks import hand_handover

SIDES: Tuple[Side, Side] = ("left", "right")
SHUTDOWN_WAIT_SECONDS = 30.0
"""How long the arms get to lower themselves after Ctrl-C before they are sent SIGTERM (which also lowers them)."""
SETTLED_RADIANS = 1e-3


@dataclass
class SideOptions:
    """What differs between the two arms besides the mirroring."""

    calibration: Optional[Path] = None
    """This arm's wrist-camera calibration (``wrist_camera.yml``)."""
    joint1_range_deg: Optional[Tuple[float, float]] = None
    """This arm's joint-1 range, if not ``--hardware.joint1-range-deg``."""


@dataclass
class Args(hand_handover.Args):
    """``hand-handover``'s flags, for both arms, plus what differs per arm. ``--hardware.channels`` names the left
    arm's channel first (default ``can0 can1``)."""

    left: SideOptions = field(default_factory=SideOptions)
    right: SideOptions = field(default_factory=SideOptions)


def side_args(args: Args, side: Side) -> hand_handover.Args:
    """The ``hand-handover`` flags of one arm."""
    options = args.left if side == "left" else args.right
    channels = resolve_channels(args.hardware, 2) if args.hardware.enabled else None
    hardware = replace(
        args.hardware,
        channels=(channels[SIDES.index(side)],) if channels is not None else None,
        joint1_range_deg=options.joint1_range_deg or args.hardware.joint1_range_deg,
    )
    shared = {name: getattr(args, name) for name in hand_handover.Args.__dataclass_fields__}
    shared.update(
        side=side,
        calibration=options.calibration,
        hardware=hardware,
        link=replace(args.link, port=SIDE_PORTS[side]),
        start_from=args.start_from or ("ui" if args.hardware.enabled else "auto"),
    )
    return hand_handover.Args(**shared)


class _PrefixedLines:
    """Prefixes every line a process prints with its arm, so the two arms' output can be told apart."""

    def __init__(self, stream: TextIO, prefix: str) -> None:
        self._stream, self._prefix, self._at_line_start = stream, prefix, True

    def write(self, text: str) -> int:
        for piece in text.splitlines(keepends=True):
            if self._at_line_start:
                self._stream.write(self._prefix)
            self._stream.write(piece)
            self._at_line_start = piece.endswith("\n")
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)  # isatty, fileno, encoding, ...: as the terminal's


def _run_one_arm(args: hand_handover.Args) -> None:
    sys.stdout = _PrefixedLines(sys.stdout, f"[{args.side:>5}] ")  # type: ignore[assignment]
    sys.stderr = _PrefixedLines(sys.stderr, f"[{args.side:>5}] ")  # type: ignore[assignment]
    hand_handover.run(args)


def exit_code_of(processes: List[BaseProcess]) -> int:
    """The worse of the processes' exit codes: any failure beats success, a signal counts as a failure."""
    codes = [process.exitcode for process in processes]
    failures = [abs(code) if code is not None else 1 for code in codes if code != 0]
    return max(failures, default=0)


def _wait_for_both_settled(links: Dict[Side, JetsonLink], processes: List[BaseProcess]) -> bool:
    """True once both arms answer, are stopped and have stopped moving (at their look poses); False if one exits."""
    previous: Dict[Side, Optional[np.ndarray]] = {side: None for side in links}
    while all(process.is_alive() for process in processes):
        settled = 0
        for side, link in links.items():
            state = link.latest_state()
            if state is None or state.run_state != "stopped":
                previous[side] = None
                continue
            joints = np.asarray(state.joint_positions)
            last = previous[side]
            if last is not None and np.abs(joints - last).max() < SETTLED_RADIANS:
                settled += 1
            previous[side] = joints
        if settled == len(links):
            return True
        time.sleep(0.5)
    return False


def _start_both_on_enter(processes: List[BaseProcess]) -> None:
    links = {side: JetsonLink("localhost", port=SIDE_PORTS[side]) for side in SIDES}
    try:
        if not _wait_for_both_settled(links, processes):
            return
        input("Both arms are at their look poses. Clear both workspaces, hand on the power switch. Press Enter: ")
        for side, link in links.items():
            reply = link.command("start")
            print(f"start {side}: {'started' if reply.accepted else 'refused: ' + reply.reason}", flush=True)
    finally:
        for link in links.values():
            link.close()


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    if args.viewer or args.video:
        raise SystemExit("two-arm-handover has no viewer or video: run `sim-viewer` beside it to watch both arms")
    if args.calibration is not None or args.side != "right" or args.link.port is not None:
        raise SystemExit("give each arm's calibration as --left.calibration / --right.calibration; the side and port "
                         "are set per arm")  # fmt: skip
    if args.hardware.enabled:
        resolve_channels(args.hardware, 2)  # refuses a wrong number of channels before anything starts
    arm_args = [side_args(args, side) for side in SIDES]
    if args.dry_run:
        for one in arm_args:
            print(f"--- {one.side} arm ---")
            hand_handover.run(one)
        return
    context = multiprocessing.get_context("spawn")
    processes: List[BaseProcess] = [
        context.Process(target=_run_one_arm, args=(one,), name=f"hand-handover-{one.side}") for one in arm_args
    ]
    with stop_on_termination_signals():
        try:
            for process in processes:
                process.start()
            if args.hardware.enabled and arm_args[0].start_from == "ui" and args.start_from is None:
                _start_both_on_enter(processes)
            for process in processes:
                process.join()
        except KeyboardInterrupt as interrupt:
            if str(interrupt).startswith("terminated by signal"):  # a kill of this process: the arms got no signal
                for process in processes:
                    if process.is_alive():
                        process.terminate()
            print("interrupted; both arms are lowering themselves", flush=True)
            _wait_then_terminate(processes)
    raise SystemExit(exit_code_of(processes))


def _wait_then_terminate(processes: List[BaseProcess]) -> None:
    deadline = time.monotonic() + SHUTDOWN_WAIT_SECONDS
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            print(f"{process.name} did not exit; sending it SIGTERM", flush=True)
            process.terminate()
            process.join(timeout=SHUTDOWN_WAIT_SECONDS)
