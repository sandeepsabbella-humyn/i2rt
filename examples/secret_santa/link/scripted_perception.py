"""A stand-in for the PC in simulation: answers each phase from a script instead of a camera.

It speaks the real protocol through two callables, so the same script drives the Jetson side over a real localhost
``portal`` link (``JetsonLink``) or straight into its inbox in tests. It tests the Jetson's state machine, planning,
following and safety, **not** the detectors (those have their own tests).

The script: a person stands in the region of interest from ``person_arrival_seconds`` until the gripper opens over
their hand (then they leave), holding a hand out unless ``holds_hand_out`` is False; the gifts lie where ``gifts`` says; the open hand appears at ``hand_start`` while the arm looks for it,
and moves in a straight line to ``hand_rest`` over ``hand_travel_seconds`` once the follow starts, then keeps still.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from link.protocol import GiftSighting, HandSighting, PerceptionMessage, Phase, StateMessage


@dataclass
class PerceptionScript:
    person_arrival_seconds: float = 1.0
    holds_hand_out: bool = True
    gifts: List[GiftSighting] = field(default_factory=list)
    hand_start: Tuple[float, float, float] = (0.36, 0.05, 0.10)
    hand_rest: Tuple[float, float, float] = (0.38, -0.03, 0.09)
    hand_travel_seconds: float = 2.0
    palm_width_metres: float = 0.085
    rate_hz: float = 30.0


class ScriptedPerception:
    def __init__(
        self,
        script: PerceptionScript,
        get_state: Callable[[], Optional[StateMessage]],
        publish: Callable[[PerceptionMessage], None],
        to_jetson_time: Callable[[float], Optional[float]],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._script = script
        self._get_state, self._publish, self._to_jetson_time, self._clock = get_state, publish, to_jetson_time, clock
        self._started = clock()
        self._follow_started: Optional[float] = None
        self._find_hand_started: Optional[float] = None
        self._released = False
        self._sequence = 0
        self._stop_requested = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "ScriptedPerception":
        self._thread = threading.Thread(target=self._run, name="scripted-perception", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop_requested:
            message = self.message_now()
            if message is not None:
                self._publish(message)
            time.sleep(1.0 / self._script.rate_hz)

    def message_now(self) -> Optional[PerceptionMessage]:
        """What the PC would publish for the frame taken now, or None when there is nothing to say yet."""
        state = self._get_state()
        now = self._clock()
        frame_time = self._to_jetson_time(now)
        if state is None or frame_time is None:
            return None
        phase = state.phase
        if phase != Phase.FOLLOW_HAND:
            self._follow_started = None
        if phase != Phase.FIND_HAND:
            self._find_hand_started = None
        if phase == Phase.IDLE:
            return None
        if phase == Phase.FOLLOW_HAND and state.gripper_position > 0.5:
            self._released = True  # the gripper opened over the hand: the person takes the gift and leaves
        self._sequence += 1
        fields: dict = {"sequence": self._sequence, "phase": phase, "frame_time_jetson_seconds": frame_time}
        person_present = now - self._started >= self._script.person_arrival_seconds and not self._released
        if phase in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):
            fields["person_in_roi"] = person_present
            fields["hand_held_out"] = person_present and self._script.holds_hand_out
        elif phase == Phase.FIND_GIFTS:
            fields["gifts"] = list(self._script.gifts)
        elif phase == Phase.FIND_HAND:
            if self._find_hand_started is None:
                self._find_hand_started = now
            fields["hand"] = self._hand(
                np.array(self._script.hand_start), still_for_seconds=now - self._find_hand_started
            )
        elif phase == Phase.FOLLOW_HAND:
            if self._follow_started is None:
                self._follow_started = now
            progress = min((now - self._follow_started) / self._script.hand_travel_seconds, 1.0)
            position = np.array(self._script.hand_start) + progress * (
                np.array(self._script.hand_rest) - np.array(self._script.hand_start)
            )
            arrived_at = self._follow_started + self._script.hand_travel_seconds
            fields["hand"] = self._hand(position, still_for_seconds=max(0.0, now - arrived_at))
        return PerceptionMessage(**fields)

    def _hand(self, position: np.ndarray, still_for_seconds: float) -> HandSighting:
        return HandSighting(
            palm_position=tuple(float(value) for value in position),  # type: ignore[arg-type]
            palm_normal=(0.0, 0.0, 1.0),
            is_flat_open=True,
            palm_width_metres=self._script.palm_width_metres,
            depth_source="triangulated",
            still_for_seconds=still_for_seconds,
            confidence=0.95,
        )

    def stop(self) -> None:
        self._stop_requested = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
