"""The Jetson's end of the link: serves the arm's state and keeps the newest perception from the PC.

The Jetson never waits on the PC. It asks ``PerceptionInbox.latest(phase, max_age_seconds)`` and gets the newest
message for that phase if it is fresh enough, else None, and decides for itself what None means (hold, then back out).
If the PC stops sending, messages simply age out.
"""

import threading
import time
from typing import Callable, List, Optional

import portal
from pydantic import ValidationError

from link.protocol import (
    DEFAULT_PORT,
    PROTOCOL_VERSION,
    RECENT_CUES,
    Cue,
    LinkReply,
    PerceptionMessage,
    Phase,
    StateMessage,
)


class PerceptionInbox:
    """The newest valid ``PerceptionMessage``. Thread-safe: the server's thread writes, the task's thread reads."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: Optional[PerceptionMessage] = None
        self.refused_count = 0
        self.last_refusal = ""

    def receive(self, text: str) -> str:
        """Validate one message from the PC and keep it if it is newer than the one held. Returns a ``LinkReply``."""
        reply = self._receive(str(text))
        if not reply.accepted:
            with self._lock:
                self.refused_count += 1
                self.last_refusal = reply.reason
        return reply.model_dump_json()

    def _receive(self, text: str) -> LinkReply:
        try:
            message = PerceptionMessage.model_validate_json(text)
        except ValidationError as error:
            return LinkReply(accepted=False, reason=f"not a valid PerceptionMessage: {error.errors()[0]['msg']}")
        if message.protocol_version != PROTOCOL_VERSION:
            return LinkReply(
                accepted=False,
                reason=f"protocol version {message.protocol_version}; this Jetson speaks {PROTOCOL_VERSION}",
            )
        if message.frame_time_jetson_seconds > self._clock() + 0.05:
            return LinkReply(
                accepted=False, reason="frame time is in the Jetson's future: the PC's clock offset is off"
            )
        with self._lock:
            if self._latest is not None and message.sequence <= self._latest.sequence:
                return LinkReply(accepted=False, reason=f"sequence {message.sequence} is not newer than held")
            self._latest = message
        return LinkReply(accepted=True)

    def newest(self) -> Optional[PerceptionMessage]:
        """The newest message whatever its phase or age, to say why ``latest`` found none."""
        with self._lock:
            return self._latest

    def latest(self, phase: Phase, max_age_seconds: float) -> Optional[PerceptionMessage]:
        """The newest message for ``phase`` whose frame is at most ``max_age_seconds`` old, else None."""
        with self._lock:
            message = self._latest
        if message is None or message.phase != phase:
            return None
        if self._clock() - message.frame_time_jetson_seconds > max_age_seconds:
            return None
        return message


class ArmLinkServer:
    """The ``portal`` server on the Jetson. ``state_provider`` builds the current ``StateMessage`` when the PC asks."""

    def __init__(
        self,
        state_provider: Callable[[], StateMessage],
        inbox: PerceptionInbox,
        port: int = DEFAULT_PORT,
    ) -> None:
        self._state_provider = state_provider
        self._server = portal.Server(port, name="arm-link")
        self._server.bind("get_state", self._get_state)
        self._server.bind("publish", inbox.receive)
        self._server.start(block=False)

    def _get_state(self, _: str) -> str:
        return self._state_provider().model_dump_json()

    def close(self) -> None:
        self._server.close()


class StateBoard:
    """The phase and the arm reading the server reports. The task sets the phase; ``read_joints`` reads the robot."""

    def __init__(self, read_joints: Callable[[], object], clock: Callable[[], float] = time.monotonic) -> None:
        self._read_joints, self._clock = read_joints, clock
        self._lock = threading.Lock()
        self._phase = Phase.IDLE
        self._sequence = 0
        self._cues_announced = 0
        self._recent_cues: List[Cue] = []

    @property
    def phase(self) -> Phase:
        with self._lock:
            return self._phase

    def set_phase(self, phase: Phase) -> None:
        with self._lock:
            self._phase = phase

    def announce(self, cue: Cue) -> None:
        with self._lock:
            self._cues_announced += 1
            self._recent_cues = (self._recent_cues + [cue])[-RECENT_CUES:]

    def state(self) -> StateMessage:
        reading = [float(value) for value in self._read_joints()]  # type: ignore[attr-defined]
        reading_time = self._clock()
        with self._lock:
            self._sequence += 1
            return StateMessage(
                sequence=self._sequence,
                jetson_time_seconds=reading_time,
                phase=self._phase,
                joint_positions=tuple(reading[:6]),  # type: ignore[arg-type]
                gripper_position=reading[6] if len(reading) > 6 else 1.0,
                cues_announced=self._cues_announced,
                recent_cues=list(self._recent_cues),
            )
