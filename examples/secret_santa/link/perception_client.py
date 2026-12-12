"""The PC's end of the link: polls the Jetson's arm state and sends it what the camera saw.

Two background threads, because a ``portal`` call blocks while the Jetson is unreachable (it keeps reconnecting):

* the **state poller** calls ``get_state`` at ``poll_hz`` and keeps a short history of arm readings, so each camera
  frame can be paired with where the arm (and so the camera) was when the frame was taken. It also estimates the
  offset between the two machines' clocks from the round trips with the least delay.
* the **sender** sends the newest ``PerceptionMessage`` only: if the link is slow, older frames are dropped, never
  queued.
"""

import bisect
import threading
import time
from collections import deque
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np
import portal

from link.protocol import DEFAULT_PORT, PROTOCOL_VERSION, CommandMessage, LinkReply, PerceptionMessage, StateMessage

COMMAND_TIMEOUT_SECONDS = 2.0
_OFFSET_WINDOW = 200
"""Round trips the clock offset is estimated over; the one with the shortest round trip wins."""


class JetsonLink:
    def __init__(
        self,
        address: str,
        port: int = DEFAULT_PORT,
        poll_hz: float = 100.0,
        history_seconds: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = portal.Client(f"{address}:{port}", name="perception-link")
        self._poll_period_seconds = 1.0 / poll_hz
        self._history_seconds = history_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._history: Deque[StateMessage] = deque()
        self._offset_samples: Deque[Tuple[float, float]] = deque(maxlen=_OFFSET_WINDOW)  # (round trip, offset)
        self._last_state_pc_time: Optional[float] = None
        self._pending: Optional[PerceptionMessage] = None
        self._pending_ready = threading.Event()
        self.last_reply: Optional[LinkReply] = None
        self.accepted_count = 0
        self.refused_count = 0
        self.version_problem = ""
        self.last_error = ""
        self._command_sequence = 0
        self._stop_requested = False
        self._threads = [
            threading.Thread(target=self._poll_states, name="jetson-state-poller", daemon=True),
            threading.Thread(target=self._send_perception, name="perception-sender", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _poll_states(self) -> None:
        while not self._stop_requested:
            try:
                self._poll_once()
            except Exception as error:  # a bad reply or a dropped link must not end the poller
                self.last_error = f"state poll: {type(error).__name__}: {error}"
                time.sleep(0.1)

    def _poll_once(self) -> None:
        sent = self._clock()
        text = self._client.get_state("{}").result()
        received = self._clock()
        state = StateMessage.model_validate_json(str(text))
        if state.protocol_version != PROTOCOL_VERSION:
            self.version_problem = (
                f"the Jetson speaks protocol {state.protocol_version}; this PC speaks {PROTOCOL_VERSION}"
            )
        with self._lock:
            self._offset_samples.append((received - sent, state.jetson_time_seconds - (sent + received) / 2))
            self._history.append(state)
            while self._history and self._history[0].jetson_time_seconds < (
                state.jetson_time_seconds - self._history_seconds
            ):
                self._history.popleft()
            self._last_state_pc_time = received
        time.sleep(max(0.0, self._poll_period_seconds - (self._clock() - sent)))

    def _send_perception(self) -> None:
        while not self._stop_requested:
            if not self._pending_ready.wait(timeout=0.1):
                continue
            with self._lock:
                message, self._pending = self._pending, None
                self._pending_ready.clear()
            if message is None:
                continue
            try:
                answer = self._client.publish(message.model_dump_json()).result()
                self.last_reply = LinkReply.model_validate_json(str(answer))
                if self.last_reply.accepted:
                    self.accepted_count += 1
                else:
                    self.refused_count += 1
            except Exception as error:  # the next frame is another chance; nothing is retried
                self.last_error = f"publish: {type(error).__name__}: {error}"

    def is_connected(self, max_silence_seconds: float = 0.5) -> bool:
        with self._lock:
            last = self._last_state_pc_time
        return last is not None and self._clock() - last <= max_silence_seconds

    def latest_state(self) -> Optional[StateMessage]:
        with self._lock:
            return self._history[-1] if self._history else None

    def clock_offset_seconds(self) -> Optional[float]:
        """Jetson clock minus PC clock, from the round trip with the least delay (its error is at most half of it)."""
        with self._lock:
            if not self._offset_samples:
                return None
            return min(self._offset_samples)[1]

    def to_jetson_time(self, pc_time: float) -> Optional[float]:
        offset = self.clock_offset_seconds()
        return None if offset is None else pc_time + offset

    def joints_at(self, jetson_time: float) -> Optional[np.ndarray]:
        """The arm's 6 joints at ``jetson_time``, interpolated between readings; None outside the readings held."""
        with self._lock:
            history: List[StateMessage] = list(self._history)
        if not history or not history[0].jetson_time_seconds <= jetson_time <= history[-1].jetson_time_seconds:
            return None
        times = [state.jetson_time_seconds for state in history]
        after = bisect.bisect_left(times, jetson_time)
        if times[after] == jetson_time:
            return np.array(history[after].joint_positions)
        before = after - 1
        fraction = (jetson_time - times[before]) / (times[after] - times[before])
        return (1 - fraction) * np.array(history[before].joint_positions) + fraction * np.array(
            history[after].joint_positions
        )

    def publish(self, message: PerceptionMessage) -> None:
        """Queue ``message`` for sending, replacing any not yet sent. Never blocks."""
        with self._lock:
            self._pending = message
            self._pending_ready.set()

    def command(self, action: str) -> LinkReply:
        """Send one run-control action and wait for the Jetson's answer (at most ``COMMAND_TIMEOUT_SECONDS``)."""
        with self._lock:
            self._command_sequence = max(self._command_sequence + 1, int(time.time() * 1000))
            sequence = self._command_sequence
        try:
            message = CommandMessage(sequence=sequence, action=action)  # type: ignore[arg-type]
        except ValueError as error:
            return LinkReply(accepted=False, reason=f"not a command: {error}")
        try:
            answer = self._client.command(message.model_dump_json()).result(timeout=COMMAND_TIMEOUT_SECONDS)
        except Exception as error:
            return LinkReply(accepted=False, reason=f"no answer from the Jetson: {type(error).__name__}: {error}")
        return LinkReply.model_validate_json(str(answer))

    def close(self) -> None:
        self._stop_requested = True
        self._pending_ready.set()
        self._client.close()
