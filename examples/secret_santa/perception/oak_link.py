"""Between the OAK service (``runner.py oak``, one process that owns the OAK) and each arm's perception process.

The service runs a ``portal`` server on ``DEFAULT_OAK_PORT`` with one method, ``arm_view``: given an arm's name, and
whether that arm needs to know who is at it, it answers that arm's latest ``OakArmView`` as JSON. A perception process polls it with ``OakClient``. Both run on the
same PC, so their ``time.monotonic()`` clocks are the same clock.
"""

import threading
import time
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import portal
from link.protocol import HandSighting
from pydantic import BaseModel

DEFAULT_OAK_PORT = 11490
POLL_SECONDS = 1.0 / 30


class OakArmView(BaseModel):
    """What the OAK saw at one arm in one frame."""

    frame_pc_time: float
    """The frame's arrival on the PC, ``time.monotonic()``."""
    person_present: bool
    """A person belongs to this arm (its base is the nearer one), is ahead of it and within the service's distance."""
    hand_held_out: bool
    """That person holds a hand out to the arm (``perception/hand_pose.py``, on the OAK's image)."""
    person_distance_metres: Optional[float] = None
    palm: Optional[HandSighting] = None
    """The palm in front of this arm nearest its base, in its base frame."""
    problem: Optional[str] = None


@dataclass
class OakLinkConfig:
    service: Optional[str] = None
    """``host:port`` of the OAK service (``runner.py oak``), e.g. ``localhost:11490``. Set, the person check, the
    held-out hand and the receiver's palm come from the OAK instead of the wrist camera."""
    arm: Literal["left", "right"] = "left"
    """Which arm this perception serves."""
    max_age_seconds: float = 0.3
    """An OAK view older than this is not used."""


class OakClient:
    """Polls the OAK service for one arm's view on a thread; the calls below never block."""

    def __init__(self, config: OakLinkConfig) -> None:
        assert config.service is not None
        self._config = config
        self._client = portal.Client(config.service, name="oak-link")
        self._lock = threading.Lock()
        self._latest: Optional[OakArmView] = None
        self.last_error = ""
        self.wants_people = True
        """Whether this arm needs to know who is at it; while it does not, the service skips YOLO and the pose detector."""
        self._stop_requested = False
        self._thread = threading.Thread(target=self._poll, name="oak-poller", daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        while not self._stop_requested:
            started = time.monotonic()
            try:
                view = OakArmView.model_validate_json(
                    str(self._client.arm_view(self._config.arm, self.wants_people).result())
                )
                with self._lock:
                    self._latest = view
                self.last_error = view.problem or ""
            except Exception as error:  # a dropped link or a bad reply must not end the poller
                self.last_error = f"OAK service: {type(error).__name__}: {error}"
                time.sleep(0.5)
            time.sleep(max(0.0, POLL_SECONDS - (time.monotonic() - started)))

    def view(self) -> Optional[OakArmView]:
        """The latest view, or None if it is older than ``max_age_seconds``."""
        with self._lock:
            latest = self._latest
        if latest is None or time.monotonic() - latest.frame_pc_time > self._config.max_age_seconds:
            return None
        return latest

    def palm(self) -> Optional[Tuple[HandSighting, float]]:
        """The palm in front of this arm and its frame's PC time, or None if there is none or it is stale."""
        view = self.view()
        if view is None or view.palm is None:
            return None
        return view.palm, view.frame_pc_time

    def close(self) -> None:
        self._stop_requested = True
        self._client.close()
