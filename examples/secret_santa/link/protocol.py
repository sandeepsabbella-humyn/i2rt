"""The messages between the PC (camera, detection, positions) and the Jetson (arm, IK, safety), over Ethernet.

The Jetson runs a ``portal`` server per arm (``SIDE_PORTS``: left 11480, right 11481); the PC is the client and calls
three methods, each with one JSON string and returning one JSON string:

* ``get_state("{}")`` -> ``StateMessage``: the arm's joints, the Jetson's clock and the phase it is in. The PC polls it
  (100 Hz) to know where the wrist camera was for each frame and which detectors the Jetson needs.
* ``publish(PerceptionMessage)`` -> ``LinkReply``: what the PC saw in one frame, for one phase.
* ``command(CommandMessage)`` -> ``LinkReply``: start, pause, resume, stop or run one handover (the browser UI).

Frames and units: metres and radians, positions in the **arm base frame** (the arm MJCF's frame, as ``IKPlanner.fk``),
times in seconds on the **Jetson's monotonic clock**. The PC converts each frame's capture time to the Jetson's clock
(``JetsonLink.to_jetson_time``), so the Jetson judges freshness on its own clock alone and never trusts the PC's.

A message from another ``PROTOCOL_VERSION`` is refused. Any change to a message's fields changes the version, and is
recorded in ``docs/CONTRACT.md``.
"""

from enum import Enum
from typing import List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROTOCOL_VERSION = 2
DEFAULT_PORT = 11480
SIDE_PORTS = {"left": 11480, "right": 11481}
"""With two arms each Jetson process serves its own port; the PC's worker for that side talks to it."""

Side = Literal["left", "right"]
RunStateName = Literal["stopped", "running", "paused"]

Vector3 = Tuple[float, float, float]


class Phase(str, Enum):
    """What the Jetson is doing, and so which detector the PC runs."""

    IDLE = "idle"
    WAIT_FOR_PERSON = "wait_for_person"
    """At the look pose: is a person in the region of interest?"""
    FIND_GIFTS = "find_gifts"
    """At the observe pose over the gift region: where are the gifts?"""
    CHECK_PERSON = "check_person"
    """Back at the look pose holding a gift: is the person still there?"""
    FIND_HAND = "find_hand"
    """Looking for an open, flat hand, and measuring how far away it is."""
    FOLLOW_HAND = "follow_hand"
    """Carrying the gift above the hand as it moves."""


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StateMessage(_Message):
    """Jetson -> PC."""

    protocol_version: int = PROTOCOL_VERSION
    sequence: int = Field(ge=0)
    jetson_time_seconds: float
    """When the joints were read, on the Jetson's monotonic clock."""
    phase: Phase
    joint_positions: Tuple[float, float, float, float, float, float]
    """Arm joints 1-6, radians."""
    gripper_position: float
    """0 = closed, 1 = open."""
    side: Side = "right"
    """Which arm this is: ``left`` stands at +y of the pair, ``right`` at -y."""
    run_state: RunStateName = "running"
    """Set by ``command``: stopped (at the waiting pose), running, or paused (holding where it was)."""
    last_outcome: str = ""
    """How the last handover ended (delivered, no_gifts, person_left, stopped, ...); empty before the first."""
    notice: str = ""
    """Something the operator must do, e.g. take a gift left in the gripper by a stop."""


class CommandMessage(_Message):
    """PC (the browser UI) -> Jetson: change the arm's run state. Not a safety stop; the hardware e-stop is."""

    protocol_version: int = PROTOCOL_VERSION
    sequence: int = Field(ge=0)
    """Must increase from command to command; an older or repeated one is refused."""
    action: Literal["start", "pause", "resume", "stop", "run_once"]


class GiftSighting(_Message):
    position: Vector3
    """Centre of the gift's top face, base frame."""
    yaw_radians: float
    """Direction of the gift's long side about base +Z."""
    size_metres: Tuple[float, float]
    """Length and width of its top face."""


class HandSighting(_Message):
    palm_position: Vector3
    """Centre of the palm, base frame."""
    palm_normal: Vector3
    """Unit vector out of the palm (up, for a hand held flat to receive)."""
    is_flat_open: bool
    """Fingers extended and together enough to carry a box."""
    palm_width_metres: float = Field(gt=0)
    depth_source: Literal["triangulated", "measured_palm_width", "assumed_palm_width"]
    """How the distance to the palm was found: two camera positions (best), this person's palm width measured by one,
    or an average adult palm (worst)."""
    still_for_seconds: float = Field(ge=0)
    """How long the palm has stayed put (moved less than the PC's stillness threshold)."""
    confidence: float = Field(ge=0, le=1)

    @field_validator("palm_normal")
    @classmethod
    def _unit_normal(cls, value: Vector3) -> Vector3:
        if abs(float(np.linalg.norm(value)) - 1.0) > 1e-3:
            raise ValueError("palm_normal must be a unit vector")
        return value


class PerceptionMessage(_Message):
    """PC -> Jetson: one analysed frame."""

    protocol_version: int = PROTOCOL_VERSION
    sequence: int = Field(ge=0)
    phase: Phase
    """The phase the frame was analysed for; the Jetson ignores messages for another phase."""
    frame_time_jetson_seconds: float
    """When the frame was taken, on the Jetson's clock (the camera's latency already taken off)."""
    person_in_roi: Optional[bool] = None
    gifts: Optional[List[GiftSighting]] = None
    """Every gift found, nearest to the arm base first. None: not looked for; []: looked, none found."""
    hand: Optional[HandSighting] = None


class LinkReply(_Message):
    """The Jetson's answer to ``publish`` and ``command``."""

    accepted: bool
    reason: str = ""
