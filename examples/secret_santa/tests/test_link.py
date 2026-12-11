"""The PC <-> Jetson link: message validation, what the Jetson refuses, and a real round trip over localhost."""

import socket
import time
from typing import Callable, List

import numpy as np
import pytest
from link.arm_server import ArmLinkServer, PerceptionInbox, StateBoard
from link.perception_client import JetsonLink
from link.protocol import PROTOCOL_VERSION, HandSighting, LinkReply, PerceptionMessage, Phase
from pydantic import ValidationError


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def message(sequence: int, frame_time: float, phase: Phase = Phase.WAIT_FOR_PERSON, **fields: object) -> str:
    return PerceptionMessage(
        sequence=sequence, phase=phase, frame_time_jetson_seconds=frame_time, **fields
    ).model_dump_json()


def reply(text: str) -> LinkReply:
    return LinkReply.model_validate_json(text)


def test_a_hand_needs_a_unit_palm_normal() -> None:
    with pytest.raises(ValidationError, match="unit vector"):
        HandSighting(
            palm_position=(0.4, 0.0, 0.1),
            palm_normal=(0.0, 0.0, 2.0),
            is_flat_open=True,
            palm_width_metres=0.08,
            depth_source="triangulated",
            still_for_seconds=0.0,
            confidence=0.9,
        )


def test_the_inbox_keeps_a_fresh_message_for_the_phase_asked() -> None:
    clock = FakeClock()
    inbox = PerceptionInbox(clock)
    assert reply(inbox.receive(message(1, 99.95, person_in_roi=True))).accepted
    latest = inbox.latest(Phase.WAIT_FOR_PERSON, max_age_seconds=0.3)
    assert latest is not None and latest.person_in_roi is True
    assert inbox.latest(Phase.FIND_GIFTS, max_age_seconds=0.3) is None, "a message for another phase is not an answer"
    clock.now = 100.5
    assert inbox.latest(Phase.WAIT_FOR_PERSON, max_age_seconds=0.3) is None, "it ages out when the PC goes quiet"


@pytest.mark.parametrize(
    "text, problem",
    [
        ('{"sequence": 1}', "not a valid PerceptionMessage"),
        (
            message(1, 99.9).replace(f'"protocol_version":{PROTOCOL_VERSION}', '"protocol_version":99'),
            "protocol version 99",
        ),
        (message(1, 101.0), "future"),
    ],
)
def test_the_inbox_refuses_with_a_reason(text: str, problem: str) -> None:
    inbox = PerceptionInbox(FakeClock())
    answer = reply(inbox.receive(text))
    assert not answer.accepted and problem in answer.reason
    assert inbox.refused_count == 1 and problem in inbox.last_refusal


def test_a_message_older_than_the_one_held_is_refused() -> None:
    inbox = PerceptionInbox(FakeClock())
    inbox.receive(message(5, 99.9, person_in_roi=True))
    assert not reply(inbox.receive(message(4, 99.95, person_in_roi=False))).accepted
    assert inbox.latest(Phase.WAIT_FOR_PERSON, 0.3).person_in_roi is True  # type: ignore[union-attr]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until(condition: Callable[[], bool], timeout_seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_a_round_trip_over_localhost() -> None:
    """The PC sees the arm move, pairs a time with the joints then, and its message reaches the Jetson's inbox."""
    started = time.monotonic()

    def joints_now() -> List[float]:
        return [0.5 * (time.monotonic() - started), 0, 0, 0, 0, 0, 1.0]  # joint 1 turns at 0.5 rad/s

    port = free_port()
    board, inbox = StateBoard(joints_now), PerceptionInbox()
    server = ArmLinkServer(board.state, inbox, port=port)
    link = JetsonLink("localhost", port=port, poll_hz=200.0)
    try:
        board.set_phase(Phase.WAIT_FOR_PERSON)
        assert wait_until(lambda: link.is_connected() and len(link._history) > 20)
        state = link.latest_state()
        assert state is not None and state.phase == Phase.WAIT_FOR_PERSON
        assert abs(link.clock_offset_seconds()) < 0.005, "one machine, one monotonic clock: the offset is ~0"

        query_time = link.latest_state().jetson_time_seconds - 0.02  # type: ignore[union-attr]
        assert link.joints_at(query_time)[0] == pytest.approx(0.5 * (query_time - started), abs=1e-3)
        assert link.joints_at(query_time + 10.0) is None, "no guessing beyond the readings held"

        frame_time = link.to_jetson_time(time.monotonic() - 0.05)
        link.publish(
            PerceptionMessage(
                sequence=1, phase=Phase.WAIT_FOR_PERSON, frame_time_jetson_seconds=frame_time, person_in_roi=True
            )
        )
        assert wait_until(lambda: inbox.latest(Phase.WAIT_FOR_PERSON, 0.5) is not None)
        assert link.last_reply is not None and link.last_reply.accepted
    finally:
        link.close()
        server.close()


def test_joints_are_interpolated_between_readings() -> None:
    link = JetsonLink.__new__(JetsonLink)
    import threading
    from collections import deque

    from link.protocol import StateMessage

    link._lock = threading.Lock()
    link._history = deque(
        StateMessage(
            sequence=index,
            jetson_time_seconds=10.0 + index * 0.01,
            phase=Phase.FOLLOW_HAND,
            joint_positions=(index * 0.1, 0, 0, 0, 0, 0),
            gripper_position=0.3,
        )
        for index in range(3)
    )
    assert np.allclose(link.joints_at(10.015), [0.15, 0, 0, 0, 0, 0])
    assert np.allclose(link.joints_at(10.02), [0.2, 0, 0, 0, 0, 0])
    assert link.joints_at(9.99) is None
