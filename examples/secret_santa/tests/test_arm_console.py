"""The browser UI, driven without a browser: which buttons each run state allows, what each column says, that a
button sends its command and logs the answer, Stop both, the camera image and the 3D arms."""

import socket
from typing import Iterator, List, Optional

import numpy as np
import pytest
from link.protocol import LinkReply, Phase, StateMessage
from perception.perception_service import camera_report
from perception.preview import FrameOverlay
from ui.arm_console import ArmConsole, UiOptions, available_actions, model_xml_path, status_markdown


def state(run_state: str = "stopped", joints: tuple = (0.0,) * 6, **fields: object) -> StateMessage:
    return StateMessage(sequence=1, jetson_time_seconds=1.0, phase=Phase.IDLE, joint_positions=joints,
                        gripper_position=1.0, run_state=run_state, **fields)  # type: ignore[arg-type]  # fmt: skip


class FakeLink:
    def __init__(self, run_state: Optional[str] = "stopped") -> None:
        self.state = state(run_state) if run_state is not None else None
        self.sent: List[str] = []

    def latest_state(self) -> Optional[StateMessage]:
        return self.state

    def is_connected(self, max_silence_seconds: float = 0.5) -> bool:
        return self.state is not None

    def command(self, action: str) -> LinkReply:
        self.sent.append(action)
        if action == "stop" and self.state is not None and self.state.run_state == "stopped":
            return LinkReply(accepted=False, reason="already stopped")
        return LinkReply(accepted=True)

    def close(self) -> None:
        pass


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def server() -> Iterator[object]:
    import viser

    viser_server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    yield viser_server
    viser_server.stop()


def test_the_ui_is_local_unless_told_otherwise() -> None:
    assert UiOptions().host == "127.0.0.1"


@pytest.mark.parametrize(
    "run_state, actions",
    [("stopped", ("start", "run_once")), ("running", ("pause", "stop")), ("paused", ("resume", "stop")), (None, ())],
)
def test_each_run_state_offers_only_the_buttons_that_make_sense(run_state: Optional[str], actions: tuple) -> None:
    assert available_actions(run_state) == actions


def test_the_column_says_state_phase_outcome_notice_and_camera() -> None:
    report = camera_report("left", np.zeros((540, 960, 3), np.uint8), FrameOverlay(phase="idle"), "",
                           phase="idle", processed_per_second=15, frame_age_milliseconds=118.0, problem="no reference",
                           connected=True)  # fmt: skip
    text = status_markdown("left", state("paused", last_outcome="delivered", notice="take out the gift"), True, report)
    for expected in (
        "Left arm",
        "paused · idle",
        "delivered",
        "take out the gift",
        "15 fps",
        "118 ms",
        "no reference",
    ):
        assert expected in text
    assert "no answer" in status_markdown("right", None, False, None)


def test_buttons_follow_the_run_state_and_send_their_command(server: object) -> None:
    links = {"left": FakeLink("stopped"), "right": FakeLink("running")}
    console = ArmConsole(server, links)  # type: ignore[arg-type]
    console.refresh()
    buttons = console._buttons
    assert not buttons["left"]["start"].disabled and buttons["left"]["pause"].disabled  # type: ignore[attr-defined]
    assert not buttons["right"]["pause"].disabled and buttons["right"]["start"].disabled  # type: ignore[attr-defined]
    assert console.press("left", "start").accepted and links["left"].sent == ["start"]
    assert "left Start: done" in console.log[0]


def test_stop_both_stops_only_the_arms_that_are_not_stopped(server: object) -> None:
    links = {"left": FakeLink("stopped"), "right": FakeLink("paused")}
    console = ArmConsole(server, links)  # type: ignore[arg-type]
    replies = console.stop_all()
    assert links["left"].sent == [] and links["right"].sent == ["stop"] and all(reply.accepted for reply in replies)


def test_an_unreachable_arm_offers_no_buttons(server: object) -> None:
    console = ArmConsole(server, {"left": FakeLink(None)})  # type: ignore[arg-type]
    console.refresh()
    assert all(button.disabled for button in console._buttons["left"].values())  # type: ignore[attr-defined]


def test_the_camera_and_the_3d_arm_follow_the_reports(server: object) -> None:
    link = FakeLink("running")
    image = np.zeros((540, 960, 3), np.uint8)
    image[:, :, 2] = 200  # red, in BGR
    report = camera_report("left", image, FrameOverlay(phase="idle"), "", phase="idle", processed_per_second=15,
                           frame_age_milliseconds=None, problem="", connected=True)  # fmt: skip
    console = ArmConsole(server, {"left": link}, camera_reports=lambda side: report,  # type: ignore[arg-type]
                         xml_path=model_xml_path("yam", "linear_4310"))  # fmt: skip
    console.refresh()
    shown = console._images["left"].image  # type: ignore[attr-defined]
    assert shown.shape == (540, 960, 3) and shown[270, 480, 0] > 150, "shown as RGB"
    meshes = console._arms["left"]._handles
    tip_before = np.array(meshes[-1][1].position)
    link.state = state("running", joints=(0.8, 1.0, 1.0, 0.0, 0.0, 0.0))
    console.refresh()
    assert np.linalg.norm(np.array(meshes[-1][1].position) - tip_before) > 0.05, "the arm moved with its joints"
    assert meshes[0][1].position[1] == pytest.approx(0.40, abs=0.05), "the left arm's base is at +0.40 m"
