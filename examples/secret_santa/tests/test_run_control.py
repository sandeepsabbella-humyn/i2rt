"""Start, pause, resume, stop and run once: the run control, the Jetson's command checks, the players' hook, the link
round trip, and a stop in the middle of a handover."""

import threading
import time
from typing import List

import numpy as np
import pytest
from core.dual_hardware import play_together
from core.execution import ramp_to
from link.arm_server import ArmLinkServer, CommandInbox, PerceptionInbox, StateBoard
from link.perception_client import JetsonLink
from link.protocol import PROTOCOL_VERSION, CommandMessage, LinkReply, Phase
from link.run_control import RunControl, RunState, RunStopped
from tasks.hand_handover import FixedPlans, plan_fixed
from test_hand_handover import RecordingRobot, fast_args, quick_script, run_handover


@pytest.fixture(scope="module")
def plans() -> FixedPlans:
    return plan_fixed(fast_args())


def test_each_action_moves_the_state_only_where_it_makes_sense() -> None:
    control = RunControl()
    assert control.state == RunState.STOPPED
    assert control.command("pause") == (False, "cannot pause while stopped")
    assert control.command("start") == (True, "")
    assert control.command("start") == (False, "already running")
    assert control.command("pause")[0] and control.state == RunState.PAUSED
    assert control.command("resume")[0] and control.state == RunState.RUNNING
    assert control.command("stop")[0] and control.state == RunState.STOPPED
    assert control.command("start") == (False, "still stopping: wait until the arm is back at its waiting pose")
    control.stopped_and_settled()
    assert control.command("run_once")[0]
    control.finished_handover()
    assert control.state == RunState.STOPPED, "run once stops after one handover"
    assert control.command("jump") == (False, "unknown action 'jump'")


def test_a_paused_checkpoint_blocks_until_resumed_and_reports_how_long() -> None:
    control = RunControl(running=True)
    control.command("pause")
    threading.Timer(0.15, control.command, args=("resume",)).start()
    blocked = control.checkpoint()
    assert 0.1 < blocked < 1.0


def test_a_stop_while_paused_raises_at_the_checkpoint() -> None:
    control = RunControl(running=True)
    control.command("pause")
    threading.Timer(0.05, control.command, args=("stop",)).start()
    with pytest.raises(RunStopped):
        control.checkpoint()


def test_a_paused_trajectory_holds_its_row_and_then_finishes_every_row() -> None:
    robot = RecordingRobot(np.zeros(7))
    trajectory = np.repeat(np.arange(20, dtype=float)[:, None], 7, axis=1)
    calls = {"count": 0}

    def pause_at_row_five() -> float:
        calls["count"] += 1
        if calls["count"] == 6:
            time.sleep(0.05)
            return 0.05
        return 0.0

    play_together([robot], [trajectory], 0.001, checkpoint=pause_at_row_five)
    assert [command[0] for command in robot.commands] == list(range(20)), "no row skipped or repeated"


def test_a_stop_ends_a_ramp_before_its_next_row() -> None:
    robot = RecordingRobot(np.zeros(7))
    control = RunControl(running=True)
    rows: List[int] = []

    def stop_after_three() -> float:
        rows.append(len(robot.commands))
        if len(robot.commands) == 3:
            control.command("stop")
        return control.checkpoint()

    with pytest.raises(RunStopped):
        ramp_to(robot, np.ones(7), 1.0, checkpoint=stop_after_three)
    assert len(robot.commands) == 3


def test_the_jetson_checks_each_command_before_acting_on_it() -> None:
    control = RunControl()
    inbox = CommandInbox(control)

    def send(**fields: object) -> LinkReply:
        return LinkReply.model_validate_json(inbox.receive(CommandMessage(**fields).model_dump_json()))  # type: ignore[arg-type]

    assert send(sequence=5, action="start").accepted
    stale = send(sequence=5, action="pause")
    assert not stale.accepted and "not newer" in stale.reason
    assert control.state == RunState.RUNNING
    wrong_version = send(sequence=6, action="pause", protocol_version=PROTOCOL_VERSION - 1)
    assert not wrong_version.accepted and "protocol version" in wrong_version.reason
    garbage = LinkReply.model_validate_json(inbox.receive('{"action": "explode", "sequence": 7}'))
    assert not garbage.accepted and "not a valid CommandMessage" in garbage.reason
    assert send(sequence=8, action="pause").accepted and control.state == RunState.PAUSED


def test_the_state_carries_the_side_the_run_state_and_the_last_outcome() -> None:
    control = RunControl()
    board = StateBoard(lambda: np.zeros(7), side="left", control=control)
    board.last_outcome, board.notice = "delivered", ""
    state = board.state()
    assert (state.side, state.run_state, state.last_outcome) == ("left", "stopped", "delivered")
    control.command("start")
    assert board.state().run_state == "running"


def test_a_command_goes_over_the_link_and_is_answered() -> None:
    port = 11590
    control = RunControl()
    board = StateBoard(lambda: np.zeros(7), side="right", control=control)
    server = ArmLinkServer(board.state, PerceptionInbox(), port=port, commands=CommandInbox(control))
    link = JetsonLink("localhost", port=port)
    try:
        assert link.command("start").accepted
        assert control.state == RunState.RUNNING
        refused = link.command("resume")
        assert not refused.accepted and refused.reason == "cannot resume while running"
        assert link.command("stop").accepted and control.state == RunState.STOPPED
        deadline = time.monotonic() + 3.0
        reported = None
        while time.monotonic() < deadline:  # the poller may still hold a reading from before the stop
            state = link.latest_state()
            reported = state.run_state if state is not None else None
            if reported == "stopped":
                break
            time.sleep(0.02)
        assert reported == "stopped", "the Jetson's state reports the stop"
    finally:
        link.close()
        server.close()


def test_a_stop_mid_handover_brings_the_arm_back_to_wait_and_start_runs_again(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = fast_args()
    script = quick_script(args)
    stop_sent = {"done": False}

    def stop_once_following(handover: object) -> None:
        board, control = handover.board, handover.control  # type: ignore[attr-defined]
        if board.phase == Phase.FOLLOW_HAND and not stop_sent["done"]:
            stop_sent["done"] = True
            control.command("stop")

    outcome, robot, handover = run_handover(plans, monkeypatch, script, run_loop=True, on_pump=stop_once_following)
    assert outcome == "stopped"
    assert handover.control.state == RunState.STOPPED and not handover.control.stop_requested
    assert np.allclose(robot.commands[-1][:6], plans.waiting_joint_positions, atol=1e-6), "back at the waiting pose"
    assert robot.commands[-1][6] < 0.5, "the gift was not dropped: the gripper stays closed"
    assert "take out any gift" in handover.board.notice
