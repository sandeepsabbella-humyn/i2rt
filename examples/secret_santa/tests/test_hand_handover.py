"""The hand handover's state machine end to end, on a fake arm with scripted perception: where the gripper opens, and
how each way of ending puts the gift somewhere sensible. No CAN bus, camera or network."""

import math
import time
from dataclasses import replace
from typing import List, Optional

import numpy as np
import pytest
from core.hand_follow import FollowConfig
from link.arm_server import PerceptionInbox, StateBoard
from link.protocol import Cue, GiftSighting, Phase
from link.scripted_perception import PerceptionScript, ScriptedPerception
from tasks.hand_handover import (
    GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION,
    Args,
    FixedPlans,
    HandHandover,
    default_script,
    plan_fixed,
)

OPEN_THRESHOLD = 0.5


class RecordingRobot:
    """Goes exactly where it is told and remembers every command."""

    def __init__(self, start: np.ndarray) -> None:
        self.position = np.array(start, float)
        self.commands: List[np.ndarray] = []

    def command_joint_pos(self, command: np.ndarray) -> None:
        self.position = np.array(command, float)
        self.commands.append(self.position.copy())

    def get_joint_pos(self) -> np.ndarray:
        return self.position.copy()


def fast_args(delivery: str = "hand") -> Args:
    args = Args(once=True, settle_seconds=0.0, person_confirm_seconds=0.02, person_return_seconds=0.3,
                find_gifts_timeout_seconds=0.5, find_hand_timeout_seconds=0.5, delivery=delivery)  # fmt: skip
    args.follow = replace(args.follow, still_seconds_to_release=0.3, give_up_after_seconds=0.2)
    return args


@pytest.fixture(scope="module")
def plans() -> FixedPlans:
    return plan_fixed(fast_args())


def run_handover(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch, script: PerceptionScript, args: Optional[Args] = None,
    silence_from_phase: Optional[Phase] = None,
) -> tuple:  # fmt: skip
    """Run one handover. Every time the task (or the player) sleeps, the scripted PC sends one fresh message, so the
    run takes real time only where the script does. ``silence_from_phase``: the PC goes quiet once it is reached."""
    args = args or fast_args()
    robot = RecordingRobot(np.append(plans.park_joint_positions, args.task.open_gripper))
    inbox, board = PerceptionInbox(), StateBoard(robot.get_joint_pos)
    perception = ScriptedPerception(script, board.state, lambda message: inbox.receive(message.model_dump_json()),
                                    lambda pc_time: pc_time)  # fmt: skip
    silenced = {"now": False}

    def pump(seconds: float) -> None:
        if silence_from_phase is not None and board.phase == silence_from_phase:
            silenced["now"] = True
        if not silenced["now"]:
            message = perception.message_now()
            if message is not None:
                inbox.receive(message.model_dump_json())
        if seconds > 0.005:
            real_sleep(0.002)  # lets real time pass where the script needs it, without waiting out every plan

    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", pump)
    handover = HandHandover(args, plans, robot, inbox, board)
    outcome = handover.handover_once()
    return outcome, robot, handover


def quick_script(args: Args, **changes: object) -> PerceptionScript:
    return replace(default_script(args), person_arrival_seconds=0.0, hand_travel_seconds=0.2, **changes)


def gripper_openings(robot: RecordingRobot) -> List[int]:
    """Indices of the commands where the gripper went from closed to open."""
    gripper = np.array([command[6] for command in robot.commands])
    return [index for index in range(1, len(gripper)) if gripper[index] > OPEN_THRESHOLD >= gripper[index - 1]]


def test_the_gift_is_released_just_above_the_resting_palm(plans: FixedPlans, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fast_args()
    script = quick_script(args)
    outcome, robot, handover = run_handover(plans, monkeypatch, script)
    assert outcome == "delivered"
    first_open_after_pick = gripper_openings(robot)[0]  # the pick closes; this is the first opening after it
    tool = plans.planner.fk(robot.commands[first_open_after_pick][:6])[:3, 3]
    gift_height = script.gifts[0].position[2] - args.task.table_z
    expected = np.array(script.hand_rest) + [
        0,
        0,
        GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + args.hand_hover_clearance,
    ]
    assert np.linalg.norm(tool - expected) < 0.01, (
        f"released at {np.round(tool, 3)}, palm target {np.round(expected, 3)}"
    )
    assert handover.phases_visited[:3] == [Phase.WAIT_FOR_PERSON, Phase.FIND_GIFTS, Phase.IDLE]
    assert Phase.FOLLOW_HAND in handover.phases_visited
    assert np.allclose(robot.commands[-1][:6], plans.park_joint_positions, atol=1e-6), "back at the look pose"


def test_with_drop_delivery_the_gift_is_released_at_the_drop_spot(monkeypatch: pytest.MonkeyPatch) -> None:
    args = fast_args(delivery="drop")
    drop_plans = plan_fixed(args)
    outcome, robot, handover = run_handover(drop_plans, monkeypatch, quick_script(args), args)
    assert outcome == "delivered"
    [release] = gripper_openings(robot)
    tool = drop_plans.planner.fk(robot.commands[release][:6])[:3, 3]
    assert np.linalg.norm(tool - np.array(args.task.drop_xyz)) < 0.005, f"released at {np.round(tool, 3)}"
    assert Phase.CHECK_PERSON not in handover.phases_visited, "the gift blocks the camera: no looking while holding it"
    assert np.allclose(robot.commands[-1][:6], drop_plans.park_joint_positions, atol=1e-6), "back at the look pose"


def test_near_hand_delivery_releases_at_the_reachable_point_nearest_a_palm_out_of_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = replace(fast_args(delivery="near-hand"), hand_still_seconds=0.05)
    near_hand_plans = plan_fixed(args)
    palm = np.array([0.85, 0.10, 0.25])
    outcome, robot, handover = run_handover(
        near_hand_plans, monkeypatch, quick_script(args, hand_start=tuple(palm)), args
    )
    assert outcome == "delivered"
    [release] = gripper_openings(robot)
    tool = near_hand_plans.planner.fk(robot.commands[release][:6])[:3, 3]
    gift_height = quick_script(args).gifts[0].position[2] - args.task.table_z
    above_palm = palm + [0, 0, GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + args.hand_hover_clearance]
    assert np.linalg.norm(tool - above_palm) < np.linalg.norm(np.array(args.task.drop_xyz) - above_palm) - 0.2, (
        f"released at {np.round(tool, 3)}, above the palm is {np.round(above_palm, 3)}"
    )
    assert abs(math.atan2(tool[1], tool[0]) - math.atan2(palm[1], palm[0])) < 0.02, "on the palm's bearing"
    assert Phase.FIND_HAND in handover.phases_visited
    assert np.allclose(robot.commands[-1][:6], near_hand_plans.park_joint_positions, atol=1e-6), (
        "back at the look pose"
    )


def test_a_box_lying_along_the_arm_is_picked_whichever_way_its_yaw_is_reported(plans: FixedPlans) -> None:
    """A box's yaw is reported in (-90, 90] degrees, so one lying along the arm's bearing flips between about -90 and
    +90 from frame to frame; the two are the same grasp, and only one leaves the wrist near its rest."""
    handover = HandHandover(fast_args(), plans, None, None, None)
    for yaw_degrees in (-89.0, 89.0):
        gift = GiftSighting(
            position=(0.0, -0.24, 0.06), yaw_radians=math.radians(yaw_degrees), size_metres=(0.1, 0.06)
        )
        assert handover.plan_pick(gift) is not None, f"yaw {yaw_degrees}"


def test_a_person_who_walked_away_gets_their_gift_put_back(plans: FixedPlans, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fast_args()
    script = quick_script(args)
    outcome, robot, _ = run_handover(plans, monkeypatch, script, silence_from_phase=Phase.CHECK_PERSON)
    assert outcome == "person_left"
    release = gripper_openings(robot)[0]
    tool = plans.planner.fk(robot.commands[release][:6])[:3, 3]
    gift = script.gifts[0]
    assert np.hypot(tool[0] - gift.position[0], tool[1] - gift.position[1]) < 0.005, "set down where it was picked"


def test_no_open_hand_means_the_gift_goes_back(plans: FixedPlans, monkeypatch: pytest.MonkeyPatch) -> None:
    outcome, robot, _ = run_handover(plans, monkeypatch, quick_script(fast_args()), silence_from_phase=Phase.FIND_HAND)
    assert outcome == "no_hand"
    assert len(gripper_openings(robot)) == 1


def test_a_hand_lost_mid_follow_ends_with_the_gift_put_back(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome, robot, _ = run_handover(
        plans, monkeypatch, quick_script(fast_args()), silence_from_phase=Phase.FOLLOW_HAND
    )
    assert outcome == "hand_lost"
    release = gripper_openings(robot)[0]
    tool = plans.planner.fk(robot.commands[release][:6])[:3, 3]
    gift = quick_script(fast_args()).gifts[0]
    assert np.hypot(tool[0] - gift.position[0], tool[1] - gift.position[1]) < 0.005


def test_an_empty_table_sends_the_arm_back_to_look(plans: FixedPlans, monkeypatch: pytest.MonkeyPatch) -> None:
    outcome, robot, _ = run_handover(plans, monkeypatch, quick_script(fast_args(), gifts=[]))
    assert outcome == "no_gifts"
    assert gripper_openings(robot) == [] and all(command[6] > OPEN_THRESHOLD for command in robot.commands)


def test_a_person_who_holds_no_hand_out_does_not_start_the_handover(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch
) -> None:
    def person_starts_it(holds_hand_out: bool, wait_for_held_out_hand: bool) -> bool:
        args = replace(fast_args(), wait_for_held_out_hand=wait_for_held_out_hand)
        robot = RecordingRobot(np.append(plans.park_joint_positions, args.task.open_gripper))
        inbox, board = PerceptionInbox(), StateBoard(robot.get_joint_pos)
        script = PerceptionScript(person_arrival_seconds=0.0, holds_hand_out=holds_hand_out)
        perception = ScriptedPerception(script, board.state, lambda message: None, lambda pc_time: pc_time)
        monkeypatch.setattr(time, "sleep", lambda seconds: inbox.receive(perception.message_now().model_dump_json()))
        handover = HandHandover(args, plans, robot, inbox, board)
        board.set_phase(Phase.WAIT_FOR_PERSON)  # the scripted PC answers the phase it sees
        return handover._person_stays(Phase.WAIT_FOR_PERSON, 0.2, with_hand_held_out=args.wait_for_held_out_hand)

    assert not person_starts_it(holds_hand_out=False, wait_for_held_out_hand=True)
    assert person_starts_it(holds_hand_out=True, wait_for_held_out_hand=True)
    assert person_starts_it(holds_hand_out=False, wait_for_held_out_hand=False)


def test_a_zone_out_of_reach_is_refused_at_startup() -> None:
    args = fast_args()
    args.follow = FollowConfig(zone_min=(0.40, -0.12, 0.12), zone_max=(0.48, 0.12, 0.18))
    with pytest.raises(SystemExit):
        plan_fixed(args)


def test_scripted_perception_cannot_drive_a_real_arm() -> None:
    from core.dual_hardware import HardwareOptions
    from tasks.hand_handover import run

    with pytest.raises(SystemExit, match="--perception pc"):
        run(Args(hardware=HardwareOptions(enabled=True)))


@pytest.mark.parametrize(
    "holds_hand_out, expected",
    [
        (True, [Cue.WAITING_FOR_NEXT_PERSON, Cue.WELCOME, Cue.LOOKING_FOR_GIFT, Cue.HO_HO_HO]),
        (False, [Cue.WAITING_FOR_NEXT_PERSON, Cue.WELCOME, Cue.HOLD_OUT_HANDS, Cue.LOOKING_FOR_GIFT, Cue.HO_HO_HO]),
    ],
)
def test_the_cues_follow_the_person_and_ho_ho_ho_comes_with_the_open_gripper(
    monkeypatch: pytest.MonkeyPatch, holds_hand_out: bool, expected: List[Cue]
) -> None:
    """A person holding a hand out at once is welcomed without being asked to; one who stays without is asked once
    they have stayed --welcome-after-seconds (here 0, and a hand is not needed to start)."""
    args = replace(fast_args("near-hand"), hand_still_seconds=0.05, welcome_after_seconds=0.0 if not holds_hand_out
                   else 1.5, wait_for_held_out_hand=holds_hand_out)  # fmt: skip
    near_hand_plans = plan_fixed(args)
    announced: List[Cue] = []
    arm_at_ho_ho_ho: List[np.ndarray] = []

    def record(board: StateBoard, cue: Cue) -> None:
        announced.append(cue)
        if cue == Cue.HO_HO_HO:
            arm_at_ho_ho_ho.append(np.array(board.state().joint_positions + (board.state().gripper_position,)))

    monkeypatch.setattr(StateBoard, "announce", record)
    outcome, _, _ = run_handover(near_hand_plans, monkeypatch, quick_script(args, holds_hand_out=holds_hand_out), args)
    assert outcome == "delivered"
    assert announced == expected
    assert arm_at_ho_ho_ho[0][6] > OPEN_THRESHOLD, "ho ho ho before the gripper opened"
    assert not np.allclose(arm_at_ho_ho_ho[0][:6], near_hand_plans.park_joint_positions, atol=0.05), (
        "ho ho ho after the arm went back"
    )
