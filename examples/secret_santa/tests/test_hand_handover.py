"""The hand handover's state machine end to end, on a fake arm with scripted perception: where the gripper opens, and
how each way of ending puts the gift somewhere sensible. No CAN bus, camera or network."""

import math
import time
from dataclasses import replace
from typing import Callable, List, Optional

import numpy as np
import pytest
from core.hand_follow import FollowConfig
from link.arm_server import PerceptionInbox, StateBoard
from link.protocol import GiftSighting, HandSighting, Phase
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


def fast_args() -> Args:
    args = Args(once=True, settle_seconds=0.0, person_confirm_seconds=0.02, person_return_seconds=0.3,
                find_gifts_timeout_seconds=0.5, find_hand_timeout_seconds=0.5)  # fmt: skip
    args.follow = replace(args.follow, still_seconds_to_place=0.3, give_up_after_seconds=0.2)
    return args


@pytest.fixture(scope="module")
def plans() -> FixedPlans:
    return plan_fixed(fast_args())


def run_handover(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch, script: PerceptionScript, args: Optional[Args] = None,
    silence_from_phase: Optional[Phase] = None, run_loop: bool = False,
    on_pump: Optional[Callable[[HandHandover], None]] = None,
) -> tuple:  # fmt: skip
    """Run one handover. Every time the task (or the player) sleeps, the scripted PC sends one fresh message, so the
    run takes real time only where the script does. ``silence_from_phase``: the PC goes quiet once it is reached.
    ``run_loop``: go through ``HandHandover.run`` (which ``--once`` ends after one handover) instead of
    ``handover_once``. ``on_pump`` is called with the handover at every sleep, to act on it mid-run."""
    args = args or fast_args()
    robot = RecordingRobot(np.append(plans.park_joint_positions, args.task.open_gripper))
    inbox, board = PerceptionInbox(), StateBoard(robot.get_joint_pos)
    perception = ScriptedPerception(script, board.state, lambda message: inbox.receive(message.model_dump_json()),
                                    lambda pc_time: pc_time)  # fmt: skip
    silenced = {"now": False}
    running: List[HandHandover] = []

    def pump(seconds: float) -> None:
        if on_pump is not None and running:
            on_pump(running[0])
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
    running.append(handover)
    if run_loop:
        handover.run()
        return handover.board.last_outcome, robot, handover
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


def test_a_box_lying_along_the_arm_is_picked_whichever_way_its_yaw_is_reported(plans: FixedPlans) -> None:
    """A box's yaw is reported in (-90, 90] degrees, so one lying along the arm's bearing flips between about -90 and
    +90 from frame to frame; the two are the same grasp, and only one leaves the wrist near its rest."""
    handover = HandHandover(fast_args(), plans, None, None, None)  # type: ignore[arg-type]
    for yaw_degrees in (-89.0, 89.0):
        gift = GiftSighting(
            position=(0.0, -0.24, 0.06), yaw_radians=math.radians(yaw_degrees), size_metres=(0.1, 0.06)
        )
        assert handover.plan_pick(gift) is not None, f"yaw {yaw_degrees}"


class LaggingRobot(RecordingRobot):
    """Settles short of every command by a fixed joint lag, as a PD arm does under an unbalanced gravity torque."""

    def __init__(self, start: np.ndarray, lag_radians: np.ndarray) -> None:
        super().__init__(start)
        self.lag_radians = lag_radians
        self.tool_at_close: Optional[np.ndarray] = None

    def get_joint_pos(self) -> np.ndarray:
        measured = self.position.copy()
        measured[:6] -= self.lag_radians
        return measured


def test_the_jaws_close_where_planned_on_an_arm_that_stops_short(
    plans: FixedPlans, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rig's left arm sat 15 mm low at the observe pose (joint lags of 1-2 degrees), and a pick played open-loop
    put a jaw on the gift's top. The pick reads the joints above the gift and before closing, and corrects."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    lag = np.radians([-0.65, -0.19, -1.83, 0.0, 1.35, 0.99])
    robot = LaggingRobot(np.append(plans.observe_joint_positions, fast_args().task.open_gripper), lag)
    handover = HandHandover(fast_args(), plans, robot, None, None)  # type: ignore[arg-type]
    gift = GiftSighting(position=(0.10, -0.28, 0.06), yaw_radians=0.0, size_metres=(0.1, 0.06))
    pick = handover.plan_pick(gift)
    assert pick is not None
    planned_grasp = plans.planner.fk(pick.joint_positions[pick.labels.index("grasp:gripper")][:6])[:3, 3]
    handover._play_pick(pick)
    first_closing = next(
        index for index, command in enumerate(robot.commands) if command[6] < fast_args().task.open_gripper
    )
    measured_at_close = robot.commands[first_closing][:6] - lag
    error_metres = float(np.linalg.norm(plans.planner.fk(measured_at_close)[:3, 3] - planned_grasp))
    assert error_metres < 0.002, f"the jaws closed {error_metres * 1000:.1f} mm from the planned grasp"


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


def palm_sighting(position: np.ndarray, depth_source: str = "triangulated") -> HandSighting:
    return HandSighting(palm_position=tuple(position), palm_normal=(0.0, 0.0, 1.0), is_flat_open=True,
                        palm_width_metres=0.085, depth_source=depth_source, still_for_seconds=5.0, confidence=0.9)  # fmt: skip


def follow_height_joints(plans: FixedPlans, args: Args, palm: np.ndarray, gift_height: float) -> np.ndarray:
    above = palm + [0, 0, GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + args.follow_gap_metres]
    joints = plans.planner.solve(
        above, plans.planner.fk(plans.watch_joint_positions)[:3, :3], plans.watch_joint_positions
    )
    assert joints is not None
    return joints


def test_the_gift_is_lowered_onto_the_palm_no_faster_than_the_place_speed(plans: FixedPlans) -> None:
    args = fast_args()
    gift = default_script(args).gifts[0]
    gift_height = gift.position[2] - args.task.table_z
    palm = np.array([0.29, 0.0, 0.04])
    handover = HandHandover(
        args, plans, RecordingRobot(np.zeros(7)), PerceptionInbox(), StateBoard(lambda: np.zeros(7))
    )
    place = handover.plan_place(follow_height_joints(plans, args, palm, gift_height), palm, gift)
    assert place is not None
    tool = np.array([plans.planner.fk(row[:6])[:3, 3] for row in place.joint_positions])
    speeds = np.linalg.norm(np.diff(tool, axis=0), axis=1) / place.timestep_seconds
    assert speeds.max() <= args.place_speed * 1.05, f"peak {speeds.max():.3f} m/s"
    expected = palm + [0, 0, GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + args.hand_hover_clearance]
    assert np.linalg.norm(tool[-1] - expected) < 0.005
    assert place.joint_positions[-1, 6] > OPEN_THRESHOLD, "released at the end"


@pytest.mark.parametrize(
    ("sightings", "expected"),
    [
        ([], "no_palm_depth"),
        ([np.array([0.29, 0.0, 0.04])] * 3, "no_palm_depth"),
        ([np.array([0.29, 0.0, 0.04]), np.array([0.29, 0.04, 0.04])], "hand_moved"),
    ],
)
def test_a_palm_that_is_guessed_or_moving_is_not_placed_on(plans: FixedPlans, sightings: list, expected: str) -> None:
    args = fast_args()
    gift = default_script(args).gifts[0]
    joints = follow_height_joints(plans, args, np.array([0.29, 0.0, 0.04]), gift.position[2] - args.task.table_z)
    depth = "assumed_palm_width" if len(sightings) == 3 else "triangulated"
    handover = HandHandover(
        args, plans, RecordingRobot(np.zeros(7)), PerceptionInbox(), StateBoard(lambda: np.zeros(7))
    )
    outcome, after = handover._place(joints, [palm_sighting(palm, depth) for palm in sightings], gift)
    assert outcome == expected
    assert np.array_equal(after, joints), "the arm stays where it was"


def test_a_palm_held_too_high_to_place_on_is_not_followed(plans: FixedPlans, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fast_args()
    script = quick_script(args)
    high = (script.hand_rest[0], script.hand_rest[1], args.follow.zone_max[2])
    outcome, _, _ = run_handover(plans, monkeypatch, replace(script, hand_start=high, hand_rest=high))
    assert outcome == "hand_lost"
