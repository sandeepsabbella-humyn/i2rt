"""Following the hand, tick by tick, on the real YAM model and IK: speed cap, zone, holding, giving up, limits, release."""

import numpy as np
import pytest
from core.arm_profile import get_arm_profile
from core.hand_follow import FollowConfig, FollowStatus, HandFollower
from core.planning import IKPlanner, PlannerConfig

from i2rt.robots.utils import GripperType

TIMESTEP_SECONDS = 0.02
START_JOINTS = np.array([0.0, 1.0, 1.0, 0.3, 0.0, 0.0])
"""The tool is at about (0.367, 0, 0.471) in the base frame here."""
ZONE = FollowConfig(zone_min=(0.25, -0.20, 0.30), zone_max=(0.55, 0.20, 0.60))


@pytest.fixture(scope="module")
def planner() -> IKPlanner:
    return IKPlanner(get_arm_profile("yam", GripperType.LINEAR_4310), PlannerConfig())


def make_follower(planner: IKPlanner, config: FollowConfig = ZONE, joint_limits: np.ndarray = None) -> HandFollower:
    return HandFollower(
        planner,
        START_JOINTS,
        planner.limits if joint_limits is None else joint_limits,
        max_joint_speed=1.5,
        timestep_seconds=TIMESTEP_SECONDS,
        config=config,
        table_floor_z=0.0,
    )


def test_the_arm_settles_above_a_still_hand_without_exceeding_the_speed_cap(planner: IKPlanner) -> None:
    follower = make_follower(planner)
    target = follower.tool_position + np.array([0.05, 0.04, -0.03])
    previous = follower.tool_position
    for _ in range(150):
        step = follower.step(target)
        assert step.status == FollowStatus.FOLLOWING
        assert np.linalg.norm(follower.tool_position - previous) <= ZONE.max_speed * TIMESTEP_SECONDS + 1e-9
        previous = follower.tool_position
    assert np.linalg.norm(follower.tool_position - target) < 0.002
    commanded_tool = planner.fk(step.joint_command)[:3, 3]
    assert np.linalg.norm(commanded_tool - follower.tool_position) < 0.002, "the joints really put the tool there"


def test_a_jump_in_the_detection_is_followed_at_the_capped_speed(planner: IKPlanner) -> None:
    follower = make_follower(planner)
    start = follower.tool_position
    target = start + np.array([0.0, 0.15, 0.0])
    for _ in range(25):  # half a second
        follower.step(target)
    assert np.linalg.norm(follower.tool_position - start) <= ZONE.max_speed * 25 * TIMESTEP_SECONDS + 1e-9


def test_without_a_fresh_target_the_arm_holds_then_gives_up(planner: IKPlanner) -> None:
    follower = make_follower(planner)
    first = follower.step(follower.tool_position + np.array([0.02, 0.0, 0.0]))
    held = follower.step(follower.tool_position, target_age_seconds=0.5)  # too old
    assert held.status == FollowStatus.HOLDING and np.array_equal(held.joint_command, first.joint_command)
    statuses = [held.status] + [follower.step(None).status for _ in range(200)]
    first_lost = statuses.index(FollowStatus.LOST)
    assert set(statuses[:first_lost]) == {FollowStatus.HOLDING}
    assert (first_lost + 1) * TIMESTEP_SECONDS == pytest.approx(ZONE.give_up_after_seconds, abs=TIMESTEP_SECONDS)


def test_a_hand_outside_the_zone_is_followed_only_to_its_edge(planner: IKPlanner) -> None:
    follower = make_follower(planner)
    outside = follower.tool_position + np.array([0.0, 0.5, 0.0])
    for _ in range(300):
        follower.step(outside)
    assert follower.tool_position[1] == pytest.approx(ZONE.zone_max[1], abs=0.002)


def test_the_gripper_opens_only_after_five_still_seconds_with_the_gift_above_the_hand(planner: IKPlanner) -> None:
    follower = make_follower(planner)
    target = follower.tool_position + np.array([0.0, 0.03, 0.0])
    assert follower.step(target, hand_still_seconds=6.0).status == FollowStatus.FOLLOWING, "not above the hand yet"
    for _ in range(100):
        follower.step(target, hand_still_seconds=1.0)
    assert follower.step(target, hand_still_seconds=4.9).status == FollowStatus.FOLLOWING
    assert follower.step(target, hand_still_seconds=5.0).status == FollowStatus.RELEASE


def test_a_step_past_the_rig_joint_limit_is_refused(planner: IKPlanner) -> None:
    narrow_joint_1 = planner.limits.copy()
    narrow_joint_1[0] = [-0.01, 0.01]  # joint 1 may barely turn, so moving sideways is impossible
    follower = make_follower(planner, joint_limits=narrow_joint_1)
    step = None
    for _ in range(20):
        step = follower.step(follower.tool_position + np.array([0.0, 0.10, 0.0]))
    assert step.status == FollowStatus.REFUSED and "joint 1" in step.reason
    assert abs(step.joint_command[0]) <= 0.01


def test_a_zone_that_reaches_below_the_table_is_refused(planner: IKPlanner) -> None:
    with pytest.raises(ValueError, match="below the table floor"):
        HandFollower(planner, START_JOINTS, planner.limits, 1.5, TIMESTEP_SECONDS, ZONE, table_floor_z=0.35)
