"""The choreography stays inside the arms' limits, mirrors where it says it does, and ends at the look poses."""

import numpy as np
import pytest
from core.choreography import ROLE_COUNT
from tasks.dance import SEGMENTS, DanceArgs, DancePiperArgs, find_look_pose, mirror_pose_signs, plan_dance
from tasks.dual_gift_handover import make_simulation


@pytest.fixture(scope="module", params=["yam", "piper"])
def dance_case(request: pytest.FixtureRequest) -> tuple:
    args = DancePiperArgs() if request.param == "piper" else DanceArgs()
    return args, plan_dance(args)


def _segment_rows(pair: object, name: str) -> np.ndarray:
    labels = np.array(pair.trajectories[0].labels)
    return np.where(labels == name)[0]


def test_arms_move_for_the_same_time_and_both_end_at_their_look_poses(dance_case: tuple) -> None:
    args, pair = dance_case
    trajectory_a, trajectory_b = (trajectory.joint_positions for trajectory in pair.trajectories)
    assert trajectory_a.shape == trajectory_b.shape
    profile = pair.stations[0].profile
    _, look_pose = find_look_pose(profile, args)
    assert np.allclose(trajectory_a[-1, :ROLE_COUNT], look_pose, atol=1e-6)
    assert np.allclose(trajectory_b[-1, :ROLE_COUNT], look_pose * profile.mirror_joint_signs, atol=1e-6)


def test_mirrored_segments_reflect_arm_a_about_the_centre_line(dance_case: tuple) -> None:
    _, pair = dance_case
    signs = pair.stations[0].profile.mirror_joint_signs
    trajectory_a, trajectory_b = (trajectory.joint_positions for trajectory in pair.trajectories)
    for segment in (segment for segment in SEGMENTS if segment.relation == "mirrored"):
        rows = _segment_rows(pair, segment.name)
        assert np.allclose(trajectory_b[rows, :ROLE_COUNT], trajectory_a[rows, :ROLE_COUNT] * signs, atol=1e-9)


def test_identical_segments_move_both_arms_the_same_way_and_solos_differ(dance_case: tuple) -> None:
    _, pair = dance_case
    trajectory_a, trajectory_b = (trajectory.joint_positions for trajectory in pair.trajectories)
    for segment in SEGMENTS:
        rows = _segment_rows(pair, segment.name)
        change_a = trajectory_a[rows, :ROLE_COUNT] - trajectory_a[rows[0], :ROLE_COUNT]
        change_b = trajectory_b[rows, :ROLE_COUNT] - trajectory_b[rows[0], :ROLE_COUNT]
        if segment.relation == "identical":
            assert np.allclose(change_a, change_b, atol=1e-9)
        if segment.name.startswith("solo"):
            assert not np.allclose(change_a, change_b, atol=1e-3)


def test_the_dance_has_no_collisions_between_arms_or_with_the_table(dance_case: tuple) -> None:
    args, pair = dance_case
    simulation = make_simulation(pair.stations, args.task, args.base_spacing, args.control)
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in pair.trajectories],
        [trajectory.labels for trajectory in pair.trajectories],
        pair.trajectories[0].timestep_seconds,
        args.checks,
    )
    assert failures == []


def test_mirror_pose_signs_follow_the_joints_each_role_drives(dance_case: tuple) -> None:
    _, pair = dance_case
    profile = pair.stations[0].profile
    signs = mirror_pose_signs(profile)
    assert signs[ROLE_COUNT] == 1.0  # the gripper is never reflected
    assert signs[0] == profile.mirror_joint_signs[0]  # yaw is joint 1 on both arms
