"""The planned handover trajectories are pinned: a refactor that changes a plan must change these numbers on purpose."""

import hashlib
from typing import NamedTuple

import numpy as np
import pytest
from core.planning import IKPlanner, PlannedTrajectory, Waypoint
from tasks.gift_handover import Args, PiperArgs, make_sim, plan_handover

PIPER_SHAPE = (724, 7)
PIPER_LABELS_MD5 = "ad9f6c0ca23bd57125be365392ddbc55"
PIPER_SUM = 480.692389

EXPECTED_PLANS = {
    "fixed": {
        "shape": (704, 7),
        "labels_md5": "96d969cf0684efb35e6c8d99077c1755",
        "joint_position_sum": 774.201168,
    },
    "observe": {
        "shape": (799, 7),
        "labels_md5": "f910f5780b19e970c2e93c00cf011a8e",
        "joint_position_sum": 746.65177,
    },
    "piper": {"shape": PIPER_SHAPE, "labels_md5": PIPER_LABELS_MD5, "joint_position_sum": PIPER_SUM},
}


class PlannedCase(NamedTuple):
    name: str
    args: Args
    planner: IKPlanner
    park_joint_positions: np.ndarray
    trajectory: PlannedTrajectory


@pytest.fixture(scope="module", params=["fixed", "observe", "piper"])
def planned_case(request: pytest.FixtureRequest) -> PlannedCase:
    args = PiperArgs() if request.param == "piper" else Args(observe=request.param == "observe")
    planner, park_joint_positions, trajectory = plan_handover(args)
    return PlannedCase(request.param, args, planner, park_joint_positions, trajectory)


def test_trajectory_matches_the_pinned_plan(planned_case: PlannedCase) -> None:
    expected = EXPECTED_PLANS[planned_case.name]
    joint_positions = planned_case.trajectory.joint_positions
    assert joint_positions.shape == expected["shape"]
    assert hashlib.md5("|".join(planned_case.trajectory.labels).encode()).hexdigest() == expected["labels_md5"]
    assert joint_positions.sum() == pytest.approx(expected["joint_position_sum"], abs=1e-3)


def test_plan_has_no_collisions(planned_case: PlannedCase) -> None:
    trajectory = planned_case.trajectory
    failures = make_sim(planned_case.args, planned_case.planner).check_plan(
        [trajectory.joint_positions], [trajectory.labels], trajectory.timestep_seconds, planned_case.args.checks
    )
    assert failures == []


def test_plan_ends_at_the_park_pose(planned_case: PlannedCase) -> None:
    final_joint_positions = planned_case.trajectory.joint_positions[-1, :6]
    assert np.allclose(final_joint_positions, planned_case.park_joint_positions, atol=1e-6)


def test_a_joint_space_waypoint_holds_for_its_dwell(planned_case: PlannedCase) -> None:
    if planned_case.name == "piper":
        pytest.skip("the hand-handover planner runs on YAM arms only")
    planner, park = planned_case.planner, planned_case.park_joint_positions
    target = park + 0.2 * (planner.limits.mean(axis=1) - park)
    pose = planner.fk(target)
    look = Waypoint(
        "look", pose[:3, 3], pose[:3, :3], 0.5, dwell_seconds=1.5, joint_space=True, joint_positions=target
    )
    trajectory = planner.plan([look], park, table_floor_z=-1.0)
    held_seconds = trajectory.labels.count("look:gripper") * trajectory.timestep_seconds
    assert held_seconds == pytest.approx(1.5, abs=trajectory.timestep_seconds)


def test_observe_pose_is_top_down_over_the_pick_spot() -> None:
    args = Args(observe=True)
    planner, _, trajectory = plan_handover(args)
    observe_index = trajectory.labels.index("observe_hold")
    observe_pose = planner.fk(trajectory.joint_positions[observe_index, :6])
    assert observe_pose[2, 3] == pytest.approx(args.task.table_z + args.task.observe_height, abs=2e-3)
    approach_axis = observe_pose[:3, 2]
    assert np.allclose(approach_axis, [0.0, 0.0, -1.0], atol=2e-2)


def test_piper_tool_sites_share_the_flange_axes_and_grasp_site_is_at_the_finger_ends() -> None:
    import mujoco

    planner, _, _ = plan_handover(PiperArgs())
    model = mujoco.MjModel.from_xml_path(planner.xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grasp_site, tcp_site = model.site("grasp_site"), model.site("tcp_site")
    grasp_rotation = data.site_xmat[grasp_site.id].reshape(3, 3)
    assert np.allclose(grasp_rotation, data.site_xmat[tcp_site.id].reshape(3, 3), atol=1e-6)
    grasp_in_tool_frame = grasp_rotation.T @ (data.site_xpos[grasp_site.id] - data.site_xpos[tcp_site.id])
    assert np.allclose(grasp_in_tool_frame, [0.0, 0.0, 0.135], atol=1e-6)
