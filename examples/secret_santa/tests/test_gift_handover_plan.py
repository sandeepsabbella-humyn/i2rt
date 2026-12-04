"""The planned handover trajectories are pinned: a refactor that changes a plan must change these numbers on purpose."""

import hashlib
from typing import NamedTuple

import numpy as np
import pytest
from core.planning import IKPlanner, PlannedTrajectory
from tasks.gift_handover import Args, make_sim, plan_handover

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
}


class PlannedCase(NamedTuple):
    name: str
    args: Args
    planner: IKPlanner
    park_joint_positions: np.ndarray
    trajectory: PlannedTrajectory


@pytest.fixture(scope="module", params=["fixed", "observe"])
def planned_case(request: pytest.FixtureRequest) -> PlannedCase:
    args = Args(observe=request.param == "observe")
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
        trajectory.joint_positions, trajectory.labels, trajectory.timestep_seconds, planned_case.args.checks
    )
    assert failures == []


def test_plan_ends_at_the_park_pose(planned_case: PlannedCase) -> None:
    final_joint_positions = planned_case.trajectory.joint_positions[-1, :6]
    assert np.allclose(final_joint_positions, planned_case.park_joint_positions, atol=1e-6)


def test_observe_pose_is_top_down_over_the_pick_spot() -> None:
    args = Args(observe=True)
    planner, _, trajectory = plan_handover(args)
    observe_index = trajectory.labels.index("observe_hold")
    observe_pose = planner.fk(trajectory.joint_positions[observe_index, :6])
    assert observe_pose[2, 3] == pytest.approx(args.task.table_z + args.task.observe_height, abs=2e-3)
    approach_axis = observe_pose[:3, 2]
    assert np.allclose(approach_axis, [0.0, 0.0, -1.0], atol=2e-2)
