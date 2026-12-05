"""Two arms lifting one packet: the plans are exact mirrors, the jaws lie across the packet at pick and drop, the
packet is one shared body, and the grip barrier sits at the end of the close step."""

import numpy as np
import pytest
from core.planning import IKPlanner
from tasks.cooperative_lift import CooperativeArgs, CooperativePiperArgs, build_simulation, plan_lift


@pytest.fixture(scope="module", params=["yam", "piper"])
def lift_case(request: pytest.FixtureRequest) -> tuple:
    args = CooperativePiperArgs() if request.param == "piper" else CooperativeArgs()
    return args, plan_lift(args)


def test_arm_b_tool_is_the_reflection_of_arm_a_within_ik_tolerance(lift_case: tuple) -> None:
    args, plan = lift_case
    planner = IKPlanner(plan.stations[0].profile, args.planner)
    trajectory_a, trajectory_b = (trajectory.joint_positions for trajectory in plan.trajectories)
    positions_a = np.array([planner.fk(row[:6])[:3, 3] for row in trajectory_a])
    positions_b = np.array([planner.fk(row[:6])[:3, 3] for row in trajectory_b])
    assert (
        np.abs(positions_b - positions_a * [1.0, -1.0, 1.0]).max() < 1.5e-3
    )  # the IK solver's own tolerance; the plain sign flip is ~3 mm off on the Piper


def test_jaws_lie_across_the_packet_at_pick_and_drop(lift_case: tuple) -> None:
    args, plan = lift_case
    planner = IKPlanner(plan.stations[0].profile, args.planner)
    labels = plan.trajectories[0].labels
    for trajectory in plan.trajectories:
        for label in ("grasp:gripper", "release:gripper"):
            row = trajectory.joint_positions[labels.index(label)]
            jaw_axis = planner.fk(row[:6])[:3, 0]
            assert abs(jaw_axis[0]) > 0.999, f"{label}: jaws not along world X"


def test_the_packet_is_not_turned_between_pick_and_drop(lift_case: tuple) -> None:
    args, plan = lift_case
    planner = IKPlanner(plan.stations[0].profile, args.planner)
    labels = plan.trajectories[0].labels
    rows = plan.trajectories[0].joint_positions
    pick_rotation = planner.fk(rows[labels.index("grasp:gripper")][:6])[:3, :3]
    drop_rotation = planner.fk(rows[labels.index("release:gripper")][:6])[:3, :3]
    assert np.allclose(pick_rotation, drop_rotation, atol=1e-2)


def test_barrier_is_the_last_close_sample(lift_case: tuple) -> None:
    _, plan = lift_case
    labels = plan.trajectories[0].labels
    assert labels[plan.barrier_index] == "grasp:gripper"
    assert labels[plan.barrier_index + 1] == "lift"
    assert plan.trajectories[0].joint_positions[plan.barrier_index, 6] == 0.0


def test_both_arms_share_one_packet(lift_case: tuple) -> None:
    args, plan = lift_case
    simulation = build_simulation(args, plan)
    model = simulation.model
    assert [model.body(index).name for index in range(model.nbody)].count("gift") == 1
    assert simulation.controllers[0].gift_qpos_address == simulation.controllers[1].gift_qpos_address
    assert np.array_equal(plan.stations[0].pick_xyz, plan.stations[1].pick_xyz)
