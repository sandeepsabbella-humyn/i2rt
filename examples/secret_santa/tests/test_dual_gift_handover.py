"""Two arms side by side: arm B is the exact mirror image of arm A, nothing collides, and each arm sees only its own
person."""

import mujoco
import numpy as np
import pytest
from core.planning import IKPlanner
from perception.sim_camera import SimCamera, SimPersonOracle
from tasks.dual_gift_handover import DualArgs, DualPiperArgs, build_simulation, plan_pair
from tasks.gift_handover import Args, PiperArgs, plan_handover
from tasks.layouts import scene_1_layout

MIRROR_POSITION_TOLERANCE_METERS = {"yam": 1e-3, "piper": 5e-3}


@pytest.fixture(scope="module", params=["yam", "piper"])
def dual_case(request: pytest.FixtureRequest) -> tuple:
    args = DualPiperArgs() if request.param == "piper" else DualArgs()
    return request.param, args, plan_pair(args)


def test_arm_a_is_the_single_arm_plan(dual_case: tuple) -> None:
    arm_type, _, pair = dual_case
    single_args = PiperArgs() if arm_type == "piper" else Args()
    _, _, single_trajectory = plan_handover(single_args)
    assert np.array_equal(pair.trajectories[0].joint_positions, single_trajectory.joint_positions)


def test_arm_b_follows_the_mirror_image_of_arm_a(dual_case: tuple) -> None:
    arm_type, _, pair = dual_case
    profile = pair.stations[0].profile
    planner = IKPlanner(profile, dual_case[1].planner)
    trajectory_a, trajectory_b = (trajectory.joint_positions for trajectory in pair.trajectories)
    assert trajectory_a.shape == trajectory_b.shape
    assert np.array_equal(trajectory_a[:, 6], trajectory_b[:, 6])
    assert np.all(trajectory_b[:, :6] >= planner.limits[:, 0] - 1e-6)
    assert np.all(trajectory_b[:, :6] <= planner.limits[:, 1] + 1e-6)
    mirrored_positions = np.array([planner.fk(row[:6])[:3, 3] for row in trajectory_a]) * [1.0, -1.0, 1.0]
    positions_b = np.array([planner.fk(row[:6])[:3, 3] for row in trajectory_b])
    assert np.abs(positions_b - mirrored_positions).max() < MIRROR_POSITION_TOLERANCE_METERS[arm_type]


def test_stations_are_mirrored_about_the_table_centre(dual_case: tuple) -> None:
    _, _, pair = dual_case
    station_a, station_b = pair.stations
    spacing = scene_1_layout().handover_spacing
    assert station_a.base_position[1] == pytest.approx(spacing / 2)
    assert station_b.base_position[1] == pytest.approx(-spacing / 2)
    assert station_b.pick_xyz == pytest.approx(station_a.pick_xyz * [1.0, -1.0, 1.0])
    assert station_b.drop_xyz == pytest.approx(station_a.drop_xyz * [1.0, -1.0, 1.0])
    assert abs(station_a.pick_xyz[1]) < station_a.base_position[1]  # the gifts lie between the arms


def test_the_pair_plan_has_no_collisions_between_arms_or_with_anything(dual_case: tuple) -> None:
    _, args, pair = dual_case
    simulation = build_simulation(args, pair)
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in pair.trajectories],
        [trajectory.labels for trajectory in pair.trajectories],
        pair.trajectories[0].timestep_seconds,
        args.checks,
    )
    assert failures == []


def test_each_arm_sees_only_the_person_in_front_of_it(dual_case: tuple) -> None:
    _, args, pair = dual_case
    simulation = build_simulation(args, pair)
    try:
        cameras = [SimCamera(simulation, station.name("wrist_cam")) for station in pair.stations]
    except Exception as error:  # no OpenGL context on this machine
        pytest.skip(f"cannot render: {error}")
    oracles = [
        SimPersonOracle(camera, person_geom_prefix=station.name("person_"))
        for camera, station in zip(cameras, pair.stations, strict=True)
    ]
    simulation.reset([trajectory.joint_positions[0] for trajectory in pair.trajectories])
    try:
        for visible_index in range(2):
            simulation.set_person_visible(False)
            simulation.set_person_visible(True, visible_index)
            mujoco.mj_forward(simulation.model, simulation.data)
            sees_person = [oracle.detect() is not None for oracle in oracles]
            assert sees_person == [index == visible_index for index in range(2)]
    finally:
        for camera in cameras:
            camera.close()
