"""Scene 2: the arms on the table's front edge, a chair in front of it, the person behind the chair. Checks the world
is what was specified, that every scenario plans in it without touching anything, and that the seat really is an
obstacle."""

import mujoco
import numpy as np
import pytest
from core.arm_profile import get_arm_profile
from core.contact_checks import CheckConfig
from tasks.cooperative_lift import CooperativeArgs, plan_lift
from tasks.cooperative_lift import build_simulation as build_lift_simulation
from tasks.dance import DanceArgs, plan_dance
from tasks.dance import build_simulation as build_dance_simulation
from tasks.dual_gift_handover import DualArgs, plan_pair
from tasks.dual_gift_handover import build_simulation as build_dual_simulation
from tasks.gift_handover import (
    Args,
    TaskConfig,
    apply_scene,
    make_sim,
    park_rotation,
    plan_for_scene,
    task_for_scene,
    top_down_rotation,
)
from tasks.layouts import SceneLayout, get_layout, require_yam_for_scene, scene_1_layout, yam_base_front_extent

from i2rt.robots.utils import GripperType

PROFILE = get_arm_profile("yam", GripperType.LINEAR_4310)
BASE_FRONT_HALF_DEPTH = 0.035
"""Read from the YAM's base mesh: it spans x = -0.035 to +0.035 about the joint-1 axis."""


@pytest.fixture(scope="module")
def layout() -> SceneLayout:
    return get_layout("scene_2", PROFILE)


def test_the_bases_sit_with_their_front_faces_flush_with_the_table_edge(layout: SceneLayout) -> None:
    assert yam_base_front_extent(PROFILE) == pytest.approx(BASE_FRONT_HALF_DEPTH, abs=1e-3)
    assert layout.base_x == pytest.approx(-BASE_FRONT_HALF_DEPTH, abs=1e-3)


def test_scene_1_is_the_original_scene() -> None:
    original = scene_1_layout()
    assert original.scene.chair is None and original.base_x == 0.0
    assert (original.handover_spacing, original.lift_spacing) == (0.80, 0.60)


def test_the_chair_is_where_it_was_specified(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    model = build_dual_simulation(DualArgs(scene="scene_2"), pair).model
    seat = model.geom("chair_seat")
    seat_min = seat.pos - seat.size
    seat_max = seat.pos + seat.size
    assert seat_max[2] == pytest.approx(0.05)  # the seat surface, 5 cm above the table top
    assert (seat_min[0], seat_max[0]) == pytest.approx((0.12, 0.62))  # 12 cm from the table edge, 50 cm deep
    assert (seat_min[1], seat_max[1]) == pytest.approx((-0.25, 0.25))  # 50 cm wide
    assert model.geom("person_legs").pos[0] == pytest.approx(0.75)  # 75 cm from the table edge, behind the chair


def test_the_two_arms_are_66_cm_apart_and_each_drops_in_its_own_frame(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    station_a, station_b = pair.stations
    assert station_a.base_position[1] - station_b.base_position[1] == pytest.approx(0.66)
    for station in pair.stations:
        assert station.drop_xyz == pytest.approx(np.array(station.base_position) + [0.58, 0.0, 0.20])


def test_the_gifts_rest_on_the_seat(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    simulation = build_dual_simulation(DualArgs(scene="scene_2"), pair)
    for station in pair.stations:
        assert simulation._gift_rest(station)[2] == pytest.approx(0.05 + 0.03)  # seat top + half the gift's height


@pytest.mark.parametrize("scenario", ["single arm", "dual handover", "dance", "cooperative lift"])
def test_every_scenario_plans_in_scene_2_without_touching_the_chair_or_anything_else(scenario: str) -> None:
    if scenario == "single arm":
        args = apply_scene(Args(scene="scene_2"))
        planner, _, trajectory = plan_for_scene(args)
        simulation = make_sim(args, planner)
        trajectories = [trajectory]
    elif scenario == "dual handover":
        args = DualArgs(scene="scene_2")
        pair = plan_pair(args)
        simulation, trajectories = build_dual_simulation(args, pair), pair.trajectories
    elif scenario == "dance":
        args = DanceArgs(scene="scene_2")
        pair = plan_dance(args)
        simulation, trajectories = build_dance_simulation(args, pair), pair.trajectories
    else:
        args = CooperativeArgs(scene="scene_2")
        plan = plan_lift(args)
        simulation, trajectories = build_lift_simulation(args, plan), plan.trajectories
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in trajectories],
        [trajectory.labels for trajectory in trajectories],
        trajectories[0].timestep_seconds,
        CheckConfig(),
    )
    assert failures == []
    assert "arm_chair" in simulation.plan_contact_monitors[0].kinds, "the chair must be among the checked contacts"


def test_pushing_the_tool_into_the_seat_is_caught(layout: SceneLayout) -> None:
    args = apply_scene(Args(scene="scene_2"))
    planner, _, trajectory = plan_for_scene(args)
    simulation = make_sim(args, planner)
    # a point 2 cm below the seat top over the seat's middle, in the left arm's frame, then mirrored onto the right arm
    # that stands there (straight ahead of the right arm is beside the seat, which only spans y = +-0.25)
    below_the_seat = planner.solve(
        np.array([0.335, -0.23, 0.03]),
        top_down_rotation(0.0),
        trajectory.joint_positions[100][:6] * PROFILE.mirror_joint_signs,
    )
    assert below_the_seat is not None
    rows = np.tile(np.append(below_the_seat * PROFILE.mirror_joint_signs, 1.0), (3, 1))
    failures = simulation.check_plan([rows], [["push"] * 3], 0.02, CheckConfig())
    assert any("chair" in failure for failure in failures), failures


def test_scene_2_is_for_the_yam_only() -> None:
    require_yam_for_scene("scene_1", "piper")
    with pytest.raises(SystemExit):
        require_yam_for_scene("scene_2", "piper")


def test_the_drop_is_far_out_and_the_gripper_tips_forward_to_reach_it(layout: SceneLayout) -> None:
    task = task_for_scene(layout, layout.handover_spacing / 2, layout.gift_offset_y)
    assert task.drop_xyz == pytest.approx((0.58, 0.0, 0.20))  # 0.58 m out in the arm's own frame, azimuth 0
    assert task.pick_radius < 0.42  # the pick stays straight down, which reaches about 0.42 m from the base
    assert task.drop_tilt_deg == pytest.approx(45.0)  # tipped forward at the drop: straight down stops near 0.46 m


def test_the_single_arm_stands_where_the_right_arm_stands_and_runs_its_trajectory(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    right_station, right_trajectory = pair.stations[1], pair.trajectories[1]
    args = apply_scene(Args(scene="scene_2"))
    planner, _, trajectory = plan_for_scene(args)
    station = make_sim(args, planner).stations[0]
    assert station.base_position == pytest.approx(right_station.base_position)  # y = -0.33, not the origin
    assert station.pick_xyz == pytest.approx(right_station.pick_xyz)
    assert station.drop_xyz == pytest.approx(right_station.drop_xyz)
    assert np.array_equal(trajectory.joint_positions, right_trajectory.joint_positions)
    assert trajectory.labels == right_trajectory.labels


def test_the_gift_is_carried_back_to_the_look_pose_and_then_extended_to_the_drop(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    labels = pair.trajectories[0].labels
    order = [
        labels.index(name) for name in ("lift", "carry_to_park", "extend_to_drop", "release:gripper", "park_return")
    ]
    assert order == sorted(order), "the carry goes lift, back to the look pose, out to the drop, release, park"
    assert "above_drop" not in labels  # no straight carry at a fixed height
    rows = pair.trajectories[0].joint_positions
    last_carry_row = max(index for index, label in enumerate(labels) if label == "carry_to_park")
    look_pose = rows[-1][:6]  # the plan returns to the look pose at its very end
    assert rows[last_carry_row][:6] == pytest.approx(look_pose)  # and the carry ends exactly there


def test_reaching_into_a_side_wall_is_caught(layout: SceneLayout) -> None:
    args = apply_scene(Args(scene="scene_2"))
    planner, _, _ = plan_for_scene(args)
    simulation = make_sim(args, planner)
    # tool pointing ahead, inside the wall on the lone arm's side (y = -0.235; there the wall is 15 cm high), 15 cm up
    # the point is given in the left arm's frame and mirrored onto the right arm that stands there
    into_wall = planner.solve(np.array([0.535, -0.095, 0.15]), park_rotation(TaskConfig()), planner.profile.park_seed)
    assert into_wall is not None
    rows = np.tile(np.append(into_wall * PROFILE.mirror_joint_signs, 1.0), (3, 1))
    failures = simulation.check_plan([rows], [["push"] * 3], 0.02, CheckConfig())
    assert any("chair" in failure for failure in failures), failures


def test_the_side_walls_are_triangles_rising_from_the_front_edge_to_the_back(layout: SceneLayout) -> None:
    pair = plan_pair(DualArgs(scene="scene_2"))
    model = build_dual_simulation(DualArgs(scene="scene_2"), pair).model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for side in ("left", "right"):
        geom = model.geom(f"chair_side_{side}")
        first = model.mesh_vertadr[geom.dataid[0]]
        vertices = model.mesh_vert[first : first + model.mesh_vertnum[geom.dataid[0]]]
        world = vertices @ data.geom_xmat[geom.id].reshape(3, 3).T + data.geom_xpos[geom.id]
        assert world[:, 0].min() == pytest.approx(0.12) and world[:, 0].max() == pytest.approx(0.62)
        assert world[:, 2].min() == pytest.approx(0.05) and world[:, 2].max() == pytest.approx(
            0.25
        )  # 20 cm at the back
        at_front = world[np.isclose(world[:, 0], 0.12)]
        assert at_front[:, 2].max() == pytest.approx(0.05)  # no height at the front edge


def test_the_lift_hoists_the_packet_holds_it_ten_seconds_lets_go_and_returns_to_the_look_pose(
    layout: SceneLayout,
) -> None:
    plan = plan_lift(CooperativeArgs(scene="scene_2"))
    labels = plan.trajectories[0].labels
    timestep = plan.trajectories[0].timestep_seconds
    assert labels.count("lift:gripper") * timestep == pytest.approx(10.0, abs=0.1)  # held for ten seconds
    order = [
        labels.index(name) for name in ("grasp:gripper", "lift", "lift:gripper", "release:gripper", "park_return")
    ]
    assert order == sorted(order), "grasp, hoist, hold, let go, back to the look pose"
    assert labels[-1] == "park_return"
    assert "above_drop" not in labels  # nothing is carried to a drop
    hold_row = plan.trajectories[0].joint_positions[labels.index("lift:gripper")]
    assert hold_row[6] == pytest.approx(0.0)  # the grippers stay closed through the hold
    assert plan.stations[0].drop_xyz[2] == pytest.approx(layout.packet_hoist_z)  # let go at the top
