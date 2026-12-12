"""The viewer's two-arm scene: mirrored bases and gifts, arms posed by their reported joints, gifts carried only
while the gripper is closed on them."""

import mujoco
import numpy as np
import pytest
from core.arm_profile import get_arm_profile
from link.protocol import Phase, StateMessage
from tasks.sim_viewer import BASE_Y, ArmPoser, build_two_arm_scene, pick_world_xyz

from i2rt.robots.utils import GripperType


def state(joints: tuple, gripper: float) -> StateMessage:
    return StateMessage(sequence=1, jetson_time_seconds=0.0, phase=Phase.IDLE, joint_positions=joints,
                        gripper_position=gripper)  # fmt: skip


@pytest.fixture(scope="module")
def scene() -> tuple:
    model, stations = build_two_arm_scene(get_arm_profile("yam", GripperType("linear_4310")), ("left", "right"))
    return model, stations


def test_the_gifts_sit_on_each_arms_outer_side_mirrored() -> None:
    left, right = pick_world_xyz("left", 0.07), pick_world_xyz("right", 0.07)
    assert left[1] - BASE_Y["left"] == pytest.approx(-(right[1] - BASE_Y["right"]))
    assert left[1] > BASE_Y["left"] and right[1] < BASE_Y["right"], "away from the Jetson between the arms"


def test_each_arm_takes_its_reported_joints(scene: tuple) -> None:
    model, stations = scene
    data = mujoco.MjData(model)
    left, right = ArmPoser(model, stations[0]), ArmPoser(model, stations[1])
    joints = (0.5, 1.0, 0.8, -0.2, 0.1, 0.3)
    right.apply(model, data, state(joints, 1.0))
    assert np.allclose(data.qpos[[model.joint(f"right_joint{index}").qposadr[0] for index in range(1, 7)]], joints)
    assert np.allclose(data.qpos[[model.joint(f"joint{index}").qposadr[0] for index in range(1, 7)]], 0.0)
    left.apply(model, data, state(joints, 1.0))
    assert np.allclose(data.qpos[[model.joint(f"joint{index}").qposadr[0] for index in range(1, 7)]], joints)


def test_a_gift_moves_only_while_the_gripper_is_closed_on_it(scene: tuple) -> None:
    model, stations = scene
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    poser = ArmPoser(model, stations[1])
    gift = model.joint("right_gift_free").qposadr[0]
    start = data.qpos[gift : gift + 3].copy()
    poser.apply(model, data, state((0.0, 1.0, 0.8, 0.0, 0.0, 0.0), 0.0))
    assert np.allclose(data.qpos[gift : gift + 3], start), "closed far from the gift: it stays on the table"
    poser._holding = True
    poser.apply(model, data, state((0.0, 1.0, 0.8, 0.0, 0.0, 0.0), 0.0))
    held = data.qpos[gift : gift + 3].copy()
    assert np.linalg.norm(held - data.site_xpos[model.site("right_grasp_site").id]) < 0.02, "carried in the jaws"
    poser.apply(model, data, state((0.3, 1.2, 0.8, 0.0, 0.0, 0.0), 1.0))
    assert np.allclose(data.qpos[gift : gift + 3], held), "let go: it stays where it was released"
