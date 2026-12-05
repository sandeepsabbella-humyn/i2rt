"""Everything the demo needs to know about one arm: its model, how it is driven, and where its parts are named."""

from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from i2rt.motor_drivers.utils import MotorType
from i2rt.robot_models import ARM_YAM_XML_PATH
from i2rt.robots.utils import ArmType, GripperType, _load_arm_config, combine_arm_and_gripper_xml

PIPER_XML_PATH = str(Path(ARM_YAM_XML_PATH).parents[2] / "agileX_piper" / "agileX_piper.xml")


class ControlMode(Enum):
    TORQUE_PD = "torque_pd"
    """The demo computes joint torques: PD on the planned trajectory plus gravity compensation (the YAM's MIT mode)."""
    POSITION_ACTUATORS = "position_actuators"
    """The model's own position actuators track the planned joint angles, with the gains in the model file."""


@dataclass(frozen=True)
class ArmProfile:
    name: str
    xml_path: str
    control_mode: ControlMode
    mount_body_name: str
    """Body the gripper hangs from: the wrist camera and the disturbance wrench attach to it."""
    arm_body_names: Tuple[str, ...]
    """Every body of the arm, fingers included, for contact classification."""
    neighbour_body_pairs: Tuple[Tuple[str, str], ...]
    """Pairs of touching links whose convex hulls overlap slightly; they never collide."""
    finger_body_names: Tuple[str, str]
    finger_joint_names: Tuple[str, str]
    finger_open_at_upper_limit: Tuple[bool, bool]
    """For each finger, whether the open jaw is at the upper end of its joint range."""
    mirror_joint_signs: np.ndarray
    """Signs that turn a joint trajectory into its reflection about the arm's x-z plane (y -> -y): the joints whose
    axes lie in that plane reverse, the others keep their sign. Measured against the model's forward kinematics."""
    needs_finger_pads: bool
    """True when the fingertip meshes are hollow wedges that grip a box badly; the scene then adds flat pads."""
    park_seed: np.ndarray
    top_down_seed_tail: np.ndarray
    """Joints 2..N of an IK seed on the top-down branch; joint 1 is set from the gift's bearing."""
    kp: Optional[np.ndarray] = None
    kd: Optional[np.ndarray] = None
    coulomb_friction: Optional[np.ndarray] = None
    torque_limits: Optional[np.ndarray] = None
    arm_actuator_names: Tuple[str, ...] = ()
    gripper_actuator_name: Optional[str] = None


def yam_profile(gripper: GripperType) -> ArmProfile:
    hardware_config = _load_arm_config(ArmType.YAM)
    chain = ["base", "link1", "link2", "link3", "link4", "link5", "gripper"]
    return ArmProfile(
        name="yam",
        xml_path=combine_arm_and_gripper_xml(ArmType.YAM, gripper),
        control_mode=ControlMode.TORQUE_PD,
        mount_body_name="gripper",
        arm_body_names=("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right"),
        neighbour_body_pairs=(
            *pairwise(chain),
            ("link5", "tip_left"),
            ("link5", "tip_right"),
            ("gripper", "tip_right"),
        ),
        finger_body_names=("tip_left", "tip_right"),
        finger_joint_names=("joint7", "joint8"),
        finger_open_at_upper_limit=(True, True),
        mirror_joint_signs=np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),
        needs_finger_pads=True,
        park_seed=np.array([0.0, 0.2, 0.3, 0.1, 0.0, 0.0]),
        top_down_seed_tail=np.array([1.2, 1.0, -1.5, 0.0, 0.0]),
        kp=hardware_config.kp,
        kd=hardware_config.kd,
        coulomb_friction=hardware_config.coulomb_friction,
        torque_limits=np.array(
            [MotorType.get_motor_constants(motor_type).TORQUE_MAX for _, motor_type in hardware_config.motor_list]
        ),
    )


def piper_profile() -> ArmProfile:
    chain = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6"]
    return ArmProfile(
        name="piper",
        xml_path=PIPER_XML_PATH,
        control_mode=ControlMode.POSITION_ACTUATORS,
        mount_body_name="link6",
        arm_body_names=(*chain, "link7", "link8"),
        neighbour_body_pairs=(*pairwise(chain), ("link6", "link7"), ("link6", "link8")),
        finger_body_names=("link7", "link8"),
        finger_joint_names=("joint7", "joint8"),
        finger_open_at_upper_limit=(True, False),
        mirror_joint_signs=np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0]),
        needs_finger_pads=False,
        park_seed=np.array([0.0, 1.1, -0.15, 0.0, -1.0, 0.0]),
        top_down_seed_tail=np.array([1.5, -1.2, 0.0, 0.0, 0.0]),
        arm_actuator_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        gripper_actuator_name="gripper",
    )


def get_arm_profile(arm_name: str, gripper: GripperType) -> ArmProfile:
    if arm_name == "yam":
        return yam_profile(gripper)
    if arm_name == "piper":
        return piper_profile()
    raise ValueError(f"unknown arm {arm_name!r}")
