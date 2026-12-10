"""Machine-readable schemas for the files i2rt reads, and a validator for them (see docs/CONTRACT.md).

The hardware YAMLs under ``i2rt/robots/config/`` are the inputs a new arm, revision or gripper is added through, so
they are what this module validates: a file with a ``motor_list`` is an arm config, any other a gripper config.

    python -m i2rt.contract validate i2rt/robots/config/*.yml    # exit 1 and one line per problem on a bad file
    python -m i2rt.contract schema arm                           # the JSON Schema of an arm config
"""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import tyro
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from i2rt.motor_drivers.utils import MotorType

CONTRACT_VERSION = "1.1.0"
"""The version of docs/CONTRACT.md these schemas implement."""

KNOWN_MOTOR_TYPES = frozenset(
    value for name, value in vars(MotorType).items() if not name.startswith("_") and isinstance(value, str)
)


def _floats(text: str, count: int, field_name: str) -> str:
    """An MJCF vector attribute: ``count`` whitespace-separated numbers."""
    parts = text.split()
    if len(parts) != count:
        raise ValueError(f"{field_name} needs {count} numbers, got {len(parts)}: {text!r}")
    for part in parts:
        float(part)
    return text


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FourBarTransmission(_Strict):
    """A joint driven through a four-bar linkage (``i2rt/robots/four_bar.py``). Lengths in mm, angles in degrees."""

    ground: float
    crank: float
    coupler: float
    rocker: float
    phase_deg: float
    motor_range_deg: Tuple[float, float]
    branch: Literal[-1, 1]
    sign: Literal[-1, 1]


class ArmConfig(_Strict):
    """``i2rt/robots/config/<family>_v<N>.yml``: one arm variant's motors, gains and gravity compensation."""

    motor_list: List[Tuple[int, str]] = Field(description="(CAN id, motor type) per arm joint, joint 1 first")
    directions: List[Literal[-1, 1]] = Field(description="motor polarity per arm joint")
    kp: List[float] = Field(description="position gain per arm joint, MIT units (0..500)")
    kd: List[float] = Field(description="damping gain per arm joint, MIT units (0..5)")
    gravity_comp_factor: List[float]
    grav_comp_kd: List[float] = Field(description="MIT kd used only in gravity-compensation idle mode")
    coulomb_friction: List[float] = Field(description="Coulomb friction feedforward per arm joint, N m, >= 0")
    gripper_can_id: int = Field(0x07, description="CAN id of the gripper motor appended after the arm joints")
    motor_registers: Dict[str, List[float]] = Field(
        default_factory=dict, description="register name -> value per arm joint, compared (never written) at startup"
    )
    transmissions: Dict[str, FourBarTransmission] = Field(default_factory=dict, description="'joint<N>' -> linkage")
    breakaway_friction: Optional[List[float]] = Field(None, description="measured stiction per joint, N m")
    kinetic_friction: Optional[List[float]] = Field(None, description="measured kinetic friction per joint, N m")
    osc: Dict[str, Any] = Field(default_factory=dict, description="Arm7OSC keyword arguments (not schema-checked)")

    @field_validator("motor_list")
    @classmethod
    def _known_motor_types(cls, motor_list: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        for can_id, motor_type in motor_list:
            if motor_type not in KNOWN_MOTOR_TYPES:
                raise ValueError(f"motor {can_id:#x}: unknown motor type {motor_type!r}")
        can_ids = [can_id for can_id, _ in motor_list]
        if len(set(can_ids)) != len(can_ids):
            raise ValueError(f"CAN ids repeat: {can_ids}")
        return motor_list

    @model_validator(mode="after")
    def _consistent(self) -> "ArmConfig":
        joint_count = len(self.motor_list)
        per_joint = {
            "directions": self.directions,
            "kp": self.kp,
            "kd": self.kd,
            "gravity_comp_factor": self.gravity_comp_factor,
            "grav_comp_kd": self.grav_comp_kd,
            "coulomb_friction": self.coulomb_friction,
            "breakaway_friction": self.breakaway_friction,
            "kinetic_friction": self.kinetic_friction,
            **{f"motor_registers.{name}": values for name, values in self.motor_registers.items()},
        }
        for name, values in per_joint.items():
            if values is not None and len(values) != joint_count:
                raise ValueError(f"{name} has {len(values)} values; motor_list has {joint_count} joints")
        if any(value < 0 for value in self.coulomb_friction):
            raise ValueError(f"coulomb_friction must be >= 0: {self.coulomb_friction}")
        if self.gripper_can_id in {can_id for can_id, _ in self.motor_list}:
            raise ValueError(f"gripper_can_id {self.gripper_can_id:#x} is already an arm joint's CAN id")
        for joint_name in self.transmissions:
            match = re.fullmatch(r"joint(\d+)", joint_name)
            if match is None or not 1 <= int(match.group(1)) <= joint_count:
                raise ValueError(f"transmissions.{joint_name} is not an arm joint (joint1..joint{joint_count})")
        if "friction_ff" in self.osc and self.kinetic_friction is None:
            raise ValueError("osc.friction_ff needs kinetic_friction")
        return self


class LastJointMount(_Strict):
    """Where a gripper bolts onto an arm: the terminal mount frame and its joint axis, MJCF attribute strings."""

    pos: str
    quat: str
    axis: str
    gripper_pos: Optional[str] = None
    gripper_quat: Optional[str] = None

    @model_validator(mode="after")
    def _vectors(self) -> "LastJointMount":
        _floats(self.pos, 3, "pos")
        _floats(self.quat, 4, "quat")
        _floats(self.axis, 3, "axis")
        if self.gripper_pos is not None:
            _floats(self.gripper_pos, 3, "gripper_pos")
        if self.gripper_quat is not None:
            _floats(self.gripper_quat, 4, "gripper_quat")
        return self


class GripperLimiter(_Strict):
    """The force limiter's parameters (``i2rt/robots/motor_chain_robot.py``)."""

    clog_force_threshold: float
    clog_speed_threshold: float
    sign: float
    force_torque_map: Literal["linear", "crank"]
    motor_stroke: Optional[float] = None
    gripper_stroke: Optional[float] = None
    gripper_close_angle: Optional[float] = None
    gripper_open_angle: Optional[float] = None
    motor_reading_offset: Optional[float] = None


MountsByArm = Dict[str, Union[LastJointMount, Dict[str, LastJointMount]]]
"""``arm family -> v<N> -> mount`` (current), or ``arm family -> mount`` (un-versioned, still accepted)."""


class GripperConfig(_Strict):
    """``i2rt/robots/config/<gripper>.yml``: one gripper (or passive end effector) and its mount on every arm."""

    motor_type: str = Field(description="a MotorType name, or '' for a passive end effector (no motor)")
    motor_kp: float
    motor_kd: float
    motor_direction: Literal[-1, 1] = 1
    gripper_limits: Optional[Tuple[float, float]] = Field(None, description="[closed, open] motor positions, rad")
    needs_calibration: bool
    limiter: Optional[GripperLimiter] = None
    last_joint_mount: Optional[Union[LastJointMount, MountsByArm]] = None
    joint6_mount: Optional[Union[LastJointMount, MountsByArm]] = Field(None, description="legacy name, still read")

    @model_validator(mode="after")
    def _consistent(self) -> "GripperConfig":
        if self.motor_type and self.motor_type not in KNOWN_MOTOR_TYPES:
            raise ValueError(f"unknown motor type {self.motor_type!r}")
        if self.last_joint_mount is None and self.joint6_mount is None:
            raise ValueError("needs last_joint_mount")
        mounts = self.last_joint_mount if self.last_joint_mount is not None else self.joint6_mount
        if isinstance(mounts, dict):
            for arm, by_version in mounts.items():
                if isinstance(by_version, dict):
                    for version in by_version:
                        if not re.fullmatch(r"v\d+", version):
                            raise ValueError(f"last_joint_mount.{arm}.{version}: a version key is v<N>")
        return self


def kind_of(config: Dict[str, Any]) -> Literal["arm", "gripper"]:
    """An arm config lists its motors (``motor_list``); a gripper config does not. File names cannot tell: the teaching
    handles are grippers named ``yam_teaching_handle_v<N>.yml``."""
    return "arm" if "motor_list" in config else "gripper"


def validate_file(path: Path) -> List[str]:
    """Every problem with one config file, one line each; empty when it conforms."""
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        return [f"{path}: cannot read: {error}"]
    if not isinstance(raw, dict):
        return [f"{path}: not a YAML mapping"]
    schema = ArmConfig if kind_of(raw) == "arm" else GripperConfig
    try:
        schema.model_validate(raw)
    except ValidationError as error:
        return [
            f"{path}: {'.'.join(str(part) for part in issue['loc']) or '<file>'}: {issue['msg']}"
            for issue in error.errors()
        ]
    return []


@dataclass
class Validate:
    """Validate config files against the contract's schemas. Exit 1 if any does not conform."""

    paths: Annotated[Tuple[Path, ...], tyro.conf.Positional]


@dataclass
class Schema:
    """Print the JSON Schema of one config kind."""

    kind: Annotated[Literal["arm", "gripper"], tyro.conf.Positional]


def main(command: Union[Validate, Schema]) -> int:
    if isinstance(command, Schema):
        schema = ArmConfig if command.kind == "arm" else GripperConfig
        print(json.dumps(schema.model_json_schema(), indent=2))
        return 0
    problems = [problem for path in command.paths for problem in validate_file(path)]
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"contract {CONTRACT_VERSION}: {len(command.paths)} file(s), {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(tyro.cli(Union[Validate, Schema])))  # type: ignore[arg-type]
