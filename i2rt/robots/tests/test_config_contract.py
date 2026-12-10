"""The hardware YAMLs against docs/CONTRACT.md's schemas: every shipped file conforms, and broken ones are refused."""

import re
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from i2rt.contract import CONTRACT_VERSION, ArmConfig, GripperConfig, Validate, kind_of, main, validate_file
from i2rt.robots.utils import ArmType, GripperType

REPOSITORY = Path(__file__).resolve().parents[3]
CONFIG_DIRECTORY = REPOSITORY / "i2rt" / "robots" / "config"
CONTRACT_DOCUMENT = REPOSITORY / "docs" / "CONTRACT.md"


def _load(name: str) -> Dict[str, Any]:
    return yaml.safe_load((CONFIG_DIRECTORY / name).read_text())


def test_the_module_implements_the_documented_contract_version() -> None:
    title = CONTRACT_DOCUMENT.read_text().splitlines()[0]
    match = re.search(r"v(\d+\.\d+\.\d+)", title)
    assert match is not None, f"no version in the contract title {title!r}"
    assert match.group(1) == CONTRACT_VERSION


@pytest.mark.parametrize("path", sorted(CONFIG_DIRECTORY.glob("*.yml")), ids=lambda path: path.name)
def test_every_shipped_config_conforms(path: Path) -> None:
    assert validate_file(path) == []


@pytest.mark.parametrize("arm_type", [arm for arm in ArmType if arm != ArmType.NO_ARM], ids=lambda arm: arm.value)
def test_every_arm_variant_has_a_conforming_arm_config(arm_type: ArmType) -> None:
    path = CONFIG_DIRECTORY / f"{arm_type.family}_v{arm_type.version}.yml"
    assert kind_of(yaml.safe_load(path.read_text())) == "arm"
    assert validate_file(path) == []


@pytest.mark.parametrize("gripper_type", list(GripperType), ids=lambda gripper: gripper.value)
def test_every_gripper_has_a_conforming_gripper_config(gripper_type: GripperType) -> None:
    path = CONFIG_DIRECTORY / f"{gripper_type.value}.yml"
    assert kind_of(yaml.safe_load(path.read_text())) == "gripper"
    assert validate_file(path) == []


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda config: config.update(kp=config["kp"][:-1]), "kp has 5 values"),
        (lambda config: config["motor_list"].__setitem__(0, [1, "DM9999"]), "unknown motor type"),
        (lambda config: config["motor_list"].__setitem__(1, [1, "DM4340"]), "CAN ids repeat"),
        (lambda config: config.update(gripper_can_id=0x03), "already an arm joint's CAN id"),
        (lambda config: config.update(coulomb_friction=[-0.1] * 6), "must be >= 0"),
        (lambda config: config.update(directions=[2, 1, 1, 1, 1, 1]), "directions"),
        (lambda config: config.update(unknown_key=1), "Extra inputs"),
    ],
    ids=["length", "motor-type", "duplicate-id", "gripper-id", "friction", "direction", "unknown-key"],
)
def test_a_broken_arm_config_is_refused(change: Any, message: str) -> None:
    config = _load("yam_v1.yml")
    change(config)
    with pytest.raises(ValueError, match=message):
        ArmConfig.model_validate(config)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda config: config.pop("last_joint_mount"), "needs last_joint_mount"),
        (lambda config: config["last_joint_mount"]["yam"]["v1"].update(pos="0 0"), "pos needs 3 numbers"),
        (
            lambda config: config["last_joint_mount"]["yam"].update(version1=config["last_joint_mount"]["yam"]["v1"]),
            "v<N>",
        ),
        (lambda config: config.update(motor_type="DM9999"), "unknown motor type"),
        (lambda config: config["limiter"].update(force_torque_map="cubic"), "force_torque_map"),
    ],
    ids=["no-mount", "mount-vector", "version-key", "motor-type", "limiter-map"],
)
def test_a_broken_gripper_config_is_refused(change: Any, message: str) -> None:
    config = _load("linear_4310.yml")
    change(config)
    with pytest.raises(ValueError, match=message):
        GripperConfig.model_validate(config)


def test_the_validator_command_exits_1_on_a_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good, bad = CONFIG_DIRECTORY / "yam_v1.yml", tmp_path / "broken_v1.yml"
    config = _load("yam_v1.yml")
    config["kd"] = [1.0]
    bad.write_text(yaml.safe_dump(config))
    assert main(Validate(paths=(good,))) == 0
    assert main(Validate(paths=(good, bad))) == 1
    assert "kd has 1 values" in capsys.readouterr().err
