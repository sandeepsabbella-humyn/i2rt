"""Joint range and speed of every trajectory about to run, mirrored ones included, and the rig's joint-1 range."""

import numpy as np
import pytest
from core.arm_profile import get_arm_profile
from core.dual_hardware import HardwareOptions
from core.joint_limits import check_joint_limits, model_joint_limits, rig_joint_limits
from tasks.common_args import check_plan_joint_limits
from tasks.dual_gift_handover import DualArgs, plan_pair
from tasks.gift_handover import mirror_joint_positions

from i2rt.robots.utils import GripperType

TIMESTEP_SECONDS = 0.02
YAM = get_arm_profile("yam", GripperType.LINEAR_4310)
YAM_LIMITS = model_joint_limits(YAM.xml_path)


def still_trajectory(joint_positions_degrees: list, sample_count: int = 10) -> np.ndarray:
    """(T, 7): one pose held, gripper open."""
    row = np.append(np.radians(joint_positions_degrees), 1.0)
    return np.repeat(row[None, :], sample_count, axis=0)


def test_a_trajectory_inside_the_limits_passes() -> None:
    trajectory = still_trajectory([0, 30, 30, 0, 0, 0])
    assert check_joint_limits([trajectory], [["park"] * 10], [""], TIMESTEP_SECONDS, YAM_LIMITS, 1.5) == []


def test_a_mirror_image_can_leave_an_asymmetric_range() -> None:
    """Joint 1 spans [-150, +180] deg: +170 is legal, its mirror image -170 is not."""
    arm_a = still_trajectory([170, 30, 30, 0, 0, 0])
    arm_b = mirror_joint_positions(YAM, arm_a)
    failures = check_joint_limits(
        [arm_a, arm_b], [["sweep"] * 10] * 2, ["arm A", "arm B"], TIMESTEP_SECONDS, YAM_LIMITS
    )
    assert len(failures) == 1
    assert failures[0].startswith("arm B: joint 1 reaches -170.0 deg at 'sweep'")


def test_a_jump_between_samples_is_too_fast() -> None:
    trajectory = still_trajectory([0, 30, 30, 0, 0, 0])
    trajectory[5:, 4] += 0.1  # 0.1 rad in one 20 ms step = 5 rad/s
    labels = ["a"] * 5 + ["b"] * 5
    [failure] = check_joint_limits([trajectory], [labels], [""], TIMESTEP_SECONDS, YAM_LIMITS, 1.5)
    assert failure == "joint 5 needs 5.00 rad/s at 'b', over the 1.50 rad/s limit"


def test_the_rig_range_narrows_joint_1_and_never_widens_it() -> None:
    narrowed = rig_joint_limits(YAM_LIMITS, (-241.0, 85.0))
    assert np.degrees(narrowed[0]) == pytest.approx([-150.0, 85.0], abs=1e-3)  # the model stores -150 as -2.618 rad
    assert np.array_equal(narrowed[1:], YAM_LIMITS[1:])


@pytest.fixture(scope="module")
def dual_scene_1_pair() -> object:
    """The default two-arm handover plan; read-only, so one plan serves every test here."""
    return plan_pair(DualArgs())


def _check(args: DualArgs, pair: object) -> list:
    return check_plan_joint_limits(
        args,
        YAM.xml_path,
        [trajectory.joint_positions for trajectory in pair.trajectories],  # type: ignore[attr-defined]
        [trajectory.labels for trajectory in pair.trajectories],  # type: ignore[attr-defined]
        ["arm A", "arm B"],
        TIMESTEP_SECONDS,
    )


def test_the_dual_handover_is_refused_on_the_rig_where_arm_b_passes_joint_1_plus_85(
    dual_scene_1_pair: object, capsys: pytest.CaptureFixture[str]
) -> None:
    """Arm B mirrors arm A's -90 deg pick to +90 deg: inside the model, past this rig's re-zeroed stop."""
    assert _check(DualArgs(), dual_scene_1_pair) == []
    assert "would be refused" in capsys.readouterr().out
    [failure] = _check(DualArgs(hardware=HardwareOptions(enabled=True)), dual_scene_1_pair)
    assert failure.startswith("real arms (--hardware.joint1-range-deg): arm B: joint 1 reaches 90.0 deg")


def test_a_factory_zeroed_rig_accepts_the_dual_handover(dual_scene_1_pair: object) -> None:
    factory_zeroed = HardwareOptions(enabled=True, joint1_range_deg=(-150.0, 180.0))
    assert _check(DualArgs(hardware=factory_zeroed), dual_scene_1_pair) == []
