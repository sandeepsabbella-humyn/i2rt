"""The two arms: the left arm mirrors the right one about the x-z plane, picks from its outer side, stays inside this
rig's joint-1 range, and delivers in the simulation."""

import io
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from core.prefixed_lines import PrefixedLines
from link.protocol import SIDE_PORTS
from tasks import two_arm_handover
from tasks.hand_handover import OUTER_PICK_BEARING_DEG, for_side, mirror_y_range, plan_fixed
from test_hand_handover import fast_args, quick_script, run_handover


def test_the_right_arm_is_left_as_given_and_takes_its_port() -> None:
    args = for_side(replace(fast_args(), side="right"))
    assert args.task.pick_bearing_deg == OUTER_PICK_BEARING_DEG
    assert args.link.port == SIDE_PORTS["right"]


def test_the_left_arm_mirrors_bearings_yaws_and_zone() -> None:
    right = for_side(replace(fast_args(), side="right"))
    left = for_side(replace(fast_args(), side="left"))
    assert left.task.pick_bearing_deg == -right.task.pick_bearing_deg > 0, "the left arm picks from +y, its outer side"
    assert left.task.pick_yaw_deg == -right.task.pick_yaw_deg
    assert left.follow.zone_min == (right.follow.zone_min[0], -right.follow.zone_max[1], right.follow.zone_min[2])
    assert left.follow.zone_max == (right.follow.zone_max[0], -right.follow.zone_min[1], right.follow.zone_max[2])
    assert left.link.port == SIDE_PORTS["left"]


def test_an_explicit_port_wins_over_the_side() -> None:
    args = fast_args()
    args = replace(args, side="left", link=replace(args.link, port=12000))
    assert for_side(args).link.port == 12000


def test_mirroring_a_box_twice_gives_it_back() -> None:
    low, high = (0.1, -0.3, 0.0), (0.2, 0.1, 0.5)
    assert mirror_y_range(*mirror_y_range(low, high)) == (low, high)


def test_the_left_arms_fixed_paths_mirror_the_rights_and_stay_inside_joint_1s_range() -> None:
    right = plan_fixed(for_side(replace(fast_args(), side="right")))
    left = plan_fixed(for_side(replace(fast_args(), side="left")))  # plan_fixed refuses a path outside the rig limits
    low, high = np.radians(fast_args().hardware.joint1_range_deg)
    for trajectory in (left.to_observe, left.to_watch, left.sweep):
        assert low <= trajectory.joint_positions[:, 0].min() and trajectory.joint_positions[:, 0].max() <= high
    right_observe, left_observe = (
        right.planner.fk(right.observe_joint_positions),
        left.planner.fk(left.observe_joint_positions),
    )
    assert np.allclose(left_observe[:3, 3] * [1, -1, 1], right_observe[:3, 3], atol=2e-3)


@pytest.mark.parametrize("side", ["left", "right"])
def test_each_side_delivers_in_the_simulation(side: str, monkeypatch: pytest.MonkeyPatch) -> None:
    args = for_side(replace(fast_args(), side=side))
    plans = plan_fixed(args)
    outcome, _, _ = run_handover(plans, monkeypatch, quick_script(args), args=args)
    assert outcome == "delivered"


def test_each_arm_gets_its_channel_calibration_range_port_and_start() -> None:
    args = two_arm_handover.Args(
        left=two_arm_handover.SideOptions(calibration=Path("left.yml"), joint1_range_deg=(-150.0, 100.0)),
        right=two_arm_handover.SideOptions(calibration=Path("right.yml")),
    )
    args.hardware = replace(args.hardware, enabled=True, channels=("can3", "can4"))
    left, right = (two_arm_handover.side_args(args, side) for side in ("left", "right"))
    assert (left.side, left.hardware.channels, left.calibration, left.link.port) == (
        "left",
        ("can3",),
        Path("left.yml"),
        11480,
    )
    assert (right.side, right.hardware.channels, right.calibration, right.link.port) == (
        "right",
        ("can4",),
        Path("right.yml"),
        11481,
    )
    assert left.hardware.joint1_range_deg == (-150.0, 100.0)
    assert right.hardware.joint1_range_deg == args.hardware.joint1_range_deg
    assert left.start_from == right.start_from == "ui", "on real arms the launcher's one Enter starts both"
    assert two_arm_handover.side_args(two_arm_handover.Args(), "left").start_from == "auto"


def test_the_launcher_refuses_a_shared_calibration_and_a_viewer() -> None:
    with pytest.raises(SystemExit, match=r"--left\.calibration"):
        two_arm_handover.run(two_arm_handover.Args(calibration=Path("one.yml")))
    with pytest.raises(SystemExit, match="viewer"):
        two_arm_handover.run(two_arm_handover.Args(viewer=True))


class _Exited:
    def __init__(self, exitcode: Optional[int]) -> None:
        self.exitcode = exitcode


@pytest.mark.parametrize(
    "codes, expected", [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((0, -15), 15), ((None, 0), 1), ((2, 1), 2)]
)
def test_the_exit_code_is_the_worse_arms(codes: tuple, expected: int) -> None:
    assert two_arm_handover.exit_code_of([_Exited(code) for code in codes]) == expected  # type: ignore[misc]


def test_every_line_says_which_arm_printed_it() -> None:
    buffer = io.StringIO()
    stream = PrefixedLines(buffer, "[left] ")
    stream.write("one\ntw")
    stream.write("o\nthree\n")
    assert buffer.getvalue() == "[left] one\n[left] two\n[left] three\n"
    assert stream.getvalue() == buffer.getvalue(), "everything else is the underlying stream's"


@pytest.mark.parametrize(
    "start_from, hardware, arms_start, launcher_asks_enter",
    [
        (None, False, "auto", False),
        (None, True, "ui", True),
        ("enter", False, "ui", True),
        ("enter", True, "ui", True),
        ("ui", True, "ui", False),
        ("auto", True, "auto", False),
    ],
)
def test_what_starts_the_two_arms(
    start_from: Optional[str], hardware: bool, arms_start: str, launcher_asks_enter: bool
) -> None:
    args = two_arm_handover.Args(start_from=start_from)  # type: ignore[arg-type]
    args.hardware = replace(args.hardware, enabled=hardware)
    assert two_arm_handover.side_args(args, "left").start_from == arms_start
    assert two_arm_handover.asks_enter(args) == launcher_asks_enter
