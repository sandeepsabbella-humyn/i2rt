"""Two cameras: each arm's flags, the one-slot queue between a worker and the UI, and the report image."""

import multiprocessing
import time
from pathlib import Path

import numpy as np
import pytest
from perception.perception_service import (
    REPORT_WIDTH,
    PerceptionArgs,
    SideCamera,
    camera_report,
    check_arms,
    for_camera,
)
from perception.preview import FrameOverlay
from perception.workers import NewestOnly


def two_arm_args(**top_level: object) -> PerceptionArgs:
    return PerceptionArgs(
        arms=("left", "right"),
        left=SideCamera(camera_source="udp://0.0.0.0:5600", calibration=Path("left.yml")),
        right=SideCamera(camera_source="udp://0.0.0.0:5601", calibration=Path("right.yml"), port=12001),
        **top_level,  # type: ignore[arg-type]
    )


def test_each_arm_takes_the_top_level_flags_overridden_by_its_own() -> None:
    left, right = check_arms(two_arm_args(roi=(0.1, 0.1, 0.9, 0.9)))
    assert (left.arms, left.camera_source, left.calibration, left.port) == (
        ("left",),
        "udp://0.0.0.0:5600",
        Path("left.yml"),
        11480,
    )
    assert (right.camera_source, right.calibration, right.port) == ("udp://0.0.0.0:5601", Path("right.yml"), 12001)
    assert left.roi == right.roi == (0.1, 0.1, 0.9, 0.9)


def test_one_arm_by_default_is_the_right_one_on_its_port() -> None:
    [only] = check_arms(PerceptionArgs())
    assert only.arms == ("right",) and only.port == 11481, "hand-handover's default arm is the right one"
    assert for_camera(PerceptionArgs(port=11480), "right").port == 11480, "an explicit port wins"


@pytest.mark.parametrize(
    "args, reason",
    [
        (PerceptionArgs(arms=()), "each arm once"),
        (PerceptionArgs(arms=("left", "left")), "each arm once"),
        (PerceptionArgs(arms=("left", "right")), "same camera-source"),
        (two_arm_args(preview=True), "browser UI"),
        (two_arm_args(save_gift_reference=Path("empty.npz")), "one arm's photo"),
    ],
)
def test_two_arms_that_cannot_work_are_refused_before_a_camera_opens(args: PerceptionArgs, reason: str) -> None:
    with pytest.raises(SystemExit, match=reason):
        check_arms(args)


def test_the_queue_keeps_only_the_newest_report() -> None:
    slot = NewestOnly(multiprocessing.get_context("spawn"))
    assert slot.take() is None
    for item in ("old", "older", "newest"):
        slot.put(item)
        time.sleep(0.02)  # a multiprocessing queue hands items over on a feeder thread
    deadline, taken = time.monotonic() + 2.0, None
    while taken is None and time.monotonic() < deadline:
        taken = slot.take()
    assert taken == "newest" and slot.take() is None


def test_the_report_is_a_jpeg_at_most_960_wide() -> None:
    import cv2

    image = np.full((1080, 1920, 3), 90, np.uint8)
    report = camera_report(
        "left", image, FrameOverlay(phase="wait_for_person"), "15 fps", phase="wait_for_person",
        processed_per_second=15, frame_age_milliseconds=110.0, problem="", connected=True,
    )  # fmt: skip
    decoded = cv2.imdecode(np.frombuffer(report.jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (540, REPORT_WIDTH, 3) and report.side == "left"


def test_the_pick_region_covers_each_arms_pick_spot_and_mirrors_for_the_left() -> None:
    from dataclasses import replace as replace_fields

    from tasks.gift_handover import pick_xyz
    from tasks.hand_handover import Args, for_side

    for side in ("left", "right"):
        camera = for_camera(PerceptionArgs(), side)  # type: ignore[arg-type]
        pick = pick_xyz(for_side(replace_fields(Args(), side=side)).task)  # type: ignore[arg-type]
        (x_low, y_low), (x_high, y_high) = camera.gifts.pick_region_min, camera.gifts.pick_region_max
        assert x_low + 0.05 < pick[0] < x_high - 0.05 and y_low + 0.05 < pick[1] < y_high - 0.05, side
