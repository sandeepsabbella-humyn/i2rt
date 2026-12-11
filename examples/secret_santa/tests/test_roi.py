"""The person ROI: parsing the flag, which boxes count, and that gift-handover refuses a bad region up front."""

import time

import pytest
from perception.person_trigger import CameraPersonTrigger
from perception.roi import RegionOfInterest, parse_roi

FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
CENTRE_HALF = RegionOfInterest(parse_roi([0.25, 0.0, 0.75, 1.0]))
"""The middle half of the image, top to bottom."""


def test_four_numbers_are_a_rectangle_and_more_are_corners() -> None:
    assert parse_roi([0.1, 0.2, 0.9, 0.8]) == ((0.1, 0.2), (0.9, 0.2), (0.9, 0.8), (0.1, 0.8))
    assert parse_roi([0.5, 0.0, 1.0, 1.0, 0.0, 1.0]) == ((0.5, 0.0), (1.0, 1.0), (0.0, 1.0))


@pytest.mark.parametrize(
    "numbers, problem",
    [
        ([0.1, 0.2, 0.9], "takes 4 numbers"),
        ([0.1, 0.2, 0.3, 0.4, 0.5], "takes 4 numbers"),
        ([0.9, 0.2, 0.1, 0.8], "x0 < x1"),
        ([0.1, 0.2, 1.5, 0.8], "fractions of the image"),
    ],
)
def test_a_malformed_region_is_refused_with_the_reason(numbers: list, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        parse_roi(numbers)


def test_a_person_standing_in_the_region_counts() -> None:
    assert CENTRE_HALF.accepts((500, 100, 780, 700), FRAME_WIDTH, FRAME_HEIGHT)


def test_a_person_standing_beside_the_region_does_not_count() -> None:
    assert not CENTRE_HALF.accepts((1000, 100, 1270, 700), FRAME_WIDTH, FRAME_HEIGHT)


def test_the_overlap_threshold_decides_a_person_partly_outside() -> None:
    box = (200, 100, 700, 700)  # bottom centre x=450 is inside the region's x 320..959; 380 of the 500 px are inside
    assert CENTRE_HALF.overlap(box, FRAME_WIDTH, FRAME_HEIGHT) == pytest.approx(0.76, abs=0.01)
    assert not RegionOfInterest(CENTRE_HALF.corners, min_overlap=0.8).accepts(box, FRAME_WIDTH, FRAME_HEIGHT)
    assert RegionOfInterest(CENTRE_HALF.corners, min_overlap=0.7).accepts(box, FRAME_WIDTH, FRAME_HEIGHT)


def test_a_polygon_region_follows_its_corners() -> None:
    lower_right_triangle = RegionOfInterest(parse_roi([1.0, 0.0, 1.0, 1.0, 0.0, 1.0]), min_overlap=0.3)
    assert lower_right_triangle.accepts((1000, 300, 1200, 700), FRAME_WIDTH, FRAME_HEIGHT)
    assert not lower_right_triangle.accepts((50, 300, 250, 700), FRAME_WIDTH, FRAME_HEIGHT)


def make_trigger(roi: list) -> CameraPersonTrigger:
    """A trigger with no camera or detector: only the box filter is exercised."""
    trigger = CameraPersonTrigger.__new__(CameraPersonTrigger)
    trigger._min_box_height_fraction = 0.35
    trigger._region_of_interest = RegionOfInterest(parse_roi(roi)) if roi else None
    trigger._last_frame_time = time.monotonic()
    return trigger


def test_the_trigger_counts_only_tall_boxes_inside_the_region() -> None:
    tall_inside, short_inside, tall_outside = (500, 100, 780, 700), (500, 500, 780, 700), (1000, 100, 1270, 700)
    boxes = [tall_inside, short_inside, tall_outside]
    assert make_trigger([0.25, 0.0, 0.75, 1.0]).counted_boxes(boxes, FRAME_HEIGHT, FRAME_WIDTH) == [tall_inside]
    assert make_trigger([]).counted_boxes(boxes, FRAME_HEIGHT, FRAME_WIDTH) == [tall_inside, tall_outside]


def test_gift_handover_refuses_a_bad_region_before_starting_the_detector() -> None:
    from tasks.gift_handover import Args, _build_trigger

    with pytest.raises(SystemExit, match="x0 < x1"):
        _build_trigger(Args(trigger="camera", roi=(0.9, 0.0, 0.1, 1.0)), gopro=None)


def test_gift_handover_refuses_a_region_without_a_camera_trigger() -> None:
    from tasks.gift_handover import Args, run

    with pytest.raises(SystemExit, match="--roi needs --trigger camera"):
        run(Args(trigger="now", roi=(0.2, 0.0, 0.8, 1.0)))
