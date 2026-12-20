"""Which arm the OAK assigns each person to: the rig's two bases 0.65 m apart along +y, the OAK behind them looking
along +x, so the left arm (y = 0) is on the right of its image."""

from pathlib import Path

import numpy as np
from perception.hand_pose import BodyKeypoints
from perception.oak_geometry import (
    ColourLens,
    PersonInCamera,
    arm_on_image_right,
    bases_from_oak,
    people_at_arms,
    wrist_reaches,
)

RIG = Path(__file__).resolve().parents[1] / "calibration" / "rig_20261104" / "rig.json"
IMAGE_WIDTH = 1280
OAK_IN_LEFT_BASE = np.array([-0.2, 0.3, 0.6])
CAMERA_AXES_IN_BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
"""Columns: the optical x (image right), y (image down) and z (forward) in the left base frame."""


def person(x: float, y: float, image_column: int) -> tuple:
    """A person's box around ``image_column`` and their place in the OAK's frame, given in the left base frame."""
    position = CAMERA_AXES_IN_BASE.T @ (np.array([x, y, 0.4]) - OAK_IN_LEFT_BASE)
    return (image_column - 50, 100, image_column + 50, 600), PersonInCamera(position, float(image_column))


def test_each_person_counts_at_the_arm_on_their_half_of_the_image_within_the_distance_and_ahead_of_it() -> None:
    left_base_from_oak = np.eye(4)
    left_base_from_oak[:3, :3], left_base_from_oak[:3, 3] = CAMERA_AXES_IN_BASE, OAK_IN_LEFT_BASE
    bases = bases_from_oak(left_base_from_oak, "left", RIG)
    assert arm_on_image_right(bases) == "left"
    people = [person(1.2, 0.0, 900), person(1.0, 0.0, 1000), person(1.1, 0.65, 300), person(1.6, 0.6, 250)]
    assigned = people_at_arms(people, IMAGE_WIDTH, bases, max_distance_metres=1.45)
    assert assigned["left"] is not None and assigned["left"].index == 1  # the nearer of the two in front of it
    assert assigned["right"] is not None and assigned["right"].index == 2
    assert abs(assigned["right"].distance_metres - 1.1) < 0.05
    too_far_or_behind = [person(1.6, 0.6, 250), person(-0.3, 0.0, 900)]
    assert people_at_arms(too_far_or_behind, IMAGE_WIDTH, bases, max_distance_metres=1.45) == {
        "left": None,
        "right": None,
    }
    seated_near_the_middle_leaning_across = [person(1.2, 0.0, 300), person(1.2, 0.4, 600)]
    assigned = people_at_arms(seated_near_the_middle_leaning_across, IMAGE_WIDTH, bases, max_distance_metres=1.45)
    assert assigned["right"] is not None and assigned["right"].index == 0
    assert assigned["left"] is not None and assigned["left"].index == 1


def test_a_wrist_is_measured_above_the_table_and_ahead_of_the_person_from_the_oak_depth() -> None:
    lens = ColourLens(np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]]), np.zeros(5))
    oak_looking_level_from_half_a_metre_up = np.eye(4)
    oak_looking_level_from_half_a_metre_up[:3, :3] = CAMERA_AXES_IN_BASE
    oak_looking_level_from_half_a_metre_up[2, 3] = 0.5
    depth_millimetres = np.full((720, 1280), 1000, np.uint16)
    pixels = np.zeros((33, 2))
    pixels[15] = (640, 360 + 600 * 0.25)  # left wrist 0.25 m below the lens, 1 m out
    keypoints = BodyKeypoints(pixels, np.zeros((33, 3)), np.where(np.arange(33) == 16, 0.0, 1.0))
    reaches = wrist_reaches(
        keypoints,
        depth_millimetres,
        lens,
        oak_looking_level_from_half_a_metre_up,
        table_z=0.0,
        person_in_base=np.array([1.4, 0.0, 0.4]),
        min_visibility=0.5,
    )
    assert reaches["right"] is None  # not visible
    left = reaches["left"]
    assert left is not None
    assert abs(left.height_above_table_metres - 0.25) < 1e-6 and abs(left.ahead_of_person_metres - 0.4) < 1e-6
