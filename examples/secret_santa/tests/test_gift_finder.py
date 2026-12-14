"""Finding gifts on synthetic images: boxes projected through the camera model onto a plain table, so the true
positions are known exactly. No camera, renderer or GPU needed."""

import math
from typing import List, Tuple

import cv2
import numpy as np
import pytest
from perception.camera_model import WristCamera, WristCameraCalibration
from perception.gift_finder import GiftFinder, GiftFinderConfig

TABLE_BGR = (150, 160, 170)
GIFT_HEIGHT = 0.06
CONFIG = GiftFinderConfig(
    table_height=0.0, gift_height=GIFT_HEIGHT, pick_region_min=(0.12, -0.48), pick_region_max=(0.55, -0.08)
)

Gift = Tuple[float, float, float, float, float, Tuple[int, int, int]]
"""Centre x, y (m), length, width (m), yaw (rad), paper colour (BGR)."""
GIFTS: List[Gift] = [  # nearest to the arm base first, at least 10 cm apart
    (0.22, -0.18, 0.08, 0.06, math.radians(20), (40, 40, 200)),
    (0.30, -0.34, 0.12, 0.05, math.radians(-40), (40, 180, 40)),
    (0.44, -0.22, 0.10, 0.09, 0.0, (200, 60, 40)),
]
OUTSIDE_THE_PICK_REGION: Gift = (0.30, 0.15, 0.08, 0.08, 0.0, (20, 200, 220))


def make_camera() -> WristCamera:
    camera_in_tool = np.eye(4)
    camera_in_tool[:3, 3] = [0.0, -0.05, -0.10]
    return WristCamera(
        WristCameraCalibration(
            image_width=1280,
            image_height=720,
            camera_matrix=[[600.0, 0, 640.0], [0, 600.0, 360.0], [0, 0, 1]],
            distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
            camera_in_tool=camera_in_tool.tolist(),
        )
    )


def observe_pose(x: float = 0.32, y: float = -0.27, z: float = 0.40) -> np.ndarray:
    """The tool pointing straight down at the table, its +X along base +Y."""
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    pose[:3, 3] = [x, y, z]
    return pose


def box_corners(gift: Gift, height: float = GIFT_HEIGHT) -> np.ndarray:
    centre_x, centre_y, length, width, yaw, _ = gift
    along, across = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    footprint = [
        np.array([centre_x, centre_y]) + sign_along * length / 2 * along + sign_across * width / 2 * across
        for sign_along, sign_across in ((1, 1), (-1, 1), (-1, -1), (1, -1))
    ]
    return np.array([[*corner, z] for z in (0.0, height) for corner in footprint])


def render(camera: WristCamera, tool_pose: np.ndarray, gifts: List[Gift], height: float = GIFT_HEIGHT) -> np.ndarray:
    image = np.full((720, 1280, 3), TABLE_BGR, np.uint8)
    for gift in gifts:
        pixels = np.round(camera.project(box_corners(gift, height), tool_pose)).astype(np.int32)
        darker_sides = tuple(int(channel * 0.6) for channel in gift[5])
        cv2.fillConvexPoly(image, cv2.convexHull(pixels), darker_sides)
        cv2.fillConvexPoly(image, pixels[4:], gift[5])
    return image


def yaw_difference(found: float, true: float) -> float:
    difference = (found - true) % math.pi  # a box's long side has no front
    return min(difference, math.pi - difference)


def test_every_gift_is_found_where_it_is_nearest_first() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    finder = GiftFinder(camera, CONFIG)
    finder.set_reference(render(camera, tool_pose, []), tool_pose)
    found = finder.find(render(camera, tool_pose, GIFTS + [OUTSIDE_THE_PICK_REGION]), tool_pose)
    assert len(found) == len(GIFTS), "the gift outside the pick region is ignored"
    for sighting, gift in zip(found, GIFTS, strict=True):  # GIFTS is listed nearest to the base first
        assert np.hypot(sighting.position[0] - gift[0], sighting.position[1] - gift[1]) < 0.01
        assert sighting.position[2] == pytest.approx(GIFT_HEIGHT)
        assert sighting.size_metres[0] == pytest.approx(gift[2], abs=0.012)
        assert sighting.size_metres[1] == pytest.approx(gift[3], abs=0.012)
        if gift[2] - gift[3] > 0.02:  # the yaw of a near-square box is ill-defined
            assert yaw_difference(sighting.yaw_radians, gift[4]) < math.radians(4)


def test_the_side_faces_do_not_push_a_box_seen_at_an_angle_outward() -> None:
    """A box well off the camera's axis shows a side; taking one plane alone would shift it by ~1-2 cm."""
    camera, tool_pose = make_camera(), observe_pose(x=0.20, y=-0.15)  # the camera is at x = 0.15
    far_box: Gift = (0.34, -0.40, 0.08, 0.08, 0.0, (40, 40, 200))  # about 34 degrees off the camera axis
    finder = GiftFinder(camera, CONFIG)
    finder.set_reference(render(camera, tool_pose, []), tool_pose)
    [sighting] = finder.find(render(camera, tool_pose, [far_box]), tool_pose)
    assert np.hypot(sighting.position[0] - far_box[0], sighting.position[1] - far_box[1]) < 0.006
    assert sighting.size_metres[0] == pytest.approx(0.08, abs=0.008)


@pytest.mark.parametrize("true_height", [0.015, 0.10])
def test_two_views_measure_the_height_and_place_a_gift_of_any_height(true_height: float) -> None:
    """One view assumes ``gift_height`` (6 cm), which puts a 1.5 cm or 10 cm box ~1 cm off along the line from the
    camera; two views 10 cm apart agree only at the box's real height."""
    camera = make_camera()
    looks = [observe_pose(0.40, -0.20, 0.30), observe_pose(0.30, -0.20, 0.30)]
    gift: Gift = (0.36, -0.22, 0.10, 0.08, math.radians(25), (40, 40, 200))
    finder = GiftFinder(camera, CONFIG)
    for pose in looks:
        finder.add_reference(render(camera, pose, []), pose)
    first, second = [(finder.outlines(render(camera, pose, [gift], true_height), pose), pose) for pose in looks]
    [found] = finder.find_from_two_views(first, second)
    assert abs(found.position[2] - true_height) < 0.005
    assert math.hypot(found.position[0] - gift[0], found.position[1] - gift[1]) < 0.003


def test_an_empty_table_has_no_gifts() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    finder = GiftFinder(camera, CONFIG)
    empty = render(camera, tool_pose, [])
    finder.set_reference(empty, tool_pose)
    assert finder.find(empty, tool_pose) == []


def test_finding_from_another_pose_than_the_reference_is_refused() -> None:
    camera = make_camera()
    finder = GiftFinder(camera, CONFIG)
    finder.set_reference(render(camera, observe_pose(), []), observe_pose())
    with pytest.raises(ValueError, match="same observe pose"):
        finder.find(render(camera, observe_pose(x=0.34), GIFTS), observe_pose(x=0.34))


def test_finding_without_a_reference_is_refused() -> None:
    with pytest.raises(ValueError, match="no reference"):
        GiftFinder(make_camera(), CONFIG).find(np.zeros((720, 1280, 3), np.uint8), observe_pose())


def test_a_gift_cut_by_the_image_edge_is_ignored() -> None:
    camera, tool_pose = make_camera(), observe_pose(x=0.20, y=-0.15)
    half_out_of_view: Gift = (0.45, -0.40, 0.08, 0.08, 0.0, (40, 40, 200))
    finder = GiftFinder(camera, CONFIG)
    finder.set_reference(render(camera, tool_pose, []), tool_pose)
    assert finder.find(render(camera, tool_pose, [half_out_of_view]), tool_pose) == []
