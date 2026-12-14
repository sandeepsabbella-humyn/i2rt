"""Finding gifts on synthetic images: boxes projected through the camera model onto a plain table, so the true
positions are known exactly. No camera, renderer or GPU needed."""

import math
from typing import List, Tuple

import cv2
import numpy as np
import pytest
from link.protocol import GiftSighting
from perception.camera_model import WristCamera, WristCameraCalibration
from perception.gift_finder import GiftFinder, GiftFinderConfig, combine_searches

TABLE_BGR = (150, 160, 170)
GIFT_HEIGHT = 0.06
IMAGE_MARGIN_FRACTION = 0.03
"""The synthetic scenes spread their gifts across the frame; the default margin is for the fisheye's rim."""
CONFIG = GiftFinderConfig(
    table_height=0.0,
    gift_height=GIFT_HEIGHT,
    pick_region_min=(0.12, -0.48),
    pick_region_max=(0.55, -0.08),
    image_margin_fraction=IMAGE_MARGIN_FRACTION,
    image_side_margin_fraction=IMAGE_MARGIN_FRACTION,
)

Gift = Tuple[float, float, float, float, float, Tuple[int, int, int]]
"""Centre x, y (m), length, width (m), yaw (rad), paper colour (BGR)."""
GIFTS: List[Gift] = [  # at least 10 cm apart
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


def box_corners(gift: Gift) -> np.ndarray:
    centre_x, centre_y, length, width, yaw, _ = gift
    along, across = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    footprint = [
        np.array([centre_x, centre_y]) + sign_along * length / 2 * along + sign_across * width / 2 * across
        for sign_along, sign_across in ((1, 1), (-1, 1), (-1, -1), (1, -1))
    ]
    return np.array([[*corner, height] for height in (0.0, GIFT_HEIGHT) for corner in footprint])


def render(camera: WristCamera, tool_pose: np.ndarray, gifts: List[Gift]) -> np.ndarray:
    image = np.full((720, 1280, 3), TABLE_BGR, np.uint8)
    for gift in gifts:
        pixels = np.round(camera.project(box_corners(gift), tool_pose)).astype(np.int32)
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
    found = finder.find(render(camera, tool_pose, GIFTS + [OUTSIDE_THE_PICK_REGION]), tool_pose)
    assert len(found) == len(GIFTS), "the gift outside the pick region is ignored"
    tool_centre = tool_pose[:3, 3]
    nearest_first = sorted(
        GIFTS, key=lambda gift: np.linalg.norm(np.array([gift[0], gift[1], GIFT_HEIGHT]) - tool_centre)
    )
    assert nearest_first != GIFTS, "the test needs an order that differs from the list's"
    for sighting, gift in zip(found, nearest_first, strict=True):
        assert np.hypot(sighting.position[0] - gift[0], sighting.position[1] - gift[1]) < 0.01
        assert sighting.position[2] == pytest.approx(GIFT_HEIGHT)
        assert sighting.size_metres[0] == pytest.approx(gift[2], abs=0.012)
        assert sighting.size_metres[1] == pytest.approx(gift[3], abs=0.012)
        if gift[2] - gift[3] > 0.02:  # the yaw of a near-square box is ill-defined
            assert yaw_difference(sighting.yaw_radians, gift[4]) < math.radians(4)


def test_without_a_pick_region_every_gift_in_view_counts() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    just_outside_the_pick_region: Gift = (0.30, -0.03, 0.08, 0.06, 0.0, (40, 40, 200))
    image = render(camera, tool_pose, GIFTS + [just_outside_the_pick_region])
    assert len(GiftFinder(camera, CONFIG).find(image, tool_pose)) == len(GIFTS)
    anywhere = GiftFinderConfig(
        table_height=0.0,
        gift_height=GIFT_HEIGHT,
        image_margin_fraction=IMAGE_MARGIN_FRACTION,
        image_side_margin_fraction=IMAGE_MARGIN_FRACTION,
    )
    assert len(GiftFinder(camera, anywhere).find(image, tool_pose)) == len(GIFTS) + 1


def test_the_side_faces_do_not_push_a_box_seen_at_an_angle_outward() -> None:
    """A box well off the camera's axis shows a side; taking one plane alone would shift it by ~1-2 cm."""
    camera, tool_pose = make_camera(), observe_pose(x=0.20, y=-0.15)  # the camera is at x = 0.15
    far_box: Gift = (0.34, -0.40, 0.08, 0.08, 0.0, (40, 40, 200))  # about 34 degrees off the camera axis
    finder = GiftFinder(camera, CONFIG)
    [sighting] = finder.find(render(camera, tool_pose, [far_box]), tool_pose)
    assert np.hypot(sighting.position[0] - far_box[0], sighting.position[1] - far_box[1]) < 0.006
    assert sighting.size_metres[0] == pytest.approx(0.08, abs=0.008)


def test_an_empty_table_has_no_gifts() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    assert GiftFinder(camera, CONFIG).find(render(camera, tool_pose, []), tool_pose) == []


def test_an_outline_that_is_not_box_shaped_is_ignored() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    image = render(camera, tool_pose, [GIFTS[0]])
    centre = camera.project(np.array([[0.40, -0.40, 0.0]]), tool_pose)[0]
    cv2.circle(image, tuple(int(value) for value in centre), 45, (40, 180, 40), -1)  # a round thing, ~7 cm across
    [sighting] = GiftFinder(camera, CONFIG).find(image, tool_pose)
    assert np.hypot(sighting.position[0] - GIFTS[0][0], sighting.position[1] - GIFTS[0][1]) < 0.01


def test_touching_boxes_are_found_apart_and_print_on_a_lid_is_not_a_gift() -> None:
    camera, tool_pose = make_camera(), observe_pose()
    large: Gift = (0.30, -0.30, 0.16, 0.10, 0.0, (40, 150, 40))
    small_in_front: Gift = (0.30, -0.20, 0.10, 0.08, 0.0, (200, 200, 200))  # its far side touches the large box's
    image = render(camera, tool_pose, [large, small_in_front])
    label = camera.project(np.array([[0.27, -0.32, GIFT_HEIGHT], [0.33, -0.28, GIFT_HEIGHT]]), tool_pose)
    cv2.rectangle(image, *(tuple(int(value) for value in corner) for corner in label), (255, 255, 255), -1)
    cv2.putText(image, "MERRY", tuple(int(value) for value in label[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    found = GiftFinder(camera, CONFIG).find(image, tool_pose)
    assert len(found) == 2
    for gift in (large, small_in_front):
        nearest = min(
            found, key=lambda sighting: np.hypot(sighting.position[0] - gift[0], sighting.position[1] - gift[1])
        )
        assert np.hypot(nearest.position[0] - gift[0], nearest.position[1] - gift[1]) < 0.01
        assert nearest.size_metres[0] == pytest.approx(gift[2], abs=0.012)


def test_a_gift_cut_by_the_image_edge_is_ignored() -> None:
    camera, tool_pose = make_camera(), observe_pose(x=0.20, y=-0.15)
    half_out_of_view: Gift = (0.45, -0.40, 0.08, 0.08, 0.0, (40, 40, 200))
    finder = GiftFinder(camera, CONFIG)
    assert finder.find(render(camera, tool_pose, [half_out_of_view]), tool_pose) == []


def test_a_gift_seen_in_most_frames_counts_and_one_seen_once_does_not() -> None:
    box = GiftSighting(position=(0.30, -0.25, 0.06), yaw_radians=math.radians(89), size_metres=(0.15, 0.10))
    turned = GiftSighting(position=(0.302, -0.248, 0.06), yaw_radians=math.radians(-89), size_metres=(0.16, 0.10))
    noise = GiftSighting(position=(0.10, -0.40, 0.06), yaw_radians=0.0, size_metres=(0.04, 0.03))
    searches = [[box], [turned], [], [box, noise]]
    [gift] = combine_searches(searches, tool_centre=np.zeros(3))
    assert np.hypot(gift.position[0] - 0.3007, gift.position[1] + 0.2493) < 1e-3
    assert yaw_difference(gift.yaw_radians, math.radians(90)) < math.radians(1), "89 and -89 degrees are 2 apart"
