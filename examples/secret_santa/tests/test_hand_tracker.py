"""The hand tracker on synthetic hands: a 3D hand's 21 landmarks projected through the camera model, so the true palm
position and width are known. No camera or MediaPipe needed."""

import math

import numpy as np
import pytest
from perception.camera_model import WristCamera, WristCameraCalibration
from perception.hand_tracker import HandLandmarks, HandTracker

PALM_WIDTH = 0.09
"""This synthetic person's index-to-little knuckle width: wider than the assumed 8 cm adult palm."""
PALM_CENTRE = np.array([0.45, 0.0, 0.15])


def make_camera() -> WristCamera:
    camera_in_tool = np.eye(4)
    camera_in_tool[:3, 3] = [0.0, -0.05, -0.10]
    return WristCamera(
        WristCameraCalibration(
            image_width=1280,
            image_height=720,
            camera_matrix=[[700.0, 0, 640.0], [0, 700.0, 360.0], [0, 0, 1]],
            distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
            camera_in_tool=camera_in_tool.tolist(),
        )
    )


def looking_down(x: float, y: float, z: float = 0.50) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    pose[:3, 3] = [x, y, z]
    return pose


def hand_points(
    centre: np.ndarray = PALM_CENTRE, palm_width: float = PALM_WIDTH, bent: bool = False, tilt_degrees: float = 0.0
) -> np.ndarray:
    """21 landmarks of a right hand held palm up, fingers pointing along base +x, in the base frame. ``bent`` curls
    the fingertips down and back toward the palm; ``tilt_degrees`` rolls the hand about its finger direction."""
    half = palm_width / 2
    knuckle_y = [half, half / 3, -half / 3, -half]  # index to little finger
    points = np.zeros((21, 3))
    points[0] = [-0.09, 0.0, 0.0]  # wrist
    points[1:5] = [[-0.07, half + 0.02, 0], [-0.05, half + 0.04, 0], [-0.03, half + 0.05, 0], [-0.01, half + 0.06, 0]]
    for finger, y in enumerate(knuckle_y):
        knuckle = 5 + 4 * finger
        points[knuckle] = [0.0, y, 0.0]
        points[knuckle + 1] = [0.04, y, 0.0]
        points[knuckle + 2] = [0.06, y, -0.02] if bent else [0.065, y, 0.0]
        points[knuckle + 3] = [0.03, y, -0.04] if bent else [0.085, y, 0.0]
    palm_mean = points[[0, 5, 9, 13, 17]].mean(axis=0)
    roll = math.radians(tilt_degrees)
    rotation = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    return (points - palm_mean) @ rotation.T + centre


def seen(camera: WristCamera, tool_pose: np.ndarray, points: np.ndarray) -> HandLandmarks:
    return HandLandmarks(camera.project(points, tool_pose), "Right", 0.95)


def test_one_view_uses_the_assumed_palm_width_and_says_so() -> None:
    camera = make_camera()
    sighting = HandTracker(camera).update(
        seen(camera, looking_down(0.45, 0.0), hand_points()), looking_down(0.45, 0.0), 0.0
    )
    assert sighting is not None and sighting.depth_source == "assumed_palm_width"
    error = np.linalg.norm(np.array(sighting.palm_position) - PALM_CENTRE)
    assert 0.01 < error < 0.06, "an 8 cm guess for a 9 cm palm misplaces it by centimetres, not decimetres"


def test_two_views_ten_centimetres_apart_find_the_palm_and_its_width() -> None:
    camera, tracker = make_camera(), HandTracker(make_camera())
    first, second = looking_down(0.45, -0.05), looking_down(0.45, 0.05)
    tracker.update(seen(camera, first, hand_points()), first, 0.0)
    sighting = tracker.update(seen(camera, second, hand_points()), second, 0.5)
    assert sighting.depth_source == "triangulated"
    assert np.linalg.norm(np.array(sighting.palm_position) - PALM_CENTRE) < 0.003
    assert sighting.palm_width_metres == pytest.approx(PALM_WIDTH, abs=0.002)
    assert sighting.palm_normal[2] > 0.99, "a palm held flat faces up"


def test_after_measuring_the_palm_one_view_is_enough() -> None:
    camera, tracker = make_camera(), HandTracker(make_camera())
    first, second, third = looking_down(0.45, -0.05), looking_down(0.45, 0.05), looking_down(0.40, 0.03)
    tracker.update(seen(camera, first, hand_points()), first, 0.0)
    tracker.update(seen(camera, second, hand_points()), second, 0.5)
    moved_hand = PALM_CENTRE + np.array([0.03, 0.02, 0.04])
    sighting = tracker.update(seen(camera, third, hand_points(moved_hand)), third, 3.0)  # earlier frames have aged out
    assert sighting.depth_source == "measured_palm_width"
    assert np.linalg.norm(np.array(sighting.palm_position) - moved_hand) < 0.005


def test_a_hand_that_moved_between_the_two_views_is_not_triangulated() -> None:
    camera, tracker = make_camera(), HandTracker(make_camera())
    first, second = looking_down(0.45, -0.05), looking_down(0.45, 0.05)
    tracker.update(seen(camera, first, hand_points()), first, 0.0)
    sighting = tracker.update(seen(camera, second, hand_points(PALM_CENTRE + [0.0, 0.03, 0.03])), second, 0.5)
    assert sighting.depth_source == "assumed_palm_width"
    assert tracker.measured_palm_width is None


def test_curled_fingers_are_not_a_flat_open_hand() -> None:
    camera, pose = make_camera(), looking_down(0.45, 0.0)
    assert HandTracker(camera).update(seen(camera, pose, hand_points()), pose, 0.0).is_flat_open
    assert not HandTracker(camera).update(seen(camera, pose, hand_points(bent=True)), pose, 0.0).is_flat_open


def test_a_hand_tipped_on_its_side_is_not_flat() -> None:
    camera, tracker = make_camera(), HandTracker(make_camera())
    first, second = looking_down(0.45, -0.05), looking_down(0.45, 0.05)
    tilted = hand_points(tilt_degrees=60.0)
    tracker.update(seen(camera, first, tilted), first, 0.0)
    sighting = tracker.update(seen(camera, second, tilted), second, 0.5)
    assert sighting.depth_source == "triangulated" and not sighting.is_flat_open


def test_the_stillness_timer_runs_while_the_hand_stays_and_restarts_when_it_moves() -> None:
    camera, tracker, pose = make_camera(), HandTracker(make_camera()), looking_down(0.45, 0.0)
    for tick in range(61):  # 6 s at 10 Hz
        sighting = tracker.update(seen(camera, pose, hand_points()), pose, tick * 0.1)
    assert sighting.still_for_seconds == pytest.approx(6.0)
    moved = tracker.update(seen(camera, pose, hand_points(PALM_CENTRE + [0.0, 0.04, 0.0])), pose, 6.1)
    assert moved.still_for_seconds == 0.0


def test_no_hand_gives_no_sighting_and_a_long_gap_restarts_the_timer() -> None:
    camera, tracker, pose = make_camera(), HandTracker(make_camera()), looking_down(0.45, 0.0)
    tracker.update(seen(camera, pose, hand_points()), pose, 0.0)
    assert tracker.update(None, pose, 0.5) is None
    assert tracker.update(seen(camera, pose, hand_points()), pose, 2.0).still_for_seconds == 0.0
