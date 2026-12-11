"""The wrist camera's geometry against synthetic cameras with known poses: no camera or calibration board needed."""

from pathlib import Path

import numpy as np
import pytest
from perception.camera_model import (
    WristCamera,
    WristCameraCalibration,
    distance_from_apparent_size,
    intersect_with_horizontal_plane,
    triangulate,
)
from pydantic import ValidationError

FOCAL_LENGTH_PIXELS = 900.0
CAMERA_ABOVE_JAWS = np.array([[1, 0, 0, 0.0], [0, 1, 0, -0.05], [0, 0, 1, -0.10], [0, 0, 0, 1]])
"""Like the simulation's wrist camera: 5 cm above and 10 cm behind the jaws, looking along the approach axis."""


def make_calibration(distortion: tuple = (-0.12, 0.05, 0.001, -0.001, 0.0)) -> WristCameraCalibration:
    return WristCameraCalibration(
        image_width=1280,
        image_height=720,
        camera_matrix=[[FOCAL_LENGTH_PIXELS, 0, 640.0], [0, FOCAL_LENGTH_PIXELS, 360.0], [0, 0, 1]],
        distortion=list(distortion),
        camera_in_tool=CAMERA_ABOVE_JAWS.tolist(),
        latency_seconds=0.12,
    )


def tool_looking_down(x: float, y: float, z: float) -> np.ndarray:
    """A tool pose with its approach axis (+Z) pointing straight down at the table and +X along base +Y."""
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    pose[:3, 3] = [x, y, z]
    return pose


def test_a_pixel_ray_passes_through_the_point_that_made_the_pixel() -> None:
    camera = WristCamera(make_calibration())
    tool_pose = tool_looking_down(0.3, 0.0, 0.35)
    random = np.random.default_rng(0)
    points = np.column_stack(
        [random.uniform(0.15, 0.45, 50), random.uniform(-0.12, 0.12, 50), random.uniform(0, 0.1, 50)]
    )
    origin, directions = camera.rays(camera.project(points, tool_pose), tool_pose)
    offsets = points - origin
    miss = np.linalg.norm(offsets - (offsets * directions).sum(axis=1, keepdims=True) * directions, axis=1)
    assert miss.max() < 1e-6


def test_a_fisheye_ray_passes_through_the_point_that_made_the_pixel() -> None:
    calibration = make_calibration(distortion=(0.15, 0.015, -0.014, -0.012)).model_copy(
        update={"lens_model": "fisheye"}
    )
    camera = WristCamera(WristCameraCalibration.model_validate(calibration.model_dump()))
    tool_pose = tool_looking_down(0.3, 0.0, 0.35)
    points = np.array([[0.3, 0.0, 0.0], [0.2, -0.1, 0.05], [0.4, 0.12, 0.02]])
    origin, directions = camera.rays(camera.project(points, tool_pose), tool_pose)
    offsets = points - origin
    miss = np.linalg.norm(offsets - (offsets * directions).sum(axis=1, keepdims=True) * directions, axis=1)
    assert miss.max() < 1e-6


def test_a_fisheye_lens_takes_exactly_four_coefficients() -> None:
    with pytest.raises(ValidationError, match="4 distortion coefficients"):
        WristCameraCalibration(
            **{**make_calibration().model_dump(), "lens_model": "fisheye", "distortion": [0.1, 0.0, 0.0, 0.0, 0.0]}
        )


def test_a_gift_on_the_table_is_found_where_it_is() -> None:
    camera = WristCamera(make_calibration())
    tool_pose = tool_looking_down(0.3, -0.1, 0.30)
    gift_top_centre = np.array([[0.36, -0.14, 0.06]])
    origin, directions = camera.rays(camera.project(gift_top_centre, tool_pose), tool_pose)
    found = intersect_with_horizontal_plane(origin, directions, plane_height=0.06)
    assert np.allclose(found, gift_top_centre, atol=1e-6)


def test_a_ray_that_never_reaches_the_plane_gives_nan() -> None:
    upward = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    assert np.isnan(intersect_with_horizontal_plane(np.array([0, 0, 0.3]), upward, 0.0)).all()


def test_points_behind_the_camera_do_not_project() -> None:
    camera = WristCamera(make_calibration())
    tool_pose = tool_looking_down(0.3, 0.0, 0.3)
    assert np.isnan(camera.project(np.array([[0.3, 0.0, 0.6]]), tool_pose)).all()


def test_a_ten_centimetre_sweep_places_a_palm_forty_centimetres_away_within_a_centimetre() -> None:
    """The plan's depth for the hand: two views 10 cm apart, one pixel of detection noise in each."""
    camera = WristCamera(make_calibration())
    palm = np.array([0.45, 0.05, 0.10])
    views = [tool_looking_down(0.45, 0.0, 0.50), tool_looking_down(0.45, 0.10, 0.50)]
    origins, directions = [], []
    for tool_pose, noise in zip(views, ([1.0, -1.0], [-1.0, 1.0]), strict=True):
        origin, direction = camera.rays(camera.project(palm[None, :], tool_pose) + noise, tool_pose)
        origins.append(origin)
        directions.append(direction[0])
    found, largest_miss = triangulate(origins, directions)
    assert np.linalg.norm(found - palm) < 0.01
    assert largest_miss < 0.005


def test_parallel_rays_are_refused() -> None:
    with pytest.raises(ValueError, match="parallel"):
        triangulate([np.zeros(3), np.array([0.0, 0.0, 0.1])], [np.array([0, 0, 1.0]), np.array([0, 0, 1.0])])


def test_distance_from_a_known_palm_width() -> None:
    assert distance_from_apparent_size(0.08, 180.0, FOCAL_LENGTH_PIXELS) == pytest.approx(0.4)


def test_the_calibration_file_round_trips(tmp_path: Path) -> None:
    calibration = make_calibration()
    calibration.save(tmp_path / "wrist_camera.yml")
    assert WristCameraCalibration.load(tmp_path / "wrist_camera.yml") == calibration


@pytest.mark.parametrize(
    "field, value, problem",
    [
        ("camera_matrix", [[900, 0, 640], [0, 900, 360]], "camera_matrix"),
        ("distortion", [0.1, 0.2, 0.3], "coefficients"),
        ("camera_in_tool", (np.diag([1.0, 1.0, -1.0, 1.0])).tolist(), "proper rotation"),
    ],
)
def test_a_bad_calibration_is_refused(field: str, value: list, problem: str) -> None:
    fields = make_calibration().model_dump()
    fields[field] = value
    with pytest.raises(ValidationError, match=problem):
        WristCameraCalibration(**fields)
