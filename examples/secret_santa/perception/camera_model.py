"""The wrist camera's geometry: from a pixel to a ray in the arm's base frame, and from rays to points.

Frames and units:

* Positions are in metres in the **arm base frame**, the frame of the arm's MJCF and of ``IKPlanner.fk``.
* The **tool frame** is ``grasp_site`` (the fingertip midpoint), with the repo's tool convention: +X right, +Y down,
  +Z forward along the approach axis.
* The **camera frame** is OpenCV's optical frame: +X right, +Y down, +Z out of the lens. It is the same convention as
  the tool frame, so a camera that looks along the approach axis has an identity rotation in the tool frame.
* ``camera_in_tool`` is the camera's pose in the tool frame (4x4), from the hand-eye calibration.

``WristCameraCalibration`` is the calibration file's schema (YAML). The calibration tools write it; the perception
service reads it.
"""

from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CALIBRATION_FORMAT_VERSION = 1


def check_camera_matrix(value: List[List[float]]) -> List[List[float]]:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1]):
        raise ValueError("camera_matrix must be 3x3 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] with fx, fy > 0")
    return value


def check_distortion(value: List[float]) -> List[float]:
    if len(value) not in (4, 5, 8, 12, 14):
        raise ValueError(f"distortion has {len(value)} coefficients; OpenCV takes 4, 5, 8, 12 or 14")
    return value


class WristCameraCalibration(BaseModel):
    """The wrist camera's intrinsics, its pose on the arm, and its stream latency."""

    model_config = ConfigDict(extra="forbid")

    format_version: int = CALIBRATION_FORMAT_VERSION
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    camera_matrix: List[List[float]]
    """3x3 OpenCV camera matrix, in pixels: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]."""
    distortion: List[float]
    """OpenCV distortion coefficients: (k1, k2, p1, p2[, k3 ...]) for ``pinhole``, exactly (k1, k2, k3, k4) for
    ``fisheye``."""
    lens_model: Literal["pinhole", "fisheye"] = "pinhole"
    """``fisheye`` is OpenCV's ``cv2.fisheye`` model (the Trinet wrist cameras); ``pinhole`` is ``cv2.calibrateCamera``'s."""
    camera_in_tool: List[List[float]]
    """4x4 pose of the camera's optical frame in the tool frame (grasp_site), metres."""
    latency_seconds: float = Field(default=0.0, ge=0.0)
    """How long after the moment it shows a frame reaches the perception code."""
    reprojection_error_pixels: Optional[float] = None
    hand_eye_error_metres: Optional[float] = None

    @field_validator("camera_matrix")
    @classmethod
    def _camera_matrix_shape(cls, value: List[List[float]]) -> List[List[float]]:
        return check_camera_matrix(value)

    @field_validator("distortion")
    @classmethod
    def _distortion_length(cls, value: List[float]) -> List[float]:
        return check_distortion(value)

    @model_validator(mode="after")
    def _fisheye_takes_four_coefficients(self) -> "WristCameraCalibration":
        if self.lens_model == "fisheye" and len(self.distortion) != 4:
            raise ValueError(f"a fisheye lens takes 4 distortion coefficients, got {len(self.distortion)}")
        return self

    @field_validator("camera_in_tool")
    @classmethod
    def _camera_in_tool_is_a_pose(cls, value: List[List[float]]) -> List[List[float]]:
        pose = np.asarray(value, dtype=float)
        if pose.shape != (4, 4) or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("camera_in_tool must be a 4x4 homogeneous transform")
        rotation = pose[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or np.linalg.det(rotation) < 0:
            raise ValueError("camera_in_tool's rotation is not a proper rotation")
        return value

    @classmethod
    def load(cls, path: Path) -> "WristCameraCalibration":
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def save(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))


class CameraIntrinsics(BaseModel):
    """The wrist camera's intrinsics alone (``calibrate-intrinsics``), before its pose on the arm is known. Not usable
    for perception: ``calibrate-hand-eye`` reads it and writes the full ``WristCameraCalibration``."""

    model_config = ConfigDict(extra="forbid")

    format_version: int = CALIBRATION_FORMAT_VERSION
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    camera_matrix: List[List[float]]
    distortion: List[float]
    lens_model: Literal["pinhole", "fisheye"] = "pinhole"
    """As in ``WristCameraCalibration``: ``calibrate-intrinsics --lens-model`` fits one or the other."""
    reprojection_error_pixels: float = Field(ge=0.0)
    view_count: int = Field(ge=5)

    @field_validator("camera_matrix")
    @classmethod
    def _camera_matrix_shape(cls, value: List[List[float]]) -> List[List[float]]:
        return check_camera_matrix(value)

    @field_validator("distortion")
    @classmethod
    def _distortion_length(cls, value: List[float]) -> List[float]:
        return check_distortion(value)

    @model_validator(mode="after")
    def _fisheye_takes_four_coefficients(self) -> "CameraIntrinsics":
        if self.lens_model == "fisheye" and len(self.distortion) != 4:
            raise ValueError(f"a fisheye lens takes 4 distortion coefficients, got {len(self.distortion)}")
        return self

    @classmethod
    def load(cls, path: Path) -> "CameraIntrinsics":
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def save(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))


class WristCamera:
    """Projection and back-projection for the calibrated wrist camera."""

    def __init__(self, calibration: WristCameraCalibration) -> None:
        self.calibration = calibration
        self.camera_matrix = np.asarray(calibration.camera_matrix, dtype=float)
        self.distortion = np.asarray(calibration.distortion, dtype=float)
        self.camera_in_tool = np.asarray(calibration.camera_in_tool, dtype=float)

    @property
    def focal_length_pixels(self) -> float:
        return float((self.camera_matrix[0, 0] + self.camera_matrix[1, 1]) / 2)

    def camera_pose(self, tool_pose: np.ndarray) -> np.ndarray:
        """The camera's 4x4 pose in the base frame, given the tool's (``IKPlanner.fk`` of the joints at the frame)."""
        return np.asarray(tool_pose, dtype=float) @ self.camera_in_tool

    def directions_in_camera(self, pixels: np.ndarray) -> np.ndarray:
        """Unit ray directions in the camera frame for (N, 2) pixels, with lens distortion removed."""
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        if self.calibration.lens_model == "fisheye":
            normalised = cv2.fisheye.undistortPoints(pixels, self.camera_matrix, self.distortion).reshape(-1, 2)
        else:
            normalised = cv2.undistortPoints(pixels, self.camera_matrix, self.distortion).reshape(-1, 2)
        directions = np.column_stack([normalised, np.ones(len(normalised))])
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def rays(self, pixels: np.ndarray, tool_pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The camera's position (3,) and unit ray directions (N, 3) in the base frame for (N, 2) pixels."""
        camera_pose = self.camera_pose(tool_pose)
        directions = self.directions_in_camera(pixels) @ camera_pose[:3, :3].T
        return camera_pose[:3, 3].copy(), directions

    def project(self, points: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        """(N, 2) pixels of (N, 3) base-frame points, with lens distortion. Points behind the camera give NaN."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        base_in_camera = np.linalg.inv(self.camera_pose(tool_pose))
        points_in_camera = points @ base_in_camera[:3, :3].T + base_in_camera[:3, 3]
        if self.calibration.lens_model == "fisheye":
            pixels, _ = cv2.fisheye.projectPoints(
                points_in_camera.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.camera_matrix, self.distortion
            )
        else:
            pixels, _ = cv2.projectPoints(
                points_in_camera, np.zeros(3), np.zeros(3), self.camera_matrix, self.distortion
            )
        pixels = pixels.reshape(-1, 2)
        pixels[points_in_camera[:, 2] <= 0] = np.nan
        return pixels


def intersect_with_horizontal_plane(origin: np.ndarray, directions: np.ndarray, plane_height: float) -> np.ndarray:
    """Where each ray from ``origin`` meets the plane z = ``plane_height`` (base frame). (N, 3); NaN rows for rays that
    run parallel to the plane or point away from it."""
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        distances = (plane_height - origin[2]) / directions[:, 2]
        points = origin + distances[:, None] * directions
    points[~np.isfinite(distances) | (distances <= 0)] = np.nan
    return points


def triangulate(origins: Sequence[np.ndarray], directions: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    """The point closest to every ray (least squares) and the largest distance from it to any ray, in metres.

    Needs at least two rays that are not parallel; the further apart the camera positions (the baseline) relative to
    the distance, the better conditioned. Raises ``ValueError`` when the rays are too close to parallel.
    """
    normal_matrix, right_hand_side = np.zeros((3, 3)), np.zeros(3)
    unit_directions = [np.asarray(direction, dtype=float) / np.linalg.norm(direction) for direction in directions]
    for origin, direction in zip(origins, unit_directions, strict=True):
        projector = np.eye(3) - np.outer(direction, direction)  # removes the component along the ray
        normal_matrix += projector
        right_hand_side += projector @ np.asarray(origin, dtype=float)
    if len(unit_directions) < 2 or np.linalg.cond(normal_matrix) > 1e6:
        raise ValueError("the rays are (nearly) parallel: move the camera further sideways between the views")
    point = np.linalg.solve(normal_matrix, right_hand_side)
    largest_miss = max(
        float(np.linalg.norm((np.eye(3) - np.outer(direction, direction)) @ (point - np.asarray(origin, dtype=float))))
        for origin, direction in zip(origins, unit_directions, strict=True)
    )
    return point, largest_miss


def distance_from_apparent_size(true_size_metres: float, size_pixels: float, focal_length_pixels: float) -> float:
    """Distance along the optical axis to an object of known size facing the camera (pinhole model)."""
    if size_pixels <= 0:
        raise ValueError("the object's size in pixels must be positive")
    return focal_length_pixels * true_size_metres / size_pixels
