"""The calibration math, apart from cameras and arms so it can be tested on synthetic data.

- ``calibrate_intrinsics``: camera matrix and distortion from board views (OpenCV's ``calibrateCamera``, or
  ``cv2.fisheye.calibrate`` for a fisheye lens such as the Trinet wrist cameras').
- ``solve_hand_eye``: the camera's pose in the tool frame from (tool pose, board pose in the camera) pairs taken with
  the arm still (OpenCV's ``calibrateHandEye``, Park's method). The board is fixed, so each pair predicts the same
  board pose in the base frame; how far those predictions spread is the reported error.
- ``estimate_latency``: every frame of the board, each re-paired with the arm's pose at ``arrival - lag`` for each
  candidate lag. The right lag is the one that makes the fixed board stand stillest. Only frames taken where the arm
  speeds up, slows down or turns tell lags apart (at constant speed every frame shifts alike), so the moves between
  still poses are what this measures.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from calibration.board import BoardView, LensModel


@dataclass
class Intrinsics:
    camera_matrix: np.ndarray
    distortion: np.ndarray
    reprojection_error_pixels: float


def calibrate_intrinsics(
    views: Sequence[BoardView], image_size: Tuple[int, int], lens_model: LensModel = "pinhole"
) -> Intrinsics:
    """``image_size`` is (width, height). Needs at least 5 views, ideally 20+ with the board tilted and in the corners."""
    if len(views) < 5:
        raise ValueError(f"{len(views)} board views; calibration needs at least 5 (20 or more is better)")
    if lens_model == "fisheye":
        error, camera_matrix, distortion, _, _ = cv2.fisheye.calibrate(
            [view.object_points.reshape(-1, 1, 3).astype(np.float64) for view in views],
            [view.image_points.reshape(-1, 1, 2).astype(np.float64) for view in views],
            image_size,
            np.eye(3),
            np.zeros((4, 1)),
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-10),
        )
        return Intrinsics(camera_matrix, distortion.ravel(), float(error))
    object_points = [view.object_points.astype(np.float32) for view in views]
    image_points = [view.image_points.astype(np.float32) for view in views]
    error, camera_matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    return Intrinsics(camera_matrix, distortion.ravel(), float(error))


def _board_in_base_spread(board_in_base: Sequence[np.ndarray]) -> float:
    """Largest distance of any predicted board origin from their mean, metres."""
    origins = np.array([pose[:3, 3] for pose in board_in_base])
    return float(np.max(np.linalg.norm(origins - origins.mean(axis=0), axis=1)))


def solve_hand_eye(
    tool_poses: Sequence[np.ndarray], board_in_camera: Sequence[np.ndarray]
) -> Tuple[np.ndarray, float]:
    """``tool_poses``: tool (grasp_site) in the arm base frame; ``board_in_camera``: the board in the camera's optical
    frame, one per still pose. Returns the camera's 4x4 pose in the tool frame and the spread of the board's predicted
    position (metres)."""
    if len(tool_poses) != len(board_in_camera) or len(tool_poses) < 3:
        raise ValueError("hand-eye calibration needs at least 3 matching (tool pose, board pose) pairs")
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in tool_poses],
        [pose[:3, 3] for pose in tool_poses],
        [pose[:3, :3] for pose in board_in_camera],
        [pose[:3, 3] for pose in board_in_camera],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    camera_in_tool = np.eye(4)
    camera_in_tool[:3, :3], camera_in_tool[:3, 3] = rotation, translation.ravel()
    predictions = [tool @ camera_in_tool @ board for tool, board in zip(tool_poses, board_in_camera, strict=True)]
    return camera_in_tool, _board_in_base_spread(predictions)


@dataclass
class LaggedFrame:
    board_in_camera: np.ndarray
    tool_pose_for_lag: List[Optional[np.ndarray]]
    """The tool pose at ``arrival - lag`` for each candidate lag, in the same order; None where the arm's readings did
    not reach that far."""


def estimate_latency(
    frames: Sequence[LaggedFrame], camera_in_tool: np.ndarray, candidate_lags_seconds: Sequence[float]
) -> Tuple[float, List[float]]:
    """The candidate lag that makes the board stand stillest, and the spread (metres) for every candidate. A
    candidate for which fewer than half the frames have an arm pose scores infinity."""
    spreads = []
    for lag_index in range(len(candidate_lags_seconds)):
        predictions = [
            frame.tool_pose_for_lag[lag_index] @ camera_in_tool @ frame.board_in_camera
            for frame in frames
            if frame.tool_pose_for_lag[lag_index] is not None
        ]
        spreads.append(_board_in_base_spread(predictions) if len(predictions) >= max(len(frames) // 2, 3) else np.inf)
    best = int(np.argmin(spreads))
    return float(candidate_lags_seconds[best]), [float(spread) for spread in spreads]
