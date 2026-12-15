"""The ChArUco calibration board: one board for both the camera's intrinsics and its pose on the arm.

A ChArUco board is a chessboard with an ArUco marker in every white square, so each corner is identified even when
the board is only partly in view. Print it at 100 % (``runner.py print-board``), glue it flat on something rigid, and
measure one square with calipers: ``--board.square-metres`` must be what was printed, not what was asked for.

Board frame: origin at the board's top-left chessboard corner as printed, +X along the top edge, +Y down the left
edge, +Z into the board (OpenCV's convention), metres.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import cv2
import numpy as np

MIN_CORNERS_FOR_A_POSE = 6
LensModel = Literal["pinhole", "fisheye"]


@dataclass(frozen=True)
class BoardConfig:
    squares: Tuple[int, int] = (7, 5)
    """Squares across and down."""
    square_metres: float = 0.04
    marker_metres: float = 0.03
    dictionary: str = "DICT_5X5_100"

    def make(self) -> "cv2.aruco.CharucoBoard":
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard(self.squares, self.square_metres, self.marker_metres, dictionary)

    @property
    def size_metres(self) -> Tuple[float, float]:
        return self.squares[0] * self.square_metres, self.squares[1] * self.square_metres


@dataclass
class BoardView:
    """The board's corners found in one image."""

    object_points: np.ndarray
    """(N, 3) corners in the board frame, metres."""
    image_points: np.ndarray
    """(N, 2) the same corners in the image, pixels."""


class BoardDetector:
    def __init__(self, config: BoardConfig) -> None:
        self.config = config
        self._board = config.make()
        self._detector = cv2.aruco.CharucoDetector(self._board)

    def board_image(self, pixels_per_metre: float, margin_pixels: int = 0) -> np.ndarray:
        """The board as an image at this scale (``margin_pixels`` of white around it), for printing or rendering."""
        width, height = self.config.size_metres
        size = (
            round(width * pixels_per_metre) + 2 * margin_pixels,
            round(height * pixels_per_metre) + 2 * margin_pixels,
        )
        return self._board.generateImage(size, marginSize=margin_pixels)

    def find(self, image_bgr: np.ndarray) -> Optional[BoardView]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        corners, ids, _, _ = self._detector.detectBoard(gray)
        if ids is None or len(ids) < MIN_CORNERS_FOR_A_POSE:
            return None
        object_points, image_points = self._board.matchImagePoints(corners, ids)
        return BoardView(object_points.reshape(-1, 3).astype(float), image_points.reshape(-1, 2).astype(float))

    @staticmethod
    def pose(
        view: BoardView, camera_matrix: np.ndarray, distortion: np.ndarray, lens_model: LensModel = "pinhole"
    ) -> Tuple[np.ndarray, float]:
        """The board's 4x4 pose in the camera's optical frame, and the RMS reprojection error in pixels. A fisheye
        view's corners are undistorted first (``solvePnP`` knows only the pinhole model)."""
        if lens_model == "fisheye":
            undistorted = cv2.fisheye.undistortPoints(
                view.image_points.reshape(-1, 1, 2), camera_matrix, distortion, P=camera_matrix
            ).reshape(-1, 2)
            found, rotation_vector, translation = cv2.solvePnP(
                view.object_points, undistorted, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE
            )
        else:
            found, rotation_vector, translation = cv2.solvePnP(
                view.object_points, view.image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE
            )
        if not found:
            raise ValueError("solvePnP found no pose for the board")
        if lens_model == "fisheye":
            projected, _ = cv2.fisheye.projectPoints(
                view.object_points.reshape(-1, 1, 3), rotation_vector, translation, camera_matrix, distortion
            )
        else:
            projected, _ = cv2.projectPoints(
                view.object_points, rotation_vector, translation, camera_matrix, distortion
            )
        error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - view.image_points) ** 2, axis=1))))
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rotation_vector)[0]
        pose[:3, 3] = translation.ravel()
        return pose, error
