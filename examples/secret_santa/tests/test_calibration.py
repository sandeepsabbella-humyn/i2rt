"""The calibration math on synthetic images: the ChArUco board warped into a pinhole camera at known poses, so the true
intrinsics, camera mount and latency are known. No camera or arm."""

from typing import Optional

import cv2
import numpy as np
import pytest
from calibration.board import BoardConfig, BoardDetector
from calibration.from_rig import calibration_from_rig
from calibration.hand_eye import HandEyeCollector
from calibration.solve import LaggedFrame, calibrate_intrinsics, estimate_latency, solve_hand_eye
from link.protocol import Phase, StateMessage
from scipy.spatial.transform import Rotation
from tasks.calibration_moves import Args as CalibrationArgs
from tasks.calibration_moves import plan_calibration

IMAGE_SIZE = (1280, 720)
CAMERA_MATRIX = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1]])
NO_DISTORTION = np.zeros(5)
PIXELS_PER_METRE = 4000.0
BOARD = BoardConfig()
DETECTOR = BoardDetector(BOARD)
BOARD_IMAGE = DETECTOR.board_image(PIXELS_PER_METRE)

TRUE_CAMERA_IN_TOOL = np.eye(4)
TRUE_CAMERA_IN_TOOL[:3, :3] = Rotation.from_euler("xyz", [2.0, -3.0, 1.5], degrees=True).as_matrix()
TRUE_CAMERA_IN_TOOL[:3, 3] = [0.012, -0.055, -0.090]
BOARD_IN_BASE = np.eye(4)
BOARD_IN_BASE[:3, :3] = Rotation.from_euler("zx", [10, 180], degrees=True).as_matrix()  # face up: board +Z points down
BOARD_IN_BASE[:3, 3] = [0.30, -0.10, 0.0]


def render(board_in_camera: np.ndarray, camera_matrix: np.ndarray = CAMERA_MATRIX) -> np.ndarray:
    """The board seen from a camera with the board at ``board_in_camera``: a homography from board-image pixels."""
    pixels_to_board = np.diag([1 / PIXELS_PER_METRE, 1 / PIXELS_PER_METRE, 1.0])
    plane_to_camera = np.column_stack([board_in_camera[:3, 0], board_in_camera[:3, 1], board_in_camera[:3, 3]])
    homography = camera_matrix @ plane_to_camera @ pixels_to_board
    gray = cv2.warpPerspective(BOARD_IMAGE, homography, IMAGE_SIZE, borderValue=200, flags=cv2.INTER_AREA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def board_seen_from(distance: float, tilt_x_deg: float, tilt_y_deg: float, roll_deg: float) -> np.ndarray:
    """The board's pose in the camera: centred ``distance`` ahead, then tilted."""
    width, height = BOARD.size_metres
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [tilt_x_deg, tilt_y_deg, roll_deg], degrees=True).as_matrix()
    pose[:3, 3] = [0.0, 0.0, distance]
    pose[:3, 3] -= pose[:3, :3] @ np.array([width / 2, height / 2, 0.0])
    return pose


def test_the_board_pose_is_recovered_from_one_image() -> None:
    truth = board_seen_from(0.35, 20, -15, 30)
    view = DETECTOR.find(render(truth))
    assert view is not None and len(view.object_points) >= 20
    pose, error = BoardDetector.pose(view, CAMERA_MATRIX, NO_DISTORTION)
    assert error < 0.5
    assert np.linalg.norm(pose[:3, 3] - truth[:3, 3]) < 0.002
    assert np.degrees(Rotation.from_matrix(pose[:3, :3].T @ truth[:3, :3]).magnitude()) < 0.5


def test_no_board_no_view() -> None:
    assert DETECTOR.find(np.full((720, 1280, 3), 200, np.uint8)) is None


def test_intrinsics_are_recovered_from_tilted_views() -> None:
    views = []
    for tilt_x, tilt_y, roll in [(0, 0, 0), (25, 0, 10), (-25, 0, -10), (0, 25, 20), (0, -25, -20),
                                 (20, 20, 45), (-20, 20, -30), (20, -20, 60), (-20, -20, 0), (30, 10, 15)]:  # fmt: skip
        view = DETECTOR.find(render(board_seen_from(0.40, tilt_x, tilt_y, roll)))
        assert view is not None
        views.append(view)
    intrinsics = calibrate_intrinsics(views, IMAGE_SIZE)
    assert intrinsics.reprojection_error_pixels < 0.5
    assert intrinsics.camera_matrix[0, 0] == pytest.approx(900.0, rel=0.01)
    assert intrinsics.camera_matrix[0, 2] == pytest.approx(640.0, abs=6)
    with pytest.raises(ValueError, match="at least 5"):
        calibrate_intrinsics(views[:3], IMAGE_SIZE)


FISHEYE_DISTORTION = np.array([0.05, -0.02, 0.01, -0.005])


def render_fisheye(board_in_camera: np.ndarray) -> np.ndarray:
    """The board seen through an OpenCV fisheye lens: each pixel's ray, undistorted, meets the board plane."""
    columns, rows = np.meshgrid(np.arange(IMAGE_SIZE[0], dtype=np.float32), np.arange(IMAGE_SIZE[1], dtype=np.float32))
    pixels = np.stack([columns, rows], axis=-1).reshape(-1, 1, 2)
    normalized = cv2.fisheye.undistortPoints(pixels, CAMERA_MATRIX, FISHEYE_DISTORTION).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    camera_to_board = np.linalg.inv(board_in_camera)
    origin = camera_to_board[:3, 3]
    directions = rays @ camera_to_board[:3, :3].T
    distance_along_ray = -origin[2] / directions[:, 2]
    on_board = origin + distance_along_ray[:, None] * directions
    map_x = (on_board[:, 0] * PIXELS_PER_METRE).reshape(IMAGE_SIZE[1], IMAGE_SIZE[0]).astype(np.float32)
    map_y = (on_board[:, 1] * PIXELS_PER_METRE).reshape(IMAGE_SIZE[1], IMAGE_SIZE[0]).astype(np.float32)
    gray = cv2.remap(BOARD_IMAGE, map_x, map_y, cv2.INTER_LINEAR, borderValue=200)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_a_fisheye_lens_is_calibrated_and_the_board_pose_recovered_through_it() -> None:
    views = []
    for tilt_x, tilt_y, roll in [(0, 0, 0), (25, 0, 10), (-25, 0, -10), (0, 25, 20), (0, -25, -20),
                                 (20, 20, 45), (-20, 20, -30), (20, -20, 60), (-20, -20, 0), (30, 10, 15)]:  # fmt: skip
        view = DETECTOR.find(render_fisheye(board_seen_from(0.40, tilt_x, tilt_y, roll)))
        assert view is not None
        views.append(view)
    intrinsics = calibrate_intrinsics(views, IMAGE_SIZE, "fisheye")
    assert intrinsics.reprojection_error_pixels < 0.5
    assert intrinsics.camera_matrix[0, 0] == pytest.approx(900.0, rel=0.01)
    truth = board_seen_from(0.35, 20, -15, 30)
    view = DETECTOR.find(render_fisheye(truth))
    assert view is not None
    pose, error = BoardDetector.pose(view, intrinsics.camera_matrix, intrinsics.distortion, "fisheye")
    assert error < 0.5
    assert np.linalg.norm(pose[:3, 3] - truth[:3, 3]) < 0.003


def tool_looking_at_board(offset: np.ndarray, roll_deg: float, tilt_deg: float) -> np.ndarray:
    """A tool pose above the board, its +Z (the approach axis, near the camera's optical axis) toward the board."""
    target = BOARD_IN_BASE[:3, 3] + BOARD_IN_BASE[:3, :3] @ np.array([*np.array(BOARD.size_metres) / 2, 0.0])
    position = target + offset
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = (
        np.column_stack([right, down, forward])
        @ Rotation.from_euler("zx", [roll_deg, tilt_deg], degrees=True).as_matrix()
    )
    pose[:3, 3] = position
    return pose


TOOL_POSES = [
    tool_looking_at_board(np.array(offset), roll, tilt)
    for offset, roll, tilt in [
        ((0.0, 0.0, 0.40), 0, 0),
        ((0.08, 0.0, 0.36), 20, 5),
        ((-0.08, 0.05, 0.36), -25, -5),
        ((0.0, 0.10, 0.34), 40, 3),
        ((0.05, -0.10, 0.38), -40, -3),
        ((-0.10, -0.05, 0.33), 10, 8),
        ((0.10, 0.08, 0.35), -10, -8),
        ((0.0, -0.06, 0.42), 60, 0),
    ]
]


def observed_board(tool_pose: np.ndarray) -> np.ndarray:
    """What the camera would measure: the board's pose in the camera, by detecting it in a rendered image."""
    truth = np.linalg.inv(tool_pose @ TRUE_CAMERA_IN_TOOL) @ BOARD_IN_BASE
    view = DETECTOR.find(render(truth))
    assert view is not None, "board out of view"
    return BoardDetector.pose(view, CAMERA_MATRIX, NO_DISTORTION)[0]


def test_the_camera_mount_is_recovered_from_still_poses() -> None:
    board_poses = [observed_board(tool) for tool in TOOL_POSES]
    camera_in_tool, spread = solve_hand_eye(TOOL_POSES, board_poses)
    assert np.linalg.norm(camera_in_tool[:3, 3] - TRUE_CAMERA_IN_TOOL[:3, 3]) < 0.003
    rotation_error = Rotation.from_matrix(camera_in_tool[:3, :3].T @ TRUE_CAMERA_IN_TOOL[:3, :3]).magnitude()
    assert np.degrees(rotation_error) < 0.5
    assert spread < 0.003


def test_a_wrong_tool_pose_shows_up_as_spread() -> None:
    board_poses = [observed_board(tool) for tool in TOOL_POSES]
    bumped = [pose.copy() for pose in TOOL_POSES]
    bumped[3][:3, 3] += [0.0, 0.02, 0.0]  # this pose was read 2 cm off: an arm reading taken while it still moved
    _, spread = solve_hand_eye(bumped, board_poses)
    assert spread > 0.008


def test_the_latency_is_found_from_frames_taken_while_moving() -> None:
    true_lag = 0.12
    start = tool_looking_at_board(np.array([0.0, 0.0, 0.38]), 15, 0)

    def tool_pose_at(time_seconds: float) -> np.ndarray:
        """Swaying 5 cm side to side: a lag only shows where the speed changes (at constant speed every frame shifts
        alike and the board still looks still)."""
        pose = start.copy()
        pose[:3, 3] += [0.0, 0.05 * np.sin(2 * np.pi * time_seconds / 1.2), 0.0]
        return pose

    lags = np.arange(0.0, 0.31, 0.01)
    frames = [
        LaggedFrame(
            np.linalg.inv(tool_pose_at(capture) @ TRUE_CAMERA_IN_TOOL) @ BOARD_IN_BASE,
            [tool_pose_at(capture + true_lag - lag) for lag in lags],
        )
        for capture in np.arange(0.3, 2.7, 1 / 30)
    ]
    lag, spreads = estimate_latency(frames, TRUE_CAMERA_IN_TOOL, lags)
    assert lag == pytest.approx(true_lag, abs=0.011)
    assert spreads[0] > 0.005, "without the lag the board appears to move about a centimetre"


class SwayingArm:
    """A fake arm and link: the 'joints' are a pose index, still at whole numbers for a second each, sliding to the next
    in between. ``tool_pose`` blends neighbouring ``TOOL_POSES``' positions, which is all the board rendering needs."""

    def __init__(self, hold_seconds: float = 1.0, move_seconds: float = 0.6) -> None:
        self.hold_seconds, self.move_seconds = hold_seconds, move_seconds
        self.now = 0.0

    def index_at(self, time_seconds: float) -> float:
        period = self.hold_seconds + self.move_seconds
        whole, into = divmod(time_seconds, period)
        if into <= self.hold_seconds:
            return float(whole)
        progress = (into - self.hold_seconds) / self.move_seconds
        return whole + 0.5 - 0.5 * np.cos(np.pi * progress)  # smooth start and stop, like a planned move

    @staticmethod
    def tool_pose(joints: np.ndarray) -> np.ndarray:
        index = float(joints[0])
        lower = int(np.floor(index)) % len(TOOL_POSES)
        upper = (lower + 1) % len(TOOL_POSES)
        fraction = index - np.floor(index)
        pose = TOOL_POSES[lower].copy()
        pose[:3, 3] = (1 - fraction) * TOOL_POSES[lower][:3, 3] + fraction * TOOL_POSES[upper][:3, 3]
        return pose

    def latest_state(self) -> StateMessage:
        return StateMessage(sequence=1, jetson_time_seconds=self.now, phase=Phase.IDLE,
                            joint_positions=(0.0,) * 6, gripper_position=1.0)  # fmt: skip

    def to_jetson_time(self, pc_time: float) -> float:
        return pc_time

    def joints_at(self, time_seconds: float) -> Optional[np.ndarray]:
        if time_seconds > self.now or time_seconds < 0:
            return None
        return np.array([self.index_at(time_seconds), 0, 0, 0, 0, 0])


def test_the_pc_collector_finds_the_mount_and_the_latency_from_a_moving_arm() -> None:
    true_lag, arm = 0.10, SwayingArm()
    collector = HandEyeCollector(arm, SwayingArm.tool_pose, DETECTOR, CAMERA_MATRIX, NO_DISTORTION,
                                 still_seconds=0.3, max_latency_seconds=0.3, latency_step_seconds=0.01)  # fmt: skip
    outcomes = []
    period = arm.hold_seconds + arm.move_seconds
    for arrival in np.arange(0.5, period * (len(TOOL_POSES) - 1), 1 / 15):
        arm.now = arrival + 0.005
        shown = SwayingArm.tool_pose(arm.joints_at(arrival - true_lag))
        image = render(np.linalg.inv(shown @ TRUE_CAMERA_IN_TOOL) @ BOARD_IN_BASE)
        outcomes.append(collector.add_frame(image, arrival))
    assert outcomes.count("new pose") == len(TOOL_POSES) - 1, "one still pose per hold, none during the moves"
    assert "moving" in outcomes
    result = collector.solve(min_poses=6)
    assert np.linalg.norm(result.camera_in_tool[:3, 3] - TRUE_CAMERA_IN_TOOL[:3, 3]) < 0.003
    assert result.spread_metres < 0.003
    assert result.latency_seconds == pytest.approx(true_lag, abs=0.021)


def test_the_jetson_calibration_poses_are_reachable_and_varied() -> None:
    plan = plan_calibration(CalibrationArgs())
    assert len(plan.labels) >= 12
    rolls = {label.split("roll ")[1] for label in plan.labels}
    tilts = {label.split(" bearing")[0] for label in plan.labels}
    assert len(rolls) >= 3 and len(tilts) >= 3
    for joints, label in zip(plan.joint_positions, plan.labels, strict=True):
        tool = plan.planner.fk(joints)
        board_centre = np.array([*CalibrationArgs().board_centre, 0.0])
        to_board = (board_centre - tool[:3, 3]) / np.linalg.norm(board_centre - tool[:3, 3])
        assert to_board @ tool[:3, 2] > 0.999, f"{label}: the approach axis misses the board"


def test_too_few_reachable_poses_is_refused() -> None:
    with pytest.raises(SystemExit, match="reachable"):
        plan_calibration(CalibrationArgs(board_centre=(0.55, 0.0)))


def test_the_rig_calibration_is_rolled_and_moved_from_the_tcp_to_the_fingertips() -> None:
    camera_on_the_tcp_axis = np.eye(4)
    camera_on_the_tcp_axis[:3, 3] = [0.10, 0.0, 0.05]
    rig = {
        "arms": {
            "right": {
                "wrist_camera": {
                    "model": "opencv_fisheye",
                    "image_size": [1920, 1080],
                    "K": [[580.0, 0, 960.0], [0, 580.0, 540.0], [0, 0, 1]],
                    "D": [0.1, 0.0, 0.0, 0.0],
                    "T_flange_camera": camera_on_the_tcp_axis.tolist(),
                    "intrinsics_rms_px": 0.3,
                    "validation_mm": 3.0,
                }
            }
        }
    }
    tcp_behind_the_fingertips = np.eye(4)
    tcp_behind_the_fingertips[2, 3] = -0.15
    calibration = calibration_from_rig(rig, "right", 0.1, tcp_behind_the_fingertips)
    assert calibration.lens_model == "fisheye"
    assert np.asarray(calibration.camera_in_tool)[:3, 3] == pytest.approx(
        [0.0, 0.10, -0.10]
    )  # the rig's x is the tool's y
