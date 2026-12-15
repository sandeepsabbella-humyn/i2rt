"""Find where the wrist camera sits on the tool, and its latency: the PC's half of the hand-eye calibration.

Run on the PC while the Jetson runs ``calibration-moves`` (which also explains where to put the board):

    python runner.py calibrate-hand-eye --jetson 192.168.50.2 --intrinsics wrist_camera_intrinsics.yml

It watches the board through the wrist camera and reads the arm's joints over the link. A frame counts as *still*
when the arm has not moved for ``--still-seconds`` before it (plus the longest latency considered, since the frame
shows an earlier moment than its arrival); the still frames of each pose give one (tool pose, board in camera) pair,
and those pairs give the camera's pose in the tool frame. Every frame of the board, moving or still, then gives the
latency (``calibration/solve.py``). Stop it with Ctrl-C once the Jetson says it is done; it then solves and writes
``--output``, the calibration file ``perception`` reads.

Acceptance (the plan's bench check): hand-eye spread under 5 mm. A larger spread usually means the board moved, the
board's square size is wrong, or the intrinsics are poor.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, List, Literal, Optional

import numpy as np
import tyro
from link.protocol import DEFAULT_PORT
from perception.camera_model import CameraIntrinsics, WristCameraCalibration
from perception.perception_service import LinkView

from calibration.board import BoardConfig, BoardDetector, LensModel
from calibration.solve import LaggedFrame, estimate_latency, solve_hand_eye

ACCEPTABLE_SPREAD_METRES = 0.005


@dataclass
class HandEyeArgs:
    jetson: str = "192.168.50.2"
    port: int = DEFAULT_PORT
    intrinsics: Path = Path("wrist_camera_intrinsics.yml")
    """From ``calibrate-intrinsics``."""
    camera_source: str = "0"
    output: Path = Path("wrist_camera.yml")
    board: BoardConfig = field(default_factory=BoardConfig)
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    still_seconds: float = 0.5
    still_tolerance_radians: float = 0.002
    """The arm counts as still while no joint moves more than this, radians."""
    max_latency_seconds: float = 0.4
    latency_step_seconds: float = 0.005
    min_poses: int = 6


@dataclass
class StillPose:
    joint_positions: np.ndarray
    board_in_camera: np.ndarray
    reprojection_error_pixels: float


@dataclass
class HandEyeResult:
    camera_in_tool: np.ndarray
    spread_metres: float
    latency_seconds: float
    pose_count: int


class HandEyeCollector:
    """Sorts frames into still poses and keeps every frame for the latency. ``add_frame`` takes the frame's arrival
    on the PC clock."""

    def __init__(
        self,
        link: LinkView,
        forward_kinematics: Callable[[np.ndarray], np.ndarray],
        detector: BoardDetector,
        camera_matrix: np.ndarray,
        distortion: np.ndarray,
        lens_model: LensModel = "pinhole",
        still_seconds: float = 0.5,
        still_tolerance_radians: float = 0.002,
        max_latency_seconds: float = 0.4,
        latency_step_seconds: float = 0.005,
    ) -> None:
        self._link, self._forward_kinematics, self._detector = link, forward_kinematics, detector
        self._camera_matrix, self._distortion, self._lens_model = camera_matrix, distortion, lens_model
        self._still_seconds, self._tolerance = still_seconds, still_tolerance_radians
        self.candidate_lags = np.arange(0.0, max_latency_seconds + 1e-9, latency_step_seconds)
        self.poses: List[StillPose] = []
        self.frames: List[LaggedFrame] = []

    def add_frame(self, image_bgr: np.ndarray, arrival_pc_time: float) -> Optional[str]:
        """What became of the frame: ``"no board"``, ``"no arm reading"``, ``"moving"``, ``"still"`` or
        ``"new pose"``."""
        arrival = self._link.to_jetson_time(arrival_pc_time)
        if arrival is None:
            return "no arm reading"
        view = self._detector.find(image_bgr)
        if view is None:
            return "no board"
        board_in_camera, error = BoardDetector.pose(view, self._camera_matrix, self._distortion, self._lens_model)
        tool_poses: List[Optional[np.ndarray]] = []
        for lag in self.candidate_lags:
            joints = self._link.joints_at(arrival - lag)
            tool_poses.append(self._forward_kinematics(joints) if joints is not None else None)
        self.frames.append(LaggedFrame(board_in_camera, tool_poses))
        joints_now = self._still_joints(arrival)
        if joints_now is None:
            return "moving"
        if self.poses and np.max(np.abs(self.poses[-1].joint_positions - joints_now)) <= self._tolerance:
            if error < self.poses[-1].reprojection_error_pixels:
                self.poses[-1] = StillPose(joints_now, board_in_camera, error)
            return "still"
        self.poses.append(StillPose(joints_now, board_in_camera, error))
        return "new pose"

    def _still_joints(self, arrival: float) -> Optional[np.ndarray]:
        """The joints if the arm stood still over the whole window the frame could show, else None."""
        latest = self._link.latest_state()
        if latest is None:
            return None
        window_end = min(arrival, latest.jetson_time_seconds)
        window_start = arrival - self.candidate_lags[-1] - self._still_seconds
        samples = [self._link.joints_at(time) for time in np.linspace(window_start, window_end, 12)]
        if any(sample is None for sample in samples):
            return None
        stacked = np.array(samples)
        if np.max(np.abs(stacked - stacked[0])) > self._tolerance:
            return None
        return stacked[-1]

    def solve(self, min_poses: int = 6) -> HandEyeResult:
        if len(self.poses) < min_poses:
            raise ValueError(f"saw the board from {len(self.poses)} still poses; need at least {min_poses}")
        tool_poses = [self._forward_kinematics(pose.joint_positions) for pose in self.poses]
        camera_in_tool, spread = solve_hand_eye(tool_poses, [pose.board_in_camera for pose in self.poses])
        latency, _ = estimate_latency(self.frames, camera_in_tool, self.candidate_lags)
        return HandEyeResult(camera_in_tool, spread, latency, len(self.poses))


def run(args: Annotated[HandEyeArgs, tyro.conf.arg(name="")]) -> None:
    from core.arm_profile import get_arm_profile
    from core.planning import IKPlanner, PlannerConfig
    from link.perception_client import JetsonLink
    from perception.person_trigger import CameraPersonTrigger

    from i2rt.robots.utils import GripperType

    try:
        intrinsics = CameraIntrinsics.load(args.intrinsics)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot use the intrinsics {args.intrinsics}: {error}") from None
    planner = IKPlanner(get_arm_profile(args.arm_type, GripperType(args.gripper)), PlannerConfig())
    source = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
    camera = CameraPersonTrigger(source, detector="hog", frame_size=(intrinsics.image_width, intrinsics.image_height))
    link = JetsonLink(args.jetson, port=args.port, history_seconds=max(3.0, 2 * args.max_latency_seconds + 2.0))
    collector = HandEyeCollector(
        link, planner.fk, BoardDetector(args.board), np.array(intrinsics.camera_matrix), np.array(intrinsics.distortion),
        intrinsics.lens_model, args.still_seconds, args.still_tolerance_radians, args.max_latency_seconds, args.latency_step_seconds,
    )  # fmt: skip
    print(f"connecting to the Jetson at {args.jetson}:{args.port}; start calibration-moves there. Ctrl-C to solve.")
    try:
        while True:
            stamped = camera.next_stamped_frame()
            if stamped is None:
                continue
            image_bgr, arrival = stamped
            if (image_bgr.shape[1], image_bgr.shape[0]) != (intrinsics.image_width, intrinsics.image_height):
                raise SystemExit("the camera's frame size differs from the intrinsics': recalibrate at this size")
            if collector.add_frame(image_bgr, arrival) == "new pose":
                print(f"still pose {len(collector.poses)} ({len(collector.frames)} frames of the board so far)")
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        link.close()
    try:
        result = collector.solve(args.min_poses)
    except ValueError as error:
        raise SystemExit(f"cannot solve: {error}") from None
    WristCameraCalibration(
        image_width=intrinsics.image_width,
        image_height=intrinsics.image_height,
        camera_matrix=intrinsics.camera_matrix,
        distortion=intrinsics.distortion,
        lens_model=intrinsics.lens_model,
        camera_in_tool=result.camera_in_tool.tolist(),
        latency_seconds=result.latency_seconds,
        reprojection_error_pixels=intrinsics.reprojection_error_pixels,
        hand_eye_error_metres=result.spread_metres,
    ).save(args.output)
    verdict = "ok" if result.spread_metres < ACCEPTABLE_SPREAD_METRES else "TOO LARGE: check the board and intrinsics"
    print(f"{result.pose_count} poses: camera at {np.round(result.camera_in_tool[:3, 3] * 1000, 1).tolist()} mm in "
          f"the tool frame; board spread {result.spread_metres * 1000:.1f} mm ({verdict}); latency "
          f"{result.latency_seconds * 1000:.0f} ms. Wrote {args.output}")  # fmt: skip
    if result.latency_seconds > 0.2:
        print("the latency is over 200 ms: following a moving hand will lag; a UVC camera on the wrist is faster")
