"""Find a mounted OAK stereo camera's pose in the arm's base frame from a ChArUco board that it and the wrist camera
see at once: the ``--oak.extrinsics`` file ``perception`` reads for ``hand-handover --delivery near-hand``.

Run on the PC while the Jetson holds the arm still (any ``hand-handover`` run serves, e.g. parked at the gift search
with ``--skip-person-wait --once --find-gifts-timeout-seconds 600``):

    python runner.py calibrate-oak --jetson 192.168.50.2 --calibration wrist_camera.yml \\
        --camera-source usb-serial:<serial> --board.squares 12 9 --board.square-metres 0.03 --board.marker-metres 0.022

A live view shows both cameras and how many board corners each sees. Lay the board flat on the table where both see
it, press Space for each placement (or pass ``--auto-placements N``), move it, and press Q when done. Each placement:

    board in base = arm base <- tool (forward kinematics of the Jetson's joints) <- wrist camera <- board
    OAK in base   = board in base <- board seen by the OAK's colour camera (full resolution, factory intrinsics)

A placement whose board comes out more than ``--max-board-height-error`` off ``--table-z`` is refused: the board must
lie on the table, so a weak wrist view shows there. The placements are averaged; their spread is printed as a check.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, List, Literal, Optional, Tuple

import cv2
import numpy as np
import tyro
from link.protocol import DEFAULT_PORT
from perception.camera_model import WristCamera, WristCameraCalibration
from scipy.spatial.transform import Rotation

from calibration.board import BoardConfig, BoardDetector, BoardView

if TYPE_CHECKING:
    from link.perception_client import JetsonLink

OAK_RESOLUTION = (4032, 3024)
"""The OAK-D colour camera's full resolution: the board's corners are found best there."""
OAK_FRAME_RATE = 5
MIN_CORNERS = 12
STILL_RADIANS = 0.002
"""The arm counts as still while no joint moves more than this in half a second."""
LIVE_COUNT_EVERY_SECONDS = 0.5
VIEW_WIDTH_PIXELS = 800


@dataclass
class OakPoseArgs:
    jetson: str = "192.168.50.2"
    port: int = DEFAULT_PORT
    calibration: Path = Path("wrist_camera.yml")
    """The wrist camera's calibration (``calibrate-hand-eye``)."""
    camera_source: str = "0"
    """The wrist camera, as ``perception --camera-source``."""
    board: BoardConfig = field(default_factory=BoardConfig)
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    output: Path = Path("oak.json")
    frames: Optional[Path] = None
    """Save each placement's two images and the arm's joints here."""
    auto_placements: int = 0
    """Above 0: take placements without keys, whenever both cameras see the board, the arm is still and the board has
    moved at least ``--new-placement-metres`` or ``--new-placement-degrees`` from every placement taken; stop at this
    many."""
    new_placement_metres: float = 0.04
    new_placement_degrees: float = 10.0
    table_z: float = 0.0
    max_board_height_error: float = 0.02
    """A placement whose board centre is further than this from ``--table-z`` (metres) is refused."""


@dataclass
class Placement:
    base_from_board: np.ndarray
    base_from_oak: np.ndarray
    wrist_error_pixels: float
    oak_error_pixels: float
    wrist_corners: int
    oak_corners: int


def board_centre(base_from_board: np.ndarray, board: BoardConfig) -> np.ndarray:
    width, height = board.size_metres
    return base_from_board[:3, :3] @ np.array([width / 2, height / 2, 0.0]) + base_from_board[:3, 3]


def measure_placement(
    wrist_image: np.ndarray,
    oak_image: np.ndarray,
    tool_pose: np.ndarray,
    wrist_camera: WristCamera,
    oak_matrix: np.ndarray,
    oak_distortion: np.ndarray,
    detector: BoardDetector,
) -> Optional[Placement]:
    """The OAK's pose in the base frame from one placement, or None unless both cameras see ``MIN_CORNERS`` corners."""
    in_wrist, in_oak = detector.find(wrist_image), detector.find(oak_image)
    if in_wrist is None or in_oak is None or min(len(in_wrist.object_points), len(in_oak.object_points)) < MIN_CORNERS:
        return None
    directions = wrist_camera.directions_in_camera(in_wrist.image_points)
    normalised = BoardView(in_wrist.object_points, directions[:, :2] / directions[:, 2:3])
    wrist_from_board, wrist_error = BoardDetector.pose(normalised, np.eye(3), np.zeros(5))
    oak_from_board, oak_error = BoardDetector.pose(in_oak, oak_matrix, oak_distortion)
    base_from_board = wrist_camera.camera_pose(tool_pose) @ wrist_from_board
    return Placement(
        base_from_board,
        base_from_board @ np.linalg.inv(oak_from_board),
        wrist_error * wrist_camera.focal_length_pixels,
        oak_error,
        len(in_wrist.object_points),
        len(in_oak.object_points),
    )


def average_pose(poses: List[np.ndarray]) -> np.ndarray:
    mean = np.eye(4)
    mean[:3, :3] = Rotation.from_matrix([pose[:3, :3] for pose in poses]).mean().as_matrix()
    mean[:3, 3] = np.mean([pose[:3, 3] for pose in poses], axis=0)
    return mean


def is_new_placement(base_from_board: np.ndarray, taken: List[np.ndarray], metres: float, degrees: float) -> bool:
    for earlier in taken:
        turned = np.degrees(Rotation.from_matrix(earlier[:3, :3].T @ base_from_board[:3, :3]).magnitude())
        if np.linalg.norm(earlier[:3, 3] - base_from_board[:3, 3]) < metres and turned < degrees:
            return False
    return True


def _corner_count(detector: BoardDetector, image: np.ndarray, scale: float) -> int:
    found = detector.find(cv2.resize(image, None, fx=scale, fy=scale) if scale != 1.0 else image)
    return 0 if found is None else len(found.object_points)


def _labelled(image: np.ndarray, title: str, count: int) -> np.ndarray:
    view = cv2.resize(image, (VIEW_WIDTH_PIXELS, round(VIEW_WIDTH_PIXELS * image.shape[0] / image.shape[1])))
    colour = (0, 200, 0) if count >= MIN_CORNERS else (0, 0, 255)
    cv2.putText(view, f"{title}: {count} corners", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
    return view


def _still_joints(link: "JetsonLink") -> Optional[np.ndarray]:
    first = link.latest_state()
    time.sleep(0.5)
    second = link.latest_state()
    if first is None or second is None:
        return None
    if np.max(np.abs(np.subtract(first.joint_positions, second.joint_positions))) > STILL_RADIANS:
        return None
    return np.array(second.joint_positions)


def run(args: Annotated[OakPoseArgs, tyro.conf.arg(name="")]) -> None:
    from core.arm_profile import get_arm_profile
    from core.planning import IKPlanner, PlannerConfig
    from link.perception_client import JetsonLink
    from perception.person_trigger import CameraPersonTrigger

    from i2rt.robots.utils import GripperType

    try:
        import depthai
    except ImportError:
        raise SystemExit("calibrate-oak needs the OAK's library: uv pip install depthai") from None
    try:
        calibration = WristCameraCalibration.load(args.calibration)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot use the calibration {args.calibration}: {error}") from None
    wrist_camera = WristCamera(calibration)
    detector = BoardDetector(args.board)
    planner = IKPlanner(get_arm_profile(args.arm_type, GripperType(args.gripper)), PlannerConfig())
    source = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
    wrist = CameraPersonTrigger(source, detector="hog", frame_size=(calibration.image_width, calibration.image_height))
    link = JetsonLink(args.jetson, port=args.port)
    print(f"connecting to the Jetson at {args.jetson}:{args.port} for the arm's joints ...", flush=True)
    while link.latest_state() is None:
        time.sleep(0.2)
    if args.frames is not None:
        args.frames.mkdir(parents=True, exist_ok=True)
    placements: List[Placement] = []
    device_id = ""
    try:
        with depthai.Pipeline() as pipeline:
            colour = pipeline.create(depthai.node.Camera).build(depthai.CameraBoardSocket.CAM_A)
            oak_queue = colour.requestOutput(
                OAK_RESOLUTION, depthai.ImgFrame.Type.BGR888i, fps=OAK_FRAME_RATE
            ).createOutputQueue(maxSize=1, blocking=False)
            device = pipeline.getDefaultDevice()
            device_id = device.getDeviceId()
            factory = device.readCalibration()
            oak_matrix = np.array(factory.getCameraIntrinsics(depthai.CameraBoardSocket.CAM_A, *OAK_RESOLUTION))
            oak_distortion = np.array(factory.getDistortionCoefficients(depthai.CameraBoardSocket.CAM_A))
            pipeline.start()
            wrist_image: Optional[np.ndarray] = None
            oak_image: Optional[np.ndarray] = None
            counts: Tuple[int, int] = (0, 0)
            last_counted = last_attempt = 0.0
            print("live view open: lay the board on the table, Space takes a placement, Q finishes", flush=True)
            while args.auto_placements == 0 or len(placements) < args.auto_placements:
                stamped = wrist.next_stamped_frame()
                if stamped is not None:
                    wrist_image = stamped[0]
                oak_message = oak_queue.tryGet()
                if oak_message is not None:
                    oak_image = oak_message.getCvFrame()
                if wrist_image is None or oak_image is None:
                    cv2.waitKey(20)
                    continue
                if time.monotonic() - last_counted > LIVE_COUNT_EVERY_SECONDS:
                    counts = (_corner_count(detector, wrist_image, 1.0), _corner_count(detector, oak_image, 0.5))
                    last_counted = time.monotonic()
                views = [_labelled(wrist_image, "wrist", counts[0]), _labelled(oak_image, "OAK", counts[1])]
                cv2.imshow("calibrate-oak: wrist | OAK  (Space: placement, Q: finish)",
                           np.hstack([views[0], views[1][: views[0].shape[0]]]))  # fmt: skip
                key = cv2.waitKey(20) & 0xFF
                if args.auto_placements > 0:
                    if min(counts) < MIN_CORNERS or time.monotonic() - last_attempt < 1.5:
                        continue
                    last_attempt = time.monotonic()
                elif key == ord("q") and placements:
                    break
                elif key != ord(" "):
                    continue
                joints = _still_joints(link)
                if joints is None:
                    print("  the arm is moving (or no joints from the Jetson): wait for it to stop")
                    continue
                taken_wrist, taken_oak = wrist_image.copy(), oak_queue.get().getCvFrame()
                latest = link.latest_state()
                if latest is None or np.max(np.abs(np.array(latest.joint_positions) - joints)) > STILL_RADIANS:
                    print("  the arm moved while the frames were taken: try again")
                    continue
                placement = measure_placement(
                    taken_wrist, taken_oak, planner.fk(joints), wrist_camera, oak_matrix, oak_distortion, detector
                )
                if placement is None:
                    print(f"  the board is not seen well enough (at least {MIN_CORNERS} corners in each camera)")
                    continue
                centre = board_centre(placement.base_from_board, args.board)
                if abs(centre[2] - args.table_z) > args.max_board_height_error:
                    print(f"  refused: the board comes out {100 * (centre[2] - args.table_z):+.1f} cm off the table "
                          f"(centre {np.round(centre, 3).tolist()}): lay it flat, or get the wrist camera nearer")  # fmt: skip
                    continue
                taken_boards = [earlier.base_from_board for earlier in placements]
                if not is_new_placement(
                    placement.base_from_board, taken_boards, args.new_placement_metres, args.new_placement_degrees
                ):
                    continue
                placements.append(placement)
                if args.frames is not None:
                    stem = args.frames / f"placement_{len(placements)}"
                    cv2.imwrite(f"{stem}_wrist.png", taken_wrist)
                    cv2.imwrite(f"{stem}_oak.png", taken_oak)
                    np.save(f"{stem}_joints.npy", joints)
                print(f"  placement {len(placements)}: wrist {placement.wrist_corners} corners "
                      f"{placement.wrist_error_pixels:.2f} px, OAK {placement.oak_corners} corners "
                      f"{placement.oak_error_pixels:.2f} px; board centre {np.round(centre, 3).tolist()}; OAK at "
                      f"{np.round(placement.base_from_oak[:3, 3], 3).tolist()}", flush=True)  # fmt: skip
    finally:
        wrist.close()
        link.close()
        cv2.destroyAllWindows()
    if not placements:
        raise SystemExit("no placement taken: nothing written")
    result = average_pose([placement.base_from_oak for placement in placements])
    spread_millimetres = [1000 * float(np.linalg.norm(p.base_from_oak[:3, 3] - result[:3, 3])) for p in placements]
    spread_degrees = [
        float(np.degrees(Rotation.from_matrix(result[:3, :3].T @ p.base_from_oak[:3, :3]).magnitude()))
        for p in placements
    ]
    args.output.write_text(
        json.dumps(
            {
                "device_id": device_id,
                "socket": "CAM_A (colour)",
                "base_from_oak": result.tolist(),
                "placements": len(placements),
                "spread_millimetres": spread_millimetres,
                "spread_degrees": spread_degrees,
                "board": {
                    "squares": list(args.board.squares),
                    "square_metres": args.board.square_metres,
                    "marker_metres": args.board.marker_metres,
                },
            },
            indent=1,
        )
    )
    print(f"OAK in the arm's base frame:\n{np.round(result, 4)}")
    print(f"spread of the placements: {np.round(spread_millimetres, 1).tolist()} mm, "
          f"{np.round(spread_degrees, 2).tolist()} deg. Wrote {args.output}")  # fmt: skip
