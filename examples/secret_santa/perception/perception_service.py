"""The PC's side of the hand handover: the wrist camera, the detectors and every position calculation.

Run it on the PC while the Jetson runs ``hand-handover --hardware.enabled --perception pc``:

    python runner.py perception --jetson 192.168.50.2 --calibration wrist_camera.yml --camera-source 0 \\
        --gift-reference empty_table.npz --roi 0.2 0 0.8 1

For each camera frame it asks the Jetson which phase the task is in, runs only what that phase needs, and publishes
the answer (``link/protocol.py``):

- ``wait_for_person`` / ``check_person``: is a person in the region of interest (YOLO or HOG, ``--roi``);
- ``find_gifts``: where the gifts are (``perception/gift_finder.py``, against a photo of the empty table);
- ``find_hand`` / ``follow_hand``: where the open palm is (``perception/hand_tracker.py``, MediaPipe).

Positions need the camera's pose at the moment the frame was taken: the frame's arrival time, minus the camera's
measured latency, is turned into Jetson time with the link's clock offset; the arm's joints at that time are
interpolated from the states the link polls, and forward kinematics on the same model as the Jetson's gives the tool
pose. The calibration file supplies the rest (``perception/camera_model.py``).

**The empty-table photo.** The gift finder compares each frame with a photo of the empty pick region taken from the
same observe pose. Take it once per setup: clear the gifts, run this with ``--save-gift-reference empty_table.npz``,
and run one handover on the Jetson (it finds no gift and returns). The photo is saved 1 s after the arm reaches the
observe pose. Retake it whenever the camera, the table or the lighting changes.
"""

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

import numpy as np
import tyro
from link.protocol import SIDE_PORTS, GiftSighting, HandSighting, PerceptionMessage, Phase, Side, StateMessage
from ui.arm_console import UiOptions

from perception.camera_model import WristCamera, WristCameraCalibration
from perception.cpu_budget import CpuOptions, apply_budget, cores_for_camera, threads_per_camera
from perception.gift_finder import GiftFinder, GiftFinderConfig
from perception.hand_tracker import INDEX_KNUCKLE, LITTLE_KNUCKLE, HandLandmarks, HandTracker, HandTrackerConfig
from perception.person_trigger import PersonDetection
from perception.preview import FrameOverlay, PreviewWindow, draw_overlay
from perception.roi import RegionOfInterest

REFERENCE_SETTLE_SECONDS = 1.0
"""An empty-table photo is taken once the camera has been still this long at an observe pose."""
STILL_CAMERA_METRES = 0.002
"""The camera counts as still while within this of where it stopped: above the arm's encoder flicker (about 0.15 mm per
motor count at the tool), below ``same_pose_tolerance_metres``."""
NEW_OBSERVE_POSE_METRES = 0.02
"""A still camera this far from every observe pose photographed so far is at a new one."""
STATUS_EVERY_SECONDS = 2.0
DEFAULT_YOLO_MODEL = Path(__file__).resolve().parent / "models" / "yolov8n_int8_openvino_model"
"""``yolo export model=yolov8n.pt format=openvino int8=True``: on the right wrist camera, 16 ms a frame on 4 cores against
30 ms on 8 for the PyTorch weights, with every person frame scoring the same or higher."""
JETSON_SILENCE_SECONDS = 2.0
"""The Jetson counts as gone after this long without an answer: frames are not processed and the preview closes."""
EARLY_FRAME_FRACTION = 0.1
"""A frame up to this fraction of a period early still counts as due, so a 30 fps camera gives a steady 15 frames a
second at ``--process-hz 15`` instead of every third frame now and then."""


def default_gift_finder_config() -> GiftFinderConfig:
    """The pick region around the right arm's default pick spot (``hand-handover``'s pick radius 0.30 m at bearing
    -70 deg: x = 0.10, y = -0.28), 0.20 x 0.24 m. Move both together; the left arm's is mirrored (``for_camera``)."""
    return GiftFinderConfig(pick_region_min=(0.00, -0.40), pick_region_max=(0.20, -0.16))


@dataclass
class SideCamera:
    """One arm's camera, where it differs from the top-level flags (which serve a single arm as they are)."""

    camera_source: Optional[str] = None
    calibration: Optional[Path] = None
    roi: Optional[Tuple[float, ...]] = None
    gift_reference: Optional[Path] = None
    port: Optional[int] = None


@dataclass
class PerceptionArgs:
    jetson: str = "192.168.50.2"
    """The Jetson's address on the robot link."""
    arms: Tuple[Side, ...] = ("right",)
    """The arms to see for: ``right`` (one arm, the default), ``left``, or ``left right`` (one camera process each,
    every top-level camera flag overridden per arm by ``--left.*`` / ``--right.*``)."""
    left: SideCamera = field(default_factory=SideCamera)
    right: SideCamera = field(default_factory=SideCamera)
    port: Optional[int] = None
    """The Jetson's link port. None: the arm's (left 11480, right 11481), as ``hand-handover --side`` serves it."""
    calibration: Path = Path("wrist_camera.yml")
    """The wrist camera's calibration (intrinsics, camera-in-tool pose, latency); check it with ``contracts.py
    validate-calibration``."""
    camera_source: str = "0"
    """Device index, ``/dev/...``, ``usb-serial:<serial>`` (the camera wherever it is plugged in), an ``http://...jpg``
    snapshot URL or a ``udp://`` / ``rtsp://`` stream. A ``/dev`` camera is read at the calibrated image size through
    ffmpeg, as H.264 when the camera offers it."""
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Must match the Jetson's: forward kinematics runs on the same model."""
    detector: Literal["hog", "yolo"] = "yolo"
    """``yolo`` with an OpenVINO export folder (the default) runs it on the CPU without ultralytics or torch;
    a ``.pt`` file goes through ultralytics."""
    yolo_model: str = str(DEFAULT_YOLO_MODEL)
    """YOLO weights: the INT8 OpenVINO export of YOLOv8n by default (half the CPU of ``yolov8n.pt`` at the same person
    confidence; needs ``openvino``), or any Ultralytics model file."""
    yolo_confidence: float = 0.85
    yolo_device: str = "cpu"
    min_person_height_fraction: float = 0.60
    roi: Optional[Tuple[float, ...]] = None
    """Person region of interest, fractions of the image: 4 numbers (x0 y0 x1 y1) or 6+ (polygon corners)."""
    roi_min_overlap: float = 0.5
    hand_model: Path = Path("hand_landmarker.task")
    """MediaPipe's hand landmarker model file (see the README for the download)."""
    gift_reference: Optional[Path] = None
    """Photos of the empty pick region, one from each observe pose (made with --save-gift-reference). With two, each
    gift's height is measured from the two views; with one, it is taken to be --gifts.gift-height. Without it no gift
    is ever reported."""
    save_gift_reference: Optional[Path] = None
    """Photograph the empty table at every observe pose of the next gift search, here. Clear the table first."""
    gifts: GiftFinderConfig = field(default_factory=default_gift_finder_config)
    hands: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    preview: bool = False
    """Show one window with the camera's frames and, drawn on them, what the current phase found: person boxes and the
    region of interest, the pick region and the gifts, or the hand and its palm (needs a display)."""
    process_hz: float = 15.0
    """Frames processed (detected and published) per second; the camera's other frames are skipped. At 15 the arm sees
    a frame about every 70 ms, well inside the Jetson's 0.3 s freshness limit, and the following arm (at most
    0.12 m/s) moves under 1 cm between frames; 30 doubles the PC's load for little gain."""
    cpu: CpuOptions = field(default_factory=CpuOptions)
    """How many threads the detectors may use, and core pinning on Linux."""
    ui: UiOptions = field(default_factory=UiOptions)
    """The browser UI: every arm's camera, state and run controls (``--ui.enabled``), on 127.0.0.1:8080 by default."""


class LinkView(Protocol):
    def latest_state(self) -> Optional[StateMessage]: ...

    def to_jetson_time(self, pc_time: float) -> Optional[float]: ...

    def joints_at(self, jetson_time: float) -> Optional[np.ndarray]: ...


class HandDetector(Protocol):
    def detect(self, image_bgr: np.ndarray, timestamp_milliseconds: int) -> List[HandLandmarks]: ...


def choose_hand(hands: Sequence[HandLandmarks]) -> Optional[HandLandmarks]:
    """The hand nearest the camera: the widest across the knuckles in the image."""
    if not hands:
        return None
    return max(hands, key=lambda hand: float(np.linalg.norm(hand.pixels[INDEX_KNUCKLE] - hand.pixels[LITTLE_KNUCKLE])))


def save_gift_references(path: Path, references: List[Tuple[np.ndarray, np.ndarray]]) -> None:
    """The empty-table photos, one (image, tool pose) per observe pose, in the order the arm visits them."""
    arrays = {}
    for index, (image_bgr, tool_pose) in enumerate(references):
        arrays[f"image_bgr_{index}"], arrays[f"tool_pose_{index}"] = image_bgr, tool_pose
    np.savez_compressed(path, **arrays)


def load_gift_references(path: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """What ``save_gift_references`` wrote; a one-photo file from before two observe poses is read too."""
    with np.load(path) as stored:
        if "image_bgr" in stored:
            return [(stored["image_bgr"], stored["tool_pose"])]
        count = sum(1 for name in stored.files if name.startswith("image_bgr_"))
        return [(stored[f"image_bgr_{index}"], stored[f"tool_pose_{index}"]) for index in range(count)]


class FrameRateLimiter:
    """Lets through at most ``rate_hz`` frames a second, by their arrival times."""

    def __init__(self, rate_hz: float) -> None:
        if rate_hz <= 0:
            raise ValueError(f"--process-hz must be positive, got {rate_hz}")
        self._period_seconds = 1.0 / rate_hz
        self._last_admitted: Optional[float] = None

    def admit(self, arrival_seconds: float) -> bool:
        due = self._last_admitted is None or (
            arrival_seconds - self._last_admitted >= self._period_seconds * (1.0 - EARLY_FRAME_FRACTION)
        )
        if due:
            self._last_admitted = arrival_seconds
        return due


def gift_outline(gift: GiftSighting) -> np.ndarray:
    """(4, 3) corners of the gift's top face, base frame."""
    length, width = gift.size_metres
    along = np.array([np.cos(gift.yaw_radians), np.sin(gift.yaw_radians), 0.0]) * length / 2
    across = np.array([-np.sin(gift.yaw_radians), np.cos(gift.yaw_radians), 0.0]) * width / 2
    centre = np.asarray(gift.position, float)
    return np.array(
        [centre + along + across, centre - along + across, centre - along - across, centre + along - across]
    )


class PerceptionService:
    """Turns one camera frame into one ``PerceptionMessage`` (or None). Holds no camera or socket, so tests drive it
    with synthetic frames and a fake link."""

    def __init__(
        self,
        link: LinkView,
        forward_kinematics: Callable[[np.ndarray], np.ndarray],
        latency_seconds: float,
        detect_people: Callable[[np.ndarray], List[PersonDetection]],
        gift_finder: GiftFinder,
        hand_detector: Optional[HandDetector],
        hand_tracker: HandTracker,
        reference_path: Optional[Path] = None,
        camera: Optional[WristCamera] = None,
        region_of_interest: Optional[RegionOfInterest] = None,
    ) -> None:
        """``camera`` and ``region_of_interest`` are only for drawing ``overlay``: without a camera nothing is
        projected into it."""
        self._link, self._forward_kinematics, self._latency_seconds = link, forward_kinematics, latency_seconds
        self._detect_people, self._gift_finder = detect_people, gift_finder
        self._camera, self._region_of_interest = camera, region_of_interest
        self.overlay = FrameOverlay(phase="no link")
        """What the last frame handed to ``handle_frame`` showed, for the preview."""
        self._hand_detector, self._hand_tracker = hand_detector, hand_tracker
        self._reference_path = reference_path
        self.reference_saved = False
        """True once the arm has left the gift search with every observe pose photographed (``reference_path``)."""
        self._saved_references: List[Tuple[np.ndarray, np.ndarray]] = []
        self._still_pose: Optional[np.ndarray] = None
        self._still_since_jetson_time = 0.0
        self._earlier_looks: Dict[int, Tuple[List[np.ndarray], np.ndarray]] = {}
        """This gift search's outlines from each observe pose before the last, by reference index."""
        self._sequence = int(time.time() * 1000)  # past any number a previous run sent, so a restart is not refused
        self._phase: Optional[Phase] = None
        self._phase_entered_jetson_time = 0.0
        self._last_hand_timestamp_milliseconds = -1
        self.last_problem: Optional[str] = None

    def handle_frame(self, image_bgr: np.ndarray, arrival_pc_time: float) -> Optional[PerceptionMessage]:
        state = self._link.latest_state()
        self.overlay = FrameOverlay(phase=state.phase.value if state is not None else "no link")
        frame_time = self._link.to_jetson_time(arrival_pc_time - self._latency_seconds)
        if state is None or frame_time is None:
            return self._problem("no state from the Jetson yet")
        joint_positions = self._link.joints_at(frame_time)
        if joint_positions is None:
            return self._problem("no arm reading at the frame's time (link lagging, or latency set wrong)")
        tool_pose = self._forward_kinematics(joint_positions)
        phase = state.phase
        if phase != self._phase:
            if self._phase == Phase.FIND_GIFTS and self._saved_references:
                self.reference_saved = True
            self._earlier_looks = {}
            if phase in (Phase.FIND_HAND, Phase.WAIT_FOR_PERSON):
                self._hand_tracker.reset()  # a new person, or a new look for the hand: old sightings do not apply
            self._phase, self._phase_entered_jetson_time = phase, state.jetson_time_seconds
        if phase == Phase.IDLE:
            self.last_problem = None
            return None

        fields: dict = {}
        if phase in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):
            people = self._detect_people(image_bgr)
            self.overlay.people, self.overlay.region_of_interest = people, self._region_of_interest
            fields["person_in_roi"] = any(person.counts for person in people)
        elif phase == Phase.FIND_GIFTS:
            self.overlay.pick_region_pixels = self._gift_finder.pick_region_pixels(tool_pose)
            gifts = self._find_gifts(image_bgr, tool_pose, frame_time)
            if gifts is None:
                return None
            fields["gifts"] = gifts
            if self._camera is not None:
                self.overlay.gift_outlines = [self._camera.project(gift_outline(gift), tool_pose) for gift in gifts]
        else:
            hand = self._find_hand(image_bgr, tool_pose, frame_time, arrival_pc_time)
            if hand is not None:
                fields["hand"] = hand
                self.overlay.hand = hand
                if self._camera is not None:
                    self.overlay.palm_pixel = self._camera.project(np.asarray([hand.palm_position]), tool_pose)[0]
        self._sequence += 1
        self.last_problem = None
        return PerceptionMessage(sequence=self._sequence, phase=phase, frame_time_jetson_seconds=frame_time, **fields)

    def _problem(self, reason: str) -> None:
        self.last_problem = reason
        self.overlay.problem = reason

    def _find_gifts(self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float) -> Optional[list]:
        if self._reference_path is not None:
            return self._photograph_empty_table(image_bgr, tool_pose, frame_time)
        finder = self._gift_finder
        try:
            if finder.reference_count <= 1:
                return finder.find(image_bgr, tool_pose)
            index = finder.reference_index(tool_pose)
            if index is None:
                return self._problem("gift finder: the camera is between observe poses")
            outlines = finder.outlines(image_bgr, tool_pose)
        except ValueError as error:
            return self._problem(f"gift finder: {error}")
        if index < finder.reference_count - 1:
            self._earlier_looks[index] = (outlines, tool_pose)
            return None
        if 0 not in self._earlier_looks:
            return self._problem("gift finder: no frame from the first observe pose in this search")
        return finder.find_from_two_views(self._earlier_looks[0], (outlines, tool_pose))

    def _photograph_empty_table(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float
    ) -> Optional[list]:
        """Photograph the empty table at each observe pose the arm stops at during the gift search; answer "no gifts"
        from a pose already photographed, so the arm goes on."""
        assert self._reference_path is not None
        position = tool_pose[:3, 3]
        if self._still_pose is None or np.linalg.norm(position - self._still_pose) > STILL_CAMERA_METRES:
            self._still_pose, self._still_since_jetson_time = position.copy(), frame_time
        distances = [np.linalg.norm(position - pose[:3, 3]) for _, pose in self._saved_references]
        if distances and min(distances) <= self._gift_finder.config.same_pose_tolerance_metres:
            return []
        is_new_pose = not distances or min(distances) > NEW_OBSERVE_POSE_METRES
        if is_new_pose and frame_time - self._still_since_jetson_time >= REFERENCE_SETTLE_SECONDS:
            self._saved_references.append((image_bgr.copy(), tool_pose.copy()))
            save_gift_references(self._reference_path, self._saved_references)
            print(f"saved empty-table photo {len(self._saved_references)} to {self._reference_path}", flush=True)
            return []
        return None

    def _find_hand(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float, arrival_pc_time: float
    ) -> Optional[HandSighting]:
        if self._hand_detector is None:
            return self._problem("no hand detector")
        timestamp = max(int(arrival_pc_time * 1000), self._last_hand_timestamp_milliseconds + 1)  # must increase
        self._last_hand_timestamp_milliseconds = timestamp
        landmarks = choose_hand(self._hand_detector.detect(image_bgr, timestamp))
        self.overlay.hand_pixels = landmarks.pixels if landmarks is not None else None
        return self._hand_tracker.update(landmarks, tool_pose, frame_time)


REPORT_EVERY_SECONDS = 0.1
REPORT_WIDTH = 960
REPORT_JPEG_QUALITY = 80


@dataclass
class CameraReport:
    """What one camera's process tells the browser UI, at most ten times a second."""

    side: str
    jpeg: bytes
    """The newest processed frame with its overlay, at most ``REPORT_WIDTH`` wide."""
    phase: str
    processed_per_second: int
    frame_age_milliseconds: Optional[float]
    """How old the last published frame was when it was sent, on the Jetson's clock."""
    problem: str
    connected: bool


def camera_report(
    side: str, image_bgr: np.ndarray, overlay: FrameOverlay, status: str, **fields: object
) -> CameraReport:
    import cv2

    frame = draw_overlay(image_bgr, overlay, status)
    if frame.shape[1] > REPORT_WIDTH:
        frame = cv2.resize(frame, None, fx=REPORT_WIDTH / frame.shape[1], fy=REPORT_WIDTH / frame.shape[1],
                           interpolation=cv2.INTER_AREA)  # fmt: skip
    encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, REPORT_JPEG_QUALITY])
    return CameraReport(side=side, jpeg=jpeg.tobytes() if encoded else b"", **fields)  # type: ignore[arg-type]


def for_camera(args: PerceptionArgs, side: Side) -> PerceptionArgs:
    """The flags of one arm's camera: the top-level ones, overridden by that arm's ``--left.*`` / ``--right.*``."""
    options = args.left if side == "left" else args.right
    gifts = args.gifts
    if side == "left":  # every position flag is given for the right arm; the left arm is its mirror image (y -> -y)
        (x_low, y_low), (x_high, y_high) = gifts.pick_region_min, gifts.pick_region_max
        gifts = replace(gifts, pick_region_min=(x_low, -y_high), pick_region_max=(x_high, -y_low))
    return replace(
        args,
        gifts=gifts,
        arms=(side,),
        camera_source=options.camera_source or args.camera_source,
        calibration=options.calibration or args.calibration,
        roi=options.roi if options.roi is not None else args.roi,
        gift_reference=options.gift_reference or args.gift_reference,
        port=options.port or args.port or SIDE_PORTS[side],
    )


def check_arms(args: PerceptionArgs) -> List[PerceptionArgs]:
    """Each arm's camera flags; refuses what cannot work before any camera opens."""
    if not args.arms or len(set(args.arms)) != len(args.arms):
        raise SystemExit(f"--arms names each arm once: left, right or both; got {' '.join(args.arms) or 'none'}")
    cameras = [for_camera(args, side) for side in args.arms]
    if len(cameras) > 1:
        if args.preview:
            raise SystemExit("--preview shows one camera; with two arms use the browser UI (--ui.enabled)")
        if args.save_gift_reference is not None:
            raise SystemExit("--save-gift-reference takes one arm's photo: run it with --arms left or --arms right")
        for name in ("camera_source", "calibration", "port"):
            if getattr(cameras[0], name) == getattr(cameras[1], name):
                raise SystemExit(f"both arms have the same {name.replace('_', '-')}: give --left.{name.replace('_', '-')} "
                                 f"and --right.{name.replace('_', '-')}")  # fmt: skip
    return cameras


def run(args: Annotated[PerceptionArgs, tyro.conf.arg(name="")]) -> None:
    cameras = check_arms(args)
    if len(cameras) == 1 and not args.ui.enabled:
        serve_camera(cameras[0])
        return
    from perception.workers import CameraWorkers, run_workers

    def serve_ui(workers: CameraWorkers) -> None:
        from ui import arm_console

        links = arm_console.open_links(args.jetson, args.arms)
        try:
            arm_console.serve(
                args.ui,
                links,
                camera_reports=workers.latest,
                xml_path=arm_console.model_xml_path(args.arm_type, args.gripper),
                keep_going=workers.any_alive,
            )
        finally:
            for link in links.values():
                link.close()

    raise SystemExit(run_workers(cameras, while_running=serve_ui if args.ui.enabled else None))


def serve_camera(
    args: PerceptionArgs,
    camera_index: int = 0,
    camera_count: int = 1,
    report: Optional[Callable[[CameraReport], None]] = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> None:
    """One camera, for one arm: read, detect, publish to its Jetson, until ``should_stop`` or Ctrl-C. ``report``
    receives the overlaid frame and status ten times a second (for the browser UI)."""
    from core.arm_profile import get_arm_profile
    from core.planning import IKPlanner, PlannerConfig
    from link.perception_client import JetsonLink

    from i2rt.robots.utils import GripperType
    from perception.person_trigger import CameraPersonTrigger
    from perception.roi import parse_roi

    try:
        rate_limiter = FrameRateLimiter(args.process_hz)
        detector_threads = threads_per_camera(camera_count, requested=args.cpu.threads_per_camera)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    pinned_cores = cores_for_camera(camera_index, detector_threads) if args.cpu.pin_cores else None
    print(apply_budget(detector_threads, pinned_cores))
    side = args.arms[0]
    port = args.port if args.port is not None else SIDE_PORTS[side]
    if args.gift_reference is not None and args.save_gift_reference is not None:
        raise SystemExit("--gift-reference and --save-gift-reference are exclusive: take the photo first")
    if args.roi is not None:
        try:
            parse_roi(args.roi)
        except ValueError as error:
            raise SystemExit(f"--roi: {error}") from None
    try:
        calibration = WristCameraCalibration.load(args.calibration)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot use the calibration {args.calibration}: {error}") from None
    camera = WristCamera(calibration)
    planner = IKPlanner(get_arm_profile(args.arm_type, GripperType(args.gripper)), PlannerConfig())
    gift_finder = GiftFinder(camera, args.gifts)
    if args.gift_reference is not None:
        for image_bgr, tool_pose in load_gift_references(args.gift_reference):
            gift_finder.add_reference(image_bgr, tool_pose)
    elif args.save_gift_reference is None:
        print("WARNING: no --gift-reference: no gift will ever be reported")
    hand_detector = None
    try:
        from perception.hand_tracker import MediaPipeHands

        hand_detector = MediaPipeHands(str(args.hand_model))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"cannot start the hand detector ({args.hand_model}): {error}") from None

    source = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
    frame_size = (calibration.image_width, calibration.image_height)
    trigger = CameraPersonTrigger(
        source,
        detector=args.detector,
        min_box_height_fraction=args.min_person_height_fraction,
        yolo_model=args.yolo_model,
        yolo_confidence=args.yolo_confidence,
        yolo_device=args.yolo_device,
        preview=False,  # the service draws its own single window
        frame_size=frame_size,
        roi=args.roi,
        roi_min_overlap=args.roi_min_overlap,
        detector_threads=detector_threads,
    )
    link = JetsonLink(args.jetson, port=port)
    service = PerceptionService(
        link,
        planner.fk,
        calibration.latency_seconds,
        trigger.detect_people,
        gift_finder,
        hand_detector,
        HandTracker(camera, args.hands),
        reference_path=args.save_gift_reference,
        camera=camera,
        region_of_interest=trigger.region_of_interest,
    )
    preview = PreviewWindow()
    processed_times: List[float] = []
    print(f"{side} arm: connecting to the Jetson at {args.jetson}:{port} ...", flush=True)
    ages_at_send: List[float] = []
    person_answers: List[bool] = []
    last_status, accepted_before, refused_before, reported_error = time.monotonic(), 0, 0, ""
    last_report = 0.0
    try:
        while not should_stop():
            stamped = trigger.next_stamped_frame(should_stop)
            if stamped is None:
                continue
            image_bgr, arrival_pc_time = stamped
            if not rate_limiter.admit(arrival_pc_time):
                continue
            if (image_bgr.shape[1], image_bgr.shape[0]) != frame_size:
                raise SystemExit(
                    f"the camera gives {image_bgr.shape[1]}x{image_bgr.shape[0]} frames but the calibration is for "
                    f"{frame_size[0]}x{frame_size[1]}: recalibrate, or set the camera to the calibrated size"
                )
            if link.is_connected(JETSON_SILENCE_SECONDS):
                message = service.handle_frame(image_bgr, arrival_pc_time)
                processed_times = [moment for moment in processed_times if moment > arrival_pc_time - 1.0]
                processed_times.append(arrival_pc_time)
                if message is not None:
                    link.publish(message)
                    sent_jetson_time = link.to_jetson_time(time.monotonic())
                    if sent_jetson_time is not None:
                        ages_at_send.append(sent_jetson_time - message.frame_time_jetson_seconds)
                    if message.person_in_roi is not None:
                        person_answers.append(message.person_in_roi)
                age = f", frame age {ages_at_send[-1] * 1000:.0f} ms" if ages_at_send else ""
                if args.preview:
                    preview.show(image_bgr, service.overlay, f"{len(processed_times)} fps{age}")
                if report is not None and arrival_pc_time - last_report >= REPORT_EVERY_SECONDS:
                    last_report = arrival_pc_time
                    state = link.latest_state()
                    report(
                        camera_report(
                            side,
                            image_bgr,
                            service.overlay,
                            f"{len(processed_times)} fps{age}",
                            phase=state.phase.value if state is not None else "no link",
                            processed_per_second=len(processed_times),
                            frame_age_milliseconds=ages_at_send[-1] * 1000 if ages_at_send else None,
                            problem=service.last_problem,
                            connected=True,
                        )
                    )
            else:  # no Jetson, so nothing is being watched for: close the window
                preview.close()
            if time.monotonic() - last_status >= STATUS_EVERY_SECONDS:
                state = link.latest_state()
                phase = state.phase.value if state is not None else "no link"
                accepted, refused = link.accepted_count - accepted_before, link.refused_count - refused_before
                notes = [service.last_problem] if service.last_problem else []
                if refused and link.last_reply is not None and not link.last_reply.accepted:
                    notes.append(f"Jetson refused: {link.last_reply.reason}")
                if link.last_error != reported_error:  # the link keeps only its latest error: report each once
                    notes.append(link.last_error)
                    reported_error = link.last_error
                summary = f"[{phase}] accepted {accepted / STATUS_EVERY_SECONDS:.0f}/s, refused {refused}"
                if ages_at_send:
                    summary += (
                        f", frame age at send {np.median(ages_at_send) * 1000:.0f} ms median "
                        f"{max(ages_at_send) * 1000:.0f} ms max"
                    )
                if person_answers:
                    summary += f", person in {sum(person_answers)}/{len(person_answers)}"
                ages_at_send.clear()
                person_answers.clear()
                print(summary + "".join(f"; {note}" for note in notes), flush=True)
                last_status, accepted_before, refused_before = (
                    time.monotonic(),
                    link.accepted_count,
                    link.refused_count,
                )
            if args.save_gift_reference is not None and service.reference_saved:
                print("done: rerun with --gift-reference", args.save_gift_reference)
                return
    except KeyboardInterrupt:
        print("stopped")
    finally:
        preview.close()
        trigger.close()
        hand_detector.close()
        link.close()
