"""The PC's side of the hand handover: the wrist camera, the detectors and every position calculation.

Run it on the PC while the Jetson runs ``hand-handover --hardware.enabled --perception pc``:

    python runner.py perception --jetson 192.168.50.2 --calibration wrist_camera.yml --camera-source 0 \\
        --roi 0.2 0 0.8 1

For each camera frame it asks the Jetson which phase the task is in, runs only what that phase needs, and publishes
the answer (``link/protocol.py``):

- ``wait_for_person`` / ``check_person``: is a person in the region of interest (YOLO or HOG, ``--roi``), and is
  that person holding a hand out (``perception/hand_pose.py``);
- ``find_gifts``: where the gifts are, nearest the gripper first (``perception/gift_finder.py``: box-shaped edge
  outlines on the table);
- ``find_hand`` / ``follow_hand``: where the open palm is (``perception/hand_tracker.py``, MediaPipe), or, with
  ``--oak.extrinsics``, where the mounted OAK stereo camera sees the palm in front of this arm (``perception/oak_hands.py``).

Positions need the camera's pose at the moment the frame was taken: the frame's arrival time, minus the camera's
measured latency, is turned into Jetson time with the link's clock offset; the arm's joints at that time are
interpolated from the states the link polls, and forward kinematics on the same model as the Jetson's gives the tool
pose. The calibration file supplies the rest (``perception/camera_model.py``).
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, List, Literal, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
import tyro
from link.protocol import DEFAULT_PORT, GiftSighting, HandSighting, PerceptionMessage, Phase, StateMessage

from perception.camera_model import WristCamera, WristCameraCalibration
from perception.gift_finder import GiftFinder, GiftFinderConfig, combine_searches
from perception.hand_pose import HandPoseConfig
from perception.hand_tracker import INDEX_KNUCKLE, LITTLE_KNUCKLE, HandLandmarks, HandTracker, HandTrackerConfig
from perception.oak_hands import OakHandsConfig
from perception.person_trigger import PREVIEW_WINDOW, PersonView

STATUS_EVERY_SECONDS = 2.0
GIFT_SEARCH_SETTLE_SECONDS = 0.5
"""Frames this soon after the Jetson enters find_gifts are not searched: the camera is still shaking (hand-handover's
--settle-seconds default)."""
GIFT_SEARCH_FRAMES = 5
"""The gifts sent are those found in at least half of this many frames. A search takes about 0.2 s on the PC, so this
answers in about a second, well inside the Jetson's wait (``--find-gifts-timeout-seconds``, 5 s)."""
GIFT_SEARCH_SHOWN_SECONDS = 5.0
"""The preview keeps the last gift search on screen this long after it: the Jetson leaves the phase at its first
answer."""
DEFAULT_YOLO_MODEL = Path(__file__).resolve().parent / "models" / "yolov8n_int8_openvino_model"
"""``yolo export model=yolov8n.pt format=openvino int8=True``: on the right wrist camera, 16 ms a frame on 4 cores against
30 ms on 8 for the PyTorch weights, with every person frame scoring the same or higher."""
JETSON_SILENCE_SECONDS = 2.0
"""The Jetson counts as gone after this long without an answer: frames are not processed and the preview closes."""


@dataclass
class PerceptionArgs:
    jetson: str = "192.168.50.2"
    """The Jetson's address on the robot link."""
    port: int = DEFAULT_PORT
    calibration: Path = Path("wrist_camera.yml")
    """The wrist camera's calibration (intrinsics, camera-in-tool pose, latency); check it with ``contracts.py
    validate-calibration``."""
    camera_source: str = "0"
    """Device index, ``/dev/...``, ``usb-serial:<serial>`` (the camera wherever it is plugged in), an ``http://...jpg``
    snapshot URL or a ``udp://`` / ``rtsp://`` stream. A ``/dev`` camera is read at the calibrated image size through
    ffmpeg, as H.264 when the camera offers it."""
    camera_frame_rate: float = 30.0
    """Frames processed a second, at most; frames beyond it are dropped before they are converted or detected. The
    Trinet wrist cameras always send 30, so the default takes every one; 20 saves about a fifth of the CPU."""
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Must match the Jetson's: forward kinematics runs on the same model."""
    detector: Literal["hog", "yolo"] = "yolo"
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
    gifts: GiftFinderConfig = field(default_factory=GiftFinderConfig)
    hands: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    hand_pose: HandPoseConfig = field(default_factory=HandPoseConfig)
    oak: OakHandsConfig = field(default_factory=OakHandsConfig)
    """The mounted OAK stereo camera, for the receiver's palm while the gift hides it from the wrist camera
    (``hand-handover --delivery near-hand``); off unless ``--oak.extrinsics`` is set."""
    preview: bool = False
    """Show the person detector's boxes, the region of interest and the person's arm keypoints in a window (needs a
    display)."""


@dataclass
class GiftSearch:
    image_bgr: np.ndarray
    gifts: List[GiftSighting]
    candidate_outlines: List[np.ndarray]
    tool_pose: np.ndarray
    searched_at: float
    """``time.monotonic()``."""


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


class PerceptionService:
    """Turns one camera frame into one ``PerceptionMessage`` (or None). Holds no camera or socket, so tests drive it
    with synthetic frames and a fake link."""

    def __init__(
        self,
        link: LinkView,
        forward_kinematics: Callable[[np.ndarray], np.ndarray],
        latency_seconds: float,
        look_at_person: Callable[[np.ndarray], PersonView],
        gift_finder: GiftFinder,
        hand_detector: Optional[HandDetector],
        hand_tracker: HandTracker,
        mounted_camera_hand: Optional[Callable[[], Optional[Tuple[HandSighting, float]]]] = None,
    ) -> None:
        self._link, self._forward_kinematics, self._latency_seconds = link, forward_kinematics, latency_seconds
        self._look_at_person, self._gift_finder = look_at_person, gift_finder
        self._hand_detector, self._hand_tracker = hand_detector, hand_tracker
        self._mounted_camera_hand = mounted_camera_hand
        """Set: the hand comes from a mounted camera, as the latest sighting and its frame's PC time."""
        self.last_gift_search: Optional[GiftSearch] = None
        """The latest gift search, for the preview."""
        self._sequence = int(time.time() * 1000)  # past any number a previous run sent, so a restart is not refused
        self._phase: Optional[Phase] = None
        self._phase_started_jetson_time = 0.0
        self._gift_searches: List[List[GiftSighting]] = []
        self._last_hand_timestamp_milliseconds = -1
        self.last_problem: Optional[str] = None

    def handle_frame(self, image_bgr: np.ndarray, arrival_pc_time: float) -> Optional[PerceptionMessage]:
        state = self._link.latest_state()
        frame_time = self._link.to_jetson_time(arrival_pc_time - self._latency_seconds)
        if state is None or frame_time is None:
            return self._problem("no state from the Jetson yet")
        joint_positions = self._link.joints_at(frame_time)
        if joint_positions is None:
            return self._problem("no arm reading at the frame's time (link lagging, or latency set wrong)")
        tool_pose = self._forward_kinematics(joint_positions)
        phase = state.phase
        if phase != self._phase:
            if phase in (Phase.FIND_HAND, Phase.WAIT_FOR_PERSON):
                self._hand_tracker.reset()  # a new person, or a new look for the hand: old sightings do not apply
            self._phase = phase
            self._phase_started_jetson_time = state.jetson_time_seconds
            self._gift_searches = []
        if phase == Phase.IDLE:
            return None

        fields: dict = {}
        if phase in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):
            view = self._look_at_person(image_bgr)
            fields["person_in_roi"], fields["hand_held_out"] = view.person_present, view.hand_held_out
        elif phase == Phase.FIND_GIFTS:
            if frame_time >= self._phase_started_jetson_time + GIFT_SEARCH_SETTLE_SECONDS:
                gifts, outlines = self._gift_finder.find_with_outlines(image_bgr, tool_pose)
                self._gift_searches = (self._gift_searches + [gifts])[-GIFT_SEARCH_FRAMES:]
                if len(self._gift_searches) == GIFT_SEARCH_FRAMES:
                    fields["gifts"] = combine_searches(self._gift_searches, tool_pose[:3, 3])
                self.last_gift_search = GiftSearch(
                    image_bgr, fields.get("gifts", gifts), outlines, tool_pose, time.monotonic()
                )
        elif self._mounted_camera_hand is not None:
            stamped_hand = self._mounted_camera_hand()
            hand_frame_time = None if stamped_hand is None else self._link.to_jetson_time(stamped_hand[1])
            if stamped_hand is None or hand_frame_time is None:
                return self._problem("no hand in front of this arm")
            fields["hand"], frame_time = stamped_hand[0], hand_frame_time
        else:
            hand = self._find_hand(image_bgr, tool_pose, frame_time, arrival_pc_time)
            if hand is not None:
                fields["hand"] = hand
        self._sequence += 1
        self.last_problem = None
        return PerceptionMessage(sequence=self._sequence, phase=phase, frame_time_jetson_seconds=frame_time, **fields)

    def _problem(self, reason: str) -> None:
        self.last_problem = reason

    def _find_hand(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float, arrival_pc_time: float
    ) -> Optional[HandSighting]:
        if self._hand_detector is None:
            return self._problem("no hand detector")
        timestamp = max(int(arrival_pc_time * 1000), self._last_hand_timestamp_milliseconds + 1)  # must increase
        self._last_hand_timestamp_milliseconds = timestamp
        landmarks = choose_hand(self._hand_detector.detect(image_bgr, timestamp))
        return self._hand_tracker.update(landmarks, tool_pose, frame_time)


def draw_gift_search(search: GiftSearch, gift_finder: GiftFinder) -> np.ndarray:
    """The search's frame, half size, with every candidate area (orange), the pick region and the gifts drawn."""
    frame = search.image_bgr.copy()
    cv2.drawContours(frame, search.candidate_outlines, -1, (0, 165, 255), 3)
    gift_finder.draw(frame, search.gifts, search.tool_pose)
    text = f"find_gifts: {len(search.gifts)} found (orange: candidate areas)"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
    return cv2.resize(frame, None, fx=0.5, fy=0.5)


def run(args: Annotated[PerceptionArgs, tyro.conf.arg(name="")]) -> None:
    from core.arm_profile import get_arm_profile
    from core.planning import IKPlanner, PlannerConfig
    from link.perception_client import JetsonLink

    from i2rt.robots.utils import GripperType
    from perception.person_trigger import CameraPersonTrigger
    from perception.roi import parse_roi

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
    hand_detector = None
    try:
        from perception.hand_tracker import MediaPipeHands

        hand_detector = MediaPipeHands(str(args.hand_model))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"cannot start the hand detector ({args.hand_model}): {error}") from None
    hand_pose_detector = None
    if args.hand_pose.enabled:
        try:
            from perception.hand_pose import HandPoseDetector

            hand_pose_detector = HandPoseDetector(args.hand_pose)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"cannot start the hand pose detector ({args.hand_pose.model}): {error}") from None

    oak_hands = None
    if args.oak.extrinsics is not None:
        try:
            import depthai  # noqa: F401

            from perception.oak_hands import OakHands

            oak_hands = OakHands(args.oak, args.hand_model)
        except (ImportError, OSError, KeyError, ValueError) as error:
            raise SystemExit(f"cannot start the OAK hand source ({args.oak.extrinsics}): {error}") from None
        oak_hands.start()

    source = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
    frame_size = (calibration.image_width, calibration.image_height)
    trigger = CameraPersonTrigger(
        source,
        detector=args.detector,
        min_box_height_fraction=args.min_person_height_fraction,
        yolo_model=args.yolo_model,
        yolo_confidence=args.yolo_confidence,
        yolo_device=args.yolo_device,
        preview=args.preview,
        frame_size=frame_size,
        max_frame_rate=args.camera_frame_rate,
        roi=args.roi,
        roi_min_overlap=args.roi_min_overlap,
        hand_pose=hand_pose_detector,
    )
    link = JetsonLink(args.jetson, port=args.port)
    service = PerceptionService(
        link,
        planner.fk,
        calibration.latency_seconds,
        trigger.look,
        gift_finder,
        hand_detector,
        HandTracker(camera, args.hands),
        oak_hands.latest if oak_hands is not None else None,
    )
    print(f"connecting to the Jetson at {args.jetson}:{args.port} ...", flush=True)
    preview_is_open = False
    drawn_search: Optional[GiftSearch] = None
    drawn_frame = np.zeros((1, 1, 3), np.uint8)
    ages_at_send: List[float] = []
    person_answers: List[bool] = []
    hand_held_out_answers: List[bool] = []
    gift_counts: List[int] = []
    last_status, accepted_before, refused_before, reported_error = time.monotonic(), 0, 0, ""
    try:
        while True:
            stamped = trigger.next_stamped_frame()
            if stamped is None:
                continue
            image_bgr, arrival_pc_time = stamped
            if (image_bgr.shape[1], image_bgr.shape[0]) != frame_size:
                raise SystemExit(
                    f"the camera gives {image_bgr.shape[1]}x{image_bgr.shape[0]} frames but the calibration is for "
                    f"{frame_size[0]}x{frame_size[1]}: recalibrate, or set the camera to the calibrated size"
                )
            if link.is_connected(JETSON_SILENCE_SECONDS):
                message = service.handle_frame(image_bgr, arrival_pc_time)
                if message is not None:
                    link.publish(message)
                    sent_jetson_time = link.to_jetson_time(time.monotonic())
                    if sent_jetson_time is not None:
                        ages_at_send.append(sent_jetson_time - message.frame_time_jetson_seconds)
                    if message.person_in_roi is not None:
                        person_answers.append(message.person_in_roi)
                    if message.hand_held_out is not None:
                        hand_held_out_answers.append(message.hand_held_out)
                    if message.gifts is not None:
                        gift_counts.append(len(message.gifts))
                if args.preview:
                    state = link.latest_state()
                    phase = state.phase if state is not None else None
                    search = service.last_gift_search
                    if search is not None and time.monotonic() - search.searched_at < GIFT_SEARCH_SHOWN_SECONDS:
                        if search is not drawn_search:
                            drawn_search, drawn_frame = search, draw_gift_search(search, gift_finder)
                        cv2.imshow(PREVIEW_WINDOW, drawn_frame)
                        cv2.waitKey(1)
                    elif phase not in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):  # these draw the boxes themselves
                        trigger.person_in_frame(image_bgr, label=phase.value if phase else "no link")
                    preview_is_open = True
            elif preview_is_open:  # no Jetson, so nothing is being watched for: close the window
                cv2.destroyAllWindows()
                preview_is_open = False
            if time.monotonic() - last_status >= STATUS_EVERY_SECONDS:
                state = link.latest_state()
                phase = state.phase.value if state is not None else "no link"
                accepted, refused = link.accepted_count - accepted_before, link.refused_count - refused_before
                notes = [service.last_problem] if service.last_problem else []
                if oak_hands is not None and oak_hands.problem:
                    notes.append(oak_hands.problem)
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
                if hand_held_out_answers:
                    summary += f", hand held out in {sum(hand_held_out_answers)}/{len(hand_held_out_answers)}"
                if gift_counts:
                    summary += f", gifts found {min(gift_counts)}-{max(gift_counts)}"
                gift_counts.clear()
                ages_at_send.clear()
                person_answers.clear()
                hand_held_out_answers.clear()
                print(summary + "".join(f"; {note}" for note in notes), flush=True)
                last_status, accepted_before, refused_before = (
                    time.monotonic(),
                    link.accepted_count,
                    link.refused_count,
                )
    except KeyboardInterrupt:
        print("stopped")
    finally:
        trigger.close()
        if oak_hands is not None:
            oak_hands.stop()
        hand_detector.close()
        if hand_pose_detector is not None:
            hand_pose_detector.close()
        link.close()
