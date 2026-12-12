"""The PC's side of the hand handover: the wrist camera, the detectors and every position calculation.

Run it on the PC while the Jetson runs ``hand-handover --hardware.enabled --perception pc``:

    python runner.py perception --jetson 192.168.50.2 --calibration wrist_camera.yml --camera-source 0 \\
        --gift-reference empty_table.npz --roi 0.2 0 0.8 1

For each camera frame it asks the Jetson which phase the task is in, runs only what that phase needs, and publishes
the answer (``link/protocol.py``):

- ``wait_for_person`` / ``check_person``: is a person in the region of interest (YOLO or HOG, ``--roi``), and is
  that person holding a hand out (``perception/hand_pose.py``);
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, List, Literal, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
import tyro
from link.protocol import DEFAULT_PORT, HandSighting, PerceptionMessage, Phase, StateMessage

from perception.camera_model import WristCamera, WristCameraCalibration
from perception.gift_finder import GiftFinder, GiftFinderConfig
from perception.hand_pose import HandPoseConfig
from perception.hand_tracker import INDEX_KNUCKLE, LITTLE_KNUCKLE, HandLandmarks, HandTracker, HandTrackerConfig
from perception.person_trigger import PersonView

REFERENCE_SETTLE_SECONDS = 1.0
STATUS_EVERY_SECONDS = 2.0
DEFAULT_YOLO_MODEL = Path(__file__).resolve().parent / "models" / "yolov8n_int8_openvino_model"
"""``yolo export model=yolov8n.pt format=openvino int8=True``: on the right wrist camera, 16 ms a frame on 4 cores against
30 ms on 8 for the PyTorch weights, with every person frame scoring the same or higher."""
JETSON_SILENCE_SECONDS = 2.0
"""The Jetson counts as gone after this long without an answer: frames are not processed and the preview closes."""


def default_gift_finder_config() -> GiftFinderConfig:
    """The pick region around hand-handover's default observe pose (``--task.pick-radius 0.30
    --task.pick-bearing-deg -90``, so x = 0, y = -0.30). Move both together."""
    return GiftFinderConfig(pick_region_min=(-0.10, -0.42), pick_region_max=(0.10, -0.18))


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
    gift_reference: Optional[Path] = None
    """Photo of the empty pick region from the observe pose (made with --save-gift-reference). Without it no gift is
    ever reported."""
    save_gift_reference: Optional[Path] = None
    """Save the next observe-pose frame as the empty-table photo, here. Clear the table first."""
    gifts: GiftFinderConfig = field(default_factory=default_gift_finder_config)
    hands: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    hand_pose: HandPoseConfig = field(default_factory=HandPoseConfig)
    preview: bool = False
    """Show the person detector's boxes, the region of interest and the person's arm keypoints in a window (needs a
    display)."""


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


def save_gift_reference(path: Path, image_bgr: np.ndarray, tool_pose: np.ndarray) -> None:
    np.savez_compressed(path, image_bgr=image_bgr, tool_pose=tool_pose)


def load_gift_reference(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path) as reference:
        return reference["image_bgr"], reference["tool_pose"]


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
        reference_path: Optional[Path] = None,
    ) -> None:
        self._link, self._forward_kinematics, self._latency_seconds = link, forward_kinematics, latency_seconds
        self._look_at_person, self._gift_finder = look_at_person, gift_finder
        self._hand_detector, self._hand_tracker = hand_detector, hand_tracker
        self._reference_path = reference_path
        self.reference_saved = False
        self._sequence = int(time.time() * 1000)  # past any number a previous run sent, so a restart is not refused
        self._phase: Optional[Phase] = None
        self._phase_entered_jetson_time = 0.0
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
            self._phase, self._phase_entered_jetson_time = phase, state.jetson_time_seconds
        if phase == Phase.IDLE:
            return None

        fields: dict = {}
        if phase in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):
            view = self._look_at_person(image_bgr)
            fields["person_in_roi"], fields["hand_held_out"] = view.person_present, view.hand_held_out
        elif phase == Phase.FIND_GIFTS:
            gifts = self._find_gifts(image_bgr, tool_pose, frame_time)
            if gifts is None:
                return None
            fields["gifts"] = gifts
        else:
            hand = self._find_hand(image_bgr, tool_pose, frame_time, arrival_pc_time)
            if hand is not None:
                fields["hand"] = hand
        self._sequence += 1
        self.last_problem = None
        return PerceptionMessage(sequence=self._sequence, phase=phase, frame_time_jetson_seconds=frame_time, **fields)

    def _problem(self, reason: str) -> None:
        self.last_problem = reason

    def _find_gifts(self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float) -> Optional[list]:
        if self._reference_path is not None:
            if frame_time - self._phase_entered_jetson_time < REFERENCE_SETTLE_SECONDS:
                return None
            if not self.reference_saved:
                save_gift_reference(self._reference_path, image_bgr, tool_pose)
                self._gift_finder.set_reference(image_bgr, tool_pose)
                self.reference_saved = True
                print(f"saved the empty-table photo to {self._reference_path}")
            return []
        try:
            return self._gift_finder.find(image_bgr, tool_pose)
        except ValueError as error:
            return self._problem(f"gift finder: {error}")

    def _find_hand(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray, frame_time: float, arrival_pc_time: float
    ) -> Optional[HandSighting]:
        if self._hand_detector is None:
            return self._problem("no hand detector")
        timestamp = max(int(arrival_pc_time * 1000), self._last_hand_timestamp_milliseconds + 1)  # must increase
        self._last_hand_timestamp_milliseconds = timestamp
        landmarks = choose_hand(self._hand_detector.detect(image_bgr, timestamp))
        return self._hand_tracker.update(landmarks, tool_pose, frame_time)


def run(args: Annotated[PerceptionArgs, tyro.conf.arg(name="")]) -> None:
    from core.arm_profile import get_arm_profile
    from core.planning import IKPlanner, PlannerConfig
    from link.perception_client import JetsonLink

    from i2rt.robots.utils import GripperType
    from perception.person_trigger import CameraPersonTrigger
    from perception.roi import parse_roi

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
        gift_finder.set_reference(*load_gift_reference(args.gift_reference))
    elif args.save_gift_reference is None:
        print("WARNING: no --gift-reference: no gift will ever be reported")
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
        reference_path=args.save_gift_reference,
    )
    print(f"connecting to the Jetson at {args.jetson}:{args.port} ...", flush=True)
    preview_is_open = False
    ages_at_send: List[float] = []
    person_answers: List[bool] = []
    hand_held_out_answers: List[bool] = []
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
                if args.preview:
                    state = link.latest_state()
                    phase = state.phase if state is not None else None
                    if phase not in (Phase.WAIT_FOR_PERSON, Phase.CHECK_PERSON):  # these draw the boxes themselves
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
                ages_at_send.clear()
                person_answers.clear()
                hand_held_out_answers.clear()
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
        trigger.close()
        hand_detector.close()
        if hand_pose_detector is not None:
            hand_pose_detector.close()
        link.close()
