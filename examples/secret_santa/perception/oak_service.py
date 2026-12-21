"""The OAK service: one process owns the mounted OAK stereo camera and tells each arm's perception process who is at
that arm, whether they hold a hand out, and where their palm is. Run it on the PC before the perception processes:

    python runner.py oak --extrinsics oak.json --rig calibration/rig_20261104/rig.json --hand-model hand_landmarker.task

and start each arm's perception with ``--oak.service localhost:11490 --oak.arm left`` (or ``right``).

For every colour frame (CAM_A, with the stereo depth aligned to it):

- **people**: YOLO finds every person; each is placed by the depth of the middle of their box, belongs to the arm on
  the half of the image their head is in, and counts at it while ahead of it and within ``--max-person-distance-metres`` of its base
  (``perception/oak_geometry.py``). Static things at the table (other robots, a laptop) are not people to YOLO.
- **held-out hand**: MediaPipe's pose landmarker on that person's box finds their wrists (one landmarker per arm, since
  it tracks from frame to frame); a wrist the OAK's depth puts ``--min-wrist-height-above-table`` above the table and
  ``--min-wrist-ahead-of-person`` nearer the arm than the person's body, for ``--min-held-out-seconds``, is a hand
  held out. Not the wrist camera's forward-reach rule: from the OAK, a seated person's hands on the table, crossed
  arms or in their lap reach as far forward as a held-out hand.
- **palms**: MediaPipe's hand landmarker; for each arm, the palm in front of it nearest its base.

Needs ``pip install depthai`` (v3), imported only when the camera starts.
"""

import dataclasses
import json
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Dict, List, Optional, Tuple

import cv2
import numpy as np
import portal
import tyro
from ultralytics import YOLO

from perception.hand_pose import HandPose, HandPoseConfig, HandPoseDetector, draw_hand_pose
from perception.hand_tracker import MediaPipeHands
from perception.oak_geometry import (
    ARMS,
    Arm,
    ColourLens,
    PalmAtArm,
    PalmTracker,
    PersonAtArm,
    PersonInCamera,
    RaisedHandTimer,
    WristReach,
    bases_from_oak,
    other_arm,
    people_at_arms,
    person_in_camera,
    wrist_reaches,
)
from perception.oak_link import DEFAULT_OAK_PORT, OakArmView
from perception.perception_service import DEFAULT_YOLO_MODEL

QUEUE_POLL_SECONDS = 0.002
"""The frame queue is polled, not waited on: a blocking depthai call holds off Ctrl-C."""
USB3_FRAMES_PER_SECOND = 30.0
USB2_FRAMES_PER_SECOND = 7.0
"""On USB 2 the colour and depth at 1280x720 get through at about 8 frames/s: any faster and frames queue on the OAK
(measured: 7 frames/s arrive 0.16 s after capture, 10 frames/s about 0.95 s)."""
SYNC_THRESHOLD_MILLISECONDS = 20
"""Colour and depth are paired on the OAK when captured within this of each other (a frame is 33 ms at 30 frames/s)."""
PERSON_REQUEST_SECONDS = 1.0
"""An arm whose perception has not said within this whether it needs people (or that has no perception) is not
running and does not count. With no arm counting, YOLO and the pose detector run, as for the preview on its own."""
REOPEN_SECONDS = 3.0
"""After the OAK drops off USB, wait this long before opening it again (it re-enumerates in about a second)."""
PREVIEW_WINDOW = "OAK service"
PREVIEW_SCALE = 0.5
STATUS_EVERY_SECONDS = 2.0
ARM_COLOURS: Dict[Arm, Tuple[int, int, int]] = {"left": (0, 255, 0), "right": (255, 200, 0)}
NOT_COUNTED_COLOUR = (128, 128, 128)


@dataclass
class OakServiceArgs:
    extrinsics: Path
    """JSON whose ``base_from_oak`` is the OAK colour camera's pose in one arm's base frame (``calibrate-oak``)."""
    extrinsics_arm: Arm = "left"
    """Which arm's base frame ``--extrinsics`` is in; the other arm's comes from the rig file."""
    rig: Path = Path("calibration/rig_20261104/rig.json")
    hand_model: Path = Path("hand_landmarker.task")
    """MediaPipe's hand landmarker model file (see the README for the download)."""
    yolo_model: str = str(DEFAULT_YOLO_MODEL)
    yolo_confidence: float = 0.4
    """On the rig 0.85 found both people seated at the table in 108 of 481 frames and 0.4 in 478, with no other box."""
    yolo_device: str = "cpu"
    max_person_distance_metres: float = 1.45
    """A person counts at an arm within this distance of its base, as the OAK measures it. With the first, rough OAK
    calibration a person standing at the far table edge measured 1.25-1.4 m."""
    hand_pose: HandPoseConfig = field(default_factory=HandPoseConfig)
    table_z: float = 0.0
    min_wrist_height_above_table: float = 0.20
    """A wrist this high above the table is raised. On the rig a hand held out to receive was 0.26-0.30 m up (median),
    and hands on the table, crossed or in the lap were at most 0.09 m (90% of frames), with single frames to 0.22 m."""
    min_wrist_ahead_of_person: float = 0.40
    """A raised wrist must also be this much nearer the arm's base than the person's body, metres: standing, crossed arms
    and a phone held at the chest are as high as a held-out hand but within 0.02 m of the body, where a hand reached
    toward the arm was 0.46-0.59 m ahead (median). A hand raised to touch the chest comes 0.31-0.38 m ahead, hence 0.40.
    A hand held at the chest or out to the side does not count."""
    min_held_out_seconds: float = 0.3
    """A wrist must stay raised this long to count as a hand held out."""
    min_palm_height_above_table: float = 0.05
    """A palm lower than this above the table is resting on it, not held out."""
    stillness_radius_metres: float = 0.015
    """A palm counts as still while it stays within this distance of where it settled."""
    width: int = 1280
    height: int = 720
    frames_per_second: Optional[float] = None
    """The OAK's frame rate; by default 30 on USB 3 and 7 on USB 2, where faster frames queue up on the camera."""
    port: int = DEFAULT_OAK_PORT
    preview: bool = False
    save_frames: Optional[Path] = None
    """Save every processed frame here, for analysis: ``<n>_colour.jpg``, ``<n>_depth.png`` (millimetres, 16 bit) and
    a line in ``frames.jsonl`` with every person's box and position and each arm's verdict."""


@dataclass
class _Frame:
    """One processed frame, for the preview."""

    image_bgr: np.ndarray
    people: List[Tuple[Tuple[int, int, int, int], Optional[PersonInCamera]]]
    """Every person's box and place in the OAK's frame (None without depth)."""
    at_arms: Dict[Arm, Optional[PersonAtArm]]
    poses: Dict[Arm, Optional[HandPose]]
    wrist_reaches: Dict[Arm, Dict[str, Optional[WristReach]]]
    palms: Dict[Arm, Optional[PalmAtArm]]
    views: Dict[Arm, Optional[OakArmView]]


class OakService:
    def __init__(self, args: OakServiceArgs) -> None:
        self._args = args
        base_from_oak = np.array(json.loads(args.extrinsics.read_text())["base_from_oak"])
        self._bases = bases_from_oak(base_from_oak, args.extrinsics_arm, args.rig)
        self._yolo = YOLO(args.yolo_model)
        self._poses = {arm: HandPoseDetector(args.hand_pose) for arm in ARMS}
        self._hands = MediaPipeHands(str(args.hand_model), max_hands=4)
        self._raised_hands = {arm: RaisedHandTimer(args.min_held_out_seconds) for arm in ARMS}
        self._palm_trackers = {
            arm: PalmTracker(
                self._bases[arm],
                (self._bases[arm] @ np.linalg.inv(self._bases[other_arm(arm)]))[:2, 3],  # the other base, here
                args.table_z,
                args.min_palm_height_above_table,
                args.stillness_radius_metres,
            )
            for arm in ARMS
        }
        self._lock = threading.Lock()
        self._views: Dict[Arm, Optional[OakArmView]] = {arm: None for arm in ARMS}
        self._frame: Optional[_Frame] = None
        self.problem: Optional[str] = None
        self.frame_count = 0
        self.frame_ages_seconds: List[float] = []
        self._last_timestamp_milliseconds = -1
        self._stop_requested = False
        self._saver = ThreadPoolExecutor(max_workers=2) if args.save_frames is not None else None
        self._saved_count = 0
        if args.save_frames is not None:
            args.save_frames.mkdir(parents=True, exist_ok=True)
        self._server = portal.Server(args.port, name="oak-service")
        self._person_requests: Dict[Arm, Tuple[bool, float]] = {}
        """Per arm, whether its perception last said it needs people, and when (``time.monotonic()``)."""
        self._server.bind("arm_view", self._arm_view)
        self._server.start(block=False)

    def _arm_view(self, arm: str, wants_people: bool = True) -> str:
        with self._lock:
            self._person_requests[arm] = (wants_people, time.monotonic())  # type: ignore[index]
            view = self._views.get(arm)  # type: ignore[call-overload]
        if view is None:
            view = OakArmView(
                frame_pc_time=0.0,
                person_present=False,
                hand_held_out=False,
                problem=self.problem or "no OAK frame yet",
            )
        return view.model_dump_json()

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        """Stream until ``request_stop``, reopening the OAK whenever it drops off USB."""
        while not self._stop_requested:
            try:
                self._stream()
            except Exception as error:  # depthai raises its own exception types when the device goes away
                if self._stop_requested:
                    break
                self.problem = f"OAK dropped ({type(error).__name__}: {error}); reopening in {REOPEN_SECONDS:.0f} s"
                print(self.problem, flush=True)
                with self._lock:
                    self._views = {arm: None for arm in ARMS}
                time.sleep(REOPEN_SECONDS)

    def close(self) -> None:
        """Stop serving and release the models; call once ``run`` has returned."""
        self._server.close()
        if self._saver is not None:
            self._saver.shutdown(wait=True)
        for pose in self._poses.values():
            pose.close()
        self._hands.close()
        cv2.destroyAllWindows()

    def _stream(self) -> None:
        import depthai

        args = self._args
        with depthai.Pipeline() as pipeline:
            device = pipeline.getDefaultDevice()
            on_usb3 = device.getUsbSpeed() in (depthai.UsbSpeed.SUPER, depthai.UsbSpeed.SUPER_PLUS)
            frames_per_second = args.frames_per_second or (
                USB3_FRAMES_PER_SECOND if on_usb3 else USB2_FRAMES_PER_SECOND
            )
            if not on_usb3:
                print(
                    f"the OAK is on USB 2 ({device.getUsbSpeed().name}): streaming {frames_per_second:.0f} frames/s; "
                    "plug it into a USB 3 port with a USB 3 cable for 30",
                    flush=True,
                )
            colour = pipeline.create(depthai.node.Camera).build(depthai.CameraBoardSocket.CAM_A)
            colour_output = colour.requestOutput(
                (args.width, args.height), depthai.ImgFrame.Type.BGR888i, fps=frames_per_second
            )
            stereo = pipeline.create(depthai.node.StereoDepth).build(autoCreateCameras=True, fps=frames_per_second)
            stereo.setDepthAlign(depthai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(args.width, args.height)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(True)
            sync = pipeline.create(depthai.node.Sync)
            sync.setSyncThreshold(timedelta(milliseconds=SYNC_THRESHOLD_MILLISECONDS))
            colour_output.link(sync.inputs["colour"])
            stereo.depth.link(sync.inputs["depth"])
            frame_queue = sync.out.createOutputQueue(maxSize=1, blocking=False)
            factory = device.readCalibration()
            lens = ColourLens(
                np.array(factory.getCameraIntrinsics(depthai.CameraBoardSocket.CAM_A, args.width, args.height)),
                np.array(factory.getDistortionCoefficients(depthai.CameraBoardSocket.CAM_A)),
            )
            pipeline.start()
            self.problem = None
            last_status = time.monotonic()
            while pipeline.isRunning() and not self._stop_requested:
                frames = frame_queue.tryGet()
                if frames is None:
                    time.sleep(QUEUE_POLL_SECONDS)
                    continue
                while (newer := frame_queue.tryGet()) is not None:
                    frames = newer
                colour_message = frames["colour"]
                captured_pc_time = (
                    colour_message.getTimestamp().total_seconds()
                )  # host-synced, time.monotonic()'s clock
                self._process(colour_message.getCvFrame(), frames["depth"].getFrame(), lens, captured_pc_time)
                self.frame_ages_seconds.append(time.monotonic() - captured_pc_time)
                if self._args.preview:
                    self._show()
                now = time.monotonic()
                if now - last_status >= STATUS_EVERY_SECONDS:
                    self._print_status(now - last_status)
                    last_status = now

    def _process(
        self, image_bgr: np.ndarray, depth_millimetres: np.ndarray, lens: ColourLens, frame_pc_time: float
    ) -> None:
        self._last_timestamp_milliseconds = max(int(frame_pc_time * 1000), self._last_timestamp_milliseconds + 1)
        timestamp = self._last_timestamp_milliseconds  # MediaPipe's video mode needs increasing timestamps
        boxes = []
        if self._people_wanted():
            result = self._yolo.predict(
                image_bgr, classes=[0], conf=self._args.yolo_confidence, device=self._args.yolo_device, verbose=False
            )[0]
            boxes = [tuple(int(value) for value in box) for box in result.boxes.xyxy.cpu().numpy()]
        people = [(box, person_in_camera(box, depth_millimetres, lens)) for box in boxes]
        at_arms = people_at_arms(people, image_bgr.shape[1], self._bases, self._args.max_person_distance_metres)
        hands = self._hands.detect(image_bgr, timestamp)
        poses: Dict[Arm, Optional[HandPose]] = {}
        wrist_reaches_at_arms: Dict[Arm, Dict[str, Optional[WristReach]]] = {}
        palms: Dict[Arm, Optional[PalmAtArm]] = {}
        views: Dict[Arm, Optional[OakArmView]] = {}
        for arm in ARMS:
            person = at_arms[arm]
            poses[arm] = (
                None if person is None else self._poses[arm].look(image_bgr, people[person.index][0], timestamp)
            )  # type: ignore[arg-type]
            pose = poses[arm]
            wrist_reaches_at_arms[arm] = (
                {}
                if pose is None or person is None
                else wrist_reaches(
                    pose.keypoints,
                    depth_millimetres,
                    lens,
                    self._bases[arm],
                    self._args.table_z,
                    person.position_in_base,
                    self._args.hand_pose.min_visibility,
                )
            )
            raised = any(
                reach is not None
                and reach.height_above_table_metres >= self._args.min_wrist_height_above_table
                and reach.ahead_of_person_metres >= self._args.min_wrist_ahead_of_person
                for reach in wrist_reaches_at_arms[arm].values()
            )
            hand_held_out = self._raised_hands[arm].update(raised, frame_pc_time)
            palms[arm] = self._palm_trackers[arm].update(hands, depth_millimetres, lens, frame_pc_time)
            views[arm] = OakArmView(
                frame_pc_time=frame_pc_time,
                person_present=person is not None,
                hand_held_out=hand_held_out,
                person_distance_metres=None if person is None else person.distance_metres,
                palm=None if palms[arm] is None else palms[arm].sighting,  # type: ignore[union-attr]
            )
        with self._lock:
            self._views = views
            self._frame = _Frame(image_bgr, people, at_arms, poses, wrist_reaches_at_arms, palms, views)
        self.frame_count += 1
        if self._saver is not None:
            self._save(image_bgr, depth_millimetres, frame_pc_time, people, at_arms, wrist_reaches_at_arms, views)

    def _people_wanted(self) -> bool:
        """Whether any arm needs to know who is at it: no arm does while it searches for gifts, carries one or looks for
        the receiver's palm, and then only the hand landmarker runs. An arm whose perception is not polling does not
        count; with none polling (the preview on its own) people are wanted."""
        now = time.monotonic()
        with self._lock:
            polling = [
                wants_people
                for wants_people, requested_at in self._person_requests.values()
                if now - requested_at <= PERSON_REQUEST_SECONDS
            ]
        return not polling or any(polling)

    def _save(
        self,
        image_bgr: np.ndarray,
        depth_millimetres: np.ndarray,
        frame_pc_time: float,
        people: List[Tuple[Tuple[int, int, int, int], Optional[PersonInCamera]]],
        at_arms: Dict[Arm, Optional[PersonAtArm]],
        wrist_reaches_at_arms: Dict[Arm, Dict[str, Optional[WristReach]]],
        views: Dict[Arm, Optional[OakArmView]],
    ) -> None:
        assert self._saver is not None and self._args.save_frames is not None
        self._saved_count += 1
        stem = self._args.save_frames / f"{self._saved_count:06d}"
        record = {
            "frame": self._saved_count,
            "pc_time": frame_pc_time,
            "people": [
                {
                    "box": list(box),
                    "in_oak": None if seen is None else seen.position.round(4).tolist(),
                    "column_pixels": None if seen is None else seen.column_pixels,
                }
                for box, seen in people
            ],
            "arms": {
                arm: {
                    "person": None if at_arms[arm] is None else at_arms[arm].index,  # type: ignore[union-attr]
                    "distance_metres": None if view is None else view.person_distance_metres,
                    "hand_held_out": view is not None and view.hand_held_out,
                    "wrist_reaches": {
                        side: None if reach is None else dataclasses.asdict(reach)
                        for side, reach in wrist_reaches_at_arms[arm].items()
                    },
                    "palm": None if view is None or view.palm is None else list(view.palm.palm_position),
                }
                for arm, view in views.items()
            },
        }
        frames_file = self._args.save_frames / "frames.jsonl"

        def write() -> None:
            cv2.imwrite(f"{stem}_colour.jpg", image_bgr)
            cv2.imwrite(f"{stem}_depth.png", depth_millimetres)
            with frames_file.open("a") as lines:
                lines.write(json.dumps(record) + "\n")

        self._saver.submit(write)

    def _print_status(self, elapsed_seconds: float) -> None:
        with self._lock:
            views, frame = dict(self._views), self._frame
        parts = [
            f"{self.frame_count / elapsed_seconds:.1f} frames/s" + ("" if self._people_wanted() else " (palms only)")
        ]
        if self.frame_ages_seconds:
            parts[0] += f", {np.median(self.frame_ages_seconds) * 1000:.0f} ms old when processed"
            self.frame_ages_seconds.clear()
        if frame is not None:
            distances = []
            for _, in_camera in frame.people:
                if in_camera is None:
                    distances.append("no depth")
                    continue
                nearest = min(
                    float(np.linalg.norm((base_from_oak @ np.append(in_camera.position, 1.0))[:2]))
                    for base_from_oak in self._bases.values()
                )
                distances.append(f"{nearest:.2f} m")
            parts.append(f"{len(frame.people)} people seen ({', '.join(distances) or 'none'} from the nearer base)")
        for arm, view in views.items():
            if view is None:
                parts.append(f"{arm}: no view")
            elif not view.person_present:
                parts.append(f"{arm}: nobody")
            else:
                held_out = "hand held out" if view.hand_held_out else "no hand held out"
                wrists = "" if frame is None else f" ({self._describe_wrists(frame, arm)})"
                parts.append(f"{arm}: person at {view.person_distance_metres:.2f} m, {held_out}{wrists}")
        print("[oak] " + "; ".join(parts), flush=True)
        self.frame_count = 0

    def _describe_wrists(self, frame: _Frame, arm: Arm) -> str:
        """Each wrist against the held-out thresholds, so a hand that does not count says which one it missed."""
        if frame.poses[arm] is None:
            return "no body pose"
        described = []
        for side, reach in frame.wrist_reaches[arm].items():
            if reach is None:
                described.append(f"{side} wrist unseen or no depth")
                continue
            high_enough = reach.height_above_table_metres >= self._args.min_wrist_height_above_table
            far_enough = reach.ahead_of_person_metres >= self._args.min_wrist_ahead_of_person
            described.append(
                f"{side} wrist {reach.height_above_table_metres:.2f} m up"
                f"{'' if high_enough else f' < {self._args.min_wrist_height_above_table:.2f}'}, "
                f"{reach.ahead_of_person_metres:.2f} m ahead"
                f"{'' if far_enough else f' < {self._args.min_wrist_ahead_of_person:.2f}'}"
            )
        return "; ".join(described) or "no wrists"

    def _show(self) -> None:
        with self._lock:
            frame = self._frame
        if frame is None:
            return
        image = frame.image_bgr.copy()
        counted = {person.index: arm for arm, person in frame.at_arms.items() if person is not None}
        for index, (box, in_camera) in enumerate(frame.people):
            arm = counted.get(index)
            colour = ARM_COLOURS[arm] if arm is not None else NOT_COUNTED_COLOUR
            cv2.rectangle(image, box[:2], box[2:], colour, 3)
            if arm is not None:
                person = frame.at_arms[arm]
                pose = frame.poses[arm]
                view = frame.views[arm]
                held_out = view is not None and view.hand_held_out
                label = f"{arm} {person.distance_metres:.2f} m {'HAND OUT' if held_out else ''}"  # type: ignore[union-attr]
                if pose is not None:
                    draw_hand_pose(image, pose)
            else:
                label = "no depth" if in_camera is None else "not at an arm"
            cv2.putText(image, label, (box[0], max(box[1] - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
        for arm, palm in frame.palms.items():
            if palm is not None:
                for pixel in palm.hand.pixels:
                    cv2.circle(image, (int(pixel[0]), int(pixel[1])), 4, ARM_COLOURS[arm], -1)
        if self.problem:
            cv2.putText(image, self.problem, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow(PREVIEW_WINDOW, cv2.resize(image, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE))
        cv2.waitKey(1)


def run(args: Annotated[OakServiceArgs, tyro.conf.arg(name="")]) -> None:
    service = OakService(args)
    signal.signal(signal.SIGINT, lambda *_: service.request_stop())
    print(f"OAK service on port {args.port}; each arm's perception connects with --oak.service localhost:{args.port}")
    print("Ctrl-C to stop", flush=True)
    service.run()
    print("stopping the OAK service", flush=True)
    service.close()
    print("stopped", flush=True)
