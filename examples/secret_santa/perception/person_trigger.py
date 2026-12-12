"""Triggers that start a handover: a key press, or a person seen by a camera."""

import glob
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from perception.hand_pose import HandPose, HandPoseDetector, draw_hand_pose
from perception.roi import RegionOfInterest, parse_roi

PREVIEW_WINDOW = "person trigger"
SNAPSHOT_POLL_SECONDS = 0.1
"""At most 10 snapshots a second: polling flat out would hold the GIL and starve a robot control thread in the same
process."""


def _never_stop() -> bool:
    return False


def resolve_usb_serial(source: str) -> str:
    """``usb-serial:<serial>`` becomes that camera's ``/dev/v4l/by-id`` path, which follows the camera to whichever
    USB port it is plugged into (``/dev/videoN`` and ``by-path`` names do not). Any other source is returned as is."""
    if not source.startswith("usb-serial:"):
        return source
    serial = source.removeprefix("usb-serial:")
    matches = sorted(glob.glob(f"/dev/v4l/by-id/*{serial}*-video-index0"))
    if len(matches) != 1:
        found = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
        raise RuntimeError(f"{len(matches)} cameras match serial {serial!r}; cameras present: {found}")
    return matches[0]


def device_compressed_formats(device: str) -> List[str]:
    """The compressed pixel formats a V4L2 device offers (``h264``, ``mjpeg``), asked of ffmpeg. Some UVC cameras (the
    Trinet wrist cameras) deliver frames only as H.264, which OpenCV's own V4L2 reader cannot decode."""
    listing = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "v4l2", "-list_formats", "all", "-i", device],
        capture_output=True, text=True, timeout=10, check=False,
    )  # fmt: skip
    formats = []
    for line in listing.stderr.splitlines():
        words = line.split()
        if "Compressed:" in words:
            formats.append(words[words.index("Compressed:") + 1])
    return formats


@dataclass
class PersonView:
    """What one frame showed of the person at the table."""

    person_present: bool
    hand_held_out: Optional[bool] = None
    """Whether the counted person holds a hand out; False when no person counts or their body is not found, None when
    there is no hand pose detector."""
    hand_pose: Optional[HandPose] = None
    """The counted person's keypoints, when the hand pose detector found them."""


class EnterTrigger:
    """Press Enter to pretend a person arrived. For bring-up and sim."""

    def wait(self) -> bool:
        try:
            input("Press Enter to simulate a person arriving (Ctrl-C to quit)... ")
        except EOFError:
            return False
        return True


class CameraPersonTrigger:
    """Fires once a person has been seen in ``confirm_frames`` consecutive frames.

    ``source`` is a device index (webcam, HDMI capture card) read with cv2.VideoCapture, an ``http://`` URL of a single
    JPEG that the server refreshes (polled in a loop, e.g. the rig's ``/snapshot/<camera>.jpg``), or a ``udp://`` /
    ``rtsp://`` URL (a GoPro). A ``udp://`` or ``rtsp://`` URL is read through an ``ffmpeg`` subprocess, which allows a
    short stream probe (first frame in about 1.6 s, against 6.7 s through OpenCV) and, unlike OpenCV, can be killed and
    restarted when the stream freezes. Frames are scaled to ``frame_size``, and with ``max_frame_rate`` thinned to at
    most that many a second (by ffmpeg's ``fps`` filter, before scaling, when it reads the source). Without ``ffmpeg``
    on PATH it falls back to OpenCV.

    With ``roi`` (normalised numbers, see ``perception.roi.parse_roi``) a person counts only inside that region of the
    image, with at least ``roi_min_overlap`` of their box inside it.

    ``detector`` is ``"yolo"`` (Ultralytics, COCO class 0 = person; install ``ultralytics`` yourself, it is AGPL-3.0
    and not a repo dependency) or ``"hog"`` (OpenCV's built-in full-body detector, no extra dependency, weak). With
    ``preview`` a window shows the boxes (needs a display). With ``hand_pose`` the tallest counted person's keypoints
    are found too, and whether they hold a hand out (``look``), and drawn on the preview.

    A background thread keeps only the newest frame, so a slow detector skips frames instead of falling behind. If no
    new frame arrives for ``stall_timeout_s`` a warning is printed, nothing fires, and (ffmpeg mode) the reader is
    restarted every ``stall_timeout_s`` until frames return.
    """

    def __init__(
        self,
        source: Union[int, str],
        detector: str = "hog",
        confirm_frames: int = 5,
        min_box_height_fraction: float = 0.35,
        yolo_model: str = "yolov8n.pt",
        yolo_confidence: float = 0.95,
        yolo_device: str = "cpu",
        preview: bool = False,
        stall_timeout_seconds: float = 3.0,
        clear_seconds: float = 2.0,
        frame_size: Tuple[int, int] = (1280, 720),
        max_frame_rate: Optional[float] = None,
        roi: Optional[Sequence[float]] = None,
        roi_min_overlap: float = 0.5,
        hand_pose: Optional[HandPoseDetector] = None,
    ) -> None:
        import cv2

        self._cv2 = cv2
        source = resolve_usb_serial(source) if isinstance(source, str) else source
        self._source, self._frame_size = source, frame_size
        self._min_frame_interval_seconds = 1.0 / max_frame_rate if max_frame_rate else 0.0
        self._uses_ffmpeg = (
            isinstance(source, str)
            and source.startswith(("udp://", "rtsp://", "/dev/"))
            and shutil.which("ffmpeg") is not None
        )
        self._ffmpeg_process: Optional[subprocess.Popen] = None
        self._video_capture = None
        self._is_snapshot_source = (
            isinstance(source, str) and source.startswith(("http://", "https://")) and ".jpg" in source
        )
        if self._is_snapshot_source:
            self._fetch_snapshot()  # fails fast if the URL is wrong
        elif self._uses_ffmpeg:
            self._spawn()
        else:
            if isinstance(source, str) and source.startswith(("udp://", "rtsp://")):
                print("WARNING: ffmpeg not found; reading the stream through OpenCV (slow start, no reconnect)")
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    "fflags;nobuffer|flags;low_delay|fifo_size;5000000|overrun_nonfatal;1",
                )
            if isinstance(source, str):
                backend = cv2.CAP_V4L2 if source.startswith("/dev/") else cv2.CAP_FFMPEG
                self._video_capture = cv2.VideoCapture(source, backend)
            else:
                self._video_capture = cv2.VideoCapture(source)
            if not self._video_capture.isOpened():
                raise RuntimeError(f"cannot open camera source {source!r}")
        self._confirm_frame_count = confirm_frames
        self._min_box_height_fraction = min_box_height_fraction
        self._region_of_interest = RegionOfInterest(parse_roi(roi), roi_min_overlap) if roi is not None else None
        self._preview = preview
        self._hand_pose = hand_pose
        self._stall_seconds, self._clear_seconds = stall_timeout_seconds, clear_seconds
        self._yolo_model = None
        self._hog_detector = None
        if detector == "yolo":
            from ultralytics import YOLO

            if yolo_device != "cpu":
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        f"--yolo-device {yolo_device} needs a CUDA build of PyTorch, and this one has none "
                        f"(torch {torch.__version__}); on a Jetson install NVIDIA's JetPack wheel"
                    )
            self._yolo_model = YOLO(yolo_model)  # downloads the weights on first use
            self._yolo_confidence = yolo_confidence
            self._yolo_device = yolo_device
            self._yolo_model.predict(
                np.zeros((480, 640, 3), np.uint8),
                device=yolo_device,
                verbose=False,
            )  # warm-up: the first call is slow
        else:
            self._hog_detector = cv2.HOGDescriptor()
            self._hog_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._stamped_frame: Optional[Tuple[np.ndarray, float]] = None
        """The newest frame with the ``time.monotonic()`` it arrived at, in one tuple so a reader never pairs a frame with
        another frame's time."""
        self._frame_count, self._consumed_frame_count = 0, 0
        self._last_frame_time = self._last_restart = time.monotonic()
        self._stalled = False
        self._stop_requested = False
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

    def _spawn(self) -> None:
        url = str(self._source)
        if "?" not in url and url.startswith("udp://"):
            url += "?fifo_size=5000000&overrun_nonfatal=1"
        frame_width, frame_height = self._frame_size
        input_options = ["-probesize", "100000", "-analyzeduration", "500000"]
        if url.startswith("/dev/"):
            input_options = ["-f", "v4l2", "-video_size", f"{frame_width}x{frame_height}"]
            if "h264" in device_compressed_formats(url):
                input_options += ["-input_format", "h264"]
        video_filters = [f"scale={frame_width}:{frame_height}"]
        if self._min_frame_interval_seconds:
            video_filters.insert(0, f"fps={1.0 / self._min_frame_interval_seconds:g}")
        ffmpeg_command = [
            "ffmpeg", "-hide_banner", "-loglevel", "fatal",  # fatal: hides the harmless mid-GOP "non-existing PPS"
            "-fflags", "nobuffer", "-flags", "low_delay",
            *input_options,
            "-i", url, "-vf", ",".join(video_filters), "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]  # fmt: skip
        self._ffmpeg_process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def _fetch_snapshot(self) -> np.ndarray:
        separator = "&" if "?" in str(self._source) else "?"
        url = f"{self._source}{separator}t={int(time.time() * 1000)}"  # the timestamp defeats HTTP caching
        with urllib.request.urlopen(url, timeout=2.0) as response:
            frame = self._cv2.imdecode(np.frombuffer(response.read(), np.uint8), self._cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"{self._source!r} did not return a JPEG")
        return frame

    def _restart(self) -> None:
        self._last_restart = time.monotonic()
        old_process = self._ffmpeg_process
        if old_process is not None:
            old_process.kill()  # the reader's blocked read then returns short and it picks up the new process
            old_process.wait()
        self._spawn()

    def _store(self, frame: np.ndarray) -> None:
        arrived = time.monotonic()
        if not self._uses_ffmpeg and arrived - self._last_frame_time < self._min_frame_interval_seconds:
            return  # ffmpeg thins its own output; any other reader is thinned here
        self._stamped_frame = (frame, arrived)
        self._last_frame_time, self._frame_count = arrived, self._frame_count + 1

    def _read_loop(self) -> None:
        frame_width, frame_height = self._frame_size
        frame_byte_count = frame_width * frame_height * 3
        while not self._stop_requested:
            if self._is_snapshot_source:
                poll_started = time.monotonic()
                try:
                    self._store(self._fetch_snapshot())
                except (OSError, RuntimeError):
                    time.sleep(0.2)  # the server is busy or restarting: the stall warning covers a long outage
                time.sleep(max(0.0, SNAPSHOT_POLL_SECONDS - (time.monotonic() - poll_started)))
            elif self._uses_ffmpeg:
                process = self._ffmpeg_process
                frame_bytes = (
                    process.stdout.read(frame_byte_count)
                    if process is not None and process.stdout is not None
                    else b""
                )
                if len(frame_bytes) == frame_byte_count:
                    self._store(np.frombuffer(frame_bytes, np.uint8).reshape(frame_height, frame_width, 3).copy())
                else:
                    time.sleep(0.05)  # EOF: ffmpeg exited or is being restarted
            else:
                frame_read, frame = self._video_capture.read()  # type: ignore[union-attr]
                if frame_read:
                    self._store(frame)
                else:
                    time.sleep(0.01)

    def _next_frame(self, should_stop: Callable[[], bool]) -> Optional[np.ndarray]:
        stamped = self.next_stamped_frame(should_stop)
        return stamped[0] if stamped is not None else None

    def next_stamped_frame(self, should_stop: Callable[[], bool] = _never_stop) -> Optional[Tuple[np.ndarray, float]]:
        """The newest frame not yet processed and the ``time.monotonic()`` it arrived at, or None once
        ``should_stop()``. Blocks (warning once) while the camera is silent."""
        while not should_stop():
            stamped = self._stamped_frame
            if self._frame_count != self._consumed_frame_count and stamped is not None:
                self._consumed_frame_count = self._frame_count
                if self._stalled:
                    print("camera frames resumed")
                    self._stalled = False
                return stamped
            current_time = time.monotonic()
            if current_time - self._last_frame_time > self._stall_seconds:
                if not self._stalled:
                    print(
                        f"WARNING: no camera frame for {self._stall_seconds:.0f} s; not triggering until it recovers"
                    )
                    self._stalled = True
                if self._uses_ffmpeg and current_time - self._last_restart > self._stall_seconds:
                    print("restarting the video reader")
                    self._restart()
            time.sleep(0.005)
        return None

    def _scored_boxes(self, frame: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Person boxes (x0, y0, x1, y1) in pixels, each with the detector's confidence."""
        if self._yolo_model is not None:
            result = self._yolo_model.predict(
                frame, classes=[0], conf=self._yolo_confidence, device=self._yolo_device, verbose=False
            )[0]
            boxes = [tuple(int(coordinate) for coordinate in box) for box in result.boxes.xyxy.cpu().numpy()]
            return list(zip(boxes, result.boxes.conf.cpu().numpy().astype(float).tolist(), strict=True))  # type: ignore[arg-type]
        scale = 480.0 / frame.shape[0]
        small = self._cv2.resize(frame, None, fx=scale, fy=scale)
        found, weights = self._hog_detector.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)  # type: ignore[union-attr]
        return [
            (
                (int(left / scale), int(top / scale), int((left + width) / scale), int((top + height) / scale)),
                float(weight),
            )
            for (left, top, width, height), weight in zip(found, np.asarray(weights).ravel(), strict=True)
        ]

    def _boxes(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        return [box for box, _ in self._scored_boxes(frame)]

    def counted_boxes(
        self, boxes: Sequence[Tuple[int, int, int, int]], frame_height: int, frame_width: int
    ) -> List[Tuple[int, int, int, int]]:
        """The boxes that count as a person at the table: tall enough (a tall box means the person is close to the
        camera) and, with an ROI, inside it."""
        return [
            box
            for box in boxes
            if (box[3] - box[1]) / frame_height >= self._min_box_height_fraction
            and (self._region_of_interest is None or self._region_of_interest.accepts(box, frame_width, frame_height))
        ]

    def look(self, frame: np.ndarray, label: str = "") -> PersonView:
        """Whether this one frame shows a person who counts (tall enough, inside the ROI), and with a hand pose
        detector whether they hold a hand out; no confirmation over frames. ``label`` is written on the preview window,
        if there is one."""
        scored_boxes = self._scored_boxes(frame)
        counted = self.counted_boxes([box for box, _ in scored_boxes], frame.shape[0], frame.shape[1])
        hand_pose = None
        if self._hand_pose is not None and counted:
            tallest = max(counted, key=lambda box: box[3] - box[1])
            hand_pose = self._hand_pose.look(frame, tallest, int(time.monotonic() * 1000))
        hand_held_out = None if self._hand_pose is None else hand_pose is not None and hand_pose.hand_held_out
        view = PersonView(bool(counted), hand_held_out, hand_pose)
        if self._preview:
            self._show(frame, scored_boxes, counted, hand_pose, label)
        return view

    def _show(
        self,
        frame: np.ndarray,
        scored_boxes: Sequence[Tuple[Tuple[int, int, int, int], float]],
        counted: Sequence[Tuple[int, int, int, int]],
        hand_pose: Optional[HandPose],
        label: str,
    ) -> None:
        cv2 = self._cv2
        frame = frame.copy()
        if self._region_of_interest is not None:
            self._region_of_interest.draw(frame)
        for (left, top, right, bottom), confidence in scored_boxes:
            is_counted = (left, top, right, bottom) in counted
            colour = (0, 255, 0) if is_counted else (0, 165, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), colour, 3)
            box_text = f"person {confidence:.2f}" + ("" if is_counted else " (not counted)")
            cv2.putText(frame, box_text, (left, max(top - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
        if hand_pose is not None:
            draw_hand_pose(frame, hand_pose)
        if self._hand_pose is not None and counted:
            held_out = hand_pose is not None and hand_pose.hand_held_out
            text, colour = ("HAND HELD OUT", (0, 255, 0)) if held_out else ("no hand held out", (0, 0, 255))
            cv2.putText(frame, text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 3)
        if label:
            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.imshow(PREVIEW_WINDOW, cv2.resize(frame, None, fx=0.5, fy=0.5))
        cv2.waitKey(1)

    def person_in_frame(self, frame: np.ndarray, label: str = "") -> bool:
        """Whether this one frame shows a person who counts; see ``look``."""
        return self.look(frame, label).person_present

    def wait(self, should_stop: Callable[[], bool] = _never_stop) -> bool:
        """True once a person has been seen in ``confirm_frames`` frames in a row; False if ``should_stop()`` first."""
        seen = 0
        while True:
            frame = self._next_frame(should_stop)
            if frame is None:
                return False
            seen = seen + 1 if self.look(frame).person_present else 0
            if seen >= self._confirm_frame_count:
                return True

    def wait_clear(self, should_stop: Callable[[], bool] = _never_stop) -> None:
        """Return once no person has been in view for ``clear_seconds`` seconds, so one person cannot trigger twice, or as
        soon as ``should_stop()``."""
        clear_since: Optional[float] = None
        while True:
            frame = self._next_frame(should_stop)
            if frame is None:
                return
            if self.look(frame).person_present:
                clear_since = None
            else:
                clear_since = clear_since if clear_since is not None else time.monotonic()
                if time.monotonic() - clear_since >= self._clear_seconds:
                    return

    def close(self) -> None:
        self._stop_requested = True
        if self._ffmpeg_process is not None:
            self._ffmpeg_process.kill()
            self._ffmpeg_process.wait()
        self._reader_thread.join(timeout=1.0)
        if (
            self._video_capture is not None and not self._reader_thread.is_alive()
        ):  # releasing under a blocked read() can crash
            self._video_capture.release()
        if self._preview:
            self._cv2.destroyAllWindows()
