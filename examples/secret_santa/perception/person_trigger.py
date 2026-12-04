"""Triggers that start a handover: a key press, or a person seen by a camera."""

import os
import shutil
import subprocess
import threading
import time
from typing import List, Optional, Tuple, Union

import numpy as np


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

    ``source`` is a device index (webcam, HDMI capture card) read with cv2.VideoCapture, or a ``udp://`` / ``rtsp://``
    URL (a GoPro). A URL is read through an ``ffmpeg`` subprocess, which allows a short stream probe (first frame in
    about 1.6 s, against 6.7 s through OpenCV) and, unlike OpenCV, can be killed and restarted when the stream
    freezes. Frames are scaled to ``frame_size``. Without ``ffmpeg`` on PATH it falls back to OpenCV.

    ``detector`` is ``"yolo"`` (Ultralytics, COCO class 0 = person; install ``ultralytics`` yourself, it is AGPL-3.0
    and not a repo dependency) or ``"hog"`` (OpenCV's built-in full-body detector, no extra dependency, weak). With
    ``preview`` a window shows the boxes (needs a display).

    A background thread keeps only the newest frame, so a slow detector skips frames instead of falling behind. If no
    new frame arrives for ``stall_timeout_s`` a warning is printed, nothing fires, and (ffmpeg mode) the reader is
    restarted every ``stall_timeout_s`` until frames return.
    """

    def __init__(
        self,
        source: Union[int, str],
        detector: str = "hog",
        confirm_frames: int = 5,
        min_box_height_frac: float = 0.35,
        yolo_model: str = "yolov8n.pt",
        yolo_conf: float = 0.5,
        preview: bool = False,
        stall_timeout_s: float = 3.0,
        clear_s: float = 2.0,
        frame_size: Tuple[int, int] = (1280, 720),
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._source, self._size = source, frame_size
        self._ffmpeg = (
            isinstance(source, str) and source.startswith(("udp://", "rtsp://")) and shutil.which("ffmpeg") is not None
        )
        self._proc: Optional[subprocess.Popen] = None
        self._cap = None
        if self._ffmpeg:
            self._spawn()
        else:
            if isinstance(source, str) and source.startswith(("udp://", "rtsp://")):
                print("WARNING: ffmpeg not found; reading the stream through OpenCV (slow start, no reconnect)")
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    "fflags;nobuffer|flags;low_delay|fifo_size;5000000|overrun_nonfatal;1",
                )
            self._cap = (
                cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) else cv2.VideoCapture(source)
            )
            if not self._cap.isOpened():
                raise RuntimeError(f"cannot open camera source {source!r}")
        self._confirm = confirm_frames
        self._min_h = min_box_height_frac
        self._preview = preview
        self._stall_s, self._clear_s = stall_timeout_s, clear_s
        self._yolo = None
        self._hog = None
        if detector == "yolo":
            from ultralytics import YOLO

            self._yolo = YOLO(yolo_model)  # downloads the weights on first use
            self._conf = yolo_conf
            self._yolo.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)  # warm-up: the first call is slow
        else:
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._frame: Optional[np.ndarray] = None
        self._count, self._seen = 0, 0
        self._last_frame_t = self._last_restart = time.monotonic()
        self._stalled = False
        self._stop = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    # -- frame source ----------------------------------------------------------------------

    def _spawn(self) -> None:
        url = str(self._source)
        if "?" not in url and url.startswith("udp://"):
            url += "?fifo_size=5000000&overrun_nonfatal=1"
        w, h = self._size
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "fatal",  # fatal: hides the harmless mid-GOP "non-existing PPS"
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-probesize", "100000", "-analyzeduration", "500000",
            "-i", url, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]  # fmt: skip
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def _restart(self) -> None:
        self._last_restart = time.monotonic()
        old = self._proc
        if old is not None:
            old.kill()  # the reader's blocked read then returns short and it picks up the new process
            old.wait()
        self._spawn()

    def _read_loop(self) -> None:
        w, h = self._size
        n = w * h * 3
        while not self._stop:
            if self._ffmpeg:
                proc = self._proc
                data = proc.stdout.read(n) if proc is not None and proc.stdout is not None else b""
                if len(data) == n:
                    self._frame = np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
                    self._last_frame_t, self._count = time.monotonic(), self._count + 1
                else:
                    time.sleep(0.05)  # EOF: ffmpeg exited or is being restarted
            else:
                ok, frame = self._cap.read()  # type: ignore[union-attr]
                if ok:
                    self._frame, self._last_frame_t, self._count = frame, time.monotonic(), self._count + 1
                else:
                    time.sleep(0.01)

    def _next_frame(self) -> np.ndarray:
        """The newest frame not yet processed. Blocks (warning once) while the camera is silent."""
        while True:
            if self._count != self._seen and self._frame is not None:
                self._seen = self._count
                if self._stalled:
                    print("camera frames resumed")
                    self._stalled = False
                return self._frame
            now = time.monotonic()
            if now - self._last_frame_t > self._stall_s:
                if not self._stalled:
                    print(f"WARNING: no camera frame for {self._stall_s:.0f} s; not triggering until it recovers")
                    self._stalled = True
                if self._ffmpeg and now - self._last_restart > self._stall_s:
                    print("restarting the video reader")
                    self._restart()
            time.sleep(0.005)

    # -- detection -------------------------------------------------------------------------

    def _boxes(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Person boxes (x0, y0, x1, y1) in pixels."""
        if self._yolo is not None:
            res = self._yolo.predict(frame, classes=[0], conf=self._conf, verbose=False)[0]
            return [tuple(int(v) for v in b) for b in res.boxes.xyxy.cpu().numpy()]  # type: ignore[misc]
        scale = 480.0 / frame.shape[0]
        small = self._cv2.resize(frame, None, fx=scale, fy=scale)
        found, _ = self._hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)  # type: ignore[union-attr]
        return [(int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale)) for x, y, w, h in found]

    def _person_present(self, frame: np.ndarray) -> bool:
        boxes = self._boxes(frame)
        # A tall box means the person is close to the camera, i.e. actually at the table.
        ok = [b for b in boxes if (b[3] - b[1]) / frame.shape[0] >= self._min_h]
        if self._preview:
            frame = frame.copy()
            for x0, y0, x1, y1 in boxes:
                good = (x0, y0, x1, y1) in ok
                self._cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0) if good else (0, 165, 255), 2)
            self._cv2.imshow("person trigger", frame)
            self._cv2.waitKey(1)
        return bool(ok)

    def wait(self) -> bool:
        seen = 0
        while True:
            seen = seen + 1 if self._person_present(self._next_frame()) else 0
            if seen >= self._confirm:
                return True

    def wait_clear(self) -> None:
        """Return once no person has been in view for ``clear_s`` seconds, so one person cannot trigger twice."""
        clear_since: Optional[float] = None
        while True:
            if self._person_present(self._next_frame()):
                clear_since = None
            else:
                clear_since = clear_since if clear_since is not None else time.monotonic()
                if time.monotonic() - clear_since >= self._clear_s:
                    return

    def close(self) -> None:
        self._stop = True
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
        self._reader.join(timeout=1.0)
        if self._cap is not None and not self._reader.is_alive():  # releasing under a blocked read() can crash
            self._cap.release()
        if self._preview:
            self._cv2.destroyAllWindows()
