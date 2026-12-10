"""Starting and stopping the GoPro's USB webcam stream through its HTTP API (Open GoPro)."""

import json
import re
import subprocess
import time
import urllib.request
from typing import Optional, Tuple


def find_gopro_ip() -> str:
    """The GoPro's address on its USB network link. The host gets 172.2X.1YZ.n and the camera is 172.2X.1YZ.51."""
    address_listing = subprocess.run(
        ["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"inet (172\.2\d\.1\d\d)\.\d+/", address_listing)
    if match is None:
        raise RuntimeError("no GoPro USB network interface (172.2X.1YZ.x) found: plugged in, and in USB mode?")
    return f"{match.group(1)}.51"


class GoProStream:
    """Starts and stops the GoPro's USB webcam stream through its HTTP API (Open GoPro). The video then arrives as
    MPEG-TS over UDP on this host, at ``url``. Hero 12 Black: 720p (res 7), Linear lens (fov 4).

    ``start`` waits for the camera to be idle first and retries, because a start sent right after an exit has been
    seen to go unanswered for more than 8 s. Webcam status: 0 off, 1 idle, 2 / 3 streaming."""

    PORT = 8554
    FRAME_SIZES = {4: (854, 480), 7: (1280, 720), 12: (1920, 1080)}

    def __init__(self, ip_address: Optional[str] = None, resolution_code: int = 7, lens_code: int = 4) -> None:
        self.ip_address = ip_address or find_gopro_ip()
        self._resolution_code, self._lens_code = resolution_code, lens_code
        self.url = f"udp://@0.0.0.0:{self.PORT}"
        self.frame_size = self.FRAME_SIZES[resolution_code]

    def _get(self, path: str, timeout: float = 8.0) -> dict:
        with urllib.request.urlopen(f"http://{self.ip_address}:8080{path}", timeout=timeout) as response:
            return json.loads(response.read().decode() or "{}")

    def _status(self) -> Optional[int]:
        try:
            return int(self._get("/gopro/webcam/status", timeout=3.0)["status"])
        except (OSError, ValueError, KeyError):
            return None

    def _wait_status(self, wanted: Tuple[int, ...], seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._status() in wanted:
                return True
            time.sleep(0.5)
        return False

    def start(self) -> None:
        self.stop()  # a clean slate if an earlier run left the camera streaming
        if not self._wait_status((0, 1), 15.0):
            raise RuntimeError("the GoPro did not go idle (is it plugged in, and in USB mode?)")
        path = f"/gopro/webcam/start?res={self._resolution_code}&fov={self._lens_code}&port={self.PORT}&protocol=TS"
        for attempt in range(1, 4):
            try:
                response = self._get(path)
            except (OSError, ValueError) as error:
                response = {"error": repr(error)}
            if response.get("error", 1) == 0:
                break
            print(f"GoPro start attempt {attempt} failed ({response}); retrying")
            self.stop()
            self._wait_status((0, 1), 10.0)
        else:
            raise RuntimeError("the GoPro would not start the webcam stream after 3 attempts")
        if not self._wait_status((2, 3), 10.0):
            raise RuntimeError("the GoPro accepted the start request but is not streaming")

    def stop(self) -> None:
        for path in ("/gopro/webcam/stop", "/gopro/webcam/exit"):
            try:
                self._get(path)
            except (OSError, ValueError):
                pass  # unplugged or already idle: nothing to stop
