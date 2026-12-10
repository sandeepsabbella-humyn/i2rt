"""The GoPro's start/stop requests, against a fake HTTP API: no camera needed."""

from typing import Dict, List, Tuple

import pytest
from perception.gopro import GoProStream

IP_ADDRESS = "172.26.110.51"


class FakeGoPro(GoProStream):
    """Answers the Open GoPro HTTP API from a script of replies to the start request; records every path asked."""

    def __init__(self, start_replies: List[Dict[str, object]], resolution_code: int = 7, lens_code: int = 4) -> None:
        super().__init__(IP_ADDRESS, resolution_code=resolution_code, lens_code=lens_code)
        self.paths: List[str] = []
        self._start_replies = list(start_replies)
        self._streaming = False

    def _get(self, path: str, timeout: float = 8.0) -> dict:
        self.paths.append(path)
        if path.startswith("/gopro/webcam/start"):
            reply = self._start_replies.pop(0)
            self._streaming = reply.get("error") == 0
            return reply
        if path in ("/gopro/webcam/stop", "/gopro/webcam/exit"):
            self._streaming = False
            return {}
        if path == "/gopro/webcam/status":
            return {"status": 2 if self._streaming else 1}
        raise AssertionError(f"unexpected request {path}")

    def _wait_status(self, wanted: Tuple[int, ...], seconds: float) -> bool:
        return self._status() in wanted


def start_requests(gopro: FakeGoPro) -> List[str]:
    return [path for path in gopro.paths if path.startswith("/gopro/webcam/start")]


def test_start_asks_for_the_configured_resolution_lens_and_port() -> None:
    gopro = FakeGoPro([{"error": 0}], resolution_code=12, lens_code=2)
    gopro.start()
    assert start_requests(gopro) == ["/gopro/webcam/start?res=12&fov=2&port=8554&protocol=TS"]
    assert gopro.frame_size == (1920, 1080)
    assert gopro.url == "udp://@0.0.0.0:8554"


def test_start_retries_an_unanswered_request() -> None:
    gopro = FakeGoPro([{"error": 1}, {"error": 0}])
    gopro.start()
    assert len(start_requests(gopro)) == 2


def test_start_gives_up_after_three_attempts() -> None:
    gopro = FakeGoPro([{"error": 1}] * 3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        gopro.start()


def test_stop_ignores_an_unplugged_camera() -> None:
    class UnpluggedGoPro(GoProStream):
        def _get(self, path: str, timeout: float = 8.0) -> dict:
            raise OSError("no route to host")

    UnpluggedGoPro(IP_ADDRESS).stop()
