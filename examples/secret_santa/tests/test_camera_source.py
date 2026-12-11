"""Finding a USB camera by its serial, which stays the same when the camera moves to another port."""

import pytest
from perception import person_trigger
from perception.person_trigger import resolve_usb_serial

BY_ID = "/dev/v4l/by-id/usb-Panoculon_Labs_Trinet_UVC_48b9ef108f0afe1b137c9f8ceb8f2c5c-video-index0"


def test_a_serial_resolves_to_that_cameras_by_id_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(person_trigger.glob, "glob", lambda pattern: [BY_ID] if "2c5c" in pattern else [])
    assert resolve_usb_serial("usb-serial:48b9ef108f0afe1b137c9f8ceb8f2c5c") == BY_ID


def test_an_unknown_serial_is_refused_and_other_sources_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(person_trigger.glob, "glob", lambda pattern: [])
    with pytest.raises(RuntimeError, match="0 cameras match"):
        resolve_usb_serial("usb-serial:nope")
    assert resolve_usb_serial("/dev/video2") == "/dev/video2"
