"""The perception service's single preview: each phase's detections drawn on its own frame, at a capped rate."""

import numpy as np
import pytest
from link.protocol import Phase
from perception.gift_finder import GiftFinder
from perception.hand_tracker import HandTracker
from perception.perception_service import FrameRateLimiter, PerceptionService
from perception.person_trigger import PersonDetection
from perception.preview import FrameOverlay, draw_overlay
from perception.roi import RegionOfInterest, parse_roi
from test_gift_finder import CONFIG, GIFTS, observe_pose, render
from test_gift_finder import make_camera as make_gift_camera
from test_hand_tracker import hand_points, looking_down, seen
from test_hand_tracker import make_camera as make_hand_camera
from test_perception_service import BLANK, CLOCK_OFFSET, LATENCY, FakeLink, ScriptedHands


def test_a_30_fps_camera_is_processed_at_a_steady_15_frames_a_second() -> None:
    limiter = FrameRateLimiter(15.0)
    jitter = np.random.default_rng(0).uniform(-0.004, 0.004, 90)
    arrivals = np.arange(90) / 30.0 + jitter
    admitted = [arrival for arrival in arrivals if limiter.admit(float(arrival))]
    assert len(admitted) == 45
    assert np.diff(admitted).max() < 0.08


def test_a_rate_at_or_above_the_camera_takes_every_frame() -> None:
    limiter = FrameRateLimiter(30.0)
    assert all(limiter.admit(index / 30.0) for index in range(30))


def test_a_rate_that_is_not_positive_is_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        FrameRateLimiter(0.0)


def test_the_overlay_draws_each_phase_without_touching_the_camera_frame() -> None:
    roi = RegionOfInterest(parse_roi([0.2, 0.0, 0.8, 1.0]))
    overlays = [
        FrameOverlay(
            "wait_for_person", people=[PersonDetection((100, 100, 300, 600), 0.91, True)], region_of_interest=roi
        ),
        FrameOverlay(
            "find_gifts",
            pick_region_pixels=np.array([[100, 100], [600, 100], [600, 500], [100, 500.0]]),
            gift_outlines=[np.array([[200, 200], [300, 200], [300, 300], [200, 300.0]])],
        ),
        FrameOverlay(
            "follow_hand",
            hand_pixels=np.random.default_rng(1).uniform(200, 600, (21, 2)),
            palm_pixel=np.array([400.0, 400.0]),
        ),
        FrameOverlay("find_gifts", pick_region_pixels=np.full((4, 2), np.nan), problem="gift finder: no reference"),
    ]
    for overlay in overlays:
        frame = BLANK.copy()
        drawn = draw_overlay(frame, overlay, "15 fps")
        assert not frame.any(), "the camera frame is left as it was"
        assert drawn.shape == frame.shape and drawn[60:].any(), f"{overlay.phase}: something drawn below the label"


def make_service(link: FakeLink, poses: dict, camera_kind: str, people: list) -> tuple:
    camera = make_hand_camera() if camera_kind == "hand" else make_gift_camera()
    finder, hands = GiftFinder(camera, CONFIG), ScriptedHands()
    roi = RegionOfInterest(parse_roi([0.2, 0.0, 0.8, 1.0]))
    service = PerceptionService(
        link, lambda joints: poses[int(joints[0])], LATENCY, lambda image: people, finder, hands, HandTracker(camera),
        camera=camera, region_of_interest=roi,
    )  # fmt: skip
    return service, finder, hands, camera


def test_the_person_phase_overlay_holds_every_box_and_the_roi() -> None:
    people = [PersonDetection((10, 10, 50, 90), 0.6, False), PersonDetection((300, 50, 700, 700), 0.9, True)]
    link = FakeLink(Phase.CHECK_PERSON)
    link.now_jetson += 10
    service, _, _, _ = make_service(link, {0: np.eye(4)}, "hand", people)
    message = service.handle_frame(BLANK, arrival_pc_time=1.0)
    assert message is not None and message.person_in_roi is True
    assert service.overlay.phase == "check_person" and service.overlay.people == people
    assert service.overlay.region_of_interest is not None


def test_the_gift_overlay_outlines_each_gift_where_the_camera_sees_it() -> None:
    link = FakeLink(Phase.FIND_GIFTS)
    link.now_jetson += 10
    pose = observe_pose()
    service, finder, _, camera = make_service(link, {0: pose}, "gift", [])
    finder.set_reference(render(camera, pose, []), pose)
    message = service.handle_frame(render(camera, pose, GIFTS), arrival_pc_time=1.0)
    assert message is not None and message.gifts is not None
    overlay = service.overlay
    assert overlay.pick_region_pixels is not None and np.isfinite(overlay.pick_region_pixels).all()
    assert len(overlay.gift_outlines) == len(GIFTS)
    nearest = message.gifts[0]
    centre_pixel = camera.project(np.asarray([nearest.position]), pose)[0]
    assert np.linalg.norm(overlay.gift_outlines[0].mean(axis=0) - centre_pixel) < 2.0


def test_the_hand_overlay_holds_the_landmarks_and_the_palm() -> None:
    camera_pose = looking_down(0.45, 0.0)
    link = FakeLink(Phase.FOLLOW_HAND)
    link.now_jetson += 10
    service, _, hands, camera = make_service(link, {0: camera_pose}, "hand", [])
    landmarks = seen(camera, camera_pose, hand_points())
    hands.next = [landmarks]
    message = service.handle_frame(BLANK, arrival_pc_time=1.0)
    assert message is not None and message.hand is not None
    overlay = service.overlay
    assert overlay.hand is message.hand
    assert overlay.hand_pixels is not None and np.allclose(overlay.hand_pixels, landmarks.pixels)
    assert overlay.palm_pixel is not None
    knuckles_and_wrist = landmarks.pixels[[0, 5, 9, 13, 17]].mean(axis=0)
    assert np.linalg.norm(overlay.palm_pixel - knuckles_and_wrist) < 60.0

    hands.next = []
    service.handle_frame(BLANK, arrival_pc_time=1.1)
    assert service.overlay.hand_pixels is None and service.overlay.hand is None, "a lost hand is not drawn"


def test_a_problem_is_shown_on_the_preview() -> None:
    link = FakeLink(Phase.WAIT_FOR_PERSON)
    service, _, _, _ = make_service(link, {0: np.eye(4)}, "hand", [])
    assert service.handle_frame(BLANK, arrival_pc_time=CLOCK_OFFSET + 50.0) is None
    assert "no arm reading" in service.overlay.problem
