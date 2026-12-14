"""The PC's perception service, one frame at a time: synthetic frames, a fake link and fake detectors. Checks that each
phase gets its answer, that every position uses the arm's pose at the frame's time, and that a frame without a pose is
dropped. No camera, network, YOLO or MediaPipe."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from link.protocol import Phase, StateMessage
from perception.gift_finder import GiftFinder
from perception.hand_tracker import HandLandmarks, HandTracker
from perception.perception_service import PerceptionService, choose_hand, load_gift_references
from perception.person_trigger import PersonDetection
from test_gift_finder import CONFIG, GIFTS, observe_pose, render
from test_gift_finder import make_camera as make_gift_camera
from test_hand_tracker import PALM_CENTRE, PALM_WIDTH, hand_points, looking_down, seen
from test_hand_tracker import make_camera as make_hand_camera

CLOCK_OFFSET = 1000.0
"""Jetson clock minus PC clock."""
LATENCY = 0.08


class FakeLink:
    """The arm's state as the PC sees it. The arm's 'joints' are just a pose number; ``POSES`` maps it to a tool pose,
    standing in for forward kinematics. ``poses_by_time`` says which pose the arm was in from which Jetson time on."""

    def __init__(self, phase: Phase) -> None:
        self.phase = phase
        self.now_jetson = CLOCK_OFFSET
        self.poses_by_time: List[tuple] = [(-np.inf, 0)]

    def latest_state(self) -> Optional[StateMessage]:
        return StateMessage(sequence=1, jetson_time_seconds=self.now_jetson, phase=self.phase,
                            joint_positions=(0.0,) * 6, gripper_position=0.0)  # fmt: skip

    def to_jetson_time(self, pc_time: float) -> float:
        return pc_time + CLOCK_OFFSET

    def joints_at(self, jetson_time: float) -> Optional[np.ndarray]:
        if jetson_time > self.now_jetson:
            return None
        pose_number = [number for start, number in self.poses_by_time if start <= jetson_time][-1]
        return np.array([pose_number, 0, 0, 0, 0, 0], float)


class ScriptedHands:
    def __init__(self) -> None:
        self.next: List[HandLandmarks] = []

    def detect(self, image_bgr: np.ndarray, timestamp_milliseconds: int) -> List[HandLandmarks]:
        return self.next


def make_service(link: FakeLink, poses: Dict[int, np.ndarray], camera_kind: str = "hand",
                 person: bool = False, reference_path: Optional[Path] = None) -> tuple:  # fmt: skip
    camera = make_hand_camera() if camera_kind == "hand" else make_gift_camera()
    finder, hands = GiftFinder(camera, CONFIG), ScriptedHands()
    service = PerceptionService(
        link, lambda joints: poses[int(joints[0])], LATENCY,
        lambda image: [PersonDetection((0, 0, 10, 10), 0.9, counts=person)], finder, hands, HandTracker(camera),
        reference_path=reference_path, camera=camera,
    )  # fmt: skip
    return service, finder, hands


BLANK = np.zeros((720, 1280, 3), np.uint8)


def test_the_person_answer_is_stamped_with_the_frame_time_on_the_jetson_clock() -> None:
    link = FakeLink(Phase.WAIT_FOR_PERSON)
    service, _, _ = make_service(link, {0: np.eye(4)}, person=True)
    message = service.handle_frame(BLANK, arrival_pc_time=0.5)
    link.now_jetson += 1.0
    message = service.handle_frame(BLANK, arrival_pc_time=0.9)
    assert message is not None and message.person_in_roi is True
    assert message.frame_time_jetson_seconds == 0.9 - LATENCY + CLOCK_OFFSET
    assert message.gifts is None and message.hand is None


def test_a_frame_newer_than_the_last_arm_reading_is_dropped() -> None:
    link = FakeLink(Phase.WAIT_FOR_PERSON)
    service, _, _ = make_service(link, {0: np.eye(4)})
    assert service.handle_frame(BLANK, arrival_pc_time=5.0) is None
    assert "no arm reading" in (service.last_problem or "")


def test_nothing_is_published_while_the_task_is_idle() -> None:
    link = FakeLink(Phase.IDLE)
    link.now_jetson += 10
    service, _, _ = make_service(link, {0: np.eye(4)})
    assert service.handle_frame(BLANK, arrival_pc_time=1.0) is None


def test_gifts_are_found_from_the_pose_the_arm_had_when_the_frame_was_taken() -> None:
    camera, pose = make_gift_camera(), observe_pose()
    link = FakeLink(Phase.FIND_GIFTS)
    link.now_jetson += 10
    service, finder, _ = make_service(link, {0: pose, 1: observe_pose(0.32, -0.20)}, camera_kind="gift")
    finder.set_reference(render(camera, pose, []), pose)
    link.poses_by_time = [(-np.inf, 0), (CLOCK_OFFSET + 5.0, 1)]  # the arm moved off the observe pose at t = 5 s
    message = service.handle_frame(render(camera, pose, GIFTS), arrival_pc_time=4.0)
    assert message is not None and message.gifts is not None and len(message.gifts) == len(GIFTS)
    nearest = message.gifts[0]
    assert np.hypot(nearest.position[0] - GIFTS[0][0], nearest.position[1] - GIFTS[0][1]) < 0.005
    assert service.handle_frame(render(camera, pose, GIFTS), arrival_pc_time=6.0) is None, "the pose moved: refused"
    assert "observe pose" in (service.last_problem or "")


def test_the_empty_table_photo_is_saved_once_the_arm_has_settled(tmp_path: Path) -> None:
    camera, pose = make_gift_camera(), observe_pose()
    link = FakeLink(Phase.FIND_GIFTS)
    link.now_jetson += 10
    reference = tmp_path / "empty_table.npz"
    service, _, _ = make_service(link, {0: pose}, camera_kind="gift", reference_path=reference)
    empty = render(camera, pose, [])
    entered = link.now_jetson - CLOCK_OFFSET
    assert service.handle_frame(empty, arrival_pc_time=entered - 0.5) is None, "still settling"
    assert not reference.exists()
    link.now_jetson += 2.0
    message = service.handle_frame(empty, arrival_pc_time=entered + 1.5)
    assert message is not None and message.gifts == []
    [(image, tool_pose)] = load_gift_references(reference)
    assert np.array_equal(image, empty) and np.allclose(tool_pose, pose)


def test_each_observe_pose_is_photographed_and_the_gift_seen_from_both_has_its_height_measured(tmp_path: Path) -> None:
    camera, first, second = make_gift_camera(), observe_pose(0.40, -0.20, 0.30), observe_pose(0.30, -0.20, 0.30)
    gift = (0.36, -0.22, 0.10, 0.08, 0.4, (40, 40, 200))
    reference = tmp_path / "empty_table.npz"
    link = FakeLink(Phase.FIND_GIFTS)
    link.poses_by_time = [(-np.inf, 0), (CLOCK_OFFSET + 3.0, 1)]  # first look until t = 3 s, then the second
    link.now_jetson += 10
    service, _, _ = make_service(link, {0: first, 1: second}, camera_kind="gift", reference_path=reference)
    for arrival in (0.2, 1.5, 3.2, 4.5):
        pose = first if arrival < 3.0 else second
        service.handle_frame(render(camera, pose, []), arrival_pc_time=arrival + LATENCY)
    assert [len(load_gift_references(reference))] == [2], "one photo per observe pose, once the camera was still"

    link = FakeLink(Phase.FIND_GIFTS)
    link.poses_by_time = [(-np.inf, 0), (CLOCK_OFFSET + 3.0, 1)]
    link.now_jetson += 10
    service, finder, _ = make_service(link, {0: first, 1: second}, camera_kind="gift")
    for image, pose in load_gift_references(reference):
        finder.add_reference(image, pose)
    assert service.handle_frame(render(camera, first, [gift], 0.015), arrival_pc_time=1.0 + LATENCY) is None
    message = service.handle_frame(render(camera, second, [gift], 0.015), arrival_pc_time=4.0 + LATENCY)
    assert message is not None and message.gifts is not None and len(message.gifts) == 1
    assert abs(message.gifts[0].position[2] - 0.015) < 0.005


def test_the_hand_is_triangulated_across_the_sweep_and_forgotten_for_the_next_person() -> None:
    camera = make_hand_camera()
    left, right = looking_down(0.45, -0.05), looking_down(0.45, 0.05)
    link = FakeLink(Phase.FIND_HAND)
    link.now_jetson += 10
    service, _, hands = make_service(link, {0: left, 1: right})
    link.poses_by_time = [(-np.inf, 0), (CLOCK_OFFSET + 5.0, 1)]
    hands.next = [seen(camera, left, hand_points())]
    first = service.handle_frame(BLANK, arrival_pc_time=4.0)
    hands.next = [seen(camera, right, hand_points())]
    second = service.handle_frame(BLANK, arrival_pc_time=5.5)
    assert first is not None and first.hand is not None and first.hand.depth_source == "assumed_palm_width"
    assert second is not None and second.hand is not None and second.hand.depth_source == "triangulated"
    assert np.linalg.norm(np.array(second.hand.palm_position) - PALM_CENTRE) < 0.003
    assert second.hand.is_flat_open

    link.phase = Phase.FOLLOW_HAND
    third = service.handle_frame(BLANK, arrival_pc_time=5.6)
    assert third is not None and third.hand is not None and third.hand.depth_source != "assumed_palm_width"

    link.phase = Phase.WAIT_FOR_PERSON
    service.handle_frame(BLANK, arrival_pc_time=5.7)
    link.phase = Phase.FIND_HAND
    fourth = service.handle_frame(BLANK, arrival_pc_time=5.8)
    assert fourth is not None and fourth.hand is not None and fourth.hand.depth_source == "assumed_palm_width"


def test_no_hand_in_view_publishes_a_message_without_a_hand() -> None:
    link = FakeLink(Phase.FOLLOW_HAND)
    link.now_jetson += 10
    service, _, _ = make_service(link, {0: looking_down(0.45, 0.0)})
    message = service.handle_frame(BLANK, arrival_pc_time=1.0)
    assert message is not None and message.hand is None


def test_the_nearest_hand_is_chosen() -> None:
    camera, pose = make_hand_camera(), looking_down(0.45, 0.0)
    far = seen(camera, pose, hand_points(centre=PALM_CENTRE + [0.05, 0.10, -0.10]))
    near = seen(camera, pose, hand_points(palm_width=PALM_WIDTH))
    assert choose_hand([far, near]) is near
    assert choose_hand([]) is None
