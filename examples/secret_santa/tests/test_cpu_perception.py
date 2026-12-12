"""The PC's CPU perception: the torch-free OpenVINO person detector matches ultralytics, the thread budget shares the
cores between cameras, and MediaPipe's downscaled landmarks come back in full-frame pixels."""

from pathlib import Path

import numpy as np
import pytest
from perception.cpu_budget import RESERVED_CORES, apply_budget, cores_for_camera, threads_per_camera
from perception.yolo_openvino import Letterbox, person_boxes

MODEL_DIR = Path(__file__).resolve().parents[1] / "perception" / "models" / "yolov8n_int8_openvino_model"


def box_iou(first: tuple, second: tuple) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])  # noqa: E731
    return overlap / (area(first) + area(second) - overlap)


def test_the_letterbox_centres_the_frame_and_maps_boxes_back() -> None:
    letterbox = Letterbox(1080, 1920, 640)
    assert (letterbox.resized_width, letterbox.resized_height) == (640, 360)
    assert (letterbox.pad_left, letterbox.pad_top) == (0, 140)
    image = letterbox.apply(np.full((1080, 1920, 3), 7, np.uint8))
    assert image.shape == (640, 640, 3) and image[0, 0, 0] == 114 and image[320, 320, 0] == 7
    back = letterbox.to_frame(np.array([[0.0, 140.0, 640.0, 500.0]]), 1080, 1920)
    assert np.allclose(back, [[0, 0, 1920, 1080]])


def prediction(centre_x: float, centre_y: float, width: float, height: float, scores: dict) -> np.ndarray:
    row = np.zeros(4 + 80)
    row[:4] = centre_x, centre_y, width, height
    for class_index, score in scores.items():
        row[4 + class_index] = score
    return row


def test_only_boxes_whose_best_class_is_a_confident_person_survive_and_overlaps_merge() -> None:
    predictions = np.stack(
        [
            prediction(320, 320, 100, 200, {0: 0.95}),
            prediction(322, 321, 100, 200, {0: 0.90}),  # the same person: suppressed
            prediction(100, 320, 50, 100, {0: 0.50}),  # too unsure
            prediction(500, 320, 50, 100, {0: 0.92, 2: 0.97}),  # more likely a car
            prediction(500, 100, 40, 80, {0: 0.88}),
        ]
    )
    boxes = person_boxes(predictions, 0.85, Letterbox(640, 640, 640), 640, 640)
    assert [score for _, score in boxes] == pytest.approx([0.95, 0.88])
    assert boxes[0][0] == (270, 220, 370, 420)


def test_the_openvino_runner_finds_the_same_people_as_ultralytics() -> None:
    pytest.importorskip("openvino")
    ultralytics = pytest.importorskip("ultralytics")
    import cv2
    from perception.yolo_openvino import OpenVinoPersonDetector

    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    reference = ultralytics.YOLO(str(MODEL_DIR), task="detect").predict(image, classes=[0], conf=0.5, verbose=False)[0]
    expected = reference.boxes.xyxy.cpu().numpy()
    found = OpenVinoPersonDetector(str(MODEL_DIR), confidence=0.5, threads=2).detect(image)
    assert len(found) == len(expected) >= 3
    for box in expected:
        assert max(box_iou(tuple(box), candidate) for candidate, _ in found) > 0.9


@pytest.mark.parametrize(
    "cameras, cores, expected", [(1, 8, 6), (2, 8, 3), (2, 16, 7), (2, 2, 1), (2, 3, 1), (1, 1, 1)]
)
def test_each_camera_gets_its_share_of_the_cores_left_after_the_reserve(
    cameras: int, cores: int, expected: int
) -> None:
    assert threads_per_camera(cameras, cpu_count=cores) == expected


def test_an_explicit_budget_wins_and_must_be_positive() -> None:
    assert threads_per_camera(2, cpu_count=16, requested=3) == 3
    with pytest.raises(ValueError, match="at least 1"):
        threads_per_camera(2, cpu_count=16, requested=0)


def test_the_two_cameras_get_disjoint_cores_after_the_reserved_ones() -> None:
    left, right = cores_for_camera(0, 7, cpu_count=16), cores_for_camera(1, 7, cpu_count=16)
    assert left == list(range(2, 9)) and right == list(range(9, 16))
    assert min(left + right) == RESERVED_CORES and not set(left) & set(right)
    assert cores_for_camera(1, 3, cpu_count=4) == [2, 3], "a budget larger than the machine shares cores"


def test_applying_the_budget_caps_the_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.delenv(variable, raising=False)
    import os

    import cv2

    previous = cv2.getNumThreads()
    try:
        line = apply_budget(3)
        assert os.environ["OMP_NUM_THREADS"] == "3" and cv2.getNumThreads() <= 1
        assert "3 thread(s)" in line
    finally:
        cv2.setNumThreads(previous)


class _FakeLandmarker:
    def __init__(self) -> None:
        self.seen_shapes: list = []

    def detect_for_video(self, image: object, timestamp: int) -> object:
        self.seen_shapes.append(image.data.shape)  # type: ignore[attr-defined]
        point = type("Point", (), {"x": 0.5, "y": 0.25})()
        handedness = type("Category", (), {"category_name": "Right", "score": 0.9})()
        return type("Result", (), {"hand_landmarks": [[point] * 21], "handedness": [[handedness]]})()


def test_mediapipe_sees_a_960_wide_frame_and_landmarks_come_back_in_full_frame_pixels() -> None:
    from perception.hand_tracker import MediaPipeHands

    class _Image:
        def __init__(self, image_format: object, data: np.ndarray) -> None:
            self.data = data

    hands = MediaPipeHands.__new__(MediaPipeHands)
    hands._mediapipe = type("mp", (), {"Image": _Image, "ImageFormat": type("F", (), {"SRGB": 1})})  # type: ignore[attr-defined]
    hands._max_width = 960  # type: ignore[attr-defined]
    hands._landmarker = _FakeLandmarker()  # type: ignore[attr-defined]
    found = hands.detect(np.zeros((1080, 1920, 3), np.uint8), 0)
    assert hands._landmarker.seen_shapes == [(540, 960, 3)]  # type: ignore[attr-defined]
    assert np.allclose(found[0].pixels[0], [960.0, 270.0])
