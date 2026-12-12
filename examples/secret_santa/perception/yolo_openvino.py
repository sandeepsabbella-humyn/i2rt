"""YOLOv8 person boxes straight from an OpenVINO export, without ultralytics or torch in the process.

Ultralytics' own OpenVINO backend imports torch and compiles the model with no thread limit, so two cameras on one
PC fight over every core. This runs the same exported model (``yolo export format=openvino int8=True``) with a fixed
``INFERENCE_NUM_THREADS`` and the ``LATENCY`` hint, and does ultralytics' pre- and post-processing itself: letterbox
to the model's input with grey (114) borders, keep a box only if its best class is ``person`` with at least the
confidence asked for, then non-maximum suppression at ultralytics' IoU of 0.7.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

PERSON_CLASS = 0
LETTERBOX_GREY = 114
NMS_IOU_THRESHOLD = 0.7
ScoredBox = Tuple[Tuple[int, int, int, int], float]


class Letterbox:
    """Fits a frame into the model's square input, keeping its aspect ratio, centred, and maps boxes back."""

    def __init__(self, frame_height: int, frame_width: int, input_size: int) -> None:
        self.scale = min(input_size / frame_height, input_size / frame_width)
        self.resized_width, self.resized_height = round(frame_width * self.scale), round(frame_height * self.scale)
        self.pad_left = (input_size - self.resized_width) // 2
        self.pad_top = (input_size - self.resized_height) // 2
        self.input_size = input_size

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        canvas = np.full((self.input_size, self.input_size, 3), LETTERBOX_GREY, np.uint8)
        resized = cv2.resize(frame_bgr, (self.resized_width, self.resized_height), interpolation=cv2.INTER_LINEAR)
        canvas[
            self.pad_top : self.pad_top + self.resized_height, self.pad_left : self.pad_left + self.resized_width
        ] = resized
        return canvas

    def to_frame(self, boxes_xyxy: np.ndarray, frame_height: int, frame_width: int) -> np.ndarray:
        boxes = (boxes_xyxy - [self.pad_left, self.pad_top, self.pad_left, self.pad_top]) / self.scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, frame_width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, frame_height)
        return boxes


class OpenVinoPersonDetector:
    def __init__(self, model_dir: str, confidence: float, threads: Optional[int] = None) -> None:
        import openvino

        xml_files = sorted(Path(model_dir).glob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"no OpenVINO .xml network in {model_dir}")
        core = openvino.Core()
        model = core.read_model(xml_files[0])
        input_shape = [int(dimension) for dimension in model.input(0).get_partial_shape().to_shape()]
        if len(input_shape) != 4 or input_shape[2] != input_shape[3]:
            raise ValueError(f"expected a square 1x3xNxN input, got {input_shape}")
        self.input_size = input_shape[2]
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if threads is not None:
            config["INFERENCE_NUM_THREADS"] = str(threads)
        self._compiled = core.compile_model(model, "CPU", config)
        self._request = self._compiled.create_infer_request()
        self.confidence = confidence
        self._letterboxes: dict = {}
        self.detect(np.zeros((480, 640, 3), np.uint8))  # warm-up: the first call is slow

    def detect(self, frame_bgr: np.ndarray) -> List[ScoredBox]:
        """Person boxes (x0, y0, x1, y1) in the frame's pixels, each with its confidence, best first."""
        frame_height, frame_width = frame_bgr.shape[:2]
        letterbox = self._letterboxes.get((frame_height, frame_width))
        if letterbox is None:
            letterbox = self._letterboxes[(frame_height, frame_width)] = Letterbox(
                frame_height, frame_width, self.input_size
            )
        blob = cv2.dnn.blobFromImage(letterbox.apply(frame_bgr), 1 / 255.0, swapRB=True)  # 1x3xNxN RGB, 0..1
        predictions = self._request.infer({0: blob})[self._compiled.output(0)][0].T  # anchors x (4 box + classes)
        return person_boxes(predictions, self.confidence, letterbox, frame_height, frame_width)


def person_boxes(
    predictions: np.ndarray, confidence: float, letterbox: Letterbox, frame_height: int, frame_width: int
) -> List[ScoredBox]:
    """Ultralytics' post-processing for one class: rows of (centre x, centre y, width, height, class scores...)."""
    class_scores = predictions[:, 4:]
    best_class = class_scores.argmax(axis=1)
    person_score = class_scores[:, PERSON_CLASS]
    keep = (best_class == PERSON_CLASS) & (person_score >= confidence)
    if not keep.any():
        return []
    centre_x, centre_y, width, height = predictions[keep, :4].T
    boxes_xyxy = np.stack(
        [centre_x - width / 2, centre_y - height / 2, centre_x + width / 2, centre_y + height / 2], 1
    )
    scores = person_score[keep]
    kept = cv2.dnn.NMSBoxes(
        np.stack([boxes_xyxy[:, 0], boxes_xyxy[:, 1], width, height], 1).tolist(),
        scores.tolist(),
        confidence,
        NMS_IOU_THRESHOLD,
    )
    indices = np.asarray(kept, dtype=int).ravel()
    indices = indices[np.argsort(-scores[indices])]
    in_frame = letterbox.to_frame(boxes_xyxy[indices], frame_height, frame_width)
    return [
        ((int(box[0]), int(box[1]), int(box[2]), int(box[3])), float(score))
        for box, score in zip(in_frame, scores[indices], strict=True)
    ]
