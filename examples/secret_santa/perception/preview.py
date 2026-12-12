"""The perception service's one preview window: the wrist camera's frame with what the current phase found drawn on it.

Each processed frame is drawn with its own detections, so the drawing never lags the picture: person boxes and the
region of interest while the arm waits for or re-checks the person, the pick region and the gifts at the observe pose,
and the hand's landmarks and palm while it looks for and follows the hand.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import cv2
import numpy as np
from link.protocol import HandSighting

from perception.person_trigger import PersonDetection
from perception.roi import RegionOfInterest

WINDOW_NAME = "secret santa perception"
PREVIEW_MAX_WIDTH = 960
"""A 1920x1080 camera is shown at half size, so the window fits a laptop screen."""

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip
"""MediaPipe's 21 hand landmarks: wrist, then thumb, index, middle, ring and little finger, base to tip."""

# BGR
COUNTED_GREEN = (0, 255, 0)
NOT_COUNTED_ORANGE = (0, 165, 255)
REGION_BLUE = (255, 200, 0)
GIFT_MAGENTA = (255, 0, 255)
LABEL_CYAN = (255, 255, 0)
PROBLEM_RED = (0, 0, 255)


@dataclass
class FrameOverlay:
    """What one processed frame showed, in that frame's pixels."""

    phase: str
    people: List[PersonDetection] = field(default_factory=list)
    region_of_interest: Optional[RegionOfInterest] = None
    pick_region_pixels: Optional[np.ndarray] = None
    """(4, 2) corners of the pick region on the table."""
    gift_outlines: List[np.ndarray] = field(default_factory=list)
    """(4, 2) corners of each gift's top face, nearest gift first."""
    hand_pixels: Optional[np.ndarray] = None
    """(21, 2) landmarks of the hand being tracked."""
    hand: Optional[HandSighting] = None
    palm_pixel: Optional[np.ndarray] = None
    problem: str = ""


def draw_people(frame: np.ndarray, detections: Sequence[PersonDetection], roi: Optional[RegionOfInterest]) -> None:
    """Person boxes with their confidence (green if they count, orange if not) and the ROI, on ``frame`` in place."""
    if roi is not None:
        roi.draw(frame)
    for detection in detections:
        left, top, right, bottom = detection.box
        colour = COUNTED_GREEN if detection.counts else NOT_COUNTED_ORANGE
        cv2.rectangle(frame, (left, top), (right, bottom), colour, 3)
        label = f"person {detection.confidence:.2f}" + ("" if detection.counts else " (not counted)")
        cv2.putText(frame, label, (left, max(top - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)


def _polygon(frame: np.ndarray, corners: np.ndarray, colour: tuple, thickness: int) -> None:
    if corners is not None and np.isfinite(corners).all():
        cv2.polylines(frame, [np.round(corners).astype(np.int32)], True, colour, thickness)


def _draw_hand(frame: np.ndarray, overlay: FrameOverlay) -> None:
    flat_open = overlay.hand is not None and overlay.hand.is_flat_open
    colour = COUNTED_GREEN if flat_open else NOT_COUNTED_ORANGE
    if overlay.hand_pixels is not None:
        points = np.round(overlay.hand_pixels).astype(np.int32)
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, tuple(points[start]), tuple(points[end]), colour, 3)
        for point in points:
            cv2.circle(frame, tuple(point), 5, colour, -1)
    if overlay.palm_pixel is not None and np.isfinite(overlay.palm_pixel).all():
        centre = tuple(np.round(overlay.palm_pixel).astype(int))
        cv2.circle(frame, centre, 14, colour, 3)
    if overlay.hand is not None:
        hand = overlay.hand
        text = (
            f"palm {'flat, open' if hand.is_flat_open else 'not flat'}, still {hand.still_for_seconds:.1f} s, "
            f"{hand.palm_width_metres * 100:.1f} cm wide ({hand.depth_source.replace('_', ' ')})"
        )
        cv2.putText(frame, text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)


def draw_overlay(image_bgr: np.ndarray, overlay: FrameOverlay, status: str = "") -> np.ndarray:
    """A copy of the frame with the overlay drawn on it."""
    frame = image_bgr.copy()
    if overlay.people or overlay.region_of_interest is not None:
        draw_people(frame, overlay.people, overlay.region_of_interest)
    if overlay.pick_region_pixels is not None:
        _polygon(frame, overlay.pick_region_pixels, REGION_BLUE, 2)
    for rank, outline in enumerate(overlay.gift_outlines):
        _polygon(frame, outline, GIFT_MAGENTA, 4 if rank == 0 else 2)
        if rank == 0 and np.isfinite(outline).all():
            corner = np.round(outline.min(axis=0)).astype(int)
            cv2.putText(frame, "nearest", (int(corner[0]), max(int(corner[1]) - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, GIFT_MAGENTA, 2)  # fmt: skip
    _draw_hand(frame, overlay)
    cv2.putText(frame, f"{overlay.phase}  {status}".strip(), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, LABEL_CYAN, 2)
    if overlay.problem:
        cv2.putText(frame, overlay.problem, (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, PROBLEM_RED, 2)
    return frame


class PreviewWindow:
    """The one window. ``show`` draws and returns at once (it does not wait for a key)."""

    def __init__(self) -> None:
        self.is_open = False

    def show(self, image_bgr: np.ndarray, overlay: FrameOverlay, status: str = "") -> None:
        frame = draw_overlay(image_bgr, overlay, status)
        scale = min(1.0, PREVIEW_MAX_WIDTH / frame.shape[1])
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW_NAME, frame)
        cv2.waitKey(1)
        self.is_open = True

    def close(self) -> None:
        if self.is_open:
            cv2.destroyWindow(WINDOW_NAME)
            cv2.waitKey(1)
            self.is_open = False
