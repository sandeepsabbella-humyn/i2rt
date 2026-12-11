"""A region of interest in the camera image: only a person standing inside it starts a handover.

The region is a polygon in normalised image coordinates (0..1, x to the right, y down), so it does not depend on the
frame size. The camera sits at a fixed look pose while it waits, so a fixed image region is a fixed region of the room.
"""

from typing import Dict, Sequence, Tuple

import cv2
import numpy as np

PixelBox = Tuple[int, int, int, int]
"""(x0, y0, x1, y1) in pixels."""


def parse_roi(numbers: Sequence[float]) -> Tuple[Tuple[float, float], ...]:
    """The polygon's corners from a flat list: 4 numbers are a rectangle ``x0 y0 x1 y1``, 6 or more are the corners
    ``x y x y ...`` in order. Every number must be within 0..1. Raises ``ValueError`` naming what is wrong."""
    if len(numbers) == 4:
        x0, y0, x1, y1 = numbers
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"--roi rectangle needs x0 < x1 and y0 < y1, got {list(numbers)}")
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    elif len(numbers) >= 6 and len(numbers) % 2 == 0:
        corners = tuple((numbers[index], numbers[index + 1]) for index in range(0, len(numbers), 2))
    else:
        raise ValueError(
            f"--roi takes 4 numbers (a rectangle x0 y0 x1 y1) or an even count of 6 or more (polygon corners x y ...), "
            f"got {len(numbers)}"
        )
    if any(not 0.0 <= coordinate <= 1.0 for corner in corners for coordinate in corner):
        raise ValueError(f"--roi coordinates are fractions of the image, 0..1; got {list(numbers)}")
    return tuple((float(x), float(y)) for x, y in corners)


class RegionOfInterest:
    """Accepts a person box when the box's bottom-centre point (where the person meets the floor, or the table edge
    that hides their legs) is inside the polygon and at least ``min_overlap`` of the box's area lies inside it. The
    detector still runs on the whole frame, so a person half in view is still recognised as a person; this only
    decides whether they count."""

    def __init__(self, corners: Sequence[Tuple[float, float]], min_overlap: float = 0.5) -> None:
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError(f"--roi-min-overlap is a fraction, 0..1; got {min_overlap}")
        self.corners = tuple(corners)
        self.min_overlap = min_overlap
        self._masks: Dict[Tuple[int, int], np.ndarray] = {}

    def mask(self, frame_width: int, frame_height: int) -> np.ndarray:
        """The region as a boolean image of the frame's size, cached per size."""
        if (frame_width, frame_height) not in self._masks:
            mask = np.zeros((frame_height, frame_width), np.uint8)
            cv2.fillPoly(mask, [self.pixel_corners(frame_width, frame_height)], 1)
            self._masks[(frame_width, frame_height)] = mask.astype(bool)
        return self._masks[(frame_width, frame_height)]

    def pixel_corners(self, frame_width: int, frame_height: int) -> np.ndarray:
        return np.array(
            [[round(x * (frame_width - 1)), round(y * (frame_height - 1))] for x, y in self.corners], np.int32
        )

    def overlap(self, box: PixelBox, frame_width: int, frame_height: int) -> float:
        """The fraction of the box's area inside the region."""
        left, top = max(box[0], 0), max(box[1], 0)
        right, bottom = min(box[2], frame_width), min(box[3], frame_height)
        if right <= left or bottom <= top:
            return 0.0
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        return float(self.mask(frame_width, frame_height)[top:bottom, left:right].sum()) / box_area

    def accepts(self, box: PixelBox, frame_width: int, frame_height: int) -> bool:
        bottom_centre_x = min(max((box[0] + box[2]) // 2, 0), frame_width - 1)
        bottom_centre_y = min(max(box[3] - 1, 0), frame_height - 1)
        bottom_centre_inside = bool(self.mask(frame_width, frame_height)[bottom_centre_y, bottom_centre_x])
        return bottom_centre_inside and self.overlap(box, frame_width, frame_height) >= self.min_overlap

    def draw(self, frame: np.ndarray) -> None:
        """Outline the region on ``frame`` (BGR, in place)."""
        frame_height, frame_width = frame.shape[:2]
        cv2.polylines(frame, [self.pixel_corners(frame_width, frame_height)], True, (255, 200, 0), 2)
