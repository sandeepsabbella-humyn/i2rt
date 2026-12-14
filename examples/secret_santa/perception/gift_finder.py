"""Find the wrapped gifts on the table from the wrist camera, and where they are in the arm base frame.

No trained detector: gifts are whatever differs from a photo of the **empty table** taken from the same observe pose
(``set_reference``), inside the **pick region** (a rectangle on the table, base frame). That suits wrapped boxes of any
paper, and needs a table that looks the same with and without them (same light, nothing else moved).

Seen at an angle, a box's outline is its top face plus one or two sides. Projected onto the top faces' plane
(z = table + height) that outline is too big on the side nearest the camera; projected onto the table it is too big on
the far side. The box's footprint is where the two projections overlap, which removes the side faces' bias for a box of
the right height. From one view the height cannot be measured, so it is taken to be ``gift_height`` (``find``). From
**two views** (two observe poses, each with its own empty-table photo) it can: at a wrong height each view's footprint
is shifted toward its own camera, so the two disagree, and the height at which they agree is the box's
(``find_from_two_views``).

Limits: gifts that touch in the image merge into one outline (too big, so usually refused by ``max_gift_side``); keep
them a few centimetres apart. A gift cut by the image's edge is ignored, since its outline is incomplete.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from link.protocol import GiftSighting

from perception.camera_model import WristCamera, intersect_with_horizontal_plane


@dataclass
class GiftFinderConfig:
    table_height: float = 0.0
    """Table top z in the arm base frame, metres."""
    gift_height: float = 0.06
    """The gifts' height, metres: their top faces are taken to be at table_height + gift_height."""
    pick_region_min: Tuple[float, float] = (0.15, -0.45)
    """(x, y) of the pick region's corner nearest the base's -x/-y, metres, base frame."""
    pick_region_max: Tuple[float, float] = (0.50, -0.10)
    min_gift_side: float = 0.03
    """Outlines with a side shorter than this (metres) are ignored: shadows, crumbs, noise."""
    max_gift_side: float = 0.30
    """Outlines with a side longer than this are ignored: a hand, an arm, a moved table cloth."""
    colour_difference_threshold: float = 25.0
    """How different (CIE Lab distance) a pixel must be from the empty table to belong to a gift."""
    same_pose_tolerance_metres: float = 0.003
    """How far the camera may be from where the reference was taken; the photos must line up pixel for pixel."""
    min_gift_height: float = 0.005
    max_gift_height: float = 0.12
    """The heights searched when two views measure a gift's height, metres."""
    same_gift_metres: float = 0.05
    """Outlines from the two views whose footprints are this close (at ``gift_height``) are the same gift."""


HEIGHT_STEP_METRES = 0.001


FOOTPRINT_GRID_METRES = 0.001
"""Cell size of the grid on the table the two projections are intersected on."""


def _polygon_overlap(first: np.ndarray, second: np.ndarray) -> Optional[np.ndarray]:
    """The overlap of two convex polygons (N, 2), drawn on a 1 mm grid (``cv2.intersectConvexConvex`` misses overlaps
    of nearly coincident edges). None if they do not overlap."""
    both = np.vstack([first, second])
    origin = both.min(axis=0)
    cells = np.ceil((both.max(axis=0) - origin) / FOOTPRINT_GRID_METRES).astype(int) + 2
    masks = []
    for polygon in (first, second):
        mask = np.zeros((cells[1], cells[0]), np.uint8)
        cv2.fillConvexPoly(mask, np.round((polygon - origin) / FOOTPRINT_GRID_METRES).astype(np.int32), 1)
        masks.append(mask)
    contours, _ = cv2.findContours(masks[0] & masks[1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    return largest.reshape(-1, 2) * FOOTPRINT_GRID_METRES + origin


def _side_lengths(corners_xy: np.ndarray) -> np.ndarray:
    """A rectangle's (long, short) side lengths, from its four corners in order."""
    sides = sorted([np.linalg.norm(corners_xy[1] - corners_xy[0]), np.linalg.norm(corners_xy[2] - corners_xy[1])])
    return np.array(sides[::-1])


class GiftFinder:
    def __init__(self, camera: WristCamera, config: GiftFinderConfig) -> None:
        self._camera = camera
        self._config = config
        self._references: List[Tuple[np.ndarray, np.ndarray]] = []
        """(Lab image, tool pose) of the empty table, one per observe pose."""

    def set_reference(self, empty_table_bgr: np.ndarray, tool_pose: np.ndarray) -> None:
        """Remember the empty table as seen from ``tool_pose`` (the observe pose), forgetting any other."""
        self._references = []
        self.add_reference(empty_table_bgr, tool_pose)

    def add_reference(self, empty_table_bgr: np.ndarray, tool_pose: np.ndarray) -> None:
        """Remember the empty table as seen from one more observe pose."""
        self._references.append((self._to_lab(empty_table_bgr), np.asarray(tool_pose, float).copy()))

    @property
    def config(self) -> GiftFinderConfig:
        return self._config

    @property
    def reference_count(self) -> int:
        return len(self._references)

    def reference_index(self, tool_pose: np.ndarray) -> Optional[int]:
        """Which observe pose's photo ``tool_pose`` sees the table from (within ``same_pose_tolerance_metres``)."""
        distances = [np.linalg.norm(np.asarray(tool_pose)[:3, 3] - pose[:3, 3]) for _, pose in self._references]
        if not distances or min(distances) > self._config.same_pose_tolerance_metres:
            return None
        return int(np.argmin(distances))

    @staticmethod
    def _to_lab(image_bgr: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
        return cv2.cvtColor(blurred.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    def pick_region_pixels(self, tool_pose: np.ndarray) -> np.ndarray:
        """The pick region's four corners on the table, (4, 2) pixels; NaN for a corner behind the camera."""
        (x0, y0), (x1, y1) = self._config.pick_region_min, self._config.pick_region_max
        corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
        corners[:, 2] = self._config.table_height
        return self._camera.project(corners, tool_pose)

    def pick_region_mask(self, tool_pose: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """The pick region as seen in the image: a boolean mask."""
        pixels = self.pick_region_pixels(tool_pose)
        mask = np.zeros(image_shape, np.uint8)
        if not np.isnan(pixels).any():
            cv2.fillPoly(mask, [np.round(pixels).astype(np.int32)], 1)
        return mask.astype(bool)

    def gift_mask(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        """Pixels that differ from the empty table, inside the pick region, cleaned of specks and holes."""
        if not self._references:
            raise ValueError("no reference: call set_reference with the empty table first")
        index = self.reference_index(tool_pose)
        if index is None:
            camera_moved = min(
                np.linalg.norm(np.asarray(tool_pose)[:3, 3] - pose[:3, 3]) for _, pose in self._references
            )
            raise ValueError(
                f"the camera is {camera_moved * 1000:.1f} mm from where the empty-table reference was taken; "
                "find gifts from the same observe pose"
            )
        difference = np.linalg.norm(self._to_lab(image_bgr) - self._references[index][0], axis=2)
        mask = (difference > self._config.colour_difference_threshold).astype(np.uint8)
        mask &= self.pick_region_mask(tool_pose, mask.shape).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel).astype(bool)

    def outlines(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[np.ndarray]:
        """The convex outline (N, 2 pixels) of every changed area in the pick region not cut by the image's edge."""
        mask = self.gift_mask(image_bgr, tool_pose).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        image_height, image_width = mask.shape
        outlines = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if left <= 1 or top <= 1 or left + width >= image_width - 1 or top + height >= image_height - 1:
                continue  # cut by the image's edge: the outline is incomplete
            outlines.append(cv2.convexHull(contour).reshape(-1, 2).astype(float))
        return outlines

    def _footprint_rectangle(
        self, outline_pixels: np.ndarray, tool_pose: np.ndarray, top_height: float
    ) -> Optional[np.ndarray]:
        """The (4, 2) corners of the footprint's bounding rectangle in base-frame xy, for a box ``top_height`` up."""
        footprint = self._footprint(outline_pixels, tool_pose, top_height)
        if footprint is None:
            return None
        return cv2.boxPoints(cv2.minAreaRect(footprint.astype(np.float32))).astype(float)

    def find(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[GiftSighting]:
        """Every gift in the pick region, nearest to the arm base first, each taken to be ``gift_height`` tall."""
        top_height = self._config.table_height + self._config.gift_height
        gifts = []
        for outline in self.outlines(image_bgr, tool_pose):
            corners_xy = self._footprint_rectangle(outline, tool_pose, top_height)
            gift = self._sighting_from_corners(corners_xy, top_height) if corners_xy is not None else None
            if gift is not None:
                gifts.append(gift)
        return sorted(gifts, key=lambda gift: math.hypot(gift.position[0], gift.position[1]))

    def find_from_two_views(
        self, first: Tuple[List[np.ndarray], np.ndarray], second: Tuple[List[np.ndarray], np.ndarray]
    ) -> List[GiftSighting]:
        """Every gift seen from both observe poses, its height measured: ``first`` and ``second`` are each view's
        ``outlines`` and the tool pose they were seen from. Nearest to the arm base first."""
        config = self._config
        assumed_top = config.table_height + config.gift_height
        second_centres = []
        for outline in second[0]:
            corners_xy = self._footprint_rectangle(outline, second[1], assumed_top)
            second_centres.append(corners_xy.mean(axis=0) if corners_xy is not None else None)
        gifts = []
        for first_outline in first[0]:
            corners_xy = self._footprint_rectangle(first_outline, first[1], assumed_top)
            if corners_xy is None:
                continue
            distances = [
                np.linalg.norm(centre - corners_xy.mean(axis=0)) if centre is not None else np.inf
                for centre in second_centres
            ]
            if not distances or min(distances) > config.same_gift_metres:
                continue
            gift = self._measure_height(first_outline, first[1], second[0][int(np.argmin(distances))], second[1])
            if gift is not None:
                gifts.append(gift)
        return sorted(gifts, key=lambda gift: math.hypot(gift.position[0], gift.position[1]))

    def _measure_height(
        self, first_outline: np.ndarray, first_pose: np.ndarray, second_outline: np.ndarray, second_pose: np.ndarray
    ) -> Optional[GiftSighting]:
        """The height at which the two views' footprints agree best (centre and side lengths), and the gift there."""
        config = self._config
        best: Optional[Tuple[float, np.ndarray, float]] = None
        heights = np.arange(config.min_gift_height, config.max_gift_height + 1e-9, HEIGHT_STEP_METRES)
        for height in heights:
            top_height = config.table_height + float(height)
            first_corners = self._footprint_rectangle(first_outline, first_pose, top_height)
            second_corners = self._footprint_rectangle(second_outline, second_pose, top_height)
            if first_corners is None or second_corners is None:
                continue
            disagreement = float(np.linalg.norm(first_corners.mean(axis=0) - second_corners.mean(axis=0))) + float(
                np.abs(_side_lengths(first_corners) - _side_lengths(second_corners)).sum()
            )
            if best is None or disagreement < best[2]:
                best = (top_height, second_corners, disagreement)
        if best is None:
            return None
        return self._sighting_from_corners(best[1], best[0])

    def _footprint(self, outline_pixels: np.ndarray, tool_pose: np.ndarray, top_height: float) -> Optional[np.ndarray]:
        """The (N, 2) footprint polygon in base-frame xy: the outline projected onto the top-face plane, intersected
        with the outline projected onto the table. None if either projection fails or they do not overlap."""
        origin, directions = self._camera.rays(outline_pixels, tool_pose)
        on_top_plane = intersect_with_horizontal_plane(origin, directions, top_height)[:, :2]
        on_table = intersect_with_horizontal_plane(origin, directions, self._config.table_height)[:, :2]
        if np.isnan(on_top_plane).any() or np.isnan(on_table).any():
            return None
        return _polygon_overlap(on_top_plane, on_table)

    def _sighting_from_corners(self, corners_xy: np.ndarray, top_height: float) -> Optional[GiftSighting]:
        side_a, side_b = corners_xy[1] - corners_xy[0], corners_xy[2] - corners_xy[1]
        long_side, short_side = (
            (side_a, side_b) if np.linalg.norm(side_a) >= np.linalg.norm(side_b) else (side_b, side_a)
        )
        length, width = float(np.linalg.norm(long_side)), float(np.linalg.norm(short_side))
        if width < self._config.min_gift_side or length > self._config.max_gift_side:
            return None
        yaw = math.atan2(long_side[1], long_side[0])
        if yaw > math.pi / 2:  # a box's long side has no front: keep the yaw in (-90, 90] degrees
            yaw -= math.pi
        elif yaw <= -math.pi / 2:
            yaw += math.pi
        centre = corners_xy.mean(axis=0)
        return GiftSighting(
            position=(float(centre[0]), float(centre[1]), top_height),
            yaw_radians=yaw,
            size_metres=(length, width),
        )
