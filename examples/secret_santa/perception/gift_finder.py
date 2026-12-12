"""Find the wrapped gifts on the table from the wrist camera, and where they are in the arm base frame.

No trained detector and no reference photo: nothing but gifts is on the table, so a gift is any closed outline of
**edges** inside the **pick region** (a rectangle on the table, base frame) whose footprint on the table is a
rectangle. Edges are Canny's, with thresholds from each frame's own brightness (Otsu), so the light may change.
Gaps in an outline are closed and the outline filled; specks, shadows' soft edges and anything that is not box-shaped
fall to the size and rectangle tests. The rectangle test runs on the table, after projection, where neither the fisheye
lens nor the camera's angle bends a box's sides.

Gifts are reported nearest first to the **tool centre** at the observe pose (``grasp_site``, the fingertip midpoint).

A single camera cannot measure depth, so every gift is taken to be ``gift_height`` tall. Seen at an angle, a box's
outline is its top face plus one or two sides. Projected onto the top faces' plane (z = table + height) that outline
is too big on the side nearest the camera; projected onto the table it is too big on the far side. The box's
footprint is where the two projections overlap, which removes the side faces' bias for a box of the assumed height.

Limits: gifts that touch in the image merge into one outline (too big or not rectangular, so refused); keep them a
few centimetres apart. A gift cut by the image's edge is ignored, since its outline is incomplete. A patterned table
cloth, or anything else on the table, gives edges too.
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
    min_rectangularity: float = 0.85
    """A footprint must fill at least this fraction of its smallest enclosing rectangle to count as a box."""
    edge_gap_pixels: int = 9
    """Gaps in an outline up to this wide are closed before it is filled."""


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


class GiftFinder:
    def __init__(self, camera: WristCamera, config: GiftFinderConfig) -> None:
        self._camera = camera
        self._config = config

    def pick_region_mask(self, tool_pose: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """The pick region as seen in the image: a boolean mask."""
        (x0, y0), (x1, y1) = self._config.pick_region_min, self._config.pick_region_max
        corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
        corners[:, 2] = self._config.table_height
        pixels = self._camera.project(corners, tool_pose)
        mask = np.zeros(image_shape, np.uint8)
        if not np.isnan(pixels).any():
            cv2.fillPoly(mask, [np.round(pixels).astype(np.int32)], 1)
        return mask.astype(bool)

    def gift_mask(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        """Closed edge outlines inside the pick region, filled, cleaned of specks."""
        grey = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        region = self.pick_region_mask(tool_pose, grey.shape)
        if not region.any():
            return region
        otsu_threshold, _ = cv2.threshold(grey[region], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = cv2.Canny(grey, otsu_threshold / 2, otsu_threshold)
        edges[~region] = 0
        gap = self._config.edge_gap_pixels
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros(grey.shape, np.uint8)
        cv2.drawContours(mask, contours, -1, 1, thickness=cv2.FILLED)
        speck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, speck).astype(bool)

    def find(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[GiftSighting]:
        """Every gift in the pick region, nearest to the tool centre (``tool_pose``'s origin) first."""
        mask = self.gift_mask(image_bgr, tool_pose).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        top_height = self._config.table_height + self._config.gift_height
        image_height, image_width = mask.shape
        gifts = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            if left <= 1 or top <= 1 or left + width >= image_width - 1 or top + height >= image_height - 1:
                continue  # cut by the image's edge: the outline is incomplete
            footprint = self._footprint(cv2.convexHull(contour).reshape(-1, 2).astype(float), tool_pose, top_height)
            if footprint is None:
                continue
            rectangle = cv2.minAreaRect(footprint.astype(np.float32))
            rectangle_area = rectangle[1][0] * rectangle[1][1]
            if rectangle_area <= 0 or cv2.contourArea(footprint.astype(np.float32)) < (
                self._config.min_rectangularity * rectangle_area
            ):
                continue  # not box-shaped
            corners_xy = cv2.boxPoints(rectangle).astype(float)
            gift = self._sighting_from_corners(corners_xy, top_height)
            if gift is not None:
                gifts.append(gift)
        tool_centre = np.asarray(tool_pose, float)[:3, 3]
        return sorted(gifts, key=lambda gift: float(np.linalg.norm(np.array(gift.position) - tool_centre)))

    def draw(self, frame: np.ndarray, gifts: List[GiftSighting], tool_pose: np.ndarray) -> None:
        """Draw the pick region (yellow) and each gift's top face (green, numbered in pick order) on the frame, in
        place."""
        region = self.pick_region_mask(tool_pose, frame.shape[:2]).astype(np.uint8)
        region_outline, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, region_outline, -1, (0, 220, 220), 2)
        for number, gift in enumerate(gifts, start=1):
            length, width = gift.size_metres
            along = np.array([math.cos(gift.yaw_radians), math.sin(gift.yaw_radians)])
            across = np.array([-along[1], along[0]])
            centre = np.array(gift.position[:2])
            corners = [
                [*(centre + sign_along * length / 2 * along + sign_across * width / 2 * across), gift.position[2]]
                for sign_along, sign_across in ((1, 1), (-1, 1), (-1, -1), (1, -1))
            ]
            pixels = self._camera.project(np.array(corners), tool_pose)
            if np.isnan(pixels).any():
                continue
            cv2.polylines(frame, [np.round(pixels).astype(np.int32)], True, (0, 255, 0), 3)
            label_at = tuple(int(value) for value in pixels.mean(axis=0))
            cv2.putText(frame, str(number), label_at, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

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
