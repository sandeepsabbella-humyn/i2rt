"""Find the wrapped gifts on the table from the wrist camera, and where they are in the arm base frame.

No trained detector: gifts are whatever differs from a photo of the **empty table** taken from the same observe pose
(``set_reference``; the perception service's ``--save-gift-reference``). That suits wrapped boxes of any paper, and
needs a table that looks the same with and without them (same light, nothing else moved). A pixel differs if its
colour (CIELAB) is more than ``colour_difference_threshold`` from the empty table's; specks and holes are cleaned away,
and each changed area not cut by the image's edge is one candidate.

A gift counts only if its centre lies in the **search square**: centred on the tool centre's spot on the table and as
large as the image allows, so it reaches the image's nearest edge and no further on the others. An optional **pick
region** (a rectangle on the table, base frame) keeps only the gifts whose centre lies in it. Gifts are reported
nearest first to the **tool centre** at the observe pose (``grasp_site``, the fingertip midpoint).

A single camera cannot measure depth, so every gift is taken to be ``gift_height`` tall. Seen at an angle, a box's
outline is its top face plus one or two sides. Projected onto the top faces' plane (z = table + height) that outline
is too big on the side nearest the camera; projected onto the table it is too big on the far side. The box's
footprint is where the two projections overlap, which removes the side faces' bias for a box of the assumed height.

Limits: gifts that touch in the image merge into one area (too big, so usually refused by ``max_gift_side``); keep
them a few centimetres apart. A gift's shadow changes the table too, so it widens the area on the shadow's side.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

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
    pick_region_min: Optional[Tuple[float, float]] = None
    """(x, y) of the pick region's corner nearest the base's -x/-y, metres, base frame. Given with pick_region_max,
    only gifts whose centre lies in that rectangle count; None: every gift in view."""
    pick_region_max: Optional[Tuple[float, float]] = None
    min_gift_side: float = 0.03
    """Outlines with a side shorter than this (metres) are ignored: shadows, crumbs, noise."""
    max_gift_side: float = 0.30
    """Outlines with a side longer than this are ignored: a hand, an arm, a moved table cloth."""
    colour_difference_threshold: float = 25.0
    """How different (CIELAB distance) a pixel must be from the empty table to belong to a gift."""
    same_pose_tolerance_metres: float = 0.003
    """How far the camera may be from where the empty-table photo was taken: the photos must line up pixel for pixel."""


CLEANING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
"""Changed areas are opened (specks go) and closed (holes fill) with this."""
MIN_AREA_PIXELS = 400
"""Changed areas smaller than this are specks and not outlines worth projecting."""
CUT_BY_THE_EDGE_FRACTION = 0.02
"""An area reaching this close to the image's edge (a fraction of its height) is cut by it: the table, the floor, the
gripper jaws, a gift only partly in view."""


def _to_lab(image_bgr: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    return cv2.cvtColor(blurred.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _inset(image_shape: Tuple[int, int], margin_fraction: float) -> Tuple[int, int, int, int]:
    """(left, top, right, bottom) pixels of the image less a margin on every side, a fraction of its height."""
    image_height, image_width = image_shape
    margin = max(2, round(margin_fraction * image_height))
    return margin, margin, image_width - margin, image_height - margin


def _convex_overlap(first: np.ndarray, second: np.ndarray) -> Optional[np.ndarray]:
    """The overlap of the convex hulls of two polygons (N, 2): ``first``'s hull clipped by each side of ``second``'s
    (Sutherland-Hodgman). None if they do not overlap."""
    overlap = cv2.convexHull(first.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    clip = cv2.convexHull(second.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if cv2.contourArea(clip.astype(np.float32), oriented=True) < 0:
        clip = clip[::-1]  # anticlockwise, so "inside" is to the left of every side
    for side_start, side_end in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        side = side_end - side_start
        left_of_side = side[0] * (overlap[:, 1] - side_start[1]) - side[1] * (overlap[:, 0] - side_start[0])
        clipped = []
        for index in range(len(overlap)):
            point, next_point = overlap[index], overlap[(index + 1) % len(overlap)]
            point_inside, next_inside = left_of_side[index] >= 0, left_of_side[(index + 1) % len(overlap)] >= 0
            if point_inside:
                clipped.append(point)
            if point_inside != next_inside:
                along = left_of_side[index] / (left_of_side[index] - left_of_side[(index + 1) % len(overlap)])
                clipped.append(point + along * (next_point - point))
        if len(clipped) < 3:
            return None
        overlap = np.array(clipped)
    return overlap


def combine_searches(
    searches: Sequence[List[GiftSighting]], tool_centre: np.ndarray, match_metres: float = 0.03
) -> List[GiftSighting]:
    """The gifts seen in at least half of ``searches`` (one list per frame), each averaged over the frames it was seen
    in, nearest to ``tool_centre`` first. A sighting is the same gift as another if their centres are within
    ``match_metres``; a gift found in only some frames (an outline that closes in one frame and not the next) still
    counts, and one seen in a frame or two (noise) does not."""
    groups: List[List[GiftSighting]] = []
    for sightings in searches:
        for sighting in sightings:
            centre = np.array(sighting.position[:2])
            nearest = min(
                groups,
                key=lambda group: float(np.linalg.norm(np.mean([s.position[:2] for s in group], axis=0) - centre)),
                default=None,
            )
            if nearest is not None and np.linalg.norm(np.mean([s.position[:2] for s in nearest], axis=0) - centre) <= (
                match_metres
            ):
                nearest.append(sighting)
            else:
                groups.append([sighting])
    gifts = []
    for group in groups:
        if 2 * len(group) < len(searches):
            continue
        doubled_yaws = np.array(
            [2.0 * sighting.yaw_radians for sighting in group]
        )  # a box's yaw repeats every 180 deg
        yaw = 0.5 * math.atan2(float(np.sin(doubled_yaws).mean()), float(np.cos(doubled_yaws).mean()))
        position = np.mean([sighting.position for sighting in group], axis=0)
        size = np.mean([sighting.size_metres for sighting in group], axis=0)
        gifts.append(
            GiftSighting(
                position=(float(position[0]), float(position[1]), float(position[2])),
                yaw_radians=yaw,
                size_metres=(float(size[0]), float(size[1])),
            )
        )
    return sorted(gifts, key=lambda gift: float(np.linalg.norm(np.array(gift.position) - tool_centre)))


class GiftFinder:
    def __init__(self, camera: WristCamera, config: GiftFinderConfig) -> None:
        self._camera = camera
        self._config = config
        self._reference: Optional[Tuple[np.ndarray, np.ndarray]] = None
        """(CIELAB image, tool pose) of the empty table."""

    def set_reference(self, empty_table_bgr: np.ndarray, tool_pose: np.ndarray) -> None:
        """Remember the empty table as seen from ``tool_pose`` (the observe pose)."""
        self._reference = (_to_lab(empty_table_bgr), np.asarray(tool_pose, float).copy())

    @property
    def has_reference(self) -> bool:
        return self._reference is not None

    def search_area(self, image_shape: Tuple[int, int], tool_pose: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """(left, top, right, bottom) pixels of the square a gift's centre must be in (the yellow square in the
        preview): centred on the tool centre's spot on the gifts' top plane, reaching the image's nearest edge less the
        strip where an area is cut by it. None if that spot is out of view."""
        tool_centre = np.asarray(tool_pose, float)[:3, 3]
        spot = [tool_centre[0], tool_centre[1], self._config.table_height + self._config.gift_height]
        column, row = self._camera.project(np.array(spot), tool_pose)[0]
        image_height, image_width = image_shape
        cut_by_the_edge = CUT_BY_THE_EDGE_FRACTION * image_height
        half_side = min(column, row, image_width - column, image_height - row) - cut_by_the_edge
        if not half_side > 0:
            return None
        return round(column - half_side), round(row - half_side), round(column + half_side), round(row + half_side)

    def find(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[GiftSighting]:
        """Every gift in the search square (and the pick region, if one is set), nearest to the tool centre
        (``tool_pose``'s origin) first."""
        return self.find_with_outlines(image_bgr, tool_pose)[0]

    def find_with_outlines(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray
    ) -> Tuple[List[GiftSighting], List[np.ndarray]]:
        """As ``find``, with the outline of every changed area considered (for the preview). Raises ValueError without
        an empty-table photo, or with the camera elsewhere than where it was taken."""
        search_area = self.search_area(image_bgr.shape[:2], tool_pose)
        outlines = self.outlines(image_bgr, tool_pose)
        top_height = self._config.table_height + self._config.gift_height
        gifts = []
        for outline in outlines:
            if search_area is None:
                break
            left, top, right, bottom = search_area
            centre_column, centre_row = outline.mean(axis=0)
            if not (left <= centre_column <= right and top <= centre_row <= bottom):
                continue
            footprint = self._footprint(outline, tool_pose, top_height)
            if footprint is None:
                continue
            corners = cv2.boxPoints(cv2.minAreaRect(footprint.astype(np.float32))).astype(float)
            gift = self._sighting_from_corners(corners, top_height)
            if gift is not None and self._in_pick_region(gift):
                gifts.append(gift)
        tool_centre = np.asarray(tool_pose, float)[:3, 3]
        gifts.sort(key=lambda gift: float(np.linalg.norm(np.array(gift.position) - tool_centre)))
        return gifts, [np.round(outline).astype(np.int32).reshape(-1, 1, 2) for outline in outlines]

    def outlines(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[np.ndarray]:
        """The convex outline ((N, 2) pixels) of every area that differs from the empty table and is not cut by the
        image's edge."""
        if self._reference is None:
            raise ValueError("no empty-table photo: run with --gift-reference (take it with --save-gift-reference)")
        reference_lab, reference_pose = self._reference
        camera_moved = float(np.linalg.norm(np.asarray(tool_pose)[:3, 3] - reference_pose[:3, 3]))
        if camera_moved > self._config.same_pose_tolerance_metres:
            raise ValueError(
                f"the camera is {camera_moved * 1000:.1f} mm from where the empty-table photo was taken: retake it "
                "from this observe pose"
            )
        difference = np.linalg.norm(_to_lab(image_bgr) - reference_lab, axis=2)
        changed = (difference > self._config.colour_difference_threshold).astype(np.uint8)
        changed = cv2.morphologyEx(cv2.morphologyEx(changed, cv2.MORPH_OPEN, CLEANING), cv2.MORPH_CLOSE, CLEANING)
        left, top, right, bottom = _inset(changed.shape, CUT_BY_THE_EDGE_FRACTION)
        contours, _ = cv2.findContours(changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outlines = []
        for contour in contours:
            column, row, width, height = cv2.boundingRect(contour)
            if column < left or row < top or column + width > right or row + height > bottom:
                continue  # cut by the image's edge (or the jaws, the table's edge): the outline is incomplete
            if cv2.contourArea(contour) < MIN_AREA_PIXELS:
                continue
            outlines.append(cv2.convexHull(contour).reshape(-1, 2).astype(float))
        return outlines

    def draw(self, frame: np.ndarray, gifts: List[GiftSighting], tool_pose: np.ndarray) -> None:
        """Draw the search area and the pick region, if set (yellow), and each gift's top face (green, numbered in pick
        order) on the frame, in place."""
        search_area = self.search_area(frame.shape[:2], tool_pose)
        if search_area is not None:
            left, top, right, bottom = search_area
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 220, 220), 2)
        if self._config.pick_region_min is not None and self._config.pick_region_max is not None:
            (x0, y0), (x1, y1) = self._config.pick_region_min, self._config.pick_region_max
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            pixels = self._camera.project(np.column_stack([corners, np.full(4, self._config.table_height)]), tool_pose)
            if not np.isnan(pixels).any():
                cv2.polylines(frame, [np.round(pixels).astype(np.int32)], True, (0, 220, 220), 2)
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

    def _in_pick_region(self, gift: GiftSighting) -> bool:
        if self._config.pick_region_min is None or self._config.pick_region_max is None:
            return True
        (x0, y0), (x1, y1) = self._config.pick_region_min, self._config.pick_region_max
        return x0 <= gift.position[0] <= x1 and y0 <= gift.position[1] <= y1

    def _footprint(self, outline_pixels: np.ndarray, tool_pose: np.ndarray, top_height: float) -> Optional[np.ndarray]:
        """The (N, 2) footprint polygon in base-frame xy: the outline projected onto the top-face plane, intersected
        with the outline projected onto the table. None if either projection fails or they do not overlap."""
        origin, directions = self._camera.rays(outline_pixels, tool_pose)
        on_top_plane = intersect_with_horizontal_plane(origin, directions, top_height)[:, :2]
        on_table = intersect_with_horizontal_plane(origin, directions, self._config.table_height)[:, :2]
        if np.isnan(on_top_plane).any() or np.isnan(on_table).any():
            return None
        if min(cv2.minAreaRect(on_top_plane.astype(np.float32))[1]) < self._config.min_gift_side:
            return None  # the footprint lies within the top-plane projection, so it would be narrower still
        return _convex_overlap(on_top_plane, on_table)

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
