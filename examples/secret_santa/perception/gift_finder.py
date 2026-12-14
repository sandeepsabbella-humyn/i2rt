"""Find the wrapped gifts on the table from the wrist camera, and where they are in the arm base frame.

No trained detector and no reference photo: nothing but gifts is on the table, so a gift is any area enclosed by
**edges**, anywhere in the camera's view, whose footprint on the table is a rectangle. Edges are Canny's on the
brightness with its local contrast evened out (CLAHE: a dark box in the arm's shade still has edges, and the light may
change), joined by edges of colour (a white box on pale wood differs more in colour than in brightness). Gaps in the
edges are closed, and every area they enclose is a candidate of its own, so boxes that touch, or a box with something
just behind it, stay apart.
An area that reaches the image's edge is cut by it and ignored: that is the table, the floor and the gripper jaws, and
a gift only partly in view. A gift counts only if its centre lies in the **search square**: centred on the tool
centre's spot on the table and as large as the image allows, so it reaches the image's nearest edge and no further
on the others; the room beyond the table, in the wide image's corners, is left out. Print on a face encloses areas too: holes in a face are filled, and an area inside another is dropped.
Specks, shadows' soft edges and anything that is not box-shaped fall to the size and rectangle tests. The rectangle
test runs on the table, after projection, where neither the fisheye lens nor the camera's angle bends a box's sides.
An optional **pick region** (a rectangle on the table, base frame) keeps only the gifts whose centre lies in it.

Gifts are reported nearest first to the **tool centre** at the observe pose (``grasp_site``, the fingertip midpoint).

A single camera cannot measure depth, so every gift is taken to be ``gift_height`` tall. Seen at an angle, a box's
outline is its top face plus one or two sides. Projected onto the top faces' plane (z = table + height) that outline
is too big on the side nearest the camera; projected onto the table it is too big on the far side. The box's
footprint is where the two projections overlap, which removes the side faces' bias for a box of the assumed height.

Edges also split one box into several areas: a side a different colour from the top, a ridge or a ribbon across the
top. An area that is not a gift on its own is joined to the neighbouring gift it makes the most rectangular gift with;
two areas that are each a gift on their own are never joined, so boxes that touch stay apart.

Limits: an edge that does not close (a top face the colour of the side next to it) joins two areas, so the shape is not
a rectangle and is refused; so is a box split into pieces that are each a rectangle (four quarters of a ribboned lid). Anything rectangular in view
counts, on the table or not: a gift off the table is left to the Jetson's reach check.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
    min_rectangularity: float = 0.85
    """A footprint must fill at least this fraction of its smallest enclosing rectangle to count as a box."""
    edge_gap_pixels: int = 9
    """Gaps in an outline up to this wide are closed before it is filled."""


EDGE_THICKENING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
"""Edges are thickened by this before the areas between them are found, so a thin gap does not join two areas."""
EDGE_PAD = EDGE_THICKENING.shape[0]
COLOUR_EDGE_THRESHOLDS = (10, 25)
"""Canny's thresholds on the colour channels (CIELAB a and b, 8-bit): they add the edges brightness misses, a white box
on pale wood. Colour varies far less than brightness across a frame, so fixed thresholds hold."""
LOCAL_CONTRAST = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
LIGHTNESS_EDGE_THRESHOLDS = (40, 80)
"""Canny's thresholds on the brightness (CIELAB L, 8-bit) once its local contrast is evened out (``LOCAL_CONTRAST``):
fixed, because a threshold from the whole frame's brightness moves with whatever else is in view (a white label, the
floor) and drops a pale box's edges on a pale table, or a dark box's in the arm's shade."""
NEIGHBOUR_REACH = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
"""Two areas are neighbours if this reaches from one to the other: across the edge between them, not across a gap."""
REJOINED_RECTANGULARITY_LOSS = 0.05
"""A face is joined to a gift only if the joined footprint is at most this much less rectangular than the gift's."""
MIN_AREA_PIXELS = 400
"""Enclosed areas smaller than this are specks (print, texture) and not outlines worth projecting."""
CUT_BY_THE_EDGE_FRACTION = 0.02
"""An area reaching this close to the image's edge (a fraction of its height) is cut by it: the table, the floor, the
gripper jaws, a gift only partly in view."""


def _inset(image_shape: Tuple[int, int], margin_fraction: float) -> Tuple[int, int, int, int]:
    """(left, top, right, bottom) pixels of the image less a margin on every side, a fraction of its height."""
    image_height, image_width = image_shape
    margin = max(2, round(margin_fraction * image_height))
    return margin, margin, image_width - margin, image_height - margin


@dataclass
class _Candidate:
    outline: np.ndarray
    """Pixels, as OpenCV contours hold them: (N, 1, 2) int32."""
    neighbours: Set[int]
    gift: Optional[GiftSighting]
    """The gift this outline is, None if it is not one: too small, too big or not box-shaped."""
    rectangularity: float


def _without_nested(outlines: Dict[int, np.ndarray], image_shape: Tuple[int, int]) -> Dict[int, np.ndarray]:
    """The outlines that do not lie within another (print on a face, which is itself an area enclosed by edges). They
    are filled in largest first; an outline at least 90% of whose points are already filled in lies within one."""
    filled = np.zeros(image_shape, np.uint8)
    outermost = set()
    for label, outline in sorted(outlines.items(), key=lambda item: -cv2.contourArea(item[1])):
        points = outline.reshape(-1, 2)
        if filled[points[:, 1], points[:, 0]].mean() >= 0.9:
            continue
        cv2.drawContours(filled, [outline], -1, 1, thickness=cv2.FILLED)
        outermost.add(label)
    return {label: outline for label, outline in outlines.items() if label in outermost}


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
        """Every gift in view (in the pick region, if one is set), nearest to the tool centre (``tool_pose``'s origin)
        first."""
        return self.find_with_outlines(image_bgr, tool_pose)[0]

    def find_with_outlines(
        self, image_bgr: np.ndarray, tool_pose: np.ndarray
    ) -> Tuple[List[GiftSighting], List[np.ndarray]]:
        """As ``find``, with the outline of every candidate considered (for the preview): each area enclosed by edges
        and not cut by the image's edge, holes (print) filled, with the faces of one box joined back together."""
        search_area = self.search_area(image_bgr.shape[:2], tool_pose)
        candidates = self._candidates(image_bgr, tool_pose)
        gifts = []
        for candidate in candidates:
            if search_area is None or candidate.gift is None or not self._in_pick_region(candidate.gift):
                continue
            left, top, right, bottom = search_area
            centre_column, centre_row = candidate.outline.reshape(-1, 2).mean(axis=0)
            if left <= centre_column <= right and top <= centre_row <= bottom:
                gifts.append(candidate.gift)
        tool_centre = np.asarray(tool_pose, float)[:3, 3]
        gifts.sort(key=lambda gift: float(np.linalg.norm(np.array(gift.position) - tool_centre)))
        return gifts, [candidate.outline for candidate in candidates]

    def _candidates(self, image_bgr: np.ndarray, tool_pose: np.ndarray) -> List[_Candidate]:
        candidates = {}
        for label, (outline, neighbours) in self._enclosed_areas(image_bgr).items():
            gift, rectangularity = self._as_gift(outline, tool_pose)
            candidates[label] = _Candidate(outline, neighbours, gift, rectangularity)
        return self._rejoin_faces(candidates, tool_pose)

    def _enclosed_areas(self, image_bgr: np.ndarray) -> Dict[int, Tuple[np.ndarray, Set[int]]]:
        """Each area enclosed by edges and not cut by the image's edge: its outer outline (holes filled) and the
        areas next to it, keyed by a label of its own. An area inside another (print on a face) is left out."""
        lightness, green_red, blue_yellow = cv2.split(
            cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
        )
        lightness = LOCAL_CONTRAST.apply(lightness)
        left, top, right, bottom = _inset(lightness.shape, CUT_BY_THE_EDGE_FRACTION)
        searched = np.zeros(lightness.shape, bool)
        searched[top:bottom, left:right] = True
        edges = cv2.Canny(lightness, *LIGHTNESS_EDGE_THRESHOLDS)
        for colour in (green_red, blue_yellow):
            edges |= cv2.Canny(colour, *COLOUR_EDGE_THRESHOLDS)
        gap = self._config.edge_gap_pixels
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
        edges = cv2.dilate(edges, EDGE_THICKENING)
        enclosed = (edges == 0) & searched
        count, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed.astype(np.uint8), connectivity=4)
        margin = cv2.dilate((~searched).astype(np.uint8), EDGE_THICKENING).astype(bool)
        reaches_the_border = set(np.unique(labels[margin & enclosed]).tolist())
        outlines = {}
        for label in range(1, count):
            if label in reaches_the_border or stats[label, cv2.CC_STAT_AREA] < MIN_AREA_PIXELS:
                continue
            column, row, width, height = stats[label, :4]
            first_column, first_row = max(0, column - EDGE_PAD), max(0, row - EDGE_PAD)
            nearby = labels[first_row : row + height + EDGE_PAD, first_column : column + width + EDGE_PAD]
            area = cv2.dilate((nearby == label).astype(np.uint8), EDGE_THICKENING)  # give back the edges' thickness
            contours, _ = cv2.findContours(
                area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(first_column), int(first_row))
            )
            outlines[label] = max(contours, key=cv2.contourArea)
        outlines = _without_nested(outlines, lightness.shape)
        reach = NEIGHBOUR_REACH.shape[0]
        areas = {}
        for label, outline in outlines.items():
            column, row, width, height = stats[label, :4]
            first_row, first_column = max(0, row - reach), max(0, column - reach)
            nearby = labels[first_row : row + height + reach, first_column : column + width + reach]
            reached = cv2.dilate((nearby == label).astype(np.uint8), NEIGHBOUR_REACH).astype(bool)
            neighbours = set(np.unique(nearby[reached]).tolist()) & outlines.keys()
            areas[label] = (outline, neighbours - {label})
        return areas

    def _rejoin_faces(self, candidates: Dict[int, _Candidate], tool_pose: np.ndarray) -> List[_Candidate]:
        """Join back the faces of one box that edges split into areas of their own: a side a different colour from the
        top, a ridge or a ribbon across the top. An area that is not a gift alone is joined to the neighbouring gift
        it makes the most rectangular gift with, unless that is less rectangular than the gift already was; repeated
        until nothing joins. Two areas that are not gifts are never joined (that grows gifts out of the floor's
        clutter), and nor are two that are each a gift (boxes touching)."""
        joined_outlines: Dict[Tuple[int, int], Tuple[np.ndarray, Optional[GiftSighting], float]] = {}
        next_label = max(candidates, default=0) + 1
        while True:
            best_join = None
            for label, candidate in candidates.items():
                if candidate.gift is not None:
                    continue
                for neighbour_label in candidate.neighbours:
                    pair = (min(label, neighbour_label), max(label, neighbour_label))
                    neighbour = candidates[neighbour_label]
                    if neighbour.gift is None:
                        continue
                    if pair not in joined_outlines:
                        outline = cv2.convexHull(np.vstack([candidate.outline, neighbour.outline]))
                        joined_outlines[pair] = (outline, *self._as_gift(outline, tool_pose))
                    outline, gift, rectangularity = joined_outlines[pair]
                    if gift is None or rectangularity < neighbour.rectangularity - REJOINED_RECTANGULARITY_LOSS:
                        continue
                    if best_join is None or rectangularity > best_join[3]:
                        best_join = (pair, outline, gift, rectangularity)
            if best_join is None:
                return list(candidates.values())
            (first, second), outline, gift, rectangularity = best_join
            neighbours = (candidates.pop(first).neighbours | candidates.pop(second).neighbours) - {first, second}
            for neighbour_label in neighbours:
                candidates[neighbour_label].neighbours -= {first, second}
                candidates[neighbour_label].neighbours.add(next_label)
            candidates[next_label] = _Candidate(outline, neighbours, gift, rectangularity)
            next_label += 1

    def _as_gift(self, outline: np.ndarray, tool_pose: np.ndarray) -> Tuple[Optional[GiftSighting], float]:
        """The gift an outline is, if it is one, and how rectangular its footprint is (0 if it has none)."""
        top_height = self._config.table_height + self._config.gift_height
        footprint = self._footprint(cv2.convexHull(outline).reshape(-1, 2).astype(float), tool_pose, top_height)
        if footprint is None:
            return None, 0.0
        rectangle = cv2.minAreaRect(footprint.astype(np.float32))
        rectangle_area = rectangle[1][0] * rectangle[1][1]
        if rectangle_area <= 0:
            return None, 0.0
        rectangularity = cv2.contourArea(footprint.astype(np.float32)) / rectangle_area
        if rectangularity < self._config.min_rectangularity:
            return None, rectangularity
        return self._sighting_from_corners(cv2.boxPoints(rectangle).astype(float), top_height), rectangularity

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
