"""Geometry for the mounted OAK stereo camera (Luxonis OAK-D): where a person or a palm it sees is, in each arm's base
frame, and which arm they are at. The OAK itself runs in ``perception/oak_service.py``.

The colour camera's (CAM_A) pixels are back-projected with the device's own colour calibration (lens distortion
included) at the depth of its stereo image, which is aligned to the colour image. ``base_from_oak`` maps that into one
arm's base frame; the rig file gives the other arm's.

**People.** A person's position is the median depth of the middle of their box (the torso, or whatever of them is in
view) at the middle of the box. Each person belongs to the arm on their half of the image (the half its base is seen
in), and counts at it while ahead of it (x > 0) and within ``max_person_distance_metres`` of its base.

**Palms.** A palm's depth is the median of the depth inside the palm (the wrist and the four knuckles). Only a palm in
front of an arm counts there: ahead of its base, held above the table and nearer its base than the other's. The OAK
finds no palm orientation or flatness, so a sighting says the palm faces up and is open; its depth is ``triangulated``.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from link.protocol import HandSighting

from perception.hand_pose import ARM_LANDMARKS, BodyKeypoints, Side
from perception.hand_tracker import INDEX_KNUCKLE, LITTLE_KNUCKLE, HandLandmarks

Arm = Literal["left", "right"]
ARMS: Tuple[Arm, Arm] = ("left", "right")
PALM_LANDMARKS = (0, 5, 9, 13, 17)
"""Wrist and the index, middle, ring and little knuckles."""
MIN_PALM_DEPTH_PIXELS = 20
"""A palm with fewer valid depth pixels than this has no depth."""
MIN_PERSON_DEPTH_PIXELS = 200
"""A person box with fewer valid depth pixels than this in its middle has no position."""
PERSON_MIDDLE_FRACTION = 0.5
"""A person's depth comes from this middle fraction of their box's width and height."""
HEAD_FRACTION = 0.2
"""A person's head is in this top fraction of their box: their column comes from there, since an arm stretched out
sideways widens the box and drags its centre across the image."""
HEAD_DEPTH_TOLERANCE_MILLIMETRES = 300
"""Pixels in the head band this near the person's depth are theirs, not the wall behind them."""
MIN_HEAD_PIXELS = 100
WRIST_DEPTH_HALF_WINDOW_PIXELS = 5
MIN_WRIST_DEPTH_PIXELS = 8


def other_arm(arm: Arm) -> Arm:
    return "right" if arm == "left" else "left"


def other_base_from_this_base(rig_path: Path, arm: Arm) -> np.ndarray:
    """The other arm's base frame in this arm's base frame (4x4). The rig's base frames are turned from i2rt's by the
    joint-1 offset in its ``frames.ai2_offset`` (the same for both arms)."""
    rig = json.loads(rig_path.read_text())
    turn = -rig["frames"]["ai2_offset"][0]
    i2rt_from_rig = np.eye(4)
    i2rt_from_rig[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    return (
        i2rt_from_rig
        @ np.linalg.inv(np.array(rig["arms"][arm]["T_R_base"]))
        @ np.array(rig["arms"][other_arm(arm)]["T_R_base"])
        @ np.linalg.inv(i2rt_from_rig)
    )


def other_arm_base_xy(rig_path: Path, arm: Arm) -> np.ndarray:
    """The other arm's base origin in this arm's base frame, xy."""
    return other_base_from_this_base(rig_path, arm)[:2, 3]


def bases_from_oak(base_from_oak: np.ndarray, calibrated_arm: Arm, rig_path: Path) -> Dict[Arm, np.ndarray]:
    """The OAK colour camera's pose in each arm's base frame, from its calibrated pose in one of them."""
    return {
        calibrated_arm: base_from_oak,
        other_arm(calibrated_arm): np.linalg.inv(other_base_from_this_base(rig_path, calibrated_arm)) @ base_from_oak,
    }


def in_front_of_this_arm(
    palm: np.ndarray, other_base_xy: Optional[np.ndarray], table_z: float, min_height_above_table: float
) -> bool:
    nearer_this_arm = other_base_xy is None or np.linalg.norm(palm[:2]) < np.linalg.norm(palm[:2] - other_base_xy)
    return bool(palm[0] > 0 and nearer_this_arm and palm[2] > table_z + min_height_above_table)


@dataclass
class ColourLens:
    """The OAK colour camera's factory calibration at the streamed size. Its output is not undistorted (depthai's
    default), and the wide lens (108 degrees) bends a pixel near the image's edge by tens of pixels."""

    camera_matrix: np.ndarray
    distortion: np.ndarray


def back_project(pixel: np.ndarray, depth_metres: float, lens: ColourLens) -> np.ndarray:
    """The point at ``depth_metres`` (along the optical axis) seen at ``pixel``, in the camera's optical frame."""
    normalised = cv2.undistortPoints(
        np.asarray(pixel, np.float64).reshape(1, 1, 2), lens.camera_matrix, lens.distortion
    ).ravel()
    return np.array([normalised[0] * depth_metres, normalised[1] * depth_metres, depth_metres])


def palm_in_camera(
    hand: HandLandmarks, depth_millimetres: np.ndarray, lens: ColourLens
) -> Optional[Tuple[np.ndarray, float]]:
    """The palm centre in the OAK colour camera's frame and the palm's width (index to little knuckle), metres; None
    without enough depth on the palm."""
    pixels = hand.pixels[list(PALM_LANDMARKS)]
    palm_mask = np.zeros(depth_millimetres.shape, np.uint8)
    cv2.fillConvexPoly(palm_mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 1)
    depths = depth_millimetres[(palm_mask > 0) & (depth_millimetres > 0)]
    if depths.size < MIN_PALM_DEPTH_PIXELS:
        return None
    depth_metres = float(np.median(depths)) / 1000.0
    width = np.linalg.norm(
        back_project(hand.pixels[INDEX_KNUCKLE], depth_metres, lens)
        - back_project(hand.pixels[LITTLE_KNUCKLE], depth_metres, lens)
    )
    return back_project(pixels.mean(axis=0), depth_metres, lens), float(width)


@dataclass
class PersonInCamera:
    position: np.ndarray
    """In the OAK colour camera's optical frame, metres."""
    column_pixels: float
    """Where the person is across the image: their head's column, or the box's centre without depth on the head."""


def person_in_camera(
    box: Tuple[int, int, int, int], depth_millimetres: np.ndarray, lens: ColourLens
) -> Optional[PersonInCamera]:
    """A person's position and image column from their box (x0, y0, x1, y1 pixels); None without enough depth in its
    middle."""
    left, top, right, bottom = box
    margin_x = (right - left) * (1 - PERSON_MIDDLE_FRACTION) / 2
    margin_y = (bottom - top) * (1 - PERSON_MIDDLE_FRACTION) / 2
    middle = depth_millimetres[
        max(0, int(top + margin_y)) : max(0, int(bottom - margin_y)),
        max(0, int(left + margin_x)) : max(0, int(right - margin_x)),
    ]
    depths = middle[middle > 0]
    if depths.size < MIN_PERSON_DEPTH_PIXELS:
        return None
    person_depth_millimetres = float(np.median(depths))
    head_band = depth_millimetres[
        max(0, top) : max(0, int(top + (bottom - top) * HEAD_FRACTION)), max(0, left) : right
    ]
    head_columns = np.nonzero(
        (head_band > 0)
        & (np.abs(head_band.astype(np.float64) - person_depth_millimetres) < HEAD_DEPTH_TOLERANCE_MILLIMETRES)
    )[1]
    column = left + float(np.median(head_columns)) if head_columns.size >= MIN_HEAD_PIXELS else (left + right) / 2
    position = back_project(np.array([column, (top + bottom) / 2]), person_depth_millimetres / 1000.0, lens)
    return PersonInCamera(position, column)


def arm_on_image_right(bases: Dict[Arm, np.ndarray]) -> Arm:
    """The arm whose base the OAK sees further right (larger x in its optical frame)."""
    return max(bases, key=lambda arm: float(np.linalg.inv(bases[arm])[0, 3]))


@dataclass
class PersonAtArm:
    index: int
    """Which of the people given."""
    position_in_base: np.ndarray
    distance_metres: float
    """From the arm's base, horizontally."""


def people_at_arms(
    people: Sequence[Tuple[Tuple[int, int, int, int], Optional[PersonInCamera]]],
    image_width: int,
    bases: Dict[Arm, np.ndarray],
    max_distance_metres: float,
) -> Dict[Arm, Optional[PersonAtArm]]:
    """For each arm, the nearest person on its half of the image who is ahead of it and within ``max_distance_metres``
    of its base; None if nobody. ``people`` are boxes (x0, y0, x1, y1) with their place in the OAK's frame (None
    without depth). When everyone at the table is on one half and the other arm has nobody, the one nearest the middle
    of the image belongs to the other arm: a person seated near the middle leans across it when they reach."""
    right_arm_of_image = arm_on_image_right(bases)

    def at_arm(index: int, arm: Arm) -> Optional[PersonAtArm]:
        seen = people[index][1]
        assert seen is not None
        position = (bases[arm] @ np.append(seen.position, 1.0))[:3]
        distance = float(np.linalg.norm(position[:2]))
        return PersonAtArm(index, position, distance) if position[0] > 0 and distance <= max_distance_metres else None

    candidates: Dict[Arm, list] = {arm: [] for arm in bases}
    for index, (_, seen) in enumerate(people):
        if seen is None:
            continue
        on_the_right = seen.column_pixels >= image_width / 2
        arm = right_arm_of_image if on_the_right else other_arm(right_arm_of_image)
        person = at_arm(index, arm)
        if person is not None:
            candidates[arm].append(person)
    for crowded in ARMS:
        empty = other_arm(crowded)
        if len(candidates[crowded]) >= 2 and not candidates[empty]:
            middle_most = min(
                candidates[crowded],
                key=lambda person: abs(people[person.index][1].column_pixels - image_width / 2),  # type: ignore[union-attr]
            )
            moved = at_arm(middle_most.index, empty)
            if moved is not None:
                candidates[crowded].remove(middle_most)
                candidates[empty].append(moved)
    return {
        arm: min(candidates[arm], key=lambda person: person.distance_metres) if candidates[arm] else None
        for arm in bases
    }


@dataclass
class WristReach:
    height_above_table_metres: float
    ahead_of_person_metres: float
    """How much nearer the arm's base the wrist is than the person's body, horizontally."""


def wrist_reaches(
    keypoints: BodyKeypoints,
    depth_millimetres: np.ndarray,
    lens: ColourLens,
    base_from_oak: np.ndarray,
    table_z: float,
    person_in_base: np.ndarray,
    min_visibility: float,
) -> Dict[Side, Optional[WristReach]]:
    """Where each wrist is, from the OAK's depth around its pixel; None for a wrist MediaPipe cannot see or without depth
    there."""
    reaches: Dict[Side, Optional[WristReach]] = {}
    for side, arm in ARM_LANDMARKS.items():
        reaches[side] = None
        if keypoints.visibility[arm.wrist] < min_visibility:
            continue
        column, row = (int(value) for value in keypoints.pixels[arm.wrist])
        window = depth_millimetres[
            max(0, row - WRIST_DEPTH_HALF_WINDOW_PIXELS) : row + WRIST_DEPTH_HALF_WINDOW_PIXELS + 1,
            max(0, column - WRIST_DEPTH_HALF_WINDOW_PIXELS) : column + WRIST_DEPTH_HALF_WINDOW_PIXELS + 1,
        ]
        depths = window[window > 0]
        if depths.size < MIN_WRIST_DEPTH_PIXELS:
            continue
        in_camera = back_project(keypoints.pixels[arm.wrist], float(np.median(depths)) / 1000.0, lens)
        wrist = (base_from_oak @ np.append(in_camera, 1.0))[:3]
        reaches[side] = WristReach(
            height_above_table_metres=float(wrist[2]) - table_z,
            ahead_of_person_metres=float(np.linalg.norm(person_in_base[:2]) - np.linalg.norm(wrist[:2])),
        )
    return reaches


class RaisedHandTimer:
    """A hand counts as held out once a wrist has stayed raised for ``min_seconds``: a hand passing through the height
    on its way to the face or the table does not."""

    def __init__(self, min_seconds: float) -> None:
        self._min_seconds = min_seconds
        self._raised_since: Optional[float] = None

    def update(self, raised: bool, time_seconds: float) -> bool:
        if not raised:
            self._raised_since = None
            return False
        if self._raised_since is None:
            self._raised_since = time_seconds
        return time_seconds - self._raised_since >= self._min_seconds


@dataclass
class PalmAtArm:
    hand: HandLandmarks
    sighting: HandSighting


class PalmTracker:
    """The palm in front of one arm, nearest its base, and how long it has stayed within ``stillness_radius_metres``."""

    def __init__(
        self,
        base_from_oak: np.ndarray,
        other_base_xy: np.ndarray,
        table_z: float,
        min_height_above_table: float,
        stillness_radius_metres: float,
    ) -> None:
        self._base_from_oak, self._other_base_xy = base_from_oak, other_base_xy
        self._table_z, self._min_height_above_table = table_z, min_height_above_table
        self._stillness_radius_metres = stillness_radius_metres
        self._still_anchor: Optional[np.ndarray] = None
        self._still_since = 0.0

    def update(
        self, hands: Sequence[HandLandmarks], depth_millimetres: np.ndarray, lens: ColourLens, frame_pc_time: float
    ) -> Optional[PalmAtArm]:
        palms = []
        for hand in hands:
            measured = palm_in_camera(hand, depth_millimetres, lens)
            if measured is None:
                continue
            in_base = (self._base_from_oak @ np.append(measured[0], 1.0))[:3]
            if in_front_of_this_arm(in_base, self._other_base_xy, self._table_z, self._min_height_above_table):
                palms.append((hand, in_base, measured[1]))
        if not palms:
            self._still_anchor = None
            return None
        hand, palm, width = min(palms, key=lambda found: float(np.linalg.norm(found[1][:2])))
        if self._still_anchor is None or np.linalg.norm(palm - self._still_anchor) > self._stillness_radius_metres:
            self._still_anchor, self._still_since = palm, frame_pc_time
        return PalmAtArm(
            hand,
            HandSighting(
                palm_position=tuple(float(value) for value in palm),  # type: ignore[arg-type]
                palm_normal=(0.0, 0.0, 1.0),
                is_flat_open=True,
                palm_width_metres=max(width, 1e-3),
                depth_source="triangulated",
                still_for_seconds=frame_pc_time - self._still_since,
                confidence=min(max(hand.score, 0.0), 1.0),
            ),
        )
