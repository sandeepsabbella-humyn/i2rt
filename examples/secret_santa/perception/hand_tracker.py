"""The person's open hand from the wrist camera: is it flat and open, where is the palm, and has it stayed still?

Landmarks come from MediaPipe's hand landmarker (21 points per hand, ``MediaPipeHands`` below; Apache-2.0). Everything
else here is geometry on those points, so it is tested with synthetic hands.

**Depth from one camera.** A single image gives the palm's direction, not its distance. The camera rides on the arm,
so two frames taken from camera positions at least ``min_baseline_metres`` apart see the palm from two places: the
palm's points are **triangulated**, which gives their 3D positions and this person's **palm width** (index to little
finger knuckle). After that, one frame is enough: distance = focal length x palm width / palm width in pixels. Before
any triangulation an average adult palm (``assumed_palm_width_metres``) stands in, and the sighting says so in
``depth_source``, so the arm can keep its distance.

A triangulation is used only if the rays meet within ``max_triangulation_miss_metres`` (the hand did not move between
the frames) and the palm width it measures is a plausible adult width.

Landmark numbering is MediaPipe's: 0 wrist; 5, 9, 13, 17 the knuckles (index to little finger); 6, 10, 14, 18 the
middle joints; 8, 12, 16, 20 the fingertips.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np
from link.protocol import HandSighting

from perception.camera_model import WristCamera, triangulate

PALM_LANDMARKS = (0, 5, 9, 13, 17)
INDEX_KNUCKLE, LITTLE_KNUCKLE = 5, 17
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
"""(knuckle, middle joint, tip) of the four fingers."""


@dataclass
class HandLandmarks:
    pixels: np.ndarray
    """(21, 2) landmark positions in the image, pixels."""
    handedness: str = ""
    """MediaPipe's 'Left' or 'Right' (its own convention; not used for decisions yet)."""
    score: float = 1.0


@dataclass
class HandTrackerConfig:
    assumed_palm_width_metres: float = 0.08
    plausible_palm_width_metres: Tuple[float, float] = (0.06, 0.11)
    min_baseline_metres: float = 0.06
    """Camera positions closer than this are too close together to triangulate from."""
    max_triangulation_miss_metres: float = 0.01
    stillness_radius_metres: float = 0.015
    """The palm counts as still while it stays within this distance of where it settled."""
    finger_straightness: float = 0.9
    """Cosine of the bend at each finger's middle joint (in the image) above which the finger counts as straight."""
    max_palm_tilt_degrees: float = 35.0
    """A flat hand's palm faces up within this angle, when its tilt is known (from a triangulation)."""
    history_seconds: float = 2.0
    """How far back a frame may be to pair with the newest for a triangulation."""
    max_gap_seconds: float = 0.5
    """A longer gap without the hand restarts the stillness timer."""


@dataclass
class _Frame:
    time_seconds: float
    tool_pose: np.ndarray
    landmarks: HandLandmarks


class HandTracker:
    """Feed it every frame (``update``); it returns a ``HandSighting`` for frames with a hand, None otherwise."""

    def __init__(self, camera: WristCamera, config: Optional[HandTrackerConfig] = None) -> None:
        self._camera = camera
        self._config = config or HandTrackerConfig()
        self._history: Deque[_Frame] = deque()
        self._palm_width_measurements: Deque[float] = deque(maxlen=5)
        self._palm_normal: Optional[np.ndarray] = None
        self._still_anchor: Optional[np.ndarray] = None
        self._still_since = 0.0
        self._last_seen: Optional[float] = None

    def reset(self) -> None:
        """Forget the person: their palm width, the frames held and the stillness timer."""
        self._history.clear()
        self._palm_width_measurements.clear()
        self._palm_normal = None
        self._still_anchor = None
        self._last_seen = None

    @property
    def measured_palm_width(self) -> Optional[float]:
        return float(np.median(self._palm_width_measurements)) if self._palm_width_measurements else None

    def update(
        self, landmarks: Optional[HandLandmarks], tool_pose: np.ndarray, time_seconds: float
    ) -> Optional[HandSighting]:
        config = self._config
        while self._history and self._history[0].time_seconds < time_seconds - config.history_seconds:
            self._history.popleft()
        if landmarks is None:
            return None
        if self._last_seen is None or time_seconds - self._last_seen > config.max_gap_seconds:
            self._still_anchor = None
        self._last_seen = time_seconds
        tool_pose = np.asarray(tool_pose, float)
        frame = _Frame(time_seconds, tool_pose, landmarks)

        palm_points = self._triangulate_with_history(frame)
        if palm_points is not None:
            palm_centre, depth_source = palm_points.mean(axis=0), "triangulated"
            normal = np.cross(palm_points[2] - palm_points[0], palm_points[4] - palm_points[0])
            normal /= np.linalg.norm(normal)
            camera_position = self._camera.camera_pose(tool_pose)[:3, 3]
            self._palm_normal = normal if normal @ (camera_position - palm_centre) > 0 else -normal
        else:
            palm_width = self.measured_palm_width
            depth_source = "measured_palm_width" if palm_width is not None else "assumed_palm_width"
            palm_centre = self._centre_from_palm_width(
                landmarks, tool_pose, palm_width if palm_width is not None else config.assumed_palm_width_metres
            )
        self._history.append(frame)

        if (
            self._still_anchor is None
            or np.linalg.norm(palm_centre - self._still_anchor) > config.stillness_radius_metres
        ):
            self._still_anchor, self._still_since = palm_centre, time_seconds
        normal = self._palm_normal if self._palm_normal is not None else self._towards_camera(palm_centre, tool_pose)
        return HandSighting(
            palm_position=tuple(float(value) for value in palm_centre),  # type: ignore[arg-type]
            palm_normal=tuple(float(value) for value in normal),  # type: ignore[arg-type]
            is_flat_open=self._fingers_straight(landmarks) and self._palm_faces_up(),
            palm_width_metres=self.measured_palm_width or config.assumed_palm_width_metres,
            depth_source=depth_source,  # type: ignore[arg-type]
            still_for_seconds=time_seconds - self._still_since,
            confidence=float(min(max(landmarks.score, 0.0), 1.0)),
        )

    def _triangulate_with_history(self, frame: _Frame) -> Optional[np.ndarray]:
        """The five palm points in 3D from this frame and the newest earlier one far enough away, if they agree."""
        config = self._config
        camera_position = self._camera.camera_pose(frame.tool_pose)[:3, 3]
        for earlier in reversed(self._history):
            earlier_position = self._camera.camera_pose(earlier.tool_pose)[:3, 3]
            if np.linalg.norm(camera_position - earlier_position) < config.min_baseline_metres:
                continue
            points, largest_miss = [], 0.0
            for landmark in PALM_LANDMARKS:
                origin_now, direction_now = self._camera.rays(
                    frame.landmarks.pixels[landmark][None, :], frame.tool_pose
                )
                origin_then, direction_then = self._camera.rays(
                    earlier.landmarks.pixels[landmark][None, :], earlier.tool_pose
                )
                try:
                    point, miss = triangulate([origin_now, origin_then], [direction_now[0], direction_then[0]])
                except ValueError:
                    return None
                points.append(point)
                largest_miss = max(largest_miss, miss)
            palm_points = np.array(points)
            palm_width = float(np.linalg.norm(palm_points[1] - palm_points[4]))
            low, high = config.plausible_palm_width_metres
            if largest_miss > config.max_triangulation_miss_metres or not low <= palm_width <= high:
                return None
            self._palm_width_measurements.append(palm_width)
            return palm_points
        return None

    def _centre_from_palm_width(
        self, landmarks: HandLandmarks, tool_pose: np.ndarray, palm_width: float
    ) -> np.ndarray:
        palm_pixels = landmarks.pixels[list(PALM_LANDMARKS)]
        width_pixels = float(np.linalg.norm(landmarks.pixels[INDEX_KNUCKLE] - landmarks.pixels[LITTLE_KNUCKLE]))
        distance_along_axis = self._camera.focal_length_pixels * palm_width / max(width_pixels, 1e-6)
        origin, [direction] = self._camera.rays(palm_pixels.mean(axis=0)[None, :], tool_pose)
        optical_axis = self._camera.camera_pose(tool_pose)[:3, 2]
        return origin + direction * (distance_along_axis / float(direction @ optical_axis))

    def _towards_camera(self, palm_centre: np.ndarray, tool_pose: np.ndarray) -> np.ndarray:
        towards = self._camera.camera_pose(tool_pose)[:3, 3] - palm_centre
        return towards / np.linalg.norm(towards)

    def _fingers_straight(self, landmarks: HandLandmarks) -> bool:
        for knuckle, middle, tip in FINGERS:
            first = landmarks.pixels[middle] - landmarks.pixels[knuckle]
            second = landmarks.pixels[tip] - landmarks.pixels[middle]
            lengths = np.linalg.norm(first) * np.linalg.norm(second)
            if lengths == 0 or float(first @ second) / lengths < self._config.finger_straightness:
                return False
        return True

    def _palm_faces_up(self) -> bool:
        """True when the palm's tilt from horizontal is within the limit, or not yet known."""
        if self._palm_normal is None:
            return True
        tilt = np.degrees(np.arccos(np.clip(abs(self._palm_normal[2]), 0.0, 1.0)))
        return bool(tilt <= self._config.max_palm_tilt_degrees)


class MediaPipeHands:
    """MediaPipe's hand landmarker on BGR frames. Needs ``pip install mediapipe`` and its model file
    ``hand_landmarker.task`` (see the README); imported only when built, so the rest of the demo does not need it."""

    def __init__(
        self, model_path: str, max_hands: int = 2, min_confidence: float = 0.5, max_width: Optional[int] = 960
    ) -> None:
        """``max_width``: wider frames are scaled down to it before detection (6 ms a 1080p frame instead of 9 here);
        landmarks come back normalised, so they are scaled back to the full frame exactly. None: never scale."""
        import mediapipe
        from mediapipe.tasks.python import BaseOptions, vision

        self._mediapipe = mediapipe
        self._max_width = max_width
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )

    def detect(self, image_bgr: np.ndarray, timestamp_milliseconds: int) -> List[HandLandmarks]:
        """Every hand in the frame. Timestamps must increase from call to call (MediaPipe's video mode)."""
        height, width = image_bgr.shape[:2]
        detection_image = image_bgr
        if self._max_width is not None and width > self._max_width:
            import cv2

            detection_size = (self._max_width, round(height * self._max_width / width))
            detection_image = cv2.resize(image_bgr, detection_size, interpolation=cv2.INTER_AREA)
        image_rgb = np.ascontiguousarray(detection_image[:, :, ::-1])
        image = self._mediapipe.Image(image_format=self._mediapipe.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect_for_video(image, int(timestamp_milliseconds))
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness, strict=True):
            pixels = np.array([[point.x * width, point.y * height] for point in landmarks])
            hands.append(HandLandmarks(pixels, handedness[0].category_name, float(handedness[0].score)))
        return hands

    def close(self) -> None:
        self._landmarker.close()
