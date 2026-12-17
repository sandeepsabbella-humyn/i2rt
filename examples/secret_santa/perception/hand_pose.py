"""Is the person holding a hand out to the robot? Decided from their body keypoints.

The keypoints come from MediaPipe's pose landmarker (33 points per person, ``MediaPipePose`` below; Apache-2.0), run on
the person YOLO counted. Besides image pixels, it estimates every point in metres around the midpoint of the hips, with
``z`` pointing away from the camera. That depth is what tells an arm held out to the camera from one hanging at the
person's side, which look alike in the image.

**Held out.** An arm is held out when its wrist is in front of its shoulder (towards the camera) by at least
``min_forward_reach_fraction`` of the arm's own length (shoulder to elbow to wrist). A ratio, so it does not depend on
the person's size or distance. An arm whose shoulder, elbow or wrist MediaPipe cannot see is never held out.

Everything except ``MediaPipePose`` is geometry on the keypoints, so it is tested with synthetic bodies.

Landmark numbering is MediaPipe's, and its left and right are the person's own: 11/12 shoulders, 13/14 elbows,
15/16 wrists, then the hand's 17/18 little finger, 19/20 index finger and 21/22 thumb.
"""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import numpy as np

Side = Literal["left", "right"]


@dataclass(frozen=True)
class ArmLandmarks:
    shoulder: int
    elbow: int
    wrist: int
    hand: Tuple[int, int, int]
    """Little finger, index finger, thumb."""


ARM_LANDMARKS = {
    "left": ArmLandmarks(shoulder=11, elbow=13, wrist=15, hand=(17, 19, 21)),
    "right": ArmLandmarks(shoulder=12, elbow=14, wrist=16, hand=(18, 20, 22)),
}
POSE_LANDMARK_COUNT = 33
DEFAULT_POSE_MODEL = Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task"
"""MediaPipe's lite pose landmarker (float16), the fastest of its three."""


@dataclass
class BodyKeypoints:
    pixels: np.ndarray
    """(33, 2) positions in the image, pixels."""
    metres: np.ndarray
    """(33, 3) positions in metres around the midpoint of the hips: x right and y down in the image, z away from the
    camera."""
    visibility: np.ndarray
    """(33,) MediaPipe's confidence, 0 to 1, that each point is in view and not hidden."""


@dataclass
class HandPoseConfig:
    enabled: bool = True
    """Run the hand pose detector on the counted person and draw their keypoints on the preview."""
    model: Path = DEFAULT_POSE_MODEL
    """MediaPipe's pose landmarker model file."""
    min_forward_reach_fraction: float = 0.30
    """How far in front of the shoulder the wrist must be, as a fraction of the arm's length, to count as held out. An
    arm hanging at the side reaches about 0, a forearm held forward with the elbow bent about 0.5 and more."""
    min_visibility: float = 0.5
    """Shoulder, elbow and wrist must each be at least this visible for the arm to be judged."""


@dataclass
class ArmReach:
    side: Side
    forward_reach_fraction: Optional[float]
    """Wrist in front of shoulder over arm length; None when the arm is not visible enough to judge."""
    is_held_out: bool


@dataclass
class HandPose:
    keypoints: BodyKeypoints
    arms: List[ArmReach]

    @property
    def hand_held_out(self) -> bool:
        return any(arm.is_held_out for arm in self.arms)


def arm_reaches(keypoints: BodyKeypoints, config: HandPoseConfig) -> List[ArmReach]:
    reaches = []
    for side, arm in ARM_LANDMARKS.items():
        joints = (arm.shoulder, arm.elbow, arm.wrist)
        if min(keypoints.visibility[list(joints)]) < config.min_visibility:
            reaches.append(ArmReach(side, None, False))  # type: ignore[arg-type]
            continue
        shoulder, elbow, wrist = (keypoints.metres[joint] for joint in joints)
        arm_length = float(np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow))
        forward_reach_fraction = float(shoulder[2] - wrist[2]) / max(arm_length, 1e-6)
        is_held_out = forward_reach_fraction >= config.min_forward_reach_fraction
        reaches.append(ArmReach(side, forward_reach_fraction, is_held_out))  # type: ignore[arg-type]
    return reaches


def crop_around(box: Tuple[int, int, int, int], frame_width: int, frame_height: int, margin_fraction: float = 0.1
                ) -> Tuple[int, int, int, int]:  # fmt: skip
    """The box grown by ``margin_fraction`` of its size on every side, kept inside the frame."""
    left, top, right, bottom = box
    margin_x, margin_y = int((right - left) * margin_fraction), int((bottom - top) * margin_fraction)
    return (
        max(left - margin_x, 0),
        max(top - margin_y, 0),
        min(right + margin_x, frame_width),
        min(bottom + margin_y, frame_height),
    )


def draw_hand_pose(frame: np.ndarray, pose: HandPose) -> None:
    """Draw both arms' keypoints on the frame, in place: green for an arm held out, red otherwise, grey if not
    judged."""
    import cv2

    pixels = pose.keypoints.pixels.astype(int)
    left_shoulder, right_shoulder = ARM_LANDMARKS["left"].shoulder, ARM_LANDMARKS["right"].shoulder
    cv2.line(frame, tuple(pixels[left_shoulder]), tuple(pixels[right_shoulder]), (200, 200, 200), 3)
    for reach in pose.arms:
        arm = ARM_LANDMARKS[reach.side]
        if reach.forward_reach_fraction is None:
            colour = (160, 160, 160)
        else:
            colour = (0, 255, 0) if reach.is_held_out else (0, 0, 255)
        chain = [arm.shoulder, arm.elbow, arm.wrist]
        for start, end in pairwise(chain):
            cv2.line(frame, tuple(pixels[start]), tuple(pixels[end]), colour, 4)
        for hand_point in arm.hand:
            cv2.line(frame, tuple(pixels[arm.wrist]), tuple(pixels[hand_point]), colour, 2)
        for point in (*chain, *arm.hand):
            cv2.circle(frame, tuple(pixels[point]), 7, colour, -1)
        if reach.forward_reach_fraction is not None:
            text = f"{reach.side} reach {reach.forward_reach_fraction:.2f}"
            wrist_x, wrist_y = pixels[arm.wrist]
            cv2.putText(frame, text, (int(wrist_x) + 10, int(wrist_y)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)


class MediaPipePose:
    """MediaPipe's pose landmarker on BGR frames, one person. Needs ``mediapipe``; imported only when built, so the
    rest of the demo does not need it."""

    def __init__(self, model_path: str, min_confidence: float = 0.5) -> None:
        import mediapipe
        from mediapipe.tasks.python import BaseOptions, vision

        self._mediapipe = mediapipe
        self._landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )
        self._last_timestamp_milliseconds = -1

    def detect(self, image_bgr: np.ndarray, region: Tuple[int, int, int, int], timestamp_milliseconds: int
               ) -> Optional[BodyKeypoints]:  # fmt: skip
        """The person's keypoints inside ``region`` (x0, y0, x1, y1 pixels), in the whole frame's pixels."""
        timestamp_milliseconds = max(timestamp_milliseconds, self._last_timestamp_milliseconds + 1)  # must increase
        self._last_timestamp_milliseconds = timestamp_milliseconds
        left, top, right, bottom = region
        crop_rgb = np.ascontiguousarray(image_bgr[top:bottom, left:right, ::-1])
        image = self._mediapipe.Image(image_format=self._mediapipe.ImageFormat.SRGB, data=crop_rgb)
        result = self._landmarker.detect_for_video(image, timestamp_milliseconds)
        if not result.pose_landmarks:
            return None
        crop_height, crop_width = crop_rgb.shape[:2]
        landmarks, world_landmarks = result.pose_landmarks[0], result.pose_world_landmarks[0]
        return BodyKeypoints(
            pixels=np.array([[left + point.x * crop_width, top + point.y * crop_height] for point in landmarks]),
            metres=np.array([[point.x, point.y, point.z] for point in world_landmarks]),
            visibility=np.array([point.visibility for point in landmarks]),
        )

    def close(self) -> None:
        self._landmarker.close()


class HandPoseDetector:
    """The pose landmarker and the held-out rule together: give it a frame and the counted person's box."""

    def __init__(self, config: HandPoseConfig) -> None:
        self._config = config
        self._pose = MediaPipePose(str(config.model))

    def look(self, image_bgr: np.ndarray, person_box: Tuple[int, int, int, int], timestamp_milliseconds: int
             ) -> Optional[HandPose]:  # fmt: skip
        region = crop_around(person_box, image_bgr.shape[1], image_bgr.shape[0])
        keypoints = self._pose.detect(image_bgr, region, timestamp_milliseconds)
        if keypoints is None:
            return None
        return HandPose(keypoints, arm_reaches(keypoints, self._config))

    def close(self) -> None:
        self._pose.close()
