"""The receiver's palm from a mounted OAK stereo camera (Luxonis OAK-D), for ``hand-handover --delivery near-hand``.

Once the jaws hold a gift it hides the person from the wrist camera; a camera fixed above the table still sees them. The
OAK's colour camera (CAM_A) runs MediaPipe's hand landmarker, its stereo depth is aligned to that image, and the palm's
depth is the median of the depth inside the palm (the wrist and the four knuckles), back-projected with the device's
own colour intrinsics and mapped into the arm's base frame through ``base_from_oak``.

Only a palm in front of this arm counts: ahead of its base (x > 0), held above the table, and, with the rig file, nearer
this arm's base than the other arm's, so a person in front of the other arm is ignored. Of those, the one nearest
this arm's base is reported. The OAK finds no palm orientation or flatness, so a sighting says the palm faces up and is
open; its depth is ``triangulated`` (stereo triangulates between the OAK's two cameras). Needs ``pip install depthai``
(v3), imported only when the camera starts.
"""

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

import cv2
import numpy as np
from link.protocol import HandSighting

from perception.hand_tracker import INDEX_KNUCKLE, LITTLE_KNUCKLE, HandLandmarks, MediaPipeHands

PALM_LANDMARKS = (0, 5, 9, 13, 17)
"""Wrist and the index, middle, ring and little knuckles."""
MIN_PALM_DEPTH_PIXELS = 20
"""A palm with fewer valid depth pixels than this has no depth."""


@dataclass
class OakHandsConfig:
    extrinsics: Optional[Path] = None
    """JSON whose ``base_from_oak`` is the OAK colour camera's pose in the arm's base frame (4x4, metres). Set, the
    receiver's palm comes from the OAK instead of the wrist camera."""
    rig: Optional[Path] = None
    """The rig calibration (``rig.json``), for where the other arm's base is; without it a palm is not checked for being
    nearer this arm."""
    arm: Literal["left", "right"] = "left"
    """Which of the rig's arms this perception serves."""
    width: int = 1280
    height: int = 720
    table_z: float = 0.0
    min_height_above_table: float = 0.05
    """A palm lower than this above the table is resting on it, not held out."""
    stillness_radius_metres: float = 0.015
    """The palm counts as still while it stays within this distance of where it settled."""
    max_age_seconds: float = 0.2
    """A sighting older than this is not sent."""


def other_arm_base_xy(rig_path: Path, arm: str) -> np.ndarray:
    """The other arm's base origin in this arm's base frame, xy. The rig's base frames are turned from i2rt's by the
    joint-1 offset in its ``frames.ai2_offset`` (the same for both arms)."""
    rig = json.loads(rig_path.read_text())
    other = "right" if arm == "left" else "left"
    in_rig_frame = (
        np.linalg.inv(np.array(rig["arms"][arm]["T_R_base"])) @ np.array(rig["arms"][other]["T_R_base"])[:, 3]
    )
    turn = -rig["frames"]["ai2_offset"][0]
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return rotation @ in_rig_frame[:2]


def in_front_of_this_arm(
    palm: np.ndarray, other_base_xy: Optional[np.ndarray], table_z: float, min_height_above_table: float
) -> bool:
    nearer_this_arm = other_base_xy is None or np.linalg.norm(palm[:2]) < np.linalg.norm(palm[:2] - other_base_xy)
    return bool(palm[0] > 0 and nearer_this_arm and palm[2] > table_z + min_height_above_table)


def back_project(pixel: np.ndarray, depth_metres: float, intrinsics: np.ndarray) -> np.ndarray:
    return np.array(
        [
            (pixel[0] - intrinsics[0, 2]) * depth_metres / intrinsics[0, 0],
            (pixel[1] - intrinsics[1, 2]) * depth_metres / intrinsics[1, 1],
            depth_metres,
        ]
    )


def palm_in_camera(
    hand: HandLandmarks, depth_millimetres: np.ndarray, intrinsics: np.ndarray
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
        back_project(hand.pixels[INDEX_KNUCKLE], depth_metres, intrinsics)
        - back_project(hand.pixels[LITTLE_KNUCKLE], depth_metres, intrinsics)
    )
    return back_project(pixels.mean(axis=0), depth_metres, intrinsics), float(width)


class OakHands:
    """Runs the OAK and the hand landmarker on a thread; ``latest()`` is the newest palm in front of this arm."""

    def __init__(self, config: OakHandsConfig, hand_model: Path) -> None:
        assert config.extrinsics is not None
        self._config = config
        self._base_from_oak = np.array(json.loads(config.extrinsics.read_text())["base_from_oak"])
        self._other_base_xy = other_arm_base_xy(config.rig, config.arm) if config.rig is not None else None
        self._hands = MediaPipeHands(str(hand_model))
        self._lock = threading.Lock()
        self._latest: Optional[Tuple[HandSighting, float]] = None
        self._still_anchor: Optional[np.ndarray] = None
        self._still_since = 0.0
        self._stop_requested = False
        self.problem: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name="oak-hands", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True
        self._thread.join(timeout=2.0)
        self._hands.close()

    def latest(self) -> Optional[Tuple[HandSighting, float]]:
        """The newest palm and its frame's PC time (``time.monotonic()``), or None if none is fresh."""
        with self._lock:
            latest = self._latest
        if latest is None or time.monotonic() - latest[1] > self._config.max_age_seconds:
            return None
        return latest

    def _run(self) -> None:
        import depthai

        config = self._config
        try:
            with depthai.Pipeline() as pipeline:
                colour = pipeline.create(depthai.node.Camera).build(depthai.CameraBoardSocket.CAM_A)
                colour_output = colour.requestOutput((config.width, config.height), depthai.ImgFrame.Type.BGR888i)
                stereo = pipeline.create(depthai.node.StereoDepth).build(autoCreateCameras=True)
                stereo.setDepthAlign(depthai.CameraBoardSocket.CAM_A)
                stereo.setOutputSize(config.width, config.height)
                stereo.setLeftRightCheck(True)
                stereo.setSubpixel(True)
                colour_queue = colour_output.createOutputQueue(maxSize=2, blocking=False)
                depth_queue = stereo.depth.createOutputQueue(maxSize=2, blocking=False)
                intrinsics = np.array(
                    pipeline.getDefaultDevice()
                    .readCalibration()
                    .getCameraIntrinsics(depthai.CameraBoardSocket.CAM_A, config.width, config.height)
                )
                pipeline.start()
                depth_millimetres = None
                last_timestamp = -1
                while pipeline.isRunning() and not self._stop_requested:
                    colour_message = colour_queue.get()
                    arrival = time.monotonic()
                    depth_message = depth_queue.tryGet()
                    if depth_message is not None:
                        depth_millimetres = depth_message.getFrame()
                    if depth_millimetres is None:
                        continue
                    last_timestamp = max(int(arrival * 1000), last_timestamp + 1)  # must increase
                    hands = self._hands.detect(colour_message.getCvFrame(), last_timestamp)
                    self._update(hands, depth_millimetres, intrinsics, arrival)
        except RuntimeError as error:
            self.problem = f"OAK stopped: {error}"

    def _update(
        self, hands: list, depth_millimetres: np.ndarray, intrinsics: np.ndarray, frame_pc_time: float
    ) -> None:
        config = self._config
        palms = []
        for hand in hands:
            measured = palm_in_camera(hand, depth_millimetres, intrinsics)
            if measured is None:
                continue
            in_base = (self._base_from_oak @ np.append(measured[0], 1.0))[:3]
            if in_front_of_this_arm(in_base, self._other_base_xy, config.table_z, config.min_height_above_table):
                palms.append((in_base, measured[1], hand.score))
        if not palms:
            self._still_anchor = None
            return
        palm, width, score = min(palms, key=lambda found: float(np.linalg.norm(found[0][:2])))
        if self._still_anchor is None or np.linalg.norm(palm - self._still_anchor) > config.stillness_radius_metres:
            self._still_anchor, self._still_since = palm, frame_pc_time
        sighting = HandSighting(
            palm_position=tuple(float(value) for value in palm),  # type: ignore[arg-type]
            palm_normal=(0.0, 0.0, 1.0),
            is_flat_open=True,
            palm_width_metres=max(width, 1e-3),
            depth_source="triangulated",
            still_for_seconds=frame_pc_time - self._still_since,
            confidence=min(max(score, 0.0), 1.0),
        )
        with self._lock:
            self._latest = (sighting, frame_pc_time)
