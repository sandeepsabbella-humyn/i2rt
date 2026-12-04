"""A camera inside the MuJoCo handover scene, behind the repo's ``Camera`` protocol.

``SimCamera.read()`` renders the scene's *current* state from a named MuJoCo camera (``wrist_cam``)
and returns a ``CameraFrame``, exactly what ``i2rt.camera.mf_camera.MFCamera`` does for real
hardware. Anything written against ``Camera`` -- a person detector, a recorder -- therefore runs on the sim feed
and, later, on a GoPro driver without changes.

Limits: pinhole projection (no fisheye), no exposure or motion blur, and the stand-in person is a capsule
figure, so detectors trained on real people (HOG, YOLO) will not see it. ``SimPersonOracle`` therefore finds the
person from MuJoCo's segmentation render instead: it exercises the wait/trigger logic and the camera's view of the
scene, **not** a detector's accuracy.
"""

import time
from typing import Optional, Tuple

import cv2
import mujoco
import numpy as np
from core.physics import HandoverPhysics

from i2rt.camera.camera import CameraFrame

INSET_SIZE = (284, 160)


class SimCamera:
    def __init__(self, sim: "object", name: str = "wrist_cam", width: int = 640, height: int = 360) -> None:
        self._sim = sim  # a HandoverPhysics; read at call time so the frame always shows the live state
        self.name = name
        model = sim.model  # type: ignore[attr-defined]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
            raise ValueError(f"no camera {name!r} in the scene")
        self._renderer = mujoco.Renderer(model, height, width)

    def read(self) -> CameraFrame:
        self._renderer.update_scene(self._sim.data, camera=self.name)  # type: ignore[attr-defined]
        image: np.ndarray = self._renderer.render().copy()  # HxWx3 uint8 RGB
        return CameraFrame(image=image, timestamp=time.time())

    def read_geom_ids(self) -> np.ndarray:
        """HxW geom id seen by each pixel (-1 = background): MuJoCo's segmentation render."""
        self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(self._sim.data, camera=self.name)  # type: ignore[attr-defined]
            segmentation = self._renderer.render()
        finally:
            self._renderer.disable_segmentation_rendering()
        geom_ids = segmentation[..., 0].astype(int)
        geom_ids[segmentation[..., 1] != mujoco.mjtObj.mjOBJ_GEOM] = -1
        return geom_ids

    def close(self) -> None:
        self._renderer.close()


class SimPersonOracle:
    """Says whether the stand-in person is in the wrist camera's view, and where (pixel box x0, y0, x1, y1).

    A person counts when their visible pixels span at least ``min_box_height_frac`` of the image height, the same
    rule as the hardware ``CameraPersonTrigger``.
    """

    def __init__(
        self, camera: SimCamera, min_box_height_fraction: float = 0.35, person_geom_prefix: str = "person_"
    ) -> None:
        self._cam = camera
        self._min_box_height_fraction = min_box_height_fraction
        model = camera._sim.model  # type: ignore[attr-defined]
        self._person = [
            geom_index
            for geom_index in range(model.ngeom)
            if (model.geom(geom_index).name or "").startswith(person_geom_prefix)
        ]
        self._model = model

    def detect(self) -> Optional[Tuple[int, int, int, int]]:
        geom_ids = self._cam.read_geom_ids()
        shown = [
            geom_id for geom_id in self._person if self._model.geom_rgba[geom_id, 3] > 0.5
        ]  # hidden = person absent
        pixel_rows, pixel_columns = np.nonzero(np.isin(geom_ids, shown))
        if pixel_rows.size == 0:
            return None
        box = (int(pixel_columns.min()), int(pixel_rows.min()), int(pixel_columns.max()), int(pixel_rows.max()))
        return box if (box[3] - box[1]) / geom_ids.shape[0] >= self._min_box_height_fraction else None


class SimWaitForPerson:
    """Gate for ``HandoverPhysics.run``: the wrist camera watches until a person has been seen ``confirm`` checks
    in a row. The stand-in person appears ``arrives_s`` seconds in (negative = never). ``box`` and ``seen`` hold the
    latest detection for the GIF overlay."""

    def __init__(
        self,
        sim: HandoverPhysics,
        oracle: SimPersonOracle,
        arrives_seconds: float,
        detect_hz: float = 5.0,
        confirm_count: int = 3,
        station_index: int = 0,
    ) -> None:
        self._sim, self._oracle, self._station_index = sim, oracle, station_index
        self._arrival_seconds, self._detection_period_seconds, self._confirm_count = (
            arrives_seconds,
            1.0 / detect_hz,
            confirm_count,
        )
        self._next_detection_seconds, self._detection_streak = 0.0, 0
        self.box: Optional[Tuple[int, int, int, int]] = None
        self.detected_at: Optional[float] = None

    def __call__(self, elapsed_seconds: float) -> bool:
        self._sim.set_person_visible(0.0 <= self._arrival_seconds <= elapsed_seconds, self._station_index)
        if elapsed_seconds >= self._next_detection_seconds:
            self._next_detection_seconds = elapsed_seconds + self._detection_period_seconds
            self.box = self._oracle.detect()
            self._detection_streak = self._detection_streak + 1 if self.box else 0
        if self._detection_streak >= self._confirm_count:
            self.detected_at = elapsed_seconds
            return True
        return False


class WristInset:
    """The wrist camera's current view, annotated with the person detection, sized for a corner of the overview."""

    def __init__(self, camera: SimCamera, oracle: SimPersonOracle, gate: Optional[SimWaitForPerson]) -> None:
        self._camera = camera
        self._oracle = oracle
        self._gate = gate

    def __call__(self) -> np.ndarray:
        image = self._camera.read().image
        scale = INSET_SIZE[0] / image.shape[1]
        inset = cv2.resize(image, INSET_SIZE)
        still_waiting = self._gate is not None and self._gate.detected_at is None
        box = self._gate.box if still_waiting else self._oracle.detect()
        state = "waiting" if still_waiting and box is None else "PERSON"
        if box is not None:
            left, top, right, bottom = (int(coordinate * scale) for coordinate in box)
            cv2.rectangle(inset, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(inset, f"wrist cam: {state}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return inset
