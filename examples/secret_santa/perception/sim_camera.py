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

import mujoco
import numpy as np
from core.physics import HandoverPhysics

from i2rt.camera.camera import CameraFrame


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
            seg = self._renderer.render()
        finally:
            self._renderer.disable_segmentation_rendering()
        ids = seg[..., 0].astype(int)
        ids[seg[..., 1] != mujoco.mjtObj.mjOBJ_GEOM] = -1
        return ids

    def close(self) -> None:
        self._renderer.close()


class SimPersonOracle:
    """Says whether the stand-in person is in the wrist camera's view, and where (pixel box x0, y0, x1, y1).

    A person counts when their visible pixels span at least ``min_box_height_frac`` of the image height, the same
    rule as the hardware ``CameraPersonTrigger``.
    """

    def __init__(self, cam: SimCamera, min_box_height_frac: float = 0.35) -> None:
        self._cam = cam
        self._min_h = min_box_height_frac
        model = cam._sim.model  # type: ignore[attr-defined]
        self._person = [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("person_")]
        self._model = model

    def detect(self) -> Optional[Tuple[int, int, int, int]]:
        ids = self._cam.read_geom_ids()
        shown = [g for g in self._person if self._model.geom_rgba[g, 3] > 0.5]  # hidden = person absent
        ys, xs = np.nonzero(np.isin(ids, shown))
        if ys.size == 0:
            return None
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        return box if (box[3] - box[1]) / ids.shape[0] >= self._min_h else None


class SimWaitForPerson:
    """Gate for ``HandoverPhysics.run``: the wrist camera watches until a person has been seen ``confirm`` checks
    in a row. The stand-in person appears ``arrives_s`` seconds in (negative = never). ``box`` and ``seen`` hold the
    latest detection for the GIF overlay."""

    def __init__(
        self,
        sim: HandoverPhysics,
        oracle: SimPersonOracle,
        arrives_s: float,
        detect_hz: float = 5.0,
        confirm: int = 3,
    ) -> None:
        self._sim, self._oracle = sim, oracle
        self._arrives, self._period, self._confirm = arrives_s, 1.0 / detect_hz, confirm
        self._next, self._streak = 0.0, 0
        self.box: Optional[Tuple[int, int, int, int]] = None
        self.detected_at: Optional[float] = None

    def __call__(self, t: float) -> bool:
        self._sim.set_person_visible(0.0 <= self._arrives <= t)
        if t >= self._next:
            self._next = t + self._period
            self.box = self._oracle.detect()
            self._streak = self._streak + 1 if self.box else 0
        if self._streak >= self._confirm:
            self.detected_at = t
            return True
        return False
