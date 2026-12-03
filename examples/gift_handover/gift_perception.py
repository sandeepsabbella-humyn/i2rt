"""Finding the gift in a wrist-camera frame, and turning the detection into a point on the table.

The pipeline for ``--pick-mode detect``: a detector gives a pixel (the centre of the gift's box); the camera model
turns that pixel into a ray in the base frame (camera pose = forward kinematics of the arm when the frame was taken,
plus the fixed camera-on-gripper offset); the ray is intersected with the horizontal plane through the gift's
mid-height, where the box centre sits. No depth sensor is needed because the gift stands on a table of known height.

``WristCamera`` defaults describe the *simulated* wrist camera. For a real GoPro they are an **uncalibrated guess**:
measure the mount offset, calibrate the intrinsics (see the README) before trusting a detected position.
"""

from dataclasses import dataclass
from difflib import get_close_matches
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Detection:
    center: Tuple[float, float]
    """Centre of the box, pixels (u right, v down)."""
    box: Tuple[float, float, float, float]
    """x0, y0, x1, y1 in pixels."""
    conf: float


@dataclass
class WristCamera:
    """Pinhole model of the wrist camera and where it sits on the gripper.

    The camera frame is the OpenCV convention (+X right, +Y down, +Z forward), which is also the repo's tool
    convention at ``grasp_site``, so a camera looking along the approach axis needs only a translation.
    """

    offset_xyz: Tuple[float, float, float] = (0.0, -0.05, -0.10)
    """Camera centre in the ``grasp_site`` frame, metres: 10 cm back from the fingertips and 5 cm above the jaws
    (tool -Y is up). Matches the simulated ``wrist_cam``."""
    rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Camera orientation relative to the tool frame, R = Rz(yaw) Ry(pitch) Rx(roll). Zero = looks along the approach
    axis with the image upright."""
    vfov_deg: float = 70.0
    """Vertical field of view, used for the intrinsics unless ``intrinsics`` is given. Square pixels, centred."""
    intrinsics: Optional[Tuple[float, float, float, float]] = None
    """Calibrated (fx, fy, cx, cy) in pixels at ``intrinsics_size``; scaled to the actual frame size."""
    intrinsics_size: Tuple[int, int] = (1280, 720)

    def camera_matrix(self, width: int, height: int) -> Tuple[float, float, float, float]:
        if self.intrinsics is not None:
            sx, sy = width / self.intrinsics_size[0], height / self.intrinsics_size[1]
            fx, fy, cx, cy = self.intrinsics
            return fx * sx, fy * sy, cx * sx, cy * sy
        f = 0.5 * height / np.tan(np.radians(self.vfov_deg) / 2.0)
        return f, f, width / 2.0, height / 2.0

    def pose_in_site(self) -> np.ndarray:
        """4x4 pose of the camera in the ``grasp_site`` frame."""
        t = np.eye(4)
        r, p, y = (np.radians(v) for v in self.rpy_deg)
        t[:3, :3] = Rotation.from_euler("zyx", [y, p, r]).as_matrix()
        t[:3, 3] = self.offset_xyz
        return t

    def pixel_to_plane(
        self, u: float, v: float, frame_shape: Tuple[int, ...], t_base_site: np.ndarray, plane_z: float
    ) -> Optional[np.ndarray]:
        """Where the ray through pixel (u, v) meets the horizontal plane ``z = plane_z`` (base frame), or None when
        the ray does not point down at it."""
        h, w = frame_shape[:2]
        fx, fy, cx, cy = self.camera_matrix(w, h)
        t_base_cam = t_base_site @ self.pose_in_site()
        direction = t_base_cam[:3, :3] @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        origin = t_base_cam[:3, 3]
        if direction[2] > -1e-6:
            return None
        return origin + direction * ((plane_z - origin[2]) / direction[2])


def consensus(
    dets: Sequence[Optional[Detection]], min_count: int = 3, max_spread_px: float = 20.0
) -> Optional[Detection]:
    """One detection from several frames: at least ``min_count`` of them within ``max_spread_px`` of the median
    centre. A single stray hit, or a detection that wanders between frames, returns None."""
    found = [d for d in dets if d is not None]
    if len(found) < min_count:
        return None
    pts = np.array([d.center for d in found])
    inliers = [
        d
        for d, dist in zip(found, np.linalg.norm(pts - np.median(pts, axis=0), axis=1), strict=True)
        if dist <= max_spread_px
    ]
    if len(inliers) < min_count:
        return None
    c = np.median(np.array([d.center for d in inliers]), axis=0)
    b = np.median(np.array([d.box for d in inliers]), axis=0)
    return Detection(
        (float(c[0]), float(c[1])),
        (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
        float(np.mean([d.conf for d in inliers])),
    )


class YoloGiftDetector:
    """Off-the-shelf YOLO (Ultralytics; AGPL-3.0, install it yourself) looking for the gift's class(es).

    The stock COCO model has no "gift" class: name the COCO class your gift is detected as (``classes=("cup",)``), or
    pass the weights of a model fine-tuned on your gift. Frames are BGR, as OpenCV and ffmpeg deliver them.
    """

    def __init__(self, model: str = "yolov8n.pt", classes: Sequence[str] = (), conf: float = 0.35) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model)
        names = dict(self._model.names)
        if not classes:
            raise ValueError(
                "no gift class given: pass --gift-classes with the class name(s) the model detects your gift as, "
                f"for example --gift-classes cup (this model knows {len(names)} classes; try `yolo` docs for the list)"
            )
        missing = [c for c in classes if c not in names.values()]
        if missing:
            hint = {m: get_close_matches(m, list(names.values()), n=3) for m in missing}
            raise ValueError(f"model {model!r} has no class {missing}; closest names: {hint}")
        self._ids = [i for i, n in names.items() if n in classes]
        self._conf = conf
        self._model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)  # warm-up: the first call is slow

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        res = self._model.predict(frame, classes=self._ids, conf=self._conf, verbose=False)[0]
        if len(res.boxes) == 0:
            return None
        confs = res.boxes.conf.cpu().numpy()
        i = int(confs.argmax())
        x0, y0, x1, y1 = (float(v) for v in res.boxes.xyxy[i].cpu().numpy())
        return Detection(((x0 + x1) / 2.0, (y0 + y1) / 2.0), (x0, y0, x1, y1), float(confs[i]))


class SimGiftOracle:
    """Finds the simulated gift from MuJoCo's segmentation render: its box and centre are the gift's visible pixels.

    The sim gift is a plain box a real detector would not recognise, so this stands in for the detector when
    exercising the localisation, planning and execution around it. It says nothing about YOLO's accuracy.
    """

    def __init__(self, cam: "object", geom_name: str = "gift_geom", min_pixels: int = 30) -> None:
        import mujoco

        self._cam = cam
        self._min = min_pixels
        self._gid = mujoco.mj_name2id(cam._sim.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)  # type: ignore[attr-defined]
        if self._gid < 0:
            raise ValueError(f"no geom {geom_name!r} in the scene")

    def detect(self, frame: Optional[np.ndarray] = None) -> Optional[Detection]:
        ids = self._cam.read_geom_ids()  # type: ignore[attr-defined]
        ys, xs = np.nonzero(ids == self._gid)
        if ys.size < self._min:
            return None
        x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
        return Detection(((x0 + x1) / 2.0, (y0 + y1) / 2.0), (x0, y0, x1, y1), 1.0)
