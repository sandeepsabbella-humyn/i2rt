"""Recording a physics run: an overview video and labelled wrist-camera snapshots."""

import os
from typing import Callable, List, Sequence, Tuple

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from core.physics import HandoverPhysics, add_wrench_arrows

OVERVIEW_LOOKAT = [0.25, -0.12, 0.05]
OVERVIEW_DISTANCE = 1.3
OVERVIEW_AZIMUTH_DEGREES = 100.0
OVERVIEW_ELEVATION_DEGREES = -30.0
INSET_MARGIN = 10
SNAPSHOT_CONTACT_SHEET_COLUMNS = 4
FRAME_PERIOD_SECONDS = 1 / 30
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


def draw_outlined_text(
    image: np.ndarray, text: str, origin: Tuple[int, int], color: Tuple[int, int, int], scale: float
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def point_overview_camera(
    camera: object,
    lookat: Sequence[float] = OVERVIEW_LOOKAT,
    distance: float = OVERVIEW_DISTANCE,
    azimuth_degrees: float = OVERVIEW_AZIMUTH_DEGREES,
    elevation_degrees: float = OVERVIEW_ELEVATION_DEGREES,
) -> None:
    camera.lookat[:] = lookat  # type: ignore[attr-defined]
    camera.distance = distance  # type: ignore[attr-defined]
    camera.azimuth = azimuth_degrees  # type: ignore[attr-defined]
    camera.elevation = elevation_degrees  # type: ignore[attr-defined]


class VideoRecorder:
    """Renders the overview camera on every frame callback, with an optional wrist-camera inset and wrench readout."""

    def __init__(
        self,
        simulation: HandoverPhysics,
        disturbance_body_name: str,
        shows_wrench: bool,
        wrist_insets: Sequence[Callable[[], np.ndarray]] = (),
        overview_lookat: Sequence[float] = OVERVIEW_LOOKAT,
        overview_distance: float = OVERVIEW_DISTANCE,
        overview_azimuth_degrees: float = OVERVIEW_AZIMUTH_DEGREES,
        overview_elevation_degrees: float = OVERVIEW_ELEVATION_DEGREES,
    ) -> None:
        self._simulation = simulation
        self._renderer = mujoco.Renderer(simulation.model, 480, 854)
        self._camera = mujoco.MjvCamera()
        point_overview_camera(
            self._camera, overview_lookat, overview_distance, overview_azimuth_degrees, overview_elevation_degrees
        )
        self._disturbance_body_id = simulation.model.body(disturbance_body_name).id
        self._shows_wrench = shows_wrench
        self._wrist_insets = wrist_insets
        self.frames: List[np.ndarray] = []

    def on_frame(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._renderer.update_scene(data, self._camera)
        if self._shows_wrench:
            add_wrench_arrows(self._renderer.scene, data.xipos[self._disturbance_body_id], self._simulation.wrench)
        image = self._renderer.render().copy()
        left = INSET_MARGIN
        for wrist_inset in self._wrist_insets:
            inset = wrist_inset()
            inset_height, inset_width = inset.shape[:2]
            bottom = image.shape[0] - INSET_MARGIN
            image[bottom - inset_height : bottom, left : left + inset_width] = inset
            left += inset_width + INSET_MARGIN
        if self._shows_wrench:
            self._draw_wrench_readout(image)
        self.frames.append(image)

    def _draw_wrench_readout(self, image: np.ndarray) -> None:
        force, torque = self._simulation.wrench[:3], self._simulation.wrench[3:]
        force_text = (
            f"force  [{force[0]:+5.1f} {force[1]:+5.1f} {force[2]:+5.1f}] N   |F| {np.linalg.norm(force):4.1f}"
        )
        torque_text = (
            f"torque [{torque[0]:+5.2f} {torque[1]:+5.2f} {torque[2]:+5.2f}] Nm  |T| {np.linalg.norm(torque):4.2f}"
        )
        draw_outlined_text(image, force_text, (12, 26), (255, 140, 0), 0.6)
        draw_outlined_text(image, torque_text, (12, 50), (90, 140, 255), 0.6)

    def close(self) -> None:
        self._renderer.close()

    def write(self, path: str) -> None:
        imageio.mimsave(path, self.frames, duration=FRAME_PERIOD_SECONDS, loop=0)
        print(f"wrote {path} ({len(self.frames)} frames)")


class SnapshotRecorder:
    """Saves a labelled wrist-camera frame every ``period_seconds`` of simulated time, plus a contact sheet."""

    def __init__(
        self,
        read_wrist_image: Callable[[], np.ndarray],
        label_at: Callable[[float], str],
        period_seconds: float,
    ) -> None:
        self._read_wrist_image = read_wrist_image
        self._label_at = label_at
        self._period_seconds = period_seconds
        self._next_snapshot_seconds = 0.0
        self.snapshots: List[np.ndarray] = []

    def on_frame(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        simulated_seconds = float(data.time)
        if simulated_seconds < self._next_snapshot_seconds:
            return
        self._next_snapshot_seconds = simulated_seconds + self._period_seconds
        image = self._read_wrist_image().copy()
        draw_outlined_text(
            image, f"t={simulated_seconds:5.1f}s  {self._label_at(simulated_seconds)}", (10, 24), WHITE, 0.65
        )
        self.snapshots.append(image)

    def write(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        for index, image in enumerate(self.snapshots):
            imageio.imwrite(os.path.join(directory, f"frame_{index:02d}.jpg"), image, quality=85)
        columns = SNAPSHOT_CONTACT_SHEET_COLUMNS
        blank_tiles = [np.zeros_like(self.snapshots[0])] * (-len(self.snapshots) % columns)
        tiles = self.snapshots + blank_tiles
        sheet_rows = [np.hstack(tiles[start : start + columns]) for start in range(0, len(tiles), columns)]
        imageio.imwrite(os.path.join(directory, "contact_sheet.jpg"), np.vstack(sheet_rows), quality=85)
        print(f"wrote {len(self.snapshots)} wrist-camera frames and contact_sheet.jpg to {directory}")
