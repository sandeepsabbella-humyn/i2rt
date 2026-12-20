"""Re-level the mounted OAK's calibration from the empty table, without a board: after the OAK is tilted, or to correct
a calibration's tilt and height.

    python runner.py level-oak --extrinsics oak.json --output oak_levelled.json

The OAK's depth of the empty table gives the table's plane in the OAK's frame, which fixes the camera's tilt (pitch and
roll) and height above the table exactly. What a plane cannot show, the turn about the vertical and the position
across the table, is kept from ``--extrinsics``: tilting the OAK changes neither much. The table is the largest plane
within ``--max-tilt-change-degrees`` of level as the old calibration sees it (walls are far from level), within
``--max-depth-metres`` of the OAK; it is fitted by RANSAC, then least squares on its points.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Tuple

import cv2
import numpy as np
import tyro
from scipy.spatial.transform import Rotation

INLIER_METRES = 0.01
RANSAC_TRIALS = 500
REFINE_BAND_METRES = 0.03
"""The stereo depth of the table bows by a few millimetres, so a 1 cm band holds several planes ~2 deg apart equally
well: the refit takes every point this near the RANSAC plane, which averages over the bow."""
REFINE_ITERATIONS = 30
MIN_TABLE_POINTS = 2000
POINT_STRIDE_PIXELS = 2
WARM_UP_SECONDS = 3.0
"""Depth frames in the first seconds after start are mostly empty while the stereo settles: they are dropped."""


@dataclass
class OakLevelArgs:
    extrinsics: Path
    """The OAK's current calibration (``calibrate-oak``'s JSON)."""
    output: Path
    """Where to write the levelled calibration (the same JSON, ``base_from_oak`` replaced)."""
    table_z: float = 0.0
    """The table top's height in the base frame, metres."""
    max_tilt_change_degrees: float = 30.0
    """How far the OAK may have been tilted since ``--extrinsics``: planes steeper than this are not the table."""
    max_depth_metres: float = 3.0
    """Points further from the OAK than this are left out: the table is nearer than the room's walls."""
    frames: int = 15
    """The depth is the median of this many frames."""
    width: int = 1280
    height: int = 720


def fit_table_plane(
    points_in_oak: np.ndarray,
    old_base_from_oak: np.ndarray,
    max_tilt_change_degrees: float,
    max_depth_metres: float,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """The table's plane in the OAK's frame: (unit normal pointing up, its centroid, inlier count, RMS distance in
    metres): the largest plane within ``max_tilt_change_degrees`` of level as the old calibration sees it."""
    candidates = points_in_oak[np.linalg.norm(points_in_oak, axis=1) < max_depth_metres]
    if len(candidates) < MIN_TABLE_POINTS:
        raise ValueError(f"only {len(candidates)} depth points within {max_depth_metres} m: is the table in view?")
    up_in_oak = old_base_from_oak[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    min_cosine_to_up = np.cos(np.radians(max_tilt_change_degrees))
    random = np.random.default_rng(seed)
    best_inliers = np.zeros(len(candidates), bool)
    for _ in range(RANSAC_TRIALS):
        first, second, third = candidates[random.choice(len(candidates), 3, replace=False)]
        normal = np.cross(second - first, third - first)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if abs(normal @ up_in_oak) < min_cosine_to_up:
            continue
        inliers = np.abs((candidates - first) @ normal) < INLIER_METRES
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    table = candidates[best_inliers]
    centroid = table.mean(axis=0)
    normal = np.linalg.svd(table - centroid, full_matrices=False)[2][2]
    for _ in range(REFINE_ITERATIONS):
        table = candidates[np.abs((candidates - centroid) @ normal) < REFINE_BAND_METRES]
        centroid = table.mean(axis=0)
        normal = np.linalg.svd(table - centroid, full_matrices=False)[2][2]
    normal *= np.sign(normal @ up_in_oak)
    residual = float(np.sqrt(np.mean(((table - centroid) @ normal) ** 2)))
    if len(table) < MIN_TABLE_POINTS:
        raise ValueError(f"the largest plane near the table has only {len(table)} points")
    return normal, centroid, len(table), residual


def levelled(
    old_base_from_oak: np.ndarray, table_normal_in_oak: np.ndarray, table_point_in_oak: np.ndarray, table_z: float
) -> np.ndarray:
    """The calibration turned by the smallest rotation that makes the table's normal point up, and raised or lowered so
    the table is at ``table_z``; its position across the table is kept."""
    old_rotation = old_base_from_oak[:3, :3]
    correction, _ = Rotation.align_vectors([[0.0, 0.0, 1.0]], [old_rotation @ table_normal_in_oak])
    result = old_base_from_oak.copy()
    result[:3, :3] = correction.as_matrix() @ old_rotation
    result[2, 3] = table_z - (result[:3, :3] @ table_point_in_oak)[2]
    return result


def median_depth_points(args: OakLevelArgs) -> np.ndarray:
    """(N, 3) points in the OAK colour camera's frame from the median of ``args.frames`` depth frames."""
    import depthai

    with depthai.Pipeline() as pipeline:
        colour = pipeline.create(depthai.node.Camera).build(depthai.CameraBoardSocket.CAM_A)
        colour_output = colour.requestOutput((args.width, args.height), depthai.ImgFrame.Type.BGR888i)
        colour_output.createOutputQueue(maxSize=1, blocking=False)  # depthai refuses an output nothing reads
        stereo = pipeline.create(depthai.node.StereoDepth).build(autoCreateCameras=True)
        stereo.setDepthAlign(depthai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(args.width, args.height)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        depth_queue = stereo.depth.createOutputQueue(maxSize=4, blocking=False)
        factory = pipeline.getDefaultDevice().readCalibration()
        camera_matrix = np.array(factory.getCameraIntrinsics(depthai.CameraBoardSocket.CAM_A, args.width, args.height))
        distortion = np.array(factory.getDistortionCoefficients(depthai.CameraBoardSocket.CAM_A))
        pipeline.start()
        started = time.monotonic()
        frames = []
        while len(frames) < args.frames:
            message = depth_queue.tryGet()
            if message is None:
                time.sleep(0.005)
                continue
            if time.monotonic() - started < WARM_UP_SECONDS:
                continue
            frames.append(message.getFrame()[::POINT_STRIDE_PIXELS, ::POINT_STRIDE_PIXELS].astype(np.float64))
    stacked = np.stack(frames)
    stacked[stacked == 0] = np.nan
    depth_metres = np.nan_to_num(np.nanmedian(stacked, axis=0)).ravel() / 1000.0
    rows, columns = np.mgrid[0 : args.height : POINT_STRIDE_PIXELS, 0 : args.width : POINT_STRIDE_PIXELS]
    pixels = np.column_stack([columns.ravel(), rows.ravel()]).astype(np.float64).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, camera_matrix, distortion).reshape(-1, 2)
    has_depth = depth_metres > 0
    return np.column_stack([rays[has_depth] * depth_metres[has_depth, None], depth_metres[has_depth]])


def run(args: Annotated[OakLevelArgs, tyro.conf.arg(name="")]) -> None:
    calibration = json.loads(args.extrinsics.read_text())
    old = np.array(calibration["base_from_oak"])
    print(f"reading {args.frames} depth frames of the empty table ...", flush=True)
    points = median_depth_points(args)
    try:
        normal, point, inliers, residual = fit_table_plane(
            points, old, args.max_tilt_change_degrees, args.max_depth_metres
        )
    except ValueError as error:
        raise SystemExit(f"cannot level the OAK: {error}") from None
    new = levelled(old, normal, point, args.table_z)
    turn = Rotation.from_matrix(new[:3, :3] @ old[:3, :3].T)
    print(f"table plane: {inliers} points, {residual * 1000:.1f} mm RMS")
    print(f"tilt corrected by {np.degrees(turn.magnitude()):.2f} deg (about {np.round(turn.as_rotvec(), 3).tolist()})")
    print(f"OAK height above the base: {old[2, 3]:.3f} m -> {new[2, 3]:.3f} m")
    calibration["base_from_oak"] = new.tolist()
    calibration["levelled"] = {
        "from": str(args.extrinsics),
        "table_points": inliers,
        "table_rms_millimetres": residual * 1000,
        "tilt_corrected_degrees": float(np.degrees(turn.magnitude())),
        "height_change_metres": float(new[2, 3] - old[2, 3]),
    }
    args.output.write_text(json.dumps(calibration, indent=1))
    print(f"wrote {args.output}")
