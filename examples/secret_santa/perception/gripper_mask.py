"""Where the gripper hides the wrist camera's view: the pixels its jaws cover.

The camera is bolted to the gripper, so the jaws sit at about the same pixels in every frame. Two steps find them:

1. **Where they can be** (once, at startup): every mesh triangle of the gripper body and its fingers in the arm's
   MuJoCo model, projected through the calibrated camera with the fingers open (as they are while the PC looks for
   gifts), then grown by ``REGION_MARGIN_PIXELS``. The model alone is not tight enough: the calibration places it
   ~20 px off, and the real fingers are slimmer, with larger cut-outs, than the model's.
2. **Where they are** (every frame): the dark pixels inside that region (the jaws are black; Otsu's threshold on the
   region's brightness), closed and opened to drop the fingers' texture. Only dark patches lying mostly on the model's
   own jaws are kept: the real jaws always overlap them (the offset is small next to a finger's width), and a shadow
   or a dark object in the margin does not. The table seen through a finger's cut-out stays visible.
"""

from typing import NamedTuple, Tuple

import cv2
import mujoco
import numpy as np

from perception.camera_model import WristCamera

GRIPPER_BODY_NAMES = ("gripper", "tip_left", "tip_right")
TOOL_SITE_NAME = "grasp_site"
REGION_MARGIN_PIXELS = 40
"""The model's outline is grown by this to cover the calibration's offset and the model's fingers' shape."""
MIN_ON_MODEL_FRACTION = 0.5
"""A dark patch is a jaw only if at least this much of it lies on the model's jaws."""
JAW_SMOOTHING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
JAW_MARGIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
"""The dark pixels are grown by this (3 px on every side): a jaw's soft edge is not an edge of a box."""


class GripperRegion(NamedTuple):
    model: np.ndarray
    """(height, width) bool: the model's jaws, projected."""
    search: np.ndarray
    """``model`` grown by ``REGION_MARGIN_PIXELS``: where the real jaws can be."""


def gripper_region(xml_path: str, camera: WristCamera, image_shape: Tuple[int, int]) -> GripperRegion:
    """Where the open gripper's jaws are in the model, and where the real ones can be."""
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    gripper_bodies = {model.body(name).id for name in GRIPPER_BODY_NAMES}
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE and model.jnt_bodyid[joint] in gripper_bodies:
            data.qpos[model.jnt_qposadr[joint]] = model.jnt_range[joint][1]  # a finger slide's upper limit is open
    mujoco.mj_forward(model, data)
    site = model.site(TOOL_SITE_NAME).id
    tool_in_world = np.eye(4)
    tool_in_world[:3, :3] = data.site_xmat[site].reshape(3, 3)
    tool_in_world[:3, 3] = data.site_xpos[site]
    world_in_tool = np.linalg.inv(tool_in_world)
    mask = np.zeros(image_shape, np.uint8)
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in gripper_bodies or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        in_world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        in_tool = in_world @ world_in_tool[:3, :3].T + world_in_tool[:3, 3]
        pixels = camera.project(in_tool, np.eye(4))  # the tool frame stands in for the base frame
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        triangles = pixels[faces]
        in_front = ~np.isnan(triangles).any(axis=(1, 2))
        for triangle in np.round(triangles[in_front]).astype(np.int32):
            cv2.fillConvexPoly(mask, triangle, 1)
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REGION_MARGIN_PIXELS + 1,) * 2))
    return GripperRegion(mask.astype(bool), grown.astype(bool))


def jaws_in_frame(lightness: np.ndarray, region: GripperRegion) -> np.ndarray:
    """(height, width) bool: the jaws in this frame, from its brightness (CIELAB L, 8-bit) inside ``region``."""
    if not region.search.any():
        return region.search.copy()
    threshold, _ = cv2.threshold(lightness[region.search], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((lightness < threshold) & region.search).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, JAW_SMOOTHING)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, JAW_SMOOTHING)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    on_model = np.bincount(labels[region.model], minlength=count)
    jaws = np.isin(
        labels,
        [
            label
            for label in range(1, count)
            if on_model[label] >= MIN_ON_MODEL_FRACTION * stats[label, cv2.CC_STAT_AREA]
        ],
    )
    return cv2.dilate(jaws.astype(np.uint8), JAW_MARGIN).astype(bool)
