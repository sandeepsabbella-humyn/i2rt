"""The MuJoCo scene: table, floor, person stand-in, markers, the gift, finger pads and the wrist camera."""

from dataclasses import dataclass
from itertools import pairwise
from typing import Tuple

import mujoco
import numpy as np

from core.constants import SITE, STIFF_SOLIMP, STIFF_SOLREF


@dataclass
class SceneConfig:
    """Everything is in the robot base frame (origin on the base plate, +X toward the person, +Z up)."""

    table_z: float = 0.0
    """Height of the table top. The arm is bolted to it, so 0 puts the base plate on the table."""
    table_x: Tuple[float, float] = (-0.30, 0.95)
    table_y_half: float = 0.55
    table_thickness: float = 0.04
    table_height: float = 0.74
    person_x: float = 1.15
    """Where the stand-in person stands. Visual only: it does not collide."""
    gift_size: Tuple[float, float, float] = (0.04, 0.04, 0.06)
    gift_mass: float = 0.06
    wrist_cam_fovy_deg: float = 70.0
    """Vertical field of view of the wrist camera. MuJoCo cameras are pinhole: no lens distortion (GoPro 'Wide' is
    fisheye-like; emulate it afterwards, or use the GoPro's Linear lens mode)."""
    wrist_cam_offset: Tuple[float, float, float] = (0.0, -0.05, -0.10)
    """``wrist_cam`` position in the tool frame (X right, Y down, Z forward from ``grasp_site``): 10 cm back from
    the fingertips and 5 cm above the jaws, looking along the approach axis."""


def build_scene(xml_path: str, cfg: SceneConfig, pick_xyz: np.ndarray, drop_xyz: np.ndarray) -> mujoco.MjModel:
    """Load the composed arm model and add a table, floor, person stand-in, target markers and the gift."""
    spec = mujoco.MjSpec.from_file(xml_path)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    wb = spec.worldbody
    box, cyl, cap, sph = (
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_SPHERE,
    )
    wood = [0.62, 0.45, 0.28, 1.0]

    # Convex-hull meshes of neighbouring links overlap a few mm at some joint angles (base/link1 does at
    # joint1 = -90 deg). Harmless for kinematics, but under contact dynamics it shoves the arm, so adjacent
    # bodies never collide. The existing excludes cover only the wrist.
    chain = ["base", "link1", "link2", "link3", "link4", "link5", "gripper"]
    pairs = list(pairwise(chain)) + [
        ("link5", "tip_left"),
        ("link5", "tip_right"),
        ("gripper", "tip_right"),
    ]
    existing = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    for a, b in pairs:
        if frozenset((a, b)) not in existing and spec.body(a) is not None and spec.body(b) is not None:
            spec.add_exclude(bodyname1=a, bodyname2=b)

    wb.add_light(pos=[0.4, -0.3, 2.5], dir=[0, 0.1, -1], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(
        name="floor",
        type=box,
        size=[2.5, 2.5, 0.01],
        pos=[0.4, 0.0, cfg.table_z - cfg.table_height - 0.01],
        rgba=[0.32, 0.34, 0.38, 1.0],
    )

    # Table: a top plus four legs. The base plate sits on the top (welded to the world, so no contact).
    x0, x1 = cfg.table_x
    cx, hx, hy, t = 0.5 * (x0 + x1), 0.5 * (x1 - x0), cfg.table_y_half, cfg.table_thickness
    wb.add_geom(
        name="table_top",
        type=box,
        size=[hx, hy, t / 2],
        pos=[cx, 0.0, cfg.table_z - t / 2],
        rgba=wood,
        friction=[1.0, 0.005, 0.0001],
        solref=STIFF_SOLREF,
        solimp=STIFF_SOLIMP,
    )
    leg_h = cfg.table_height - t
    for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        wb.add_geom(
            name=f"table_leg{i}",
            type=box,
            size=[0.025, 0.025, leg_h / 2],
            pos=[cx + sx * (hx - 0.04), sy * (hy - 0.04), cfg.table_z - t - leg_h / 2],
            rgba=[0.45, 0.32, 0.2, 1.0],
        )

    # Person stand-in across the table, facing the arm. Visual only (contype/conaffinity 0).
    px = cfg.person_x
    z0 = cfg.table_z - cfg.table_height
    for name, typ, size, pos, rgba in [
        ("person_legs", cap, [0.09, 0.40, 0], [px, 0.0, z0 + 0.5], [0.2, 0.25, 0.45, 1]),
        ("person_torso", cap, [0.15, 0.22, 0], [px, 0.0, z0 + 1.2], [0.75, 0.3, 0.25, 1]),
        ("person_head", sph, [0.11, 0, 0], [px, 0.0, z0 + 1.72], [0.9, 0.75, 0.62, 1]),
    ]:
        wb.add_geom(name=name, type=typ, size=size, pos=pos, rgba=rgba, contype=0, conaffinity=0)

    # Flat markers on the table: blue = where the gift starts, green = where it should land.
    for name, xyz, rgba in [
        ("pick_marker", pick_xyz, [0.2, 0.4, 1.0, 0.5]),
        ("drop_marker", drop_xyz, [0.2, 0.9, 0.3, 0.5]),
    ]:
        wb.add_geom(
            name=name,
            type=cyl,
            size=[0.05, 0.0008, 0],
            pos=[xyz[0], xyz[1], cfg.table_z + 0.0008],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )

    gift = wb.add_body(name="gift", pos=[pick_xyz[0], pick_xyz[1], cfg.table_z + cfg.gift_size[2] / 2])
    gift.add_freejoint().name = "gift_free"
    gift.add_geom(
        name="gift_geom",
        type=box,
        size=[s / 2 for s in cfg.gift_size],
        mass=cfg.gift_mass,
        rgba=[0.85, 0.1, 0.15, 1.0],
        friction=[1.0, 0.005, 0.0001],
        solref=STIFF_SOLREF,
        solimp=STIFF_SOLIMP,
    )
    _add_finger_pads(spec)
    _add_wrist_camera(spec, cfg)
    return spec.compile()


def _add_wrist_camera(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    """Add ``wrist_cam`` on the gripper body: the single camera (a GoPro on the wrist) looks along the approach axis.

    MuJoCo cameras look along their local -Z with +Y up; ``xyaxes`` gives the camera's right and up vectors.
    """
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
    site_p, site_r = data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()
    body = model.body("gripper")
    r_body = data.xmat[body.id].reshape(3, 3)
    pos_world = site_p + site_r @ np.asarray(cfg.wrist_cam_offset)
    # camera looks along tool +Z (approach); its up is tool -Y (tool Y points down); its right is tool +X
    right_b, up_b = r_body.T @ site_r[:, 0], r_body.T @ (-site_r[:, 1])
    spec.body("gripper").add_camera(
        name="wrist_cam",
        pos=list(r_body.T @ (pos_world - data.xpos[body.id])),
        xyaxes=list(right_b) + list(up_b),
        fovy=cfg.wrist_cam_fovy_deg,
    )


def _add_finger_pads(
    spec: mujoco.MjSpec, thickness: float = 0.008, half_width: float = 0.0175, length: float = 0.05
) -> None:
    """Give each fingertip a flat box pad for contact and switch its mesh collision off.

    MuJoCo collides a mesh through its convex hull, and the hull of the hollow tip is a wedge whose slanted edges
    grip a box badly. The pads sit on the tips' inner faces, ``length`` back from the ``grasp_site`` (the
    fingertip ends); the tip meshes stay as visuals. This changes the sim scene only, not the repo's models.
    """
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[model.joint("joint7").qposadr[0]] = data.qpos[model.joint("joint8").qposadr[0]] = model.joint(
        "joint7"
    ).range[1]
    mujoco.mj_forward(model, data)  # open jaws at q = 0; the pad frames are defined against this pose
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
    site_p, site_r = data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()
    for name in ("tip_left", "tip_right"):
        body = model.body(name)
        gid = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body.id)
        mid = model.geom_dataid[gid]
        v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        in_site = (site_r.T @ ((data.geom_xmat[gid].reshape(3, 3) @ v.T).T + data.geom_xpos[gid] - site_p).T).T
        near_tip = in_site[(in_site[:, 2] > -0.01) & (in_site[:, 2] <= 0.002)]  # last cm toward the fingertip end
        side = np.sign(near_tip[:, 0].mean())  # jaw-stroke side (tool X) this finger lives on
        inner = np.abs(near_tip[:, 0]).min()
        centre_site = np.array([side * (inner + thickness / 2), 0.0, -length / 2])
        centre_world = site_p + site_r @ centre_site
        r_body = data.xmat[body.id].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (r_body.T @ site_r).flatten())
        b = spec.body(name)
        b.add_geom(
            name=f"{name}_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[thickness / 2, half_width, length / 2],
            pos=r_body.T @ (centre_world - data.xpos[body.id]),
            quat=quat,
            friction=[1.5, 0.005, 0.0001],
            solref=STIFF_SOLREF,
            solimp=STIFF_SOLIMP,
            rgba=[0.1, 0.1, 0.1, 1.0],
        )
        for g in b.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.contype, g.conaffinity = 0, 0
