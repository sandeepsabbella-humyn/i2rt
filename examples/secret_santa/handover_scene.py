"""MuJoCo scene (table, person stand-in, a physical gift) and a dynamic runner for the gift handover.

``SimRobot`` only teleports joint angles, so it cannot show that a controller *tracks* a plan or that a
payload is really carried. This module does: the composed YAM + gripper model is loaded with a table and a
free-body gift added, and driven the way the hardware is -- MIT-style torque
``tau = kp (q* - q) + kd (dq* - dq) + gravity`` per joint, with the YAM's real kp/kd. Gravity comes from the
model *without* the gift, as on the robot, so the payload is an unmodelled disturbance the PD gains have
to absorb.

Joint Coulomb friction is modelled (MuJoCo ``frictionloss``, values from the arm config); viscous drag is
not -- at these speeds it is negligible. The runner also watches every contact and fails the run on a
self-collision, an arm/table or arm/gift hit, a fingertip passing into the gift or table, or the TCP (the
gripper's flange frame) reaching the gift.

Not modelled: motor torque limits, encoder quantisation, latency, the real gripper's force limiter.
"""

from collections import deque
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

ARM_DOFS = 6
MIT_KP_MAX = 500.0
MIT_KD_MAX = 5.0
"""DM motors encode kp on 0..500 and kd on 0..5 in an MIT frame (i2rt/motor_drivers/utils.py)."""
SITE = "grasp_site"
"""Fingertip midpoint, the planner's tool frame."""
TCP_SITE = "tcp_site"
"""The gripper's flange frame, ~15 cm behind the fingertips. The \"TCP never reaches the gift\" check uses it."""
# Contact softness for everything that must not be passed through: stiffer than MuJoCo's default (timeconst
# 0.02 s) but still >= 2 timesteps, which MuJoCo needs for stability.
STIFF_SOLREF = [0.005, 1.0]
STIFF_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]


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


@dataclass
class ControlConfig:
    joint_friction: bool = True
    """Plant: give each arm joint Coulomb friction (the arm config's ``coulomb_friction``, N m)."""
    friction_ff: bool = False
    """Controller: add ``coulomb_friction * sign(q_dot)`` feedforward, as the hardware's
    ``use_coulomb_friction`` does (with a small velocity deadband so it does not chatter at rest)."""
    ki: float = 0.0
    """Controller: integral gain as a fraction of kp per second (tau_i = ki * kp * integral of the error). The
    integral is clamped at ``i_limit_frac`` x each joint's Coulomb friction and stops accumulating while clamped.
    0 = off."""
    i_limit_frac: float = 1.5
    """Integral clamp, as a multiple of the joint's Coulomb friction. The integral can only cancel a constant
    disturbance up to this torque, so a large bias needs a larger clamp (and risks more windup)."""
    gripper_kp: float = 300.0
    gripper_kd: float = 10.0
    armature: float = 0.005
    """Reflected rotor inertia per arm joint, kg m^2. An assumption, needed for a stable step."""
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    """Multipliers on the arm config's kp / kd (for gain sweeps)."""
    wrist_kp_scale: float = 1.0
    wrist_kd_scale: float = 1.0
    """Extra multipliers on joints 4-6 only (the DM4310 wrist), on top of the two above."""
    clamp_to_mit: bool = True
    """Clip the scaled gains to the motor's MIT-mode range (kp <= 500, kd <= 5): the motor cannot take more, and
    the YAM's joints 1-3 already sit at kd = 5."""
    torque_limit: bool = True
    """Clip each joint's commanded torque at its motor's TORQUE_MAX (28 N m on joints 1-3, 10 N m on 4-6)."""
    latency_s: Optional[float] = None
    """None = ideal loop (kd applied as implicit joint damping). A number >= 0 switches to an explicit PD whose
    torque reaches the joint that many seconds after the state it was computed from, as on the real CAN loop."""


@dataclass
class DisturbanceConfig:
    """Random wrench on the gripper body, world frame, along all three force and all three torque axes."""

    force_std: float = 0.0
    """Stationary standard deviation of each force component, N."""
    torque_std: float = 0.0
    """Stationary standard deviation of each torque component, N m."""
    corr_time_s: float = 0.05
    """Correlation time of the noise. Each axis is an Ornstein-Uhlenbeck (low-passed Gaussian) process, so the
    spectrum is band-limited like a real bump or cable drag; white noise at 500 Hz is not a physical wrench."""
    seed: int = 0
    body: str = "gripper"
    force_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Constant force added to the random one, N (a dragging cable, a mis-modelled payload)."""
    torque_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Constant torque added to the random one, N m."""


def add_wrench_arrows(
    scn: mujoco.MjvScene, origin: np.ndarray, wrench: np.ndarray, force_scale: float = 0.05, torque_scale: float = 0.4
) -> None:
    """Append two arrows to an MjvScene: the force (orange, ``force_scale`` m per N) and the torque vector (blue,
    ``torque_scale`` m per N m, right-hand rule), both drawn at ``origin`` in the world frame."""
    for vec, scale, rgba in (
        (wrench[:3], force_scale, (1.0, 0.45, 0.0, 0.95)),
        (wrench[3:], torque_scale, (0.2, 0.45, 1.0, 0.95)),
    ):
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6 or scn.ngeom >= scn.maxgeom:
            continue
        tip = origin + vec / norm * min(norm * scale, 0.5)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.011, origin, tip)
        g.rgba[:] = rgba
        scn.ngeom += 1


class WrenchNoise:
    def __init__(self, cfg: DisturbanceConfig, h: float) -> None:
        self._rng = np.random.default_rng(cfg.seed)
        self._sigma = np.array([cfg.force_std] * 3 + [cfg.torque_std] * 3)
        self._a = float(np.exp(-h / cfg.corr_time_s))
        self._x = self._rng.standard_normal(6) * self._sigma  # start in the stationary distribution
        self._bias = np.array([*cfg.force_bias, *cfg.torque_bias], float)

    def step(self) -> np.ndarray:
        self._x = self._a * self._x + np.sqrt(1.0 - self._a**2) * self._sigma * self._rng.standard_normal(6)
        return self._x + self._bias


@dataclass
class CheckConfig:
    pen_tol: float = 0.002
    """Fingertips (pads) may not penetrate the gift or the table by more than this, metres. A firm squeeze is a
    millimetre or so of soft-contact penetration; anything deeper is a pass-through."""
    touch_tol: float = 1e-4
    """Self-collision, arm/table and arm/gift contacts fail at any penetration deeper than this."""
    tcp_clearance: float = 0.01
    """Minimum distance from the TCP (flange frame) to the gift box, metres."""


ROLE_OTHER, ROLE_ARM, ROLE_FINGER, ROLE_TABLE, ROLE_GIFT = range(5)


@dataclass
class ContactStat:
    count: int = 0
    max_depth: float = 0.0
    first_t: Optional[float] = None
    pair: str = ""


class ContactMonitor:
    """Classifies every contact in a step and keeps the worst of each kind, plus the TCP-to-gift distance."""

    KINDS = ("self", "arm_table", "arm_gift", "finger_table", "finger_gift")

    def __init__(self, model: mujoco.MjModel, arm_bodies: List[str]) -> None:
        self.model = model
        arm = {model.body(n).id for n in arm_bodies}
        fingers = {model.body(n).id for n in ("tip_left", "tip_right")}
        self.role = np.full(model.ngeom, ROLE_OTHER, dtype=int)
        for g in range(model.ngeom):
            b, name = model.geom_bodyid[g], model.geom(g).name
            if b in fingers:
                self.role[g] = ROLE_FINGER
            elif b in arm:
                self.role[g] = ROLE_ARM
            elif name == "floor" or name.startswith("table"):
                self.role[g] = ROLE_TABLE
            elif name == "gift_geom":
                self.role[g] = ROLE_GIFT
        self._kind = {
            (ROLE_ARM, ROLE_ARM): "self",
            (ROLE_ARM, ROLE_FINGER): "self",
            (ROLE_ARM, ROLE_TABLE): "arm_table",
            (ROLE_ARM, ROLE_GIFT): "arm_gift",
            (ROLE_FINGER, ROLE_TABLE): "finger_table",
            (ROLE_FINGER, ROLE_GIFT): "finger_gift",
        }  # finger/finger (the two pads meeting when closed on nothing) and gift/table are not hits
        self.stats = {k: ContactStat() for k in self.KINDS}
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.grasp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self.gift_body = model.body("gift").id
        self.gift_half = np.asarray(model.geom("gift_geom").size, float)
        self.tcp_min = np.inf
        self.grasp_min = np.inf

    def _box_sdf(self, data: mujoco.MjData, point: np.ndarray) -> float:
        local = data.xmat[self.gift_body].reshape(3, 3).T @ (point - data.xpos[self.gift_body])
        q = np.abs(local) - self.gift_half
        return float(np.linalg.norm(np.maximum(q, 0.0)) + min(q.max(), 0.0))

    def scan(self, data: mujoco.MjData, t: float) -> None:
        m = self.model
        for i in range(data.ncon):
            c = data.contact[i]
            kind = self._kind.get(tuple(sorted((self.role[c.geom1], self.role[c.geom2]))))
            if kind is None:
                continue
            depth = -float(c.dist)
            st = self.stats[kind]
            st.count += 1
            if st.first_t is None:
                st.first_t = t
            if depth > st.max_depth:
                st.max_depth = depth
                st.pair = f"{m.body(m.geom_bodyid[c.geom1]).name}/{m.body(m.geom_bodyid[c.geom2]).name}"
        self.tcp_min = min(self.tcp_min, self._box_sdf(data, data.site_xpos[self.tcp_id]))
        self.grasp_min = min(self.grasp_min, self._box_sdf(data, data.site_xpos[self.grasp_id]))

    def failures(self, chk: CheckConfig, tcp_check: bool = True) -> List[str]:
        out = []
        for kind in self.KINDS:
            st = self.stats[kind]
            tol = chk.pen_tol if kind.startswith("finger") else chk.touch_tol
            if st.max_depth > tol:
                out.append(
                    f"{kind}: {st.max_depth * 1000:.1f} mm deep at t={st.first_t:.2f}s ({st.pair}), limit {tol * 1000:.1f} mm"
                )
        if tcp_check and self.tcp_min < chk.tcp_clearance:
            out.append(
                f"tcp: came within {self.tcp_min * 1000:.0f} mm of the gift, limit {chk.tcp_clearance * 1000:.0f} mm"
            )
        return out


@dataclass
class TrackingLog:
    t: List[float] = field(default_factory=list)
    q_des: List[np.ndarray] = field(default_factory=list)
    q_act: List[np.ndarray] = field(default_factory=list)
    site_des: List[np.ndarray] = field(default_factory=list)
    site_act: List[np.ndarray] = field(default_factory=list)
    gift: List[np.ndarray] = field(default_factory=list)
    label: List[str] = field(default_factory=list)
    traj_start: int = 0
    traj_end: int = 0
    monitor: Optional[ContactMonitor] = None
    wrench_rms: Optional[np.ndarray] = None
    """RMS of the injected disturbance per axis (fx, fy, fz, tx, ty, tz)."""
    torque_util_max: Optional[np.ndarray] = None
    """Peak |commanded torque| / motor TORQUE_MAX per arm joint (before clipping; > 1 means it saturated)."""
    torque_sat_frac: Optional[np.ndarray] = None
    """Fraction of physics steps each joint's torque was clipped."""
    gains_clipped: Optional[List[str]] = None


class HandoverPhysics:
    """Dynamic plant: scene + PD/gravity-comp torque control tracking a planned joint trajectory."""

    ARM_BODIES = ["base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right"]

    def __init__(
        self,
        xml_path: str,
        scene: SceneConfig,
        pick_xyz: np.ndarray,
        drop_xyz: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        coulomb_friction: np.ndarray,
        ctrl: Optional[ControlConfig] = None,
        torque_limits: Optional[np.ndarray] = None,
        dist: Optional[DisturbanceConfig] = None,
    ) -> None:
        self.cfg = scene
        self.ctrl = ctrl or ControlConfig()
        self.dist = dist or DisturbanceConfig()
        self.model = build_scene(xml_path, scene, pick_xyz, drop_xyz)
        self.data = mujoco.MjData(self.model)
        self.person_geoms = [
            i for i in range(self.model.ngeom) if (self.model.geom(i).name or "").startswith("person_")
        ]
        # Gravity-comp model = the robot without the gift, like the real controller's.
        self._arm_model = mujoco.MjModel.from_xml_path(xml_path)
        self._arm_data = mujoco.MjData(self._arm_model)
        wrist = (
            np.array([1.0] * 3 + [self.ctrl.wrist_kp_scale] * 3),
            np.array([1.0] * 3 + [self.ctrl.wrist_kd_scale] * 3),
        )
        kp_s = np.asarray(kp, float) * self.ctrl.kp_scale * wrist[0]
        kd_s = np.asarray(kd, float) * self.ctrl.kd_scale * wrist[1]
        self.gains_clipped: List[str] = []
        if self.ctrl.clamp_to_mit:
            for i in range(ARM_DOFS):
                if kp_s[i] > MIT_KP_MAX:
                    self.gains_clipped.append(f"kp[{i + 1}] {kp_s[i]:.0f}->{MIT_KP_MAX:.0f}")
                if kd_s[i] > MIT_KD_MAX:
                    self.gains_clipped.append(f"kd[{i + 1}] {kd_s[i]:.1f}->{MIT_KD_MAX:.1f}")
            kp_s, kd_s = np.minimum(kp_s, MIT_KP_MAX), np.minimum(kd_s, MIT_KD_MAX)
        self._kp, self._kd = kp_s, kd_s
        self._tau_lim = (
            np.full(ARM_DOFS, np.inf)
            if torque_limits is None or not self.ctrl.torque_limit
            else np.asarray(torque_limits, float)
        )
        self._explicit = self.ctrl.latency_s is not None
        self._queue: deque = deque()
        self.wrench = np.zeros(6)
        """The disturbance applied on the latest physics step (world frame), for drawing."""
        self.wrench_origin = np.zeros(3)
        self._coulomb = np.asarray(coulomb_friction, float)
        self._i_max = self.ctrl.i_limit_frac * self._coulomb
        self._integral = np.zeros(ARM_DOFS)
        self._gkp = self.ctrl.gripper_kp
        m = self.model
        # The PD damping term is applied as MuJoCo joint damping (integrated implicitly), not as an explicit
        # torque: the wrist links are so light that an explicit kd = 1.5 at a 2 ms step is unstable. The motor's
        # reflected rotor inertia (armature) is a modelling assumption, not a measured value.
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.dof_damping[:ARM_DOFS] = 0.0 if self._explicit else self._kd
        m.dof_armature[:ARM_DOFS] = self.ctrl.armature
        if self.ctrl.joint_friction:
            m.dof_frictionloss[:ARM_DOFS] = self._coulomb
        for name in ("joint7", "joint8"):
            m.dof_damping[m.joint(name).dofadr[0]] = self.ctrl.gripper_kd
        self._fingers = [m.joint("joint7"), m.joint("joint8")]
        self._finger_range = self._fingers[0].range.copy()
        self._gift_adr = m.joint("gift_free").qposadr[0]
        self._site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self._arm_site_id = mujoco.mj_name2id(self._arm_model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self._pick_xyz = np.asarray(pick_xyz, float)

    # -- helpers -------------------------------------------------------------------------

    def _finger_target(self, g: float) -> float:
        lo, hi = self._finger_range
        return float(lo + np.clip(g, 0.0, 1.0) * (hi - lo))

    def _gift_rest(self) -> np.ndarray:
        return np.array([self._pick_xyz[0], self._pick_xyz[1], self.cfg.table_z + self.cfg.gift_size[2] / 2])

    def _set_state(self, data: mujoco.MjData, q_arm: np.ndarray, gripper: float, gift_xyz: np.ndarray) -> None:
        data.qpos[:ARM_DOFS] = q_arm
        for f in self._fingers:
            data.qpos[f.qposadr[0]] = self._finger_target(gripper)
        a = self._gift_adr
        data.qpos[a : a + 3] = gift_xyz
        data.qpos[a + 3 : a + 7] = [1, 0, 0, 0]

    def reset(self, q_arm: np.ndarray, gripper: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._set_state(self.data, q_arm, gripper, self._gift_rest())
        self._integral[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _gravity(self) -> np.ndarray:
        d = self._arm_data
        d.qpos[: self._arm_model.nq] = self.data.qpos[: self._arm_model.nq]
        d.qvel[:] = 0.0
        mujoco.mj_forward(self._arm_model, d)
        return d.qfrc_bias[:ARM_DOFS].copy()

    def _site_of(self, q_arm: np.ndarray) -> np.ndarray:
        d = self._arm_data
        d.qpos[:ARM_DOFS] = q_arm
        mujoco.mj_kinematics(self._arm_model, d)
        return d.site_xpos[self._arm_site_id].copy()

    def _apply_control(self, q_des: np.ndarray, dq_des: np.ndarray, g_des: float, h: float) -> None:
        d, c = self.data, self.ctrl
        err = q_des - d.qpos[:ARM_DOFS]
        if self._explicit:
            tau = self._kp * err + self._kd * (dq_des - d.qvel[:ARM_DOFS]) + self._gravity()
        else:
            # kd (q_dot* - q_dot) = kd q_dot* - kd q_dot; the -kd q_dot half is the joint damping set in __init__.
            tau = self._kp * err + self._kd * dq_des + self._gravity()
        if c.friction_ff:
            v = d.qvel[:ARM_DOFS]
            tau = tau + self._coulomb * np.where(np.abs(v) > 0.01, np.sign(v), 0.0)
        if c.ki > 0.0:
            nxt = self._integral + c.ki * self._kp * err * h
            ok = np.abs(nxt) <= self._i_max  # anti-windup: stop integrating once clamped
            self._integral = np.where(ok, nxt, self._integral)
            tau = tau + self._integral
        self._util_max = np.maximum(self._util_max, np.abs(tau) / self._tau_lim)
        sat = np.abs(tau) > self._tau_lim
        self._sat_steps += sat
        tau = np.clip(tau, -self._tau_lim, self._tau_lim)
        if self._queue is not None and len(self._queue) > 0:  # latency: apply the torque computed n steps ago
            self._queue.append(tau)
            tau = self._queue.popleft()
        d.qfrc_applied[:ARM_DOFS] = tau
        # Both fingers are driven identically; pushing only joint7 and letting joint8 follow through the soft
        # equality constraint pinches the gift off-centre and tips it.
        for f in self._fingers:
            d.qfrc_applied[f.dofadr[0]] = self._gkp * (self._finger_target(g_des) - d.qpos[f.qposadr[0]])

    # -- kinematic plan check --------------------------------------------------------------

    def check_plan(self, traj_q: np.ndarray, labels: List[str], dt: float, chk: CheckConfig) -> List[str]:
        """Pose the scene at every planned sample (no dynamics) and report any collision.

        Covers self-collision, arm/table, arm/gift, and fingertips against the table and the (still resting) gift
        up to the moment the jaws start to close. After that the gift is taken out: fingertip-on-gift contact is
        the grasp itself, and the dynamic run judges it.
        """
        data = mujoco.MjData(self.model)
        mon = ContactMonitor(self.model, self.ARM_BODIES)
        closing = next((i for i, s in enumerate(labels) if s.endswith(":gripper")), len(labels))
        away = np.array([0.0, 0.0, -5.0])
        for i, row in enumerate(traj_q):
            self._set_state(data, row[:ARM_DOFS], row[ARM_DOFS], self._gift_rest() if i < closing else away)
            mujoco.mj_forward(self.model, data)
            mon.scan(data, i * dt)
        fails = mon.failures(chk, tcp_check=True)
        self._plan_monitor = mon
        return fails

    # -- run -----------------------------------------------------------------------------

    def set_person_visible(self, visible: bool) -> None:
        """Show or hide the stand-in person (alpha 0 = absent). The camera sees only what is drawn."""
        for gid in self.person_geoms:
            self.model.geom_rgba[gid, 3] = 1.0 if visible else 0.0

    def _hold_until(
        self,
        gate: Callable[[float], bool],
        q0: np.ndarray,
        dt: float,
        sub: int,
        h: float,
        timeout_s: float,
        viewer: Optional[object],
        real_time: bool,
        frame_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]],
        frame_dt: float,
    ) -> None:
        """Hold the look pose under the same controller until ``gate`` opens."""
        import time

        zeros = np.zeros(ARM_DOFS)
        t, next_frame, wall0 = 0.0, 0.0, time.monotonic()
        while not gate(t):
            if t >= timeout_s:
                raise TimeoutError(f"no person seen in {timeout_s:.0f} s")
            for _ in range(sub):
                self._apply_control(q0[:ARM_DOFS], zeros, q0[ARM_DOFS], h)
                mujoco.mj_step(self.model, self.data)
            t += dt
            if frame_cb is not None and t >= next_frame:
                frame_cb(self.model, self.data)
                next_frame += frame_dt
            if viewer is not None:
                if not viewer.is_running():  # type: ignore[attr-defined]
                    raise TimeoutError("viewer closed while waiting for a person")
                viewer.sync()  # type: ignore[attr-defined]
            if real_time:
                delay = wall0 + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)

    def run(
        self,
        traj_q: np.ndarray,
        labels: List[str],
        dt: float,
        settle_s: float = 1.0,
        tail_s: float = 2.0,
        viewer: Optional[object] = None,
        real_time: bool = False,
        frame_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]] = None,
        frame_dt: float = 1 / 30,
        gate: Optional[Callable[[float], bool]] = None,
        gate_timeout_s: float = 60.0,
    ) -> TrackingLog:
        """Track ``traj_q`` (T x 7: six joints then the 0..1 gripper command) sampled every ``dt`` seconds.

        With a ``gate``, the arm first holds ``traj_q[0]`` (the look pose) and the trajectory starts only once
        ``gate(t)`` returns True; ``t`` is the simulated waiting time. Raises ``TimeoutError`` after
        ``gate_timeout_s`` of simulated time without the gate opening."""
        import time

        n0, n2 = round(settle_s / dt), round(tail_s / dt)
        ref = np.vstack([np.repeat(traj_q[:1], n0, 0), traj_q, np.repeat(traj_q[-1:], n2, 0)])
        ref_labels = ["settle"] * n0 + list(labels) + ["tail"] * n2
        vel = np.gradient(ref, dt, axis=0)
        self.reset(ref[0, :ARM_DOFS], ref[0, ARM_DOFS])
        sub = max(round(dt / self.model.opt.timestep), 1)
        h = dt / sub
        self.model.opt.timestep = h
        mon = ContactMonitor(self.model, self.ARM_BODIES)
        log = TrackingLog(traj_start=n0, traj_end=n0 + len(traj_q), monitor=mon)
        n_delay = round((self.ctrl.latency_s or 0.0) / h)
        self._queue = deque([np.zeros(ARM_DOFS)] * n_delay)
        self._util_max = np.zeros(ARM_DOFS)
        self._sat_steps = np.zeros(ARM_DOFS)
        has_dist = (
            self.dist.force_std > 0
            or self.dist.torque_std > 0
            or any(self.dist.force_bias)
            or any(self.dist.torque_bias)
        )
        noise = WrenchNoise(self.dist, h) if has_dist else None
        body = self.model.body(self.dist.body).id
        w_sq, n_steps = np.zeros(6), 0
        if gate is not None:
            self._hold_until(gate, ref[0], dt, sub, h, gate_timeout_s, viewer, real_time, frame_cb, frame_dt)
        next_frame = 0.0
        wall0 = time.monotonic()
        for k in range(len(ref) - 1):
            for s in range(sub):
                a = s / sub
                q_des = (1 - a) * ref[k, :ARM_DOFS] + a * ref[k + 1, :ARM_DOFS]
                dq_des = (1 - a) * vel[k, :ARM_DOFS] + a * vel[k + 1, :ARM_DOFS]
                g_des = (1 - a) * ref[k, ARM_DOFS] + a * ref[k + 1, ARM_DOFS]
                self._apply_control(q_des, dq_des, g_des, h)
                if noise is not None:
                    w = noise.step()
                    self.wrench = w.copy()
                    self.data.xfrc_applied[body, :6] = w
                    w_sq += w * w
                n_steps += 1
                mujoco.mj_step(self.model, self.data)
                mon.scan(self.data, k * dt + (s + 1) * h)  # every step: a brief hit must not slip between ticks
            t = (k + 1) * dt
            q_ref = ref[k + 1]
            log.t.append(t)
            log.q_des.append(q_ref[:ARM_DOFS].copy())
            log.q_act.append(self.data.qpos[:ARM_DOFS].copy())
            log.site_des.append(self._site_of(q_ref[:ARM_DOFS]))
            log.site_act.append(self.data.site_xpos[self._site_id].copy())
            log.gift.append(self.data.qpos[self._gift_adr : self._gift_adr + 3].copy())
            log.label.append(ref_labels[k + 1])
            if frame_cb is not None and t >= next_frame:
                frame_cb(self.model, self.data)
                next_frame += frame_dt
            if viewer is not None:
                if not viewer.is_running():  # type: ignore[attr-defined]
                    break
                with viewer.lock():  # type: ignore[attr-defined]
                    viewer.user_scn.ngeom = 0  # type: ignore[attr-defined]
                    add_wrench_arrows(viewer.user_scn, self.data.xipos[body], self.wrench)  # type: ignore[attr-defined]
                viewer.sync()  # type: ignore[attr-defined]
            if real_time:
                delay = wall0 + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        self.data.xfrc_applied[:] = 0.0
        log.wrench_rms = np.sqrt(w_sq / max(n_steps, 1))
        log.torque_util_max = self._util_max.copy()
        log.torque_sat_frac = self._sat_steps / max(n_steps, 1)
        log.gains_clipped = list(self.gains_clipped)
        return log


def summarize(
    log: TrackingLog, drop_xyz: np.ndarray, cfg: SceneConfig, chk: CheckConfig, tol_m: float = 0.05
) -> Dict[str, object]:
    """Tracking error, payload delivery and the collision checks, as plain numbers plus a pass/fail verdict."""
    a, b = log.traj_start, log.traj_end
    qe = np.degrees(np.abs(np.array(log.q_act)[a:b] - np.array(log.q_des)[a:b]))
    ee = np.linalg.norm(np.array(log.site_act)[a:b] - np.array(log.site_des)[a:b], axis=1) * 1000
    gift = np.array(log.gift)
    lab = log.label[a:b]
    i_grasp = max(i for i, s in enumerate(lab) if s.startswith("grasp"))
    i_rel = min(i for i, s in enumerate(lab) if s.startswith("release"))
    carry = slice(i_grasp, i_rel)
    held_gap = np.linalg.norm(gift[a:b][carry] - np.array(log.site_act)[a:b][carry], axis=1) * 1000
    final = gift[-1]
    xy_err = float(np.linalg.norm(final[:2] - drop_xyz[:2]))
    resting_z = cfg.table_z + cfg.gift_size[2] / 2
    lifted = float(gift[a:b, 2].max() - resting_z)
    on_table = bool(abs(final[2] - resting_z) < 0.01)
    delivered = on_table and xy_err < tol_m and lifted > 0.04
    mon = log.monitor
    assert mon is not None
    failures = mon.failures(chk)
    return {
        "joint_err_deg_rms": np.sqrt((qe**2).mean(0)),
        "joint_err_deg_max": qe.max(0),
        "ee_err_mm_rms": float(np.sqrt((ee**2).mean())),
        "ee_err_mm_max": float(ee.max()),
        "carry_gift_to_tool_mm_max": float(held_gap.max()),
        "gift_lifted_m": lifted,
        "gift_final_xyz": final,
        "gift_xy_err_to_target_m": xy_err,
        "gift_resting_on_table": on_table,
        "delivered": delivered,
        "contacts": {k: (v.count, v.max_depth, v.pair) for k, v in mon.stats.items()},
        "tcp_min_clearance_m": mon.tcp_min,
        "grasp_site_min_clearance_m": mon.grasp_min,
        "torque_util_max": log.torque_util_max,
        "torque_sat_frac": log.torque_sat_frac,
        "wrench_rms": log.wrench_rms,
        "gains_clipped": log.gains_clipped,
        "check_failures": failures,
        "passed": delivered and not failures,
    }
