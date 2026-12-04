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
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from core.constants import ARM_DOFS, MIT_KD_MAX, MIT_KP_MAX, SITE
from core.contact_checks import CheckConfig, ContactMonitor
from core.scene import SceneConfig, build_scene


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
