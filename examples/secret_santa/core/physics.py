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

from core.arm_profile import ArmProfile, ControlMode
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
    i_limit_fraction: float = 1.5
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
    latency_seconds: Optional[float] = None
    """None = ideal loop (kd applied as implicit joint damping). A number >= 0 switches to an explicit PD whose
    torque reaches the joint that many seconds after the state it was computed from, as on the real CAN loop."""


@dataclass
class DisturbanceConfig:
    """Random wrench on the gripper body, world frame, along all three force and all three torque axes."""

    force_std: float = 0.0
    """Stationary standard deviation of each force component, N."""
    torque_std: float = 0.0
    """Stationary standard deviation of each torque component, N m."""
    corr_time_seconds: float = 0.05
    """Correlation time of the noise. Each axis is an Ornstein-Uhlenbeck (low-passed Gaussian) process, so the
    spectrum is band-limited like a real bump or cable drag; white noise at 500 Hz is not a physical wrench."""
    seed: int = 0
    body: Optional[str] = None
    """Body the wrench acts on; None means the arm's gripper mount body."""
    force_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Constant force added to the random one, N (a dragging cable, a mis-modelled payload)."""
    torque_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Constant torque added to the random one, N m."""


def add_wrench_arrows(
    scene: mujoco.MjvScene,
    origin: np.ndarray,
    wrench: np.ndarray,
    force_scale: float = 0.05,
    torque_scale: float = 0.4,
) -> None:
    """Append two arrows to an MjvScene: the force (orange, ``force_scale`` m per N) and the torque vector (blue,
    ``torque_scale`` m per N m, right-hand rule), both drawn at ``origin`` in the world frame."""
    for vector, scale, rgba in (
        (wrench[:3], force_scale, (1.0, 0.45, 0.0, 0.95)),
        (wrench[3:], torque_scale, (0.2, 0.45, 1.0, 0.95)),
    ):
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6 or scene.ngeom >= scene.maxgeom:
            continue
        arrow_tip = origin + vector / norm * min(norm * scale, 0.5)
        arrow_geom = scene.geoms[scene.ngeom]
        mujoco.mjv_connector(arrow_geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.011, origin, arrow_tip)
        arrow_geom.rgba[:] = rgba
        scene.ngeom += 1


class WrenchNoise:
    def __init__(self, config: DisturbanceConfig, physics_timestep_seconds: float) -> None:
        self._random_generator = np.random.default_rng(config.seed)
        self._standard_deviations = np.array([config.force_std] * 3 + [config.torque_std] * 3)
        self._decay_per_step = float(np.exp(-physics_timestep_seconds / config.corr_time_seconds))
        self._noise_state = (
            self._random_generator.standard_normal(6) * self._standard_deviations
        )  # start in the stationary distribution
        self._bias = np.array([*config.force_bias, *config.torque_bias], float)

    def step(self) -> np.ndarray:
        self._noise_state = self._decay_per_step * self._noise_state + np.sqrt(
            1.0 - self._decay_per_step**2
        ) * self._standard_deviations * self._random_generator.standard_normal(6)
        return self._noise_state + self._bias


@dataclass
class TrackingLog:
    time_seconds: List[float] = field(default_factory=list)
    desired_joint_positions: List[np.ndarray] = field(default_factory=list)
    actual_joint_positions: List[np.ndarray] = field(default_factory=list)
    desired_site_positions: List[np.ndarray] = field(default_factory=list)
    actual_site_positions: List[np.ndarray] = field(default_factory=list)
    gift: List[np.ndarray] = field(default_factory=list)
    label: List[str] = field(default_factory=list)
    trajectory_start_index: int = 0
    trajectory_end_index: int = 0
    contact_monitor: Optional[ContactMonitor] = None
    wrench_rms: Optional[np.ndarray] = None
    """RMS of the injected disturbance per axis (fx, fy, fz, tx, ty, tz)."""
    peak_torque_utilisation: Optional[np.ndarray] = None
    """Peak |commanded torque| / motor TORQUE_MAX per arm joint (before clipping; > 1 means it saturated)."""
    torque_saturation_fraction: Optional[np.ndarray] = None
    """Fraction of physics steps each joint's torque was clipped."""
    gains_clipped: Optional[List[str]] = None


class HandoverPhysics:
    """Dynamic plant: scene + PD/gravity-comp torque control tracking a planned joint trajectory."""

    def __init__(
        self,
        profile: ArmProfile,
        scene: SceneConfig,
        pick_xyz: np.ndarray,
        drop_xyz: np.ndarray,
        control: Optional[ControlConfig] = None,
        disturbance: Optional[DisturbanceConfig] = None,
    ) -> None:
        self.profile = profile
        self.scene_config = scene
        self.control = control or ControlConfig()
        self.disturbance = disturbance or DisturbanceConfig()
        self.model = build_scene(profile, scene, pick_xyz, drop_xyz)
        self.data = mujoco.MjData(self.model)
        self.person_geoms = [
            joint_index
            for joint_index in range(self.model.ngeom)
            if (self.model.geom(joint_index).name or "").startswith("person_")
        ]
        # Gravity-comp model = the robot without the gift, like the real controller's.
        self._arm_model = mujoco.MjModel.from_xml_path(profile.xml_path)
        self._arm_data = mujoco.MjData(self._arm_model)
        self._uses_position_actuators = profile.control_mode is ControlMode.POSITION_ACTUATORS
        self.gains_clipped: List[str] = []
        self._torque_delay_queue: deque = deque()
        self.wrench = np.zeros(6)
        """The disturbance applied on the latest physics step (world frame), for drawing."""
        self.wrench_origin = np.zeros(3)
        self._peak_torque_utilisation = np.zeros(ARM_DOFS)
        self._saturated_step_counts = np.zeros(ARM_DOFS)
        if self._uses_position_actuators:
            self._init_position_actuators()
        else:
            self._init_torque_pd()
        model = self.model
        self._fingers = [model.joint(joint_name) for joint_name in profile.finger_joint_names]
        self._finger_open_ends, self._finger_closed_ends = [], []
        for finger, is_open_at_upper_limit in zip(self._fingers, profile.finger_open_at_upper_limit, strict=True):
            lower_limit, upper_limit = finger.range
            self._finger_open_ends.append(float(upper_limit if is_open_at_upper_limit else lower_limit))
            self._finger_closed_ends.append(float(lower_limit if is_open_at_upper_limit else upper_limit))
        self._gift_qpos_address = model.joint("gift_free").qposadr[0]
        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self._arm_site_id = mujoco.mj_name2id(self._arm_model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self._pick_xyz = np.asarray(pick_xyz, float)

    def _init_torque_pd(self) -> None:
        profile, control_config, model = self.profile, self.control, self.model
        wrist_kp_scales = np.array([1.0] * 3 + [control_config.wrist_kp_scale] * 3)
        wrist_kd_scales = np.array([1.0] * 3 + [control_config.wrist_kd_scale] * 3)
        scaled_kp = np.asarray(profile.kp, float) * control_config.kp_scale * wrist_kp_scales
        scaled_kd = np.asarray(profile.kd, float) * control_config.kd_scale * wrist_kd_scales
        if control_config.clamp_to_mit:
            for joint_index in range(ARM_DOFS):
                if scaled_kp[joint_index] > MIT_KP_MAX:
                    self.gains_clipped.append(f"kp[{joint_index + 1}] {scaled_kp[joint_index]:.0f}->{MIT_KP_MAX:.0f}")
                if scaled_kd[joint_index] > MIT_KD_MAX:
                    self.gains_clipped.append(f"kd[{joint_index + 1}] {scaled_kd[joint_index]:.1f}->{MIT_KD_MAX:.1f}")
            scaled_kp, scaled_kd = np.minimum(scaled_kp, MIT_KP_MAX), np.minimum(scaled_kd, MIT_KD_MAX)
        self._kp, self._kd = scaled_kp, scaled_kd
        self._joint_torque_limits = (
            np.full(ARM_DOFS, np.inf)
            if profile.torque_limits is None or not control_config.torque_limit
            else np.asarray(profile.torque_limits, float)
        )
        self._uses_explicit_pd = control_config.latency_seconds is not None
        self._coulomb = np.asarray(profile.coulomb_friction, float)
        self._integral_limit = control_config.i_limit_fraction * self._coulomb
        self._integral = np.zeros(ARM_DOFS)
        self._gripper_kp = control_config.gripper_kp
        # The PD damping term is applied as MuJoCo joint damping (integrated implicitly), not as an explicit
        # torque: the wrist links are so light that an explicit kd = 1.5 at a 2 ms step is unstable. The motor's
        # reflected rotor inertia (armature) is a modelling assumption, not a measured value.
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.dof_damping[:ARM_DOFS] = 0.0 if self._uses_explicit_pd else self._kd
        model.dof_armature[:ARM_DOFS] = control_config.armature
        if control_config.joint_friction:
            model.dof_frictionloss[:ARM_DOFS] = self._coulomb
        for joint_name in profile.finger_joint_names:
            model.dof_damping[model.joint(joint_name).dofadr[0]] = control_config.gripper_kd

    def _init_position_actuators(self) -> None:
        """The model's own gains, gravity compensation, armature and friction stay as the file declares them."""
        model, profile = self.model, self.profile
        self._arm_actuator_ids = [model.actuator(name).id for name in profile.arm_actuator_names]
        assert profile.gripper_actuator_name is not None
        self._gripper_actuator_id = model.actuator(profile.gripper_actuator_name).id
        self._joint_torque_limits = model.actuator_forcerange[self._arm_actuator_ids, 1].copy()

    def _finger_target(self, finger_index: int, gripper_command: float) -> float:
        closed_end = self._finger_closed_ends[finger_index]
        open_end = self._finger_open_ends[finger_index]
        return closed_end + float(np.clip(gripper_command, 0.0, 1.0)) * (open_end - closed_end)

    def _gift_rest(self) -> np.ndarray:
        return np.array(
            [self._pick_xyz[0], self._pick_xyz[1], self.scene_config.table_z + self.scene_config.gift_size[2] / 2]
        )

    def _set_state(
        self, data: mujoco.MjData, arm_joint_positions: np.ndarray, gripper: float, gift_xyz: np.ndarray
    ) -> None:
        data.qpos[:ARM_DOFS] = arm_joint_positions
        for finger_index, finger in enumerate(self._fingers):
            data.qpos[finger.qposadr[0]] = self._finger_target(finger_index, gripper)
        gift_address = self._gift_qpos_address
        data.qpos[gift_address : gift_address + 3] = gift_xyz
        data.qpos[gift_address + 3 : gift_address + 7] = [1, 0, 0, 0]

    def reset(self, arm_joint_positions: np.ndarray, gripper: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._set_state(self.data, arm_joint_positions, gripper, self._gift_rest())
        if not self._uses_position_actuators:
            self._integral[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _gravity(self) -> np.ndarray:
        arm_data = self._arm_data
        arm_data.qpos[: self._arm_model.nq] = self.data.qpos[: self._arm_model.nq]
        arm_data.qvel[:] = 0.0
        mujoco.mj_forward(self._arm_model, arm_data)
        return arm_data.qfrc_bias[:ARM_DOFS].copy()

    def _site_of(self, arm_joint_positions: np.ndarray) -> np.ndarray:
        arm_data = self._arm_data
        arm_data.qpos[:ARM_DOFS] = arm_joint_positions
        mujoco.mj_kinematics(self._arm_model, arm_data)
        return arm_data.site_xpos[self._arm_site_id].copy()

    def _apply_control(
        self,
        desired_joint_positions: np.ndarray,
        desired_joint_velocities: np.ndarray,
        desired_gripper_command: float,
        physics_timestep_seconds: float,
    ) -> None:
        if self._uses_position_actuators:
            self._apply_position_actuators(desired_joint_positions, desired_gripper_command)
            return
        data, control_config = self.data, self.control
        position_error = desired_joint_positions - data.qpos[:ARM_DOFS]
        if self._uses_explicit_pd:
            joint_torques = (
                self._kp * position_error
                + self._kd * (desired_joint_velocities - data.qvel[:ARM_DOFS])
                + self._gravity()
            )
        else:
            # kd (q_dot* - q_dot) = kd q_dot* - kd q_dot; the -kd q_dot half is the joint damping set in __init__.
            joint_torques = self._kp * position_error + self._kd * desired_joint_velocities + self._gravity()
        if control_config.friction_ff:
            joint_velocities = data.qvel[:ARM_DOFS]
            joint_torques = joint_torques + self._coulomb * np.where(
                np.abs(joint_velocities) > 0.01, np.sign(joint_velocities), 0.0
            )
        if control_config.ki > 0.0:
            next_integral = self._integral + control_config.ki * self._kp * position_error * physics_timestep_seconds
            within_limit = np.abs(next_integral) <= self._integral_limit  # anti-windup: stop integrating once clamped
            self._integral = np.where(within_limit, next_integral, self._integral)
            joint_torques = joint_torques + self._integral
        self._peak_torque_utilisation = np.maximum(
            self._peak_torque_utilisation, np.abs(joint_torques) / self._joint_torque_limits
        )
        saturated = np.abs(joint_torques) > self._joint_torque_limits
        self._saturated_step_counts += saturated
        joint_torques = np.clip(joint_torques, -self._joint_torque_limits, self._joint_torque_limits)
        if (
            self._torque_delay_queue is not None and len(self._torque_delay_queue) > 0
        ):  # latency: apply the torque computed n steps ago
            self._torque_delay_queue.append(joint_torques)
            joint_torques = self._torque_delay_queue.popleft()
        data.qfrc_applied[:ARM_DOFS] = joint_torques
        # Both fingers are driven identically; pushing only joint7 and letting joint8 follow through the soft
        # equality constraint pinches the gift off-centre and tips it.
        for finger_index, finger in enumerate(self._fingers):
            data.qfrc_applied[finger.dofadr[0]] = self._gripper_kp * (
                self._finger_target(finger_index, desired_gripper_command) - data.qpos[finger.qposadr[0]]
            )

    def _apply_position_actuators(self, desired_joint_positions: np.ndarray, desired_gripper_command: float) -> None:
        """Command the model's position actuators. The second finger follows the first through the model's own
        equality constraint, as it does on the real gripper."""
        data = self.data
        data.ctrl[self._arm_actuator_ids] = desired_joint_positions
        data.ctrl[self._gripper_actuator_id] = self._finger_target(0, desired_gripper_command)
        arm_actuator_forces = data.actuator_force[self._arm_actuator_ids]
        self._peak_torque_utilisation = np.maximum(
            self._peak_torque_utilisation, np.abs(arm_actuator_forces) / self._joint_torque_limits
        )
        self._saturated_step_counts += np.abs(arm_actuator_forces) >= self._joint_torque_limits

    def check_plan(
        self,
        trajectory_joint_positions: np.ndarray,
        labels: List[str],
        timestep_seconds: float,
        check_config: CheckConfig,
    ) -> List[str]:
        """Pose the scene at every planned sample (no dynamics) and report any collision.

        Covers self-collision, arm/table, arm/gift, and fingertips against the table and the (still resting) gift
        up to the moment the jaws start to close. After that the gift is taken out: fingertip-on-gift contact is
        the grasp itself, and the dynamic run judges it.
        """
        data = mujoco.MjData(self.model)
        contact_monitor = ContactMonitor(self.model, self.profile)
        gripper_closing_index = next(
            (sample_index for sample_index, label in enumerate(labels) if label.endswith(":gripper")), len(labels)
        )
        away = np.array([0.0, 0.0, -5.0])
        for sample_index, sample_row in enumerate(trajectory_joint_positions):
            self._set_state(
                data,
                sample_row[:ARM_DOFS],
                sample_row[ARM_DOFS],
                self._gift_rest() if sample_index < gripper_closing_index else away,
            )
            mujoco.mj_forward(self.model, data)
            contact_monitor.scan(data, sample_index * timestep_seconds)
        failures = contact_monitor.failures(check_config, tcp_check=True)
        self.plan_contact_monitor = contact_monitor
        return failures

    def set_person_visible(self, visible: bool) -> None:
        """Show or hide the stand-in person (alpha 0 = absent). The camera sees only what is drawn."""
        for geom_id in self.person_geoms:
            self.model.geom_rgba[geom_id, 3] = 1.0 if visible else 0.0

    def _hold_until(
        self,
        gate: Callable[[float], bool],
        initial_joint_positions: np.ndarray,
        timestep_seconds: float,
        substeps: int,
        physics_timestep_seconds: float,
        timeout_seconds: float,
        viewer: Optional[object],
        real_time: bool,
        on_frame: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]],
        frame_period_seconds: float,
    ) -> None:
        """Hold the look pose under the same controller until ``gate`` opens."""
        import time

        zeros = np.zeros(ARM_DOFS)
        elapsed_seconds, next_frame, wall_start_time = 0.0, 0.0, time.monotonic()
        while not gate(elapsed_seconds):
            if elapsed_seconds >= timeout_seconds:
                raise TimeoutError(f"no person seen in {timeout_seconds:.0f} s")
            for _ in range(substeps):
                self._apply_control(
                    initial_joint_positions[:ARM_DOFS],
                    zeros,
                    initial_joint_positions[ARM_DOFS],
                    physics_timestep_seconds,
                )
                mujoco.mj_step(self.model, self.data)
            elapsed_seconds += timestep_seconds
            if on_frame is not None and elapsed_seconds >= next_frame:
                on_frame(self.model, self.data)
                next_frame += frame_period_seconds
            if viewer is not None:
                if not viewer.is_running():  # type: ignore[attr-defined]
                    raise TimeoutError("viewer closed while waiting for a person")
                viewer.sync()  # type: ignore[attr-defined]
            if real_time:
                delay = wall_start_time + elapsed_seconds - time.monotonic()
                if delay > 0:
                    time.sleep(delay)

    def run(
        self,
        trajectory_joint_positions: np.ndarray,
        labels: List[str],
        timestep_seconds: float,
        settle_seconds: float = 1.0,
        tail_seconds: float = 2.0,
        viewer: Optional[object] = None,
        real_time: bool = False,
        on_frame: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]] = None,
        frame_period_seconds: float = 1 / 30,
        gate: Optional[Callable[[float], bool]] = None,
        gate_timeout_seconds: float = 60.0,
    ) -> TrackingLog:
        """Track ``traj_q`` (T x 7: six joints then the 0..1 gripper command) sampled every ``dt`` seconds.

        With a ``gate``, the arm first holds ``traj_q[0]`` (the look pose) and the trajectory starts only once
        ``gate(t)`` returns True; ``t`` is the simulated waiting time. Raises ``TimeoutError`` after
        ``gate_timeout_s`` of simulated time without the gate opening."""
        import time

        settle_sample_count, tail_sample_count = (
            round(settle_seconds / timestep_seconds),
            round(tail_seconds / timestep_seconds),
        )
        reference = np.vstack(
            [
                np.repeat(trajectory_joint_positions[:1], settle_sample_count, 0),
                trajectory_joint_positions,
                np.repeat(trajectory_joint_positions[-1:], tail_sample_count, 0),
            ]
        )
        reference_labels = ["settle"] * settle_sample_count + list(labels) + ["tail"] * tail_sample_count
        reference_velocities = np.gradient(reference, timestep_seconds, axis=0)
        self.reset(reference[0, :ARM_DOFS], reference[0, ARM_DOFS])
        substeps = max(round(timestep_seconds / self.model.opt.timestep), 1)
        physics_timestep_seconds = timestep_seconds / substeps
        self.model.opt.timestep = physics_timestep_seconds
        contact_monitor = ContactMonitor(self.model, self.profile)
        tracking_log = TrackingLog(
            trajectory_start_index=settle_sample_count,
            trajectory_end_index=settle_sample_count + len(trajectory_joint_positions),
            contact_monitor=contact_monitor,
        )
        delay_step_count = round((self.control.latency_seconds or 0.0) / physics_timestep_seconds)
        self._torque_delay_queue = deque([np.zeros(ARM_DOFS)] * delay_step_count)
        self._peak_torque_utilisation = np.zeros(ARM_DOFS)
        self._saturated_step_counts = np.zeros(ARM_DOFS)
        has_disturbance = (
            self.disturbance.force_std > 0
            or self.disturbance.torque_std > 0
            or any(self.disturbance.force_bias)
            or any(self.disturbance.torque_bias)
        )
        noise = WrenchNoise(self.disturbance, physics_timestep_seconds) if has_disturbance else None
        body = self.model.body(self.disturbance.body or self.profile.mount_body_name).id
        wrench_square_sum, step_count = np.zeros(6), 0
        if gate is not None:
            self._hold_until(
                gate,
                reference[0],
                timestep_seconds,
                substeps,
                physics_timestep_seconds,
                gate_timeout_seconds,
                viewer,
                real_time,
                on_frame,
                frame_period_seconds,
            )
        next_frame = 0.0
        wall_start_time = time.monotonic()
        for sample_index in range(len(reference) - 1):
            for substep_index in range(substeps):
                blend = substep_index / substeps
                desired_joint_positions = (1 - blend) * reference[sample_index, :ARM_DOFS] + blend * reference[
                    sample_index + 1, :ARM_DOFS
                ]
                desired_joint_velocities = (1 - blend) * reference_velocities[
                    sample_index, :ARM_DOFS
                ] + blend * reference_velocities[sample_index + 1, :ARM_DOFS]
                desired_gripper_command = (1 - blend) * reference[sample_index, ARM_DOFS] + blend * reference[
                    sample_index + 1, ARM_DOFS
                ]
                self._apply_control(
                    desired_joint_positions,
                    desired_joint_velocities,
                    desired_gripper_command,
                    physics_timestep_seconds,
                )
                if noise is not None:
                    wrench = noise.step()
                    self.wrench = wrench.copy()
                    self.data.xfrc_applied[body, :6] = wrench
                    wrench_square_sum += wrench * wrench
                step_count += 1
                mujoco.mj_step(self.model, self.data)
                contact_monitor.scan(
                    self.data, sample_index * timestep_seconds + (substep_index + 1) * physics_timestep_seconds
                )  # every step: a brief hit must not slip between ticks
            elapsed_seconds = (sample_index + 1) * timestep_seconds
            reference_row = reference[sample_index + 1]
            tracking_log.time_seconds.append(elapsed_seconds)
            tracking_log.desired_joint_positions.append(reference_row[:ARM_DOFS].copy())
            tracking_log.actual_joint_positions.append(self.data.qpos[:ARM_DOFS].copy())
            tracking_log.desired_site_positions.append(self._site_of(reference_row[:ARM_DOFS]))
            tracking_log.actual_site_positions.append(self.data.site_xpos[self._site_id].copy())
            tracking_log.gift.append(self.data.qpos[self._gift_qpos_address : self._gift_qpos_address + 3].copy())
            tracking_log.label.append(reference_labels[sample_index + 1])
            if on_frame is not None and elapsed_seconds >= next_frame:
                on_frame(self.model, self.data)
                next_frame += frame_period_seconds
            if viewer is not None:
                if not viewer.is_running():  # type: ignore[attr-defined]
                    break
                with viewer.lock():  # type: ignore[attr-defined]
                    viewer.user_scn.ngeom = 0  # type: ignore[attr-defined]
                    add_wrench_arrows(viewer.user_scn, self.data.xipos[body], self.wrench)  # type: ignore[attr-defined]
                viewer.sync()  # type: ignore[attr-defined]
            if real_time:
                delay = wall_start_time + elapsed_seconds - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        self.data.xfrc_applied[:] = 0.0
        tracking_log.wrench_rms = np.sqrt(wrench_square_sum / max(step_count, 1))
        tracking_log.peak_torque_utilisation = self._peak_torque_utilisation.copy()
        tracking_log.torque_saturation_fraction = self._saturated_step_counts / max(step_count, 1)
        tracking_log.gains_clipped = list(self.gains_clipped)
        return tracking_log


def summarize(
    tracking_log: TrackingLog,
    drop_xyz: np.ndarray,
    scene_config: SceneConfig,
    check_config: CheckConfig,
    tolerance_meters: float = 0.05,
) -> Dict[str, object]:
    """Tracking error, payload delivery and the collision checks, as plain numbers plus a pass/fail verdict."""
    start_index, end_index = tracking_log.trajectory_start_index, tracking_log.trajectory_end_index
    joint_error_degrees = np.degrees(
        np.abs(
            np.array(tracking_log.actual_joint_positions)[start_index:end_index]
            - np.array(tracking_log.desired_joint_positions)[start_index:end_index]
        )
    )
    tool_error_mm = (
        np.linalg.norm(
            np.array(tracking_log.actual_site_positions)[start_index:end_index]
            - np.array(tracking_log.desired_site_positions)[start_index:end_index],
            axis=1,
        )
        * 1000
    )
    gift = np.array(tracking_log.gift)
    labels_in_trajectory = tracking_log.label[start_index:end_index]
    grasp_index = max(
        label_index for label_index, label in enumerate(labels_in_trajectory) if label.startswith("grasp")
    )
    release_index = min(
        label_index for label_index, label in enumerate(labels_in_trajectory) if label.startswith("release")
    )
    carry = slice(grasp_index, release_index)
    held_gap = (
        np.linalg.norm(
            gift[start_index:end_index][carry]
            - np.array(tracking_log.actual_site_positions)[start_index:end_index][carry],
            axis=1,
        )
        * 1000
    )
    final = gift[-1]
    xy_error = float(np.linalg.norm(final[:2] - drop_xyz[:2]))
    resting_z = scene_config.table_z + scene_config.gift_size[2] / 2
    lifted = float(gift[start_index:end_index, 2].max() - resting_z)
    on_table = bool(abs(final[2] - resting_z) < 0.01)
    delivered = on_table and xy_error < tolerance_meters and lifted > 0.04
    contact_monitor = tracking_log.contact_monitor
    assert contact_monitor is not None
    failures = contact_monitor.failures(check_config)
    return {
        "joint_err_deg_rms": np.sqrt((joint_error_degrees**2).mean(0)),
        "joint_err_deg_max": joint_error_degrees.max(0),
        "ee_err_mm_rms": float(np.sqrt((tool_error_mm**2).mean())),
        "ee_err_mm_max": float(tool_error_mm.max()),
        "carry_gift_to_tool_mm_max": float(held_gap.max()),
        "gift_lifted_m": lifted,
        "gift_final_xyz": final,
        "gift_xy_err_to_target_m": xy_error,
        "gift_resting_on_table": on_table,
        "delivered": delivered,
        "contacts": {
            kind_name: (contact_stat.count, contact_stat.max_depth, contact_stat.pair)
            for kind_name, contact_stat in contact_monitor.stats.items()
        },
        "tcp_min_clearance_m": contact_monitor.tcp_min,
        "grasp_site_min_clearance_m": contact_monitor.grasp_min,
        "torque_util_max": tracking_log.peak_torque_utilisation,
        "torque_sat_frac": tracking_log.torque_saturation_fraction,
        "wrench_rms": tracking_log.wrench_rms,
        "gains_clipped": tracking_log.gains_clipped,
        "check_failures": failures,
        "passed": delivered and not failures,
    }
