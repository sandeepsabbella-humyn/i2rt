"""Drives one arm of the scene: reads and writes that arm's joints, applies its control law, and tracks its load.

Two control laws, chosen by the arm's profile: a host-side torque PD with gravity compensation (the YAM's MIT mode),
or the model's own position actuators (the Piper).
"""

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import mujoco
import numpy as np

from core.arm_profile import ControlMode
from core.constants import ARM_DOFS, MIT_KD_MAX, MIT_KP_MAX, SITE
from core.station import ArmStation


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


class ArmController:
    def __init__(self, model: mujoco.MjModel, station: ArmStation, control_config: ControlConfig) -> None:
        self.station = station
        self.profile = station.profile
        self.control = control_config
        arm_joints = [model.joint(station.name(f"joint{joint_number}")) for joint_number in range(1, ARM_DOFS + 1)]
        self.arm_joint_addresses = np.array([joint.qposadr[0] for joint in arm_joints])
        self.arm_dof_addresses = np.array([joint.dofadr[0] for joint in arm_joints])
        self.fingers = [model.joint(station.name(joint_name)) for joint_name in self.profile.finger_joint_names]
        self.gift_qpos_address = model.joint(station.gift_name("gift_free")).qposadr[0]
        self._model = model
        self._finger_body_ids = {model.body(station.name(name)).id for name in self.profile.finger_body_names}
        self._gift_geom_id = model.geom(station.gift_name("gift_geom")).id
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, station.name(SITE))
        self.mount_body_id = model.body(station.name(self.profile.mount_body_name)).id
        self._init_gravity_model(model)
        self._init_finger_ranges()
        self.gains_clipped: List[str] = []
        self.torque_delay_queue: deque = deque()
        self.peak_torque_utilisation = np.zeros(ARM_DOFS)
        self.saturated_step_counts = np.zeros(ARM_DOFS)
        self.uses_position_actuators = self.profile.control_mode is ControlMode.POSITION_ACTUATORS
        if self.uses_position_actuators:
            self._init_position_actuators(model)
        else:
            self._init_torque_pd(model)

    def _init_gravity_model(self, model: mujoco.MjModel) -> None:
        """Gravity compensation uses the arm alone, without the gift, like the real controller's model."""
        self._arm_model = mujoco.MjModel.from_xml_path(self.profile.xml_path)
        self._arm_data = mujoco.MjData(self._arm_model)
        self._arm_site_id = mujoco.mj_name2id(self._arm_model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        arm_model_joints = [self._arm_model.joint(joint_index) for joint_index in range(self._arm_model.njnt)]
        self._arm_model_addresses = np.array([joint.qposadr[0] for joint in arm_model_joints])
        self._scene_addresses = np.array(
            [model.joint(self.station.name(joint.name)).qposadr[0] for joint in arm_model_joints]
        )

    def _init_finger_ranges(self) -> None:
        self._finger_open_ends, self._finger_closed_ends = [], []
        for finger, is_open_at_upper_limit in zip(self.fingers, self.profile.finger_open_at_upper_limit, strict=True):
            lower_limit, upper_limit = finger.range
            self._finger_open_ends.append(float(upper_limit if is_open_at_upper_limit else lower_limit))
            self._finger_closed_ends.append(float(lower_limit if is_open_at_upper_limit else upper_limit))

    def _init_torque_pd(self, model: mujoco.MjModel) -> None:
        profile, control_config = self.profile, self.control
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
        self.kp, self.kd = scaled_kp, scaled_kd
        self.joint_torque_limits = (
            np.full(ARM_DOFS, np.inf)
            if profile.torque_limits is None or not control_config.torque_limit
            else np.asarray(profile.torque_limits, float)
        )
        self._uses_explicit_pd = control_config.latency_seconds is not None
        self._coulomb = np.asarray(profile.coulomb_friction, float)
        self._integral_limit = control_config.i_limit_fraction * self._coulomb
        self._integral = np.zeros(ARM_DOFS)
        # The PD damping term is applied as MuJoCo joint damping (integrated implicitly), not as an explicit
        # torque: the wrist links are so light that an explicit kd = 1.5 at a 2 ms step is unstable. The motor's
        # reflected rotor inertia (armature) is a modelling assumption, not a measured value.
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.dof_damping[self.arm_dof_addresses] = 0.0 if self._uses_explicit_pd else self.kd
        model.dof_armature[self.arm_dof_addresses] = control_config.armature
        if control_config.joint_friction:
            model.dof_frictionloss[self.arm_dof_addresses] = self._coulomb
        for finger in self.fingers:
            model.dof_damping[finger.dofadr[0]] = control_config.gripper_kd

    def _init_position_actuators(self, model: mujoco.MjModel) -> None:
        """The model's own gains, gravity compensation, armature and friction stay as the file declares them."""
        profile = self.profile
        self._arm_actuator_ids = [model.actuator(self.station.name(name)).id for name in profile.arm_actuator_names]
        assert profile.gripper_actuator_name is not None
        self._gripper_actuator_id = model.actuator(self.station.name(profile.gripper_actuator_name)).id
        self.joint_torque_limits = model.actuator_forcerange[self._arm_actuator_ids, 1].copy()
        stiffness = model.actuator_gainprm[self._arm_actuator_ids, 0]
        damping = -model.actuator_biasprm[self._arm_actuator_ids, 2]
        self._velocity_lead_seconds = damping / stiffness

    def reset_load_statistics(self, physics_timestep_seconds: float) -> None:
        delay_step_count = round((self.control.latency_seconds or 0.0) / physics_timestep_seconds)
        self.torque_delay_queue = deque([np.zeros(ARM_DOFS)] * delay_step_count)
        self.peak_torque_utilisation = np.zeros(ARM_DOFS)
        self.saturated_step_counts = np.zeros(ARM_DOFS)

    def finger_target(self, finger_index: int, gripper_command: float) -> float:
        closed_end = self._finger_closed_ends[finger_index]
        open_end = self._finger_open_ends[finger_index]
        return closed_end + float(np.clip(gripper_command, 0.0, 1.0)) * (open_end - closed_end)

    def set_state(
        self, data: mujoco.MjData, arm_joint_positions: np.ndarray, gripper: float, gift_xyz: np.ndarray
    ) -> None:
        data.qpos[self.arm_joint_addresses] = arm_joint_positions
        for finger_index, finger in enumerate(self.fingers):
            data.qpos[finger.qposadr[0]] = self.finger_target(finger_index, gripper)
        data.qpos[self.gift_qpos_address : self.gift_qpos_address + 3] = gift_xyz
        data.qpos[self.gift_qpos_address + 3 : self.gift_qpos_address + 7] = [1, 0, 0, 0]

    def is_gripping_gift(self, data: mujoco.MjData, finger_speed_limit: float = 0.01) -> bool:
        """Both fingers touch the gift and neither is still moving (m/s): the jaws have stalled on it."""
        touching_finger_bodies = set()
        for contact in data.contact[: data.ncon]:
            if contact.dist > 1e-4 or self._gift_geom_id not in (contact.geom1, contact.geom2):
                continue
            other_geom_id = contact.geom2 if contact.geom1 == self._gift_geom_id else contact.geom1
            body_id = int(self._model.geom_bodyid[other_geom_id])
            if body_id in self._finger_body_ids:
                touching_finger_bodies.add(body_id)
        finger_speeds = [abs(data.qvel[finger.dofadr[0]]) for finger in self.fingers]
        return touching_finger_bodies == self._finger_body_ids and max(finger_speeds) < finger_speed_limit

    def reset_integral(self) -> None:
        if not self.uses_position_actuators:
            self._integral[:] = 0.0

    def gift_position(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.gift_qpos_address : self.gift_qpos_address + 3].copy()

    def site_position(self, arm_joint_positions: np.ndarray) -> Tuple[float, float, float]:
        """Where ``grasp_site`` would be for these joints, in the world frame (no dynamics)."""
        arm_data = self._arm_data
        arm_data.qpos[self._arm_model_addresses[:ARM_DOFS]] = arm_joint_positions
        mujoco.mj_kinematics(self._arm_model, arm_data)
        return arm_data.site_xpos[self._arm_site_id] + np.asarray(self.station.base_position)

    def _gravity(self, data: mujoco.MjData) -> np.ndarray:
        arm_data = self._arm_data
        arm_data.qpos[self._arm_model_addresses] = data.qpos[self._scene_addresses]
        arm_data.qvel[:] = 0.0
        mujoco.mj_forward(self._arm_model, arm_data)
        return arm_data.qfrc_bias[:ARM_DOFS].copy()

    def apply_control(
        self,
        data: mujoco.MjData,
        desired_joint_positions: np.ndarray,
        desired_joint_velocities: np.ndarray,
        desired_gripper_command: float,
        physics_timestep_seconds: float,
    ) -> None:
        if self.uses_position_actuators:
            self._apply_position_actuators(
                data, desired_joint_positions, desired_joint_velocities, desired_gripper_command
            )
        else:
            self._apply_torque_pd(
                data,
                desired_joint_positions,
                desired_joint_velocities,
                desired_gripper_command,
                physics_timestep_seconds,
            )

    def _apply_torque_pd(
        self,
        data: mujoco.MjData,
        desired_joint_positions: np.ndarray,
        desired_joint_velocities: np.ndarray,
        desired_gripper_command: float,
        physics_timestep_seconds: float,
    ) -> None:
        control_config = self.control
        position_error = desired_joint_positions - data.qpos[self.arm_joint_addresses]
        if self._uses_explicit_pd:
            joint_torques = (
                self.kp * position_error
                + self.kd * (desired_joint_velocities - data.qvel[self.arm_dof_addresses])
                + self._gravity(data)
            )
        else:
            # kd (q_dot* - q_dot) = kd q_dot* - kd q_dot; the -kd q_dot half is the joint damping set in __init__.
            joint_torques = self.kp * position_error + self.kd * desired_joint_velocities + self._gravity(data)
        if control_config.friction_ff:
            joint_velocities = data.qvel[self.arm_dof_addresses]
            joint_torques = joint_torques + self._coulomb * np.where(
                np.abs(joint_velocities) > 0.01, np.sign(joint_velocities), 0.0
            )
        if control_config.ki > 0.0:
            next_integral = self._integral + control_config.ki * self.kp * position_error * physics_timestep_seconds
            within_limit = np.abs(next_integral) <= self._integral_limit  # anti-windup: stop integrating once clamped
            self._integral = np.where(within_limit, next_integral, self._integral)
            joint_torques = joint_torques + self._integral
        self.peak_torque_utilisation = np.maximum(
            self.peak_torque_utilisation, np.abs(joint_torques) / self.joint_torque_limits
        )
        self.saturated_step_counts += np.abs(joint_torques) > self.joint_torque_limits
        joint_torques = np.clip(joint_torques, -self.joint_torque_limits, self.joint_torque_limits)
        if len(self.torque_delay_queue) > 0:  # latency: apply the torque computed n steps ago
            self.torque_delay_queue.append(joint_torques)
            joint_torques = self.torque_delay_queue.popleft()
        data.qfrc_applied[self.arm_dof_addresses] = joint_torques
        # Both fingers are driven identically; pushing only one and letting the other follow through the soft
        # equality constraint pinches the gift off-centre and tips it.
        for finger_index, finger in enumerate(self.fingers):
            data.qfrc_applied[finger.dofadr[0]] = control_config.gripper_kp * (
                self.finger_target(finger_index, desired_gripper_command) - data.qpos[finger.qposadr[0]]
            )

    def _apply_position_actuators(
        self,
        data: mujoco.MjData,
        desired_joint_positions: np.ndarray,
        desired_joint_velocities: np.ndarray,
        desired_gripper_command: float,
    ) -> None:
        """Command the model's position actuators. The second finger follows the first through the model's own
        equality constraint, as it does on the real gripper.

        A MuJoCo position actuator applies ``kp (target - q) - kv q_dot``: it damps motion but does not know the
        target is moving, so a joint lags by ``kv / kp`` times its speed. Shifting the target ahead by that lead gives
        ``kp (q* - q) + kv (q_dot* - q_dot)``, the same law the YAM's controller runs."""
        data.ctrl[self._arm_actuator_ids] = (
            desired_joint_positions + self._velocity_lead_seconds * desired_joint_velocities
        )
        data.ctrl[self._gripper_actuator_id] = self.finger_target(0, desired_gripper_command)
        arm_actuator_forces = data.actuator_force[self._arm_actuator_ids]
        self.peak_torque_utilisation = np.maximum(
            self.peak_torque_utilisation, np.abs(arm_actuator_forces) / self.joint_torque_limits
        )
        self.saturated_step_counts += np.abs(arm_actuator_forces) >= self.joint_torque_limits
