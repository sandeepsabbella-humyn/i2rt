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

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from core.arm_controller import ArmController, ControlConfig
from core.arm_profile import ArmProfile
from core.constants import ARM_DOFS
from core.contact_checks import CheckConfig, ContactMonitor
from core.scene import SceneConfig, build_scene
from core.station import ArmStation

__all__ = ["ControlConfig", "DisturbanceConfig", "HandoverPhysics", "TrackingLog", "summarize"]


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
    def __init__(self, config: DisturbanceConfig, physics_timestep_seconds: float, station_index: int = 0) -> None:
        self._random_generator = np.random.default_rng(config.seed + station_index)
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


@dataclass
class _ArmRun:
    """One arm's progress through a run: its reference, its clock and what it has logged."""

    controller: ArmController
    reference: np.ndarray
    reference_velocities: np.ndarray
    reference_labels: List[str]
    gate: Optional[Callable[[float], bool]]
    contact_monitor: ContactMonitor
    tracking_log: TrackingLog
    noise: Optional[WrenchNoise]
    start_tick: Optional[int] = None
    timed_out: bool = False
    hold_index: Optional[int] = None
    """Row of the reference at which the arm waits for the grip barrier."""
    is_holding: bool = False

    def has_started(self) -> bool:
        return self.start_tick is not None

    def sample_index(self, tick: int) -> int:
        assert self.start_tick is not None
        return tick - self.start_tick

    def is_running(self, tick: int) -> bool:
        return self.has_started() and self.sample_index(tick) < len(self.reference) - 1

    def is_settled(self, tick: int) -> bool:
        return self.timed_out or (self.has_started() and not self.is_running(tick))


class GripBarrierTimeout(RuntimeError):
    """The arms reached the barrier but the grip was not confirmed in time."""


class HandoverPhysics:
    """Dynamic plant: the scene with one or more arms, each tracking its own planned joint trajectory."""

    def __init__(
        self,
        stations: List[ArmStation],
        scene: SceneConfig,
        control: Optional[ControlConfig] = None,
        disturbance: Optional[DisturbanceConfig] = None,
    ) -> None:
        self.stations = stations
        self.scene_config = scene
        self.control = control or ControlConfig()
        self.disturbance = disturbance or DisturbanceConfig()
        self.model = build_scene(stations, scene)
        self.data = mujoco.MjData(self.model)
        self.controllers = [ArmController(self.model, station, self.control) for station in stations]
        self.wrench = np.zeros(6)
        """The disturbance applied on the latest physics step to the first arm (world frame), for drawing."""
        self.plan_contact_monitors: List[ContactMonitor] = []
        self.barrier_wait_seconds = 0.0
        """How long the last run held every arm at the grip barrier."""

    @property
    def profile(self) -> ArmProfile:
        return self.stations[0].profile

    def _contact_monitor(self, station_index: int) -> ContactMonitor:
        other_stations = [station for index, station in enumerate(self.stations) if index != station_index]
        return ContactMonitor(self.model, self.stations[station_index], other_stations)

    def _gift_rest(self, station: ArmStation) -> np.ndarray:
        return np.array(
            [
                station.pick_xyz[0],
                station.pick_xyz[1],
                self.scene_config.gift_surface_z + self.scene_config.gift_size[2] / 2,
            ]
        )

    def reset(self, first_samples: Sequence[np.ndarray]) -> None:
        """Pose every arm at the first row (six joints, then the gripper command) of its trajectory."""
        mujoco.mj_resetData(self.model, self.data)
        for controller, first_sample in zip(self.controllers, first_samples, strict=True):
            controller.set_state(
                self.data, first_sample[:ARM_DOFS], first_sample[ARM_DOFS], self._gift_rest(controller.station)
            )
            controller.reset_integral()
        mujoco.mj_forward(self.model, self.data)

    def check_plan(
        self,
        trajectories: Sequence[np.ndarray],
        labels: Sequence[Sequence[str]],
        timestep_seconds: float,
        check_config: CheckConfig,
    ) -> List[str]:
        """Pose the scene at every planned sample (no dynamics) and report any collision.

        Covers self-collision, arm/table, arm/gift, arm/arm, and fingertips against the table and the (still resting)
        gift up to the moment the jaws start to close. After that the gift is taken out: fingertip-on-gift contact is
        the grasp itself, and the dynamic run judges it. All arms start together; a shorter trajectory holds its last
        pose.
        """
        data = mujoco.MjData(self.model)
        monitors = [self._contact_monitor(index) for index in range(len(self.stations))]
        gripper_closing_indices = [
            next((index for index, label in enumerate(arm_labels) if label.endswith(":gripper")), len(arm_labels))
            for arm_labels in labels
        ]
        sample_count = max(len(trajectory) for trajectory in trajectories)
        for sample_index in range(sample_count):
            for station_index, (controller, trajectory, closing_index) in enumerate(
                zip(self.controllers, trajectories, gripper_closing_indices, strict=True)
            ):
                away = np.array([0.0, 0.0, -5.0 - station_index])  # each gift out of the way, and of the others
                sample_row = trajectory[min(sample_index, len(trajectory) - 1)]
                controller.set_state(
                    data,
                    sample_row[:ARM_DOFS],
                    sample_row[ARM_DOFS],
                    self._gift_rest(controller.station) if sample_index < closing_index else away,
                )
            mujoco.mj_forward(self.model, data)
            for monitor in monitors:
                monitor.scan(data, sample_index * timestep_seconds)
        failures: List[str] = []
        for station, monitor in zip(self.stations, monitors, strict=True):
            tag = f"{station.label}: " if len(self.stations) > 1 else ""
            failures += [tag + failure for failure in monitor.failures(check_config, tcp_check=True)]
        self.plan_contact_monitors = monitors
        return failures

    def set_person_visible(self, visible: bool, station_index: Optional[int] = None) -> None:
        """Show or hide the stand-in person of one arm, or of all (alpha 0 = absent). The camera sees only what is
        drawn."""
        stations = self.stations if station_index is None else [self.stations[station_index]]
        for station in stations:
            for geom_id in self.person_geom_ids(station):
                self.model.geom_rgba[geom_id, 3] = 1.0 if visible else 0.0

    def person_geom_ids(self, station: ArmStation) -> List[int]:
        person_prefix = station.name("person_")
        return [
            geom_id
            for geom_id in range(self.model.ngeom)
            if (self.model.geom(geom_id).name or "").startswith(person_prefix)
        ]

    def _desired_command(self, arm_run: _ArmRun, tick: int, blend: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """Joint positions, joint velocities and gripper command the arm should track at this instant."""
        reference, velocities = arm_run.reference, arm_run.reference_velocities
        if not arm_run.has_started():
            return reference[0, :ARM_DOFS], np.zeros(ARM_DOFS), float(reference[0, ARM_DOFS])
        sample_index = arm_run.sample_index(tick)
        if sample_index >= len(reference) - 1:
            return reference[-1, :ARM_DOFS], np.zeros(ARM_DOFS), float(reference[-1, ARM_DOFS])
        positions = (1 - blend) * reference[sample_index, :ARM_DOFS] + blend * reference[sample_index + 1, :ARM_DOFS]
        joint_velocities = (1 - blend) * velocities[sample_index, :ARM_DOFS] + blend * velocities[
            sample_index + 1, :ARM_DOFS
        ]
        gripper = (1 - blend) * reference[sample_index, ARM_DOFS] + blend * reference[sample_index + 1, ARM_DOFS]
        return positions, joint_velocities, float(gripper)

    def _has_disturbance(self) -> bool:
        disturbance = self.disturbance
        return bool(
            disturbance.force_std > 0
            or disturbance.torque_std > 0
            or any(disturbance.force_bias)
            or any(disturbance.torque_bias)
        )

    def _prepare_arm_runs(
        self,
        trajectories: Sequence[np.ndarray],
        labels: Sequence[Sequence[str]],
        gates: Sequence[Optional[Callable[[float], bool]]],
        timestep_seconds: float,
        settle_seconds: float,
        tail_seconds: float,
        physics_timestep_seconds: float,
    ) -> List[_ArmRun]:
        settle_sample_count, tail_sample_count = (
            round(settle_seconds / timestep_seconds),
            round(tail_seconds / timestep_seconds),
        )
        arm_runs = []
        for station_index, controller in enumerate(self.controllers):
            trajectory = trajectories[station_index]
            reference = np.vstack(
                [
                    np.repeat(trajectory[:1], settle_sample_count, 0),
                    trajectory,
                    np.repeat(trajectory[-1:], tail_sample_count, 0),
                ]
            )
            contact_monitor = self._contact_monitor(station_index)
            controller.reset_load_statistics(physics_timestep_seconds)
            arm_runs.append(
                _ArmRun(
                    controller=controller,
                    reference=reference,
                    reference_velocities=np.gradient(reference, timestep_seconds, axis=0),
                    reference_labels=["settle"] * settle_sample_count
                    + list(labels[station_index])
                    + ["tail"] * tail_sample_count,
                    gate=gates[station_index],
                    contact_monitor=contact_monitor,
                    tracking_log=TrackingLog(
                        trajectory_start_index=settle_sample_count,
                        trajectory_end_index=settle_sample_count + len(trajectory),
                        contact_monitor=contact_monitor,
                    ),
                    noise=WrenchNoise(self.disturbance, physics_timestep_seconds, station_index)
                    if self._has_disturbance()
                    else None,
                )
            )
        return arm_runs

    def run(
        self,
        trajectories: Sequence[np.ndarray],
        labels: Sequence[Sequence[str]],
        timestep_seconds: float,
        settle_seconds: float = 1.0,
        tail_seconds: float = 2.0,
        viewer: Optional[object] = None,
        real_time: bool = False,
        on_frame: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]] = None,
        frame_period_seconds: float = 1 / 30,
        gates: Optional[Sequence[Optional[Callable[[float], bool]]]] = None,
        gate_timeout_seconds: float = 60.0,
        barrier_trajectory_indices: Optional[Sequence[int]] = None,
        barrier_condition: Optional[Callable[[], bool]] = None,
        barrier_timeout_seconds: float = 5.0,
    ) -> List[Optional[TrackingLog]]:
        """Track one trajectory per arm (T x 7: six joints then the 0..1 gripper command, one sample every
        ``timestep_seconds``). Returns one log per arm, or None for an arm that never started.

        Each arm may have a ``gate``: it holds its first pose (the look pose) and starts its trajectory only once
        ``gate(t)`` returns True; ``t`` is the simulated time since the run began. An arm whose gate has not opened
        after ``gate_timeout_seconds`` never starts. Raises ``TimeoutError`` if no arm started.

        A grip barrier makes arms wait for each other: each arm stops advancing at its
        ``barrier_trajectory_indices`` row (every arm at once, in the trajectory's own indexing) and resumes only once
        every arm has reached it and ``barrier_condition()`` holds. The hold is not logged, so the logs stay in plan
        time. Raises ``GripBarrierTimeout`` if the condition is still false after ``barrier_timeout_seconds``.
        """
        import time

        gates = gates if gates is not None else [None] * len(self.controllers)
        self.reset([trajectory[0] for trajectory in trajectories])
        substeps = max(round(timestep_seconds / self.model.opt.timestep), 1)
        physics_timestep_seconds = timestep_seconds / substeps
        self.model.opt.timestep = physics_timestep_seconds
        arm_runs = self._prepare_arm_runs(
            trajectories, labels, gates, timestep_seconds, settle_seconds, tail_seconds, physics_timestep_seconds
        )
        wrench_square_sums = [np.zeros(6) for _ in arm_runs]
        step_counts = [0] * len(arm_runs)
        tick, elapsed_seconds, next_frame, wall_start_time = 0, 0.0, 0.0, time.monotonic()
        barrier_open, held_seconds = False, 0.0
        self.barrier_wait_seconds = 0.0
        settle_sample_count = round(settle_seconds / timestep_seconds)
        while True:
            for arm_run in arm_runs:
                if arm_run.has_started() or arm_run.timed_out:
                    continue
                if arm_run.gate is None or arm_run.gate(elapsed_seconds):
                    arm_run.start_tick = tick
                elif elapsed_seconds >= gate_timeout_seconds:
                    arm_run.timed_out = True
            if all(arm_run.is_settled(tick) for arm_run in arm_runs):
                break
            if barrier_trajectory_indices is not None and not barrier_open:
                for arm_run, trajectory_index in zip(arm_runs, barrier_trajectory_indices, strict=True):
                    arm_run.is_holding = arm_run.has_started() and arm_run.sample_index(tick) >= (
                        settle_sample_count + trajectory_index
                    )
                if all(arm_run.is_holding for arm_run in arm_runs):
                    if barrier_condition is None or barrier_condition():
                        barrier_open = True
                        self.barrier_wait_seconds = held_seconds
                        for arm_run in arm_runs:
                            arm_run.is_holding = False
                    elif held_seconds >= barrier_timeout_seconds:
                        raise GripBarrierTimeout(f"grip not confirmed after {barrier_timeout_seconds:.1f} s")
                    else:
                        held_seconds += timestep_seconds
                else:
                    for arm_run in arm_runs:
                        arm_run.is_holding = False
            for substep_index in range(substeps):
                for station_index, arm_run in enumerate(arm_runs):
                    blend = 0.0 if arm_run.is_holding else substep_index / substeps
                    desired_positions, desired_velocities, desired_gripper = self._desired_command(
                        arm_run, tick, blend
                    )
                    arm_run.controller.apply_control(
                        self.data, desired_positions, desired_velocities, desired_gripper, physics_timestep_seconds
                    )
                    if not arm_run.is_running(tick):
                        continue
                    step_counts[station_index] += 1
                    if arm_run.noise is not None:
                        wrench = arm_run.noise.step()
                        if station_index == 0:
                            self.wrench = wrench.copy()
                        self.data.xfrc_applied[self._disturbance_body_id(arm_run.controller), :6] = wrench
                        wrench_square_sums[station_index] += wrench * wrench
                mujoco.mj_step(self.model, self.data)
                for arm_run in arm_runs:
                    if arm_run.is_running(tick):
                        arm_run.contact_monitor.scan(
                            self.data,
                            arm_run.sample_index(tick) * timestep_seconds
                            + (substep_index + 1) * physics_timestep_seconds,
                        )  # every step: a brief hit must not slip between ticks
            elapsed_seconds += timestep_seconds
            for arm_run in arm_runs:
                if arm_run.is_holding:
                    arm_run.start_tick += 1  # type: ignore[operator]
                elif arm_run.is_running(tick):
                    self._log_sample(arm_run, arm_run.sample_index(tick) + 1, timestep_seconds)
            tick += 1
            if on_frame is not None and elapsed_seconds >= next_frame:
                on_frame(self.model, self.data)
                next_frame += frame_period_seconds
            if viewer is not None:
                if not viewer.is_running():  # type: ignore[attr-defined]
                    break
                with viewer.lock():  # type: ignore[attr-defined]
                    viewer.user_scn.ngeom = 0  # type: ignore[attr-defined]
                    add_wrench_arrows(
                        viewer.user_scn,  # type: ignore[attr-defined]
                        self.data.xipos[self._disturbance_body_id(self.controllers[0])],
                        self.wrench,
                    )
                viewer.sync()  # type: ignore[attr-defined]
            if real_time:
                delay = wall_start_time + elapsed_seconds - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        if not any(arm_run.has_started() for arm_run in arm_runs):
            raise TimeoutError(f"no person seen in {gate_timeout_seconds:.0f} s")
        self.data.xfrc_applied[:] = 0.0
        return [
            self._finish_log(arm_run, wrench_square_sums[station_index], step_counts[station_index])
            for station_index, arm_run in enumerate(arm_runs)
        ]

    def _disturbance_body_id(self, controller: ArmController) -> int:
        if self.disturbance.body is None:
            return controller.mount_body_id
        return int(self.model.body(controller.station.name(self.disturbance.body)).id)

    def _log_sample(self, arm_run: _ArmRun, row_index: int, timestep_seconds: float) -> None:
        controller, tracking_log = arm_run.controller, arm_run.tracking_log
        reference_row = arm_run.reference[row_index]
        tracking_log.time_seconds.append(row_index * timestep_seconds)
        tracking_log.desired_joint_positions.append(reference_row[:ARM_DOFS].copy())
        tracking_log.actual_joint_positions.append(self.data.qpos[controller.arm_joint_addresses].copy())
        tracking_log.desired_site_positions.append(controller.site_position(reference_row[:ARM_DOFS]))
        tracking_log.actual_site_positions.append(self.data.site_xpos[controller.site_id].copy())
        tracking_log.gift.append(controller.gift_position(self.data))
        tracking_log.label.append(arm_run.reference_labels[row_index])

    def _finish_log(self, arm_run: _ArmRun, wrench_square_sum: np.ndarray, step_count: int) -> Optional[TrackingLog]:
        if not arm_run.has_started():
            return None
        controller, tracking_log = arm_run.controller, arm_run.tracking_log
        tracking_log.wrench_rms = np.sqrt(wrench_square_sum / max(step_count, 1))
        tracking_log.peak_torque_utilisation = controller.peak_torque_utilisation.copy()
        tracking_log.torque_saturation_fraction = controller.saturated_step_counts / max(step_count, 1)
        tracking_log.gains_clipped = list(controller.gains_clipped)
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
    resting_z = scene_config.gift_surface_z + scene_config.gift_size[2] / 2
    lifted = float(gift[start_index:end_index, 2].max() - resting_z)
    on_table = bool(abs(final[2] - resting_z) < 0.01)
    opening_index = next(
        (index for index, label in enumerate(labels_in_trajectory) if label.startswith("release:gripper")),
        release_index,
    )
    release_error = float(np.linalg.norm(gift[start_index:end_index][opening_index] - drop_xyz))
    if scene_config.person_catches_gift:
        delivered = release_error < tolerance_meters and lifted > 0.04
    else:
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
        "gift_release_error_m": release_error,
        "person_catches_gift": scene_config.person_catches_gift,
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
