"""A short choreographed sequence for two arms: moves in sync, then solos, then each arm back to its look pose.

Everything is in joint space, so inverse kinematics never runs and no pose can sit on a singularity. A pose is given
in *roles* (yaw, lower, raise, tilt up, wrist yaw, roll), each a fraction of how far that joint can swing from the look
pose without touching the arm itself or the table (measured, see ``ROLE_BINDINGS``), so one choreography serves both
arm types.

Arm A stands at +y and arm B at -y, as in the handover scenario. In a ``mirrored`` segment arm B is arm A's reflection
about the table centre line (the yaw moves swing both arms outward together); in an ``identical`` one it makes the same
joint motion.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Annotated, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import tyro
from core.arm_profile import ArmProfile, get_arm_profile
from core.choreography import POSE_SIZE, ROLE_COUNT, Move, Segment, Wave, assemble
from core.contact_checks import CheckConfig
from core.dual_hardware import HardwareOptions, require_yam, run_on_hardware
from core.physics import ControlConfig, HandoverPhysics, TrackingLog
from core.planning import IKPlanner, PlannedTrajectory, PlannerConfig
from core.recording import VideoRecorder, point_overview_camera

from i2rt.robots.utils import GripperType
from tasks.dual_gift_handover import (
    VIEWER_SHUTDOWN_SECONDS,
    PlannedPair,
    make_simulation,
    make_stations,
    resolve_scene,
)
from tasks.gift_handover import TaskConfig, park_rotation, park_xyz, piper_task_config
from tasks.layouts import CameraView, camera_view, get_layout, table_top_z

SETTLE_SECONDS = 1.0
TAIL_SECONDS = 2.0
VIEW_LOOKAT = (0.25, 0.0, 0.1)
VIEW_DISTANCE = 1.7
VIEW_AZIMUTH_DEGREES = 0.0
"""From behind the arms, looking toward the people: both arms side by side."""
VIEW_ELEVATION_DEGREES = -25.0
DEFAULT_VIEW = CameraView(VIEW_LOOKAT, VIEW_DISTANCE, VIEW_AZIMUTH_DEGREES, VIEW_ELEVATION_DEGREES)
YAW, LOWER, RAISE, TILT_UP, WRIST_YAW, ROLL = range(ROLE_COUNT)


@dataclass(frozen=True)
class RoleBinding:
    """One role of a pose and the joint that performs it."""

    joint_index: int
    joint_sign: float
    """+1 when a positive role fraction turns the joint positively."""
    swing_positive: float
    swing_negative: float
    """Radians the joint can move toward a positive and a negative role fraction from the look pose without a
    self-collision, a table contact or the tool dropping below 5 cm (measured per arm). Positive roles: yaw toward
    +y, lower the tool, raise it, tip the tool up, wrist yaw toward +y, roll."""


ROLE_BINDINGS: Dict[str, Tuple[RoleBinding, ...]] = {
    "yam": (
        RoleBinding(0, 1.0, 1.95, 1.95),
        RoleBinding(1, 1.0, 0.80, 0.20),
        RoleBinding(2, 1.0, 1.95, 0.15),
        RoleBinding(3, 1.0, 1.35, 0.90),
        RoleBinding(4, -1.0, 1.55, 1.55),
        RoleBinding(5, 1.0, 1.95, 1.95),
    ),
    "piper": (
        RoleBinding(0, 1.0, 1.95, 1.95),
        RoleBinding(1, 1.0, 0.60, 1.10),
        RoleBinding(2, -1.0, 1.95, 0.10),
        RoleBinding(4, -1.0, 0.15, 0.95),
        RoleBinding(3, -1.0, 1.80, 1.85),
        RoleBinding(5, 1.0, 1.95, 1.95),
    ),
}


def pose(
    yaw: float = 0.0,
    lower: float = 0.0,
    raise_: float = 0.0,
    tilt_up: float = 0.0,
    wrist_yaw: float = 0.0,
    roll: float = 0.0,
    gripper: float = 1.0,
) -> Tuple[float, ...]:
    return (yaw, lower, raise_, tilt_up, wrist_yaw, roll, gripper)


def swing(
    yaw: float = 0.0,
    lower: float = 0.0,
    raise_: float = 0.0,
    tilt_up: float = 0.0,
    wrist_yaw: float = 0.0,
    roll: float = 0.0,
    gripper: float = 0.0,
) -> Tuple[float, ...]:
    """The amplitude of a ``Wave``: role fractions and a gripper change, all relative to where the wave starts."""
    return (yaw, lower, raise_, tilt_up, wrist_yaw, roll, gripper)


REST = pose()

SEGMENTS: Tuple[Segment, ...] = (
    Segment(
        "open_arms",
        "mirrored",
        (Move(pose(yaw=0.4, raise_=0.25), 2), Move(REST, 2)),
    ),
    Segment(
        "close_in",
        "mirrored",
        (Move(pose(yaw=-0.35, lower=0.25, tilt_up=0.2), 2), Move(REST, 2)),
    ),
    Segment(
        "sway_and_clap",
        "identical",
        (Wave(swing(yaw=0.2, tilt_up=0.25, gripper=-0.9), cycles=2, beats=4),),
    ),
    Segment(
        "solo_a",
        "individual",
        (
            Move(pose(raise_=0.4, tilt_up=0.2), 1),
            Wave(swing(roll=0.25), cycles=1, beats=2.5),
            Move(pose(raise_=0.4), 0.5),
        ),
        (Wave(swing(wrist_yaw=0.25, tilt_up=0.2), cycles=2, beats=4),),
    ),
    Segment(
        "solo_b",
        "individual",
        (Wave(swing(wrist_yaw=0.25, tilt_up=0.2), cycles=2, beats=4),),
        (
            Move(pose(raise_=0.4, tilt_up=0.2), 1),
            Wave(swing(roll=0.25), cycles=1, beats=2.5),
            Move(pose(raise_=0.4), 0.5),
        ),
    ),
    Segment("go_to_look_pose", "individual", (Move(REST, 3),), (Move(REST, 3),)),
)


@dataclass
class DanceArgs:
    scene: Literal["scene_1", "scene_2"] = "scene_1"
    """Which scene to run in (see ``tasks/layouts.py``). ``scene_2`` takes its geometry from the layout and ignores
    ``--task.*``."""
    arm_type: Literal["yam", "piper"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Gripper of the YAM arms (the Piper has its own)."""
    base_spacing: Optional[float] = None
    """Distance between the two arm bases, metres. None: the scene's own (0.80 in scene_1, 0.66 in scene_2)."""
    beat_seconds: float = 0.6
    """Length of one beat. Every motion is timed in beats."""
    dry_run: bool = False
    """Plan and check only."""
    viewer: bool = False
    """Watch the run live in a MuJoCo window, in real time."""
    video: Optional[str] = None
    """Also write a GIF of the run here (works headless)."""
    task: TaskConfig = field(default_factory=TaskConfig)
    """Only the look pose, table height and the props (the resting gifts) are used."""
    planner: PlannerConfig = field(default_factory=lambda: PlannerConfig(max_joint_speed=2.5))
    """Only the control rate and the joint-speed limit are used. Looser than the handover's 1.5 rad/s: it is a show."""
    control: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    hardware: HardwareOptions = field(default_factory=HardwareOptions)
    """Real arms (--hardware.enabled): both start together when you press Enter."""


@dataclass
class DancePiperArgs(DanceArgs):
    arm_type: Literal["yam", "piper"] = "piper"
    task: TaskConfig = field(default_factory=piper_task_config)


def joint_offsets_from_poses(profile: ArmProfile, poses: np.ndarray) -> np.ndarray:
    """(T, 6) joint offsets from the look pose for (T, POSE_SIZE) poses."""
    offsets = np.zeros((len(poses), ROLE_COUNT))
    for role, binding in enumerate(ROLE_BINDINGS[profile.name]):
        fraction = poses[:, role]
        swing = np.where(fraction >= 0.0, fraction * binding.swing_positive, fraction * binding.swing_negative)
        offsets[:, binding.joint_index] = binding.joint_sign * swing
    return offsets


def mirror_pose_signs(profile: ArmProfile) -> np.ndarray:
    signs = np.ones(POSE_SIZE)
    for role, binding in enumerate(ROLE_BINDINGS[profile.name]):
        signs[role] = profile.mirror_joint_signs[binding.joint_index]
    return signs


def find_look_pose(
    profile: ArmProfile, args: DanceArgs, task: Optional[TaskConfig] = None
) -> Tuple[IKPlanner, np.ndarray]:
    task = task or args.task
    planner = IKPlanner(profile, args.planner)
    look_pose = planner.solve(park_xyz(task), park_rotation(task), profile.park_seed)
    if look_pose is None:
        raise SystemExit("the look pose is unreachable for this arm")
    return planner, look_pose


def check_trajectory(
    planner: IKPlanner, args: DanceArgs, label: str, joint_positions: np.ndarray, table_z: Optional[float] = None
) -> None:
    """Every sample must stay inside the joint limits, under the speed limit and above the table."""
    arm_joint_positions = joint_positions[:, :ROLE_COUNT]
    if np.any(arm_joint_positions < planner.limits[:, 0] - 1e-6) or np.any(
        arm_joint_positions > planner.limits[:, 1] + 1e-6
    ):
        raise SystemExit(f"{label}: a joint leaves its limits")
    timestep_seconds = 1.0 / args.planner.control_hz
    peak_speed = np.abs(np.diff(arm_joint_positions, axis=0)).max() / timestep_seconds
    if peak_speed > args.planner.max_joint_speed:
        raise SystemExit(
            f"{label}: a joint needs {peak_speed:.2f} rad/s, over the {args.planner.max_joint_speed} limit; "
            "lengthen the beat or the move"
        )
    lowest = min(planner.fk(row)[2, 3] for row in arm_joint_positions[::5])
    table_z = args.task.table_z if table_z is None else table_z
    if lowest < table_z + args.task.table_clearance:
        raise SystemExit(f"{label}: the tool dips to {lowest:.3f} m, below the table clearance")


def plan_dance(args: DanceArgs) -> PlannedPair:
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    layout, task, spacing = resolve_scene(args.scene, args.arm_type, args.gripper, args.base_spacing, args.task)
    planner, look_pose = find_look_pose(profile, args, task)
    timestep_seconds = 1.0 / args.planner.control_hz
    poses_a, poses_b, labels = assemble(SEGMENTS, args.beat_seconds, timestep_seconds, mirror_pose_signs(profile))
    mirrored_look_pose = look_pose * profile.mirror_joint_signs
    trajectories = []
    for arm_label, poses, look in (("arm A", poses_a, look_pose), ("arm B", poses_b, mirrored_look_pose)):
        joint_positions = np.column_stack([look + joint_offsets_from_poses(profile, poses), poses[:, ROLE_COUNT]])
        check_trajectory(planner, args, arm_label, joint_positions, table_top_z(layout, task.table_z))
        trajectories.append(PlannedTrajectory(joint_positions, list(labels), timestep_seconds))
    return PlannedPair(make_stations(profile, task, spacing, layout.base_x), trajectories)


def build_simulation(args: DanceArgs, pair: PlannedPair) -> HandoverPhysics:
    layout, task, spacing = resolve_scene(args.scene, args.arm_type, args.gripper, args.base_spacing, args.task)
    return make_simulation(pair.stations, layout, task, spacing, args.control)


def _report(simulation: HandoverPhysics, args: DanceArgs, tracking_logs: List[Optional[TrackingLog]]) -> bool:
    every_arm_passed = True
    for station, tracking_log in zip(simulation.stations, tracking_logs, strict=True):
        assert tracking_log is not None
        start, end = tracking_log.trajectory_start_index, tracking_log.trajectory_end_index
        joint_error_degrees = np.degrees(
            np.abs(
                np.array(tracking_log.actual_joint_positions)[start:end]
                - np.array(tracking_log.desired_joint_positions)[start:end]
            )
        )
        tool_error_mm = 1000 * np.linalg.norm(
            np.array(tracking_log.actual_site_positions)[start:end]
            - np.array(tracking_log.desired_site_positions)[start:end],
            axis=1,
        )
        assert tracking_log.contact_monitor is not None
        failures = tracking_log.contact_monitor.failures(args.checks, tcp_check=False)
        print(f"\n######## {station.label} ########")
        print("joint error RMS [deg]:", np.round(np.sqrt((joint_error_degrees**2).mean(0)), 2))
        print(f"tool-tip error: RMS {np.sqrt((tool_error_mm**2).mean()):.1f} mm, max {tool_error_mm.max():.1f} mm")
        print("peak torque / limit per joint:", np.round(tracking_log.peak_torque_utilisation, 2))
        for kind, stat in tracking_log.contact_monitor.stats.items():
            if kind not in ("finger_gift",):
                print(f"  {kind:13s} contacts {stat.count:5d}  max depth {stat.max_depth * 1000:5.2f} mm  {stat.pair}")
        for failure in failures:
            print("  FAIL:", failure)
        print("PASS" if not failures else "FAIL")
        every_arm_passed = every_arm_passed and not failures
    return every_arm_passed


def run_physics(args: DanceArgs, simulation: HandoverPhysics, pair: PlannedPair) -> bool:
    view = camera_view(get_layout(args.scene, simulation.profile), DEFAULT_VIEW)
    video_recorder = None
    on_frame: Optional[Callable] = None
    if args.video:
        video_recorder = VideoRecorder(
            simulation,
            simulation.profile.mount_body_name,
            shows_wrench=False,
            overview_lookat=view.lookat,
            overview_distance=view.distance,
            overview_azimuth_degrees=view.azimuth_degrees,
            overview_elevation_degrees=view.elevation_degrees,
        )
        on_frame = video_recorder.on_frame
    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(simulation.model, simulation.data)
        point_overview_camera(viewer.cam, view.lookat, view.distance, view.azimuth_degrees, view.elevation_degrees)
    try:
        tracking_logs = simulation.run(
            [trajectory.joint_positions for trajectory in pair.trajectories],
            [trajectory.labels for trajectory in pair.trajectories],
            pair.trajectories[0].timestep_seconds,
            settle_seconds=SETTLE_SECONDS,
            tail_seconds=TAIL_SECONDS,
            viewer=viewer,
            real_time=args.viewer,
            on_frame=on_frame,
        )
    finally:
        if video_recorder is not None:
            video_recorder.close()
        if viewer is not None:
            viewer.close()
            time.sleep(VIEWER_SHUTDOWN_SECONDS)
    passed = _report(simulation, args, tracking_logs)
    if video_recorder is not None:
        video_recorder.write(args.video)
    return passed


def run(args: Annotated[DanceArgs, tyro.conf.arg(name="")]) -> None:
    logging.basicConfig(level=logging.WARNING)
    pair = plan_dance(args)
    duration_seconds = len(pair.trajectories[0].joint_positions) * pair.trajectories[0].timestep_seconds
    print(f"{len(SEGMENTS)} segments, {duration_seconds:.1f} s: " + " -> ".join(segment.name for segment in SEGMENTS))
    simulation = build_simulation(args, pair)
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in pair.trajectories],
        [trajectory.labels for trajectory in pair.trajectories],
        pair.trajectories[0].timestep_seconds,
        args.checks,
    )
    if failures:
        for failure in failures:
            print("  PLAN REJECTED:", failure)
        raise SystemExit(1)
    print("plan check: no contacts of any kind (self, table, chair, arm-to-arm, props)")
    if args.dry_run:
        return
    if args.hardware.enabled:
        require_yam(args.arm_type)
        completed = run_on_hardware(
            args.hardware,
            GripperType(args.gripper),
            [trajectory.joint_positions for trajectory in pair.trajectories],
            pair.trajectories[0].timestep_seconds,
        )
        raise SystemExit(0 if completed else 1)
    raise SystemExit(0 if run_physics(args, simulation, pair) else 1)


def run_piper(args: Annotated[DancePiperArgs, tyro.conf.arg(name="")]) -> None:
    run(args)
