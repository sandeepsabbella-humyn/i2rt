"""Two arms lift one slim packet together and set it down at a target, both grippers pointing down.

The world frame sits on the table between the arms: +X away from them, +Z up, the arm bases at ``y = +-spacing/2``.
The packet lies centred on ``y = 0`` with its long axis along Y, so each arm grips one end, with the jaws closing across
the packet's short width (jaw stroke along world X). The pick and the drop differ only in x, and the packet keeps its
orientation.

Arm A (at +y) is planned with the single-arm waypoint planner for its own end of the packet; arm B (at -y) is its
mirror image (``ArmProfile.mirror_joint_signs``). A top-down grasp with the jaws along X is its own mirror image, so
both arms reach the same tool pose in the world.

Lift-off waits for a grip barrier: every arm holds at the end of its close step until both fingers of both grippers
touch the packet and have stopped.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Annotated, Callable, List, Literal, Optional, Tuple

import mujoco
import numpy as np
import tyro
from core.arm_profile import ArmProfile
from core.constants import ARM_DOFS
from core.contact_checks import CheckConfig
from core.dual_hardware import HardwareOptions, require_yam, run_on_hardware
from core.physics import ControlConfig, GripBarrierTimeout, HandoverPhysics, TrackingLog, summarize
from core.planning import IKPlanner, PlannedTrajectory, PlannerConfig
from core.recording import VideoRecorder, point_overview_camera
from core.scene import SceneConfig
from core.station import ArmStation
from scipy.spatial.transform import Rotation

from i2rt.robots.utils import GripperType
from tasks.dual_gift_handover import (
    ARM_LABELS,
    ARM_PREFIXES,
    MIRROR_SIGNS_OF_POSITION,
    TABLE_MARGIN_BESIDE_ARMS,
    mirror_joint_positions,
)
from tasks.gift_handover import Args, TaskConfig, pick_xyz, plan_handover

SETTLE_SECONDS = 1.0
VIEWER_SHUTDOWN_SECONDS = 0.5
OVERVIEW_LOOKAT = (0.25, 0.0, 0.05)
OVERVIEW_DISTANCE = 1.8
JAWS_ALONG_WORLD_X_YAW_DEG = -90.0  # the jaws are symmetric, so +90 is the same grasp; only -90 is reachable


@dataclass
class PacketConfig:
    size: Tuple[float, float, float] = (0.06, 0.30, 0.03)
    """Packet box (x, y, z), metres: 6 cm wide between the jaws, 30 cm long across the arms, 3 cm thick."""
    mass: float = 0.15
    grip_inset: float = 0.03
    """How far in from each end of the packet the jaws grip it."""
    pick_x: float = 0.20
    drop_x: float = 0.40
    lift_height: float = 0.06
    """How far the packet is raised off the table for the carry."""


@dataclass
class CooperativeArgs:
    arm_type: Literal["yam", "piper"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    base_spacing: float = 0.60
    """Distance between the two arm bases, metres."""
    dry_run: bool = False
    viewer: bool = False
    video: Optional[str] = None
    barrier_timeout_seconds: float = 5.0
    """Give up if both grips are not confirmed this long after the arms reach the barrier."""
    packet: PacketConfig = field(default_factory=PacketConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    hardware: HardwareOptions = field(default_factory=HardwareOptions)
    """Real arms (--hardware.enabled): lift-off waits until both grippers have stopped short of fully closed."""


@dataclass
class CooperativePiperArgs(CooperativeArgs):
    arm_type: Literal["yam", "piper"] = "piper"
    packet: PacketConfig = field(default_factory=lambda: PacketConfig(pick_x=0.15, drop_x=0.30, lift_height=0.05))


@dataclass
class PlannedLift:
    stations: List[ArmStation]
    trajectories: List[PlannedTrajectory]
    barrier_index: int
    """Trajectory row at which both arms wait for the grip: the last sample of the close step."""


def arm_a_task(args: CooperativeArgs) -> TaskConfig:
    """Arm A's task in its own base frame: the grip point on its side of the packet, jaws along world X."""
    packet = args.packet
    grip_y_in_base_frame = packet.size[1] / 2 - packet.grip_inset - args.base_spacing / 2
    task = TaskConfig(
        pick_radius=float(np.hypot(packet.pick_x, grip_y_in_base_frame)),
        pick_bearing_deg=float(np.degrees(np.arctan2(grip_y_in_base_frame, packet.pick_x))),
        gift_size=packet.size,
        gift_mass=packet.mass,
        pick_yaw_deg=JAWS_ALONG_WORLD_X_YAW_DEG,
        drop_yaw_deg=JAWS_ALONG_WORLD_X_YAW_DEG,
        approach_height=0.08,
        transit_height=0.4 * packet.size[2] + packet.lift_height,
        table_clearance=0.01,
    )
    task.drop_xyz = (packet.drop_x, grip_y_in_base_frame, float(pick_xyz(task)[2]))
    return task


def make_stations(profile: ArmProfile, args: CooperativeArgs) -> List[ArmStation]:
    """Both stations share the packet, which arm A's station owns; the world pick and drop are its centre."""
    packet_height = args.packet.size[2] / 2
    stations = []
    for index, base_y in enumerate((args.base_spacing / 2, -args.base_spacing / 2)):
        stations.append(
            ArmStation(
                profile,
                pick_xyz=np.array([args.packet.pick_x, 0.0, packet_height]),
                drop_xyz=np.array([args.packet.drop_x, 0.0, packet_height]),
                base_position=(0.0, base_y, 0.0),
                prefix=ARM_PREFIXES[index],
                label=ARM_LABELS[index],
                gift_prefix=None if index == 0 else ARM_PREFIXES[0],
                owns_gift=index == 0,
            )
        )
    return stations


def _reflect_tool_positions_exactly(planner: IKPlanner, joint_positions_a: np.ndarray) -> np.ndarray:
    """Arm B's joints: arm A's with the mirror signs, nudged so the tool lands on A's reflected position (to IK tolerance).

    The sign flip is exact only for a perfectly symmetric arm model; the Piper's is a few millimetres off, which is the
    margin two centring grippers have when they hold one rigid packet.
    """
    mirrored = mirror_joint_positions(planner.profile, joint_positions_a)
    for row_a, row_b in zip(joint_positions_a, mirrored, strict=True):
        target_position = planner.fk(row_a[:ARM_DOFS])[:3, 3] * MIRROR_SIGNS_OF_POSITION
        mirrored_pose = planner.fk(row_b[:ARM_DOFS])
        refined = planner.solve(target_position, mirrored_pose[:3, :3], row_b[:ARM_DOFS])
        assert refined is not None, "the mirrored tool position is unreachable"
        row_b[:ARM_DOFS] = refined
    return mirrored


def plan_lift(args: CooperativeArgs) -> PlannedLift:
    planner, _, trajectory_a = plan_handover(
        Args(arm_type=args.arm_type, gripper=args.gripper, task=arm_a_task(args), planner=args.planner)
    )
    trajectory_b = PlannedTrajectory(
        _reflect_tool_positions_exactly(planner, trajectory_a.joint_positions),
        list(trajectory_a.labels),
        trajectory_a.timestep_seconds,
    )
    barrier_index = trajectory_a.labels.index("lift") - 1
    return PlannedLift(make_stations(planner.profile, args), [trajectory_a, trajectory_b], barrier_index)


def build_simulation(args: CooperativeArgs, plan: PlannedLift) -> HandoverPhysics:
    scene_config = SceneConfig(
        table_y_half=args.base_spacing / 2 + TABLE_MARGIN_BESIDE_ARMS,
        gift_size=args.packet.size,
        gift_mass=args.packet.mass,
    )
    simulation = HandoverPhysics(plan.stations, scene_config, control=args.control)
    simulation.set_person_visible(False)
    return simulation


class PacketPoseWatch:
    """Samples the packet's tilt from level and its heading about vertical on each video/viewer frame."""

    def __init__(self, simulation: HandoverPhysics) -> None:
        self.body_id = simulation.model.body("gift").id
        self.tilt_degrees: List[float] = []
        self.heading_degrees: List[float] = []

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        rotation = data.xmat[self.body_id].reshape(3, 3)
        self.tilt_degrees.append(float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0)))))
        self.heading_degrees.append(float(np.degrees(Rotation.from_matrix(rotation).as_euler("zyx")[0])))


def _report(
    simulation: HandoverPhysics,
    args: CooperativeArgs,
    tracking_logs: List[Optional[TrackingLog]],
    pose_watch: PacketPoseWatch,
    grip_wait_seconds: float,
) -> bool:
    print(f"\ngrip confirmed on both arms; waited {grip_wait_seconds:.2f} s at the barrier")
    every_arm_passed = True
    for station, tracking_log in zip(simulation.stations, tracking_logs, strict=True):
        assert tracking_log is not None
        result = summarize(tracking_log, station.drop_xyz, simulation.scene_config, args.checks)
        print(
            f"{station.label}: tool-tip error RMS {result['ee_err_mm_rms']:.1f} mm, max {result['ee_err_mm_max']:.1f} mm"
        )
        for failure in result["check_failures"]:  # type: ignore[attr-defined]
            print("  FAIL:", failure)
        every_arm_passed = every_arm_passed and bool(result["passed"])
        final = np.asarray(result["gift_final_xyz"])
    heading_change = pose_watch.heading_degrees[-1] - pose_watch.heading_degrees[0]
    heading_change = (heading_change + 90.0) % 180.0 - 90.0  # a box looks the same turned half a turn
    print(
        f"packet: lifted {result['gift_lifted_m'] * 100:.1f} cm, max tilt {max(pose_watch.tilt_degrees):.1f} deg, "
        f"turned {heading_change:.1f} deg, ended {result['gift_xy_err_to_target_m'] * 1000:.0f} mm from the target "
        f"at {np.round(final, 3)}"
    )
    print("PASS: delivered, no collisions" if every_arm_passed else "FAIL")
    return every_arm_passed


def run_physics(args: CooperativeArgs, simulation: HandoverPhysics, plan: PlannedLift) -> bool:
    pose_watch = PacketPoseWatch(simulation)
    video_recorder = None
    frame_callbacks: List[Callable[[mujoco.MjModel, mujoco.MjData], None]] = [pose_watch]
    if args.video:
        video_recorder = VideoRecorder(
            simulation,
            simulation.profile.mount_body_name,
            shows_wrench=False,
            overview_lookat=OVERVIEW_LOOKAT,
            overview_distance=OVERVIEW_DISTANCE,
        )
        frame_callbacks.append(video_recorder.on_frame)

    def on_frame(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for callback in frame_callbacks:
            callback(model, data)

    viewer = None
    if args.viewer:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(simulation.model, simulation.data)
        point_overview_camera(viewer.cam, OVERVIEW_LOOKAT, OVERVIEW_DISTANCE)

    def both_grips_confirmed() -> bool:
        return all(controller.is_gripping_gift(simulation.data) for controller in simulation.controllers)

    try:
        tracking_logs = simulation.run(
            [trajectory.joint_positions for trajectory in plan.trajectories],
            [trajectory.labels for trajectory in plan.trajectories],
            plan.trajectories[0].timestep_seconds,
            settle_seconds=SETTLE_SECONDS,
            viewer=viewer,
            real_time=args.viewer,
            on_frame=on_frame,
            barrier_trajectory_indices=[plan.barrier_index] * len(plan.trajectories),
            barrier_condition=both_grips_confirmed,
            barrier_timeout_seconds=args.barrier_timeout_seconds,
        )
    except GripBarrierTimeout as timeout:
        print(f"FAIL: {timeout}; the arms never lifted")
        return False
    finally:
        if video_recorder is not None:
            video_recorder.close()
        if viewer is not None:
            viewer.close()
            time.sleep(VIEWER_SHUTDOWN_SECONDS)
    passed = _report(simulation, args, tracking_logs, pose_watch, simulation.barrier_wait_seconds)
    if video_recorder is not None:
        video_recorder.write(args.video)
    return passed


def run(args: Annotated[CooperativeArgs, tyro.conf.arg(name="")]) -> None:
    logging.basicConfig(level=logging.WARNING)
    plan = plan_lift(args)
    for station, trajectory in zip(plan.stations, plan.trajectories, strict=True):
        print(f"{station.label}: base {np.round(station.base_position, 2)}; {len(trajectory.joint_positions)} samples")
    simulation = build_simulation(args, plan)
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in plan.trajectories],
        [trajectory.labels for trajectory in plan.trajectories],
        plan.trajectories[0].timestep_seconds,
        args.checks,
    )
    for failure in failures:
        print("  PLAN REJECTED:", failure)
    if failures:
        raise SystemExit(1)
    if args.dry_run:
        return
    if args.hardware.enabled:
        require_yam(args.arm_type)
        completed = run_on_hardware(
            args.hardware,
            GripperType(args.gripper),
            [trajectory.joint_positions for trajectory in plan.trajectories],
            plan.trajectories[0].timestep_seconds,
            needs_grip_confirmation=True,
            barrier_row=plan.barrier_index,
        )
        raise SystemExit(0 if completed else 1)
    raise SystemExit(0 if run_physics(args, simulation, plan) else 1)


def run_piper(args: Annotated[CooperativePiperArgs, tyro.conf.arg(name="")]) -> None:
    run(args)
