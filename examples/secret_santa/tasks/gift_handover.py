"""Gift handover v1: pick a gift from a fixed spot and drop it at a fixed target when a person appears.

No learning. The whole motion is a short list of Cartesian waypoints for the gripper's ``grasp_site``,
expressed in the robot base frame (+X forward, +Y left, +Z up, origin at the base mounting plate). Each
segment is sampled at the control rate, solved with ``Kinematics.ik`` (warm-started from the previous
sample so the solution stays on one branch), and checked offline against joint limits, joint speed and a
table-height floor. Only then is it played through ``robot.command_joint_pos``.

    python runner.py gift-handover --dry-run                 # plan + validate only, nothing moves
    python runner.py gift-handover --sim --trigger enter     # sim robot, press Enter to simulate a person
    python runner.py gift-handover --physics --viewer        # dynamic MuJoCo run with table + gift, live window
    python runner.py gift-handover --physics --video out.gif # same, headless, writes a GIF + tracking report
    python runner.py gift-handover --channel can0 --trigger camera --camera-source 0   # hardware
"""

import logging
import os
import time
from dataclasses import dataclass, field, replace
from typing import Annotated, Callable, List, Literal, Optional, Tuple, Union

import numpy as np
import tyro
from core.arm_profile import ArmProfile, get_arm_profile
from core.contact_checks import CheckConfig, ContactMonitor
from core.execution import play, ramp_to
from core.physics import ControlConfig, DisturbanceConfig, HandoverPhysics, summarize
from core.planning import IKPlanner, PlannedTrajectory, PlannerConfig, Waypoint
from core.recording import SnapshotRecorder, VideoRecorder, point_overview_camera
from core.report import print_physics_report
from core.safe_descent import descend_to_home, stop_on_termination_signals
from core.scene import SceneConfig
from core.station import ArmStation
from perception.gopro import GoProStream
from perception.person_trigger import CameraPersonTrigger, EnterTrigger
from perception.sim_camera import SimCamera, SimPersonOracle, SimWaitForPerson, WristInset
from scipy.spatial.transform import Rotation

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType

logger = logging.getLogger(__name__)

SETTLE_SECONDS = 1.0
PARK_RAMP_SECONDS = 3.0
DEFAULT_FRAME_SIZE = (1280, 720)
VIEWER_SHUTDOWN_SECONDS = 0.5


@dataclass
class TaskConfig:
    """Fixed geometry of the task, in the robot base frame, metres. MEASURE THESE ON THE REAL TABLE.

    The defaults are placeholders that merely sit inside the YAM's reach.
    """

    pick_bearing_deg: float = -90.0
    """Where the gift sits around the base, measured from the person's direction (+X, straight ahead). Positive
    is to the arm's left (+Y). The default puts the gift 90 degrees to the arm's right, so the arm sweeps a
    quarter turn to reach the person."""
    pick_radius: float = 0.30
    """Distance of the gift from the base axis."""
    gift_size: Tuple[float, float, float] = (0.04, 0.04, 0.06)
    """Gift box (x, y, z) in metres. Must fit between the open jaws."""
    gift_mass: float = 0.06
    drop_xyz: Tuple[float, float, float] = (0.40, 0.0, 0.06)
    """Gripper centre when it opens to release the gift, on the person's side of the table."""
    approach_height: float = 0.10
    """Clearance above the pick/drop point for the pre-grasp and retreat waypoints."""
    transit_height: float = 0.13
    """Height at which the gift travels between the pick and the drop. A top-down grasp tops out near
    0.19 m and loses height with distance (~0.14 m at 0.40 m out), so keep this low."""
    drop_tilt_deg: float = 0.0
    """Tip the gripper forward at the drop: 0 = straight down, 90 = horizontal. Buys reach toward the person
    (top-down stops being reachable ~0.45 m out)."""
    pick_yaw_deg: float = 0.0
    """Rotation of the top-down grasp about vertical; 0 puts the jaws along the base Y axis."""
    drop_yaw_deg: float = 0.0
    """The same for the release. Set it equal to ``pick_yaw_deg`` to put the gift down as it was picked up."""
    park_radius: float = 0.26
    park_z: float = 0.27
    park_bearing_deg: float = 0.0
    park_pitch_deg: float = 10.0
    """Parked pose: the **look pose**. The gripper points at the person (bearing 0 = +X), tipped up by this angle,
    so the wrist camera sees them. ``park_radius``/``park_z`` place the fingertip midpoint. Every handover starts and
    ends here: the arm waits, and once the camera sees a person it travels to the gift, picks it up, delivers it,
    and returns. A forward-pointing YAM reaches only roughly 0.24-0.30 m out at 0.24-0.30 m up."""
    table_z: float = 0.0
    """Table surface height in the base frame. The planner refuses any sample below table_z + clearance."""
    table_clearance: float = 0.015
    """Lowest allowed grasp_site height above the table."""
    grasp_gripper: float = 0.0
    """Gripper command while holding (0 = fully closed, 1 = open). The gift stops the jaws."""
    open_gripper: float = 1.0
    """Gripper command when open."""
    dwell_seconds: float = 0.8
    """Time given to the gripper to open or close."""
    observe_height: float = 0.15
    """Height of the fingertip midpoint above the table at the observe pose: top-down over the nominal pick spot,
    where the wrist camera will look at the gift. Must stay inside the arm's top-down ceiling (~0.19 m)."""
    observe_hold_seconds: float = 1.0
    """Pause at the observe pose."""


def _polar(radius: float, bearing_deg: float, height: float) -> Tuple[float, float, float]:
    bearing_rad = np.radians(bearing_deg)
    return (float(radius * np.cos(bearing_rad)), float(radius * np.sin(bearing_rad)), height)


def pick_xyz(task_config: TaskConfig) -> np.ndarray:
    """Gripper centre while closing on the gift. ``grasp_site`` is the fingertip *ends*; the pads extend ~9 cm above
    it, so it goes a bit below the gift's centre to put the pads across its centre of mass."""
    return np.array(
        _polar(
            task_config.pick_radius, task_config.pick_bearing_deg, task_config.table_z + 0.4 * task_config.gift_size[2]
        )
    )


def park_xyz(task_config: TaskConfig) -> np.ndarray:
    return np.array(
        _polar(task_config.park_radius, task_config.park_bearing_deg, task_config.table_z + task_config.park_z)
    )


def park_rotation(task_config: TaskConfig) -> np.ndarray:
    """grasp_site orientation at the look pose: approach axis (+Z of the tool) along the bearing, tipped up by
    ``park_pitch_deg``; tool +X (jaw stroke) horizontal and +Y down, so the camera's image is upright."""
    forward = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )  # columns x=(0,-1,0) y=(0,0,-1) z=(1,0,0)
    tilt_rotation = Rotation.from_euler("y", -task_config.park_pitch_deg, degrees=True).as_matrix()
    return Rotation.from_euler("z", task_config.park_bearing_deg, degrees=True).as_matrix() @ tilt_rotation @ forward


def top_down_rotation(yaw_deg: float) -> np.ndarray:
    """grasp_site orientation pointing the approach axis (+Z of the tool) straight down.

    Tool convention is +X right, +Y down, +Z forward, so for a top-down grasp +Z = world -Z. At
    ``yaw_deg=0`` the jaw-stroke axis (+X) is along world -Y, which is joint6 ~ 0 when the arm faces
    forward. (The opposite sign convention would need joint6 = +-pi, outside its +-2.09 rad range.)
    """
    base = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )  # columns: x=(0,-1,0) y=(-1,0,0) z=(0,0,-1)
    return Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ base


def observe_xyz(task_config: TaskConfig) -> np.ndarray:
    pick_position = pick_xyz(task_config)
    return np.array([pick_position[0], pick_position[1], task_config.table_z + task_config.observe_height])


def build_observe_waypoints(task_config: TaskConfig, profile: ArmProfile, park_pose: np.ndarray) -> List[Waypoint]:
    """park -> observe pose, by a joint-space sweep."""
    return [
        Waypoint("park", park_pose[:3, 3], park_pose[:3, :3], task_config.open_gripper),
        Waypoint(
            "observe",
            observe_xyz(task_config),
            top_down_rotation(task_config.pick_yaw_deg),
            task_config.open_gripper,
            joint_space=True,
            ik_seed=top_down_seed(task_config, profile),
        ),
    ]


def build_waypoints(
    task_config: TaskConfig,
    profile: ArmProfile,
    park_joint_positions: np.ndarray,
    park_pose: np.ndarray,
    start_pose: Optional[np.ndarray] = None,
) -> List[Waypoint]:
    """park -> above gift -> grasp -> lift -> carry -> above drop -> release -> retreat -> park.

    With ``start_pose`` (4x4, the observe pose) the plan starts there and the approach is a straight line.
    """
    pick = pick_xyz(task_config)
    drop = np.array(task_config.drop_xyz)
    up_direction = np.array([0.0, 0.0, 1.0])
    pick_rotation = top_down_rotation(task_config.pick_yaw_deg)
    # Release with the jaws pointing down (or tipped forward by drop_tilt_deg) so the gift falls onto the table.
    drop_rotation = Rotation.from_euler("y", -task_config.drop_tilt_deg, degrees=True).as_matrix() @ top_down_rotation(
        task_config.drop_yaw_deg
    )
    transit = task_config.transit_height
    open_command = task_config.open_gripper
    if start_pose is None:
        approach_waypoints = [
            Waypoint("park", park_pose[:3, 3], park_pose[:3, :3], open_command),
            Waypoint(
                "above_pick",
                pick + up_direction * task_config.approach_height,
                pick_rotation,
                open_command,
                joint_space=True,
                ik_seed=top_down_seed(task_config, profile),
            ),
        ]
    else:
        approach_waypoints = [
            Waypoint("observe", start_pose[:3, 3], start_pose[:3, :3], open_command),
            Waypoint("above_pick", pick + up_direction * task_config.approach_height, pick_rotation, open_command),
        ]
    return approach_waypoints + [
        Waypoint("grasp", pick, pick_rotation, task_config.grasp_gripper, task_config.dwell_seconds),
        Waypoint("lift", np.array([pick[0], pick[1], transit]), pick_rotation, task_config.grasp_gripper),
        Waypoint("above_drop", np.array([drop[0], drop[1], transit]), drop_rotation, task_config.grasp_gripper),
        Waypoint("release", drop, drop_rotation, open_command, task_config.dwell_seconds),
        Waypoint("retreat", np.array([drop[0], drop[1], transit]), drop_rotation, open_command),
        Waypoint(
            "park_return",
            park_pose[:3, 3],
            park_pose[:3, :3],
            open_command,
            joint_space=True,
            joint_positions=park_joint_positions,
        ),
    ]


def top_down_seed(task_config: TaskConfig, profile: ArmProfile) -> np.ndarray:
    """IK seed on the top-down branch (joint4 ~ -1.5; the other branch cannot hold the gripper pointing down),
    with joint1 already turned toward the gift so IK does not have to find the quarter turn."""
    return np.concatenate([[np.radians(task_config.pick_bearing_deg)], profile.top_down_seed_tail])


@dataclass
class Args:
    arm_type: Literal["yam", "piper"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    channel: str = "can0"
    """CAN channel (ignored with --sim)."""
    sim: bool = False
    """Kinematic sim robot (SimRobot): joint angles are set directly, no dynamics, no scene."""
    dry_run: bool = False
    """Plan and validate only; connect to nothing and move nothing."""
    physics: bool = False
    """Dynamic MuJoCo run: table, person stand-in and a physical gift; the arm tracks the plan under PD +
    gravity-comp torque control and a tracking/delivery report is printed. Needs no hardware."""
    viewer: bool = False
    """With --physics: watch it live in a MuJoCo window, in real time."""
    video: Optional[str] = None
    """With --physics: also write a GIF of the run here (works headless)."""
    trigger: Literal["enter", "camera", "now", "sim"] = "enter"
    """What starts a handover. ``sim`` (with --physics): the sim wrist camera watches the look pose until the stand-in
    person appears (--person-arrives-seconds)."""
    person_arrives_seconds: float = 3.0
    """With --trigger sim: simulated seconds until the person steps in front of the table (negative = never)."""
    wait_timeout_seconds: float = 30.0
    """With --trigger sim: give up waiting after this many simulated seconds."""
    camera_source: str = "0"
    """Device index or stream URL for --trigger camera."""
    gopro: bool = False
    """Start the GoPro's USB webcam stream, use it as the camera for --trigger camera (implied), and stop it on exit.
    The camera's address is found from its USB network link; override with --gopro-ip."""
    gopro_ip: Optional[str] = None
    detector: Literal["hog", "yolo"] = "hog"
    """Person detector for --trigger camera. ``yolo`` needs ``pip install ultralytics`` (AGPL-3.0)."""
    yolo_model: str = "yolov8n.pt"
    yolo_confidence: float = 0.5
    min_person_height_fraction: float = 0.35
    """A person counts only when their box is at least this fraction of the frame height."""
    preview: bool = False
    """Show the camera with detection boxes in a window (needs a display)."""
    snaps: Optional[str] = None
    """With --physics: save labelled wrist-camera frames of the run into this directory (JPEG, plus a contact sheet)."""
    snap_period_seconds: float = 1.0
    """Simulated seconds between --snaps frames."""
    once: bool = False
    """Do one handover then exit."""
    observe: bool = False
    """Go park -> observe pose (top-down over the gift, paused ``observe_hold_seconds``) -> pick, instead of park -> pick."""
    cooldown_seconds: float = 5.0
    task: TaskConfig = field(default_factory=TaskConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    """External wrench on the gripper (--disturbance.force-std N, --disturbance.torque-std N m, per axis); off by default."""


def piper_task_config() -> TaskConfig:
    """Task geometry sized to the Piper's shorter reach."""
    return TaskConfig(
        pick_radius=0.25,
        drop_xyz=(0.32, 0.0, 0.06),
        approach_height=0.06,
        transit_height=0.10,
        park_radius=0.30,
        park_z=0.25,
        observe_height=0.12,
    )


@dataclass
class PiperArgs(Args):
    """The same handover on the AgileX Piper: a shorter-reach arm with its own gripper (``--gripper`` is ignored)."""

    arm_type: Literal["yam", "piper"] = "piper"
    task: TaskConfig = field(default_factory=piper_task_config)


def _report(trajectory: PlannedTrajectory, planner: IKPlanner) -> None:
    duration_seconds = len(trajectory.joint_positions) * trajectory.timestep_seconds
    peak_joint_speeds = (
        np.max(np.abs(np.diff(trajectory.joint_positions[:, :6], axis=0)), axis=0) / trajectory.timestep_seconds
    )
    site_heights = np.array([planner.fk(joint_positions[:6])[2, 3] for joint_positions in trajectory.joint_positions])
    print(f"planned {len(trajectory.joint_positions)} samples, {duration_seconds:.1f} s")
    print("peak joint speed (rad/s):", np.round(peak_joint_speeds, 2))
    print(f"lowest grasp_site z: {site_heights.min():.3f} m")
    seen: List[str] = []
    for label in trajectory.labels:
        if label not in seen:
            seen.append(label)
    print("segments:", " -> ".join(seen))


def make_sim(args: Args, planner: IKPlanner) -> HandoverPhysics:
    task_config = args.task
    scene_config = SceneConfig(
        table_z=task_config.table_z, gift_size=task_config.gift_size, gift_mass=task_config.gift_mass
    )
    station = ArmStation(planner.profile, pick_xyz(task_config), np.array(task_config.drop_xyz))
    return HandoverPhysics([station], scene_config, control=args.control, disturbance=args.disturbance)


def _plan_label_at(
    simulated_seconds: float, gate: Optional[SimWaitForPerson], trajectory: PlannedTrajectory, settle_seconds: float
) -> str:
    if gate is not None and gate.detected_at is None:
        return "waiting"
    trajectory_start_seconds = (gate.detected_at if gate is not None else 0.0) + settle_seconds
    sample_index = round((simulated_seconds - trajectory_start_seconds) / trajectory.timestep_seconds)
    if sample_index < 0:
        return "settle"
    return trajectory.labels[sample_index] if sample_index < len(trajectory.labels) else "tail"


def _compose_frame_callbacks(callbacks: List[Callable]) -> Optional[Callable]:
    if not callbacks:
        return None

    def on_frame(model: object, data: object) -> None:
        for callback in callbacks:
            callback(model, data)

    return on_frame


def run_physics(
    args: Args, simulation: HandoverPhysics, trajectory: PlannedTrajectory, trigger: Optional[object]
) -> bool:
    """Dynamic run; returns True if the gift was delivered and every collision check held."""
    drop_xyz = np.array(args.task.drop_xyz)
    if trigger is not None:
        print("waiting for a person ...", flush=True)
        trigger.wait()  # type: ignore[attr-defined]
        print("person detected -> handover", flush=True)
    wrist_camera = person_gate = None
    if args.trigger == "sim":
        wrist_camera = SimCamera(simulation, "wrist_cam")
        person_gate = SimWaitForPerson(simulation, SimPersonOracle(wrist_camera), args.person_arrives_seconds)
    simulation.set_person_visible(args.trigger != "sim")

    frame_callbacks: List[Callable] = []
    video_recorder = snapshot_recorder = snapshot_camera = None
    if args.video:
        wrist_inset = (
            WristInset(wrist_camera, SimPersonOracle(wrist_camera), person_gate) if wrist_camera is not None else None
        )
        disturbance = args.disturbance
        video_recorder = VideoRecorder(
            simulation,
            disturbance.body or simulation.profile.mount_body_name,
            shows_wrench=disturbance.force_std > 0 or disturbance.torque_std > 0,
            wrist_insets=[wrist_inset] if wrist_inset is not None else [],
        )
        frame_callbacks.append(video_recorder.on_frame)
    if args.snaps:
        snapshot_camera = wrist_camera or SimCamera(simulation, "wrist_cam")
        snapshot_recorder = SnapshotRecorder(
            lambda: snapshot_camera.read().image,
            lambda simulated_seconds: _plan_label_at(simulated_seconds, person_gate, trajectory, SETTLE_SECONDS),
            args.snap_period_seconds,
        )
        frame_callbacks.append(snapshot_recorder.on_frame)

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(simulation.model, simulation.data)
        point_overview_camera(viewer.cam)
    try:
        [tracking_log] = simulation.run(
            [trajectory.joint_positions],
            [trajectory.labels],
            trajectory.timestep_seconds,
            settle_seconds=SETTLE_SECONDS,
            viewer=viewer,
            real_time=args.viewer,
            on_frame=_compose_frame_callbacks(frame_callbacks),
            gates=[person_gate],
            gate_timeout_seconds=args.wait_timeout_seconds,
        )
    except TimeoutError as timeout:
        print(f"waiting at the look pose: {timeout}; no handover started (correct when nobody is there)")
        return True
    finally:
        for gl_resource in (video_recorder, wrist_camera, snapshot_camera):
            if gl_resource is not None:
                gl_resource.close()
        if viewer is not None:
            viewer.close()
            time.sleep(VIEWER_SHUTDOWN_SECONDS)

    if person_gate is not None:
        print(f"person confirmed by the wrist camera {person_gate.detected_at:.1f} s after start -> handover")
    result = summarize(tracking_log, drop_xyz, simulation.scene_config, args.checks)
    print_physics_report(result, drop_xyz, args.control, simulation.profile)
    if snapshot_recorder is not None and snapshot_recorder.snapshots:
        snapshot_recorder.write(args.snaps)
    if video_recorder is not None:
        video_recorder.write(args.video)
    return bool(result["passed"])


def _numbered(path: str, run_number: int) -> str:
    root, extension = os.path.splitext(path)
    return f"{root}_{run_number}{extension}"


def run_physics_loop(
    args: Args, simulation: HandoverPhysics, trajectory: PlannedTrajectory, trigger: Optional[object]
) -> bool:
    """With a camera trigger: wait for a person, run the handover, wait ``cooldown_seconds``, wait for the scene to
    clear, repeat until Ctrl-C (or one run with --once). Any other trigger runs once. True if every run passed."""
    is_looping = args.trigger == "camera" and not args.once
    every_run_passed, run_number = True, 0
    try:
        while True:
            run_number += 1
            run_args = replace(args, video=_numbered(args.video, run_number)) if is_looping and args.video else args
            every_run_passed = run_physics(run_args, simulation, trajectory, trigger) and every_run_passed
            if not is_looping:
                break
            outcome = "passed" if every_run_passed else "had a failure"
            print(f"run {run_number} {outcome}; cooling down {args.cooldown_seconds:.0f} s ...")
            time.sleep(args.cooldown_seconds)
            trigger.wait_clear()  # type: ignore[union-attr]
            print("scene clear; waiting for the next person (Ctrl-C to quit)")
    except KeyboardInterrupt:
        print("interrupted")
    return every_run_passed


def _plan_via_observe_pose(
    args: Args, planner: IKPlanner, park_joint_positions: np.ndarray, floor_z: float
) -> PlannedTrajectory:
    """park -> observe pose -> a pause -> the pick, carry, drop and return."""
    park_pose = planner.fk(park_joint_positions)
    to_observe = planner.plan(
        build_observe_waypoints(args.task, planner.profile, park_pose), park_joint_positions, floor_z
    )
    observe_joint_positions = to_observe.joint_positions[-1, :6]
    pick_leg = planner.plan(
        build_waypoints(
            args.task, planner.profile, park_joint_positions, park_pose, start_pose=planner.fk(observe_joint_positions)
        ),
        observe_joint_positions,
        floor_z,
    )
    hold_sample_count = round(args.task.observe_hold_seconds / to_observe.timestep_seconds)
    hold = np.repeat(to_observe.joint_positions[-1:], hold_sample_count, axis=0)
    return PlannedTrajectory(
        np.concatenate([to_observe.joint_positions, hold, pick_leg.joint_positions]),
        to_observe.labels + ["observe_hold"] * hold_sample_count + pick_leg.labels,
        to_observe.timestep_seconds,
    )


def plan_handover(args: Args) -> Tuple[IKPlanner, np.ndarray, PlannedTrajectory]:
    """Plan once up front: the trajectory is identical every handover."""
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    planner = IKPlanner(profile, args.planner)
    park_joint_positions = planner.solve(park_xyz(args.task), park_rotation(args.task), profile.park_seed)
    if park_joint_positions is None:
        raise SystemExit(f"parked pose {np.round(park_xyz(args.task), 3)} is unreachable pointing at the person")
    floor_z = args.task.table_z + args.task.table_clearance
    if args.observe:
        return planner, park_joint_positions, _plan_via_observe_pose(args, planner, park_joint_positions, floor_z)
    waypoints = build_waypoints(args.task, planner.profile, park_joint_positions, planner.fk(park_joint_positions))
    return planner, park_joint_positions, planner.plan(waypoints, park_joint_positions, floor_z)


def _build_trigger(args: Args, gopro: Optional[GoProStream]) -> Optional[object]:
    if args.trigger == "camera":
        source: Union[int, str] = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
        return CameraPersonTrigger(
            source,
            detector=args.detector,
            min_box_height_fraction=args.min_person_height_fraction,
            yolo_model=args.yolo_model,
            yolo_confidence=args.yolo_confidence,
            preview=args.preview,
            frame_size=gopro.frame_size if gopro is not None else DEFAULT_FRAME_SIZE,
        )
    if args.trigger == "enter":
        return EnterTrigger()
    return None


def _close_trigger(trigger: Optional[object]) -> None:
    if hasattr(trigger, "close"):
        trigger.close()  # type: ignore[union-attr]


def _run_on_robot(
    args: Args,
    gripper: GripperType,
    park_joint_positions: np.ndarray,
    trajectory: PlannedTrajectory,
    trigger: Optional[object],
) -> None:
    robot = get_yam_robot(
        channel=args.channel, arm_type=ArmType.YAM, gripper_type=gripper, sim=args.sim, zero_gravity_mode=False
    )
    park_command = np.append(park_joint_positions, args.task.open_gripper)
    with stop_on_termination_signals():
        try:
            ramp_to(robot, park_command, seconds=PARK_RAMP_SECONDS)
            while True:
                if trigger is not None and not trigger.wait():  # type: ignore[attr-defined]
                    break
                print("person detected -> handover")
                play(robot, trajectory)
                if args.once:
                    break
                time.sleep(args.cooldown_seconds)
                if hasattr(trigger, "wait_clear"):
                    trigger.wait_clear()  # type: ignore[union-attr]
        except KeyboardInterrupt:
            print("interrupted; returning to park")
        finally:
            # close() zeroes torque and the arm sags, so park it first, then lower it to the home pose.
            try:
                ramp_to(robot, park_command, seconds=PARK_RAMP_SECONDS)
            finally:
                _close_trigger(trigger)
                try:
                    descend_to_home([robot])
                finally:
                    robot.close()


def _serve(
    args: Args,
    gripper: GripperType,
    simulation: HandoverPhysics,
    park_joint_positions: np.ndarray,
    trajectory: PlannedTrajectory,
    gopro: Optional[GoProStream] = None,
) -> None:
    trigger = _build_trigger(args, gopro)
    if args.physics:
        try:
            raise SystemExit(0 if run_physics_loop(args, simulation, trajectory, trigger) else 1)
        finally:
            _close_trigger(trigger)
    _run_on_robot(args, gripper, park_joint_positions, trajectory, trigger)


def _print_plan_check(contact_monitor: ContactMonitor) -> None:
    def max_depth_mm(kind: str) -> float:
        return contact_monitor.stats[kind].max_depth * 1000

    print(
        f"plan check: self-collision {max_depth_mm('self'):.1f} mm, arm/table {max_depth_mm('arm_table'):.1f} mm, "
        f"fingertips/table {max_depth_mm('finger_table'):.1f} mm, "
        f"fingertips/gift (approach) {max_depth_mm('finger_gift'):.1f} mm, "
        f"TCP-to-gift {contact_monitor.tcp_min * 1000:.0f} mm"
    )


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    logging.basicConfig(level=logging.WARNING)
    gripper = GripperType(args.gripper)
    planner, park_joint_positions, trajectory = plan_handover(args)
    print(
        f"gift at {np.round(pick_xyz(args.task), 3)} (bearing {args.task.pick_bearing_deg:.0f} deg), "
        f"drop at {np.round(np.array(args.task.drop_xyz), 3)}, parked at {np.round(park_xyz(args.task), 3)}"
    )
    _report(trajectory, planner)

    simulation = make_sim(args, planner)
    failures = simulation.check_plan(
        [trajectory.joint_positions], [trajectory.labels], trajectory.timestep_seconds, args.checks
    )
    _print_plan_check(simulation.plan_contact_monitors[0])
    if failures:
        for failure in failures:
            print("  PLAN REJECTED:", failure)
        raise SystemExit(1)
    if args.dry_run:
        return
    if (args.viewer or args.video) and not args.physics:
        raise SystemExit("--viewer and --video need --physics")
    if args.arm_type == "piper" and not args.physics:
        raise SystemExit("the Piper has no hardware driver yet: run it with --physics")

    gopro = None
    try:
        if args.gopro:
            gopro = GoProStream(args.gopro_ip)
            print(f"starting the GoPro webcam stream at {gopro.ip_address} ...")
            gopro.start()
            args.trigger, args.camera_source = "camera", gopro.url
        _serve(args, gripper, simulation, park_joint_positions, trajectory, gopro)
    finally:
        if gopro is not None:
            gopro.stop()
            print("GoPro stream stopped")


def run_piper(args: Annotated[PiperArgs, tyro.conf.arg(name="")]) -> None:
    run(args)
