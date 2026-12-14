"""Gift handover v1: pick a gift from a fixed spot and drop it at a fixed target when a person appears.

No learning. The whole motion is a short list of Cartesian waypoints for the gripper's ``grasp_site``,
expressed in the robot base frame (+X forward, +Y left, +Z up, origin at the base mounting plate). Each
segment is sampled at the control rate, solved with ``Kinematics.ik`` (warm-started from the previous
sample so the solution stays on one branch), and checked offline against joint limits, joint speed and a
table-height floor. Only then is it played through ``robot.command_joint_pos``.

    python runner.py gift-handover --dry-run                 # plan + validate only, nothing moves
    python runner.py gift-handover --viewer                  # dynamic MuJoCo run with table + gift, live window
    python runner.py gift-handover --video out.gif           # same, headless, writes a GIF + tracking report
    python runner.py gift-handover --hardware.enabled --hardware.sim-robots --trigger enter   # rehearse the real-arm path
    python runner.py gift-handover --hardware.enabled --hardware.channels can0 --trigger camera --camera-source 0
"""

import logging
import os
import time
from dataclasses import dataclass, field, replace
from typing import Annotated, Callable, List, Literal, Optional, Tuple, Union

import numpy as np
import tyro
from core.arm_profile import ArmProfile, get_arm_profile
from core.contact_checks import ContactMonitor
from core.dual_hardware import ArmStalled, open_robots, play_together, require_yam, resolve_channels
from core.execution import ramp_to
from core.physics import DisturbanceConfig, HandoverPhysics, summarize
from core.planning import IKPlanner, PlannedTrajectory, Waypoint, smooth_progress
from core.recording import (
    OVERVIEW_AZIMUTH_DEGREES,
    OVERVIEW_DISTANCE,
    OVERVIEW_ELEVATION_DEGREES,
    OVERVIEW_LOOKAT,
    SnapshotRecorder,
    VideoRecorder,
    point_overview_camera,
)
from core.report import print_physics_report
from core.station import ArmStation
from perception.gopro import GoProStream
from perception.person_trigger import EnterTrigger
from perception.person_trigger_process import PersonTriggerProcess
from perception.roi import RegionOfInterest, parse_roi
from perception.sim_camera import SimCamera, SimPersonOracle, SimWaitForPerson, WristInset
from scipy.spatial.transform import Rotation

from i2rt.robots.utils import GripperType
from tasks.common_args import CommonArgs, check_flag_combinations, check_plan_joint_limits
from tasks.layouts import CameraView, SceneLayout, camera_view, get_layout, require_yam_for_scene, scene_config_for

logger = logging.getLogger(__name__)

MIRROR_SIGNS_OF_POSITION = np.array([1.0, -1.0, 1.0])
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
    release_at_top: bool = False
    """After the lift, hold the gift there for ``hold_seconds``, then let it go where it is (someone collects it) and
    return to the look pose: no carry to a drop."""
    hold_seconds: float = 0.0
    """With ``release_at_top``: how long the gift is held at the top of the lift."""
    carry_via_park: bool = False
    """After the lift, bring the gift back to the look pose and then extend to the drop, instead of carrying it straight
    across at ``transit_height``. The drop then needs no carry height, which a straight-down grasp cannot reach far out."""
    park_radius: float = 0.26
    park_z: float = 0.27
    park_bearing_deg: float = 0.0
    park_pitch_deg: float = 10.0
    park_wrist_tilt_deg: float = 0.0
    """While it waits for a person, bend the wrist pitch joint back by this much from the look pose, so a wrist camera
    that looks down at the grasp site looks level instead. The handover itself starts from the look pose: the wrist is
    straightened first, so the planned trajectory is unchanged."""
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


def drop_rotation(task_config: TaskConfig) -> np.ndarray:
    """grasp_site orientation at the release: jaws down, tipped forward by ``drop_tilt_deg``, turned by
    ``drop_yaw_deg``, so the gift falls onto the table."""
    return Rotation.from_euler("y", -task_config.drop_tilt_deg, degrees=True).as_matrix() @ top_down_rotation(
        task_config.drop_yaw_deg
    )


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
    release_rotation = drop_rotation(task_config)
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
    lift_position = np.array([pick[0], pick[1], transit])
    grasp_and_lift = [
        Waypoint("grasp", pick, pick_rotation, task_config.grasp_gripper, task_config.dwell_seconds),
        Waypoint(
            "lift",
            lift_position,
            pick_rotation,
            task_config.grasp_gripper,
            task_config.hold_seconds if task_config.release_at_top else 0.0,
        ),
    ]
    park_return = Waypoint(
        "park_return",
        park_pose[:3, 3],
        park_pose[:3, :3],
        open_command,
        joint_space=True,
        joint_positions=park_joint_positions,
    )
    if task_config.release_at_top:
        return (
            approach_waypoints
            + grasp_and_lift
            + [Waypoint("release", lift_position, pick_rotation, open_command, task_config.dwell_seconds), park_return]
        )
    if task_config.carry_via_park:
        drop_bearing = float(np.arctan2(drop[1], drop[0]))
        drop_seed = np.concatenate([[drop_bearing], profile.top_down_seed_tail])
        return (
            approach_waypoints
            + grasp_and_lift
            + [
                Waypoint(
                    "carry_to_park",
                    park_pose[:3, 3],
                    park_pose[:3, :3],
                    task_config.grasp_gripper,
                    joint_space=True,
                    joint_positions=park_joint_positions,
                ),
                Waypoint(
                    "extend_to_drop",
                    drop,
                    release_rotation,
                    task_config.grasp_gripper,
                    joint_space=True,
                    ik_seed=drop_seed,
                ),
                Waypoint("release", drop, release_rotation, open_command, task_config.dwell_seconds),
                park_return,
            ]
        )
    return (
        approach_waypoints
        + grasp_and_lift
        + [
            Waypoint("above_drop", np.array([drop[0], drop[1], transit]), release_rotation, task_config.grasp_gripper),
            Waypoint("release", drop, release_rotation, open_command, task_config.dwell_seconds),
            Waypoint("retreat", np.array([drop[0], drop[1], transit]), release_rotation, open_command),
            park_return,
        ]
    )


def top_down_seed(task_config: TaskConfig, profile: ArmProfile) -> np.ndarray:
    """IK seed on the top-down branch (joint4 ~ -1.5; the other branch cannot hold the gripper pointing down),
    with joint1 already turned toward the gift so IK does not have to find the quarter turn."""
    return np.concatenate([[np.radians(task_config.pick_bearing_deg)], profile.top_down_seed_tail])


@dataclass
class Args(CommonArgs):
    trigger: Literal["enter", "camera", "now", "sim"] = "now"
    """What starts a handover. ``enter``: a keypress. ``camera``: a webcam or GoPro and a person detector. ``sim`` (in
    the simulation): the sim wrist camera watches the look pose until the stand-in person appears
    (``--person-arrival-seconds``). ``now``: immediately."""
    person_arrival_seconds: float = 3.0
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
    yolo_device: str = "cpu"
    """Where YOLO runs: ``cpu``, or ``0`` for the GPU (a Jetson's). The GPU needs a CUDA build of PyTorch and is refused
    otherwise. On the GPU the CPU stays free for the arm's control thread."""
    min_person_height_fraction: float = 0.35
    """A person counts only when their box is at least this fraction of the frame height."""
    roi: Optional[Tuple[float, ...]] = None
    """With --trigger camera: the region of the image a person must stand in, as fractions of the image (0..1, x right,
    y down). Four numbers are a rectangle ``x0 y0 x1 y1``; six or more are polygon corners ``x y x y ...``. A person
    counts when their box's bottom centre is inside and at least --roi-min-overlap of the box is. None: the whole
    frame."""
    roi_min_overlap: float = 0.5
    """With --roi: the fraction of a person's box that must lie inside the region."""
    preview: bool = False
    """Show the camera with detection boxes in a window (needs a display)."""
    snaps: Optional[str] = None
    """In the simulation: save labelled wrist-camera frames of the run into this directory (JPEG, plus a contact sheet)."""
    snap_period_seconds: float = 1.0
    """Simulated seconds between --snaps frames."""
    once: bool = False
    """Do one handover then exit. (``--trigger now`` always does exactly one; ``enter`` and ``camera`` repeat.)"""
    observe: bool = False
    """Go park -> observe pose (top-down over the gift, paused ``observe_hold_seconds``) -> pick, instead of park -> pick."""
    cooldown_seconds: float = 5.0
    task: TaskConfig = field(default_factory=TaskConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    """External wrench on the gripper (--disturbance.force-std N, --disturbance.torque-std N m, per axis); off by default."""


def task_for_scene(layout: SceneLayout, base_y: float, gift_world_y: float) -> TaskConfig:
    """One arm's handover geometry, in its own base frame, from the layout's world numbers.

    ``base_y`` is where the arm stands and ``gift_world_y`` where its gift lies, both in the world frame. A layout that
    does not place gifts gives the task files' own defaults.
    """
    defaults = TaskConfig()
    if layout.gift_world_x is None:
        return defaults
    gift_forward = layout.gift_world_x - layout.base_x
    gift_sideways = gift_world_y - base_y
    return TaskConfig(
        pick_radius=float(np.hypot(gift_forward, gift_sideways)),
        pick_bearing_deg=float(np.degrees(np.arctan2(gift_sideways, gift_forward))),
        drop_xyz=layout.drop_in_base_frame,
        drop_tilt_deg=layout.drop_tilt_deg,
        carry_via_park=layout.carry_via_park,
        approach_height=layout.approach_height,
        transit_height=layout.transit_height,
        table_z=layout.scene.gift_surface_z,
        park_z=defaults.park_z - layout.scene.gift_surface_z,  # the look pose stays 0.27 m above the table top
        park_wrist_tilt_deg=layout.look_wrist_tilt_deg,
    )


def mirror_joint_positions(profile: ArmProfile, joint_positions: np.ndarray) -> np.ndarray:
    """Reflect a (T, 7) trajectory (six joints, then the gripper command) about the arm's x-z plane."""
    mirrored = joint_positions.copy()
    mirrored[:, :6] *= profile.mirror_joint_signs
    return mirrored


def apply_scene(args: Args) -> Args:
    """The arguments with the scene's own task: ``scene_1`` keeps ``--task``; ``scene_2`` takes the left arm's task from
    the layout (the lone arm, at the right-arm position, runs its mirror image; see ``plan_for_scene``)."""
    require_yam_for_scene(args.scene, args.arm_type)
    if args.scene == "scene_1":
        return args
    layout = get_layout(args.scene, get_arm_profile(args.arm_type, GripperType(args.gripper)))
    return replace(args, task=task_for_scene(layout, abs(layout.single_arm_y), layout.gift_offset_y))


def plan_for_scene(args: Args) -> Tuple[IKPlanner, np.ndarray, PlannedTrajectory]:
    """``plan_handover``, mirrored when the scene puts the lone arm at the right-arm position, so it runs exactly the
    trajectory the right arm runs in the dual handover. ``args`` must come from ``apply_scene``."""
    planner, park_joint_positions, trajectory = plan_handover(args)
    if get_layout(args.scene, planner.profile).single_arm_y < 0:
        park_joint_positions = park_joint_positions * planner.profile.mirror_joint_signs
        trajectory = PlannedTrajectory(
            mirror_joint_positions(planner.profile, trajectory.joint_positions),
            list(trajectory.labels),
            trajectory.timestep_seconds,
        )
    return planner, park_joint_positions, trajectory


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
    layout = get_layout(args.scene, planner.profile)
    scene_config = scene_config_for(layout, 0.0, task_config.table_z, task_config.gift_size, task_config.gift_mass)
    base_position = np.array([layout.base_x, layout.single_arm_y, 0.0])
    sign = (
        MIRROR_SIGNS_OF_POSITION if layout.single_arm_y < 0 else np.ones(3)
    )  # the right arm's gift is the left's, mirrored
    station = ArmStation(
        planner.profile,
        pick_xyz(task_config) * sign + base_position,
        np.array(task_config.drop_xyz) * sign + base_position,
        base_position=tuple(base_position),
    )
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
    drop_xyz = simulation.stations[0].drop_xyz
    layout = get_layout(args.scene, simulation.profile)
    view = camera_view(
        layout, CameraView(OVERVIEW_LOOKAT, OVERVIEW_DISTANCE, OVERVIEW_AZIMUTH_DEGREES, OVERVIEW_ELEVATION_DEGREES)
    )
    if layout.single_arm_y:  # frame the lone arm where it stands, not the table's centre line
        view = replace(view, lookat=(view.lookat[0], layout.single_arm_y, view.lookat[2]))
    if trigger is not None:
        print("waiting for a person ...", flush=True)
        trigger.wait()  # type: ignore[attr-defined]
        print("person detected -> handover", flush=True)
    wrist_camera = person_gate = None
    if args.trigger == "sim":
        wrist_camera = SimCamera(simulation, "wrist_cam")
        person_gate = SimWaitForPerson(simulation, SimPersonOracle(wrist_camera), args.person_arrival_seconds)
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
            overview_lookat=view.lookat,
            overview_distance=view.distance,
            overview_azimuth_degrees=view.azimuth_degrees,
            overview_elevation_degrees=view.elevation_degrees,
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
        point_overview_camera(viewer.cam, view.lookat, view.distance, view.azimuth_degrees, view.elevation_degrees)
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


WRIST_PITCH_JOINT_INDEX = 3
WRIST_STRAIGHTEN_SECONDS = 1.5


def with_waiting_pose(
    args: Args, park_joint_positions: np.ndarray, trajectory: PlannedTrajectory
) -> PlannedTrajectory:
    """The simulation's trajectory: it starts in the waiting pose (wrist bent back) and straightens the wrist before the
    handover, as the real arm does. Unchanged when the task has no wrist tilt."""
    if args.task.park_wrist_tilt_deg == 0.0:
        return trajectory
    park_row = np.append(park_joint_positions, args.task.open_gripper)
    waiting_row = park_row.copy()
    waiting_row[WRIST_PITCH_JOINT_INDEX] += np.radians(args.task.park_wrist_tilt_deg)
    sample_count = max(int(WRIST_STRAIGHTEN_SECONDS / trajectory.timestep_seconds), 2)
    progress = smooth_progress(np.linspace(0.0, 1.0, sample_count))[:, None]
    straighten = waiting_row + progress * (park_row - waiting_row)
    return PlannedTrajectory(
        np.concatenate([straighten, trajectory.joint_positions]),
        ["wrist_straighten"] * sample_count + trajectory.labels,
        trajectory.timestep_seconds,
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
        if args.roi is not None:
            try:
                RegionOfInterest(parse_roi(args.roi), args.roi_min_overlap)
            except ValueError as error:
                raise SystemExit(str(error)) from None
        print("starting the person detector in its own process ...", flush=True)
        return PersonTriggerProcess(
            source=source,
            detector=args.detector,
            min_box_height_fraction=args.min_person_height_fraction,
            yolo_model=args.yolo_model,
            yolo_confidence=args.yolo_confidence,
            yolo_device=args.yolo_device,
            preview=args.preview,
            frame_size=gopro.frame_size if gopro is not None else DEFAULT_FRAME_SIZE,
            roi=args.roi,
            roi_min_overlap=args.roi_min_overlap,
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
) -> bool:
    """The handover on the real arm, through the same layer as the two-arm scenarios (``open_robots``): the stall guard
    stops a blocked joint, and whatever ends the run, the arm descends to home with the gripper as it is before its
    torque goes. True if every handover completed."""
    hardware = args.hardware
    channel = resolve_channels(hardware, 1)[0]
    park_command = np.append(park_joint_positions, args.task.open_gripper)
    wrist_ramp_seconds = WRIST_STRAIGHTEN_SECONDS * hardware.playback_slowdown
    waiting_command = park_command.copy()
    waiting_command[WRIST_PITCH_JOINT_INDEX] += np.radians(args.task.park_wrist_tilt_deg)
    completed = True
    try:
        with open_robots(hardware, gripper, arm_count=1) as [robot]:
            try:
                ramp_to(robot, waiting_command, seconds=PARK_RAMP_SECONDS)
                input(
                    f"The arm is at its look pose on {channel}. Clear the workspace, hand on the power switch. "
                    "Press Enter to start (Ctrl-C stops and lowers it): "
                )
                while True:
                    if trigger is not None and not trigger.wait():  # type: ignore[attr-defined]
                        break
                    print("person detected -> handover")
                    ramp_to(robot, park_command, seconds=wrist_ramp_seconds)
                    play_together(
                        [robot],
                        [trajectory.joint_positions],
                        trajectory.timestep_seconds,
                        hardware.playback_slowdown,
                        stall_lag_radians=hardware.stall_lag_radians,
                        stall_ticks=hardware.stall_ticks,
                    )
                    if args.once or trigger is None:  # no trigger to wait on: one handover, like the other scenarios
                        break
                    ramp_to(robot, waiting_command, seconds=wrist_ramp_seconds)
                    time.sleep(args.cooldown_seconds)
                    if hasattr(trigger, "wait_clear"):
                        trigger.wait_clear()  # type: ignore[union-attr]
            except ArmStalled as stall:
                print(f"FAIL: {stall}; stopping and lowering the arm")
                completed = False
            except KeyboardInterrupt:
                print("interrupted; lowering the arm")
    finally:
        _close_trigger(trigger)
    return completed


def _serve(
    args: Args,
    gripper: GripperType,
    simulation: HandoverPhysics,
    park_joint_positions: np.ndarray,
    trajectory: PlannedTrajectory,
    simulated_trajectory: PlannedTrajectory,
    gopro: Optional[GoProStream] = None,
) -> None:
    trigger = _build_trigger(args, gopro)
    if not args.hardware.enabled:
        try:
            raise SystemExit(0 if run_physics_loop(args, simulation, simulated_trajectory, trigger) else 1)
        finally:
            _close_trigger(trigger)
    raise SystemExit(0 if _run_on_robot(args, gripper, park_joint_positions, trajectory, trigger) else 1)


def _print_plan_check(contact_monitor: ContactMonitor) -> None:
    def max_depth_mm(kind: str) -> float:
        return contact_monitor.stats[kind].max_depth * 1000

    print(
        f"plan check: self-collision {max_depth_mm('self'):.1f} mm, arm/table {max_depth_mm('arm_table'):.1f} mm, "
        f"fingertips/table {max_depth_mm('finger_table'):.1f} mm, "
        f"fingertips/gift (approach) {max_depth_mm('finger_gift'):.1f} mm, "
        + (
            f"arm/chair {max_depth_mm('arm_chair'):.1f} mm, fingertips/chair {max_depth_mm('finger_chair'):.1f} mm, "
            if "arm_chair" in contact_monitor.kinds
            else ""
        )
        + f"TCP-to-gift {contact_monitor.tcp_min * 1000:.0f} mm"
    )


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    logging.basicConfig(level=logging.WARNING)
    check_flag_combinations(args, arm_count=1)
    if args.roi is not None and args.trigger != "camera" and not args.gopro:
        raise SystemExit("--roi needs --trigger camera (or --gopro): it filters the camera's person detections")
    args = apply_scene(args)
    gripper = GripperType(args.gripper)
    planner, park_joint_positions, trajectory = plan_for_scene(args)
    if args.scene == "scene_1":
        print(
            f"gift at {np.round(pick_xyz(args.task), 3)} (bearing {args.task.pick_bearing_deg:.0f} deg), "
            f"drop at {np.round(np.array(args.task.drop_xyz), 3)}, parked at {np.round(park_xyz(args.task), 3)}"
        )
    _report(trajectory, planner)

    simulation = make_sim(args, planner)
    if args.scene != "scene_1":
        station = simulation.stations[0]
        print(
            f"arm base {np.round(station.base_position, 3)}, gift at {np.round(station.pick_xyz, 3)}, "
            f"drop at {np.round(station.drop_xyz, 3)} (world frame)"
        )
    simulated_trajectory = with_waiting_pose(args, park_joint_positions, trajectory)
    failures = simulation.check_plan(
        [simulated_trajectory.joint_positions],
        [simulated_trajectory.labels],
        simulated_trajectory.timestep_seconds,
        args.checks,
    )
    _print_plan_check(simulation.plan_contact_monitors[0])
    failures += check_plan_joint_limits(
        args,
        planner.xml_path,
        [simulated_trajectory.joint_positions],
        [simulated_trajectory.labels],
        [""],
        simulated_trajectory.timestep_seconds,
    )
    if failures:
        for failure in failures:
            print("  PLAN REJECTED:", failure)
        raise SystemExit(1)
    if args.dry_run:
        return
    if args.hardware.enabled:
        require_yam(args.arm_type)
        if args.trigger == "sim":
            raise SystemExit("--trigger sim is for the simulation; use enter, camera or now with --hardware.enabled")

    gopro = None
    try:
        if args.gopro:
            gopro = GoProStream(args.gopro_ip)
            print(f"starting the GoPro webcam stream at {gopro.ip_address} ...")
            gopro.start()
            args.trigger, args.camera_source = "camera", gopro.url
        _serve(args, gripper, simulation, park_joint_positions, trajectory, simulated_trajectory, gopro)
    finally:
        if gopro is not None:
            gopro.stop()
            print("GoPro stream stopped")


def run_piper(args: Annotated[PiperArgs, tyro.conf.arg(name="")]) -> None:
    run(args)
