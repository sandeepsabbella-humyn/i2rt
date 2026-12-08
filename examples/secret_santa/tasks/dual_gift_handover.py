"""Two arms side by side, each handing a gift to the person in front of it, at the same time.

The world frame sits on the table between the arms: +X toward the people, +Z up, the arm bases at ``y = +-spacing/2``.
Arm A (at +y) is the one the single-arm task plans for, picking from its right (bearing -90 degrees, toward the table
centre). Arm B (at -y) is its mirror image about the x-z plane: positions reflect, and its joint trajectory is arm A's
with the joints whose axes lie in that plane reversed (``ArmProfile.mirror_joint_signs``).

Each arm waits at its look pose and starts when *its own* wrist camera sees *its own* person.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Annotated, Callable, List, Literal, Optional, Tuple

import numpy as np
import tyro
from core.arm_profile import ArmProfile, get_arm_profile
from core.contact_checks import CheckConfig
from core.dual_hardware import HardwareOptions, require_yam, run_on_hardware
from core.physics import ControlConfig, HandoverPhysics, TrackingLog, summarize
from core.planning import PlannedTrajectory, PlannerConfig
from core.recording import (
    OVERVIEW_AZIMUTH_DEGREES,
    OVERVIEW_ELEVATION_DEGREES,
    VideoRecorder,
    point_overview_camera,
)
from core.report import print_physics_report
from core.station import ArmStation
from perception.sim_camera import SimCamera, SimPersonOracle, SimWaitForPerson, WristInset

from i2rt.robots.utils import GripperType
from tasks.gift_handover import (
    MIRROR_SIGNS_OF_POSITION,
    Args,
    TaskConfig,
    mirror_joint_positions,
    pick_xyz,
    piper_task_config,
    plan_handover,
    task_for_scene,
)
from tasks.layouts import CameraView, SceneLayout, camera_view, get_layout, require_yam_for_scene, scene_config_for

SETTLE_SECONDS = 1.0
VIEWER_SHUTDOWN_SECONDS = 0.5
OVERVIEW_LOOKAT = (0.25, 0.0, 0.05)
OVERVIEW_DISTANCE = 2.0
DEFAULT_VIEW = CameraView(OVERVIEW_LOOKAT, OVERVIEW_DISTANCE, OVERVIEW_AZIMUTH_DEGREES, OVERVIEW_ELEVATION_DEGREES)
ARM_LABELS = ("arm A", "arm B")
ARM_PREFIXES = ("", "b_")


@dataclass
class DualArgs:
    scene: Literal["scene_1", "scene_2"] = "scene_1"
    """Which scene to run in (see ``tasks/layouts.py``). ``scene_2`` takes its geometry from the layout and ignores
    ``--task.*``."""
    arm_type: Literal["yam", "piper"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Gripper of the YAM arms (the Piper has its own)."""
    base_spacing: Optional[float] = None
    """Distance between the two arm bases, metres. None: the scene's own (0.80 in scene_1, 0.66 in scene_2)."""
    dry_run: bool = False
    """Plan and check for collisions only."""
    viewer: bool = False
    """Watch the run live in a MuJoCo window, in real time."""
    video: Optional[str] = None
    """Also write a GIF of the run here (works headless)."""
    trigger: Literal["now", "sim"] = "now"
    """``now``: both arms start immediately. ``sim``: each arm's sim wrist camera watches its look pose until its
    own stand-in person appears."""
    person_arrival_seconds: Tuple[float, float] = (3.0, 3.0)
    """With --trigger sim: simulated seconds until the person in front of arm A and of arm B steps in. Negative =
    never."""
    wait_timeout_seconds: float = 30.0
    """With --trigger sim: an arm whose person has not appeared by then stays at its look pose."""
    task: TaskConfig = field(default_factory=TaskConfig)
    """Arm A's task, in its own frame (origin on its base, +X toward the person). Arm B mirrors it."""
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    hardware: HardwareOptions = field(default_factory=HardwareOptions)
    """Real arms (--hardware.enabled): both start together when you press Enter; the cameras are not used."""


@dataclass
class DualPiperArgs(DualArgs):
    arm_type: Literal["yam", "piper"] = "piper"
    task: TaskConfig = field(default_factory=piper_task_config)


@dataclass
class PlannedPair:
    stations: List[ArmStation]
    trajectories: List[PlannedTrajectory]


def resolve_scene(
    scene_name: str, arm_type: str, gripper: str, base_spacing: Optional[float], task: TaskConfig
) -> Tuple[SceneLayout, TaskConfig, float]:
    """The layout, arm A's task in its own frame, and the base spacing a handover-style run uses.

    ``scene_1`` keeps the ``--task`` given on the command line; ``scene_2`` takes its task from the layout."""
    require_yam_for_scene(scene_name, arm_type)
    layout = get_layout(scene_name, get_arm_profile(arm_type, GripperType(gripper)))
    spacing = base_spacing if base_spacing is not None else layout.handover_spacing
    if scene_name == "scene_1":
        return layout, task, spacing
    return layout, task_for_scene(layout, spacing / 2, layout.gift_offset_y), spacing


def plan_pair(args: DualArgs) -> PlannedPair:
    """Plan arm A once; arm B is its reflection."""
    layout, task, spacing = resolve_scene(args.scene, args.arm_type, args.gripper, args.base_spacing, args.task)
    planner, _, trajectory_a = plan_handover(
        Args(arm_type=args.arm_type, gripper=args.gripper, task=task, planner=args.planner)
    )
    profile = planner.profile
    trajectory_b = PlannedTrajectory(
        mirror_joint_positions(profile, trajectory_a.joint_positions),
        list(trajectory_a.labels),
        trajectory_a.timestep_seconds,
    )
    stations = make_stations(profile, task, spacing, layout.base_x)
    return PlannedPair(stations, [trajectory_a, trajectory_b])


def make_stations(profile: ArmProfile, task: TaskConfig, base_spacing: float, base_x: float = 0.0) -> List[ArmStation]:
    """Arm A at +y and arm B at -y, both ``base_x`` along x; B's gift and drop are the reflection of A's."""
    pick_in_base_frame = pick_xyz(task)
    drop_in_base_frame = np.array(task.drop_xyz)
    stations = []
    for index, base_y in enumerate((base_spacing / 2, -base_spacing / 2)):
        sign = MIRROR_SIGNS_OF_POSITION if index == 1 else np.ones(3)
        base_position = (base_x, base_y, 0.0)
        stations.append(
            ArmStation(
                profile,
                pick_xyz=pick_in_base_frame * sign + base_position,
                drop_xyz=drop_in_base_frame * sign + base_position,
                base_position=base_position,
                prefix=ARM_PREFIXES[index],
                label=ARM_LABELS[index],
            )
        )
    return stations


def make_simulation(
    stations: List[ArmStation], layout: SceneLayout, task: TaskConfig, base_spacing: float, control: ControlConfig
) -> HandoverPhysics:
    scene_config = scene_config_for(layout, base_spacing, task.table_z, task.gift_size, task.gift_mass)
    return HandoverPhysics(stations, scene_config, control=control)


def build_simulation(args: DualArgs, pair: PlannedPair) -> HandoverPhysics:
    layout, task, spacing = resolve_scene(args.scene, args.arm_type, args.gripper, args.base_spacing, args.task)
    return make_simulation(pair.stations, layout, task, spacing, args.control)


def _print_plan_check(simulation: HandoverPhysics) -> None:
    for station, contact_monitor in zip(simulation.stations, simulation.plan_contact_monitors, strict=True):
        depths_mm = {kind: contact_monitor.stats[kind].max_depth * 1000 for kind in contact_monitor.kinds}
        print(
            f"plan check {station.label}: "
            + ", ".join(f"{kind} {depth:.1f} mm" for kind, depth in depths_mm.items())
            + f", TCP-to-gift {contact_monitor.tcp_min * 1000:.0f} mm"
        )


def _make_person_gates(
    args: DualArgs, simulation: HandoverPhysics
) -> Tuple[List[SimCamera], List[SimPersonOracle], List[SimWaitForPerson]]:
    """For each arm: its wrist camera, a person detector that only counts the person in front of that arm, and the gate
    that opens once that person has been seen."""
    cameras: List[SimCamera] = []
    oracles: List[SimPersonOracle] = []
    gates: List[SimWaitForPerson] = []
    for index, station in enumerate(simulation.stations):
        camera = SimCamera(simulation, station.name("wrist_cam"))
        oracle = SimPersonOracle(camera, person_geom_prefix=station.name("person_"))
        cameras.append(camera)
        oracles.append(oracle)
        gates.append(SimWaitForPerson(simulation, oracle, args.person_arrival_seconds[index], station_index=index))
    return cameras, oracles, gates


def _report(simulation: HandoverPhysics, args: DualArgs, tracking_logs: List[Optional[TrackingLog]]) -> bool:
    every_arm_passed = True
    for station, tracking_log in zip(simulation.stations, tracking_logs, strict=True):
        print(f"\n######## {station.label} ########")
        if tracking_log is None:
            print("no person seen: stayed at the look pose (correct when nobody is there)")
            continue
        result = summarize(tracking_log, station.drop_xyz, simulation.scene_config, args.checks)
        print_physics_report(result, station.drop_xyz, args.control, station.profile)
        every_arm_passed = every_arm_passed and bool(result["passed"])
    return every_arm_passed


def run_physics(args: DualArgs, simulation: HandoverPhysics, pair: PlannedPair) -> bool:
    view = camera_view(get_layout(args.scene, simulation.profile), DEFAULT_VIEW)
    gates: List[Optional[Callable[[float], bool]]] = [None] * len(pair.stations)
    cameras: List[SimCamera] = []
    wrist_insets: List[Callable[[], np.ndarray]] = []
    simulation.set_person_visible(args.trigger != "sim")
    if args.trigger == "sim":
        cameras, oracles, person_gates = _make_person_gates(args, simulation)
        gates = list(person_gates)
        wrist_insets = [
            WristInset(camera, oracle, gate)
            for camera, oracle, gate in zip(cameras, oracles, person_gates, strict=True)
        ]
    video_recorder = None
    on_frame = None
    if args.video:
        video_recorder = VideoRecorder(
            simulation,
            simulation.profile.mount_body_name,
            shows_wrench=False,
            wrist_insets=wrist_insets,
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
            viewer=viewer,
            real_time=args.viewer,
            on_frame=on_frame,
            gates=gates,
            gate_timeout_seconds=args.wait_timeout_seconds,
        )
    except TimeoutError as timeout:
        print(f"{timeout}: neither arm started (correct when nobody is there)")
        return True
    finally:
        for camera in cameras:
            camera.close()
        if video_recorder is not None:
            video_recorder.close()
        if viewer is not None:
            viewer.close()
            time.sleep(VIEWER_SHUTDOWN_SECONDS)
    passed = _report(simulation, args, tracking_logs)
    if video_recorder is not None:
        video_recorder.write(args.video)
    return passed


def run(args: Annotated[DualArgs, tyro.conf.arg(name="")]) -> None:
    logging.basicConfig(level=logging.WARNING)
    GripperType(args.gripper)
    pair = plan_pair(args)
    for station, trajectory in zip(pair.stations, pair.trajectories, strict=True):
        print(
            f"{station.label}: base {np.round(station.base_position, 2)}, gift at {np.round(station.pick_xyz, 3)}, "
            f"drop at {np.round(station.drop_xyz, 3)}; {len(trajectory.joint_positions)} samples"
        )
    simulation = build_simulation(args, pair)
    failures = simulation.check_plan(
        [trajectory.joint_positions for trajectory in pair.trajectories],
        [trajectory.labels for trajectory in pair.trajectories],
        pair.trajectories[0].timestep_seconds,
        args.checks,
    )
    _print_plan_check(simulation)
    if failures:
        for failure in failures:
            print("  PLAN REJECTED:", failure)
        raise SystemExit(1)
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


def run_piper(args: Annotated[DualPiperArgs, tyro.conf.arg(name="")]) -> None:
    run(args)
