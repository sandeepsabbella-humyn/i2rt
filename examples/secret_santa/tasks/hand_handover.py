"""Hand a gift to a person's open hand: the Jetson's side of the PC + Jetson handover (one arm).

The loop, each step waiting on the PC's perception over the link (``link/``):

1. **Look**: the arm waits at the look pose, wrist bent back so the camera sees the room, until a person has stood in the
   region of interest for ``--person-confirm-seconds``.
2. **Find the gifts**: it goes to the observe pose above the gift region and asks where the gifts are.
3. **Pick** the nearest gift it can reach (each pick is planned now and checked against the joint limits before it
   plays), and carry it back to the look pose.
4. **Check the person** is still there. If they have gone for ``--person-return-seconds``, put the gift back.
5. **Find the hand**: go to the watch pose above the handover zone and sweep sideways, so the PC can triangulate the
   palm, until it reports a flat, open hand whose distance it has measured.
6. **Follow the hand** (``core/hand_follow.py``) with the gift held level above the palm, and open the gripper once
   the hand has been still for ``--follow.still-seconds-to-release``. A hand lost for ``--follow.give-up-after-seconds``
   ends the follow: the arm backs away and puts the gift back.
7. Back away, return to the look pose, and wait until the region is clear before the next person.

The Jetson owns every safety decision: perception older than ``--link.perception-max-age-seconds`` counts as nothing
seen. Without ``--hardware.enabled`` the arm is a kinematic simulated robot and ``--perception scripted`` stands in for
the PC (``link/scripted_perception.py``) over a real localhost link. A real arm needs ``--hardware.enabled
--perception pc`` and the PC running the perception service.

Positions are metres in the arm base frame, which in ``scene_1`` sits on the table top (table_z = 0).
"""

import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Callable, List, Literal, Optional, Tuple

import numpy as np
import tyro
from core.arm_profile import get_arm_profile
from core.constants import ARM_DOFS
from core.dual_hardware import ArmStalled, open_robots, play_together, require_yam
from core.execution import ramp_to
from core.hand_follow import FollowConfig, FollowStatus, HandFollower
from core.joint_limits import model_joint_limits, rig_joint_limits
from core.planning import IKPlanner, PlannedTrajectory, Waypoint
from link.arm_server import ArmLinkServer, CommandInbox, PerceptionInbox, StateBoard
from link.perception_client import JetsonLink
from link.protocol import SIDE_PORTS, GiftSighting, HandSighting, PerceptionMessage, Phase, Side
from link.run_control import RunControl, RunStopped
from link.scripted_perception import PerceptionScript, ScriptedPerception
from perception.camera_model import WristCamera, WristCameraCalibration
from scipy.spatial.transform import Rotation

from i2rt.robots.robot import Robot
from i2rt.robots.utils import GripperType
from tasks.common_args import CommonArgs, check_flag_combinations, check_plan_joint_limits
from tasks.gift_handover import (
    PARK_RAMP_SECONDS,
    WRIST_PITCH_JOINT_INDEX,
    TaskConfig,
    build_observe_waypoints,
    park_rotation,
    park_xyz,
    pick_xyz,
    top_down_rotation,
    top_down_seed,
)

UP = np.array([0.0, 0.0, 1.0])
GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION = 0.4
"""``grasp_site`` closes 0.4 of the gift's height above its bottom (``pick_xyz``), so the gift hangs that far below."""
WRIST_RAMP_SECONDS = 1.5
FIRST_LOOK_SECONDS = 2.0
"""The pause at the first observe pose, long enough for the PC to see the table there with the camera still."""
REACH_TOLERANCE_METRES = 0.002
"""Before the grasp, the measured tool centre must come within this of the planned one (see ``_settle_onto``)."""
REACH_CORRECTION_STEPS = 5
REACH_SETTLE_SECONDS = 0.5
"""How long each correction takes to ramp, and then to settle, before the joints are read again."""
REACH_MAX_CORRECTION_RADIANS = np.radians(6.0)
"""The most a correction may add to any joint's command: a steady lag is a degree or two, more is something else."""
RETREAT_OFFSET = np.array([-0.08, 0.0, 0.02])
"""After the release (or a lost hand) the gripper backs 8 cm toward the arm and 2 cm up, away from the hand."""
MINIMUM_JERK_PEAK_TO_AVERAGE_SPEED = 1.875
"""A planned move follows the minimum-jerk curve, whose peak speed is 1.875 times its average."""
GIFT_SIZE_METRES = (0.08, 0.08, 0.07)
"""The demo's gift: a kraft-wrapped box with a ribbon. The linear_4310's pads open to 94 mm, 7 mm spare a side."""


def default_follow_config() -> FollowConfig:
    """A zone in front of the arm where the YAM can hold the gift level (top-down): measured on the model, that grip
    reaches x <= 0.28 m up to z = 0.20 m and x <= 0.36 m up to z = 0.17 m. The zone is narrow and high so the gift can
    be held well above the palm while the arm follows it. The person's hand has to come this close to the arm's base,
    so place the arm at the table's edge facing the person."""
    return FollowConfig(zone_min=(0.26, -0.12, 0.09), zone_max=(0.32, 0.12, 0.18))


OUTER_PICK_BEARING_DEG = -70.0
"""The right arm picks from its outer side, away from the Jetson between the arms; the left arm mirrors it to +70.
Straight out (+-90) would put the left arm's joint 1 past this rig's +85 deg limit."""


def hand_handover_task() -> TaskConfig:
    return replace(TaskConfig(), gift_size=GIFT_SIZE_METRES, pick_bearing_deg=OUTER_PICK_BEARING_DEG)


def mirror_y_range(low: Tuple[float, float, float], high: Tuple[float, float, float]) -> tuple:
    """A box's corners reflected about the x-z plane (y -> -y), still as (lower, upper)."""
    return (low[0], -high[1], low[2]), (high[0], -low[1], high[2])


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # looked up at call time, so a test that replaces time.sleep reaches this too


@dataclass
class LinkOptions:
    port: Optional[int] = None
    """TCP port the Jetson serves the link on. None: the side's (left 11480, right 11481)."""
    perception_max_age_seconds: float = 0.3
    """Perception about a frame older than this counts as nothing seen (except while following, which uses
    --follow.stale-after-seconds)."""


@dataclass
class Args(CommonArgs):
    task: TaskConfig = field(default_factory=hand_handover_task)
    """The look pose, the table, the observe pose and the gripper (shared with gift-handover)."""
    follow: FollowConfig = field(default_factory=default_follow_config)
    link: LinkOptions = field(default_factory=LinkOptions)
    side: Side = "right"
    """Which arm of the pair this is: ``right`` (at -y, the default for one arm) or ``left``. Every position flag is
    given for the right arm; the left mirrors it (see ``for_side``)."""
    calibration: Optional[Path] = None
    """The wrist camera's ``wrist_camera.yml`` (the PC's perception service reads the same file). The arm waits with
    its wrist bent back just far enough that this camera looks level, straight ahead; needed with ``--perception pc``.
    An explicit ``--task.park-wrist-tilt-deg`` overrides the computed tilt."""
    perception: Literal["scripted", "pc"] = "scripted"
    """Where perception comes from: ``scripted`` (a stand-in for the PC, for the simulation and rehearsals with
    --hardware.sim-robots) or ``pc`` (the PC's perception service, over the Ethernet link)."""
    person_confirm_seconds: float = 0.5
    """A person must stand in the region of interest this long before the arm moves."""
    person_return_seconds: float = 10.0
    """With the gift picked, how long to wait for the person to be back in view before putting it back."""
    find_gifts_timeout_seconds: float = 5.0
    find_hand_timeout_seconds: float = 20.0
    settle_seconds: float = 0.5
    """After arriving at a pose, ignore frames this long (the camera is still shaking)."""
    follow_gap_metres: float = 0.10
    """Gap between the gift's bottom and the palm while following, metres. A held gift hides the palm from the wrist
    camera when it is close, so the arm follows from this high and lowers the gift only once the hand is still."""
    hand_hover_clearance: float = 0.03
    """Gap between the gift's bottom and the palm when the gripper opens, metres. The gift drops this far."""
    place_speed: float = 0.05
    """Fastest the gift moves while it is lowered onto the still palm, m/s (the camera cannot see it then)."""
    place_max_palm_spread_metres: float = 0.015
    """The palm positions seen while the hand was still must lie within this of their mean, or the gift is not
    lowered."""
    sweep_metres: float = 0.10
    """Sideways sweep at the watch pose, so the PC sees the palm from two camera positions."""
    clear_seconds: float = 2.0
    """Before the next person, the region of interest must be empty this long."""
    cooldown_seconds: float = 3.0
    once: bool = False
    """One handover, then stop."""
    observe_baseline_metres: float = 0.10
    """With --calibration, the gifts are seen from two camera-down poses this far apart (the second toward the arm's
    base), so the PC can measure each gift's height; 0 for one look, with the height taken from the PC's
    --gifts.gift-height."""
    observe_view_metres: float = 0.30
    """With --calibration, the observe pose puts the wrist camera straight above the pick spot, looking down, just high
    enough that a square this wide around the spot is wholly in view (and the fingertips are --task.observe-height
    above the table). Keep the PC's pick region (``--gifts.pick-region-*``) inside it. Without --calibration the
    gripper points straight down over the spot, as in gift-handover."""
    start_from: Optional[Literal["auto", "enter", "ui"]] = None
    """What starts the first handover: ``auto`` at once, ``enter`` Enter on this terminal or Start in the PC's browser
    UI, ``ui`` only the UI (``two-arm-handover`` asks Enter once for both arms). Default: ``auto`` in the simulation,
    ``enter`` with --hardware.enabled."""
    skip_person_wait: bool = False
    """Go to the observe pose at once instead of waiting for a person (a rehearsal aid; the person is still required
    later, when the arm has the gift and checks they are there)."""


def for_side(args: Args) -> Args:
    """The flags as this arm uses them. Positions and bearings are given for the right arm (at -y of the pair); the
    left arm is its mirror image about its own x-z plane, so it picks from +70 deg and its zone reflects in y."""
    port = args.link.port if args.link.port is not None else SIDE_PORTS[args.side]
    args = replace(args, link=replace(args.link, port=port))
    if args.side == "right":
        return args
    task = replace(
        args.task,
        pick_bearing_deg=-args.task.pick_bearing_deg,
        park_bearing_deg=-args.task.park_bearing_deg,
        pick_yaw_deg=-args.task.pick_yaw_deg,
        drop_yaw_deg=-args.task.drop_yaw_deg,
    )
    zone_min, zone_max = mirror_y_range(args.follow.zone_min, args.follow.zone_max)
    return replace(args, task=task, follow=replace(args.follow, zone_min=zone_min, zone_max=zone_max))


@dataclass
class FixedPlans:
    """Everything planned once at startup."""

    planner: IKPlanner
    park_joint_positions: np.ndarray
    to_observe: PlannedTrajectory
    to_watch: PlannedTrajectory
    sweep: PlannedTrajectory
    waiting_joint_positions: np.ndarray
    """The look pose with the wrist bent back so the camera looks ahead: where the arm starts and waits."""
    place_planner: IKPlanner
    """Plans the blind descent onto the palm, at ``--place-speed`` at most."""

    @property
    def observe_joint_positions(self) -> np.ndarray:
        return self.to_observe.joint_positions[-1, :6]

    @property
    def watch_joint_positions(self) -> np.ndarray:
        return self.to_watch.joint_positions[-1, :6]


def _with_gripper(trajectory: PlannedTrajectory, gripper: float) -> PlannedTrajectory:
    joint_positions = trajectory.joint_positions.copy()
    joint_positions[:, 6] = gripper
    return replace(trajectory, joint_positions=joint_positions)


def _reversed(trajectory: PlannedTrajectory) -> PlannedTrajectory:
    """The same path backwards: the same poses, so the same checks hold."""
    return PlannedTrajectory(
        trajectory.joint_positions[::-1].copy(), trajectory.labels[::-1], trajectory.timestep_seconds
    )


def _grasp_yaw_radians(gift: GiftSighting) -> float:
    """The gift's yaw, or the yaw 180 degrees from it (the same grasp on a box), whichever turns the wrist least. At yaw 0
    the jaws close across world -Y with joint6 near 0 for an arm facing +X, so for an arm turned to the gift's bearing
    the wrist is at rest when the yaw equals that bearing."""
    bearing = math.atan2(gift.position[1], gift.position[0])
    wrist_turn = (gift.yaw_radians - bearing + math.pi / 2) % math.pi - math.pi / 2
    return bearing + wrist_turn


def watch_xyz(follow: FollowConfig) -> np.ndarray:
    """Above the handover zone's centre, at its top: the gripper starts looking for the hand from here."""
    return np.array(
        [
            (follow.zone_min[0] + follow.zone_max[0]) / 2,
            (follow.zone_min[1] + follow.zone_max[1]) / 2,
            follow.zone_max[2],
        ]
    )


def _seed_towards(profile_tail: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    return np.concatenate([[np.arctan2(xyz[1], xyz[0])], profile_tail])


def level_camera_wrist_tilt(planner: IKPlanner, park_joint_positions: np.ndarray, camera_in_tool: np.ndarray) -> float:
    """How far (radians) to bend the wrist back from the look pose so the camera's optical axis is horizontal.

    Found on the arm's own kinematics, so it follows the camera's real mounting: a camera that looks 72 degrees off the
    approach axis needs more tilt than one that looks 59."""
    tilts = np.radians(np.arange(0.0, 120.5, 0.5))

    def optical_axis_height(tilt: float) -> float:
        joint_positions = park_joint_positions.copy()
        joint_positions[WRIST_PITCH_JOINT_INDEX] += tilt
        return float((planner.fk(joint_positions) @ camera_in_tool)[2, 2])

    heights = np.array([optical_axis_height(tilt) for tilt in tilts])
    rising = np.flatnonzero((heights[:-1] < 0.0) & (heights[1:] >= 0.0))
    if len(rising) == 0:
        raise SystemExit("no wrist tilt up to 120 degrees makes the camera look level: check the calibration file")
    index = rising[0]
    fraction = -heights[index] / (heights[index + 1] - heights[index])
    return float(tilts[index] + fraction * (tilts[index + 1] - tilts[index]))


CAMERA_DOWN_TURNS_DEGREES = np.arange(0.0, 360.0, 30.0)
"""Turns about the vertical tried for a camera that looks straight down; the arm reaches only some of them."""
CAMERA_DOWN_MAX_HEIGHT_METRES = 0.60
CAMERA_DOWN_HEIGHT_STEP_METRES = 0.01


def _wrist_seeds(joint_positions: np.ndarray) -> List[np.ndarray]:
    """IK seeds around ``joint_positions`` with the wrist bent each way, for poses far from it in orientation."""
    seeds = [joint_positions]
    for wrist_pitch in (-0.8, 0.8):
        for wrist_yaw in (-1.0, 1.0):
            seeds.append(joint_positions + np.array([0.0, 0.0, 0.0, wrist_pitch, wrist_yaw, 0.0]))
    return seeds


def camera_down_observe_joints(
    planner: IKPlanner,
    task: TaskConfig,
    camera: WristCamera,
    top_down_joint_positions: np.ndarray,
    view_metres: float,
    joint_limits: np.ndarray,
    camera_offset_xy: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """The observe pose with the wrist camera, not the gripper, looking straight down at the pick spot (or, with
    ``camera_offset_xy``, at a point that far from it, still with the square around the spot in view).

    The camera is above the spot, as low as two rules allow: the fingertips stay ``observe_height`` above the table
    (clear of the gifts), and a square ``view_metres`` wide around the spot is wholly in the image. The camera's turn
    about the vertical is whichever the arm reaches inside ``joint_limits`` ((6, 2) radians: the rig's, so a re-zeroed
    joint 1 is respected); ``top_down_joint_positions`` (the top-down observe pose) seeds the search."""
    spot = pick_xyz(task)
    half = view_metres / 2
    square = np.array(
        [
            [spot[0] + along_x, spot[1] + along_y, task.table_z]
            for along_x in np.linspace(-half, half, 5)
            for along_y in np.linspace(-half, half, 5)
        ]
    )
    image_width, image_height = camera.calibration.image_width, camera.calibration.image_height
    camera_in_tool = camera.camera_in_tool
    tool_in_camera = np.linalg.inv(camera_in_tool)
    top_down_camera_rotation = (planner.fk(top_down_joint_positions) @ camera_in_tool)[:3, :3]
    straighten, _ = Rotation.align_vectors([[0.0, 0.0, -1.0]], [top_down_camera_rotation[:, 2]])
    looking_down = straighten.as_matrix() @ top_down_camera_rotation
    seeds = _wrist_seeds(top_down_joint_positions)
    for height in np.arange(task.observe_height, CAMERA_DOWN_MAX_HEIGHT_METRES + 1e-9, CAMERA_DOWN_HEIGHT_STEP_METRES):
        for turn in CAMERA_DOWN_TURNS_DEGREES:
            camera_pose = np.eye(4)
            camera_pose[:3, :3] = Rotation.from_euler("z", turn, degrees=True).as_matrix() @ looking_down
            camera_pose[:3, 3] = [spot[0] + camera_offset_xy[0], spot[1] + camera_offset_xy[1], task.table_z + height]
            tool_pose = camera_pose @ tool_in_camera
            if tool_pose[2, 3] < task.table_z + task.observe_height:
                continue
            pixels = camera.project(square, tool_pose)
            in_view = (
                ~np.isnan(pixels).any(axis=1)
                & (pixels[:, 0] >= 0)
                & (pixels[:, 0] < image_width)
                & (pixels[:, 1] >= 0)
                & (pixels[:, 1] < image_height)
            )
            if not in_view.all():
                continue
            for seed in seeds:
                joint_positions = planner.solve(tool_pose[:3, 3], tool_pose[:3, :3], seed)
                if joint_positions is not None and np.all(
                    (joint_positions >= joint_limits[:, 0]) & (joint_positions <= joint_limits[:, 1])
                ):
                    return joint_positions
    raise SystemExit(
        f"no reachable pose puts the wrist camera straight above the pick spot {np.round(spot[:2], 3).tolist()} with a "
        f"{view_metres:.2f} m square in view and the fingertips {task.observe_height:.2f} m above the table, inside the "
        "joint limits (--hardware.joint1-range-deg for joint 1)"
    )


def plan_fixed(args: Args) -> FixedPlans:
    """Plan the paths that never change, check them and the handover zone, and refuse to start if anything fails."""
    task, follow = args.task, args.follow
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    planner = IKPlanner(profile, args.planner)
    floor_z = task.table_z + task.table_clearance
    park_joint_positions = planner.solve(park_xyz(task), park_rotation(task), profile.park_seed)
    if park_joint_positions is None:
        raise SystemExit(f"the look pose {np.round(park_xyz(task), 3)} is unreachable")
    park_pose = planner.fk(park_joint_positions)
    waiting_joint_positions = park_joint_positions.copy()
    waiting_joint_positions[WRIST_PITCH_JOINT_INDEX] += np.radians(task.park_wrist_tilt_deg)
    if args.calibration is not None and task.park_wrist_tilt_deg == 0.0:
        camera_in_tool = np.asarray(WristCameraCalibration.load(args.calibration).camera_in_tool)
        waiting_joint_positions[WRIST_PITCH_JOINT_INDEX] += level_camera_wrist_tilt(
            planner, park_joint_positions, camera_in_tool
        )
    hold, level = task.grasp_gripper, top_down_rotation(0.0)
    watch = watch_xyz(follow)
    observe_waypoints = build_observe_waypoints(task, profile, park_pose)
    if args.calibration is not None:
        top_down = planner.solve(
            observe_waypoints[-1].position, observe_waypoints[-1].rotation, top_down_seed(task, profile)
        )
        if top_down is None:
            raise SystemExit(f"the observe pose {np.round(observe_waypoints[-1].position, 3)} is unreachable")
        camera = WristCamera(WristCameraCalibration.load(args.calibration))
        joint_limits = rig_joint_limits(model_joint_limits(planner.xml_path), args.hardware.joint1_range_deg)
        observe_joints = camera_down_observe_joints(
            planner, task, camera, top_down, args.observe_view_metres, joint_limits
        )
        observe_pose = planner.fk(observe_joints)
        observe_waypoints[-1] = Waypoint(
            "observe", observe_pose[:3, 3], observe_pose[:3, :3], task.open_gripper, joint_space=True,
            joint_positions=observe_joints,
        )  # fmt: skip
        if args.observe_baseline_metres > 0.0:
            spot_xy = pick_xyz(task)[:2]
            toward_base = -spot_xy / np.linalg.norm(spot_xy)
            second_joints = camera_down_observe_joints(
                planner, task, camera, observe_joints, args.observe_view_metres, joint_limits,
                camera_offset_xy=tuple(args.observe_baseline_metres * toward_base),
            )  # fmt: skip
            second_pose = planner.fk(second_joints)
            observe_waypoints[-1].dwell_seconds = FIRST_LOOK_SECONDS
            observe_waypoints.append(
                Waypoint(
                    "second_look", second_pose[:3, 3], second_pose[:3, :3], task.open_gripper, joint_space=True,
                    joint_positions=second_joints,
                )
            )  # fmt: skip
    try:
        to_observe = planner.plan(observe_waypoints, park_joint_positions, floor_z)
        to_watch = planner.plan(
            [
                Waypoint("look", park_pose[:3, 3], park_pose[:3, :3], hold),
                Waypoint(
                    "watch",
                    watch,
                    level,
                    hold,
                    joint_space=True,
                    ik_seed=_seed_towards(profile.top_down_seed_tail, watch),
                ),
            ],
            np.append(park_joint_positions, hold),
            floor_z,
        )
        sideways = np.array([0.0, args.sweep_metres / 2, 0.0])
        sweep = planner.plan(
            [
                Waypoint("watch", watch, level, hold),
                Waypoint("sweep_left", watch + sideways, level, hold),
                Waypoint("sweep_right", watch - sideways, level, hold),
                Waypoint("watch_again", watch, level, hold),
            ],
            to_watch.joint_positions[-1],
            floor_z,
        )
    except ValueError as error:
        raise SystemExit(f"cannot plan the fixed paths: {error}") from None
    to_watch, sweep = _with_gripper(to_watch, hold), _with_gripper(sweep, hold)
    failures = check_plan_joint_limits(
        args,
        planner.xml_path,
        [
            to_observe.joint_positions,
            to_watch.joint_positions,
            sweep.joint_positions,
            waiting_joint_positions[None, :],
        ],
        [to_observe.labels, to_watch.labels, sweep.labels, ["waiting"]],
        ["to observe: ", "to watch: ", "sweep: ", "waiting pose: "],
        to_observe.timestep_seconds,
    )
    failures += _unreachable_zone_corners(planner, follow, to_watch.joint_positions[-1, :6], level)
    if follow.zone_min[2] < floor_z:
        failures.append(
            f"the handover zone's floor {follow.zone_min[2]:.3f} m is below the table floor {floor_z:.3f} m"
        )
    if failures:
        for failure in failures:
            print("  PLAN REJECTED:", failure)
        raise SystemExit(1)
    place_planner = IKPlanner(
        profile, replace(args.planner, lin_speed=args.place_speed / MINIMUM_JERK_PEAK_TO_AVERAGE_SPEED)
    )
    return FixedPlans(
        planner, park_joint_positions, to_observe, to_watch, sweep, waiting_joint_positions, place_planner
    )


def _unreachable_zone_corners(
    planner: IKPlanner, follow: FollowConfig, seed: np.ndarray, rotation: np.ndarray
) -> List[str]:
    failures = []
    for x in (follow.zone_min[0], follow.zone_max[0]):
        for y in (follow.zone_min[1], follow.zone_max[1]):
            for z in (follow.zone_min[2], follow.zone_max[2]):
                if planner.solve(np.array([x, y, z]), rotation, seed) is None:
                    failures.append(
                        f"the handover zone's corner ({x:.2f}, {y:.2f}, {z:.2f}) is out of reach with the gift level"
                    )
    return failures


class HandHandover:
    """The state machine. ``clock`` and ``sleep`` are injectable so tests can drive it."""

    def __init__(
        self,
        args: Args,
        plans: FixedPlans,
        robot: Robot,
        inbox: PerceptionInbox,
        board: StateBoard,
        clock: Callable[[], float] = time.monotonic,
        sleep: Optional[Callable[[float], None]] = None,
        control: Optional[RunControl] = None,
    ) -> None:
        self.args, self.plans, self.robot, self.inbox, self.board = args, plans, robot, inbox, board
        self._clock = clock
        self._sleep = sleep or _sleep
        self.control = control or RunControl(running=True, sleep=self._sleep)
        task = args.task
        self._open, self._hold = task.open_gripper, task.grasp_gripper
        self._park = plans.park_joint_positions
        self._rig_limits = rig_joint_limits(model_joint_limits(plans.planner.xml_path), args.hardware.joint1_range_deg)
        self.phases_visited: List[Phase] = []

    # --- motion -------------------------------------------------------------------------------------------------
    def _play(self, trajectory: PlannedTrajectory) -> None:
        hardware = self.args.hardware
        play_together(
            [self.robot],
            [trajectory.joint_positions],
            trajectory.timestep_seconds,
            hardware.playback_slowdown,
            stall_lag_radians=hardware.stall_lag_radians,
            stall_ticks=hardware.stall_ticks,
            checkpoint=self.control.checkpoint,
        )

    def _settle_onto(self, target: np.ndarray, correction: np.ndarray, label: str) -> np.ndarray:
        """Bring the measured tool centre within ``REACH_TOLERANCE_METRES`` of where ``target`` (arm + gripper row)
        puts it. A PD arm stops short of its command where gravity compensation and friction leave a torque
        unbalanced (on the rig ~15 mm low at the observe pose), so each step adds the measured joint lag back onto the
        command. Returns the arm's correction, to carry on with; ``correction`` is where to start from."""
        planner = self.plans.planner
        wanted = planner.fk(target[:ARM_DOFS])[:3, 3]
        lower, upper = self._rig_limits[:, 0], self._rig_limits[:, 1]
        for step in range(REACH_CORRECTION_STEPS + 1):
            self._sleep(REACH_SETTLE_SECONDS)
            measured = np.asarray(self.robot.get_joint_pos(), float)[:ARM_DOFS]
            error_metres = float(np.linalg.norm(planner.fk(measured)[:3, 3] - wanted))
            if error_metres <= REACH_TOLERANCE_METRES:
                if step:
                    print(f"  {label}: within {error_metres * 1000:.1f} mm after {step} correction(s)", flush=True)
                return correction
            if step == REACH_CORRECTION_STEPS:
                break
            correction = np.clip(
                correction + target[:ARM_DOFS] - measured,
                -REACH_MAX_CORRECTION_RADIANS,
                REACH_MAX_CORRECTION_RADIANS,
            )
            command = target.copy()
            command[:ARM_DOFS] = np.clip(target[:ARM_DOFS] + correction, lower, upper)
            print(f"  {label}: {error_metres * 1000:.1f} mm off, correcting", flush=True)
            ramp_to(self.robot, command, REACH_SETTLE_SECONDS, checkpoint=self.control.checkpoint)
        print(
            f"  {label}: still {error_metres * 1000:.1f} mm off after {REACH_CORRECTION_STEPS} corrections", flush=True
        )
        return correction

    def _corrected(self, rows: np.ndarray, correction: np.ndarray, timestep_seconds: float) -> PlannedTrajectory:
        shifted = rows.copy()
        shifted[:, :ARM_DOFS] = np.clip(
            rows[:, :ARM_DOFS] + correction, self._rig_limits[:, 0], self._rig_limits[:, 1]
        )
        return PlannedTrajectory(shifted, [""] * len(rows), timestep_seconds)

    def _play_pick(self, pick: PlannedTrajectory) -> None:
        """Play the pick, correcting the arm's steady lag above the gift and again where the jaws close on it."""
        labels = np.array(pick.labels)
        above_end = int(np.flatnonzero(labels == "above_pick")[-1]) + 1
        closing_start = int(np.flatnonzero(labels == "grasp:gripper")[0])
        rows = pick.joint_positions
        self._play(PlannedTrajectory(rows[:above_end], pick.labels[:above_end], pick.timestep_seconds))
        correction = self._settle_onto(rows[above_end - 1], np.zeros(ARM_DOFS), "above the gift")
        self._play(self._corrected(rows[above_end:closing_start], correction, pick.timestep_seconds))
        correction = self._settle_onto(rows[closing_start - 1], correction, "at the grasp")
        self._play(self._corrected(rows[closing_start:], correction, pick.timestep_seconds))

    def _to_waiting_pose(self, gripper: float) -> None:
        ramp_to(
            self.robot,
            np.append(self.plans.waiting_joint_positions, gripper),
            WRIST_RAMP_SECONDS,
            checkpoint=self.control.checkpoint,
        )

    def _straighten_wrist(self, gripper: float) -> None:
        ramp_to(self.robot, np.append(self._park, gripper), WRIST_RAMP_SECONDS, checkpoint=self.control.checkpoint)

    def _plan_checked(
        self, waypoints: List[Waypoint], start: np.ndarray, name: str, planner: Optional[IKPlanner] = None
    ) -> Optional[PlannedTrajectory]:
        """Plan now and check against the joint limits; None (with the reason printed) if either fails."""
        task = self.args.task
        try:
            trajectory = (planner or self.plans.planner).plan(waypoints, start, task.table_z + task.table_clearance)
        except ValueError as error:
            print(f"  cannot plan {name}: {error}")
            return None
        failures = check_plan_joint_limits(
            self.args, self.plans.planner.xml_path, [trajectory.joint_positions], [trajectory.labels], [f"{name}: "],
            trajectory.timestep_seconds,
        )  # fmt: skip
        for failure in failures:
            print(f"  refused {name}: {failure}")
        return None if failures else trajectory

    def plan_pick(self, gift: GiftSighting) -> Optional[PlannedTrajectory]:
        """observe pose -> above the gift -> grasp -> lift -> carry back to the look pose, holding it."""
        task, planner = self.args.task, self.plans.planner
        pick = self._grasp_point(gift)
        rotation = top_down_rotation(np.degrees(_grasp_yaw_radians(gift)))
        observe_pose = planner.fk(self.plans.observe_joint_positions)
        park_pose = planner.fk(self._park)
        waypoints = [
            Waypoint("observe", observe_pose[:3, 3], observe_pose[:3, :3], self._open),
            Waypoint("above_pick", pick + UP * task.approach_height, rotation, self._open, joint_space=True,
                     ik_seed=_seed_towards(planner.profile.top_down_seed_tail, pick)),
            Waypoint("grasp", pick, rotation, self._hold, task.dwell_seconds),
            Waypoint("lift", np.array([pick[0], pick[1], task.table_z + task.transit_height]), rotation, self._hold),
            Waypoint("carry_to_look", park_pose[:3, 3], park_pose[:3, :3], self._hold, joint_space=True,
                     joint_positions=self._park),
        ]  # fmt: skip
        return self._plan_checked(waypoints, np.append(self.plans.observe_joint_positions, self._open), "pick")

    def plan_put_back(self, gift: GiftSighting) -> Optional[PlannedTrajectory]:
        """look pose -> above the gift's spot -> set it down -> release -> back to the look pose."""
        task, planner = self.args.task, self.plans.planner
        pick = self._grasp_point(gift)
        rotation = top_down_rotation(np.degrees(_grasp_yaw_radians(gift)))
        park_pose = planner.fk(self._park)
        above = pick + UP * task.approach_height
        seed = _seed_towards(self.plans.planner.profile.top_down_seed_tail, pick)
        waypoints = [
            Waypoint("look", park_pose[:3, 3], park_pose[:3, :3], self._hold),
            Waypoint("above_spot", above, rotation, self._hold, joint_space=True, ik_seed=seed),
            Waypoint("set_down", pick, rotation, self._hold),
            Waypoint("release", pick, rotation, self._open, task.dwell_seconds),
            Waypoint("retreat", above, rotation, self._open),
            Waypoint("look_return", park_pose[:3, 3], park_pose[:3, :3], self._open, joint_space=True,
                     joint_positions=self._park),
        ]  # fmt: skip
        return self._plan_checked(waypoints, np.append(self._park, self._hold), "put back")

    def plan_retreat(self, joint_positions: np.ndarray, gripper: float) -> Optional[PlannedTrajectory]:
        """From over the hand: back away and up, then return to the look pose."""
        planner = self.plans.planner
        here, park_pose = planner.fk(joint_positions), planner.fk(self._park)
        waypoints = [
            Waypoint("over_hand", here[:3, 3], here[:3, :3], gripper),
            Waypoint("back_away", here[:3, 3] + RETREAT_OFFSET, here[:3, :3], gripper),
            Waypoint("look_return", park_pose[:3, 3], park_pose[:3, :3], gripper, joint_space=True,
                     joint_positions=self._park),
        ]  # fmt: skip
        return self._plan_checked(waypoints, np.append(joint_positions, gripper), "retreat")

    def plan_place(
        self, joint_positions: np.ndarray, palm: np.ndarray, gift: GiftSighting
    ) -> Optional[PlannedTrajectory]:
        """Straight down from the follow height onto the palm, slowly, then open the gripper there."""
        here = self.plans.planner.fk(joint_positions)
        place = palm + UP * self._gift_bottom_below_grasp(gift) + UP * self.args.hand_hover_clearance
        waypoints = [
            Waypoint("over_hand", here[:3, 3], here[:3, :3], self._hold),
            Waypoint("on_palm", place, here[:3, :3], self._hold),
            Waypoint("release", place, here[:3, :3], self._open, self.args.task.dwell_seconds),
        ]
        return self._plan_checked(waypoints, np.append(joint_positions, self._hold), "place", self.plans.place_planner)

    def _gift_bottom_below_grasp(self, gift: GiftSighting) -> float:
        return GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * (gift.position[2] - self.args.task.table_z)

    def _grasp_point(self, gift: GiftSighting) -> np.ndarray:
        gift_height = gift.position[2] - self.args.task.table_z
        return np.array([gift.position[0], gift.position[1], self.args.task.table_z + 0.4 * gift_height])

    # --- perception ---------------------------------------------------------------------------------------------
    def _set_phase(self, phase: Phase) -> None:
        self.board.set_phase(phase)
        if not self.phases_visited or self.phases_visited[-1] != phase:
            self.phases_visited.append(phase)

    def _latest(self, phase: Phase, newer_than: float, max_age: Optional[float] = None) -> Optional[PerceptionMessage]:
        message = self.inbox.latest(phase, self.args.link.perception_max_age_seconds if max_age is None else max_age)
        return message if message is not None and message.frame_time_jetson_seconds >= newer_than else None

    def _wait_for(
        self, phase: Phase, is_answer: Callable[[PerceptionMessage], bool], timeout_seconds: Optional[float]
    ) -> Optional[PerceptionMessage]:
        """The first fresh message for ``phase`` that answers, from frames taken after the settle time; None on
        timeout (None: wait forever)."""
        self._set_phase(phase)
        started = self._clock()
        newer_than = started + self.args.settle_seconds
        while timeout_seconds is None or self._clock() - started < timeout_seconds:
            message = self._latest(phase, newer_than)
            if message is not None and is_answer(message):
                return message
            self._sleep(0.02)
            self.control.checkpoint()
        return None

    def _person_stays(self, phase: Phase, timeout_seconds: Optional[float]) -> bool:
        """True once a person has been in the region continuously for ``--person-confirm-seconds``."""
        self._set_phase(phase)
        started = self._clock()
        present_since: Optional[float] = None
        while timeout_seconds is None or self._clock() - started < timeout_seconds:
            message = self._latest(phase, started)
            if message is not None and message.person_in_roi:
                present_since = present_since if present_since is not None else self._clock()
                if self._clock() - present_since >= self.args.person_confirm_seconds:
                    return True
            else:
                present_since = None
            self._sleep(0.02)
            self.control.checkpoint()
        return False

    def _wait_until_clear(self) -> None:
        self._set_phase(Phase.WAIT_FOR_PERSON)
        started = self._clock()
        clear_since: Optional[float] = None
        while True:
            message = self._latest(Phase.WAIT_FOR_PERSON, started)
            if message is not None and message.person_in_roi is False:
                clear_since = clear_since if clear_since is not None else self._clock()
                if self._clock() - clear_since >= self.args.clear_seconds:
                    return
            else:
                clear_since = None
            self._sleep(0.02)
            self.control.checkpoint()

    # --- the handover -------------------------------------------------------------------------------------------
    def handover_once(self) -> str:
        """One person, start to finish. Returns how it ended: delivered, no_gifts, unreachable, person_left, no_hand,
        hand_lost, or, when the still hand could not be placed on, no_palm_depth, hand_moved or unreachable_palm."""
        self._to_waiting_pose(self._open)
        if self.args.skip_person_wait:
            print("--skip-person-wait: not waiting for a person", flush=True)
        else:
            print("waiting for a person in the region of interest ...", flush=True)
            self._person_stays(Phase.WAIT_FOR_PERSON, timeout_seconds=None)
        print("person -> looking for gifts")
        self._straighten_wrist(self._open)
        self._set_phase(Phase.FIND_GIFTS)  # before the move: the PC needs the first of the two looks too
        self._play(self.plans.to_observe)

        answer = self._wait_for(
            Phase.FIND_GIFTS, lambda message: message.gifts is not None, self.args.find_gifts_timeout_seconds
        )
        gifts = answer.gifts if answer is not None and answer.gifts else []
        pick, gift = None, None
        for candidate in gifts:
            pick = self.plan_pick(candidate)
            if pick is not None:
                gift = candidate
                break
        if pick is None or gift is None:
            print("no gift found" if not gifts else "no gift is within reach")
            self._set_phase(Phase.IDLE)
            self._play(_reversed(self.plans.to_observe))
            return "no_gifts" if not gifts else "unreachable"
        print(f"picking the gift at {np.round(gift.position, 3).tolist()}")
        self._set_phase(Phase.IDLE)
        self._play_pick(pick)

        self._to_waiting_pose(self._hold)
        if not self._person_stays(Phase.CHECK_PERSON, self.args.person_return_seconds):
            print("the person has gone: putting the gift back")
            self._put_back(gift)
            return "person_left"
        print("person still here -> looking for their hand")
        self._straighten_wrist(self._hold)
        self._set_phase(Phase.FIND_HAND)
        self._play(self.plans.to_watch)
        self._play(self.plans.sweep)
        hand_message = self._wait_for(
            Phase.FIND_HAND,
            lambda message: (
                message.hand is not None
                and message.hand.is_flat_open
                and message.hand.depth_source != "assumed_palm_width"
            ),
            self.args.find_hand_timeout_seconds,
        )
        if hand_message is None:
            print("no open hand seen: putting the gift back")
            self._set_phase(Phase.IDLE)
            self._play(_reversed(self.plans.to_watch))
            self._put_back(gift)
            return "no_hand"

        print("open hand -> following it")
        status, joint_positions, still_palms = self._follow_hand(gift)
        self._set_phase(Phase.IDLE)  # the PC stops looking for the hand while the arm places and backs away
        outcome = "hand_lost"
        if status == FollowStatus.PLACE:
            outcome, joint_positions = self._place(joint_positions, still_palms, gift)
        gripper = self._open if outcome == "delivered" else self._hold
        retreat = self.plan_retreat(joint_positions, gripper)
        if retreat is not None:
            self._play(retreat)
        else:
            ramp_to(self.robot, np.append(self._park, gripper), PARK_RAMP_SECONDS, checkpoint=self.control.checkpoint)
        if outcome != "delivered":
            print(f"{outcome.replace('_', ' ')}: putting the gift back")
            self._put_back(gift)
            return outcome
        print("delivered")
        return "delivered"

    def _place(self, joint_positions: np.ndarray, still_palms: List[HandSighting], gift: GiftSighting) -> tuple:
        """Lower the gift onto the palm the camera saw while the hand was still. Returns (outcome, the arm's joints)."""
        if not still_palms or any(palm.depth_source == "assumed_palm_width" for palm in still_palms):
            print("  not lowering: the palm's distance was only guessed from an average palm width")
            return "no_palm_depth", joint_positions
        positions = np.array([palm.palm_position for palm in still_palms])
        palm = positions.mean(axis=0)
        spread = float(np.max(np.linalg.norm(positions - palm, axis=1)))
        if spread > self.args.place_max_palm_spread_metres:
            print(f"  not lowering: the palm moved {spread * 100:.1f} cm while it was meant to be still")
            return "hand_moved", joint_positions
        place = self.plan_place(joint_positions, palm, gift)
        if place is None:
            return "unreachable_palm", joint_positions
        print("hand still -> lowering the gift onto it")
        self._play(place)
        return "delivered", place.joint_positions[-1, :6].copy()

    def _put_back(self, gift: GiftSighting) -> None:
        self._set_phase(Phase.IDLE)
        self._straighten_wrist(self._hold)
        put_back = self.plan_put_back(gift)
        if put_back is None:
            raise RuntimeError("cannot plan putting the gift back where it was; lower the arm and take the gift")
        self._play(put_back)

    def _follow_hand(self, gift: GiftSighting) -> tuple:
        """Follow until the hand is still under the gift (PLACE) or lost. Returns the final status, the arm's joints
        then, and the hand sightings of the still window (for PLACE)."""
        args, task = self.args, self.args.task
        timestep_seconds = 1.0 / args.planner.control_hz
        start = np.asarray(self.robot.get_joint_pos(), float)[:6]
        follower = HandFollower(
            self.plans.planner, start, self._rig_limits, args.planner.max_joint_speed, timestep_seconds, args.follow,
            task.table_z + task.table_clearance,
        )  # fmt: skip
        hover = UP * (self._gift_bottom_below_grasp(gift) + args.follow_gap_metres)
        self._set_phase(Phase.FOLLOW_HAND)
        lagging_ticks = 0
        next_tick = self._clock()
        sightings: List[tuple] = []  # (frame time, hand), one per message
        last_sequence = -1
        warned_too_high = False
        while True:
            message = self._latest(Phase.FOLLOW_HAND, newer_than=-np.inf, max_age=args.follow.stale_after_seconds)
            hand = message.hand if message is not None else None
            if message is not None and hand is not None and message.sequence != last_sequence:
                sightings.append((message.frame_time_jetson_seconds, hand))
                last_sequence = message.sequence
            highest_palm = args.follow.zone_max[2] - self._gift_bottom_below_grasp(gift) - args.hand_hover_clearance
            if hand is not None and hand.palm_position[2] > highest_palm:
                if not warned_too_high:
                    print(f"  holding: the palm is above z={highest_palm:.2f} m, too high to place the gift on")
                    warned_too_high = True
                hand = None
            if hand is not None and hand.is_flat_open:
                target = np.array(hand.palm_position) + hover
                age = self._clock() - message.frame_time_jetson_seconds  # type: ignore[union-attr]
                step = follower.step(target, age, hand.still_for_seconds)
            else:
                step = follower.step(None)
            if step.status == FollowStatus.REFUSED and step.reason:
                print(f"  holding: {step.reason}")
            self.robot.command_joint_pos(np.append(step.joint_command, self._hold))
            measured = np.asarray(self.robot.get_joint_pos(), float)[:6]
            lagging_ticks = (
                lagging_ticks + 1
                if np.max(np.abs(measured - step.joint_command)) > args.hardware.stall_lag_radians
                else 0
            )
            if lagging_ticks >= args.hardware.stall_ticks:
                raise ArmStalled("a joint is not following the hand-follow commands")
            if step.status == FollowStatus.PLACE:
                newest = sightings[-1][0]
                still_seconds = args.follow.still_seconds_to_place
                still = [hand for time, hand in sightings if time >= newest - still_seconds and hand.is_flat_open]
                return step.status, step.joint_command, still
            if step.status == FollowStatus.LOST:
                return step.status, step.joint_command, []
            next_tick += timestep_seconds
            self._sleep(max(0.0, next_tick - self._clock()))
            if self.control.checkpoint() > 0.0:  # paused: the hand may have moved, so carry on from now
                next_tick = self._clock()

    def run(self) -> bool:
        """Handover after handover (one with ``--once``), whenever the run control says running. True if every one
        ended without an error."""
        while True:
            self.control.wait_until_running()
            self.board.notice = ""
            try:
                outcome = self.handover_once()
            except RunStopped:
                outcome = "stopped"
                self._unwind_after_stop()
            self.board.last_outcome = outcome
            print(f"handover: {outcome}", flush=True)
            if self.args.once:
                return True
            self.control.finished_handover()
            if outcome == "stopped":
                continue
            try:
                self._to_waiting_pose(self._open)
                self._sleep(self.args.cooldown_seconds)
                print("waiting for the region of interest to clear ...")
                self._wait_until_clear()
            except RunStopped:
                self._unwind_after_stop()
                self.board.last_outcome = "stopped"

    def _unwind_after_stop(self) -> None:
        """After a stop: back to the waiting pose with the gripper as it is, then wait for Start."""
        self._set_phase(Phase.IDLE)
        gripper = float(np.asarray(self.robot.get_joint_pos(), float)[6])
        if gripper < 0.5:
            self.board.notice = "stopped with the gripper closed: take out any gift before pressing Start"
            print(self.board.notice)
        ramp_to(self.robot, np.append(self.plans.waiting_joint_positions, gripper), PARK_RAMP_SECONDS)
        self.control.stopped_and_settled()


def start_viewer(robot: Robot) -> Callable[[], None]:
    """Open MuJoCo's viewer on a simulated arm and keep it in step with the arm's joints from a thread. Returns the
    function that closes it. The arm only: the table, gifts and person are not modelled (this arm is kinematic)."""
    import mujoco
    import mujoco.viewer

    model, arm_data = getattr(robot, "_model", None), getattr(robot, "_data", None)
    if model is None or arm_data is None:
        raise SystemExit("--viewer needs a simulated arm: leave --hardware.enabled off, or add --hardware.sim-robots")
    drawn_data = mujoco.MjData(model)  # the viewer copies its data from another thread, so it gets its own
    handle = mujoco.viewer.launch_passive(model, drawn_data)
    stop = threading.Event()

    def keep_in_step() -> None:
        while handle.is_running() and not stop.is_set():
            with handle.lock():
                drawn_data.qpos[:] = arm_data.qpos
                mujoco.mj_forward(model, drawn_data)
            handle.sync()
            time.sleep(1 / 30)

    thread = threading.Thread(target=keep_in_step, daemon=True)
    thread.start()

    def close() -> None:
        stop.set()
        thread.join(timeout=1.0)
        handle.close()

    return close


def _start_on_enter(control: RunControl) -> None:
    try:
        input("The arm is at its look pose. Clear the workspace, hand on the power switch. Press Enter (or Start in "
              "the PC's browser UI): ")  # fmt: skip
    except EOFError:
        return
    control.command("start")


def default_script(args: Args) -> PerceptionScript:
    """Two gifts near the nominal pick spot and a hand that drifts in the handover zone, for the simulation."""
    task = args.task
    top = task.table_z + task.gift_size[2]
    nominal = np.array([task.pick_radius * np.cos(np.radians(task.pick_bearing_deg)),
                        task.pick_radius * np.sin(np.radians(task.pick_bearing_deg))])  # fmt: skip
    side_sign = -1.0 if args.side == "left" else 1.0  # the script is laid out for the right arm; the left mirrors it
    gifts = [
        GiftSighting(position=(float(nominal[0] + 0.03), float(nominal[1] + side_sign * 0.02), top),
                     yaw_radians=side_sign * 0.2, size_metres=task.gift_size[:2]),
        GiftSighting(position=(float(nominal[0] - 0.06), float(nominal[1] - side_sign * 0.06), top),
                     yaw_radians=side_sign * -0.4, size_metres=task.gift_size[:2]),
    ]  # fmt: skip
    centre = watch_xyz(args.follow)
    following_height = GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * task.gift_size[2] + args.follow_gap_metres
    palm_height = args.follow.zone_max[2] - following_height - 0.005
    return PerceptionScript(
        gifts=gifts,
        hand_start=(float(centre[0] - 0.03), float(centre[1] + side_sign * 0.05), palm_height),
        hand_rest=(float(centre[0] + 0.02), float(centre[1] - side_sign * 0.03), palm_height - 0.01),
    )


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    args = for_side(args)
    check_flag_combinations(args, arm_count=1)
    hardware = args.hardware
    if args.scene != "scene_1":
        raise SystemExit("hand-handover supports scene_1 for now")
    if args.video:
        raise SystemExit("hand-handover has no video yet: it runs a kinematic simulated arm")
    if args.viewer and hardware.enabled and not hardware.sim_robots:
        raise SystemExit("--viewer shows a simulated arm: it cannot be combined with real arms")
    if hardware.enabled:
        require_yam(args.arm_type)
        if args.perception == "scripted" and not hardware.sim_robots:
            raise SystemExit("a real arm needs --perception pc: scripted perception would move it for no one")
    elif args.perception == "pc":
        raise SystemExit("--perception pc needs --hardware.enabled (add --hardware.sim-robots to rehearse)")
    if args.perception == "pc" and args.calibration is None and args.task.park_wrist_tilt_deg == 0.0:
        raise SystemExit("--perception pc needs --calibration wrist_camera.yml: the arm waits with the camera level")
    plans = plan_fixed(args)
    print(
        f"waiting pose: wrist bent back "
        f"{np.degrees(plans.waiting_joint_positions[WRIST_PITCH_JOINT_INDEX] - plans.park_joint_positions[WRIST_PITCH_JOINT_INDEX]):.1f} deg\n"
        f"{args.side} arm, gifts at bearing {args.task.pick_bearing_deg:+.0f} deg, link port {args.link.port}; "
        f"planned: to observe {len(plans.to_observe.labels)} samples, to watch {len(plans.to_watch.labels)}, "
        f"sweep {len(plans.sweep.labels)}; handover zone {args.follow.zone_min} .. {args.follow.zone_max}"
    )
    if args.dry_run:
        return
    robot_options = hardware if hardware.enabled else replace(hardware, enabled=True, sim_robots=True)
    inbox = PerceptionInbox()
    start_from = args.start_from or ("enter" if hardware.enabled else "auto")
    control = RunControl(running=start_from == "auto")
    completed = False
    with open_robots(robot_options, GripperType(args.gripper), arm_count=1) as [robot]:
        board = StateBoard(robot.get_joint_pos, side=args.side, control=control)
        server = ArmLinkServer(board.state, inbox, port=args.link.port, commands=CommandInbox(control))
        link: Optional[JetsonLink] = None
        scripted: Optional[ScriptedPerception] = None
        close_viewer = start_viewer(robot) if args.viewer else None
        try:
            if args.perception == "scripted":
                link = JetsonLink("localhost", port=args.link.port)
                scripted = ScriptedPerception(
                    default_script(args), link.latest_state, link.publish, link.to_jetson_time
                )
                scripted.start()
            ramp_to(robot, np.append(plans.waiting_joint_positions, args.task.open_gripper), PARK_RAMP_SECONDS)
            if start_from == "enter":
                threading.Thread(target=_start_on_enter, args=(control,), daemon=True).start()
            elif start_from == "ui":
                print("The arm is at its look pose. Waiting for Start in the PC's browser UI.", flush=True)
            completed = HandHandover(args, plans, robot, inbox, board, control=control).run()
        except ArmStalled as stall:
            print(f"FAIL: {stall}; stopping and lowering the arm")
        except KeyboardInterrupt:
            print("interrupted; lowering the arm")
            completed = True
        finally:
            if close_viewer is not None:
                close_viewer()
            if scripted is not None:
                scripted.stop()
            if link is not None:
                link.close()
            server.close()
    raise SystemExit(0 if completed else 1)
