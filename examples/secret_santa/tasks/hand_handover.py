"""Hand a gift to a person's open hand: the Jetson's side of the PC + Jetson handover (one arm).

The loop, each step waiting on the PC's perception over the link (``link/``):

1. **Look**: the arm waits at the look pose, wrist bent back so the camera sees the room, until a person has stood in the
   region of interest for ``--person-confirm-seconds``.
2. **Find the gifts**: it goes to the observe pose above the gift region and asks where the gifts are.
3. **Pick** the nearest gift it can reach (each pick is planned now and checked against the joint limits before it
   plays), and carry it back to the look pose.
With ``--delivery drop`` (the default) the gift is then carried to ``--task.drop-xyz`` and released there, and steps
4-6 are skipped: the gift in the jaws blocks the wrist camera's view of the person and their hand. With ``--delivery
near-hand`` the arm asks for the receiver's palm instead (the PC's mounted stereo camera sees it past the gift), carries
the gift to the reachable point nearest above it and lets go there; without a palm in ``--find-hand-timeout-seconds``,
or with none it can reach nearer than the drop spot, it drops the gift at ``--task.drop-xyz``.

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
from typing import Annotated, Callable, List, Literal, Optional

import numpy as np
import tyro
from core.arm_profile import get_arm_profile
from core.dual_hardware import ArmStalled, open_robots, play_together, require_yam
from core.execution import ramp_to
from core.hand_follow import FollowConfig, FollowStatus, HandFollower
from core.joint_limits import model_joint_limits, rig_joint_limits
from core.planning import IKPlanner, PlannedTrajectory, Waypoint
from link.arm_server import ArmLinkServer, PerceptionInbox, StateBoard
from link.perception_client import JetsonLink
from link.protocol import DEFAULT_PORT, Cue, GiftSighting, PerceptionMessage, Phase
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
    drop_rotation,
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
RETREAT_OFFSET = np.array([-0.08, 0.0, 0.02])
"""After the release (or a lost hand) the gripper backs 8 cm toward the arm and 2 cm up, away from the hand."""


def default_follow_config() -> FollowConfig:
    """A zone in front of the arm where the YAM can hold the gift level (top-down): measured on the model, that grip
    reaches x <= 0.36 m up to z = 0.17 m and x <= 0.44 m up to z = 0.11 m. The person's hand has to come this close
    to the arm's base, so place the arm at the table's edge facing the person."""
    return FollowConfig(zone_min=(0.26, -0.12, 0.09), zone_max=(0.36, 0.12, 0.16))


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # looked up at call time, so a test that replaces time.sleep reaches this too


@dataclass
class LinkOptions:
    port: int = DEFAULT_PORT
    """TCP port the Jetson serves the link on."""
    perception_max_age_seconds: float = 0.3
    """Perception about a frame older than this counts as nothing seen (except while following, which uses
    --follow.stale-after-seconds)."""


@dataclass
class Args(CommonArgs):
    task: TaskConfig = field(default_factory=TaskConfig)
    """The look pose, the table, the observe pose and the gripper (shared with gift-handover)."""
    follow: FollowConfig = field(default_factory=default_follow_config)
    link: LinkOptions = field(default_factory=LinkOptions)
    calibration: Optional[Path] = None
    """The wrist camera's ``wrist_camera.yml`` (the PC's perception service reads the same file). The arm waits with
    its wrist bent back just far enough that this camera looks level, straight ahead; needed with ``--perception pc``.
    An explicit ``--task.park-wrist-tilt-deg`` overrides the computed tilt."""
    perception: Literal["scripted", "pc"] = "scripted"
    """Where perception comes from: ``scripted`` (a stand-in for the PC, for the simulation and rehearsals with
    --hardware.sim-robots) or ``pc`` (the PC's perception service, over the Ethernet link)."""
    person_confirm_seconds: float = 0.5
    """A person must stand in the region of interest this long before the arm moves (holding a hand out, with
    --wait-for-held-out-hand)."""
    welcome_after_seconds: float = 1.5
    """A person must stay at the arm this long to be welcomed and asked to hold out their hands: someone passing by is
    not. A person who holds a hand out sooner is welcomed as the handover starts, without being asked."""
    wait_for_held_out_hand: bool = True
    """Start only for a person holding a hand out to the arm, not for anyone standing there. Needs the PC's hand pose
    detector (on by default)."""
    person_return_seconds: float = 10.0
    """With the gift picked, how long to wait for the person to be back in view before putting it back."""
    find_gifts_timeout_seconds: float = 5.0
    find_hand_timeout_seconds: float = 20.0
    settle_seconds: float = 0.5
    """After arriving at a pose, ignore frames this long (the camera is still shaking)."""
    hand_hover_clearance: float = 0.03
    """Gap between the gift's bottom and the palm while following, metres. The gift drops this far on release."""
    sweep_metres: float = 0.10
    """Sideways sweep at the watch pose, so the PC sees the palm from two camera positions."""
    clear_seconds: float = 2.0
    """Before the next person, the region of interest must be empty this long."""
    cooldown_seconds: float = 3.0
    once: bool = False
    """One handover, then stop."""
    observe_view_metres: float = 0.30
    """With --calibration, the observe pose puts the wrist camera straight above the pick spot, looking down, just high
    enough that a square this wide around the spot is wholly in view (and the fingertips are --task.observe-height
    above the table). The PC looks for gifts in the camera's whole view. Without --calibration the
    gripper points straight down over the spot, as in gift-handover."""
    delivery: Literal["drop", "near-hand", "hand"] = "drop"
    """How the picked gift reaches the person: ``drop`` carries it to ``--task.drop-xyz`` and lets go there;
    ``near-hand`` lets go at the reachable point nearest above the receiver's palm, as the PC's stereo camera sees it;
    ``hand`` checks the person is still there, finds their open hand and follows it (steps 4-6), which needs the wrist
    camera to see past the gift in the jaws, and it cannot."""
    hand_still_seconds: float = 1.0
    """With ``--delivery near-hand``: the palm must have stayed put this long before the arm reaches for it."""
    skip_person_wait: bool = False
    """Go to the observe pose at once instead of waiting for a person (a rehearsal aid; the person is still required
    later, when the arm has the gift and checks they are there)."""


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
    drop: Optional[PlannedTrajectory] = None
    """With ``--delivery drop`` or ``near-hand`` (its fallback): look pose -> above the drop spot -> release -> back to
    the look pose."""

    @property
    def observe_joint_positions(self) -> np.ndarray:
        return self.to_observe.joint_positions[-1, :6]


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


RELEASE_TILTS_DEGREES = (0.0, 30.0, 60.0, 90.0)
"""Jaw tilts tried for a release near the hand, from straight down to level. Tipping forward reaches further: on the
YAM, for a palm 0.85 m out and 0.25 m up, straight down gets within 0.44 m of it and level within 0.10 m."""
REACH_SEARCH_HALVINGS = 7
"""Bisections of the reach along the palm's bearing: the found point is within 1/128 of the searched span."""
SAME_DISTANCE_METRES = 0.01
"""Release points this close in distance to the palm count as equal, and the least tilted wins."""


def release_rotation(bearing_radians: float, tilt_degrees: float) -> np.ndarray:
    """grasp_site orientation at a release toward ``bearing_radians``: jaws down, tipped forward (away from the arm) by
    ``tilt_degrees``, the wrist at rest."""
    return (
        Rotation.from_euler("z", bearing_radians).as_matrix()
        @ Rotation.from_euler("y", -tilt_degrees, degrees=True).as_matrix()
        @ top_down_rotation(0.0)
    )


def nearest_releases(
    planner: IKPlanner, target: np.ndarray, min_reach_metres: float, seed_tail: np.ndarray
) -> List[tuple]:
    """For each tilt in ``RELEASE_TILTS_DEGREES``, the reachable point nearest ``target`` on the line from above the arm
    base out to it, at its height and no nearer the base than ``min_reach_metres``: ``(position, rotation, joints)``
    tuples, nearest first. Along that line the arm reaches from the inner end out to some distance, so a bisection
    finds the edge."""
    bearing = float(np.arctan2(target[1], target[0]))
    outward = np.array([np.cos(bearing), np.sin(bearing), 0.0])
    target_reach = float(np.hypot(target[0], target[1]))
    seed = np.concatenate([[bearing], seed_tail])

    def at_reach(reach: float) -> np.ndarray:
        return outward * reach + UP * target[2]

    found = []
    for tilt in RELEASE_TILTS_DEGREES:
        rotation = release_rotation(bearing, tilt)
        joints = planner.solve(target, rotation, seed)
        if joints is not None:
            found.append((target.copy(), rotation, joints, tilt))
            continue
        if target_reach <= min_reach_metres:
            continue
        inner, outer = min_reach_metres, target_reach
        best = planner.solve(at_reach(inner), rotation, seed)
        if best is None:
            continue
        for _ in range(REACH_SEARCH_HALVINGS):
            middle = (inner + outer) / 2
            joints = planner.solve(at_reach(middle), rotation, best)
            if joints is not None:
                inner, best = middle, joints
            else:
                outer = middle
        found.append((at_reach(inner), rotation, best, tilt))
    found.sort(
        key=lambda release: (round(float(np.linalg.norm(release[0] - target)) / SAME_DISTANCE_METRES), release[3])
    )
    return [(position, rotation, joints) for position, rotation, joints, _ in found]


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
    planner: IKPlanner, task: TaskConfig, camera: WristCamera, top_down_joint_positions: np.ndarray, view_metres: float
) -> np.ndarray:
    """The observe pose with the wrist camera, not the gripper, looking straight down at the pick spot.

    The camera is above the spot, as low as two rules allow: the fingertips stay ``observe_height`` above the table
    (clear of the gifts), and a square ``view_metres`` wide around the spot is wholly in the image. The camera's turn
    about the vertical is whichever the arm reaches; ``top_down_joint_positions`` (the top-down observe pose) seeds
    the search."""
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
            camera_pose[:3, 3] = [spot[0], spot[1], task.table_z + height]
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
                if joint_positions is not None:
                    return joint_positions
    raise SystemExit(
        f"no reachable pose puts the wrist camera straight above the pick spot {np.round(spot[:2], 3).tolist()} with a "
        f"{view_metres:.2f} m square in view and the fingertips {task.observe_height:.2f} m above the table"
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
        observe_joints = camera_down_observe_joints(planner, task, camera, top_down, args.observe_view_metres)
        observe_pose = planner.fk(observe_joints)
        observe_waypoints[-1] = Waypoint(
            "observe", observe_pose[:3, 3], observe_pose[:3, :3], task.open_gripper, joint_space=True,
            joint_positions=observe_joints,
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
        drop = None
        if args.delivery in ("drop", "near-hand"):
            drop_spot, release_rotation = np.array(task.drop_xyz), drop_rotation(task)
            above_drop = drop_spot + UP * task.approach_height
            drop_waypoints = [
                Waypoint("look", park_pose[:3, 3], park_pose[:3, :3], hold),
                Waypoint("above_drop", above_drop, release_rotation, hold, joint_space=True,
                         ik_seed=_seed_towards(profile.top_down_seed_tail, drop_spot)),
                Waypoint("lower", drop_spot, release_rotation, hold),
                Waypoint("release", drop_spot, release_rotation, task.open_gripper, task.dwell_seconds),
                Waypoint("retreat", above_drop, release_rotation, task.open_gripper),
                Waypoint("look_return", park_pose[:3, 3], park_pose[:3, :3], task.open_gripper, joint_space=True,
                         joint_positions=park_joint_positions),
            ]  # fmt: skip
            drop = planner.plan(drop_waypoints, np.append(park_joint_positions, hold), floor_z)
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
    if drop is not None:
        failures += check_plan_joint_limits(
            args, planner.xml_path, [drop.joint_positions], [drop.labels], ["drop: "], drop.timestep_seconds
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
    return FixedPlans(planner, park_joint_positions, to_observe, to_watch, sweep, waiting_joint_positions, drop)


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
    ) -> None:
        self.args, self.plans, self.robot, self.inbox, self.board = args, plans, robot, inbox, board
        self._clock = clock
        self._sleep = sleep or _sleep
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
        )

    def _play_announcing_release(self, trajectory: PlannedTrajectory) -> None:
        """Play a trajectory that lets go of the gift, announcing it as soon as its release segment (the gripper
        opening, then the dwell) ends, before the arm moves away."""
        released_at = max(index for index, label in enumerate(trajectory.labels) if label.startswith("release")) + 1
        until_released, after_release = slice(None, released_at), slice(released_at - 1, None)
        self._play(replace(trajectory, joint_positions=trajectory.joint_positions[until_released],
                           labels=trajectory.labels[until_released]))  # fmt: skip
        self.board.announce(Cue.HO_HO_HO)
        self._play(replace(trajectory, joint_positions=trajectory.joint_positions[after_release],
                           labels=trajectory.labels[after_release]))  # fmt: skip

    def _to_waiting_pose(self, gripper: float) -> None:
        ramp_to(self.robot, np.append(self.plans.waiting_joint_positions, gripper), WRIST_RAMP_SECONDS)

    def _straighten_wrist(self, gripper: float) -> None:
        ramp_to(self.robot, np.append(self._park, gripper), WRIST_RAMP_SECONDS)

    def _plan_checked(self, waypoints: List[Waypoint], start: np.ndarray, name: str) -> Optional[PlannedTrajectory]:
        """Plan now and check against the joint limits; None (with the reason printed) if either fails."""
        task = self.args.task
        try:
            trajectory = self.plans.planner.plan(waypoints, start, task.table_z + task.table_clearance)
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

    def plan_release_near(self, palm: np.ndarray, gift: GiftSighting) -> Optional[PlannedTrajectory]:
        """look pose -> the reachable point nearest above the palm -> release -> look pose, both moves in joint space
        (the point is often at the edge of reach, where a straight line needs the joints to race); None if no such point is nearer the arm than the fixed drop spot, or none plans."""
        task, planner = self.args.task, self.plans.planner
        gift_height = gift.position[2] - task.table_z
        target = palm + UP * (GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + self.args.hand_hover_clearance)
        drop_reach = float(np.hypot(task.drop_xyz[0], task.drop_xyz[1]))
        park_pose = planner.fk(self._park)
        for position, rotation, joints in nearest_releases(
            planner, target, drop_reach, planner.profile.top_down_seed_tail
        ):
            waypoints = [
                Waypoint("look", park_pose[:3, 3], park_pose[:3, :3], self._hold),
                Waypoint("reach", position, rotation, self._hold, joint_space=True, joint_positions=joints),
                Waypoint("release", position, rotation, self._open, task.dwell_seconds),
                Waypoint("look_return", park_pose[:3, 3], park_pose[:3, :3], self._open, joint_space=True,
                         joint_positions=self._park),
            ]  # fmt: skip
            trajectory = self._plan_checked(waypoints, np.append(self._park, self._hold), "release near the hand")
            if trajectory is not None:
                print(
                    f"releasing at {np.round(position, 3).tolist()}, {np.linalg.norm(position - target):.2f} m from "
                    f"the point above the palm {np.round(target, 3).tolist()}"
                )
                return trajectory
        return None

    def _grasp_point(self, gift: GiftSighting) -> np.ndarray:
        gift_height = gift.position[2] - self.args.task.table_z
        return np.array([gift.position[0], gift.position[1], self.args.task.table_z + 0.4 * gift_height])

    # --- perception ---------------------------------------------------------------------------------------------
    def _set_phase(self, phase: Phase) -> None:
        self.board.set_phase(phase)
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
        return None

    def _person_stays(self, phase: Phase, timeout_seconds: Optional[float], with_hand_held_out: bool = False) -> bool:
        """True once a person has been in the region, holding a hand out if ``with_hand_held_out``, continuously for
        ``--person-confirm-seconds``."""
        self._set_phase(phase)
        started = self._clock()
        present_since: Optional[float] = None
        last_reason = ""
        welcomed = phase != Phase.WAIT_FOR_PERSON
        person_since: Optional[float] = None
        while timeout_seconds is None or self._clock() - started < timeout_seconds:
            message = self._latest(phase, started)
            if not welcomed and message is not None:
                if not message.person_in_roi:
                    person_since = None
                elif person_since is None:
                    person_since = self._clock()
                if person_since is not None and self._clock() - person_since >= self.args.welcome_after_seconds:
                    self.board.announce(Cue.WELCOME)
                    if not message.hand_held_out:
                        self.board.announce(Cue.HOLD_OUT_HANDS)
                    welcomed = True
            if message is not None and message.person_in_roi and (not with_hand_held_out or message.hand_held_out):
                present_since = present_since if present_since is not None else self._clock()
                reason = f"confirming: must last {self.args.person_confirm_seconds:.1f} s"
                if self._clock() - present_since >= self.args.person_confirm_seconds:
                    print(f"[{phase.value}] confirmed after {self._clock() - present_since:.1f} s", flush=True)
                    if not welcomed:
                        self.board.announce(Cue.WELCOME)
                    return True
            else:
                present_since = None
                reason = self._why_not_present(phase, message)
            if reason != last_reason:
                print(f"[{phase.value}] {reason}", flush=True)
                last_reason = reason
            self._sleep(0.02)
        return False

    def _why_not_present(self, phase: Phase, message: Optional[PerceptionMessage]) -> str:
        if message is not None:
            return "nobody in the region" if not message.person_in_roi else "person, but no hand held out"
        newest = self.inbox.newest()
        if newest is None:
            return "no message from the PC yet"
        if newest.phase != phase:
            return f"the PC's newest message is for {newest.phase.value}, not {phase.value}"
        age_seconds = self._clock() - newest.frame_time_jetson_seconds
        return f"the PC's newest message is {age_seconds:.2f} s old (stale, or taken before this wait began)"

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

    # --- the handover -------------------------------------------------------------------------------------------
    def handover_once(self) -> str:
        """One person, start to finish. Returns how it ended: delivered, no_gifts, unreachable, person_left, no_hand,
        hand_lost."""
        self._to_waiting_pose(self._open)
        if self.args.skip_person_wait:
            print("--skip-person-wait: not waiting for a person", flush=True)
        else:
            waiting_for = "a person holding a hand out" if self.args.wait_for_held_out_hand else "a person"
            print(f"waiting for {waiting_for} in the region of interest ...", flush=True)
            self.board.announce(Cue.WAITING_FOR_NEXT_PERSON)
            self._person_stays(Phase.WAIT_FOR_PERSON, None, with_hand_held_out=self.args.wait_for_held_out_hand)
            self.board.announce(Cue.LOOKING_FOR_GIFT)
        print("person -> looking for gifts")
        self._straighten_wrist(self._open)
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
            if not gifts:
                self.board.announce(Cue.OUT_OF_GIFTS)
            self._set_phase(Phase.IDLE)
            self._play(_reversed(self.plans.to_observe))
            return "no_gifts" if not gifts else "unreachable"
        print(f"picking the gift at {np.round(gift.position, 3).tolist()}")
        self._set_phase(Phase.IDLE)
        self._play(pick)
        if self.args.delivery == "near-hand":
            return self._release_near_hand(gift)
        if self.plans.drop is not None:
            print(f"dropping the gift at {np.round(self.args.task.drop_xyz, 3).tolist()}")
            self._play_announcing_release(self.plans.drop)
            return "delivered"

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
        status, joint_positions = self._follow_hand(gift)
        if status == FollowStatus.RELEASE:
            self.board.announce(Cue.HO_HO_HO)
        gripper = self._open if status == FollowStatus.RELEASE else self._hold
        retreat = self.plan_retreat(joint_positions, gripper)
        if retreat is not None:
            self._play(retreat)
        else:
            ramp_to(self.robot, np.append(self._park, gripper), PARK_RAMP_SECONDS)
        if status != FollowStatus.RELEASE:
            print("lost the hand: putting the gift back")
            self._put_back(gift)
            return "hand_lost"
        print("delivered")
        return "delivered"

    def _release_near_hand(self, gift: GiftSighting) -> str:
        """Ask for the receiver's palm, and let go at the reachable point nearest above it; the fixed drop otherwise."""
        print("looking for the receiver's hand")
        hand_message = self._wait_for(
            Phase.FIND_HAND,
            lambda message: (
                message.hand is not None
                and message.hand.depth_source != "assumed_palm_width"
                and message.hand.still_for_seconds >= self.args.hand_still_seconds
            ),
            self.args.find_hand_timeout_seconds,
        )
        self._set_phase(Phase.IDLE)
        release = None
        if hand_message is not None and hand_message.hand is not None:
            palm = np.array(hand_message.hand.palm_position)
            print(f"palm at {np.round(palm, 3).tolist()}")
            release = self.plan_release_near(palm, gift)
            if release is None:
                print("no release point nearer the palm than the drop spot is reachable")
        else:
            print("no hand seen")
        if release is None:
            assert self.plans.drop is not None
            print(f"dropping the gift at {np.round(self.args.task.drop_xyz, 3).tolist()}")
            self._play_announcing_release(self.plans.drop)
            return "delivered"
        self._play_announcing_release(release)
        return "delivered"

    def _put_back(self, gift: GiftSighting) -> None:
        self._set_phase(Phase.IDLE)
        self._straighten_wrist(self._hold)
        put_back = self.plan_put_back(gift)
        if put_back is None:
            raise RuntimeError("cannot plan putting the gift back where it was; lower the arm and take the gift")
        self._play(put_back)

    def _follow_hand(self, gift: GiftSighting) -> tuple:
        """Follow until release or lost; returns the final status and the arm's joints then."""
        args, task = self.args, self.args.task
        timestep_seconds = 1.0 / args.planner.control_hz
        start = np.asarray(self.robot.get_joint_pos(), float)[:6]
        follower = HandFollower(
            self.plans.planner, start, self._rig_limits, args.planner.max_joint_speed, timestep_seconds, args.follow,
            task.table_z + task.table_clearance,
        )  # fmt: skip
        gift_height = gift.position[2] - task.table_z
        hover = UP * (GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * gift_height + args.hand_hover_clearance)
        self._set_phase(Phase.FOLLOW_HAND)
        lagging_ticks = 0
        next_tick = self._clock()
        while True:
            message = self._latest(Phase.FOLLOW_HAND, newer_than=-np.inf, max_age=args.follow.stale_after_seconds)
            hand = message.hand if message is not None else None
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
            if step.status == FollowStatus.RELEASE:
                print("hand still -> releasing")
                for _ in range(max(int(task.dwell_seconds / timestep_seconds), 1)):
                    self.robot.command_joint_pos(np.append(step.joint_command, self._open))
                    self._sleep(timestep_seconds)
                return step.status, step.joint_command
            if step.status == FollowStatus.LOST:
                return step.status, step.joint_command
            next_tick += timestep_seconds
            self._sleep(max(0.0, next_tick - self._clock()))

    def run(self) -> bool:
        """Handover after handover (one with ``--once``). True if every one ended without an error."""
        while True:
            outcome = self.handover_once()
            print(f"handover: {outcome}")
            if self.args.once:
                return True
            self._to_waiting_pose(self._open)
            self._sleep(self.args.cooldown_seconds)
            print("waiting for the region of interest to clear ...")
            self._wait_until_clear()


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


def default_script(args: Args) -> PerceptionScript:
    """Two gifts near the nominal pick spot and a hand that drifts in the handover zone, for the simulation."""
    task = args.task
    top = task.table_z + task.gift_size[2]
    nominal = np.array([task.pick_radius * np.cos(np.radians(task.pick_bearing_deg)),
                        task.pick_radius * np.sin(np.radians(task.pick_bearing_deg))])  # fmt: skip
    gifts = [
        GiftSighting(position=(float(nominal[0] + 0.03), float(nominal[1] + 0.02), top), yaw_radians=0.2,
                     size_metres=(0.06, 0.04)),
        GiftSighting(position=(float(nominal[0] - 0.05), float(nominal[1] - 0.04), top), yaw_radians=-0.4,
                     size_metres=(0.06, 0.04)),
    ]  # fmt: skip
    centre = watch_xyz(args.follow)
    palm_height = args.follow.zone_min[2] - 0.01
    return PerceptionScript(
        gifts=gifts,
        hand_start=(float(centre[0] - 0.03), float(centre[1] + 0.05), palm_height),
        hand_rest=(float(centre[0] + 0.02), float(centre[1] - 0.03), palm_height - 0.01),
    )


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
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
        f"planned: to observe {len(plans.to_observe.labels)} samples, to watch {len(plans.to_watch.labels)}, "
        f"sweep {len(plans.sweep.labels)}; handover zone {args.follow.zone_min} .. {args.follow.zone_max}"
    )
    if args.dry_run:
        return
    robot_options = hardware if hardware.enabled else replace(hardware, enabled=True, sim_robots=True)
    inbox = PerceptionInbox()
    completed = False
    with open_robots(robot_options, GripperType(args.gripper), arm_count=1) as [robot]:
        board = StateBoard(robot.get_joint_pos)
        server = ArmLinkServer(board.state, inbox, port=args.link.port)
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
            if hardware.enabled:
                input("The arm is at its look pose. Clear the workspace, hand on the power switch. Press Enter: ")
            completed = HandHandover(args, plans, robot, inbox, board).run()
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
