"""Move the arm through poses that look at a calibration board, holding still at each: the Jetson's half of the wrist
camera's hand-eye calibration.

The PC runs ``calibrate-hand-eye`` at the same time: it reads the arm's joints over the link (this task serves them,
phase ``idle``), photographs the board, keeps the frames taken while the arm stood still, and from those works out
where the camera sits on the tool. The moves in between are not wasted: the PC uses them to measure the camera's
latency.

Lay the ChArUco board flat on the table, printed side up, at ``--board-centre`` (base frame, metres), and keep the
workspace clear. Each pose points the tool's approach axis at the board's centre from ``--tool-distance`` away, from
a ring of directions and with a spread of rolls about that axis (hand-eye calibration needs rotations about different
axes). Poses the arm cannot reach, or that leave the joint limits, are dropped; at least ``--min-poses`` must remain.
Every move is planned and checked like any other task's, and ends hold for ``--hold-seconds``.
"""

import time
from dataclasses import dataclass, replace
from typing import Annotated, List, Tuple

import numpy as np
import tyro
from core.arm_profile import get_arm_profile
from core.dual_hardware import ArmStalled, open_robots, play_together, require_yam
from core.execution import ramp_to
from core.planning import IKPlanner, PlannedTrajectory, Waypoint
from link.arm_server import ArmLinkServer, PerceptionInbox, StateBoard
from link.protocol import DEFAULT_PORT
from scipy.spatial.transform import Rotation

from i2rt.robots.utils import GripperType
from tasks.common_args import CommonArgs, check_flag_combinations, check_plan_joint_limits

APPROACH_RAMP_SECONDS = 4.0


@dataclass
class Args(CommonArgs):
    board_centre: Tuple[float, float] = (0.26, 0.0)
    """Where the board's centre lies on the table, (x, y) in the arm base frame, metres."""
    table_z: float = 0.0
    table_clearance: float = 0.05
    """The tool stays this far above the table, metres."""
    tool_distance: float = 0.17
    """From the tool centre to the board's centre, metres. The camera sits further back on the wrist."""
    ring_tilt_deg: Tuple[float, ...] = (0.0, 18.0, 30.0)
    """How far from straight above the board each ring of poses looks from, degrees."""
    roll_deg: Tuple[float, ...] = (-45.0, 0.0, 45.0)
    """Rolls about the approach axis tried at each direction, degrees."""
    min_poses: int = 8
    hold_seconds: float = 2.0
    """Stand still this long at each pose: the PC needs still frames."""
    port: int = DEFAULT_PORT
    """TCP port the link is served on (the PC's calibrate-hand-eye connects to it)."""


def looking_at(target: np.ndarray, from_direction: np.ndarray, distance: float, roll_deg: float) -> np.ndarray:
    """A tool pose ``distance`` from ``target`` along ``from_direction`` (unit, pointing from the target to the tool),
    its approach axis (+Z) at the target, rolled about it. At roll 0 the tool's +X is along base -Y, as in the
    top-down grasp."""
    forward = -from_direction / np.linalg.norm(from_direction)
    reference = np.array([0.0, -1.0, 0.0])
    right = reference - (reference @ forward) * forward
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = (
        np.column_stack([right, down, forward]) @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
    )
    pose[:3, 3] = target + from_direction / np.linalg.norm(from_direction) * distance
    return pose


def candidate_poses(args: Args) -> List[Tuple[str, np.ndarray]]:
    target = np.array([*args.board_centre, args.table_z])
    candidates = []
    for tilt in args.ring_tilt_deg:
        bearings = [0.0] if tilt == 0 else [0.0, 90.0, 180.0, 270.0]
        for bearing in bearings:
            tilt_radians, bearing_radians = np.radians(tilt), np.radians(bearing)
            direction = np.array([np.sin(tilt_radians) * np.cos(bearing_radians),
                                  np.sin(tilt_radians) * np.sin(bearing_radians), np.cos(tilt_radians)])  # fmt: skip
            for roll in args.roll_deg:
                label = f"tilt {tilt:.0f} bearing {bearing:.0f} roll {roll:+.0f}"
                candidates.append((label, looking_at(target, direction, args.tool_distance, roll)))
    return candidates


@dataclass
class CalibrationPlan:
    planner: IKPlanner
    labels: List[str]
    joint_positions: List[np.ndarray]
    moves: List[PlannedTrajectory]
    """moves[i] goes from pose i-1 (or pose 0 for i = 0, a no-op) to pose i."""


def plan_calibration(args: Args) -> CalibrationPlan:
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    planner = IKPlanner(profile, args.planner)
    floor_z = args.table_z + args.table_clearance
    labels, joints = [], []
    seed = np.concatenate([[np.arctan2(args.board_centre[1], args.board_centre[0])], profile.top_down_seed_tail])
    for label, pose in candidate_poses(args):
        if pose[2, 3] < floor_z:
            continue
        solution = planner.solve(pose[:3, 3], pose[:3, :3], seed)
        if solution is None:
            continue
        labels.append(label)
        joints.append(solution)
    moves: List[PlannedTrajectory] = []
    kept_labels, kept_joints = [], []
    previous = None
    for label, solution in zip(labels, joints, strict=True):
        start = solution if previous is None else previous
        try:
            move = planner.plan(
                [Waypoint("from", planner.fk(start)[:3, 3], planner.fk(start)[:3, :3], 1.0),
                 Waypoint(label, planner.fk(solution)[:3, 3], planner.fk(solution)[:3, :3], 1.0, args.hold_seconds,
                          joint_space=True, joint_positions=solution)],
                np.append(start, 1.0), floor_z,
            )  # fmt: skip
        except ValueError as error:
            print(f"  dropped {label}: {error}")
            continue
        if check_plan_joint_limits(args, planner.xml_path, [move.joint_positions], [move.labels], [f"{label}: "],
                                   move.timestep_seconds):  # fmt: skip
            print(f"  dropped {label}: leaves the joint limits")
            continue
        moves.append(move)
        kept_labels.append(label)
        kept_joints.append(solution)
        previous = solution
    if len(kept_labels) < args.min_poses:
        raise SystemExit(
            f"only {len(kept_labels)} of {len(candidate_poses(args))} calibration poses are reachable (need "
            f"{args.min_poses}): move the board closer (--board-centre) or lower --tool-distance"
        )
    return CalibrationPlan(planner, kept_labels, kept_joints, moves)


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    check_flag_combinations(args, arm_count=1)
    hardware = args.hardware
    if args.viewer or args.video:
        raise SystemExit("calibration-moves has no viewer or video: it runs a kinematic simulated arm")
    if hardware.enabled:
        require_yam(args.arm_type)
    plan = plan_calibration(args)
    rolls = sorted({label.split("roll ")[1] for label in plan.labels})
    print(f"{len(plan.labels)} calibration poses, rolls {', '.join(rolls)}:")
    for label in plan.labels:
        print("  ", label)
    if args.dry_run:
        return
    robot_options = hardware if hardware.enabled else replace(hardware, enabled=True, sim_robots=True)
    completed = False
    with open_robots(robot_options, GripperType(args.gripper), arm_count=1) as [robot]:
        board = StateBoard(robot.get_joint_pos)
        server = ArmLinkServer(board.state, PerceptionInbox(), port=args.port)
        try:
            if hardware.enabled:
                input(
                    "The arm will move above the board. Clear the workspace, hand on the power switch. Press Enter: "
                )
            ramp_to(robot, np.append(plan.joint_positions[0], 1.0), APPROACH_RAMP_SECONDS)
            for index, (label, move) in enumerate(zip(plan.labels, plan.moves, strict=True)):
                print(f"pose {index + 1}/{len(plan.labels)}: {label}", flush=True)
                play_together([robot], [move.joint_positions], move.timestep_seconds, hardware.playback_slowdown,
                              stall_lag_radians=hardware.stall_lag_radians, stall_ticks=hardware.stall_ticks)  # fmt: skip
                time.sleep(args.hold_seconds)
            print("done: stop calibrate-hand-eye on the PC (Ctrl-C) to solve")
            completed = True
        except ArmStalled as stall:
            print(f"FAIL: {stall}; stopping and lowering the arm")
        except KeyboardInterrupt:
            print("interrupted; lowering the arm")
        finally:
            server.close()
    raise SystemExit(0 if completed else 1)
