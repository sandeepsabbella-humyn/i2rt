"""Gift handover v1: pick a gift from a fixed spot and drop it at a fixed target when a person appears.

No learning. The whole motion is a short list of Cartesian waypoints for the gripper's ``grasp_site``,
expressed in the robot base frame (+X forward, +Y left, +Z up, origin at the base mounting plate). Each
segment is sampled at the control rate, solved with ``Kinematics.ik`` (warm-started from the previous
sample so the solution stays on one branch), and checked offline against joint limits, joint speed and a
table-height floor. Only then is it played through ``robot.command_joint_pos``.

    python gift_handover.py --dry-run                 # plan + validate only, nothing moves
    python gift_handover.py --sim --trigger enter     # sim robot, press Enter to simulate a person
    python gift_handover.py --physics --viewer        # dynamic MuJoCo run with table + gift, live window
    python gift_handover.py --physics --video out.gif # same, headless, writes a GIF + tracking report
    python gift_handover.py --channel can0 --trigger camera --camera-source 0   # hardware
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple, Union

import mujoco
import numpy as np
import tyro
from handover_scene import CheckConfig, ControlConfig, HandoverPhysics, SceneConfig, summarize
from scipy.spatial.transform import Rotation, Slerp

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.kinematics import Kinematics
from i2rt.robots.robot import Robot
from i2rt.robots.utils import ArmType, GripperType, _load_arm_config, combine_arm_and_gripper_xml

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Task definition
# --------------------------------------------------------------------------------------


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
    park_radius: float = 0.08
    park_z: float = 0.12
    park_bearing_deg: float = 0.0
    """Parked pose: the arm waits with the gripper pointing down, close to the base's vertical axis (this radius,
    height and bearing, +X = toward the person). Every handover starts and ends here; the arm first travels to the
    gift, picks it up, delivers it, and returns."""
    table_z: float = 0.0
    """Table surface height in the base frame. The planner refuses any sample below table_z + clearance."""
    table_clearance: float = 0.015
    """Lowest allowed grasp_site height above the table."""
    grasp_gripper: float = 0.0
    """Gripper command while holding (0 = fully closed, 1 = open). The gift stops the jaws."""
    open_gripper: float = 1.0
    """Gripper command when open."""
    dwell_s: float = 0.8
    """Time given to the gripper to open or close."""


def _polar(radius: float, bearing_deg: float, z: float) -> Tuple[float, float, float]:
    b = np.radians(bearing_deg)
    return (float(radius * np.cos(b)), float(radius * np.sin(b)), z)


def pick_xyz(cfg: TaskConfig) -> np.ndarray:
    """Gripper centre while closing on the gift. ``grasp_site`` is the fingertip *ends*; the pads extend ~9 cm above
    it, so it goes a bit below the gift's centre to put the pads across its centre of mass."""
    return np.array(_polar(cfg.pick_radius, cfg.pick_bearing_deg, cfg.table_z + 0.4 * cfg.gift_size[2]))


def park_xyz(cfg: TaskConfig) -> np.ndarray:
    return np.array(_polar(cfg.park_radius, cfg.park_bearing_deg, cfg.table_z + cfg.park_z))


@dataclass
class Waypoint:
    name: str
    pos: np.ndarray
    rot: np.ndarray
    """3x3 orientation of ``grasp_site`` in the base frame."""
    gripper_after: float
    """Gripper command applied during the dwell at this waypoint (and held after)."""
    dwell_s: float = 0.0
    joint_space: bool = False
    """Reach this waypoint by a joint-space move (IK only at the end point) instead of a straight Cartesian line.
    Used for the big sweeps to and from the parked pose, which would pass near the shoulder singularity."""
    ik_seed: Optional[np.ndarray] = None
    """Seed for that end-point IK, to land on the right branch."""
    q: Optional[np.ndarray] = None
    """Exact joint target, when known (skips IK)."""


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


def build_waypoints(cfg: TaskConfig, park_q: np.ndarray, park_pose: np.ndarray) -> List[Waypoint]:
    """park -> above gift -> grasp -> lift -> carry -> above drop -> release -> retreat -> park."""
    pick = pick_xyz(cfg)
    drop = np.array(cfg.drop_xyz)
    up = np.array([0.0, 0.0, 1.0])
    r_pick = top_down_rotation(cfg.pick_yaw_deg)
    # Release with the jaws pointing down (or tipped forward by drop_tilt_deg) so the gift falls onto the table.
    r_drop = Rotation.from_euler("y", -cfg.drop_tilt_deg, degrees=True).as_matrix() @ top_down_rotation(0.0)
    transit = cfg.transit_height
    o = cfg.open_gripper
    return [
        Waypoint("park", park_pose[:3, 3], park_pose[:3, :3], o),
        Waypoint(
            "above_pick", pick + up * cfg.approach_height, r_pick, o, joint_space=True, ik_seed=top_down_seed(cfg)
        ),
        Waypoint("grasp", pick, r_pick, cfg.grasp_gripper, cfg.dwell_s),
        Waypoint("lift", np.array([pick[0], pick[1], transit]), r_pick, cfg.grasp_gripper),
        Waypoint("above_drop", np.array([drop[0], drop[1], transit]), r_drop, cfg.grasp_gripper),
        Waypoint("release", drop, r_drop, o, cfg.dwell_s),
        Waypoint("retreat", np.array([drop[0], drop[1], transit]), r_drop, o),
        Waypoint("park_return", park_pose[:3, 3], park_pose[:3, :3], o, joint_space=True, q=park_q),
    ]


# --------------------------------------------------------------------------------------
# Planning: Cartesian waypoints -> joint-space trajectory
# --------------------------------------------------------------------------------------


@dataclass
class PlannerConfig:
    control_hz: float = 50.0
    lin_speed: float = 0.12
    """Peak-ish Cartesian speed, m/s. Kept slow: a person is within reach."""
    ang_speed: float = 0.8
    """Peak-ish angular speed, rad/s."""
    min_segment_s: float = 0.8
    joint_move_speed: float = 0.7
    """Peak-ish joint speed for the joint-space sweeps to and from the parked pose, rad/s."""
    max_joint_speed: float = 1.5
    """Hard limit on commanded joint speed, rad/s. Planning fails rather than exceeding it."""
    ik_pos_tol: float = 1e-3
    ik_ori_tol: float = 1e-2


@dataclass
class PlannedTrajectory:
    q: np.ndarray
    """(T, n_dofs) joint commands including the gripper as the last column."""
    labels: List[str]
    """Waypoint name each sample is heading towards, for logging and viewing."""
    dt: float


def _min_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class IKPlanner:
    def __init__(self, arm: ArmType, gripper: GripperType, cfg: PlannerConfig, site: str = "grasp_site") -> None:
        self.xml_path = combine_arm_and_gripper_xml(arm, gripper)
        self.site = site
        self.cfg = cfg
        self.kin = Kinematics(self.xml_path, site)
        model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.nq = int(model.nq)
        self.n_arm = 6
        self.limits = model.jnt_range[: self.n_arm].copy()

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return self.kin.fk(self._pad(q_arm), self.site)

    def _pad(self, q_arm: np.ndarray) -> np.ndarray:
        """Kinematics wants a full model qpos; the finger slides do not move grasp_site."""
        q = np.zeros(self.nq)
        q[: self.n_arm] = q_arm[: self.n_arm]
        return q

    def solve(self, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray) -> Optional[np.ndarray]:
        target = np.eye(4)
        target[:3, :3] = rot
        target[:3, 3] = pos
        ok, q = self.kin.ik(
            target,
            self.site,
            init_q=self._pad(seed),
            pos_threshold=self.cfg.ik_pos_tol,
            ori_threshold=self.cfg.ik_ori_tol,
            max_iters=400,
        )
        return np.array(q[: self.n_arm]) if ok else None

    def plan(self, waypoints: List[Waypoint], q_start: np.ndarray, table_floor_z: float) -> PlannedTrajectory:
        """Interpolate between waypoints (straight line + slerp, min-jerk timing) and solve IK on every sample."""
        c = self.cfg
        dt = 1.0 / c.control_hz
        gripper = waypoints[0].gripper_after
        q_prev = np.array(q_start[: self.n_arm], dtype=float)
        pose0 = self.fk(q_prev)
        cur_pos, cur_rot = pose0[:3, 3], pose0[:3, :3]
        rows: List[np.ndarray] = []
        labels: List[str] = []

        def emit(q_arm: np.ndarray, g: float, label: str) -> None:
            rows.append(np.append(q_arm, g))
            labels.append(label)

        for wp in waypoints:
            if wp.joint_space:
                q_end = (
                    wp.q
                    if wp.q is not None
                    else self.solve(wp.pos, wp.rot, wp.ik_seed if wp.ik_seed is not None else q_prev)
                )
                if q_end is None:
                    raise ValueError(f"{wp.name}: IK failed at {np.round(wp.pos, 3)} (unreachable)")
                if np.any(q_end < self.limits[:, 0] - 1e-3) or np.any(q_end > self.limits[:, 1] + 1e-3):
                    raise ValueError(f"{wp.name}: joint-space target outside joint limits")
                dur = max(float(np.max(np.abs(q_end - q_prev))) / c.joint_move_speed, c.min_segment_s)
                n = max(int(np.ceil(dur / dt)), 2)
                q_start_seg = q_prev.copy()
                for si in _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:]):
                    q = q_start_seg + si * (q_end - q_start_seg)
                    if self.fk(q)[2, 3] < table_floor_z:
                        raise ValueError(f"{wp.name}: joint-space path dips below the table floor {table_floor_z:.3f}")
                    if np.max(np.abs(q - q_prev)) / dt > c.max_joint_speed:
                        raise ValueError(f"{wp.name}: joint-space move exceeds max_joint_speed")
                    emit(q, gripper, wp.name)
                    q_prev = q
                end_pose = self.fk(q_prev)
                cur_pos, cur_rot = end_pose[:3, 3], end_pose[:3, :3]
                gripper = wp.gripper_after
                continue
            dist = float(np.linalg.norm(wp.pos - cur_pos))
            ang = float((Rotation.from_matrix(cur_rot).inv() * Rotation.from_matrix(wp.rot)).magnitude())
            if dist > 1e-6 or ang > 1e-6:
                dur = max(dist / c.lin_speed, ang / c.ang_speed, c.min_segment_s)
                n = max(int(np.ceil(dur / dt)), 2)
                s = _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:])
                slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([cur_rot, wp.rot])))
                for si in s:
                    pos = cur_pos + si * (wp.pos - cur_pos)
                    if pos[2] < table_floor_z:
                        raise ValueError(
                            f"{wp.name}: path dips to z={pos[2]:.3f} m, below the table floor {table_floor_z:.3f}"
                        )
                    q = self.solve(pos, slerp([si]).as_matrix()[0], q_prev)
                    if q is None:
                        raise ValueError(
                            f"{wp.name}: IK failed at {np.round(pos, 3)} (unreachable or near a singularity)"
                        )
                    if np.any(q < self.limits[:, 0] - 1e-3) or np.any(q > self.limits[:, 1] + 1e-3):
                        raise ValueError(f"{wp.name}: IK solution outside joint limits at {np.round(pos, 3)}")
                    if np.max(np.abs(q - q_prev)) / dt > c.max_joint_speed:
                        raise ValueError(
                            f"{wp.name}: needs {np.max(np.abs(q - q_prev)) / dt:.2f} rad/s on a joint at {np.round(pos, 3)}; "
                            "slow the segment (lower lin_speed) or move the waypoint away from a singularity"
                        )
                    emit(q, gripper, wp.name)
                    q_prev = q
            cur_pos, cur_rot = wp.pos, wp.rot
            if wp.dwell_s > 0.0:
                n = max(int(np.ceil(wp.dwell_s / dt)), 1)
                for g in np.linspace(gripper, wp.gripper_after, n + 1)[1:]:
                    emit(q_prev, float(g), f"{wp.name}:gripper")
            gripper = wp.gripper_after
        return PlannedTrajectory(np.array(rows), labels, dt)


# --------------------------------------------------------------------------------------
# Triggers: what starts a handover
# --------------------------------------------------------------------------------------


class EnterTrigger:
    """Press Enter to pretend a person arrived. For bring-up and sim."""

    def wait(self) -> bool:
        try:
            input("Press Enter to simulate a person arriving (Ctrl-C to quit)... ")
        except EOFError:
            return False
        return True


class CameraPersonTrigger:
    """Fires once a person has been seen in ``confirm_frames`` consecutive frames.

    ``source`` is whatever cv2.VideoCapture opens: a device index (GoPro in USB webcam mode, or an HDMI
    capture card), or a URL (RTSP / UDP stream). Detection is OpenCV's built-in HOG person detector, which
    needs no extra dependency; swap ``_person_present`` for YOLO or MediaPipe if it is too weak.
    """

    def __init__(self, source: Union[int, str], confirm_frames: int = 5, min_box_height_frac: float = 0.35) -> None:
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera source {source!r}")
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._confirm = confirm_frames
        self._min_h = min_box_height_frac

    def _person_present(self, frame: np.ndarray) -> bool:
        h = frame.shape[0]
        scale = 480.0 / h
        small = self._cv2.resize(frame, None, fx=scale, fy=scale)
        boxes, _ = self._hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        # A tall box means the person is close to the camera, i.e. actually at the table.
        return any(bh / small.shape[0] >= self._min_h for (_, _, _, bh) in boxes)

    def wait(self) -> bool:
        seen = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            seen = seen + 1 if self._person_present(frame) else 0
            if seen >= self._confirm:
                return True

    def close(self) -> None:
        self._cap.release()


# --------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------


def play(robot: Robot, traj: PlannedTrajectory, on_step=None) -> None:  # noqa: ANN001
    """Stream the trajectory at its own rate. Absolute-time pacing so a slow tick does not stretch the motion."""
    t0 = time.monotonic()
    for i, cmd in enumerate(traj.q):
        robot.command_joint_pos(cmd)
        if on_step is not None:
            on_step(i, cmd)
        delay = t0 + (i + 1) * traj.dt - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def ramp_to(robot: Robot, target: np.ndarray, seconds: float, hz: float = 50.0) -> None:
    """Joint-space min-jerk move from wherever the robot is to ``target`` (arm + gripper)."""
    start = np.array(robot.get_joint_pos(), dtype=float)
    n = max(int(seconds * hz), 2)
    for si in _min_jerk(np.linspace(0.0, 1.0, n + 1)[1:]):
        robot.command_joint_pos(start + si * (target - start))
        time.sleep(1.0 / hz)


PARK_SEED = np.array([0.0, 1.2, 1.0, -1.5, 0.0, 0.0])
"""IK seed for the parked pose (top-down branch, joint1 facing the person)."""


def top_down_seed(cfg: TaskConfig) -> np.ndarray:
    """IK seed on the top-down branch (joint4 ~ -1.5; the other branch cannot hold the gripper pointing down),
    with joint1 already turned toward the gift so IK does not have to find the quarter turn."""
    return np.array([np.radians(cfg.pick_bearing_deg), 1.2, 1.0, -1.5, 0.0, 0.0])


@dataclass
class Args:
    arm: Literal["yam"] = "yam"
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
    trigger: Literal["enter", "camera", "now"] = "enter"
    camera_source: str = "0"
    """Device index or stream URL for --trigger camera."""
    once: bool = False
    """Do one handover then exit."""
    cooldown_s: float = 5.0
    task: TaskConfig = field(default_factory=TaskConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    ctrl: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)


def _report(traj: PlannedTrajectory, planner: IKPlanner) -> None:
    dur = len(traj.q) * traj.dt
    vmax = np.max(np.abs(np.diff(traj.q[:, :6], axis=0)), axis=0) / traj.dt
    zs = np.array([planner.fk(q[:6])[2, 3] for q in traj.q])
    print(f"planned {len(traj.q)} samples, {dur:.1f} s")
    print("peak joint speed (rad/s):", np.round(vmax, 2))
    print(f"lowest grasp_site z: {zs.min():.3f} m")
    seen: List[str] = []
    for lab in traj.labels:
        if lab not in seen:
            seen.append(lab)
    print("segments:", " -> ".join(seen))


def make_sim(args: Args, planner: IKPlanner) -> HandoverPhysics:
    t = args.task
    scene = SceneConfig(table_z=t.table_z, gift_size=t.gift_size, gift_mass=t.gift_mass)
    hw = _load_arm_config(ArmType.YAM)
    return HandoverPhysics(
        planner.xml_path,
        scene,
        pick_xyz(t),
        np.array(t.drop_xyz),
        kp=hw.kp,
        kd=hw.kd,
        coulomb_friction=hw.coulomb_friction,
        ctrl=args.ctrl,
    )


def run_physics(args: Args, sim: HandoverPhysics, traj: PlannedTrajectory, trigger: Optional[object]) -> bool:
    """Dynamic run; returns True if the gift was delivered and every collision check held."""
    drop = np.array(args.task.drop_xyz)
    if trigger is not None:
        trigger.wait()  # type: ignore[attr-defined]
        print("person detected -> handover")

    frames: List[np.ndarray] = []
    frame_cb = None
    if args.video:
        import mujoco

        renderer = mujoco.Renderer(sim.model, 480, 854)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.25, -0.12, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 1.3, 100.0, -30.0

        def frame_cb(model, data) -> None:  # noqa: ANN001
            renderer.update_scene(data, cam)
            frames.append(renderer.render().copy())

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.lookat[:] = [0.25, -0.12, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 100.0, -30.0
    try:
        log = sim.run(traj.q, traj.labels, traj.dt, viewer=viewer, real_time=args.viewer, frame_cb=frame_cb)
    finally:
        if viewer is not None:
            viewer.close()
            time.sleep(0.5)  # let the viewer thread finish before the model it renders is freed

    r = summarize(log, drop, sim.cfg, args.checks)
    np.set_printoptions(precision=2, suppress=True)
    c = args.ctrl
    print(
        f"\n=== tracking (PD + gravity comp; joint friction {'on' if c.joint_friction else 'off'}, "
        f"friction FF {'on' if c.friction_ff else 'off'}, ki {c.ki}) ==="
    )
    print("joint error RMS [deg]:", r["joint_err_deg_rms"])
    print("joint error max [deg]:", r["joint_err_deg_max"])
    print(f"tool-tip error: RMS {r['ee_err_mm_rms']:.1f} mm, max {r['ee_err_mm_max']:.1f} mm")
    print("=== payload ===")
    print(
        f"gift lifted {r['gift_lifted_m'] * 100:.1f} cm; max gift-to-tool offset while carried "
        f"{r['carry_gift_to_tool_mm_max']:.0f} mm"
    )
    print(
        f"gift final xyz {np.round(r['gift_final_xyz'], 3)}  drop point (x, y) {np.round(drop[:2], 3)}  "
        f"xy error {r['gift_xy_err_to_target_m'] * 1000:.0f} mm  resting on table: {r['gift_resting_on_table']}"
    )
    print("=== collision checks (worst case over every physics step) ===")
    for kind, (n, depth, pair) in r["contacts"].items():
        print(f"  {kind:13s} contacts {n:5d}  max depth {depth * 1000:5.2f} mm  {pair}")
    print(
        f"  TCP (flange) closest to gift: {r['tcp_min_clearance_m'] * 1000:.0f} mm | "
        f"grasp_site closest: {r['grasp_site_min_clearance_m'] * 1000:.0f} mm (inside the box while it holds it)"
    )
    for f in r["check_failures"]:
        print("  FAIL:", f)
    print("PASS: delivered, no collisions" if r["passed"] else "FAIL")
    if args.video:
        import imageio.v2 as iio

        iio.mimsave(args.video, frames, duration=1 / 30, loop=0)
        print(f"wrote {args.video} ({len(frames)} frames)")
    return bool(r["passed"])


def main(args: Args) -> None:
    logging.basicConfig(level=logging.WARNING)
    arm = ArmType.YAM
    gripper = GripperType(args.gripper)
    planner = IKPlanner(arm, gripper, args.planner)

    # Plan once up front: the trajectory is identical every handover.
    park_q = planner.solve(park_xyz(args.task), top_down_rotation(args.task.pick_yaw_deg), PARK_SEED)
    if park_q is None:
        raise SystemExit(f"parked pose {np.round(park_xyz(args.task), 3)} is unreachable top-down")
    waypoints = build_waypoints(args.task, park_q, planner.fk(park_q))
    floor = args.task.table_z + args.task.table_clearance
    traj = planner.plan(waypoints, park_q, floor)
    print(
        f"gift at {np.round(pick_xyz(args.task), 3)} (bearing {args.task.pick_bearing_deg:.0f} deg), "
        f"drop at {np.round(np.array(args.task.drop_xyz), 3)}, parked at {np.round(park_xyz(args.task), 3)}"
    )
    _report(traj, planner)

    # Kinematic collision check of the whole plan. A plan that fails never reaches a simulator or the robot.
    sim = make_sim(args, planner)
    fails = sim.check_plan(traj.q, traj.labels, traj.dt, args.checks)
    mon = sim._plan_monitor
    print(
        f"plan check: self-collision {mon.stats['self'].max_depth * 1000:.1f} mm, arm/table "
        f"{mon.stats['arm_table'].max_depth * 1000:.1f} mm, fingertips/table {mon.stats['finger_table'].max_depth * 1000:.1f} mm, "
        f"fingertips/gift (approach) {mon.stats['finger_gift'].max_depth * 1000:.1f} mm, "
        f"TCP-to-gift {mon.tcp_min * 1000:.0f} mm"
    )
    if fails:
        for f in fails:
            print("  PLAN REJECTED:", f)
        raise SystemExit(1)
    if args.dry_run:
        return
    if (args.viewer or args.video) and not args.physics:
        raise SystemExit("--viewer and --video need --physics")

    trigger = None
    if args.trigger == "camera":
        src: Union[int, str] = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
        trigger = CameraPersonTrigger(src)
    elif args.trigger == "enter":
        trigger = EnterTrigger()

    if args.physics:
        raise SystemExit(0 if run_physics(args, sim, traj, trigger) else 1)

    robot = get_yam_robot(
        channel=args.channel, arm_type=arm, gripper_type=gripper, sim=args.sim, zero_gravity_mode=False
    )
    rest = np.append(park_q, args.task.open_gripper)
    try:
        ramp_to(robot, rest, seconds=3.0)
        while True:
            if trigger is not None and not trigger.wait():
                break
            print("person detected -> handover")
            play(robot, traj)
            if args.once:
                break
            time.sleep(args.cooldown_s)
    except KeyboardInterrupt:
        print("interrupted; returning to park")
    finally:
        # close() zeroes torque and the arm sags, so park it first.
        try:
            ramp_to(robot, rest, seconds=3.0)
        finally:
            if hasattr(trigger, "close"):
                trigger.close()  # type: ignore[union-attr]
            robot.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
