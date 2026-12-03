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

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Callable, List, Literal, Optional, Tuple, Union

import mujoco
import numpy as np
import tyro
from gift_perception import Detection, SimGiftOracle, WristCamera, YoloGiftDetector, consensus
from handover_scene import (
    CheckConfig,
    ControlConfig,
    DisturbanceConfig,
    HandoverPhysics,
    SceneConfig,
    add_wrench_arrows,
    summarize,
)
from scipy.spatial.transform import Rotation, Slerp
from sim_camera import SimCamera, SimPersonOracle

from i2rt.motor_drivers.utils import MotorType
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
    dwell_s: float = 0.8
    """Time given to the gripper to open or close."""
    observe_height: float = 0.15
    """``--pick-mode detect``: height of the fingertip midpoint above the table at the observe pose, a top-down pose
    over the nominal pick spot from which the wrist camera looks for the gift. Higher sees more table but must stay
    inside the arm's top-down ceiling (~0.19 m at 0.45 m out)."""
    observe_hold_s: float = 1.0
    """Pause at the observe pose in a planned (sim) run, so the arm is still when the frame is taken."""


def _polar(radius: float, bearing_deg: float, z: float) -> Tuple[float, float, float]:
    b = np.radians(bearing_deg)
    return (float(radius * np.cos(b)), float(radius * np.sin(b)), z)


def pick_xyz(cfg: TaskConfig) -> np.ndarray:
    """Gripper centre while closing on the gift. ``grasp_site`` is the fingertip *ends*; the pads extend ~9 cm above
    it, so it goes a bit below the gift's centre to put the pads across its centre of mass."""
    return np.array(_polar(cfg.pick_radius, cfg.pick_bearing_deg, cfg.table_z + 0.4 * cfg.gift_size[2]))


def park_xyz(cfg: TaskConfig) -> np.ndarray:
    return np.array(_polar(cfg.park_radius, cfg.park_bearing_deg, cfg.table_z + cfg.park_z))


def park_rotation(cfg: TaskConfig) -> np.ndarray:
    """grasp_site orientation at the look pose: approach axis (+Z of the tool) along the bearing, tipped up by
    ``park_pitch_deg``; tool +X (jaw stroke) horizontal and +Y down, so the camera's image is upright."""
    forward = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )  # columns x=(0,-1,0) y=(0,0,-1) z=(1,0,0)
    tip = Rotation.from_euler("y", -cfg.park_pitch_deg, degrees=True).as_matrix()
    return Rotation.from_euler("z", cfg.park_bearing_deg, degrees=True).as_matrix() @ tip @ forward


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


def observe_xyz(cfg: TaskConfig) -> np.ndarray:
    """Fingertip midpoint at the observe pose: over the nominal pick spot."""
    p = pick_xyz(cfg)
    return np.array([p[0], p[1], cfg.table_z + cfg.observe_height])


def build_observe_waypoints(cfg: TaskConfig, park_q: np.ndarray, park_pose: np.ndarray) -> List[Waypoint]:
    """park -> observe pose (top-down over the nominal pick spot, by a joint-space sweep)."""
    return [
        Waypoint("park", park_pose[:3, 3], park_pose[:3, :3], cfg.open_gripper),
        Waypoint(
            "observe",
            observe_xyz(cfg),
            top_down_rotation(cfg.pick_yaw_deg),
            cfg.open_gripper,
            joint_space=True,
            ik_seed=top_down_seed(cfg),
        ),
    ]


def build_waypoints(
    cfg: TaskConfig,
    park_q: np.ndarray,
    park_pose: np.ndarray,
    pick: Optional[np.ndarray] = None,
    start_pose: Optional[np.ndarray] = None,
) -> List[Waypoint]:
    """park -> above gift -> grasp -> lift -> carry -> above drop -> release -> retreat -> park.

    ``pick`` overrides the nominal grasp point (a detected gift). ``start_pose`` (4x4) begins the plan at the observe
    pose instead of the park: the approach is then a straight line, since the arm is already top-down.
    """
    pick = pick_xyz(cfg) if pick is None else np.asarray(pick, float)
    drop = np.array(cfg.drop_xyz)
    up = np.array([0.0, 0.0, 1.0])
    r_pick = top_down_rotation(cfg.pick_yaw_deg)
    # Release with the jaws pointing down (or tipped forward by drop_tilt_deg) so the gift falls onto the table.
    r_drop = Rotation.from_euler("y", -cfg.drop_tilt_deg, degrees=True).as_matrix() @ top_down_rotation(0.0)
    transit = cfg.transit_height
    o = cfg.open_gripper
    if start_pose is None:
        head = [
            Waypoint("park", park_pose[:3, 3], park_pose[:3, :3], o),
            Waypoint(
                "above_pick", pick + up * cfg.approach_height, r_pick, o, joint_space=True, ik_seed=top_down_seed(cfg)
            ),
        ]
    else:
        head = [
            Waypoint("observe", start_pose[:3, 3], start_pose[:3, :3], o),
            Waypoint("above_pick", pick + up * cfg.approach_height, r_pick, o),
        ]
    return head + [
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


class SimWaitForPerson:
    """Gate for ``HandoverPhysics.run``: the wrist camera watches until a person has been seen ``confirm`` checks
    in a row. The stand-in person appears ``arrives_s`` seconds in (negative = never). ``box`` and ``seen`` hold the
    latest detection for the GIF overlay."""

    def __init__(
        self,
        sim: HandoverPhysics,
        oracle: SimPersonOracle,
        arrives_s: float,
        detect_hz: float = 5.0,
        confirm: int = 3,
    ) -> None:
        self._sim, self._oracle = sim, oracle
        self._arrives, self._period, self._confirm = arrives_s, 1.0 / detect_hz, confirm
        self._next, self._streak = 0.0, 0
        self.box: Optional[Tuple[int, int, int, int]] = None
        self.detected_at: Optional[float] = None

    def __call__(self, t: float) -> bool:
        self._sim.set_person_visible(0.0 <= self._arrives <= t)
        if t >= self._next:
            self._next = t + self._period
            self.box = self._oracle.detect()
            self._streak = self._streak + 1 if self.box else 0
        if self._streak >= self._confirm:
            self.detected_at = t
            return True
        return False


def find_gopro_ip() -> str:
    """The GoPro's address on its USB network link. The host gets 172.2X.1YZ.n and the camera is 172.2X.1YZ.51."""
    out = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"inet (172\.2\d\.1\d\d)\.\d+/", out)
    if m is None:
        raise RuntimeError("no GoPro USB network interface (172.2X.1YZ.x) found: plugged in, and in USB mode?")
    return f"{m.group(1)}.51"


class GoProStream:
    """Starts and stops the GoPro's USB webcam stream through its HTTP API (Open GoPro). The video then arrives as
    MPEG-TS over UDP on this host, at ``url``. Hero 12 Black: 720p (res 7), Linear lens (fov 4).

    ``start`` waits for the camera to be idle first and retries, because a start sent right after an exit has been
    seen to go unanswered for more than 8 s. Webcam status: 0 off, 1 idle, 2 / 3 streaming."""

    PORT = 8554
    FRAME_SIZES = {4: (854, 480), 7: (1280, 720), 12: (1920, 1080)}

    def __init__(self, ip: Optional[str] = None, res: int = 7, fov: int = 4) -> None:
        self.ip = ip or find_gopro_ip()
        self._res, self._fov = res, fov
        self.url = f"udp://@0.0.0.0:{self.PORT}"
        self.frame_size = self.FRAME_SIZES[res]

    def _get(self, path: str, timeout: float = 8.0) -> dict:
        with urllib.request.urlopen(f"http://{self.ip}:8080{path}", timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")

    def _status(self) -> Optional[int]:
        try:
            return int(self._get("/gopro/webcam/status", timeout=3.0)["status"])
        except (OSError, ValueError, KeyError):
            return None

    def _wait_status(self, wanted: Tuple[int, ...], seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._status() in wanted:
                return True
            time.sleep(0.5)
        return False

    def start(self) -> None:
        self.stop()  # a clean slate if an earlier run left the camera streaming
        if not self._wait_status((0, 1), 15.0):
            raise RuntimeError("the GoPro did not go idle (is it plugged in, and in USB mode?)")
        path = f"/gopro/webcam/start?res={self._res}&fov={self._fov}&port={self.PORT}&protocol=TS"
        for attempt in range(1, 4):
            try:
                resp = self._get(path)
            except (OSError, ValueError) as e:
                resp = {"error": repr(e)}
            if resp.get("error", 1) == 0:
                break
            print(f"GoPro start attempt {attempt} failed ({resp}); retrying")
            self.stop()
            self._wait_status((0, 1), 10.0)
        else:
            raise RuntimeError("the GoPro would not start the webcam stream after 3 attempts")
        if not self._wait_status((2, 3), 10.0):
            raise RuntimeError("the GoPro accepted the start request but is not streaming")

    def stop(self) -> None:
        for path in ("/gopro/webcam/stop", "/gopro/webcam/exit"):
            try:
                self._get(path)
            except (OSError, ValueError):
                pass  # unplugged or already idle: nothing to stop


class CameraPersonTrigger:
    """Fires once a person has been seen in ``confirm_frames`` consecutive frames.

    ``source`` is a device index (webcam, HDMI capture card) read with cv2.VideoCapture, or a ``udp://`` / ``rtsp://``
    URL (a GoPro). A URL is read through an ``ffmpeg`` subprocess, which allows a short stream probe (first frame in
    about 1.6 s, against 6.7 s through OpenCV) and, unlike OpenCV, can be killed and restarted when the stream
    freezes. Frames are scaled to ``frame_size``. Without ``ffmpeg`` on PATH it falls back to OpenCV.

    ``detector`` is ``"yolo"`` (Ultralytics, COCO class 0 = person; install ``ultralytics`` yourself, it is AGPL-3.0
    and not a repo dependency) or ``"hog"`` (OpenCV's built-in full-body detector, no extra dependency, weak). With
    ``preview`` a window shows the boxes (needs a display).

    A background thread keeps only the newest frame, so a slow detector skips frames instead of falling behind. If no
    new frame arrives for ``stall_timeout_s`` a warning is printed, nothing fires, and (ffmpeg mode) the reader is
    restarted every ``stall_timeout_s`` until frames return.
    """

    def __init__(
        self,
        source: Union[int, str],
        detector: str = "hog",
        confirm_frames: int = 5,
        min_box_height_frac: float = 0.35,
        yolo_model: str = "yolov8n.pt",
        yolo_conf: float = 0.5,
        preview: bool = False,
        stall_timeout_s: float = 3.0,
        clear_s: float = 2.0,
        frame_size: Tuple[int, int] = (1280, 720),
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._source, self._size = source, frame_size
        self._ffmpeg = (
            isinstance(source, str) and source.startswith(("udp://", "rtsp://")) and shutil.which("ffmpeg") is not None
        )
        self._proc: Optional[subprocess.Popen] = None
        self._cap = None
        if self._ffmpeg:
            self._spawn()
        else:
            if isinstance(source, str) and source.startswith(("udp://", "rtsp://")):
                print("WARNING: ffmpeg not found; reading the stream through OpenCV (slow start, no reconnect)")
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    "fflags;nobuffer|flags;low_delay|fifo_size;5000000|overrun_nonfatal;1",
                )
            self._cap = (
                cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) else cv2.VideoCapture(source)
            )
            if not self._cap.isOpened():
                raise RuntimeError(f"cannot open camera source {source!r}")
        self._confirm = confirm_frames
        self._min_h = min_box_height_frac
        self._preview = preview
        self._stall_s, self._clear_s = stall_timeout_s, clear_s
        self._yolo = None
        self._hog = None
        if detector == "yolo":
            from ultralytics import YOLO

            self._yolo = YOLO(yolo_model)  # downloads the weights on first use
            self._conf = yolo_conf
            self._yolo.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)  # warm-up: the first call is slow
        else:
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._frame: Optional[np.ndarray] = None
        self._count, self._seen = 0, 0
        self._last_frame_t = self._last_restart = time.monotonic()
        self._stalled = False
        self._stop = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    # -- frame source ----------------------------------------------------------------------

    def _spawn(self) -> None:
        url = str(self._source)
        if "?" not in url and url.startswith("udp://"):
            url += "?fifo_size=5000000&overrun_nonfatal=1"
        w, h = self._size
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "fatal",  # fatal: hides the harmless mid-GOP "non-existing PPS"
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-probesize", "100000", "-analyzeduration", "500000",
            "-i", url, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]  # fmt: skip
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def _restart(self) -> None:
        self._last_restart = time.monotonic()
        old = self._proc
        if old is not None:
            old.kill()  # the reader's blocked read then returns short and it picks up the new process
            old.wait()
        self._spawn()

    def _read_loop(self) -> None:
        w, h = self._size
        n = w * h * 3
        while not self._stop:
            if self._ffmpeg:
                proc = self._proc
                data = proc.stdout.read(n) if proc is not None and proc.stdout is not None else b""
                if len(data) == n:
                    self._frame = np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
                    self._last_frame_t, self._count = time.monotonic(), self._count + 1
                else:
                    time.sleep(0.05)  # EOF: ffmpeg exited or is being restarted
            else:
                ok, frame = self._cap.read()  # type: ignore[union-attr]
                if ok:
                    self._frame, self._last_frame_t, self._count = frame, time.monotonic(), self._count + 1
                else:
                    time.sleep(0.01)

    def _next_frame(self) -> np.ndarray:
        """The newest frame not yet processed. Blocks (warning once) while the camera is silent."""
        while True:
            if self._count != self._seen and self._frame is not None:
                self._seen = self._count
                if self._stalled:
                    print("camera frames resumed")
                    self._stalled = False
                return self._frame
            now = time.monotonic()
            if now - self._last_frame_t > self._stall_s:
                if not self._stalled:
                    print(f"WARNING: no camera frame for {self._stall_s:.0f} s; not triggering until it recovers")
                    self._stalled = True
                if self._ffmpeg and now - self._last_restart > self._stall_s:
                    print("restarting the video reader")
                    self._restart()
            time.sleep(0.005)

    # -- detection -------------------------------------------------------------------------

    def _boxes(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Person boxes (x0, y0, x1, y1) in pixels."""
        if self._yolo is not None:
            res = self._yolo.predict(frame, classes=[0], conf=self._conf, verbose=False)[0]
            return [tuple(int(v) for v in b) for b in res.boxes.xyxy.cpu().numpy()]  # type: ignore[misc]
        scale = 480.0 / frame.shape[0]
        small = self._cv2.resize(frame, None, fx=scale, fy=scale)
        found, _ = self._hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)  # type: ignore[union-attr]
        return [(int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale)) for x, y, w, h in found]

    def _person_present(self, frame: np.ndarray) -> bool:
        boxes = self._boxes(frame)
        # A tall box means the person is close to the camera, i.e. actually at the table.
        ok = [b for b in boxes if (b[3] - b[1]) / frame.shape[0] >= self._min_h]
        if self._preview:
            frame = frame.copy()
            for x0, y0, x1, y1 in boxes:
                good = (x0, y0, x1, y1) in ok
                self._cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0) if good else (0, 165, 255), 2)
            self._cv2.imshow("person trigger", frame)
            self._cv2.waitKey(1)
        return bool(ok)

    def grab(self, after: float, timeout_s: float = 5.0) -> np.ndarray:
        """The next frame that *arrived* after ``after`` (a ``time.monotonic()`` stamp) and has not been returned yet.

        For a still taken once the arm has stopped: pass the time it stopped plus the camera's latency (~0.4 s over
        the GoPro's USB stream), so a frame still showing the arm in motion is never used."""
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self._count != self._seen and self._frame is not None and self._last_frame_t > after:
                self._seen = self._count
                return self._frame.copy()
            time.sleep(0.005)
        raise TimeoutError(f"no camera frame within {timeout_s:.0f} s")

    def wait(self) -> bool:
        seen = 0
        while True:
            seen = seen + 1 if self._person_present(self._next_frame()) else 0
            if seen >= self._confirm:
                return True

    def wait_clear(self) -> None:
        """Return once no person has been in view for ``clear_s`` seconds, so one person cannot trigger twice."""
        clear_since: Optional[float] = None
        while True:
            if self._person_present(self._next_frame()):
                clear_since = None
            else:
                clear_since = clear_since if clear_since is not None else time.monotonic()
                if time.monotonic() - clear_since >= self._clear_s:
                    return

    def close(self) -> None:
        self._stop = True
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
        self._reader.join(timeout=1.0)
        if self._cap is not None and not self._reader.is_alive():  # releasing under a blocked read() can crash
            self._cap.release()
        if self._preview:
            self._cv2.destroyAllWindows()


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


PARK_SEED = np.array([0.0, 0.2, 0.3, 0.1, 0.0, 0.0])
"""IK seed for the look pose: the arm nearly stretched out toward the person."""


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
    trigger: Literal["enter", "camera", "now", "sim"] = "enter"
    """What starts a handover. ``sim`` (with --physics): the sim wrist camera watches the look pose until the stand-in
    person appears (--person-arrives-s)."""
    person_arrives_s: float = 3.0
    """With --trigger sim: simulated seconds until the person steps in front of the table (negative = never)."""
    wait_timeout_s: float = 30.0
    """With --trigger sim: give up waiting after this many simulated seconds."""
    camera_source: str = "0"
    gopro: bool = False
    """Start the GoPro's USB webcam stream, use it as the camera for --trigger camera (implied), and stop it on exit.
    The camera's address is found from its USB network link; override with --gopro-ip."""
    gopro_ip: Optional[str] = None
    detector: Literal["hog", "yolo"] = "hog"
    """Person detector for --trigger camera. ``yolo`` needs ``pip install ultralytics`` (AGPL-3.0)."""
    yolo_model: str = "yolov8n.pt"
    yolo_conf: float = 0.5
    min_person_height_frac: float = 0.35
    """A person counts only when their box is at least this fraction of the frame height."""
    preview: bool = False
    snaps: Optional[str] = None
    """With --physics: save labelled wrist-camera frames of the run into this directory (JPEG, plus a contact sheet)."""
    snap_period_s: float = 1.0
    """Simulated seconds between --snaps frames."""
    """Show the camera with detection boxes in a window (needs a display)."""
    """Device index or stream URL for --trigger camera."""
    once: bool = False
    """Do one handover then exit."""
    pick_mode: Literal["fixed", "detect"] = "fixed"
    """``fixed``: grasp at the configured spot. ``detect``: go to the observe pose over it, find the gift in the wrist
    camera, and grasp where it is (sim: the segmentation oracle; hardware: YOLO, needs --gift-classes)."""
    gift_classes: Tuple[str, ...] = ()
    """Class name(s) the detector reports for the gift, e.g. ``--gift-classes cup``. No default: COCO has no 'gift'."""
    gift_model: str = "yolov8n.pt"
    """Detector weights; use a fine-tuned model if the gift is not a COCO class."""
    gift_conf: float = 0.35
    detect_frames: int = 7
    """Frames examined at the observe pose; at least 3 must agree (within 20 px)."""
    max_pick_offset: float = 0.08
    """Refuse a detection farther than this (m) from the nominal pick spot: a wrong object or a bad calibration."""
    confirm_pick: bool = True
    """Hardware: print the detected position and wait for Enter before moving to it (n aborts)."""
    settle_s: float = 0.6
    """Hardware: wait this long after the arm reaches the observe pose, plus the camera latency, before the still."""
    camera_latency_s: float = 0.4
    detect_snaps: Optional[str] = None
    """Save the annotated observe frame of each detection into this directory."""
    sim_gift_offset: Tuple[float, float] = (0.0, 0.0)
    """Sim only: move the *true* gift by (x, y) metres from the nominal spot, to test that detection follows it."""
    camera: WristCamera = field(default_factory=WristCamera)
    """Wrist-camera mount and intrinsics. The defaults are the simulated camera; calibrate for a real GoPro."""
    cooldown_s: float = 5.0
    task: TaskConfig = field(default_factory=TaskConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    ctrl: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    dist: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    """External wrench on the gripper (--dist.force-std N, --dist.torque-std N m, per axis); off by default."""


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


def make_sim(args: Args, planner: IKPlanner, pick: Optional[np.ndarray] = None) -> HandoverPhysics:
    t = args.task
    scene = SceneConfig(table_z=t.table_z, gift_size=t.gift_size, gift_mass=t.gift_mass)
    hw = _load_arm_config(ArmType.YAM)
    return HandoverPhysics(
        planner.xml_path,
        scene,
        pick_xyz(t) if pick is None else pick,
        np.array(t.drop_xyz),
        kp=hw.kp,
        kd=hw.kd,
        coulomb_friction=hw.coulomb_friction,
        ctrl=args.ctrl,
        torque_limits=np.array([MotorType.get_motor_constants(t).TORQUE_MAX for _, t in hw.motor_list]),
        dist=args.dist,
    )


def run_physics(args: Args, sim: HandoverPhysics, traj: PlannedTrajectory, trigger: Optional[object]) -> bool:
    """Dynamic run; returns True if the gift was delivered and every collision check held."""
    drop = np.array(args.task.drop_xyz)
    if trigger is not None:
        print("waiting for a person ...", flush=True)
        trigger.wait()  # type: ignore[attr-defined]
        print("person detected -> handover", flush=True)
    wrist = gate = None
    if args.trigger == "sim":
        wrist = SimCamera(sim, "wrist_cam")
        gate = SimWaitForPerson(sim, SimPersonOracle(wrist), args.person_arrives_s)
    sim.set_person_visible(args.trigger != "sim")  # in sim mode the person is absent until they "arrive"

    frames: List[np.ndarray] = []
    frame_cb = None
    renderer = snap_cam = None
    if args.video:
        import mujoco

        renderer = mujoco.Renderer(sim.model, 480, 854)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.25, -0.12, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 1.3, 100.0, -30.0

        import cv2

        body = sim.model.body(args.dist.body).id
        show_wrench = args.dist.force_std > 0 or args.dist.torque_std > 0

        def frame_cb(model, data) -> None:  # noqa: ANN001
            renderer.update_scene(data, cam)
            if show_wrench:
                add_wrench_arrows(renderer.scene, data.xipos[body], sim.wrench)
            img = renderer.render().copy()
            if wrist is not None:  # picture-in-picture: what the wrist camera sees right now
                small = cv2.resize(wrist.read().image, (284, 160))
                if gate is not None and gate.detected_at is None:
                    box, scale = gate.box, 284 / 640
                else:
                    box, scale = SimPersonOracle(wrist).detect(), 284 / 640
                state = "waiting" if gate is not None and gate.detected_at is None and box is None else "PERSON"
                if box is not None:
                    x0, y0, x1, y1 = (int(v * scale) for v in box)
                    cv2.rectangle(small, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(small, f"wrist cam: {state}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                img[img.shape[0] - 170 : img.shape[0] - 10, 10:294] = small
            if show_wrench:
                f, t = sim.wrench[:3], sim.wrench[3:]
                for k, (txt, col) in enumerate(
                    [
                        (
                            f"force  [{f[0]:+5.1f} {f[1]:+5.1f} {f[2]:+5.1f}] N   |F| {np.linalg.norm(f):4.1f}",
                            (255, 140, 0),
                        ),
                        (
                            f"torque [{t[0]:+5.2f} {t[1]:+5.2f} {t[2]:+5.2f}] Nm  |T| {np.linalg.norm(t):4.2f}",
                            (90, 140, 255),
                        ),
                    ]
                ):
                    org = (12, 26 + 24 * k)
                    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
            frames.append(img)

    snaps: List[Tuple[str, np.ndarray]] = []
    if args.snaps:
        import cv2

        snap_cam = wrist or SimCamera(sim, "wrist_cam")
        inner_cb, next_snap = frame_cb, [0.0]

        def frame_cb(model, data) -> None:  # noqa: ANN001
            if inner_cb is not None:
                inner_cb(model, data)
            t = float(data.time)
            if t < next_snap[0]:
                return
            next_snap[0] = t + args.snap_period_s
            start = gate.detected_at if gate is not None and gate.detected_at is not None else None
            if gate is not None and start is None:
                label = "waiting"
            else:
                i = round((t - (start or 0.0) - 1.0) / traj.dt)  # run() settles 1 s before the plan
                label = "settle" if i < 0 else traj.labels[i] if i < len(traj.labels) else "tail"
            img = snap_cam.read().image.copy()
            text = f"t={t:5.1f}s  {label}"
            cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            snaps.append((label, img))

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.lookat[:] = [0.25, -0.12, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 100.0, -30.0
    try:
        log = sim.run(
            traj.q,
            traj.labels,
            traj.dt,
            viewer=viewer,
            real_time=args.viewer,
            frame_cb=frame_cb,
            gate=gate,
            gate_timeout_s=args.wait_timeout_s,
        )
    except TimeoutError as e:
        print(f"waiting at the look pose: {e}; no handover started (correct when nobody is there)")
        return True
    finally:
        for c in (renderer, wrist, snap_cam):  # close the GL contexts now, not at garbage collection
            if c is not None:
                c.close()
        if viewer is not None:
            viewer.close()
            time.sleep(0.5)  # let the viewer thread finish before the model it renders is freed

    if gate is not None:
        print(f"person confirmed by the wrist camera {gate.detected_at:.1f} s after start -> handover")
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
    if r["gains_clipped"]:
        print("gains clipped to the MIT range:", ", ".join(r["gains_clipped"]))
    if r["wrench_rms"] is not None and r["wrench_rms"].any():
        print(
            f"disturbance injected: force RMS {np.round(r['wrench_rms'][:3], 2)} N, "
            f"torque RMS {np.round(r['wrench_rms'][3:], 3)} N m (per axis x, y, z)"
        )
    print(
        "peak torque / motor limit per joint:",
        np.round(r["torque_util_max"], 2),
        "| steps clipped:",
        np.round(100 * r["torque_sat_frac"], 1),
        "%",
    )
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
    if args.snaps and snaps:
        import os

        import imageio.v2 as iio

        os.makedirs(args.snaps, exist_ok=True)
        for k, (_, img) in enumerate(snaps):
            iio.imwrite(os.path.join(args.snaps, f"frame_{k:02d}.jpg"), img, quality=85)
        cols = 4
        pad = [np.zeros_like(snaps[0][1])] * (-len(snaps) % cols)
        tiles = [im for _, im in snaps] + pad
        rows = [np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]
        iio.imwrite(os.path.join(args.snaps, "contact_sheet.jpg"), np.vstack(rows), quality=85)
        print(f"wrote {len(snaps)} wrist-camera frames and contact_sheet.jpg to {args.snaps}")
    if args.video:
        import imageio.v2 as iio

        iio.mimsave(args.video, frames, duration=1 / 30, loop=0)
        print(f"wrote {args.video} ({len(frames)} frames)")
    return bool(r["passed"])


def _numbered(path: str, k: int) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}_{k}{ext}"


def run_physics_loop(args: Args, sim: HandoverPhysics, traj: PlannedTrajectory, trigger: Optional[object]) -> bool:
    """With a camera trigger: wait for a person, run the handover, wait ``cooldown_s``, wait for the scene to clear,
    repeat until Ctrl-C (or one run with --once). Any other trigger runs once. True if every run passed."""
    looping = args.trigger == "camera" and not args.once
    ok_all, k = True, 0
    try:
        while True:
            k += 1
            run_args = replace(args, video=_numbered(args.video, k)) if looping and args.video else args
            ok_all = run_physics(run_args, sim, traj, trigger) and ok_all
            if not looping:
                break
            print(f"run {k} {'passed' if ok_all else 'had a failure'}; cooling down {args.cooldown_s:.0f} s ...")
            time.sleep(args.cooldown_s)
            trigger.wait_clear()  # type: ignore[union-attr]
            print("scene clear; waiting for the next person (Ctrl-C to quit)")
    except KeyboardInterrupt:
        print("interrupted")
    return ok_all


def _floor(args: Args) -> float:
    return args.task.table_z + args.task.table_clearance


def plan_observe(args: Args, planner: IKPlanner, park_q: np.ndarray) -> PlannedTrajectory:
    """park -> observe pose. Ends top-down over the nominal pick spot; ``traj.q[-1, :6]`` is the observe pose."""
    wps = build_observe_waypoints(args.task, park_q, planner.fk(park_q))
    return planner.plan(wps, park_q, _floor(args))


def plan_pick_leg(args: Args, planner: IKPlanner, q_obs: np.ndarray, pick: np.ndarray) -> PlannedTrajectory:
    """observe pose -> grasp at ``pick`` -> carry -> drop -> park."""
    park_q = planner.solve(park_xyz(args.task), park_rotation(args.task), PARK_SEED)
    wps = build_waypoints(args.task, park_q, planner.fk(park_q), pick=pick, start_pose=planner.fk(q_obs))
    return planner.plan(wps, q_obs, _floor(args))


def join(first: PlannedTrajectory, hold_s: float, second: PlannedTrajectory) -> PlannedTrajectory:
    """``first``, a pause at its last pose, then ``second`` (which must start there)."""
    n = round(hold_s / first.dt)
    hold = np.repeat(first.q[-1:], n, axis=0)
    return PlannedTrajectory(
        np.concatenate([first.q, hold, second.q]), first.labels + ["observe_hold"] * n + second.labels, first.dt
    )


def plan_handover(args: Args) -> Tuple[IKPlanner, np.ndarray, PlannedTrajectory]:
    """Plan once up front. Fixed mode: the trajectory is identical every handover. Detect mode: the *nominal* plan,
    which checks the geometry (reachability, collisions); the real pick leg is planned after the gift is found."""
    planner = IKPlanner(ArmType.YAM, GripperType(args.gripper), args.planner)
    park_q = planner.solve(park_xyz(args.task), park_rotation(args.task), PARK_SEED)
    if park_q is None:
        raise SystemExit(f"parked pose {np.round(park_xyz(args.task), 3)} is unreachable pointing at the person")
    if args.pick_mode == "detect":
        obs = plan_observe(args, planner, park_q)
        leg = plan_pick_leg(args, planner, obs.q[-1, :6], pick_xyz(args.task))
        return planner, park_q, join(obs, args.task.observe_hold_s, leg)
    waypoints = build_waypoints(args.task, park_q, planner.fk(park_q))
    return planner, park_q, planner.plan(waypoints, park_q, _floor(args))


# --------------------------------------------------------------------------------------
# Perception-driven pick
# --------------------------------------------------------------------------------------


@dataclass
class Localisation:
    pick: Optional[np.ndarray]
    """Grasp point in the base frame, or None (see ``reason``)."""
    det: Optional[Detection]
    frame: Optional[np.ndarray]
    offset: float = 0.0
    """Horizontal distance from the nominal pick spot, m."""
    reason: str = ""


def localise(
    args: Args, planner: IKPlanner, grab: Callable[[], Tuple[np.ndarray, np.ndarray]], detector: object
) -> Localisation:
    """Look at the gift from the (stationary) observe pose and turn the detection into a grasp point.

    ``grab()`` returns a fresh BGR frame and the arm's joint angles when it was taken. Several frames must agree; the
    pixel is cast through the camera model onto the gift's mid-height plane."""
    t = args.task
    dets, frame, q = [], None, None
    for _ in range(args.detect_frames):
        frame, q = grab()
        dets.append(detector.detect(frame))  # type: ignore[attr-defined]
    det = consensus(dets, min_count=3)
    if det is None:
        return Localisation(
            None,
            None,
            frame,
            reason=f"no stable gift detection ({sum(d is not None for d in dets)}/{len(dets)} frames)",
        )
    ground = args.camera.pixel_to_plane(*det.center, frame.shape, planner.fk(q), t.table_z + 0.5 * t.gift_size[2])  # type: ignore[union-attr]
    if ground is None:
        return Localisation(None, det, frame, reason="the detection's ray does not reach the table")
    nominal = pick_xyz(t)
    pick = np.array([ground[0], ground[1], nominal[2]])
    off = float(np.linalg.norm(pick[:2] - nominal[:2]))
    if off > args.max_pick_offset:
        return Localisation(
            None,
            det,
            frame,
            off,
            f"detected {off * 100:.1f} cm from the nominal spot (limit {args.max_pick_offset * 100:.0f} cm)",
        )
    return Localisation(pick, det, frame, off)


def _save_detection(args: Args, loc: Localisation, k: int) -> None:
    if args.detect_snaps is None or loc.frame is None:
        return
    import cv2

    img = loc.frame.copy()
    if loc.det is not None:
        x0, y0, x1, y1 = (int(v) for v in loc.det.box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.circle(img, (int(loc.det.center[0]), int(loc.det.center[1])), 4, (0, 0, 255), -1)
    note = loc.reason or f"pick {np.round(loc.pick, 3).tolist()} ({loc.offset * 100:.1f} cm from nominal)"
    cv2.putText(img, note, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    os.makedirs(args.detect_snaps, exist_ok=True)
    path = os.path.join(args.detect_snaps, f"observe_{k:03d}.jpg")
    cv2.imwrite(path, img)
    print(f"saved {path}")


def _detector(args: Args, truth: Optional[HandoverPhysics]) -> Tuple[object, Optional[SimCamera]]:
    """Sim: the segmentation oracle on the truth scene's wrist camera. Hardware: YOLO on the gift class(es)."""
    if truth is not None:
        cam = SimCamera(truth, "wrist_cam")
        return SimGiftOracle(cam), cam
    try:
        return YoloGiftDetector(args.gift_model, args.gift_classes, args.gift_conf), None
    except ValueError as e:
        raise SystemExit(str(e)) from e


def _true_pick(args: Args) -> np.ndarray:
    return pick_xyz(args.task) + np.array([args.sim_gift_offset[0], args.sim_gift_offset[1], 0.0])


def _report_localisation(loc: Localisation, truth: Optional[np.ndarray] = None) -> None:
    if loc.pick is None:
        print(f"gift NOT located: {loc.reason}")
        return
    msg = f"gift located at {np.round(loc.pick, 3)} ({loc.offset * 100:.1f} cm from nominal, conf {loc.det.conf:.2f})"  # type: ignore[union-attr]
    if truth is not None:
        msg += f"; true {np.round(truth, 3)}, error {np.linalg.norm(loc.pick[:2] - truth[:2]) * 1000:.1f} mm"
    print(msg)


def run_physics_detect(args: Args, planner: IKPlanner, park_q: np.ndarray, trigger: Optional[object]) -> bool:
    """End-to-end in simulation: the true gift sits at nominal + --sim-gift-offset; the arm observes from above, the
    oracle finds it in the rendered wrist image, the pick leg is planned toward the detection, and the dynamic run
    judges the delivery."""
    obs = plan_observe(args, planner, park_q)
    q_obs = obs.q[-1, :6]
    truth_pick = _true_pick(args)
    sim = make_sim(args, planner, truth_pick)
    detector, cam = _detector(args, sim)
    try:
        sim.reset(q_obs, args.task.open_gripper)
        loc = localise(args, planner, lambda: (cam.read().image[..., ::-1].copy(), q_obs), detector)  # type: ignore[union-attr]
    finally:
        cam.close()  # type: ignore[union-attr]
    _save_detection(args, loc, 1)
    _report_localisation(loc, truth_pick)
    if loc.pick is None:
        return False
    full = join(obs, args.task.observe_hold_s, plan_pick_leg(args, planner, q_obs, loc.pick))
    fails = sim.check_plan(full.q, full.labels, full.dt, args.checks)
    for f in fails:
        print("  PLAN REJECTED:", f)
    if fails:
        return False
    return run_physics_loop(args, sim, full, trigger)


def run_detect_hardware(
    args: Args,
    robot: Robot,
    planner: IKPlanner,
    park_q: np.ndarray,
    trigger: Optional[object],
    camera: Optional[object],
) -> None:
    """Parked -> (person) -> observe pose -> find the gift -> plan, check, execute the pick/carry/drop/return."""
    rest = np.append(park_q, args.task.open_gripper)
    obs = plan_observe(args, planner, park_q)
    q_obs = obs.q[-1, :6]
    truth = make_sim(args, planner, _true_pick(args)) if args.sim else None
    detector, sim_cam = _detector(args, truth)
    if truth is not None:
        truth.reset(q_obs, args.task.open_gripper)
    k = 0
    try:
        while True:
            if trigger is not None and not trigger.wait():  # type: ignore[attr-defined]
                break
            k += 1
            print("person detected -> observe pose", flush=True)
            play(robot, obs)
            time.sleep(args.settle_s)
            t_still = time.monotonic() + args.camera_latency_s

            def grab(t_still: float = t_still) -> Tuple[np.ndarray, np.ndarray]:
                q = np.array(robot.get_joint_pos(), dtype=float)[:6]
                if truth is not None:
                    truth.reset(q, args.task.open_gripper)
                    return sim_cam.read().image[..., ::-1].copy(), q  # type: ignore[union-attr]
                return camera.grab(after=t_still), q  # type: ignore[union-attr]

            loc = localise(args, planner, grab, detector)
            _save_detection(args, loc, k)
            _report_localisation(loc, _true_pick(args) if args.sim else None)
            leg = None
            if loc.pick is not None:
                t0 = time.monotonic()
                leg = plan_pick_leg(args, planner, q_obs, loc.pick)
                check = make_sim(args, planner, loc.pick)
                fails = check.check_plan(leg.q, leg.labels, leg.dt, args.checks)
                print(f"pick leg planned and checked in {time.monotonic() - t0:.1f} s")
                for f in fails:
                    print("  PLAN REJECTED:", f)
                if fails:
                    leg = None
            if leg is not None and args.confirm_pick and not args.sim:
                if input("Enter to pick at the detected position, n to abort: ").strip().lower().startswith("n"):
                    leg = None
            if leg is None:
                print("not picking; returning to park")
                ramp_to(robot, rest, seconds=3.0)
            else:
                play(robot, leg)
            if args.once:
                break
            time.sleep(args.cooldown_s)
            if hasattr(trigger, "wait_clear"):
                trigger.wait_clear()  # type: ignore[union-attr]
    finally:
        if sim_cam is not None:
            sim_cam.close()


def _serve(
    args: Args,
    planner: IKPlanner,
    arm: ArmType,
    gripper: GripperType,
    sim: HandoverPhysics,
    park_q: np.ndarray,
    traj: PlannedTrajectory,
    gopro: Optional[GoProStream] = None,
) -> None:
    trigger = None
    camera = None
    if args.trigger == "camera" or (args.pick_mode == "detect" and not args.sim and not args.physics):
        src: Union[int, str] = int(args.camera_source) if args.camera_source.isdigit() else args.camera_source
        camera = CameraPersonTrigger(
            src,
            detector=args.detector,
            min_box_height_frac=args.min_person_height_frac,
            yolo_model=args.yolo_model,
            yolo_conf=args.yolo_conf,
            preview=args.preview,
            frame_size=gopro.frame_size if gopro is not None else (1280, 720),
        )
        if args.trigger == "camera":
            trigger = camera
    if args.trigger == "enter":
        trigger = EnterTrigger()

    if args.physics:
        try:
            if args.pick_mode == "detect":
                raise SystemExit(0 if run_physics_detect(args, planner, park_q, trigger) else 1)
            raise SystemExit(0 if run_physics_loop(args, sim, traj, trigger) else 1)
        finally:
            if hasattr(trigger, "close"):
                trigger.close()  # type: ignore[union-attr]  # kills the ffmpeg reader

    robot = get_yam_robot(
        channel=args.channel, arm_type=arm, gripper_type=gripper, sim=args.sim, zero_gravity_mode=False
    )
    rest = np.append(park_q, args.task.open_gripper)
    try:
        ramp_to(robot, rest, seconds=3.0)
        if args.pick_mode == "detect":
            run_detect_hardware(args, robot, planner, park_q, trigger, camera)
            return
        while True:
            if trigger is not None and not trigger.wait():
                break
            print("person detected -> handover")
            play(robot, traj)
            if args.once:
                break
            time.sleep(args.cooldown_s)
            if hasattr(trigger, "wait_clear"):
                trigger.wait_clear()  # type: ignore[union-attr]
    except KeyboardInterrupt:
        print("interrupted; returning to park")
    finally:
        # close() zeroes torque and the arm sags, so park it first.
        try:
            ramp_to(robot, rest, seconds=3.0)
        finally:
            if camera is not None:
                camera.close()
            elif hasattr(trigger, "close"):
                trigger.close()  # type: ignore[union-attr]
            robot.close()


def main(args: Args) -> None:
    logging.basicConfig(level=logging.WARNING)
    arm = ArmType.YAM
    gripper = GripperType(args.gripper)
    planner, park_q, traj = plan_handover(args)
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

    gopro = None
    try:
        if args.gopro:
            gopro = GoProStream(args.gopro_ip)
            print(f"starting the GoPro webcam stream at {gopro.ip} ...")
            gopro.start()
            args.trigger, args.camera_source = "camera", gopro.url
        _serve(args, planner, arm, gripper, sim, park_q, traj, gopro)
    finally:
        if gopro is not None:
            gopro.stop()
            print("GoPro stream stopped")


if __name__ == "__main__":
    main(tyro.cli(Args))
