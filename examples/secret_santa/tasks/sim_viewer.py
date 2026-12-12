"""Watch both arms in MuJoCo's viewer: scene_1's two-arm table, each arm posed by the joints its Jetson process reports.

It only reads ``get_state`` over the link, so it runs beside ``two-arm-handover`` in the simulation, in a rehearsal
(``--hardware.sim-robots``) or on the real arms, on the Jetson or on the PC. Nothing is simulated here: each arm takes
the joints it reports, and its gift rides in the gripper while the gripper is closed and stays where it was let go.
On macOS MuJoCo's viewer needs ``mjpython`` (installed with the ``mujoco`` package):
``mjpython runner.py sim-viewer``. ``--frames-dir`` renders without a window instead, one PNG a second.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, Tuple

import mujoco
import numpy as np
import tyro
from core.arm_profile import ArmProfile, get_arm_profile
from core.recording import point_overview_camera
from core.scene import build_scene
from core.station import ArmStation
from link.protocol import SIDE_PORTS, Side, StateMessage

from i2rt.robots.utils import GripperType
from tasks.gift_handover import _polar
from tasks.hand_handover import (
    GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION,
    GIFT_SIZE_METRES,
    OUTER_PICK_BEARING_DEG,
)
from tasks.layouts import scene_1_layout, scene_config_for

BASE_Y = {"left": 0.40, "right": -0.40}
"""scene_1's two arms, 0.80 m apart, the left at +y; both face +x, toward their people."""
REFRESH_HZ = 30.0
GRIPPER_CLOSED_BELOW = 0.5
VIEW_LOOKAT = (0.35, 0.0, 0.0)
VIEW_DISTANCE = 1.9
VIEW_AZIMUTH_DEGREES = 0.0
VIEW_ELEVATION_DEGREES = -40.0


@dataclass
class Args:
    jetson: str = "127.0.0.1"
    """Where the arms' Jetson processes run."""
    arms: Tuple[Side, ...] = ("left", "right")
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Must match the Jetson's."""
    frames_dir: Optional[Path] = None
    """Render without a window, one PNG a second, into this folder (to check it without a display)."""
    seconds: Optional[float] = None
    """Stop after this long. None: until the window is closed, or Ctrl-C."""


def pick_world_xyz(side: Side, gift_height: float) -> np.ndarray:
    """Where the side's gift starts: at its outer bearing (the left arm mirrors the right), in the world frame."""
    bearing = OUTER_PICK_BEARING_DEG if side == "right" else -OUTER_PICK_BEARING_DEG
    return np.array(_polar(0.30, bearing, gift_height / 2)) + [0.0, BASE_Y[side], 0.0]


def build_two_arm_scene(profile: ArmProfile, sides: Tuple[Side, ...]) -> Tuple[mujoco.MjModel, List[ArmStation]]:
    ordered = [side for side in ("left", "right") if side in sides]
    stations = [
        ArmStation(
            profile,
            pick_xyz=pick_world_xyz(side, GIFT_SIZE_METRES[2]),
            drop_xyz=pick_world_xyz(side, GIFT_SIZE_METRES[2]),
            base_position=(0.0, BASE_Y[side], 0.0),
            prefix="" if index == 0 else f"{side}_",  # the scene keeps the first arm's own names
            label=f"{side} arm",
        )
        for index, side in enumerate(ordered)
    ]
    layout = scene_1_layout()
    config = scene_config_for(layout, 0.80, 0.0, GIFT_SIZE_METRES, 0.2)
    return build_scene(stations, config), stations


class ArmPoser:
    """Writes one arm's reported joints (and its gift, while held) into the scene's state."""

    def __init__(self, model: mujoco.MjModel, station: ArmStation) -> None:
        profile = station.profile
        self._joint_addresses = [model.joint(station.name(f"joint{index}")).qposadr[0] for index in range(1, 7)]
        self._fingers = []
        for name, open_at_upper in zip(profile.finger_joint_names, profile.finger_open_at_upper_limit, strict=True):
            joint = model.joint(station.name(name))
            low, high = model.jnt_range[joint.id]
            self._fingers.append((joint.qposadr[0], (low, high) if open_at_upper else (high, low)))
        self._gift_address = model.joint(station.gift_name("gift_free")).qposadr[0]
        self._grasp_site = model.site(station.name("grasp_site")).id
        self._gift_drop = GIFT_BOTTOM_BELOW_GRASP_SITE_FRACTION * GIFT_SIZE_METRES[2] - GIFT_SIZE_METRES[2] / 2
        self._holding = False

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, state: StateMessage) -> None:
        data.qpos[self._joint_addresses] = state.joint_positions
        for address, (closed, opened) in self._fingers:
            data.qpos[address] = closed + float(np.clip(state.gripper_position, 0.0, 1.0)) * (opened - closed)
        mujoco.mj_kinematics(model, data)
        holding = state.gripper_position < GRIPPER_CLOSED_BELOW and self._gift_near_grasp(data)
        if holding:
            data.qpos[self._gift_address : self._gift_address + 3] = data.site_xpos[self._grasp_site] - [
                0.0,
                0.0,
                self._gift_drop,
            ]
        self._holding = holding

    def _gift_near_grasp(self, data: mujoco.MjData) -> bool:
        """Closed on the gift: it was held already, or the jaws closed within a few centimetres of it."""
        if self._holding:
            return True
        gift_centre = data.qpos[self._gift_address : self._gift_address + 3]
        return float(np.linalg.norm(data.site_xpos[self._grasp_site] - gift_centre)) < 0.06


def run(args: Annotated[Args, tyro.conf.arg(name="")]) -> None:
    from link.perception_client import JetsonLink

    if not args.arms or len(set(args.arms)) != len(args.arms):
        raise SystemExit("--arms names each arm once: left, right or both")
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    model, stations = build_two_arm_scene(profile, args.arms)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sides = [side for side in ("left", "right") if side in args.arms]
    posers: Dict[str, ArmPoser] = {
        side: ArmPoser(model, station) for side, station in zip(sides, stations, strict=True)
    }
    links = {side: JetsonLink(args.jetson, port=SIDE_PORTS[side], poll_hz=REFRESH_HZ) for side in sides}
    deadline = time.monotonic() + args.seconds if args.seconds is not None else float("inf")

    def update() -> None:
        for side, link in links.items():
            state = link.latest_state()
            if state is not None:
                posers[side].apply(model, data, state)
        mujoco.mj_kinematics(model, data)

    try:
        if args.frames_dir is not None:
            _render_frames(model, data, update, args.frames_dir, deadline)
        else:
            from mujoco import viewer as mujoco_viewer

            with mujoco_viewer.launch_passive(model, data) as viewer:
                point_overview_camera(
                    viewer.cam, VIEW_LOOKAT, VIEW_DISTANCE, VIEW_AZIMUTH_DEGREES, VIEW_ELEVATION_DEGREES
                )
                while viewer.is_running() and time.monotonic() < deadline:
                    with viewer.lock():
                        update()
                    viewer.sync()
                    time.sleep(1.0 / REFRESH_HZ)
    except KeyboardInterrupt:
        pass
    finally:
        for link in links.values():
            link.close()


def _render_frames(model: mujoco.MjModel, data: mujoco.MjData, update: object, folder: Path, deadline: float) -> None:
    import imageio.v2 as imageio

    folder.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, 720, 1280)
    camera = mujoco.MjvCamera()
    point_overview_camera(camera, VIEW_LOOKAT, VIEW_DISTANCE, VIEW_AZIMUTH_DEGREES, VIEW_ELEVATION_DEGREES)
    frame_index, next_frame = 0, time.monotonic()
    while time.monotonic() < deadline:
        update()  # type: ignore[operator]
        if time.monotonic() >= next_frame:
            renderer.update_scene(data, camera)
            imageio.imwrite(folder / f"frame_{frame_index:04d}.png", renderer.render())
            frame_index, next_frame = frame_index + 1, next_frame + 1.0
        time.sleep(1.0 / REFRESH_HZ)
    print(f"wrote {frame_index} frames to {folder}")
