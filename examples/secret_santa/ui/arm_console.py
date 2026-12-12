"""The browser UI on the PC: both arms' cameras, state and run controls, and a 3D view of the two arms.

Served by ``viser`` on ``127.0.0.1:8080`` by default, so only this PC can open it; ``--ui.host`` must be set to reach it
from another machine. Each arm's column shows its camera with the detections drawn on it (from the perception worker,
when cameras run here), its run state, phase, last outcome and notices, and Start, Pause, Resume, Stop and Run once.
Every button sends a ``command`` over that arm's link and logs the Jetson's answer. None of these is a safety stop:
the hardware e-stop is.

The 3D view draws each arm's meshes from the same MuJoCo model the planner uses, posed by the joints its Jetson
reports, with the bases 0.80 m apart as in ``scene_1`` (left at +y).
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Annotated, Callable, Deque, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

import numpy as np
import tyro
from link.protocol import LinkReply, Side, StateMessage

ARM_BASE_POSITIONS = {"left": (0.0, 0.40, 0.0), "right": (0.0, -0.40, 0.0)}
"""scene_1's two-arm layout, metres, in the frame midway between the bases (the Jetson's place)."""
REFRESH_HZ = 10.0
LINK_SILENCE_SECONDS = 1.0
LOG_LINES = 8
ACTIONS = ("start", "pause", "resume", "stop", "run_once")
ACTION_LABELS = {"start": "Start", "pause": "Pause", "resume": "Resume", "stop": "Stop", "run_once": "Run once"}


@dataclass
class UiOptions:
    enabled: bool = False
    """Serve the browser UI."""
    host: str = "127.0.0.1"
    """Only this PC by default. Another address (this PC's on the network, or 0.0.0.0) lets other machines open it,
    and so start and stop the arms."""
    port: int = 8080


class ArmLink(Protocol):
    def latest_state(self) -> Optional[StateMessage]: ...

    def is_connected(self, max_silence_seconds: float = 0.5) -> bool: ...

    def command(self, action: str) -> LinkReply: ...

    def close(self) -> None: ...


def available_actions(run_state: Optional[str]) -> Tuple[str, ...]:
    """The buttons that make sense in this run state (the Jetson refuses the others anyway)."""
    if run_state == "stopped":
        return ("start", "run_once")
    if run_state == "running":
        return ("pause", "stop")
    if run_state == "paused":
        return ("resume", "stop")
    return ()


def status_markdown(side: str, state: Optional[StateMessage], connected: bool, camera: Optional[object]) -> str:
    """One arm's status, as the column's text."""
    lines = [f"**{side.capitalize()} arm**"]
    if state is None or not connected:
        lines.append("no answer from its Jetson process")
    else:
        lines.append(f"{state.run_state} · {state.phase.value}")
        lines.append(f"last handover: {state.last_outcome or '-'}")
        if state.notice:
            lines.append(f"**Notice:** {state.notice}")
    if camera is not None:
        age = getattr(camera, "frame_age_milliseconds", None)
        lines.append(
            f"camera: {getattr(camera, 'processed_per_second', 0)} fps"
            + (f", frame age {age:.0f} ms" if age is not None else "")
        )
        problem = getattr(camera, "problem", "")
        if problem:
            lines.append(f"camera: {problem}")
    return "  \n".join(lines)


class ArmMeshes:
    """One arm drawn from its MuJoCo model: each mesh sent once, then moved to where the joints put it."""

    def __init__(self, server: object, xml_path: str, name: str, base_position: Sequence[float]) -> None:
        import mujoco

        self._mujoco = mujoco
        self._model = mujoco.MjModel.from_xml_path(xml_path)
        self._data = mujoco.MjData(self._model)
        self._base = np.asarray(base_position, float)
        self._gripper_range = self._model.jnt_range[6] if self._model.njnt > 6 else None
        self._handles: List[Tuple[int, object]] = []
        for geom in range(self._model.ngeom):
            if self._model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = self._model.geom_dataid[geom]
            first_vertex, vertex_count = self._model.mesh_vertadr[mesh], self._model.mesh_vertnum[mesh]
            first_face, face_count = self._model.mesh_faceadr[mesh], self._model.mesh_facenum[mesh]
            material = self._model.geom_matid[geom]
            rgba = self._model.mat_rgba[material] if material >= 0 else self._model.geom_rgba[geom]
            handle = server.scene.add_mesh_simple(  # type: ignore[attr-defined]
                f"/{name}/geom_{geom}",
                vertices=self._model.mesh_vert[first_vertex : first_vertex + vertex_count],
                faces=self._model.mesh_face[first_face : first_face + face_count],
                color=tuple(int(channel * 255) for channel in rgba[:3]),
            )
            self._handles.append((geom, handle))
        self.pose(np.zeros(6), 1.0)

    def pose(self, joint_positions: Sequence[float], gripper_position: float) -> None:
        qpos = np.zeros(self._model.nq)
        qpos[:6] = joint_positions
        if self._gripper_range is not None:
            low, high = self._gripper_range
            qpos[6:8] = low + float(np.clip(gripper_position, 0.0, 1.0)) * (high - low)  # joint8 mirrors joint7
        self._data.qpos[:] = qpos
        self._mujoco.mj_kinematics(self._model, self._data)
        for geom, handle in self._handles:
            quaternion = np.zeros(4)
            self._mujoco.mju_mat2Quat(quaternion, self._data.geom_xmat[geom])
            handle.position = tuple(self._data.geom_xpos[geom] + self._base)  # type: ignore[attr-defined]
            handle.wxyz = tuple(quaternion)  # type: ignore[attr-defined]


class ArmConsole:
    """The page. Built once; ``refresh`` brings it up to date (``serve`` calls it ten times a second)."""

    def __init__(
        self,
        server: object,
        links: Dict[str, ArmLink],
        camera_reports: Optional[Callable[[str], Optional[object]]] = None,
        xml_path: Optional[str] = None,
    ) -> None:
        self._server, self._links, self._camera_reports = server, links, camera_reports
        self._log: Deque[str] = deque(maxlen=LOG_LINES)
        gui = server.gui  # type: ignore[attr-defined]
        gui.add_markdown("Run controls, not a safety stop: **the hardware e-stop is the safety device.**")
        stop_both = gui.add_button("Stop both arms", color="red")
        stop_both.on_click(lambda _: self.stop_all())
        self._status: Dict[str, object] = {}
        self._images: Dict[str, object] = {}
        self._buttons: Dict[str, Dict[str, object]] = {}
        self._arms: Dict[str, ArmMeshes] = {}
        tabs = gui.add_tab_group()
        for side in links:
            with tabs.add_tab(f"{side.capitalize()} arm"):
                self._status[side] = gui.add_markdown(status_markdown(side, None, False, None))
                if camera_reports is not None:
                    self._images[side] = gui.add_image(
                        np.zeros((270, 480, 3), np.uint8), label="camera", format="jpeg"
                    )
                self._buttons[side] = {}
                for action in ACTIONS:
                    button = gui.add_button(ACTION_LABELS[action], disabled=True)
                    button.on_click(lambda _, side=side, action=action: self.press(side, action))
                    self._buttons[side][action] = button
            if xml_path is not None:
                self._arms[side] = ArmMeshes(server, xml_path, f"{side}_arm", ARM_BASE_POSITIONS[side])
        self._log_text = gui.add_markdown("")

    @property
    def log(self) -> List[str]:
        return list(self._log)

    def press(self, side: str, action: str) -> LinkReply:
        reply = self._links[side].command(action)
        outcome = "done" if reply.accepted else f"refused: {reply.reason}"
        self._log.appendleft(f"{time.strftime('%H:%M:%S')} {side} {ACTION_LABELS.get(action, action)}: {outcome}")
        self._log_text.content = "  \n".join(self._log)  # type: ignore[attr-defined]
        return reply

    def stop_all(self) -> List[LinkReply]:
        """Stop every arm that is not already stopped (each Jetson refuses a stop it has nothing to do for)."""
        replies = []
        for side, link in self._links.items():
            state = link.latest_state()
            if state is None or state.run_state != "stopped":
                replies.append(self.press(side, "stop"))
        return replies

    def refresh(self) -> None:
        for side, link in self._links.items():
            state = link.latest_state()
            connected = link.is_connected(LINK_SILENCE_SECONDS)
            report = self._camera_reports(side) if self._camera_reports is not None else None
            self._status[side].content = status_markdown(side, state, connected, report)  # type: ignore[attr-defined]
            allowed = available_actions(state.run_state if state is not None and connected else None)
            for action, button in self._buttons[side].items():
                button.disabled = action not in allowed  # type: ignore[attr-defined]
            if report is not None and side in self._images and getattr(report, "jpeg", b""):
                import cv2

                image = cv2.imdecode(np.frombuffer(report.jpeg, np.uint8), cv2.IMREAD_COLOR)  # type: ignore[attr-defined]
                if image is not None:
                    self._images[side].image = image[:, :, ::-1]  # type: ignore[attr-defined]
            if state is not None and side in self._arms:
                self._arms[side].pose(state.joint_positions, state.gripper_position)


def serve(
    options: UiOptions,
    links: Dict[str, ArmLink],
    camera_reports: Optional[Callable[[str], Optional[object]]] = None,
    xml_path: Optional[str] = None,
    keep_going: Callable[[], bool] = lambda: True,
) -> None:
    """Serve the page until Ctrl-C or ``keep_going()`` turns false."""
    import viser

    server = viser.ViserServer(host=options.host, port=options.port, label="secret santa arms", verbose=False)
    console = ArmConsole(server, links, camera_reports, xml_path)
    print(f"browser UI: http://{options.host}:{options.port}", flush=True)
    try:
        while keep_going():
            console.refresh()
            time.sleep(1.0 / REFRESH_HZ)
    finally:
        server.stop()


@dataclass
class ConsoleArgs:
    """The browser UI alone, without cameras: for the simulation with scripted perception, or when the cameras run
    in another ``perception`` process."""

    jetson: str = "127.0.0.1"
    """The Jetson's address on the robot link."""
    arms: Tuple[Side, ...] = ("left", "right")
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Must match the Jetson's: the 3D view draws the same model."""
    ui: UiOptions = field(default_factory=lambda: UiOptions(enabled=True))


def model_xml_path(arm_type: str, gripper: str) -> str:
    from core.arm_profile import get_arm_profile

    from i2rt.robots.utils import GripperType

    return get_arm_profile(arm_type, GripperType(gripper)).xml_path


def open_links(jetson: str, sides: Sequence[str]) -> Dict[str, ArmLink]:
    from link.perception_client import JetsonLink
    from link.protocol import SIDE_PORTS

    return {side: JetsonLink(jetson, port=SIDE_PORTS[side], poll_hz=20.0) for side in sides}


def run(args: Annotated[ConsoleArgs, tyro.conf.arg(name="")]) -> None:
    if not args.arms or len(set(args.arms)) != len(args.arms):
        raise SystemExit(f"--arms names each arm once, left and/or right; got {' '.join(args.arms) or 'none'}")
    links = open_links(args.jetson, args.arms)
    try:
        serve(args.ui, links, xml_path=model_xml_path(args.arm_type, args.gripper))
    except KeyboardInterrupt:
        print("stopped")
    finally:
        for link in links.values():
            link.close()
