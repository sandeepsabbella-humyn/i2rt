"""The two scenes the demo runs in: where the arms stand, what is around them, and where the gifts and drops are.

World frame for both: +X points away from the arms toward the person, +Z is up, z = 0 is the table top (the plane the
arm bases sit on), y = 0 is the centre line between the two arms.

``scene_1``: the arms stand on the table's far edge, facing across it. The gifts lie on the table. Every number comes
from the task files' own defaults, so this is the demo exactly as it was before scenes existed.

``scene_2``: the arms stand on the table's *front* edge, which is x = 0, with the bases' front faces flush with that
edge, so each joint-1 axis sits half a base depth behind it. A chair stands in front of the table: its seat is the
surface the gifts rest on (the chair is smooth and sleek, so the seat is all that matters). The person stands behind
the chair, and catches the gift in the air.

The numbers of ``scene_2`` that are likely to need tuning on the real arms are all in ``scene_2_layout``.
"""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import mujoco
import numpy as np
from core.arm_profile import ArmProfile
from core.scene import ChairConfig, SceneConfig

SCENE_NAMES = ("scene_1", "scene_2")


@dataclass(frozen=True)
class CameraView:
    """Where the overview camera of a video or the viewer looks from."""

    lookat: Tuple[float, float, float]
    distance: float
    azimuth_degrees: float
    """0 looks along +X from behind the arms; 90 looks from the left."""
    elevation_degrees: float


TABLE_MARGIN_BESIDE_ARMS = 0.55
"""How far the table extends beyond each arm's base, along y."""


@dataclass(frozen=True)
class SceneLayout:
    name: str
    scene: SceneConfig
    """The world: table, chair, person. ``table_y_half`` and the gift are filled in per run (``scene_config_for``)."""
    base_x: float
    """World x of every arm's joint-1 axis."""
    handover_spacing: float
    """Distance between the two arm bases for the dual handover and the dance."""
    lift_spacing: float
    """The same for the cooperative lift."""
    single_arm_y: float = 0.0
    """Where the lone arm of the single-arm handover stands along y. Negative is the right arm of the dual handover,
    which runs the mirror image of the left arm's plan, so the single arm runs exactly the right arm's trajectory."""
    gift_world_x: Optional[float] = None
    """World x of the gifts. None means the layout does not place gifts: the task files' own defaults apply."""
    gift_offset_y: float = 0.0
    """How far each gift sits from the centre line, toward it from its own arm's side, in the dual handover."""
    drop_in_base_frame: Optional[Tuple[float, float, float]] = None
    """Where each arm lets the gift go, in that arm's own base frame: azimuth 0 from +X, this far out and up."""
    drop_tilt_deg: float = 0.0
    """How far the gripper is tipped forward at the drop (0 = straight down), to reach farther out."""
    carry_via_park: bool = False
    """Carry the gift back to the look pose, then extend to the drop (see ``TaskConfig.carry_via_park``)."""
    approach_height: Optional[float] = None
    """How far above the gift the gripper stops before going down to it, and how far above the drop it hovers."""
    transit_height: Optional[float] = None
    """Height, in the base frame, at which the gift travels from the pick to the drop. A straight-down grasp reaches
    0.20 m high out to 0.30 m from the base, 0.18 m at 0.35 m, 0.16 m at 0.40 m and 0.12 m at 0.45 m, so the farther the
    drop, the lower it has to be."""
    packet_pick_world_x: Optional[float] = None
    """Cooperative lift: world x of the packet on the seat."""
    packet_hoist_z: Optional[float] = None
    """Cooperative lift: height, in the arm base frame, to which the two arms hoist the packet and hold it, instead of
    setting it down: as high as both can reach with the jaws along X."""
    packet_hold_seconds: float = 0.0
    """Cooperative lift: how long the packet is held at the top before it is let go (someone collects it)."""
    look_wrist_tilt_deg: float = 0.0
    """How far the wrist pitch joint is bent back at the look pose, from the pose that points the gripper at the person.
    The wrist camera looks down at the grasp site, tilted this far below the approach axis, so bending the wrist back
    by the same angle makes it look level."""
    view: Optional[CameraView] = None
    """The overview camera for this scene. None: each scenario's own."""


def yam_base_front_extent(profile: ArmProfile) -> float:
    """How far the base mesh reaches in front of the joint-1 axis (+x), read from the arm's own model."""
    model = mujoco.MjModel.from_xml_path(profile.xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base_body_id = model.body(profile.arm_body_names[0]).id
    front = -np.inf
    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] != base_body_id or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = model.geom_dataid[geom_id]
        first = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[first : first + model.mesh_vertnum[mesh_id]]
        in_base_frame = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
        front = max(front, float(in_base_frame[:, 0].max()))
    return front


def scene_1_layout() -> SceneLayout:
    return SceneLayout(name="scene_1", scene=SceneConfig(), base_x=0.0, handover_spacing=0.80, lift_spacing=0.60)


def scene_2_layout(profile: ArmProfile) -> SceneLayout:
    chair = ChairConfig(seat_front_x=0.12, seat_depth=0.50, seat_width=0.50, seat_top_z=0.05, side_wall_height=0.20)
    scene = SceneConfig(
        table_x=(-0.70, 0.0),
        person_x=0.75,
        chair=chair,
        person_catches_gift=True,
    )
    spacing = 0.66
    return SceneLayout(
        name="scene_2",
        scene=scene,
        base_x=-yam_base_front_extent(profile),
        handover_spacing=spacing,
        lift_spacing=spacing,
        single_arm_y=-spacing / 2,
        gift_world_x=0.30,
        gift_offset_y=0.10,
        drop_in_base_frame=(0.58, 0.0, 0.20),
        drop_tilt_deg=45.0,
        carry_via_park=True,
        approach_height=0.05,
        transit_height=0.14,
        packet_pick_world_x=0.20,
        packet_hoist_z=0.20,
        packet_hold_seconds=10.0,
        look_wrist_tilt_deg=60.0,
        view=CameraView(lookat=(0.20, 0.0, 0.10), distance=2.7, azimuth_degrees=-30.0, elevation_degrees=-32.0),
    )


def get_layout(name: str, profile: ArmProfile) -> SceneLayout:
    if name == "scene_1":
        return scene_1_layout()
    if name == "scene_2":
        return scene_2_layout(profile)
    raise ValueError(f"unknown scene {name!r}; choose from {SCENE_NAMES}")


def camera_view(layout: SceneLayout, scenario_default: CameraView) -> CameraView:
    """The scene's own overview camera, or the scenario's when the scene does not set one."""
    return layout.view or scenario_default


def require_yam_for_scene(scene_name: str, arm_type: str) -> None:
    if scene_name != "scene_1" and arm_type != "yam":
        raise SystemExit(f"{scene_name} is set up for the YAM only; run the {arm_type} in scene_1")


def table_top_z(layout: SceneLayout, task_surface_z: float) -> float:
    """Height of the table top. Without a chair the gifts lie on the table, so the task's surface height *is* the
    table height; with one, the table top stays where the layout put it and the gifts rest on the seat."""
    return task_surface_z if layout.scene.chair is None else layout.scene.table_z


def scene_config_for(
    layout: SceneLayout, base_spacing: float, surface_z: float, gift_size: Tuple[float, float, float], gift_mass: float
) -> SceneConfig:
    """The layout's world with the table sized for this arm spacing and this gift."""
    return replace(
        layout.scene,
        table_z=table_top_z(layout, surface_z),
        table_y_half=base_spacing / 2 + TABLE_MARGIN_BESIDE_ARMS,
        gift_size=gift_size,
        gift_mass=gift_mass,
    )
