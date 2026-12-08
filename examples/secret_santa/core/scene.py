"""The MuJoCo scene: table, floor, person stand-in, markers, the gift, finger pads and the wrist camera."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import mujoco
import numpy as np

from core.constants import SITE, STIFF_SOLIMP, STIFF_SOLREF
from core.station import ArmStation


@dataclass(frozen=True)
class ChairConfig:
    """A smooth, sleek chair in front of the table: only its flat seat matters, and the gifts rest on it.

    World frame: x = 0 is the table's front edge, +X points away from the table, y = 0 is the table's centre line.
    """

    seat_front_x: float = 0.12
    """Gap between the table's front edge and the seat's front edge."""
    seat_depth: float = 0.50
    """Seat size along x."""
    seat_width: float = 0.50
    """Seat size along y."""
    seat_top_z: float = 0.05
    """Height of the seat surface above the table top."""
    seat_thickness: float = 0.04
    side_wall_height: float = 0.0
    """Height of the side walls at the back of the seat. Each wall is a triangular plate along the seat's side edge: no
    height at the front edge, rising straight to this height at the back. 0 = no side walls."""
    side_wall_thickness: float = 0.03

    @property
    def seat_back_x(self) -> float:
        return self.seat_front_x + self.seat_depth


@dataclass
class SceneConfig:
    """Everything is in the world frame: +X away from the arms toward the person, +Z up, z = 0 the table top.

    ``scene_1`` has the arms on the table's far edge and nothing else in front of them; ``scene_2`` has them on the
    front edge, with a chair standing in front of the table (see ``tasks/layouts.py``).
    """

    table_z: float = 0.0
    """Height of the table top. The arm is bolted to it, so 0 puts the base plate on the table."""
    table_x: Tuple[float, float] = (-0.30, 0.95)
    table_y_half: float = 0.55
    table_thickness: float = 0.04
    table_height: float = 0.74
    person_x: float = 1.15
    """Where the stand-in person stands. Visual only: it does not collide."""
    chair: Optional[ChairConfig] = None
    """A chair in front of the table. Its seat is where the gifts rest, and it is an obstacle for the arms."""
    person_catches_gift: bool = False
    """The gift is let go in the air for the person to catch, so delivery is judged where it was released, not where
    it ends up."""
    gift_size: Tuple[float, float, float] = (0.04, 0.04, 0.06)
    gift_mass: float = 0.06
    wrist_cam_fovy_deg: float = 70.0
    """Vertical field of view of the wrist camera. MuJoCo cameras are pinhole: no lens distortion (GoPro 'Wide' is
    fisheye-like; emulate it afterwards, or use the GoPro's Linear lens mode)."""
    wrist_cam_offset: Tuple[float, float, float] = (0.0, -0.05, -0.10)
    """``wrist_cam`` position in the tool frame (X right, Y down, Z forward from ``grasp_site``): 10 cm back from
    the fingertips and 5 cm above the jaws, looking along the approach axis."""

    @property
    def gift_surface_z(self) -> float:
        """Height of the surface the gifts rest on: the seat if there is a chair, else the table top."""
        return self.chair.seat_top_z if self.chair is not None else self.table_z


WOOD_RGBA = [0.62, 0.45, 0.28, 1.0]
CHAIR_RGBA = [0.22, 0.24, 0.28, 1.0]
CONTACT_FRICTION = [1.0, 0.005, 0.0001]
FINGER_PAD_FRICTION = [1.5, 0.005, 0.0001]


def build_scene(stations: List[ArmStation], config: SceneConfig) -> mujoco.MjModel:
    """Load the arms and add a table, floor, a person stand-in in front of each arm, target markers and the gifts."""
    spec = _load_arms(stations)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    for station in stations:
        _exclude_neighbouring_link_collisions(spec, station)
    spec.worldbody.add_light(pos=[0.4, -0.3, 2.5], dir=[0, 0.1, -1], diffuse=[0.8, 0.8, 0.8])
    _add_floor(spec, config)
    _add_table(spec, config)
    if config.chair is not None:
        _add_chair(spec, config.chair, config.table_z - config.table_height)
    for station in stations:
        _add_person_stand_in(spec, config, station)
    for station in stations:
        if station.owns_gift:
            _add_target_markers(spec, config, station)
    for station in stations:
        if station.owns_gift:
            _add_gift(spec, config, station)
    for station in stations:
        if station.profile.needs_finger_pads:
            _add_finger_pads(spec, station)
        else:
            _stiffen_finger_contacts(spec, station)
    for station in stations:
        _add_wrist_camera(spec, config, station)
    return spec.compile()


def _load_arms(stations: List[ArmStation]) -> mujoco.MjSpec:
    """The first arm is the root model (its options and defaults apply); the others are attached under a prefix."""
    first = stations[0]
    assert first.prefix == "", "the first arm keeps its own names"
    spec = _load_arm_spec(first)
    if any(first.base_position):
        base_body = spec.body(first.profile.arm_body_names[0])
        base_body.pos = np.asarray(base_body.pos) + np.asarray(first.base_position)
    for station in stations[1:]:
        child = _load_arm_spec(station)
        frame = spec.worldbody.add_frame(pos=list(station.base_position))
        frame.attach_body(child.body(station.profile.arm_body_names[0]), station.prefix, "")
    return spec


def _load_arm_spec(station: ArmStation) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(station.profile.xml_path)
    for keyframe in list(spec.keys):
        spec.delete(keyframe)
    return spec


def _exclude_neighbouring_link_collisions(spec: mujoco.MjSpec, station: ArmStation) -> None:
    """Convex-hull meshes of neighbouring links overlap a few mm at some joint angles (base/link1 does at
    joint1 = -90 deg). Harmless for kinematics, but under contact dynamics it shoves the arm. The arm model's own
    excludes cover only the wrist."""
    already_excluded = {frozenset((exclude.bodyname1, exclude.bodyname2)) for exclude in spec.excludes}
    for first_body_name, second_body_name in station.profile.neighbour_body_pairs:
        first_body, second_body = station.name(first_body_name), station.name(second_body_name)
        if (
            frozenset((first_body, second_body)) not in already_excluded
            and spec.body(first_body) is not None
            and spec.body(second_body) is not None
        ):
            spec.add_exclude(bodyname1=first_body, bodyname2=second_body)


def _add_floor(spec: mujoco.MjSpec, config: SceneConfig) -> None:
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.5, 2.5, 0.01],
        pos=[0.4, 0.0, config.table_z - config.table_height - 0.01],
        rgba=[0.32, 0.34, 0.38, 1.0],
    )


def _add_table(spec: mujoco.MjSpec, config: SceneConfig) -> None:
    """A top plus four legs. The arm's base plate sits on the top, welded to the world, so they never collide."""
    table_min_x, table_max_x = config.table_x
    center_x = 0.5 * (table_min_x + table_max_x)
    half_x = 0.5 * (table_max_x - table_min_x)
    half_y = config.table_y_half
    thickness = config.table_thickness
    spec.worldbody.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_x, half_y, thickness / 2],
        pos=[center_x, 0.0, config.table_z - thickness / 2],
        rgba=WOOD_RGBA,
        friction=CONTACT_FRICTION,
        solref=STIFF_SOLREF,
        solimp=STIFF_SOLIMP,
    )
    leg_height = config.table_height - thickness
    for leg_index, (sign_x, sign_y) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        spec.worldbody.add_geom(
            name=f"table_leg{leg_index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.025, 0.025, leg_height / 2],
            pos=[
                center_x + sign_x * (half_x - 0.04),
                sign_y * (half_y - 0.04),
                config.table_z - thickness - leg_height / 2,
            ],
            rgba=[0.45, 0.32, 0.2, 1.0],
        )


def _add_chair(spec: mujoco.MjSpec, chair: ChairConfig, floor_z: float) -> None:
    """The seat and the side walls collide; the column under the seat is only drawn, the arms never reach down there."""
    seat_center_x = chair.seat_front_x + chair.seat_depth / 2
    surface_kwargs = dict(friction=CONTACT_FRICTION, solref=STIFF_SOLREF, solimp=STIFF_SOLIMP)
    spec.worldbody.add_geom(
        name="chair_seat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[chair.seat_depth / 2, chair.seat_width / 2, chair.seat_thickness / 2],
        pos=[seat_center_x, 0.0, chair.seat_top_z - chair.seat_thickness / 2],
        rgba=CHAIR_RGBA,
        **surface_kwargs,
    )
    if chair.side_wall_height > 0:
        _add_side_walls(spec, chair, surface_kwargs)
    column_top_z = chair.seat_top_z - chair.seat_thickness
    spec.worldbody.add_geom(
        name="chair_column",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.04, (column_top_z - floor_z) / 2, 0],
        pos=[seat_center_x, 0.0, floor_z + (column_top_z - floor_z) / 2],
        rgba=CHAIR_RGBA,
        contype=0,
        conaffinity=0,
    )


def _add_side_walls(spec: mujoco.MjSpec, chair: ChairConfig, surface_kwargs: dict) -> None:
    """One triangular plate along each side edge of the seat: it rises from the seat at the front edge to the full height
    at the back (a triangular prism, convex, so MuJoCo collides it exactly)."""
    front_x, back_x = chair.seat_front_x, chair.seat_back_x
    seat_z, top_z = chair.seat_top_z, chair.seat_top_z + chair.side_wall_height
    half_width = chair.seat_width / 2
    for side, outer_y in (("left", half_width), ("right", -half_width)):
        inner_y = outer_y - np.sign(outer_y) * chair.side_wall_thickness
        triangle = [(front_x, seat_z), (back_x, seat_z), (back_x, top_z)]
        vertices = [coordinate for y in (inner_y, outer_y) for x, z in triangle for coordinate in (x, y, z)]
        mesh = spec.add_mesh(name=f"chair_side_{side}_mesh")
        mesh.uservert = vertices
        spec.worldbody.add_geom(
            name=f"chair_side_{side}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            rgba=CHAIR_RGBA,
            **surface_kwargs,
        )


def _add_person_stand_in(spec: mujoco.MjSpec, config: SceneConfig, station: ArmStation) -> None:
    """A capsule figure across the table from the arm, facing it. Visual only: it never collides."""
    floor_z = config.table_z - config.table_height
    capsule, sphere = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE
    for name, geom_type, size, height, rgba in [
        ("person_legs", capsule, [0.09, 0.40, 0], 0.5, [0.2, 0.25, 0.45, 1]),
        ("person_torso", capsule, [0.15, 0.22, 0], 1.2, [0.75, 0.3, 0.25, 1]),
        ("person_head", sphere, [0.11, 0, 0], 1.72, [0.9, 0.75, 0.62, 1]),
    ]:
        spec.worldbody.add_geom(
            name=station.name(name),
            type=geom_type,
            size=size,
            pos=[config.person_x, station.base_position[1], floor_z + height],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )


def _add_target_markers(spec: mujoco.MjSpec, config: SceneConfig, station: ArmStation) -> None:
    """Blue disc on the surface where the gift starts; green where it should land, or, when the person catches it,
    a green ball in the air where it is let go."""
    pick_x, pick_y = station.pick_xyz[:2]
    spec.worldbody.add_geom(
        name=station.gift_name("pick_marker"),
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.05, 0.0008, 0],
        pos=[pick_x, pick_y, config.gift_surface_z + 0.0008],
        rgba=[0.2, 0.4, 1.0, 0.5],
        contype=0,
        conaffinity=0,
    )
    drop_x, drop_y, drop_z = station.drop_xyz
    if config.person_catches_gift:
        spec.worldbody.add_geom(
            name=station.gift_name("drop_marker"),
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.03, 0, 0],
            pos=[drop_x, drop_y, drop_z],
            rgba=[0.2, 0.9, 0.3, 0.5],
            contype=0,
            conaffinity=0,
        )
    else:
        spec.worldbody.add_geom(
            name=station.gift_name("drop_marker"),
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.05, 0.0008, 0],
            pos=[drop_x, drop_y, config.gift_surface_z + 0.0008],
            rgba=[0.2, 0.9, 0.3, 0.5],
            contype=0,
            conaffinity=0,
        )


def _add_gift(spec: mujoco.MjSpec, config: SceneConfig, station: ArmStation) -> None:
    pick_xyz = station.pick_xyz
    gift = spec.worldbody.add_body(
        name=station.gift_name("gift"),
        pos=[pick_xyz[0], pick_xyz[1], config.gift_surface_z + config.gift_size[2] / 2],
    )
    gift.add_freejoint().name = station.gift_name("gift_free")
    gift.add_geom(
        name=station.gift_name("gift_geom"),
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[side_length / 2 for side_length in config.gift_size],
        mass=config.gift_mass,
        rgba=[0.85, 0.1, 0.15, 1.0],
        friction=CONTACT_FRICTION,
        solref=STIFF_SOLREF,
        solimp=STIFF_SOLIMP,
    )


def _add_wrist_camera(spec: mujoco.MjSpec, config: SceneConfig, station: ArmStation) -> None:
    """Add ``wrist_cam`` on the mount body: the single camera (a GoPro on the wrist) looks along the approach axis.

    MuJoCo cameras look along their local -Z with +Y up; ``xyaxes`` gives the camera's right and up vectors.
    """
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, station.name(SITE))
    site_position, site_rotation = data.site_xpos[site_id].copy(), data.site_xmat[site_id].reshape(3, 3).copy()
    body = model.body(station.name(station.profile.mount_body_name))
    body_rotation = data.xmat[body.id].reshape(3, 3)
    camera_position_world = site_position + site_rotation @ np.asarray(config.wrist_cam_offset)
    # camera looks along tool +Z (approach); its up is tool -Y (tool Y points down); its right is tool +X
    right_in_body_frame, up_in_body_frame = (
        body_rotation.T @ site_rotation[:, 0],
        body_rotation.T @ (-site_rotation[:, 1]),
    )
    spec.body(station.name(station.profile.mount_body_name)).add_camera(
        name=station.name("wrist_cam"),
        pos=list(body_rotation.T @ (camera_position_world - data.xpos[body.id])),
        xyaxes=list(right_in_body_frame) + list(up_in_body_frame),
        fovy=config.wrist_cam_fovy_deg,
    )


def _stiffen_finger_contacts(spec: mujoco.MjSpec, station: ArmStation) -> None:
    """The arm's own finger boxes are thin (5 mm); give them the same stiff, grippy contact as the finger pads."""
    for finger_body_name in station.profile.finger_body_names:
        for geom_spec in spec.body(station.name(finger_body_name)).geoms:
            if geom_spec.contype or geom_spec.conaffinity:
                geom_spec.friction = FINGER_PAD_FRICTION
                geom_spec.solref = STIFF_SOLREF
                geom_spec.solimp = STIFF_SOLIMP


def _add_finger_pads(
    spec: mujoco.MjSpec,
    station: ArmStation,
    thickness: float = 0.008,
    half_width: float = 0.0175,
    length: float = 0.05,
) -> None:
    """Give each fingertip a flat box pad for contact and switch its mesh collision off.

    MuJoCo collides a mesh through its convex hull, and the hull of the hollow tip is a wedge whose slanted edges
    grip a box badly. The pads sit on the tips' inner faces, ``length`` back from the ``grasp_site`` (the
    fingertip ends); the tip meshes stay as visuals. This changes the sim scene only, not the repo's models.
    """
    model = spec.compile()
    data = mujoco.MjData(model)
    finger_joint_names = [station.name(name) for name in station.profile.finger_joint_names]
    for finger_joint_name in finger_joint_names:
        data.qpos[model.joint(finger_joint_name).qposadr[0]] = model.joint(finger_joint_names[0]).range[1]
    mujoco.mj_forward(model, data)  # open jaws at q = 0; the pad frames are defined against this pose
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, station.name(SITE))
    site_position, site_rotation = data.site_xpos[site_id].copy(), data.site_xmat[site_id].reshape(3, 3).copy()
    for name in (station.name(finger_body) for finger_body in station.profile.finger_body_names):
        body = model.body(name)
        geom_id = next(geom_spec for geom_spec in range(model.ngeom) if model.geom_bodyid[geom_spec] == body.id)
        mesh_id = model.geom_dataid[geom_id]
        mesh_vertices = model.mesh_vert[
            model.mesh_vertadr[mesh_id] : model.mesh_vertadr[mesh_id] + model.mesh_vertnum[mesh_id]
        ]
        vertices_in_site_frame = (
            site_rotation.T
            @ ((data.geom_xmat[geom_id].reshape(3, 3) @ mesh_vertices.T).T + data.geom_xpos[geom_id] - site_position).T
        ).T
        near_tip = vertices_in_site_frame[
            (vertices_in_site_frame[:, 2] > -0.01) & (vertices_in_site_frame[:, 2] <= 0.002)
        ]  # last cm toward the fingertip end
        side = np.sign(near_tip[:, 0].mean())  # jaw-stroke side (tool X) this finger lives on
        inner = np.abs(near_tip[:, 0]).min()
        centre_site = np.array([side * (inner + thickness / 2), 0.0, -length / 2])
        centre_world = site_position + site_rotation @ centre_site
        body_rotation = data.xmat[body.id].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (body_rotation.T @ site_rotation).flatten())
        finger_body_spec = spec.body(name)
        finger_body_spec.add_geom(
            name=f"{name}_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[thickness / 2, half_width, length / 2],
            pos=body_rotation.T @ (centre_world - data.xpos[body.id]),
            quat=quat,
            friction=FINGER_PAD_FRICTION,
            solref=STIFF_SOLREF,
            solimp=STIFF_SOLIMP,
            rgba=[0.1, 0.1, 0.1, 1.0],
        )
        for geom_spec in finger_body_spec.geoms:
            if geom_spec.type == mujoco.mjtGeom.mjGEOM_MESH:
                geom_spec.contype, geom_spec.conaffinity = 0, 0
