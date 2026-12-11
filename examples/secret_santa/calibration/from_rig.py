"""Make a ``wrist_camera.yml`` from the rig calibration file (``yamrig``'s ``rig.json``).

    python runner.py import-rig-calibration --rig-file rig.json --arm right --latency-seconds 0.15 \\
        --output wrist_camera_right.yml

``rig.json`` already holds each wrist camera's fisheye intrinsics and its pose on the flange (``T_flange_camera``,
validated on a wall board to 3-4 mm), so nothing here is re-measured. What this converts:

* the lens: ``K``/``D`` become a ``fisheye`` calibration (OpenCV's ``cv2.fisheye`` model);
* the frame: the rig's flange frame (``tcp_site``) is rolled 90 degrees about the approach axis from this repo's tool
  frame (+X right, +Y down, +Z forward), so ``T_flange_camera`` is first turned by ``RIG_FLANGE_ROLL_DEGREES``. This was
  inferred, not read from a file: with the roll the camera sits 8 cm above the gripper and looks 62 degrees down at
  the look pose (the real camera faces the floor there, and about 60 degrees of wrist tilt levels it); without it the
  camera would sit at the gripper's side and look across it. Confirm on the arm (see the README's calibration section);
* the origin: ``grasp_site`` is the fingertip midpoint, ``tcp_site`` is at the gripper's root, and the offset between
  them is read off the composed model (translation only: the two sites share their axes).

The rig file does not record the stream's latency, so it is a required argument. ``calibrate-hand-eye`` measures it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import mujoco
import numpy as np
import tyro
from perception.camera_model import WristCameraCalibration

from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

RIG_FLANGE_ROLL_DEGREES = 90.0

_ROLL = np.radians(RIG_FLANGE_ROLL_DEGREES)
TOOL_FROM_RIG_FLANGE = np.array(
    [
        [np.cos(_ROLL), -np.sin(_ROLL), 0.0, 0.0],
        [np.sin(_ROLL), np.cos(_ROLL), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""The rig's flange frame written in the tool frame: a roll about the approach axis."""


@dataclass
class ImportRigArgs:
    rig_file: Path
    """``rig.json`` from the rig calibration."""
    arm: Literal["right", "left"]
    latency_seconds: float
    """How long after the moment a frame shows it reaches the PC. Not in ``rig.json``: measure it with
    ``calibrate-hand-eye``."""
    output: Path = Path("wrist_camera.yml")
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"


def tcp_in_grasp_site(gripper: str) -> np.ndarray:
    """Pose of ``tcp_site`` in ``grasp_site``'s frame, read off the composed YAM + gripper model."""
    model = mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(ArmType.YAM, GripperType(gripper)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def site_pose(name: str) -> np.ndarray:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        pose = np.eye(4)
        pose[:3, :3] = data.site_xmat[site_id].reshape(3, 3)
        pose[:3, 3] = data.site_xpos[site_id]
        return pose

    return np.linalg.inv(site_pose("grasp_site")) @ site_pose("tcp_site")


def calibration_from_rig(
    rig: dict, arm: str, latency_seconds: float, tcp_in_grasp: np.ndarray
) -> WristCameraCalibration:
    camera = rig["arms"][arm]["wrist_camera"]
    if camera["model"] != "opencv_fisheye":
        raise SystemExit(f"the {arm} wrist camera's model is {camera['model']!r}; only opencv_fisheye is handled")
    width, height = camera["image_size"]
    return WristCameraCalibration(
        image_width=width,
        image_height=height,
        camera_matrix=camera["K"],
        distortion=camera["D"],
        lens_model="fisheye",
        camera_in_tool=(tcp_in_grasp @ TOOL_FROM_RIG_FLANGE @ np.asarray(camera["T_flange_camera"])).tolist(),
        latency_seconds=latency_seconds,
        reprojection_error_pixels=camera["intrinsics_rms_px"],
        hand_eye_error_metres=camera["validation_mm"] / 1000.0,
    )


def describe_mounting(calibration: WristCameraCalibration) -> str:
    pose = np.asarray(calibration.camera_in_tool)
    right, down, forward = pose[:3, 3] * 100
    angle_to_approach = np.degrees(np.arccos(np.clip(pose[2, 2], -1.0, 1.0)))
    return (
        f"camera is {abs(down):.1f} cm {'below' if down > 0 else 'above'} and {abs(forward):.1f} cm "
        f"{'ahead of' if forward > 0 else 'behind'} the fingertips, {abs(right):.1f} cm "
        f"{'right' if right > 0 else 'left'}; its optical axis is {angle_to_approach:.0f} deg off the approach axis"
    )


def run(args: Annotated[ImportRigArgs, tyro.conf.arg(name="")]) -> None:
    rig = json.loads(args.rig_file.read_text())
    calibration = calibration_from_rig(rig, args.arm, args.latency_seconds, tcp_in_grasp_site(args.gripper))
    calibration.save(args.output)
    print(f"wrote {args.output}: {describe_mounting(calibration)}")
    print(
        f"intrinsics {calibration.reprojection_error_pixels:.2f} px rms, wall-board validation "
        f"{calibration.hand_eye_error_metres * 1000:.1f} mm; latency {args.latency_seconds * 1000:.0f} ms as given"
    )


if __name__ == "__main__":
    tyro.cli(run)
