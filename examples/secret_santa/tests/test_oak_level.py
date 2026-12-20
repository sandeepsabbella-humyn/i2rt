"""Levelling the OAK's calibration from the table it sees: the OAK tilted 6 degrees down and 4 cm lower than its old
calibration says."""

import numpy as np
from calibration.oak_level import fit_table_plane, levelled
from scipy.spatial.transform import Rotation


def oak_pose(pitch_down_degrees: float, height: float) -> np.ndarray:
    """An OAK behind the arms at (-0.2, 0.3, height) looking along +x, pitched down; optical axes x right, y down."""
    looking_along_x = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", pitch_down_degrees, degrees=True).as_matrix() @ looking_along_x
    pose[:3, 3] = [-0.2, 0.3, height]
    return pose


def test_levelling_recovers_the_tilt_and_height_from_the_table_and_keeps_the_rest() -> None:
    true_pose, old_pose = oak_pose(36.0, 0.54), oak_pose(30.0, 0.58)
    grid = np.random.default_rng(0)
    table = np.column_stack([grid.uniform(0.0, 1.0, 8000), grid.uniform(-0.5, 0.9, 8000), np.zeros(8000)])
    wall = np.column_stack([np.full(3000, 1.8), grid.uniform(-0.5, 0.9, 3000), grid.uniform(0.0, 1.0, 3000)])
    seen = np.vstack([table, wall])
    points_in_oak = (seen - true_pose[:3, 3]) @ true_pose[:3, :3] + grid.normal(0.0, 0.002, seen.shape)
    normal, point, _, residual = fit_table_plane(
        points_in_oak, old_pose, max_tilt_change_degrees=30.0, max_depth_metres=3.0
    )
    new = levelled(old_pose, normal, point, table_z=0.0)
    assert residual < 0.004
    assert np.degrees(Rotation.from_matrix(new[:3, :3] @ true_pose[:3, :3].T).magnitude()) < 0.3
    assert abs(new[2, 3] - true_pose[2, 3]) < 0.005
    assert np.allclose(new[:2, 3], old_pose[:2, 3])
