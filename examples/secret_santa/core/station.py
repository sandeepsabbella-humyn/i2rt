"""One arm's place in the scene: which arm, where its base is, and where its gift starts and should land."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from core.arm_profile import ArmProfile


@dataclass(eq=False)
class ArmStation:
    profile: ArmProfile
    pick_xyz: np.ndarray
    """Gift position at the start, world frame."""
    drop_xyz: np.ndarray
    """Where the gripper opens to release the gift, world frame."""
    base_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Arm base in the world frame. Arms face +X; the arm's own frame is the world frame shifted by this."""
    prefix: str = ""
    """Prepended to every name of this arm's bodies, joints, sites, gift and camera. The first arm uses ''."""
    label: str = ""

    def name(self, base_name: str) -> str:
        return f"{self.prefix}{base_name}"
