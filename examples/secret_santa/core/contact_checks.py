"""Contact classification: what touched what, how deep, and whether the run must fail."""

from dataclasses import dataclass
from typing import List, Optional

import mujoco
import numpy as np

from core.constants import SITE, TCP_SITE


class CheckConfig:
    pen_tol: float = 0.002
    """Fingertips (pads) may not penetrate the gift or the table by more than this, metres. A firm squeeze is a
    millimetre or so of soft-contact penetration; anything deeper is a pass-through."""
    touch_tol: float = 1e-4
    """Self-collision, arm/table and arm/gift contacts fail at any penetration deeper than this."""
    tcp_clearance: float = 0.01
    """Minimum distance from the TCP (flange frame) to the gift box, metres."""


ROLE_OTHER, ROLE_ARM, ROLE_FINGER, ROLE_TABLE, ROLE_GIFT = range(5)


@dataclass
class ContactStat:
    count: int = 0
    max_depth: float = 0.0
    first_t: Optional[float] = None
    pair: str = ""


class ContactMonitor:
    """Classifies every contact in a step and keeps the worst of each kind, plus the TCP-to-gift distance."""

    KINDS = ("self", "arm_table", "arm_gift", "finger_table", "finger_gift")

    def __init__(self, model: mujoco.MjModel, arm_bodies: List[str]) -> None:
        self.model = model
        arm = {model.body(n).id for n in arm_bodies}
        fingers = {model.body(n).id for n in ("tip_left", "tip_right")}
        self.role = np.full(model.ngeom, ROLE_OTHER, dtype=int)
        for g in range(model.ngeom):
            b, name = model.geom_bodyid[g], model.geom(g).name
            if b in fingers:
                self.role[g] = ROLE_FINGER
            elif b in arm:
                self.role[g] = ROLE_ARM
            elif name == "floor" or name.startswith("table"):
                self.role[g] = ROLE_TABLE
            elif name == "gift_geom":
                self.role[g] = ROLE_GIFT
        self._kind = {
            (ROLE_ARM, ROLE_ARM): "self",
            (ROLE_ARM, ROLE_FINGER): "self",
            (ROLE_ARM, ROLE_TABLE): "arm_table",
            (ROLE_ARM, ROLE_GIFT): "arm_gift",
            (ROLE_FINGER, ROLE_TABLE): "finger_table",
            (ROLE_FINGER, ROLE_GIFT): "finger_gift",
        }  # finger/finger (the two pads meeting when closed on nothing) and gift/table are not hits
        self.stats = {k: ContactStat() for k in self.KINDS}
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.grasp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, SITE)
        self.gift_body = model.body("gift").id
        self.gift_half = np.asarray(model.geom("gift_geom").size, float)
        self.tcp_min = np.inf
        self.grasp_min = np.inf

    def _box_sdf(self, data: mujoco.MjData, point: np.ndarray) -> float:
        local = data.xmat[self.gift_body].reshape(3, 3).T @ (point - data.xpos[self.gift_body])
        q = np.abs(local) - self.gift_half
        return float(np.linalg.norm(np.maximum(q, 0.0)) + min(q.max(), 0.0))

    def scan(self, data: mujoco.MjData, t: float) -> None:
        m = self.model
        for i in range(data.ncon):
            c = data.contact[i]
            kind = self._kind.get(tuple(sorted((self.role[c.geom1], self.role[c.geom2]))))
            if kind is None:
                continue
            depth = -float(c.dist)
            st = self.stats[kind]
            st.count += 1
            if st.first_t is None:
                st.first_t = t
            if depth > st.max_depth:
                st.max_depth = depth
                st.pair = f"{m.body(m.geom_bodyid[c.geom1]).name}/{m.body(m.geom_bodyid[c.geom2]).name}"
        self.tcp_min = min(self.tcp_min, self._box_sdf(data, data.site_xpos[self.tcp_id]))
        self.grasp_min = min(self.grasp_min, self._box_sdf(data, data.site_xpos[self.grasp_id]))

    def failures(self, chk: CheckConfig, tcp_check: bool = True) -> List[str]:
        out = []
        for kind in self.KINDS:
            st = self.stats[kind]
            tol = chk.pen_tol if kind.startswith("finger") else chk.touch_tol
            if st.max_depth > tol:
                out.append(
                    f"{kind}: {st.max_depth * 1000:.1f} mm deep at t={st.first_t:.2f}s ({st.pair}), limit {tol * 1000:.1f} mm"
                )
        if tcp_check and self.tcp_min < chk.tcp_clearance:
            out.append(
                f"tcp: came within {self.tcp_min * 1000:.0f} mm of the gift, limit {chk.tcp_clearance * 1000:.0f} mm"
            )
        return out
