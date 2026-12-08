"""Contact classification: what touched what, how deep, and whether the run must fail."""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import mujoco
import numpy as np

from core.constants import SITE, TCP_SITE
from core.station import ArmStation


@dataclass
class CheckConfig:
    penetration_tolerance: float = 0.002
    """Fingertips (pads) may not penetrate the gift or the table by more than this, metres. A firm squeeze is a
    millimetre or so of soft-contact penetration; anything deeper is a pass-through."""
    touch_tolerance: float = 1e-4
    """Self-collision, arm/table and arm/gift contacts fail at any penetration deeper than this."""
    tcp_clearance: float = 0.01
    """Minimum distance from the TCP (flange frame) to the gift box, metres."""


(
    ROLE_OTHER,
    ROLE_ARM,
    ROLE_FINGER,
    ROLE_TABLE,
    ROLE_GIFT,
    ROLE_OTHER_STATION,
    ROLE_PARTNER_ARM,
    ROLE_PARTNER_FINGER,
    ROLE_CHAIR,
) = range(9)


@dataclass
class ContactStat:
    count: int = 0
    max_depth: float = 0.0
    first_time_seconds: Optional[float] = None
    pair: str = ""


class ContactMonitor:
    """Classifies every contact in a step and keeps the worst of each kind, plus the TCP-to-gift distance."""

    def __init__(self, model: mujoco.MjModel, station: ArmStation, other_stations: Sequence[ArmStation] = ()) -> None:
        """Watches one arm and its gift. Every body of ``other_stations`` (arms and gifts) counts as the other
        station's: touching it is an ``inter_arm`` hit."""
        self.model = model
        profile = station.profile
        arm_body_ids = {model.body(station.name(body_name)).id for body_name in profile.arm_body_names}
        finger_body_ids = {model.body(station.name(body_name)).id for body_name in profile.finger_body_names}
        own_gift_body_id = model.body(station.gift_name("gift")).id
        partners = [other for other in other_stations if other.gift_name("gift") == station.gift_name("gift")]
        partner_arm_body_ids = {model.body(p.name(n)).id for p in partners for n in p.profile.arm_body_names}
        partner_finger_body_ids = {model.body(p.name(n)).id for p in partners for n in p.profile.finger_body_names}
        other_station_body_ids = {
            model.body(other.name(body_name)).id
            for other in other_stations
            for body_name in (*other.profile.arm_body_names,)
        } | {model.body(other.gift_name("gift")).id for other in other_stations} - {own_gift_body_id}
        self.kinds = ("self", "arm_table", "arm_gift", "finger_table", "finger_gift")
        has_chair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chair_seat") >= 0
        if has_chair:
            self.kinds += ("arm_chair", "finger_chair")
        if other_stations:
            self.kinds += ("inter_arm",)
        self.role = np.full(model.ngeom, ROLE_OTHER, dtype=int)
        for geom_id in range(model.ngeom):
            body_id, name = model.geom_bodyid[geom_id], model.geom(geom_id).name
            if body_id in partner_finger_body_ids:
                self.role[geom_id] = ROLE_PARTNER_FINGER
            elif body_id in partner_arm_body_ids:
                self.role[geom_id] = ROLE_PARTNER_ARM
            elif body_id in finger_body_ids:
                self.role[geom_id] = ROLE_FINGER
            elif body_id in arm_body_ids:
                self.role[geom_id] = ROLE_ARM
            elif body_id in other_station_body_ids:
                self.role[geom_id] = ROLE_OTHER_STATION
            elif name == "floor" or name.startswith("table"):
                self.role[geom_id] = ROLE_TABLE
            elif name in ("chair_seat", "chair_side_left", "chair_side_right"):
                self.role[geom_id] = ROLE_CHAIR
            elif name == station.gift_name("gift_geom"):
                self.role[geom_id] = ROLE_GIFT
        self._kind = {
            (ROLE_ARM, ROLE_ARM): "self",
            (ROLE_ARM, ROLE_FINGER): "self",
            (ROLE_ARM, ROLE_TABLE): "arm_table",
            (ROLE_ARM, ROLE_GIFT): "arm_gift",
            (ROLE_FINGER, ROLE_TABLE): "finger_table",
            (ROLE_ARM, ROLE_CHAIR): "arm_chair",
            (ROLE_FINGER, ROLE_CHAIR): "finger_chair",
            (ROLE_FINGER, ROLE_GIFT): "finger_gift",
            (ROLE_ARM, ROLE_OTHER_STATION): "inter_arm",
            (ROLE_FINGER, ROLE_OTHER_STATION): "inter_arm",
            (ROLE_GIFT, ROLE_OTHER_STATION): "inter_arm",
            (ROLE_GIFT, ROLE_PARTNER_ARM): "arm_gift",
            (ROLE_GIFT, ROLE_PARTNER_FINGER): "finger_gift",
            (ROLE_ARM, ROLE_PARTNER_ARM): "inter_arm",
            (ROLE_ARM, ROLE_PARTNER_FINGER): "inter_arm",
            (ROLE_FINGER, ROLE_PARTNER_ARM): "inter_arm",
            (ROLE_FINGER, ROLE_PARTNER_FINGER): "inter_arm",
        }  # a partner arm shares this arm's gift: its touching the gift is judged like this arm's own  # finger/finger (the two pads meeting when closed on nothing) and gift/table are not hits
        self.stats = {kind_name: ContactStat() for kind_name in self.kinds}
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, station.name(TCP_SITE))
        self.grasp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, station.name(SITE))
        self.gift_body = own_gift_body_id
        self.gift_half = np.asarray(model.geom(station.gift_name("gift_geom")).size, float)
        self.tcp_min = np.inf
        self.grasp_min = np.inf

    def _box_sdf(self, data: mujoco.MjData, point: np.ndarray) -> float:
        local = data.xmat[self.gift_body].reshape(3, 3).T @ (point - data.xpos[self.gift_body])
        excess = np.abs(local) - self.gift_half
        return float(np.linalg.norm(np.maximum(excess, 0.0)) + min(excess.max(), 0.0))

    def scan(self, data: mujoco.MjData, time_seconds: float) -> None:
        model = self.model
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            kind = self._kind.get(tuple(sorted((self.role[contact.geom1], self.role[contact.geom2]))))
            if kind is None:
                continue
            depth = -float(contact.dist)
            contact_stat = self.stats[kind]
            contact_stat.count += 1
            if contact_stat.first_time_seconds is None:
                contact_stat.first_time_seconds = time_seconds
            if depth > contact_stat.max_depth:
                contact_stat.max_depth = depth
                contact_stat.pair = f"{model.body(model.geom_bodyid[contact.geom1]).name}/{model.body(model.geom_bodyid[contact.geom2]).name}"
        self.tcp_min = min(self.tcp_min, self._box_sdf(data, data.site_xpos[self.tcp_id]))
        self.grasp_min = min(self.grasp_min, self._box_sdf(data, data.site_xpos[self.grasp_id]))

    def failures(self, check_config: CheckConfig, tcp_check: bool = True) -> List[str]:
        failure_messages = []
        for kind in self.kinds:
            contact_stat = self.stats[kind]
            tolerance = (
                check_config.penetration_tolerance if kind.startswith("finger") else check_config.touch_tolerance
            )
            if contact_stat.max_depth > tolerance:
                failure_messages.append(
                    f"{kind}: {contact_stat.max_depth * 1000:.1f} mm deep at t={contact_stat.first_time_seconds:.2f}s ({contact_stat.pair}), limit {tolerance * 1000:.1f} mm"
                )
        if tcp_check and self.tcp_min < check_config.tcp_clearance:
            failure_messages.append(
                f"tcp: came within {self.tcp_min * 1000:.0f} mm of the gift, limit {check_config.tcp_clearance * 1000:.0f} mm"
            )
        return failure_messages
