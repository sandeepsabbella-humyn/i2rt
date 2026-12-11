"""How long one hand-following IK step takes on this machine: run it on the Jetson before the first real follow.

    python runner.py ik-benchmark

It follows a circle of ``--radius-metres`` at ``--speed`` with the gift held level, one warm-started IK solve per
control tick, exactly as ``core/hand_follow.py`` does. The follow loop has ``1 / --planner.control-hz`` per tick; IK
should take a small part of it, since the tick also reads and commands the arm.
"""

import time
from dataclasses import dataclass, field
from typing import Annotated, Literal, Tuple

import numpy as np
import tyro
from core.arm_profile import get_arm_profile
from core.planning import IKPlanner, PlannerConfig
from tasks.gift_handover import top_down_rotation

from i2rt.robots.utils import GripperType

IK_SHARE_OF_TICK = 0.25


@dataclass
class IKBenchmarkArgs:
    arm_type: Literal["yam"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    centre: Tuple[float, float, float] = (0.31, 0.0, 0.12)
    """Circle centre, base frame, metres: the default handover zone's middle."""
    radius_metres: float = 0.05
    speed: float = 0.12
    """Metres per second along the circle: hand_follow's default speed cap."""
    tick_count: int = 1000


def run(args: Annotated[IKBenchmarkArgs, tyro.conf.arg(name="")]) -> None:
    profile = get_arm_profile(args.arm_type, GripperType(args.gripper))
    planner = IKPlanner(profile, args.planner)
    timestep_seconds = 1.0 / args.planner.control_hz
    rotation = top_down_rotation(0.0)
    centre = np.array(args.centre, float)
    seed = np.concatenate([[np.arctan2(centre[1], centre[0])], profile.top_down_seed_tail])
    joints = planner.solve(centre + [args.radius_metres, 0.0, 0.0], rotation, seed)
    if joints is None:
        raise SystemExit(f"the circle's start {np.round(centre, 3).tolist()} + radius is out of reach")
    durations, failures, worst_miss = [], 0, 0.0
    radians_per_tick = args.speed * timestep_seconds / args.radius_metres
    for tick in range(args.tick_count):
        angle = tick * radians_per_tick
        target = centre + args.radius_metres * np.array([np.cos(angle), np.sin(angle), 0.0])
        started = time.perf_counter()
        solved = planner.solve(target, rotation, joints)
        durations.append(time.perf_counter() - started)
        if solved is None:
            failures += 1
            continue
        joints = solved
        worst_miss = max(worst_miss, float(np.linalg.norm(planner.fk(joints)[:3, 3] - target)))
    milliseconds = np.array(durations) * 1000
    budget = timestep_seconds * 1000 * IK_SHARE_OF_TICK
    p99 = float(np.percentile(milliseconds, 99))
    print(f"{args.tick_count} ticks at {args.planner.control_hz:.0f} Hz: IK median {np.median(milliseconds):.2f} ms, "
          f"p99 {p99:.2f} ms, max {milliseconds.max():.2f} ms; {failures} failures; worst miss "
          f"{worst_miss * 1000:.2f} mm")  # fmt: skip
    if failures or p99 > budget:
        print(f"TOO SLOW or failing: keep IK under {budget:.1f} ms (a quarter of the tick) before following a hand")
        raise SystemExit(1)
    print(f"ok: p99 is under a quarter of the {timestep_seconds * 1000:.0f} ms tick")
