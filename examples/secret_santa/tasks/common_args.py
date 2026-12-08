"""The flags every scenario shares, so that all four read and behave the same way.

``gift-handover``, ``dual-gift-handover``, ``dance`` and ``cooperative-lift`` all inherit ``CommonArgs``. A scenario adds
only what is its own (its geometry, its trigger, its timings); it never re-declares a shared flag under another name.

The conventions:

- **Simulation is the default.** Nothing moves a real arm unless ``--hardware.enabled`` is given.
- ``--dry-run`` plans and checks, then stops: it connects to nothing and moves nothing.
- ``--viewer`` and ``--video`` are for the simulation, and are refused with ``--hardware.enabled``.
- ``--hardware.*`` is everything about the real arms (``enabled``, ``channels``, ``sim_robots``, ``playback_slowdown``,
  the stall guard, the grip check). ``--hardware.sim-robots`` rehearses the real-arm code path without a CAN bus.
- ``--planner.*``, ``--control.*`` and ``--checks.*`` configure the planner, the controller and the contact checks.
- Names carry their unit (``..._seconds``, ``..._deg``, ``..._meters``), and the same thing has the same name everywhere.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

from core.contact_checks import CheckConfig
from core.dual_hardware import HardwareOptions, resolve_channels
from core.physics import ControlConfig
from core.planning import PlannerConfig


@dataclass
class CommonArgs:
    scene: Literal["scene_1", "scene_2"] = "scene_1"
    """Which scene to run in (see ``tasks/layouts.py``). ``scene_2`` takes its geometry from the layout and ignores
    ``--task.*`` and ``--packet.*``; edit ``scene_2_layout`` to change it."""
    arm_type: Literal["yam", "piper"] = "yam"
    gripper: Literal["linear_4310", "linear_3507", "crank_4310"] = "linear_4310"
    """Gripper of the YAM arms (the Piper has its own)."""
    dry_run: bool = False
    """Plan and check for collisions only: connect to nothing and move nothing."""
    viewer: bool = False
    """Watch the simulation live in a MuJoCo window, in real time."""
    video: Optional[str] = None
    """Also write a GIF of the simulation here (works headless)."""
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    hardware: HardwareOptions = field(default_factory=HardwareOptions)
    """Real arms instead of the simulation: ``--hardware.enabled``. Nothing else here does anything without it."""


def check_flag_combinations(args: CommonArgs, arm_count: int) -> None:
    """Refuse flag combinations that would otherwise be silently ignored, or that mix the simulation with real arms.
    ``arm_count`` is how many arms the scenario drives: ``--hardware.channels`` must name one channel per arm."""
    hardware = args.hardware
    if hardware.enabled and (args.viewer or args.video):
        raise SystemExit("--viewer and --video are for the simulation; drop them or drop --hardware.enabled")
    if not hardware.enabled and hardware.sim_robots:
        raise SystemExit("--hardware.sim-robots needs --hardware.enabled")
    if not hardware.enabled and hardware.channels is not None:
        raise SystemExit("--hardware.channels needs --hardware.enabled")
    if hardware.enabled:
        resolve_channels(hardware, arm_count)  # refuses a wrong number of channels
