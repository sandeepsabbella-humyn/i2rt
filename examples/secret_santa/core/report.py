"""Printing the outcome of a physics run."""

from typing import Dict

import numpy as np

from core.arm_profile import ArmProfile, ControlMode
from core.physics import ControlConfig


def print_physics_report(
    result: Dict[str, object], drop_xyz: np.ndarray, control: ControlConfig, profile: ArmProfile
) -> None:
    np.set_printoptions(precision=2, suppress=True)
    if profile.control_mode is ControlMode.POSITION_ACTUATORS:
        print(f"\n=== tracking ({profile.name}: the model's position actuators and gravity compensation) ===")
    else:
        print(
            f"\n=== tracking (PD + gravity comp; joint friction {'on' if control.joint_friction else 'off'}, "
            f"friction FF {'on' if control.friction_ff else 'off'}, ki {control.ki}) ==="
        )
    print("joint error RMS [deg]:", result["joint_err_deg_rms"])
    print("joint error max [deg]:", result["joint_err_deg_max"])
    print(f"tool-tip error: RMS {result['ee_err_mm_rms']:.1f} mm, max {result['ee_err_mm_max']:.1f} mm")
    if result["gains_clipped"]:
        print("gains clipped to the MIT range:", ", ".join(result["gains_clipped"]))
    if result["wrench_rms"] is not None and result["wrench_rms"].any():
        print(
            f"disturbance injected: force RMS {np.round(result['wrench_rms'][:3], 2)} N, "
            f"torque RMS {np.round(result['wrench_rms'][3:], 3)} N m (per axis x, y, z)"
        )
    print(
        "peak torque / motor limit per joint:",
        np.round(result["torque_util_max"], 2),
        "| steps clipped:",
        np.round(100 * result["torque_sat_frac"], 1),
        "%",
    )
    print("=== payload ===")
    print(
        f"gift lifted {result['gift_lifted_m'] * 100:.1f} cm; max gift-to-tool offset while carried "
        f"{result['carry_gift_to_tool_mm_max']:.0f} mm"
    )
    if result["person_catches_gift"]:
        print(
            f"gift let go {result['gift_release_error_m'] * 1000:.0f} mm from the drop point "
            f"{np.round(drop_xyz, 3)} (the person catches it; it then falls to {np.round(result['gift_final_xyz'], 3)})"
        )
    else:
        print(
            f"gift final xyz {np.round(result['gift_final_xyz'], 3)}  drop point (x, y) {np.round(drop_xyz[:2], 3)}  "
            f"xy error {result['gift_xy_err_to_target_m'] * 1000:.0f} mm  resting on table: "
            f"{result['gift_resting_on_table']}"
        )
    print("=== collision checks (worst case over every physics step) ===")
    for kind, (contact_count, max_depth, pair) in result["contacts"].items():
        print(f"  {kind:13s} contacts {contact_count:5d}  max depth {max_depth * 1000:5.2f} mm  {pair}")
    print(
        f"  TCP (flange) closest to gift: {result['tcp_min_clearance_m'] * 1000:.0f} mm | "
        f"grasp_site closest: {result['grasp_site_min_clearance_m'] * 1000:.0f} mm (inside the box while it holds it)"
    )
    for failure in result["check_failures"]:
        print("  FAIL:", failure)
    print("PASS: delivered, no collisions" if result["passed"] else "FAIL")
