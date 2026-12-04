"""Gain analysis and robustness sweeps for the gift handover's joint controller.

    python tune_gains.py analyze            # closed-form: damping, bandwidth, delay margin, tool stiffness
    python tune_gains.py delay              # simulated latency sweep: where does the loop go unstable?
    python tune_gains.py sweep              # Monte-Carlo: gain scale x disturbance size x seeds

Why these three. With exact gravity compensation, joint PD with any kp, kd > 0 is stable for a rigid arm
(Takegaki & Arimoto, 1981): in continuous time there is no gain that destabilises it. What limits the gains on
the real arm is *outside* that proof, and each mode probes one limit:

* ``analyze``: per joint, the damping ratio and the **delay margin** (how much loop latency the loop tolerates
  before it goes unstable) from the closed-form phase margin of ``(kd s + kp) / (I s^2)``; and the tool-space
  **compliance** ``J Kp^-1 J^T``, which is how far a given wrench pushes the tool at DC.
* ``delay``: the same margin measured in the dynamic sim, so the analysis can be checked against it.
* ``sweep``: tracking, task success and motor-torque headroom under random wrenches, across gain scales. The
  MIT-mode caps (kp <= 500, kd <= 5) and each motor's torque limit are enforced, so gains the motor cannot take
  show up as clipped rather than as a result that cannot be reproduced on hardware.
"""

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Dict, List, Literal, Tuple

import mujoco
import numpy as np
import tyro
from core.constants import ARM_DOFS, MIT_KD_MAX, MIT_KP_MAX
from core.physics import summarize
from tasks.gift_handover import Args, make_sim, plan_handover

from i2rt.motor_drivers.utils import MotorType
from i2rt.robots.utils import ArmType, _load_arm_config


@dataclass
class TuneArgs:
    mode: Literal["analyze", "delay", "sweep"] = "analyze"
    base: Args = field(default_factory=Args)
    """The handover to evaluate (task geometry, controller options, ...)."""
    force_std: float = 2.0
    """Nominal disturbance: stationary std of each force axis, N (what the sweep's 1.0x means)."""
    torque_std: float = 0.2
    """Nominal disturbance: stationary std of each torque axis, N m."""
    latency_ms: float = 2.0
    """Loop latency assumed by ``sweep``. The real loop is a ~1 kHz host thread plus a CAN round trip; 2 ms is an
    assumption, not a measurement."""
    kp_scales: Tuple[float, ...] = (1.0, 2.0)
    """kp multipliers for the shoulder/elbow (joints 1-3); kd is scaled by sqrt of the same (keeps the damping ratio),
    then clipped to the MIT range."""
    wrist_kp_scales: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    """kp multipliers for the wrist (joints 4-6)."""
    wrist_kd_scale: float = 1.0
    """Fixed kd multiplier for the wrist. Not tied to sqrt(kp): the wrist is already over-damped (zeta > 1) and its
    inertia is tiny, so its delay margin is ~ (pi/2) I / kd and a larger kd *shrinks* it."""
    dist_scales: Tuple[float, ...] = (1.0, 2.0, 4.0)
    seeds: int = 3
    delays_ms: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
    workers: int = 8


# ------------------------------------------------------------------------------------------------
# analyze
# ------------------------------------------------------------------------------------------------


def _delay_margin(kp: float, kd: float, inertia: float) -> Tuple[float, float, float]:
    """(crossover rad/s, phase margin rad, delay margin s) of L(s) = (kd s + kp) / (I s^2)."""
    wc = np.sqrt((kd**2 + np.sqrt(kd**4 + 4 * inertia**2 * kp**2)) / (2 * inertia**2))
    pm = np.arctan(kd * wc / kp)
    return float(wc), float(pm), float(pm / wc)


def analyze(a: TuneArgs) -> None:
    planner, _, trajectory = plan_handover(a.base)
    a.base.control = replace(a.base.control, latency_seconds=None)
    sim = make_sim(a.base, planner)
    m, d = sim.model, mujoco.MjData(sim.model)
    controller = sim.controllers[0]
    kp, kd, armature = controller.kp, controller.kd, sim.control.armature
    arm_hardware_config = _load_arm_config(ArmType.YAM)
    tmax = np.array([MotorType.get_motor_constants(t).TORQUE_MAX for _, t in arm_hardware_config.motor_list])
    site = m.site("grasp_site").id

    inertia = np.zeros((0, ARM_DOFS))
    grav = np.zeros((0, ARM_DOFS))
    comp_t = comp_r = np.zeros(0)
    jac_t = np.zeros((0, 3, ARM_DOFS))
    M = np.zeros((m.nv, m.nv))
    for row in trajectory.joint_positions[::5]:
        controller.set_state(d, row[:ARM_DOFS], row[ARM_DOFS], np.array([0.0, 0.0, -5.0]))
        mujoco.mj_forward(m, d)
        mujoco.mj_fullM(m, d, M)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, :ARM_DOFS], jr[:, :ARM_DOFS]])
        C = J @ np.diag(1.0 / kp) @ J.T  # tool compliance: displacement (m, rad) per unit wrench (N, N m)
        inertia = np.vstack([inertia, np.diag(M)[:ARM_DOFS] + armature])
        grav = np.vstack([grav, np.abs(d.qfrc_bias[:ARM_DOFS])])
        comp_t = np.append(comp_t, np.linalg.eigvalsh(C[:3, :3]).max())
        comp_r = np.append(comp_r, np.linalg.eigvalsh(C[3:, 3:]).max())
        jac_t = np.concatenate([jac_t, jp[None, :, :ARM_DOFS]])

    print(f"\n=== per-joint loop (kp, kd as configured; MIT caps kp<={MIT_KP_MAX:.0f}, kd<={MIT_KD_MAX:.0f}) ===")
    print("joint   kp    kd   I_eff [kg m^2]   wn [Hz]   zeta     delay margin [ms]   gravity peak / TMAX")
    margins = []
    for j in range(ARM_DOFS):
        i_lo, i_hi = inertia[:, j].min(), inertia[:, j].max()
        wn = np.sqrt(kp[j] / np.array([i_hi, i_lo])) / (2 * np.pi)
        zeta = kd[j] / (2 * np.sqrt(kp[j] * np.array([i_hi, i_lo])))
        dm = [_delay_margin(kp[j], kd[j], i)[2] * 1000 for i in (i_lo, i_hi)]
        margins.append(min(dm))
        print(
            f"  {j + 1}   {kp[j]:5.0f} {kd[j]:5.1f}   {i_lo:6.4f}..{i_hi:6.4f}   {wn[0]:4.1f}..{wn[1]:4.1f}   "
            f"{zeta[0]:.2f}..{zeta[1]:.2f}    {min(dm):6.1f}..{max(dm):6.1f}         "
            f"{grav[:, j].max():5.1f} / {tmax[j]:.0f} N m = {100 * grav[:, j].max() / tmax[j]:.0f} %"
        )
    print(f"\nsmallest delay margin: {min(margins):.1f} ms (joint {int(np.argmin(margins)) + 1}).")
    print("Compare with your real loop latency: if it is under a third of this, the loop is comfortably stable.")
    print("Caveat: per-joint, diagonal inertia only (ignores coupling), no friction; use `delay` to confirm in sim.")

    f3, t3 = 3 * a.force_std, 3 * a.torque_std
    print("\n=== tool compliance under disturbance (static, gravity comp assumed exact) ===")
    print(
        f"worst-case over the trajectory: {1000 * comp_t.max():.1f} mm/N translational, "
        f"{1000 * comp_r.max():.1f} mrad/(N m) rotational"
    )
    print(
        f"-> a {f3:.0f} N push (3 sigma of the nominal disturbance) holds the tool off by up to "
        f"{1000 * comp_t.max() * f3:.1f} mm; a {t3:.1f} N m torque turns it by up to {np.degrees(comp_r.max() * t3):.2f} deg"
    )
    # joint torque a 3-sigma force demands, against the motor headroom left after gravity
    tau_f = np.abs(np.einsum("kij,i->kj", jac_t, np.full(3, f3 / np.sqrt(3))))
    head = tmax - grav.max(axis=0)
    print(
        "peak joint torque from a 3-sigma force vs headroom after gravity [N m]:",
        np.round(tau_f.max(axis=0), 2),
        "vs",
        np.round(head, 1),
    )


# ------------------------------------------------------------------------------------------------
# simulated runs (delay + sweep)
# ------------------------------------------------------------------------------------------------


def _evaluate(args: Args) -> Dict[str, object]:
    os.chdir(tempfile.gettempdir())  # MuJoCo drops MUJOCO_LOG.TXT in the cwd when it warns
    planner, _, trajectory = plan_handover(args)
    sim = make_sim(args, planner)
    [tracking_log] = sim.run([trajectory.joint_positions], [trajectory.labels], trajectory.timestep_seconds)
    r = summarize(tracking_log, np.array(args.task.drop_xyz), sim.scene_config, args.checks)
    finite = bool(
        np.isfinite(np.array(tracking_log.actual_joint_positions)).all()
        and np.isfinite(np.array(tracking_log.gift)).all()
    )
    return {
        "ok": float(finite and bool(r["passed"])),
        "rms": float(r["ee_err_mm_rms"]) if finite else np.inf,
        "max": float(r["ee_err_mm_max"]) if finite else np.inf,
        "util": float(np.max(r["torque_util_max"])) if finite else np.inf,
        "sat": float(np.max(r["torque_sat_frac"])) * 100 if finite else 100.0,
        "cause": (
            ""
            if r["passed"]
            else (
                "diverged"
                if not finite
                else (r["check_failures"][0].split(":")[0] if r["check_failures"] else "not delivered")
            )
        ),
    }


def _jobs_args(
    a: TuneArgs, kp_scale: float, dist_scale: float, seed: int, latency_ms: float, wrist_kp_scale: float = 1.0
) -> Args:
    control = replace(
        a.base.control,
        kp_scale=kp_scale,
        kd_scale=float(np.sqrt(kp_scale)),
        wrist_kp_scale=wrist_kp_scale,
        wrist_kd_scale=a.wrist_kd_scale,
        latency_seconds=latency_ms / 1000.0,
    )
    disturbance = replace(
        a.base.disturbance, force_std=a.force_std * dist_scale, torque_std=a.torque_std * dist_scale, seed=seed
    )
    return replace(a.base, control=control, disturbance=disturbance)


def _map(jobs: List[Args], workers: int) -> List[Dict[str, object]]:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_evaluate, jobs))


def delay_sweep(a: TuneArgs) -> None:
    jobs = [_jobs_args(a, a.base.control.kp_scale, 0.0, 0, ms, a.base.control.wrist_kp_scale) for ms in a.delays_ms]
    res = _map(jobs, a.workers)
    print("\n=== latency sweep (configured gains, no disturbance, explicit PD) ===")
    print("latency [ms]   tool RMS [mm]   tool max [mm]   passed")
    for ms, r in zip(a.delays_ms, res, strict=True):
        print(f"  {ms:6.1f}        {r['rms']:9.1f}      {r['max']:10.1f}      {'yes' if r['ok'] else 'NO'}")


def sweep(a: TuneArgs) -> None:
    cells = [(kp, wk, ds) for kp in a.kp_scales for wk in a.wrist_kp_scales for ds in a.dist_scales]
    jobs = [_jobs_args(a, kp, ds, seed, a.latency_ms, wk) for kp, wk, ds in cells for seed in range(a.seeds)]
    res = _map(jobs, a.workers)
    print(
        f"\n=== gain x disturbance sweep ({a.latency_ms:.0f} ms loop latency, {a.seeds} seeds per cell; shoulder kd scaled by "
        f"sqrt(kp scale) then clipped to the MIT range; wrist kd x{a.wrist_kd_scale}) ==="
    )
    print(
        f"disturbance 1.0x = {a.force_std} N and {a.torque_std} N m std per axis, correlation "
        f"{a.base.disturbance.corr_time_seconds * 1000:.0f} ms"
    )
    print(
        "shoulder kp x | wrist kp x | dist x | passed | tool RMS [mm] | tool max, worst seed [mm] | peak torque/limit | clipped % | failure"
    )
    for i, (kp, wk, ds) in enumerate(cells):
        rs = res[i * a.seeds : (i + 1) * a.seeds]
        passed = int(sum(r["ok"] for r in rs))
        causes = sorted({str(r["cause"]) for r in rs if r["cause"]})
        print(
            f"   {kp:4.1f}      |   {wk:4.1f}     | {ds:4.1f}   |  {passed}/{a.seeds}   |   {np.mean([r['rms'] for r in rs]):7.1f}     |"
            f"       {max(r['max'] for r in rs):8.1f}          |      {max(r['util'] for r in rs):5.2f}        |  {max(r['sat'] for r in rs):5.1f}    | {', '.join(causes)}"
        )


if __name__ == "__main__":
    ta = tyro.cli(TuneArgs)
    {"analyze": analyze, "delay": delay_sweep, "sweep": sweep}[ta.mode](ta)
