# Gift handover (v1, no learning)

A YAM with a parallel gripper (`--arm yam`) picks a gift from a **fixed** spot and drops it at a **fixed**
target when a person appears. The motion is a short list of Cartesian waypoints for `grasp_site`; each
segment is sampled at 50 Hz, solved with `Kinematics.ik` (warm-started, so one IK branch), validated
offline, then streamed through `robot.command_joint_pos`.

```bash
python examples/gift_handover/gift_handover.py --dry-run                           # plan + validate, nothing moves
python examples/gift_handover/gift_handover.py --physics --trigger now --video out.gif   # dynamic sim, headless
python examples/gift_handover/gift_handover.py --physics --viewer --trigger now    # same, live MuJoCo window
python examples/gift_handover/gift_handover.py --sim --trigger enter               # kinematic SimRobot (no scene)
python examples/gift_handover/gift_handover.py --channel can0 --trigger camera --camera-source 0   # hardware
```

Headless rendering needs `MUJOCO_GL=egl`.

## Layout (base frame)

Origin on the base plate, +X toward the person (straight ahead), +Y left, +Z up. The arm is bolted to the
table, so `table_z = 0`; the person stands across the table on +X.

- **Gift / start:** `--task.pick-bearing-deg` (default **-90**: 90 degrees to the arm's right of the person's
  direction) and `--task.pick-radius` (0.30 m).
- **Parked pose:** `--task.park-radius/-z/-bearing-deg` (default 0.08 m out, 0.12 m up): gripper pointing down, close
  to the base's vertical axis. Every handover starts and ends here: the arm first sweeps (joint-space) to the gift,
  picks it up, delivers it, and sweeps back.
- **Drop:** `--task.drop-xyz X Y Z`, the gripper centre when it opens (default 0.40, 0, 0.06).
- Measure these on the real table; the defaults are placeholders inside the YAM's reach.

Sequence: `park -> above_pick -> grasp (close) -> lift -> above_drop -> release (open) -> retreat -> park`.
The grasp point is 0.4 x the gift height above the table, so the pads (which run 5 cm up from `grasp_site`) span the
gift's centre of mass.

## Physics demo (`--physics`)

`SimRobot` only sets joint angles, so `--physics` runs a real dynamic MuJoCo simulation
([handover_scene.py](handover_scene.py)): a table with legs and floor, a stand-in person (visual only), blue/green
markers for pick and drop, and a physical 4x4x6 cm, 60 g gift. The arm is driven like the hardware: per joint
`tau = kp (q* - q) + kd (dq* - dq) + gravity`, with the YAM's own kp/kd and gravity from the model *without* the
gift, so the payload is an unmodelled disturbance. It then prints tracking error and a delivery verdict
(gift lifted, carried, and resting on the table within 5 cm of the drop point).

Reference run (parked start, joint friction on, plain PD): tool-tip tracking error 2.9 mm RMS / 8.1 mm max, gift
carried with a 7 mm offset to the tool, landed within 2 mm of the drop point, all collision checks clean.

### Joint friction and the controller

The plant gives each arm joint Coulomb friction from the arm config's `coulomb_friction` (N m); viscous drag is left
out (negligible at these speeds). `--ctrl.no-joint-friction` removes it. Two optional controller terms, tried on the
reference run (tool-tip RMS / max):

| controller | RMS | max |
|---|---|---|
| plant without friction (baseline) | 2.3 mm | 6.8 mm |
| plain PD, friction on | 2.9 mm | 8.1 mm |
| `--ctrl.friction-ff` (hardware-style `coulomb * sign(q_dot)`) | 2.3 mm | 6.9 mm |
| `--ctrl.ki 1` / `--ctrl.ki 3` (integral, clamped, anti-windup) | 2.4 / 2.1 mm | 6.4 / 6.5 mm |

The feedforward alone recovers the frictionless baseline. The integral helps similarly but is slower, can wind up
around contact, and its joint-2 peak error was larger at `ki 3`.

### Collision and pass-through checks (a failing run exits 1)

Checked at every planned sample before anything runs (kinematically, so also in `--dry-run` and before hardware),
and again at **every physics step** in `--physics`:

- **self-collision** between non-adjacent arm bodies, **arm vs table**, **arm vs gift**: fail on any penetration
  deeper than 0.1 mm;
- **fingertips vs gift and table**: fail if a pad penetrates deeper than `--checks.pen-tol` (2 mm). Contacts are
  stiffened so a firm grasp stays around 0.2 mm;
- **TCP vs gift**: the gripper's flange frame (`tcp_site`, ~15 cm behind the fingertips) must stay at least
  `--checks.tcp-clearance` (10 mm) from the gift box. The fingertip midpoint `grasp_site` is reported but is
  necessarily inside the gift's box while it is held between the jaws.

A plan that fails is rejected (`PLAN REJECTED ...`, exit 1) and never reaches the simulator or the robot.

What the sim assumes, so you do not over-trust it:
- Motor torque limits, joint friction, encoder quantisation and communication latency are **not** modelled.
- Reflected rotor inertia is a flat 0.005 kg m^2 per arm joint (needed for a stable step); not measured.
- The fingertips collide through flat box pads on their inner faces, because MuJoCo's convex hull of the hollow
  tip mesh grips a box badly. Gripper force is a PD on the finger slides (not the hardware's force limiter).
- Neighbouring links never collide (their hulls overlap by mm and would shove the arm). Non-adjacent self-collision
  is live and checked, but only against the convex hulls of the link meshes: full-body safety is not solved here.

## Reach

A top-down grasp on a YAM is reachable only up to about **0.19 m high**, falling with distance (about 0.14 m at
0.40 m out), and it runs out near **0.45 m** from the base at low height. If the person is across a deeper table
than that, place the drop closer than the person, or tip the gripper forward with `--task.drop-tilt-deg`
(50 degrees reached 0.50 m in planning). The planner refuses (naming the waypoint) anything unreachable, outside
joint limits, below the table floor, or faster than `--planner.max-joint-speed`.

## Trigger / camera

`--trigger camera` opens `--camera-source` with `cv2.VideoCapture`, so a GoPro works however it is connected
as long as the host sees it as a video source: USB webcam mode or an HDMI capture card (device index, e.g. `0`)
or an RTSP/UDP URL. Detection is OpenCV's HOG person detector (no new dependency, but weak); replace
`CameraPersonTrigger._person_present` with YOLO/MediaPipe if needed. A person counts after 5 consecutive frames
with a tall-enough box (a proxy for "at the table").

## First-run checklist on hardware

1. `--dry-run`, then `--physics`, then `--sim`, with your measured coordinates.
2. Hand on the power switch; clear the workspace. The first motion is a 3 s joint-space ramp from wherever the
   arm is to the parked pose, which is **not** collision-checked. Start from a pose where that is safe.
3. The linear gripper auto-calibrates at startup (it moves).
4. Check `grasp_gripper` (0 = fully closed) against the real gift. The jaws stop on the gift; a bare 0 can
   squeeze hard.
5. Ctrl-C returns to the parked pose before `close()`, because `close()` zeroes torque and the arm sags.

## Not covered in v1

Full-body collision safety beyond the hull-based checks above, force- or pull-based release, gift
detection, and picking from a heap.
