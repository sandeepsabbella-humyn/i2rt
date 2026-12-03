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

## Quick start: reproduce the reference run

No hardware, camera or GPU needed.

```bash
git clone <this repo> && cd i2rt
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .                       # pure Python install is enough (no compiler)

# 1. plan and validate only (about 10 s); prints the plan check and exits 0
python examples/gift_handover/gift_handover.py --dry-run

# 2. the full dynamic run with the simulated wrist camera as the trigger (about 1 min); writes a GIF and the
#    wrist-camera frames. Headless machines need MUJOCO_GL=egl.
MUJOCO_GL=egl python examples/gift_handover/gift_handover.py --physics --trigger sim \
    --video run.gif --snaps run_frames
```

Expected from step 2: `person confirmed by the wrist camera 3.4 s after start -> handover`, tool-tip error about
2.6 mm RMS, gift lifted about 10.6 cm and resting on the table within a few mm of the drop point, fingertip
pass-through depth about 0.2 mm (limit 2 mm), and a final `PASS: delivered, no collisions` with exit code 0. Any failed
collision or pass-through check prints `FAIL` and exits 1. `run_frames/` should look like the committed
[wrist_frames/](wrist_frames/) (21 frames plus `contact_sheet.jpg`). Small numeric differences across machines and
MuJoCo versions are normal. With nobody arriving (`--person-arrives-s -1 --wait-timeout-s 5`) the arm just waits and
the run exits 0.

To start from your own webcam instead (needs `pip install ultralytics`, see the trigger section below):

```bash
MUJOCO_GL=egl python examples/gift_handover/gift_handover.py --physics --trigger camera --detector yolo --video run.gif
```

Headless rendering needs `MUJOCO_GL=egl`.

Triggers: `enter` (keypress), `camera` (webcam or GoPro + detector), `sim` (simulated wrist camera, `--physics` only),
`now`.

## Layout (base frame)

Origin on the base plate, +X toward the person (straight ahead), +Y left, +Z up. The arm is bolted to the
table, so `table_z = 0`; the person stands across the table on +X.

- **Gift / start:** `--task.pick-bearing-deg` (default **-90**: 90 degrees to the arm's right of the person's
  direction) and `--task.pick-radius` (0.30 m).
- **Look pose (park):** `--task.park-radius/-z/-bearing-deg/-pitch-deg` (default 0.26 m out, 0.27 m up, tipped 10
  degrees up): the gripper points at the person so the wrist camera sees them. The arm waits here, goes to the gift
  once a person is seen, and returns here. A forward-pointing YAM reaches only about 0.24-0.30 m out at that height,
  so it is nearly stretched out (not near the base axis any more).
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

Reference run (starting from the look pose, joint friction on, plain PD): tool-tip tracking error 2.9 mm RMS / 8.1 mm max, gift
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

### External disturbances and gain tuning

`--dist.force-std N --dist.torque-std Nm` injects a random wrench on the gripper along all three force and all three
torque axes (low-passed Gaussian, `--dist.corr-time-s`, seeded). `--ctrl.latency-s` switches to an explicit PD whose
torque arrives that long after the state it used; `--ctrl.kp-scale/kd-scale/wrist-kp-scale/wrist-kd-scale` scale the
gains. Gains are clipped to the motor's MIT range (kp <= 500, **kd <= 5, which joints 1-3 already sit at**) and torques
to each motor's limit (28 N m on joints 1-3, 10 N m on 4-6).

[tune_gains.py](tune_gains.py) answers "which gains are safe":

```bash
python examples/gift_handover/tune_gains.py --mode analyze   # damping, bandwidth, delay margin, tool compliance
python examples/gift_handover/tune_gains.py --mode delay     # simulated latency sweep: where does the loop go unstable?
python examples/gift_handover/tune_gains.py --mode sweep     # gain scale x disturbance size x seeds, run in parallel
```

What it shows for the shipped YAM gains (loop latency and rotor inertia are assumptions, see the sim's limits):

- Joint PD with exact gravity compensation cannot be destabilised by gain alone; the limits are latency, the MIT caps
  and torque. The simulated instability edge is 6 to 7 ms of loop latency (the closed-form continuous-time margin is
  10.6 ms; the discrete step costs the rest).
- Torque is not the constraint: a 3-sigma push needs about 1.5 N m against 10 to 28 N m of headroom.
- The compliant link is the **wrist** (kp = 10). It is over-damped (zeta 1.3 to 2.3) with tiny inertia, so raise its kp
  and **leave its kd alone**: scaling kd by sqrt(kp) shrinks its delay margin (about (pi/2) I / kd) and makes it chatter.
- Shoulder kp x2 (kd stays at the cap), wrist kp x4 with kd x1 cut tool error under the nominal 2 N / 0.2 N m disturbance
  from 7.3 to 3.3 mm RMS, with no torque clipping, and cost about 1 ms of delay margin.

### Integral term: when it helps

Shoulder kp x2, wrist kp x4, 2 ms loop latency, 5 seeds, tool-tip RMS (worst-seed max) in mm; `ki` is the integral gain
as a fraction of kp per second (`--ctrl.ki`), `i_limit_frac` its clamp as a multiple of the joint's Coulomb friction
(`--ctrl.i-limit-frac`, default 1.5):

| disturbance | no ki | ki 1, clamp 1.5 | ki 1, clamp 5 | ki 10, clamp 1.5 |
|---|---|---|---|---|
| zero-mean noise only (2 N, 0.2 N m) | 3.2 (11.6) | 3.1 (12.8) | n/a | 3.1 (12.0) |
| constant bias only (3 N, 0.3 N m) | 3.2 (7.4) | 2.2 (6.0) | **1.4 (4.8)** | 2.0 (5.6) |
| bias + noise | 4.3 (12.0) | 3.6 (13.1) | **3.2 (13.0)** | 3.7 (12.2) |

- On zero-mean noise the integral does nothing (RMS unchanged, worst case slightly worse). It cannot, by design.
- On a constant bias a small ki is enough, but only if the clamp allows it: the default clamp (tied to friction, about
  0.45 N m at the shoulder) is below the torque a 3 N push needs, so it saturates. Clamp 5x removes most of the bias;
  beyond that nothing more is gained (the remaining 1.3 mm is trajectory lag). Raising ki past 1 buys little.
- Peak error under noise is set by fast transients, which an integral is too slow to touch.
- The friction feedforward (`--ctrl.friction-ff`) helped on the shipped gains with no disturbance, but with disturbances
  present it did not (3.4 vs 3.2 mm): a disturbance-driven velocity flips `sign(q_dot)` and injects torque in the wrong
  direction.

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

One camera: a GoPro on the **wrist**, looking along the approach axis. The arm waits at the look pose; no person means
no motion, a person means the handover.

**In sim** (`--physics --trigger sim`): MuJoCo has a `wrist_cam` on the gripper (70 degree pinhole, 10 cm behind the
fingertips). [sim_camera.py](sim_camera.py)'s `SimCamera` renders it behind the repo's `Camera` protocol, like
`MFCamera`. The stand-in person is hidden until `--person-arrives-s` (negative = never); the wait gives up after
`--wait-timeout-s` with no handover. The GIF shows the wrist view with the detection box in a corner.

```bash
MUJOCO_GL=egl python examples/gift_handover/gift_handover.py --physics --trigger sim --video out.gif
```

Limit: the person is a capsule figure that real detectors will not recognise, so `SimPersonOracle` finds them in
MuJoCo's segmentation render (box height >= 35% of the frame). That tests the wait/trigger logic and what the camera
sees, **not detector accuracy**. Real detection needs real footage or a textured human.

**With a real camera** (`--trigger camera`): `--camera-source` is a device index (webcam, HDMI capture card) or a
`udp://` / `rtsp://` URL. Works with `--physics` too, so a webcam or GoPro can start the sim handover. `--detector`
picks the person detector:

- `yolo`: Ultralytics YOLO, person class only (`--yolo-model yolov8n.pt`, `--yolo-conf 0.5`). About 60 ms a frame on
  CPU. Not a repo dependency (AGPL-3.0): `pip install ultralytics` (CPU torch is enough); the weights download into the
  current directory on first use.
- `hog` (default): OpenCV's full-body HOG, no extra dependency but weak, especially when a table hides the legs.

A person counts after 5 consecutive frames whose box is at least `--min-person-height-frac` (0.35) of the frame
height, a proxy for "at the table". `--preview` shows the camera with the boxes (needs a display).

**GoPro over USB (`--gopro`)**: no SD card, HDMI capture card or extra Linux packages beyond `ffmpeg`.

```bash
# camera on USB-C (data cable), USB mode = "GoPro Connect" (the default); needs ffmpeg on PATH
MUJOCO_GL=egl python examples/gift_handover/gift_handover.py --gopro --detector yolo --physics
```

`--gopro` finds the camera on its USB network link (it shows up as `172.2X.1YZ.51`; override with `--gopro-ip`), asks it
over its HTTP API to start the webcam stream (720p, Linear lens), reads the UDP video through an `ffmpeg` subprocess,
and stops the stream on exit, including on Ctrl-C. It implies `--trigger camera`. The Hero 12 gets warm in webcam mode:
do not leave it streaming for long.

The loop with a camera trigger (stop with Ctrl-C, or `--once` for one run): wait for a person, run the handover,
wait `--cooldown-s` (5 s), wait until nobody has been in view for 2 s, then wait for the next person.

Notes from bring-up:
- The log may show a few `non-existing PPS` lines when joining the stream: the decoder starts mid-GOP and waits for the
  next keyframe (the GoPro sends one every 0.33 s). The `ffmpeg` reader hides them.
- First frame takes about 1.6 s through the `ffmpeg` reader (6.7 s through OpenCV, which ignores shorter probe settings).
- If no frame arrives for 3 s the trigger prints a warning, cannot fire, and restarts the reader until frames return.
- `GoProStream.start` waits for the camera to be idle and retries: a start sent right after an exit was once unanswered
  for over 8 s.
- `--video` is slow: rendering plus GIF encoding took about 55 s against 1.5 s for the physics itself, and the cooldown
  starts only after the GIF is written. Leave `--video` off for trigger testing.

### Wrist-camera frames of a run

`--snaps DIR` (with `--physics`; `--snap-period-s`, default 1 s) saves what the wrist camera sees during the run,
each frame stamped with the simulated time and the plan segment, plus `contact_sheet.jpg`. A committed run is in
[wrist_frames/](wrist_frames/) (`--physics --trigger sim --snaps examples/gift_handover/wrist_frames`, 21 frames):

- 0-3 s `waiting`: the look pose, empty table; the person steps in at 3 s and is confirmed at 3.4 s.
- 5-7 s `above_pick` -> `grasp`: the arm swings to the gift (blue marker) and closes on it.
- 9-13 s `above_drop`: the gift is carried to the green marker; the jaws occlude it from this viewpoint.
- 14-15 s `release` -> `retreat`: the gift is down on the green marker.
- 16-20 s `park_return` -> `tail`: back at the look pose, person in view again.

It is a view from the gripper, not an external one, so it shows alignment with the gift and drop marker but not the
whole arm. The frames are from one nominal run (no disturbances).

## Perception-driven pick (`--pick-mode detect`)

Instead of a fixed grasp point, the arm goes from the parked look pose to an **observe pose** (top-down, `observe_height`
= 0.15 m over the nominal pick spot), waits for the arm and the GoPro's ~0.4 s latency to settle, takes several
frames, finds the gift, converts the detection to a point on the table, **plans the pick/carry/drop/return from where
it is**, collision-checks that plan, and only then plays it.

    # sim end to end: the true gift is 4 cm / 3 cm off nominal; the oracle finds it in the rendered wrist image
    python gift_handover.py --pick-mode detect --physics --trigger now --sim-gift-offset 0.04 0.03
    # hardware: YOLO looking for the class your gift is detected as
    python gift_handover.py --pick-mode detect --gopro --detector yolo --gift-classes cup --detect-snaps snaps

- **Localisation.** No depth sensor: the pixel of the box centre is cast through the pinhole model (camera pose =
  forward kinematics of the measured joints + `--camera.offset-xyz`) onto the horizontal plane through the gift's
  mid-height. At least 3 of `--detect-frames` (7) frames must agree within 20 px.
- **Guards.** A detection farther than `--max-pick-offset` (8 cm) from the nominal spot, no stable detection, a ray that
  misses the table, or a plan that fails the collision check all return the arm to the park without picking. On hardware
  `--confirm-pick` (default on) prints the position and waits for Enter.
- `--detect-snaps DIR` saves each observe frame with the box, centre and result drawn on it.
- **Sim results** (oracle detector, no noise): position error 0.5-6 mm over offsets up to 7 cm; every offset case
  delivered without collisions. A detection 11 cm out was refused.

**What is a placeholder.** The camera offset `(0, -0.05, -0.10)` and the 70 degree vertical FOV are the *simulated*
camera. The real GoPro's mount and intrinsics are not measured: until they are, a detected position carries an error
you have not quantified, so keep `--confirm-pick` on and check the first pick by eye. The Linear lens still has
distortion; calibrate (OpenCV checkerboard) and pass `--camera.intrinsics fx fy cx cy` (pixels, at
`--camera.intrinsics-size`). The stock COCO model has no "gift" class, so `--gift-classes` has no default; the oracle
is only for sim. The grasp yaw stays `pick_yaw_deg` (the detector gives a position, not an orientation).

**Known environment issue (not this code):** on this machine EGL rendering through Mesa Zink aborts
(`VK_ERROR_DEVICE_LOST`) on about every other process start that creates a renderer, including the older
`--trigger sim`. Re-run it; it is not a plan failure.

## First-run checklist on hardware

1. `--dry-run`, then `--physics`, then `--sim`, with your measured coordinates.
2. Hand on the power switch; clear the workspace. The first motion is a 3 s joint-space ramp from wherever the
   arm is to the parked pose, which is **not** collision-checked. Start from a pose where that is safe.
3. The linear gripper auto-calibrates at startup (it moves).
4. Check `grasp_gripper` (0 = fully closed) against the real gift. The jaws stop on the gift; a bare 0 can
   squeeze hard.
5. Ctrl-C returns to the parked pose before `close()`, because `close()` zeroes torque and the arm sags.

## Not covered in v1

Full-body collision safety beyond the hull-based checks above, force- or pull-based release, grasp-orientation estimation, a
fine-tuned gift detector, calibrated camera extrinsics (hand-eye), and picking from a heap.
