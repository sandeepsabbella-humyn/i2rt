# Gift handover (v1, no learning)

A YAM with a parallel gripper (`--arm-type yam`) picks a gift from a **fixed** spot and drops it at a **fixed**
target when a person appears. The motion is a short list of Cartesian waypoints for `grasp_site`; each
segment is sampled at 50 Hz, solved with `Kinematics.ik` (warm-started, so one IK branch), validated
offline, then streamed through `robot.command_joint_pos`.

```bash
python examples/secret_santa/runner.py gift-handover --dry-run                           # plan + validate, nothing moves
python examples/secret_santa/runner.py gift-handover --video out.gif                                # dynamic sim (the default), headless, writes a GIF
python examples/secret_santa/runner.py gift-handover --viewer                                       # same, live MuJoCo window
python examples/secret_santa/runner.py gift-handover --hardware.enabled --hardware.sim-robots --trigger enter   # rehearse the real-arm path (kinematic SimRobot, no scene)
python examples/secret_santa/runner.py gift-handover --hardware.enabled --hardware.channels can0 --trigger camera --camera-source 0   # the real arm
```

**Two scenes.** Everything runs in `scene_1` (the original layout) unless you add **`--scene scene_2`** to the command,
which puts the arms on the table's front edge with a chair in front of it (see [Two scenes](#two-scenes-scene_1-and-scene_2)):

```bash
python examples/secret_santa/runner.py gift-handover --scene scene_2 --viewer
```

### The AgileX Piper (simulation only)

```bash
python examples/secret_santa/runner.py gift-handover-piper --dry-run
python examples/secret_santa/runner.py gift-handover-piper --viewer
```

The same task on the Piper (`i2rt/robot_models/arm/agileX_piper/`), with defaults sized to its shorter reach. It is
driven by the model's own position actuators (with the target led ahead by `kv/kp` times the planned joint velocity, so
it tracks like the YAM's PD law instead of lagging: about 5 mm tool-tip RMS), so the `--control.*` gains do not apply,
so it runs in the simulation only (`--hardware.enabled`
refuses it) until a hardware driver exists.

**Assumption:** the Piper's joint limits (and actuator gains and force ranges) are taken from the Menagerie XML as
correct; they have not been checked against the real arm. The planner rejects anything outside those limits.

See the changelog for the `grasp_site`/`tcp_site` frames added to its model.

### Two arms at once (simulation only)

```bash
python examples/secret_santa/runner.py dual-gift-handover --dry-run
python examples/secret_santa/runner.py dual-gift-handover --trigger now --viewer
python examples/secret_santa/runner.py dual-gift-handover --trigger sim --person-arrival-seconds 3 7 --video out.gif
python examples/secret_santa/runner.py dual-gift-handover-piper --trigger now --viewer
```

Two arms of the same type, 0.80 m apart (`--base-spacing`), each with its own gift, person and camera. The world
frame is on the table between them; arm A (at +y) picks toward the table centre and arm B mirrors it. Each arm
starts when its own camera sees the person in front of it. See the changelog for how the mirror is built.

### Choreographed dance for two arms (simulation only)

```bash
python examples/secret_santa/runner.py dance --dry-run
python examples/secret_santa/runner.py dance --viewer
python examples/secret_santa/runner.py dance-piper --video dance.gif --beat-seconds 0.5
```

Both arms perform a short choreography in joint space (so no singularities): mirrored moves, an identical sway,
a solo each, then back to their look poses. Edit `SEGMENTS` in `tasks/dance.py` to change it; poses are role
fractions of each arm's measured safe swing, so the same sequence runs on the YAM and the Piper.

### Two arms lift one packet (simulation only)

```bash
python examples/secret_santa/runner.py cooperative-lift --dry-run
python examples/secret_santa/runner.py cooperative-lift --viewer
python examples/secret_santa/runner.py cooperative-lift-piper --video lift.gif
```

Both arms, grippers pointing down, grip the two ends of a 30 x 6 x 3 cm packet lying across them, lift it together
(only after both grips are confirmed: both fingers of both grippers touching the packet and stopped), carry it
along X and put it down unturned. The run passes when the packet arrives within 5 cm of the target, level, with no
collisions. `--packet.pick-x`, `--packet.drop-x`, `--packet.size` and `--base-spacing` set the layout; the Piper's
defaults are closer in because its top-down reach is shorter.

### Two scenes: `scene_1` and `scene_2`

**To switch from scene 1 to scene 2, add `--scene scene_2` to any `runner.py` command** (`gift-handover`,
`dual-gift-handover`, `dance`, `cooperative-lift`). Leaving it out, or `--scene scene_1`, runs the original layout. The
Piper variants run in `scene_1` only. For example:

```bash
python examples/secret_santa/runner.py gift-handover --scene scene_2 --viewer                      # one arm, at y = -0.33
python examples/secret_santa/runner.py dual-gift-handover --scene scene_2 --dry-run
python examples/secret_santa/runner.py cooperative-lift --scene scene_2 --video lift.gif
python examples/secret_santa/runner.py dance --scene scene_2 --viewer
```

**The flags are the same for every scenario** (`gift-handover`, `dual-gift-handover`, `dance`, `cooperative-lift`). They all
inherit one set, defined in [tasks/common_args.py](tasks/common_args.py):

| I want to | Flag |
|---|---|
| simulate | nothing: **the simulation is the default** |
| plan and check only | `--dry-run` |
| watch it live | `--viewer` |
| write a GIF | `--video out.gif` |
| use the second scene | `--scene scene_2` |
| drive the real arm(s) | `--hardware.enabled`, with `--hardware.channels` (one CAN channel per arm, left arm first), `--hardware.playback-slowdown`, ... |
| rehearse the real-arm code path with no CAN bus | `--hardware.enabled --hardware.sim-robots` |

Nothing moves a real arm unless `--hardware.enabled` is given. `--viewer` and `--video` are refused with it, and
`--hardware.sim-robots` and `--hardware.channels` are refused without it. `--planner.*`, `--control.*` and `--checks.*` are
shared too. Scenario-specific flags (`--trigger`, `--beat-seconds`, `--packet.*`, `--task.*`, the camera flags) are listed by
`runner.py <scenario> --help`.

In **`scene_2`** the two YAMs stand on the table's **front** edge, 66 cm apart (`y = +-0.33`), with their bases' front
faces flush with the edge. World x = 0 is that edge, +X points toward a chair standing 12 cm from the table: a 50 x 50 cm
seat at z = 0.05 m (the gifts rest on it) with a triangular side wall along each side edge, rising from nothing at the
front edge to 20 cm at the back. The person stands at x = 0.75 m,
a little behind the chair. Each arm picks its gift from the seat, gripper straight down, carries it back to its look pose,
then extends to the drop, 0.58 m out and 0.20 m up in its own frame (azimuth 0), with the gripper tipped forward 45 degrees
(straight down, the arm reaches only about 0.46 m: the wrist has to sit above the fingertips, so it is the arm's geometry
rather than mainly a joint limit). In real life the person catches the gift, so the simulation judges the release point,
not where the gift ends up. The seat and the side walls are obstacles in every plan check and physics step
(`arm_chair`, `finger_chair`).

The single-arm handover in `scene_2` is the right arm of the dual handover: it stands at `y = -0.33`, its person in
front of it, and runs exactly that arm's trajectory.

In `scene_2` the cooperative lift does not set the packet down: both arms hoist it as high as they can (0.20 m, 15 cm above
the seat), hold it for 10 s, let it go (someone collects it) and return to the look pose; on the real arms the exit then does the
safe descent and cuts the torque.

All of `scene_2`'s numbers are in `scene_2_layout` ([tasks/layouts.py](tasks/layouts.py)): edit them there if IK or a
collision needs a gift moved. YAM only, simulation only for now.

### Real YAMs for the two-arm scenarios

Arm A stands at `y = +d`, arm B at `y = -d`, both at `x = 0` on the table surface, both facing +X, with `d` = half the
`--base-spacing` (0.40 m for the dual handover and the dance, 0.60 m default for the cooperative lift). Measure between
the two joint-1 axes. Arm A (the left one, looking along +X) is the **first** channel, arm B the second.

```bash
# rehearse the code path with kinematic robots first (no CAN bus); press Enter when asked
python examples/secret_santa/runner.py dance --hardware.enabled --hardware.sim-robots
# real arms, first run at one-third speed; --hardware.channels is left-arm bus first
python examples/secret_santa/runner.py dance --hardware.enabled --hardware.channels can_left can_right --hardware.playback-slowdown 3
python examples/secret_santa/runner.py dual-gift-handover --task.pick-bearing-deg -80 --hardware.enabled --hardware.channels can_left can_right --hardware.playback-slowdown 3
# arms 0.8 m apart: pull the drop in so joint 4 keeps a margin
python examples/secret_santa/runner.py cooperative-lift --base-spacing 0.8 --packet.drop-x 0.30 --hardware.enabled --hardware.channels can_left can_right --hardware.playback-slowdown 3
```

The two USB-CAN adapters swap names (`can0`/`can1`) when re-plugged. Pin them by USB serial as in
[docs/guides/set-persistent-can-ids.md](../../docs/guides/set-persistent-can-ids.md), then check which arm answers on
which name before any motion (power one arm off: its channel stops answering).

Each run plans and collision-checks first and refuses on a failure. Then both arms ramp over 3 s to the plan's first pose
(joint-space, **not** collision-checked: start both from a clear pose), and wait for Enter. Hand on the power switch.
The default positions are the simulation's: place the packet or gifts exactly where the run prints them.

**Safety behaviour**, the same for one arm (`gift-handover`) and two ([core/dual_hardware.py](core/dual_hardware.py),
[core/safe_descent.py](core/safe_descent.py)):
- Whatever ends a run (finish, error, Ctrl-C, `kill`), the arms first descend to the home pose (joints 2-6 at 0, over at
  least 2 s) before their torque is released, because releasing a raised arm lets it fall.
- A **stall guard** stops the run and lowers the arms if any joint stays more than 0.5 rad from its command for 25 ticks
  (`--hardware.stall-lag-radians`, `--hardware.stall-ticks`).
- The cooperative lift waits at the end of the close step until both grippers have stopped short of fully closed; if
  that never happens in 5 s, both grippers open and both arms back out along the plan's own path. The failure message
  prints each gripper's reading.

**Joint 1 caveat.** On this rig joint 1 was re-zeroed at "straight ahead", which moved the zero 90 degrees from the
factory zero the model's limits `[-150, +180]` are defined against. The real range is now about `[-241, +89]`. With
`--hardware.enabled` every plan, mirrored arms included, is refused if joint 1 leaves `--hardware.joint1-range-deg`
(default `-150 85`; a factory-zeroed arm is `-150 180`); the simulation prints a `note:` when the real arms would refuse
its plan. The two-arm handover's default layout is refused: arm B mirrors arm A's -90 degree pick to +90 degrees. Turn
the pick in, for example `--task.pick-bearing-deg -80`, and place the gifts where the run prints them. See the
CHANGELOG's hardware notes.

## Quick start: reproduce the reference run

No hardware, camera or GPU needed.

```bash
git clone <this repo> && cd i2rt
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .                       # pure Python install is enough (no compiler)

# 1. plan and validate only (about 10 s); prints the plan check and exits 0
#    (add --scene scene_2 to any command below to run in the second scene instead)
python examples/secret_santa/runner.py gift-handover --dry-run

# 2. the full dynamic run with the simulated wrist camera as the trigger (about 1 min); writes a GIF and the
#    wrist-camera frames. Headless machines need MUJOCO_GL=egl.
MUJOCO_GL=egl python examples/secret_santa/runner.py gift-handover --trigger sim \
    --video run.gif --snaps run_frames
```

Expected from step 2: `person confirmed by the wrist camera 3.4 s after start -> handover`, tool-tip error about
2.6 mm RMS, gift lifted about 10.6 cm and resting on the table within a few mm of the drop point, fingertip
pass-through depth about 0.2 mm (limit 2 mm), and a final `PASS: delivered, no collisions` with exit code 0. Any failed
collision or pass-through check prints `FAIL` and exits 1. `run_frames/` should look like the committed
[wrist_frames/](wrist_frames/) (21 frames plus `contact_sheet.jpg`). Small numeric differences across machines and
MuJoCo versions are normal. With nobody arriving (`--person-arrival-seconds -1 --wait-timeout-seconds 5`) the arm just waits and
the run exits 0.

To start from your own webcam instead (needs `pip install ultralytics`, see the trigger section below):

```bash
MUJOCO_GL=egl python examples/secret_santa/runner.py gift-handover --trigger camera --detector yolo --video run.gif
```

Headless rendering needs `MUJOCO_GL=egl`.

Triggers: `enter` (keypress), `camera` (webcam or GoPro + detector), `sim` (simulated wrist camera, simulation only),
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

## Physics demo (the default run)

`SimRobot` only sets joint angles, so the default run is a real dynamic MuJoCo simulation
([core/physics.py](core/physics.py)): a table with legs and floor, a stand-in person (visual only), blue/green
markers for pick and drop, and a physical 4x4x6 cm, 60 g gift. The arm is driven like the hardware: per joint
`tau = kp (q* - q) + kd (dq* - dq) + gravity`, with the YAM's own kp/kd and gravity from the model *without* the
gift, so the payload is an unmodelled disturbance. It then prints tracking error and a delivery verdict
(gift lifted, carried, and resting on the table within 5 cm of the drop point).

Reference run (starting from the look pose, joint friction on, plain PD): tool-tip tracking error 2.9 mm RMS / 8.1 mm max, gift
carried with a 7 mm offset to the tool, landed within 2 mm of the drop point, all collision checks clean.

### Joint friction and the controller

The plant gives each arm joint Coulomb friction from the arm config's `coulomb_friction` (N m); viscous drag is left
out (negligible at these speeds). `--control.no-joint-friction` removes it. Two optional controller terms, tried on the
reference run (tool-tip RMS / max):

| controller | RMS | max |
|---|---|---|
| plant without friction (baseline) | 2.3 mm | 6.8 mm |
| plain PD, friction on | 2.9 mm | 8.1 mm |
| `--control.friction-ff` (hardware-style `coulomb * sign(q_dot)`) | 2.3 mm | 6.9 mm |
| `--control.ki 1` / `--control.ki 3` (integral, clamped, anti-windup) | 2.4 / 2.1 mm | 6.4 / 6.5 mm |

The feedforward alone recovers the frictionless baseline. The integral helps similarly but is slower, can wind up
around contact, and its joint-2 peak error was larger at `ki 3`.

### External disturbances and gain tuning

`--disturbance.force-std N --disturbance.torque-std Nm` injects a random wrench on the gripper along all three force and all three
torque axes (low-passed Gaussian, `--disturbance.corr-time-seconds`, seeded). `--control.latency-seconds` switches to an explicit PD whose
torque arrives that long after the state it used; `--control.kp-scale/kd-scale/wrist-kp-scale/wrist-kd-scale` scale the
gains. Gains are clipped to the motor's MIT range (kp <= 500, **kd <= 5, which joints 1-3 already sit at**) and torques
to each motor's limit (28 N m on joints 1-3, 10 N m on 4-6).

[tune_gains.py](tune_gains.py) answers "which gains are safe":

```bash
python examples/secret_santa/tune_gains.py --mode analyze   # damping, bandwidth, delay margin, tool compliance
python examples/secret_santa/tune_gains.py --mode delay     # simulated latency sweep: where does the loop go unstable?
python examples/secret_santa/tune_gains.py --mode sweep     # gain scale x disturbance size x seeds, run in parallel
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
as a fraction of kp per second (`--control.ki`), `i_limit_fraction` its clamp as a multiple of the joint's Coulomb friction
(`--control.i-limit-fraction`, default 1.5):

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
- The friction feedforward (`--control.friction-ff`) helped on the shipped gains with no disturbance, but with disturbances
  present it did not (3.4 vs 3.2 mm): a disturbance-driven velocity flips `sign(q_dot)` and injects torque in the wrong
  direction.

### Collision and pass-through checks (a failing run exits 1)

Checked at every planned sample before anything runs (kinematically, so also in `--dry-run` and before hardware),
and again at **every physics step** in the simulation:

- **self-collision** between non-adjacent arm bodies, **arm vs table**, **arm vs gift**: fail on any penetration
  deeper than 0.1 mm;
- **fingertips vs gift and table**: fail if a pad penetrates deeper than `--checks.penetration-tolerance` (2 mm). Contacts are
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

**In sim** (`--trigger sim`): MuJoCo has a `wrist_cam` on the gripper (70 degree pinhole, 10 cm behind the
fingertips). [perception/sim_camera.py](perception/sim_camera.py)'s `SimCamera` renders it behind the repo's `Camera` protocol, like
`MFCamera`. The stand-in person is hidden until `--person-arrival-seconds` (negative = never); the wait gives up after
`--wait-timeout-seconds` with no handover. The GIF shows the wrist view with the detection box in a corner.

```bash
MUJOCO_GL=egl python examples/secret_santa/runner.py gift-handover --trigger sim --video out.gif
```

Limit: the person is a capsule figure that real detectors will not recognise, so `SimPersonOracle` finds them in
MuJoCo's segmentation render (box height >= 35% of the frame). That tests the wait/trigger logic and what the camera
sees, **not detector accuracy**. Real detection needs real footage or a textured human.

**With a real camera** (`--trigger camera`): `--camera-source` is a device index (webcam, HDMI capture card) or a
`udp://` / `rtsp://` URL. Works in the simulation too, so a webcam or GoPro can start the sim handover. `--detector`
picks the person detector:

- `yolo`: Ultralytics YOLO, person class only (`--yolo-model yolov8n.pt`, `--yolo-confidence 0.5`). About 60 ms a frame on
  CPU. Not a repo dependency (AGPL-3.0): `pip install ultralytics` (CPU torch is enough); the weights download into the
  current directory on first use.
- `hog` (default): OpenCV's full-body HOG, no extra dependency but weak, especially when a table hides the legs.

A person counts after 5 consecutive frames whose box is at least `--min-person-height-fraction` (0.35) of the frame
height, a proxy for "at the table". `--preview` shows the camera with the boxes (needs a display).

**Region of interest (`--roi`)**: only a person standing in that part of the image counts, so people walking past
behind or beside the table do not start a handover. Give fractions of the image (0..1, x right, y down): four numbers
are a rectangle `x0 y0 x1 y1`, six or more are polygon corners `x y x y ...`. A person counts when the bottom centre
of their box (where they meet the floor, or the table edge that hides their legs) is inside and at least
`--roi-min-overlap` (0.5) of their box is. YOLO still runs on the whole frame, so a person partly in view is still
recognised; the region only decides whether they count. Set it with `--preview` on, which outlines the region and
draws counted people green and the rest orange.

```bash
# the middle half of the image, top to bottom
python examples/secret_santa/runner.py gift-handover --trigger camera --detector yolo --roi 0.25 0 0.75 1 --preview
```

The camera reader and the detector run in **their own process**
([perception/person_trigger_process.py](perception/person_trigger_process.py)), never in the arm's: in one process
they held the GIL often enough to starve the arm's 1 kHz control thread (see the CHANGELOG). Startup waits until the
camera is open and the detector warmed up, and a camera or detector that fails to start, raises or crashes stops the
run with its error rather than hanging. Ctrl-C reaches the arm's process, which lowers the arm and then closes the
detector, even while it waits on a silent camera.

**GoPro over USB (`--gopro`)**: no SD card, HDMI capture card or extra Linux packages beyond `ffmpeg`.

```bash
# camera on USB-C (data cable), USB mode = "GoPro Connect" (the default); needs ffmpeg on PATH
MUJOCO_GL=egl python examples/secret_santa/runner.py gift-handover --gopro --detector yolo
```

`--gopro` finds the camera on its USB network link (it shows up as `172.2X.1YZ.51`; override with `--gopro-ip`), asks it
over its HTTP API to start the webcam stream (720p, Linear lens), reads the UDP video through an `ffmpeg` subprocess,
and stops the stream on exit, including on Ctrl-C. It implies `--trigger camera`. The Hero 12 gets warm in webcam mode:
do not leave it streaming for long.

The loop with a camera trigger (stop with Ctrl-C, or `--once` for one run): wait for a person, run the handover,
wait `--cooldown-seconds` (5 s), wait until nobody has been in view for 2 s, then wait for the next person.

Notes from bring-up:
- The log may show a few `non-existing PPS` lines when joining the stream: the decoder starts mid-GOP and waits for the
  next keyframe (the GoPro sends one every 0.33 s). The `ffmpeg` reader hides them.
- First frame takes about 1.6 s through the `ffmpeg` reader (6.7 s through OpenCV, which ignores shorter probe settings).
- If no frame arrives for 3 s the trigger prints a warning, cannot fire, and restarts the reader until frames return.
- `GoProStream.start` waits for the camera to be idle and retries: a start sent right after an exit was once unanswered
  for over 8 s.
- `--video` is slow: rendering plus GIF encoding took about 55 s against 1.5 s for the physics itself, and the cooldown
  starts only after the GIF is written. Leave `--video` off for trigger testing.

### Jetson or Linux PC

The same commands run on the Jetson Orin Nano and on a PC; no flag differs. What the host must have:

- **Linux.** The arms are driven over socketcan, and the startup motor checks refuse any other kind of CAN channel,
  so macOS and Windows cannot drive the arms (the simulation runs anywhere). Give the CAN adapters fixed names, as in
  [docs/guides/set-persistent-can-ids.md](../../docs/guides/set-persistent-can-ids.md), so `can0` is always the same arm.
- **A CUDA build of PyTorch for `--yolo-device 0`**: on the Jetson, NVIDIA's JetPack wheel; on a PC with an NVIDIA
  card, the CUDA wheel from pytorch.org. Without one the GPU request is refused at startup.
- Prefer USB 3 ports for the cameras, and if the machine has more than one USB controller, keep the cameras off the
  CAN adapters' controller.

A PC has more cores and a faster CPU, so it has more headroom for the control threads than the Jetson. The detector
still runs in its own process: the GIL is shared within a process however many cores there are.

### PC and Jetson over Ethernet (the hand handover)

The hand handover splits the work: the **PC** runs the wrist camera, the detectors and every position calculation;
the **Jetson** runs the arm, the IK and every safety decision. They talk over a direct RJ45 cable, on
[link/protocol.py](link/protocol.py)'s messages (`portal` on TCP port 11480, described in `docs/CONTRACT.md`). The
Jetson never waits on the PC: perception older than its limit counts as nothing seen, and the arm holds or backs out.

A direct cable needs no switch: give each end a fixed address on its own subnet. Find each machine's Ethernet
interface with `ip link` (on the Jetson Orin Nano it is often not `eth0`), then:

```bash
# on the Jetson
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.2/24
sudo ufw allow from 192.168.50.1 to any port 11480 proto tcp   # only if ufw is enabled
# on the PC
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.1/24
ping 192.168.50.2
```

Only the PC needs the camera and detector packages; only the Jetson needs the CAN adapters. On the PC:

```bash
uv pip install ultralytics openvino "mediapipe==0.10.35" "opencv-contrib-python==4.11.0.86"   # contrib at the repo's OpenCV version
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The perception service runs YOLOv8n as an INT8 OpenVINO model by default (`perception/models/`, made with `yolo export
model=yolov8n.pt format=openvino int8=True`), hence `openvino`. Whether the person holds a hand out comes from MediaPipe's lite pose landmarker,
also committed there (`pose_landmarker_lite.task`). MediaPipe pulls in `opencv-contrib-python`; left unpinned it installs a newer OpenCV whose `cv2` shadows the repo's.

The PC also runs the mounted Luxonis OAK-D stereo camera, in one process shared by both arms (`runner.py oak`,
`perception/oak_service.py`): `uv pip install depthai` (v3) and, on Linux, the udev rule from Luxonis's install guide
(`/etc/udev/rules.d/80-movidius.rules`). Start it before the perception processes:

```bash
python runner.py oak --extrinsics oak.json --hand-model hand_landmarker.task --preview
```

and give each arm's perception `--oak.service localhost:11490 --oak.arm left` (or `right`). The OAK then answers, for
each arm:

- **who is at it**: YOLO on the OAK's colour image finds every person; each is placed by the depth of the middle of
  their box, belongs to the arm on the half of the image their head is in (the half that arm's base is seen in; the
  rig file, `--rig`, gives the other base), and counts while ahead of it and within `--max-person-distance-metres` (1.45 m) of its base. This replaces the wrist camera's person
  box, its 60% height rule and the ROI; other robots and laptops at the table are not people to YOLO
  (`--yolo-confidence 0.4`). The head, not the box's centre, decides the half, since an arm stretched sideways widens
  the box; and when everyone at the table is on one half and the other arm has nobody, the one nearest the middle
  belongs to the other arm, since a person seated near the middle crosses it when they lean. With the first,
  rough OAK calibration a person standing at the far table edge measured 1.25-1.4 m and one seated behind it 1.6 m;
- **whether they hold a hand out**: MediaPipe's pose landmarker finds that person's wrists and the OAK's depth puts
  them above the table; a wrist `--min-wrist-height-above-table` (0.20 m) up and `--min-wrist-ahead-of-person`
  (0.40 m) nearer the arm than the person's body, for `--min-held-out-seconds` (0.3 s), is a hand held out. The
  person has to reach toward the arm: a hand held palm up at the chest or out to the side does not count, since
  standing it is as high as crossed arms or a phone held at the chest, and as near the body. Not the wrist camera's forward-reach rule: from the OAK, a seated person's hands on the table, crossed
  arms or in their lap reach as far forward as a held-out hand. Keep the space between the person and the arm clear: a
  hand on a laptop there is hidden by its lid, and the lid reads as a raised wrist;
- **the receiver's palm**, for `--delivery near-hand`: the palm in front of the arm nearest its base, ahead of it, more
  than `--min-palm-height-above-table` (5 cm) above the table and nearer its base than the other's.

The preview draws each person's box in their arm's colour (green left, blue right, grey for nobody's) with their
distance, and the status line every 2 s prints every person seen and how far they are from the nearer base.
`--save-frames DIR` keeps every frame (colour, depth and a `frames.jsonl` line with each person's box and position
and each arm's verdict) for analysis. Ctrl-C stops it cleanly. Plug the OAK into a USB 3 port with a USB 3 cable: on USB 2 its colour and depth get
through at only about 8 frames/s, so the service streams 7 (`--frames-per-second`) and warns; any faster and frames
queue on the camera and arrive a second late. The status line prints how old each frame is when processed. YOLO and the pose detector run only while an arm waits for or checks a person: during the gift search, the carry and the hand search only the hand landmarker runs, and the status line says "palms only".

`oak.json`'s `base_from_oak` is the OAK colour camera's pose in one arm's base frame (`--extrinsics-arm`, left by
default; 4x4, metres), found from a ChArUco board lying on the table where the wrist camera and the OAK both see it,
while the Jetson holds the arm still:

```bash
python runner.py calibrate-oak --jetson 192.168.50.2 --calibration wrist_camera.yml --camera-source usb-serial:<serial> \
    --board.squares 12 9 --board.square-metres 0.03 --board.marker-metres 0.022 --output oak.json
```

Press Space for each placement of the board and Q when done; it prints each placement's estimate and their spread
(the first calibration's four placements agreed within 34-103 mm and 2-7 degrees).

After the OAK is tilted, `level-oak` corrects the calibration from the table instead of a new ChArUco session: with the
table clear, it fits the table's plane in the OAK's depth and turns and lifts `base_from_oak` until that plane is
level at `--table-z`. It keeps the position along the table and the heading, which a tilt barely changes.

```bash
python runner.py level-oak --extrinsics oak.json --output oak_levelled.json
```

Both machines need this repo installed, since the PC computes the camera's pose from the arm's joints with the same
model. The wrist camera's calibration file is checked with
`python examples/secret_santa/contracts.py validate-calibration wrist_camera.yml`.

### The hand handover: `hand-handover` (one arm, in progress)

The arm waits at the look pose for a person holding a hand out in the region of interest, picks the nearest gift it
can reach, carries it back, then takes it to a fixed drop spot (`--task.drop-xyz`, default 0.40, 0.00, 0.06 m, on the
person's side) and lets go (`--delivery drop`, the default). It does not look for the person while it holds the gift:
the gift in the jaws blocks the wrist camera, which always looks at the fingertips. The drop path is planned and checked
at startup; a drop spot out of reach refuses the start.

`--delivery hand` is the original plan, kept for a camera that can see past the gift: check the person is still there,
find their open hand and follow it with the gift held level above the palm. Once the hand has been still for 5 s it
opens the gripper, backs away and returns to the look pose. If the person leaves, no open hand shows up, or the hand is
lost mid-follow, the gift goes back where it was picked up. Either way it waits for the region to clear before the next
person. Every pick, put-back and retreat is planned when it is needed and checked against the joint limits before it
plays; the follow checks every tick.

`--delivery near-hand` takes the gift to the receiver's palm as a camera fixed above the table sees it (the PC's
`runner.py oak`, below): back at the look pose with the gift, the arm waits up to `--find-hand-timeout-seconds` for a
palm in front of it that has stayed put for `--hand-still-seconds` (1 s), then lets go at the reachable point nearest
above it, the gift's bottom `--hand-hover-clearance` over the palm. A hand held out at arm's length is usually beyond a
straight-down grip (on the YAM, a palm 0.85 m out and 0.25 m up is 0.44 m beyond it), so the jaws tip forward, up to
level, if that gets nearer: level gets within 0.10 m of that palm. The arm moves to the release point and back in joint
space, the path planned and checked against the joint limits once the palm is known. With no palm in time, or none it
can reach nearer than the drop spot, it drops the gift at `--task.drop-xyz` as `--delivery drop` does.

The arm speaks through the PC's speaker: "Waiting for the next person"; "Welcome to Secret Santa" and "Please hold out
your hands if you want a gift" once a person has stayed `--welcome-after-seconds` (1.5 s), or only the welcome if
their held-out hand starts the handover sooner; "Looking for a gift for you" as it starts; "Uh oh! Out of gifts,
sorry" when it finds none; and "Ho ho ho" as soon as it lets go. The Jetson announces each cue and `perception` plays
them in order (`perception/audio_cues.py`), synthesised once with Piper (offline text to speech) into `--audio.clips`.
Set it up on the PC with `uv pip install piper-tts` and `python -m piper.download_voices en_US-ryan-high` in a
directory, then pass `--audio.voice <directory>/en_US-ryan-high.onnx`; `--audio.no-enabled` turns the cues off.

```bash
python runner.py hand-handover --dry-run   # plan the fixed paths and check the handover zone is reachable
python runner.py hand-handover --once      # simulated arm, scripted perception over a real localhost link
```

The default handover zone, `--follow.zone-min 0.26 -0.12 0.09 --follow.zone-max 0.36 0.12 0.16` (metres, arm base
frame), is where a YAM can hold the gift level: measured on the model, the top-down grip reaches x <= 0.36 m up to
16-17 cm above the table, and x <= 0.44 m only below 11 cm. So the person's hand must come within ~36 cm of the
arm's base: put the arm at the table's edge facing them. A zone the arm cannot reach is refused at startup.

On the real rig the PC runs the perception service and the Jetson the task:

```bash
# PC
python runner.py perception --jetson 192.168.50.2 --calibration wrist_camera.yml --roi 0.2 0 0.8 1 --preview
# Jetson
python runner.py hand-handover --hardware.enabled --perception pc
```

Gifts are whatever differs from a photo of the empty table taken from the observe pose. Take it once per setup, and
again whenever the light, the table or the observe pose changes: clear the table, run the PC with
`--save-gift-reference empty_table.npz` and the Jetson with `--skip-person-wait --once`; when the arm reaches the
observe pose the PC saves the photo and answers "no gifts", and the arm goes back. Then run the PC with
`--gift-reference empty_table.npz`. Keep the gifts a few centimetres apart (touching gifts merge into one area);
`--preview` outlines every changed area in orange and numbers the gifts it found in pick order. A gift's centre must
lie in the yellow square, which needs no setting: it is centred on the tool centre's spot on the table and reaches the
image's nearest edge. `--gifts.colour-difference-threshold` (25, CIELAB) sets how different from the empty table a pixel
must be. `--gifts.pick-region-min/max` (base-frame x, y) keeps only gifts whose centre lies in that rectangle. The PC answers once 5 frames have been searched, with the gifts seen in at least
half of them. The Jetson counts perception older than `--link.perception-max-age-seconds` (0.3 s) as nothing seen;
over Wi-Fi, where a round trip sometimes slows, `--link.perception-max-age-seconds 0.5` gives margin. The service prints, every 2 s, the phase and how many of its messages the Jetson
accepted and refused, with the reason for a refusal.

Before a real arm: calibrate the wrist camera (next section). The simulated run uses a kinematic arm, so it tests the state
machine, planning and following, not grasp physics. Rehearse the pair with `--hardware.sim-robots` on the Jetson.

### Calibrating the wrist camera (hand handover)

Positions from a single camera are only as good as its calibration. Do it once per camera mount, and again whenever
the camera, its mount, its resolution or its lens mode changes:

```bash
python runner.py print-board --output board.png      # print at 100 %, glue flat on card, measure one square
# 1. intrinsics, on the PC: camera still, move the board around the whole image (tilted, near, far, corners)
python runner.py calibrate-intrinsics --camera-source 0 --output wrist_camera_intrinsics.yml
# 2. camera pose on the tool and latency: the board flat on the table, printed side up, at --board-centre
python runner.py calibration-moves --hardware.enabled --board-centre 0.26 0.0        # Jetson: ~20 still poses
python runner.py calibrate-hand-eye --jetson 192.168.50.2 --intrinsics wrist_camera_intrinsics.yml   # PC; Ctrl-C at the end
python examples/secret_santa/contracts.py validate-calibration wrist_camera.yml
# 3. on the Jetson, before the first real follow
python runner.py ik-benchmark
```

The intrinsics should come out under 1 pixel of reprojection error, and the hand-eye spread (how far the fixed board
appears to wander when seen from every pose) under 5 mm. The latency is measured from the moves between the poses:
over ~200 ms, a hand that moves will be followed late, and a UVC camera on the wrist is the fix. If the measured square
differs from 40 mm, pass `--board.square-metres` to both commands. `calibration-moves --dry-run` lists the poses
without moving; without `--hardware.enabled` it runs a simulated arm, which `calibrate-hand-eye` can connect to (it
will see no board).

### Wrist-camera frames of a run

`--snaps DIR` (in the simulation; `--snap-period-seconds`, default 1 s) saves what the wrist camera sees during the run,
each frame stamped with the simulated time and the plan segment, plus `contact_sheet.jpg`. A committed run is in
[wrist_frames/](wrist_frames/) (`--trigger sim --snaps examples/secret_santa/wrist_frames`, 21 frames):

- 0-3 s `waiting`: the look pose, empty table; the person steps in at 3 s and is confirmed at 3.4 s.
- 5-7 s `above_pick` -> `grasp`: the arm swings to the gift (blue marker) and closes on it.
- 9-13 s `above_drop`: the gift is carried to the green marker; the jaws occlude it from this viewpoint.
- 14-15 s `release` -> `retreat`: the gift is down on the green marker.
- 16-20 s `park_return` -> `tail`: back at the look pose, person in view again.

It is a view from the gripper, not an external one, so it shows alignment with the gift and drop marker but not the
whole arm. The frames are from one nominal run (no disturbances).

## First-run checklist on hardware

1. `--dry-run`, then the simulation (the default), then `--hardware.enabled --hardware.sim-robots`, with your measured coordinates.
2. Hand on the power switch; clear the workspace. The first motion is a 3 s joint-space ramp from wherever the
   arm is to the parked pose, which is **not** collision-checked. Start from a pose where that is safe.
3. The linear gripper auto-calibrates at startup (it moves).
4. Check `grasp_gripper` (0 = fully closed) against the real gift. The jaws stop on the gift; a bare 0 can
   squeeze hard.
5. Ctrl-C, a stall or an error lowers the arm to the home pose, gripper left as it is (opening it would drop the gift),
   before `close()`, because `close()` zeroes torque and the arm sags.

## Not covered in v1

Full-body collision safety beyond the hull-based checks above, force- or pull-based release, gift
detection, and picking from a heap.
