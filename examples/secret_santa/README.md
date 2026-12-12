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
[link/protocol.py](link/protocol.py)'s messages (`portal`, one TCP port per arm: 11480 left, 11481 right; described in
`docs/CONTRACT.md`). The
Jetson never waits on the PC: perception older than its limit counts as nothing seen, and the arm holds or backs out.

A direct cable needs no switch: give each end a fixed address on its own subnet. Find each machine's Ethernet
interface with `ip link` (on the Jetson Orin Nano it is often not `eth0`), then:

```bash
# on the Jetson
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.2/24
sudo ufw allow from 192.168.50.1 to any port 11480:11481 proto tcp   # only if ufw is enabled
# on the PC
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.1/24
ping 192.168.50.2
```

Only the PC needs the camera and detector packages; only the Jetson needs the CAN adapters. On the PC:

```bash
uv pip install openvino "mediapipe==0.10.35" "opencv-contrib-python==4.11.0.86"   # contrib at the repo's OpenCV version
uv pip install ultralytics   # only for a .pt model (--yolo-model yolov8n.pt) or to export a new OpenVINO model
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The perception service runs YOLOv8n as an INT8 OpenVINO model by default (`perception/models/`, made with `yolo export
model=yolov8n.pt format=openvino int8=True`), hence `openvino`. It runs that model itself
([perception/yolo_openvino.py](perception/yolo_openvino.py)), so neither ultralytics nor torch is loaded: the same
boxes as ultralytics, at half the memory, and with a thread count it is told. MediaPipe pulls in `opencv-contrib-python`; left unpinned it installs a newer OpenCV whose `cv2` shadows the repo's.

Both machines need this repo installed, since the PC computes the camera's pose from the arm's joints with the same
model. The wrist camera's calibration file is checked with
`python examples/secret_santa/contracts.py validate-calibration wrist_camera.yml`.

### The hand handover: `hand-handover` (one arm) and `two-arm-handover`

**To run it on the real arms, follow [RUNBOOK.md](RUNBOOK.md)**: setup, rehearsal, the first real run, and driving
it from the browser and the terminal, in order.

The arm waits at the look pose for a person in the region of interest, picks the nearest gift it can reach, carries
it back, checks the person is still there, then finds their open hand and follows it with the gift held level 10 cm
above the palm (`--follow-gap-metres`), high enough for the camera to keep seeing the hand. Once the hand has been
still for 5 s it lowers the gift straight down onto the palm, averaged over those 5 s, at no more than 5 cm/s
(`--place-speed`), opens the gripper, backs away and returns to the look pose; it waits for the region to clear before
the next person. The descent is blind (the box hides the palm), so it is refused, and the gift put back, if the palm's
depth was only assumed from an average hand or the palm moved more than 1.5 cm while "still". If the person leaves, no
open hand shows up, or the hand is lost mid-follow, the gift goes back where it was picked up. Every move is planned
when it is needed and checked against the joint limits before it plays; the follow checks every tick. The default gift
is 8 x 8 x 7 cm (the `linear_4310` opens to 94 mm).

```bash
python runner.py hand-handover --dry-run   # plan the fixed paths and check the handover zone is reachable
python runner.py hand-handover --once      # simulated arm, scripted perception over a real localhost link
```

The default handover zone, `--follow.zone-min 0.26 -0.12 0.09 --follow.zone-max 0.32 0.12 0.18` (metres, arm base
frame), is where a YAM can hold the gift level 10 cm above a hand: measured on the model, the top-down grip reaches
x <= 0.28 m up to 20 cm above the table, x <= 0.36 m up to 17 cm, and x <= 0.44 m only below 11 cm. So the person's
hand must come within ~32 cm of the arm's base: put the arm at the table's edge facing them. A zone the arm cannot
reach is refused at startup, and a palm too high to place on is not followed.

**Two arms.** The Jetson sits between the two arms, and each arm hands over on its own: its own person, camera,
CAN channel and link port. Every position flag is given for the right arm (at -y of the pair); `--side left` mirrors
it about the arm's x-z plane. Both pick from their outer side, away from the Jetson: -70 deg (right) and +70 deg
(left), which keeps the left arm's joint 1 inside this rig's -150..+85 deg (straight out, +90, would not; give
`--left.joint1-range-deg` once the left arm's range is measured). `two-arm-handover` runs one `hand-handover`
process per arm, so one arm's fault stops only that arm:

```bash
python runner.py two-arm-handover --once   # both arms, simulated, scripted perception
# Jetson: rehearse with kinematic arms first, then the real ones (left arm's channel first)
python runner.py two-arm-handover --hardware.enabled --hardware.sim-robots --perception pc \
    --left.calibration wrist_camera_left.yml --right.calibration wrist_camera_right.yml
python runner.py two-arm-handover --hardware.enabled --hardware.channels can0 can1 --hardware.playback-slowdown 3 \
    --perception pc --left.calibration wrist_camera_left.yml --right.calibration wrist_camera_right.yml
```

On real arms it waits until both arms are still at their look poses and asks for Enter once; after that the browser
UI starts, pauses and stops each arm. Ctrl-C (or a `kill`) lowers both.

On the real rig the PC runs the perception service and the Jetson the task:

```bash
# PC, once per arm and setup, with the pick region cleared: photograph the empty table from the observe pose
python runner.py perception --jetson 192.168.50.2 --arms right --calibration wrist_camera_right.yml \
    --save-gift-reference empty_table_right.npz
# PC, both cameras and the browser UI on http://127.0.0.1:8080
python runner.py perception --jetson 192.168.50.2 --arms left right --ui.enabled --roi 0.2 0 0.8 1 \
    --left.camera-source usb-serial:<left serial> --left.calibration wrist_camera_left.yml \
    --left.gift-reference empty_table_left.npz \
    --right.camera-source usb-serial:<right serial> --right.calibration wrist_camera_right.yml \
    --right.gift-reference empty_table_right.npz
```

One arm is the same without the other side: `hand-handover --hardware.enabled --perception pc --calibration
wrist_camera.yml` on the Jetson (the right arm, port 11481) and `perception --arms right ...` on the PC.

For the photo, run one handover on that arm with the table empty: it finds no gift and returns, and the PC saves the
frame taken 1 s after the arm reached the observe pose. Retake it when the camera, the table or the light changes.
Each camera prints, every 2 s, the phase and how many of its messages the Jetson accepted and refused, with the reason
for a refusal. With one camera, `--preview` opens one window for the whole run: the camera's frames with what the
current phase found drawn on them (person boxes and the region of interest, the pick region and the gifts with the
nearest marked, or the hand's landmarks, its palm and how long it has been still), the phase, the frame rate and any
problem. Each camera processes 15 frames a second (`--process-hz`) and skips the others, which keeps a frame reaching
the Jetson about every 70 ms at half the load of 30. The gift finder's pick region (`--gifts.pick-region-min/max`,
default x 0.00..0.20, y -0.40..-0.16 for the right arm, mirrored for the left) must cover the task's pick spot
(`--task.pick-radius 0.30 --task.pick-bearing-deg -70`): move the two together.

**CPU.** Each camera runs in its own process with (cores - 2) / cameras threads for its detectors
(`--cpu.threads-per-camera`), OpenCV sequential and ffmpeg decoding on 2 threads; on Linux each is pinned to its own
cores (`--cpu.pin-cores`). Measured on an 18-core Apple M5 Max with two 1080p30 cameras: 15-16 frames a second each,
~120 ms from capture to the Jetson, 1.0-1.3 cores per camera plus 0.25-0.4 for its decoder.

**Browser UI.** `perception --ui.enabled`, or `runner.py arm-console --jetson 192.168.50.2` without cameras (and
`--jetson 127.0.0.1` for the simulation), serves a page on `http://127.0.0.1:8080`: per arm the camera with its
detections, the run state, phase, last outcome and any notice, and Start, Pause, Resume, Stop and Run once; Stop both;
a 3D view of both arms; the Jetsons' replies. Pause holds the arm where it is; Stop brings it back to its waiting pose
and waits for Start (a gift still in the gripper is reported: take it out). It is local to the PC unless
`--ui.host` is given: anyone who can open it can start the arms. **None of these buttons is a safety stop: the
hardware e-stop is.**

**Watching in MuJoCo.** `mjpython runner.py sim-viewer` (macOS; `python` elsewhere) shows both arms on scene_1's table,
posed from the joints each Jetson process reports, beside `two-arm-handover` in the simulation, a rehearsal or on the
real arms. The `mujoco` package installs `mjpython`; nothing needs building from source, and MuJoCo's desktop app is
not used. `--frames-dir` renders PNGs instead of a window.

Before a real arm: calibrate the wrist camera (next section). The simulated run uses a kinematic arm, so it tests the
state machine, planning and following, not grasp physics. Rehearse with `--hardware.sim-robots` on the Jetson.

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
