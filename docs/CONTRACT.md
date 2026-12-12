# The i2rt contract, v2.0.0

This page says what i2rt accepts and what it produces, for anyone who builds on it without reading its code: a new arm
revision or gripper, a program that drives a robot through `get_yam_robot`, or a tool that reads a demo's results. It
is written from the code and the existing docs. Anything not settled is listed under [Open items](#open-items), not
guessed.

The machine-readable part is [`i2rt/contract.py`](../i2rt/contract.py): pydantic schemas for the hardware YAMLs, their
JSON Schema, and a validator command. Its `CONTRACT_VERSION` equals the version in this title, and
`i2rt/robots/tests/test_config_contract.py` fails if the two differ.

```bash
python -m i2rt.contract validate i2rt/robots/config/*.yml   # one line per problem on stderr, exit 1 if any
python -m i2rt.contract schema arm                          # JSON Schema of an arm config (or: schema gripper)
```

## Inputs

### 1. Hardware configs: `i2rt/robots/config/*.yml`

A file with a `motor_list` is an **arm config**; any other file there is a **gripper config**. The file name cannot
tell them apart: the teaching handles are gripper configs named `yam_teaching_handle_v<N>.yml`.

**Arm config**, `<family>_v<N>.yml`, one per arm variant (`ArmType.family`, `ArmType.version`). A hardware revision
is its own variant and its own file (`yam_ultra_v2.yml`). Schema: `i2rt.contract.ArmConfig`.

| key | type, unit | rule |
|---|---|---|
| `motor_list` | `[[can_id, motor_type], ...]`, joint 1 first | `motor_type` is a `MotorType` name; CAN ids unique |
| `directions` | `+1` / `-1` per joint | motor polarity, applied on read and write |
| `kp`, `kd` | per joint, MIT units | `kp` 0..500, `kd` 0..5 are what an MIT frame can carry (not schema-checked) |
| `gravity_comp_factor`, `grav_comp_kd` | per joint | |
| `coulomb_friction` | per joint, N m | `>= 0` |
| `gripper_can_id` | int, default `0x07` | not one of the arm's CAN ids (the 7-DOF arms use `0x08`) |
| `motor_registers` | `{register: [value per joint]}` | compared at startup, never written (the 7-DOF arms' `KT_Value`, `GREF`) |
| `transmissions` | `{"joint<N>": four-bar}` | lengths mm, angles deg; `N` is an arm joint |
| `breakaway_friction`, `kinetic_friction` | per joint, N m, optional | `osc.friction_ff` needs `kinetic_friction` |
| `osc` | mapping, optional | `Arm7OSC` keyword arguments; **not** schema-checked |

Every per-joint list has one value per `motor_list` entry. Unknown keys are refused.

**Gripper config**, `<gripper>.yml`, one per `GripperType` value. Schema: `i2rt.contract.GripperConfig`.

| key | type, unit | rule |
|---|---|---|
| `motor_type` | `MotorType` name, or `""` | `""` = passive end effector, no motor (`no_gripper`, the teaching handles) |
| `motor_kp`, `motor_kd` | float | |
| `motor_direction` | `+1` / `-1`, default `+1` | the motor's sense against the jaws; the gripper's, not the arm's |
| `gripper_limits` | `[closed, open]` motor rad, or `null` | `null` with `needs_calibration: true` = calibrated at startup (moves) |
| `needs_calibration` | bool | |
| `limiter` | mapping or `null` | `force_torque_map` is `linear` or `crank` |
| `last_joint_mount` | `<arm family>: v<N>: {pos, quat, axis[, gripper_pos, gripper_quat]}` | MJCF vector strings of 3 / 4 / 3 numbers; an un-versioned `<arm family>: {pos, ...}` and the legacy key `joint6_mount` are still read |

`last_joint_mount` is arm data kept in every gripper file, because composition overwrites the arm's terminal mount
frame from it. A stale copy silently misplaces the gripper for that arm: regenerate the blocks with
`.claude/skills/align-urdf-mjcf/scripts/sync_gripper_mounts.py`, do not hand-edit them.

### 2. Robot models: `i2rt/robot_models/`

| path | source of truth |
|---|---|
| `arm/<family>/v<N>/<family>.urdf`, `<family>.xml`, `assets/`, `README.md` | the **URDF**; the MJCF is generated from it |
| `gripper/<gripper>/...` (MJCF + URDF) | the **MJCF**; `scripts/mjcf_to_urdf.py` generates the URDF (`flexible_4310.urdf` excepted) |

File basenames and `<mujoco model>` equal the family name: the path resolver builds paths from it. The arm MJCF ends in
a body named `gripper` with a `mass=1e-6` placeholder inertial. Validation: `test_urdf_mjcf_alignment.py`,
`test_urdf_mjcf_posed_alignment.py`, `test_gripper_urdf_mjcf_alignment.py` and `test_assembly.py`.

### 3. Python API

```python
from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType
robot = get_yam_robot(channel="can0", arm_type=ArmType.YAM, gripper_type=GripperType.LINEAR_4310, sim=False)
```

- `arm_type`: `yam`, `yam_pro`, `yam_ultra`, `yam_ultra_2`, `big_yam`, `yam_7dof_left`, `yam_7dof_right`, or `no_arm`
  (gripper only).
- `gripper_type`: `crank_4310`, `linear_3507`, `linear_4310`, `flexible_4310`, `yam_teaching_handle_v1`,
  `yam_teaching_handle_v2`, `no_gripper`.
- `channel`: a SocketCAN name (`can0`), or `ecat:<nic>[:<slave>:<can channel>]` for an arm behind the EtherCAT-to-CAN
  board. Ignored with `sim=True`, which returns a MuJoCo `SimRobot` and opens nothing.
- `control_mode`: `"pd"` on every arm; `"osc"` / `"osc_full"` on the 7-DOF arms only.
- **Commands** (`command_joint_pos`): one value per `num_dofs()`. The arm joints come first, in **radians, joint
  coordinates** (after `directions` and any transmission), then the gripper, **normalised: 0 = closed, 1 = open**.
  Commands are clipped to the joint limits read from the arm MJCF.

### 4. Command-line tools

Every entry point parses its arguments with `tyro`; `<tool> --help` is the authoritative list of its flags. The
hardware maintenance tools are under `i2rt/motor_config_tool/` (`set_zero.py`, `set_timeout.py`, `ping_motors.py`) and
`i2rt/motor_drivers/dm_driver.py` (`--survey-only` surveys registers without writing).

### 5. The secret santa demo: `examples/secret_santa/runner.py <scenario>`

Scenarios: `gift-handover`, `dual-gift-handover`, `dance`, `cooperative-lift`, each with a `-piper` twin (simulation
only), and `hand-handover` (one YAM; adds `--perception scripted|pc`, `--follow.*`, `--link.*`,
`--person-return-seconds`, `--calibration` (the wrist camera file, §7: the arm waits with the wrist bent back so that
camera looks level; `--task.park-wrist-tilt-deg` overrides it), `--skip-person-wait` (a rehearsal aid), `--side
left|right` (every position flag is given for the right arm, at -y of the pair; the left mirrors it about its x-z plane
and picks from +70 deg instead of -70; the default link port is 11480 left, 11481 right), `--start-from` and its own
timings), and `two-arm-handover` (both arms, one `hand-handover` process each: `hand-handover`'s flags for both, plus
`--left.calibration`, `--right.calibration`, `--left.joint1-range-deg`, `--right.joint1-range-deg`;
`--hardware.channels` names the left arm's channel first, default `can0 can1`; `--start-from enter`, the default on
real arms, asks Enter once and starts both, `ui` leaves starting to the browser UI, `auto` starts at once;
exit code the worse arm's). All share `CommonArgs`; `sim-viewer` (`--jetson`, `--arms`, `--frames-dir`,
`--seconds`: both arms in MuJoCo's viewer, posed from the joints their Jetson processes report, `mjpython` on macOS)
and `arm-console` (the browser UI without cameras) only read the link and move nothing
([common_args.py](../examples/secret_santa/tasks/common_args.py)). `perception` is the PC side of `hand-handover` and
moves no arm, so it does not: it takes `--jetson`, `--arms` (`right` by default, `left`, or `left right`: one camera
process each, every camera flag below overridable per arm as `--left.*` / `--right.*` for `camera-source`,
`calibration`, `roi`, `gift-reference` and `port`), `--port` (default the arm's: 11480 left, 11481 right),
`--ui.enabled` / `--ui.host` / `--ui.port` (the browser UI, below),
`--calibration`, `--camera-source` (a device index,
`/dev/...`, `usb-serial:<serial>`, an `http://...jpg` snapshot URL or a `udp://` / `rtsp://` stream), the
person-detector flags (defaults: `--yolo-model` the bundled INT8 OpenVINO YOLOv8n, which needs `openvino` and runs
without ultralytics or torch; a `.pt` model goes through ultralytics;
`--yolo-confidence 0.85`; `--min-person-height-fraction 0.60`), `--roi`, `--preview` (one window for every phase)
and `--process-hz` (frames processed a second, default 15; the camera's others are skipped), `--cpu.threads-per-camera`
(threads the detectors may use; default (cores - 2) / cameras, at least 1; less than 1 is refused) and
`--cpu.pin-cores` (Linux: pin the camera's process and its ffmpeg to its own cores; default on), `--hand-model`, `--gift-reference` / `--save-gift-reference`, `--gifts.*` and `--hands.*`. The
shared flags:

| flag | meaning |
|---|---|
| `--scene scene_1\|scene_2` | the layout ([layouts.py](../examples/secret_santa/tasks/layouts.py)) |
| `--dry-run` | plan and check only; opens nothing, moves nothing |
| `--viewer`, `--video PATH` | simulation only; refused with `--hardware.enabled` |
| `--hardware.enabled` | drive real YAMs; **nothing moves a real arm without it** |
| `--hardware.channels A [B]` | one CAN channel per arm, left arm (`+y`) first; default `can0` / `can0 can1` |
| `--hardware.sim-robots` | the real-arm code path against kinematic `SimRobot`s |
| `--hardware.playback-slowdown`, `--hardware.stall-*`, `--hardware.grip-check.*` | real-arm pacing and guards |
| `--hardware.joint1-range-deg LOW HIGH` | the real arms' joint-1 range, degrees; default `-150 85` (this rig's joint 1 was re-zeroed) |

Geometry is in metres and degrees, in each arm's **base frame**: origin on the base plate, `+X` toward the person,
`+Y` left, `+Z` up. In the two-arm scenarios the world frame is on the table between the arms, arm A at `y = +d`.

### 6. The secret santa PC <-> Jetson link: `examples/secret_santa/link/protocol.py`

For the hand handover (in progress), the PC runs the wrist cameras and the detectors and the Jetson runs the arms.
The Jetson serves `portal` per arm: TCP port `11480` (left arm) and `11481` (right arm, and a single arm by default); the PC calls
three methods, each taking and returning one JSON string:

| method | argument | returns |
|---|---|---|
| `get_state` | `"{}"` | `StateMessage`: `protocol_version`, `sequence`, `jetson_time_seconds`, `phase`, `joint_positions` (6, rad), `gripper_position` (0 closed .. 1 open), `side` (`left`/`right`), `run_state` (`stopped`/`running`/`paused`), `last_outcome`, `notice` |
| `command` | `CommandMessage`: `protocol_version`, `sequence` (must increase), `action` (`start`, `pause`, `resume`, `stop`, `run_once`) | `LinkReply`: `accepted`, `reason` |
| `publish` | `PerceptionMessage`: `protocol_version`, `sequence`, `phase`, `frame_time_jetson_seconds`, optional `person_in_roi`, `gifts` (nearest first: top-face centre, yaw, size), `hand` (palm centre and normal, flat/open, palm width, how depth was found, seconds still, confidence) | `LinkReply`: `accepted`, `reason` |

`phase` is one of `idle`, `wait_for_person`, `find_gifts`, `check_person`, `find_hand`, `follow_hand`. Positions are
metres in the arm base frame (the arm MJCF's frame); times are seconds on the **Jetson's** monotonic clock (the PC
converts each frame's capture time, latency taken off, using the clock offset from its fastest `get_state` round
trips). Protocol version: **2**. `command` is the browser UI's run control: pause holds the arm where it is, stop
brings it back to its waiting pose with the gripper as it was and waits for start, run once stops after one handover.
It is not a safety stop; the hardware e-stop is.

**Browser UI** (`examples/secret_santa/ui/arm_console.py`, `viser`): `perception --ui.enabled` (with the cameras) or
`runner.py arm-console --jetson <address> --arms left right` (without) serves `http://127.0.0.1:8080`; it binds to
`--ui.host` (default `127.0.0.1`, this PC only) and `--ui.port`. Per arm: the camera with the detections drawn on it
(at most 960 px wide, 10 a second), `run_state`, `phase`, `last_outcome`, `notice`, frames a second and frame age, and
Start, Pause, Resume, Stop and Run once, each enabled only in the run states that allow it; page-wide: Stop both, a
3D view of both arms (bases at y = +0.40 m left and -0.40 m right) and a log of the Jetsons' replies. Every button is
one `command` call.

### 7. The wrist camera calibration file

YAML, `WristCameraCalibration` (`examples/secret_santa/perception/camera_model.py`): `format_version` (1),
`image_width`, `image_height`, `camera_matrix` (3x3, pixels), `distortion` (OpenCV, 4/5/8/12/14 coefficients),
`lens_model` (`pinhole`, the default, OpenCV's `calibrateCamera` model; or `fisheye`, OpenCV's `cv2.fisheye` model,
which takes exactly 4 coefficients k1..k4), `camera_in_tool` (4x4: the camera's OpenCV optical frame, `+X` right, `+Y` down, `+Z` out of the lens, in the
`grasp_site` tool frame, metres), `latency_seconds`, and optionally `reprojection_error_pixels` and
`hand_eye_error_metres`. Unknown keys are refused. `calibrate-hand-eye` writes it (`pinhole`), and so does
`import-rig-calibration --rig-file rig.json --arm right|left --latency-seconds S` (`fisheye`), from the rig
calibration's `rig.json` (`examples/secret_santa/calibration/rig_20261104/`); `rig.json` has no latency, so it is
given.

The intrinsics file, `CameraIntrinsics` (same module), is the step before: `format_version`, `image_width`,
`image_height`, `camera_matrix`, `distortion`, `reprojection_error_pixels`, `view_count` (at least 5). Written by
`calibrate-intrinsics`, read by `calibrate-hand-eye`; perception refuses it (it has no `camera_in_tool`).

The calibration board is a ChArUco board (`examples/secret_santa/calibration/board.py`; default 7 x 5 squares of
40 mm, 30 mm markers, `DICT_5X5_100`, all set by `--board.*`). Board frame: origin at the top-left chessboard corner
as printed, `+X` along the top edge, `+Y` down the left edge, `+Z` into the board, so a board lying face up on the
table has `+Z` pointing down.

## Outputs

### 1. Robot state

`get_observations()` returns numpy arrays: `joint_pos` (rad), `joint_vel` (rad/s), `joint_eff` (N m) for the arm
joints, and with a gripper `gripper_pos` (normalised, 0 = closed, 1 = open), `gripper_vel`, `gripper_eff`, each of
shape `(1,)`. A teaching handle reports `gripper_pos` only. `SimRobot` returns the same keys.

### 2. Composed models and frames

`combine_arm_and_gripper_xml(arm, gripper)` writes one MJCF to `/tmp/i2rt_<arm>_<gripper>_*.xml` and returns its path.
The mount frame and every tool-centre site (`grasp_site`, `tcp_site`, the stations' `tcp_{side}`) follow the tool
convention **`+X` right, `+Y` down, `+Z` forward (approach)**, the ROS/OpenCV camera convention. A TCP differs from
its flange by a translation only.

### 3. The secret santa demo

| output | when |
|---|---|
| exit code `0` | the run passed (or nobody arrived and the arm correctly stayed put) |
| exit code `1` | `PLAN REJECTED`, a failed collision or delivery check, a failed grip, a stall |
| `plan check: ...` line | always: deepest contact per kind, in mm, and the TCP-to-gift clearance |
| `PASS: delivered, no collisions` / `FAIL` | simulation runs |
| `--video PATH` | a GIF of the simulation |
| `--snaps DIR` | `frame_NN.jpg` wrist-camera frames, stamped with the time and plan segment, plus `contact_sheet.jpg` |

The printed lines are for people, not a stable machine format (see open items).

## Validation

| what | how |
|---|---|
| hardware YAMLs | `python -m i2rt.contract validate <files>`; `test_config_contract.py` runs it over every shipped file, every `ArmType` and every `GripperType`, and checks that broken files are refused |
| robot models | the alignment tests listed in Inputs, section 2 |
| motors at startup | `run_startup_checks` ([motor_check.py](../i2rt/motor_drivers/motor_check.py)): motor types from the read-only `Gr` register, then `CTRL_MODE` / `PMAX` / `VMAX` / `TMAX` and any `motor_registers` |
| link messages, calibration and intrinsics files | `python examples/secret_santa/contracts.py schema state\|perception\|reply\|calibration\|intrinsics` prints the JSON Schema; `contracts.py validate-calibration FILE` exits 1 on an invalid file; `tests/test_link.py` and `tests/test_camera_model.py` |
| demo plans | every planned sample is posed and checked for collisions before anything moves; the planner refuses unreachable, out-of-limit, too-fast and below-the-table samples; every trajectory about to run, mirrored arms included, is checked against the model's joint limits and the speed limit, and with `--hardware.enabled` against `--hardware.joint1-range-deg` (`examples/secret_santa/core/joint_limits.py`) |

## Error behaviour

| input | refused with |
|---|---|
| a config that breaks the schema | `python -m i2rt.contract validate`: `<file>: <key path>: <reason>` on stderr, exit 1 |
| an arm variant with no config file | `FileNotFoundError` naming the path and the versions that exist |
| a gripper with no mount block for the arm or version | `ValueError` naming the blocks that exist |
| `control_mode` other than `"pd"` on a 6-DOF arm | `ValueError` |
| an `ecat:` channel with `no_arm`, a teaching handle or auto-recovery | `ValueError` |
| a motor whose `Gr` register or scaling registers disagree with the config | the startup check refuses to build the chain (opt-in, on for arms and the Flow Base) |
| a demo plan that collides, leaves the joint limits, moves too fast or dips below the table | `PLAN REJECTED: <reason>`, exit 1, before anything moves |
| with `--hardware.enabled`, a demo plan whose joint 1 leaves `--hardware.joint1-range-deg` | `PLAN REJECTED: real arms (--hardware.joint1-range-deg): <arm>: joint 1 reaches <deg> at '<segment>' ...`, exit 1; without it, a `note:` line and the simulation runs |
| with `--trigger camera`, a camera or person detector that fails to start, raises, crashes, or takes over 300 s to start | `DetectorProcessError` (a `RuntimeError`) with the detector process's traceback, exit 1; a real arm already up is lowered to home first |
| a `publish` the Jetson cannot use: invalid JSON or fields, another protocol version, a frame time in the Jetson's future, a sequence not newer than the one held | `LinkReply(accepted=false, reason=...)`; the message is dropped and the Jetson acts on the last fresh one, or on none |
| a link message older than the phase's freshness limit, or for another phase | ignored, as if nothing had arrived |
| a `command` that is invalid, of another protocol version, not newer than the last, or not possible in the arm's run state (pause while stopped, start while still stopping, ...) | `LinkReply(accepted=false, reason=...)`; nothing changes |
| `hand-handover` with a handover zone (`--follow.zone-*`) the arm cannot reach with the gift level, or below the table floor | `PLAN REJECTED: <reason>`, exit 1, before anything moves |
| `calibrate-intrinsics` with fewer than 5 board views, or photos of different sizes; `calibrate-hand-eye` with fewer than `--min-poses` still poses, or frames of another size than the intrinsics'; `calibration-moves` with fewer than `--min-poses` reachable poses | `SystemExit` with the reason |
| a wrist camera calibration with `lens_model: fisheye` and other than 4 distortion coefficients | a validation error naming the count: `contracts.py validate-calibration` and `perception` exit 1 with the reason; `hand-handover --calibration` exits 1 with pydantic's `ValidationError` traceback |
| `perception` with `--process-hz` not above 0 | `SystemExit`: `--process-hz must be positive` |
| `perception` (the PC service) with a calibration file that fails validation, a camera whose frames are not the calibrated size, a hand model it cannot load, a malformed `--roi`, or both `--gift-reference` and `--save-gift-reference` | `SystemExit` with the reason |
| a browser UI button that the arm's run state does not allow | disabled on the page; sent anyway, the Jetson refuses it (`command` above) |
| `perception --arms` naming an arm twice or none; two arms with the same camera source, calibration or port, or with `--preview` or `--save-gift-reference` | `SystemExit` with the reason, before any camera opens |
| `two-arm-handover` with `--calibration`, `--side`, `--link.port`, `--viewer` or `--video`, or with other than two `--hardware.channels` | `SystemExit` with the reason, before either arm starts |
| `hand-handover --perception scripted` on a real arm (without `--hardware.sim-robots`), `--perception pc` without `--hardware.enabled`, `--viewer`/`--video`, or `scene_2` | `SystemExit` with the reason |
| demo flags that conflict (`--viewer` with `--hardware.enabled`, `--hardware.channels` without it, the wrong channel count, a Piper on hardware, `--trigger sim` on hardware, `--roi` without a camera trigger, a malformed `--roi`) | `SystemExit` with the reason |

## Compatibility

Semantic versioning on this document. A **major** bump for anything that makes a previously valid input invalid or
changes the meaning or unit of an output: renaming or removing a config key, changing a unit or frame, changing a
command's normalisation. A **minor** bump for additions that leave existing inputs valid: a new optional key, a new
arm variant or gripper, a new demo flag with a default that keeps today's behaviour. A **patch** for wording.

Consumers pin the version they read: `from i2rt.contract import CONTRACT_VERSION`.

## Open items

- The `Robot` protocol's outputs (`get_observations`, `get_robot_info`) have no machine-readable schema yet; they are
  described here and in `i2rt/robots/robot.py` only.
- `osc` in an arm config is passed to `Arm7OSC` unchecked.
- The demo's stdout is human-readable only. A consumer that needs results should get a JSON report (not written yet).
- The rig's joint-1 range is a demo flag, not robot data: `get_yam_robot` still clips to the model's limits only, so
  another program driving this rig is not protected. Moving it into a per-rig config is open.
- The Flow Base network API and the yumi device API are documented in their own READMEs
  ([flow_base](../i2rt/flow_base/README.md), [yumi](../i2rt/yumi/README.md)), not in this contract yet.

## Changelog

- **2.0.0** (2026-12-12): **breaking** for the PC <-> Jetson link: protocol version 2. `StateMessage` adds `side`,
  `run_state`, `last_outcome` and `notice`, and a new `command` method takes `CommandMessage` (start, pause, resume,
  stop, run once). A PC and a Jetson on different versions refuse each other's messages: update both. `hand-handover`
  adds `--start-from auto|enter|ui`; on real arms it now waits for Enter or the UI's Start before the first handover.
  The hand is followed with the gift 10 cm above it (`--follow-gap-metres`) and the gift is lowered onto the still
  palm at `--place-speed`; `--follow.still-seconds-to-release` is renamed `--follow.still-seconds-to-place`; the
  default gift is 8 x 8 x 7 cm; outcomes add `no_palm_depth`, `hand_moved`, `unreachable_palm` and `stopped`.
  `hand-handover` picks from bearing -70 deg (was -90) and adds `--side left|right`; adds `two-arm-handover`.
  `perception` adds `--cpu.*`, runs an OpenVINO export without ultralytics, and gives MediaPipe 960-px-wide frames.
  `perception` adds `--arms`, `--left.*` and `--right.*`; its `--port` now defaults to the arm's (11481 for the
  default right arm; it was 11480). Adds the browser UI: `perception --ui.enabled` and `runner.py arm-console`.
  Adds `runner.py sim-viewer`. `perception`'s default pick region is now x 0.00..0.20, y -0.40..-0.16 (around the
  -70 deg pick spot), mirrored for the left arm.

- **1.8.0** (2026-12-12): the wrist camera calibration file takes an optional `lens_model` (`pinhole` by default, so
  existing files keep their meaning; `fisheye` takes exactly 4 coefficients). Adds `import-rig-calibration`,
  `hand-handover --calibration` and `--skip-person-wait`, and `perception --camera-source usb-serial:<serial>`. The
  `perception` service's person detector defaults change: the bundled INT8 OpenVINO YOLOv8n, confidence 0.85 (was
  0.5) and a person at least 0.60 of the frame tall (was 0.35), so a person who used to count may not; pass the old
  values to keep the old behaviour. `perception` adds `--process-hz` (default 15: it used to process every camera
  frame) and its `--preview` becomes one window for every phase. No input that was valid becomes invalid.

- **1.7.0** (2026-12-11): adds the wrist camera calibration commands (`print-board`, `calibrate-intrinsics`,
  `calibration-moves` on the Jetson, `calibrate-hand-eye` on the PC, `ik-benchmark`), the intrinsics file and the
  board frame (Inputs §7), and `contracts.py schema intrinsics`. New formats and commands only; nothing existing
  changes.
- **1.6.0** (2026-12-11): adds `runner.py perception`, the PC side of `hand-handover`: it reads `--calibration` (the
  wrist camera calibration file, §7) and `--gift-reference` (an `.npz` with `image_bgr` and the 4x4 `tool_pose` it
  was taken from, written by `--save-gift-reference`), and publishes link messages (§6). It is not a `CommonArgs`
  scenario: it moves no arm. New command only; nothing existing changes.
- **1.5.0** (2026-12-11): adds the `hand-handover` scenario (one arm, the Jetson side of the PC + Jetson handover).
  New scenario only; nothing existing changes.
- **1.4.0** (2026-12-11): adds the secret santa PC <-> Jetson link protocol (version 1) and the wrist camera
  calibration file, with schemas and a validator. New formats only; nothing existing changes.
- **1.3.0** (2026-12-11): `gift-handover` takes an optional person region of interest, `--roi` (4 numbers: a rectangle
  `x0 y0 x1 y1`; 6 or more: polygon corners; all fractions of the image) and `--roi-min-overlap` (default 0.5).
  Without `--roi` nothing changes.
- **1.2.0** (2026-12-11): the secret santa demo runs its camera person detector in its own process. A camera or
  detector failure now surfaces as `DetectorProcessError`, still exit 1; a detector process that crashes is reported
  rather than waited on. Flags and outputs are unchanged.
- **1.1.0** (2026-12-11): the secret santa demo checks every trajectory about to run, mirrored arms included, against
  the joint limits and speed limit, and adds `--hardware.joint1-range-deg`. With `--hardware.enabled` it refuses a
  plan that leaves that range, including the two-arm handover's default layout. A run that used to start can now be
  refused: that run would have driven joint 1 into its stop, so this is a safety fix and is kept as a minor version.
- **1.0.0** (2026-12-11): first version, written from the code: hardware config schemas and validator, robot model
  layout, `get_yam_robot` command and observation conventions, the secret santa demo's flags and outputs.
