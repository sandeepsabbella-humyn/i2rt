# The i2rt contract, v8.0.0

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
only), and `hand-handover` (one YAM; adds `--perception scripted|pc`, `--delivery`, `--follow.*`, `--link.*`,
`--person-return-seconds` and its own timings). All five share `CommonArgs`
([common_args.py](../examples/secret_santa/tasks/common_args.py)). `perception` is the PC side of `hand-handover` and
moves no arm, so it does not: it takes `--jetson`, `--port`, `--calibration`, `--camera-source`, the person-detector
and `--roi` flags, `--hand-model`, `--hand-pose.*`, `--camera-frame-rate`, `--gifts.*`, `--gift-reference`, `--save-gift-reference`, `--hands.*` and `--oak.*`
(`--oak.service`, `--oak.arm`, `--oak.max-age-seconds`). `oak` is the PC's OAK service, shared by both arms'
`perception`: `--extrinsics`, `--extrinsics-arm`, `--rig`, `--hand-model`, the YOLO flags,
`--max-person-distance-metres`, `--hand-pose.*`, `--min-wrist-height-above-table`, `--min-wrist-ahead-of-person`, `--min-held-out-seconds`, the palm
flags, `--frames-per-second`, `--port`, `--preview` and `--save-frames`; it answers each arm's
`OakArmView` (`perception/oak_link.py`) over `portal`. The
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

For the hand handover (in progress), the PC runs the wrist camera and the detectors and the Jetson runs the arm. The
Jetson serves `portal` on TCP port `11480`; the PC calls two methods, each taking and returning one JSON string:

| method | argument | returns |
|---|---|---|
| `get_state` | `"{}"` | `StateMessage`: `protocol_version`, `sequence`, `jetson_time_seconds`, `phase`, `joint_positions` (6, rad), `gripper_position` (0 closed .. 1 open), `cues_announced` (count), `recent_cues` (the latest 8, oldest first) |
| `publish` | `PerceptionMessage`: `protocol_version`, `sequence`, `phase`, `frame_time_jetson_seconds`, optional `person_in_roi`, `hand_held_out` (that person holds a hand out to the arm), `gifts` (nearest the tool centre first: top-face centre, yaw, size), `hand` (palm centre and normal, flat/open, palm width, how depth was found, seconds still, confidence) | `LinkReply`: `accepted`, `reason` |

A cue is one of `waiting_for_next_person`, `welcome`, `hold_out_hands`, `looking_for_gift`, `out_of_gifts`, `ho_ho_ho`:
when `cues_announced` rises by n, the PC plays the last n of `recent_cues`, in order. `phase` is one of `idle`, `wait_for_person`, `find_gifts`, `check_person`, `find_hand`, `follow_hand`. Positions are
metres in the arm base frame (the arm MJCF's frame); times are seconds on the **Jetson's** monotonic clock (the PC
converts each frame's capture time, latency taken off, using the clock offset from its fastest `get_state` round
trips). Protocol version: **2**.

### 7. The wrist camera calibration file

YAML, `WristCameraCalibration` (`examples/secret_santa/perception/camera_model.py`): `format_version` (1),
`image_width`, `image_height`, `camera_matrix` (3x3, pixels), `distortion` (OpenCV, 4/5/8/12/14 coefficients),
`camera_in_tool` (4x4: the camera's OpenCV optical frame, `+X` right, `+Y` down, `+Z` out of the lens, in the
`grasp_site` tool frame, metres), `latency_seconds`, and optionally `reprojection_error_pixels` and
`hand_eye_error_metres`. Unknown keys are refused. `calibrate-hand-eye` writes it.

The intrinsics file, `CameraIntrinsics` (same module), is the step before: `format_version`, `image_width`,
`image_height`, `camera_matrix`, `distortion`, `reprojection_error_pixels`, `view_count` (at least 5). Written by
`calibrate-intrinsics`, read by `calibrate-hand-eye`; perception refuses it (it has no `camera_in_tool`).

The mounted OAK's pose file (`oak --extrinsics`) is JSON: `base_from_oak` (4x4: the OAK colour camera's
OpenCV optical frame in the arm's base frame, metres), plus `device_id`, `placements`, `spread_millimetres`,
`spread_degrees` and `board`, which are informational. `calibrate-oak` writes it.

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
| `hand-handover` with a handover zone (`--follow.zone-*`) the arm cannot reach with the gift level, or below the table floor | `PLAN REJECTED: <reason>`, exit 1, before anything moves |
| `calibrate-intrinsics` with fewer than 5 board views, or photos of different sizes; `calibrate-hand-eye` with fewer than `--min-poses` still poses, or frames of another size than the intrinsics'; `calibration-moves` with fewer than `--min-poses` reachable poses | `SystemExit` with the reason |
| `perception` (the PC service) with a calibration file that fails validation, a camera whose frames are not the calibrated size, a hand model it cannot load, or a malformed `--roi` | `SystemExit` with the reason |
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

- **8.0.0** (2026-12-21): link protocol version 4. `StateMessage`'s `last_cue` becomes `recent_cues` (the latest 8),
  since two cues can be announced at once; two cues are added, `hold_out_hands` and `out_of_gifts`. `hand-handover`
  gains `--welcome-after-seconds`. Major: a version-3 PC or Jetson is refused by the other side.
- **7.0.0** (2026-12-21): link protocol version 3. `StateMessage` gains `cues_announced` and `last_cue`: the Jetson
  announces spoken cues (waiting for the next person, welcome, looking for a gift, ho ho ho) and `perception` plays
  them on the PC's speaker, with `--audio.*` (on by default; `--audio.no-enabled` turns it off). Major: a version-2 PC
  or Jetson is refused by the other side, so both must be updated together.
- **6.0.0** (2026-12-20): the OAK runs in its own process, `oak`, which serves both arms; `perception` reads it with
  `--oak.service host:port --oak.arm left|right`, and with it the person check and the held-out hand come from the OAK
  (a person within `--max-person-distance-metres` of the arm's base) instead of the wrist camera's box height and ROI.
  `perception` drops `--oak.extrinsics`, `--oak.rig`, `--oak.width`, `--oak.height`, `--oak.table-z`,
  `--oak.min-height-above-table` and `--oak.stillness-radius-metres` (major: a command line using them is refused);
  they are `oak`'s flags now. The protocol (2) is unchanged.
- **5.0.0** (2026-12-17): `perception` finds gifts as what differs from a photo of the empty table from the observe
  pose: `--save-gift-reference` takes it (NumPy `.npz`: `image_bgr`, `tool_pose`), `--gift-reference` reads it, and
  `--gifts.colour-difference-threshold` / `--gifts.same-pose-tolerance-metres` tune it. `--gifts.min-rectangularity` and
  `--gifts.edge-gap-pixels` are gone (major: a command line using them is refused). The protocol (2) is unchanged.
- **4.1.0** (2026-12-17): `hand-handover` gains `--delivery near-hand` and `--hand-still-seconds`: after the pick it
  asks for the receiver's palm (phase `find_hand`) and lets go at the reachable point nearest above it, falling back to
  `--task.drop-xyz`. `perception` gains `--oak.*`: with `--oak.extrinsics`, `find_hand` / `follow_hand` hands come from a
  mounted OAK stereo camera (`depth_source` `triangulated`), whose pose the new `calibrate-oak` finds and writes
  as JSON (`base_from_oak`). New flags and a new command only; the protocol (2) is unchanged.
- **4.0.0** (2026-12-14): `perception` drops `--gifts.image-margin-fraction` and `--gifts.image-side-margin-fraction`
  (major: a command line using them is refused). A gift now counts if its centre lies in a square centred on the tool
  centre's spot on the table and reaching the image's nearest edge, which needs no setting. `hand-handover` grasps a box
  at whichever of its two equivalent yaws turns the wrist least; its flags and the protocol (2) are unchanged.
- **3.1.0** (2026-12-14): `hand-handover` gains `--delivery drop|hand`; `drop`, the default, carries the picked gift to
  `--task.drop-xyz` and releases it there, skipping the person check, hand search and follow, which the gift in the
  jaws hides from the wrist camera (`hand` keeps them). `perception` gains `--gifts.image-side-margin-fraction`, and
  `--gifts.pick-region-min/max` now default to none (every gift in view). The PC sends `gifts` only once 5 frames have
  been searched. New flags and defaults only: every 3.0.0 command line is still accepted.
- **3.0.0** (2026-12-12): `perception` finds gifts from their edges, with no photo of the empty table: `--gift-reference`
  and `--save-gift-reference` are removed (major: a command line using them is refused), and so are `--gifts.colour-
  difference-threshold` and `--gifts.same-pose-tolerance-metres`; `--gifts.min-rectangularity` and
  `--gifts.edge-gap-pixels` are added. `gifts` in `PerceptionMessage` now come nearest the tool centre first, not
  nearest the arm base; the fields and the protocol version (2) are unchanged. `hand-handover` with `--calibration`
  observes the gifts with the wrist camera looking straight down from above the pick spot, and gains
  `--observe-view-metres`.
- **2.0.0** (2026-12-12): link protocol version 2. `PerceptionMessage` gains an optional `hand_held_out`, sent with
  `person_in_roi`; `hand-handover` now starts only for a person holding a hand out (`--wait-for-held-out-hand`, on by
  default; `--no-wait-for-held-out-hand` restores the person-only start). Major: a version-1 PC or Jetson is refused by
  the other side, so both must be updated together. `perception` gains `--hand-pose.*` and `--camera-frame-rate`.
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
