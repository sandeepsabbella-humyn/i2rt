# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Added
- **Stall guard for the real arms** (`ArmStalled` in `core/dual_hardware.py`). `play_together` reads every arm's joints
  each tick and stops the run when any joint stays `--hardware.stall-lag-radians` (0.5 rad) away from its command for
  `--hardware.stall-ticks` (25) ticks in a row; `run_on_hardware` then lowers the arms through the safe descent. A healthy
  arm lags under 0.4 rad even at the dance's top speed; a joint pushing on a stop is far beyond it. Found necessary when
  a scratch script drove joint 1 into its mechanical stop for about 16 s without noticing.
- **`DescentConfig.keep_base_rotation`** folds joints 2-6 to home but leaves joint 1 where it is, so an arm facing
  somewhere other than forward descends still facing there. `open_robots(..., descent=)` passes it through.
- **Grip failure message names the readings**: `GripNotConfirmed` now says each gripper's latest position and how far it
  moved over the settle window, so a failed grip can be told apart (no packet, a miss, or thresholds that do not fit).

### Changed
- **Hardware exit path**: `run_on_hardware` no longer ramps back to the first pose on the way out; the safe descent
  (every joint to 0, joint 1 kept if asked) replaces it for every exit.

### Hardware notes (found on the real arms, not yet fixed in code)
- **Joint 1's zero is 90 degrees off the simulation's, on both arms.** The arms rest folded and pointing along +X
  reading about +90 degrees, and joint 1 = 0 pointed along -y, the table edge. Joint 1 was re-zeroed at "straight
  ahead" with `set_zero.py` (left read +92.05, right +88.27 degrees just before). The model's joint limits
  (`[-150, +180]` degrees) are mechanical stops defined against the *factory* zero, so after the re-zero they no longer
  match: the real range is about `[-241, +89]` (left; measured: the arm stalled at 88.9). The software still allows up
  to +180, so a command past +85 degrees drives joint 1 into its stop. No scenario plans past +54 degrees today
  (the dual handover's arm B needs +90 and was not re-run).
  `original = current + offset`, with the offsets above, converts to the factory frame. The hardware layer does not apply
  them yet.
- **The cooperative lift at 0.8 m spacing**: joint 4 reaches its -97 degree limit at the default drop (x = 0.40 m);
  `--packet.drop-x 0.30` leaves 23 degrees. Run it as `--base-spacing 0.8 --packet.drop-x 0.30`.
- **Runs on the real arms**: the dance completed at one-third speed several times; the dual handover completed once;
  the cooperative lift reached the grip barrier and stopped there ("grip not confirmed after 5 s"), so the arms backed
  out and nothing was lifted. The cause (no packet, a miss, or the grip thresholds) is not known yet.

### Added
- **Controlled descent before the torque is cut** (`core/safe_descent.py`). `robot.close()` zeroes every motor's torque,
  so an arm still raised when it was released fell. `descend_to_home(robots)` now moves every arm joint to 0 (the folded
  pose a YAM rests in) on one clock, as a joint-space min-jerk ramp at no more than 0.5 rad/s (at least 2 s), holds
  0.5 s, and only then do the callers `close()`.
  - **Used on every way out**: `open_robots` (dual handover, dance, cooperative lift) and the single-arm
    `_run_on_robot`. Normal end, an exception, Ctrl-C and `kill` all run it; the old return-to-the-first-pose ramp on
    exit is gone, the descent replaces it.
  - **`stop_on_termination_signals`** turns SIGTERM and SIGHUP into `KeyboardInterrupt`, so a `kill` or a closed
    terminal reaches the `finally` blocks like Ctrl-C does.
  - **Cannot be stopped half way**: Ctrl-C is ignored while the descent runs (main thread), so a second interrupt
    cannot leave an arm raised just before its torque goes. A robot that cannot be read or commanded is skipped and the
    others still come down; the function never raises.
  - The gripper is left where it is: opening it mid-carry would drop what it holds.
  - Not collision-checked, because it has to work from any pose the run stopped in; every scenario's poses fold toward
    the base.

### Added
- **Real YAMs for the dual handover, the dance and the cooperative lift** (`core/dual_hardware.py`, `--hardware.enabled`
  on `dual-gift-handover`, `dance` and `cooperative-lift`). Two arms on two CAN buses (`--hardware.channels can_left can_right` on this rig,
  default `can0 can1`: arm A at +y first, arm B at -y second), one process, one clock.
  - `run_on_hardware`: open both robots (`get_yam_robot`, which runs the startup motor checks), ramp both to the first
    pose of their plan, wait for **Enter** (one keypress starts both arms; the cameras are not used), play both plans
    row by row on an absolute schedule, then lower both arms through the safe descent before `close()`. Ctrl-C does the same.
  - `--hardware.playback-slowdown` plays the same plan N times slower (use 2 or more on the first run).
  - **Grip barrier on hardware** (cooperative lift): both arms hold the last close-step row until each gripper has
    stopped short of fully closed (`GripCheck`: position above 0.05, moving less than 0.005 over 0.3 s). A real
    gripper reports one position, so "both fingers touch" from the simulation becomes "the jaws stalled on something".
    If it never settles (5 s), both grippers open and both arms walk back along the plan's own checked path.
  - `--hardware.sim-robots` rehearses the same code path with kinematic `SimRobot`s (no CAN bus, grip check skipped).
  - YAM only: `--hardware.enabled` with a Piper variant exits with a message. The first ramp to the first pose is
    joint-space and not collision-checked.

### Added
- **Two arms lift one packet together: `cooperative-lift` and `cooperative-lift-piper`**
  (`tasks/cooperative_lift.py`). Simulation only. Both grippers point down and grip opposite ends of one
  30 x 6 x 3 cm rigid packet (150 g, a stand-in for a zippered pouch) lying across the arms (long axis along Y,
  `--base-spacing` 0.60 m), lift it together, carry it along X and set it down without turning it.
  - **Grip barrier** (`HandoverPhysics.run(barrier_trajectory_indices=, barrier_condition=)`): every arm stops at the
    last sample of its close step and resumes only once both arms are there and
    `ArmController.is_gripping_gift` holds for each: both fingers in contact with the packet and neither moving.
    The hold is not logged, so logs stay in plan time; `GripBarrierTimeout` (`--barrier-timeout-seconds`) aborts the
    run if the grip is never confirmed. The wait is `HandoverPhysics.barrier_wait_seconds`.
  - **One packet, two stations**: `ArmStation.owns_gift` / `gift_prefix` let arm B's station use the packet arm A's
    station added. `ContactMonitor` treats a partner's arm and fingers touching the shared packet like its own
    (`arm_gift`, `finger_gift`) and only their contact with this arm as `inter_arm`.
  - **Planning**: arm A is the single-arm waypoint plan for its end of the packet (jaws along world X: top-down yaw
    -90 degrees, because +90 is the same grasp but unreachable for the YAM at this offset); arm B is its mirror with
    the tool positions refined by IK to A's reflected positions. New `TaskConfig.drop_yaw_deg` (default 0: existing
    plans unchanged) puts the packet down as it was picked up.
  - **Why B is refined**: the Piper's two fingers are coupled, so each gripper centres the packet, and the
    arm model's 2.8 mm asymmetry put the two centres about 2 mm apart: one finger of B never touched. Refining
    brings the reflection to the IK tolerance (about 1 mm).
  - Results (headless): YAM lifts 5.9 cm, level to 0.5 degrees, ends 1 mm from the target; Piper lifts 4.7 cm
    (its top-down ceiling is low, so the target is closer: pick x 0.15 m, drop x 0.30 m), 0.8 degrees, 3 mm.
    In both the grips were already confirmed when the arms reached the barrier, so it did not hold them.
  - Closed kinematic chain: a rigid packet held by two arms is stiff, so a few millimetres of disagreement between
    the arms would squeeze or pull it. The simulation shows it is tolerated at this tracking accuracy; the real
    pouch is softer.

### Fixed
- **Piper `mirror_joint_signs` had joint 6 wrong** (`+1`, now `-1`), found by trying all 64 sign vectors against
  forward kinematics. A wrist roll of 0 or 180 degrees hides it, which is why the dual handover (yaw 0) never
  showed it; any other roll mirrored the wrong way (arm B's jaws ended up along Y while A's lay along X). The dual
  handover (YAM plans identical to before; Piper still PASS, 6-8 mm from target) and the Piper dance still pass.

### Added
- **Choreographed dance for two arms: `dance` and `dance-piper`** (`tasks/dance.py`, `core/choreography.py`).
  About 14 s, simulation only: two mirrored moves in sync (arms open outward, then swing in), an identical sway
  with a gripper clap, one solo for each arm, then each arm back to its look pose.
  - **Joint space only**: no inverse kinematics runs, so no pose can sit on a singularity. A pose is given in
    *roles* (yaw, lower, raise, tilt up, wrist yaw, roll), each a fraction of how far that joint can swing from the
    look pose, measured per arm as the largest angle that causes no self-collision, no table contact and keeps the
    tool above 5 cm (`ROLE_BINDINGS`). One choreography therefore serves both arm types even though the Piper's
    joints 3, 4 and 5 play different roles from the YAM's.
  - **Segments** pair what each arm does for the same number of beats, and how arm B relates to arm A:
    `mirrored` (B reflects A, using `ArmProfile.mirror_joint_signs`), `identical` (same joint motion) or
    `individual`. Motions are `Move` (min-jerk to a pose) and `Wave` (whole oscillations that come back to rest,
    zero velocity at both ends). Every motion is timed in beats (`--beat-seconds`, 0.6).
  - The plan is checked for joint limits, speed (2.5 rad/s for the dance, against the handover's 1.5), tool height
    and, with `check_plan`, contacts between the arms and with the table. The two gifts stay on the table as props.
  - `--viewer` and `--video` use a camera behind the arms looking toward the people, so the two arms appear side by
    side; `VideoRecorder` and `point_overview_camera` take the camera's azimuth and elevation.
  - Nothing from `examples/bimanual_lead_follower` is reused: it is a hardware launcher for teleoperation (four
    `minimum_gello` processes over named CAN channels). `examples/record_replay_trajectory` could later supply
    recorded segments through `read_joint_positions`.
- **Two arms, one scene: `dual-gift-handover` and `dual-gift-handover-piper`** (`tasks/dual_gift_handover.py`).
  Two arms of the same type stand side by side, `--base-spacing` (0.80 m) apart, and both hand a gift to the
  person in front of them at the same time. Simulation only.
  - **World frame** is now on the table, between the arms: +X toward the people, bases at `y = +-spacing/2`.
    Arm A (at +y) picks from its right (bearing -90 degrees), so its gift lies toward the table centre; arm B is
    the mirror image about the x-z plane (gift, drop and base positions reflect).
  - **Arm B's trajectory is arm A's, reflected**: planned once, then the joints whose axes lie in the x-z plane
    are negated (`ArmProfile.mirror_joint_signs`: YAM `-1 +1 +1 +1 -1 -1`, Piper `-1 +1 +1 -1 +1 -1` since the cooperative lift, measured
    against forward kinematics). The YAM's mirror is exact to 0.08 mm; the Piper's model is slightly asymmetric
    (2.8 mm). A reflected tool pose is the same pose turned 180 degrees about vertical, which a symmetric gripper
    cannot tell apart, so planning B separately would only re-find the same path (and failed on the first try
    through a different IK branch).
  - **Each arm has its own trigger**: its own wrist camera and its own stand-in person (`--person-arrival-seconds
    A B`). A detector only counts the person in front of its arm, so the other arm's person never starts it.
    `--trigger now` starts both arms together; with `sim` they start independently, each when its own person
    appears, and an arm whose person never comes stays at its look pose.
  - Checks: the plan check poses both arms together (a shorter trajectory holds its last pose) and adds an
    `inter_arm` contact kind, which fails at any penetration between one arm (or its gift) and the other.
    Independent start times are covered because the arms stay on their own side of `y = 0`.
  - Not supported yet: `--snaps`, the disturbance wrench, hardware.
- `core/station.py` (`ArmStation`: arm profile, base position, name prefix, world pick and drop) and
  `core/arm_controller.py` (`ArmController`: one arm's joints, control law and load statistics, extracted from
  `HandoverPhysics`).
- **AgileX Piper support (simulation only).** `python runner.py gift-handover-piper ...` runs the same pick and place
  on the Piper (`i2rt/robot_models/arm/agileX_piper/`, the DeepMind MuJoCo Menagerie model, MIT licence, with its
  meshes). It plans, checks collisions and runs the dynamic physics; `--physics` is required because there is no
  hardware driver yet (a vendor-SDK `PiperRobot` and an `ArmType` registration come later). `PiperArgs` carries the
  Piper's task defaults (shorter reach: gift 0.25 m out, drop at x = 0.32 m, look pose 0.30 m out and 0.25 m up).
- `core/arm_profile.py`: `ArmProfile` holds everything the demo needs to know about an arm (model path, mount body,
  arm and finger bodies, neighbour-link pairs that never collide, finger joints and which end of their range is
  open, IK seeds, control mode). `core/planning`, `scene`, `contact_checks`, `physics` and the task read it instead
  of hard-coding the YAM's names. YAM results are unchanged: plans, physics reports and snapshots are identical.
- **Tool sites added to `agileX_piper.xml`**, in the `link6` body: `grasp_site` at the end of the finger pads
  (0.135 m from `link6`'s origin along its z axis, where the pad collision boxes end) and `tcp_site` at the wrist
  flange. Both follow the repo's tool convention (+X jaw stroke, +Y down, +Z approach) with the same axes, so a
  TCP differs from its grasp site by translation only: `link6` -Y is tool +X and `link6` +X is tool +Y. A test
  pins both.
- **Decision: the Piper is driven by its own position actuators.** The model's `position` actuators (kp 80/80/80/40/10/10,
  kv 5/5/5/5/1.5/1.5, gripper kp 40), its `gravcomp` and its joint friction and armature are used as shipped,
  because the file is the vendor's reference and the real arm will be commanded in position mode. The demo's own
  torque PD (`ControlMode.TORQUE_PD`, the YAM's MIT mode) is not used for it, so `--control.*` gains, `--control.ki`
  and torque clipping do not apply to the Piper. The report's torque column is the actuator force over its
  `forcerange`. The demo adds one term to the commanded target, see **Fixed**.
- `runner.py`: one entry point, `python runner.py <scenario> [options]`. A scenario is a module in `tasks/` that
  exposes `run(args)`; it is registered in `SCENARIOS`. `gift-handover` is the first.
- `core/recording.py` (`VideoRecorder`, `SnapshotRecorder`) and `core/report.py` replace the 180-line
  `run_physics`, which now only wires them together. `perception/sim_camera.py` gains `WristInset`.
- `tests/test_gift_handover_plan.py`: hardware-free tests that pin the planned trajectories (fixed and observe), the
  kinematic collision check, the park pose and the observe pose. They run in the repo's pytest.

### Changed
- `tasks/dual_gift_handover.py` exposes `make_stations` and `make_simulation`, which the dance shares.
- **`HandoverPhysics(stations, scene, control, disturbance)` drives any number of arms.** `build_scene` attaches
  the first arm as the root model and the others under a name prefix (`b_`), and builds one gift, person stand-in,
  pair of markers and wrist camera per arm. `ContactMonitor(model, station, other_stations)`, `check_plan` and
  `run` take one trajectory per arm, and `run` returns one `TrackingLog` (or None for an arm that never started)
  per arm. The hold-until-person loop became part of the run loop, so each arm starts on its own gate.
  Single-arm results are unchanged: plans and physics reports are identical to before.
- `VideoRecorder` takes a list of wrist insets and the overview camera's target and distance; `SimPersonOracle`
  and `SimWaitForPerson` take the person's name prefix and the arm index.
- `HandoverPhysics(profile, scene, pick, drop, control, disturbance)`: gains, friction and torque limits now come
  from the `ArmProfile`; `DisturbanceConfig.body` defaults to the arm's mount body. `IKPlanner(profile, config)`,
  `build_scene(profile, ...)` and `ContactMonitor(model, profile)` take the profile too.
- For arms whose own finger boxes grip (the Piper), the scene stiffens their contact instead of adding finger
  pads, and drops the model's keyframes (they would not match the gift's free joint).
- `gift_handover.py` (1,100 lines), `handover_scene.py` and `sim_camera.py` were split into packages, with no
  change in behaviour (planned trajectories and physics reports are identical to before the split):
  - `core/`: `planning` (waypoints -> IK trajectory), `execution` (play, ramp), `scene`, `contact_checks`,
    `physics` (torque-controlled plant, summary), `constants`.
  - `perception/`: `gopro` (USB stream control), `person_trigger` (Enter key, camera + YOLO/HOG),
    `sim_camera` (rendered wrist camera, person oracle, simulated trigger gate).
  - `tasks/gift_handover.py`: the task's geometry, waypoints, arguments and orchestration.
- Command line: `python runner.py gift-handover ...` replaces `python gift_handover.py ...`.
- Renamed `examples/gift_handover/` to `examples/secret_santa/`: the directory now holds several demo scenarios
  instead of one.
- Gift detection, localisation and the wrist-camera model were cut back until every scenario is defined and
  simulated. Person detection (GoPro stream, YOLO/HOG trigger) is unchanged.
- The observe pose is kept as an optional waypoint (`--observe`: park -> top-down over the gift -> pick). It no
  longer drives anything: nothing is detected from it yet.
- Clean-code pass over every module (names say what they are, comments only where code cannot say it). Behaviour is
  unchanged: planned trajectories, physics reports, snapshots and the GIF are identical to before. Renames that
  reach the command line:
  - `--ctrl.*` -> `--control.*`, `--dist.*` -> `--disturbance.*`, `--arm` -> `--arm-type`
  - every `*-s` flag is now `*-seconds` (`--wait-timeout-seconds`, `--person-arrives-seconds`,
    `--snap-period-seconds`, `--cooldown-seconds`, `--control.latency-seconds`, `--disturbance.corr-time-seconds`)
  - `*-frac` -> `*-fraction`, `--yolo-conf` -> `--yolo-confidence`,
    `--checks.pen-tol` / `--checks.touch-tol` -> `--checks.penetration-tolerance` / `--checks.touch-tolerance`
- `core/scene.build_scene` is split into one function per scene element.
- `HandoverPhysics.plan_contact_monitor` is now public (it was reached through a private attribute).

### Fixed
- **Piper tracking lagged the plan by `kv/kp` times each joint's speed.** A MuJoCo position actuator applies
  `kp (target - q) - kv q_dot`: it damps motion but does not know the target is moving. The YAM's controller does
  (`kp (q* - q) + kd (q_dot* - q_dot)`). The Piper's commands now carry the missing term,
  `target = q* + (kv / kp) q_dot*`, with `kp` and `kv` read from the model's actuators, so the XML gains are
  unchanged and the law matches the YAM's. Tool-tip tracking went from 20.4 mm RMS (46.6 mm max) to 5.1 mm
  (7.9 mm max), the wrist joints from about 6 and 4.4 degrees RMS to 1.35 and 1.1, and the gift now lands 7-8 mm
  from the drop point on both arms of the dual scenario (before: 6 and 14 mm, the second being a lag effect). The
  YAM, and its 2.6 mm, are untouched. A 2.7 mm difference in where the gift sits in the gripper after the grasp
  between the two mirrored arms remains unexplained; it is not tracking and not tool tilt.
- `IKPlanner` named `waypoint.pos` in an error message (a field renamed in the clean-code pass); it now reports
  `waypoint.position`.
- `--checks.*` flags did not exist after the package split: `CheckConfig` lost its `@dataclass` decorator in the move.

### Known issues (not caused by the refactor)
- `tune_gains.py --mode analyze` fails inside MuJoCo's `mj_jac*` call (an array argument of the wrong shape); it did
  before the refactor too.
- On the development machine, MuJoCo's EGL renderer (Mesa Zink) aborts with `VK_ERROR_DEVICE_LOST` on about every
  other process start that creates a renderer. A re-run works.
