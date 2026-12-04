# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Added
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
  `forcerange`. Expect looser tracking than the YAM (about 20 mm tool-tip RMS with the soft wrist gains).
- `runner.py`: one entry point, `python runner.py <scenario> [options]`. A scenario is a module in `tasks/` that
  exposes `run(args)`; it is registered in `SCENARIOS`. `gift-handover` is the first.
- `core/recording.py` (`VideoRecorder`, `SnapshotRecorder`) and `core/report.py` replace the 180-line
  `run_physics`, which now only wires them together. `perception/sim_camera.py` gains `WristInset`.
- `tests/test_gift_handover_plan.py`: hardware-free tests that pin the planned trajectories (fixed and observe), the
  kinematic collision check, the park pose and the observe pose. They run in the repo's pytest.

### Changed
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
- `IKPlanner` named `waypoint.pos` in an error message (a field renamed in the clean-code pass); it now reports
  `waypoint.position`.
- `--checks.*` flags did not exist after the package split: `CheckConfig` lost its `@dataclass` decorator in the move.

### Known issues (not caused by the refactor)
- `tune_gains.py --mode analyze` fails inside MuJoCo's `mj_jac*` call (an array argument of the wrong shape); it did
  before the refactor too.
- On the development machine, MuJoCo's EGL renderer (Mesa Zink) aborts with `VK_ERROR_DEVICE_LOST` on about every
  other process start that creates a renderer. A re-run works.
