# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Added
- `runner.py`: one entry point, `python runner.py <scenario> [options]`. A scenario is a module in `tasks/` that
  exposes `run(args)`; it is registered in `SCENARIOS`. `gift-handover` is the first.
- `core/recording.py` (`VideoRecorder`, `SnapshotRecorder`) and `core/report.py` replace the 180-line
  `run_physics`, which now only wires them together. `perception/sim_camera.py` gains `WristInset`.
- `tests/test_gift_handover_plan.py`: hardware-free tests that pin the planned trajectories (fixed and observe), the
  kinematic collision check, the park pose and the observe pose. They run in the repo's pytest.

### Changed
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
- `--checks.*` flags did not exist after the package split: `CheckConfig` lost its `@dataclass` decorator in the move.

### Known issues (not caused by the refactor)
- `tune_gains.py --mode analyze` fails inside MuJoCo's `mj_jac*` call (an array argument of the wrong shape); it did
  before the refactor too.
- On the development machine, MuJoCo's EGL renderer (Mesa Zink) aborts with `VK_ERROR_DEVICE_LOST` on about every
  other process start that creates a renderer. A re-run works.
