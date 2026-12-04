# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Added
- `runner.py`: one entry point, `python runner.py <scenario> [options]`. A scenario is a module in `tasks/` that
  exposes `run(args)`; it is registered in `SCENARIOS`. `gift-handover` is the first.

### Changed
- `gift_handover.py` (1,100 lines), `handover_scene.py` and `sim_camera.py` were split into packages, with no
  change in behaviour (planned trajectories and physics reports are identical to before the split):
  - `core/`: `planning` (waypoints -> IK trajectory), `execution` (play, ramp), `scene`, `contact_checks`,
    `physics` (torque-controlled plant, summary), `constants`.
  - `perception/`: `gopro` (USB stream control), `person_trigger` (Enter key, camera + YOLO/HOG),
    `sim_camera` (rendered wrist camera, person oracle, simulated trigger gate).
  - `tasks/gift_handover.py`: the task's geometry, waypoints, arguments and orchestration.
- Command line: `python runner.py gift-handover ...` replaces `python gift_handover.py ...`; flags are unchanged.
- Renamed `examples/gift_handover/` to `examples/secret_santa/`: the directory now holds several demo scenarios
  instead of one.
- Gift detection, localisation and the wrist-camera model were cut back until every scenario is defined and
  simulated. Person detection (GoPro stream, YOLO/HOG trigger) is unchanged.
- The observe pose is kept as an optional waypoint (`--observe`: park -> top-down over the gift -> pick). It no
  longer drives anything: nothing is detected from it yet.
