# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Changed
- **A joint-space waypoint plays its `dwell_seconds`** (`IKPlanner.plan`). The joint-space branch returned before the
  hold, so the two-look observe move never paused at the first look: the arm passed through it, and
  `--save-gift-reference` photographed only the second look, which left every later search without a first view.
  The PC's empty-table photo also counts the camera as still within 2 mm (`STILL_CAMERA_METRES`, was 0.5 mm), above
  the arm's encoder flicker.
- **The calibration tools handle a fisheye lens** (`--lens-model fisheye` on `calibrate-intrinsics`). The Trinet
  wrist cameras are fisheye, and the perception code already projected through `cv2.fisheye` when a calibration said
  so, but `calibrate-intrinsics` and `calibrate-hand-eye` only fitted a pinhole model, so a Trinet could only be
  calibrated from the rig file. `calibrate_intrinsics` now fits `cv2.fisheye.calibrate` for a fisheye lens,
  `BoardDetector.pose` undistorts the corners with the fisheye model before `solvePnP`, `CameraIntrinsics` records the
  `lens_model`, and `calibrate-hand-eye` carries it from the intrinsics file into the wrist-camera calibration.
- **Gifts are seen from two observe poses, and each gift's height is measured.** One view cannot tell a flat box from
  a tall one: the gift finder assumed `--gifts.gift-height` (6 cm), and a 1.5 cm box seen 8 cm off the camera's axis
  came out 14 mm short along the line from the camera, which put a jaw on its top. With `--calibration`,
  `hand-handover`'s observe move now pauses at the camera-down pose (`FIRST_LOOK_SECONDS`) and goes on to a second
  camera-down pose `--observe-baseline-metres` (0.10) toward the arm's base, from where the pick starts; the task
  enters `find_gifts` before the move so the PC sees both. `GiftFinder` holds one empty-table photo per observe pose
  (picked by the tool pose), and `find_from_two_views` searches heights from `--gifts.min-gift-height` to
  `--gifts.max-gift-height` for the one at which the two views' footprints agree (centre and sides), then reports the
  gift at that height. `GiftSighting.position[2]` (the top) already carried a height, so the link is unchanged and the
  Jetson grasps at 0.4 of the measured height. `--save-gift-reference` photographs every observe pose the arm stops
  at, once the camera has been still for 1 s, into one file (`save_gift_references`); a one-photo file still loads
  and keeps the single-view behaviour. On synthetic boxes 1.5 and 10 cm tall the measured height is within 3 mm and
  the centre within 0.5 mm (one view: 7-12 mm off). `--observe-baseline-metres 0` restores one look.
- **`hand-handover`'s pick corrects the arm's steady lag before the jaws close** (`HandHandover._play_pick`). A PD
  arm stops short of its command where gravity compensation and friction leave a torque unbalanced: on the rig's left
  arm the tool centre sat 16 mm from the commanded observe pose (15 mm low, 3 degrees tilted; joints 3, 5 and 6 short
  by 1-2 degrees), identically on every run, and a pick played open-loop put a jaw on top of a 78 mm box the 94 mm
  jaws had only 8 mm per side to clear. The pick now pauses above the gift, reads the joints, and adds the measured
  lag back onto the command until the measured tool centre is within 2 mm (at most 5 steps, 6 degrees per joint); it
  descends with that correction, checks again where the jaws are about to close, and plays the rest (close, lift,
  carry) with it. On a perfect arm (the simulation) it costs one 0.5 s pause at each check.
- **`hand-handover` grasps a box at whichever of its two equivalent yaws turns the wrist least** (ported from
  `secret_santa/v1`), in the pick and the put-back. The gift finder reports a box's long side in (-90, 90] degrees, so
  a box lying across the arm's bearing can come out as a yaw that needs the wrist turned ~144 degrees, which IK
  refuses: on the left arm a 13.6 x 7.8 cm box at (0.177, 0.257) seen at -88.8 deg was dropped as "no gift is within
  reach", while +91.2 deg (the same grasp) turns the wrist 36 degrees.
- **`hand-handover`'s observe pose points the wrist camera, not the gripper, straight down** (`--calibration` given;
  ported from `secret_santa/v1`). The camera sits about 9 cm behind the fingertips, tilted toward them, so with the
  gripper pointing down it looked only ~31 degrees below horizontal, out over the table's edge: most of the pick region
  was out of view. Now the observe pose puts the camera above the pick spot, looking straight down, as low as two rules
  allow: the fingertips stay `--task.observe-height` above the table, and a square `--observe-view-metres` (0.30) wide
  around the spot is wholly in view. Its turn about the vertical is searched for one the arm reaches **inside the
  rig's joint limits** (`--hardware.joint1-range-deg`): the first reachable turn put the left arm's joint 1 at 102 deg,
  past the re-zeroed rig's 85. On the left arm's calibration the camera is 0.26 m above the spot, joint 1 at 51.5 deg.
  The pick's first move, to above the gift, is a joint-space move, since the gripper turns from that tilt to top-down.
  Without `--calibration` (the simulation) the observe pose is unchanged. An empty-table photo taken from the old
  observe pose no longer matches: retake it.
- **RUNBOOK.md: the hand handover on the real arms, step by step.** One-time setup (both machines, the PC's
  packages, the cable, CAN names, joint-1 range, calibration import, empty-table photos), rehearsal, the first real run
  (one arm, then two, at a third of the speed), driving it from the browser UI and from the terminal (including a
  one-line run-control command), `sim-viewer`, what to measure, and what each error message means.
- **`two-arm-handover --start-from enter` waits for Enter on the launcher.** The arms' processes have no terminal, so
  `enter` now means the launcher's one Enter for both, as the default on real arms already did; before, it left both
  arms waiting for the browser's Start.
- **The pick region follows the arm.** `perception`'s default gift pick region moves to x 0.00..0.20,
  y -0.40..-0.16, around the right arm's new -70 deg pick spot (the old region, for -90 deg, missed it by 3 mm), and
  `for_camera` mirrors it for the left arm. The README covers the two arms, the browser UI, the CPU budget and
  `sim-viewer`.
- **`runner.py sim-viewer`: both arms in MuJoCo's viewer** (`tasks/sim_viewer.py`; `mjpython` on macOS, which the
  `mujoco` package installs). It builds scene_1's two-arm table with the existing scene code, the left arm at
  y = +0.40 m and the right at -0.40 m with each gift on its outer side, and poses each arm from the joints its Jetson
  process reports over the link, so it watches the simulation, a rehearsal or the real arms alike. Nothing is
  simulated: a gift rides in the jaws while the gripper is closed on it and stays where it was let go.
  `--frames-dir` renders PNGs without a window.
- **Browser UI on the PC** (`ui/arm_console.py`, `viser`, already a dependency). `perception --ui.enabled` serves it
  beside the camera workers, and `runner.py arm-console` serves it alone (simulation, or cameras run elsewhere), on
  `127.0.0.1:8080` unless `--ui.host` says otherwise: anyone who can open it can start the arms. Per arm a tab with the
  camera and its overlay, the run state, phase, last outcome and notice, and Start, Pause, Resume, Stop and Run once,
  enabled only in the run states that allow them (`available_actions`); Stop both stops every arm not already stopped;
  a log keeps the Jetsons' last eight answers. The 3D view draws each arm's meshes from the planner's own MuJoCo model,
  posed by the joints its Jetson reports, rather than adding a URDF loader as a dependency. Rehearsed by driving the
  console's buttons against `two-arm-handover`'s two simulated arms: start, run once, pause, Stop both.
- **One perception process per camera.** `perception --arms left right` checks both arms' flags (`check_arms`:
  each arm once, no shared camera, calibration or port) and spawns one worker per camera (`perception/workers.py`),
  each with its own CPU budget, cores and link; `--left.*` / `--right.*` override the top-level camera flags, and
  each line printed says which arm's camera printed it. A worker hands the parent its newest overlaid frame (a JPEG at
  most 960 px wide) and status ten times a second through a one-slot queue (`NewestOnly`), for the browser UI. One
  camera still runs in the process as before (`serve_camera`). `perception --port` now defaults to the arm's port,
  matching `hand-handover --side`. A `kill` of the parent stops the workers instead of orphaning them. Rehearsed on
  this Mac with two 1080p30 streams against `two-arm-handover`'s two simulated arms: 14-16 frames a second per
  camera, 121-123 ms frame age at send, each worker 1.0-1.3 cores plus 0.25-0.4 for its ffmpeg.
- **CPU perception that shares the PC between two cameras.** `perception/yolo_openvino.py` runs the bundled OpenVINO
  export itself (letterbox, best class must be person, `cv2.dnn.NMSBoxes` at ultralytics' IoU 0.7) with a fixed
  `INFERENCE_NUM_THREADS` and the `LATENCY` hint, so neither ultralytics nor torch is imported; its boxes match
  ultralytics' on `bus.jpg` (IoU > 0.9). `perception/cpu_budget.py` gives each camera (cores - 2) / cameras threads
  (`--cpu.threads-per-camera`), caps the BLAS pools, runs OpenCV sequentially and, on Linux, pins the process and its
  ffmpeg to their own cores (`--cpu.pin-cores`); ffmpeg decodes with 2 threads. MediaPipe gets frames at most 960 px
  wide, its normalised landmarks scaled back to the full frame. Measured on a 1080p frame, Apple M5 Max (18 cores),
  two cameras at once: 16.7 ms a frame each (ultralytics: 24.4 ms), 307 MB (607 MB), 0.4 s start-up (1.4 s).
- **Two arms, each handing over on its own.** `hand-handover --side left|right`: every position flag is given for
  the right arm and the left mirrors it about its x-z plane (`for_side`: pick and look bearings, grip yaws, the
  handover zone, the scripted gifts and hand), and the default link port is the side's (11480 left, 11481 right).
  Both pick from their outer side, at -70 deg (right) and +70 deg (left), away from the Jetson between them; straight
  out (+90) would put the left arm's joint 1 past this rig's +85 deg limit. `runner.py two-arm-handover`
  (`tasks/two_arm_handover.py`) spawns one `hand-handover` process per arm, so neither arm's control thread waits on
  the other's GIL and one arm's fault stops only that arm; each line printed says which arm printed it. On real arms
  it waits until both arms are still at their look poses, asks Enter once and starts both over the link; a `kill`
  of the launcher is passed on to both arms, and its exit code is the worse arm's.
- **Run control from outside the task, and link protocol 2.** `link/run_control.py`'s `RunControl` (stopped,
  running, paused, run once) is checked before every row `play_together` and `ramp_to` send (`checkpoint=`), at every
  wait for perception and every follow tick. Pause holds the arm on its last row and the schedule resumes where it
  was; stop raises `RunStopped`, and `HandHandover.run` brings the arm back to its waiting pose with the gripper as
  it was (a closed gripper raises a notice to take the gift out) and waits for Start. The Jetson serves a new
  `command` method (`CommandInbox`: valid, same protocol, newer sequence, possible in this state) and reports
  `side`, `run_state`, `last_outcome` and `notice` in every state; the PC sends commands with `JetsonLink.command`.
  `hand-handover --start-from auto|enter|ui` decides what starts the first handover (on real arms: Enter or the UI).
  The phase now goes to `idle` once the follow ends, so the PC stops looking for the hand while the arm places the
  gift and backs away.
- **hand-handover follows the hand high and lowers the gift only once the hand is still.** The demo's gift is now an
  8 x 8 x 7 cm box (`GIFT_SIZE_METRES`; `gift-handover` keeps its own). Held 3 cm above a palm, a box that size hides
  most of the palm from the wrist camera, which sits on the gripper's side and looks back across it. The arm now
  follows with the gift's bottom `--follow-gap-metres` (0.10) above the palm, in a narrower, higher zone (x 0.26-0.32,
  z 0.09-0.18: a level grip reaches z 0.20 only up to x 0.28). When the palm has been still for 5 s
  (`--follow.still-seconds-to-place`, was `still-seconds-to-release`; `FollowStatus.RELEASE` is now `PLACE`) the
  arm lowers the gift straight down onto the mean palm position of that window at `--place-speed` (0.05 m/s peak),
  opens at `--hand-hover-clearance` above it, and retreats. It does not lower when the palm's distance was only
  guessed from an average width (`no_palm_depth`), when the palm moved more than
  `--place-max-palm-spread-metres` (`hand_moved`), or when the descent cannot be planned (`unreachable_palm`); the
  gift goes back. A palm too high to place on (above the zone's top less the gift and the clearance, z 0.122 m) is
  not followed.
- **The perception service has one preview window for the whole hand handover, and processes 15 frames a second.**
  `perception --preview` used to show the person trigger's window, which ran the person detector on every frame
  even while the arm looked for or followed the hand, and drew nothing for the gifts or the hand. The service now
  owns a single window (`perception/preview.py`) and draws each processed frame with what its phase found: person
  boxes and the ROI, the pick region and the gifts (nearest marked), or the hand's landmarks and palm with its
  flatness, stillness and how its distance was found. The person detector runs only in the person phases. The
  trigger reports its boxes through `detect_people` (`PersonDetection`), and the service keeps them in `overlay`.
  New `--process-hz` (default 15) skips the camera's other frames: on this Mac against a 30 fps 1920x1080 stream
  the service held 15-16 frames a second with frames 112 ms old at send (100 ms of it the given camera latency).
- **`docs/CONTRACT.md` goes to 1.8.0** to cover the changes below: the calibration file's `lens_model`,
  `import-rig-calibration`, `hand-handover --calibration` / `--skip-person-wait`, `--camera-source usb-serial:...`
  and the person detector's new defaults.
- **The perception service runs YOLOv8n as an INT8 OpenVINO model** (`perception/models/yolov8n_int8_openvino_model`,
  the default `--yolo-model`, resolved next to the service so any working directory finds it; needs `openvino`). The
  PyTorch weights ran in float32 on 8 cores, competing with the camera's 1080p H.264 decode, and the live service
  managed 4-6 frames a second. On 28 frames from the right wrist camera the INT8 export takes 16 ms a frame on 4 cores
  against 30 ms on 8, and scores every frame with a person the same or higher (mean +0.013); both pass 21 of 22 at
  0.85. `--yolo-model yolov8n.pt` goes back to PyTorch.
- **The service's status line reports the person answers and the frames' age** (`person in N/M`, `frame age at send`
  median and max), which the Jetson's 0.3 s staleness limit is judged against.
- **The PC perception service is stricter about a person, and its preview always runs the detector.**
  `--yolo-confidence` now defaults to 0.85 (was 0.5) and `--min-person-height-fraction` to 0.60 (was 0.35). On 28
  frames of a person standing in front of the right wrist camera, YOLOv8n gave 0.77-0.91 with the box 57-62 % of the
  frame, so a person close enough passes with little margin: lower either flag if the arm does not trigger. The
  preview used to show detections only in the person phases, so a run with `--skip-person-wait` showed a bare camera
  image and looked as if nothing was detected; it now draws the boxes in every phase, labelled with the phase.

### Fixed
- **A restarted perception service was refused by a running Jetson.** Its message numbers started from 0 again, below
  the last one the Jetson held, so every message was refused as not newer. Numbers now start from the wall clock in ms.
- **The perception preview stayed open with no Jetson running.** The service now processes frames and shows the preview
  only while the Jetson answers (`JETSON_SILENCE_SECONDS`, 2 s); when it goes silent the window closes, and it opens
  again when the Jetson returns.
- **`hand-handover` waited with its camera facing the floor, and the rig calibration's frame was wrong.** The waiting
  tilt was 0 (it is only set by `scene_2`'s layout), and it is now derived: `--calibration wrist_camera.yml` makes the
  arm wait with its wrist bent back just far enough that the camera's optical axis is level (`level_camera_wrist_tilt`,
  on the arm's own kinematics: 62.5 deg for the right camera, 48.5 deg for the left), and the arm goes there at startup,
  before the Enter prompt, on hardware too. `--perception pc` requires the file; `--task.park-wrist-tilt-deg` still
  overrides. Getting there exposed a mistake in `import-rig-calibration` below: it used the rig's flange frame as the
  tool frame, which put the camera at the gripper's side looking along the wrist's pitch axis (no tilt could level it).
  The rig's flange is rolled 90 deg about the approach axis from the tool frame (`RIG_FLANGE_ROLL_DEGREES`, inferred:
  it puts the camera 8 cm above the gripper and looking 62 deg down at the look pose, as the real camera does); the
  converter now applies it. Confirm on the arm before trusting positions from it.

### Added
- **A live preview with confidence scores, and `--skip-person-wait`.** `perception --preview` draws each person box
  with the detector's confidence (green counted, orange not) and, outside the person phases, shows the raw frame
  labelled with the phase. `hand-handover --skip-person-wait` goes to the observe pose at once, for rehearsals: the
  person is still required later, when the arm holds the gift. Exercised on one PC (simulated arm, real camera).
- **USB cameras by serial, and H.264 cameras** (`perception/person_trigger.py`). The Trinet wrist cameras deliver
  1920x1080 only as H.264 (their MJPEG mode returns no frames), which OpenCV's V4L2 reader cannot decode, so a
  `/dev/...` source is now read through ffmpeg at the calibrated size, asking for H.264 when the device offers it.
  `--camera-source usb-serial:<serial>` finds the camera's `/dev/v4l/by-id` path, which follows it to whichever USB
  port it is plugged into (`/dev/videoN` and `by-path` do not). Measured: the left Trinet, 1920x1080 at 23 fps.
- **Fisheye wrist cameras and `import-rig-calibration`** (`perception/camera_model.py`, `calibration/from_rig.py`).
  The real wrist cameras are fisheye lenses (1920x1080, focal ~590 px), which the pinhole model cannot describe:
  `WristCameraCalibration` gains `lens_model` (``pinhole`` by default, so existing files load; ``fisheye`` takes
  exactly 4 coefficients) and `WristCamera` unprojects and projects with `cv2.fisheye`. `import-rig-calibration`
  builds `wrist_camera.yml` from the rig's `rig.json` (intrinsics and the camera's pose on the flange, validated on
  a wall board to 3-4 mm) instead of running `calibrate-intrinsics` and `calibrate-hand-eye`: the pose is rolled 90 deg about
  the approach axis into the tool frame and moved to `grasp_site` (14.7 cm ahead of `tcp_site`); see Fixed above for why
  the roll. The rig file has no latency, so `--latency-seconds` is required. The converted cameras are 59-72 deg off
  the approach axis. The MediaPipe and YOLO detectors still see the
  raw fisheye image. Tested with a synthetic fisheye camera and the offset arithmetic; not run with a real arm.
- **Wrist camera calibration** (`calibration/`, `tasks/calibration_moves.py`). One ChArUco board for everything
  (the plan said a chessboard for the intrinsics; ChArUco also works with the board partly out of view).
  `print-board` writes it; `calibrate-intrinsics` keeps views where the board is somewhere new and runs
  `calibrateCamera`, writing a new intrinsics file (`CameraIntrinsics`). Hand-eye spans both machines: on the Jetson
  `calibration-moves` steps the arm through ~20 poses aimed at the board (three tilts, three bearings, three rolls;
  unreachable or out-of-limit ones dropped, each move planned and checked), holding at each, while on the PC
  `calibrate-hand-eye` reads the joints over the existing link, keeps the frames taken while the arm was still, and
  solves the camera's pose in the tool frame (`calibrateHandEye`, Park). It then measures the latency from all the
  frames: the lag that makes the fixed board stand stillest, which only the moves' changes of speed can reveal. It
  writes `wrist_camera.yml`. `ik-benchmark` times one warm-started follow step (this Mac: p99 0.08 ms of a 20 ms tick;
  not yet run on the Jetson). Tested on synthetic renders of the board: pose within 2 mm, focal length within 1 %,
  camera mount within 3 mm, latency within 20 ms through the PC collector against a moving fake arm. Not run with a
  real camera or arm.
- **The PC's perception service, `perception`** (`perception/perception_service.py`). For each wrist camera frame it
  reads the task's phase from the Jetson and runs only what that phase needs: the person detector in the region of
  interest, the gift finder, or the hand tracker. Every position uses the arm's pose when the frame was taken (arrival
  time minus the calibrated latency, on the Jetson's clock, joints interpolated, forward kinematics on the same model);
  a frame with no arm reading at its time is dropped. `--save-gift-reference` photographs the empty table from the
  observe pose for the gift finder. `CameraPersonTrigger` now keeps each frame together with its arrival time
  (`next_stamped_frame`) and can judge one frame (`person_in_frame`); `JetsonLink` counts accepted and refused
  messages for the service's status line. Tested frame by frame with synthetic images and a fake link, and over a real
  localhost link against `hand-handover --hardware.sim-robots --perception pc` (person phase only: 10 messages/s
  accepted, none refused). Not run with a real camera, a real hand or a real arm.
- **The hand handover task, `hand-handover`** (`tasks/hand_handover.py`, one arm). The Jetson's side: a state machine
  that waits for a person in the region of interest, picks the nearest reachable gift (planned online, joint limits
  checked before it plays), carries it back, re-checks the person, finds the open hand after a 10 cm sideways sweep
  (so the PC can triangulate it), follows it with `HandFollower` and releases once it has been still. A person who
  leaves, a hand that never appears or is lost mid-follow all end with the gift put back where it was picked. The
  handover zone defaults to where the YAM can hold a gift level (x 0.26-0.36 m, z 0.09-0.16 m, measured on the model)
  and an unreachable zone is refused at startup. Perception comes from `--perception scripted`
  (`link/scripted_perception.py`, a stand-in for the PC over a real localhost link; refused on a real arm) or `pc`
  (the perception service, not written yet). Tested on a fake arm through every ending; the full simulated run
  delivers. Not run on a real arm.

### Changed
- **The person detector runs in its own process** (`perception/person_trigger_process.py`). `gift-handover
  --trigger camera` used to read frames and run YOLO in the arm's process, where they shared one GIL with
  `MotorChainRobot`'s 1 kHz control thread; on the Jetson that made motors fail to enable. `PersonTriggerProcess`
  spawns a child that builds the same `CameraPersonTrigger` and serves `wait` / `wait_clear` over a pipe, so the arm's
  process only waits on that pipe. A failure to start, an exception or a crash in the child is raised in the parent
  as `DetectorProcessError`, never a hang. `CameraPersonTrigger.wait` and `wait_clear` take a `should_stop`
  callable, so closing stops a wait in progress, even on a silent camera. ultralytics and torch are now imported
  only in the child. Same flags, same behaviour; `tests/test_person_trigger_process.py` covers it with fake triggers.
- **One set of flags for every scenario** (`tasks/common_args.py`). `gift-handover`, `dual-gift-handover`, `dance` and
  `cooperative-lift` now inherit `CommonArgs`: `--scene`, `--arm-type`, `--gripper`, `--dry-run`, `--viewer`, `--video`,
  `--planner.*`, `--control.*`, `--checks.*` and `--hardware.*`, with the same names, types and defaults everywhere (the
  dance's faster joint-speed limit is the one documented exception). The single arm was the outlier, and this is a **breaking
  change to its command line**:
  - **The simulation is the default** for every scenario. The single arm used to drive a real arm unless you passed
    `--physics`, `--sim` or `--dry-run`; it now simulates, and a real arm needs `--hardware.enabled`.
  - **Removed, with no aliases**: `--physics` (it is the default), `--sim` (now `--hardware.enabled --hardware.sim-robots`),
    `--channel` (now `--hardware.channels`), `--person-arrives-seconds` (now `--person-arrival-seconds`, as in the dual
    handover).
  - `--hardware.channels` takes one CAN channel per arm, left arm first; its default is the scenario's own (`can0` for one arm,
    `can0 can1` for two), and a wrong count is refused up front (`resolve_channels`).
  - `--trigger` now defaults to `now` for the single arm, as in the dual handover. On a real arm every scenario waits for Enter
    before it moves, and `--trigger now` does exactly **one** handover. (On a real arm it used to repeat every five seconds
    until interrupted, found while rehearsing this change.)
  - Combinations that would be silently ignored or that mix modes are refused (`check_flag_combinations`): `--viewer` or
    `--video` with `--hardware.enabled`, and `--hardware.sim-robots` or `--hardware.channels` without it.
  - The convention is recorded in `CLAUDE.md`. The README's commands were checked to parse when this changed.

### Fixed
- **`--barrier-timeout-seconds` did nothing on real arms** (`run_on_hardware` in `core/dual_hardware.py`). The
  cooperative lift passed it to the simulation only; on hardware the grip barrier always used `GripBarrier`'s built-in
  5 s, so a longer wait for slow grippers could not be set. `run_on_hardware` now takes `barrier_timeout_seconds`, and
  grip confirmation without it (or without `barrier_row`) is refused with a `ValueError`, so a default can never stand
  in for the flag again.
- **The single arm's real-arm path had no stall guard, and its way out dropped the gift** (`_run_on_robot` in
  `tasks/gift_handover.py`). It streamed the plan with no lag check, and on Ctrl-C or an error ramped back to the look
  pose with the gripper commanded open (dropping a carried gift, on a move that is not collision-checked) before the
  descent. It now runs through the two-arm layer: `open_robots` (descent to home on every way out, the gripper left as
  it is, `kill` handled like Ctrl-C) and `play_together` with the stall guard (`--hardware.stall-*`). A stall exits 1,
  as in the other scenarios. `core/execution.play` had no other user and is gone.
- **A real arm could be driven past joint 1's stop, and mirrored plans skipped the joint checks**
  (`core/joint_limits.py`, `check_plan_joint_limits` in `tasks/common_args.py`). The planner checked only the arm it
  solved for; arm B, the lone `scene_2` arm and the lift's re-solved arm B are sign-flipped copies that nothing
  re-checked, and a flip keeps only a symmetric range symmetric. Every scenario now checks every trajectory about to run
  against the model's limits and `--planner.max-joint-speed`, and with `--hardware.enabled` against the rig's joint-1
  range, `--hardware.joint1-range-deg` (default `-150 85`, from the re-zero in the hardware notes; the driver clips only
  to the model's `+180`). This refuses the two-arm handover's default layout on the real arms: arm B's pick is at
  joint 1 = +90 degrees. `--task.pick-bearing-deg -80` passes. A simulation whose plan the real arms would refuse
  prints a `note:` and still runs.
- **`--gopro` crashed before the stream started** (`perception/gopro.py`). The clean-code pass renamed
  `GoProStream`'s `_res`/`_fov` to `_resolution_code`/`_lens_code` but left the start request reading the old names, so
  `start()` raised `AttributeError`. `tests/test_gopro.py` now drives start, retry and stop against a fake HTTP API.
- **The snapshot camera source polled without a limit** (`perception/person_trigger.py`). The reader thread fetched and
  decoded JPEGs as fast as it could, holding the GIL, in the same process as the arm's control thread: on the Jetson a
  different motor failed to enable on each start (`fail to communicate with the motor N`). It now polls at most ten times
  a second.

### Added
- **Tracking the person's open hand from the wrist camera** (`perception/hand_tracker.py`). Groundwork for the hand
  handover, not yet used by a task. MediaPipe's hand landmarker (`MediaPipeHands`, current tasks API, model file
  `hand_landmarker.task`) gives 21 landmarks; the rest is geometry: fingers straight in the image means open, and the
  palm's depth comes from triangulating its five palm landmarks from two camera positions at least 6 cm apart, which
  also measures this person's palm width (accepted only if the rays meet within 1 cm and the width is 6-11 cm). After
  that one frame is enough (distance from apparent palm width); before it an 8 cm palm is assumed and the sighting
  says so. A triangulated palm tipped more than 35 degrees is not flat. The stillness timer runs while the palm stays
  within 1.5 cm. Tested on synthetic hands (2-view position within 3 mm, width within 2 mm); the adapter was only
  smoke-tested on blank frames, not on real hands. MediaPipe 0.10.35 pulls in `opencv-contrib-python`; pin it to the
  repo's OpenCV (4.11.0.86) so the two copies of `cv2` agree.
- **Finding the gifts from the wrist camera** (`perception/gift_finder.py`). Groundwork for the hand handover, not yet
  used by a task. No trained detector: a gift is whatever differs (CIE Lab) from a photo of the empty table taken from
  the same observe pose, inside the pick region. With one camera every gift is taken to be `gift_height` tall; its
  outline is projected onto both the top-face plane and the table, and the overlap of the two is the footprint, which
  cancels the bias of the visible side faces (a box 34 degrees off the camera's axis: 0.2 mm, against ~1-2 cm from one
  plane). Gifts come back nearest to the arm base first, with their yaw and size. Outlines cut by the image edge, too
  small or too large are ignored; touching gifts merge, so keep them apart. Tested on synthetic images projected
  through the camera model; not yet on real footage.
- **Following a hand, one control tick at a time** (`core/hand_follow.py`). Groundwork for the hand handover, not yet
  used by a task. `HandFollower.step` takes the newest hand target (or none) and returns the next joint command: it
  clamps the target into a handover-zone box, low-pass filters it, caps the tool's speed (0.12 m/s), solves one
  warm-started IK step keeping the gift level, and refuses a step past the joint limits (the rig's) or the joint speed
  limit. Without a fresh target it holds, and after 3 s reports LOST; it reports RELEASE once the hand has been still
  for 5 s with the gift above it. No I/O, so every rule is tested tick by tick on the real model. One warm-started IK
  step took 0.06 ms median (0.23 ms worst) on a Mac following a 5 cm circle at 0.1 m/s; not yet timed on the Jetson.
- **The PC <-> Jetson link and the wrist camera's geometry** (`link/`, `perception/camera_model.py`,
  `contracts.py`). Groundwork for the hand handover, not yet used by a task. `link/protocol.py` defines versioned
  pydantic messages; the Jetson serves `portal` (`link/arm_server.py`: arm state out, perception in, refusing
  invalid, wrong-version, future-dated or out-of-order messages); the PC (`link/perception_client.py`) polls the arm
  state into a short history, estimates the clock offset from its fastest round trips, and sends only its newest
  frame. All times are on the Jetson's clock, so the Jetson judges freshness itself. `perception/camera_model.py`
  turns pixels into rays in the arm base frame (intrinsics, distortion, the camera's pose on the tool), intersects
  rays with the table plane, triangulates rays from two camera positions, and validates the calibration file.
  `contracts.py` prints the schemas and validates a calibration file. Contract 1.4.0.
- **A person region of interest for `gift-handover`, `--roi`** (`perception/roi.py`). The camera trigger counted a
  person anywhere in the frame, so someone walking past behind the table could start a handover. `--roi` takes a
  rectangle or polygon in fractions of the image; a person counts when their box's bottom centre is inside and at least
  `--roi-min-overlap` (0.5) of the box is. YOLO still runs on the whole frame. `--preview` outlines the region. A
  malformed region, or `--roi` without a camera trigger, is refused before anything starts. First step of the hand
  handover plan (person in ROI → pick the nearest gift → follow the hand → place it on the palm).
- **`--yolo-device` for `gift-handover`** (`perception/person_trigger.py`). YOLO ran on the CPU, which on a Jetson can
  starve the arm's 1 kHz control thread: a motor then reports `loss communication` and the control thread dies. `0`
  runs it on the GPU; the default stays `cpu`. A GPU request is refused at startup when PyTorch has no CUDA, instead of
  silently running on the CPU.
- **The single arm waits with its wrist bent back, and straightens it when a person is detected** (`gift-handover`,
  `scene_2`; `look_wrist_tilt_deg` in `tasks/layouts.py`, `park_wrist_tilt_deg` in `TaskConfig`). The real wrist camera
  looks down at the grasp site, about 60 degrees below the gripper's approach axis, so at the look pose it saw the
  gripper's own fingertips, not the person standing ahead. While waiting, the arm now bends the wrist pitch joint
  (joint 4) back by 60 degrees, which levels the camera. On a detection it first straightens the wrist back to the look
  pose over 1.5 s, then plays the planned trajectory, which is **unchanged**; after the handover it tips the wrist back
  up. Tipping the gripper up around the fingertips instead, which is how the look pose is specified, is unreachable
  past about 45 degrees, because it swings the wrist down into the table. The simulation starts from the waiting pose
  and straightens the wrist too (`with_waiting_pose`), so the viewer and the plan check cover it. The simulated wrist
  camera looks along the approach axis, so `--trigger sim` does not see the person from the tilted pose: use
  `--trigger now` to check it.
- **`--camera-source` accepts a snapshot URL, and a `/dev/` path** (`perception/person_trigger.py`). An `http(s)://` URL
  containing `.jpg` is polled for one JPEG at a time, which is how the rig's camera page serves its live view
  (`/snapshot/cam_wrist_right.jpg`), so the person trigger can read a camera that another process already holds open.
  A `/dev/...` path is opened with the V4L2 backend; it used to go through OpenCV's FFMPEG backend, which cannot open a
  local device by name.
- **A second scene, `scene_2`, and `--scene scene_1|scene_2` on every scenario** (`tasks/layouts.py`,
  `core/scene.py`). The current layout is `scene_1`, unchanged: its plans and its physics results are bit-for-bit the
  same as before (checked against a baseline of all four scenarios). In `scene_2` the arms stand on the table's *front*
  edge, 66 cm apart (`y = +-0.33`), with a chair in front of the table; the YAM only, in simulation, for now.
  - **World**: x = 0 is the table's front edge, +X points toward the chair and the person, z = 0 the table top. Each base's
    front face is flush with the edge, so every joint-1 axis sits half a base depth behind it: `base_x = -0.035`, read from
    the base mesh in the arm's own XML (`yam_base_front_extent`), not typed in.
  - **Chair** (`ChairConfig`): a 50 x 50 cm seat 12 cm from the table edge (x 0.12 to 0.62), top at z = 0.05 above the table
    top. The chair is smooth and sleek, with **side walls** modelled as a triangular plate along each side edge of the seat
    (`ChairConfig.side_wall_height`): no height at the front edge, rising straight to 20 cm (the backrest's height) at the back,
    3 cm thick. The backrest itself is not modelled: no trajectory goes near it. The gifts rest on the seat; the person
    stands at x = 0.75, a little behind the chair. The walls are convex meshes in the contact checks like the seat, and a test
    pushes the tool into one and requires it to be caught. The existing trajectories do not touch them.
  - **Chair collision checks**: `ContactMonitor` gains `arm_chair` and `finger_chair` (present only when the scene has a
    chair), enforced in `check_plan` and in every physics step like the table. A test pushes the tool into the seat and
    requires it to be caught.
  - **Gifts**: one 4 x 4 x 6 cm cube per arm at world `(0.30, +-0.10)` on the seat, picked with the gripper straight down.
    The cooperative lift's packet is at `(0.20, 0)`.
  - **Drops** are in *each arm's own frame*: azimuth 0 from +X, **0.58 m out and 0.20 m up** (`(-0.035 + 0.58, +-0.33, 0.20)` in
    the world, about 20 cm in front of the person), with the gripper **tipped forward 45 degrees**, then release. The person
    catches it in real life, so the simulation judges delivery where the gift was *let go*
    (`SceneConfig.person_catches_gift`, `summarize`'s `gift_release_error_m`), not where it ends up (it falls to the seat, or
    past it beside the seat for the outer drop).
  - **The cooperative lift hoists the packet and holds it** instead of setting it down on the chair
    (`SceneLayout.packet_hoist_z`, `packet_hold_seconds`; `TaskConfig.release_at_top` and `hold_seconds`; off in `scene_1`). Both
    arms lift it straight up as high as they can reach, 0.20 m in the arm base frame (15 cm above the seat), hold it 10 s, open
    the grippers (someone collects it), and return to the look pose; the exit path then does the safe descent and cuts the
    torque. The report checks the packet moved less than 20 mm while held (it moved 6 mm). 0.20 m is the ceiling of a rigid
    packet with the jaws along X: IK fails from 0.205 m. Tipping the grippers sideways would reach 0.29 to 0.34 m, but only if the
    two arms tip in opposite senses, which a rigid packet does not allow.
  - **The gift is carried back to the look pose, then extended to the drop** (`TaskConfig.carry_via_park`, off by default so
    `scene_1` plans are unchanged; on in `scene_2`). Waypoints: grasp, lift, `carry_to_park` (joint space, to the look pose),
    `extend_to_drop` (joint space, to the straight-down drop pose), release, `park_return`. There is no straight carry at a
    fixed height any more, which was the first thing to fail when the drop moved out.
  - **Reach**: "reach out" meant the *drop* (the hand-off to the person). With the gripper straight down the arm reaches 0.20 m high
    out to 0.30 m from the base, 0.18 m at 0.35 m, 0.16 m at 0.40 m, 0.12 m at 0.45 m (measured). The limit is geometry, not a joint limit:
    the wrist must sit above the fingertips, which costs about 0.3 m of the arm's 0.79 m reach. Joint 4 touches its -97 degree limit
    at the extreme, but relaxing it by 30 degrees gains at most 2 cm, and joints 2 and 3 gain nothing. With the new carry the drop plans
    out to 0.42 m at 0.14 m up, 0.44 m at 0.12 m and 0.46 m at 0.10 m, and not past that. Straight down was then relaxed
    for the drop (`SceneLayout.drop_tilt_deg`): tipped 30 degrees it plans out to 0.55 m at 0.20 m up, tipped 45 degrees out to
    0.60 m, and 0.65 m does not plan; it is at 0.58 m / 0.20 m with 45 degrees. The cooperative lift's drop can go out to about 0.36 m
    before the arms exceed the joint-speed limit, so it is at 0.34 m. Other numbers in `scene_2_layout` that differ from the task
    defaults: the approach above the gift is 5 cm (was 10) and the lift height 0.14 m.
  - **The look pose stays 0.27 m above the table top** in both scenes. `park_z` is measured from the gift surface, which is
    the seat in `scene_2`, so `task_for_scene` subtracts the seat height. Without it the look pose sat at 0.32 m and the
    dance tracked about 10% worse (tool-tip error 9.2 mm RMS, 53.7 mm peak, against 8.4 and 47.9 in `scene_1`); with it the
    two match.
  - **The single-arm handover in `scene_2` is the right arm of the dual handover**: the lone arm stands at `y = -0.33`
    (`SceneLayout.single_arm_y`), its person in front of it, and runs exactly the right arm's trajectory (the left arm's plan
    mirrored with `mirror_joint_signs`; `apply_scene` and `plan_for_scene` in `tasks/gift_handover.py`, with the mirror helpers
    moved there from the dual handover). `scene_1`'s single arm stays at the origin.
  - **Per-scene numbers live in one place**: `scene_2_layout` in `tasks/layouts.py` (gift position, drop, approach and
    transit heights, spacing, camera). `--task.*` and `--packet.*` apply to `scene_1`; `scene_2` takes its geometry from the
    layout. `--base-spacing` defaults to the scene's own (0.80 / 0.60 in `scene_1`, 0.66 in `scene_2`).
  - Results in simulation (YAM): see the run results in the commit; every scenario passes with no contact.
  - The Piper variants refuse `--scene scene_2` (no driver; scene 2 is set up for the YAM).

### Changed
- `make_simulation` (dual handover) takes the layout; the dance gains `build_simulation`; `TaskConfig` is built for a scene
  by `task_for_scene`. Existing tests that read `args.base_spacing` or called the old signature were updated.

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
  them yet. The range itself is now enforced: `--hardware.joint1-range-deg`, default `-150 85` (see Fixed). By the
  offsets the right arm's stop is near +91.7 and both lower stops are past -238, so the default holds for both arms.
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
- **`--hardware.playback-slowdown` was ignored by `gift-handover`.** The single-arm path called `play()` without a
  slowdown, so the flag was accepted and dropped; only the dual-arm path honoured it. `play()` now takes
  `playback_slowdown`, and the wrist ramps above are slowed by it too.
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
