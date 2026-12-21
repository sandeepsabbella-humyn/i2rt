# Changelog

Architectural changes to the secret santa demo, newest first. Every important change (module splits, interface
changes, behaviour changes of a task) is recorded here in the same commit as the change.

## Unreleased

### Added
- **Spoken cues** (contract 8.0.0, link protocol 4). The Jetson announces each cue when it happens, in the state the PC
  already polls (`cues_announced`, `recent_cues`), and `perception` plays them in order on the PC's speaker
  (`perception/audio_cues.py`): "Waiting for the next person" when it starts waiting; "Welcome to Secret Santa" and
  "Please hold out your hands if you want a gift" once a person has stayed `--welcome-after-seconds` (1.5 s; someone
  passing by is not welcomed), or only the welcome when their held-out hand starts the handover sooner; "Looking for a
  gift for you" as it starts; "Uh oh! Out of gifts, sorry" when no gift is found; and "Ho ho ho" as soon as the gripper
  has let go, before the arm moves back. The Jetson decides when, because only it knows when the hold, the clear-out
  and the release end. The lines are synthesised once with Piper, offline, and cached as WAV files. A count and the
  latest cues rather than events, so a missed poll loses no cue and a restarted PC replays none; a cue waits for the
  one playing to finish.
- **`runner.py level-oak` re-levels the OAK's calibration from the empty table after the OAK is tilted**
  (`calibration/oak_level.py`), so tilting it for a better view of the people does not mean a new ChArUco
  calibration. It takes the largest plane within 30 deg of the old calibration's level and refits every point
  within 3 cm of it: the stereo depth of the table bows by a few millimetres, so a 1 cm band held several planes
  about 2 deg apart equally well. On the rig the refit agrees within 0.3 deg and 4 mm between RANSAC seeds,
  where the 1 cm fit alone spread over 17-26 deg.

### Changed
- **The OAK service runs YOLO and the pose detector only while an arm needs to know who is at it** (waiting for or
  checking a person). Each perception process says so whenever it polls; while no arm does (searching for gifts,
  carrying one, looking for the receiver's palm) only the hand landmarker runs. Measured at 30 frames/s, the service
  then takes about 0.8 of a CPU thread instead of 2.4, and frames are about 105 ms old when processed instead of 150.
  An arm whose perception has not polled for 1 s does not count, so one arm runs palms only without the other; with no
  arm polling (the preview on its own) people are still found. Counting a silent arm as needing people kept YOLO on
  for a one-arm run, at 11 frames/s, and the palm's OAK view was about 0.2 s old when published: too little margin
  under the Jetson's 0.3 s limit on a hand message.
- **The OAK service pairs colour and depth on the camera and always processes the newest pair, stamped with its capture
  time** (`perception/oak_service.py`). It read each queue's oldest frame, each queue on its own, and stamped the frame
  with its arrival, so a preview a second behind still looked fresh to `perception`. On the rig the OAK was on USB 2,
  which carries its 1280x720 colour and depth at about 8 frames/s: at 30 frames/s they queued on the camera and arrived
  about a second late. The service now streams 7 frames/s on USB 2 (0.16 s from capture to arrival, measured) and warns,
  and 30 on USB 3.
- **The OAK decides who is at each arm, for both arms from one image, instead of the wrist camera's person box being
  60% of the frame tall** (`runner.py oak`, `perception/oak_service.py`, `perception/oak_geometry.py`,
  `perception/oak_link.py`). The box height mixes up distance with posture and framing; the OAK's depth says where a
  person is. One process owns the OAK, since only one can open it: YOLO finds people on its colour image, each is
  placed by depth, assigned to the arm on the half of the image their head is in and counted within 1.45 m of its
  base; a wrist that MediaPipe's pose finds and the OAK's depth puts at least 0.20 m above the table and 0.40 m nearer
  the arm than the person's body, for 0.3 s, is a hand held out, and the hand landmarker gives each arm's palm for `--delivery near-hand`.
  Each arm's `perception` polls it (`--oak.service`, `--oak.arm`) and no longer opens the OAK. On the rig the service
  runs at about 29 frames/s; a person seated behind the far edge measured 1.6 m. An empty-scene depth zone was tried
  first and dropped: YOLO already tells people from the other robots at the table (contract 6.0.0). In a recorded
  session with two people seated at the table the whole time, YOLO's 0.85 threshold found both in 108 of 481 frames and
  0.4 in 478, with no other box; and the box's centre put a person reaching sideways at the other arm, so the head's
  column decides the half, and the person nearest the middle moves to an arm that has nobody when the other has two.
  The wrist camera's held-out rule, the wrist's forward reach as MediaPipe estimates it, was tried on the OAK first and
  dropped: in two labelled sessions a seated person's hands on the table, crossed arms and hands in the lap reached
  0.4-0.6 of the arm's length and read as held out in 63 frames, where the wrist's height read none of them as held out
  and still caught all six held-out hands (0.26-0.30 m up, median, against at most 0.09 m in 90% of the others). Height
  alone failed standing: crossed arms and a phone at the chest were 0.38-0.48 m up, as high as a held-out hand, but
  within 0.02 m of the body, where a hand reached toward the arm was 0.46-0.59 m ahead of it (median). The 0.40 m
  keeps out a hand raised to touch the chest, which comes 0.31-0.38 m ahead and, seen from the OAK, matches a held-out
  hand in height, hand shape and duration.
- **The OAK's palm pixel is undistorted with the camera's factory lens model before it is back-projected.** Its colour
  output is not undistorted, and the 108 deg lens bends a hand 0.5-0.85 m out by 14-20 mm. The perception service also
  opens the wrist camera before starting the OAK, and exits with one line when the wrist camera is missing instead of
  dumping core.
- **A hand counts as held out from 0.30 of the arm's length in front of the shoulder instead of 0.4**
  (`--hand-pose.min-forward-reach-fraction`): on the hardware the person had to reach further than is natural before
  the arm started.
- **The gift finder finds what differs from a photo of the empty table, as the hand-handover branch does, instead of
  edge-enclosed areas.** On the hardware the edge finder answered no gifts at the camera-down observe pose. The PC
  takes the photo with `--save-gift-reference` (at the observe pose, answering "no gifts") and reads it with
  `--gift-reference`; a frame from a camera more than 3 mm from where it was taken is refused. Both the photo and the
  search wait until the camera has stayed within 1 mm for 0.5 s: the first photo, taken 0.5 s after the search began,
  caught the arm 10.5 mm from where it settles, and every later frame was refused. The changed areas are
  projected to footprints as before, inside the same search square. `--gifts.min-rectangularity` and
  `--gifts.edge-gap-pixels` are gone; touching gifts now merge into one area (contract 5.0.0).
- **`hand-handover --delivery near-hand` lets go at the reachable point nearest above the receiver's palm**, seen by a
  mounted OAK-D stereo camera on the PC (`perception --oak.extrinsics`, `perception/oak_hands.py`): MediaPipe on its
  colour image, the palm's depth from its aligned stereo depth, kept only for a palm ahead of this arm, held above the
  table and nearer this arm's base than the other's. The wrist camera cannot see the hand past the gift in the jaws,
  and the fixed drop spot ignores where the person is. The arm tries jaw tilts from straight down to level and bisects
  the reach along the palm's bearing for each; on the model, a palm 0.85 m out is reached within 0.10 m (level jaws)
  where straight down stops 0.44 m short. Reach and release are joint-space moves: near the edge of reach a straight
  line needed more than the joint speed limit. No palm in time, or none reachable nearer than the drop spot, falls back
  to the fixed drop. The OAK's pose comes from the new `calibrate-oak` (`calibration/oak_pose.py`): a ChArUco board
  seen by the wrist camera, placed by the arm's forward kinematics, and by the OAK at once (contract 4.1.0).
  The OAK is reopened when it drops off USB, and `--preview` adds an OAK window showing the hand sent to the arm
  (green) and those ignored (red). First hardware run: palm at (0.33, 0.13, 0.09), released straight above it.
- **The gift finder searches a square centred on the tool centre instead of the image less fixed margins.** At the
  camera-down observe pose the tool centre's spot on the table is about the image's centre; the square around it
  reaches the image's nearest edge (the top and bottom) and no further, so it is as tall as the image but only as wide.
  On the hardware the old rectangle (image less 20% top and bottom, 10% at the sides) missed boxes low in the image
  between the jaws and took in the room in the wide image's corners, where carpet tiles read as boxes; replayed, the
  square keeps the black box in 8 of 9 frames and drops every floor false positive. `--gifts.image-margin-fraction`
  and `--gifts.image-side-margin-fraction` are gone (contract 4.0.0).
- **`hand-handover` grasps a box at whichever of its two equivalent yaws turns the wrist least.** The PC reports a
  box's yaw in (-90, 90] degrees, so a box lying along the arm's bearing flips between about -90 and +90 from frame to
  frame; at +90 the pick needed the wrist turned ~180 degrees and IK refused it. On the hardware three of six rounds
  (a white box, a printed box and a partial powerbank, all detected) were refused this way; all six plan now.
  Tried and reverted, both on the hardware: a higher observe pose (`--observe-view-metres` 0.70, camera 0.38 m above
  the table instead of 0.26 m) took in the floor past the table's edge, whose carpet tiles read as boxes, and put a box
  on the table's edge against the dark floor, where it lost an edge; masking the gripper's jaws out of the gift
  finder made a box half behind a jaw pickable at a centre several centimetres off (the jaws closed on it) and turned
  the jaw's outline into an edge, enclosing a strip of bare table as a gift.
- **`hand-handover` drops the gift at a fixed spot instead of following the hand** (`--delivery drop`, the default).
  The wrist camera always looks at the fingertips, so once the jaws hold a gift it hides the person: on the hardware
  the post-pick person check saw nobody in any frame, and the hand search and the follow (which hovers the gift right
  above the palm) cannot see the hand either. After the pick the arm now carries the gift to `--task.drop-xyz` and
  releases it there, as `gift-handover` does; the path is planned once at startup and checked against the joint limits.
  `--delivery hand` keeps the person check, hand search and follow for a camera that can see past the gift.
  `gift_handover.drop_rotation` is shared by both.
- **The gift finder searches the whole view, with edges that hold up in shade and faces of one box joined back**
  (`perception/gift_finder.py`). On the hardware, with the camera looking straight down, a pick region half over the
  floor missed a box on its border, a white box on pale wood had no brightness edge, and a dark powerbank in the arm's
  shade had none either. Now:
  - every area enclosed by edges anywhere in view is a candidate; its centre must be clear of the fisheye's rim
    (`--gifts.image-margin-fraction` 0.20 top and bottom, new `--gifts.image-side-margin-fraction` 0.10 at the sides),
    and the pick region is optional (`--gifts.pick-region-min/max`, default none);
  - brightness edges are Canny's on the CIELAB lightness after CLAHE, with fixed thresholds (40, 80) instead of
    thresholds from the whole frame's brightness, which moved with whatever else was in view; colour edges (CIELAB a,
    b) are added for boxes that differ from the table in colour more than in brightness;
  - an area that is not a gift on its own (a side face, half a lid cut by a ridge) is joined to the neighbouring gift
    it makes the most rectangular gift with, unless that is less rectangular than the gift was; two non-gifts are never
    joined (that grew gifts out of the floor's clutter), nor two gifts (boxes touching);
  - the projection overlap is an exact convex clip instead of a 1 mm raster, an area narrower than a gift on the
    top-face plane is rejected before it, and nesting is checked against one filled image instead of every pair:
    about 70 ms a frame on the laptop, from several seconds.
- **The PC answers `find_gifts` with the gifts seen in at least half of 5 frames** (`combine_searches`), ignoring frames
  from the first 0.5 s at the observe pose; before that it sends no `gifts`. One frame's gap in an outline, or a stray
  candidate, no longer decides the pick. The preview draws the outlines the search itself found, instead of searching
  again.

### Added
- **`hand-handover`'s observe pose points the wrist camera, not the gripper, straight down** (`--calibration` given).
  The camera sits about 9 cm behind the fingertips, tilted about 58 degrees toward them, so with the gripper pointing
  down it looked only ~31 degrees below horizontal, back toward the base: most of the pick region was out of view or
  behind the jaws, and raising the gripper only slid the camera along that line of sight. Now the observe pose puts the
  camera above the pick spot, looking straight down, as low as two rules allow: the fingertips stay
  `--task.observe-height` above the table, and a square `--observe-view-metres` (0.30) wide around the spot is wholly
  in view. Its turn about the vertical is searched for one the arm reaches, and the start is refused if none does. On
  the left arm's calibration that is the camera 0.26 m above the spot. The pick's first move, to above the gift, is a
  joint-space move, since the gripper turns from that tilt to top-down. Without `--calibration` (the simulation) the
  observe pose is unchanged, and `gift-handover` keeps its own. The PC preview now draws every candidate area (orange)
  under the gifts and keeps the last gift search on screen for 5 s, since the Jetson leaves `find_gifts` at its first
  answer.
- **Gifts are found from their edges, with no photo of the empty table** (`perception/gift_finder.py`). At the observe
  pose the PC takes Canny edges in the pick region (thresholds from each frame's brightness, by Otsu), closes gaps,
  and takes **every area the edges enclose as a candidate of its own**, so boxes that touch, or a box with something
  just behind it, stay apart (a single filled outline per closed contour merged them). The table is the area that
  reaches the pick region's border; holes in an area (print) are filled and an area inside another is dropped. Each
  candidate's outline is projected onto the table, and it is a gift only if its footprint fills at least
  `--gifts.min-rectangularity` (0.85) of its smallest enclosing rectangle, a test made on the table where neither the
  fisheye nor the camera's angle bends a box's sides. Gifts are sent **nearest the gripper's tool centre** (`grasp_site`
  at the observe pose) first, and the Jetson picks the first it can reach, as before. `--gift-reference` and
  `--save-gift-reference` are gone, with the photo's lighting and same-pose constraints. The preview draws the pick
  region and numbers the gifts in pick order, and the status line adds `gifts found`. Relies on a plain table with
  nothing on it but gifts; untested on the hardware so far.
- **The PC perception service tells whether the counted person holds a hand out** (`perception/hand_pose.py`).
  MediaPipe's lite pose landmarker (`perception/models/pose_landmarker_lite.task`, Apache-2.0, 14 ms a frame on the
  laptop) runs on the tallest person YOLO counted, cropped to their box. An arm is held out when its wrist is in front
  of its shoulder, towards the camera, by at least `--hand-pose.min-forward-reach-fraction` (0.4) of the arm's length,
  using MediaPipe's metric depth estimate: a ratio, so it does not depend on the person's size or distance. On the left
  wrist camera, one person going through arms down, right out, left out and both out read 0.04-0.25 for a lowered
  arm and 0.58-0.71 for a held-out one, each arm on the correct side; only frames mid-movement fall between. The preview
  draws both arms' keypoints (green held out, red not, grey not visible enough) with each arm's reach, and the status
  line adds `hand held out in N/M`. `--hand-pose.no-enabled` turns it off. `CameraPersonTrigger.look` returns a
  `PersonView` (person present, hand held out, keypoints), and `person_in_frame` is now its first part.
- **`hand-handover` starts only for a person holding a hand out** (`--wait-for-held-out-hand`, on by default). The PC
  sends `hand_held_out` with every person answer (link protocol version 2: a version-1 PC or Jetson is refused, so
  update both), and the Jetson waits until a person is in the region *and* holds a hand out continuously for
  `--person-confirm-seconds` (0.5 s, about 15 frames), which hides the flicker of an arm mid-movement. The check for
  the person's return with the gift is still person-only. `--no-wait-for-held-out-hand` restores the old start; the
  scripted perception holds a hand out whenever its person is there (`PerceptionScript.holds_hand_out`).

### Changed
- **The perception service can drop frames** (`--camera-frame-rate`, default 30, every frame the Trinet wrist cameras
  send). They send 1080p H.264 at a fixed 30 fps whatever is asked of them, so ffmpeg's `fps` filter drops the excess
  before it is converted, piped and detected; any other reader drops it itself. At 20 the camera, YOLO and hand pose
  together took about 1.55 cores against 2.0, too little on a 12-core laptop to give up a third of the frames. Shrinking
  frames to 1280x720 in ffmpeg cost it as much CPU as it saved Python, so they stay at the calibrated 1920x1080, which
  hand keypoints want anyway. Decoding on the GPU (VAAPI) saved ffmpeg 0.3 of a core and was left out: this laptop's
  graphics drivers are not reliable.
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
- **The preview's phase label showed the last person box's text instead.** The box loop reused the label's variable.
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
