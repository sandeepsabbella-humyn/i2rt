# Running the hand handover on the real arms

Step by step, from a fresh setup to two arms handing gifts to two people, and how to drive it from the browser and
from the terminal. The [README](README.md) explains how each part works; this page is the order to do things in.
Every command runs from `examples/secret_santa/` on the machine named before it.

**The safety device is the hardware e-stop (or the arms' power switch).** The browser buttons and the terminal
commands are run controls: they go over the network and can be late or lost. Keep a hand on the switch for every run
with real arms.

## What runs where

| Machine | Runs | Talks to |
|---|---|---|
| **Jetson** (between the two arms) | `two-arm-handover`: one process per arm, each with its arm's CAN channel, IK and safety checks | the arms over CAN (`can0` left, `can1` right); the PC on TCP 11480 (left) and 11481 (right) |
| **PC** | `perception`: one process per wrist camera (YOLO, MediaPipe, positions) and the browser UI | the cameras over USB; the Jetson over Ethernet |
| **Your browser** (on the PC) | the page at `http://127.0.0.1:8080` | the PC's `perception` process |

The left arm is the one on the left when you stand behind the arms looking towards the people (+y). Each arm picks
gifts from its outer side, away from the Jetson: the right arm at -70 deg, the left at +70 deg, 30 cm from its base.

## 1. One-time setup

### Both machines

```bash
git clone <this repository's URL> i2rt && cd i2rt && git checkout secret_santa/hand-handover
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e .
cd examples/secret_santa
```

The PC and the Jetson must run the same commit: the link checks the protocol version and refuses a mismatch.

### The PC

```bash
uv pip install openvino "mediapipe==0.10.35" "opencv-contrib-python==4.11.0.86"
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

`ultralytics` is not needed: the bundled YOLOv8n INT8 model runs straight in OpenVINO. `ffmpeg` must be on the PATH
(it reads the cameras).

### The network (direct RJ45 cable)

```bash
# Jetson
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.2/24
sudo ufw allow from 192.168.50.1 to any port 11480:11481 proto tcp   # only if ufw is enabled
# PC
sudo nmcli connection add type ethernet ifname <interface> con-name robot-link ipv4.method manual ipv4.addresses 192.168.50.1/24
ping 192.168.50.2
```

### The CAN adapters (Jetson)

Pin each adapter's name to its USB serial ([docs/guides/set-persistent-can-ids.md](../../docs/guides/set-persistent-can-ids.md)),
so `can0` is always the left arm and `can1` the right. Check it before any motion: power one arm off, and its channel
stops answering.

### The left arm's joint-1 range

This rig's joint 1 was re-zeroed at "straight ahead", and every plan is refused if joint 1 leaves `-150..85` deg
(`--hardware.joint1-range-deg`). The left arm picks at +70 deg, inside it. If you measure the left arm's real range,
give it with `--left.joint1-range-deg LOW HIGH` (and `--right.joint1-range-deg` for the right).

### The wrist cameras' calibration (PC, then copy to the Jetson)

From the rig calibration (fisheye intrinsics and each camera's pose on its gripper):

```bash
python runner.py import-rig-calibration --rig-file calibration/rig_20261104/rig.json --arm left  --latency-seconds 0.1 --output wrist_camera_left.yml
python runner.py import-rig-calibration --rig-file calibration/rig_20261104/rig.json --arm right --latency-seconds 0.1 --output wrist_camera_right.yml
python contracts.py validate-calibration wrist_camera_left.yml && python contracts.py validate-calibration wrist_camera_right.yml
scp wrist_camera_left.yml wrist_camera_right.yml <user>@192.168.50.2:<repo>/examples/secret_santa/
```

0.1 s latency is a placeholder: `calibrate-hand-eye` measures it (README, "Calibrating the wrist camera"). The Jetson
needs the files too: it bends each wrist back so its camera looks level while waiting.

Find each camera's USB serial with `ls /dev/v4l/by-id/`; the commands below use `usb-serial:<serial>`, which finds the
camera wherever it is plugged in.

### The empty-table photos (one per arm, with the gifts cleared)

The gift finder compares the table with a photo of it empty. For each arm in turn, with that arm's pick area clear:

```bash
# Jetson (right arm shown; for the left: --side left, --hardware.channels can0, wrist_camera_left.yml)
python runner.py hand-handover --side right --hardware.enabled --hardware.channels can1 --perception pc \
    --calibration wrist_camera_right.yml --skip-person-wait --once --hardware.playback-slowdown 3
# PC
python runner.py perception --jetson 192.168.50.2 --arms right --camera-source usb-serial:<right serial> \
    --calibration wrist_camera_right.yml --hand-model hand_landmarker.task --save-gift-reference empty_table_right.npz
```

Press Enter on the Jetson when asked. The arm goes to its observe pose, the PC saves the photo 1 s later and exits
("done: rerun with --gift-reference ..."), and the arm finds no gift and goes back. Retake the photos whenever a
camera, the table or the light changes.

## 2. Rehearse without moving the arms

In order, stopping at the first thing that fails:

```bash
# anywhere: both arms in simulation, scripted perception (about 1 minute)
python runner.py two-arm-handover --once

# Jetson: kinematic stand-in arms (no CAN, nothing moves), real perception from the PC
python runner.py two-arm-handover --hardware.enabled --hardware.sim-robots --perception pc \
    --left.calibration wrist_camera_left.yml --right.calibration wrist_camera_right.yml
# PC: both cameras and the browser UI (the same command as the real run, section 3)
```

In the rehearsal, walk up to each camera and check that the PC reports the person (`person in N/M`) and that the
browser shows the boxes. Then hold a hand out flat and check that it is found and followed. The stand-in arms move in
the 3D view and in `sim-viewer` (section 6).

## 3. The first real run

**One arm first**, at a third of the speed. The right arm is shown; swap names and channel for the left.

```bash
# Jetson
python runner.py hand-handover --side right --hardware.enabled --hardware.channels can1 --perception pc \
    --calibration wrist_camera_right.yml --hardware.playback-slowdown 3
# PC
python runner.py perception --jetson 192.168.50.2 --arms right --ui.enabled \
    --camera-source usb-serial:<right serial> --calibration wrist_camera_right.yml \
    --gift-reference empty_table_right.npz --hand-model hand_landmarker.task --roi 0.2 0 0.8 1
```

**Then both arms:**

```bash
# Jetson
python runner.py two-arm-handover --hardware.enabled --hardware.channels can0 can1 --hardware.playback-slowdown 3 \
    --perception pc --left.calibration wrist_camera_left.yml --right.calibration wrist_camera_right.yml
# PC
python runner.py perception --jetson 192.168.50.2 --arms left right --ui.enabled --roi 0.2 0 0.8 1 \
    --hand-model hand_landmarker.task \
    --left.camera-source usb-serial:<left serial> --left.calibration wrist_camera_left.yml \
    --left.gift-reference empty_table_left.npz \
    --right.camera-source usb-serial:<right serial> --right.calibration wrist_camera_right.yml \
    --right.gift-reference empty_table_right.npz
```

What happens:

1. Each arm plans and checks its fixed paths, then ramps over a few seconds from wherever it is to its look pose.
   **That first ramp is not collision-checked**: start the arms from a clear pose.
2. The arms wait, stopped. Start them with Enter on the Jetson (both at once) or Start in the browser (each arm).
3. Each arm waits for a person in its camera's region of interest, picks the nearest gift, brings it back, checks the
   person is still there, then looks for an open, flat hand and follows it with the gift 10 cm above the palm.
4. When the hand has been still for 5 s, the arm lowers the gift onto it at no more than 5 cm/s, opens, and backs away.
   Then it waits for the person to leave before the next one.
5. If the person leaves, no hand shows up, or the hand is lost, the gift goes back where it was picked up.

`--hardware.playback-slowdown 3` slows every planned move (pick, carry, put back, the descent onto the palm). The hand
following has its own speed limit, 0.12 m/s (`--follow.max-speed`). Drop the slow-down to 1 once a few runs have gone
cleanly.

Place the gifts where each arm looks for them: the run prints `picking the gift at [x, y, z]` in that arm's base frame;
the default pick spot is 30 cm out at the arm's outer bearing.

## 4. Driving it from the browser

Open `http://127.0.0.1:8080` on the PC. The page only listens on the PC itself. To open it from another machine on
the network, start `perception` with `--ui.host 0.0.0.0` (or the PC's address). Anyone who can reach the page can
then start the arms.

- **Stop both arms** (top, red): stops every arm that is not already stopped.
- **One tab per arm**, each with:
  - the camera, with what the current phase found drawn on it (person boxes and the region of interest, the pick
    region and gifts, or the hand and its palm);
  - the run state and phase, the last handover's outcome, any notice, and the camera's frame rate and frame age;
  - the buttons. Only those that make sense in the arm's state are enabled.
- **3D view**: both arms, posed from the joints the Jetson reports.
- **Log** (bottom): the Jetson's answer to every button.

| Button | Allowed when | What the arm does |
|---|---|---|
| Start | stopped | runs handover after handover |
| Run once | stopped | runs one handover, then stops at its waiting pose |
| Pause | running | holds exactly where it is, gift and all |
| Resume | paused | carries on from where it paused |
| Stop | running or paused | ends the handover, moves back to its waiting pose with the gripper as it is, and waits for Start |

After a Stop with a gift still in the gripper, the tab shows "stopped with the gripper closed: take out any gift before
pressing Start". The gripper is left closed on purpose: opening it would drop the gift. Take the gift out by hand
first. Start is refused ("still stopping") until the arm is back at its waiting pose.

`runner.py arm-console --jetson 192.168.50.2` serves the same page without cameras, from any machine with the repo
installed. Use it when the cameras run elsewhere, or with `--jetson 127.0.0.1` beside the simulation.

## 5. Driving it from the terminal

| Where | Do | Result |
|---|---|---|
| Jetson | Enter, at "Both arms are at their look poses ... Press Enter" | starts both arms |
| Jetson | Ctrl-C (or `kill`) | each arm stops what it is doing, lowers itself to home and releases; the exit code is the worse arm's |
| PC | Ctrl-C | stops the cameras and the UI. The arms see no fresh perception: a waiting arm keeps waiting, and a following arm puts the gift back |

`--start-from` decides what starts the arms: `enter` (Enter on the Jetson; the default on real arms), `ui` (only the
browser's Start), or `auto` (at once; the default in simulation). `--once` ends each arm's process after one handover.

Without a browser, any run-control action can be sent from a terminal with the repo installed. Run this from
`examples/secret_santa`; the port is 11480 for the left arm and 11481 for the right; the action is `start`, `pause`,
`resume`, `stop` or `run_once`:

```bash
python -c "from link.perception_client import JetsonLink; link = JetsonLink('192.168.50.2', port=11481); \
print(link.command('pause')); link.close()"
```

## 6. Watching both arms in MuJoCo

```bash
mjpython runner.py sim-viewer --jetson 192.168.50.2   # macOS; on Linux: python runner.py sim-viewer ...
```

It draws both arms on the table from the joints each Jetson process reports. It only reads, so it works beside the
simulation, a rehearsal or the real arms. `--frames-dir <folder>` saves a picture a second instead of opening a window.

## 7. What to measure on the first runs

1. **The left arm's joint-1 range.** Measure it, then give it with `--left.joint1-range-deg`.
2. **Gift position error.** Where the arm closes, against where the gift is. It must stay under 5 mm: the gripper
   opens to 94 mm and the gift is 80 mm, which leaves 7 mm a side.
3. **Hand detection at the follow height.** With the box held 10 cm above the palm, check `hand` in the status line
   and the drawn palm. If the hand is often lost, the gift's own body is hiding it.
4. **Camera latency.** Measure it with `calibrate-hand-eye`, and put it in the calibration files.
5. **Both arms together, still at `--hardware.playback-slowdown 3`.** Only then go to full speed.

## 8. When something goes wrong

| Message | Where | Meaning, and what to do |
|---|---|---|
| `PLAN REJECTED: ... joint 1 reaches ... outside [-150, 85] deg` | Jetson | a plan leaves the rig's joint-1 range: move the gifts or the zone in, or give the measured range |
| `the camera gives WxH frames but the calibration is for ...` | PC | the camera's resolution differs from the calibration's: set the camera, or recalibrate |
| `gift finder: no reference` | PC | no `--gift-reference` for that arm: take the empty-table photo (section 1) |
| `no arm reading at the frame's time` | PC | the link is lagging or down, or the calibration's latency is wrong: check the cable and `ping` |
| `Jetson refused: protocol version ...` | PC | the PC and the Jetson run different commits: check out the same one on both |
| `no answer from its Jetson process` | browser | that arm's process is not running or not reachable: check the Jetson's terminal |
| `still stopping: wait until the arm is back at its waiting pose` | browser log | Start came too soon after Stop: wait a moment |
| `OSError: [Errno 98] Address already in use` | Jetson | an earlier run still holds the port: stop it first (`pgrep -fl runner.py`) |
| `FAIL: arm ... joint N is ... deg from its command` | Jetson | the stall guard stopped the arm (something blocked it, or it lost power): it has already lowered itself |
