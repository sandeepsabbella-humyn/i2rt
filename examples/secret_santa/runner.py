"""Run one of the secret santa demo scenarios.

Example usage:

python runner.py gift-handover --dry-run
python runner.py gift-handover --video out.gif
python runner.py gift-handover-piper --viewer
python runner.py hand-handover --once          # the Jetson side, simulated
python runner.py two-arm-handover --once      # both arms, each in its own process
python runner.py perception --jetson 192.168.50.2   # the PC side of hand-handover
python runner.py perception --arms left right --ui.enabled ...   # both cameras and the browser UI
python runner.py arm-console                    # the browser UI alone (simulation)
mjpython runner.py sim-viewer                   # both arms in MuJoCo's viewer, from their reported joints
python runner.py --help
"""

import tyro
from calibration import camera_intrinsics, from_rig, hand_eye, ik_benchmark
from perception import perception_service
from tasks import (
    calibration_moves,
    cooperative_lift,
    dance,
    dual_gift_handover,
    gift_handover,
    hand_handover,
    sim_viewer,
    two_arm_handover,
)
from ui import arm_console

SCENARIOS = {
    "gift-handover": gift_handover.run,
    "gift-handover-piper": gift_handover.run_piper,
    "dual-gift-handover": dual_gift_handover.run,
    "dual-gift-handover-piper": dual_gift_handover.run_piper,
    "cooperative-lift": cooperative_lift.run,
    "cooperative-lift-piper": cooperative_lift.run_piper,
    "dance": dance.run,
    "dance-piper": dance.run_piper,
    "hand-handover": hand_handover.run,
    "two-arm-handover": two_arm_handover.run,
    "sim-viewer": sim_viewer.run,
    "perception": perception_service.run,
    "arm-console": arm_console.run,
    "print-board": camera_intrinsics.print_board,
    "calibrate-intrinsics": camera_intrinsics.run,
    "calibration-moves": calibration_moves.run,
    "calibrate-hand-eye": hand_eye.run,
    "import-rig-calibration": from_rig.run,
    "ik-benchmark": ik_benchmark.run,
}

if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(SCENARIOS)
