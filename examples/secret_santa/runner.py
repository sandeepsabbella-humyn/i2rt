"""Run one of the secret santa demo scenarios.

Example usage:

python runner.py gift-handover --dry-run
python runner.py gift-handover --physics --trigger now --video out.gif
python runner.py gift-handover-piper --physics --trigger now --viewer
python runner.py --help
"""

import tyro
from tasks import cooperative_lift, dance, dual_gift_handover, gift_handover

SCENARIOS = {
    "gift-handover": gift_handover.run,
    "gift-handover-piper": gift_handover.run_piper,
    "dual-gift-handover": dual_gift_handover.run,
    "dual-gift-handover-piper": dual_gift_handover.run_piper,
    "cooperative-lift": cooperative_lift.run,
    "cooperative-lift-piper": cooperative_lift.run_piper,
    "dance": dance.run,
    "dance-piper": dance.run_piper,
}

if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(SCENARIOS)
