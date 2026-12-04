"""Run one of the secret santa demo scenarios.

python runner.py gift-handover --dry-run
python runner.py gift-handover --physics --trigger now --video out.gif
python runner.py gift-handover-piper --physics --trigger now --viewer
python runner.py --help
"""

import tyro
from tasks import gift_handover

SCENARIOS = {
    "gift-handover": gift_handover.run,
    "gift-handover-piper": gift_handover.run_piper,
}

if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(SCENARIOS)
