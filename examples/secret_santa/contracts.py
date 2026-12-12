"""JSON Schemas of the secret santa demo's own formats, and a validator for the wrist camera calibration file.

    python examples/secret_santa/contracts.py schema perception      # or: state, command, reply, calibration, intrinsics
    python examples/secret_santa/contracts.py validate-calibration wrist_camera.yml

The formats are described in docs/CONTRACT.md. Exit code 1 when a file is not valid.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Union

import tyro
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from link.protocol import CommandMessage, LinkReply, PerceptionMessage, StateMessage
from perception.camera_model import CameraIntrinsics, WristCameraCalibration

FORMATS = {
    "state": StateMessage,
    "perception": PerceptionMessage,
    "command": CommandMessage,
    "reply": LinkReply,
    "calibration": WristCameraCalibration,
    "intrinsics": CameraIntrinsics,
}


@dataclass
class Schema:
    """Print one format's JSON Schema."""

    format_name: Annotated[
        Literal["state", "perception", "command", "reply", "calibration", "intrinsics"], tyro.conf.Positional
    ]


@dataclass
class ValidateCalibration:
    """Check a wrist camera calibration file; print its problems."""

    path: Annotated[Path, tyro.conf.Positional]


def main(command: Union[Schema, ValidateCalibration]) -> None:
    if isinstance(command, Schema):
        print(json.dumps(FORMATS[command.format_name].model_json_schema(), indent=2))
        return
    try:
        WristCameraCalibration.load(command.path)
    except (ValidationError, OSError, ValueError) as error:
        print(f"{command.path}: {error}")
        raise SystemExit(1) from None
    print(f"{command.path}: valid")


if __name__ == "__main__":
    main(tyro.cli(Union[Schema, ValidateCalibration]))  # type: ignore[arg-type]
