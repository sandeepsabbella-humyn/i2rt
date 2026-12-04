import sys
from pathlib import Path

SECRET_SANTA_DIRECTORY = str(Path(__file__).resolve().parents[1])
if SECRET_SANTA_DIRECTORY not in sys.path:
    sys.path.insert(0, SECRET_SANTA_DIRECTORY)
