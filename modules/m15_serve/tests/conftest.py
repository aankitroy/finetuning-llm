import os
import sys
from pathlib import Path

import pytest

from common.checkpoint import load_exercise

MODULE_DIR = Path(__file__).resolve().parent.parent
ROOT = MODULE_DIR.parent.parent
sys.path.insert(0, str(MODULE_DIR))  # client.py and fake_server.py, given by the course
sys.path.insert(0, str(ROOT / "modules" / "m10_sft"))  # reply_format.py, M10's reply format


@pytest.fixture(scope="session")
def ex():
    return load_exercise(MODULE_DIR)


@pytest.fixture(scope="session")
def outputs():
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m15"
