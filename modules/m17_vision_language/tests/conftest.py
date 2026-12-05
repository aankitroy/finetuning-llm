import os
import sys
from pathlib import Path

import pytest

from common.checkpoint import load_exercise

MODULE_DIR = Path(__file__).resolve().parent.parent
ROOT = MODULE_DIR.parent.parent
sys.path.insert(0, str(MODULE_DIR))  # receipts.py and score.py, given by the course


@pytest.fixture(scope="session")
def ex():
    return load_exercise(MODULE_DIR)


@pytest.fixture(scope="session")
def outputs():
    """outputs/m17, or the --tiny run's folder if that's the only run there is (its checks then
    say it was a tiny run)."""
    base = Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs")
    real, tiny = base / "m17", base / "m17-tiny"
    if not (real / "run.json").exists() and (tiny / "run.json").exists():
        return tiny
    return real
