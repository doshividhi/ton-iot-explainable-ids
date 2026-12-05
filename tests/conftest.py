"""Shared fixtures for the test suite. Run from the project folder:  python -m pytest -q"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
DATA = PROJECT_ROOT / "data" / "train_test_network.csv"


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def dataset():
    """The de-duplicated TON_IoT data. Tests that need it are skipped if the CSV is not in data/."""
    if not DATA.exists():
        pytest.skip("data/train_test_network.csv not found (see data/README.md)")
    from ids_common import load_dedup

    df, features = load_dedup(DATA)
    return df, features
