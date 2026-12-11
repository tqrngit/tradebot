import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tradebot.data import synthetic_prices  # noqa: E402


@pytest.fixture(scope="session")
def prices():
    return synthetic_prices(n_bars=1500, seed=7)
