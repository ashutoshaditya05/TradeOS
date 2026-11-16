from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from optagent.config import Settings, load_settings

PROJECT = Path(__file__).resolve().parents[1]
IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def scalp_settings() -> Settings:
    """settings.toml as shipped (scalp defaults: points exits, fixed 4 lots)."""
    return load_settings(PROJECT / "config" / "settings.toml")


@pytest.fixture
def settings(scalp_settings) -> Settings:
    """Percent exits + risk-based sizing: the rules the Plan 1-3 tests were written for."""
    from dataclasses import replace
    return replace(scalp_settings, risk=replace(scalp_settings.risk, exit_mode="percent", sizing_mode="risk"))
