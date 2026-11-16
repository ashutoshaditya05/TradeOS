from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from optagent.config import Settings, load_settings

PROJECT = Path(__file__).resolve().parents[1]
IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def settings() -> Settings:
    return load_settings(PROJECT / "config" / "settings.toml")
