from datetime import date, time
from pathlib import Path

import pytest

from optagent.config import load_settings

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = PROJECT / "config" / "settings.toml"


def _copy_settings(tmp_path: Path, replace: tuple[str, str] | None = None) -> Path:
    cfg = tmp_path / "config"
    cfg.mkdir()
    text = SETTINGS.read_text(encoding="utf-8")
    if replace:
        text = text.replace(*replace, 1)
    (cfg / "settings.toml").write_text(text, encoding="utf-8")
    (cfg / "holidays.toml").write_text("dates = []\n", encoding="utf-8")
    return cfg / "settings.toml"


def test_load_settings_reads_indices():
    s = load_settings(SETTINGS)
    assert s.indices["NIFTY"].security_id == 13 and s.indices["NIFTY"].expiry_flag == "WEEK"
    assert s.indices["NIFTY"].name == "NIFTY"
    assert s.indices["BANKNIFTY"].expiry_flag == "MONTH"
    assert s.indices["SENSEX"].fno_seg == "BSE_FNO"
    assert s.market_open == time(9, 15) and s.market_close == time(15, 45)
    assert s.spot_frozen_check_until == time(15, 15)
    assert s.vix_security_id == 21 and s.data_dir.is_absolute()
    assert s.data_dir == PROJECT / "data"


def test_load_settings_rejects_bad_expiry_flag(tmp_path):
    path = _copy_settings(tmp_path, ('expiry_flag = "WEEK"', 'expiry_flag = "DAILY"'))
    with pytest.raises(ValueError, match="expiry_flag"):
        load_settings(path)


def test_holidays_loaded(tmp_path):
    path = _copy_settings(tmp_path)
    hol = tmp_path / "holidays.toml"
    hol.write_text('dates = ["2026-12-25"]\n', encoding="utf-8")
    s = load_settings(path, holidays_path=hol)
    assert date(2026, 12, 25) in s.holidays


def test_missing_holidays_file_raises(tmp_path):
    path = _copy_settings(tmp_path)
    (tmp_path / "config" / "holidays.toml").unlink()
    with pytest.raises(FileNotFoundError, match="holidays"):
        load_settings(path)
