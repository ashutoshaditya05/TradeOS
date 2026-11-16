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


def test_risk_defaults(scalp_settings):
    r = scalp_settings.risk
    assert r.capital == 200000 and r.stop_loss_pct == 25 and r.max_risk_per_trade_pct == 2
    assert r.max_daily_loss_pct == 4 and r.max_trades_per_day == 5 and r.holding_minutes == 30
    assert r.no_new_entries_after == time(14, 45) and r.square_off_at == time(15, 15)
    assert r.strike_offsets_allowed == (-1, 0, 1)
    assert r.max_consecutive_losses == 2 and r.min_reward_risk == 1.5 and r.take_profit_pct == 0


def test_cost_defaults(settings):
    c = settings.costs
    assert c.stt_sell_pct == 0.15 and c.exchange_txn_pct == {"NSE": 0.03553, "BSE": 0.0325}
    assert c.gst_pct == 18.0 and c.brokerage_per_order == 20.0
    assert c.sebi_fee_pct == 0.0001 and c.stamp_duty_buy_pct == 0.003
    assert c.slippage_pct == 0.2 and c.slippage_min == 0.10
    assert c.cost_mode == "current" and c.stt_history[-1] == (date(2026, 4, 1), 0.15)
    assert list(c.stt_history) == sorted(c.stt_history)


def test_bad_cost_mode_rejected(tmp_path):
    path = _copy_settings(tmp_path, ('cost_mode = "current"', 'cost_mode = "someday"'))
    with pytest.raises(ValueError, match="cost_mode"):
        load_settings(path)


def test_exchange_of(settings):
    from optagent.config import exchange_of
    assert exchange_of(settings.indices["SENSEX"]) == "BSE" and exchange_of(settings.indices["NIFTY"]) == "NSE"


def test_risk_defaults_scalp(scalp_settings):
    r = scalp_settings.risk
    assert (r.exit_mode, r.stop_points, r.lock_trigger_points, r.lock_points, r.trail_points) == ("points", 15, 30, 20, 10)
    assert (r.sizing_mode, r.fixed_lots) == ("fixed_lots", 4)


def test_bad_exit_mode_rejected(tmp_path):
    path = _copy_settings(tmp_path, ('exit_mode = "points"', 'exit_mode = "pips"'))
    with pytest.raises(ValueError, match="exit_mode"):
        load_settings(path)
