from optagent.backtest.rules import size_position


def test_size_position(settings):
    assert size_position(100000, 100.0, 65, settings.risk) == 1     # risk 2000 / (25*65=1625)
    assert size_position(300000, 100.0, 65, settings.risk) == 3     # 6000 / 1625


def test_size_below_one_lot_is_zero(settings):
    assert size_position(100000, 400.0, 30, settings.risk) == 0     # BANKNIFTY: 100*30=3000 > 2000


# ---- PositionManager -------------------------------------------------------------------------
from dataclasses import replace  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import pytest  # noqa: E402

from optagent.backtest.costs import apply_slippage  # noqa: E402
from optagent.backtest.rules import PositionManager  # noqa: E402
from tests.conftest import IST  # noqa: E402

T0 = datetime(2026, 11, 17, 10, 0, tzinfo=IST)


def _pm(settings, entry=100.0, at=T0, **risk_overrides):
    risk = replace(settings.risk, **risk_overrides) if risk_overrides else settings.risk
    return PositionManager(at, entry, risk, settings.costs)


def _sell(settings, price):
    return apply_slippage(settings.costs, price, "SELL")


def _m(n):
    return T0 + timedelta(minutes=n)


def test_stop_hit_exits_at_stop(settings):
    ex = _pm(settings).on_bar(_m(1), 99, 100, 74, 80)
    assert ex.reason == "STOP" and ex.price == pytest.approx(_sell(settings, 75.0)) and ex.ts == _m(1)


def test_gap_below_stop_fills_at_open(settings):
    ex = _pm(settings).on_bar(_m(1), 70, 72, 65, 68)
    assert ex.reason == "STOP" and ex.price == pytest.approx(_sell(settings, 70.0))


def test_trail_moves_to_breakeven_then_trails(settings):
    pm = _pm(settings)
    assert pm.on_bar(_m(1), 100, 126, 100, 120) is None
    assert pm.stop == pytest.approx(101.0)  # peak 126 - initial risk 25
    ex = pm.on_bar(_m(2), 110, 112, 100, 105)
    assert ex.reason == "TRAIL" and ex.price == pytest.approx(_sell(settings, 101.0))


def test_breakeven_stop_is_a_trail_exit(settings):
    pm = _pm(settings)
    pm.on_bar(_m(1), 100, 125, 100, 120)  # exactly +25: stop to breakeven (100)
    assert pm.stop == pytest.approx(100.0)
    assert pm.on_bar(_m(2), 101, 101, 99, 99).reason == "TRAIL"


def test_trail_never_moves_down(settings):
    pm = _pm(settings)
    pm.on_bar(_m(1), 100, 140, 100, 135)
    assert pm.stop == pytest.approx(115.0)
    assert pm.on_bar(_m(2), 130, 130, 120, 125) is None
    assert pm.stop == pytest.approx(115.0)


def test_same_bar_high_does_not_tighten_stop(settings):
    pm = _pm(settings)
    assert pm.on_bar(_m(1), 100, 130, 90, 95) is None  # stop was 75 during this bar
    assert pm.stop == pytest.approx(105.0)


def test_time_exit_after_holding_minutes(settings):
    pm = _pm(settings)
    for n in range(1, 30):
        assert pm.on_bar(_m(n), 100, 100, 100, 100) is None
    ex = pm.on_bar(_m(30), 100, 101, 99, 100.5)
    assert ex.reason == "TIME" and ex.price == pytest.approx(_sell(settings, 100.5))


def test_square_off_at_1515(settings):
    at = datetime(2026, 11, 17, 15, 0, tzinfo=IST)
    pm = _pm(settings, at=at)
    assert pm.on_bar(at + timedelta(minutes=14), 100, 100, 100, 100) is None
    ex = pm.on_bar(datetime(2026, 11, 17, 15, 15, tzinfo=IST), 98, 99, 97, 98)
    assert ex.reason == "SQUARE_OFF" and ex.price == pytest.approx(_sell(settings, 98.0))


def test_take_profit_off_by_default(settings):
    pm = _pm(settings)
    assert pm.on_bar(_m(1), 100, 200, 100, 150) is None


def test_take_profit_when_enabled(settings):
    ex = _pm(settings, take_profit_pct=50).on_bar(_m(1), 120, 151, 120, 140)
    assert ex.reason == "TARGET" and ex.price == pytest.approx(_sell(settings, 150.0))


def test_force_exit_applies_slippage_and_last_close(settings):
    pm = _pm(settings)
    pm.on_bar(_m(1), 100, 104, 99, 103)
    assert pm.last_close == 103
    ex = pm.force_exit(_m(2), pm.last_close, "DAILY_LOSS")
    assert ex.reason == "DAILY_LOSS" and ex.price == pytest.approx(_sell(settings, 103.0))


def test_sizing_includes_exit_slippage_and_costs(settings):
    from optagent.backtest.rules import size_for_risk
    # old formula says 1 lot fits Rs 2000 (122.9*25%*65 = 1997), but a stop exit also pays slippage + charges
    assert size_position(100000, 122.9, 65, settings.risk) == 1
    assert size_for_risk(2000.0, 122.9, 65, settings.risk, settings.costs, "NSE") == 0
    assert size_for_risk(2000.0, 100.0, 65, settings.risk, settings.costs, "NSE") == 1



# ---- points mode (scalp) -------------------------------------------------------------------------

def _ppm(scalp_settings, entry=100.0):
    return PositionManager(T0, entry, scalp_settings.risk, scalp_settings.costs)


def test_points_stop_15(scalp_settings):
    ex = _ppm(scalp_settings).on_bar(_m(1), 99, 100, 84, 86)
    assert ex.reason == "STOP" and ex.price == pytest.approx(_sell(scalp_settings, 85.0))


def test_points_gap_fills_at_open(scalp_settings):
    ex = _ppm(scalp_settings).on_bar(_m(1), 80, 82, 78, 79)
    assert ex.reason == "STOP" and ex.price == pytest.approx(_sell(scalp_settings, 80.0))


def test_points_no_lock_before_30(scalp_settings):
    pm = _ppm(scalp_settings)
    assert pm.on_bar(_m(1), 100, 129, 100, 125) is None
    assert pm.stop == pytest.approx(85.0)


def test_points_lock_then_trail(scalp_settings):
    pm = _ppm(scalp_settings)
    assert pm.on_bar(_m(1), 100, 130, 100, 128) is None
    assert pm.stop == pytest.approx(120.0)          # +30 reached: lock +20
    assert pm.on_bar(_m(2), 128, 145, 127, 140) is None
    assert pm.stop == pytest.approx(135.0)          # trails 10 below the 145 peak
    assert pm.on_bar(_m(3), 140, 138, 136, 137) is None
    assert pm.stop == pytest.approx(135.0)          # never moves down
    ex = pm.on_bar(_m(4), 137, 137, 134, 135)
    assert ex.reason == "TRAIL" and ex.price == pytest.approx(_sell(scalp_settings, 135.0))
