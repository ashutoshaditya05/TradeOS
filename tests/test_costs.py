from dataclasses import replace
from datetime import date

import pytest

from optagent.backtest.costs import apply_slippage, stt_rate, trade_costs


def test_trade_costs_matches_worked_example(settings):
    # 1 NIFTY lot (65) bought at 120, sold at 132 on NSE (published 2026 worked example: total Rs 67.19)
    c = trade_costs(settings.costs, "NSE", 120.0, 132.0, 65)
    assert c.brokerage == 40.0 and c.stt == pytest.approx(12.87, abs=0.01)
    assert c.exchange_txn == pytest.approx(5.82, abs=0.01) and c.stamp == pytest.approx(0.23, abs=0.01)
    assert c.sebi == pytest.approx(0.0164, abs=0.001)
    assert c.gst == pytest.approx(8.25, abs=0.01) and c.total == pytest.approx(67.19, abs=0.02)


def test_bse_uses_bse_rate(settings):
    assert trade_costs(settings.costs, "BSE", 100.0, 100.0, 20).exchange_txn == pytest.approx(4000 * 0.0325 / 100)


def test_slippage_min_and_pct(settings):
    assert apply_slippage(settings.costs, 20.0, "BUY") == pytest.approx(20.10)    # min 0.10 wins
    assert apply_slippage(settings.costs, 200.0, "SELL") == pytest.approx(199.60)  # 0.2% wins
    assert apply_slippage(settings.costs, 0.10, "SELL") == pytest.approx(0.05)     # never below one tick


def test_stt_rate_current_vs_historical(settings):
    hist = replace(settings.costs, cost_mode="historical")
    assert stt_rate(settings.costs, date(2024, 1, 2)) == 0.15            # current mode ignores the date
    assert stt_rate(hist, date(2022, 6, 1)) == 0.05
    assert stt_rate(hist, date(2024, 1, 2)) == 0.0625 and stt_rate(hist, date(2025, 1, 2)) == 0.1
    assert stt_rate(hist, date(2026, 4, 1)) == 0.15
    assert stt_rate(hist, None) == 0.15


def test_historical_mode_changes_stt_only(settings):
    hist = replace(settings.costs, cost_mode="historical")
    old = trade_costs(hist, "NSE", 120.0, 132.0, 65, on=date(2024, 1, 2))
    assert old.stt == pytest.approx(8580 * 0.0625 / 100)
    assert old.exchange_txn == trade_costs(settings.costs, "NSE", 120.0, 132.0, 65).exchange_txn
