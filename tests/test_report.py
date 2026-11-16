from datetime import date, datetime

import pandas as pd
import pytest

from optagent.backtest.engine import DAILY_COLUMNS, TRADE_COLUMNS, BacktestResult
from optagent.backtest.report import summarize, write_report
from tests.conftest import IST

DAYS = [date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)]


def _trade(day: date, net: float, u="NIFTY", reason="TIME") -> dict:
    ts = datetime(day.year, day.month, day.day, 10, 0, tzinfo=IST)
    return {"underlying": u, "signal_ts": ts, "entry_ts": ts, "exit_ts": ts, "strike": 25000.0, "option_type": "CE",
            "lots": 1, "qty": 65, "entry_price": 100.0, "exit_price": 100.0, "gross_pnl": net + 60.0, "costs": 60.0,
            "net_pnl": net, "exit_reason": reason, "signal_reason": "test"}


def _result(nets: list[float], daily_nets: list[float] | None = None) -> BacktestResult:
    trades = pd.DataFrame([_trade(DAYS[i % 3], n) for i, n in enumerate(nets)], columns=TRADE_COLUMNS)
    daily_nets = daily_nets if daily_nets is not None else [
        sum(n for i, n in enumerate(nets) if i % 3 == k) for k in range(3)]
    equity, rows = 100000.0, []
    for d, n in zip(DAYS, daily_nets):
        rows.append({"day": d, "start_equity": equity, "net_pnl": n, "trades": 1, "halted": False})
        equity += n
    return BacktestResult(trades, pd.DataFrame(rows, columns=DAILY_COLUMNS), {"size_below_one_lot": 4})


def test_summarize_core_metrics():
    s = summarize(_result([300.0, 100.0, -200.0]), 100000)
    assert s["trades"] == 3 and s["win_rate"] == pytest.approx(2 / 3)
    assert s["avg_win"] == pytest.approx(200.0) and s["avg_loss"] == pytest.approx(-200.0)
    assert s["payoff_ratio"] == pytest.approx(1.0)
    assert s["net_pnl"] == pytest.approx(200.0) and s["total_costs"] == pytest.approx(180.0)
    assert s["return_pct"] == pytest.approx(0.2) and s["largest_loss"] == pytest.approx(-200.0)
    assert s["skipped"] == {"size_below_one_lot": 4} and s["exit_reasons"] == {"TIME": 3}
    assert s["by_underlying"]["NIFTY"]["trades"] == 3 and s["by_month"]["2026-11"]["net_pnl"] == pytest.approx(200.0)


def test_summarize_zero_trades():
    s = summarize(_result([], [0.0, 0.0, 0.0]), 100000)
    assert s["trades"] == 0 and s["avg_win"] is None and s["profit_factor"] is None


def test_max_drawdown_on_daily_equity():
    s = summarize(_result([3000.0, -4000.0, 2000.0], [3000.0, -4000.0, 2000.0]), 100000)
    assert s["max_drawdown"] == pytest.approx(4000.0)
    assert s["max_drawdown_pct"] == pytest.approx(4000 / 103000 * 100)


def test_profit_factor_expectancy_sharpe():
    s = summarize(_result([300.0, 100.0, -200.0]), 100000)
    assert s["profit_factor"] == pytest.approx(2.0) and s["expectancy"] == pytest.approx(200 / 3)
    assert s["sharpe_daily"] is not None


def test_by_regime_uses_vix_terciles():
    s = summarize(_result([300.0, 100.0, -200.0]), 100000,
                  vix_open={DAYS[0]: 10.0, DAYS[1]: 15.0, DAYS[2]: 20.0})
    assert {k: v["trades"] for k, v in s["by_regime"].items()} == {"low": 1, "mid": 1, "high": 1}
    assert s["by_regime"]["high"]["net_pnl"] == pytest.approx(-200.0)


def test_write_report_files(tmp_path):
    r = _result([300.0, 100.0, -200.0])
    out = write_report(r, summarize(r, 100000), tmp_path / "rep")
    assert (out / "trades.csv").exists() and (out / "daily.csv").exists()
    md = (out / "summary.md").read_text(encoding="utf-8")
    first_table_header = next(line for line in md.splitlines() if line.startswith("|"))
    assert "Avg win" in first_table_header and "Avg loss" in first_table_header
