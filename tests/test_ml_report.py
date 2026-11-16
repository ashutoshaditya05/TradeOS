from datetime import date, datetime, timedelta

from optagent.backtest.strategy import MinuteContext
from optagent.ml.report import RandomStrategy, verdict, write_model_report
from tests.conftest import IST


def _s(net, trades=50, win=0.5):
    return {"net_pnl": net, "trades": trades, "win_rate": win, "avg_win": 900.0, "avg_loss": -800.0,
            "max_drawdown": 5000.0, "max_drawdown_pct": 2.5}


def _runs(val_model, test_model, rnd=-20000.0, orb=-30000.0):
    return {"validation": {"model": _s(val_model), "random": _s(rnd), "orb": _s(orb)},
            "test": {"model": _s(test_model), "random": _s(rnd), "orb": _s(orb)}}


def test_verdict_says_not_beaten_when_test_net_negative():
    v = verdict(_runs(5000.0, -1000.0))
    assert v.startswith("NOT READY") and "loses money" in v


def test_verdict_passes_only_when_both_periods_beat_and_profit():
    assert verdict(_runs(5000.0, 3000.0)).startswith("PASSED")
    assert verdict(_runs(-100.0, 3000.0)).startswith("NOT READY")           # validation lost money
    assert verdict(_runs(5000.0, 3000.0, rnd=4000.0)).startswith("NOT READY")  # random did better on test


def test_summary_order(tmp_path):
    out = write_model_report(tmp_path, {"status": "ok", "threshold": 0.02, "params": {}, "importance": {"ret_5": 1.0},
                                        "validation": {"correlation": 0.05}},
                             _runs(5000.0, -1000.0), monthly={}, calibration=[], skipped={}, params={"x": 1})
    lines = [l for l in (out / "summary.md").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines[0].startswith("# ") and lines[1].startswith("**NOT READY")
    text = "\n".join(lines)
    assert text.index("## Validation (2025)") < text.index("## Test (2026)")


def test_report_without_model_has_no_test_section(tmp_path):
    out = write_model_report(tmp_path, {"status": "no_threshold"}, None, monthly={}, calibration=[], skipped={},
                             params={})
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "NOT READY" in text and "Test (2026)" not in text


def test_random_strategy_rate_and_determinism():
    t0 = datetime(2026, 11, 17, 9, 15, tzinfo=IST)

    def run(seed):
        s = RandomStrategy(p=0.5, seed=seed)
        out = []
        for i in range(375):
            ctx = MinuteContext("NIFTY", t0 + timedelta(minutes=i), None, None)
            out.append(s.signal(ctx))
        return out

    a, b = run(1), run(1)
    fired = [x for x in a if x is not None]
    assert [x and (x.option_type, x.offset) for x in a] == [x and (x.option_type, x.offset) for x in b]
    assert 15 <= len(fired) <= 50  # 63 decision minutes x 0.5
    assert all(x.offset == 0 for x in fired)
