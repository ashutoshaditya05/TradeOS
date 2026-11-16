from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.ml.scalp_report import direction_metrics, scalp_verdict, write_scalp_report
from tests.conftest import IST


def _results(test_net=5000.0, random_net=-1000.0, momentum_net=-2000.0, orb_net=-3000.0, thresholds=True):
    period = lambda net: {"model": {"trades": 80, "net": net, "win_rate": 0.55, "avg_win": 5200.0, "avg_loss": -4100.0,
                                    "max_drawdown": 9000.0},
                          "random": {"trades": 80, "net": random_net, "net_std": 3000.0, "win_rate": 0.45},
                          "momentum": {"trades": 80, "net": momentum_net, "win_rate": 0.47},
                          "orb": {"trades": 120, "net": orb_net, "win_rate": 0.42}}
    return {"thresholds": {"a": 0.5, "b": 0.55, "trades": 90, "net": 12000.0, "p5": 1500.0} if thresholds else None,
            "validation": period(20000.0), "test": period(test_net)}


def test_verdict_passes_only_when_everything_holds():
    assert scalp_verdict(_results()).startswith("PASSED")


def test_verdict_not_ready_when_test_net_negative():
    v = scalp_verdict(_results(test_net=-500.0))
    assert v.startswith("NOT READY") and "loses money" in v


def test_verdict_requires_beating_momentum():
    v = scalp_verdict(_results(test_net=3000.0, momentum_net=4000.0))
    assert v.startswith("NOT READY") and "momentum" in v


def test_verdict_without_thresholds():
    assert scalp_verdict(_results(thresholds=False)).startswith("NOT READY")


def test_direction_metrics_baselines():
    ts = [datetime(2024, 1, 2, 10, 0, tzinfo=IST) + timedelta(minutes=k) for k in range(6)]
    df = pd.DataFrame({"ts": ts, "day": [date(2024, 1, 2)] * 6,
                       "dir_30": [2, 2, 0, 0, 1, 1], "ret_30": [0.01, 0.01, -0.01, -0.01, 0.0, 0.0],
                       "band_30": [0.001] * 6,
                       "p30_down": [0.1, 0.1, 0.8, 0.8, 0.1, 0.2], "p30_side": [0.1, 0.1, 0.1, 0.1, 0.8, 0.2],
                       "p30_up": [0.8, 0.8, 0.1, 0.1, 0.1, 0.6]})
    m = direction_metrics(df, horizon=30, majority_class=1).iloc[0]
    assert m["model_accuracy"] == pytest.approx(5 / 6)
    assert m["majority_accuracy"] == pytest.approx(2 / 6)
    assert m["momentum_accuracy"] == pytest.approx(1.0)       # past 30-min move equals the label here by design
    assert m["rows"] == 6


def test_report_order_and_trades_csv(tmp_path):
    trades = pd.DataFrame({"ts": [datetime(2026, 1, 5, 10, 0, tzinfo=IST)], "side": ["CE"], "net": [5200.0],
                           "reason": ["scalp up p=0.61 profit=0.58"]})
    out = write_scalp_report(tmp_path, _results(), trades, metrics=pd.DataFrame(), ablation={}, params={"x": 1})
    lines = [l for l in (out / "summary.md").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines[0].startswith("# ") and lines[1].startswith("**PASSED")
    text = "\n".join(lines)
    assert text.index("## Test (2026") < text.index("## Validation (2024-2025")
    assert (out / "trades.csv").exists()
