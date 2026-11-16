from datetime import date, timedelta

import numpy as np
import pandas as pd

from optagent.backtest.engine import run_backtest
from optagent.backtest.strategy import MinuteContext
from optagent.ml.dataset import build_day
from optagent.ml.features import FEATURE_COLUMNS
from optagent.ml.strategy import ModelStrategy
from tests.test_engine import LOTS, FakeMarketData, _t

D0, D1 = date(2026, 11, 16), date(2026, 11, 17)


def _md():
    md = FakeMarketData()
    for d in (D0, D1):
        md.add_day("NIFTY", d, 375, lambda k, t, i: 100.0 + (i % 11) + (5 if t == "PE" else 0))
    return md


class Stub:
    """Scores PE ATM highest; records calls."""

    def __init__(self, best=0.1):
        self.best, self.calls = best, 0

    def __call__(self, X: pd.DataFrame) -> np.ndarray:
        self.calls += 1
        return np.where((X["is_ce"] == 0) & (X["strike_offset"] == 0), self.best, -0.5)


def _ctx(md, hhmm):
    idx, cb = md.index_bars("NIFTY", D1), md.contract_bars("NIFTY", D1)
    t = _t(D1, hhmm)
    return MinuteContext("NIFTY", t, idx[idx.ts <= t], cb[cb.ts == t])


def _strategy(settings, md, predictor, threshold=0.05):
    return ModelStrategy(predictor, threshold, settings, 65, md, {D0, D1})


def test_strategy_trades_only_above_threshold(settings):
    md = _md()
    sig = _strategy(settings, md, Stub(0.1), 0.05).signal(_ctx(md, "10:00"))
    assert sig.option_type == "PE" and sig.offset == 0 and sig.score == 0.1 and sig.expected_return_pct is None
    assert _strategy(settings, md, Stub(0.1), 0.2).signal(_ctx(md, "10:00")) is None


def test_strategy_ignores_non_decision_minutes(settings):
    md, stub = _md(), Stub()
    s = _strategy(settings, md, stub)
    assert s.signal(_ctx(md, "10:01")) is None and s.signal(_ctx(md, "09:25")) is None
    assert s.signal(_ctx(md, "14:45")) is None
    assert stub.calls == 0


def test_strategy_matches_dataset_features(settings):
    md = _md()
    rows = build_day(md, "NIFTY", D1, D0, settings, 65, {D0, D1})
    want = rows[rows.decision_ts == _t(D1, "10:00")].sort_values(["option_type", "offset"])
    got = _strategy(settings, md, Stub()).candidates(_ctx(md, "10:00")).sort_values(["option_type", "offset"])
    assert list(got.strike) == list(want.strike)
    np.testing.assert_allclose(got[FEATURE_COLUMNS].to_numpy(dtype=float), want[FEATURE_COLUMNS].to_numpy(dtype=float),
                               equal_nan=True)


def test_backtest_with_model_uses_engine_rules(settings):
    md = _md()
    r = run_backtest(md, _strategy(settings, md, Stub(0.1)), settings, LOTS, D1, D1 + timedelta(days=1), ["NIFTY"])
    assert len(r.trades) >= 1
    assert set(r.trades.exit_reason) <= {"STOP", "TRAIL", "TIME", "SQUARE_OFF", "SQUARE_OFF_STALE", "DAILY_LOSS",
                                         "DATA_GAP", "TARGET"}
    assert set(r.trades.option_type) == {"PE"}
    assert all(reason.startswith("model ") for reason in r.trades.signal_reason)
