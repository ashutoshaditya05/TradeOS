import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optagent.ml.features import FEATURE_COLUMNS
from optagent.ml.train import PARAM_GRID, choose_threshold, evaluate, fit_lgbm, train_labels, train_model
from tests.conftest import IST

FAST = [{**PARAM_GRID[0], "num_leaves": 7, "min_data_in_leaf": 50}]


def _synthetic(seed=0, start=date(2024, 1, 1), end=date(2026, 3, 31), decisions=8, signal=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            for k in range(decisions):
                t = datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST) + timedelta(minutes=5 * k)
                for c in range(6):
                    rows.append({"day": d, "decision_ts": t, "exit_ts": t + timedelta(minutes=31),
                                 "option_type": "CE" if c % 2 == 0 else "PE", "offset": c // 2 - 1})
        d += timedelta(days=1)
    df = pd.DataFrame(rows)
    x = rng.normal(size=(len(df), len(FEATURE_COLUMNS)))
    df[FEATURE_COLUMNS] = x
    noise = rng.normal(scale=0.10, size=len(df))
    df["net_return"] = (0.08 * x[:, 0] + 0.05 * x[:, 1] if signal else 0.0) - 0.03 + noise
    return df


def test_train_labels_are_clipped():
    df = pd.DataFrame({"net_return": [-1.5, 0.2, 5.0]})
    assert train_labels(df).tolist() == [-1.0, 0.2, 3.0]


def test_clipping_only_in_training():
    df = pd.DataFrame({"decision_ts": [1, 2], "net_return": [5.0, -2.0]})
    ev = evaluate(df, np.array([1.0, 1.0]), threshold=0.5, seeds=2)
    assert ev["model"]["mean_net_return"] == pytest.approx(1.5)  # raw values, not clipped


def test_fit_is_deterministic():
    df = _synthetic(end=date(2025, 6, 30))
    tr, va = df[df.day < date(2025, 1, 1)], df[df.day >= date(2025, 1, 1)]
    p1 = fit_lgbm(tr, va, FAST[0]).predict(va[FEATURE_COLUMNS])
    p2 = fit_lgbm(tr, va, FAST[0]).predict(va[FEATURE_COLUMNS])
    assert np.array_equal(p1, p2)


def test_threshold_needs_minimum_trades():
    pred = np.array([0.5, 0.1, 0.2])
    assert choose_threshold(pred, np.array([0.1, 0.0, 0.0]), np.array([1, 2, 3]), min_trades=30) is None


def test_random_baseline_uses_same_trade_count():
    df = _synthetic(end=date(2024, 3, 31))
    pred = df[FEATURE_COLUMNS[0]].to_numpy()
    ev = evaluate(df, pred, threshold=float(np.quantile(pred, 0.9)), seeds=5)
    assert ev["random"]["trades"] == ev["model"]["trades"] > 0


def test_model_beats_random_on_planted_signal(tmp_path, settings):
    res = train_model(_synthetic(), settings, tmp_path, grid=FAST)
    assert res["status"] == "ok"
    val = res["validation"]
    assert val["correlation"] > 0.2
    assert val["model"]["mean_net_return"] > val["random"]["mean_net_return"]
    for name in ("model.txt", "threshold.json", "feature_columns.json", "metrics.json"):
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "feature_columns.json").read_text()) == FEATURE_COLUMNS


def test_threshold_comes_from_validation_only(tmp_path, settings):
    df = _synthetic()
    first = train_model(df, settings, tmp_path / "a", grid=FAST)
    leaked = df.copy()
    test_rows = leaked.day > date(2025, 12, 31)
    leaked.loc[test_rows, "net_return"] = leaked.loc[test_rows, FEATURE_COLUMNS[5]] * 10  # wild, different signal
    second = train_model(leaked, settings, tmp_path / "b", grid=FAST)
    assert first["threshold"] == second["threshold"]
    assert "test" not in first and "test" not in second


def test_no_tradable_threshold_reported(tmp_path, settings):
    df = _synthetic(end=date(2025, 1, 10), decisions=1)  # validation too small for 30 trades
    res = train_model(df, settings, tmp_path, grid=FAST)
    assert res["status"] == "no_threshold" and not (tmp_path / "model.txt").exists()
