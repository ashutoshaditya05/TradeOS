from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import optagent.ml.walkforward as wf
from optagent.ml.chain_features import STRIKE_FIELDS
from optagent.ml.scalp_dataset import DIRECTION_FEATURES, SCALP_FEATURE_GROUPS
from tests.conftest import IST

SMALL = [{**wf.DIRECTION_GRID[0], "num_leaves": 4, "min_data_in_leaf": 20},
         {**wf.DIRECTION_GRID[0], "num_leaves": 8, "min_data_in_leaf": 40}]
SMALL_TRADE = [{**wf.TRADE_GRID[0], "num_leaves": 4, "min_data_in_leaf": 20}]


def _synthetic(start=date(2022, 1, 3), end=date(2026, 3, 31), per_day=3, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, d = [], start
    while d <= end:
        if d.weekday() < 5:
            for k in range(per_day):
                rows.append({"day": d, "ts": datetime(d.year, d.month, d.day, 10, 0, tzinfo=IST) + timedelta(minutes=k)})
        d += timedelta(days=1)
    df = pd.DataFrame(rows)
    cols = sorted({c for g in SCALP_FEATURE_GROUPS.values() for c in g})
    df = pd.concat([df, pd.DataFrame(rng.normal(size=(len(df), len(cols))), columns=cols)], axis=1)
    signal = df[DIRECTION_FEATURES[0]]
    df["dir_15"] = np.where(signal > 0.5, 2, np.where(signal < -0.5, 0, 1)).astype(float)
    df["dir_30"] = df["dir_15"]
    df["ce_profit"] = (df["ce_prem"] + 0.5 * signal > 0).astype(float)
    df["pe_profit"] = (df["pe_prem"] - 0.5 * signal > 0).astype(float)
    return df


def test_fold_trains_only_on_earlier_months(monkeypatch):
    seen = []
    real = wf._fit

    def spy(params, X, y, rounds):
        seen.append(X.attrs.get("max_day"))
        return real(params, X, y, rounds)

    monkeypatch.setattr(wf, "_fit", spy)
    df = _synthetic(end=date(2022, 12, 30))
    out = wf.walk_forward_direction(df, 15, SMALL[0], date(2022, 7, 1), rounds=20)
    months = sorted(out["fold_month"].unique())
    assert len(seen) == len(months)
    for max_day, month in zip(seen, months):
        assert max_day < month


def test_predictions_cover_expected_months():
    df = _synthetic(end=date(2022, 12, 30))
    out = wf.walk_forward_direction(df, 30, SMALL[0], date(2022, 7, 1), rounds=20)
    assert sorted({ts.strftime("%Y-%m") for ts in out.ts}) == [f"2022-{m:02d}" for m in range(7, 13)]
    probs = out[["p30_down", "p30_side", "p30_up"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_select_setting_uses_validation_only():
    df = _synthetic()
    a = wf.select_direction_setting(df, 15, SMALL, rounds=20)
    noisy = df.copy()
    test_rows = noisy.day >= wf.TEST_START
    noisy.loc[test_rows, "dir_15"] = np.random.default_rng(1).integers(0, 3, test_rows.sum())
    b = wf.select_direction_setting(noisy, 15, SMALL, rounds=20)
    assert a == b


def test_trade_model_rows_use_oof_direction_probs(monkeypatch):
    df = _synthetic(start=date(2023, 1, 2), end=date(2024, 6, 28))
    oof = pd.concat([wf.walk_forward_direction(df, h, SMALL[0], date(2023, 7, 1), rounds=20).drop(columns="fold_month")
                     .set_index("ts") for h in (15, 30)], axis=1).reset_index()
    seen = []
    real = wf._fit

    def spy(params, X, y, rounds):
        seen.append(X.copy())
        return real(params, X, y, rounds)

    monkeypatch.setattr(wf, "_fit", spy)
    out = wf.walk_forward_trade(df.merge(oof, on="ts", how="left"), SMALL_TRADE[0], date(2024, 1, 1), rounds=20)
    assert {"p_profit_ce", "p_profit_pe"} <= set(out.columns)
    first_train = seen[0]
    assert first_train[["p15_up", "p30_up"]].notna().all().all()          # only rows that have OOF probabilities
    assert first_train.attrs["min_day"] >= date(2023, 7, 1)                # never in-sample direction probs
    assert set(STRIKE_FIELDS) <= set(first_train.columns) and "is_ce" in first_train.columns


def test_run_walk_forward_writes_predictions(tmp_path):
    import json
    df = _synthetic(start=date(2023, 1, 2), end=date(2026, 2, 27), per_day=2)
    out = wf.run_walk_forward(df, tmp_path, SMALL, SMALL_TRADE, rounds=10)
    preds = pd.read_parquet(out / "predictions.parquet")
    assert set(wf.P_COLS) <= set(preds.columns) and {"p_profit_ce", "p_profit_pe"} <= set(preds.columns)
    traded = preds.dropna(subset=["p_profit_ce"])
    assert pd.to_datetime(traded.ts).dt.tz_convert("Asia/Kolkata").dt.date.min() >= wf.VALID_START
    assert set(json.loads((out / "models.json").read_text())) == {"direction_15", "direction_30", "trade"}


def test_trade_targets_with_gaps_are_numeric():
    # real labels are True/False with gaps (no contract at that minute) -> pandas object dtype
    df = _synthetic(start=date(2023, 1, 2), end=date(2025, 3, 31))
    oof = pd.concat([wf.walk_forward_direction(df, h, SMALL[0], date(2023, 7, 1), rounds=10).drop(columns="fold_month")
                     .set_index("ts") for h in (15, 30)], axis=1).reset_index()
    with_oof = df.merge(oof, on="ts", how="left")
    for side in ("ce", "pe"):
        col = with_oof[f"{side}_profit"].astype(bool).astype(object)
        col.iloc[::7] = None
        with_oof[f"{side}_profit"] = col
    assert with_oof["ce_profit"].dtype == object
    assert wf.select_trade_setting(with_oof, SMALL_TRADE, rounds=10) == 0
    assert wf.trade_frame(with_oof)["target"].dtype == float
