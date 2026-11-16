"""Monthly expanding walk-forward: every month is predicted by models trained only on earlier months.

1. Direction models (15 and 30 minutes, multiclass DOWN/SIDEWAYS/UP): out-of-fold (OOF) probabilities from
   2022-07 onward. Setting chosen on validation months only (2024-01..2025-12).
2. Trade-quality model (binary: does the 1-ITM scalp end in profit?): inputs are the strike's own features +
   the OOF direction probabilities; trained only on rows that have OOF probabilities; OOF from 2024-01.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from optagent.ml.chain_features import STRIKE_FIELDS
from optagent.ml.scalp_dataset import DIRECTION_FEATURES

log = logging.getLogger(__name__)

DIR_OOF_START = date(2022, 7, 1)
VALID_START = date(2024, 1, 1)
TEST_START = date(2026, 1, 1)
ROUNDS = 300
SELECTION_STEP_MONTHS = 3  # setting selection refits quarterly (cheaper); final OOF refits monthly
BASE = {"learning_rate": 0.05, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 10.0, "seed": 42, "deterministic": True, "force_row_wise": True, "num_threads": 4,
        "verbosity": -1}
DIRECTION_GRID = [{**BASE, "objective": "multiclass", "num_class": 3, "num_leaves": nl, "min_data_in_leaf": md}
                  for nl in (15, 31) for md in (300, 1000)]
TRADE_GRID = [{**BASE, "objective": "binary", "num_leaves": nl, "min_data_in_leaf": md}
              for nl in (15, 31) for md in (300, 1000)]
P_COLS = [f"p{h}_{c}" for h in (15, 30) for c in ("down", "side", "up")]
TRADE_FEATURES = STRIKE_FIELDS + ["is_ce"] + P_COLS


def _fit(params: dict, X: pd.DataFrame, y: pd.Series, rounds: int) -> lgb.Booster:
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=rounds)


def _add_months(m: date, n: int) -> date:
    y, mo = divmod(m.month - 1 + n, 12)
    return date(m.year + y, mo + 1, 1)


def _fold_starts(days: pd.Series, first: date, step: int) -> list[date]:
    months = sorted({date(d.year, d.month, 1) for d in days if d >= first})
    return months[::step]


def _train_frame(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = frame[cols].copy()
    X.attrs["max_day"], X.attrs["min_day"] = frame["day"].max(), frame["day"].min()
    return X


def walk_forward_direction(df: pd.DataFrame, horizon: int, params: dict, first_month: date, rounds: int = ROUNDS,
                           step_months: int = 1, features: list[str] | None = None) -> pd.DataFrame:
    label = f"dir_{horizon}"
    features = features or DIRECTION_FEATURES
    cols = [f"p{horizon}_down", f"p{horizon}_side", f"p{horizon}_up"]
    out = []
    for m in _fold_starts(df["day"], first_month, step_months):
        end = _add_months(m, step_months)
        train = df[(df["day"] < m) & df[label].notna()]
        test = df[(df["day"] >= m) & (df["day"] < end)]
        if train.empty or test.empty:
            continue
        model = _fit(params, _train_frame(train, features), train[label].astype(int), rounds)
        p = model.predict(test[features])
        part = pd.DataFrame(p, columns=cols)
        part.insert(0, "ts", test["ts"].to_numpy())
        part["fold_month"] = m
        out.append(part)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ts", *cols, "fold_month"])


def select_direction_setting(df: pd.DataFrame, horizon: int, grid: list[dict] | None = None,
                             rounds: int = ROUNDS) -> int:
    """Index of the setting with the lowest validation log-loss. Only rows before TEST_START are used."""
    grid = grid or DIRECTION_GRID
    known = df[df["day"] < TEST_START]
    labels = known.set_index("ts")[f"dir_{horizon}"]
    best, best_loss = 0, np.inf
    for i, params in enumerate(grid):
        pred = walk_forward_direction(known, horizon, params, VALID_START, rounds, SELECTION_STEP_MONTHS)
        y = labels.reindex(pred["ts"]).to_numpy()
        ok = ~np.isnan(y)
        if not ok.any():
            continue
        loss = log_loss(y[ok].astype(int), pred.iloc[:, 1:4].to_numpy()[ok], labels=[0, 1, 2])
        log.info("direction %d-min setting %d: validation log-loss %.4f", horizon, i, loss)
        if loss < best_loss:
            best, best_loss = i, loss
    return best


def trade_frame(df: pd.DataFrame) -> pd.DataFrame:
    """CE and PE rows stacked, with side-specific strike columns mapped to generic names."""
    parts = []
    for side, is_ce in (("ce", 1.0), ("pe", 0.0)):
        mapping = {f"{side}_{f}": f for f in STRIKE_FIELDS}
        part = df[["ts", "day", *mapping, *P_COLS, f"{side}_profit"]].rename(columns=mapping)
        part = part.rename(columns={f"{side}_profit": "target"})
        # labels are True/False with gaps (no contract that minute) -> object dtype; make them 1.0/0.0/NaN
        part["target"] = part["target"].astype("float64")
        part["is_ce"], part["side"] = is_ce, side
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def walk_forward_trade(df_with_oof: pd.DataFrame, params: dict, first_month: date, rounds: int = ROUNDS,
                       step_months: int = 1) -> pd.DataFrame:
    st = trade_frame(df_with_oof)
    usable = st[P_COLS].notna().all(axis=1)
    out = []
    for m in _fold_starts(st.loc[usable, "day"], first_month, step_months):
        end = _add_months(m, step_months)
        train = st[(st["day"] < m) & usable & st["target"].notna()]
        test = st[(st["day"] >= m) & (st["day"] < end) & usable]
        if train.empty or test.empty:
            continue
        model = _fit(params, _train_frame(train, TRADE_FEATURES), train["target"].astype(int), rounds)
        out.append(test[["ts", "side"]].assign(p=model.predict(test[TRADE_FEATURES])))
    if not out:
        return pd.DataFrame(columns=["ts", "p_profit_ce", "p_profit_pe"])
    long = pd.concat(out, ignore_index=True)
    wide = long.pivot_table(index="ts", columns="side", values="p", aggfunc="first").reset_index()
    return wide.rename(columns={"ce": "p_profit_ce", "pe": "p_profit_pe"})


def select_trade_setting(df_with_oof: pd.DataFrame, grid: list[dict] | None = None, rounds: int = ROUNDS) -> int:
    grid = grid or TRADE_GRID
    known = df_with_oof[df_with_oof["day"] < TEST_START]
    st = trade_frame(known).set_index(["ts", "side"])["target"]
    best, best_auc = 0, -np.inf
    for i, params in enumerate(grid):
        pred = walk_forward_trade(known, params, VALID_START, rounds, SELECTION_STEP_MONTHS)
        long = pred.melt(id_vars="ts", value_vars=["p_profit_ce", "p_profit_pe"], var_name="side", value_name="p")
        long["side"] = long["side"].str[-2:]
        y = st.reindex(pd.MultiIndex.from_frame(long[["ts", "side"]])).to_numpy()
        ok = ~np.isnan(y) & long["p"].notna().to_numpy()
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            continue
        auc = roc_auc_score(y[ok], long["p"].to_numpy()[ok])
        log.info("trade setting %d: validation AUC %.4f", i, auc)
        if auc > best_auc:
            best, best_auc = i, auc
    return best


def run_walk_forward(df: pd.DataFrame, out_dir: Path, direction_grid: list[dict] | None = None,
                     trade_grid: list[dict] | None = None, rounds: int = ROUNDS) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    direction_grid, trade_grid = direction_grid or DIRECTION_GRID, trade_grid or TRADE_GRID
    chosen: dict = {}
    oof = None
    for h in (15, 30):
        i = select_direction_setting(df, h, direction_grid, rounds)
        chosen[f"direction_{h}"] = direction_grid[i]
        pred = walk_forward_direction(df, h, direction_grid[i], DIR_OOF_START, rounds).drop(columns="fold_month")
        oof = pred if oof is None else oof.merge(pred, on="ts", how="outer")
    with_oof = df.merge(oof, on="ts", how="left")
    j = select_trade_setting(with_oof, trade_grid, rounds)
    chosen["trade"] = trade_grid[j]
    trade = walk_forward_trade(with_oof, trade_grid[j], VALID_START, rounds)
    predictions = oof.merge(trade, on="ts", how="left")
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    (out_dir / "models.json").write_text(json.dumps(chosen, indent=2, default=str), encoding="utf-8")
    return out_dir
