"""LightGBM regressor on net return after costs; trade threshold chosen on validation only.

The test period is never read here: train_model() splits the data and keeps only train + validation.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from optagent.config import Settings
from optagent.ml.dataset import split_by_time
from optagent.ml.features import FEATURE_COLUMNS

log = logging.getLogger(__name__)

TRAIN_END = date(2024, 12, 31)
VAL_END = date(2025, 12, 31)
CLIP = (-1.0, 3.0)
MIN_TRADES = 30
THRESHOLD_QUANTILES = [q / 100 for q in range(80, 100)]
BASE_PARAMS = {"objective": "regression", "learning_rate": 0.03, "feature_fraction": 0.8, "bagging_fraction": 0.8,
               "bagging_freq": 1, "lambda_l2": 10.0, "seed": 42, "deterministic": True, "force_row_wise": True,
               "num_threads": 4, "verbosity": -1}
PARAM_GRID = [{**BASE_PARAMS, "num_leaves": leaves, "min_data_in_leaf": min_leaf}
              for leaves in (15, 31) for min_leaf in (200, 500)]


def train_labels(df: pd.DataFrame) -> pd.Series:
    """Clipped target, for fitting only: a few expiry-day outliers (+500%) must not dominate the loss."""
    return df["net_return"].clip(*CLIP)


def fit_lgbm(train: pd.DataFrame, val: pd.DataFrame, params: dict) -> lgb.Booster:
    dtrain = lgb.Dataset(train[FEATURE_COLUMNS], label=train_labels(train), free_raw_data=False)
    dval = lgb.Dataset(val[FEATURE_COLUMNS], label=val["net_return"], reference=dtrain)  # unclipped
    return lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def _best_per_decision(pred: np.ndarray, net_return: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"pred": pred, "ret": net_return, "g": groups})
    return frame.loc[frame.groupby("g", sort=False)["pred"].idxmax()]


def choose_threshold(pred: np.ndarray, net_return: np.ndarray, groups: np.ndarray,
                     min_trades: int = MIN_TRADES) -> float | None:
    """Prediction cut with the highest mean realised return on the best candidate per decision minute,
    among cuts that still leave at least `min_trades` trades. None when no cut qualifies."""
    best = _best_per_decision(pred, net_return, groups)
    if len(best) < min_trades:
        return None
    chosen, chosen_score = None, -np.inf
    for q in THRESHOLD_QUANTILES:
        th = float(np.quantile(best["pred"], q))
        sel = best[best["pred"] >= th]
        if len(sel) >= min_trades and sel["ret"].mean() > chosen_score:
            chosen, chosen_score = th, float(sel["ret"].mean())
    return chosen


def evaluate(df: pd.DataFrame, pred: np.ndarray, threshold: float, seeds: int = 20) -> dict:
    """Row-level check: the model's picks vs the same number of random candidate trades."""
    net = df["net_return"].to_numpy()
    best = _best_per_decision(pred, net, df["decision_ts"].to_numpy())
    sel = best[best["pred"] >= threshold]
    n = len(sel)
    rand_means, rand_wins = [], []
    rng = np.random.default_rng(0)
    for _ in range(seeds):
        if n == 0:
            break
        pick = net[rng.choice(len(net), size=n, replace=len(net) < n)]
        rand_means.append(float(pick.mean()))
        rand_wins.append(float((pick > 0).mean()))
    corr = float(np.corrcoef(pred, net)[0, 1]) if len(net) > 2 and np.std(pred) > 0 else float("nan")
    return {
        "model": {"trades": int(n), "mean_net_return": float(sel["ret"].mean()) if n else None,
                  "win_rate": float((sel["ret"] > 0).mean()) if n else None},
        "random": {"trades": int(n), "mean_net_return": float(np.mean(rand_means)) if rand_means else None,
                   "win_rate": float(np.mean(rand_wins)) if rand_wins else None},
        "correlation": corr,
    }


def train_model(df: pd.DataFrame, settings: Settings, out_dir: Path, grid: list[dict] | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, _ = split_by_time(df, TRAIN_END, VAL_END)  # the test part is discarded here on purpose
    best = None
    for params in grid or PARAM_GRID:
        model = fit_lgbm(train, val, params)
        pred = model.predict(val[FEATURE_COLUMNS], num_iteration=model.best_iteration)
        th = choose_threshold(pred, val["net_return"].to_numpy(), val["decision_ts"].to_numpy())
        if th is None:
            continue
        ev = evaluate(val, pred, th)
        score = ev["model"]["mean_net_return"]
        log.info("params %s: validation mean net return %.4f on %d trades", params, score, ev["model"]["trades"])
        if best is None or score > best[0]:
            best = (score, model, th, params, ev)
    result: dict = {"train_rows": len(train), "validation_rows": len(val),
                    "train_days": [str(train["day"].min()), str(train["day"].max())] if len(train) else None,
                    "validation_days": [str(val["day"].min()), str(val["day"].max())] if len(val) else None}
    if best is None:
        result["status"] = "no_threshold"
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        return result
    _, model, th, params, ev = best
    model.save_model(str(out_dir / "model.txt"), num_iteration=model.best_iteration)
    (out_dir / "threshold.json").write_text(json.dumps({"threshold": th, "params": params,
                                                        "best_iteration": model.best_iteration}, indent=2))
    (out_dir / "feature_columns.json").write_text(json.dumps(FEATURE_COLUMNS))
    importance = dict(sorted(zip(FEATURE_COLUMNS, model.feature_importance("gain").tolist()),
                             key=lambda kv: -kv[1]))
    result.update({"status": "ok", "threshold": th, "params": params, "best_iteration": model.best_iteration,
                   "validation": ev, "importance": importance})
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result
