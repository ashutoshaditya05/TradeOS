"""Scalp evaluation: plain verdict, model vs baselines, direction accuracy, which feature groups matter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss

from optagent.ml.scalp_dataset import DIRECTION_FEATURES, SCALP_FEATURE_GROUPS
from optagent.ml.walkforward import SELECTION_STEP_MONTHS, TEST_START, VALID_START, walk_forward_direction

BASELINES = ("random", "momentum", "orb")


def scalp_verdict(results: dict) -> str:
    if not results.get("thresholds"):
        return ("NOT READY: no threshold pair made money on 2024-2025 with at least 60 trades and a positive "
                "pessimistic (bootstrap) estimate. Do not trade this model.")
    test = results.get("test") or {}
    m = test.get("model", {}).get("net")
    if m is None:
        return "NOT READY: the test period was not run."
    problems = []
    if m <= 0:
        problems.append(f"on unseen 2026 data it loses money after costs (₹{m:,.0f})")
    for base in BASELINES:
        b = test.get(base, {}).get("net")
        if b is not None and b >= m:
            problems.append(f"it does not beat the {base} baseline (₹{m:,.0f} vs ₹{b:,.0f})")
    if problems:
        return "NOT READY: " + "; ".join(problems) + ". Do not trade this model."
    t = test["model"]
    return (f"PASSED: on unseen 2026 data it made ₹{m:,.0f} after costs over {t['trades']} trades and beat random, "
            f"momentum and ORB. Next step: paper trading, not real money.")


def _momentum_class(ret: np.ndarray, band: np.ndarray) -> np.ndarray:
    return np.where(ret > band, 2, np.where(ret < -band, 0, 1))


def direction_metrics(df: pd.DataFrame, horizon: int, majority_class: int) -> pd.DataFrame:
    """One row: model vs 'always the most common class' vs 'same as the last h-minute move'."""
    cols = [f"p{horizon}_down", f"p{horizon}_side", f"p{horizon}_up"]
    ok = df[f"dir_{horizon}"].notna() & df[cols].notna().all(axis=1)
    d = df[ok]
    y = d[f"dir_{horizon}"].astype(int).to_numpy()
    p = d[cols].to_numpy(float)
    pred = p.argmax(axis=1)
    mom = _momentum_class(d[f"ret_{horizon}"].to_numpy(float), d[f"band_{horizon}"].to_numpy(float))
    return pd.DataFrame([{
        "horizon": horizon, "rows": int(len(d)),
        "model_accuracy": float((pred == y).mean()) if len(d) else np.nan,
        "model_balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(d) else np.nan,
        "model_log_loss": float(log_loss(y, p, labels=[0, 1, 2])) if len(d) else np.nan,
        "majority_accuracy": float((y == majority_class).mean()) if len(d) else np.nan,
        "momentum_accuracy": float((mom == y).mean()) if len(d) else np.nan,
    }])


def ablation(df: pd.DataFrame, params: dict, horizon: int = 30, rounds: int = 300) -> dict[str, float]:
    """Validation log-loss change when one direction feature group is removed (positive = the group helped)."""
    known = df[df["day"] < TEST_START]
    labels = known.set_index("ts")[f"dir_{horizon}"]

    def score(features: list[str]) -> float:
        pred = walk_forward_direction(known, horizon, params, VALID_START, rounds, SELECTION_STEP_MONTHS, features)
        y = labels.reindex(pred["ts"]).to_numpy()
        ok = ~np.isnan(y)
        return float(log_loss(y[ok].astype(int), pred.iloc[:, 1:4].to_numpy()[ok], labels=[0, 1, 2]))

    full = score(DIRECTION_FEATURES)
    out = {}
    for group in ("price_action", "smc", "chain"):
        without = [c for c in DIRECTION_FEATURES if c not in set(SCALP_FEATURE_GROUPS[group])]
        out[group] = score(without) - full
    return out


def _rs(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"₹{x:,.0f}"


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.1f}%"


def _period_table(title: str, r: dict) -> list[str]:
    lines = [f"## {title}", "", "| | Trades | Win rate | Avg win | Avg loss | Net P&L after costs | Max drawdown |",
             "|---|---|---|---|---|---|---|"]
    for name in ("model", *BASELINES):
        s = r.get(name)
        if not s:
            continue
        net = _rs(s.get("net"))
        if name == "random" and s.get("net_std") is not None:
            net += f" (± {_rs(s['net_std'])})"
        lines.append(f"| {name} | {s.get('trades', 0):.0f} | {_pct(s.get('win_rate'))} | {_rs(s.get('avg_win'))} | "
                     f"{_rs(s.get('avg_loss'))} | {net} | {_rs(s.get('max_drawdown'))} |")
    return lines + [""]


def write_scalp_report(out_dir: Path, results: dict, trades: pd.DataFrame, metrics: pd.DataFrame, ablation: dict,
                       params: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# NIFTY scalp model evaluation", "", f"**{scalp_verdict(results)}**", "",
             "Every trade: 1-strike ITM option, 4 lots, stop 15 points, lock +20 at +30 then trail 10, max 30 minutes, "
             "all costs. Random = same trade rate at random minutes and sides (mean ± spread over 20 seeds). "
             "Momentum = the model's minutes, side from NIFTY's last 15-minute move. ORB = opening-range breakout.", ""]
    if results.get("test"):
        lines += _period_table("Test (2026, unseen, run once)", results["test"])
    if results.get("validation"):
        lines += _period_table("Validation (2024-2025, used to choose the thresholds, so flattering)",
                               results["validation"])
    th = results.get("thresholds")
    lines += ["## Thresholds", "", "```", json.dumps(th, indent=2, default=str) if th else "none qualified", "```", ""]
    if metrics is not None and len(metrics):
        lines += ["## Direction accuracy (out-of-fold)", "", metrics.round(4).to_markdown(index=False), ""]
    if ablation:
        lines += ["## Which ideas matter (validation log-loss increase when a group is removed; > 0 = it helped)", "",
                  "| Group | Change |", "|---|---|"]
        lines += [f"| {g} | {v:+.5f} |" for g, v in ablation.items()] + [""]
    if params:
        lines += ["## Run parameters", "", "| Parameter | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in params.items()] + [""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    trades.to_csv(out_dir / "trades.csv", index=False, encoding="utf-8-sig")
    return out_dir
