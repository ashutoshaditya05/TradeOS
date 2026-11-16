"""Honest model evaluation: plain verdict first, then model vs random entries vs ORB on 2025 and 2026."""

from __future__ import annotations

import json
import random
from pathlib import Path

from optagent.backtest.strategy import MinuteContext, Signal
from optagent.ml.strategy import is_decision_minute

PERIOD_TITLES = {"validation": "Validation (2025)", "test": "Test (2026)"}


class RandomStrategy:
    """Baseline: at each decision minute, buy a random ATM CE or PE with probability p."""

    name = "random"

    def __init__(self, p: float, seed: int):
        self.p = p
        self._rng = random.Random(seed)

    def signal(self, ctx: MinuteContext) -> Signal | None:
        if not is_decision_minute(ctx):
            return None
        if self._rng.random() >= self.p:
            return None
        return Signal(self._rng.choice(["CE", "PE"]), 0, "random")


def verdict(runs: dict | None) -> str:
    """PASSED only if, in BOTH validation and test, the model makes money after costs and beats random and ORB."""
    if not runs:
        return "NOT READY: no model could be trained with a tradable threshold (too few good trades in 2025)."
    problems = []
    for period, title in PERIOD_TITLES.items():
        r = runs.get(period)
        if not r:
            problems.append(f"{title}: not run")
            continue
        m = r["model"]["net_pnl"]
        if m <= 0:
            problems.append(f"{title}: the model loses money after costs (₹{m:,.0f})")
        for base in ("random", "orb"):
            if r[base]["net_pnl"] >= m:
                problems.append(f"{title}: does not beat {base} (₹{m:,.0f} vs ₹{r[base]['net_pnl']:,.0f})")
    if problems:
        return "NOT READY: " + "; ".join(problems) + ". Do not trade this model."
    t = runs["test"]["model"]
    return (f"PASSED: on unseen 2026 data the model made ₹{t['net_pnl']:,.0f} after costs over {t['trades']} trades "
            f"and beat both baselines in 2025 and 2026. Next step: paper trading, not real money.")


def _rs(x) -> str:
    return "n/a" if x is None else f"₹{x:,.0f}"


def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def write_model_report(out_dir: Path, train_result: dict, runs: dict | None, monthly: dict, calibration: list,
                       skipped: dict, params: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# ML model evaluation", "", f"**{verdict(runs)}**", ""]
    if runs:
        lines += ["All figures go through the same backtest engine, rules and costs. Random = same trade rate at "
                  "random decision minutes (average of several seeds). ORB = opening-range breakout baseline.", ""]
        for period, title in PERIOD_TITLES.items():
            r = runs.get(period)
            if not r:
                continue
            lines += [f"## {title}", "", "| | Trades | Win rate | Avg win | Avg loss | Net P&L after costs | Max drawdown |",
                      "|---|---|---|---|---|---|---|"]
            for name in ("model", "random", "orb"):
                s = r[name]
                lines.append(f"| {name} | {s['trades']:.0f} | {_pct(s['win_rate'])} | {_rs(s['avg_win'])} | "
                             f"{_rs(s['avg_loss'])} | {_rs(s['net_pnl'])} | {_rs(s['max_drawdown'])} |")
            lines.append("")
        if monthly:
            lines += ["## Model by month (test period)", "", "| Month | Trades | Net P&L | Win rate |", "|---|---|---|---|"]
            lines += [f"| {k} | {v['trades']} | {_rs(v['net_pnl'])} | {_pct(v['win_rate'])} |" for k, v in monthly.items()]
            lines.append("")
        if calibration:
            lines += ["## Calibration (test rows: predicted vs realised net return, 10 buckets)", "",
                      "| Bucket | Mean predicted | Mean realised | Rows |", "|---|---|---|---|"]
            lines += [f"| {c['bucket']} | {c['pred']:.4f} | {c['real']:.4f} | {c['rows']} |" for c in calibration]
            lines.append("")
        if skipped:
            lines += ["## Model signals not traded (test period)", "", "| Reason | Count |", "|---|---|"]
            lines += [f"| {k} | {v} |" for k, v in skipped.items() if v] + [""]
    if train_result.get("importance"):
        top = list(train_result["importance"].items())[:20]
        lines += ["## Most important inputs", "", "| Feature | Gain |", "|---|---|"]
        lines += [f"| {k} | {v:,.0f} |" for k, v in top] + [""]
    lines += ["## Training", "", "```", json.dumps({k: v for k, v in train_result.items() if k != "importance"},
                                                   indent=2, default=str), "```", ""]
    if params:
        lines += ["## Run parameters", "", "| Parameter | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in params.items()] + [""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir
