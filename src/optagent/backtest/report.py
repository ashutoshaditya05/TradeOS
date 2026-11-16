"""Backtest metrics and report files. Every money figure is after costs unless it says gross."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from optagent.backtest.engine import BacktestResult


def _none_if_nan(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _group(trades: pd.DataFrame, key: pd.Series) -> dict:
    out = {}
    for k, g in trades.groupby(key):
        out[str(k)] = {"trades": int(len(g)), "net_pnl": float(g["net_pnl"].sum()),
                       "win_rate": float((g["net_pnl"] > 0).mean())}
    return out


def _regimes(trades: pd.DataFrame, daily: pd.DataFrame, vix_open: dict[date, float] | None) -> dict:
    if not vix_open or trades.empty:
        return {}
    days = [d for d in daily["day"] if d in vix_open]
    if not days:
        return {}
    values = pd.Series([vix_open[d] for d in days])
    q1, q2 = values.quantile(1 / 3), values.quantile(2 / 3)

    def label(d: date) -> str:
        v = vix_open.get(d)
        if v is None:
            return "unknown"
        return "low" if v <= q1 else ("mid" if v <= q2 else "high")

    return _group(trades, trades["entry_ts"].dt.date.map(label))


def summarize(result: BacktestResult, capital: float, vix_open: dict[date, float] | None = None) -> dict:
    t, d = result.trades, result.daily
    n = int(len(t))
    summary: dict = {"trades": n, "skipped": dict(result.skipped),
                     "exit_reasons": {k: int(v) for k, v in t["exit_reason"].value_counts().items()} if n else {}}
    if n == 0:
        summary.update({k: None for k in ("win_rate", "avg_win", "avg_loss", "payoff_ratio", "net_pnl", "gross_pnl",
                                          "total_costs", "return_pct", "max_drawdown", "max_drawdown_pct",
                                          "largest_loss", "profit_factor", "expectancy", "sharpe_daily")})
        summary.update({"by_underlying": {}, "by_month": {}, "by_regime": {}})
        return summary

    net = t["net_pnl"]
    wins, losses = net[net > 0], net[net < 0]
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None

    equity = capital + d["net_pnl"].cumsum()
    peak = pd.concat([pd.Series([capital]), equity]).cummax().iloc[1:].reset_index(drop=True)
    drawdown = peak - equity.reset_index(drop=True)
    dd_i = int(drawdown.idxmax()) if len(drawdown) else 0

    rets = d["net_pnl"] / d["start_equity"]
    sharpe = None
    if len(rets) >= 2 and rets.std(ddof=1) > 0:
        sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252))

    summary.update({
        "win_rate": float((net > 0).mean()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": (avg_win / abs(avg_loss)) if avg_win is not None and avg_loss is not None else None,
        "net_pnl": float(net.sum()),
        "gross_pnl": float(t["gross_pnl"].sum()),
        "total_costs": float(t["costs"].sum()),
        "return_pct": float(net.sum() / capital * 100),
        "max_drawdown": float(drawdown.max()) if len(drawdown) else 0.0,
        "max_drawdown_pct": float(drawdown.max() / peak.iloc[dd_i] * 100) if len(drawdown) else 0.0,
        "largest_loss": float(net.min()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "expectancy": float(net.mean()),
        "sharpe_daily": _none_if_nan(sharpe),
        "by_underlying": _group(t, t["underlying"]),
        "by_month": _group(t, t["entry_ts"].dt.strftime("%Y-%m")),
        "by_regime": _regimes(t, d, vix_open),
    })
    return summary


def _rs(x) -> str:
    return "n/a" if x is None else f"₹{x:,.0f}"


def _pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}%"


def _num(x, digits=2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _breakdown(title: str, groups: dict) -> list[str]:
    if not groups:
        return []
    lines = [f"## {title}", "", "| | Trades | Net P&L | Win rate |", "|---|---|---|---|"]
    for k, g in groups.items():
        lines.append(f"| {k} | {g['trades']} | {_rs(g['net_pnl'])} | {_pct(g['win_rate'] * 100)} |")
    return lines + [""]


def write_report(result: BacktestResult, summary: dict, out_dir: Path, params: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.trades.to_csv(out_dir / "trades.csv", index=False)
    result.daily.to_csv(out_dir / "daily.csv", index=False)
    s = summary
    lines = [
        "# Backtest summary", "",
        "All figures are after brokerage, STT, exchange charges, SEBI fee, stamp duty, GST and slippage.", "",
        "| Avg win | Avg loss | Payoff ratio (avg win ÷ avg loss) | Win rate | Trades |",
        "|---|---|---|---|---|",
        f"| {_rs(s.get('avg_win'))} | {_rs(s.get('avg_loss'))} | {_num(s.get('payoff_ratio'))} | "
        f"{_pct(None if s.get('win_rate') is None else s['win_rate'] * 100)} | {s['trades']} |", "",
        "| Net P&L | Return | Costs paid | Max drawdown | Largest loss |",
        "|---|---|---|---|---|",
        f"| {_rs(s.get('net_pnl'))} | {_pct(s.get('return_pct'), 2)} | {_rs(s.get('total_costs'))} | "
        f"{_rs(s.get('max_drawdown'))} ({_pct(s.get('max_drawdown_pct'))}) | {_rs(s.get('largest_loss'))} |", "",
        "| Profit factor | Expectancy per trade | Daily Sharpe (annualised) |",
        "|---|---|---|",
        f"| {_num(s.get('profit_factor'))} | {_rs(s.get('expectancy'))} | {_num(s.get('sharpe_daily'))} |", "",
    ]
    if s.get("exit_reasons"):
        lines += ["## Exits", "", "| Reason | Trades |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s["exit_reasons"].items()] + [""]
    lines += ["## Signals not traded", "", "| Reason | Count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s.get("skipped", {}).items() if v] + [""]
    lines += _breakdown("By index", s.get("by_underlying", {}))
    lines += _breakdown("By India VIX regime (at 09:15)", s.get("by_regime", {}))
    lines += _breakdown("By month", s.get("by_month", {}))
    if params:
        lines += ["## Run parameters", "", "| Parameter | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in params.items()] + [""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out_dir
