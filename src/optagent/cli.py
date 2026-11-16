"""Command-line entry point: optagent login | record | eod | backfill | status."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

from dataclasses import replace

from optagent.backtest.data import MarketData
from optagent.backtest.engine import run_backtest
from optagent.backtest.report import summarize, write_report
from optagent.backtest.strategy import OpeningRangeBreakout
from optagent.config import Settings, load_settings
from optagent.instruments import load_lot_sizes
from optagent.ml.dataset import build_dataset
from optagent.dhan.auth import Credentials, TokenProvider
from optagent.dhan.client import PATIENT_BACKOFFS, PATIENT_MIN_INTERVAL, DhanClient
from optagent.dhan.errors import DhanAccessError, DhanAuthError, DhanInputError
from optagent.eod import VIX_NAME, catch_up_eod, eod_done, run_eod
from optagent.health import FeedHealth, notify
from optagent.history import backfill_index, backfill_rolling
from optagent.market_calendar import holidays_known_for, is_trading_day
from optagent.power import keep_awake
from optagent.recorder import Recorder
from optagent.storage import ParquetStore

log = logging.getLogger("optagent")

DEFAULT_SETTINGS = Path(__file__).resolve().parents[2] / "config" / "settings.toml"
DATASETS = ("snapshots", "index_1m", "option_1m", "rolling_1m")
EOD_DELAY = timedelta(minutes=5)  # let Dhan finalise the last candles before fetching


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="optagent", description="Options agent data layer")
    p.add_argument("--settings", default=None, help="path to settings.toml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("login", help="log in to Dhan and check the Data API subscription")
    r = sub.add_parser("record", help="record today's option chain every minute, then save candles")
    r.add_argument("--date", type=date.fromisoformat, default=None)
    r.add_argument("--force", action="store_true", help="run even if the recorder was stopped earlier today")
    e = sub.add_parser("eod", help="save 1-minute candles for a day")
    e.add_argument("--date", type=date.fromisoformat, required=True)
    b = sub.add_parser("backfill", help="download history (resumable)")
    b.add_argument("what", choices=["index", "rolling"])
    b.add_argument("--underlying", choices=["NIFTY", "BANKNIFTY", "SENSEX", "VIX", "ALL"], default="ALL")
    b.add_argument("--start", type=date.fromisoformat, default=None)
    b.add_argument("--end", type=date.fromisoformat, default=None)
    b.add_argument("--force", action="store_true", help="allow running during market hours")
    b.add_argument("--offsets", type=int, default=None, help="strikes each side of ATM (rolling; default from settings)")
    b.add_argument("--allow-empty", action="store_true", help="accept long runs of empty answers (old SENSEX data)")
    b.add_argument("--retry-empty", action="store_true", help="re-download chunks that were saved empty")
    sub.add_parser("status", help="show feed health and what data is stored")
    sub.add_parser("refresh-instruments", help="download current option lot sizes from Dhan")
    sub.add_parser("scalp-train", help="walk-forward scalp models, thresholds on 2024-25, one honest 2026 test")
    sd = sub.add_parser("scalp-dataset", help="build (or extend) the cached scalp training rows")
    sd.add_argument("--start", type=date.fromisoformat, default=None)
    sd.add_argument("--end", type=date.fromisoformat, default=None)
    tr = sub.add_parser("train", help="train the ML model and evaluate it on 2025 (validation) and 2026 (test)")
    tr.add_argument("--underlying", choices=["NIFTY"], default="NIFTY")
    bd = sub.add_parser("build-dataset", help="build (or extend) the cached ML training rows")
    bd.add_argument("--underlying", choices=["NIFTY"], default="NIFTY")
    bd.add_argument("--start", type=date.fromisoformat, default=None)
    bd.add_argument("--end", type=date.fromisoformat, default=None)
    bt = sub.add_parser("backtest", help="replay history with a strategy and the fixed risk rules")
    bt.add_argument("--strategy", choices=["orb", "model"], default="orb")
    bt.add_argument("--model-dir", type=Path, default=None, help="trained model folder (default data/ml/model/<index>)")
    bt.add_argument("--underlying", choices=["NIFTY", "SENSEX", "BANKNIFTY", "ALL"], default="NIFTY")
    bt.add_argument("--start", type=date.fromisoformat, default=None)
    bt.add_argument("--end", type=date.fromisoformat, default=None)
    bt.add_argument("--capital", type=float, default=None)
    bt.add_argument("--cost-mode", choices=["current", "historical"], default=None)
    return p


def _setup_logging(s: Settings) -> None:
    logs = s.project_root / "logs"
    logs.mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(logs / f"optagent-{date.today():%Y-%m-%d}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(ch)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _build_client(s: Settings, patient: bool = False) -> tuple[TokenProvider, DhanClient]:
    load_dotenv(s.project_root / ".env")
    creds = Credentials.from_env(os.environ)
    http = httpx.Client(timeout=30)
    tokens = TokenProvider(creds, s.project_root / ".dhan_token.json", http)
    if patient:  # bulk downloads: slower pace, long waits when Dhan says "too many requests"
        return tokens, DhanClient(creds.client_id, tokens, http, backoffs=PATIENT_BACKOFFS,
                                  min_interval=PATIENT_MIN_INTERVAL)
    return tokens, DhanClient(creds.client_id, tokens, http)


def _now(s: Settings) -> datetime:
    return datetime.now(s.timezone)


# -- commands ---------------------------------------------------------------------


def cmd_login(s: Settings) -> int:
    tokens, client = _build_client(s)
    tokens.refresh()
    expires = tokens.expires_at()
    print(f"Token OK, expires {expires.astimezone(s.timezone):%Y-%m-%d %H:%M} IST" if expires
          else "Token OK (manual token; expiry unknown)")
    nifty = s.indices["NIFTY"]
    expiries = client.expiry_list(nifty.security_id, nifty.underlying_seg)
    print("NIFTY expiries:", ", ".join(e.isoformat() for e in expiries[:3]))
    return 0


def _halted_reason(status_path: Path, day: date) -> str | None:
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        if data.get("halted") and datetime.fromisoformat(data["updated_at"]).date() == day:
            return str(data["halted"])
    except (OSError, ValueError, KeyError):
        pass
    return None


def cmd_record(s: Settings, day: date | None, force: bool = False) -> int:
    day = day or _now(s).date()
    status_path = s.data_dir / "_status" / "recorder.json"
    reason = None if force else _halted_reason(status_path, day)
    if reason:
        # Do not log in again and again (the scheduled task re-checks every 10 minutes): that could lock the account.
        print(f"Recorder was stopped earlier today ({reason}). Fix the cause, then run: uv run optagent record --force")
        return 0
    if not holidays_known_for(day.year, s):
        msg = (f"NSE holiday list for {day.year} is missing in config/holidays.toml; "
               f"holidays would be recorded as normal days. Please add it.")
        log.warning(msg)
        notify("Holiday list missing", msg)
    _, client = _build_client(s)
    store = ParquetStore(s.data_dir)
    health = FeedHealth(status_path, s.stale_after_failures, s.frozen_after_minutes)
    failures = 0
    with keep_awake():
        Recorder(s, client, store, health, now=lambda: _now(s), sleep=time.sleep).run_day(day)
        first = next(iter(s.indices))
        eod_needed = not (store.exists("index_1m", {"idx": first, "day": day.isoformat()}, "data")
                          and eod_done(day, s, store))
        if is_trading_day(day, s) and eod_needed:
            eod_at = datetime.combine(day, s.market_close, tzinfo=s.timezone) + EOD_DELAY
            wait = (eod_at - _now(s)).total_seconds()
            if wait > 0:
                log.info("waiting %.0f s before end-of-day candles", wait)
                time.sleep(wait)
            failures += run_eod(day, s, client, store)["failures"]
        for _, result in catch_up_eod(s, client, store, day):
            failures += result["failures"]
    if failures:
        msg = f"{failures} candle download(s) failed (day {day} or catch-up); see logs/"
        log.error(msg)
        notify("End-of-day data incomplete", msg)
        return 1
    return 0


def cmd_eod(s: Settings, day: date) -> int:
    _, client = _build_client(s)
    print(run_eod(day, s, client, ParquetStore(s.data_dir)))
    return 0


def cmd_backfill(s: Settings, what: str, underlying: str, start: date | None, end: date | None,
                 force: bool = False, allow_empty: bool = False, retry_empty: bool = False,
                 offsets: int | None = None) -> int:
    if what == "rolling" and underlying == "VIX":
        print("VIX has no options; use: optagent backfill index --underlying VIX", file=sys.stderr)
        return 2
    now = _now(s)
    busy_until = (datetime.combine(now.date(), s.market_close) + EOD_DELAY).time()
    if not force and is_trading_day(now.date(), s) and clock_time(9, 0) <= now.time() <= busy_until:
        print(f"Backfill shares Dhan's rate limit with the live recorder, so it does not run during market hours "
              f"(09:00-{busy_until:%H:%M} on trading days). Run it in the evening or on a holiday, or pass --force.",
              file=sys.stderr)
        return 2
    end = end or now.date()
    start = start or end - timedelta(days=365 * s.backfill_years)
    _, client = _build_client(s, patient=True)
    store = ParquetStore(s.data_dir)
    names = list(s.indices) if underlying in ("ALL", "VIX") else [underlying]
    if underlying == "VIX":
        names = []
    if what == "index":
        for name in names:
            n = backfill_index(name, s.indices[name].security_id, start, end, client, store)
            print(f"{name}: {n} index rows")
        if underlying in ("ALL", "VIX"):
            n = backfill_index(VIX_NAME, s.vix_security_id, start, end, client, store)
            print(f"{VIX_NAME}: {n} index rows")
    else:
        for name in names:
            n = backfill_rolling(s.indices[name], start, end, s.rolling_offsets if offsets is None else offsets,
                                 client, store,
                                 allow_empty=allow_empty, retry_empty=retry_empty)
            print(f"{name}: {n} rolling rows")
    return 0


STRATEGIES = {"orb": OpeningRangeBreakout}


def cmd_refresh_instruments(s: Settings) -> int:
    lots = load_lot_sizes(s, httpx.Client(timeout=120), _now(s).date(), max_age_days=0)
    for name, lot in lots.items():
        print(f"{name}: lot size {lot}")
    return 0


def make_strategy(s: Settings, name: str, underlying: str, md: MarketData, lots: dict[str, int], start: date,
                  end: date, model_dir: Path | None = None):
    if name != "model":
        return STRATEGIES[name]()
    from optagent.ml.strategy import ModelStrategy

    folder = model_dir or ml_dir(s) / "model" / underlying
    trading = set(md.trading_days(underlying, start - timedelta(days=10), end + timedelta(days=10)))
    return ModelStrategy.from_dir(folder, s, lots[underlying], md, trading)


def cmd_backtest(s: Settings, strategy_name: str, underlying: str, start: date | None, end: date | None,
                 capital: float | None, cost_mode: str | None, model_dir: Path | None = None) -> int:
    today = _now(s).date()
    end = end or today
    start = start or end - timedelta(days=365 * s.backfill_years)
    if capital is not None:
        s = replace(s, risk=replace(s.risk, capital=capital))
    if cost_mode is not None:
        s = replace(s, costs=replace(s.costs, cost_mode=cost_mode))
    underlyings = list(s.indices) if underlying == "ALL" else [underlying]
    md = MarketData(ParquetStore(s.data_dir))
    if not any(md.trading_days(u, start, end) for u in underlyings):
        print(f"No option data for this range yet ({start}..{end}, {', '.join(underlyings)}).")
        return 1
    lots = load_lot_sizes(s, httpx.Client(timeout=120), today)
    if strategy_name == "model" and len(underlyings) != 1:
        print("The model strategy runs on one index at a time (use --underlying NIFTY).", file=sys.stderr)
        return 2
    strategy = make_strategy(s, strategy_name, underlyings[0], md, lots, start, end, model_dir)
    result = run_backtest(md, strategy, s, lots, start, end, underlyings)
    vix_open = {}
    for d in result.daily["day"]:
        vix = md.index_bars("INDIAVIX", d)
        if not vix.empty:
            vix_open[d] = float(vix["open"].iloc[0])
    summary = summarize(result, s.risk.capital, vix_open)
    out = s.project_root / "reports" / f"backtest-{strategy_name}-{datetime.now():%Y%m%d-%H%M%S}"
    params = {"strategy": strategy_name, "underlyings": ", ".join(underlyings), "range": f"{start} .. {end}",
              "capital": f"₹{s.risk.capital:,.0f}", "risk per trade": f"{s.risk.max_risk_per_trade_pct}%",
              "stop loss": f"{s.risk.stop_loss_pct}%", "max daily loss": f"{s.risk.max_daily_loss_pct}%",
              "cost mode": s.costs.cost_mode, "lot sizes": ", ".join(f"{u} {lots[u]}" for u in underlyings),
              "trading days": len(result.daily)}
    write_report(result, summary, out, params)

    def rs(x):
        return "n/a" if x is None else f"Rs {x:,.0f}"

    print(f"Trades: {summary['trades']} over {len(result.daily)} trading days")
    if summary["trades"]:
        print(f"Avg win {rs(summary['avg_win'])} | Avg loss {rs(summary['avg_loss'])} | "
              f"Win rate {summary['win_rate'] * 100:.1f}%")
        print(f"Net P&L after costs {rs(summary['net_pnl'])} ({summary['return_pct']:.2f}%) | "
              f"Costs paid {rs(summary['total_costs'])} | Max drawdown {rs(summary['max_drawdown'])}")
    skipped = {k: v for k, v in summary["skipped"].items() if v}
    if skipped:
        print("Signals not traded:", ", ".join(f"{k} {v}" for k, v in skipped.items()))
    print(f"Report: {out}")
    return 0


def ml_dir(s: Settings) -> Path:
    return s.data_dir / "ml"


def _brief(summary: dict) -> dict:
    return {"trades": summary["trades"], "net": summary.get("net_pnl") or 0.0, "win_rate": summary.get("win_rate"),
            "avg_win": summary.get("avg_win"), "avg_loss": summary.get("avg_loss"),
            "max_drawdown": summary.get("max_drawdown")}


def _sim_brief(trades: pd.DataFrame) -> dict:
    net = trades["net"] if len(trades) else pd.Series(dtype=float)
    return {"trades": int(len(trades)), "net": float(net.sum()), "win_rate": float((net > 0).mean()) if len(net) else None,
            "avg_win": float(net[net > 0].mean()) if (net > 0).any() else None,
            "avg_loss": float(net[net < 0].mean()) if (net < 0).any() else None}


def cmd_scalp_train(s: Settings) -> int:
    import json

    from optagent.ml.scalp_dataset import build_scalp_dataset
    from optagent.ml.scalp_report import ablation, direction_metrics, scalp_verdict, write_scalp_report
    from optagent.ml.scalp_select import choose_thresholds, gate, momentum_baseline, random_baseline
    from optagent.ml.scalp_strategy import ScalpStrategy
    from optagent.ml.walkforward import TEST_START, VALID_START, run_walk_forward

    today = _now(s).date()
    start = today - timedelta(days=365 * s.backfill_years)
    lots = load_lot_sizes(s, httpx.Client(timeout=120), today)
    lot = lots["NIFTY"]
    md = MarketData(ParquetStore(s.data_dir))
    df = build_scalp_dataset(md, "NIFTY", start, today, s, lot, ml_dir(s) / "dataset")
    log.info("scalp dataset: %d rows; running walk-forward", len(df))
    wf_dir = run_walk_forward(df, ml_dir(s) / "scalp" / "walkforward")
    preds = pd.read_parquet(wf_dir / "predictions.parquet")
    preds["ts"] = pd.to_datetime(preds["ts"]).dt.tz_convert("Asia/Kolkata")
    merged = df.merge(preds, on="ts", how="inner").sort_values("ts", kind="stable").reset_index(drop=True)
    th = choose_thresholds(df, preds, s, lot)
    periods = {"validation": (VALID_START, TEST_START), "test": (TEST_START, today + timedelta(days=1))}
    metrics = []
    for h in (15, 30):
        majority = int(df.loc[df["day"] < VALID_START, f"dir_{h}"].mode().iloc[0])
        for name, (a_day, b_day) in periods.items():
            part = merged[(merged["day"] >= a_day) & (merged["day"] < b_day)]
            metrics.append(direction_metrics(part, h, majority).assign(period=name))
    metrics = pd.concat(metrics, ignore_index=True)
    models = json.loads((wf_dir / "models.json").read_text())
    abl = ablation(df, models["direction_30"])
    out = s.project_root / "reports" / f"scalp-NIFTY-{datetime.now():%Y%m%d-%H%M%S}"
    params = {"rows": len(df), "lot size": lot, "lots per trade": s.risk.fixed_lots, "stop points": s.risk.stop_points,
              "lock": f"+{s.risk.lock_points:.0f} at +{s.risk.lock_trigger_points:.0f}, trail {s.risk.trail_points:.0f}",
              "capital": f"₹{s.risk.capital:,.0f}", "validation": "2024-01..2025-12", "test": f"2026-01..{today}",
              "direction settings": json.dumps(models["direction_30"].get("num_leaves")), "cost mode": s.costs.cost_mode}
    results: dict = {"thresholds": th}
    trades_out = []
    if th is not None:
        for name, (a_day, b_day) in periods.items():
            eng = run_backtest(md, ScalpStrategy(preds, th["a"], th["b"]), s, lots, a_day, b_day, ["NIFTY"])
            rows_p = merged[(merged["day"] >= a_day) & (merged["day"] < b_day)].reset_index(drop=True)
            take, _ = gate(rows_p, th["a"], th["b"])
            rnd = random_baseline(rows_p, float(take.mean()) if len(take) else 0.0, s, lot)
            mom = _sim_brief(momentum_baseline(rows_p, take, s, lot))
            orb = summarize(run_backtest(md, OpeningRangeBreakout(), s, lots, a_day, b_day, ["NIFTY"]), s.risk.capital)
            results[name] = {"model": _brief(summarize(eng, s.risk.capital)), "random": rnd, "momentum": mom,
                             "orb": _brief(orb)}
            trades_out.append(eng.trades.assign(period=name))
            log.info("%s: model %s | random %s | momentum %s | orb %s", name, results[name]["model"]["net"],
                     rnd["net"], mom["net"], results[name]["orb"]["net"])
    trades = pd.concat(trades_out, ignore_index=True) if trades_out else pd.DataFrame()
    write_scalp_report(out, results, trades, metrics, abl, params)
    print(console_text(scalp_verdict(results)))
    print(f"Report: {out}")
    return 0 if th is not None else 1


def cmd_scalp_dataset(s: Settings, start: date | None, end: date | None) -> int:
    from optagent.ml.scalp_dataset import build_scalp_dataset

    today = _now(s).date()
    end = end or today
    start = start or end - timedelta(days=365 * s.backfill_years)
    lots = load_lot_sizes(s, httpx.Client(timeout=120), today)
    md = MarketData(ParquetStore(s.data_dir))
    df = build_scalp_dataset(md, "NIFTY", start, end, s, lots["NIFTY"], ml_dir(s) / "dataset")
    if df.empty:
        print(f"No scalp rows for {start}..{end}")
        return 1
    print(f"NIFTY scalp: {len(df):,} rows over {df['day'].nunique()} days")
    for year, n in df.groupby(df["ts"].dt.year).size().items():
        print(f"  {year}: {n:,}")
    return 0


def cmd_build_dataset(s: Settings, underlying: str, start: date | None, end: date | None) -> int:
    today = _now(s).date()
    end = end or today
    start = start or end - timedelta(days=365 * s.backfill_years)
    lots = load_lot_sizes(s, httpx.Client(timeout=120), today)
    md = MarketData(ParquetStore(s.data_dir))
    df = build_dataset(md, underlying, start, end, s, lots[underlying], ml_dir(s) / "dataset")
    if df.empty:
        print(f"No rows for {underlying} {start}..{end}")
        return 1
    per_year = df.groupby(pd.to_datetime(df["decision_ts"]).dt.year).size()
    print(f"{underlying}: {len(df):,} rows over {df['day'].nunique()} days")
    for year, n in per_year.items():
        print(f"  {year}: {n:,}")
    return 0


def console_text(text: str) -> str:
    """The Windows console (cp1252) cannot print the rupee sign; reports on disk keep it."""
    return text.replace("₹", "Rs ")


def _pick(summary: dict) -> dict:
    keys = ("net_pnl", "trades", "win_rate", "avg_win", "avg_loss", "max_drawdown", "max_drawdown_pct")
    out = {k: summary.get(k) for k in keys}
    out["net_pnl"] = out["net_pnl"] or 0.0
    out["max_drawdown"] = out["max_drawdown"] or 0.0
    return out


def _average(summaries: list[dict]) -> dict:
    out = {}
    for k in ("net_pnl", "trades", "win_rate", "avg_win", "avg_loss", "max_drawdown", "max_drawdown_pct"):
        vals = [s[k] for s in summaries if s.get(k) is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    out["net_pnl"] = out["net_pnl"] or 0.0
    out["max_drawdown"] = out["max_drawdown"] or 0.0
    out["trades"] = out["trades"] or 0.0
    return out


def cmd_train(s: Settings, underlying: str) -> int:
    import lightgbm as lgb

    from optagent.ml.dataset import split_by_time
    from optagent.ml.features import FEATURE_COLUMNS
    from optagent.ml.report import RandomStrategy, verdict, write_model_report
    from optagent.ml.strategy import ModelStrategy
    from optagent.ml.train import TRAIN_END, VAL_END, train_model

    today = _now(s).date()
    start = today - timedelta(days=365 * s.backfill_years)
    lots = load_lot_sizes(s, httpx.Client(timeout=120), today)
    md = MarketData(ParquetStore(s.data_dir))
    df = build_dataset(md, underlying, start, today, s, lots[underlying], ml_dir(s) / "dataset")
    model_dir = ml_dir(s) / "model" / underlying
    log.info("training on %d rows", len(df))
    res = train_model(df, s, model_dir)
    out = s.project_root / "reports" / f"model-{underlying}-{datetime.now():%Y%m%d-%H%M%S}"
    params = {"underlying": underlying, "capital": f"₹{s.risk.capital:,.0f}", "lot size": lots[underlying],
              "train": f"{df['day'].min()} .. {TRAIN_END}", "validation": f"{TRAIN_END + timedelta(days=1)} .. {VAL_END}",
              "test": f"{VAL_END + timedelta(days=1)} .. {today}", "rows": len(df), "cost mode": s.costs.cost_mode}
    if res["status"] != "ok":
        write_model_report(out, res, None, {}, [], {}, params)
        print(console_text(verdict(None)))
        print(f"Report: {out}")
        return 1
    trading = set(md.trading_days(underlying, start, today + timedelta(days=10)))
    periods = {"validation": (TRAIN_END + timedelta(days=1), VAL_END + timedelta(days=1)),
               "test": (VAL_END + timedelta(days=1), today + timedelta(days=1))}
    runs, monthly, skipped = {}, {}, {}
    for period, (a, b) in periods.items():
        model = ModelStrategy.from_dir(model_dir, s, lots[underlying], md, trading)
        rm = run_backtest(md, model, s, lots, a, b, [underlying])
        sm = summarize(rm, s.risk.capital)
        orb = summarize(run_backtest(md, OpeningRangeBreakout(), s, lots, a, b, [underlying]), s.risk.capital)
        rate = min(1.0, max(sm["trades"], 1) / max(1, len(rm.daily) * 63))
        rand = [summarize(run_backtest(md, RandomStrategy(rate, seed), s, lots, a, b, [underlying]), s.risk.capital)
                for seed in (1, 2, 3)]
        runs[period] = {"model": _pick(sm), "random": _average(rand), "orb": _pick(orb)}
        log.info("%s: model %s | random %s | orb %s", period, runs[period]["model"]["net_pnl"],
                 runs[period]["random"]["net_pnl"], runs[period]["orb"]["net_pnl"])
        if period == "test":
            monthly, skipped = sm["by_month"], rm.skipped
    _, _, test_rows = split_by_time(df, TRAIN_END, VAL_END)
    calibration = []
    if len(test_rows):
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        cal = test_rows.assign(pred=booster.predict(test_rows[FEATURE_COLUMNS]))
        cal["bucket"] = pd.qcut(cal["pred"], 10, labels=False, duplicates="drop")
        for b, g in cal.groupby("bucket"):
            calibration.append({"bucket": int(b) + 1, "pred": float(g["pred"].mean()),
                                "real": float(g["net_return"].mean()), "rows": int(len(g))})
    write_model_report(out, res, runs, monthly, calibration, skipped, params)
    print(console_text(verdict(runs)))
    for period in ("validation", "test"):
        r = runs[period]
        print(f"{period}: model {r['model']['trades']:.0f} trades, net Rs {r['model']['net_pnl']:,.0f} | "
              f"random Rs {r['random']['net_pnl']:,.0f} | ORB Rs {r['orb']['net_pnl']:,.0f}")
    print(f"Report: {out}")
    return 0


def _dataset_summary(data_dir: Path, dataset: str) -> str:
    folder = data_dir / dataset
    if dataset == "rolling_1m":
        files = sorted(folder.glob("idx=*/flag=*/code=*/*.parquet"))
        if not files:
            return "no data"
        chunks = sorted(f.name[:8] for f in files)
        return f"{len(files)} files, chunks {chunks[0]}..{chunks[-1]}"
    days = sorted({p.name[4:] for p in folder.glob("idx=*/day=*")})
    if not days:
        return "no data"
    return f"{len(list(folder.glob('idx=*/day=*')))} partitions, {days[0]}..{days[-1]}"


def cmd_status(s: Settings) -> int:
    status = s.data_dir / "_status" / "recorder.json"
    if status.exists():
        print(json.dumps(json.loads(status.read_text(encoding="utf-8")), indent=2))
    else:
        print("recorder status: not run yet")
    for ds in DATASETS:
        print(f"{ds:11s} {_dataset_summary(s.data_dir, ds)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    s = load_settings(Path(args.settings) if args.settings else DEFAULT_SETTINGS)
    _setup_logging(s)
    try:
        if args.command == "login":
            return cmd_login(s)
        if args.command == "record":
            return cmd_record(s, args.date, args.force)
        if args.command == "eod":
            return cmd_eod(s, args.date)
        if args.command == "backfill":
            return cmd_backfill(s, args.what, args.underlying, args.start, args.end,
                                args.force, args.allow_empty, args.retry_empty, args.offsets)
        if args.command == "scalp-train":
            return cmd_scalp_train(s)
        if args.command == "scalp-dataset":
            return cmd_scalp_dataset(s, args.start, args.end)
        if args.command == "train":
            return cmd_train(s, args.underlying)
        if args.command == "build-dataset":
            return cmd_build_dataset(s, args.underlying, args.start, args.end)
        if args.command == "refresh-instruments":
            return cmd_refresh_instruments(s)
        if args.command == "backtest":
            return cmd_backtest(s, args.strategy, args.underlying, args.start, args.end, args.capital,
                                args.cost_mode, args.model_dir)
        return cmd_status(s)
    except DhanAccessError as exc:
        print(f"Data API not subscribed on this Dhan account (or segment not active): {exc}", file=sys.stderr)
        return 2
    except DhanAuthError as exc:
        print(f"Dhan login failed: {exc}. Check DHAN_CLIENT_ID / DHAN_PIN / DHAN_TOTP_SECRET in .env",
              file=sys.stderr)
        return 2
    except DhanInputError as exc:
        print(f"Dhan rejected the request {exc}. Nothing was saved for it; re-run once fixed "
              f"(see logs/ for the exact call).", file=sys.stderr)
        return 2
    except ValueError as exc:
        if "DHAN_" in str(exc):
            print(f"Setup problem: {exc}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
