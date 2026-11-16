"""Training rows: one per (decision minute, candidate contract) = features at t + the real outcome after t."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from optagent.config import Settings, exchange_of
import hashlib
import json
from dataclasses import asdict

from optagent.ml.features import (FEATURE_COLUMNS, FEATURE_VERSION, DayData, candidate_features, expiry_for,
                                  index_features)
from optagent.ml.labels import DECISION_END, DECISION_START, DECISION_STEP_MIN, LABEL_COLUMNS, build_labels

log = logging.getLogger(__name__)

LABEL_ONLY_COLUMNS = ["entry_ts", "entry_price", "exit_ts", "exit_price", "exit_reason", "net_return"]
MAX_NAN_SHARE = 0.4
VIX_NAME = "INDIAVIX"


def build_day(md, underlying: str, day: date, prev_day: date | None, settings: Settings, lot_size: int,
              trading_days: set[date]) -> pd.DataFrame:
    exchange = exchange_of(settings.indices[underlying])
    labels = build_labels(md, underlying, day, settings, lot_size, exchange)
    if labels.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS + FEATURE_COLUMNS + ["day"])
    dd = DayData(underlying, day, md.index_bars(underlying, day), md.contract_bars(underlying, day),
                 md.index_bars(underlying, prev_day) if prev_day else None, md.index_bars(VIX_NAME, day),
                 expiry_for(day, underlying, trading_days, settings.holidays), lot_size, settings.risk.capital,
                 settings.risk.max_risk_per_trade_pct)
    feats = []
    for t, group in labels.groupby("decision_ts", sort=False):
        base = index_features(dd, t)
        for r in group.itertuples(index=False):
            feats.append(candidate_features(dd, t, r.strike, r.option_type, int(r.offset), base))
    out = pd.concat([labels.reset_index(drop=True), pd.DataFrame(feats, columns=FEATURE_COLUMNS)], axis=1)
    out["day"] = day
    nan_share = out[FEATURE_COLUMNS].isna().mean(axis=1)
    return out[nan_share <= MAX_NAN_SHARE].reset_index(drop=True)


def cache_key(settings: Settings, lot_size: int) -> str:
    """Everything that changes a label or a feature: rules, costs, lot size, grid, feature version."""
    spec = {"risk": asdict(settings.risk), "costs": asdict(settings.costs), "lot_size": lot_size,
            "feature_version": FEATURE_VERSION, "grid": [str(DECISION_START), str(DECISION_END), DECISION_STEP_MIN],
            "max_nan_share": MAX_NAN_SHARE}
    return hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:12]


def build_dataset(md, underlying: str, start: date, end: date, settings: Settings, lot_size: int,
                  cache_dir: Path) -> pd.DataFrame:
    """All rows in [start, end); each day cached as Parquet (under a key of the rules and feature version)
    so re-runs only compute new days and a rule change never reuses stale labels."""
    folder = Path(cache_dir) / underlying / cache_key(settings, lot_size)
    folder.mkdir(parents=True, exist_ok=True)
    around = md.trading_days(underlying, start - timedelta(days=10), end + timedelta(days=10))
    trading = set(around)
    days = [d for d in around if start <= d < end]
    frames = []
    for n, day in enumerate(days, 1):
        path = folder / f"{day.isoformat()}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        earlier = [d for d in around if d < day]
        df = build_day(md, underlying, day, earlier[-1] if earlier else None, settings, lot_size, trading)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        frames.append(df)
        if n % 25 == 0:
            log.info("%s dataset: %d/%d days", underlying, n, len(days))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=LABEL_COLUMNS + FEATURE_COLUMNS + ["day"])
    return pd.concat(frames, ignore_index=True).sort_values(["decision_ts", "option_type", "offset"],
                                                           kind="stable").reset_index(drop=True)


def split_by_time(df: pd.DataFrame, train_end: date, val_end: date,
                  purge_days: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train <= train_end < validation <= val_end < test, dropping the first `purge_days` trading days of
    validation and test, and any row whose exit falls after its own period's end."""
    df = df.sort_values("decision_ts", kind="stable")
    exit_day = pd.to_datetime(df["exit_ts"]).dt.date

    def period(mask: pd.Series, period_end: date | None, purge: bool) -> pd.DataFrame:
        part = df[mask]
        if period_end is not None:
            part = part[exit_day[mask] <= period_end]
        if purge and purge_days:
            first_days = sorted(part["day"].unique())[:purge_days]
            part = part[~part["day"].isin(first_days)]
        return part.reset_index(drop=True)

    train = period(df["day"] <= train_end, train_end, purge=False)
    val = period((df["day"] > train_end) & (df["day"] <= val_end), val_end, purge=True)
    test = period(df["day"] > val_end, None, purge=True)
    return train, val, test
