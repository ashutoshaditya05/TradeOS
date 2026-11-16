"""Scalp dataset: one row per decision minute (09:30-14:45) with every feature group and both labels.

Expensive per-day parts (features + 1-ITM trade replays) are cached per day under a key of the rules and
feature versions. Direction labels need the previous 20 days, so they are computed over the whole range at
the end (cheap: index bars only).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from optagent.config import Settings, exchange_of
from optagent.ml.chain_features import CHAIN_COLUMNS, STRIKE_COLUMNS, chain_matrix, strike_matrix
from optagent.ml.dataset import VIX_NAME, cache_key
from optagent.ml.features import DayData, expiry_for
from optagent.ml.pa_features import PA_COLUMNS, price_action_matrix
from optagent.ml.scalp_labels import TRADE_LABEL_COLUMNS, direction_labels, scalp_decision_times, trade_labels
from optagent.ml.smc import SMC_COLUMNS, smc_matrix

log = logging.getLogger(__name__)

SCALP_VERSION = 1
MIN_INDEX_BARS = 300
SCALP_FEATURE_GROUPS = {"price_action": PA_COLUMNS, "smc": SMC_COLUMNS, "chain": CHAIN_COLUMNS,
                        "strike": STRIKE_COLUMNS}
DIRECTION_FEATURES = PA_COLUMNS + SMC_COLUMNS + CHAIN_COLUMNS
DIRECTION_LABELS = ["fwd_ret_15", "band_15", "dir_15", "fwd_ret_30", "band_30", "dir_30"]
LABEL_COLUMNS_SCALP = DIRECTION_LABELS + [c for c in TRADE_LABEL_COLUMNS if c != "decision_ts"]


def scalp_cache_key(settings: Settings, lot_size: int) -> str:
    spec = {"base": cache_key(settings, lot_size), "scalp_version": SCALP_VERSION}
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def build_scalp_day(md, underlying: str, day: date, prev_day: date | None, settings: Settings, lot_size: int,
                    trading_days: set[date]) -> pd.DataFrame:
    idx = md.index_bars(underlying, day).sort_values("ts").reset_index(drop=True)
    if len(idx) < MIN_INDEX_BARS:
        return pd.DataFrame()
    prev = md.index_bars(underlying, prev_day) if prev_day else None
    vix = md.index_bars(VIX_NAME, day)
    cb = md.contract_bars(underlying, day)
    dd = DayData(underlying, day, idx, cb, prev, vix, expiry_for(day, underlying, trading_days, settings.holidays),
                 lot_size, settings.risk.capital, settings.risk.max_risk_per_trade_pct)
    pos = {t: i for i, t in enumerate(idx["ts"])}
    decisions = [t for t in scalp_decision_times(day) if t in pos]
    rows = [pos[t] for t in decisions]
    pa = price_action_matrix(idx, prev, vix).iloc[rows].reset_index(drop=True)
    smc = smc_matrix(idx, prev).iloc[rows].reset_index(drop=True)
    chain = chain_matrix(dd, decisions)
    strike = strike_matrix(dd, decisions, settings.risk.stop_points)
    out = pd.concat([pd.DataFrame({"ts": decisions}), pa, smc, chain, strike], axis=1)
    labels = trade_labels(md, day, settings, lot_size, exchange_of(settings.indices[underlying]))
    out = out.merge(labels.rename(columns={"decision_ts": "ts"}), on="ts", how="left")
    out["day"] = day
    return out


def build_scalp_dataset(md, underlying: str, start: date, end: date, settings: Settings, lot_size: int,
                        cache_dir: Path) -> pd.DataFrame:
    folder = Path(cache_dir) / f"{underlying}-scalp" / scalp_cache_key(settings, lot_size)
    folder.mkdir(parents=True, exist_ok=True)
    around = md.trading_days(underlying, start - timedelta(days=45), end + timedelta(days=10))
    trading = set(around)
    days = [d for d in around if start <= d < end]
    frames = []
    for n, day in enumerate(days, 1):
        path = folder / f"{day.isoformat()}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        earlier = [d for d in around if d < day]
        df = build_scalp_day(md, underlying, day, earlier[-1] if earlier else None, settings, lot_size, trading)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        frames.append(df)
        if n % 25 == 0:
            log.info("%s scalp dataset: %d/%d days", underlying, n, len(days))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    data["ts"] = pd.to_datetime(data["ts"]).dt.tz_convert("Asia/Kolkata")
    by_day = {d: md.index_bars(underlying, d) for d in around if d < end}
    labels = direction_labels({d: b for d, b in by_day.items() if len(b) >= MIN_INDEX_BARS})
    data = data.merge(labels, on="ts", how="left")
    return data.sort_values("ts", kind="stable").reset_index(drop=True)
