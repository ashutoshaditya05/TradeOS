"""End-of-day job: 1-minute candles for the indices, India VIX, and the options recorded today."""

from __future__ import annotations

import logging
from datetime import date, datetime

import pandas as pd

from optagent.config import Settings
from optagent.dhan.errors import DhanAccessError, DhanAuthError, DhanError
from optagent.dhan.parse import check_session_times, parse_candles
from optagent.storage import ParquetStore

log = logging.getLogger(__name__)

VIX_NAME = "INDIAVIX"
HALTING_ERRORS = (DhanAccessError, DhanAuthError)


def atm_window_strikes(snapshots: pd.DataFrame, each_side: int) -> set[float]:
    """Union over every snapshot minute of the ATM +/- each_side strikes (ATM = strike closest to spot)."""
    chosen: set[float] = set()
    for _, snap in snapshots.groupby("ts"):
        strikes = sorted(snap["strike"].unique())
        spot = float(snap["spot"].iloc[0])
        atm_i = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
        chosen.update(strikes[max(0, atm_i - each_side): atm_i + each_side + 1])
    return chosen


def _session(day: date, s: Settings) -> tuple[datetime, datetime]:
    return (datetime.combine(day, s.market_open, tzinfo=s.timezone),
            datetime.combine(day, s.market_close, tzinfo=s.timezone))


def _index_candles(day: date, s: Settings, client, store: ParquetStore) -> int:
    start, end = _session(day, s)
    targets = [(name, spec.security_id) for name, spec in s.indices.items()] + [(VIX_NAME, s.vix_security_id)]
    rows = 0
    for name, security_id in targets:
        try:
            df = parse_candles(client.intraday(security_id, "IDX_I", "INDEX", start, end, 1))
        except HALTING_ERRORS:
            raise
        except DhanError as exc:
            log.warning("%s index candles for %s failed: %s", name, day, exc)
            continue
        check_session_times(df)
        store.write(df, "index_1m", {"idx": name, "day": day.isoformat()}, "data", overwrite=True)
        rows += len(df)
    return rows


def _option_candles(day: date, s: Settings, client, store: ParquetStore) -> int:
    start, end = _session(day, s)
    rows = 0
    for name, spec in s.indices.items():
        snaps = store.read("snapshots", where=f"idx = '{name}' AND day = '{day.isoformat()}'")
        if snaps.empty:
            log.warning("no snapshots for %s on %s; skipping option candles", name, day)
            continue
        frames: list[pd.DataFrame] = []
        for expiry, by_expiry in snaps.groupby("expiry"):
            strikes = atm_window_strikes(by_expiry, s.eod_strikes_each_side)
            contracts = (by_expiry[by_expiry["strike"].isin(strikes)]
                         [["strike", "option_type", "security_id"]].drop_duplicates())
            for c in contracts.itertuples(index=False):
                try:
                    df = parse_candles(client.intraday(int(c.security_id), spec.fno_seg, "OPTIDX",
                                                       start, end, 1, oi=True))
                except HALTING_ERRORS:
                    raise
                except DhanError as exc:
                    log.warning("%s %s %s %s candles failed: %s", name, expiry, c.strike, c.option_type, exc)
                    continue
                if df.empty:
                    continue
                check_session_times(df)
                df = df.assign(underlying=name, expiry=expiry, strike=float(c.strike),
                               option_type=c.option_type, security_id=int(c.security_id))
                frames.append(df)
        if frames:
            out = pd.concat(frames, ignore_index=True)
            store.write(out, "option_1m", {"idx": name, "day": day.isoformat()}, "data", overwrite=True)
            rows += len(out)
    return rows


def run_eod(day: date, settings: Settings, client, store: ParquetStore) -> dict[str, int]:
    result = {
        "index_1m": _index_candles(day, settings, client, store),
        "option_1m": _option_candles(day, settings, client, store),
    }
    log.info("end-of-day %s: %s", day, result)
    return result
