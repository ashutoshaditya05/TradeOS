"""Resumable historical backfill: index/VIX candles and expired-option ("rolling") candles.

Date ranges are half-open: [start, end).
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from optagent.config import IndexSpec
from optagent.dhan.errors import DhanDataError
from optagent.dhan.parse import ROLLING_COLUMNS, check_session_times, parse_candles, parse_rolling
from optagent.storage import ParquetStore

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
SESSION_OPEN, SESSION_CLOSE = time(9, 15), time(15, 30)
INDEX_CHUNK_DAYS = 90
ROLLING_CHUNK_DAYS = 30
PROGRESS_EVERY = 50


def strike_label(offset: int) -> str:
    return "ATM" if offset == 0 else f"ATM{offset:+d}"


def _weekdays(start: date, end: date) -> list[date]:
    days, d = [], start
    while d < end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _chunks(start: date, end: date, size: int) -> list[tuple[date, date]]:
    out, s = [], start
    while s < end:
        e = min(s + timedelta(days=size), end)
        out.append((s, e))
        s = e
    return out


def backfill_index(name: str, security_id: int, start: date, end: date, client, store: ParquetStore) -> int:
    rows = 0
    chunks = _chunks(start, end, INDEX_CHUNK_DAYS)
    for i, (cs, ce) in enumerate(chunks, 1):
        if all(store.exists("index_1m", {"idx": name, "day": d.isoformat()}, "data") for d in _weekdays(cs, ce)):
            continue
        df = parse_candles(client.intraday(
            security_id, "IDX_I", "INDEX",
            datetime.combine(cs, SESSION_OPEN, tzinfo=IST),
            datetime.combine(ce - timedelta(days=1), SESSION_CLOSE, tzinfo=IST), 1))
        if df.empty:
            log.info("%s index backfill: no candles for %s..%s", name, cs, ce)
            continue
        check_session_times(df)
        for day, day_df in df.groupby(df["ts"].dt.date):
            part = {"idx": name, "day": day.isoformat()}
            if store.exists("index_1m", part, "data"):
                continue
            store.write(day_df.reset_index(drop=True), "index_1m", part, "data")
            rows += len(day_df)
        log.info("%s index backfill: chunk %d/%d (%s..%s) done", name, i, len(chunks), cs, ce)
    return rows


# Dhan's expired-options endpoint numbers expiries 1 = near, 2 = next, 3 = far (not the
# annexure's 0/1/2; confirmed by Dhan staff on the madefortrade forum, Nov 2026). 0 is rejected.
NEAR_EXPIRY_CODE = 1


def backfill_rolling(spec: IndexSpec, start: date, end: date, offsets: int, client, store: ParquetStore,
                     expiry_code: int = NEAR_EXPIRY_CODE) -> int:
    part = {"idx": spec.name, "flag": spec.expiry_flag, "code": str(expiry_code)}
    chunks = _chunks(start, end, ROLLING_CHUNK_DAYS)
    jobs = [(cs, ce, off, opt) for cs, ce in chunks for off in range(-offsets, offsets + 1) for opt in ("CE", "PE")]
    rows = calls = 0
    for done, (cs, ce, off, opt) in enumerate(jobs, 1):
        file_name = f"{cs:%Y%m%d}_{opt}_{off:+d}"
        if store.exists("rolling_1m", part, file_name):
            continue
        try:
            raw = client.rolling_option(spec.security_id, spec.fno_seg, spec.expiry_flag, expiry_code,
                                        strike_label(off), opt, cs, ce)
            df = parse_rolling(raw, spec.name, off, opt)
        except DhanDataError as exc:
            log.info("%s %s %s %s..%s: no data (%s)", spec.name, strike_label(off), opt, cs, ce, exc)
            df = pd.DataFrame(columns=ROLLING_COLUMNS)
        calls += 1
        if not df.empty:
            check_session_times(df)
        store.write(df, "rolling_1m", part, file_name)
        rows += len(df)
        if calls % PROGRESS_EVERY == 0:
            log.info("%s rolling backfill: %d/%d done, %d rows so far", spec.name, done, len(jobs), rows)
    log.info("%s rolling backfill finished: %d calls, %d rows", spec.name, calls, rows)
    return rows
