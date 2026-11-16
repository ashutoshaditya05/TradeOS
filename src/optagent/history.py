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
# Rolling chunks sit on a fixed 30-day grid so a backfill resumed on another day, or extended later,
# asks for exactly the same chunks (file names) instead of overlapping ones.
ROLLING_ANCHOR = date(2020, 1, 6)
MAX_CONSECUTIVE_EMPTY = 20


class TooManyEmptyResults(RuntimeError):
    """Many empty answers in a row: more likely a wrong parameter than truly missing data."""


def rolling_grid_start(d: date) -> date:
    """Last grid point on or before d."""
    return ROLLING_ANCHOR + timedelta(days=((d - ROLLING_ANCHOR).days // ROLLING_CHUNK_DAYS) * ROLLING_CHUNK_DAYS)


def _rolling_chunks(start: date, end: date) -> list[tuple[date, date, bool]]:
    """Grid-aligned [s, e) chunks; the first grid point on/after start; True when the chunk is cut short."""
    s = rolling_grid_start(start)
    if s < start:
        s += timedelta(days=ROLLING_CHUNK_DAYS)
    out = []
    while s < end:
        natural = s + timedelta(days=ROLLING_CHUNK_DAYS)
        e = min(natural, end)
        out.append((s, e, e < natural))
        s = natural
    return out


def backfill_rolling(spec: IndexSpec, start: date, end: date, offsets: int, client, store: ParquetStore,
                     expiry_code: int = NEAR_EXPIRY_CODE, allow_empty: bool = False,
                     retry_empty: bool = False) -> int:
    part = {"idx": spec.name, "flag": spec.expiry_flag, "code": str(expiry_code)}
    jobs = [(cs, ce, partial, off, opt) for cs, ce, partial in _rolling_chunks(start, end)
            for off in range(-offsets, offsets + 1) for opt in ("CE", "PE")]
    rows = calls = 0
    empty_streak: list[str] = []
    for done, (cs, ce, partial, off, opt) in enumerate(jobs, 1):
        base = f"{cs:%Y%m%d}_{opt}_{off:+d}"
        file_name = f"{base}_to{ce:%Y%m%d}" if partial else base
        if store.exists("rolling_1m", part, base):
            if not (retry_empty and store.row_count("rolling_1m", part, base) == 0):
                continue
        elif partial and store.exists("rolling_1m", part, file_name):
            if not (retry_empty and store.row_count("rolling_1m", part, file_name) == 0):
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
        # A newer answer for this chunk replaces any earlier partial one (no overlapping rows).
        store.delete_matching("rolling_1m", part, f"{base}_to*")
        store.write(df, "rolling_1m", part, file_name, overwrite=True)
        rows += len(df)
        if df.empty:
            empty_streak.append(file_name)
            if not allow_empty and len(empty_streak) >= MAX_CONSECUTIVE_EMPTY:
                for name in empty_streak:
                    store.delete_matching("rolling_1m", part, name)
                raise TooManyEmptyResults(
                    f"{spec.name}: {len(empty_streak)} empty answers in a row (last {cs}..{ce}). This usually "
                    f"means a wrong parameter, not missing data. Nothing was marked done for them. If the data "
                    f"really does not exist for this period (e.g. SENSEX before 2023), re-run with --allow-empty.")
        else:
            empty_streak.clear()
        if calls % PROGRESS_EVERY == 0:
            log.info("%s rolling backfill: %d/%d done, %d rows so far", spec.name, done, len(jobs), rows)
    log.info("%s rolling backfill finished: %d calls, %d rows", spec.name, calls, rows)
    return rows
