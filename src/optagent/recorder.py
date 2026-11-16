"""Live recorder: one option chain snapshot per minute, per underlying, per expiry."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta

from optagent.config import IndexSpec, Settings
from optagent.dhan.errors import DhanAccessError, DhanAuthError
from optagent.dhan.parse import parse_option_chain
from optagent.health import FeedHealth
from optagent.market_calendar import is_trading_day, next_snapshot_time
from optagent.storage import ParquetStore

log = logging.getLogger(__name__)

DATASET = "snapshots"
HALTING_ERRORS = (DhanAccessError, DhanAuthError)
# A snapshot scheduled for hh:mm:05 must be in hand by hh:mm:45, otherwise it is not labelled hh:mm.
LATE_TOLERANCE = timedelta(seconds=40)


class Recorder:
    def __init__(self, settings: Settings, client, store: ParquetStore, health: FeedHealth,
                 now: Callable[[], datetime], sleep: Callable[[float], None]):
        self._s = settings
        self._client = client
        self._store = store
        self._health = health
        self._now = now
        self._sleep = sleep
        self._day: date | None = None

    # -- expiries -------------------------------------------------------------

    def _load_expiries(self, name: str, spec: IndexSpec, day: date) -> list[date]:
        try:
            all_expiries = self._client.expiry_list(spec.security_id, spec.underlying_seg)
        except HALTING_ERRORS as exc:
            self._health.halt(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:  # noqa: BLE001 - retried at the next minute
            log.warning("%s expiry list failed: %s", name, exc)
            self._health.record_failure(name, f"expiry list: {exc}")
            return []
        chosen = [e for e in all_expiries if e >= day][: self._s.snapshot_expiries]
        log.info("%s recording expiries %s", name, [e.isoformat() for e in chosen])
        return chosen

    # -- main loop ------------------------------------------------------------

    def run_day(self, day: date | None = None) -> int:
        tz = self._s.timezone
        day = day or self._now().astimezone(tz).date()
        if not is_trading_day(day, self._s):
            log.info("%s is not a trading day; nothing to record", day)
            return 0
        self._day = day
        expiries = {name: self._load_expiries(name, spec, day) for name, spec in self._s.indices.items()}

        written = 0
        last: datetime | None = None
        while True:
            cursor = self._now() if last is None else max(self._now(), last + timedelta(seconds=1))
            t = next_snapshot_time(cursor, self._s)
            if t is None or t.astimezone(tz).date() != day:
                break
            if last is not None and (t - last) > timedelta(minutes=1):
                skipped = int((t - last).total_seconds() // 60) - 1
                self._missed(f"skipped {skipped} minute(s) between {last:%H:%M} and {t:%H:%M}")
            wait = (t - self._now()).total_seconds()
            if wait > 0:
                self._sleep(wait)
            late = self._now() - t
            if late > LATE_TOLERANCE:
                self._missed(f"late by {late.total_seconds():.0f}s for {t:%H:%M} (PC asleep or busy?)")
            else:
                written += self.snapshot_once(t, expiries)
            last = t

        for name in self._s.indices:
            try:
                self._store.compact(DATASET, {"idx": name, "day": day.isoformat()})
            except Exception as exc:  # noqa: BLE001 - never let compaction block end-of-day candles
                log.error("%s compaction failed for %s: %r", name, day, exc)
                self._health.record_failure(name, f"compaction failed: {exc}")
        log.info("recording finished for %s: %d snapshot files", day, written)
        return written

    def _missed(self, why: str) -> None:
        log.warning("snapshot missed: %s", why)
        for name in self._s.indices:
            self._health.record_failure(name, why)

    def snapshot_once(self, ts: datetime, expiries: dict[str, list[date]]) -> int:
        minute = ts.astimezone(self._s.timezone).replace(second=0, microsecond=0)
        day = minute.date()
        written = 0
        for name, spec in self._s.indices.items():
            if not expiries.get(name):
                expiries[name] = self._load_expiries(name, spec, day)
            error: str | None = None
            spot: float | None = None
            for expiry in expiries.get(name, []):
                part = {"idx": name, "day": day.isoformat()}
                file_name = f"{minute:%H%M}_{expiry:%Y%m%d}"
                if self._store.exists(DATASET, part, file_name):
                    continue
                if self._now() - ts > LATE_TOLERANCE:
                    error = f"late: {expiry} snapshot for {minute:%H:%M} not started in time"
                    break
                try:
                    raw = self._client.option_chain(spec.security_id, spec.underlying_seg, expiry)
                    fetched_at = self._now()
                    if fetched_at - ts > LATE_TOLERANCE:
                        error = f"late: {expiry} snapshot for {minute:%H:%M} arrived at {fetched_at:%H:%M:%S}"
                        break
                    raw_spot = (raw.get("data") or {}).get("last_price")
                    if not raw_spot or float(raw_spot) <= 0:
                        raise ValueError(f"bad spot {raw_spot!r} in option chain")
                    df = parse_option_chain(raw, name, expiry, minute, self._s.snapshot_strikes_each_side)
                    if df.empty:
                        raise ValueError("empty option chain")
                    df["fetched_at"] = fetched_at
                    self._store.write(df, DATASET, part, file_name)
                    written += 1
                    if spot is None:
                        spot = float(raw_spot)
                except HALTING_ERRORS as exc:
                    self._health.halt(f"{type(exc).__name__}: {exc}")
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad minute must not stop the day
                    log.warning("%s %s snapshot %s failed: %r", name, expiry, minute.time(), exc)
                    error = f"{type(exc).__name__}: {exc}"
            if error is not None:
                self._health.record_failure(name, error)
            elif spot is not None:
                self._health.record_success(
                    name, spot, check_frozen=minute.time() < self._s.spot_frozen_check_until)
        return written
