"""Market data for the backtester, in one shape, read straight from the Parquet files.

- index bars: index_1m/idx=<U>/day=<D>/data.parquet
- contract bars (one row per ts, strike, option_type):
    1. option_1m (the recorder's own end-of-day candles, exact contracts), else
    2. rolling_1m (Dhan expired-options history; each row carries its absolute strike).
Files are read directly (no DuckDB glob over thousands of files) and cached per calendar month.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from optagent.dhan.parse import CANDLE_COLUMNS
from optagent.storage import ParquetStore

IST = "Asia/Kolkata"
CONTRACT_COLUMNS = ["ts", "strike", "option_type", "open", "high", "low", "close", "volume", "oi", "iv"]
MIN_SESSION_BARS = 200  # a normal session has 375; Muhurat / special sessions are far shorter
ROLLING_CODE = "1"      # nearest expiry


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _next_month(d: date) -> date:
    return (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def _read_files(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        table = pq.ParquetFile(p).read()
        if table.num_rows:
            frames.append(table.to_pandas())
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_convert(IST)
    return df


class MarketData:
    def __init__(self, store: ParquetStore):
        self._root = Path(store.root)
        self._cache: dict[tuple[str, str, date], pd.DataFrame] = {}

    # -- loading ----------------------------------------------------------------------------

    def _daily_partitioned(self, dataset: str, underlying: str, month: date) -> pd.DataFrame:
        folder = self._root / dataset / f"idx={underlying}"
        end = _next_month(month)
        paths = [p / "data.parquet" for p in sorted(folder.glob("day=*"))
                 if month.isoformat() <= p.name[4:] < end.isoformat() and (p / "data.parquet").exists()]
        return _read_files(paths)

    def _rolling(self, underlying: str, month: date) -> pd.DataFrame:
        end = _next_month(month)
        first_chunk = (month - timedelta(days=1)).strftime("%Y%m%d")  # a 2-day chunk can start the day before
        paths = [p for p in sorted((self._root / "rolling_1m" / f"idx={underlying}").glob(f"flag=*/code={ROLLING_CODE}/*.parquet"))
                 if first_chunk <= p.name[:8] < end.strftime("%Y%m%d")]
        df = _read_files(paths)
        if df.empty:
            return df
        days = df["ts"].dt.date
        return df[(days >= month) & (days < end)].reset_index(drop=True)

    def _month(self, dataset: str, underlying: str, day: date) -> pd.DataFrame:
        key = (dataset, underlying, _month_start(day))
        if key not in self._cache:
            if dataset == "rolling_1m":
                df = self._rolling(underlying, key[2])
            else:
                df = self._daily_partitioned(dataset, underlying, key[2])
            if not df.empty:
                df["_day"] = df["ts"].dt.date
            self._cache[key] = df
        return self._cache[key]

    def _day_rows(self, dataset: str, underlying: str, day: date) -> pd.DataFrame:
        df = self._month(dataset, underlying, day)
        if df.empty:
            return df
        return df[df["_day"] == day]

    # -- public -----------------------------------------------------------------------------

    def index_bars(self, underlying: str, day: date, minutes: int = 1) -> pd.DataFrame:
        rows = self._day_rows("index_1m", underlying, day)
        if rows.empty:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        bars = rows[CANDLE_COLUMNS].sort_values("ts").reset_index(drop=True)
        if minutes == 1:
            return bars
        origin = pd.Timestamp(datetime(day.year, day.month, day.day, 9, 15)).tz_localize(IST)
        out = (bars.set_index("ts")
               .resample(f"{minutes}min", origin=origin, label="left", closed="left")
               .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "oi": "last"})
               .dropna(subset=["open"])
               .reset_index())
        return out[CANDLE_COLUMNS]

    def contract_bars(self, underlying: str, day: date) -> pd.DataFrame:
        rows = self._day_rows("option_1m", underlying, day)
        if not rows.empty:
            live = rows[rows["expiry"] >= day]
            if not live.empty:
                nearest = live["expiry"].min()
                out = live[live["expiry"] == nearest]
                if "iv" not in out.columns:
                    out = out.assign(iv=float("nan"))  # recorder candles carry no IV
                return out[CONTRACT_COLUMNS].sort_values(["ts", "strike"]).reset_index(drop=True)
        rows = self._day_rows("rolling_1m", underlying, day)
        if rows.empty:
            return pd.DataFrame(columns=CONTRACT_COLUMNS)
        rows = rows.assign(_absoff=rows["offset"].abs()).sort_values("_absoff")
        rows = rows.drop_duplicates(["ts", "strike", "option_type"], keep="first")
        return rows[CONTRACT_COLUMNS].sort_values(["ts", "strike"]).reset_index(drop=True)

    def trading_days(self, underlying: str, start: date, end: date) -> list[date]:
        folder = self._root / "index_1m" / f"idx={underlying}"
        candidates = sorted(date.fromisoformat(p.name[4:]) for p in folder.glob("day=*"))
        return [d for d in candidates if start <= d < end
                and len(self.index_bars(underlying, d)) >= MIN_SESSION_BARS
                and not self.contract_bars(underlying, d).empty]
