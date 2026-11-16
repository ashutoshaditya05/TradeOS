"""Command-line entry point: optagent login | record | eod | backfill | status."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
from dotenv import load_dotenv

from optagent.config import Settings, load_settings
from optagent.dhan.auth import Credentials, TokenProvider
from optagent.dhan.client import DhanClient
from optagent.dhan.errors import DhanAccessError, DhanAuthError, DhanInputError
from optagent.eod import VIX_NAME, run_eod
from optagent.health import FeedHealth
from optagent.history import backfill_index, backfill_rolling
from optagent.market_calendar import is_trading_day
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
    e = sub.add_parser("eod", help="save 1-minute candles for a day")
    e.add_argument("--date", type=date.fromisoformat, required=True)
    b = sub.add_parser("backfill", help="download history (resumable)")
    b.add_argument("what", choices=["index", "rolling"])
    b.add_argument("--underlying", choices=["NIFTY", "BANKNIFTY", "SENSEX", "VIX", "ALL"], default="ALL")
    b.add_argument("--start", type=date.fromisoformat, default=None)
    b.add_argument("--end", type=date.fromisoformat, default=None)
    sub.add_parser("status", help="show feed health and what data is stored")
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


def _build_client(s: Settings) -> tuple[TokenProvider, DhanClient]:
    load_dotenv(s.project_root / ".env")
    creds = Credentials.from_env(os.environ)
    http = httpx.Client(timeout=30)
    tokens = TokenProvider(creds, s.project_root / ".dhan_token.json", http)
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


def cmd_record(s: Settings, day: date | None) -> int:
    day = day or _now(s).date()
    _, client = _build_client(s)
    store = ParquetStore(s.data_dir)
    health = FeedHealth(s.data_dir / "_status" / "recorder.json", s.stale_after_failures, s.frozen_after_minutes)
    Recorder(s, client, store, health, now=lambda: _now(s), sleep=time.sleep).run_day(day)
    if not is_trading_day(day, s):
        return 0
    eod_at = datetime.combine(day, s.market_close, tzinfo=s.timezone) + EOD_DELAY
    wait = (eod_at - _now(s)).total_seconds()
    if wait > 0:
        log.info("waiting %.0f s before end-of-day candles", wait)
        time.sleep(wait)
    run_eod(day, s, client, store)
    return 0


def cmd_eod(s: Settings, day: date) -> int:
    _, client = _build_client(s)
    print(run_eod(day, s, client, ParquetStore(s.data_dir)))
    return 0


def cmd_backfill(s: Settings, what: str, underlying: str, start: date | None, end: date | None) -> int:
    if what == "rolling" and underlying == "VIX":
        print("VIX has no options; use: optagent backfill index --underlying VIX", file=sys.stderr)
        return 2
    end = end or _now(s).date()
    start = start or end - timedelta(days=365 * s.backfill_years)
    _, client = _build_client(s)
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
            n = backfill_rolling(s.indices[name], start, end, s.rolling_offsets, client, store)
            print(f"{name}: {n} rolling rows")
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
            return cmd_record(s, args.date)
        if args.command == "eod":
            return cmd_eod(s, args.date)
        if args.command == "backfill":
            return cmd_backfill(s, args.what, args.underlying, args.start, args.end)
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
