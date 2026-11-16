"""Current option lot sizes from Dhan's instrument master (cached for a week)."""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date

import httpx

from optagent.config import Settings

log = logging.getLogger(__name__)

MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"


def parse_lot_sizes(csv_text: str, underlyings: set[str]) -> dict[tuple[str, date], int]:
    """(underlying, expiry) -> lot size, for index options (OPTIDX) of the given underlyings."""
    table: dict[tuple[str, date], int] = {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        if row.get("SEM_INSTRUMENT_NAME") != "OPTIDX":
            continue
        underlying = (row.get("SEM_TRADING_SYMBOL") or "").split("-")[0]
        if underlying not in underlyings:
            continue
        expiry = date.fromisoformat((row.get("SEM_EXPIRY_DATE") or "")[:10])
        table[(underlying, expiry)] = int(float(row["SEM_LOT_UNITS"]))
    return table


def current_lot_size(table: dict[tuple[str, date], int], underlying: str, on: date) -> int:
    """Lot size of the nearest expiry on or after `on`."""
    expiries = sorted(e for u, e in table if u == underlying and e >= on)
    if not expiries:
        raise KeyError(f"no {underlying} option expiry on or after {on} in the instrument master")
    return table[(underlying, expiries[0])]


def load_lot_sizes(settings: Settings, http: httpx.Client, today: date, max_age_days: int = 7) -> dict[str, int]:
    cache = settings.data_dir / "_ref" / "lot_sizes.json"
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if (today - date.fromisoformat(data["fetched"])).days < max_age_days:
            return {k: int(v) for k, v in data["lots"].items()}
    except (OSError, ValueError, KeyError):
        pass
    log.info("downloading Dhan instrument master for lot sizes")
    resp = http.get(MASTER_URL, timeout=120)
    resp.raise_for_status()
    table = parse_lot_sizes(resp.text, set(settings.indices))
    lots = {name: current_lot_size(table, name, today) for name in settings.indices}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"fetched": today.isoformat(), "lots": lots}), encoding="utf-8")
    return lots
