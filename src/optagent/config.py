"""Load project settings from config/settings.toml and config/holidays.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from zoneinfo import ZoneInfo

VALID_EXPIRY_FLAGS = ("WEEK", "MONTH")


@dataclass(frozen=True)
class IndexSpec:
    name: str
    security_id: int
    underlying_seg: str
    fno_seg: str
    expiry_flag: str


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    timezone: ZoneInfo
    market_open: time
    market_close: time
    spot_frozen_check_until: time
    snapshot_offset_seconds: int
    snapshot_strikes_each_side: int
    snapshot_expiries: int
    eod_strikes_each_side: int
    rolling_offsets: int
    backfill_years: int
    stale_after_failures: int
    frozen_after_minutes: int
    indices: dict[str, IndexSpec]
    vix_security_id: int
    holidays: frozenset[date]


def _read_toml(path: Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _parse_index(name: str, raw: dict) -> IndexSpec:
    flag = raw["expiry_flag"]
    if flag not in VALID_EXPIRY_FLAGS:
        raise ValueError(
            f"indices.{name}.expiry_flag must be one of {VALID_EXPIRY_FLAGS}, got {flag!r}"
        )
    return IndexSpec(
        name=name,
        security_id=int(raw["security_id"]),
        underlying_seg=str(raw["underlying_seg"]),
        fno_seg=str(raw["fno_seg"]),
        expiry_flag=flag,
    )


def load_settings(settings_path: Path, holidays_path: Path | None = None) -> Settings:
    settings_path = Path(settings_path).resolve()
    raw = _read_toml(settings_path)
    project_root = settings_path.parent.parent
    holidays_path = holidays_path or settings_path.parent / "holidays.toml"
    if not Path(holidays_path).exists():
        raise FileNotFoundError(f"holidays file not found: {holidays_path} (the recorder needs NSE trading holidays)")
    holidays = frozenset(date.fromisoformat(d) for d in _read_toml(holidays_path).get("dates", []))

    data_dir = Path(raw["data_dir"])
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    return Settings(
        project_root=project_root,
        data_dir=data_dir,
        timezone=ZoneInfo(raw["timezone"]),
        market_open=time.fromisoformat(raw["market_open"]),
        market_close=time.fromisoformat(raw["market_close"]),
        spot_frozen_check_until=time.fromisoformat(raw.get("spot_frozen_check_until", raw["market_close"])),
        snapshot_offset_seconds=int(raw["snapshot_offset_seconds"]),
        snapshot_strikes_each_side=int(raw["snapshot_strikes_each_side"]),
        snapshot_expiries=int(raw["snapshot_expiries"]),
        eod_strikes_each_side=int(raw["eod_strikes_each_side"]),
        rolling_offsets=int(raw["rolling_offsets"]),
        backfill_years=int(raw["backfill_years"]),
        stale_after_failures=int(raw["stale_after_failures"]),
        frozen_after_minutes=int(raw["frozen_after_minutes"]),
        indices={name: _parse_index(name, spec) for name, spec in raw["indices"].items()},
        vix_security_id=int(raw["vix"]["security_id"]),
        holidays=holidays,
    )
