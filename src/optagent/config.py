"""Load project settings from config/settings.toml and config/holidays.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from zoneinfo import ZoneInfo

VALID_EXPIRY_FLAGS = ("WEEK", "MONTH")
VALID_COST_MODES = ("current", "historical")
VALID_EXIT_MODES = ("percent", "points")
VALID_SIZING_MODES = ("risk", "fixed_lots")


@dataclass(frozen=True)
class IndexSpec:
    name: str
    security_id: int
    underlying_seg: str
    fno_seg: str
    expiry_flag: str


@dataclass(frozen=True)
class RiskConfig:
    capital: float
    stop_loss_pct: float
    max_risk_per_trade_pct: float
    max_daily_loss_pct: float
    max_trades_per_day: int
    holding_minutes: int
    no_new_entries_after: time
    square_off_at: time
    strike_offsets_allowed: tuple[int, ...]
    max_consecutive_losses: int
    min_reward_risk: float
    take_profit_pct: float
    exit_mode: str = "percent"
    stop_points: float = 15.0
    lock_trigger_points: float = 30.0
    lock_points: float = 20.0
    trail_points: float = 10.0
    sizing_mode: str = "risk"
    fixed_lots: int = 4


@dataclass(frozen=True)
class CostConfig:
    brokerage_per_order: float
    stt_sell_pct: float
    exchange_txn_pct: dict[str, float]
    sebi_fee_pct: float
    stamp_duty_buy_pct: float
    gst_pct: float
    slippage_pct: float
    slippage_min: float
    cost_mode: str
    stt_history: tuple[tuple[date, float], ...]


def exchange_of(spec: "IndexSpec") -> str:
    return "BSE" if spec.fno_seg == "BSE_FNO" else "NSE"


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
    risk: RiskConfig
    costs: CostConfig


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


def _choice(raw: dict, key: str, allowed: tuple[str, ...], default: str) -> str:
    value = raw.get(key, default)
    if value not in allowed:
        raise ValueError(f"risk.{key} must be one of {allowed}, got {value!r}")
    return value


def _parse_risk(raw: dict) -> RiskConfig:
    return RiskConfig(
        capital=float(raw["capital"]),
        stop_loss_pct=float(raw["stop_loss_pct"]),
        max_risk_per_trade_pct=float(raw["max_risk_per_trade_pct"]),
        max_daily_loss_pct=float(raw["max_daily_loss_pct"]),
        max_trades_per_day=int(raw["max_trades_per_day"]),
        holding_minutes=int(raw["holding_minutes"]),
        no_new_entries_after=time.fromisoformat(raw["no_new_entries_after"]),
        square_off_at=time.fromisoformat(raw["square_off_at"]),
        strike_offsets_allowed=tuple(int(o) for o in raw["strike_offsets_allowed"]),
        max_consecutive_losses=int(raw["max_consecutive_losses"]),
        min_reward_risk=float(raw["min_reward_risk"]),
        take_profit_pct=float(raw["take_profit_pct"]),
        exit_mode=_choice(raw, "exit_mode", VALID_EXIT_MODES, "percent"),
        stop_points=float(raw.get("stop_points", 15)),
        lock_trigger_points=float(raw.get("lock_trigger_points", 30)),
        lock_points=float(raw.get("lock_points", 20)),
        trail_points=float(raw.get("trail_points", 10)),
        sizing_mode=_choice(raw, "sizing_mode", VALID_SIZING_MODES, "risk"),
        fixed_lots=int(raw.get("fixed_lots", 4)),
    )


def _parse_costs(raw: dict) -> CostConfig:
    mode = raw["cost_mode"]
    if mode not in VALID_COST_MODES:
        raise ValueError(f"costs.cost_mode must be one of {VALID_COST_MODES}, got {mode!r}")
    history = tuple(sorted((date.fromisoformat(d), float(r)) for d, r in raw["stt_history"]))
    return CostConfig(
        brokerage_per_order=float(raw["brokerage_per_order"]),
        stt_sell_pct=float(raw["stt_sell_pct"]),
        exchange_txn_pct={k: float(v) for k, v in raw["exchange_txn_pct"].items()},
        sebi_fee_pct=float(raw["sebi_fee_pct"]),
        stamp_duty_buy_pct=float(raw["stamp_duty_buy_pct"]),
        gst_pct=float(raw["gst_pct"]),
        slippage_pct=float(raw["slippage_pct"]),
        slippage_min=float(raw["slippage_min"]),
        cost_mode=mode,
        stt_history=history,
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
        risk=_parse_risk(raw["risk"]),
        costs=_parse_costs(raw["costs"]),
    )
