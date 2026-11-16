from datetime import date, datetime, timedelta

import pandas as pd

from optagent.backtest.strategy import MinuteContext, OpeningRangeBreakout, Signal
from optagent.dhan.parse import CANDLE_COLUMNS
from tests.conftest import IST

D = date(2026, 11, 17)


def _bars(closes: list[float], day: date = D) -> pd.DataFrame:
    t0 = datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST)
    rows = [{"ts": t0 + timedelta(minutes=i), "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 0,
             "oi": float("nan")} for i, c in enumerate(closes)]
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def _chain(strikes=(24950.0, 25000.0, 25050.0)) -> pd.DataFrame:
    return pd.DataFrame([{"strike": k, "option_type": t, "close": 100.0} for k in strikes for t in ("CE", "PE")])


def _ctx(bars: pd.DataFrame, i: int) -> MinuteContext:
    return MinuteContext("NIFTY", bars.ts.iloc[i], bars.iloc[: i + 1], _chain())


def _run(orb, closes, day=D):
    bars = _bars(closes, day)
    return [(i, s) for i in range(len(bars)) if (s := orb.signal(_ctx(bars, i))) is not None]


def test_context_spot_and_atm():
    bars = _bars([25010.0, 25020.0, 25030.0])
    ctx = _ctx(bars, 2)
    assert ctx.spot == 25030.0 and ctx.atm_strike == 25050.0


def test_orb_signals_up_once_per_day():
    closes = [25000.0] * 15 + [25000.0] * 10 + [25010.0] + [25000.0] * 5 + [25020.0]
    hits = _run(OpeningRangeBreakout(), closes)
    assert len(hits) == 1
    i, sig = hits[0]
    assert i == 25 and sig == Signal("CE", 0, "ORB up")


def test_orb_down_and_both_directions():
    closes = [25000.0] * 15 + [24990.0] + [25000.0] * 3 + [25010.0]
    sigs = [s.option_type for _, s in _run(OpeningRangeBreakout(), closes)]
    assert sigs == ["PE", "CE"]


def test_orb_no_signal_inside_range():
    closes = [25000.0 + (i % 3) for i in range(14)] + [25100.0]  # spike on the last range bar
    assert _run(OpeningRangeBreakout(), closes) == []


def test_orb_resets_next_day():
    orb = OpeningRangeBreakout()
    closes = [25000.0] * 15 + [25010.0]
    assert len(_run(orb, closes, D)) == 1
    assert len(_run(orb, closes, D + timedelta(days=1))) == 1


def test_orb_uses_only_completed_5min_bars():
    bars = _bars([25000.0 + i for i in range(8)])  # 09:15..09:22
    ctx = _ctx(bars, 7)                            # at 09:22 the 09:20 bar is still forming
    five = ctx.bars(5)
    assert list(five.ts) == [datetime(2026, 11, 17, 9, 15, tzinfo=IST)]
    assert five.close.iloc[0] == 25004.0
    assert len(_ctx(bars, 4).bars(5)) == 1         # at 09:19 the 09:15 bar has just completed
