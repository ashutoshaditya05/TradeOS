# Backtester Implementation Plan (Plan 2 of 6)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a backtester that replays real 1-minute option data minute by minute and simulates single-leg option buying with the spec's fixed exit and risk rules and real Indian costs. It ships with an opening-range-breakout baseline, so any later strategy or ML model is judged on the same engine.

**Architecture:** The pieces live in `optagent.backtest`:
- **Market data:** turns the stored datasets (`rolling_1m`, `option_1m`, `index_1m`) into one shape, "contract bars", keyed by (ts, strike, option_type).
- **Strategy:** sees only data up to minute *t* and returns a `Signal` or nothing.
- **Engine:** fills each signal at the next minute's open and manages each position with a pure `PositionManager` (stop, trail, time exit, square-off). It enforces the account rules: sizing, daily loss limit, trade cap, one position per index.
- **Report:** turns the trade log into the spec's metrics, with the average win vs average loss shown first.

**Tech Stack:** Python 3.12, pandas, the existing `ParquetStore` / `Settings` / `DhanClient` from Plan 1, pytest.

**Spec:** `docs/superpowers/specs/2026-11-16-option-buying-agent-design.md`. Sections 2 (goals 3, 4, 6), 4 (anti-goals), 7 (exit and risk rules), 13 (stage 2 decisions and the user's decisions of 2026-11-16) and 14 (success criteria) apply.

**Start condition:** build this plan only after the 5-year history download has finished and been checked. The user asked for this explicitly.

**NIFTY first:** the CLI's default underlying is `NIFTY` (the user's decision, 2026-11-16). Every component still works for any configured index. Only NIFTY expired-options history is being downloaded for now.

## Global Constraints

- Everything from Plan 1's Global Constraints still applies (IST timestamps, `uv run`, secrets in `.env`, commit trailer).
- **Real option prices only.** There are no synthetic or Black-Scholes prices anywhere in this plan.
- **No lookahead:**
  - A signal computed on bar *t* fills at bar *t+1* open, plus slippage.
  - The stop is checked against a bar's low **before** that bar's high is allowed to tighten the trail.
  - A bar that opens below the stop fills at the open.
- **Rule values** come from `config/settings.toml` `[risk]`, with exactly these defaults:

  | Setting | Default |
  |---|---|
  | `capital` | 100000 |
  | `stop_loss_pct` | 25 |
  | `max_risk_per_trade_pct` | 2 |
  | `max_daily_loss_pct` | 4 |
  | `max_trades_per_day` | 5 (across all indices) |
  | `holding_minutes` | 30 |
  | `no_new_entries_after` | "14:45" |
  | `square_off_at` | "15:15" |
  | `strike_offsets_allowed` | [-1, 0, 1] |
  | `max_consecutive_losses` | 2 (no new entries for the rest of the day after 2 losing trades in a row) |
  | `min_reward_risk` | 1.5 (applies only to signals that state `expected_return_pct`) |
  | `take_profit_pct` | 0 (0 = off; the trailing stop lets winners run) |
- **Cost values** come from `[costs]`, with exactly these defaults:

  | Setting | Default |
  |---|---|
  | `brokerage_per_order` | 20.0 |
  | `stt_sell_pct` | 0.15 |
  | `exchange_txn_pct` | NSE = 0.03553, BSE = 0.0325 |
  | `sebi_fee_pct` | 0.0001 |
  | `stamp_duty_buy_pct` | 0.003 |
  | `gst_pct` | 18.0 |
  | `slippage_pct` | 0.2 |
  | `slippage_min` | 0.10 |
  | `cost_mode` | "current" ("historical" makes STT follow the rate in force on the trade date) |
  | `stt_history` | `[["2023-04-01", 0.0625], ["2024-10-01", 0.1], ["2026-04-01", 0.15]]`, each an effective date and a % of sell premium. **Before coding, check each date and rate against the Finance Act / Budget notices**, and cite the sources in a TOML comment. |

  All percentages are written as percent: 0.15 means 0.15%. GST applies to brokerage + exchange charges + SEBI fee, never to STT or stamp duty.
- **Exchange by underlying:** `fno_seg == "BSE_FNO"` means BSE, everything else is NSE.
- **Lot size:** one lot size per underlying, taken from Dhan's **current** instrument master (nearest expiry ≥ today), for every backtest date.
- **Capital:** equity compounds daily, so equity = capital + all realised net P&L. Sizing and the daily loss limit use equity at the start of the day.

## Review Focus

1. **The held contract has no bar for some minutes** (illiquid strike). The position stays open, marked at its last known close. If there's still no bar at square-off, it exits at the last known close with reason `SQUARE_OFF_STALE`. (Task 6 `test_missing_bars_hold_then_stale_square_off`)
2. **Daily loss limit breached with two positions open.** Both close at that bar's close with reason `DAILY_LOSS`, and there are no new entries that day. (Task 6 `test_daily_loss_closes_all_and_halts`)
3. **The signal asks for a strike outside the available data** (for example ATM+1 at the edge of rolling ±10, or a missing PE side). The signal is skipped and counted under `no_contract`, and the engine doesn't crash. (Task 6 `test_signal_without_contract_is_skipped`)
4. **Position size works out below 1 lot** (an expensive BANKNIFTY premium with small capital). The signal is skipped and counted under `size_below_one_lot`. (Task 3 `test_size_below_one_lot_is_zero`, Task 6 `test_skipped_reasons_counted`)
5. **The signal fires on the last allowed minute (14:45), or the bar after it is missing.** Nothing fills after the cut-off, and a pending entry whose next bar is missing is dropped. (Task 6 `test_no_fill_after_cutoff_or_missing_next_bar`)
6. **Two losing trades in a row.** No new entries for the rest of the day; later signals are counted under `loss_streak`, and the streak resets the next day. (Task 6 `test_two_losses_in_a_row_stop_the_day`)

---

## File Structure

```
config/settings.toml                     # + [risk], [costs]
src/optagent/config.py                   # + RiskConfig, CostConfig on Settings
src/optagent/instruments.py              # lot sizes from Dhan instrument master (cached)
src/optagent/backtest/__init__.py
src/optagent/backtest/costs.py           # Costs, trade_costs(), apply_slippage()
src/optagent/backtest/rules.py           # size_position(), PositionManager, Exit
src/optagent/backtest/data.py            # MarketData: contract bars + index bars + days
src/optagent/backtest/strategy.py        # Signal, MinuteContext, Strategy protocol, OpeningRangeBreakout
src/optagent/backtest/engine.py          # run_backtest() -> BacktestResult
src/optagent/backtest/report.py          # summarize(), write_report()
src/optagent/cli.py                      # + backtest, refresh-instruments
tests/test_costs.py, test_rules.py, test_instruments.py, test_bt_data.py,
tests/test_strategy.py, test_engine.py, test_report.py
```

---

### Task 1: Risk and cost settings

**Files:** Modify `config/settings.toml` and `src/optagent/config.py`. Test: `tests/test_config.py` (add tests).

**Interfaces:**
- Produces:
  - `RiskConfig`, a frozen dataclass with fields `capital: float`, `stop_loss_pct: float`, `max_risk_per_trade_pct: float`, `max_daily_loss_pct: float`, `max_trades_per_day: int`, `holding_minutes: int`, `no_new_entries_after: time`, `square_off_at: time`, `strike_offsets_allowed: tuple[int, ...]`, `max_consecutive_losses: int`, `min_reward_risk: float`, `take_profit_pct: float`.
  - `CostConfig`, a frozen dataclass with fields `brokerage_per_order: float`, `stt_sell_pct: float`, `exchange_txn_pct: dict[str, float]`, `sebi_fee_pct: float`, `stamp_duty_buy_pct: float`, `gst_pct: float`, `slippage_pct: float`, `slippage_min: float`, `cost_mode: str`, `stt_history: tuple[tuple[date, float], ...]` (sorted by date). `cost_mode` must be `"current"` or `"historical"`, otherwise `ValueError`.
  - New `Settings` fields `risk: RiskConfig` and `costs: CostConfig`.
  - `exchange_of(spec: IndexSpec) -> str`, which returns `"BSE"` when `fno_seg == "BSE_FNO"`, otherwise `"NSE"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_risk_defaults(settings):
    r = settings.risk
    assert r.capital == 100000 and r.stop_loss_pct == 25 and r.max_risk_per_trade_pct == 2
    assert r.max_daily_loss_pct == 4 and r.max_trades_per_day == 5 and r.holding_minutes == 30
    assert r.no_new_entries_after == time(14, 45) and r.square_off_at == time(15, 15)
    assert r.strike_offsets_allowed == (-1, 0, 1)
    assert r.max_consecutive_losses == 2 and r.min_reward_risk == 1.5 and r.take_profit_pct == 0

def test_cost_defaults(settings):
    c = settings.costs
    assert c.stt_sell_pct == 0.15 and c.exchange_txn_pct == {"NSE": 0.03553, "BSE": 0.0325}
    assert c.gst_pct == 18.0 and c.brokerage_per_order == 20.0
    assert c.cost_mode == "current" and c.stt_history[-1] == (date(2026, 4, 1), 0.15)

def test_exchange_of(settings):
    assert exchange_of(settings.indices["SENSEX"]) == "BSE" and exchange_of(settings.indices["NIFTY"]) == "NSE"
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_config.py -q`. Expected: FAIL (AttributeError `risk`).
- [ ] **Step 3: Implement.** Add the `[risk]` and `[costs]` tables with the Global Constraints values; `exchange_txn_pct` is an inline table. Then parse them in `load_settings`.
- [ ] **Step 4: Run the full suite.** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat: risk and cost settings`

---

### Task 2: Lot sizes from Dhan's instrument master

**Files:** Create `src/optagent/instruments.py`. Test: `tests/test_instruments.py`.

**Interfaces:**
- Produces:
  - `MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"`.
  - `parse_lot_sizes(csv_text: str, underlyings: set[str]) -> dict[tuple[str, date], int]` keeps only `SEM_INSTRUMENT_NAME == "OPTIDX"` rows:
    - the underlying is `SEM_TRADING_SYMBOL.split("-")[0]`,
    - the expiry is the date part of `SEM_EXPIRY_DATE`,
    - the lot size is `int(float(SEM_LOT_UNITS))`.
  - `current_lot_size(table: dict[tuple[str, date], int], underlying: str, on: date) -> int` returns the lot size of the nearest expiry ≥ `on`. It raises `KeyError` if there is none.
  - `load_lot_sizes(settings: Settings, http: httpx.Client, today: date, max_age_days: int = 7) -> dict[str, int]`:
    - Caches to `data/_ref/lot_sizes.json` as `{"fetched": iso, "lots": {name: int}}`.
    - Downloads the master (about 28 MB) only when the cache is missing or older than `max_age_days`.
    - Returns `{name: current_lot_size(...)}` for every configured index.

- [ ] **Step 1: Write the failing tests.** The CSV fixture uses the real header, plus the rows seen on 2026-11-16: NIFTY 65 (2026-11-17), BANKNIFTY 30 (2026-11-23), SENSEX 20 (2026-11-19) and SENSEX 25 (2027-01-28), and one FUTIDX row that must be ignored.

```python
def test_parse_lot_sizes_reads_optidx_only():
    t = parse_lot_sizes(CSV, {"NIFTY", "BANKNIFTY", "SENSEX"})
    assert t[("NIFTY", date(2026, 11, 17))] == 65 and t[("SENSEX", date(2027, 1, 28))] == 25
    assert all(k[0] in {"NIFTY", "BANKNIFTY", "SENSEX"} for k in t)

def test_current_lot_size_uses_nearest_expiry():
    t = parse_lot_sizes(CSV, {"SENSEX"})
    assert current_lot_size(t, "SENSEX", date(2026, 11, 16)) == 20
    assert current_lot_size(t, "SENSEX", date(2027, 1, 1)) == 25

def test_load_lot_sizes_uses_fresh_cache(tmp_path, settings):  # cache 2 days old -> 0 HTTP calls
def test_load_lot_sizes_refreshes_stale_cache(tmp_path, settings):  # 8 days old -> 1 HTTP call, cache rewritten
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** with `csv.DictReader` over the downloaded text, reading line by line.
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `feat: lot sizes from Dhan instrument master`

---

### Task 3: Costs and position sizing

**Files:** Create `src/optagent/backtest/__init__.py` and `src/optagent/backtest/costs.py`; put `size_position` in `src/optagent/backtest/rules.py`. Test: `tests/test_costs.py`, `tests/test_rules.py` (sizing part).

**Interfaces:**
- Produces:
  - `Costs`, a frozen dataclass with fields `brokerage, stt, exchange_txn, sebi, stamp, gst, total: float`.
  - `stt_rate(cfg: CostConfig, on: date | None) -> float` returns `cfg.stt_sell_pct` when `cost_mode == "current"` or `on` is None. Otherwise it returns the `stt_history` rate whose effective date is the latest one ≤ `on`.
  - `trade_costs(cfg: CostConfig, exchange: str, entry_price: float, exit_price: float, qty: int, on: date | None = None) -> Costs` for one buy plus one sell order, with STT at `stt_rate(cfg, on)`. Where buy = entry × qty and sell = exit × qty:

    | Component | Formula |
    |---|---|
    | `brokerage` | 2 × brokerage_per_order |
    | `stt` | sell × stt% |
    | `exchange_txn` | (buy + sell) × txn%[exchange] |
    | `sebi` | (buy + sell) × sebi% |
    | `stamp` | buy × stamp% |
    | `gst` | gst% × (brokerage + exchange_txn + sebi) |
  - `apply_slippage(cfg: CostConfig, price: float, side: str) -> float`. The slip is `max(slippage_min, price × slippage_pct/100)`. `"BUY"` adds the slip; `"SELL"` subtracts it, with a floor at 0.05.
  - `size_position(equity: float, entry_price: float, lot_size: int, risk: RiskConfig) -> int` returns `floor(equity × max_risk_per_trade_pct/100 / (entry_price × stop_loss_pct/100 × lot_size))`, where 0 means skip.

- [ ] **Step 1: Write the failing tests**

```python
def test_trade_costs_matches_worked_example(settings):
    # 1 NIFTY lot (65) bought at 120, sold at 132 on NSE (published 2026 worked example: total Rs 67.19)
    c = trade_costs(settings.costs, "NSE", 120.0, 132.0, 65)
    assert c.brokerage == 40.0 and c.stt == pytest.approx(12.87, abs=0.01)
    assert c.exchange_txn == pytest.approx(5.82, abs=0.01) and c.stamp == pytest.approx(0.23, abs=0.01)
    assert c.gst == pytest.approx(8.25, abs=0.01) and c.total == pytest.approx(67.19, abs=0.02)

def test_bse_uses_bse_rate(settings):
    assert trade_costs(settings.costs, "BSE", 100.0, 100.0, 20).exchange_txn == pytest.approx(4000 * 0.0325 / 100)

def test_slippage_min_and_pct(settings):
    assert apply_slippage(settings.costs, 20.0, "BUY") == pytest.approx(20.10)   # min 0.10 wins
    assert apply_slippage(settings.costs, 200.0, "SELL") == pytest.approx(199.60)  # 0.2% wins

def test_stt_rate_current_vs_historical(settings):
    hist = replace(settings.costs, cost_mode="historical")
    assert stt_rate(settings.costs, date(2024, 1, 2)) == 0.15            # current mode ignores the date
    assert stt_rate(hist, date(2024, 1, 2)) == 0.0625 and stt_rate(hist, date(2025, 1, 2)) == 0.1
    assert stt_rate(hist, date(2026, 4, 1)) == 0.15

def test_size_position(settings):
    assert size_position(100000, 100.0, 65, settings.risk) == 1     # risk 2000 / (25*65=1625)

def test_size_below_one_lot_is_zero(settings):
    assert size_position(100000, 400.0, 30, settings.risk) == 0     # BANKNIFTY: 100*30=3000 > 2000
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL (ImportError).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `feat: Indian F&O costs, slippage and position sizing`

---

### Task 4: Position manager (exit rules)

**Files:** Modify `src/optagent/backtest/rules.py`. Test: `tests/test_rules.py`.

**Interfaces:**
- Consumes: `RiskConfig`, `CostConfig`, `apply_slippage`
- Produces:
  - `Exit(ts: datetime, price: float, reason: str)`. `reason` is one of `STOP`, `TRAIL`, `TARGET`, `TIME`, `SQUARE_OFF`, `SQUARE_OFF_STALE`, `DAILY_LOSS`. `price` already includes sell slippage.
  - `PositionManager(entry_ts: datetime, entry_price: float, risk: RiskConfig, costs: CostConfig)`:
    - `entry_price` is the filled price, including buy slippage.
    - `.stop` starts at `entry × (1 − stop%)`.
    - `.peak` starts at `entry`.
    - `.last_close` starts at `entry`.
  - `on_bar(ts: datetime, o: float, h: float, l: float, c: float) -> Exit | None`. Checks run in this order:
    1. If `ts.time() >= square_off_at`, exit `SQUARE_OFF` at `o`.
    2. If `o <= stop`, exit at `o` (a gap). Else if `l <= stop`, exit at `stop`. The reason is `STOP` while the stop is below entry, otherwise `TRAIL`.
    3. Update `peak = max(peak, h)`. If `peak >= entry + d`, where `d = entry × stop%`, set `stop = max(stop, entry, peak − d)`. The new stop applies from the **next** bar.
    4. If `take_profit_pct > 0` and `h >= entry × (1 + take_profit_pct/100)`, exit `TARGET` at that price (checked after the stop, so the worst case comes first).
    5. If minutes since entry ≥ `holding_minutes`, exit `TIME` at `c`.
    6. Set `last_close = c` and return None.
  - `force_exit(ts: datetime, price: float, reason: str) -> Exit` applies sell slippage.

- [ ] **Step 1: Write the failing tests.** Entry 100 at 10:00, with default risk. Prices in the assertions are shown before slippage; the tests compare against `apply_slippage(..., "SELL")`.

```python
def test_stop_hit_exits_at_stop():               # bar 10:01 o=99 h=100 l=74 -> STOP at 75
def test_gap_below_stop_fills_at_open():         # bar o=70 l=65 -> STOP at 70
def test_trail_moves_to_breakeven_then_trails(): # bar h=126 -> next bar stop == 101; bar l=100 -> TRAIL at 101
def test_trail_never_moves_down():               # h=140 (stop 115), then h=130 -> stop stays 115
def test_same_bar_high_does_not_tighten_stop():  # one bar h=130 l=90: no exit on that bar (stop still 75)
def test_time_exit_after_holding_minutes():      # flat bars; 10:30 bar -> TIME at its close
def test_square_off_at_1515():                   # bar 15:15 -> SQUARE_OFF at its open
def test_take_profit_off_by_default():           # h=200 -> no TARGET exit (trail handles it)
def test_take_profit_when_enabled():             # take_profit_pct=50, bar h=151 l=120 -> TARGET at 150
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL.
- [ ] **Step 3: Implement `PositionManager`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `feat: position manager with stop, trail, time exit, square-off`

---

### Task 5: Market data in one shape

**Files:** Create `src/optagent/backtest/data.py`. Test: `tests/test_bt_data.py`.

**Interfaces:**
- Consumes: `ParquetStore`, the datasets written by Plan 1 (`index_1m`, `option_1m`, `rolling_1m`)
- Produces:
  - `CONTRACT_COLUMNS = ["ts", "strike", "option_type", "open", "high", "low", "close", "volume", "oi"]`.
  - `MarketData(store: ParquetStore)`:
    - **Caching:** loads and caches per `(dataset, underlying, calendar month)`. Use one `store.read` per month with a `ts` range filter written with explicit `+05:30` offsets, never `CAST(ts AS DATE)`.
    - `index_bars(underlying: str, day: date, minutes: int = 1) -> DataFrame` returns `CANDLE_COLUMNS`, sorted by ts. With `minutes=5`, 1-minute bars are resampled to 5-minute bars labelled by their **start** (09:15, 09:20, …): first open, max high, min low, last close, sum volume. A 5-minute bar is only usable by a strategy at minute *t* if its last minute is ≤ *t*; this is enforced in `MinuteContext`.
    - `contract_bars(underlying: str, day: date) -> DataFrame` returns `CONTRACT_COLUMNS` for the **nearest expiry ≥ day**:
      - If `option_1m` has rows for that day, use them, keeping the smallest `expiry ≥ day`.
      - Otherwise use `rolling_1m` rows for that day, with code `"1"` and the index's flag. Each row already carries its absolute `strike`, so map (ts, offset, option_type) to (ts, strike, option_type).
      - If two rows share the same (ts, strike, option_type), keep the one with the smallest |offset|.
      - Sort by ts, then strike.
    - `trading_days(underlying: str, start: date, end: date) -> list[date]` returns days in `[start, end)` that have both index bars and contract bars, using partition folder names and rolling chunk files rather than reading every file.

- [ ] **Step 1: Write the failing tests.** Fixtures are written with `ParquetStore` in the Plan 1 shapes.

```python
def test_contract_bars_from_option_1m_nearest_expiry(tmp_path):  # two expiries stored -> only nearest returned
def test_contract_bars_from_rolling_maps_offsets_to_strikes(tmp_path):
    # rolling rows: offset 0 strike 25650, offset +1 strike 25700 at 09:15 -> 2 CE rows with those strikes
def test_contract_bars_prefers_option_1m_over_rolling(tmp_path):
def test_index_bars_sorted_and_ist(tmp_path):
def test_index_bars_5_minute_resample(tmp_path):  # 09:15..09:24 1-min -> two bars 09:15, 09:20 with correct OHLC
def test_trading_days_requires_both(tmp_path):    # index only on day A, both on day B -> [B]
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL.
- [ ] **Step 3: Implement `MarketData`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `feat: backtest market data loader (rolling + recorded options)`

---

### Task 6: Strategy interface, ORB baseline and engine

**Files:** Create `src/optagent/backtest/strategy.py` and `src/optagent/backtest/engine.py`. Test: `tests/test_strategy.py`, `tests/test_engine.py`.

**Interfaces:**
- Consumes: Tasks 1–5
- Produces:
  - **Strategy types:**
    - `Signal(option_type: str, offset: int, reason: str, score: float = 1.0, expected_return_pct: float | None = None)`, a frozen dataclass.
    - `MinuteContext(underlying: str, ts: datetime, index_bars: DataFrame, chain: DataFrame)`:
      - `index_bars` holds today's index bars up to and **including** `ts`.
      - `chain` is `contract_bars` rows at exactly `ts`.
      - It has a `spot` property (the close of the last index bar) and an `atm_strike` property (the chain strike closest to spot, or None).
      - `bars(minutes: int) -> DataFrame` returns today's index bars at that resolution, keeping only **completed** bars, i.e. those whose last minute is ≤ `ts`.
    - `Strategy`, a Protocol with `name: str` and `signal(ctx: MinuteContext) -> Signal | None`.
  - **Baseline:** `OpeningRangeBreakout(range_minutes: int = 15)`, with `name = "orb"`:
    - The opening range is the high and low of the first `range_minutes` bars (09:15–09:29).
    - From the end of the range: if close > OR high, return `Signal("CE", 0, "ORB up")`; if close < OR low, return `Signal("PE", 0, "ORB down")`.
    - At most one signal per direction per day per underlying. State resets on a new day.
  - **Engine:** `run_backtest(data: MarketData, strategy: Strategy, settings: Settings, lot_sizes: dict[str, int], start: date, end: date, underlyings: list[str]) -> BacktestResult`.
  - **Result:** `BacktestResult(trades: DataFrame, daily: DataFrame, skipped: dict[str, int])`:
    - `trades` columns: `underlying, signal_ts, entry_ts, exit_ts, strike, option_type, lots, qty, entry_price, exit_price, gross_pnl, costs, net_pnl, exit_reason, signal_reason`.
    - `daily` columns: `day, start_equity, net_pnl, trades, halted`.
    - `skipped` keys: `size_below_one_lot`, `no_contract`, `max_trades`, `after_cutoff`, `position_open`, `missing_next_bar`, `daily_halt`, `loss_streak`, `reward_risk`.
  - **Engine loop** for each day in the union of `trading_days`, and each minute in the union of bar timestamps:
    1. Fill entries pending from the previous minute at this bar's open, plus buy slippage. A missing bar means `missing_next_bar`, and the entry is dropped. Sizing uses `size_position(start_equity, filled_price, lot)`, and 0 means `size_below_one_lot`. A filled entry counts toward `max_trades_per_day`.
    2. Run `on_bar` for every open position whose contract has a bar at `ts`. A position without a bar keeps its `last_close`. At or after `square_off_at`, a position with no bar is closed with `force_exit(ts, last_close, "SQUARE_OFF_STALE")`.
    3. **Daily loss check.** If realised net P&L today plus unrealised P&L (at `last_close`) is ≤ −`max_daily_loss_pct`% × `start_equity`:
       - close all positions with `force_exit(ts, last_close, "DAILY_LOSS")`,
       - set `halted` for the rest of the day,
       - count later signals as `daily_halt`.
    4. If `ts.time() < no_new_entries_after` (otherwise count `after_cutoff`), and there is no open or pending position on that underlying (otherwise count `position_open`), and fewer than `max_trades_per_day` trades were filled today (otherwise count `max_trades`), then call `strategy.signal(ctx)`. Resolve `atm_strike + offset × strike_step`, where the step is the gap between adjacent chain strikes. If that contract isn't in the chain at `ts`, count `no_contract`; otherwise queue the entry for the next minute.
    5. Net P&L = `(exit − entry) × qty − trade_costs(..., on=day).total`. Equity carries over to the next day.
    6. **Loss streak.** After each closed trade, update today's consecutive-loss count (net P&L < 0 adds one, otherwise it resets). At `max_consecutive_losses`, stop new entries for the day, counting later signals as `loss_streak`. Open positions keep their normal exits.
    7. **Reward:risk filter.** A signal with `expected_return_pct` below `min_reward_risk × stop_loss_pct` is skipped as `reward_risk`. Signals without it (such as the ORB baseline) are not filtered.

- [ ] **Step 1: Write the failing tests.** Build tiny synthetic **fixture** bars in-memory with a `FakeMarketData` that has the same methods; these are test fixtures, not a pricing model.

```python
def test_orb_signals_up_once_per_day():            # index breaks OR high at 09:40 and again 10:10 -> one CE signal
def test_orb_no_signal_inside_range():
def test_entry_fills_next_bar_open_with_slippage():  # signal at 09:40 -> entry_ts 09:41, price = open + slip
def test_trade_pnl_includes_costs():               # net_pnl == gross - trade_costs(...).total
def test_one_position_per_index_and_max_trades():
def test_daily_loss_closes_all_and_halts():        # two indices open, combined loss > 4% -> both DAILY_LOSS, halted
def test_missing_bars_hold_then_stale_square_off():
def test_signal_without_contract_is_skipped():     # PE side missing -> skipped["no_contract"] == 1
def test_skipped_reasons_counted():                # BANKNIFTY premium 400, lot 30, capital 1L -> size_below_one_lot
def test_no_fill_after_cutoff_or_missing_next_bar():
def test_equity_compounds_across_days():           # day 2 start_equity == capital + day 1 net
def test_two_losses_in_a_row_stop_the_day():       # 2 losing trades -> 3rd signal skipped as loss_streak; next day trades
def test_reward_risk_filter():                     # expected_return_pct=30 with stop 25 -> skipped (needs 37.5)
def test_orb_uses_only_completed_5min_bars():
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL.
- [ ] **Step 3: Implement the strategy and the engine.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `feat: strategy interface, ORB baseline, backtest engine`

---

### Task 7: Report and CLI

**Files:** Create `src/optagent/backtest/report.py`; modify `src/optagent/cli.py` and `README.md`. Test: `tests/test_report.py`, `tests/test_cli.py`.

**Interfaces:**
- Consumes: `BacktestResult`, `load_lot_sizes`, `MarketData`, `run_backtest`, `OpeningRangeBreakout`
- Produces:
  - `summarize(result: BacktestResult, capital: float) -> dict` with these keys:
    - `trades`, `win_rate`, `avg_win`, `avg_loss`, `payoff_ratio` (avg_win / |avg_loss|, or None when there are no losses), `net_pnl`, `gross_pnl`, `total_costs`, `return_pct`
    - `max_drawdown`, `max_drawdown_pct` (on end-of-day equity), `largest_loss`
    - `profit_factor` (gross wins ÷ |gross losses| after costs, or None when there are no losses), `expectancy` (average net P&L per trade), `sharpe_daily` (mean ÷ std of daily net returns × √252, or None with fewer than 2 days)
    - `by_regime: dict` groups trades by the day's India VIX level at 09:15, split into terciles (low/mid/high) over the tested range, using `index_1m` idx `INDIAVIX`. Regime is "unknown" when VIX is missing.
    - `exit_reasons: dict`, `by_underlying: dict`, `by_month: dict`, `skipped: dict`
    - Zero trades give `trades == 0` with the other numbers None, not a crash.
  - `write_report(result: BacktestResult, summary: dict, out_dir: Path) -> Path` writes `trades.csv`, `daily.csv` and `summary.md`. In `summary.md`, the first table is **Avg win vs Avg loss**, then net P&L after costs, then the rest, and the run parameters go at the bottom.
  - **CLI:**
    - `optagent refresh-instruments` prints the lot sizes.
    - `optagent backtest [--strategy orb] [--underlying NIFTY|SENSEX|BANKNIFTY|ALL] [--start] [--end] [--capital] [--cost-mode current|historical]` (default underlying **NIFTY**):
      - writes to `reports/backtest-<strategy>-<YYYYmmdd-HHMMSS>/` and prints the summary;
      - when there are no trading days with option data, prints `No option data for this range yet` and exits 1;
      - `--capital` overrides `risk.capital`.
  - Add `reports/` to `.gitignore`. The README gains a "Backtesting" section.

- [ ] **Step 1: Write the failing tests**

```python
def test_summarize_core_metrics():   # 3 trades: +300, +100, -200 -> win_rate 2/3, avg_win 200, avg_loss -200, payoff 1.0
def test_summarize_zero_trades():    # trades == 0, avg_win is None
def test_max_drawdown_on_daily_equity():  # equity 100k -> 103k -> 99k -> 101k -> dd 4000, 3.88%
def test_profit_factor_expectancy_sharpe():  # trades +300,+100,-200 -> PF 2.0, expectancy 66.67
def test_by_regime_uses_vix_terciles():
def test_write_report_files(tmp_path):    # summary.md first table header contains "Avg win" and "Avg loss"
def test_cli_backtest_no_data(tmp_path, capsys, monkeypatch):  # empty data dir -> rc 1, message printed
```

- [ ] **Step 2: Run them to check they fail.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Live smoke test.**

  | Run | Expected |
  |---|---|
  | `uv run optagent refresh-instruments` | NIFTY 65, BANKNIFTY 30, SENSEX 20 (as of Nov 2026) |
  | `uv run optagent backtest --start <first recorded day> --end <today>` | Runs on whatever `option_1m` exists; report folder created; or the "No option data" message if none |
- [ ] **Step 6: Commit.** `feat: backtest report and CLI`
