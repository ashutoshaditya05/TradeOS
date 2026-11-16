# Scalp Direction + Trade-Quality Model Implementation Plan (Plan 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the approved scalping system:
- a NIFTY direction predictor (UP / DOWN / SIDEWAYS over 15 and 30 minutes) from price action, SMC, the option chain and VIX;
- a trade-quality model judging the exact 1-ITM option (its IV and greeks), giving P(scalp profitable after costs);
- an honest walk-forward evaluation through the existing engine with the user's scalp exits and 4 fixed lots.

**Architecture:**
- Causal, per-day feature matrices (one row per minute, every value computable from bars at or before that minute; tested by prefix invariance).
- Labels from NIFTY returns (direction) and from replaying the 1-ITM option through the points-based exits (trade quality).
- Monthly expanding walk-forward produces out-of-fold predictions for every month from 2024-01.
- Thresholds are chosen on 2024–2025 with a fast sequential simulator (same day rules as the engine) and a bootstrap lower bound. The final numbers come from the real engine, run once on validation and once on test.

**Tech Stack:** Python 3.12, pandas/NumPy, LightGBM, scikit-learn metrics, existing `optagent.backtest` and `optagent.ml` modules.

**Spec:** `docs/superpowers/specs/2026-11-16-scalp-direction-model-design.md` (all sections), plus `docs/superpowers/specs/2026-11-16-option-buying-agent-design.md` for the global rules.

## Global Constraints

- Everything from Plans 1–3: IST timestamps, `uv run`, real data only, costs in every number, IV calculated from prices (never the vendor's), commit trailer.
- **Scalp rules, exactly:**

  | Rule | Value |
  |---|---|
  | Strike | 1-ITM: CE offset −1, PE offset +1 from the ATM strike (strike nearest spot at the decision minute) |
  | Size | Always 4 lots, no outlay cap |
  | Stop | Entry − 15 option points |
  | Lock and trail | When the high reaches entry + 30, the stop becomes max(stop, entry + 20, peak − 10) and only rises |
  | Time limit | 30 minutes |
  | Day rules | No entries after 14:45; square-off 15:15; daily loss 4% of start equity; stop after 2 losses in a row; max 5 trades/day; one position at a time |
  | Entry | At the next minute's open + slippage (no lookahead) |
- **Decision minutes:** every minute from 09:30 to 14:45 (316 per day).
- **Gate:** direction = argmax(P30_UP, P30_DOWN); trade if P30[direction] ≥ *a* and P_profit[direction's 1-ITM option] ≥ *b*. P15 feeds the trade model as features.
- **Walk-forward:**
  - Monthly, expanding.
  - Direction out-of-fold (OOF) predictions start 2022-07 (training needs ≥ 7 months).
  - Trade model OOF starts 2024-01, trained on rows that carry OOF direction probabilities.
  - Validation = 2024-01..2025-12; test = 2026-01..latest, looked at once.
- **Threshold acceptance:** ≥ 60 validation trades **and** day-block bootstrap (2,000 resamples, seed 42) 5th percentile of total validation net P&L > 0. Otherwise the verdict is NOT READY.
- **SMC parameters:**
  - fractal swing k = 2 (a swing at bar i is known from bar i+2);
  - order-block displacement ≥ 1.5 × ATR(14);
  - equal highs/lows within 0.03%;
  - a sweep reclaims within 3 bars.
- **Model settings:** at most 4 LightGBM settings per model, chosen on validation only; `seed=42`, deterministic.
- **Percent mode stays available:** the ORB/v1 behaviour (percent exits, risk-based sizing) is kept and selected by config. `config/settings.toml` defaults switch to the scalp rules.

## Review Focus

1. **SMC lookahead:** a swing, BOS, order block or sweep used before its confirming bar would make the predictor look brilliant. (Task 3 `test_whole_day_matrix_equals_prefix_matrix`, run on real data too)
2. **Direction band using the current day's future:** the SIDEWAYS band must come from the previous 20 days only. (Task 2 `test_band_uses_only_previous_days`)
3. **Trade model trained on in-sample direction probabilities:** its direction inputs must be OOF. (Task 6 `test_trade_model_rows_use_oof_direction_probs`)
4. **Thresholds or settings touching 2026:** selection code must never see test months. (Task 7 `test_selection_ignores_test_months`)
5. **Points-mode stop on a gap:** a bar opening below the stop fills at the open, so the loss can exceed 15 points. (Task 1 `test_points_gap_fills_at_open`)
6. **Engine and fast simulator disagreeing:** if the sequential simulator used for thresholds differs from the engine, the chosen thresholds mean nothing. (Task 7 `test_fast_sim_matches_engine`)

---

## File Structure

```
config/settings.toml                  # + exit_mode, points exits, sizing_mode, fixed_lots (defaults = scalp)
src/optagent/config.py                # RiskConfig new fields
src/optagent/backtest/rules.py        # points-mode PositionManager, fixed-lot risk
src/optagent/backtest/engine.py       # sizing_mode fixed_lots; skip reason daily_room
src/optagent/ml/scalp_labels.py       # direction labels (+band), trade labels for 1-ITM CE/PE
src/optagent/ml/pa_features.py        # price action + indicators, 1/5/15-min, causal matrix per day
src/optagent/ml/smc.py                # swings, BOS/CHoCH, order blocks, FVG, sweeps, premium/discount (causal)
src/optagent/ml/chain_features.py     # chain + 1-ITM strike features (own IV, greeks)
src/optagent/ml/scalp_dataset.py      # per-day rows (features + labels), cache keyed on settings/version
src/optagent/ml/walkforward.py        # monthly OOF direction + trade models, saved predictions
src/optagent/ml/scalp_select.py       # fast sequential sim, threshold grid, bootstrap, baselines
src/optagent/ml/scalp_strategy.py     # Strategy driven by saved OOF predictions
src/optagent/ml/scalp_report.py       # direction metrics, ablation, verdict, trades with reasons
src/optagent/cli.py                   # scalp-dataset, scalp-train
tests/test_scalp_*.py
```

---

### Task 1: Points-based exits and fixed-lot sizing

**Files:** Modify `config/settings.toml`, `src/optagent/config.py`, `src/optagent/backtest/rules.py`, `src/optagent/backtest/engine.py`. Tests: `tests/test_rules.py`, `tests/test_engine.py`, `tests/test_config.py`.

**Interfaces:**
- `RiskConfig` gains these fields:
  - `exit_mode: str` (`"percent"` | `"points"`)
  - `stop_points: float`, `lock_trigger_points: float`, `lock_points: float`, `trail_points: float`
  - `sizing_mode: str` (`"risk"` | `"fixed_lots"`), `fixed_lots: int`
  - Settings defaults: points, 15, 30, 20, 10, fixed_lots, 4. Invalid modes raise `ValueError`.
- `PositionManager` in points mode:
  - `stop = entry − stop_points`.
  - After the stop check on each bar, update `peak`. If `peak ≥ entry + lock_trigger_points`, set `stop = max(stop, entry + lock_points, peak − trail_points)`.
  - The reason is `STOP` while stop < entry, else `TRAIL`. Time and square-off are unchanged.
  - Percent mode is unchanged.
- `risk_per_lot(...)` uses the points stop in points mode.
- Engine sizing in `fixed_lots` mode:
  - `lots = fixed_lots`.
  - The trade is skipped with the new reason `daily_room` when `lots × risk_per_lot > daily_left` (daily limit room after realised P&L and committed at-stop risk).
  - The per-trade 2% budget does not apply in fixed-lot mode.
- `tests/test_engine.py::_run` pins `exit_mode="percent", sizing_mode="risk"` so existing scenarios keep testing percent mode.

- [ ] **Step 1: Failing tests:**
  - `test_points_stop_15`: entry 100, bar low 84 → STOP at 85 (minus slippage).
  - `test_points_gap_fills_at_open`: bar opens 80 → STOP at 80.
  - `test_points_lock_then_trail`:
    - high 130 → next stop 120;
    - high 145 → stop 135;
    - high 138 afterwards → stop stays 135;
    - low 134 → TRAIL at 135.
  - `test_points_no_lock_before_30`: high 129 → stop stays 85.
  - `test_fixed_lots_always_four`: engine trade has lots 4, qty 260 at any premium.
  - `test_fixed_lots_daily_room`: a second loss that would breach 4% → skipped `daily_room`.
  - `test_risk_defaults_scalp`: settings defaults as above.
- [ ] **Step 2: Run, watch fail.** **Step 3: Implement.** **Step 4: Full suite green.** **Step 5: Commit** `feat: points-based scalp exits and fixed-lot sizing`.

---

### Task 2: Scalp labels

**Files:** Create `src/optagent/ml/scalp_labels.py`. Test: `tests/test_scalp_labels.py`.

**Interfaces:**
- `direction_labels(index_by_day: dict[date, pd.DataFrame], horizons=(15, 30), lookback_days=20) -> pd.DataFrame`, with columns `ts, ret_15, band_15, dir_15, ret_30, band_30, dir_30`.
  - `ret_h = close(t+h)/close(t) − 1`, within the same day only (NaN otherwise).
  - `band_h` = ½ × median |ret_h| at the same minute of day over the previous `lookback_days` trading days (NaN until 20 are available).
  - `dir_h` ∈ {0 = DOWN, 1 = SIDEWAYS, 2 = UP}; NaN where `ret` or `band` is NaN.
- `trade_labels(md, day, settings, lot_size, exchange) -> pd.DataFrame`, with columns `decision_ts, ce_strike, ce_net, ce_profit, ce_exit_reason, pe_strike, pe_net, pe_profit, pe_exit_reason`, one row per decision minute 09:30–14:45.
  - CE is the strike at offset −1 from ATM and PE at offset +1.
  - Each is simulated with `simulate_candidate` (Plan 3) under the scalp settings at `fixed_lots × lot_size` quantity.
  - `*_net` is net P&L in ₹ after costs; `*_profit = net > 0`. A missing contract or entry bar gives NaN.
- [ ] **Step 1: Failing tests:**
  - `test_direction_classes_and_band`: synthetic 25 days; check ret, band and class on a hand-computed minute.
  - `test_band_uses_only_previous_days`: changing day 25's own bars does not change day 25's band.
  - `test_ret_never_crosses_day`: the last 15 minutes of a day have NaN `ret_15`.
  - `test_trade_labels_itm_strikes`: spot 25,020, strikes every 50 → ATM 25,000 (closest to spot), CE strike 24,950 (offset −1), PE strike 25,050 (offset +1).
  - `test_trade_labels_match_engine`: one fake day; a scripted CE signal through `run_backtest` (scalp settings) gives the same net as `ce_net`.
- [ ] **Steps 2–5:** run, implement, run, commit `feat: scalp direction and trade labels`.

---

### Task 3: Price action and SMC features (causal)

**Files:** Create `src/optagent/ml/pa_features.py`, `src/optagent/ml/smc.py`. Tests: `tests/test_scalp_pa.py`, `tests/test_scalp_smc.py`.

**Interfaces:**
- `PA_COLUMNS`, `SMC_COLUMNS` (lists).
- `price_action_matrix(day_bars: pd.DataFrame, prev_bars: pd.DataFrame | None, vix_bars: pd.DataFrame | None) -> pd.DataFrame`:
  - One row per minute of `day_bars`, columns `PA_COLUMNS`.
  - The previous day's bars warm up the indicators: EMA 9/20/50, RSI 14, MACD 12/26/9, ATR 14, Bollinger 20/2, ADX 14.
  - Also returns 1/3/5/15/30; candle body and wick shares; consecutive bull/bear count; distances to the day open, opening range (09:15–09:29, NaN before 09:30), previous-day H/L/C and round numbers (50/100/500); position in the day's range; VIX level and changes; minute of day; weekday.
  - 5- and 15-minute versions of returns, RSI, EMA distance and ATR use **completed** higher-timeframe bars only.
- `smc_matrix(day_bars: pd.DataFrame, prev_bars: pd.DataFrame | None) -> pd.DataFrame` gives `SMC_COLUMNS` on the 1- and 5-minute timeframes:
  - last confirmed swing high and low distance;
  - BOS direction and minutes since; CHoCH flag and minutes since;
  - nearest unmitigated bullish and bearish order-block distance; inside-OB flag;
  - nearest unfilled bullish and bearish FVG distance and size; FVG-just-filled flag;
  - sweep direction (+1 / −1 / 0) and minutes since, for equal highs/lows, previous-day H/L and OR H/L;
  - premium/discount position in the current swing range.
  - All per the Global Constraints parameters.
- [ ] **Step 1: Failing tests:**
  - `test_whole_day_matrix_equals_prefix_matrix` (the key test): for synthetic and **real** days (skip if no data), for t in {09:31, 10:00, 12:30, 14:45}, the row for t from the whole day equals the last row computed from bars[:t+1]. Run it for both PA and SMC.
  - `test_swing_confirmed_after_k_bars`: a swing high at 10:00 is not visible at 10:01, but is at 10:02.
  - `test_bos_and_choch`: hand-made up-trend, then a break of the last higher low → CHoCH = 1, BOS direction = −1.
  - `test_fvg_detect_and_fill`: three candles with low[2] > high[0] → bullish FVG; later price trades into it → filled flag.
  - `test_order_block`: last down candle before a 2×ATR up move → bullish OB at its range; mitigated when revisited.
  - `test_liquidity_sweep`: wick above the previous-day high, close back below within 3 bars → sweep −1.
  - `test_rsi_ema_known_values` against hand-computed sequences.
- [ ] **Steps 2–5:** run, implement (NumPy loops over a day are fine; ~375 bars), run, commit `feat: causal price-action and SMC features`.

---

### Task 4: Option-chain and 1-ITM strike features; ATM±10 download

**Files:** Create `src/optagent/ml/chain_features.py`. Test: `tests/test_scalp_chain.py`.

**Interfaces:**
- `CHAIN_COLUMNS`:
  - `pcr_oi`, `pcr_chg_15`, `ce_oi_chg_15_near`, `pe_oi_chg_15_near`;
  - `call_wall_dist`, `put_wall_dist`, `call_wall_oi_share`, `put_wall_oi_share`;
  - `iv_skew`, `iv_skew_chg_15`, `straddle`, `straddle_chg_15`, `chain_width`.
- `STRIKE_COLUMNS`, each with a `ce_` and a `pe_` version:
  - `prem`, `prem_ret_1/5/15`, `iv`, `iv_chg_5`, `delta`, `gamma`, `theta_day`, `vega`;
  - `oi`, `oi_chg_15`, `stop_share` (15 ÷ premium), `theta_30_share` (|theta| × 30/375 ÷ premium);
  - `days_to_expiry`, `is_expiry_day`.
- `chain_matrix(dd: DayData, decision_ts: list[datetime]) -> pd.DataFrame` and `strike_matrix(dd: DayData, decision_ts) -> pd.DataFrame`. They reuse Plan 3's `DayData`, which already holds our own IV. Add `bs_gamma` to `greeks.py`.
- `chain_width` records how many strikes were available on each side (3 or 10).
- **Data:** run `uv run optagent backfill rolling --underlying NIFTY --offsets 10` (after 15:50 or `--force` outside market hours); it resumes and fetches only the ±4..±10 files.
- [ ] **Step 1: Failing tests:**
  - `test_pcr_and_walls` on a synthetic chain;
  - `test_iv_skew_uses_otm_sides` (OTM put = strike below spot PE, OTM call = strike above spot CE);
  - `test_strike_greeks_from_own_iv`;
  - `test_chain_features_causal` (prefix invariance as in Task 3).
- [ ] **Steps 2–4:** run, implement, run.
- [ ] **Step 5: Start the ATM±10 download** in the background and record its result in the ledger. **Commit** `feat: option-chain and strike features`.

---

### Task 5: Scalp dataset

**Files:** Create `src/optagent/ml/scalp_dataset.py`; modify `cli.py` (`scalp-dataset`). Test: `tests/test_scalp_dataset.py`.

**Interfaces:**
- `SCALP_FEATURE_GROUPS = {"price_action": PA_COLUMNS, "smc": SMC_COLUMNS, "chain": CHAIN_COLUMNS, "strike": STRIKE_COLUMNS}`.
- `DIRECTION_FEATURES = PA + SMC + CHAIN` (VIX and time are inside PA).
- `build_scalp_dataset(md, underlying, start, end, settings, lot_size, cache_dir) -> pd.DataFrame`: one row per decision minute with `day, ts`, all feature groups, the direction labels and the trade labels.
  - Cached per day under `cache_key` (Plan 3) extended with `SCALP_VERSION = 1` and the scalp settings.
  - Days with fewer than 300 index bars are skipped.
- [ ] **Step 1: Failing tests:**
  - `test_rows_per_day_316`;
  - `test_cache_key_changes_with_scalp_settings`;
  - `test_no_label_columns_in_feature_groups`;
  - `test_dataset_row_matches_component_functions`.
- [ ] **Steps 2–4:** run, implement, run.
- [ ] **Step 5: Live build:** `uv run optagent scalp-dataset` prints rows per year (expect ~389k rows). **Commit** `feat: scalp dataset builder`.

---

### Task 6: Walk-forward models with out-of-fold predictions

**Files:** Create `src/optagent/ml/walkforward.py`. Test: `tests/test_scalp_walkforward.py`.

**Interfaces:**
- `DIRECTION_GRID` and `TRADE_GRID`, 4 settings each (`num_leaves` 15/31 × `min_data_in_leaf` 300/1000, `learning_rate` 0.05, 300 rounds, no early stopping inside a fold, `seed` 42, deterministic).
- `walk_forward_direction(df, horizon, params, first_month) -> pd.DataFrame` gives `ts, p{h}_down, p{h}_side, p{h}_up, fold_month`. For each month M ≥ `first_month`, it fits on all rows with `day < first day of M` and a non-NaN label, then predicts M.
- `walk_forward_trade(df_with_oof, params, first_month) -> pd.DataFrame` gives `ts, p_profit_ce, p_profit_pe`. It trains one binary model on stacked CE and PE rows: features = `STRIKE` (side-specific columns mapped to generic names) + `is_ce` + OOF `p15_*`, `p30_*`; target `*_profit`.
- `select_setting(...)`:
  - Direction: mean validation log-loss.
  - Trade: validation AUC.
  - Uses **validation months only**.
- `run_walk_forward(df, out_dir) -> Path` saves `predictions.parquet` (all OOF columns, 2022-07..latest for direction and 2024-01..latest for trade) plus `models.json` (chosen settings).
- [ ] **Step 1: Failing tests:**
  - `test_fold_trains_only_on_earlier_months` (spy on fit rows: max train day < month start);
  - `test_trade_model_rows_use_oof_direction_probs`;
  - `test_select_setting_uses_validation_only` (test-month labels randomised → same choice);
  - `test_predictions_cover_expected_months`.
- [ ] **Steps 2–5:** run, implement, run, commit `feat: monthly walk-forward direction and trade models`.

---

### Task 7: Thresholds, fast simulator, baselines, strategy

**Files:** Create `src/optagent/ml/scalp_select.py`, `src/optagent/ml/scalp_strategy.py`. Test: `tests/test_scalp_select.py`.

**Interfaces:**
- `simulate_sequence(rows: pd.DataFrame, take: np.ndarray, side: np.ndarray, risk: RiskConfig, capital: float) -> pd.DataFrame` is the fast day-by-day simulator. `rows` carry `ts, day, ce_net, pe_net, ce_exit_ts, pe_exit_ts`. It applies one position at a time (blocked until exit), max trades, the 2-loss streak and the 4% daily limit (realised), and returns trades.
- `choose_thresholds(val_rows, preds, risk, capital) -> dict | None`:
  - Grid *a* ∈ {0.40, 0.45, …, 0.70}, *b* ∈ {0.40, 0.45, …, 0.70}.
  - Keep pairs with ≥ 60 trades and bootstrap p5 > 0. Pick the highest validation net among them. `None` if none.
- `bootstrap_p5(daily_pnl: pd.Series, n=2000, seed=42) -> float` resamples days.
- Baselines on the same rows and rules:
  - `random_baseline(rows, rate, seeds=20)`: random minutes at the model's trade rate, random side.
  - `momentum_baseline(rows)`: at the model's trade minutes, side = sign of the last 15-minute NIFTY return.
  - ORB through the engine with scalp settings.
- `ScalpStrategy(predictions: pd.DataFrame, a: float, b: float)` implements `Strategy`: at a decision minute with a saved prediction, if the gate passes, returns `Signal("CE", -1, ...)` or `Signal("PE", +1, ...)` with the probabilities in the reason.
- [ ] **Step 1: Failing tests:**
  - `test_fast_sim_matches_engine`: a fake month with labels from Task 2 and a fixed signal pattern gives the same trades and net from `simulate_sequence` as from `run_backtest` with `ScalpStrategy`.
  - `test_selection_ignores_test_months`.
  - `test_threshold_requires_bootstrap_and_60_trades`.
  - `test_random_baseline_rate`.
  - `test_strategy_signals_itm_offsets`.
- [ ] **Steps 2–5:** run, implement, run, commit `feat: threshold selection, baselines and scalp strategy`.

---

### Task 8: Report, ablation, CLI and the live run

**Files:** Create `src/optagent/ml/scalp_report.py`; modify `cli.py` (`scalp-train`). Test: `tests/test_scalp_report.py`.

**Interfaces:**
- `direction_metrics(preds, labels, months) -> pd.DataFrame`: per horizon and month, accuracy, balanced accuracy and log-loss for the model, "majority class" (from training months) and "momentum" (sign of the last h-minute return, SIDEWAYS when inside the band).
- `ablation(df, out_dir)`: re-runs direction walk-forward on **validation months only**, dropping one group at a time (price_action, smc, chain). It reports the change in log-loss and in simulated validation net at the chosen thresholds. Strike-group ablation applies to the trade model.
- `scalp_verdict(results) -> str`: PASSED only per spec Section 10, otherwise NOT READY with reasons.
- `write_scalp_report(...)` writes `reports/scalp-<timestamp>/summary.md` in this order:
  1. verdict;
  2. trading results for validation and test (model, random ≥ 20 seeds, momentum, ORB), with trades, win rate, avg win, avg loss, net, max drawdown;
  3. direction accuracy tables;
  4. which ideas matter (ablation + top features);
  5. by month and expiry vs non-expiry;
  6. parameters.

  It also writes `trades.csv`, one row per test and validation trade with the top 3 reasons (LightGBM `pred_contrib`).
- `optagent scalp-train` builds or loads the dataset, runs the walk-forward, chooses thresholds on validation, runs the **engine** once on validation and once on test with `ScalpStrategy`, runs the baselines and ablation, and writes the report. It prints with `console_text`.
- [ ] **Step 1: Failing tests:**
  - `test_verdict_not_ready_when_test_net_negative`;
  - `test_verdict_requires_beating_momentum`;
  - `test_direction_metrics_baselines`;
  - `test_report_order_and_trades_csv`.
- [ ] **Steps 2–4:** run, implement, full suite.
- [ ] **Step 5: Live run:** `uv run optagent scalp-train`. The report is written and the verdict printed plainly, whatever it is.
- [ ] **Step 6: Commit** `feat: scalp evaluation report and train command`.
