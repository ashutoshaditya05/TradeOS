# Option Buying Agent — Design

**Date:** 2026-11-16
**Status:** Draft, waiting for approval
**Scope:** Intraday option *buying* agent for NIFTY, BANKNIFTY, SENSEX. Paper trading only. The option *selling* agent is a separate, later project that reuses the data layer and backtester built here.

---

## 1. Intent: why this exists

The user trades intraday option buying by hand on NIFTY, BANKNIFTY and SENSEX. Their core problem in their own words: **"I win small but lose very big."**

They want a self-learning agent that:
- studies historical market data and finds entry patterns better than their manual ones,
- is personalised to them (later it also learns from their own trade history, which they will share),
- paper trades for about **6 months** before any real money is used.

Small wins with large losses usually come from exits and position sizing, not entries. So the agent must enforce strict exits and risk limits from day one, as well as finding better entries.

## 2. Goals

1. **Historical dataset.** As many years as Dhan provides (up to about 5) of 1-minute data for expired index options at strikes around ATM, for all three indices: OHLC, volume, OI, IV and spot. Also 1-minute index candles and India VIX.
2. **Live recorder.** Every minute during market hours, save an option chain snapshot for each index: strikes around ATM, LTP, bid/ask, OI, IV and greeks if available. Over time this becomes the agent's own dataset, with fields the historical endpoint lacks, such as bid/ask.
3. **Backtester with realistic Indian costs.** It includes brokerage, STT, exchange transaction charges, SEBI fee, stamp duty, GST and spread-based slippage. Lot size and expiry come from data or the instrument master for each date; they are never hardcoded, because both have changed several times since 2024.
4. **Baseline strategy.** The user's manual rules written as code, so the model has something concrete to beat. Until the user describes their rules or shares a tradebook, use a simple placeholder baseline (for example, an opening-range breakout that buys the ATM option).
5. **ML entry model.** Every minute it decides: *buy CE*, *buy PE* or *no trade* for each index. Section 6 has the details.
6. **Exit and risk rules (fixed rules, not learned at first).** These directly address the "lose very big" problem. Section 7 has the details.
7. **Paper trading engine.** Runs live during market hours on live data. It simulates fills at the ask for buys and the bid for sells, plus slippage, and logs every trade with the reason it was taken.
8. **Self-learning loop.** Retrain every weekend on all data, including what was recorded that week. A new model replaces the current one only if it performs better on the most recent held-out weeks (champion/challenger). Every model version is kept and can be restored.
9. **Reports and dashboard.** A daily report with trades, net P&L after costs, win rate, **average win vs average loss**, max drawdown and comparison with the baseline. A simple local dashboard to view all of it.
10. **Personalisation (once the user shares data).** Import the user's tradebook / P&L export (Zerodha, Dhan or Angel One CSV) and analyse where the big losses come from: holding time of losers vs winners, time of day, index, expiry day, strike distance. Use the findings as filters or features, for example skipping setups where the user historically loses.

## 3. Non-goals (not in this project)

- Placing real orders. That comes after the 6 months of paper trading, as a separate step that needs SEBI retail-algo compliance through the broker (registered algo/API, static IP).
- The option selling agent.
- Reinforcement learning (it may come later; see Section 5).
- Stock options, MCX, multi-leg strategies such as spreads and straddles. Single-leg buying only.

## 4. Anti-goals (failures even if the code "works")

- **A backtest that looks good but is fake.** Causes include lookahead or leakage, no costs, overfitting, or tuning on the test period. Prevent them with walk-forward validation, a purge gap between train and test, full costs in every result, and a **final hold-out period that is not touched** until the final evaluation.
- **Any path where one trade or one day can lose more than the limit.** That is a bug, not a strategy outcome.
- **Trading on stale or broken data.** If the feed stops, freezes or returns garbage, the agent must stop taking new trades, close or flag open paper positions, and alert, never keep going silently.
- **A black box.** Every signal and trade must log *why*: the model score and its top contributing features.

## 5. Approaches considered

### Data source (user delegated the choice; Claude picked Dhan)

| Option | For | Against |
|---|---|---|
| **A. Dhan API (chosen)** | About 5 years of 1-min *expired* index options data with IV, OI and spot (NSE and BSE, covering all 3 indices); live option chain and live feed from the same API | Data API is paid (confirm the current price); users report occasional option chain API failures; bulk download is slow |
| B. Upstox API | Expired contract candles on the Upstox Plus plan | Users report missing weekly expiries; data has to be fetched contract by contract |
| C. Zerodha Kite Connect | ₹500/month, live and historical data | As far as we know, no minute history for expired option contracts, so no training data on day one |
| Angel One SmartAPI | Free, live feed | As far as we know, no expired option minute history. **Kept as a backup live feed only.** |

**Why A:** historical training data is the bottleneck, and Dhan is the only option that provides years of expired index option minute data with OI and IV. Using one API for history and live data also keeps the code smaller. The user has accounts on all of these brokers.

### Learning method (Claude's call)

- **Chosen: supervised learning plus weekly retraining.** A gradient-boosted tree model (LightGBM) is trained on labelled historical minutes and retrained every week on new data. This is the "self-learning" loop, and it is easy to test, explain and debug.
- **Not chosen (for now): reinforcement learning.** It needs a market simulator, tends to memorise noise on financial data, and is very hard to debug or explain. It may be reconsidered once the supervised system works.

## 6. ML entry model

- **Decision unit:** each index, each minute: `BUY_CE`, `BUY_PE` or `NO_TRADE`.
- **Instrument:** the nearest weekly expiry for NIFTY and SENSEX, the nearest monthly expiry for BANKNIFTY (BANKNIFTY no longer has weekly expiries). Only ATM or one strike either side, so liquidity is reasonable.
- **Label:** if the option had been bought at the ask at minute *t* and managed with the exit rules in Section 7, would it have made a net profit *after costs* within the holding window (default 30 minutes)? The label is computed by running the actual exit rules forward, so the model learns entries that work *with these exits*.
- **Feature families (the builder chooses the exact list):**
  - Index price action: returns over several windows, distance from VWAP, opening range position, recent high/low breaks, realised volatility.
  - Option chain: ATM IV level and change, IV skew between CE and PE, put-call ratio, OI change at ATM ±N strikes, OI build-up vs unwinding.
  - Context: time of day, days to expiry, expiry-day flag, India VIX level and change, gap at the open.
- **Validation:** walk-forward (train on the past, test on the next month, roll forward) with a purge gap. Report results per index and per month, never only as an average.
- **Hold-out:** the most recent ~6 months of history are reserved and used once, for the final go/no-go evaluation before paper trading starts.

## 7. Exit and risk rules (enforced in code, not learned)

All values live in a config file. The defaults are Claude's calls and can be changed by the user.

- **Stop-loss:** fixed % of premium (default 25%), placed at entry, **never moved down or removed.**
- **Trailing stop:** once the trade is up by the stop distance, trail it so winners can keep running (this replaces taking small profits early).
- **Time exit:** close after the holding window if neither the stop nor the trail has been hit.
- **Square-off:** close all positions by 15:15. No new entries after 14:45.
- **Position size:** lots = floor(max risk per trade ÷ (stop distance × lot size)). If that is less than 1 lot, **skip the trade**.
- **Max risk per trade:** default 2% of capital.
- **Max loss per day:** default 4% of capital. When it is hit, stop trading for the day.
- **Max trades per day:** default 5 across all indices. Only one open position per index.
- **Paper capital:** default ₹1,00,000 (the user should confirm a realistic figure).

## 8. Constraints

- Runs on the user's **Windows 11 PC**. It must be on from about 09:00 to 15:35 IST on trading days. Windows Task Scheduler starts and stops it, and it must handle restarts and resume cleanly mid-day.
- Dhan account and Dhan Data API subscription. Access tokens expire, so handle expiry clearly (tell the user and stop safely). Respect the documented rate limits.
- Data volume: roughly tens of millions of rows. Store as Parquet, query with DuckDB. This fits comfortably on a normal disk.
- Holidays and special sessions (Muhurat trading, budget day) come from an exchange holiday calendar.
- Cost constants (STT, exchange charges, stamp duty, GST, brokerage) must be checked against current official rates when built, and kept in config.

## 9. What the user decided

- Option buying first; selling later.
- Intraday only, on NIFTY, BANKNIFTY and SENSEX.
- The agent fetches its own data, including the option chain.
- Self-learning and personalised.
- About 6 months of paper trading before real money.
- They will share their tradebook / trade history.
- Broker choice left to Claude, who picked Dhan (Section 5).

## 10. Claude's calls (user to check)

- Python 3.11+, pandas/polars, Parquet + DuckDB, LightGBM, Streamlit for the local dashboard.
- All risk and exit defaults in Section 7, including ₹1,00,000 paper capital.
- 30-minute default holding window; only ATM ±1 strikes.
- If Dhan's option chain API is unreliable, build the chain from the live feed of individual strikes instead.
- Angel One SmartAPI as the backup live feed.
- Alerts (feed down, token expired, daily loss limit hit) appear as a dashboard banner plus a Windows desktop notification. A phone alert such as Telegram can be added later.
- Project folder: `options-agent/` inside the current workspace.

## 11. Left to the builder

- Exact features, label thresholds and model hyperparameters.
- Module and folder layout, config format, logging setup.
- Retry, back-off and rate-limit handling.
- Exact dashboard layout. It must show today's trades, open positions, P&L, average win vs average loss, and the data feed health status.

## 12. Build order

1. **Data layer:** Dhan client, live recorder (start this first, since every recorded day is new data), then the historical downloader for expired options, index candles and VIX.
2. **Backtester:** costs, exit/risk rules and the placeholder baseline.
3. **Tradebook analyser:** as soon as the user shares their trade history.
4. **ML model:** labels, features, walk-forward validation and evaluation report.
5. **Paper trading engine,** daily report and dashboard.
6. **Weekly retraining loop** with champion/challenger.
7. *(Later, separate projects)* Live order placement; option selling agent.

## 13. Stage 2 (backtester) decisions, added 2026-11-16

- **Real option prices only.** The backtester runs on real 1-minute option data:
  - Dhan expired-options history (`rolling_1m`),
  - the recorder's own end-of-day option candles (`option_1m`).

  Synthetic prices (Black-Scholes from index + VIX) were considered and **rejected**: no IV skew, no IV crush, and no realistic expiry-day behaviour. That is exactly the "backtest that looks good but is fake" anti-goal.
- **Fallback for history.** If Dhan's expired-options endpoint stays broken (it rejected every request on 2026-11-16), the fallback is the Upstox Plus expired-instruments API. The user has an Upstox account.
- **Costs and lot sizes as of today, for every date.** Each backtest answers "how would this do if traded now?":
  - Brokerage is ₹20 per order.
  - STT is **0.15%** of sell premium (since 2026-04-01).
  - Exchange charges are 0.03553% (NSE, including IPFT) or 0.0325% (BSE, SENSEX) of premium on both sides.
  - Stamp duty is 0.003% of buy premium and the SEBI fee is ₹10 per crore.
  - GST is 18% on brokerage, exchange charges and the SEBI fee.
  - Slippage is per side.
  - Lot sizes come from Dhan's current instrument master.
- **No lookahead.**
  - A signal at the close of minute *t* fills at the open of minute *t+1*.
  - Within a minute, the stop is checked before the trailing stop is tightened (worst case).
  - A gap through the stop fills at the bar's open, not at the stop.
- **Trailing stop detail.** Once the trade is up by the initial stop distance in ₹, the stop moves to breakeven. After that it trails at peak − initial stop distance, and it never moves down.

### User decisions, 2026-11-16 (after reviewing an outside "NIFTY ML trading system" brief)

**Focus on NIFTY first** (changed from SENSEX the same day, at the user's request). NIFTY has the longest history (Dhan: Nov 2021 onward), is the most liquid, and its history download was already under way.
- The backtester's default underlying and the first ML model are NIFTY.
- The history download for BANKNIFTY and SENSEX is **paused** until the user asks for it.
- The live recorder keeps recording all three indices: it costs nothing extra, and recorded days can't be fetched later.
- **Caveat:** with ₹1 lakh and 2% risk, one NIFTY lot (65) is allowed only when the premium is under about ₹123. The first backtest will show how often ATM is too expensive. If it is too often, the next strike out of the money (allowed by `strike_offsets_allowed`) is the first remedy.

**Risk settings stay as in Section 7.** That means 2% per trade, 4% per day and 5 trades a day. The brief's 0.25% per trade and 1% per day were rejected: with ₹1 lakh, 0.25% is ₹250, which allows only a ~₹3.85 stop on one NIFTY lot.

**Adopted from the brief:**
- Stop new entries for the day after **2 losing trades in a row** (`max_consecutive_losses`).
- **Minimum reward:risk 1.5:1.** A signal that states an expected return is skipped below 1.5× the stop distance. An optional fixed take-profit is available but **off by default**, because the trailing stop is what lets winners run.
- **5-minute bars** are available to strategies and features, built from the stored 1-minute data.
- **More report metrics:** profit factor, expectancy, daily Sharpe, and results by month and by volatility regime (India VIX terciles).
- **Optional historical costs.** STT follows the rate in force on the trade date. Today's costs stay the default because they are higher, so the default is the cautious choice.
- **Greeks for historical data are calculated** from Dhan's historical IV with Black-Scholes, not stored as if observed. This happens in stage 4.
- **A direction model is used only as an input feature** to the trade-profitability model (stage 4), never as the decision-maker.

**Rejected:**
- 8–10 years of history: Dhan gives ~5 years, and older regimes are less relevant.
- Historical bid/ask: no affordable source has it; slippage stands in for the spread before the recorder started.
- PostgreSQL, React, Docker and AWS for now: Parquet + DuckDB plus a simple dashboard is enough. A cloud server is reconsidered for live trading because of SEBI's static-IP rule.
- Previous-day high and low are derived from `index_1m`, so no extra daily-candle download is needed.

### Decisions of 2026-11-16 (evening)

- **Capital ₹2,00,000** (was ₹1,00,000). Risk percentages unchanged.
- **The tradebook analyser (stage 3) is dropped.** The model must not learn from the user's own trades; it learns from market data only. Goal 10 (personalisation from a tradebook) is cancelled.
- **No more hand-written strategies are tested.** The opening-range breakout ran once as a yardstick (NIFTY, ₹1 lakh: net -₹55,666; ₹2 lakh: net -₹135,804). The ML model is the strategy from here on, evaluated through the same engine, and it has to beat that baseline and a random-entry baseline on data it never saw.
- Stage numbers are now: 1 data, 2 backtester, 3 ML model, 4 paper trading and dashboard, 5 weekly retraining.

## 14. Success criteria

- **Before paper trading starts:** on walk-forward tests and the untouched hold-out period, after all costs, the model beats the baseline, its **average loss is smaller than its average win**, and its max drawdown stays within the daily and per-trade limits.
- **After about 6 months of paper trading:** net positive P&L after costs, **zero risk-limit breaches**, average loss below average win, and live paper results reasonably close to what the backtest predicted. Only then is real money considered.
