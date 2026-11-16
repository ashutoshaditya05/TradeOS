# NIFTY Scalping: Direction Predictor + Trade-Quality Model — Design

**Date:** 2026-11-16
**Status:** Draft, waiting for approval
**Replaces:** the v1 "predict option net return" model (Plan 3). v1 was evaluated honestly and is **NOT READY**: its 2025 "edge" came from a Dhan IV-method glitch, and with clean IV all four settings lose money on 2025.
**Builds on:** data layer (Plan 1), backtester (Plan 2), the ML labels/features/dataset/strategy infrastructure (Plan 3).

---

## 1. Intent: why this exists

The user wants a **market direction predictor** for **NIFTY scalps**. It should read everything a discretionary trader reads before taking a trade, then say which way NIFTY will go next:
- price action and patterns,
- Smart Money Concepts (structure breaks, order blocks, fair value gaps, liquidity sweeps, premium/discount),
- the option chain (OI build-up, PCR, OI walls, IV and skew).

Direction is not enough, because the user also asked "but is it profitable or not?". So a second model judges **the exact option the user would buy**, using its IV and greeks, and estimates whether the scalp ends in profit after costs. A trade happens only when both models agree.

## 2. The trade (decided by the user)

| Rule | Value |
|---|---|
| Instrument | NIFTY weekly options, nearest expiry |
| Strike | **1 strike in the money**: CE strike just below spot (offset −1), PE strike just above spot (offset +1) |
| Direction | Predictor says UP → buy that CE; DOWN → buy that PE; SIDEWAYS → no trade |
| Size | **Always 4 lots** (260 qty at lot 65). **No cap** on the money paid |
| Stop-loss | **15 option points** below entry, fixed at entry |
| Profit lock | When the option is **+30 points**, the stop moves to **entry +20**. From then on it trails **10 points below the highest price**, never moving down |
| Time limit | Exit after **30 minutes** at most |
| Day rules (unchanged) | No entries after 14:45; square-off at 15:15; daily loss limit 4% of equity (₹8,000 at ₹2,00,000), which allows about 2 stop-losses; stop after 2 losses in a row; one position at a time |
| Capital | ₹2,00,000 |

**Money per trade:**
- A stop-loss costs about 15 × 260 + ~₹200 charges and slippage ≈ **₹4,100 (2%)**.
- A locked winner makes at least 20 × 260 = **₹5,200** before costs, more if the trail runs.
- Gaps through the stop fill at the next price, so the loss can exceed 15 points.

## 3. Goals

1. **Direction predictor**: at every minute from 09:30 to 14:45, the probabilities of **UP / DOWN / SIDEWAYS** for NIFTY over the next **15 minutes** and the next **30 minutes**. These are two separate models.
2. **Trade-quality model**: for the 1-ITM option in the predicted direction, the probability that the scalp in Section 2 ends with **net P&L > 0 after costs**.
3. **Decision rule**: trade when P(direction) ≥ *a* **and** P(profitable) ≥ *b*. Thresholds *a* and *b* are chosen on validation months only.
4. **Walk-forward evaluation**: every month is predicted by a model trained only on earlier months. The test months are looked at once.
5. **Honest report**, covering:
   - direction accuracy versus simple guesses,
   - which feature groups actually helped (price action vs SMC vs option chain vs greeks),
   - engine results after costs versus baselines,
   - a plain verdict.

## 4. Non-goals

- Scalps lasting seconds: no historical tick or order-book data exists. A live tick recorder could come later.
- Deep learning: only later, and only if this approach shows a real edge.
- BANKNIFTY and SENSEX; live orders; the "talk to the system" assistant (a separate project).

## 5. Anti-goals (failures even if the code works)

- **Hidden lookahead.** SMC needs extra care: a swing high only exists once later candles confirm it. Every pattern must be usable only from the minute it is confirmed.
- **A "predictor" that only beats a weak baseline.** It must beat *"same direction as the last 15 minutes"* and *"always the most common class"*, not just random.
- **Accuracy without profit.** Direction accuracy is reported, but the verdict is about money after costs in the engine.
- **Trusting vendor IV.** IV and greeks are always calculated from option prices (fixed in Plan 3's review).

## 6. Labels

- **Direction**: r = NIFTY close at t+h ÷ close at t − 1, for h = 15 and 30 minutes.
  - The SIDEWAYS band is ±½ × the median |h-minute move| at the **same minute of day** over the **previous 20 trading days**, using past data only.
  - UP if r > band, DOWN if r < −band, else SIDEWAYS.
  - This roughly balances the classes and adapts to quiet and volatile periods.
- **Trade quality**: replay the 1-ITM option in the predicted direction (and, for training, in both directions) through the scalp exits in Section 2 using the backtester's own position manager. The label is 1 if net P&L after costs at 4 lots > 0, else 0.

## 7. Features (all known at the decision minute; patterns usable only once confirmed)

**Price action (1-, 5- and 15-minute bars of NIFTY):**
- returns over 1/3/5/15/30 minutes;
- ATR; realised volatility;
- RSI(14); MACD and signal; EMA 9/20/50 distance and slope; Bollinger %b and width; ADX;
- candle body and wick shares; consecutive bullish/bearish candles;
- distance to the day's open, opening range high/low, previous-day high/low/close, and the nearest 50/100/500 round number;
- position in today's range; time of day; weekday; days to expiry.

**Smart Money Concepts (1- and 5-minute):**
- **Swings**: fractal highs and lows confirmed after *k* = 2 bars on each side (available only from the confirming bar).
- **Structure**: last break of structure (BOS) and its direction, minutes since; change of character (CHoCH, the first break against the prevailing trend).
- **Order blocks**: the last opposite candle before a displacement move of at least 1.5 × ATR; distance to the nearest unmitigated bullish and bearish block; whether price is inside one.
- **Fair value gaps**: 3-candle gaps; nearest unfilled bullish/bearish FVG, its size and distance; whether one was just filled.
- **Liquidity sweeps**: equal highs or lows (within 0.03%), previous-day high/low and opening-range high/low taken by a wick then closed back inside within 3 bars; direction; minutes since.
- **Premium/discount**: position within the current swing range (0–1).

**Option chain (needs ATM±10, Section 9):**
- PCR (OI) and its 15-minute change;
- CE vs PE OI change near ATM;
- call wall and put wall (largest OI strikes) and their distance from spot;
- IV skew (OTM put IV − OTM call IV) and its change;
- ATM straddle price (the market's implied move) and its change.

**India VIX:** level and changes.

**Trade-quality model only (the exact 1-ITM strike):**
- calculated IV, delta, gamma, theta, vega;
- premium; premium momentum over 1/5/15 minutes;
- the strike's OI and its change;
- 15 points as % of premium; theta × 30 minutes as % of premium;
- days to expiry; expiry-day flag;
- **the direction model's probabilities** (out-of-fold, so they are never in-sample).

## 8. Models and validation

- **Approach A (user's choice):** LightGBM.
  - Direction: multiclass, one model per horizon.
  - Trade quality: binary.
  - About 375 decision minutes × 1,231 days ≈ 390k rows per horizon.
- **Walk-forward:**
  - Monthly, expanding window, first predicted month 2024-01.
  - **Validation months:** 2024-01 to 2025-12, used to choose settings (at most 4 per model) and thresholds *a* and *b*.
  - **Test months:** 2026-01 to 2026-11, run once.
- **Threshold choice:**
  - By a **sequential engine-like pass**: one position at a time, the daily rules, 4 lots.
  - A pair (*a*, *b*) is accepted only if the **day-block bootstrap 90% lower bound** of validation net P&L is above 0 **and** there are at least 60 validation trades.
  - Otherwise: "no tradable threshold" → NOT READY.

## 9. Data

- **Already have:**
  - NIFTY 1-minute index and India VIX, 2021-11 onward;
  - NIFTY rolling options ATM±3, which covers the 1-ITM strike;
  - IV calculated from prices.
- **Need:** NIFTY rolling options **ATM±4…±10** for the option-chain features.
  - About 22,000 more Dhan calls, one evening, resumable.
  - Until that finishes, the option-chain features use ATM±3, and the report states which was used.

## 10. Report and success

**Verdict PASSED only if, on test months, all of these hold:**
- net P&L after costs > 0;
- it beats the random-direction baseline with identical exits and trade rate (≥ 20 seeds, same minutes pool);
- it beats the momentum baseline (*"same direction as the last 15 minutes"*);
- it beats the ORB baseline.

**The report also shows:**
- direction accuracy, balanced accuracy and log-loss per horizon versus "majority class" and "momentum" guesses;
- which feature groups matter: drop-group ablation on validation for price action / SMC / option chain / greeks;
- results by month and by expiry vs non-expiry day;
- every trade with its top reasons.

**Otherwise: NOT READY, with the reasons.**

## 11. User decisions (2026-11-16)

- Scalp: 30-minute max hold, 4 lots fixed, no ₹50k cap, 1-strike ITM.
- Stop 15 option points; at +30 lock +20 and trail.
- Predict direction; also judge whether the specific trade is profitable using the strike's IV and greeks.
- Price action, SMC and option chain all included.
- Horizons 15 and 30 minutes. Approach A.

## 12. Claude's calls (user to check)

- Trail distance after the lock: 10 points below the highest price.
- SIDEWAYS band = ½ × median |h-minute move| at that minute of day over the previous 20 days.
- The 4% daily limit is kept (≈ 2 stop-losses a day). Max 5 trades a day is kept.
- Decisions every minute from 09:30 to 14:45.
- Walk-forward from 2024-01; validation 2024–2025; test 2026.
- SMC details: fractal swings *k* = 2, displacement 1.5 × ATR for order blocks, equal highs/lows tolerance 0.03%, sweep reclaim within 3 bars.
- Thresholds require a positive bootstrap lower bound and ≥ 60 validation trades.

## 13. Left to the builder

- Exact indicator parameters beyond those above.
- LightGBM parameter grid (≤ 4 per model).
- Module layout, reusing `optagent.ml` and `optagent.backtest`.
- How the engine gets the points-based exit mode and fixed-lot sizing. These must be settings, with the current percent-based rules still available.
