# Options Agent — data layer

Collects the data for a self-learning intraday option-buying agent on NIFTY, BANKNIFTY and SENSEX,
using the Dhan API. Design: `docs/superpowers/specs/2026-11-16-option-buying-agent-design.md`.

## One-time setup

1. **Dhan Data API** subscription active on your Dhan account.
2. **TOTP**: Dhan Web → *DhanHQ Trading APIs* → *Set-up TOTP*. Scan the QR code with an authenticator
   app **and** copy the secret key shown next to it.
3. Copy `.env.example` to `.env` and fill in `DHAN_CLIENT_ID`, `DHAN_PIN`, `DHAN_TOTP_SECRET`
   (optionally `DHAN_ACCESS_TOKEN`). `.env` never leaves your PC and is never committed.
4. Check it works:
   ```
   uv run optagent login
   ```
   Expected: `Token OK, expires …` and the next three NIFTY expiries.
5. Start the recorder automatically every weekday at 09:00:
   ```
   powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
   ```
   The task re-checks every 10 minutes until 15:45 (so a crash or reboot loses at most ~10 minutes)
   and also runs at logon (to fetch a missed day's candles). **Keep the PC on and logged in during
   market hours (09:00–15:50)**; the recorder keeps it awake while it runs.

## Commands

| Command | What it does |
|---|---|
| `uv run optagent login` | Logs in (TOTP), checks the Data API subscription |
| `uv run optagent record` | Records the option chain every minute until 15:45, then saves the day's 1-minute candles and catches up any missed day from the last week. If it was stopped today (e.g. login rejected) it will not retry by itself; fix the cause and add `--force` |
| `uv run optagent eod --date 2026-11-17` | Saves 1-minute candles (index, VIX, recorded options) for a day |
| `uv run optagent backfill index --underlying ALL` | Downloads ~5 years of index + India VIX 1-minute candles |
| `uv run optagent backfill rolling --underlying ALL` | Downloads ~5 years of expired-option 1-minute data (ATM±10, CE+PE). ~7,700 calls; safe to stop and re-run, it resumes |
| `uv run optagent status` | Feed health and what is stored |

Backfill accepts `--start YYYY-MM-DD --end YYYY-MM-DD` (end not included). It refuses to run during
market hours (it shares Dhan's rate limit with the live recorder) unless you add `--force`.
`--allow-empty` accepts long runs of empty answers (e.g. SENSEX before 2023); `--retry-empty`
re-downloads chunks that were saved empty.

### Expired-options (rolling) history: what we learned (verified live 2026-11-16)

- Dhan's docs say 30 days per request with `toDate` excluded. In reality **`toDate` is included and any range
  longer than 2 days is rejected** (DH-905 "Missing required fields, bad values"). The downloader uses
  2-day chunks on a fixed calendar grid, so it can be stopped and resumed any day without duplicates.
- Expiry code **1 = nearest expiry**, 2 = next, 3 = far (0 is rejected). Verified on NIFTY's 3-Nov-2026 expiry:
  code 1's ATM CE closed at its intrinsic value (₹10.80), code 2's still had ₹150+ of time value.
- Cost of 5 years: ATM±3 ≈ 11,000 requests per index (~1 hour each); ATM±10 ≈ 33,000 per index. Dhan allows
  100,000 data requests per day, so run ±10 for one index per evening.
- SENSEX weekly options restarted in May 2023; start SENSEX there (or pass `--allow-empty`).

Typical commands (evening or holiday):

```
uv run optagent backfill index --underlying ALL
uv run optagent backfill rolling --underlying NIFTY --offsets 3
uv run optagent backfill rolling --underlying SENSEX --offsets 3 --start 2023-05-15
```

## Backtesting

```
uv run optagent refresh-instruments                       # current lot sizes (NIFTY 65, BANKNIFTY 30, SENSEX 20)
uv run optagent backtest                                  # NIFTY, opening-range breakout, last 5 years
uv run optagent backtest --start 2025-01-01 --end 2026-01-01 --capital 100000 --cost-mode historical
```

The backtest replays real 1-minute option prices: Dhan's expired-options history, plus the recorder's own
candles where available. It never uses synthetic prices. It applies the rules in `config/settings.toml`
`[risk]`:
- stop-loss 25%, trailing to breakeven, then peak − initial risk
- 30-minute time exit; square-off at 15:15; no entries after 14:45
- 2% risk per trade; 4% daily loss limit
- at most 5 trades a day; stop for the day after 2 losses in a row

Costs come from `[costs]`: brokerage, STT 0.15%, exchange charges, SEBI fee, stamp duty, GST and slippage.

A signal fills at the next minute's open (no lookahead). Each run writes `reports/backtest-*/summary.md`,
which leads with **average win vs average loss**, plus `trades.csv` and `daily.csv`. "Signals not traded"
explains skips, e.g. `size_below_one_lot` when the premium is too high for your capital and risk.

## Where the data goes

`data/` (Parquet, one folder per dataset):

| Dataset | Contents |
|---|---|
| `snapshots/idx=…/day=…` | Option chain every minute: LTP, bid/ask, OI, IV, greeks, ATM±20 strikes, 2 nearest expiries |
| `index_1m/idx=…/day=…` | 1-minute candles: NIFTY, BANKNIFTY, SENSEX, INDIAVIX |
| `option_1m/idx=…/day=…` | 1-minute candles + OI for the options recorded that day (ATM±10) |
| `rolling_1m/idx=…/flag=…/code=…` | History of expired options by distance from ATM (Dhan "rolling option" data) |
| `_status/recorder.json` | Live feed health (OK / STALE / HALTED) |

Logs: `logs/optagent-YYYY-MM-DD.log`. Alerts (feed down, login failed) appear as Windows notifications.

## Yearly chore

Add next year's NSE trading holidays to `config/holidays.toml` when NSE publishes them (mid-December).

## Tests

```
uv run pytest
```
