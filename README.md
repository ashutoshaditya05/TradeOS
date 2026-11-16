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
   **Keep the PC on, awake and logged in during market hours (09:00–15:40).**

## Commands

| Command | What it does |
|---|---|
| `uv run optagent login` | Logs in (TOTP), checks the Data API subscription |
| `uv run optagent record` | Records the option chain every minute until 15:30, then saves the day's 1-minute candles |
| `uv run optagent eod --date 2026-11-17` | Saves 1-minute candles (index, VIX, recorded options) for a day |
| `uv run optagent backfill index --underlying ALL` | Downloads ~5 years of index + India VIX 1-minute candles |
| `uv run optagent backfill rolling --underlying ALL` | Downloads ~5 years of expired-option 1-minute data (ATM±10, CE+PE). ~7,700 calls; safe to stop and re-run, it resumes |
| `uv run optagent status` | Feed health and what is stored |

Backfill accepts `--start YYYY-MM-DD --end YYYY-MM-DD` (end not included).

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
