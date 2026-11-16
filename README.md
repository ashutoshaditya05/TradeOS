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

### Before the full expired-options (rolling) backfill

Dhan numbers expiries 1/2/3 for this endpoint (not 0/1/2 as its annexure says). Verify once on one
month before downloading 5 years:

```
uv run optagent backfill rolling --underlying NIFTY --start <a recent month's 1st> --end <next month's 1st>
```

On a NIFTY expiry day, the `ATM` CE/PE `close` near 15:29 should collapse to a few rupees (the
expiring contract). If it is still ₹100+, the expiry code points at the next expiry: stop and fix
`NEAR_EXPIRY_CODE` in `src/optagent/history.py`.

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
