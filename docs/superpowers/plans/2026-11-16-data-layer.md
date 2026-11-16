# Data Layer Implementation Plan (Plan 1 of 6)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the agent's data layer:
- a Dhan API client with automatic daily login,
- a live recorder that saves the option chain every minute during market hours,
- an end-of-day job that saves 1-minute candles for the index, VIX and options,
- a resumable downloader for about 5 years of history.

**Architecture:** A small Python package, `optagent`. A thin HTTP client (`dhan/`) returns raw JSON. Pure parsers turn that JSON into pandas DataFrames with fixed columns. A Parquet store with Hive-style folders holds everything, and DuckDB reads it. The recorder, end-of-day job and backfill only connect client → parser → store, and use an injected clock so tests run instantly.

**Tech Stack:**
- Python 3.12, managed with `uv`
- httpx (calls the Dhan API; its `MockTransport` fakes the API in tests)
- pandas, pyarrow (Parquet files), duckdb
- pyotp (TOTP codes), python-dotenv, winotify (Windows notifications)
- pytest

**Spec:** `docs/superpowers/specs/2026-11-16-option-buying-agent-design.md` (Section 2 goals 1–2, Section 8 constraints, Section 12 step 1)

**Plan series:**
1. **Data layer (this plan)**
2. Backtester, costs, risk rules and baseline
3. Tradebook analyser
4. ML model
5. Paper trading and dashboard
6. Weekly retraining

## Global Constraints

- **Platform:** Python 3.12 on Windows 11. Run everything as `uv run …` from `options-agent/`.
- **Timezone:** all timestamps are timezone-aware `Asia/Kolkata` (IST). Market session 09:15–15:30 IST.
- **Never hardcode lot sizes or expiry dates.** Both change; for example, the SENSEX lot goes from 20 to 25 from Jan 2027. Get expiries from the API.
- **Dhan facts (verified 2026-11-16):**
  - Base URL `https://api.dhan.co/v2`.
  - Headers `access-token`, `client-id`, `Content-Type: application/json`, `Accept: application/json`.
  - Data APIs allow at most **5 requests per second and 100,000 per day**.
  - The Option Chain API allows **1 identical request every 3 seconds**. Requests for different underlyings or expiries may run together.
  - Intraday candles: at most **90 days per call**. Expired options (`/charts/rollingoption`): at most **30 days per call**, and `toDate` is not inclusive.
  - Access tokens are valid for **24 hours**.
  - Security IDs:

    | Underlying | Security ID | Underlying segment | F&O segment | Expiry |
    |---|---|---|---|---|
    | NIFTY | 13 | IDX_I | NSE_FNO | WEEK |
    | BANKNIFTY | 25 | IDX_I | NSE_FNO | MONTH |
    | SENSEX | 51 | IDX_I | BSE_FNO | WEEK |
    | INDIA VIX | 21 | IDX_I | — | — |
- **Secrets:** credentials live only in `options-agent/.env`, which is gitignored and never logged.
- **Config:** every tunable lives in `config/settings.toml`.
- **Data never crashes the recorder.** A failed snapshot is logged and recorded in health, and the next minute continues. Only a missing subscription or authentication that can't be recovered stops it.
- **Commit messages** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **The token expires during market hours.** It lasts 24 hours, so a token made at 09:00 yesterday expires at 09:00 today. The client must log in again with TOTP once, retry the request, and carry on. (Task 4 `test_auth_error_refreshes_token_once`)
2. **The PC starts late or restarts mid-day.** The recorder starts from the next minute and never rewrites minutes it already saved. (Task 8 `test_late_start_resumes_from_next_minute`, `test_restart_does_not_duplicate`)
3. **Holidays and weekends.** The recorder exits straight away without making any API calls. (Task 8 `test_holiday_makes_no_calls`)
4. **Expiry rollover.** Expiries are fetched fresh every day and past ones are dropped, so the day after an expiry the recorder moves to the new nearest expiry. (Task 8 `test_expiries_fetched_fresh_and_past_dropped`)
5. **Empty or missing history.** Examples: a `null` side, or old SENSEX dates with no data. These are saved as an empty "done" file, so a re-run doesn't download them again forever and doesn't crash. (Task 10 `test_rolling_empty_marks_done`, `test_rolling_data_error_marks_done`)

---

## File Structure

```
options-agent/
  pyproject.toml            # uv project, script entry optagent = optagent.cli:main
  .env.example              # DHAN_CLIENT_ID, DHAN_PIN, DHAN_TOTP_SECRET, DHAN_ACCESS_TOKEN
  .gitignore                # .env, data/, logs/, .dhan_token.json, .venv/
  config/settings.toml      # all tunables
  config/holidays.toml      # NSE trading holidays
  scripts/install_task.ps1  # Windows Task Scheduler registration
  src/optagent/
    config.py               # Settings / IndexSpec dataclasses, load_settings()
    market_calendar.py      # trading days, snapshot schedule
    dhan/errors.py          # DhanError hierarchy + raise_for_dhan_error()
    dhan/auth.py            # Credentials, TokenProvider (TOTP login + cache)
    dhan/client.py          # DhanClient: throttle, retry, 4 endpoints
    dhan/parse.py           # raw JSON -> DataFrames, timestamp sanity check
    storage.py              # ParquetStore
    health.py               # FeedHealth, notify()
    recorder.py             # Recorder (live minute snapshots)
    eod.py                  # run_eod()
    history.py              # backfill_index(), backfill_rolling()
    cli.py                  # argparse entry point
  tests/
    fakes.py                # make_chain(), make_candles(), FakeClock, FakeDhanClient
    test_*.py               # one per module
```

---

### Task 1: Project setup and config loader

**Files:**
- Create: `pyproject.toml` (via uv), `.gitignore`, `.env.example`, `config/settings.toml`, `config/holidays.toml`, `src/optagent/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `IndexSpec(name: str, security_id: int, underlying_seg: str, fno_seg: str, expiry_flag: str)`, a frozen dataclass.
  - `Settings`, a frozen dataclass with these fields:

    | Field | Type |
    |---|---|
    | `project_root` | `Path` |
    | `data_dir` | `Path` (absolute) |
    | `timezone` | `ZoneInfo` |
    | `market_open`, `market_close` | `time` |
    | `snapshot_offset_seconds` | `int` |
    | `snapshot_strikes_each_side` | `int` |
    | `snapshot_expiries` | `int` |
    | `eod_strikes_each_side` | `int` |
    | `rolling_offsets` | `int` |
    | `backfill_years` | `int` |
    | `stale_after_failures` | `int` |
    | `frozen_after_minutes` | `int` |
    | `indices` | `dict[str, IndexSpec]` |
    | `vix_security_id` | `int` |
    | `holidays` | `frozenset[date]` |
  - `load_settings(settings_path: Path, holidays_path: Path | None = None) -> Settings`. The default holidays file sits next to the settings file. `data_dir` is resolved against `settings_path.parent.parent`.

- [ ] **Step 1: Create the project.** In `options-agent/`, run:
  ```
  uv init --package --name optagent --python 3.12 --vcs git
  uv add httpx pandas pyarrow duckdb pyotp python-dotenv winotify
  uv add --dev pytest
  ```
  Expected: `src/optagent/__init__.py` exists and `uv run python -c "import duckdb, httpx"` exits 0. Write `.gitignore` with `.env`, `data/`, `logs/`, `.dhan_token.json` and `.venv/`. Write `.env.example` with the four keys left empty.

- [ ] **Step 2: Write `config/settings.toml`** with exactly these values:

```toml
data_dir = "data"
timezone = "Asia/Kolkata"
market_open = "09:15"
market_close = "15:30"
snapshot_offset_seconds = 5
snapshot_strikes_each_side = 20
snapshot_expiries = 2
eod_strikes_each_side = 10
rolling_offsets = 10
backfill_years = 5
stale_after_failures = 3
frozen_after_minutes = 5

[indices.NIFTY]
security_id = 13
underlying_seg = "IDX_I"
fno_seg = "NSE_FNO"
expiry_flag = "WEEK"

[indices.BANKNIFTY]
security_id = 25
underlying_seg = "IDX_I"
fno_seg = "NSE_FNO"
expiry_flag = "MONTH"

[indices.SENSEX]
security_id = 51
underlying_seg = "IDX_I"
fno_seg = "BSE_FNO"
expiry_flag = "WEEK"

[vix]
security_id = 21
```

  Write `config/holidays.toml` as `dates = [...]`, using the remaining 2026 and all 2027 trading holidays from NSE's official holiday circular for the equity derivatives segment. Put the source URL in a comment.

- [ ] **Step 3: Write the failing tests**

```python
def test_load_settings_reads_indices():
    s = load_settings(PROJECT / "config" / "settings.toml")
    assert s.indices["NIFTY"].security_id == 13 and s.indices["NIFTY"].expiry_flag == "WEEK"
    assert s.indices["BANKNIFTY"].expiry_flag == "MONTH"
    assert s.indices["SENSEX"].fno_seg == "BSE_FNO"
    assert s.market_open == time(9, 15) and s.market_close == time(15, 30)
    assert s.vix_security_id == 21 and s.data_dir.is_absolute()

def test_load_settings_rejects_bad_expiry_flag(tmp_path):
    # copy settings.toml into tmp_path/config with NIFTY expiry_flag = "DAILY"
    with pytest.raises(ValueError, match="expiry_flag"):
        load_settings(tmp_path / "config" / "settings.toml")

def test_holidays_loaded(tmp_path):
    # tmp holidays.toml: dates = ["2026-12-25"]
    s = load_settings(settings_copy, holidays_path=tmp_path / "holidays.toml")
    assert date(2026, 12, 25) in s.holidays
```

- [ ] **Step 4: Run them to check they fail.** Run `uv run pytest tests/test_config.py -v`. Expected: FAIL with an ImportError for `load_settings`.
- [ ] **Step 5: Implement `load_settings`** in `src/optagent/config.py` using `tomllib`. Reject an `expiry_flag` that isn't `WEEK` or `MONTH` with a `ValueError` that names the field and the index.
- [ ] **Step 6: Run the tests.** Run `uv run pytest tests/test_config.py -v`. Expected: 3 passed.
- [ ] **Step 7: Commit.** `git add -A && git commit -m "feat: project scaffold and settings loader"`

---

### Task 2: Market calendar

**Files:**
- Create: `src/optagent/market_calendar.py`
- Test: `tests/test_market_calendar.py`

**Interfaces:**
- Consumes: `Settings` (Task 1)
- Produces:
  - `is_trading_day(day: date, s: Settings) -> bool`
  - `snapshot_minutes(day: date, s: Settings) -> list[datetime]`: tz-aware IST times for every minute from `market_open` to `market_close` inclusive (376 entries).
  - `next_snapshot_time(now: datetime, s: Settings) -> datetime | None`: the first value of minute + `snapshot_offset_seconds` that is ≥ `now` on `now`'s date. Returns None if `now` is past the last one or the day is not a trading day.

- [ ] **Step 1: Write the failing tests**

```python
def test_weekend_and_holiday_not_trading(settings_with_holiday_2026_12_25):
    assert not is_trading_day(date(2026, 11, 21), s)   # Saturday
    assert not is_trading_day(date(2026, 12, 25), s)
    assert is_trading_day(date(2026, 11, 17), s)

def test_snapshot_minutes_span_session(s):
    m = snapshot_minutes(date(2026, 11, 17), s)
    assert len(m) == 376
    assert m[0] == datetime(2026, 11, 17, 9, 15, tzinfo=IST)
    assert m[-1] == datetime(2026, 11, 17, 15, 30, tzinfo=IST)

@pytest.mark.parametrize("now,expected", [
    ((9, 0, 0), (9, 15, 5)), ((11, 30, 3), (11, 30, 5)),
    ((11, 30, 20), (11, 31, 5)), ((15, 31, 0), None)])
def test_next_snapshot_time(s, now, expected): ...

def test_next_snapshot_time_none_on_weekend(s):
    assert next_snapshot_time(datetime(2026, 11, 21, 10, 0, tzinfo=IST), s) is None
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_market_calendar.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement the three functions** in `src/optagent/market_calendar.py`.
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git commit -am "feat: market calendar and snapshot schedule"` (add the new files first)

---

### Task 3: Errors and automatic login (TOTP)

**Files:**
- Create: `src/optagent/dhan/__init__.py`, `src/optagent/dhan/errors.py`, `src/optagent/dhan/auth.py`
- Test: `tests/test_auth.py`

**Interfaces:**
- Produces:
  - `errors.py`: `DhanError(Exception)`, which has `.code: str` and `.message: str`. Its subclasses are `DhanAuthError`, `DhanAccessError`, `DhanRateLimitError`, `DhanDataError` and `DhanServerError`.
  - `Credentials(client_id: str, pin: str | None, totp_secret: str | None, access_token: str | None)`
  - `Credentials.from_env(env: Mapping[str, str]) -> Credentials`. It reads `DHAN_CLIENT_ID`, `DHAN_PIN`, `DHAN_TOTP_SECRET` and `DHAN_ACCESS_TOKEN`. It raises `ValueError` if `DHAN_CLIENT_ID` is missing, or if it has neither (pin and totp_secret) nor access_token.
  - `TokenSource`, a Protocol with `get() -> str` and `refresh() -> str`.
  - `TokenProvider(creds: Credentials, cache_path: Path, http: httpx.Client, now: Callable[[], datetime])` implements `TokenSource`, and also offers `expires_at() -> datetime | None`.
  - **TOTP login:**
    - Call `POST https://auth.dhan.co/app/generateAccessToken` with query params `dhanClientId`, `pin`, `totp=pyotp.TOTP(secret).now()`.
    - The response JSON has `accessToken` and `expiryTime`.
    - Parse `expiryTime` with `datetime.fromisoformat`; if it has no timezone, treat it as IST. If it can't be parsed, use now + 23 hours.
    - Cache as JSON `{"access_token", "expires_at"}`.
    - `get()` returns the cached token when `expires_at > now + 10 min`. Otherwise it calls `refresh()`.
  - **Manual token only:** if only `access_token` is set, `get()` and `refresh()` return it with no HTTP call.
  - **Failed login:** any non-200 response or a missing `accessToken` raises `DhanAuthError`.

- [ ] **Step 1: Write the failing tests.** Fake Dhan with `httpx.MockTransport`; a call counter goes in the handler.

```python
def test_refresh_uses_totp_and_caches(tmp_path):
    # handler asserts request.url.path == "/app/generateAccessToken",
    # params dhanClientId=="1100", pin=="123456", len(totp)==6 and totp.isdigit()
    # returns {"accessToken": "tok1", "expiryTime": "2026-11-17T09:00:00"}
    assert tp.get() == "tok1"
    assert json.loads((tmp_path / "t.json").read_text())["access_token"] == "tok1"

def test_get_reuses_valid_cache(tmp_path):   # two get() calls -> 1 HTTP call
def test_get_refreshes_when_cache_expiring(tmp_path):  # now = expiry - 5 min -> 2nd HTTP call
def test_manual_token_used_when_no_totp(tmp_path):     # get() == "manual", 0 HTTP calls
def test_refresh_failure_raises_auth_error(tmp_path):  # 401 -> pytest.raises(DhanAuthError)
def test_from_env_requires_client_id():                # ValueError match "DHAN_CLIENT_ID"
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_auth.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `errors.py` and `auth.py`** as specified above. Never log the token, PIN or TOTP secret.
- [ ] **Step 4: Run the tests.** Expected: 6 passed.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: Dhan errors and TOTP token provider"`

---

### Task 4: Dhan client with throttling, retries and error mapping

**Files:**
- Create: `src/optagent/dhan/client.py`; modify `src/optagent/dhan/errors.py` (add `raise_for_dhan_error`)
- Test: `tests/test_client.py`

**Interfaces:**
- Consumes: `TokenSource` and the error classes (Task 3)
- Produces:
  - `raise_for_dhan_error(status_code: int, body: Any) -> None`. It maps errors in this order:
    1. If `body["errorCode"]` exists:

       | Code | Raises |
       |---|---|
       | DH-901 | Auth |
       | DH-902, DH-903 | Access |
       | DH-904 | RateLimit |
       | DH-905, DH-906, DH-907 | Data |
       | DH-908, DH-909, DH-910 | Server |
    2. If `body["status"]` is `"failed"` or `"failure"` and `body["data"]` is a dict, its first key is the code:

       | Code | Raises |
       |---|---|
       | 807, 808, 809, 810 | Auth |
       | 806 | Access |
       | 804, 805 | RateLimit |
       | 811–814 | Data |
       | 800 | Server |
    3. Otherwise fall back on the HTTP status:

       | HTTP status | Raises |
       |---|---|
       | 401, 403 | Auth |
       | 429 | RateLimit |
       | ≥ 500 | Server |
       | Other ≥ 400 | `DhanError` |
  - `DhanClient(client_id: str, tokens: TokenSource, http: httpx.Client, sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic, base_url: str = "https://api.dhan.co/v2")`
  - `expiry_list(underlying_id: int, underlying_seg: str) -> list[date]`:
    - Calls POST `/optionchain/expirylist` with `{"UnderlyingScrip": id, "UnderlyingSeg": seg}`.
    - Returns `data` parsed as a sorted list of dates.
  - `option_chain(underlying_id: int, underlying_seg: str, expiry: date) -> dict`:
    - Calls POST `/optionchain` with `{"UnderlyingScrip", "UnderlyingSeg", "Expiry": "YYYY-MM-DD"}`.
    - Returns the raw body.
  - `intraday(security_id: int, exchange_segment: str, instrument: str, start: datetime, end: datetime, interval: int = 1, oi: bool = False) -> dict`:
    - Calls POST `/charts/intraday` with `securityId` and `interval` as strings, and `fromDate`/`toDate` formatted `"YYYY-MM-DD HH:MM:SS"`.
    - Raises `ValueError` if `end - start > 90 days`.
  - `rolling_option(underlying_id: int, exchange_segment: str, expiry_flag: str, expiry_code: int, strike: str, option_type: str, start: date, end: date, interval: int = 1) -> dict`:
    - Calls POST `/charts/rollingoption` with this body:
      - `instrument="OPTIDX"`
      - `drvOptionType` set to `"CALL"` for CE and `"PUT"` for PE
      - `requiredData` = all nine fields: open, high, low, close, iv, volume, strike, oi, spot
      - `fromDate`/`toDate` formatted `"YYYY-MM-DD"` (`toDate` is not inclusive)
    - Raises `ValueError` if `(end - start).days > 30`.
  - **Throttle:** keep at least 0.2 s between any two calls (5/s). Keep at least 3.0 s between two calls with the same path and body to `/optionchain` or `/optionchain/expirylist`.
  - **Retry:** on `DhanRateLimitError`, `DhanServerError` or `httpx.TransportError`, sleep 1, 2 then 4 s, at most 3 retries, then raise.
  - **Auth error:** on `DhanAuthError`, call `tokens.refresh()` once and retry once. A second auth error is raised.

- [ ] **Step 1: Write the failing tests.** Use a `MockTransport` that captures requests, and a fake clock where `sleep(s)` advances `monotonic`.

```python
@pytest.mark.parametrize("code,exc", [("DH-901", DhanAuthError), ("DH-902", DhanAccessError),
    ("DH-904", DhanRateLimitError), ("DH-907", DhanDataError), ("DH-908", DhanServerError)])
def test_raise_for_error_maps_trading_codes(code, exc): ...

@pytest.mark.parametrize("code,exc", [("807", DhanAuthError), ("806", DhanAccessError),
    ("805", DhanRateLimitError), ("811", DhanDataError)])
def test_raise_for_error_maps_data_codes(code, exc):
    # body = {"status": "failed", "data": {code: "msg"}}

def test_raise_for_error_http_status_fallback():  # 429 -> RateLimit, 503 -> Server, 200 -> None

def test_option_chain_sends_headers_and_body():
    assert req.headers["access-token"] == "tok" and req.headers["client-id"] == "1100"
    assert json.loads(req.content) == {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I", "Expiry": "2026-11-17"}

def test_option_chain_waits_3s_between_identical_requests():  # two identical calls -> clock.t >= 3.0
def test_data_calls_throttled_to_5_per_second():               # 5 intraday calls -> clock.t >= 0.8
def test_retries_on_rate_limit_then_succeeds():                # 429, 429, 200 -> ok; slept contains 1.0 and 2.0
def test_gives_up_after_3_retries():                           # 4x 503 -> DhanServerError
def test_auth_error_refreshes_token_once():                    # DH-901 then 200 -> refresh called once, 2nd request uses new token
def test_auth_error_twice_raises():                            # DH-901 twice -> DhanAuthError

def test_rolling_option_body():
    b = json.loads(req.content)
    assert b["instrument"] == "OPTIDX" and b["expiryFlag"] == "WEEK" and b["expiryCode"] == 0
    assert b["strike"] == "ATM+1" and b["drvOptionType"] == "CALL"
    assert set(b["requiredData"]) == {"open","high","low","close","iv","volume","strike","oi","spot"}
    assert b["fromDate"] == "2026-10-01" and b["toDate"] == "2026-10-31"

def test_rolling_option_rejects_over_30_days():  # ValueError
def test_intraday_rejects_over_90_days():        # ValueError
def test_expiry_list_returns_sorted_dates():     # ["2026-11-24","2026-11-17"] -> [date(2026,11,17), date(2026,11,24)]
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_client.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `raise_for_dhan_error` and `DhanClient`.** All four endpoints go through one private `_post(path, body)` that applies the throttle, retry and auth refresh.
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: Dhan client with throttle, retry, error mapping"`

---

### Task 5: Parsers (raw JSON to DataFrames)

**Files:**
- Create: `src/optagent/dhan/parse.py`, `tests/fakes.py` (`make_chain`, `make_candles`)
- Test: `tests/test_parse.py`

**Interfaces:**
- Produces:
  - **Column lists** (the parsers always return exactly these):

    | Constant | Columns |
    |---|---|
    | `OPTION_CHAIN_COLUMNS` | ts, underlying, expiry, spot, strike, option_type, security_id, ltp, bid, bid_qty, ask, ask_qty, oi, prev_oi, volume, iv, delta, gamma, theta, vega |
    | `CANDLE_COLUMNS` | ts, open, high, low, close, volume, oi |
    | `ROLLING_COLUMNS` | ts, underlying, option_type, offset, strike, spot, open, high, low, close, volume, oi, iv |
  - `parse_option_chain(raw: dict, underlying: str, expiry: date, ts: datetime, strikes_each_side: int) -> pd.DataFrame`:
    - Spot comes from `raw["data"]["last_price"]`. Strikes come from the keys of `raw["data"]["oc"]` (for example `"25650.000000"`), converted to float.
    - Field mapping for each `ce`/`pe` side:

      | Output column | Dhan field |
      |---|---|
      | ltp | `last_price` |
      | bid / bid_qty | `top_bid_price` / `top_bid_quantity` |
      | ask / ask_qty | `top_ask_price` / `top_ask_quantity` |
      | oi / prev_oi | `oi` / `previous_oi` |
      | volume | `volume` |
      | iv | `implied_volatility` |
      | delta, gamma, theta, vega | `greeks.*` (missing → NaN) |
      | security_id | `security_id` |
    - Keep only ATM ± `strikes_each_side` strikes, where ATM is the listed strike closest to spot and the window is counted in positions of the sorted strike list.
    - A missing side produces no row.
  - `parse_candles(raw: dict) -> pd.DataFrame`:
    - `timestamp` is epoch seconds; convert it to tz-aware IST.
    - `oi` comes from `open_interest`, or NaN if absent.
    - Empty arrays give an empty frame with `CANDLE_COLUMNS`.
  - `parse_rolling(raw: dict, underlying: str, offset: int, option_type: str) -> pd.DataFrame`:
    - The side is `raw["data"]["ce" | "pe"]`. A `null` side or missing data gives an empty frame with `ROLLING_COLUMNS`.
  - `TimestampOffsetError(Exception)` and `check_session_times(df: pd.DataFrame) -> None`. It raises if any `ts` is before 09:00 IST, because that means the timestamps were read as UTC.
  - In `tests/fakes.py`:
    - `make_chain(spot: float, strikes: Iterable[float], sides: str = "ce,pe") -> dict` builds a Dhan-shaped option chain body with plausible numbers.
    - `make_candles(times: list[datetime], start_price: float = 100.0, with_oi: bool = False) -> dict` builds a Dhan-shaped candles body.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_option_chain_columns_and_atm_window():
    raw = make_chain(25640.0, range(25500, 25801, 50))
    df = parse_option_chain(raw, "NIFTY", date(2026,11,17), TS, strikes_each_side=1)
    assert list(df.columns) == OPTION_CHAIN_COLUMNS
    assert sorted(df.strike.unique()) == [25600.0, 25650.0, 25700.0] and len(df) == 6
    assert (df.spot == 25640.0).all() and (df.ts == TS).all()

def test_parse_option_chain_maps_fields():   # bid == top_bid_price, iv == implied_volatility, delta == greeks.delta
def test_parse_option_chain_missing_side():  # make_chain(..., sides="ce") -> only CE rows

def test_parse_candles_converts_epoch_to_ist():
    t = datetime(2026, 11, 16, 9, 15, tzinfo=IST)
    df = parse_candles(make_candles([t]))
    assert df.ts.iloc[0] == t and list(df.columns) == CANDLE_COLUMNS

def test_parse_candles_empty():               # empty arrays -> len 0, CANDLE_COLUMNS
def test_parse_rolling_values():              # 2 rows, offset == 1, strike/iv copied
def test_parse_rolling_null_side_empty():     # {"data": {"ce": {...}, "pe": None}}, "PE" -> empty, ROLLING_COLUMNS

def test_check_session_times_flags_utc_offset():
    bad = pd.DataFrame({"ts": [datetime(2026,11,16,3,45,tzinfo=IST)]})
    with pytest.raises(TimestampOffsetError): check_session_times(bad)
    check_session_times(pd.DataFrame({"ts": [datetime(2026,11,16,9,15,tzinfo=IST)]}))
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_parse.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `parse.py` and the two `fakes.py` builders.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: Dhan response parsers with timestamp sanity check"`

---

### Task 6: Parquet store

**Files:**
- Create: `src/optagent/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Produces: `ParquetStore(root: Path)` with these methods:
  - `write(df: pd.DataFrame, dataset: str, partition: dict[str, str], name: str, overwrite: bool = False) -> Path`
    - Path: `root/dataset/k1=v1/k2=v2/name.parquet`.
    - Writes atomically (a temp file, then `os.replace`).
    - Raises `FileExistsError` if the file exists and `overwrite` is false.
    - An empty df is still written, as the "done" marker.
  - `exists(dataset: str, partition: dict[str, str], name: str) -> bool`
  - `read(dataset: str, where: str | None = None) -> pd.DataFrame`
    - Uses DuckDB `read_parquet('<root>/<dataset>/**/*.parquet', hive_partitioning=true, hive_types_autocast=false, union_by_name=true)`, so partition columns come back as strings.
    - Converts tz-aware datetime columns to `Asia/Kolkata`.
    - A missing dataset returns an empty DataFrame.
  - `compact(dataset: str, partition: dict[str, str]) -> Path | None`
    - Merges every file in that folder into `data.parquet`, written first, then deletes the others.
    - Running it twice is safe. It returns None if the folder doesn't exist.
  - Partition keys used across the project are `idx`, `day`, `flag` and `code`. DataFrame columns must never reuse these names.

- [ ] **Step 1: Write the failing tests**

```python
def test_write_and_read_roundtrip(tmp_path):
    st.write(df2rows, "snapshots", {"idx": "NIFTY", "day": "2026-11-16"}, "0915_20261117")
    out = st.read("snapshots", where="idx = 'NIFTY'")
    assert len(out) == 2 and (out.idx == "NIFTY").all()
    assert out.ts.iloc[0] == df2rows.ts.iloc[0]          # tz preserved as IST

def test_write_refuses_overwrite(tmp_path):     # FileExistsError; overwrite=True succeeds
def test_empty_df_marks_done(tmp_path):         # exists() True, read() has 0 rows
def test_compact_merges_files(tmp_path):        # 3 files -> only data.parquet; rows preserved; 2nd compact same rows
def test_read_missing_dataset_returns_empty(tmp_path):
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_storage.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `ParquetStore`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: Parquet store with atomic writes and compaction"`

---

### Task 7: Feed health and alerts

**Files:**
- Create: `src/optagent/health.py`
- Test: `tests/test_health.py`

**Interfaces:**
- Produces:
  - `notify(title: str, message: str) -> None` uses `winotify.Notification(app_id="Options Agent", title=..., msg=...).show()`. It never raises: any exception is logged as a warning.
  - `FeedHealth(status_path: Path, stale_after_failures: int, frozen_after_minutes: int, notifier: Callable[[str, str], None] = notify, now: Callable[[], datetime] = ...)` with these methods:
    - `record_success(underlying: str, spot: float) -> None`
    - `record_failure(underlying: str, error: str) -> None`
    - `halt(reason: str) -> None`
    - `state(underlying: str) -> str`, one of `"OK"`, `"STALE"`, `"HALTED"`
  - **When it marks STALE:** after `stale_after_failures` failures in a row, or when the same spot is seen in `frozen_after_minutes` successes in a row.
  - **When it notifies:** exactly once on the change to STALE, and once on recovery to OK. The recovery message contains "recovered". `halt` sets every underlying to HALTED and notifies.
  - **Status file:** after every call, write JSON to `status_path`: `{"updated_at": iso, "<underlying>": {"state", "consecutive_failures", "last_ok", "last_error"}}`. The dashboard reads this file in Plan 5.

- [ ] **Step 1: Write the failing tests**

```python
def test_stale_after_n_failures_notifies_once(tmp_path):  # 4 failures, N=3 -> STALE, notifier calls == 1
def test_recovery_notifies(tmp_path):                     # then success -> OK, 2 calls, "recovered" in msg
def test_frozen_spot_marks_stale(tmp_path):               # frozen_after_minutes=5, 5x spot 25640.0 -> STALE
def test_status_file_written(tmp_path):                   # json["NIFTY"]["state"] == "OK"
def test_halt_sets_halted(tmp_path):                      # state("NIFTY") == "HALTED", notifier called
def test_notify_never_raises(monkeypatch):                # Notification.show raises -> notify returns None
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_health.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `health.py`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: feed health tracking and Windows alerts"`

---

### Task 8: Live recorder

**Files:**
- Create: `src/optagent/recorder.py`; modify `tests/fakes.py` (add `FakeClock` and `FakeDhanClient`)
- Test: `tests/test_recorder.py`

**Interfaces:**
- Consumes:
  - `Settings` (Task 1)
  - `is_trading_day` and `next_snapshot_time` (Task 2)
  - the error classes (Task 3)
  - the `DhanClient` methods (Task 4)
  - `parse_option_chain` (Task 5)
  - `ParquetStore` (Task 6)
  - `FeedHealth` (Task 7)
- Produces:
  - `Recorder(settings: Settings, client, store: ParquetStore, health: FeedHealth, now: Callable[[], datetime], sleep: Callable[[float], None])`
  - `run_day(day: date | None = None) -> int` returns the number of snapshot files written. It runs these steps:
    1. If the day is not a trading day, log it and return 0 without any client calls.
    2. Call `expiry_list` for every underlying, fresh every run. Keep the first `snapshot_expiries` expiries that are ≥ day.
    3. Loop over `next_snapshot_time` and sleep until each time comes, then call `snapshot_once`.
    4. When the loop ends, `compact("snapshots", {"idx", "day"})` for each underlying.
  - `snapshot_once(ts: datetime, expiries: dict[str, list[date]]) -> int`:
    - For each underlying and expiry, the file is dataset `"snapshots"`, partition `{"idx": u, "day": "YYYY-MM-DD"}`, name `f"{minute:%H%M}_{expiry:%Y%m%d}"`.
    - The `ts` column is the scheduled minute with seconds = 0.
    - It skips any file that already exists.
    - On success it calls `health.record_success(u, spot)`.
    - `DhanDataError`, `DhanServerError`, `DhanRateLimitError` and `httpx.HTTPError` call `health.record_failure`, and the loop continues.
    - `DhanAccessError` and `DhanAuthError` (the latter only reaches here after the client's own refresh failed) call `health.halt(...)` and are re-raised.
  - `tests/fakes.py` additions:
    - `FakeClock(start: datetime)` with `.now()`, and `.sleep(s)` that advances the clock.
    - `FakeDhanClient(clock: FakeClock)` with `.expiries: dict[int, list[date]]` and `.calls: list[tuple[str, dict]]`.
    - Its `.fail: dict[str, Callable[[dict], Exception | None]]` lets a test inject an error for a call.
    - It implements `expiry_list`, `option_chain` (via `make_chain` around spot 25640 plus a small move each minute), `intraday` and `rolling_option`, with the same signatures as `DhanClient`.

- [ ] **Step 1: Write the failing tests.** Use one-underlying settings (NIFTY) unless a test says otherwise.

```python
def test_holiday_makes_no_calls(): ...            # day in holidays -> run_day == 0, client.calls == []
def test_weekend_makes_no_calls(): ...

def test_full_day_one_snapshot_per_minute_per_expiry():
    # clock 09:00 on 2026-11-17, snapshot_expiries=2
    assert rec.run_day() == 376 * 2
    out = store.read("snapshots", where="idx = 'NIFTY'")
    assert out.ts.nunique() == 376 and set(out.expiry.unique()) == {date(2026,11,17), date(2026,11,24)}

def test_late_start_resumes_from_next_minute():   # clock 11:30:20 -> first option_chain ts minute 11:31; 240 minutes
def test_restart_does_not_duplicate():            # files for 09:15..09:20 exist -> no option_chain call for those minutes
def test_failure_does_not_stop_loop():            # DhanServerError at 09:16 -> 09:17 written; health failure recorded
def test_access_error_halts():                    # DhanAccessError -> run_day raises; health.state == "HALTED"
def test_expiries_fetched_fresh_and_past_dropped():
    # expiry_list -> [2026-11-10, 2026-11-17, 2026-11-24, 2026-12-01] on 2026-11-17 -> uses 11-17 and 11-24
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_recorder.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `Recorder`** and the fakes. Sleep `max(0, (t - now()).total_seconds())` before each snapshot.
- [ ] **Step 4: Run the tests.** Expected: all pass, in under 10 s.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: live option chain recorder"`

---

### Task 9: End-of-day candles

**Files:**
- Create: `src/optagent/eod.py`
- Test: `tests/test_eod.py`

**Interfaces:**
- Consumes: `Settings`, the client methods, `parse_candles`, `check_session_times`, `ParquetStore`, `FakeDhanClient`
- Produces: `run_eod(day: date, settings: Settings, client, store: ParquetStore) -> dict[str, int]`, which returns rows written per dataset as `{"index_1m": n, "option_1m": m}`. It runs these steps:
  1. **Index and VIX candles.**
     - For each underlying, plus VIX under the name `"INDIAVIX"`, call `intraday(security_id, "IDX_I", "INDEX", day 09:15, day 15:30, 1)`.
     - Parse the result with `parse_candles`, then `check_session_times`.
     - Write it to `"index_1m"`, partition `{"idx": name, "day": "YYYY-MM-DD"}`, file `"data"`, with `overwrite=True`.
  2. **Option candles.**
     - Read that day's `"snapshots"` for each underlying.
     - For each expiry, take the **union** of the ATM ± `eod_strikes_each_side` strikes across all snapshot minutes (ATM is the strike closest to spot at that minute). Collect the `security_id` of each strike, CE and PE.
     - For each one, call `intraday(security_id, spec.fno_seg, "OPTIDX", 09:15, 15:30, 1, oi=True)`.
     - Add the columns `underlying, expiry, strike, option_type, security_id`.
     - Write to `"option_1m"`, partition `{"idx": u, "day": d}`, file `"data"`, with `overwrite=True`.
  3. If there are no snapshots for the day, log a warning and skip option candles. Index candles are still saved.

- [ ] **Step 1: Write the failing tests**

```python
def test_eod_fetches_index_and_vix_candles():   # index_1m has idx NIFTY and INDIAVIX for the day
def test_eod_option_candles_use_union_of_atm_windows():
    # snapshots: spot 25600 at 09:15, 25900 at 15:30, strikes every 50, eod_strikes_each_side=1
    # -> requested strikes == {25550, 25600, 25650, 25850, 25900, 25950}; 12 intraday calls
    #    all with exchange_segment "NSE_FNO", instrument "OPTIDX", oi True
def test_eod_without_snapshots_skips_options():  # result["option_1m"] == 0, no OPTIDX calls
def test_eod_rerun_overwrites():                 # run twice -> no error, same row counts
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_eod.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `run_eod`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: end-of-day index and option candles"`

---

### Task 10: Historical backfill (resumable)

**Files:**
- Create: `src/optagent/history.py`
- Test: `tests/test_history.py`

**Interfaces:**
- Consumes: `IndexSpec`, the client methods, `parse_candles`, `parse_rolling`, `check_session_times`, `DhanDataError`, `ParquetStore`
- Produces:
  - `strike_label(offset: int) -> str`: 0 → `"ATM"`, 3 → `"ATM+3"`, -2 → `"ATM-2"`.
  - `backfill_index(name: str, security_id: int, start: date, end: date, client, store) -> int`:
    - Fetches 90-day chunks with `intraday(security_id, "IDX_I", "INDEX", ...)`.
    - Skips a chunk without calling the API if every weekday in it already has an `"index_1m"` file.
    - Splits rows by IST date and writes `"index_1m"` `{"idx": name, "day": d}` `"data"`, skipping any day that already exists.
    - Runs `check_session_times` before writing. A `TimestampOffsetError` stops the backfill and nothing is written.
  - `backfill_rolling(spec: IndexSpec, start: date, end: date, offsets: int, client, store, expiry_code: int = 0) -> int`:
    - Chunks are `[s, s+30 days)`, and the last chunk is cut off at `end`.
    - For each chunk, offset in `-offsets..+offsets`, and CE/PE:
      - The file is dataset `"rolling_1m"`, partition `{"idx": spec.name, "flag": spec.expiry_flag, "code": str(expiry_code)}`, name `f"{s:%Y%m%d}_{opt}_{offset:+d}"`.
      - Skip it if it exists. Otherwise call `rolling_option(...)` with `strike_label(offset)`, then `parse_rolling`, then `check_session_times` if the result is not empty, then write.
      - An empty result is written too, as the "done" marker. A `DhanDataError` is logged and written as empty.
  - Both functions log progress every 50 calls (done/total) so a long download shows it's alive.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("o,label", [(0, "ATM"), (3, "ATM+3"), (-2, "ATM-2")])
def test_strike_label(o, label): ...

def test_rolling_chunks_are_30_days_non_inclusive():
    # start 2026-01-01, end 2026-03-01, offsets=1 -> chunk (from,to) pairs
    #   {("2026-01-01","2026-01-31"), ("2026-01-31","2026-03-01")}; 2 chunks x 3 offsets x 2 types = 12 calls

def test_rolling_resume_skips_existing():      # second run -> 0 new rolling_option calls
def test_rolling_empty_marks_done():           # pe None -> file exists; re-run makes 0 calls
def test_rolling_data_error_marks_done():      # DhanDataError -> file exists (0 rows); re-run makes 0 calls
def test_index_backfill_splits_by_day():       # candles over 2 days -> 2 day partitions
def test_index_backfill_rejects_utc_offset():  # candles at 03:45 IST -> TimestampOffsetError; nothing written
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_history.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `history.py`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: resumable historical backfill"`

---

### Task 11: CLI, daily scheduling and a live check against real Dhan

**Files:**
- Create: `src/optagent/cli.py`, `scripts/install_task.ps1`, `README.md`; modify `pyproject.toml` (`[project.scripts] optagent = "optagent.cli:main"`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `main(argv: list[str] | None = None) -> int` and `build_parser() -> argparse.ArgumentParser`. The commands are:
  - **`login`:** loads `.env` with python-dotenv, refreshes the token, then calls `expiry_list` for NIFTY. It prints `Token OK, expires <IST time>` and `NIFTY expiries: <first 3>`. A `DhanAccessError` prints `Data API not subscribed on this Dhan account` and exits 2.
  - **`record [--date YYYY-MM-DD]`:** runs `Recorder.run_day`, then `run_eod` for the same day.
  - **`eod --date YYYY-MM-DD`**
  - **`backfill {index,rolling} --underlying {NIFTY,BANKNIFTY,SENSEX,VIX,ALL} [--start] [--end]`:** defaults to start = today − `backfill_years` and end = today. `VIX` is only valid with `index`, and is stored under `idx="INDIAVIX"`, the same name `run_eod` uses. `ALL` with `index` includes VIX.
  - **`status`:** prints the health status JSON, then for each dataset in `snapshots, index_1m, option_1m, rolling_1m` the number of partitions and the date range. It works on an empty data folder.
  - **Logging:** to the console and to `logs/optagent-YYYY-MM-DD.log`.
  - **`scripts/install_task.ps1`:** registers the scheduled task `OptionsAgentRecorder` to run Mon–Fri at 09:00 with the action `uv run --project <repo> optagent record`. It uses `-WakeToRun -StartWhenAvailable` and runs only when the user is logged on.
  - **`README.md`:**
    - setup (`.env`; enabling TOTP on Dhan Web under DhanHQ Trading APIs > Setup TOTP; subscribing to the Data API)
    - the commands above
    - "keep the PC on and awake during market hours"

- [ ] **Step 1: Write the failing tests**

```python
def test_parser_backfill_args():
    a = build_parser().parse_args(["backfill", "rolling", "--underlying", "NIFTY", "--start", "2026-01-01"])
    assert a.command == "backfill" and a.what == "rolling" and a.underlying == "NIFTY"

def test_parser_rejects_vix_rolling():   # main([... "rolling", "--underlying", "VIX"]) returns 2
def test_status_on_empty_data_dir(tmp_path, capsys):  # main(["status"]) with data_dir=tmp_path -> 0
```

- [ ] **Step 2: Run them to check they fail.** Run `uv run pytest tests/test_cli.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `cli.py`, `install_task.ps1` and `README.md`.**
- [ ] **Step 4: Run the full suite.** Run `uv run pytest -v`. Expected: all tests pass and none are skipped.
- [ ] **Step 5: Live check (needs the user's `.env`).** Run each and confirm the output:

  | Run | Expected |
  |---|---|
  | `uv run optagent login` | `Token OK …` plus 3 NIFTY expiry dates |
  | `uv run optagent backfill index --underlying NIFTY --start <7 trading days ago>` | `uv run optagent status` shows `index_1m`; the first candle of each day is **09:15 IST** |
  | `uv run optagent backfill rolling --underlying NIFTY --start <30 days ago>` | 42 files, mostly non-empty; spot values match the index candles at the same minutes |
  | During market hours: `uv run optagent record`, let it run 3 minutes, then Ctrl+C | 3 × 2 snapshot files for each index; `status` shows all three OK |
  | `powershell -File scripts/install_task.ps1` | `Get-ScheduledTask OptionsAgentRecorder` shows the task as Ready |
- [ ] **Step 6: Commit.** `git add -A && git commit -m "feat: CLI, daily scheduled task, README"`
- [ ] **Step 7: Start the full backfill** in the background with `uv run optagent backfill index --underlying ALL`, then `uv run optagent backfill rolling --underlying ALL`. The rolling backfill is about 7,700 calls and can be resumed if stopped. Tell the user how far it got.
