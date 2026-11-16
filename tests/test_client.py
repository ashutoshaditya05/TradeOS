import json
from datetime import date, datetime

import httpx
import pytest

from optagent.dhan.client import DhanClient
from optagent.dhan.errors import (
    DhanAccessError,
    DhanAuthError,
    DhanDataError,
    DhanError,
    DhanInputError,
    DhanRateLimitError,
    DhanServerError,
    raise_for_dhan_error,
)
from tests.conftest import IST


class MonoClock:
    def __init__(self):
        self.t = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class FakeTokens:
    def __init__(self):
        self.token = "tok"
        self.refreshes = 0

    def get(self) -> str:
        return self.token

    def refresh(self) -> str:
        self.refreshes += 1
        self.token = "tok-new"
        return self.token


def _client(responses: list, captured: list | None = None):
    captured = captured if captured is not None else []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        nxt = queue.pop(0) if len(queue) > 1 else queue[0]
        return nxt

    clock = MonoClock()
    tokens = FakeTokens()
    c = DhanClient("1100", tokens, httpx.Client(transport=httpx.MockTransport(handler)),
                   sleep=clock.sleep, monotonic=clock.monotonic)
    return c, clock, tokens, captured


OK_CHAIN = httpx.Response(200, json={"status": "success", "data": {"last_price": 1.0, "oc": {}}})
OK_CANDLES = httpx.Response(200, json={"open": [], "high": [], "low": [], "close": [], "volume": [], "timestamp": []})


@pytest.mark.parametrize("code,exc", [("DH-901", DhanAuthError), ("DH-902", DhanAccessError),
                                      ("DH-904", DhanRateLimitError), ("DH-907", DhanDataError),
                                      ("DH-905", DhanInputError),
                                      ("DH-908", DhanServerError)])
def test_raise_for_error_maps_trading_codes(code, exc):
    with pytest.raises(exc):
        raise_for_dhan_error(400, {"errorType": "x", "errorCode": code, "errorMessage": "m"})


@pytest.mark.parametrize("code,exc", [("807", DhanAuthError), ("806", DhanAccessError),
                                      ("805", DhanRateLimitError), ("811", DhanDataError)])
def test_raise_for_error_maps_data_codes(code, exc):
    with pytest.raises(exc):
        raise_for_dhan_error(400, {"status": "failed", "data": {code: "msg"}})


def test_raise_for_error_http_status_fallback():
    with pytest.raises(DhanRateLimitError):
        raise_for_dhan_error(429, "")
    with pytest.raises(DhanServerError):
        raise_for_dhan_error(503, "")
    with pytest.raises(DhanError):
        raise_for_dhan_error(404, "")
    assert raise_for_dhan_error(200, {"status": "success", "data": {}}) is None


def test_option_chain_sends_headers_and_body():
    c, _, _, cap = _client([OK_CHAIN])
    c.option_chain(13, "IDX_I", date(2026, 11, 17))
    req = cap[0]
    assert req.url == "https://api.dhan.co/v2/optionchain"
    assert req.headers["access-token"] == "tok" and req.headers["client-id"] == "1100"
    assert json.loads(req.content) == {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I", "Expiry": "2026-11-17"}


def test_option_chain_waits_3s_between_identical_requests():
    c, clock, _, _ = _client([OK_CHAIN])
    c.option_chain(13, "IDX_I", date(2026, 11, 17))
    c.option_chain(13, "IDX_I", date(2026, 11, 17))
    assert clock.t >= 3.0


def test_different_option_chains_only_wait_data_throttle():
    c, clock, _, _ = _client([OK_CHAIN])
    c.option_chain(13, "IDX_I", date(2026, 11, 17))
    c.option_chain(13, "IDX_I", date(2026, 11, 24))
    assert clock.t == pytest.approx(0.2)


def test_data_calls_throttled_to_5_per_second():
    c, clock, _, _ = _client([OK_CANDLES])
    for _ in range(5):
        c.intraday(13, "IDX_I", "INDEX", datetime(2026, 11, 16, 9, 15, tzinfo=IST),
                   datetime(2026, 11, 16, 15, 30, tzinfo=IST))
    assert clock.t >= 0.8 - 1e-9


def test_retries_on_rate_limit_then_succeeds():
    c, clock, _, cap = _client([httpx.Response(429), httpx.Response(429), OK_CHAIN])
    assert c.option_chain(13, "IDX_I", date(2026, 11, 17))["status"] == "success"
    assert 1.0 in clock.slept and 2.0 in clock.slept and len(cap) == 3


def test_gives_up_after_3_retries():
    c, _, _, cap = _client([httpx.Response(503)])
    with pytest.raises(DhanServerError):
        c.option_chain(13, "IDX_I", date(2026, 11, 17))
    assert len(cap) == 4


def test_auth_error_refreshes_token_once():
    c, _, tokens, cap = _client([httpx.Response(401, json={"errorCode": "DH-901", "errorMessage": "expired"}),
                                 OK_CHAIN])
    c.option_chain(13, "IDX_I", date(2026, 11, 17))
    assert tokens.refreshes == 1
    assert cap[1].headers["access-token"] == "tok-new"


def test_auth_error_twice_raises():
    c, _, tokens, _ = _client([httpx.Response(401, json={"errorCode": "DH-901", "errorMessage": "expired"})])
    with pytest.raises(DhanAuthError):
        c.option_chain(13, "IDX_I", date(2026, 11, 17))
    assert tokens.refreshes == 1


def test_rolling_option_body():
    c, _, _, cap = _client([httpx.Response(200, json={"data": {"ce": None, "pe": None}})])
    c.rolling_option(13, "NSE_FNO", "WEEK", 0, "ATM+1", "CE", date(2026, 10, 1), date(2026, 10, 2))
    b = json.loads(cap[0].content)
    assert cap[0].url == "https://api.dhan.co/v2/charts/rollingoption"
    assert b["instrument"] == "OPTIDX" and b["expiryFlag"] == "WEEK" and b["expiryCode"] == 0
    assert b["strike"] == "ATM+1" and b["drvOptionType"] == "CALL"
    assert b["securityId"] == 13 and b["exchangeSegment"] == "NSE_FNO"
    assert set(b["requiredData"]) == {"open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"}
    assert b["fromDate"] == "2026-10-01" and b["toDate"] == "2026-10-02"


def test_rolling_option_rejects_more_than_2_days():
    # Live check 2026-11-16: Dhan answers DH-905 for any range longer than 2 days (toDate is inclusive).
    c, _, _, cap = _client([OK_CHAIN])
    with pytest.raises(ValueError):
        c.rolling_option(13, "NSE_FNO", "WEEK", 1, "ATM", "PE", date(2026, 10, 1), date(2026, 10, 3))
    assert cap == []


def test_intraday_body_and_rejects_over_90_days():
    c, _, _, cap = _client([OK_CANDLES])
    c.intraday(45000, "NSE_FNO", "OPTIDX", datetime(2026, 11, 16, 9, 15, tzinfo=IST),
               datetime(2026, 11, 16, 15, 30, tzinfo=IST), oi=True)
    b = json.loads(cap[0].content)
    assert b == {"securityId": "45000", "exchangeSegment": "NSE_FNO", "instrument": "OPTIDX", "interval": "1",
                 "oi": True, "fromDate": "2026-11-16 09:15:00", "toDate": "2026-11-16 15:30:00"}
    with pytest.raises(ValueError):
        c.intraday(13, "IDX_I", "INDEX", datetime(2026, 1, 1, tzinfo=IST), datetime(2026, 4, 2, tzinfo=IST))


def test_expiry_list_returns_sorted_dates():
    c, _, _, cap = _client([httpx.Response(200, json={"status": "success", "data": ["2026-11-24", "2026-11-17"]})])
    assert c.expiry_list(13, "IDX_I") == [date(2026, 11, 17), date(2026, 11, 24)]
    assert json.loads(cap[0].content) == {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I"}


def test_input_error_is_not_a_data_error():
    # DH-905 means OUR request is wrong; it must never be mistaken for "no data"
    with pytest.raises(DhanInputError) as info:
        raise_for_dhan_error(400, {"errorCode": "DH-905", "errorMessage": "bad values"})
    assert not isinstance(info.value, DhanDataError)


def test_refresh_network_error_is_retried_with_backoff():
    class FlakyTokens(FakeTokens):
        def refresh(self):
            self.refreshes += 1
            if self.refreshes == 1:
                raise DhanServerError("login: ConnectError")
            self.token = "tok-new"
            return self.token

    captured: list = []
    queue = [httpx.Response(401, json={"errorCode": "DH-901", "errorMessage": "expired"}), OK_CHAIN]

    def handler(request):
        captured.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    clock = MonoClock()
    tokens = FlakyTokens()
    c = DhanClient("1100", tokens, httpx.Client(transport=httpx.MockTransport(handler)),
                   sleep=clock.sleep, monotonic=clock.monotonic)
    assert c.option_chain(13, "IDX_I", date(2026, 11, 17))["status"] == "success"
    assert tokens.refreshes == 2 and 1.0 in clock.slept
    assert captured[-1].headers["access-token"] == "tok-new"


def test_token_get_network_error_is_retried():
    class FlakyGet(FakeTokens):
        def __init__(self):
            super().__init__()
            self.gets = 0

        def get(self):
            self.gets += 1
            if self.gets == 1:
                raise DhanServerError("login: ConnectError")
            return self.token

    clock = MonoClock()
    c = DhanClient("1100", FlakyGet(), httpx.Client(transport=httpx.MockTransport(lambda r: OK_CHAIN)),
                   sleep=clock.sleep, monotonic=clock.monotonic)
    assert c.option_chain(13, "IDX_I", date(2026, 11, 17))["status"] == "success"


def test_patient_backoffs_and_pace_are_configurable():
    captured: list = []
    queue = [httpx.Response(429)] * 5 + [OK_CHAIN, OK_CHAIN]

    def handler(request):
        captured.append(request)
        return queue.pop(0)

    clock = MonoClock()
    c = DhanClient("1100", FakeTokens(), httpx.Client(transport=httpx.MockTransport(handler)),
                   sleep=clock.sleep, monotonic=clock.monotonic,
                   backoffs=(2.0, 5.0, 15.0, 30.0, 60.0), min_interval=0.3)
    assert c.option_chain(13, "IDX_I", date(2026, 11, 17))["status"] == "success"
    assert [s for s in clock.slept if s >= 2.0] == [2.0, 5.0, 15.0, 30.0, 60.0]
    c.option_chain(13, "IDX_I", date(2026, 11, 24))
    assert len(captured) == 7
