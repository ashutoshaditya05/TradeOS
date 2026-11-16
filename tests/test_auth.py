import json
from datetime import datetime

import httpx
import pytest

from optagent.dhan.auth import Credentials, TokenProvider
from optagent.dhan.errors import DhanAuthError
from tests.conftest import IST

SECRET = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"


class Clock:
    def __init__(self, t: datetime):
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def _creds(**kw):
    base = dict(client_id="1100", pin="123456", totp_secret=SECRET, access_token=None)
    base.update(kw)
    return Credentials(**base)


def _login_transport(calls: list, expiry="2026-11-17T09:00:00", status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.url.host == "auth.dhan.co"
        assert request.url.path == "/app/generateAccessToken"
        p = request.url.params
        assert p["dhanClientId"] == "1100" and p["pin"] == "123456"
        assert len(p["totp"]) == 6 and p["totp"].isdigit()
        if status != 200:
            return httpx.Response(status, json={"errorCode": "DH-901", "errorMessage": "bad"})
        return httpx.Response(200, json={"accessToken": f"tok{len(calls)}", "expiryTime": expiry})

    return httpx.MockTransport(handler)


def test_refresh_uses_totp_and_caches(tmp_path):
    calls: list = []
    tp = TokenProvider(_creds(), tmp_path / "t.json", httpx.Client(transport=_login_transport(calls)),
                       now=Clock(datetime(2026, 11, 16, 9, 0, tzinfo=IST)))
    assert tp.get() == "tok1"
    assert json.loads((tmp_path / "t.json").read_text())["access_token"] == "tok1"
    assert tp.expires_at() == datetime(2026, 11, 17, 9, 0, tzinfo=IST)


def test_get_reuses_valid_cache(tmp_path):
    calls: list = []
    tp = TokenProvider(_creds(), tmp_path / "t.json", httpx.Client(transport=_login_transport(calls)),
                       now=Clock(datetime(2026, 11, 16, 9, 0, tzinfo=IST)))
    tp.get()
    assert tp.get() == "tok1"
    assert len(calls) == 1


def test_get_refreshes_when_cache_expiring(tmp_path):
    calls: list = []
    clock = Clock(datetime(2026, 11, 16, 9, 0, tzinfo=IST))
    tp = TokenProvider(_creds(), tmp_path / "t.json", httpx.Client(transport=_login_transport(calls)), now=clock)
    tp.get()
    clock.t = datetime(2026, 11, 17, 8, 55, tzinfo=IST)  # 5 min before expiry
    assert tp.get() == "tok2"
    assert len(calls) == 2


def test_manual_token_used_when_no_totp(tmp_path):
    calls: list = []
    tp = TokenProvider(_creds(pin=None, totp_secret=None, access_token="manual"), tmp_path / "t.json",
                       httpx.Client(transport=_login_transport(calls)))
    assert tp.get() == "manual" and tp.refresh() == "manual"
    assert calls == []


def test_refresh_failure_raises_auth_error(tmp_path):
    calls: list = []
    tp = TokenProvider(_creds(), tmp_path / "t.json", httpx.Client(transport=_login_transport(calls, status=401)))
    with pytest.raises(DhanAuthError):
        tp.get()


def test_from_env_requires_client_id():
    with pytest.raises(ValueError, match="DHAN_CLIENT_ID"):
        Credentials.from_env({"DHAN_ACCESS_TOKEN": "x"})


def test_from_env_requires_totp_or_token():
    with pytest.raises(ValueError):
        Credentials.from_env({"DHAN_CLIENT_ID": "1100", "DHAN_PIN": "123456"})
    c = Credentials.from_env({"DHAN_CLIENT_ID": "1100", "DHAN_PIN": "1", "DHAN_TOTP_SECRET": SECRET,
                              "DHAN_ACCESS_TOKEN": ""})
    assert c.access_token is None and c.totp_secret == SECRET


def test_bad_totp_secret_raises_auth_error(tmp_path):
    calls: list = []
    tp = TokenProvider(_creds(totp_secret="ABCDEFGH"), tmp_path / "t.json",
                       httpx.Client(transport=_login_transport(calls)))
    with pytest.raises(DhanAuthError, match="TOTP secret"):
        tp.get()
    assert calls == []


def test_login_network_error_is_retryable(tmp_path):
    from optagent.dhan.errors import DhanServerError

    def handler(request):
        raise httpx.ConnectError("wifi still reconnecting")

    tp = TokenProvider(_creds(), tmp_path / "t.json", httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(DhanServerError):
        tp.get()


def test_login_5xx_is_retryable(tmp_path):
    from optagent.dhan.errors import DhanServerError

    tp = TokenProvider(_creds(), tmp_path / "t.json",
                       httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    with pytest.raises(DhanServerError):
        tp.get()
