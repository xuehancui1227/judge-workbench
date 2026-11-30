import importlib
from http.cookies import SimpleCookie

import pytest
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse


def load_server(monkeypatch, tmp_path, login_key="test-admin-key"):
    monkeypatch.setenv("JUDGE_DATA_DIR", str(tmp_path / "data"))
    if login_key:
        monkeypatch.setenv("JUDGE_LOGIN_KEY", login_key)
    else:
        monkeypatch.delenv("JUDGE_LOGIN_KEY", raising=False)
    import server

    return importlib.reload(server)


def request(path="/api/auth/status", method="GET", cookie="", scheme="http"):
    headers = [(b"cookie", cookie.encode())] if cookie else []
    return Request({
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers,
        "client": ("test", 1234),
        "server": ("test", 80),
    })


def login_cookie(server, key="test-admin-key"):
    response = Response()
    result = server.auth_login(server.LoginRequest(key=key), request(), response)
    assert result["ok"] is True
    parsed = SimpleCookie()
    parsed.load(response.headers["set-cookie"])
    return f"{server.SESSION_COOKIE}={parsed[server.SESSION_COOKIE].value}", response


def immediate_result(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    raise AssertionError("Expected middleware coroutine to complete immediately")


def test_history_requires_login_but_fresh_batch_route_is_public(monkeypatch, tmp_path):
    server = load_server(monkeypatch, tmp_path)

    async def downstream(_request):
        return JSONResponse({"ok": True})

    denied = immediate_result(server.protect_history(request("/api/batches"), downstream))
    assert denied.status_code == 401
    denied_qc = immediate_result(server.protect_history(request("/api/qc"), downstream))
    assert denied_qc.status_code == 401

    create = immediate_result(
        server.protect_history(request("/api/batches", method="POST"), downstream)
    )
    assert create.status_code == 200


def test_login_cookie_unlocks_history_and_logout_clears_it(monkeypatch, tmp_path):
    server = load_server(monkeypatch, tmp_path)

    with pytest.raises(HTTPException) as wrong:
        server.auth_login(server.LoginRequest(key="wrong"), request(), Response())
    assert wrong.value.status_code == 401

    cookie, response = login_cookie(server)
    set_cookie = response.headers["set-cookie"].lower()
    assert "httponly" in set_cookie
    assert "samesite=strict" in set_cookie
    assert server.session_authenticated(request(cookie=cookie)) is True

    logout = Response()
    assert server.auth_logout(logout) == {"ok": True}
    assert "max-age=0" in logout.headers["set-cookie"].lower()


def test_changing_key_invalidates_session_and_missing_key_is_reported(monkeypatch, tmp_path):
    server = load_server(monkeypatch, tmp_path)
    cookie, _ = login_cookie(server)
    assert server.session_authenticated(request(cookie=cookie)) is True

    monkeypatch.setenv("JUDGE_LOGIN_KEY", "new-admin-key")
    assert server.session_authenticated(request(cookie=cookie)) is False

    monkeypatch.delenv("JUDGE_LOGIN_KEY")
    assert server.auth_status(request()) == {
        "authenticated": False,
        "configured": False,
    }
    with pytest.raises(HTTPException) as missing:
        server.auth_login(server.LoginRequest(key="anything"), request(), Response())
    assert missing.value.status_code == 503
