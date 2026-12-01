import importlib

from fastapi import Request
from fastapi.responses import JSONResponse


def load_server(monkeypatch, tmp_path):
    monkeypatch.setenv("JUDGE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("JUDGE_LOGIN_KEY", raising=False)
    import server

    return importlib.reload(server)


def request(path="/api/batches", method="GET"):
    return Request({
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [],
        "client": ("test", 1234),
        "server": ("test", 80),
    })


def immediate_result(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    raise AssertionError("Expected middleware coroutine to complete immediately")


def test_all_api_routes_are_open_without_login_key(monkeypatch, tmp_path):
    server = load_server(monkeypatch, tmp_path)

    async def downstream(_request):
        return JSONResponse({"ok": True})

    for path, method in [
        ("/api/batches", "GET"),
        ("/api/qc", "GET"),
        ("/api/batches", "POST"),
    ]:
        response = immediate_result(server.disable_api_cache(request(path, method), downstream))
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store, max-age=0"


def test_auth_routes_are_not_exposed(monkeypatch, tmp_path):
    server = load_server(monkeypatch, tmp_path)
    paths = {route.path for route in server.app.routes}
    assert "/api/auth/status" not in paths
    assert "/api/auth/login" not in paths
    assert "/api/auth/logout" not in paths
