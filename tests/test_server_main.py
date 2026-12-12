"""Unit tests for jeff.server.main CLI entrypoint."""

from __future__ import annotations

from typing import Any

import pytest

from jeff.server import main as server_main


def test_server_main_runs_uvicorn_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    sentinel_app = object()

    class _FakeSettings:
        host = "127.0.0.1"
        port = 9123

    monkeypatch.setattr(server_main, "Settings", _FakeSettings)
    monkeypatch.setattr(
        server_main,
        "create_app",
        lambda settings: calls.setdefault("settings", settings) and sentinel_app,
    )
    monkeypatch.setattr(
        server_main.uvicorn,
        "run",
        lambda app, host, port, log_level: calls.update(
            {"app": app, "host": host, "port": port, "log_level": log_level}
        ),
    )

    server_main.main()

    assert calls["app"] is sentinel_app
    assert isinstance(calls["settings"], _FakeSettings)
    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 9123
    assert calls["log_level"] == "info"
