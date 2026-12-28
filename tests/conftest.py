"""Tests never attach to the developer's real Codex thread or read its history."""

import pytest


@pytest.fixture(autouse=True)
def isolated_host(monkeypatch, tmp_path):
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.delenv("CODEX_SESSION_ID", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "host"))
