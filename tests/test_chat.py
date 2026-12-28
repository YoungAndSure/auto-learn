import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_loop import Coach

from auto_learn import agents, runtime
from auto_learn.chat import dispatch
from auto_learn.model import Model
from auto_learn.storage import Files


@pytest.fixture
def chat(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    monkeypatch.delenv("LEARN_CHAT_AGENT", raising=False)
    monkeypatch.delenv("LEARN_CHAT_MODEL", raising=False)

    def invoke(**payload):
        if payload["op"] == "start":
            payload["industry"] = False
        return dispatch(payload, tmp_path)

    return invoke


def send(chat, response, text):
    return chat(op="send", session=response["session"], ticket=response["ticket"], text=text)


def test_chat_is_a_relay(chat, tmp_path):
    first = chat(op="start", article="试茶水温", questions=["问题"])
    fs = Files(tmp_path / first["session"])
    assert fs.read("session.json")["provider"] == "codex"
    assert fs.read("article.md") == "试茶水温"
    assert first["phase"] == "plan"
    assert set(first) == {"session", "ticket", "guidance", "phase", "ok", "current", "next"}
    s = send(chat, first, "开始")
    assert s["current"] == "Q01"
    assert chat(op="resume", session=s["session"]) == s
    assert send(chat, first, "跳过")["error"] == "stale"
    answer = '原文未改\n换行 $HOME ; "你好"'
    reply = send(chat, s, answer)
    assert fs.read("questions/Q01/R01/cognition.md") == answer
    assert reply["guidance"]["review"]["decision"] == "converge" and "message" not in reply
    assert reply["current"] == "Q02"
    pause = send(chat, reply, "今天先到这儿")
    assert pause["next"] == "paused"
    restored = chat(op="resume", session=s["session"])
    assert restored["current"] == "Q02" and "如何验证" in restored["guidance"]["focus"]["topic"]
    assert len(chat(op="list")["sessions"]) == 1
    closed = send(chat, restored, "结束学习")
    assert closed["next"] == "stop" and closed["ticket"] is None


def test_cross_session(chat):
    a = chat(op="start", article="试茶水温")
    b = chat(op="start", article="试茶水温")
    assert (
        chat(op="send", session=b["session"], ticket=a["ticket"], text="开始")["error"] == "stale"
    )
    assert chat(op="resume", session=b["session"]) == b


@pytest.mark.parametrize(
    "payload",
    [
        {"op": "start", "article": "a", "model": "other"},
        {"op": "start", "article": "a", "direct": True},
        {"op": "start", "article": "a", "source": "b"},
        {"op": "send", "session": "a" * 16, "text": "abc"},
        {"op": "resume", "session": "../secrets"},
        {"op": "set_config", "provider": "other"},
    ],
)
def test_invalid(payload, tmp_path):
    with pytest.raises(ValidationError):
        dispatch(payload, tmp_path)
    assert not list(tmp_path.iterdir())


def test_node_agent_uses_stdin_without_keys_or_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    monkeypatch.setenv("CODEX_API_KEY", "private")
    monkeypatch.setattr(agents.shutil, "which", lambda _: "/path/to/codex")

    def fake(args, **kw):
        assert "material" in kw["input"] and "material" not in str(args)
        assert "private" not in kw["env"].values()
        assert "--ephemeral" in args and "read-only" in args and "--ignore-user-config" in args
        assert args[-1] == "-" and not kw.get("shell") and not list(Path(kw["cwd"]).iterdir())
        return subprocess.CompletedProcess(args, 0, '{"ok":true}', "")

    monkeypatch.setattr(subprocess, "run", fake)
    assert (
        Model(Files(tmp_path), {"model": "default", "provider": "codex"}).complete("material")
        == '{"ok":true}'
    )


def test_agent_failure_no_auto_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(agents.shutil, "which", lambda _: None)
    result = dispatch({"op": "start", "article": "试茶水温"}, tmp_path)
    assert not result["ok"] and "session" in result
    fs = Files(tmp_path / result["session"])
    assert fs.read("session.json")["provider"] == "codex"
    assert not fs.last_event()


def test_swap_adapter(monkeypatch, tmp_path):
    fn = lambda: lambda prompt, model: prompt + "_" + model
    monkeypatch.setattr(agents, "entry_points", lambda **kw: [SimpleNamespace(load=fn)])
    m = Model(Files(tmp_path), {"provider": "example", "model": "custom"})
    assert m.complete("data") == "data_custom"


def test_codex_rate_limit_retries_once(monkeypatch):
    calls = []
    monkeypatch.setattr(agents.shutil, "which", lambda _: "/path/to/codex")
    monkeypatch.setattr(agents.time, "sleep", calls.append)

    def limited(args, **kw):
        calls.append("call")
        return subprocess.CompletedProcess(
            args, 1, "", "ERROR: exceeded retry limit, last status: 429 Too Many Requests"
        )

    monkeypatch.setattr(agents.subprocess, "run", limited)
    with pytest.raises(RuntimeError, match="限流"):
        agents.codex("test", "default")
    assert calls == ["call", 15, "call"]
