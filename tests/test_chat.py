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


APP_DENIED = (
    "WARNING: proceeding, even though we could not create PATH aliases: "
    "Operation not permitted (os error 1)\n"
    "Error: failed to initialize in-process app-server client:\n"
    "Operation not permitted (os error 1)\n"
)


def deny_launch(monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda _: "/path/to/codex")
    calls = []

    def blocked(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", APP_DENIED + "private stderr")

    monkeypatch.setattr(agents.subprocess, "run", blocked)
    return calls


def test_codex_permission_during_start_resumes_once(tmp_path, monkeypatch):
    calls = deny_launch(monkeypatch)
    result = dispatch(
        {"op": "start", "article": "private material 试茶水温", "industry": False}, tmp_path
    )
    assert result["error"] == "permission"
    assert result["reason"] == "codex_launch_denied"
    assert result["next"] == "request_host_permission" and result["recovery"] == "resume"
    assert len(calls) == 1 and "private" not in str(result)
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    restored = dispatch({"op": "resume", "session": result["session"]}, tmp_path)
    assert restored["phase"] == "plan" and restored["session"] == result["session"]
    assert len(list(tmp_path.glob("*/session.json"))) == 1


def test_codex_permission_after_material_consent(tmp_path, monkeypatch):
    # Reproduce PRML's interruption between confirmed material and the first plan.
    deny_launch(monkeypatch)
    first = dispatch(
        {"op": "start", "kind": "book", "article": "# 试茶\n水温…", "industry": False}, tmp_path
    )
    assert first["phase"] == "material"
    consent = {
        "op": "send",
        "session": first["session"],
        "ticket": first["ticket"],
        "text": "继续分析",
    }
    failed = dispatch(consent, tmp_path)
    assert failed["recovery"] == "resume"
    fs = Files(tmp_path / first["session"])
    assert fs.last_event()["phase"] == "material"
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    resumed = dispatch({"op": "resume", "session": first["session"]}, tmp_path)
    assert resumed["phase"] == "plan" and resumed["guidance"]["book"]["limited"]
    assert len(list((fs.root / "runtime/inbox").glob("*.json"))) == 1
    assert dispatch(consent, tmp_path)["error"] == "stale"


def test_permission_before_receipt_retries_only_original_request(chat, monkeypatch):
    active = send(chat, chat(op="start", article="试茶水温"), "开始")
    with monkeypatch.context() as patch:

        def blocked(*args):
            raise agents.CodexLaunchDenied("private")

        patch.setattr(runtime.conversations, "collect_active", blocked)
        failed = send(chat, active, "/pause")
        assert failed["recovery"] == "retry_original"
        assert "private" not in str(failed)
    assert send(chat, active, "/pause")["next"] == "paused"


def test_codex_warning_and_echo_are_not_permission_requests(monkeypatch):
    monkeypatch.setattr(agents.shutil, "which", lambda _: "/path/to/codex")
    stderr = APP_DENIED.splitlines()[0] + "\nOpenAI Codex v0.148.0\nuser\n" + APP_DENIED
    monkeypatch.setattr(
        agents.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", stderr)
    )
    with pytest.raises(RuntimeError, match="调用失败"):
        agents.codex("test", "default")


def test_file_permission_is_not_a_launch_request(chat, monkeypatch):
    def blocked(*args, **kwargs):
        raise PermissionError("private source")

    monkeypatch.setattr("auto_learn.chat.run", blocked)
    result = chat(op="start", article="试茶水温")
    assert result["error"] == "permission" and "recovery" not in result
    assert "private" not in str(result)
