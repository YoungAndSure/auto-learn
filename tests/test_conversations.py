"""Synthetic host files, real chat entry point and graph. No user conversations are read."""

import json
from uuid import uuid4

import pytest
from test_loop import Coach

from auto_learn import runtime
from auto_learn.chat import dispatch
from auto_learn.storage import Files


class Teacher(Coach):
    def __init__(self):
        self.messages = []
        self.fail_memory = False

    def ask(self, stage, schema, instruction, payload, validate=None):
        if stage != "memory":
            return super().ask(stage, schema, instruction, payload, validate)
        self.messages.append(payload["messages"])
        if self.fail_memory:
            raise RuntimeError("offline")
        quotes = [
            {"message": i, "quote": "需要控制变量"}
            for i, t in enumerate(payload["messages"], 1)
            if t["role"] == "user" and "需要控制变量" in t["text"]
        ]
        result = schema(
            segments=[
                {
                    "topic": payload["active"],
                    "first_message": 1,
                    "last_message": len(payload["messages"]),
                    "current": "从观察到对照",
                    "excerpts": quotes,
                }
            ]
        ).model_dump()
        validate(result)
        return result


def line(role, text, phase=None):
    item = {
        "type": "message",
        "role": role,
        "phase": phase,
        "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}],
    }
    return (
        json.dumps({"type": "response_item", "payload": item}, ensure_ascii=False) + "\n"
    ).encode()


def add(path, text, role="user", phase=None):
    with path.open("ab") as f:
        f.write(line(role, text, phase))


@pytest.fixture
def host(tmp_path, monkeypatch):
    teacher = Teacher()
    monkeypatch.setattr(runtime, "Model", lambda *_: teacher)
    home = tmp_path / "learning"

    def switch(thread=None):
        tid = thread or str(uuid4())
        monkeypatch.setenv("CODEX_THREAD_ID", tid)
        path = tmp_path / "host/sessions/2026/12/24" / f"rollout-test-{tid}.jsonl"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"type": "session_meta", "payload": {"id": tid}}) + "\n")
            add(path, "加入前的无关内容")
        return tid, path

    def call(op, previous=None, **fields):
        if op == "start":
            fields.update(industry=False, article="试茶水温")
        if previous:
            fields["session"] = previous["session"]
            if op not in ("resume", "replay", "lookup"):
                fields["ticket"] = previous["ticket"]
        result = dispatch(dict(op=op, **fields), home)
        return result

    a, path = switch()
    first = call("start")
    q = call("send", first, text="/start")
    return call, switch, teacher, Files(home / q["session"]), q, a, path


def test_link_once_and_resume_in_other_threads(host):
    call, switch, teacher, fs, q, a, path = host
    first = fs.read("sessions.json")["threads"]
    assert list(first) == [a]
    assert call("resume", q) == q
    assert fs.read("sessions.json")["threads"] == first
    add(path, "需要控制变量，其它文字不用留存")
    b, path_b = switch()
    assert not call("list")["sessions"][0]["linked"]
    call("lookup", q, query="水温")
    call("replay", q)
    assert list(fs.read("sessions.json")["threads"]) == [a]
    restored = call("resume", q)
    assert restored["guidance"]["conversations"] == {"status": "ready", "count": 2}
    assert call("list")["sessions"][0]["linked"]
    assert call("resume", q) == restored
    assert len(teacher.messages) == 1
    assert teacher.messages[0] == [{"role": "user", "text": "需要控制变量，其它文字不用留存"}]
    assert restored["guidance"]["journal"]["offset"] == 1
    assert fs.last_event()["ticket"] == q["ticket"]
    add(path_b, "接下来如何验证？")
    switch(a)
    call("resume", q)
    data = fs.read("sessions.json")
    assert data["active"] == a and set(data["threads"]) == {a, b}
    assert data["threads"][a]["joined_at"] == first[a]["joined_at"]
    entries = call("replay", q)["entries"]
    assert [e["origin"]["thread"] for e in entries] == [a, b]
    assert entries[1]["turns"] == []
    assert "其它文字不用留存" not in str(entries)
    result = call("sync", q, offset=1)
    assert result["current"] == "Q02"
    assert fs.read("questions/Q01/R01/cognition.md") == "需要控制变量"


def test_public_messages_only_and_partial_line(host):
    call, _, teacher, fs, q, _, path = host
    add(path, "秘密", "developer")
    add(path, "内部进度", "assistant", "commentary")
    add(path, "<environment_context>宿主数据")
    add(path, "这是举例", "assistant", "final_answer")
    partial = line("user", "需要控制变量")
    with path.open("ab") as f:
        f.write(partial[:-2])
    r = call("distill", q)
    assert teacher.messages == [[{"role": "assistant", "text": "这是举例"}]]
    assert r["guidance"]["journal"]["offset"] == 0
    with path.open("ab") as f:
        f.write(partial[-2:])
    assert call("distill", q)["guidance"]["journal"]["offset"] == 1
    call("distill", q)
    assert len(teacher.messages) == 2
    assert not fs.last_event()["deck"]["Q01"]["history"]


def test_project_switch_isolates_ranges_and_pause(host):
    call, _, teacher, fs, q, _, path = host
    add(path, "第一项")
    other = call("start")
    next_q = call("send", other, text="/start")
    add(path, "第二项")
    assert call("resume", q)["ok"]
    assert teacher.messages == [[{"role": "user", "text": "第一项"}]]
    add(path, "继续第一项")
    call("send", q, text="/pause")
    add(path, "暂停期间的私人对话")
    call("resume", q)
    call("resume", next_q)
    assert [batch[0]["text"] for batch in teacher.messages] == ["第一项", "继续第一项", "第二项"]
    assert len(fs.read("sessions.json")["threads"]) == 1


def test_retry_and_archive(host, tmp_path):
    call, _, teacher, fs, q, thread, path = host
    add(path, "需要控制变量")
    archive = tmp_path / "host/archived_sessions"
    archive.mkdir()
    path.rename(archive / path.name)
    teacher.fail_memory = True
    before = fs.read("sessions.json")
    assert call("resume", q)["error"] == "interrupted"
    assert fs.read("sessions.json") == before
    teacher.fail_memory = False
    assert call("resume", q)["guidance"]["journal"]["offset"] == 1
    # Simulate dying between the memory write and its cursor update.
    fs.write("sessions.json", before)
    add(archive / path.name, "新问题")
    call("resume", q)
    assert teacher.messages[-1] == [{"role": "user", "text": "新问题"}]
    assert len(call("replay", q)["entries"]) == 2
    assert fs.read("sessions.json")["active"] == thread


def test_missing_or_invalid_host_does_not_scan_other_threads(host, monkeypatch):
    call, _, teacher, fs, q, _, path = host
    missing = str(uuid4())
    monkeypatch.setenv("CODEX_THREAD_ID", missing)
    assert call("resume", q)["guidance"]["conversations"]["status"] == "unavailable"
    add(path, "没有重新激活的旧线程")
    monkeypatch.setenv("CODEX_THREAD_ID", "../../sessions")
    assert call("resume", q)["guidance"]["conversations"]["status"] == "inactive"
    assert len(fs.read("sessions.json")["threads"]) == 2 and not teacher.messages


def test_inactive_frontend_cannot_advance_another_session(host):
    call, switch, teacher, fs, q, a, _path = host
    _, b_path = switch()
    call("resume", q)
    add(b_path, "新线程未完成的讨论")
    switch(a)
    assert call("send", q, text="/goto Q02")["error"] == "stale"
    assert not teacher.messages
    call("resume", q)
    assert teacher.messages[0][0]["text"] == "新线程未完成的讨论"
    assert fs.last_event()["current"] == "Q01"


def test_model_cannot_attribute_assistant_words_to_user(host, monkeypatch):
    call, _, teacher, fs, q, _, path = host
    add(path, "需要控制变量", "assistant", "final_answer")

    def invent_quote(*args):
        return {
            "segments": [
                {
                    "topic": "Q01",
                    "first_message": 1,
                    "last_message": 1,
                    "excerpts": [{"message": 1, "quote": "需要控制变量"}],
                }
            ]
        }

    monkeypatch.setattr(teacher, "ask", invent_quote)
    before = fs.read("sessions.json")
    assert call("distill", q)["error"] == "interrupted"
    assert fs.read("sessions.json") == before
    assert call("replay", q)["entries"] == []


def segment(topic, number, quote):
    return {
        "topic": topic,
        "first_message": number,
        "last_message": number,
        "current": quote,
        "excerpts": [{"message": number, "quote": quote}],
    }


def route_memory(teacher, monkeypatch, parts):
    ask = teacher.ask

    def routed(stage, schema, instruction, payload, validate=None):
        if stage != "memory":
            return ask(stage, schema, instruction, payload, validate)
        assert payload["active"] == "Q03"
        assert set(payload["topics"]) == {"Q01", "Q02", "Q03"}
        result = schema(segments=parts).model_dump()
        validate(result)
        return result

    monkeypatch.setattr(teacher, "ask", routed)


def test_switch_in_one_chunk_keeps_independent_evidence_and_replay(host, monkeypatch):
    call, _, teacher, fs, q, _, path = host
    active = call("send", q, text="/goto Q03")
    add(path, "评测应比较两个版本")
    add(path, "服务端管理会话，工具环境可以重建")
    route_memory(
        teacher,
        monkeypatch,
        [
            segment("Q03", 1, "评测应比较两个版本"),
            segment("Q01", 2, "服务端管理会话，工具环境可以重建"),
        ],
    )
    before = fs.last_event()
    saved = call("distill", active)
    assert fs.last_event() == before and saved["current"] == "Q03"
    journal = saved["guidance"]["journal"]
    assert journal["latest_topic"] == "Q01"
    assert journal["offset"] == 1 and journal["other_topics"]["Q01"]["offset"] == 1
    assert [e["topic"] for e in call("replay", q)["entries"]] == ["Q03", "Q01"]
    back = call("send", saved, text="/goto Q01")
    assert back["guidance"]["journal"]["offset"] == 1
    result = call("sync", back, offset=1)
    assert fs.read("questions/Q01/R01/cognition.md") == "服务端管理会话，工具环境可以重建"
    assert (
        fs.read(result["guidance"]["synced"])["memories"][0]["current"]
        == "服务端管理会话，工具环境可以重建"
    )
    assert [e["synced"] for e in call("replay", q)["entries"]] == [False, True]
    assert call("replay", q, start=1, limit=1)["entries"][0]["reviews"][0]["findings"]
    again = call("send", result, text="/goto Q03")
    assert again["guidance"]["journal"]["offset"] == 1
    call("sync", again, offset=1)
    assert fs.read("questions/Q03/R01/cognition.md") == "评测应比较两个版本"
    assert len(call("replay", q, topic="Q03")["entries"]) == 1


def test_off_topic_only_survives_cursor_retry_and_cannot_grade_active(host, monkeypatch):
    call, _, teacher, fs, q, _, path = host
    active = call("send", q, text="/goto Q03")
    add(path, "环境可重建")
    route_memory(teacher, monkeypatch, [segment("Q01", 1, "环境可重建")])
    before = fs.read("sessions.json")
    assert call("distill", active)["guidance"]["journal"]["offset"] == 0
    fs.write("sessions.json", before)
    assert call("resume", active)["guidance"]["journal"]["other_topics"]["Q01"]["offset"] == 1
    assert call("sync", active, offset=1)["error"] == "stale"
    assert not fs.last_event()["deck"]["Q03"]["history"]
    assert call("replay", q, topic="Q03")["entries"] == []


def test_same_message_multiple_topics_and_back(host, monkeypatch):
    call, _, teacher, _, q, _, path = host
    active = call("send", q, text="/goto Q03")
    add(path, "比较版本。环境可重建。")
    add(path, "还要看历史失败用例")
    route_memory(
        teacher,
        monkeypatch,
        [
            segment("Q03", 1, "比较版本"),
            segment("Q01", 1, "环境可重建"),
            segment("Q03", 2, "还要看历史失败用例"),
        ],
    )
    paused = call("send", active, text="/pause")
    assert paused["guidance"]["journal"]["offset"] == 2
    entries = call("replay", q)["entries"]
    assert [(e["topic"], e["offset"]) for e in entries] == [("Q03", 0), ("Q01", 0), ("Q03", 1)]


@pytest.mark.parametrize(
    "parts",
    [
        [segment("Q99", 1, "对照")],
        [segment("Q01", 1, "对照"), segment("Q03", 1, "对照")],
        [segment("Q01", 2, "对照")],
        [segment("Q03", 1, "对照"), segment("Q01", 1, "伪造")],
    ],
)
def test_invalid_route_does_not_partially_commit(host, monkeypatch, parts):
    call, _, teacher, fs, q, _, path = host
    active = call("send", q, text="/goto Q03")
    add(path, "对照")
    route_memory(teacher, monkeypatch, parts)
    before = fs.read("sessions.json")
    assert call("distill", active)["error"] == "interrupted"
    assert fs.read("sessions.json") == before
    assert call("replay", q)["entries"] == []
