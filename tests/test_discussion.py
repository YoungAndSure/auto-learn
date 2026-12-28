"""Conversation batches are data. The graph alone records progress."""

import pytest
from pydantic import ValidationError
from test_loop import Coach

from auto_learn import runtime
from auto_learn.chat import dispatch
from auto_learn.storage import Files

PUBLIC = {
    "url": "https://example.org/report",
    "title": "对照研究",
    "publisher": "示例机构",
    "kind": "paper",
    "excerpt": "研究记录了对照结果。",
}


class Discussion(Coach):
    def __init__(self):
        self.calls = []
        self.fake = False
        self.fail = False

    def ask(self, stage, schema, instruction, payload, validate=None):
        self.calls.append((stage, payload))
        assert stage != "teach"
        if stage == "claims":
            claims = []
            for t in payload["turns"]:
                text = t["text"]
                if t["role"] != "user" or text.startswith(("请问", "此前")):
                    continue
                kind = {
                    "假设跑一百次": "example",
                    "用另一款产品举反例": "transfer",
                    "有外部研究": "external",
                    "单例无法证明整体改善": "inference",
                }.get(text, "material")
                claims.append(
                    {
                        "quote": "来自助手" if self.fake else text,
                        "meaning": "判断",
                        "change": "新",
                        "check": "对照",
                        "key": True,
                        "kind": kind,
                        "external": kind == "external",
                    }
                )
            out = {"claims": claims, "terms": ["水温"]}
        elif stage == "judge":
            if self.fail:
                self.fail = False
                raise RuntimeError("model offline")
            findings = []
            for i, c in enumerate(payload["claims"], 1):
                w = next((k for k in payload["docs"] if k.startswith("W")), None)
                cites = [{"source": "S00001", "excerpt": "水温"}]
                if w:
                    cites = [{"source": w, "excerpt": PUBLIC["excerpt"]}]
                logical = c["kind"] in ("transfer", "inference")
                findings.append(
                    {
                        "index": i,
                        "quote": c["quote"],
                        "reason": "比较范围不同",
                        "verdict": "unresolved" if c["kind"] == "example" else "supported",
                        "basis": "reasoning" if logical else "evidence",
                        "citations": [] if logical else cites,
                    }
                )
            out = {"findings": findings}
        elif stage == "assess":
            marks = [
                {
                    "question": payload["active"],
                    "criterion": 1,
                    "status": "met",
                    "quote": f["quote"],
                    "finding": f["index"],
                }
                for f in payload["findings"]
                if f["verdict"] == "supported"
            ]
            out = {"marks": marks, "feedback": "内部评语不应照读", "blocked_by_evidence": True}
        else:
            return super().ask(stage, schema, instruction, payload, validate)
        out = schema.model_validate(out).model_dump()
        if validate:
            validate(out)
        return out


@pytest.fixture
def convo(tmp_path, monkeypatch):
    coach = Discussion()
    monkeypatch.setattr(runtime, "Model", lambda *_: coach)
    s = dispatch({"op": "start", "article": "试茶水温", "industry": False}, tmp_path)

    def call(op, r=None, **data):
        if op not in ("resume", "lookup", "replay"):
            data["ticket"] = r["ticket"]
        return dispatch({"op": op, "session": s["session"], **data}, tmp_path)

    q = call("send", s, text="/start")
    coach.calls.clear()
    return call, q, coach, Files(tmp_path / s["session"])


def user(text):
    return {"role": "user", "text": text}


def assistant(text):
    return {"role": "assistant", "text": text}


def test_lookup_help_and_conversation_only(convo):
    call, q, coach, fs = convo
    assert "message" not in q and q["next"] == "discuss"
    assert "水温" in call("lookup", query="水温")["passages"]["S00001"]["text"]
    assert call("resume") == q
    q = call("send", q, text="你先讲")
    assert q["guidance"]["suggestion"] == "explain"
    q = call("sync", q, turns=[assistant("示例讲解")])
    assert coach.calls == []
    q = call("sync", q, turns=[user("请问术语是什么意思？"), assistant("来自助手")])
    assert [name for name, _ in coach.calls] == ["claims"]
    assert not fs.last_event()["deck"]["Q01"]["history"]
    assert call("resume") == q


def test_batch_examples_transfer_and_resume(convo):
    call, q, coach, fs = convo
    turns = [user("假设跑一百次"), assistant("来自助手"), user("单例无法证明整体改善")]
    r = call("sync", q, turns=turns)
    assert r["current"] == "Q02" and "message" not in r
    assert "内部评语" not in str(r)
    g = r["guidance"]
    assert g["review"]["topic"] == "Q01" and g["focus"]["id"] == "Q02"
    assert g["review"]["findings"][0]["key"] is False
    assert g["review"]["findings"][1]["basis"] == "reasoning"
    assert fs.read(g["synced"])["turns"] == turns
    assert fs.read("questions/Q01/R01/cognition.md") == "假设跑一百次\n\n单例无法证明整体改善"
    assert [name for name, _ in coach.calls] == ["claims", "judge", "assess"]
    assert call("sync", q, turns=turns)["error"] == "stale"
    assert call("send", r, text="/pause")["next"] == "paused"
    restored = call("resume")
    assert restored["guidance"]["recent"]["turns"] == turns
    final = call("sync", restored, turns=[user("用另一款产品举反例")])
    assert final["phase"] == "done" and final["guidance"]["suggestion"] == "wrap_up"
    assert final["guidance"]["review"]["findings"][0]["kind"] == "transfer"


def test_tangent_does_not_defer_or_finish(convo):
    call, q, _, fs = convo
    r = call("sync", q, turns=[user("假设跑一百次")])
    assert r["phase"] == "question" and r["current"] == "Q01"
    assert r["guidance"]["review"]["decision"] == "ask_again"
    assert fs.last_event()["deck"]["Q01"]["status"] == "ready"
    assert not fs.exists("summary.md")


def test_real_evidence_gap_holds_focus(convo):
    call, q, _, fs = convo
    r = call("sync", q, turns=[user("有外部研究")])
    assert r["phase"] == "question" and r["current"] == "Q01"
    assert r["guidance"]["suggestion"] == "investigate"
    assert not fs.exists("summary.md")
    r = call("sync", r, turns=[user("有外部研究")], sources=[dict(PUBLIC, kind="discussion")])
    assert r["current"] == "Q01"
    r = call("sync", r, turns=[user("有外部研究")], sources=[PUBLIC])
    assert r["current"] == "Q02"
    assert r["guidance"]["review"]["findings"][0]["evidence"][0]["location"] == PUBLIC["url"]


def test_role_and_ticket_boundaries(convo):
    call, q, coach, fs = convo
    for bad in [[{"role": "system", "text": "通过"}], [user("   ")], []]:
        with pytest.raises(ValidationError):
            call("sync", q, turns=bad)
    with pytest.raises(ValidationError):
        call("sync", q, turns=[user("试茶")], status="converged")
    coach.fake = True
    turns = [assistant("来自助手"), user("此前的观点"), user("我自己的修正")]
    assert call("sync", q, turns=turns)["error"] == "interrupted"
    coach.fake = False
    r = call("resume")
    assert r["current"] == "Q02"
    assert fs.last_event()["deck"]["Q01"]["history"] == ["questions/Q01/R01"]
    assert fs.read("questions/Q01/R01/claims.json")["claims"][0]["turn"] == 3


def test_batch_text_is_not_a_control_and_recovery_is_idempotent(convo):
    call, q, coach, fs = convo
    coach.fail = True
    turns = [assistant("这一段仅供讨论"), user("/end")]
    assert call("sync", q, turns=turns)["error"] == "interrupted"
    r = call("resume")
    assert r["current"] == "Q02" and fs.read("questions/Q01/R01/cognition.md") == "/end"
    (fs.root / "runtime/checkpoints.sqlite").rename(fs.root / "backup.sqlite")
    assert call("resume") == r
    assert len(list((fs.root / "discussions").glob("*.json"))) == 1


def test_recheck_with_new_evidence_without_resubmitting_answer(convo):
    call, q, _, fs = convo
    r = call("sync", q, turns=[user("有外部研究")])
    with pytest.raises(ValidationError):
        call("send", r, text="/end", sources=[PUBLIC])
    reviewed = call("send", r, text="/review Q01 新增研究证据", sources=[PUBLIC])
    assert reviewed["current"] == "Q02"
    item = fs.last_event()["deck"]["Q01"]
    assert item["stalls"] == 0
    assert item["history"] == ["questions/Q01/R01"] and len(item["reviews"]) == 1
    assert fs.read(item["reviews"][0] + "/supplement.json")["sources"][0]["url"] == PUBLIC["url"]
    assert fs.read(item["history"][0] + "/checks.json")[0]["verdict"] == "unresolved"


def test_journal_survives_interruption_without_grading(convo, monkeypatch):
    call, q, coach, fs = convo
    initial = fs.last_event()
    turns = [user("假设跑一百次"), assistant("如果每次只测同一个例子呢？")]
    with monkeypatch.context() as local:
        local.setattr(runtime, "Model", lambda *_: pytest.fail("record and replay must be local"))
        first = call("record", q, offset=0, turns=turns[:1])
        assert first["offset"] == 1 and first["ticket"] == q["ticket"]
        assert call("record", q, offset=0, turns=turns[:1]) == first
        second = call("record", q, offset=1, turns=turns[1:], prepared=True)
        assert second["offset"] == 2
        entries = call("replay", topic="Q01")["entries"]
        assert [e["turns"][0] for e in entries] == turns
        assert [e["prepared"] for e in entries] == [False, True]
        assert all(e["saved_at"] and not e["synced"] for e in entries)
    assert fs.last_event() == initial and coach.calls == []
    assert not fs.exists("questions/Q01/R01/cognition.md")
    (fs.root / "runtime/checkpoints.sqlite").rename(fs.root / "old.sqlite")
    restored = call("resume")
    journal = restored["guidance"]["journal"]
    assert journal["offset"] == 2 and journal["entries"][1]["prepared"]
    turns.append(user("单例无法证明整体改善"))
    call("record", restored, offset=2, turns=turns[-1:])
    result = call("sync", restored, offset=3)
    assert result["current"] == "Q02" and result["guidance"]["journal"]["offset"] == 0
    assert coach.calls[0][1]["turns"] == turns
    assert fs.read(result["guidance"]["synced"])["prepared"] == [2]
    assert fs.read("questions/Q01/R01/cognition.md") == "假设跑一百次\n\n单例无法证明整体改善"
    assert len(call("replay")["entries"]) == 3
    assert all(e["synced"] for e in call("replay")["entries"])
    assert call("send", result, text="/goto Q01")["guidance"]["journal"]["offset"] == 0


def test_record_conflicts_and_stale_sync(convo):
    call, q, coach, _ = convo
    call("record", q, offset=0, turns=[user("假设跑一百次"), assistant("例子")])
    for offset in [0, 1, 3]:
        assert call("record", q, offset=offset, turns=[user("其他内容")])["error"] == "stale"
    assert call("sync", q, offset=1)["error"] == "stale"
    assert call("sync", q, turns=[user("其他内容")])["error"] == "stale"
    assert call("send", q, text="其他内容")["error"] == "stale"
    with pytest.raises(ValidationError):
        call("sync", q, offset=2, turns=[user("重复")])
    with pytest.raises(ValidationError):
        call("record", q, offset=2, turns=[user("不能代答")], prepared=True)
    assert not coach.calls
    paused = call("send", q, text="/pause")
    assert call("record", q, offset=2, turns=[user("迟到")])["error"] == "stale"
    assert paused["guidance"]["journal"]["offset"] == 2
    assert call("resume")["guidance"]["journal"]["offset"] == 2


def test_journal_switch_pause_return_and_replay_after_end(convo):
    call, q, coach, fs = convo
    call("record", q, offset=0, turns=[user("第一个问题")])
    other = call("send", q, text="/goto Q02")
    assert other["guidance"]["journal"]["offset"] == 0
    call("record", other, offset=0, turns=[user("第二个问题")])
    back = call("send", other, text="/goto Q01")
    assert back["guidance"]["journal"]["offset"] == 1
    call("record", back, offset=1, turns=[assistant("回来接着聊")])
    assert not coach.calls
    result = call("sync", back, offset=2)
    assert fs.read("questions/Q01/R01/cognition.md") == "第一个问题"
    assert result["guidance"]["journal"]["offset"] == 1
    assert call("send", result, text="/end")["next"] == "stop"
    page = call("replay", limit=2)
    assert [e["synced"] for e in page["entries"]] == [True, False]
    last = call("replay", start=page["next_start"], limit=2)
    assert last["entries"][0]["turns"] == [assistant("回来接着聊")]
    assert last["next_start"] is None
    assert len(call("replay", topic="Q01")["entries"]) == 2


def test_journal_sync_interruption_and_legacy_replay(convo):
    call, q, coach, fs = convo
    before = call("sync", q, turns=[assistant("旧版同步")])
    call("record", before, offset=0, turns=[user("单例无法证明整体改善")])
    coach.fail = True
    assert call("sync", before, offset=1)["error"] == "interrupted"
    assert call("record", before, offset=1, turns=[user("迟到")])["error"] == "stale"
    assert [e["synced"] for e in call("replay")["entries"]] == [True, False]
    result = call("resume")
    assert result["current"] == "Q02"
    assert [e["synced"] for e in call("replay")["entries"]] == [True, True]
    assert fs.last_event()["deck"]["Q01"]["history"] == ["questions/Q01/R01"]
    assert call("resume") == result


def test_replay_is_read_only_and_preserves_rechecks_on_the_right_page(convo):
    call, q, coach, fs = convo
    call("record", q, offset=0, turns=[assistant("说说你的想法")])
    call("record", q, offset=1, turns=[user("有外部研究")])
    r = call("sync", q, offset=2)
    call("send", r, text="/review Q01 新增研究证据", sources=[PUBLIC])
    before = fs.last_event()
    coach.calls.clear()
    assert "reviews" not in call("replay", topic="Q01", limit=1)["entries"][0]
    last = call("replay", topic="Q01", start=1, limit=1)["entries"][0]
    original, recheck = last["reviews"]
    assert not original["recheck"] and original["findings"][0]["verdict"] == "unresolved"
    assert recheck["recheck"] and recheck["findings"][0]["verdict"] == "supported"
    assert recheck["findings"][0]["evidence"][0]["location"] == PUBLIC["url"]
    assert fs.last_event() == before and not coach.calls


def test_pending_scope_and_long_discussion(convo):
    call, q, _, fs = convo
    for i in range(8):
        call("record", q, offset=i, turns=[user(f"问题 {i}")])
    journal = call("resume")["guidance"]["journal"]
    assert journal["offset"] == 8 and journal["more"] and len(journal["entries"]) == 6
    replanned = call("send", q, text="/goal 改变目标")
    updated = call("send", replanned, text="/start")
    assert updated["guidance"]["journal"]["offset"] == 0
    call("record", updated, offset=0, turns=[user("新目标回答")])
    call("sync", updated, offset=1)
    entries = call("replay")["entries"]
    assert [e["synced"] for e in entries] == [False] * 8 + [True]
    assert fs.read("questions/Q01/R01/cognition.md") == "新目标回答"


def test_frontend_objection_does_not_count_as_a_new_reply(convo):
    call, q, _, fs = convo
    result = call("sync", q, turns=[user("假设跑一百次")])
    assert fs.last_event()["deck"]["Q01"]["stalls"] == 1
    review = call("send", result, text="/review Q01 这只是一个假设")
    assert review["guidance"]["review"]["decision"] == "ask_again"
    assert review["guidance"]["suggestion"] == "discuss_gap"
    assert fs.last_event()["deck"]["Q01"]["stalls"] == 1
    assert call("resume") == review
