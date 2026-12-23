"""Deterministic model, real graphs, interrupts, files and SQLite."""

import sqlite3

import pytest

from auto_learn.runtime import create, run
from auto_learn.storage import digest


class Coach:
    fail = False

    def ask(self, stage, schema, instruction, payload, validate=None):
        if stage == "read":
            result = {"summary": "试茶", "questions": ["控制变量"], "anchors": ["水温"]}
        elif stage == "map":
            result = {"overview": "茶", "lines": [{"topic": "温度", "sources": ["S00001"]}]}
        elif stage in ("author", "learner", "research"):
            result = {
                "items": [
                    {
                        "prompt": "原因？",
                        "reason": stage,
                        "sources": ["S00001"],
                        "explicit": True,
                        "excerpt": "没有的文字",
                    }
                ]
            }
        elif stage == "plan":
            origins = [k for k in payload["candidates"] if k.startswith("U")]
            result = {
                "goal": "会比较",
                "questions": [
                    {
                        "prompt": "原因？",
                        "why": "主线",
                        "origins": ["A1", *origins],
                        "criteria": ["能解释"],
                    },
                    {
                        "prompt": "如何验证？",
                        "why": "应用",
                        "origins": ["L1"],
                        "criteria": ["会验证"],
                        "requires": [1],
                    },
                    {
                        "prompt": "还有什么？",
                        "why": "补充",
                        "origins": ["R1"],
                        "criteria": ["能拓展"],
                        "optional": True,
                    },
                ],
                "seed_question": 1,
            }
        elif stage == "claims":
            result = {
                "claims": [
                    {
                        "quote": payload["answer"],
                        "meaning": "观点",
                        "change": "新",
                        "check": "原文",
                        "key": True,
                        "external": payload["answer"] == "外部",
                    }
                ],
                "terms": ["水温"],
            }
        elif stage == "judge":
            if self.fail:
                self.fail = False
                raise RuntimeError("simulate outage")
            answer = payload["claims"][0]["quote"]
            good = answer not in ("错", "卡住") and not payload["objection"]
            result = {
                "findings": [
                    {
                        "index": 1,
                        "verdict": "supported" if good else "contradicted",
                        "reason": "对照",
                        "citations": [{"source": "S00001", "excerpt": "水温"}],
                    }
                ]
            }
        elif stage == "assess":
            quote = payload["answer"]
            ok = payload["findings"][0]["verdict"] == "supported"
            targets = ["Q01", "Q02"] if quote == "全对" else [payload["active"]]
            result = {
                "feedback": "反馈",
                "followup": "再试？",
                "prerequisite": "先懂什么？" if quote == "卡住" else "",
                "marks": [
                    {
                        "question": q,
                        "criterion": 1,
                        "status": "met" if ok else "disputed",
                        "quote": "假话" if quote == "伪造" else quote,
                        "finding": 1,
                    }
                    for q in targets
                ],
            }
        elif stage in ("hint", "explain"):
            result = {"text": "提示"}
        else:
            raise AssertionError(stage)
        out = schema.model_validate(result).model_dump()
        if validate:
            validate(out)
        return out


@pytest.fixture
def lesson(tmp_path):
    data = tmp_path / "tea.md"
    data.write_text("试茶水温")
    config = {
        "id": "tea",
        "source": str(data),
        "goal": "",
        "questions": ["原因？"],
        "seed": "",
        "context": "",
        "web": False,
        "references": [],
        "direct": False,
    }
    return create(tmp_path / "state", config)


def say(fs, text):
    return run(fs, text, fs.last_event()["ticket"], Coach())


def start(fs):
    preview = run(fs, model=Coach())
    assert preview["phase"] == "plan"
    assert not fs.read("plans/v1/candidates/author.json")[0]["explicit"]
    assert "U1" in preview["deck"]["Q01"]["origins"]
    return say(fs, "开始")


def test_roundtrip(lesson):
    s = start(lesson)
    assert run(lesson, model=Coach())["ticket"] == s["ticket"]
    first = say(lesson, "错")
    assert "再试" in first["prompt"] and first["result"] == "ask_again"
    assert run(lesson, "错", s["ticket"], Coach())["ticket"] == first["ticket"]
    with pytest.raises(ValueError, match="过期"):
        run(lesson, "另一回答", s["ticket"], Coach())
    final = say(lesson, "全对")
    assert final["phase"] == "done" and "目标已达成" in final["prompt"]
    assert lesson.read("questions/Q01/R01/cognition.md") == "错"
    assert lesson.read("questions/Q01/R02/cognition.md") == "全对"
    assert not lesson.exists("questions/Q02/R01/commit.json")
    assert "全对" in lesson.read("questions/Q02/conclusion.md")
    with sqlite3.connect(lesson.root / "runtime/checkpoints.sqlite") as db:
        assert (
            db.execute("select count(*) from checkpoints where thread_id='tea'").fetchone()[0] > 10
        )


def test_failure_after_submission(lesson):
    s = start(lesson)
    model = Coach()
    model.fail = True
    with pytest.raises(RuntimeError, match="outage"):
        run(lesson, "错", s["ticket"], model)
    s = run(lesson, model=model)
    assert s["deck"]["Q01"]["history"] == ["questions/Q01/R01"]
    assert s["result"] == "ask_again"


def test_recover_database(lesson):
    s = start(lesson)
    key = "runtime/inbox/" + digest(s["ticket"]) + ".json"
    lesson.write(key, {"ticket": s["ticket"], "text": "全对", "submission_id": "testing"})
    (lesson.root / "runtime/checkpoints.sqlite").write_bytes(b"not a database" * 40)
    s = run(lesson, model=Coach())
    assert s["phase"] == "done"
    assert list((lesson.root / "runtime").glob("damaged-*"))


def test_hints_skip_reopen(lesson):
    start(lesson)
    s = say(lesson, "/hint")
    assert s["deck"]["Q01"]["history"] == []
    s = say(lesson, "/skip")
    assert "部分完成" in s["prompt"]
    assert say(lesson, "Q01")["current"] == "Q01"
    assert say(lesson, "对")["current"] == "Q02"
    assert say(lesson, "/defer")["deck"]["Q02"]["status"] == "deferred"
    assert say(lesson, "/end")["action"] == "end"


def test_no_evidence(lesson):
    start(lesson)
    s = say(lesson, "外部")
    assert s["result"] == "defer_evidence"
    assert s["deck"]["Q01"]["status"] == "unresolved"
    assert "部分完成" in s["prompt"]


def test_prerequisite(lesson):
    start(lesson)
    say(lesson, "卡住")
    s = say(lesson, "卡住")
    assert s["current"] == "Q04"
    assert say(lesson, "前置懂了")["current"] == "Q01"


def test_review_invalidates_shared_answer(lesson):
    start(lesson)
    say(lesson, "全对")
    s = say(lesson, "/review Q01 没有依据")
    assert s["deck"]["Q02"]["status"] == "ready"
    assert s["deck"]["Q01"]["status"] == "ready"
    assert len(s["deck"]["Q01"]["history"]) == 1


def test_replan(lesson):
    start(lesson)
    say(lesson, "对")
    s = say(lesson, "/goal 改目标")
    assert s["version"] == 2 and s["deck"]["Q01"]["status"] == "converged"
    assert s["goal"] == "改目标"
    assert say(lesson, "/ask 新问题")["version"] == 3
    assert lesson.exists("plans/v1/coverage.md")
    assert "新问题" in lesson.read("plans/v3/coverage.md")


def test_seed(lesson):
    config = lesson.read("session.json")
    lesson.write("session.json", {**config, "seed": "全对", "direct": True})
    assert run(lesson, model=Coach())["phase"] == "done"


def test_no_invented_quote(lesson):
    start(lesson)
    assert say(lesson, "伪造")["result"] != "converge"


def test_refresh_keeps_unaffected_marks(lesson):
    from pathlib import Path

    start(lesson)
    say(lesson, "对")
    s = say(lesson, "/refresh")
    assert s["deck"]["Q01"]["status"] == "converged"
    Path(lesson.read("session.json")["source"]).write_text("水温已修改")
    s = say(lesson, "/refresh")
    assert s["deck"]["Q01"]["status"] == "ready"
    assert "需复核" in lesson.read("plans/v3/changes.md")
    assert lesson.read("sources/S01/v1/units/S00001.txt") == "试茶水温"


def test_after_commit_before_publish(lesson, monkeypatch):
    from auto_learn.session import Session

    start(lesson)
    with monkeypatch.context() as ctx:

        def fail(*args):
            raise RuntimeError("crash")

        ctx.setattr(Session, "select_next", fail)
        with pytest.raises(RuntimeError, match="crash"):
            say(lesson, "全对")
    commit = lesson.root / "questions/Q01/R01/commit.json"
    before = commit.stat().st_mtime_ns
    (lesson.root / "runtime/checkpoints.sqlite").rename(lesson.root / "old.sqlite")
    s = run(lesson, model=object())
    assert s["phase"] == "done" and commit.stat().st_mtime_ns == before


def test_input_lock_and_preview(lesson):
    with lesson.lock(), pytest.raises(ValueError, match="进程"):
        run(lesson, model=Coach())
    start(lesson)
    assert "能解释" in say(lesson, "/why")["prompt"]
    assert say(lesson, "/explain")["deck"]["Q01"]["history"] == []


def test_first_round_converges(lesson):
    start(lesson)
    state = say(lesson, "全对")
    assert state["phase"] == "done"
    assert state["deck"]["Q03"]["optional"]
    assert "还有什么" in lesson.read("backlog.md")


def test_end_after_convergence_keeps_outcome(lesson):
    start(lesson)
    say(lesson, "全对")
    assert say(lesson, "/end")["action"] == "end"
    assert lesson.read("summary.md").startswith("# 目标已达成")
