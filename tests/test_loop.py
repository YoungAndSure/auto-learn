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
        elif stage in ("author", "learner"):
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
                        "origins": ["L1"],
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
                        "quote": answer,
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
                "blocked_by_evidence": quote == "外部",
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
        elif stage == "teach":
            result = {
                "connection": "你把两杯茶的差别都归结为温度。" if payload["answer"] else "",
                "explanation": "时间也变了，不能单独归因于水温。"
                if payload["mode"] == "explain"
                else "还有一个变量，第二杯少泡了一分钟。",
                "citation": {"source": "S00001", "excerpt": "水温"},
                "followup": "如何验证两杯茶可以比较？"
                if payload["mode"] == "intro"
                else (
                    "这回试着固定一个条件，应该选什么？"
                    if payload["previous"].get("mode") == "guide"
                    else "如果再试一次，应固定哪个条件？"
                ),
            }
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
    explained = say(lesson, "卡住")
    assert explained["current"] == "Q01" and "不能单独归因" in explained["prompt"]
    s = say(lesson, "卡住")
    assert s["current"] == "Q04"
    assert say(lesson, "前置懂了")["current"] == "Q01"


def test_review_invalidates_shared_answer(lesson):
    start(lesson)
    say(lesson, "全对")
    s = say(lesson, "/review Q01 没有依据")
    assert s["deck"]["Q02"]["status"] == "ready"
    assert s["deck"]["Q01"]["status"] == "ready"
    assert s["deck"]["Q01"]["stalls"] == 0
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


class Tutor(Coach):
    def __init__(self):
        self.calls = []

    def ask(self, stage, schema, instruction, payload, validate=None):
        self.calls.append((stage, payload))
        if stage == "claims" and "还没读" in payload["answer"]:
            return schema(request="explain", claims=[], terms=[]).model_dump()
        out = super().ask(stage, schema, instruction, payload, validate)
        if stage == "claims" and payload["answer"] == "错":
            out["request"] = "explain"
        return out


def test_natural_help_is_not_an_attempt(lesson):
    s = start(lesson)
    tutor = Tutor()
    request = "我还没读这篇文章，作者想说的是什么？"
    s = run(lesson, request, s["ticket"], tutor)
    assert [stage for stage, _ in tutor.calls] == ["claims", "teach"]
    q = s["deck"]["Q01"]
    assert q["history"] == [] and not q["marks"] and q["stalls"] == 0
    assert "复述" in s["prompt"] and "不能单独归因" in s["prompt"]
    assert "原因？" not in s["prompt"] and "「水温」" in s["prompt"]
    assert not lesson.exists("questions/Q01/R01/cognition.md")
    assert lesson.read("questions/Q01/help-000002/request.md") == request
    recovered = run(lesson, model=object())
    assert recovered["prompt"] == s["prompt"]
    next_state = run(lesson, "对", s["ticket"], tutor)
    assert tutor.calls[2][1]["last_teaching"]["mode"] == "explain"
    assert next_state["current"] == "Q02"
    assert lesson.read("questions/Q01/R01/cognition.md") == "对"


def test_give_information_before_question_and_escalate(lesson):
    start(lesson)
    first = say(lesson, "错")
    assert "少泡了一分钟" in first["prompt"] and "「水温」" in first["prompt"]
    assert first["prompt"].count("？") == 1 and "原因？" not in first["prompt"]
    assert "再试" not in first["message"]
    second = say(lesson, "错")
    assert second["result"] == "change_strategy" and "复述" in second["prompt"]
    assert "不能单独归因" in second["prompt"] and "再试" not in second["prompt"]
    assert second["deck"]["Q01"]["status"] == "ready"
    assert lesson.read("questions/Q01/R02/teaching.json")["mode"] == "explain"
    assert say(lesson, "对")["current"] == "Q02"


def test_mixed_request_still_verifies_the_claim(lesson):
    s = start(lesson)
    tutor = Tutor()
    s = run(lesson, "错", s["ticket"], tutor)
    assert [stage for stage, _ in tutor.calls] == ["claims", "judge", "assess", "teach"]
    assert tutor.calls[-1][1]["mode"] == "explain"
    assert "复述" in s["prompt"] and len(s["deck"]["Q01"]["history"]) == 1


@pytest.mark.parametrize("request_text", ["我不知道", "你先讲", "直接告诉我答案", "/explain"])
def test_direct_help_and_stalled_legacy_question(lesson, request_text):
    start(lesson)
    s = say(lesson, request_text)
    assert s["deck"]["Q01"]["history"] == []
    assert "复述" in s["prompt"]
    # Older plans can be waiting at an unhelpful question after two stalls.
    say(lesson, "错")
    say(lesson, "错")
    s = say(lesson, "继续")
    assert "不能单独归因" in s["prompt"] and len(s["deck"]["Q01"]["history"]) == 2


@pytest.mark.parametrize("bad", ["fake", "read", "repeat"])
def test_bad_teaching_rejected_and_recovered(lesson, bad):
    class Broken(Coach):
        def ask(self, stage, schema, instruction, payload, validate=None):
            if stage == "teach":
                result = super().ask(stage, schema, instruction, payload)
                if bad == "fake":
                    result["citation"]["excerpt"] = "没有的句子"
                elif bad == "read":
                    result["followup"] = "阅读文章后，请概括主旨。"
                else:
                    result["followup"] = payload["question"]["prompt"]
                validate(result)
            return super().ask(stage, schema, instruction, payload, validate)

    s = start(lesson)
    with pytest.raises(ValueError):
        run(lesson, "错", s["ticket"], Broken())
    s = run(lesson, model=Coach())
    assert s["deck"]["Q01"]["history"] == ["questions/Q01/R01"]
    assert "少泡了一分钟" in s["prompt"]


def test_initial_teaching_and_verified_progress(lesson):
    s = start(lesson)
    q = s["deck"]["Q01"]
    assert q["teaching"]["mode"] == "intro"
    assert "少泡了一分钟" in s["prompt"] and q["history"] == [] and q["marks"] == {}
    assert s["prompt"].count("？") == 1
    profile = lesson.read("understanding.json")["questions"]["Q01"]
    assert profile["lessons"] and not profile["verified"] and profile["pending"] == ["能解释"]
    assert run(lesson, model=object())["prompt"] == s["prompt"]
    s = say(lesson, "对")
    assert s["current"] == "Q02" and "本题已收敛" in s["prompt"]
    assert s["deck"]["Q02"]["teaching"]["mode"] == "intro"
    assert not s["deck"]["Q02"]["history"]
    profile = lesson.read("understanding.json")["questions"]["Q01"]
    assert profile["verified"][0]["quote"] == "对" and not profile["pending"]


class Challenge(Coach):
    resolve = True
    conflict = False

    def __init__(self):
        self.checks = []

    def ask(self, stage, schema, instruction, payload, validate=None):
        if stage == "judge":
            self.checks.append(payload)
            assert "marks" not in payload["question"]
            assert payload["claims"][0]["quote"] == payload["answer"]
            if self.resolve and payload["dispute"]:
                return schema(
                    findings=[
                        {
                            "index": 1,
                            "quote": payload["answer"],
                            "verdict": "supported",
                            "reason": "原判断忽略了用户修正",
                            "citations": [{"source": "S00001", "excerpt": "水温"}],
                        }
                    ]
                ).model_dump()
        out = super().ask(stage, schema, instruction, payload, validate)
        if stage == "teach" and payload["mode"] == "guide":
            out["objection"] = "要求逐字引用超出了目标"
        if stage == "assess" and self.conflict:
            out["marks"][0]["status"] = "met"
        return out


@pytest.mark.parametrize("resolve", [True, False])
def test_teacher_can_object_but_never_award_marks(lesson, resolve):
    s = start(lesson)
    agent = Challenge()
    agent.resolve = resolve
    s = run(lesson, "错", s["ticket"], agent)
    q = s["deck"]["Q01"]
    assert len(agent.checks) == 2
    assert "要求逐字引用" in agent.checks[1]["dispute"]
    assert q["history"] == ["questions/Q01/R01"] and q["stalls"] == int(not resolve)
    assert (q["status"] == "converged") == resolve
    assert s["current"] == ("Q02" if resolve else "Q01")
    assert lesson.exists("questions/Q01/R01/objection-teacher.json")
    assert lesson.read("questions/Q01/R01/recheck.json")["checks"][0]["verdict"] == "contradicted"
    assert "重新核查" in s["prompt"]
    if resolve:
        assert not lesson.exists("questions/Q01/R01/teaching.json")
    assert run(lesson, model=object())["ticket"] == s["ticket"]


@pytest.mark.parametrize("resolve", [True, False])
def test_inconsistent_marks_rechecked_once(lesson, resolve):
    s = start(lesson)
    agent = Challenge()
    agent.resolve = resolve
    agent.conflict = True
    s = run(lesson, "错", s["ticket"], agent)
    assert len(agent.checks) == 2
    assert "冲突" in agent.checks[1]["dispute"]
    assert s["deck"]["Q01"]["status"] == ("converged" if resolve else "unresolved")
    assert len(s["deck"]["Q01"]["history"]) == 1
    if not resolve:
        assert "待核查" in s["prompt"] and "复述" not in s["prompt"]


def test_judge_cannot_evaluate_last_turn_instead(lesson):
    class Stale(Coach):
        def ask(self, stage, schema, instruction, payload, validate=None):
            result = super().ask(stage, schema, instruction, payload, validate)
            if stage == "judge":
                result["findings"][0]["quote"] = "错"
                validate(result)
            return result

    start(lesson)
    s = say(lesson, "错")
    with pytest.raises(ValueError, match="本轮断言"):
        run(lesson, "对", s["ticket"], Stale())
    s = run(lesson, model=Coach())
    assert s["current"] == "Q02" and s["deck"]["Q01"]["status"] == "converged"


def test_repeated_reviews_cannot_escalate_or_add_attempts(lesson):
    start(lesson)
    first = say(lesson, "卡住")
    assert first["deck"]["Q01"]["stalls"] == 1
    for i in range(3):
        reviewed = say(lesson, f"/review Q01 请再核实 {i}")
        q = reviewed["deck"]["Q01"]
        assert q["history"] == ["questions/Q01/R01"] and len(q["reviews"]) == i + 1
        assert q["stalls"] == 1 and reviewed["result"] == "ask_again"
        assert not q["requires"]
    second = say(lesson, "卡住")
    assert second["deck"]["Q01"]["stalls"] == 2
    assert second["result"] == "change_strategy"
    again = say(lesson, "/review Q01 还是有异议")
    assert again["deck"]["Q01"]["stalls"] == 2 and again["current"] == "Q01"
    assert not again["deck"]["Q01"]["requires"]
