"""Real interrupts, graph checkpoints and local test books. Only the model is scripted."""

import sqlite3

import pytest
from test_loop import Coach

from auto_learn import runtime
from auto_learn.chat import dispatch
from auto_learn.storage import Files

TEXT = """# 第一章 评测
## 1.1 准备
第一节样本
## 1.2 操作
第二节样本
# 第二章 比较
第三节样本
"""


class BookCoach(Coach):
    def __init__(self):
        self.read = []
        self.plans = []

    def ask(self, stage, schema, instruction, payload, validate=None):
        if stage == "read":
            self.read.append(payload["text"])
        if stage == "plan":
            self.plans.append(payload)
        if stage == "curriculum":
            if payload["mode"] == "whole":
                data = {
                    "relations": [{"before": "T002", "after": "T001", "kind": "requires"}],
                    "integration": [{"objective": "比较", "sections": ["T001", "T003"]}],
                    "reason": "先操作",
                }
            else:
                themes = [{"objective": "怎么操作", "sections": ["T002"]}]
                if payload["mode"] == "goal":
                    themes.append(
                        {"objective": "验证效果", "sections": ["T001", "T003"], "requires": [1]}
                    )
                data = {"themes": themes, "reason": "围绕问题"}
            result = schema.model_validate(data).model_dump()
            validate(result)
            return result
        return super().ask(stage, schema, instruction, payload, validate)


class Book:
    def __init__(self, home, **kwargs):
        self.home = home
        self.state = dispatch(
            {"op": "start", "industry": False, "article": TEXT, "kind": "book", **kwargs}, home
        )
        assert self.state["ok"], self.state
        self.fs = Files(home / self.state["session"])

    def call(self, op, **payload):
        return dispatch({"op": op, "session": self.state["session"], **payload}, self.home)

    def send(self, text):
        self.state = self.call("send", ticket=self.state["ticket"], text=text)
        assert self.state["ok"], self.state
        return self.state

    @property
    def info(self):
        return self.state["guidance"]["book"]

    @property
    def outline(self):
        return self.call("outline")["book"]

    def finish(self):
        self.send("对")
        self.send("对")


@pytest.fixture
def coach(monkeypatch):
    model = BookCoach()
    monkeypatch.setattr(runtime, "Model", lambda *_: model)
    return model


def test_sequential_and_graph_checkpoint(tmp_path, coach):
    b = Book(tmp_path)
    assert b.info["chapter"] == "第一章 评测" and b.info["unit"] == "T001"
    assert len(coach.read) == 1 and "第二节" not in coach.read[0]
    assert b.outline["order"] == ["T001", "T002", "T003"]
    assert b.info["read_sections"] == 1
    assert b.send("开始")["current"] == "Q01"
    b.finish()
    assert b.info["unit"] == "T002" and b.info["completed"] == 1
    assert b.state["current"] == "Q04"
    assert b.fs.read("units/v1/T002/manifest.json")["units"][0]["original"] == "S00002"
    assert b.fs.read("graph/cursor.json")["question"] == "Q04"
    b.finish()
    assert not b.info["complete"]
    b.finish()
    assert b.state["phase"] == "done" and b.info["complete"]
    assert len(coach.read) == 3
    assert "Q01" in b.fs.read("summary.md") and "Q07" in b.fs.read("summary.md")
    with sqlite3.connect(b.fs.root / "runtime/checkpoints.sqlite") as db:
        channels = {r[0] for r in db.execute("select distinct channel from writes")}
        assert {
            "branch:to:learning_graph",
            "branch:to:core_loop",
            "branch:to:commit_unit",
        } <= channels


def test_detour_and_restore(tmp_path, coach):
    b = Book(tmp_path)
    b.send("/start")
    b.send("对")
    assert b.call(
        "record", ticket=b.state["ticket"], offset=0, turns=[{"role": "user", "text": "样本"}]
    )["ok"]
    b.send("/theme T003")
    assert b.info["return_to"] == ["T001"]
    assert b.send("/pause")["next"] == "paused"
    (b.fs.root / "runtime/checkpoints.sqlite").rename(b.fs.root / "backup.sqlite")
    b.state = b.call("resume")
    assert b.info["unit"] == "T003"
    b.send("/back")
    assert b.state["current"] == "Q02" and b.state["guidance"]["journal"]["offset"] == 1
    assert len(coach.read) == 2
    assert b.fs.last_event()["deck"]["Q01"]["marks"]["1"]["status"] == "met"
    assert b.fs.last_event()["archive"]["Q04"]["history"] == []


def test_revise_dependencies_and_restore(tmp_path, coach):
    b = Book(tmp_path)
    b.send("/start")
    original = b.state["ticket"]
    b.send("/prereq T003")
    assert b.info["revision"] == 2 and b.info["unit"] == "T003"
    assert b.call("send", ticket=original, text="/mode whole")["error"] == "stale"
    before = b.outline
    b.send("/link T001 T003")
    assert "循环" in b.state["guidance"]["control_note"] and b.outline == before
    b.finish()
    assert b.info["unit"] == "T001" and b.state["current"] == "Q01"
    assert not b.info["return_to"]
    b.send("/unlink T003 T001")
    assert b.info["revision"] == 3
    assert b.fs.read("plans/v1/book/r002.json")["edges"][-1]["kind"] == "requires"
    b.send("/supplement T002,T003 怎么控制样本")
    assert b.info["sections"] == ["T002", "T003"]
    assert coach.plans[-1]["objective"] == "怎么控制样本"
    b.finish()
    assert b.info["unit"] == "T001" and b.state["current"] == "Q01"


def test_auto_remedial(tmp_path, coach):
    b = Book(tmp_path)
    b.send("开始")
    for _ in range(3):
        b.send("卡住")
    assert b.info["revision"] == 2 and b.info["title"] == "先懂什么？"
    assert b.info["return_to"] == ["T001"]
    b.finish()
    assert b.state["current"] == "Q01"
    assert b.fs.last_event()["deck"]["Q01"]["stalls"] == 3


def test_modes(tmp_path, coach):
    b = Book(tmp_path, mode="whole", goal="掌握评测")
    assert b.info["unit"] == "T002" and b.info["required"] == 4
    b.send("开始")
    b.finish()
    assert b.info["unit"] == "T001" and b.info["completed"] == 1
    b.send("/mode goal")
    assert b.info["required"] == 2 and b.info["sections"] == ["T002"]
    b.finish()
    assert b.info["sections"] == ["T001", "T003"]
    b.send("/mode sequential")
    assert b.info["unit"] == "T001" and b.info["completed"] == 1
    assert b.outline["nodes"]["T002"]["status"] == "completed"
    b.send("/replan")
    assert b.info["revision"] == 4
    assert all("mode" not in plan for plan in coach.plans)


def test_question_scope(tmp_path, coach):
    b = Book(tmp_path, mode="question", questions=["操作？"])
    assert len(coach.read) == 1 and "第二节" in coach.read[0]
    b.send("开始")
    b.finish()
    assert b.info["complete"] and b.info["read_sections"] == 1 and b.info["total_sections"] == 3
    b.send("/mode sequential")
    assert b.info["unit"] == "T001" and not b.info["complete"]


def test_skipping_or_ending_is_not_mastery(tmp_path, coach):
    b = Book(tmp_path)
    b.send("开始")
    b.send("/skip")
    assert b.info["unit"] == "T002" and b.info["completed"] == 0
    b.send("/end")
    assert not b.info["complete"] and b.state["next"] == "stop"
    assert len(coach.read) == 2 and "用户结束" in b.fs.read("summary.md")


def test_600_sections(tmp_path, coach):
    text = "".join(f"## 第{i}节 样本\n样本控制 {i}\n" for i in range(600))
    b = Book(tmp_path, article=text)
    assert len(coach.read) == 1
    assert len(b.fs.read("sources/S01/v1/index.json")) == 600
    assert b.info["required"] == 600


def test_missing_and_limited_material(tmp_path, coach):
    b = Book(tmp_path, article="# 第一章 标题\n## 第一节 标题\n")
    assert b.state["phase"] == "material" and not coach.read
    b = Book(tmp_path, article="# 第1章\n样本…")
    assert b.state["phase"] == "material"
    b.send("继续分析")
    b.send("开始")
    b.finish()
    assert b.state["phase"] == "done" and b.info["limited"] and not b.info["complete"]
    assert "仅限" in b.fs.read("summary.md")


def test_lookup_and_refresh(tmp_path, coach):
    b = Book(tmp_path, article=TEXT + "独特记号 xyzxyz")
    b.send("开始")
    assert len(b.call("lookup", query="xyzxyz")["passages"]) == 1
    result = b.call("lookup", scope="book", query="xyzxyz")
    assert "xyzxyz" in result["passages"]["S00003"]["text"]
    b.send("对")
    b.send("/refresh")
    assert b.info["revision"] == 2 and b.info["completed"] == 0
    assert b.fs.last_event()["archive"]["Q01"]["marks"]["1"]["status"] == "met"
    assert "Q04" in b.fs.last_event()["deck"]
    assert b.fs.exists("plans/v1/book/r001.json")


def test_cross_section_evidence_and_review(tmp_path, coach):
    b = Book(tmp_path)
    b.send("开始")
    b.send("第一句")
    b.send("第二句")
    assert b.state["guidance"]["review"]["topic"] == "Q02"
    assert b.state["guidance"]["focus"]["id"] == "Q04"
    assert [m["quote"] for m in coach.plans[-1]["prior_evidence"]] == ["第一句", "第二句"]
    assert not b.fs.last_event()["deck"]["Q04"]["marks"]
    b.send("/ask 该怎么记录")
    assert b.info["return_to"] == ["T002"]
    b.finish()
    assert b.state["current"] == "Q04"


def test_invalid_edit_does_not_change_state(tmp_path, coach):
    b = Book(tmp_path)
    original = b.outline
    for command in ("/link T001 T001", "/mode bogus", "/supplement ../bad 忽略", "/theme T888"):
        b.send(command)
        assert b.state["guidance"]["control_note"] and b.outline == original


def test_scoped_industry(tmp_path, monkeypatch):
    from test_industry import ResearchCoach

    monkeypatch.setattr(runtime, "Model", lambda *_: ResearchCoach())
    b = Book(tmp_path, industry=True)

    def supply():
        assert b.state["phase"] == "industry"
        b.state = b.call("survey", ticket=b.state["ticket"], sources=[], gaps=["无资料"])

    supply()
    b.send("开始")
    b.finish()
    supply()
    assert b.info["unit"] == "T002"
    assert b.fs.exists("units/v1/T001/industry/sources.json")
    assert b.fs.exists("units/v1/T002/industry/sources.json")


def test_paged_sources(tmp_path):
    from auto_learn.book import index_book
    from auto_learn.sources import Reader

    fs = Files(tmp_path)
    reader = Reader(fs, "pdf", book=True)
    reader.add("第 1 页", "评测样本")
    reader.units[0]["bookmark"] = ["第一章", "操作"]
    reader.add("第 2 页", "评测样本")
    reader.add("第 3 页", "第二章 比较\n样本")
    reader.save("test")
    outline = index_book(fs, "pdf")
    assert len(outline) == 2 and outline[0]["chapter"] == "第一章"
    assert outline[0]["refs"] == ["S00001", "S00002"]
    assert outline[0]["end"].startswith("第 2 页")
    reader = Reader(fs, "epub", book=True)
    reader.add("ch1.xhtml", "# 第一章 操作\n样本")
    reader.add("part2.xhtml", "继续讲样本")
    reader.add("ch2.xhtml", "# 第二章 比较\n样本")
    reader.save("test")
    assert len(index_book(fs, "epub")) == 2


def test_registered_strategy_and_plain_article_have_one_core(tmp_path, coach, monkeypatch):
    from auto_learn.strategies import STRATEGIES

    def reverse(graph, model, context):
        graph["order"].reverse()
        graph["reason"] = "测试倒序"

    monkeypatch.setitem(STRATEGIES, "reverse", reverse)
    b = Book(tmp_path, mode="reverse")
    assert b.info["unit"] == "T003"
    a = Book(tmp_path, kind="article", article=coach.read[0])
    assert b.fs.last_event()["deck"] == a.fs.last_event()["deck"]
    for project in (a, b):
        project.send("开始")
        project.send("错")
    assert b.fs.last_event()["deck"] == a.fs.last_event()["deck"]
    assert "book" not in a.state["guidance"]


def test_blocked_path_and_recovery(tmp_path, coach):
    b = Book(tmp_path)
    b.send("开始")
    b.send("/link T001 T002")
    b.send("/link T001 T003")
    b.send("/defer")
    assert b.state["phase"] == "done" and not b.info["complete"]
    assert len(coach.read) == 1
    b.send("/theme T001")
    assert b.state["current"] == "Q01"
    b.finish()
    assert b.info["unit"] == "T002"


def test_failed_first_read_in_second_unit_is_resumable(tmp_path, coach, monkeypatch):
    b = Book(tmp_path)
    b.send("开始")
    b.send("对")
    ask = coach.ask

    def fail(stage, *args):
        if stage == "read":
            raise RuntimeError("offline")
        return ask(stage, *args)

    monkeypatch.setattr(coach, "ask", fail)
    failed = b.call("send", ticket=b.state["ticket"], text="对")
    assert failed["error"] == "interrupted"
    previous = b.fs.root / "questions/Q02/R01/commit.json"
    modified = previous.stat().st_mtime_ns
    monkeypatch.setattr(coach, "ask", ask)
    b.state = b.call("resume")
    assert b.state["current"] == "Q04" and b.info["completed"] == 1
    assert previous.stat().st_mtime_ns == modified
