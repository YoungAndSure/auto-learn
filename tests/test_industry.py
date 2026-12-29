import pytest
from pydantic import ValidationError
from test_loop import Coach

from auto_learn import runtime
from auto_learn.chat import dispatch
from auto_learn.industry import Brief, Publication
from auto_learn.storage import Files

PAPER = {
    "kind": "paper",
    "url": "https://example.org/paper",
    "title": "模型评测方法",
    "publisher": "甲",
    "published": "2025",
    "excerpt": "评测需要记录样本并控制变量。",
}
POST = {
    "kind": "discussion",
    "url": "https://example.org/post",
    "title": "社区讨论",
    "publisher": "乙",
    "excerpt": "评测集是否应频繁更新？",
}


class ResearchCoach(Coach):
    fake_ref = False
    fake_quote = False

    def __init__(self):
        self.calls = []

    def ask(self, stage, schema, instruction, payload, validate=None):
        self.calls.append((stage, payload))
        if stage == "industry_queries":
            assert "seed" not in payload and "goal" not in payload
            result = {"queries": ["评测 实践", "model evaluation"]}
        elif stage == "industry_concerns":
            result = {
                "items": [
                    {
                        "question": d["title"] + "？",
                        "keywords": ["评测", "样本"],
                        "reason": "影响判断",
                        "evidence": ["W123" if self.fake_ref else k],
                    }
                    for k, d in payload.items()
                ]
            }
        elif stage == "industry_match":
            result = {
                "items": [
                    {
                        "index": i + 1,
                        "coverage": "partial" if i == 0 else "unseen",
                        "relevant": True,
                        "boundary": "仅样本",
                        "prompt": c["question"],
                        "citations": [
                            {"source": "S00001", "excerpt": "杜撰" if self.fake_quote else "样本"}
                        ]
                        if not i
                        else [],
                    }
                    for i, c in enumerate(payload["concerns"])
                ]
            }
        elif stage == "plan":
            result = super().ask(stage, schema, instruction, payload)
            if "I1" in payload["candidates"]:
                pos = 2 if payload["candidates"]["I1"]["discussion"] else 0
                result["questions"][pos]["origins"].append("I1")
        else:
            return super().ask(stage, schema, instruction, payload, validate)
        out = schema.model_validate(result).model_dump()
        if validate:
            validate(out)
        return out


@pytest.fixture
def survey(tmp_path, monkeypatch):
    agent = ResearchCoach()
    monkeypatch.setattr(runtime, "Model", lambda *_: agent)

    def request(op, r=None, **data):
        if r:
            data["session"] = r["session"]
            if op != "resume":
                data["ticket"] = r["ticket"]
        return dispatch(dict(op=op, **data), tmp_path)

    return request, agent


def test_survey_roundtrip_and_replan(tmp_path, survey):
    call, agent = survey
    r = call("start", article="评测样本", seed="我的私人猜想", goal="比较")
    assert r["next"] == "search_industry" and "私人" not in str(r)
    fs = Files(tmp_path / r["session"])
    (fs.root / "runtime/checkpoints.sqlite").rename(fs.root / "backup.sqlite")
    assert call("resume", r) == r
    assert call("send", r, text="开始")["error"] == "invalid"
    p = call(
        "survey",
        r,
        sources=[
            PAPER,
            dict(PAPER, url=PAPER["url"] + "#more"),
            dict(PAPER, url="https://mirror.org/"),
            POST,
        ],
        gaps=["X 无法访问"],
    )
    assert p["phase"] == "plan" and {"A1", "I1"} <= set(p["guidance"]["topics"][0]["origins"])
    assert any(
        row["coverage"] == "unseen" and not row["candidate"] and row["discussion"]
        for row in p["guidance"]["industry"]
    )
    assert call("survey", r, sources=[PAPER])["error"] == "stale"
    assert call("survey", p, sources=[PAPER])["error"] == "invalid"
    assert len(fs.read("sources/S01/v1/industry/sources.json")["docs"]) == 2
    assert len(fs.read("plans/v1/candidates/industry.json")) == 1
    detail = call("send", p, text="业界调研")
    assert (
        PAPER["url"] in detail["guidance"]["research_details"]
        and "X 无法访问" in detail["guidance"]["research_details"]
    )
    assert "「样本」" in detail["guidance"]["research_details"]
    q = call("send", detail, text="开始")
    q = call("send", q, text="对")
    p = call("send", q, text="修改目标为理解原因")
    assert p["phase"] == "plan"
    assert [stage for stage, _ in agent.calls].count("industry_concerns") == 1
    learner = [data for stage, data in agent.calls if stage == "learner"]
    assert learner[0]["seed"] == "我的私人猜想"
    assert learner[-1]["progress"][0]["latest"] == "我的私人猜想"
    assert learner[-1]["progress"][1]["latest"] == "对"
    assert learner[-1]["progress"][0]["confirmed"]
    assert call("send", p, text="重新阅读材料")["next"] == "search_industry"


def test_discussion_optional_and_unavailable(survey):
    call, _ = survey
    req = call("start", article="评测样本")
    with pytest.raises(ValidationError):
        call("survey", req, sources=[])
    response = call("survey", req, sources=[POST])
    assert any(q["optional"] and "I1" in q["origins"] for q in response["guidance"]["topics"])
    req = call("start", article="评测样本")
    p = call("survey", req, sources=[], gaps=["检索不可用"])
    assert p["phase"] == "plan" and "检索不可用" in p["guidance"]["gaps"]
    assert not p["guidance"]["industry"]


@pytest.mark.parametrize("fault", ["fake_ref", "fake_quote"])
def test_bad_evidence_fails_closed_then_resumes(survey, fault):
    call, agent = survey
    r = call("start", article="评测样本")
    setattr(agent, fault, True)
    assert call("survey", r, sources=[PAPER])["error"] == "interrupted"
    setattr(agent, fault, False)
    assert call("resume", r)["phase"] == "plan"


def test_partial_and_private_scope(survey):
    call, agent = survey
    r = call("start", source="https://example.org/a")
    r = call("supply", r, article="评测样本", completeness="partial")
    p = call("send", r, text="继续分析")
    assert p["phase"] == "plan" and p["guidance"]["limited"]
    assert call("start", article="评测样本", industry=False)["phase"] == "plan"
    assert not any(stage == "industry_queries" for stage, _ in agent.calls)
    with pytest.raises(ValidationError):
        Brief(queries=["/private/a"])
    with pytest.raises(ValidationError):
        Publication(**{**PAPER, "url": "file:///local"})


def test_remote_material_then_industry(survey):
    call, _ = survey
    r = call("start", source="https://example.org/post")
    r = call("supply", r, article="评测样本" * 30, completeness="complete")
    assert r["next"] == "search_industry"
    p = call("survey", r, sources=[POST])
    assert not p["guidance"]["industry"]
