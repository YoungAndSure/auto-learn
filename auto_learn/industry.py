"""Discover public questions first, then check what this version of the material covers."""

import re
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from .contracts import Citation, Text
from .planning import plan, questions, source
from .research import web_documents
from .sources import split, terms
from .storage import digest

CHANNELS = [
    "官方文档、标准、发布记录和工程复盘",
    "论文与公开评测",
    "技术论坛、GitHub Issues、知乎和 X",
]
COVERAGE = {"answered": "有回答", "partial": "部分回答", "unseen": "未找到依据"}


class Brief(BaseModel):
    queries: list[Text] = Field(max_length=3)

    @field_validator("queries")
    @classmethod
    def public_terms(cls, values):
        for query in values:
            if not re.fullmatch(r"[\w +一-鿿-]{2,90}", query) or re.search(
                r"\w{32,}", query, re.ASCII
            ):
                raise ValueError("只允许简短、通用的公开主题词，用空格分隔")
        return list(dict.fromkeys(values))


class Publication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: HttpUrl
    title: Text = Field(max_length=180)
    publisher: Text = Field(max_length=100)
    published: str = Field(default="", max_length=40)
    kind: Literal["official", "paper", "practice", "discussion"]
    excerpt: Text = Field(min_length=6, max_length=500)

    @field_validator("url")
    @classmethod
    def https(cls, value):
        if value.scheme != "https" or value.username or value.password or value.port != 443:
            raise ValueError("需要 HTTPS 原文链接")
        return value


class Concern(BaseModel):
    question: Text
    reason: Text
    keywords: list[Text] = Field(min_length=1, max_length=6)
    evidence: list[Text] = Field(min_length=1, max_length=4)
    caveat: str = ""


class Concerns(BaseModel):
    items: list[Concern] = Field(max_length=4)


class Match(BaseModel):
    index: int
    coverage: Literal["answered", "partial", "unseen"]
    citations: list[Citation] = Field(max_length=2)
    prompt: Text
    relevant: bool
    boundary: Text


class Matches(BaseModel):
    items: list[Match]


def folder(s):
    return source(s) + "/industry"


def select_passages(fs, s, concerns):
    """Search all units, including implementation files omitted by the author's outline."""
    base = source(s)
    units = fs.read(base + "/manifest.json")["units"]
    index = fs.read(base + "/index.json")
    hits = {}
    for item in concerns:
        tokens = terms(" ".join([item["question"], *item["keywords"]]))
        ranked = sorted(units, key=lambda u: -len(tokens.intersection(index[u["id"]])))
        for unit in ranked[:2]:
            parts = split(fs.read(unit["ref"]), 1600)
            _, passage = max(parts, key=lambda pair: len(tokens & terms(pair[1])))
            entry = hits.setdefault(unit["id"], {"at": unit["at"], "passages": []})
            if passage not in entry["passages"]:
                entry["passages"].append(passage)
    return hits


def deduplicate(publications, origin):
    docs, urls, texts = {}, {origin.split("#")[0].rstrip("/")}, set()
    for pub in publications:
        url = pub["url"].split("#")[0].rstrip("/")
        text = "".join(pub["excerpt"].casefold().split())
        if url in urls or text in texts:
            continue
        urls.add(url)
        texts.add(text)
        docs["W" + digest(pub)[:12]] = pub
    return docs


class Industry:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def prepare(self, s):
        base = folder(s)
        if self.fs.exists(base + "/sources.json"):
            return {}
        enabled = (
            self.config.get("industry", False) if self.config.get("chat") else self.config["web"]
        )
        queries = []
        if enabled and not s.get("limited"):
            queries = self.ai.ask(
                "industry_queries",
                Brief,
                "从材料地图抽象出同类产品或研究领域。拟 2–3 组简短中英文公开检索词，探索同行要解决的"
                "重要难题、失败案例、衡量方法或实践分歧，至少一组超出作者的选题。按领域变化，不套固定模板。"
                "例如 Agent 可查评估可靠性、工作流编排、升级时效。只给通用概念，空格分隔，"
                "禁止项目名、人名、专有标识、原句、路径、代码、网址及私有信息。无法安全抽象时返回空数组。",
                self.fs.read(source(s) + "/map.json"),
            )["queries"]
        self.fs.write(base + "/brief.json", {"queries": queries, "channels": CHANNELS})
        if queries and self.config.get("chat"):
            return {"phase": "industry", "queries": queries, "message": "等待检索业界资料。"}
        return {"queries": queries}

    def collect(self, s):
        ref = folder(s) + "/sources.json"
        if self.fs.exists(ref):
            return {}
        docs, failures = {}, []
        queries = s.get("queries", [])
        if queries and self.config.get("chat"):
            survey = self.fs.read(s["submission"])["survey"]
            docs = deduplicate(survey["sources"], s.get("origin", ""))
            failures = survey["gaps"]
        elif queries:
            pages, failures = web_documents(self.fs, queries, [])
            for key, page in pages.items():
                url = page["location"].split()[0]
                docs[key] = {
                    "url": url,
                    "publisher": urlsplit(url).hostname,
                    "title": url,
                    "kind": "web",
                    "published": "",
                    "excerpt": page["text"],
                }
        else:
            failures = ["限定现有材料，未检索" if s.get("limited") else "未启用或无安全检索词"]
        self.fs.write(
            ref, {"docs": docs, "gaps": failures, "retrieved": datetime.now(UTC).isoformat()}
        )
        return {}

    def distill(self, s):
        base = folder(s)
        if self.fs.exists(base + "/concerns.json"):
            return {}
        docs = self.fs.read(base + "/sources.json")["docs"]

        def validate(out):
            for item in out["items"]:
                if not set(item["evidence"]) <= docs.keys():
                    raise ValueError("evidence 只能引用输入中的 W 编号")

        items = (
            self.ai.ask(
                "industry_concerns",
                Concerns,
                "独立归纳同行在解决的高层问题，按影响和证据质量排序，最多四个。只采纳摘录明确支持的关注点，"
                "evidence 列 W 编号。合并同一事例、转述及同源转载。论坛、知乎、X 仅说明有人关心；"
                "区分原始实证、作者经验和观点，检查时效、版本、独立性与冲突，在 caveat 说明限制。"
                "不宣称行业共识。keywords 给中英文检索词、可能的代码符号。无可用依据则留空。",
                docs,
                validate,
            )["items"]
            if docs
            else []
        )
        self.fs.write(base + "/concerns.json", items)
        return {}

    def match(self, s):
        base = folder(s)
        concerns = self.fs.read(base + "/concerns.json")
        sources = self.fs.read(base + "/sources.json")
        docs = sources["docs"]
        passages = select_passages(self.fs, s, concerns) if concerns else {}
        self.fs.write(plan(s) + "/industry-passages.json", passages)

        def validate(out):
            if sorted(i["index"] for i in out["items"]) != list(range(1, len(concerns) + 1)):
                raise ValueError("按从 1 起的序号逐项映射，不得遗漏或重复")
            for item in out["items"]:
                if bool(item["citations"]) != (item["coverage"] != "unseen"):
                    raise ValueError("有回答时必须给出依据，未找到时需留空")
                for cite in item["citations"]:
                    if not any(
                        cite["excerpt"] in p
                        for p in passages.get(cite["source"], {}).get("passages", [])
                    ):
                        raise ValueError("引用必须来自 passages 中对应 S 编号的连续原文")

        matches = (
            self.ai.ask(
                "industry_match",
                Matches,
                "把每个业界问题逐一与材料比对。index 从 1 起。只凭提供的 passages 标记 answered 有回答、"
                "partial 部分回答、unseen 检索范围内未找到。citations 用 S 编号和连续短原文。"
                "禁止凭外部说法推断仓库实现或臆测作者意图。boundary 说明材料能支持的范围和缺口，"
                "未找到不能断言不存在。relevant 表示该问题对学习目标有直接帮助。prompt 写一个值得追问、"
                "不泄露结论、聚焦该材料能验证部分的问题，避免罗列实现细节。未找到时保留原问题。",
                {
                    "concerns": concerns,
                    "passages": passages,
                    "goal": s["goal"],
                    "questions": questions(s, self.config),
                    "context": self.config["context"],
                },
                validate,
            )["items"]
            if concerns
            else []
        )
        candidates, report = [], []
        for match in sorted(matches, key=lambda m: m["index"]):
            item = concerns[match["index"] - 1]
            refs = list(dict.fromkeys(item["evidence"]))
            discussion = all(docs[k]["kind"] in ("discussion", "web") for k in refs)
            eligible = match["relevant"] and match["coverage"] != "unseen"
            row = {**item, **match, "discussion": discussion, "candidate": ""}
            if eligible:
                candidates.append(
                    {
                        "prompt": match["prompt"],
                        "reason": item["reason"],
                        "sources": list(dict.fromkeys(c["source"] for c in match["citations"])),
                        "evidence": refs,
                        "citations": match["citations"],
                        "discussion": discussion,
                        "boundary": match["boundary"],
                        "coverage": match["coverage"],
                        "caveat": item["caveat"],
                    }
                )
                row["candidate"] = f"I{len(candidates)}"
            report.append(row)
        self.fs.write(plan(s) + "/industry.json", report)
        self.fs.write(plan(s) + "/candidates/industry.json", candidates)
        return {}


def render_industry(fs, s, detail=False):
    ref = plan(s) + "/industry.json"
    if not fs.exists(ref):
        return "本版计划没有业界调研记录。" if detail else ""
    survey = fs.read(folder(s) + "/sources.json")
    docs = survey["docs"]
    rows = fs.read(ref)
    if not rows:
        msg = "业界调研 · 暂无可用线索，按你的目标和作者主线规划。"
        return msg + " ".join(survey["gaps"] if detail else survey["gaps"][:2])
    lines = [f"业界调研 · 查阅 {len(docs)} 份来源" + ("，检索有缺口" if survey["gaps"] else "")]
    locations = (
        {u["id"]: u["at"] for u in fs.read(source(s) + "/manifest.json")["units"]} if detail else {}
    )
    for row in rows:
        keys = [k for k, q in s["deck"].items() if row["candidate"] in q["origins"]]
        route = "、".join(keys) or "暂不展开"
        tag = "讨论线索 · " if row["discussion"] else ""
        lines.append(f"- {tag}{row['question']}（{COVERAGE[row['coverage']]} · {route}）")
        if detail:
            lines.append(
                "  " + " ".join(filter(None, [row["reason"], row["boundary"], row["caveat"]]))
            )
            for cite in row["citations"]:
                uid = cite["source"]
                where = locations[uid]
                lines.append(f"  材料 · {where} 「{cite['excerpt']}」")
            for key in dict.fromkeys(row["evidence"]):
                d = docs[key]
                lines.append(f"  [{d['title']}]({d['url']}) · {d['publisher']} {d['published']}")
    if detail:
        lines.extend("检索缺口 · " + gap for gap in survey["gaps"])
    else:
        lines.append("回复「业界调研」查看出处、材料依据与局限。")
    return "\n".join(lines)
