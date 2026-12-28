"""Strategies propose data. Only the scheduler chooses a unit and only the core assesses it."""

import itertools
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import Text
from .storage import digest

EDITS = {
    "range",
    "theme",
    "unit",
    "back",
    "mode",
    "replan",
    "prereq",
    "supplement",
    "link",
    "unlink",
}


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Relation(Proposal):
    before: Text
    after: Text
    kind: Literal["requires", "contrast", "application", "related"]


class Theme(Proposal):
    objective: Text
    sections: list[Text] = Field(min_length=1)
    requires: list[int] = Field(default_factory=list)


class Route(Proposal):
    themes: list[Theme] = Field(min_length=1)
    reason: Text


class Knowledge(Proposal):
    relations: list[Relation]
    integration: list[Theme] = Field(default_factory=list)
    reason: Text


def prerequisites(graph, key):
    return [e["before"] for e in graph["edges"] if e["after"] == key and e["kind"] == "requires"]


def validate(graph):
    nodes, order = graph["nodes"], graph["order"]
    if not order or len(set(order)) != len(order) or not set(order) <= nodes.keys():
        raise ValueError("路径有重复或不存在的单元")
    dag = TopologicalSorter()
    seen = set()
    for edge in graph["edges"]:
        a, b, kind = edge["before"], edge["after"], edge["kind"]
        if a == b or a not in nodes or b not in nodes or (a, b, kind) in seen:
            raise ValueError("不能重复连接、连接自身或引用不存在的单元")
        seen.add((a, b, kind))
        if kind == "requires":
            if b in order and a not in order:
                raise ValueError("必要前置未纳入路径")
            dag.add(b, a)
    try:
        dag.prepare()
    except CycleError as exc:
        raise ValueError("这条前置关系会形成循环，已保留原路径。") from exc


def edge(a, b, kind="requires"):
    return {"before": a, "after": b, "kind": kind}


def add_theme(graph, ids, objective, questions=(), purpose="theme"):
    if not ids or not set(ids) <= graph["nodes"].keys() or any(not i.startswith("T") for i in ids):
        raise ValueError("专题必须引用目录中的章节")
    sections = list(dict.fromkeys(ids))
    key = "D" + digest([sections, objective, questions, purpose])[:12]
    graph["nodes"][key] = {
        "title": objective,
        "sections": sections,
        "questions": list(questions),
        "purpose": purpose,
    }
    return key


def sequential(graph, ai, context):
    order = graph["order"]
    graph["edges"] = [edge(a, b, "sequence") for a, b in itertools.pairwise(order)]
    graph["reason"] = "按原书目录顺序逐节推进"


def apply_themes(graph, themes, questions):
    result = []
    for theme in themes:
        if any(i < 1 or i > len(result) for i in theme["requires"]):
            raise ValueError("依赖只能引用之前的专题序号，从 1 开始")
        last = len(result) == len(themes) - 1
        key = add_theme(graph, theme["sections"], theme["objective"], questions if last else [])
        result.append(key)
        graph["edges"].extend(edge(result[i - 1], key) for i in theme["requires"])
    return result


def propose(graph, ai, schema, instruction, context, apply):
    def candidate(data):
        draft = deepcopy(graph)
        draft["reason"] = data["reason"]
        apply(draft, data)
        validate(draft)
        return draft

    data = ai.ask(
        "curriculum",
        schema,
        instruction
        + "只使用目录中的 T 编号。sample 是定位线索，不能据此断定掌握或推断作者结论。不要生成进度。",
        context,
        candidate,
    )
    graph.update(candidate(data))


def whole(graph, ai, context):
    def apply(draft, data):
        draft["edges"] = list(data["relations"])
        if any(e[k] not in draft["order"] for e in draft["edges"] for k in ("before", "after")):
            raise ValueError("关系必须引用目录章节")
        integration = apply_themes(draft, data["integration"], context["questions"])
        draft["order"].extend(integration)
        for key in integration:
            for section in draft["nodes"][key]["sections"]:
                draft["edges"].append(edge(section, key))

    propose(
        graph,
        ai,
        Knowledge,
        "全书学习。保留每节，按知识关联补充必要前置 requires（before 是 after 的前置，禁止有环）、对照、应用、关联。"
        "用 integration 给出确需多章联合解释的综合问题，requires 只填更早综合问题的序号。",
        context,
        apply,
    )


def focused(graph, ai, context):
    def apply(draft, data):
        questions = list(context["questions"])
        if context["goal"] and context["goal"] not in questions:
            questions.append(context["goal"])
        draft["order"] = apply_themes(draft, data["themes"], questions)

    instruction = {
        "goal": "从目标能力反推前提，最后一个专题必须检验目标应用和边界。",
        "question": "直接围绕原问题选择最小必要的证据范围，通常一个专题。最后一个专题必须能回答原问题，不预先展开旁支。",
    }[graph["mode"]]
    propose(
        graph,
        ai,
        Route,
        instruction
        + "每个专题指定一节或多节。按学习顺序给出，requires 仅填必要的前置专题序号（从 1 开始）。",
        context,
        apply,
    )


STRATEGIES = {"sequential": sequential, "whole": whole, "goal": focused, "question": focused}


def section_node(x):
    return {
        "title": x["title"],
        "chapter": x["chapter"],
        "sections": [x["id"]],
        "purpose": "section",
        "materials": [x["material"]],
        "start": x["start"],
        "end": x["end"],
    }


def construct(ai, mode, outline, context, previous=None):
    if mode not in STRATEGIES:
        raise ValueError("未知学习模式")
    if mode in ("goal", "question") and not (context["goal"] or context["questions"]):
        raise ValueError("请先提供学习目标或具体问题。")
    nodes = {x["id"]: section_node(x) for x in outline}
    graph = {"mode": mode, "nodes": nodes, "order": list(nodes), "edges": []}
    overview = [
        {k: v for k, v in x.items() if k in ("id", "chapter", "title", "sample")} for x in outline
    ]
    STRATEGIES[mode](graph, ai, {**context, "mode": mode, "outline": overview})
    if previous:
        for key, node in previous["nodes"].items():
            graph["nodes"].setdefault(key, node)
    validate(graph)
    return graph


def change(graph, action, arg, current):
    """Edit a private candidate. Rejected edits never affect a published revision."""
    args = arg.split()
    if action in ("link", "unlink"):
        if len(args) not in (2, 3):
            raise ValueError("请提供两个单元编号及关系类型。")
        a, b = args[:2]
        kind = args[2] if len(args) > 2 else "requires"
        if kind not in ("requires", "contrast", "application", "related"):
            raise ValueError("不支持的关系类型。")
        rel = edge(a, b, kind)
        if action == "unlink":
            if rel not in graph["edges"]:
                raise ValueError("找不到这条关系。")
            graph["edges"].remove(rel)
        else:
            graph["edges"].append(rel)
            if kind == "requires" and a not in graph["order"]:
                graph["order"].append(a)
        graph["reason"] = f"{action} {arg}"
        return
    if action == "supplement":
        refs, _, objective = arg.partition(" ")
        if not objective.strip():
            raise ValueError("请指定补充单元的材料和要解决的问题。")
        arg = add_theme(graph, refs.split(","), objective, [objective], "supplement")
    if arg not in graph["nodes"] or not current:
        raise ValueError("请检查单元编号。")
    if arg not in graph["order"]:
        graph["order"].append(arg)
    graph["edges"].append(edge(arg, current))
    graph["reason"] = "先补充 " + graph["nodes"][arg]["title"]
    return arg
