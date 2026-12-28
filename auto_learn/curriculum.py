"""LangGraph nodes for a mutable, project-local curriculum and its two-level cursor."""

import re
from copy import deepcopy

from . import ranges
from .materials import Library, Reference
from .storage import digest
from .strategies import add_theme, change, construct, prerequisites, section_node, validate


def status(s, key):
    return s["progress"].get(key, {}).get("status", "pending")


def missing(s):
    return [k for k in s["curriculum"]["order"] if status(s, k) != "completed"]


def complete(s):
    return not missing(s) and not s.get("limited")


def overview(s, detail=False):
    graph, cursor = s["curriculum"], s["cursor"]
    unit = cursor.get("unit", "")
    node = graph["nodes"].get(unit, {})
    data = {
        "mode": graph["mode"],
        "revision": graph["revision"],
        "reason": graph["reason"],
        "unit": unit,
        "chapter": node.get("chapter", ""),
        "title": node.get("title", ""),
        "sections": node.get("sections", []),
        "materials": node.get("materials", []),
        "return_to": cursor["stack"],
        "required": len(graph["order"]),
        "completed": len(graph["order"]) - len(missing(s)),
        "complete": complete(s),
        "limited": bool(s.get("limited")),
        "read_sections": len(
            {
                i
                for k, p in s["progress"].items()
                if p["read"]
                for i in graph["nodes"][k]["sections"]
            }
        ),
        "total_sections": sum(n["purpose"] == "section" for n in graph["nodes"].values()),
        "fallback": graph["fallback"] if detail else bool(graph["fallback"]),
    }
    if detail:
        data.update(
            order=graph["order"],
            edges=graph["edges"],
            nodes={
                k: {**n, **s["progress"].get(k, {}), "status": status(s, k)}
                for k, n in graph["nodes"].items()
            },
        )
    elif s["phase"] == "done":
        data["remaining"] = missing(s)
    return data


def project(fs, s):
    graph = s["curriculum"]
    revision = f"plans/v{s['version']}/book/r{graph['revision']:03}.json"
    if not fs.exists(revision):
        fs.write(revision, graph)
    fs.write("graph/graph.json", graph)
    fs.write("graph/progress.json", s["progress"])
    fs.write(
        "graph/cursor.json",
        {
            **s["cursor"],
            "question": s["current"],
            "phase": s["phase"],
            "revision": graph["revision"],
        },
    )


def push(stack, key):
    return [x for x in stack if x != key] + [key]


def available(s, key):
    return all(status(s, i) == "completed" for i in prerequisites(s["curriculum"], key))


def choose(s):
    cursor = deepcopy(s["cursor"])

    def eligible(key):
        return status(s, key) in ("pending", "active") and available(s, key)

    requested = cursor.pop("target", "")
    if requested and status(s, requested) != "completed":
        selected = requested
    elif cursor["stack"] and eligible(cursor["stack"][-1]):
        selected = cursor["stack"].pop()
    else:
        selected = next((k for k in s["curriculum"]["order"] if eligible(k)), "")
    if not selected:
        return {"dispatch": "summarize", "phase": "done", "current": "", "cursor": cursor}
    cursor["target"] = selected
    return {"cursor": cursor, "dispatch": "prepare_unit"}


class Curriculum:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def index(self, s):
        Library(self.fs, s["source"]).ensure_index()
        return {"dispatch": "build"}

    def strategy(self, s):
        initial = s.get("dispatch") == "build" or s["phase"] == "range"
        library = Library(self.fs, s["source"])
        old = s.get("curriculum", {})
        graph = deepcopy(old)
        cursor = {"unit": "", "stack": []} if initial else deepcopy(s["cursor"])
        current = cursor["unit"]
        progress = {} if initial else s["progress"]
        action, arg = s["action"], s.get("argument", "")
        goal, extra = s["goal"], s["extra"]
        revision = old.get("revision", 0)
        result = {}

        def reject(msg):
            return {"action": "show", "message": msg, "dispatch": "publish"}

        if action in ("theme", "unit", "back"):
            if action == "back":
                if not cursor["stack"]:
                    return reject("没有待返回的单元。")
                arg = cursor["stack"].pop()
            if arg not in graph["nodes"]:
                return reject("找不到这个单元，请核对目录。")
            if arg == current and s["phase"] != "done":
                return reject("已经在这个单元。")
            if status(s, arg) == "completed":
                return reject("这个单元已经学过，可以只读复盘。")
            if not available(s, arg):
                return reject("请先解决这个单元的前置问题。")
            if action != "back" and current and status(s, current) == "active":
                cursor["stack"] = push(cursor["stack"], current)
            cursor["target"] = arg
        else:
            try:
                mode = (
                    arg
                    if action == "mode"
                    else old.get("mode") or self.config.get("mode") or "sequential"
                )
                if action == "goal":
                    goal = arg
                if action == "ask":
                    extra = [*extra, arg]
                if action in ("goal", "ask") and mode in ("sequential", "whole"):
                    # Keep the other units, explicit dependencies and previous evidence.
                    ids = graph["nodes"][current]["sections"]
                    topic = add_theme(graph, ids, arg, [arg], "intent")
                    if topic not in graph["order"]:
                        graph["order"].insert(0, topic)
                    graph["reason"] = arg
                    if status(s, current) == "active" and topic != current:
                        cursor["stack"] = push(cursor["stack"], current)
                    cursor["target"] = topic
                elif initial or action in ("mode", "replan", "goal", "ask", "range"):
                    full = library.outline()
                    bounds = old.get("range", ranges.requested(self.config))
                    if action == "range":
                        bounds = (arg.split() + ["", ""])[:2]
                    try:
                        outline = ranges.select(full, *bounds)
                    except ValueError as exc:
                        if initial:
                            return {
                                "phase": "range",
                                "action": "show",
                                "dispatch": "publish",
                                "message": str(exc),
                            }
                        return reject(str(exc))
                    if mode != "sequential":
                        for row in outline:
                            if not row["sample"] and (
                                row == outline[0]
                                or re.search(
                                    r"preface|abstract|前言|摘要|引言", row["title"], re.IGNORECASE
                                )
                            ):
                                row["sample"] = library.overview(row["material"])

                    context = {
                        "goal": goal,
                        "questions": self.config["questions"] + extra,
                        "progress": {k: v["status"] for k, v in progress.items()},
                        "revision_request": arg if action == "replan" else "",
                    }
                    graph = construct(self.ai, mode, outline, context, None if initial else old)
                    graph["range"] = list(bounds)
                    for item in full:
                        graph["nodes"].setdefault(item["id"], section_node(item))
                    graph.update(
                        fallback=[x["id"] for x in outline if x["fallback"]], source=s["source"]
                    )
                    cursor["stack"] = []
                    if initial:
                        result.update(
                            deck={},
                            archive={**s["archive"], **s["deck"]},
                            unit_base="",
                            unit_input={},
                            last_sync="",
                        )
                else:
                    if action == "supplement" and arg.startswith("S"):
                        codes, _, title = arg.partition(" ")
                        if not title.strip():
                            raise ValueError("请填写补充问题")
                        refs = []
                        for code in dict.fromkeys(codes.split(",")):
                            match = re.fullmatch(
                                r"(S[0-9]{2,8})\.v([1-9][0-9]*)\.(A[0-9]{5,10})", code
                            )
                            if not match or int(match[2]) != s["source"] or s.get("limited"):
                                raise ValueError("请使用当前版本已确认的材料标记。")
                            ref = Reference(
                                material_id=match[1], version=int(match[2]), anchor=match[3]
                            ).model_dump()
                            library.resolve(ref)
                            refs.append(ref)
                        topic = "D" + digest([refs, title])[:12]
                        graph["nodes"][topic] = {
                            "purpose": "supplement",
                            "title": title,
                            "sections": [
                                row["id"] for row in library.outline() if row["material"] in refs
                            ],
                            "questions": [title],
                            "materials": refs,
                        }
                        target = change(graph, "prereq", topic, current)
                    else:
                        target = change(graph, action, arg, current)
                    if target and status(s, target) != "completed":
                        if not available({**s, "curriculum": graph}, target):
                            raise ValueError("补充单元自身还有未完成的前置。")
                        cursor["target"] = target
                        cursor["stack"] = push(cursor["stack"], current)
                    elif (
                        current
                        and status(s, current) == "active"
                        and available({**s, "curriculum": graph}, current)
                    ):
                        cursor["target"] = current
                validate(graph)
            except ValueError as exc:
                if initial:
                    raise
                return reject(str(exc))
            for node in graph["nodes"].values():
                if "materials" not in node:
                    node["materials"] = [
                        ref
                        for i in node["sections"]
                        for ref in graph["nodes"][i].get("materials", [])
                    ]
            graph["revision"] = revision + 1
        return {
            **result,
            "curriculum": graph,
            "cursor": cursor,
            "progress": progress,
            "dispatch": "select_unit",
            "goal": goal or "、".join(self.config["questions"]) or "理解全书的核心问题与作者的论证",
            "extra": extra,
            "message": "",
        }

    def prepare(self, s):
        cursor = deepcopy(s["cursor"])
        key = cursor.pop("target")
        cursor["unit"] = key
        cursor["stack"] = [i for i in cursor["stack"] if i != key]
        node = s["curriculum"]["nodes"][key]
        archive = {**s["archive"], **s["deck"]}
        prior = s["progress"].get(key)
        base = f"units/v{s['source']}/{key}"
        inputs = {"objective": node["title"], "questions": node.get("questions", [])}
        common = {
            "cursor": cursor,
            "unit_base": base,
            "unit_input": inputs,
            "message": "",
            "discussion": "",
            "last_sync": "",
            "argument": "",
            "result": "",
            "dispute": "",
            "lesson_path": "",
            "original": "",
            "folder": s.get("folder", "") if s["action"] in ("after", "supplement") else "",
            "auto_start": bool(s["progress"]),
            "current": "",
        }
        if prior and prior["questions"]:
            deck = {qid: archive.pop(qid) for qid in prior["questions"]}
            qid = prior["current"]
            phase = prior["phase"]
            if phase == "done":
                qid = next(
                    k for k, q in deck.items() if not q["optional"] and q["status"] != "converged"
                )
                phase = "question"
            return {
                **common,
                "deck": deck,
                "archive": archive,
                "current": qid,
                "phase": phase,
                "last_sync": prior["last_sync"],
                "action": "show",
                "dispatch": "commit_unit",
            }
        library = Library(self.fs, s["source"])
        library.ensure_index()
        outline = library.outline()
        selected = [x for x in outline if x["id"] in node["sections"]]
        inputs["scope_titles"] = [x["title"] for x in selected]
        # Reuse only quoted observations. They inform planning and cannot award mastery.
        relevant = set(prerequisites(s["curriculum"], key)) | set(node["sections"])
        previous = s["cursor"]["unit"]
        if previous:
            relevant.add(previous)
        inputs["prior_evidence"] = [
            {
                "question": qid,
                "criterion": q["criteria"][int(i) - 1],
                "quote": mark["quote"][:350],
                "record": mark["record"],
            }
            for unit in s["progress"]
            if unit in relevant
            for qid in s["progress"][unit]["questions"]
            for q in [archive[qid]]
            for i, mark in q["marks"].items()
            if mark["status"] == "met"
        ][-8:]
        refs = node.get("materials") or [section["material"] for section in selected]
        if not library.prepare(base, refs):
            self.fs.write(base + "/index.json", {})
            self.fs.write(
                base + "/coverage.json", {"read": [], "failed": ["没有可读内容"], "excluded": []}
            )
            return {
                **common,
                "deck": {},
                "archive": archive,
                "phase": "done",
                "action": "show",
                "dispatch": "commit_unit",
                "message": "这个单元没有可读内容。",
            }
        if node["purpose"] == "section" and not any(p["read"] for p in s["progress"].values()):
            inputs["questions"] = self.config["questions"]
        return {
            **common,
            "deck": {},
            "archive": archive,
            "phase": "read",
            "action": "new",
            "dispatch": "core_loop",
        }

    def commit(self, s):
        key = s["cursor"]["unit"]
        coverage = self.fs.read(s["unit_base"] + "/coverage.json")
        read = bool(coverage["read"]) and not coverage["failed"]
        required = [q for q in s["deck"].values() if not q["optional"]]
        mastered = read and bool(required) and all(q["status"] == "converged" for q in required)
        finished = s["phase"] == "done"
        progress = {
            **s["progress"],
            key: {
                "questions": list(s["deck"]),
                "current": s["current"],
                "phase": s["phase"],
                "read": read,
                "last_sync": s.get("last_sync", ""),
                "status": "completed" if mastered else ("partial" if finished else "active"),
            },
        }
        update = {"progress": progress, "dispatch": "select_unit" if finished else "publish"}
        # Bound runs of empty sections without awarding credit or exhausting graph steps.
        if s["action"] == "end" or (
            not read and sum(not p["read"] for p in progress.values()) >= 10
        ):
            update["dispatch"] = "summarize"
        elif s.get("result") == "change_strategy" and s.get("folder") and s["current"]:
            q = s["deck"][s["current"]]
            node = s["curriculum"]["nodes"][key]
            gap = self.fs.read(s["folder"] + "/assessment.json").get("prerequisite")
            if gap and q["stalls"] == 3 and node["purpose"] != "supplement":
                update.update(
                    dispatch="learning_graph",
                    action="supplement",
                    argument=",".join(node["sections"]) + " " + gap,
                )
        return update
