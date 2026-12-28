"""User-facing decisions and projections at the boundary of a graph invocation."""

from copy import deepcopy

from langgraph.types import interrupt

from . import curriculum
from .discussion import recommended, user_text
from .industry import CHANNELS, render_industry
from .journal import scope
from .material import Material, notice
from .materials import source
from .storage import digest
from .strategies import EDITS
from .verification import get_q

LABELS = {
    "ready": "待学",
    "skipped": "跳过",
    "deferred": "暂存",
    "converged": "已掌握",
    "unresolved": "待核查",
}
CONTROL = """/why 理由和条件 · /hint 提示 · /explain 讲解 · /review [题号] 理由 · /skip 跳过 · /defer 暂存
/goto Q02 切题 · /ask 问题 · /goal 新目标 · /refresh 重读 · /plan 计划 · /industry 业界调研 · /pause 暂停 · /end 结束"""
ALIASES = {
    "开始": "start",
    "开始学习": "start",
    "继续学习": "start",
    "我不知道": "explain",
    "没看过": "explain",
    "我没看过": "explain",
    "你先讲": "explain",
    "先讲讲": "explain",
    "没看懂": "explain",
    "直接讲": "explain",
    "给我一点提示": "hint",
    "说说答案": "explain",
    "直接告诉我答案": "explain",
    "跳过这道题": "skip",
    "下一道题": "skip",
    "先暂停": "pause",
    "结束学习": "end",
    "重新阅读材料": "refresh",
    "继续": "start",
    "跳过": "skip",
    "下一题": "skip",
    "暂存": "defer",
    "先放着": "defer",
    "这个问题先放着": "defer",
    "给点提示": "hint",
    "提示": "hint",
    "答案": "explain",
    "看看计划": "plan",
    "业界调研": "industry",
    "看看业界调研": "industry",
    "结束整个任务": "end",
    "你引用的依据不对": "review",
    "今天先到这儿": "pause",
    "暂停": "pause",
    "这点我知道了，先往下": "skip",
}


def parse(text):
    value = text.strip()
    phrase = value.rstrip("。！!，")
    if phrase in ALIASES:
        return ALIASES[phrase], ""
    if value.upper().startswith("Q") and value[1:].isdigit():
        return "goto", value.upper()
    if value.startswith("/"):
        name, _, argument = value[1:].partition(" ")
        return name.lower(), argument.strip()
    for prefix, action in (
        ("我想先问", "ask"),
        ("我还想问", "ask"),
        ("我想补充一个问题", "ask"),
        ("修改目标为", "goal"),
        ("请复核", "review"),
        ("切到", "goto"),
        ("我的目标是", "goal"),
        ("我现在只关心", "goal"),
        ("直接从", "goto"),
    ):
        if value.startswith(prefix):
            return action, value[len(prefix) :].strip().removesuffix("开始").strip()
    return "answer", text


def handoff(s):
    if s["phase"] == "industry":
        return {
            "ticket": s["ticket"],
            "next": "search_industry",
            "queries": s["queries"],
            "channels": CHANNELS,
            "max_sources": 8,
        }
    if s["phase"] == "acquire":
        return {
            "ticket": s["ticket"],
            "next": "acquire_material",
            "source": s["origin"],
            "method": "computer_use",
        }
    return {"ticket": s["ticket"], "next": "wait_for_user", "prompt": s["prompt"]}


def wait_for_user(s):
    return {"submission": interrupt(handoff(s))}


def render_plan(s):
    lines = ["学习目标 · " + s["goal"]]
    for key, q in s["deck"].items():
        status = LABELS[q["status"]]
        if q["requires"] and any(s["deck"][n]["status"] != "converged" for n in q["requires"]):
            status += "，前置 " + " ".join(q["requires"])
        origins = {"A": "作者", "L": "你", "U": "你", "I": "业界", "R": "研究", "q": "补充"}
        who = "/".join(dict.fromkeys(origins.get(n[0], "补充") for n in q["origins"]))
        lines.append(
            f"{key} [{'备选' if q['optional'] else '核心'} · {status} · {who}] {q['prompt']}"
        )
    return "\n".join(lines)


def learning_record(q):
    """Keep the teacher's material separate from evidence supplied by the learner."""
    verified, pending, gaps = [], [], []
    for i, criterion in enumerate(q["criteria"], 1):
        mark = q["marks"].get(str(i), {})
        if mark.get("status") == "met":
            verified.append(
                {"criterion": criterion, "quote": mark["quote"], "record": mark["record"]}
            )
        else:
            pending.append(criterion)
            if mark.get("status") in ("partial", "disputed"):
                gaps.append(
                    {
                        "criterion": criterion,
                        "status": mark["status"],
                        "quote": mark.get("quote", ""),
                    }
                )
    return {
        "question": q["prompt"],
        "status": q["status"],
        "latest_answer": q["history"][-1] if q["history"] else None,
        "gaps": gaps,
        "discrepancies": q.get("discrepancies", []),
        "verified": verified,
        "pending": pending,
        "blocker": q.get("blocker"),
        "lessons": q.get("lessons", []),
        "last_strategy": q.get("teaching", {}).get("mode"),
    }


def outcome(s):
    if s.get("curriculum"):
        if curriculum.complete(s):
            return "当前学习路径已完成"
        return "用户结束" if s["action"] == "end" else "部分完成"
    required = [q for q in s["deck"].values() if not q["optional"]]
    if required and all(q["status"] == "converged" for q in required):
        return "目标已达成"
    if s["action"] == "end":
        return "用户结束"
    return "部分完成"


class Session:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def interpret(self, s):
        material = Material(self.fs, self.config)
        if s["submission"] == "legacy-recheck":
            return {
                **material.replace(s, self.config["source"]),
                "deck": {},
                "archive": {**s["archive"], **s["deck"]},
            }
        receipt = self.fs.read(s["submission"])
        if receipt["ticket"] != s["ticket"]:
            raise ValueError("提示已过期")
        if s["phase"] == "industry":
            if "survey" not in receipt:
                raise ValueError("缺少业界检索结果")
            return {}
        if s["phase"] in ("material", "acquire"):
            return material.respond(s, receipt)
        action, arg = parse(receipt["text"])
        deck = deepcopy(s["deck"])
        out = {
            "message": "",
            "argument": arg,
            "action": action,
            "folder": "",
            "original": "",
            "result": "",
            "dispute": "",
            "lesson_path": "",
            "discussion": "",
        }

        if "discussion" in receipt:
            batch = receipt["discussion"]
            ref = self.fs.write(
                f"discussions/{s['seq']:08}.json",
                {
                    **batch,
                    "ticket": s["ticket"],
                    "topic": s["current"],
                    "plan": s["version"],
                    "source": s["source"],
                },
            )
            if batch.get("logged"):
                out["logged_through"] = {**s.get("logged_through", {}), scope(s): s["seq"]}
            text = user_text(batch)
            return {
                **out,
                "discussion": ref,
                "last_sync": ref,
                "argument": text,
                "action": "answer" if text else "show",
            }

        def info(msg):
            return {**out, "action": "show", "message": msg}

        if s["phase"] == "range" and action != "end":
            if action == "range" and 1 <= len(arg.split()) <= 2:
                return out
            return info("请用目录中的单元编号指定学习起点和可选终点。")
        if s.get("curriculum") and action in EDITS | {"goal", "ask"}:
            if not arg and action not in ("back", "replan"):
                return info("请在命令后填写内容。")
            return out
        if action in ("goal", "ask", "refresh"):
            if action != "refresh" and not arg:
                return info("请在命令后填写内容。")
            out.update(version=s["version"] + 1)
            if action == "goal":
                out["goal"] = arg
            elif action == "ask":
                out["extra"] = s["extra"] + [arg]
            else:
                return material.replace(s, s.get("origin", self.config["source"]))
            return out
        if action == "review":
            key, _, why = arg.partition(" ")
            if key.upper() not in deck:
                key, why = s["current"], arg
            key = key.upper()
            if not key or not deck[key]["history"]:
                return info("请指定有过回答的题号，例如「请复核 Q01 理由」。")
            out.update(
                current=key, argument=why, original=deck[key]["history"][-1], phase="question"
            )
            return out
        if action == "pause":
            return {**out, "action": "paused", "message": "已暂停，学习进度已保存。"}
        if action == "end":
            return out
        if action == "industry":
            return {
                **out,
                "action": "industry",
                "message": render_industry(self.fs, s, detail=True),
            }
        if action == "plan":
            return info(render_plan(s) if s["phase"] == "question" else "")
        if action == "why":
            key = arg.upper() or s["current"]
            if key not in deck:
                return info("请指定题号，例如 /why Q01")
            item = deck[key]
            return info(
                "\n".join(
                    [
                        item["why"],
                        *["· " + c for c in item["criteria"]],
                        "范围外 · " + item["boundary"],
                    ]
                )
            )
        if action == "goto":
            k = arg.upper()
            if k not in deck:
                return info("题号不存在，可用 /plan 查看。")
            if deck[k]["status"] == "converged":
                deck[k].pop("teaching", None)
                deck[k].update(marks={}, next="", stalls=0)
            deck[k].update(status="ready", optional=False)
            return dict(**out, deck=deck, current=k, phase="question")
        if action == "start":
            if self.config.get("chat") and s["phase"] == "done" and (k := recommended(s)):
                return {**out, "phase": "question", "current": k, "action": "show"}
            if s["phase"] == "question" and get_q(s)["stalls"] >= 2:
                return {**out, "action": "explain"}
            return out if s["phase"] == "plan" else info("")
        if s["phase"] != "question":
            return info("请回复「开始」、题号、「修改目标为……」或「我还想问……」。")
        if action in ("skip", "defer"):
            deck[s["current"]]["status"] = "skipped" if action == "skip" else "deferred"
            out["deck"] = deck
        elif action in ("hint", "explain"):
            return {**out, "argument": receipt["text"]}
        elif action != "answer" or not arg.strip():
            return info(CONTROL)
        return out

    def select_next(self, s):
        if s["action"] == "end":
            return {"phase": "done", "current": ""}
        deck = s["deck"]
        available = [
            k
            for k, q in deck.items()
            if q["status"] == "ready"
            and not q["optional"]
            and all(deck[n]["status"] == "converged" for n in q["requires"])
        ]
        preferred = s["current"]
        if self.config.get("chat") and s["action"] == "after" and s["result"] == "defer_evidence":
            return {"phase": "question", "current": preferred, "action": "show", "argument": ""}
        if s["action"] == "after" and s["result"] == "converge":
            preferred = next(
                (
                    k
                    for k in available
                    if s["current"] in deck[k]["requires"] and deck[k]["history"]
                ),
                preferred,
            )
        if s["action"] == "after" and s["result"] == "insert_prerequisite":
            preferred = get_q(s)["requires"][-1]
        if preferred and (
            preferred in available
            or s["action"] == "goto"
            or (
                s["action"] == "after"
                and get_q(s)["status"] == "ready"
                and s["result"] != "insert_prerequisite"
            )
        ):
            key = preferred
        elif available:
            key = available[0]
        else:
            return {"phase": "done", "current": ""}
        if (
            s["action"] in ("start", "preview")
            and preferred == key
            and self.config["seed"]
            and not s.get("seed_used")
        ):
            return {
                "phase": "question",
                "current": key,
                "action": "answer",
                "argument": self.config["seed"],
                "seed_used": True,
            }
        selected = deck[key]
        first = not (selected["history"] or selected.get("teaching") or selected["marks"])
        return {
            "phase": "question",
            "current": key,
            "action": "intro" if first and not self.config.get("chat") else "show",
            "argument": "",
            "dispute": "",
        }

    def summarize(self, s):
        lines = [f"# {outcome(s)}"]
        if s.get("curriculum"):
            graph = s["curriculum"]
            data = curriculum.overview(s)
            lines.append(
                f"当前路径已掌握 {data['completed']}/{data['required']} 个单元，已阅读 {data['read_sections']}/{data['total_sections']} 节。"
            )
            untouched = [
                n["title"]
                for k, n in graph["nodes"].items()
                if n["purpose"] == "section"
                and not any(
                    k in graph["nodes"][key]["sections"] and entry["read"]
                    for key, entry in s["progress"].items()
                )
            ]
            if untouched:
                lines.append("尚未阅读 · " + "、".join(untouched))
            all_questions = {**s["archive"], **s["deck"]}
            deck = {}
            for k in graph["order"]:
                item = s["progress"].get(k, {})
                lines.append(
                    f"- {k} {graph['nodes'][k]['title']} · {item.get('status', 'pending')}"
                )
                for qid in item.get("questions", []):
                    deck[qid] = all_questions[qid]
            s = {**s, "deck": deck}
        lines.append(render_plan(s))
        if s.get("limited"):
            lines.append("分析范围仅限用户确认的已取得片段。")
        for key, q in s["deck"].items():
            parts = [f"## {key} · {LABELS[q['status']]}\n{q['prompt']}"]
            for folder in q["history"]:
                parts.extend(
                    [
                        "### " + folder.split("/")[-1],
                        "你的原话\n\n" + self.fs.read(folder + "/cognition.md"),
                        "核查反馈\n\n" + self.fs.read(folder + "/feedback.md"),
                    ]
                )
            for review in q.get("reviews", []):
                parts.append(
                    "复核 · "
                    + self.fs.read(review + "/objection.md")
                    + "\n\n"
                    + self.fs.read(review + "/feedback.md")
                )
            for i, c in enumerate(q["criteria"], 1):
                mark = q["marks"].get(str(i), {})
                if mark.get("status") == "met":
                    parts.append(f"- {c} ✓ 「{mark['quote']}」 ({mark['record']})")
                else:
                    parts.append(f"- 尚待验证 · {c}")
            if q["boundary"]:
                parts.append("范围外 · " + q["boundary"])
            self.fs.write(f"questions/{key}/conclusion.md", "\n\n".join(parts))
            lines.extend(parts)
        self.fs.write("summary.md", "\n\n".join(lines))
        return {}

    def publish(self, s):
        seq = s["seq"] + 1
        phase = s["phase"]
        items = [] if s["action"] == "paused" else [s["message"]]
        if phase in ("material", "acquire", "industry", "range"):
            if phase == "material" and s["action"] == "paused":
                items.append(notice(self.fs.read(source(s) + "/receipt.json")))
        elif self.config.get("chat"):
            # A stable private checkpoint label, never a message for the learner.
            items = [s["goal"], s["current"], s["action"]]
        elif phase == "plan":
            if s.get("limited"):
                items.append("本次仅依据你确认的现有片段分析。")
            cov = self.fs.read(source(s) + "/coverage.json")
            items.extend(
                [
                    f"已读 {len(cov['read'])} 段，排除 {len(cov['excluded'])} 项，失败 {len(cov['failed'])} 项。",
                    *cov["failed"][:5],
                    render_plan(s),
                    "" if s["action"] == "industry" else render_industry(self.fs, s),
                    "回复「开始」或指定题号。也可以说「修改目标为……」或「我还想问……」。"
                    if self.config.get("chat")
                    else "回复 开始，或指定题号。可用 /goal 修改目标，/ask 补充问题。",
                ]
            )
            if s["current"]:
                items.append("开始后将先核查已有认知 · " + s["current"])
        elif phase == "question":
            if seq == 1 and self.config["direct"]:
                items.append(render_plan(s))
            q = get_q(s)
            items.append(
                f"{s['current']} · 第 {1 + len(q['history'])} 轮\n" + (q["next"] or q["prompt"])
            )
        else:
            items.extend(
                [
                    outcome(s),
                    render_plan(s),
                    (
                        "总结已保存。可以说「切到 Q01」重新学习，或说「结束学习」。"
                        if self.config.get("chat")
                        else "总结已保存到 summary.md。可用 /goto 题号 重开，或 /end 退出。"
                    )
                    if s["action"] != "end"
                    else "总结已保存到 summary.md。",
                ]
            )
        if s.get("curriculum") and not self.config.get("chat"):
            data = curriculum.overview(s)
            items.insert(
                0,
                f"{data['unit']} {data['chapter']} {data['title']} · {data['completed']}/{data['required']}",
            )
        prompt = "\n\n".join(filter(None, items))
        ticket = f"{seq:08}-{digest([self.config['id'], seq, prompt])[:12]}"
        update = {"seq": seq, "prompt": prompt, "ticket": ticket, "argument": "", "restore": False}
        state = {**s, **update}
        # Reconstruct the visible progress even if a crash occurs before the SQLite write.
        self.fs.write(f"events/{seq:08}.json", state)
        self.project(state)
        return update

    def project(self, s):
        if s.get("curriculum"):
            curriculum.project(self.fs, s)
        self.fs.write(
            "understanding.json",
            {
                "goal": s["goal"],
                "current": s["current"],
                "phase": s["phase"],
                "questions": {key: learning_record(q) for key, q in s["deck"].items()},
            },
        )
        self.fs.write(
            "progress.json",
            {
                k: s.get(k)
                for k in ("seq", "phase", "current", "goal", "ticket", "deck", "version", "source")
            },
        )
        extras = [
            f"- {k} {q['prompt']} ({q['why']})" for k, q in s["deck"].items() if q["optional"]
        ]
        self.fs.write("backlog.md", "# 备选问题\n\n" + "\n".join(extras))
