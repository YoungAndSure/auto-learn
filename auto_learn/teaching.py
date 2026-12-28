"""Teaching may request a new assessment, but cannot award mastery or edit the rubric."""

import re
from copy import deepcopy

from .contracts import Teaching
from .research import rank_documents
from .verification import context, get_q, render_answer, valid_citation


class TeachingAgent:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def diagnose_gap(self, s):
        q = get_q(s)
        standalone = s["action"] in ("intro", "hint", "explain")
        base = f"questions/{s['current']}/help-{s['seq']:06}" if standalone else s["folder"]
        gaps = []
        for i, criterion in enumerate(q["criteria"], 1):
            mark = q["marks"].get(str(i), {})
            if mark.get("status") != "met":
                gaps.append({"criterion": criterion, "status": mark.get("status", "unknown")})
        assessment = {} if standalone else self.fs.read(base + "/assessment.json")
        brief = {
            "pending": gaps,
            "discrepancies": q.get("discrepancies", []),
            "verified": [m["quote"] for m in q["marks"].values() if m["status"] == "met"],
            "assessment": assessment.get("feedback", ""),
            "standalone": standalone,
            "stalls": q["stalls"],
        }
        self.fs.write(base + "/gap.json", brief)
        return {"lesson_path": base}

    def choose_strategy(self, s):
        base = s["lesson_path"]
        brief = self.fs.read(base + "/gap.json")
        if brief["standalone"]:
            mode = s["action"]
        elif self.fs.read(base + "/claims.json").get("request") == "hint":
            mode = "hint"
        elif s["result"] == "change_strategy":
            mode = "explain"
        else:
            mode = "guide"
        self.fs.write(base + "/strategy.json", {"mode": mode})
        return {}

    def compose_lesson(self, s):
        q = get_q(s)
        base = s["lesson_path"]
        brief = self.fs.read(base + "/gap.json")
        mode = self.fs.read(base + "/strategy.json")["mode"]
        previous = q.get("teaching", {})
        if brief["standalone"]:
            answer = render_answer(self.fs, q["history"][-1]) if q["history"] else ""
            query = " ".join([q["prompt"], q["next"], answer, s["argument"]])
            docs = rank_documents(self.fs, s, q, query)
            findings = []
        else:
            answer = render_answer(self.fs, s["original"])
            docs = self.fs.read(base + "/evidence.json")["docs"]
            findings = self.fs.read(base + "/checks.json")

        def validate(out):
            cite = out["citation"]
            if not valid_citation(cite, docs):
                raise ValueError("请复制 docs 里对应编号的一小段连续原文")
            if len(cite["excerpt"]) > 160:
                raise ValueError("依据请缩至 160 字内")
            if answer and not out["connection"].strip():
                raise ValueError("请结合用户的实际理解讲清一个具体差异")
            body = out["connection"] + out["explanation"]
            follow = out["followup"].strip()
            if re.search(
                r"(?:请|先|再|回去|回到|重新|自行|需要你|建议你).{0,8}(?:阅读|读完|读一|看原文|看文章|查阅|翻看)|(?:阅读|读完|看完).{0,6}(?:后|再)",
                body + follow,
            ):
                raise ValueError("直接给出材料信息，不布置阅读任务")
            if re.search("[?？]", body):
                raise ValueError("先用陈述句给出解释，只在 followup 提问")
            if mode != "explain" and (
                not follow
                or follow in (q["prompt"], q["next"], previous.get("followup"))
                or len(re.findall("[?？]", follow)) > 1
            ):
                raise ValueError("请基于新信息只问一个不同于原题和上次追问的小问题")

        instruction = {
            "intro": "第一次进入本题，给两三句必要背景和一个具体场景，让没读过的人也能开口。"
            "不直接公布整题答案。followup 从经验或刚给的事实出发只问一个小问题，可鼓励猜测。",
            "hint": "用户只要提示。提供一个具体事实或反例，保留最后一步推理。followup 只问一步。",
            "guide": "点明最影响结论的一个差异。用具体事实和一个小例子演示为什么重要，"
            "followup 只问一个看完本条消息就能推出来的小问题，用问号结尾。"
            "换一个条件让用户应用，别让用户照抄刚才例子中已经说出的结果。",
            "explain": "直接给出答案和理由，先回答用户的困惑，再用一个具体例子把关键因果讲透。"
            "附带提问由程序负责，followup 留空。之前讲过就换一种解释或演示。",
        }
        lesson = self.ai.ask(
            "teach",
            Teaching,
            "你是教学 Agent，独立检查本轮考核和学习目标。若考核误解了用户原话、要求背原文或"
            "要求超出目标，objection 写明争议及对应证据，交回考核复核。不能给分或放宽目标。"
            "没有争议、未考核或已经复核时留空。即使有争议也给出对理解有帮助的讲解。"
            "你是负责把材料讲明白的老师。假定对方没读过原文，你负责读和举证。"
            "用自然简短的中文，直接提供新信息，不列缺项清单，不让用户读原文、找证据、背术语或自行补全。"
            "若有回答，connection 指出其具体说对的地方，以及哪里推得太远或还缺哪一环。"
            "不要把没提过的观点归给用户。若无回答就直接讲，不评价其阅读状态。复核时明确回应异议。"
            "explanation 讲清机制，区别示例、作者主张和推论。只用 docs 作为事实依据，"
            "citation 给一条能支撑解释的短原文和对应编号。依据不足说明能确定的边界，禁止编造。"
            "connection 和 explanation 用陈述句，不含问号。不要重复 previous 中的讲解或问题。"
            + instruction[mode],
            {
                "mode": mode,
                "gap": brief,
                "rechecked": bool(s.get("dispute")),
                "goal": s["goal"],
                "question": context(q),
                "answer": answer,
                "user_input": s["argument"],
                "previous_prompt": q["next"] or q["prompt"],
                "findings": findings,
                "docs": docs,
                "previous": previous,
                "style": self.config["context"],
            },
            validate,
        )
        if not brief["standalone"] and lesson["objection"].strip() and not s.get("dispute"):
            self.fs.write(base + "/objection-teacher.json", lesson)
            return {"result": "recheck", "dispute": lesson["objection"]}
        cite = lesson["citation"]
        where = docs[cite["source"]]["location"]
        follow = lesson["followup"].strip()
        if mode == "explain":
            follow = "你可以用自己的话复述一下，也可以直接说哪一点有疑问或不同意。"
        elif follow.endswith("。") and "？" not in follow:
            follow = follow[:-1] + "？"
        lesson.update(mode=mode, followup=follow, location=where)
        self.fs.write(base + "/teaching.json", lesson)
        return {}

    def record_teaching(self, s):
        if s["result"] == "recheck":
            return {}
        base = s["lesson_path"]
        lesson = self.fs.read(base + "/teaching.json")
        standalone = self.fs.read(base + "/gap.json")["standalone"]
        deck = deepcopy(s["deck"])
        q = deck[s["current"]]
        cite = lesson["citation"]
        where = lesson["location"]
        follow = lesson["followup"]
        q.setdefault("lessons", []).append(base)
        q.update(teaching=lesson, next=follow)
        message = "\n\n".join(
            filter(
                None,
                [
                    lesson["connection"],
                    lesson["explanation"],
                    f"图中观察 · {cite['excerpt']} {where}"
                    if cite.get("visual")
                    else f"依据 · 「{cite['excerpt']}」{where}",
                ],
            )
        )
        update = {"deck": deck, "message": message}
        if standalone:
            if lesson["mode"] == "intro":
                update["message"] = "\n\n".join(filter(None, [s["message"], message]))
            else:
                self.fs.write(base + "/request.md", s["argument"])
            update.update(action="show")
        return update
