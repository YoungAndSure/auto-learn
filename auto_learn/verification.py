from copy import deepcopy

from .contracts import Analysis, Assessment, Checks
from .planning import allocate, fresh
from .research import rank_documents, web_documents


def get_q(s):
    return s["deck"][s["current"]]


def same_quote(quote, text):
    return bool(quote.strip()) and "".join(quote.split()) in "".join(text.split())


def render_answer(fs, folder):
    return fs.read(folder + "/cognition.md")


def context(q):
    return {k: q[k] for k in ("prompt", "criteria", "boundary", "marks")}


class Verification:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def capture_answer(self, s):
        q = get_q(s)
        review = s["action"] == "review"
        previous = s.get("original", "") if review else ""
        folder = f"questions/{s['current']}/" + (
            f"review-{s['seq']:06}" if review else f"R{1 + len(q['history']):02}"
        )
        if self.fs.exists(folder + "/commit.json"):
            commit = self.fs.read(folder + "/commit.json")
            if (commit["ticket"], commit["submission"]) != (s["ticket"], s["submission"]):
                raise ValueError("已提交的轮次对应其他输入，已停止以保护历史记录")
            return {
                **commit["decision"],
                "folder": folder,
                "original": commit["original"],
                "action": "after",
            }
        else:
            self.fs.write(folder + "/prompt.md", q["next"] or q["prompt"])
            if review:
                self.fs.write(folder + "/objection.md", s["argument"])
                self.fs.write(folder + "/claims.json", self.fs.read(previous + "/claims.json"))
            else:
                self.fs.write(folder + "/cognition.md", s["argument"])
        return {"folder": folder, "original": previous or folder}

    def extract_claims(self, s):
        q = get_q(s)
        answer = render_answer(self.fs, s["original"])

        def valid(out):
            if any(not same_quote(c["quote"], answer) for c in out["claims"]):
                raise ValueError("quote 必须逐字对应本轮用户原话")

        claims = self.ai.ask(
            "claims",
            Analysis,
            "拆分本轮原话中的可核查断言，标明修正或新增(change)、原话(quote)、解释(meaning)、"
            "检验方法(check)。key 只标与当前必要条件有关的断言。没有断言可为空。"
            "仅当必须借助外部资料才能验证时 external=true。terms 给原文检索词。"
            "开启搜索后 searches 可给最多两条去掉人名、私有信息、路径、代码的通用公开检索词，其他情况留空。",
            {
                "question": context(q),
                "answer": answer,
                "prompt": self.fs.read(s["folder"] + "/prompt.md"),
                "previous": [render_answer(self.fs, h) for h in q["history"][-2:]],
                "search_enabled": self.config["web"],
            },
            valid,
        )
        self.fs.write(s["folder"] + "/claims.json", claims)
        return {}

    def plan_checks(self, s):
        base = s["folder"]
        analysis = self.fs.read(base + "/claims.json")
        queries = analysis["searches"] if self.config["web"] else []
        self.fs.write(
            base + "/research-plan.json",
            {
                "queries": queries,
                "terms": analysis["terms"],
                "challenge": s["argument"] if s["action"] == "review" else "",
                "methods": [c["check"] for c in analysis["claims"]],
            },
        )
        return {}

    def collect_evidence(self, s):
        base = s["folder"]
        if self.fs.exists(base + "/evidence.json"):
            return {}
        p = self.fs.read(base + "/research-plan.json")
        q = get_q(s)
        docs = rank_documents(self.fs, s, q, " ".join([q["prompt"], *p["terms"], p["challenge"]]))
        extra, errors = web_documents(self.fs, p["queries"], self.config["references"])
        self.fs.write(base + "/evidence.json", {"docs": {**docs, **extra}, "failures": errors})
        return {}

    def judge_claims(self, s):
        base = s["folder"]
        claims = self.fs.read(base + "/claims.json")["claims"]
        evidence = self.fs.read(base + "/evidence.json")
        docs = evidence["docs"]

        def validate(out):
            if sorted(f["index"] for f in out["findings"]) != list(range(1, len(claims) + 1)):
                raise ValueError("每条断言需要一个判断，index 从 1 开始")
            for finding in out["findings"]:
                for c in finding["citations"]:
                    if c["source"] not in docs or not same_quote(
                        c["excerpt"], docs[c["source"]]["text"]
                    ):
                        raise ValueError(
                            "必须引用存在的材料编号以及其中连续原文。找不到原文请返回 unresolved 和空 citations"
                        )

        result = (
            self.ai.ask(
                "judge",
                Checks,
                "逐条核查，包括寻找反例。区分作者的陈述、外部事实和推理。审查时间、范围、上下文、来源是否独立。"
                "只使用 docs 作为证据，静态推演不能声称已运行。每条断言一个 index，从 1 起。"
                "每个判断须有简短理由和 citations，source 填 docs 中精确的 S 或 W 编号，excerpt 为短而连续的原文。"
                "无证据时 unresolved，偏好 non_factual。复核时独立检查质疑，明确更正或维持原判的理由。",
                dict(
                    claims=claims,
                    question=context(get_q(s)),
                    **evidence,
                    objection=s["argument"] if s["action"] == "review" else "",
                    previous=self.fs.read(s["original"] + "/checks.json")
                    if s["action"] == "review"
                    else None,
                ),
                validate,
            )
            if claims
            else {"findings": []}
        )
        findings = sorted(result["findings"], key=lambda f: f["index"])
        for c, f in zip(claims, findings):
            for cite in f["citations"]:
                doc = docs[cite["source"]]
                cite.update(location=doc["location"], ref=doc["ref"])
            if f["verdict"] != "non_factual" and (
                not f["citations"]
                or (c["external"] and not any(e["source"].startswith("W") for e in f["citations"]))
            ):
                f.update(verdict="unresolved", reason="缺少可核查的对应证据")
        self.fs.write(base + "/checks.json", findings)
        return {}

    def map_criteria(self, s):
        base = s["folder"]
        claims = self.fs.read(base + "/claims.json")["claims"]
        findings = self.fs.read(base + "/checks.json")
        answer = render_answer(self.fs, s["original"])
        deck = s["deck"]
        q = get_q(s)
        assessment = self.ai.ask(
            "assess",
            Assessment,
            "对照核查结果，反馈给学习者。只为本次回答实质涉及的条件生成 marks，question 用 Q 编号，"
            "criterion 和 finding 从 1 开始。met 必须附用户本轮连续原话 quote 和支持它的 supported 判断编号。"
            "仅凭系统讲解、质疑内容或未获支持的猜测不可达标。无需重复已掌握条件，除非新证据推翻。"
            "允许同一原话覆盖其他题，remaining 可按题号给出仅针对剩余条件的追问。"
            "feedback 用第二人称说明正确处和最关键的证据、变化或更正，不提问。followup 仅给一个关键追问，"
            "连续卡住需换例子。无法核查核心事实才标 blocked_by_evidence。仅在不理解基础概念确实阻塞时给一个"
            "prerequisite 问题。无关但有价值的旁支可写 extension。不要为了凑数加题。",
            {
                "active": s["current"],
                "answer": answer,
                "claims": claims,
                "findings": findings,
                "criteria": {k: context(v) for k, v in deck.items()},
                "goal": s["goal"],
                "stalls": q["stalls"],
                "style": self.config["context"],
                "previous": [render_answer(self.fs, h) for h in q["history"][-2:]],
                "objection": s["argument"] if s["action"] == "review" else "",
            },
        )
        accepted = []
        for m in assessment["marks"]:
            target = deck.get(m["question"])
            if not target or not 1 <= m["criterion"] <= len(target["criteria"]):
                continue
            if m["status"] == "met":
                n = m["finding"]
                if (
                    not 1 <= n <= len(findings)
                    or findings[n - 1]["verdict"] != "supported"
                    or not same_quote(m["quote"], answer)
                ):
                    continue
            m.update(record=base, answer_ref=s["original"])
            accepted.append(m)
        assessment["marks"] = accepted
        self.fs.write(base + "/assessment.json", assessment)
        return {}

    def check_blockers(self, s):
        base = s["folder"]
        data = self.fs.read(base + "/assessment.json")
        findings = self.fs.read(base + "/checks.json")
        claims = self.fs.read(base + "/claims.json")["claims"]
        key = [f["verdict"] for c, f in zip(claims, findings) if c["key"]]
        blocking = any(v in ("partial", "contradicted") for v in key)
        unknown = "unresolved" in key or data["blocked_by_evidence"]
        deck = deepcopy(s["deck"])
        touched = {s["current"]}
        active = deck[s["current"]]
        if blocking or unknown:
            active["blocker"] = base
        elif any(m["status"] == "met" and m["question"] == s["current"] for m in data["marks"]):
            active.pop("blocker", None)
        if s["action"] == "review":
            for k, q in deck.items():
                for i, m in list(q["marks"].items()):
                    if m["answer_ref"] == s["original"]:
                        del q["marks"][i]
                        touched.add(k)
        for mark in data["marks"]:
            k = mark["question"]
            q = deck[k]
            i = str(mark["criterion"])
            if mark["status"] == "missing" and i in q["marks"]:
                continue
            if k != s["current"] and mark["status"] != "met" and mark["status"] != "disputed":
                continue
            q["marks"][i] = mark
            touched.add(k)
        for k in touched:
            q = deck[k]
            complete = all(
                q["marks"].get(str(i), {}).get("status") == "met"
                for i in range(1, len(q["criteria"]) + 1)
            )
            if complete and not q.get("blocker"):
                q.update(status="converged", next="")
            elif q["status"] == "converged":
                q.update(status="ready", next="")
            if k != s["current"] and q["status"] != "converged" and data["remaining"].get(k):
                q["next"] = data["remaining"][k]
        current = deck[s["current"]]
        if s["action"] != "review":
            current["history"].append(base)
        else:
            current.setdefault("reviews", []).append(base)
        current["last"] = base
        if unknown:
            current["status"] = "unresolved"
        elif current["status"] != "converged":
            current["status"] = "ready"
        return {"deck": deck}

    def route_round(self, s):
        base = s["folder"]
        data = self.fs.read(base + "/assessment.json")
        deck = deepcopy(s["deck"])
        q = deck[s["current"]]
        before = self.fs.read(base + "/before.json")

        def met(item):
            return sum(m["status"] == "met" for m in item["marks"].values())

        q["stalls"] = 0 if met(q) > before["met"] else q["stalls"] + 1
        result = {"converged": "converge", "unresolved": "defer_evidence"}.get(
            q["status"], "ask_again"
        )
        q["next"] = data["followup"] or q["prompt"]
        if q["status"] == "converged":
            q["next"] = ""
        if result == "ask_again" and q["stalls"] >= 2:
            result = "change_strategy"
        for field in ("prerequisite", "extension"):
            prompt = data[field]
            if not prompt or any(prompt == item["prompt"] for item in deck.values()):
                continue
            pre = field == "prerequisite"
            if pre and (result != "change_strategy" or q.get("depth", 0) >= 2 or q.get("inserted")):
                continue
            k = allocate(deck, s["archive"])
            deck[k] = fresh(
                prompt,
                [base],
                ["能用自己的话解释并应用到原题"],
                "来自 " + s["current"],
                requires=[],
                optional=not pre,
                refs=q["refs"],
                boundary="仅限原题所需的解释",
                depth=q.get("depth", 0) + 1,
            )
            if pre:
                q["requires"].append(k)
                q["inserted"] = True
                result = "insert_prerequisite"
        self.fs.write(
            base + "/evaluation.json",
            {
                "result": result,
                "marks": q["marks"],
                "status": q["status"],
                "stalls": q["stalls"],
                "plan": s["version"],
            },
        )
        return {"deck": deck, "result": result}

    def measure_progress(self, s):
        q = get_q(s)
        self.fs.write(
            s["folder"] + "/before.json",
            {"met": sum(m["status"] == "met" for m in q["marks"].values())},
        )
        return {}

    def archive_round(self, s):
        base = s["folder"]
        data = self.fs.read(base + "/assessment.json")
        checks = self.fs.read(base + "/checks.json")
        citations = list(dict.fromkeys(c["location"] for f in checks for c in f["citations"]))
        suffix = {
            "converge": "本题已收敛。",
            "defer_evidence": "关键证据不足，先暂存，不计为掌握。",
            "change_strategy": "试着换个角度。可以说「给点提示」「直接告诉我答案」或「暂存」。",
            "insert_prerequisite": "先补一个必要的前置问题。",
        }.get(s["result"], "")
        lines = [data["feedback"]]
        if citations:
            lines.append("依据 · " + " / ".join(citations[:3]))
        lines.extend([suffix, *self.fs.read(base + "/evidence.json")["failures"]])
        message = "\n".join(filter(None, lines))
        self.fs.write(base + "/feedback.md", message)
        self.fs.write(
            base + "/commit.json",
            {
                "ticket": s["ticket"],
                "submission": s["submission"],
                "original": s["original"],
                "source": s["source"],
                "plan": s["version"],
                "decision": {"message": message, "deck": s["deck"], "result": s["result"]},
                "files": sorted(
                    f.name for f in (self.fs.root / base).iterdir() if f.name != "commit.json"
                ),
            },
        )
        return {"message": message, "action": "after"}
