"""Reading and question planning. Each exported step returns a partial graph update."""

import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .contracts import Ideas, Map, Note, Plan
from .sources import terms
from .storage import encode


def root_source(s):
    return f"sources/S01/v{s['source']}"


def source(s):
    return s.get("unit_base") or root_source(s)


def questions(s, config):
    return s.get("unit_input", {}).get("questions", config["questions"] + s["extra"])


def plan(s):
    prefix = s["unit_base"] + "/" if s.get("unit_base") else ""
    return f"{prefix}plans/v{s['version']}"


def fresh(question, origins, criteria, why, **fields):
    return dict(
        prompt=question,
        origins=origins,
        criteria=criteria,
        why=why,
        status="ready",
        history=[],
        marks={},
        next="",
        stalls=0,
        **fields,
    )


def allocate(deck, archive):
    return f"Q{1 + max((int(k[1:]) for k in [*deck, *archive]), default=0):02d}"


def require_refs(ids, allowed):
    if not set(ids) <= set(allowed):
        raise ValueError(f"无效的来源编号 {set(ids) - set(allowed)}，必须使用输入中的编号")


class Planning:
    def __init__(self, fs, ai, config):
        self.fs, self.ai, self.config = fs, ai, config

    def read_units(self, s):
        base = source(s)
        units = self.fs.read(base + "/manifest.json")["units"]
        if not units:
            raise ValueError(f"没有可读取的文本，请检查 {base}/manifest.json（扫描件需要先 OCR）")

        def read(unit):
            ref = f"{base}/units/{unit['id']}.json"
            if self.fs.exists(ref):
                return
            # Keep the unit number out of the cache key so unchanged units can be reused.
            note = self.ai.ask(
                "read",
                Note,
                "阅读全部片段，200 字内概述作者的论证或代码关系、依据与限制。questions 列出至多三个核心问题，"
                "anchors 为至多三个简短关键原句或符号，确实没有就给空列表。明确区分实现和意图推断。",
                {"location": unit["at"], "text": self.fs.read(unit["ref"])},
            )
            self.fs.write(ref, note)

        with ThreadPoolExecutor(max_workers=self.config.get("jobs", 2)) as pool:
            print(
                f"将逐段阅读 {len(units)} 个片段，已完成的片段会复用。", file=sys.stderr, flush=True
            )
            for index, _ in enumerate(pool.map(read, units), 1):
                if index % 10 == 0 or index == len(units):
                    print(f"阅读进度 {index}/{len(units)}", file=sys.stderr, flush=True)
        return {}

    def audit_coverage(self, s):
        base = source(s)
        manifest = self.fs.read(base + "/manifest.json")
        index = {}
        for unit in manifest["units"]:
            index[unit["id"]] = sorted(terms(unit["at"] + " " + self.fs.read(unit["ref"])))
        self.fs.write(base + "/index.json", index)
        self.fs.write(
            base + "/coverage.json",
            {"read": list(index), "excluded": manifest["excluded"], "failed": manifest["failed"]},
        )
        return {}

    def merge_structure(self, s):
        base = source(s)
        units = self.fs.read(base + "/manifest.json")["units"]
        docs = [
            {"id": u["id"], "at": u["at"], **self.fs.read(f"{base}/units/{u['id']}.json")}
            for u in units
        ]
        valid = {u["id"] for u in units}

        def check(output):
            for line in output["lines"]:
                require_refs(line["sources"], valid)

        def summarize(batch):
            return self.ai.ask(
                "map",
                Map,
                "汇总作者要解决的问题、论证路径、关键机制和适用范围。区分明说与推测，形成至多六条主线。"
                "sources 必须引用输入提供的 S 编号，不能自创。每条主线至多三个代表性位置。",
                batch,
                check,
            )

        while len(docs) > 1 and len(encode(docs)) > 16000:
            docs = [summarize(docs[i : i + 8]) for i in range(0, len(docs), 8)]
        result = summarize(docs)
        self.fs.write(base + "/map.json", result)
        lines = [f"- {line['topic']} ({', '.join(line['sources'])})" for line in result["lines"]]
        self.fs.write(base + "/map.md", result["overview"] + "\n\n" + "\n".join(lines))
        return {}

    def perspective(self, role):
        def build(s):
            material = self.fs.read(source(s) + "/map.json")
            payload = {"material": material}
            if role == "learner":
                payload.update(s.get("unit_input", {}))
            if s.get("limited"):
                payload["scope"] = (
                    "用户只分析收到的片段。只依据该范围出题，不推断缺失内容，不把取材缺口设为学习题。"
                )
            if role == "author":
                payload["anchors"] = {
                    uid: self.fs.read(f"{source(s)}/units/{uid}.json")["anchors"]
                    for line in material["lines"]
                    for uid in line["sources"]
                }
            if role == "learner":
                payload.update(
                    goal=s["goal"],
                    questions=questions(s, self.config),
                    background=self.config["context"],
                    seed="" if s.get("seed_used") else self.config["seed"],
                    progress=[
                        {
                            "question": q["prompt"],
                            "status": q["status"],
                            "confirmed": [
                                m["quote"] for m in q["marks"].values() if m["status"] == "met"
                            ],
                            "latest": self.fs.read(q["history"][-1] + "/cognition.md")[:1200]
                            if q["history"]
                            else "",
                            "remaining": q["next"] if q["status"] != "converged" else "",
                        }
                        for q in s["deck"].values()
                    ],
                )
            task = {
                "author": "独立还原作者最想回答的几个问题，覆盖每条主线。explicit 仅表示作者明说，推断设为 false。每题必须附来源。明说需附 anchors 中的对应原话 excerpt。不要引入未提及的议题。",
                "learner": "比较用户目标、疑惑、初始认知 seed 与进度 progress。依据原话、已证实能力和剩余疑点，"
                "找出最值得验证的理解差距、必要前提或应用问题，reason 说明依据。缺省目标时围绕理解材料。"
                "不要把疑问当断言、猜测当掌握，也不要重复考查已掌握部分。没有认知记录就保留未知。",
            }[role]
            valid = {u for line in material["lines"] for u in line["sources"]}

            def validate(out):
                for item in out["items"]:
                    require_refs(item["sources"], valid)
                    if role == "author" and not item["sources"]:
                        raise ValueError("作者问题必须引用 S 编号")

            out = self.ai.ask(
                role, Ideas, task + " 产生少量问题，不剧透，sources 填 S 编号。", payload, validate
            )
            if role == "learner":
                for item in out["items"]:
                    item.update(explicit=False, excerpt="")
            if role == "author":
                for item in out["items"]:
                    if not item["excerpt"] or not any(
                        item["excerpt"] in self.fs.read(f"{source(s)}/units/{uid}.txt")
                        for uid in item["sources"]
                    ):
                        item.update(explicit=False, excerpt="")
            self.fs.write(f"{plan(s)}/candidates/{role}.json", out["items"])
            return {}

        return build

    def merge_candidates(self, s):
        base = plan(s)
        candidates = {}
        for role in ("author", "learner", "industry"):
            for i, item in enumerate(self.fs.read(f"{base}/candidates/{role}.json"), 1):
                candidates[role[0].upper() + str(i)] = item
        for i, line in enumerate(self.fs.read(source(s) + "/map.json")["lines"], 1):
            if not any(
                set(c["sources"]) & set(line["sources"])
                for k, c in candidates.items()
                if k.startswith("A")
            ):
                candidates[f"AUTO{i}"] = {
                    "prompt": f"如何理解「{line['topic']}」？",
                    "sources": line["sources"],
                    "explicit": False,
                    "reason": "补齐未覆盖主线",
                }
        for i, q in enumerate(questions(s, self.config), 1):
            candidates[f"U{i}"] = {"prompt": q, "sources": [], "reason": "用户原话"}
        self.fs.write(base + "/candidates.json", candidates)
        return {}

    def define_criteria(self, s):
        base = plan(s)
        candidates = self.fs.read(base + "/candidates.json")

        def validate(out):
            used = set()
            for i, q in enumerate(out["questions"], 1):
                require_refs(q["origins"], candidates)
                if any(k.startswith("I") for k in q["origins"]) and (
                    q["prompt"].count("？") + q["prompt"].count("?") > 1
                ):
                    raise ValueError("含业界视角的题只问一个关键问题，不拼接多个追问")
                if any(
                    n < 1 or n >= i or out["questions"][n - 1]["optional"] for n in q["requires"]
                ):
                    raise ValueError("requires 只能引用前面的必修题，使用从 1 开始的整数")
                if not q["optional"] and all(
                    k.startswith("I") and candidates[k]["discussion"] for k in q["origins"]
                ):
                    raise ValueError("仅来自社区讨论的题只能备选")
                used.update(q["origins"])
            relevant = {
                k for k, v in candidates.items() if k.startswith("I") and not v["discussion"]
            }
            if relevant and not relevant.intersection(used):
                raise ValueError(
                    "至少合并一个有材料依据、与目标相关的业界问题，保留 I 编号，可备选"
                )
            if not any(k.startswith("A") for k in used) or not any(
                not q["optional"] for q in out["questions"]
            ):
                raise ValueError("需要作者问题以及至少一道核心题")
            if any(k.startswith("U") and k not in used for k in candidates):
                raise ValueError("所有 U 编号均需对应问题")

        result = self.ai.ask(
            "plan",
            Plan,
            "生成精简学习路径。有 objective 时只为当前单元拆题，以它为本次学习范围。prior_evidence 是已核验的原话，避免重复提问，注意适用边界。goal 优先遵从用户目标，否则拟定可验证目标。合并同义问题，保留候选编号 origins，"
            "A 作者 L 学习者 I 业界 U 用户原话。所有 U 都要保留，除非目标明确排除均为核心。"
            "优先选出用户理解缺口、作者主线、业界重要关注点的交集。若存在有原始依据的 I 题，至少保留一个"
            "相关 I 编号，优先并入已有题，也可备选。仅源于讨论 discussion 的题只能备选。"
            "业界资料仅用于选题，验收只考材料能回答的部分，尊重 boundary，不要求掌握外部观点或材料空白。"
            "每题只问一个关键问题。合并只合并同一能力，不串联多个追问，不预设材料已解决某个问题。"
            "优先让用户用材料证据检验自己的理解，尤其只覆盖部分时问能推出什么。不要另加数字、场景、"
            "故障诊断等题外要求。why 区分材料原话和推断，只有经核对的作者原文才可称为作者明说。"
            "结合 progress 保留仍有效的已掌握题，避免换种问法重考。没有证据不要虚构用户的水平。"
            "作者主线至少一题，外围问题 optional=true。短文聚焦一两道核心题，推断出的边角反例一律放在备选。不要重复提问。一般 1–4 道核心题，可一题解决时别拆。"
            "不预设用户已通读材料。题目能从已有经验切入，不把找原句、背术语、列举细节作为达标条件。"
            "除非用户明确要练习查证，举证由教练完成，用户解释关键事实或因果即可。"
            "每题 criteria 写 1–3 个必要且能通过回答核实的能力；boundary 写不展开什么。"
            "requires 仅填必须先学的前面核心题序号（从 1 起），无则 []。有旧题时尽量原样保留仍适用的题干和条件。"
            "已有认知 seed 明确回答了哪题就在 seed_question 填序号，否则填 0。",
            {
                "goal": s["goal"],
                "context": self.config["context"],
                **s.get("unit_input", {}),
                "candidates": candidates,
                **(
                    {"scope": "只分析当前片段，禁止把材料缺失当成考题。"}
                    if s.get("limited")
                    else {}
                ),
                "seed": "" if s.get("seed_used") else self.config["seed"],
                "progress": [
                    {k: q[k] for k in ("prompt", "criteria", "status")} for q in s["deck"].values()
                ],
            },
            validate,
        )
        self.fs.write(base + "/draft.json", result)
        return {}

    def map_coverage(self, s):
        base = plan(s)
        result = self.fs.read(base + "/draft.json")
        candidates = self.fs.read(base + "/candidates.json")
        old = deepcopy(s["deck"])
        archive = deepcopy(s["archive"])
        deck, links = {}, {}
        review = []
        if s["deck"] and s["action"] in ("refresh", "accepted"):
            oldbase = source({**s, "source": s.get("previous_source", s["source"] - 1)})
            previous = {
                u["id"]: u["hash"] for u in self.fs.read(oldbase + "/manifest.json")["units"]
            }
            current = {
                u["id"]: u["hash"] for u in self.fs.read(source(s) + "/manifest.json")["units"]
            }
        for item in result["questions"]:
            match = next(
                (
                    k
                    for k, q in old.items()
                    if q["prompt"] == item["prompt"] and q["criteria"] == item["criteria"]
                ),
                None,
            )
            key = match or allocate({**old, **deck}, archive)
            ids = list(deck)
            required = [ids[i - 1] for i in item["requires"]]
            refs = sorted({r for c in item["origins"] for r in candidates[c]["sources"]})
            q = (
                old.pop(key)
                if match
                else fresh(item["prompt"], item["origins"], item["criteria"], item["why"])
            )
            if match and s["action"] in ("refresh", "accepted"):
                used = set(q["refs"])
                for mark in q["marks"].values():
                    checks = self.fs.read(mark["record"] + "/checks.json")
                    used.update(
                        c["source"]
                        for f in checks
                        for c in f["citations"]
                        if c["source"].startswith("S")
                    )
                if (
                    not used
                    or set(q["refs"]) != set(refs)
                    or any(current.get(uid) != previous.get(uid) for uid in used)
                    or any(k in review for k in required)
                ):
                    q.pop("teaching", None)
                    q.pop("discrepancies", None)
                    q.pop("blocker", None)
                    q.update(status="ready", marks={}, next="", stalls=0)
                    review.append(key)
            q.update(**{**item, "requires": required}, refs=refs)
            deck[key] = q
            for origin in q["origins"]:
                links.setdefault(origin, []).append(key)
        archive.update(old)
        coverage = []
        for k, c in candidates.items():
            label = ("作者明说" if c.get("explicit") else "作者推断") if k.startswith("A") else k
            to = ", ".join(links[k]) if k in links else "暂缓，当前目标无需单独验证"
            coverage.append(f"- {label} {c['prompt']} {' '.join(c['sources'])} → {to}")
        self.fs.write(base + "/coverage.md", "\n".join(coverage))
        self.fs.write(base + "/questions.json", deck)
        goal = s["goal"] or result["goal"]
        self.fs.write(
            base + "/goals.json",
            {
                "goal": goal,
                "inferred": not s["goal"],
                "outcomes": {k: q["criteria"] for k, q in deck.items() if not q["optional"]},
            },
        )
        change = (
            "新增 "
            + " ".join(k for k in deck if k not in s["deck"])
            + "，沿用 "
            + " ".join(k for k in deck if k in s["deck"])
            + "，归档 "
            + " ".join(old)
        )
        if review:
            change += "，需复核 " + " ".join(review)
        self.fs.write(base + "/changes.md", change)
        seed = result["seed_question"]
        first = (
            list(deck)[seed - 1]
            if self.config["seed"] and not s.get("seed_used") and 0 < seed <= len(deck)
            else ""
        )
        return {
            "deck": deck,
            "archive": archive,
            "goal": goal,
            "phase": "plan",
            "current": first,
            "message": change if s["version"] > 1 else "",
            "action": "preview",
        }
