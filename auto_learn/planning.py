"""Reading and question planning. Each exported step returns a partial graph update."""

import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .contracts import Ideas, Map, Note, Plan
from .sources import Reader, terms
from .storage import encode


def source(s):
    return f"sources/S01/v{s['source']}"


def plan(s):
    return f"plans/v{s['version']}"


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

    def extract_units(self, s):
        Reader(self.fs, source(s)).read(self.config["source"])
        return {}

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
            if role == "author":
                payload["anchors"] = {
                    uid: self.fs.read(f"{source(s)}/units/{uid}.json")["anchors"]
                    for line in material["lines"]
                    for uid in line["sources"]
                }
            if role != "author":
                payload.update(
                    goal=s["goal"],
                    questions=self.config["questions"] + s["extra"],
                    background=self.config["context"],
                )
            task = {
                "author": "独立还原作者最想回答的几个问题，覆盖每条主线。explicit 仅表示作者明说，推断设为 false。每题必须附来源。明说需附 anchors 中的对应原话 excerpt。不要引入未提及的议题。",
                "learner": "从用户目标和疑惑提取可迁移、可观察的能力问题，缺省目标时围绕理解材料。不把疑问当断言。",
                "research": "找出必要前提、证据缺口、替代解释或最小应用题，理由说明它影响什么。",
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
        for role in ("author", "learner", "research"):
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
        for i, q in enumerate(self.config["questions"] + s["extra"], 1):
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
                if any(
                    n < 1 or n >= i or out["questions"][n - 1]["optional"] for n in q["requires"]
                ):
                    raise ValueError("requires 只能引用前面的必修题，使用从 1 开始的整数")
                used.update(q["origins"])
            if not any(k.startswith("A") for k in used) or not any(
                not q["optional"] for q in out["questions"]
            ):
                raise ValueError("需要作者问题以及至少一道核心题")
            if any(k.startswith("U") and k not in used for k in candidates):
                raise ValueError("所有 U 编号均需对应问题")

        result = self.ai.ask(
            "plan",
            Plan,
            "生成精简学习路径。goal 优先遵从用户目标，否则拟定可验证目标。合并同义问题，保留候选编号 origins，"
            "A 作者 L 学习者 R 研究者 U 用户原话。所有 U 都要保留，除非目标明确排除均为核心。"
            "作者主线至少一题，外围问题 optional=true。短文聚焦一两道核心题，推断出的边角反例一律放在备选。不要重复提问。一般 1–4 道核心题，可一题解决时别拆。"
            "每题 criteria 写 1–3 个必要且能通过回答核实的能力；boundary 写不展开什么。"
            "requires 仅填必须先学的前面核心题序号（从 1 起），无则 []。有旧题时尽量原样保留仍适用的题干和条件。"
            "已有认知 seed 明确回答了哪题就在 seed_question 填序号，否则填 0。",
            {
                "goal": s["goal"],
                "context": self.config["context"],
                "candidates": candidates,
                "seed": "" if s.get("seed_used") else self.config["seed"],
                "previous": [(q["prompt"], q["criteria"]) for q in s["deck"].values()],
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
        if s["action"] == "refresh":
            oldbase = source({**s, "source": s["source"] - 1})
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
            if match and s["action"] == "refresh":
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
