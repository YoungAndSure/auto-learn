"""The graph owns material acquisition. Remote chat work is delegated through interrupt()."""

import re

from .materials import Library, source

SHELL = re.compile(
    r"(?:x|twitter|sign in|log in|登录|请登录|加载中|loading|access denied|403 forbidden|"
    r"just a moment|something went wrong|enable javascript|javascript is not available)[.。…!！ ]*",
    re.IGNORECASE,
)
TRUNCATION = re.compile(
    r"(?:显示更多|展开全文|登录后查看全文|阅读全文|付费解锁|"
    r"show more|read more|continue reading|sign in to continue|…|\.\.\.)\s*$",
    re.IGNORECASE,
)


def inspect_material(fs, manifest, origin, completeness, note):
    units = manifest["units"]
    chunks = [fs.read(u["ref"]) for u in units]
    size = sum(map(len, chunks))
    preview = chunks[0].strip()[:100] if chunks else ""
    reasons = []
    status = "ready"
    if (
        not any(c.strip() for c in chunks) and not any(u.get("images") for u in units)
    ) or completeness == "unavailable":
        status = "missing"
        reasons.append("没有取得可阅读的正文")
    elif len(chunks) == 1 and (
        SHELL.fullmatch(chunks[0].strip())
        or re.fullmatch(r"https?://\S+", chunks[0].strip(), re.IGNORECASE)
    ):
        status = "missing"
        reasons.append("只拿到网站标识、链接或访问提示，没有正文")
    else:
        if completeness in ("partial", "unknown"):
            reasons.append(
                "只取得部分材料" if completeness == "partial" else "无法确认是否包含全文"
            )
        if origin.startswith("https://") and size < 80:
            reasons.append("网页正文很短，可能只有标题或摘要")
        if TRUNCATION.search(chunks[-1].strip()):
            reasons.append("末尾可能被截断")
        if manifest["failed"]:
            reasons.append(f"有 {len(manifest['failed'])} 项未能读取")
        if reasons:
            status = "uncertain"
    return {
        "status": status,
        "origin": origin,
        "characters": size,
        "preview": preview,
        "reported": completeness,
        "note": note,
        "reasons": reasons,
    }


def notice(report):
    lines = ["材料检查 · " + "，".join(report["reasons"]) + "。"]
    if report["note"]:
        lines.append(report["note"])
    if report["preview"]:
        lines.append(f"收到 {report['characters']} 个字符。开头是「{report['preview']}」")
    if report["status"] == "uncertain":
        lines.append(
            "要仅按现有内容分析，还是换一份材料？回复「继续分析」，或发新链接、文件或正文。"
        )
    else:
        lines.append("请重新提供链接、文件或正文。也可以回复「重新获取」重试原链接。")
    return "\n\n".join(lines)


class Material:
    def __init__(self, fs, config):
        self.fs, self.config = fs, config

    def request_material(self, s):
        origin = s.get("origin") or self.config["source"]
        if self.config.get("chat") and origin.startswith("https://"):
            return {
                "phase": "acquire",
                "origin": origin,
                "current": "",
                "message": "需要 Codex 获取原始材料。",
            }
        return {"phase": "read", "origin": origin}

    def inspect_material(self, s):
        base = source(s)
        origin = s["origin"]
        library = Library(self.fs, s["source"])
        book = self.config.get("kind") == "book"
        note = ""
        quality = "unknown" if origin.startswith("https://") else "complete"
        if s["phase"] == "acquire":
            delivery = self.fs.read(s["submission"])["material"]
            quality = delivery["completeness"]
            note = delivery["note"]
            library.ingest(
                delivery["source"] or origin,
                book,
                None if delivery["source"] else delivery["article"],
            )
        else:
            if self.config.get("chat") and origin.startswith("https://"):
                raise ValueError("聊天任务的链接必须先交给 Codex 获取。")
            library.ingest(origin, book)
        manifest = self.fs.read(base + "/manifest.json")
        if book and library.deferred():
            report = {
                "origin": origin,
                "reported": quality,
                "note": note,
                "characters": 0,
                "preview": "",
                "status": {"complete": "ready", "unavailable": "missing"}.get(quality, "uncertain"),
                "reasons": [] if quality == "complete" else ["原始材料的完整性尚未确认"],
            }
        else:
            report = inspect_material(self.fs, manifest, origin, quality, note)
            if book and report["status"] != "missing" and library.headings_only():
                report.update(status="missing", reasons=["仅取得目录或标题，没有正文"])
        self.fs.write(base + "/receipt.json", report)
        if report["status"] != "ready":
            return {"phase": "material", "current": "", "message": notice(report)}
        return self.accept(s)

    def accept(self, s):
        return {"phase": "read", "message": "", "action": "refresh" if s["deck"] else "new"}

    def respond(self, s, receipt):
        text = receipt["text"].strip()
        if receipt.get("material"):
            if s["phase"] == "material":
                origin = receipt["material"]["source"]
                if not origin:
                    origin = str(self.fs.root / f"replacement-{s['source'] + 1}.md")
                    self.fs.write(origin, receipt["material"]["article"])
                return {**self.replace(s, origin), "action": "inspect", "phase": "acquire"}
            return {"action": "inspect"}
        if text in ("暂停", "今天先到这儿", "/pause"):
            return {"action": "paused", "message": "已暂停，等待你确认材料。"}
        if text in ("结束学习", "结束整个任务", "/end"):
            return {"action": "end", "message": ""}
        link = re.fullmatch(
            r"(?:换成|换链接|新链接|改用|重新提供链接)?[：: ]*(https://[^\s]+)", text
        )
        if text in ("重新获取", "重新阅读材料", "/refresh") or link:
            return self.replace(s, link[1] if link else s["origin"])
        if s["phase"] == "acquire":
            return {"action": "show"}
        base = source(s)
        report = self.fs.read(base + "/receipt.json")
        if (
            text.rstrip("。！!")
            in (
                "继续",
                "继续分析",
                "继续就这个材料进行分析",
                "就现有材料分析",
                "按现有材料继续",
                "仅按现有内容分析",
                "按现有材料分析",
                "就用这份材料",
                "就用现有的",
                "继续学习",
            )
            and report["status"] == "uncertain"
        ):
            self.fs.write(
                base + "/consent.json",
                {"submission": s["submission"], "ticket": s["ticket"], "scope": "received_only"},
            )
            return {**self.accept(s), "action": "accepted", "limited": True}
        if text == "重新提供链接":
            return {"action": "show", "message": "请发新的链接、文件或正文。"}
        return {"action": "show", "message": notice(report)}

    def replace(self, s, origin):
        return {
            "action": "refresh",
            "phase": "read",
            "origin": origin,
            "unit_base": "",
            "source": s["source"] + 1,
            "previous_source": s.get("previous_source", s["source"])
            if s["phase"] in ("material", "acquire")
            else s["source"],
            "version": s["version"] + 1,
            "current": "",
            "message": "",
            "limited": False,
        }


def invalid_legacy(fs, state, config):
    """Only pre-gate, unstarted chat plans with an unusable web snapshot need repair."""
    url = config["source"]
    if not (
        config.get("chat")
        and state.get("phase") == "plan"
        and not state.get("origin")
        and url.startswith("https://")
        and not any(q["history"] for q in state["deck"].values())
    ):
        return False
    manifest = fs.read(source(state) + "/manifest.json")
    return inspect_material(fs, manifest, url, "complete", "")["status"] != "ready"
