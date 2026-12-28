"""JSON handoff between a conversational tutor and the progress graph."""

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from . import conversations
from .agents import CodexLaunchDenied
from .capture import receive
from .curriculum import overview
from .discussion import guidance
from .industry import Publication
from .journal import StaleRecord, record, replay
from .materials import Library, Reference, visible
from .research import rank_documents
from .runtime import create, reindex_available, run
from .session import handoff, parse
from .storage import Files, digest, encode
from .strategies import STRATEGIES


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Start(Request):
    op: Literal["start"]
    source: str = ""
    article: str = ""
    kind: Literal["book", "article", "auto"] = "auto"
    mode: str | None = None
    start_at: str = ""
    end_at: str = ""
    goal: str = ""
    questions: list[str] = Field(default_factory=list)
    industry: bool = True
    seed: str = ""
    context: str = ""

    @model_validator(mode="after")
    def one_material(self):
        if bool(self.source.strip()) == bool(self.article.strip()):
            raise ValueError("请提供一份材料")
        if self.mode is not None and self.mode not in STRATEGIES:
            raise ValueError("未知学习模式")
        if self.kind == "article" and (self.mode or self.start_at or self.end_at):
            raise ValueError("文章不需要指定书籍模式")
        if self.mode in ("question", "goal") and not (
            self.goal.strip() or any(q.strip() for q in self.questions)
        ):
            raise ValueError("请提供一个具体问题或学习目标")
        return self


class Listing(Request):
    op: Literal["list"]


class Resume(Request):
    op: Literal["resume"]
    session: str = Field(pattern=r"^[a-f0-9]{16}$")


class Outline(Resume):
    op: Literal["outline"]


class Reindex(Resume):
    op: Literal["reindex"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")


class Catalog(Resume):
    op: Literal["catalog"]
    material_id: str = Field(default="S01", pattern=r"^S[0-9]{2,8}$")
    version: int | None = Field(default=None, ge=1)


class Access(Resume):
    op: Literal["read", "locate", "overview"]
    material: Reference
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=4, ge=1, le=10)


class Attach(Resume):
    op: Literal["attach"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    source: str


class Send(Resume):
    op: Literal["send"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    text: str = Field(min_length=1)
    sources: list[Publication] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def only_review(self):
        if self.sources and parse(self.text)[0] != "review":
            raise ValueError("只有复核命令可以附带补充证据")
        return self


class Turn(Request):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, pattern=r"\S")


class Distill(Resume):
    op: Literal["distill"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")


class Record(Resume):
    op: Literal["record"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    offset: int = Field(ge=0)
    turns: list[Turn] = Field(min_length=1)
    prepared: bool = False

    @model_validator(mode="after")
    def prepared_reply(self):
        if self.prepared and (len(self.turns) != 1 or self.turns[0].role != "assistant"):
            raise ValueError("待发送的公开回复只能包含一条助手消息")
        return self


class Replay(Resume):
    op: Literal["replay"]
    topic: str = Field(default="", pattern=r"^(Q[0-9]+)?$")
    start: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)


class Sync(Resume):
    op: Literal["sync"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    turns: list[Turn] | None = Field(default=None, min_length=1)
    offset: int | None = Field(default=None, ge=1)
    sources: list[Publication] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def one_input(self):
        if (self.turns is None) == (self.offset is None):
            raise ValueError("请选择已记录的讨论或直接提交原话")
        return self


class Lookup(Resume):
    scope: Literal["unit", "book"] = "unit"
    op: Literal["lookup"]
    query: str = Field(min_length=1)


class Survey(Resume):
    op: Literal["survey"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    sources: list[Publication] = Field(max_length=8)
    gaps: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=8
    )

    @model_validator(mode="after")
    def explain_missing(self):
        if not self.sources and not self.gaps:
            raise ValueError("未取得来源时需说明检索缺口")
        return self


class Supply(Resume):
    op: Literal["supply"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    article: str = ""
    source: str = ""
    browser_form: bool = False
    completeness: Literal["complete", "partial", "unknown", "unavailable"] = "unknown"
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_body(self):
        count = sum([bool(self.article.strip()), bool(self.source), self.browser_form])
        if count != int(self.completeness != "unavailable"):
            raise ValueError("请选择一种交付方式")
        if self.source and not Path(self.source).is_absolute():
            raise ValueError("只能交付本地文件或目录，不能再次传入 URL")
        return self


PROTOCOL = TypeAdapter(
    Annotated[
        Start
        | Outline
        | Catalog
        | Reindex
        | Access
        | Attach
        | Listing
        | Resume
        | Send
        | Supply
        | Survey
        | Sync
        | Lookup
        | Record
        | Replay
        | Distill,
        Field(discriminator="op"),
    ]
)


def start_session(req, home, sid):
    root = home / sid
    if req.article:
        source = str(root / "article.md")
    elif req.source.startswith("https://"):
        source = req.source
    else:
        path = Path(req.source).expanduser()
        if not path.is_absolute() or not path.exists():
            raise ValueError("请提供可读取的材料。")
        source = str(path.resolve())
    # Agent policy is owned by the host. No inbound chat field can override it.
    book = (
        req.kind == "book"
        or req.mode
        or req.start_at
        or req.end_at
        or (req.kind == "auto" and source.lower().split("?")[0].endswith((".epub", ".pdf")))
    )
    cfg = {
        "kind": "book" if book else "article",
        "mode": req.mode,
        "start_at": req.start_at,
        "end_at": req.end_at,
        "id": sid,
        "chat": True,
        "industry": req.industry,
        "source": source,
        "goal": req.goal,
        "questions": req.questions,
        "context": req.context,
        "seed": req.seed,
        "direct": False,
        "web": False,
        "references": [],
        "provider": os.environ.get("LEARN_CHAT_AGENT", "codex"),
        "model": os.environ.get("LEARN_CHAT_MODEL", "default"),
    }
    fs = create(root, cfg)
    if req.article:
        fs.write("article.md", req.article)
    return fs


def launch_recovery(fs, req, sid):
    # A transition can fail before the input is stored (e.g. distilling on
    # pause), or inside the graph after the receipt has already been saved.
    # Never echo input, host paths, or executable commands into this response.
    replay = isinstance(req, Distill) or (
        isinstance(req, (Send, Supply, Survey, Sync))
        and not fs.exists(f"runtime/inbox/{digest(req.ticket)}.json")
    )
    return {
        "ok": False,
        "session": sid,
        "error": "permission",
        "reason": "codex_launch_denied",
        "next": "request_host_permission",
        "recovery": "retry_original" if replay else "resume",
        "message": "宿主限制了图内 Codex 启动。请通过宿主申请本次执行权限，沿用原项目。",
    }


def dispatch(payload, home):
    req = PROTOCOL.validate_python(payload)
    home = Path(home).expanduser().resolve()
    if isinstance(req, Listing):
        sessions = []
        for path in sorted(home.glob("*/session.json")):
            if path.parent.is_symlink():
                continue
            fs = Files(path.parent)
            cfg = fs.read("session.json")
            if cfg.get("chat"):
                event = fs.last_event() or {}
                sessions.append(
                    {
                        "session": path.parent.name,
                        **(
                            {"reindex_ticket": event["ticket"]}
                            if reindex_available(fs, cfg, event)
                            else {}
                        ),
                        "goal": event.get("goal", cfg["goal"]),
                        "phase": event.get("phase", "reading"),
                        "current": event.get("current", ""),
                        "linked": conversations.host_id() in conversations.registry(fs)["threads"],
                    }
                )
        return {"ok": True, "sessions": sessions}
    if isinstance(req, Start):
        sid = uuid4().hex[:16]
        fs = start_session(req, home, sid)
    else:
        sid = req.session
        fs = Files(home / sid)
        if (
            fs.root.is_symlink()
            or not fs.exists("session.json")
            or not fs.read("session.json").get("chat")
        ):
            raise ValueError("没有找到这个聊天学习任务。")
    try:
        if isinstance(req, (Attach, Access, Catalog)):
            event = fs.last_event()
            if not event or event["phase"] in ("material", "acquire"):
                return {"ok": False, "error": "invalid", "message": "尚无已确认的材料。"}
            result = {"ok": True, "session": sid}
            if isinstance(req, Attach):
                path = Path(req.source)
                if (
                    not path.is_absolute()
                    or not path.exists()
                    or event.get("limited")
                    or not event.get("curriculum")
                ):
                    return {
                        "ok": False,
                        "error": "invalid",
                        "message": "请为完整的读书项目提供本地补充材料。",
                    }
                with fs.lock():
                    active = fs.last_event()
                    if active["ticket"] != req.ticket or active["action"] == "end":
                        raise StaleRecord
                    root = fs.root / "sources"
                    mid = f"S{1 + max(int(p.name[1:]) for p in root.glob('S*') if p.name[1:].isdigit()):02}"
                    library = Library(fs, event["source"], mid)
                    library.ingest(str(path.resolve()), True)
                    if not library.outline():
                        return {
                            "ok": False,
                            "error": "invalid",
                            "message": "补充材料没有可用的内容。",
                        }
                    return {
                        **result,
                        "material_id": mid,
                        "outline": library.outline(),
                        "ticket": req.ticket,
                    }
            if isinstance(req, Catalog):
                library = Library(fs, req.version or event["source"], req.material_id)
                if not fs.exists(library.key):
                    return {"ok": False, "error": "invalid", "message": "没有这一版材料目录。"}
                return {**result, "outline": library.outline()}
            library = Library(fs, event["source"])
            ref = req.material.model_dump()
            try:
                if req.op == "locate":
                    return {**result, "location": library.locate(ref)}
                if req.op == "overview":
                    return {**result, "sample": library.overview(ref)}
                blocks = library.read(ref, req.offset, req.limit)
                return {
                    **result,
                    "content": [visible(fs, b) for b in blocks[: req.limit]],
                    "more": len(blocks) == req.limit
                    and req.offset + req.limit < library.count(ref),
                }
            except ValueError as exc:
                return {"ok": False, "error": "invalid", "message": str(exc)}
        if isinstance(req, Outline):
            state = fs.last_event()
            if not state or not state.get("curriculum"):
                return {"ok": False, "error": "invalid", "message": "当前没有已确认的学习图。"}
            return {"ok": True, "session": sid, "book": overview(state, detail=True)}
        if isinstance(req, Replay):
            return {"ok": True, "session": sid, **replay(fs, req.topic, req.start, req.limit)}
        if isinstance(req, Record):
            turns = [turn.model_dump() for turn in req.turns]
            offset = record(fs, req.ticket, req.offset, turns, req.prepared)
            return {"ok": True, "session": sid, "ticket": req.ticket, "offset": offset}
        if isinstance(req, Lookup):
            event = fs.last_event()
            if not event or event["phase"] not in ("plan", "question", "done"):
                return {"ok": False, "error": "invalid", "message": "尚无已确认的材料。"}
            if req.scope == "book" and event.get("curriculum"):
                docs = Library(fs, event["source"]).search(req.query)
            else:
                docs = rank_documents(fs, event, {"refs": []}, req.query)
            docs = {k: visible(fs, d) for k, d in docs.items()}
            return {"ok": True, "passages": docs, "limited": bool(event.get("limited"))}
        if isinstance(req, Reindex):
            state = run(fs, ticket=req.ticket, bind_thread=True, reindex=True)
        elif isinstance(req, Distill):
            state = run(fs, ticket=req.ticket, distill=True)
        elif isinstance(req, (Send, Supply, Survey, Sync)):
            event = fs.last_event()
            if not event or event["ticket"] != req.ticket or event["action"] == "end":
                return {
                    "ok": False,
                    "session": sid,
                    "error": "stale",
                    "message": "提示已变化或任务已结束，回答未再次提交。",
                }
            if (event["phase"] == "industry") != isinstance(req, Survey):
                return {"ok": False, "error": "invalid", "message": "调研交付与当前请求不匹配。"}
            if isinstance(req, Sync):
                if event["phase"] != "question":
                    return {"ok": False, "error": "invalid", "message": "请先选定讨论问题。"}
                data = req.model_dump(mode="json", include={"turns", "sources"})
                state = run(fs, "sync", req.ticket, discussion=data, offset=req.offset)
            elif isinstance(req, Survey):
                data = req.model_dump(mode="json", include={"sources", "gaps"})
                state = run(fs, "survey", req.ticket, survey=data)
            elif isinstance(req, Supply):
                if event["phase"] not in ("acquire", "material"):
                    return {"ok": False, "error": "invalid", "message": "当前不需要取材。"}
                data = req.model_dump(include={"article", "source", "completeness", "note"})
                if req.browser_form:
                    data["article"] = receive()
                if req.source:
                    path = Path(req.source).resolve(strict=True)
                    data["source"] = str(path)
                state = run(fs, "material", req.ticket, material=data)
            else:
                if req.sources and (
                    event["phase"] not in ("question", "done") or event.get("limited")
                ):
                    return {
                        "ok": False,
                        "error": "invalid",
                        "message": "当前范围不允许引入补充证据。",
                    }
                sources = req.model_dump(mode="json")["sources"]
                state = run(fs, req.text, req.ticket, review_sources=sources or None)
        else:
            state = run(fs, bind_thread=True)
    except CodexLaunchDenied:
        return launch_recovery(fs, req, sid)
    except StaleRecord:
        return {
            "ok": False,
            "session": sid,
            "error": "stale",
            "message": "讨论位置已变化，请恢复任务并核对原话。",
        }
    except Exception as exc:  # noqa: BLE001 - never reveal prompts or model data via exceptions
        if isinstance(exc, PermissionError):
            return {
                "ok": False,
                "session": sid,
                "error": "permission",
                "message": "本机权限限制了取材或模型调用，已保留原任务。",
            }
        reason = "这一步暂时未能完成，已保留任务。可继续恢复，未切换模型。"
        if isinstance(exc, RuntimeError) and str(exc).startswith(("图内 Codex", "图内 Agent")):
            reason = str(exc)
        if isinstance(exc, ValueError) and str(exc).startswith("没有可读取的"):
            reason = "没有取得可阅读的文字或图像，请核对材料和所选范围。"
        return {"ok": False, "session": sid, "error": "interrupted", "message": reason}
    paused = isinstance(req, Send) and state["action"] == "paused"
    if state["phase"] == "industry":
        return {"ok": True, "session": sid, "phase": "industry", **handoff(state)}
    if state["phase"] == "acquire" and not paused:
        return {"ok": True, "session": sid, "phase": "acquire", **handoff(state)}
    closed = state["action"] == "end"
    if state["phase"] in ("plan", "question", "done"):
        return {
            "ok": True,
            "session": sid,
            "phase": state["phase"],
            "current": state["current"],
            "ticket": None if closed else state["ticket"],
            "next": "stop" if closed else ("paused" if paused else "discuss"),
            "guidance": guidance(fs, state),
        }
    return {
        "ok": True,
        "session": sid,
        "phase": state["phase"],
        "current": state["current"],
        "ticket": None if closed else state["ticket"],
        "message": state["message"] if paused else state["prompt"],
        "next": "stop" if closed else "wait_for_user",
    }


def main():
    home = os.environ.get("LEARN_HOME", str(Path.home() / ".auto-learn"))
    try:
        out = dispatch(json.load(sys.stdin), home)
    except (ValidationError, json.JSONDecodeError):
        out = {"ok": False, "error": "invalid", "message": "请求不符合学习协议，请检查操作和材料。"}
    except ValueError as exc:
        out = {"ok": False, "error": "invalid", "message": str(exc)}
    except PermissionError:
        out = {
            "ok": False,
            "error": "permission",
            "message": "本机权限限制了学习任务的读写或模型调用。",
        }
    print(encode(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
