"""Single-request JSON transport for the learning Skill. No model calls in the front end."""

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .runtime import create, run
from .storage import Files, encode


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Start(Request):
    op: Literal["start"]
    source: str = ""
    article: str = ""
    goal: str = ""
    questions: list[str] = Field(default_factory=list)
    seed: str = ""
    context: str = ""

    @model_validator(mode="after")
    def one_material(self):
        if bool(self.source.strip()) == bool(self.article.strip()):
            raise ValueError("请提供一份材料")
        return self


class Listing(Request):
    op: Literal["list"]


class Resume(Request):
    op: Literal["resume"]
    session: str = Field(pattern=r"^[a-f0-9]{16}$")


class Send(Resume):
    op: Literal["send"]
    ticket: str = Field(pattern=r"^[0-9]{8}-[a-f0-9]{12}$")
    text: str = Field(min_length=1)


PROTOCOL = TypeAdapter(Annotated[Start | Listing | Resume | Send, Field(discriminator="op")])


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
    cfg = {
        "id": sid,
        "chat": True,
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
                        "goal": event.get("goal", cfg["goal"]),
                        "phase": event.get("phase", "reading"),
                        "current": event.get("current", ""),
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
        if isinstance(req, Send):
            event = fs.last_event()
            if not event or event["ticket"] != req.ticket or event["action"] == "end":
                return {
                    "ok": False,
                    "session": sid,
                    "error": "stale",
                    "message": "提示已变化或任务已结束，回答未再次提交。",
                }
            state = run(fs, req.text, req.ticket)
        else:
            state = run(fs)
    except Exception as exc:  # noqa: BLE001 - never reveal prompts or model data via exceptions
        if "系统权限限制" in str(exc):
            return {
                "ok": False,
                "session": sid,
                "error": "permission",
                "message": "图内 Codex 进程受到系统权限限制，原任务已保留。",
            }
        reason = "这一步暂时未能完成，已保留任务。可继续恢复，未切换模型。"
        if isinstance(exc, RuntimeError) and str(exc).startswith(("图内 Codex", "图内 Agent")):
            reason = str(exc)
        if isinstance(exc, ValueError) and str(exc).startswith("没有可读取的文本"):
            reason = "材料没有可读文字，扫描件需先进行文字识别。"
        return {"ok": False, "session": sid, "error": "interrupted", "message": reason}
    closed = state["action"] == "end"
    paused = isinstance(req, Send) and state["action"] == "paused"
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
