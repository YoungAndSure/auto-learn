"""One locked, durable transition per call. The CLI never holds the lock while the user thinks."""

import sqlite3
import time
from contextlib import closing

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import conversations
from .graph import build
from .journal import StaleRecord, assemble
from .journal import pending as pending_records
from .material import invalid_legacy
from .model import Model
from .session import Session, parse
from .storage import Files, digest
from .strategies import EDITS


def create(root, config):
    root.mkdir(parents=True, exist_ok=False)
    (root / "runtime").mkdir()
    fs = Files(root)
    fs.write("session.json", config)
    fs.write(
        "intake.md",
        "\n\n".join(
            [
                config["source"],
                config["goal"],
                *config["questions"],
                config["seed"],
                config["context"],
            ]
        ),
    )
    return fs


def initial(config):
    return {
        "seq": 0,
        "ticket": "seed",
        "submission": "intake.md",
        "source": 1,
        "version": 1,
        "goal": config["goal"],
        "extra": [],
        "deck": {},
        "archive": {},
        "current": "",
        "phase": "read",
        "message": "",
        "action": "new",
        "seed_used": False,
    }


def invoke(graph, settings, value):
    graph.invoke(value, config=settings, durability="sync")
    return graph.get_state(settings)


def reindex_available(fs, config, before):
    """Only an interrupted first import can take this path, never an existing lesson."""
    return bool(
        config.get("kind") == "book"
        and before
        and before["phase"] == "material"
        and before.get("action") != "end"
        and not before.get("deck")
        and not before.get("archive")
        and not before.get("curriculum")
        and not before.get("origin", "").startswith("https://")
        and fs.exists(f"runtime/inbox/{digest(before['ticket'])}.json")
        and not fs.exists(f"sources/S01/v{before['source']}/catalog.json")
        and not fs.exists("runtime/reindex.json")
    )


def run(
    fs,
    text=None,
    ticket=None,
    model=None,
    *,
    material=None,
    survey=None,
    discussion=None,
    offset=None,
    review_sources=None,
    bind_thread=False,
    distill=False,
    reindex=False,
):
    with fs.lock():
        config = fs.read("session.json")
        model = model or Model(fs, config)
        before = fs.last_event() if config.get("chat") else None
        if reindex:
            if not reindex_available(fs, config, before) or before["ticket"] != ticket:
                raise StaleRecord
            # Use a new namespace, so a failed read in an older subgraph cannot
            # resume ahead of the new ingestion. The old checkpoints stay intact.
            fs.write(
                "runtime/reindex.json",
                {
                    "source": before["source"] + 1,
                    "version": before["version"] + 1,
                    "origin": before.get("origin") or config["source"],
                    "seq": before["seq"],
                },
            )
        epoch = fs.read("runtime/reindex.json") if fs.exists("runtime/reindex.json") else {}
        if bind_thread:
            conversations.bind(fs, model, before)
        if (
            config.get("chat")
            and (text is not None or distill)
            and conversations.host_id()
            and fs.exists(conversations.REGISTRY)
            and conversations.status(fs)["status"] == "inactive"
        ):
            raise StaleRecord
        if distill:
            if not before or before["ticket"] != ticket or before["phase"] != "question":
                raise StaleRecord
            if fs.exists(f"runtime/inbox/{digest(ticket)}.json"):
                raise StaleRecord
            conversations.collect_active(fs, model, before)
            return before
        runtime = fs.root / "runtime"
        path = runtime / "checkpoints.sqlite"
        try:
            with closing(sqlite3.connect(path)) as db:
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise sqlite3.DatabaseError("SQLite 校验失败")
        except sqlite3.DatabaseError as e:
            if (
                "not a database" not in str(e)
                and "malformed" not in str(e)
                and "校验失败" not in str(e)
            ):
                raise
            stamp = time.time_ns()
            for suffix in ("", "-wal", "-shm"):
                old = runtime / (path.name + suffix)
                if old.exists():
                    old.rename(runtime / f"damaged-{stamp}{suffix}")
        with SqliteSaver.from_conn_string(str(path)) as saver:
            graph = build(fs, model, config, saver)
            thread = config["id"] + (f":v{epoch['source']}" if epoch else "")
            settings = {"recursion_limit": 80, "configurable": {"thread_id": thread}}
            snap = graph.get_state(settings)
            if not snap.values and not snap.next:
                event = fs.last_event()
                restore = event and event["source"] >= epoch.get("source", 1)
                snap = invoke(
                    graph,
                    settings,
                    {**event, "restore": True} if restore else {**initial(config), **epoch},
                )
            elif snap.next and not snap.interrupts:
                snap = invoke(graph, settings, None)
            if snap.interrupts and invalid_legacy(fs, snap.values, config):
                snap = invoke(graph, settings, Command(resume="legacy-recheck"))
                return snap.values
            state = snap.values
            if text is not None and (not ticket or not text.strip()):
                raise ValueError("请提供提示编号和非空回答")
            if text is not None and ticket != state["ticket"]:
                # Never use an untrusted ticket as a path.
                prior = f"runtime/inbox/{digest(ticket)}.json"
                if (
                    fs.exists(prior)
                    and fs.read(prior)["text"] == text
                    and fs.read(prior).get("material") == material
                    and fs.read(prior).get("survey") == survey
                    and fs.read(prior).get("discussion") == discussion
                    and fs.read(prior).get("review_sources") == review_sources
                ):
                    return state
                raise ValueError("这个提示已过期，回答未被写入下一题。")
            if not snap.interrupts and text is not None:
                raise ValueError("任务已结束")
            pending = f"runtime/inbox/{digest(state['ticket'])}.json"
            if text is not None:
                record = {"ticket": ticket, "text": text, "submission_id": digest([ticket, text])}
                if (state["phase"] == "industry") != (survey is not None):
                    raise ValueError("业界调研需要匹配当前的检索请求")
                if (
                    config.get("chat")
                    and discussion is None
                    and parse(text)[0] == "answer"
                    and any(e["turns"] for e in pending_records(fs, state))
                ):
                    raise StaleRecord
                if (
                    config.get("chat")
                    and state["phase"] == "question"
                    and discussion is None
                    and parse(text)[0]
                    in EDITS
                    | {"pause", "goto", "end", "goal", "ask", "skip", "defer", "review", "refresh"}
                    and not fs.exists(pending)
                ):
                    conversations.collect_active(fs, model, state)
                if review_sources:
                    record.update(
                        review_sources=review_sources,
                        submission_id=digest([ticket, text, review_sources]),
                    )
                if discussion is not None:
                    if not config.get("chat") or state["phase"] != "question":
                        raise ValueError("请先选定讨论问题")
                    discussion = assemble(fs, state, discussion, offset)
                    record.update(discussion=discussion, submission_id=digest([ticket, discussion]))
                if survey is not None:
                    record.update(survey=survey, submission_id=digest([ticket, survey]))
                if material is not None:
                    if state["phase"] not in ("acquire", "material"):
                        raise ValueError("当前没有待接收的取材请求")
                    record.update(material=material, submission_id=digest([ticket, material]))
                if fs.exists(pending) and fs.read(pending) != record:
                    raise ValueError("此轮已有待处理输入")
                fs.write(pending, record)
            if snap.interrupts and fs.exists(pending):
                state = invoke(graph, settings, Command(resume=pending)).values
            if config.get("chat") and (not before or before["seq"] != state["seq"]):
                conversations.boundary(fs, before, state)
            Session(fs, model, config).project(state)
            return state
