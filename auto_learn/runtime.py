"""One locked, durable transition per call. The CLI never holds the lock while the user thinks."""

import sqlite3
import time
from contextlib import closing

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import build
from .model import Model
from .session import Session
from .storage import Files, digest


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


def run(fs, text=None, ticket=None, model=None):
    with fs.lock():
        config = fs.read("session.json")
        model = model or Model(fs, config)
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
            settings = {"configurable": {"thread_id": config["id"]}}
            snap = graph.get_state(settings)
            if not snap.values and not snap.next:
                event = fs.last_event()
                snap = invoke(
                    graph, settings, {**event, "restore": True} if event else initial(config)
                )
            elif snap.next and not snap.interrupts:
                snap = invoke(graph, settings, None)
            state = snap.values
            if text is not None and (not ticket or not text.strip()):
                raise ValueError("请提供提示编号和非空回答")
            if text is not None and ticket != state["ticket"]:
                # Never use an untrusted ticket as a path.
                prior = f"runtime/inbox/{digest(ticket)}.json"
                if fs.exists(prior) and fs.read(prior)["text"] == text:
                    return state
                raise ValueError("这个提示已过期，回答未被写入下一题。")
            if not snap.interrupts and text is not None:
                raise ValueError("任务已结束")
            pending = f"runtime/inbox/{digest(state['ticket'])}.json"
            if text is not None:
                record = {"ticket": ticket, "text": text, "submission_id": digest([ticket, text])}
                if fs.exists(pending) and fs.read(pending) != record:
                    raise ValueError("此轮已有待处理输入")
                fs.write(pending, record)
            if snap.interrupts and fs.exists(pending):
                state = invoke(graph, settings, Command(resume=pending)).values
            Session(fs, model, config).project(state)
            return state
