"""Fixed LangGraph execution topology. The project's learning graph is mutable state."""

from langgraph.graph import END, START, StateGraph

from .contracts import State
from .core import core_loop
from .curriculum import Curriculum, choose
from .material import Material
from .session import Session, wait_for_user
from .strategies import EDITS


def build(fs, model, config, saver):
    graph = StateGraph(State)
    session = Session(fs, model, config)
    material = Material(fs, config)
    book = Curriculum(fs, model, config)
    entry = "index_book" if config.get("kind") == "book" else "core_loop"

    for name in ("request_material", "inspect_material"):
        graph.add_node(name, getattr(material, name))
    for name in ("interpret", "summarize", "publish"):
        graph.add_node(name, getattr(session, name))
    graph.add_node("wait", wait_for_user)
    graph.add_node("index_book", book.index)
    graph.add_node("learning_graph", book.strategy)
    graph.add_node("select_unit", choose)
    graph.add_node("prepare_unit", book.prepare)
    unit_config = {k: v for k, v in config.items() if k not in ("kind", "mode")}
    graph.add_node("core_loop", core_loop(fs, model, unit_config))
    graph.add_node("commit_unit", book.commit)

    def boundary(s):
        return END if s["action"] == "end" else "wait"

    def route(s):
        if s["phase"] == "industry":
            return "core_loop"
        if s["action"] == "refresh":
            return "request_material"
        if s["action"] == "inspect":
            return "inspect_material"
        if s["action"] == "accepted":
            return entry
        if s["action"] in ("show", "paused", "industry"):
            return "publish"
        if s["phase"] == "range" and s["action"] == "range":
            return "learning_graph"
        if s.get("curriculum") and s["action"] in EDITS | {"goal", "ask"}:
            return "learning_graph"
        return "core_loop"

    def after_core(s):
        if s.get("curriculum") and s.get("unit_base"):
            return "commit_unit"
        return "summarize" if s["phase"] == "done" else "publish"

    def dispatch(s):
        return s["dispatch"]

    graph.add_conditional_edges(
        START,
        lambda s: boundary(s) if s.get("restore") else "request_material",
        ["request_material", "wait", END],
    )
    graph.add_conditional_edges(
        "request_material",
        lambda s: "publish" if s["phase"] == "acquire" else "inspect_material",
        ["publish", "inspect_material"],
    )
    graph.add_conditional_edges(
        "inspect_material",
        lambda s: "publish" if s["phase"] == "material" else entry,
        ["publish", entry],
    )
    graph.add_edge("index_book", "learning_graph")
    graph.add_conditional_edges("learning_graph", dispatch, ["select_unit", "publish"])
    graph.add_conditional_edges("select_unit", dispatch, ["prepare_unit", "summarize"])
    graph.add_conditional_edges("prepare_unit", dispatch, ["core_loop", "commit_unit"])
    graph.add_conditional_edges("core_loop", after_core, ["commit_unit", "summarize", "publish"])
    graph.add_conditional_edges(
        "commit_unit", dispatch, ["select_unit", "learning_graph", "summarize", "publish"]
    )
    graph.add_edge("summarize", "publish")
    graph.add_conditional_edges("publish", boundary, ["wait", END])
    graph.add_edge("wait", "interpret")
    graph.add_conditional_edges(
        "interpret",
        route,
        [
            "publish",
            "core_loop",
            "inspect_material",
            "request_material",
            "index_book",
            "learning_graph",
        ],
    )
    return graph.compile(checkpointer=saver)
