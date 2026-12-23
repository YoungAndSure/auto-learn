from langgraph.graph import END, START, StateGraph

from .contracts import State
from .planning import Planning
from .session import Session, wait_for_user
from .verification import Verification


def chain(graph, names, start=START, end=END):
    for name in names:
        graph.add_edge(start, name)
        start = name
    graph.add_edge(start, end)


def steps(obj, *names):
    g = StateGraph(State)
    for name in names:
        g.add_node(name, getattr(obj, name))
    chain(g, names)
    return g.compile()


def planning(p):
    g = StateGraph(State)
    roles = ["author", "learner", "research"]
    for role in roles:
        g.add_node(role, p.perspective(role))
        g.add_edge(START, role)
    for name in ["merge_candidates", "define_criteria", "map_coverage"]:
        g.add_node(name, getattr(p, name))
    g.add_edge(roles, "merge_candidates")
    chain(g, ["define_criteria", "map_coverage"], "merge_candidates")
    return g.compile()


def verification(v):
    g = StateGraph(State)
    for name in (
        "capture_answer",
        "extract_claims",
        "plan_checks",
        "collect_evidence",
        "judge_claims",
    ):
        g.add_node(name, getattr(v, name))
    g.add_edge(START, "capture_answer")
    g.add_conditional_edges(
        "capture_answer",
        lambda s: (
            END
            if s["action"] == "after"
            else ("plan_checks" if s["action"] == "review" else "extract_claims")
        ),
        ["plan_checks", "extract_claims", END],
    )
    chain(g, ["plan_checks", "collect_evidence", "judge_claims"], "extract_claims")
    return g.compile()


def build(fs, model, config, saver):
    p = Planning(fs, model, config)
    v = Verification(fs, model, config)
    session = Session(fs, model, config)
    graph = StateGraph(State)
    graph.add_node(
        "read_material",
        steps(p, "extract_units", "read_units", "audit_coverage", "merge_structure"),
    )
    graph.add_node("plan_questions", planning(p))
    graph.add_node("verify_answer", verification(v))
    graph.add_node(
        "assess_understanding",
        steps(v, "map_criteria", "measure_progress", "check_blockers", "route_round"),
    )
    graph.add_node("archive_round", v.archive_round)
    graph.add_node("wait", wait_for_user)
    for name in ("interpret", "select_next", "summarize", "publish"):
        graph.add_node(name, getattr(session, name))

    def route(s):
        return {
            "goal": "plan_questions",
            "ask": "plan_questions",
            "refresh": "read_material",
            "answer": "verify_answer",
            "review": "verify_answer",
            "show": "publish",
            "paused": "publish",
        }.get(s["action"], "select_next")

    def boundary(s):
        return END if s["action"] == "end" else "wait"

    graph.add_conditional_edges(
        START,
        lambda s: boundary(s) if s.get("restore") else "read_material",
        ["read_material", "wait", END],
    )
    graph.add_edge("read_material", "plan_questions")
    graph.add_conditional_edges(
        "plan_questions",
        lambda s: "select_next" if config["direct"] and s["version"] == 1 else "publish",
        ["publish", "select_next"],
    )
    graph.add_edge("wait", "interpret")
    graph.add_conditional_edges(
        "interpret",
        route,
        ["plan_questions", "read_material", "verify_answer", "publish", "select_next"],
    )
    graph.add_conditional_edges(
        "select_next",
        lambda s: "summarize" if s["phase"] == "done" else route(s),
        ["summarize", "verify_answer", "publish"],
    )
    graph.add_conditional_edges(
        "verify_answer",
        lambda s: "select_next" if s["action"] == "after" else "assess_understanding",
        ["select_next", "assess_understanding"],
    )
    chain(graph, ["archive_round"], "assess_understanding", "select_next")
    graph.add_edge("summarize", "publish")
    graph.add_conditional_edges("publish", boundary, ["wait", END])
    return graph.compile(checkpointer=saver)
