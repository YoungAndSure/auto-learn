"""Reusable single-unit loop. The caller handles all transport and scheduling."""

from langgraph.graph import END, START, StateGraph

from .contracts import CoreState
from .industry import Industry
from .planning import Planning
from .session import Session
from .teaching import TeachingAgent
from .verification import Verification


def chain(graph, names, start=START, end=END):
    for name in names:
        graph.add_edge(start, name)
        start = name
    graph.add_edge(start, end)


def steps(obj, *names):
    g = StateGraph(CoreState)
    for name in names:
        g.add_node(name, getattr(obj, name))
    chain(g, names)
    return g.compile()


def planning(p, industry):
    g = StateGraph(CoreState)
    roles = ["author", "learner"]
    for role in roles:
        g.add_node(role, p.perspective(role))
        g.add_edge(START, role)
    g.add_node("industry", steps(industry, "collect", "distill", "match"))
    g.add_edge(START, "industry")
    roles.append("industry")
    for name in ["merge_candidates", "define_criteria", "map_coverage"]:
        g.add_node(name, getattr(p, name))
    g.add_edge(roles, "merge_candidates")
    chain(g, ["define_criteria", "map_coverage"], "merge_candidates")
    return g.compile()


def verification(v):
    g = StateGraph(CoreState)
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
    g.add_conditional_edges(
        "extract_claims",
        lambda s: "plan_checks" if s["action"] == "answer" else END,
        ["plan_checks", END],
    )
    chain(g, ["collect_evidence", "judge_claims"], "plan_checks")
    return g.compile()


def core_loop(fs, model, config):
    p = Planning(fs, model, config)
    v = Verification(fs, model, config)
    session = Session(fs, model, config)
    graph = StateGraph(CoreState)
    graph.add_node(
        "read_material",
        steps(p, "read_units", "audit_coverage", "merge_structure"),
    )
    industry = Industry(fs, model, config)
    graph.add_node("prepare_industry", industry.prepare)
    graph.add_node("plan_questions", planning(p, industry))
    graph.add_node("verify_answer", verification(v))
    graph.add_node(
        "assess_understanding",
        steps(v, "map_criteria", "measure_progress", "check_blockers", "route_round"),
    )
    teacher = TeachingAgent(fs, model, config)
    graph.add_node(
        "teach",
        steps(teacher, "diagnose_gap", "choose_strategy", "compose_lesson", "record_teaching"),
    )
    graph.add_node("reconsider", v.reconsider)
    graph.add_edge("reconsider", "assess_understanding")
    graph.add_node("archive_round", v.archive_round)
    graph.add_node("select_next", session.select_next)

    chat = config.get("chat", False)

    def route(s):
        if s["phase"] == "industry":
            return "plan_questions"
        return {
            "accepted": "read_material",
            "goal": "prepare_industry",
            "ask": "prepare_industry",
            "refresh": "read_material",
            "new": "read_material",
            "answer": "verify_answer",
            "review": "verify_answer",
            "intro": "teach",
            "explain": END if chat else "teach",
            "hint": END if chat else "teach",
            "show": END,
            "industry": END,
            "paused": END,
        }.get(s["action"], "select_next")

    graph.add_edge("read_material", "prepare_industry")
    graph.add_conditional_edges(
        "prepare_industry",
        lambda s: END if s["phase"] == "industry" else "plan_questions",
        [END, "plan_questions"],
    )
    graph.add_conditional_edges(
        "plan_questions",
        lambda s: (
            "select_next"
            if (config["direct"] and s["version"] == 1) or s.get("auto_start")
            else END
        ),
        [END, "select_next"],
    )
    graph.add_conditional_edges(
        START,
        route,
        [
            "plan_questions",
            "prepare_industry",
            "read_material",
            "verify_answer",
            "teach",
            END,
            "select_next",
        ],
    )
    graph.add_conditional_edges(
        "select_next",
        lambda s: END if s["phase"] == "done" else route(s),
        [END, "verify_answer", "teach"],
    )
    graph.add_conditional_edges(
        "verify_answer",
        lambda s: {
            "after": "select_next",
            "hint": END if chat else "teach",
            "explain": END if chat else "teach",
        }.get(s["action"], "assess_understanding"),
        ["select_next", "assess_understanding", "teach", END],
    )

    def after_assessment(state):
        if state["result"] == "recheck":
            return "reconsider"
        if chat or state["action"] == "review":
            return "archive_round"
        return "teach" if state["result"] in ("ask_again", "change_strategy") else "archive_round"

    graph.add_conditional_edges(
        "assess_understanding", after_assessment, ["teach", "archive_round", "reconsider"]
    )
    graph.add_conditional_edges(
        "teach",
        lambda s: (
            "reconsider"
            if s["result"] == "recheck"
            else (END if s["action"] == "show" else "archive_round")
        ),
        [END, "archive_round", "reconsider"],
    )
    graph.add_edge("archive_round", "select_next")
    return graph.compile()
