"""Role-preserving transcript and structured handoff for conversational clients."""

from .conversations import status
from .curriculum import overview
from .journal import findings, pending_items, position
from .materials import source, visible
from .planning import plan
from .research import rank_documents
from .storage import digest


def transcript(fs, state):
    ref = state.get("discussion")
    return fs.read(ref) if ref else {}


def user_text(batch):
    return "\n\n".join(t["text"] for t in batch["turns"] if t["role"] == "user")


def evidence(batch, ref):
    return {
        "W" + digest(pub)[:12]: {
            "location": pub["url"],
            "text": pub["excerpt"],
            "ref": ref,
            "publisher": pub["publisher"],
            "kind": pub["kind"],
            "date": pub["published"],
            "via": "frontend",
        }
        for pub in batch.get("sources", [])
    }


def recommended(state):
    if state["current"]:
        return state["current"]
    deck = state["deck"]
    if state["phase"] == "done":
        folder = state.get("folder", "")
        last = folder.split("/")[1] if folder.startswith("questions/") else ""
        if deck.get(last, {}).get("status") == "unresolved":
            return last
        return next(
            (k for k, q in deck.items() if q["status"] == "unresolved" and not q["optional"]), ""
        )
    return next(
        (
            k
            for k, q in deck.items()
            if q["status"] == "ready"
            and not q["optional"]
            and all(deck[r]["status"] == "converged" for r in q["requires"])
        ),
        "",
    )


def guidance(fs, state):
    """Facts and routing advice, never a script to read aloud."""
    deck = state["deck"]
    key = recommended(state)
    phase = state["phase"]
    frame = {
        "goal": state["goal"],
        "conversations": status(fs),
        "limited": bool(state.get("limited")),
        "topics": [
            {
                "id": k,
                **{
                    field: q[field]
                    for field in ("prompt", "status", "optional", "requires", "origins")
                },
            }
            for k, q in deck.items()
        ],
    }
    if phase == "plan":
        base = source(state)
        frame["reading"] = fs.read(base + "/coverage.json")
        frame["overview"] = fs.read(base + "/map.json")["overview"]
        path = plan(state) + "/industry.json"
        if fs.exists(path):
            frame["industry"] = fs.read(path)
            frame["gaps"] = fs.read(base + "/industry/sources.json")["gaps"]
    if key:
        q = deck[key]
        frame["focus"] = {
            "id": key,
            "topic": q["prompt"],
            "why": q["why"],
            "boundary": q["boundary"],
            "verified": [
                {"criterion": c, "quote": q["marks"][str(i)]["quote"]}
                for i, c in enumerate(q["criteria"], 1)
                if q["marks"].get(str(i), {}).get("status") == "met"
            ],
            "pending": [
                c
                for i, c in enumerate(q["criteria"], 1)
                if q["marks"].get(str(i), {}).get("status") != "met"
            ],
            "discrepancies": q.get("discrepancies", []),
        }
        frame["passages"] = {
            k: visible(fs, {**d, "text": d["text"][:650]})
            for k, d in rank_documents(fs, state, q, q["prompt"]).items()
        }
    folder = state.get("folder")
    if folder and fs.exists(folder + "/evaluation.json"):
        assessment = fs.read(folder + "/assessment.json")
        frame["review"] = {
            "direction": assessment.get("followup", "")
            if state.get("result") in ("ask_again", "change_strategy")
            else "",
            "topic": folder.split("/")[1],
            "decision": fs.read(folder + "/evaluation.json")["result"],
            "findings": findings(fs, folder),
            "rechecked": fs.exists(folder + "/recheck.json"),
            "conflict": bool(assessment.get("conflicts")),
        }
    action = state["action"]
    if action == "industry":
        frame["research_details"] = state["message"]
    if action in ("hint", "explain", "end"):
        advice = action
    elif phase == "plan":
        advice = "orient"
    elif phase == "done":
        advice = (
            "wrap_up"
            if all(q["optional"] or q["status"] == "converged" for q in deck.values())
            else "revisit"
        )
    else:
        advice = {
            "ask_again": "discuss_gap",
            "change_strategy": "explain",
            "defer_evidence": "investigate",
            "insert_prerequisite": "scaffold",
            "converge": "connect",
        }.get(state.get("result"), "discuss")
    frame["suggestion"] = advice
    if action == "show" and state.get("message") and not folder:
        frame["control_note"] = state["message"]
    ref = state.get("last_sync")
    if ref:
        batch = fs.read(ref)
        if batch["source"] == state["source"]:
            frame["synced"] = ref
            frame["recent"] = {
                "topic": batch["topic"],
                "memories": batch.get("memories", [])[-3:],
                "turns": [
                    {
                        "role": t["role"],
                        "text": t["text"][-800:],
                        **({"prepared": True} if i in batch.get("prepared", []) else {}),
                    }
                    for i, t in enumerate(batch["turns"], 1)
                    if i > len(batch["turns"]) - 4
                ],
            }
    if phase == "question":
        grouped = {}
        latest = ""
        for entry in pending_items(fs, state):
            grouped.setdefault(entry["topic"], []).append(entry)
            if entry["ticket"] == state["ticket"]:
                latest = entry["topic"]
        entries = grouped.pop(state["current"], [])
        frame["journal"] = {
            "latest_topic": latest,
            "other_topics": {
                topic: {"offset": position(notes), "latest": notes[-1]}
                for topic, notes in grouped.items()
            },
            "offset": position(entries),
            "entries": entries[-6:],
            "more": len(entries) > 6,
        }
    if state.get("curriculum"):
        frame["book"] = overview(state)
        if phase == "done" and action != "end" and not frame["book"]["complete"]:
            frame["suggestion"] = "revisit"
    return frame
