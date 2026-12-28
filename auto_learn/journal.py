"""Write discussion turns independently of the graph. Only sync advances its cursor."""

from datetime import UTC, datetime

from .storage import digest


class StaleRecord(ValueError):
    """The caller's conversation position no longer matches the stored log."""


def scope(state, topic=None):
    return f"{state['source']}-{state['version']}-{topic or state['current']}"


def log_items(fs, path):
    """One atomic topic batch or a pre-v0.9 single-entry file."""
    item = fs.read(path)
    return item.get("segments", [item])


def pending_items(fs, state):
    """Yield unsynced entries in discussion order, with a separate cursor per question."""
    if state["phase"] != "question":
        return
    through = state.get("logged_through", {})
    for path in sorted((fs.root / "discussions/log").glob("*.json")):
        seq = int(path.name.split("-")[0])
        if seq > state["seq"]:
            continue
        for entry in log_items(fs, path):
            topic = entry["topic"]
            if (
                entry["source"] == state["source"]
                and entry["plan"] == state["version"]
                and topic in state["deck"]
                and seq > through.get(scope(state, topic), 0)
            ):
                yield entry


def pending(fs, state):
    return [e for e in pending_items(fs, state) if e["topic"] == state["current"]]


def position(entries):
    return sum(len(entry["turns"]) for entry in entries)


def record(fs, ticket, offset, turns, prepared):
    with fs.lock():
        state = fs.last_event()
        if (
            not state
            or state["ticket"] != ticket
            or state["phase"] != "question"
            or fs.exists(f"runtime/inbox/{digest(ticket)}.json")
        ):
            raise StaleRecord
        key = f"discussions/log/{state['seq']:08}-{offset:08}-{scope(state)}.json"
        entry = {
            "ticket": ticket,
            "offset": offset,
            "topic": state["current"],
            "prompt": state["deck"][state["current"]]["prompt"],
            "source": state["source"],
            "plan": state["version"],
            "turns": turns,
            "prepared": prepared,
        }
        if fs.exists(key):
            old = fs.read(key)
            if any(old[k] != v for k, v in entry.items()):
                raise StaleRecord
            if position(pending(fs, state)) != offset + len(turns):
                raise StaleRecord
            return offset + len(turns)
        if offset != position(pending(fs, state)):
            raise StaleRecord
        fs.write(key, {**entry, "saved_at": datetime.now(UTC).isoformat()})
        return offset + len(turns)


def assemble(fs, state, discussion, offset):
    """Called under the graph lock before freezing the input receipt."""
    entries = pending(fs, state)
    if offset is None:
        if position(entries):
            raise StaleRecord
        return discussion
    if not entries or offset != position(entries):
        raise StaleRecord
    return {
        **discussion,
        "turns": [turn for entry in entries for turn in entry["turns"]],
        "logged": True,
        "memories": [e["memory"] for e in entries if e.get("memory")],
        "prepared": [entry["offset"] + 1 for entry in entries if entry["prepared"]],
    }


def findings(fs, folder):
    checks = fs.read(folder + "/checks.json")
    claims = fs.read(folder + "/claims.json")["claims"]
    return [
        {
            "kind": c.get("kind", "material"),
            "basis": f.get("basis", "evidence"),
            "quote": c["quote"],
            "key": c["key"],
            "verdict": f["verdict"],
            "reason": f["reason"],
            "evidence": [
                {
                    "location": r["location"],
                    "excerpt": r["excerpt"],
                    **({"visual": True, "material": r["material"]} if r.get("visual") else {}),
                }
                for r in f["citations"]
            ],
        }
        for c, f in zip(claims, checks)
    ]


def attach_reviews(fs, state, batches):
    """Include both the original evidence and later rechecks, without re-evaluating."""
    for key in {item["topic"] for item in batches.values()}:
        question = state["deck"].get(key) or state["archive"].get(key, {})
        for folder in [*question.get("history", []), *question.get("reviews", [])]:
            ref = fs.read(folder + "/claims.json").get("discussion")
            if ref in batches:
                batches[ref].setdefault("reviews", []).append(
                    {
                        "recheck": folder in question.get("reviews", []),
                        "findings": findings(fs, folder),
                    }
                )


def timeline(fs, state):
    base = fs.root / "discussions"
    paths = sorted([*base.glob("*.json"), *(base / "log").glob("*.json")], key=lambda p: p.name)
    for path in paths:
        seq = int(path.stem.split("-")[0])
        if path.parent == base:
            if seq < state["seq"]:  # Only committed syncs have a subsequent event.
                yield seq, f"discussions/{path.name}", fs.read(path)
        else:
            for entry in log_items(fs, path):
                yield seq, None, entry


def replay(fs, topic, start, limit):
    """A synced copy carries evidence for the last log entry. Never replay its turns twice."""
    with fs.lock():
        state = fs.last_event()
        if not state:
            return {"entries": [], "next_start": None}
        end = start + limit
        page, latest, batches = [], {}, {}
        count = 0
        for seq, ref, item in timeline(fs, state):
            is_log = ref is None
            key = item["topic"]
            if topic and key != topic:
                continue
            group = f"{item['source']}-{item['plan']}-{key}"
            if item.get("logged"):
                last = latest.pop(group, None)
                if last is not None:
                    last["sources"] = item.get("sources", [])
                    batches[ref] = last
                continue
            if is_log:
                latest.pop(group, None)
            count += 1
            if not start < count <= end:
                continue
            if is_log:
                latest[group] = item
            else:
                question = state["deck"].get(key) or state["archive"].get(key, {})
                item.update(prompt=question.get("prompt", ""), prepared=False)
                batches[ref] = item
            item.pop("ticket", None)
            item["synced"] = not is_log or seq <= state.get("logged_through", {}).get(group, 0)
            page.append(item)
        attach_reviews(fs, state, batches)
        return {"entries": page, "next_start": end if count > end else None}
