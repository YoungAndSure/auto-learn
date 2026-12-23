"""Resolve evidence IDs to actual material or retrieved public pages."""

import os
from datetime import UTC, datetime

import httpx

from .planning import source
from .sources import fetch, html, split, terms
from .storage import digest


def rank_documents(fs, s, q, query):
    base = source(s)
    units = fs.read(base + "/manifest.json")["units"]
    index = fs.read(base + "/index.json")
    tokens = terms(query)

    def score(unit):
        return len(tokens.intersection(index[unit["id"]])) + (4 if unit["id"] in q["refs"] else 0)

    ranked = sorted(units, key=score, reverse=True)
    return {
        u["id"]: {"location": u["at"], "ref": u["ref"], "text": fs.read(u["ref"])}
        for u in ranked[:3]
    }


def search(query):
    r = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": 3},
        headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"]},
        timeout=15,
    )
    r.raise_for_status()
    return [item["url"] for item in r.json().get("web", {}).get("results", [])]


def web_documents(fs, queries, links):
    results, failures = {}, []
    seen = set()
    urls = list(links)
    for query in queries[:2]:
        try:
            urls.extend(search(query))
        except (httpx.HTTPError, KeyError, ValueError) as e:
            failures.append(f"检索失败 {type(e).__name__}")
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        try:
            raw = fetch(url, 3 * 1024 * 1024, explicit=url in links)
            if raw.startswith(b"%PDF"):
                raise ValueError("请将 PDF 作为本地材料导入")
            parts = list(split(html(raw), 2400))
            if not parts:
                raise ValueError("无正文")
            keywords = terms(" ".join(queries))
            lines, text = max(parts, key=lambda p: len(terms(p[1]) & keywords))
            uid = "W" + digest([url, text])[:12]
            ref = f"evidence/{uid}.json"
            doc = {
                "location": url + " " + lines,
                "text": text,
                "ref": ref,
                "date": datetime.now(UTC).isoformat(),
            }
            if not fs.exists(ref):
                fs.write(ref, doc)
            results[uid] = fs.read(ref)
        except (ValueError, OSError, httpx.HTTPError, KeyError) as e:
            failures.append(f"{url} {type(e).__name__}")
        if len(results) >= 3:
            break
    return results, failures
