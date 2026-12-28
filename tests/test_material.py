import threading
import urllib.parse
from http.client import HTTPConnection
from queue import Queue

import pytest
from test_loop import Coach

from auto_learn import runtime, sources
from auto_learn.capture import receive
from auto_learn.chat import dispatch
from auto_learn.storage import Files

URL = "https://x.com/author/status/123"
BODY = "试茶水温与浸泡时间影响体验。" * 12 + "这次比较无法区分两个因素的影响。"


@pytest.fixture
def relay(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())

    def forbidden(*args, **kwargs):
        pytest.fail("LangGraph must not fetch chat URLs")

    monkeypatch.setattr(sources, "fetch", forbidden)

    def invoke(op, s=None, **kwargs):
        if op == "start":
            kwargs["industry"] = False
        if s:
            kwargs.update(session=s["session"])
            if op != "resume":
                kwargs.update(ticket=s["ticket"])
        return dispatch({"op": op, **kwargs}, tmp_path)

    return invoke


def test_complete(relay, tmp_path):
    req = relay("start", source=URL)
    assert req["next"] == "acquire_material" and req["method"] == "computer_use"
    assert req == relay("resume", req)
    plan = relay("supply", req, article=BODY, completeness="complete")
    assert plan["phase"] == "plan"
    assert relay("supply", req, article="X")["error"] == "stale"
    assert relay("supply", plan, article="X")["error"] == "invalid"
    fs = Files(tmp_path / req["session"])
    assert fs.read("sources/S01/v1/receipt.json")["origin"] == URL
    assert fs.read("sources/S01/v1/units/S00001.txt") == BODY
    assert relay("send", plan, text="重新阅读材料")["next"] == "acquire_material"


@pytest.mark.parametrize(
    "data",
    [
        {"article": "X", "completeness": "complete"},
        {"article": "Just a moment...", "completeness": "complete"},
        {"article": URL, "completeness": "complete"},
        {"completeness": "unavailable", "note": "无法访问"},
    ],
)
def test_no_body_cannot_be_approved(data, relay, tmp_path):
    req = relay("start", source=URL, goal="读懂文章")
    user = relay("supply", req, **data)
    assert user["phase"] == "material" and "没有" in user["message"]
    blocked = relay("send", user, text="继续分析")
    assert blocked["phase"] == "material"
    assert not (tmp_path / req["session"] / "plans").exists()
    replacement = relay("send", blocked, text="https://example.org/new")
    assert replacement["source"] == "https://example.org/new"
    plan = relay("supply", replacement, article=BODY, completeness="complete")
    assert plan["session"] == req["session"] and "读懂文章" in plan["guidance"]["goal"]
    assert (tmp_path / req["session"] / "sources/S01/v1/receipt.json").exists()


@pytest.mark.parametrize(
    "quality,article",
    [
        ("partial", BODY),
        ("unknown", BODY),
        ("complete", "试茶水温"),
        ("complete", BODY + "展开全文"),
    ],
)
def test_uncertain_waits_for_choice(relay, tmp_path, quality, article):
    req = relay("start", source=URL)
    ask = relay("supply", req, article=article, completeness=quality, note="缺少图片")
    assert ask["next"] == "wait_for_user" and "缺少图片" in ask["message"]
    assert relay("resume", ask) == ask
    fs = Files(tmp_path / req["session"])
    assert not fs.exists("sources/S01/v1/units/S00001.json")
    for text in ("我想想", "开始", "跳过", "修改目标为学习一点儿", "暂停"):
        ask = relay("send", ask, text=text)
        assert ask["phase"] == "material"
    ask = relay("resume", ask)
    assert "继续分析" in ask["message"]
    plan = relay("send", ask, text="继续分析")
    assert plan["phase"] == "plan" and plan["guidance"]["limited"]
    assert fs.read("sources/S01/v1/consent.json")["ticket"] == ask["ticket"]


def test_paste_replacement(relay):
    r = relay("start", source=URL)
    bad = relay("supply", r, completeness="unavailable")
    assert relay("supply", bad, article=BODY, completeness="complete")["phase"] == "plan"


def test_capture_protocol(relay, monkeypatch):
    r = relay("start", source=URL)
    monkeypatch.setattr("auto_learn.chat.receive", lambda: BODY)
    assert relay("supply", r, browser_form=True, completeness="complete")["phase"] == "plan"


def test_local_form():
    location = Queue()
    result = Queue()

    def listen():
        result.put(receive(timeout=5, announce=location.put))

    thread = threading.Thread(target=listen, daemon=True)
    thread.start()
    url = urllib.parse.urlsplit(location.get(timeout=2))
    for origin, expected in [("https://untrusted.example", 403), ("http://" + url.netloc, 200)]:
        conn = HTTPConnection(url.netloc, timeout=3)
        conn.request(
            "POST", url.path, urllib.parse.urlencode({"article": BODY}), {"Origin": origin}
        )
        assert conn.getresponse().status == expected
        conn.close()
    thread.join(2)
    assert result.get(timeout=1) == BODY


def test_invalid_legacy_and_replacement(relay, tmp_path):
    r = relay("start", article="试茶水温")
    fs = Files(tmp_path / r["session"])
    cfg = fs.read("session.json")
    fs.write("session.json", {**cfg, "source": URL})
    event = fs.last_event()
    event.pop("origin")
    fs.write("events/00000001.json", event)
    fs.write("sources/S01/v1/units/S00001.txt", "X")
    (fs.root / "runtime/checkpoints.sqlite").rename(fs.root / "backup.sqlite")
    repaired = relay("resume", r)
    assert repaired["next"] == "acquire_material"
    assert repaired["source"] == URL
    assert fs.last_event()["deck"] == {}
    assert fs.last_event()["archive"]["Q01"]["history"] == []
    assert relay("supply", repaired, article=BODY, completeness="partial")["phase"] == "material"


def test_pause_acquisition(relay):
    r = relay("start", source=URL)
    pause = relay("send", r, text="暂停")
    assert pause["next"] == "wait_for_user"
    assert relay("resume", pause)["next"] == "acquire_material"
