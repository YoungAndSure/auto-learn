"""Exercise the public material protocol with real PDF text, vector drawing and checkpoints."""

import subprocess
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from test_loop import Coach

from auto_learn import agents, runtime
from auto_learn.chat import dispatch
from auto_learn.contracts import Note
from auto_learn.materials import Library
from auto_learn.model import Model
from auto_learn.storage import Files
from auto_learn.verification import valid_citation


def sample(path):
    writer = PdfWriter()
    for body in [
        "BT /F1 18 Tf 20 350 Td (Chapter 1) Tj ET",
        "BT /F1 18 Tf 20 350 Td (Chapter 2) Tj ET BT /F1 12 Tf 20 310 Td (Intro) Tj ET",
        "BT /F1 12 Tf 20 350 Td (Intro continued) Tj ET BT /F1 16 Tf 20 170 Td (2.1 Variables) Tj ET BT /F1 12 Tf 20 100 Td (Variables text) Tj ET",
        "0 0 1 rg 40 40 35 90 re f 90 40 35 270 re f 140 40 35 160 re f",
        "BT /F1 14 Tf 20 340 Td (More variables) Tj ET BT /F1 16 Tf 20 200 Td (2.2 Other) Tj ET",
        "BT /F1 18 Tf 20 350 Td (Chapter 3) Tj ET",
    ]:
        page = writer.add_blank_page(300, 400)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(body.encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_outline_item(title="Chapter 1", page_number=0)
    parent = writer.add_outline_item(title="Chapter 2", page_number=1)
    writer.add_outline_item(title="2.1 Variables", page_number=2, parent=parent)
    writer.add_outline_item(title="2.2 Other", page_number=4, parent=parent)
    writer.add_outline_item(title="Chapter 3", page_number=5)
    writer.write(path)
    return path


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    pdf = sample(tmp_path / "test.pdf")
    home = tmp_path / "home"
    state = dispatch(
        {
            "op": "start",
            "source": str(pdf),
            "kind": "book",
            "industry": False,
            "goal": "从第二章读到第二章",
        },
        home,
    )
    assert state["ok"], state

    def call(op, **kw):
        return dispatch({"op": op, "session": state["session"], **kw}, home)

    return state, call, Files(home / state["session"])


def test_pdf_navigation_and_deferred_read(book, tmp_path):
    s, call, fs = book
    graph = call("outline")["book"]
    assert graph["order"] == ["T002", "T003", "T004"]
    assert graph["unit"] == "T002"
    root = fs.root / "sources/S01/v1"
    assert sorted(p.name for p in (root / "render").iterdir()) == ["p00002.png", "p00003.png"]
    assert not (root / "units").exists()
    assert (root / "original.pdf").read_bytes() == (tmp_path / "test.pdf").read_bytes()
    (tmp_path / "test.pdf").unlink()
    rows = call("catalog")["outline"]
    intro, variables = rows[1]["material"], rows[2]["material"]
    pos = call("locate", material=variables)["location"]
    assert pos["first"] == 3 and pos["last"] == 5
    assert 0.4 < pos["top"] < 0.7
    assert call("locate", material=intro)["location"]["bottom"] == pos["top"]
    assert "Variables text" not in call("read", material=intro)["content"][-1]["text"]
    assert "Intro continued" not in call("overview", material=variables)["sample"]
    first = call("read", material=variables, limit=1)
    assert first["more"] and "Variables text" in first["content"][0]["text"]
    block = call("read", material=variables, offset=1)["content"][0]
    assert not block["text"] and not block["blank"]
    with Image.open(block["images"][0]["path"]) as image:
        assert image.getpixel((300, 600)) == (0, 0, 255)
    assert fs.last_event()["ticket"] == s["ticket"]
    assert not call("locate", material={**variables, "version": 9})["ok"]


def test_combined_materials_and_return(book, tmp_path):
    s, call, fs = book
    extra = tmp_path / "note.md"
    extra.write_text("# Differences\n样本")
    link = call("attach", ticket=s["ticket"], source=str(extra))
    assert link["material_id"] == "S02"
    assert call("attach", ticket="00000000-abcdefabcdef", source=str(extra))["error"] == "stale"
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "app.py").write_text("raise RuntimeError('never run')")
    (repo / "secret.txt").write_text("invisible")
    link = call("attach", ticket=s["ticket"], source=str(repo))
    assert link["material_id"] == "S03" and len(link["outline"]) == 1
    assert (
        "app.py"
        in call("locate", material=link["outline"][0]["material"])["location"]["locations"][0]
    )
    cmd = "/supplement S02.v1.A00001,S01.v1.A00003,S03.v1.A00001 比较图和代码"
    result = call("send", ticket=s["ticket"], text=cmd)
    assert result["ok"], result
    info = result["guidance"]["book"]
    assert [ref["material_id"] for ref in info["materials"]] == ["S02", "S01", "S03"]
    manifest = fs.read(fs.last_event()["unit_base"] + "/manifest.json")
    assert manifest["units"][1]["images"]
    assert manifest["units"][-1]["material"]["material_id"] == "S03"
    for _ in range(2):
        result = call("send", ticket=result["ticket"], text="对")
    assert result["guidance"]["book"]["unit"] == "T002"


def test_invalid_start_waits_for_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    start = dispatch(
        {
            "op": "start",
            "article": "# 第一章\n样本\n# 第二章\n样本",
            "kind": "book",
            "start_at": "第三章",
            "industry": False,
        },
        tmp_path,
    )
    assert start["phase"] == "range" and "起止" in start["message"]
    session = start["session"]
    assert len(dispatch({"op": "catalog", "session": session}, tmp_path)["outline"]) == 2
    state = dispatch(
        {"op": "send", "session": session, "ticket": start["ticket"], "text": "/range T002"},
        tmp_path,
    )
    assert state["guidance"]["book"]["unit"] == "T002"


def test_model_uses_actual_bitmap_and_rejects_tampering(book, monkeypatch):
    _, _, fs = book
    model = Model(fs, {"provider": "codex", "model": "default"})
    lib = Library(fs, 1)
    doc = lib.read(lib.outline()[2]["material"])[1]
    monkeypatch.setattr(agents.shutil, "which", lambda _: "/usr/bin/codex")

    def run(args, **kwargs):
        path = Path(args[args.index("--image") + 1])
        assert path.name == "p00004.png" and path.read_bytes().startswith(b"\x89PNG")
        assert "有效区域" in kwargs["input"]
        return subprocess.CompletedProcess(
            args, 0, '{"summary":"蓝色直方图","questions":[],"anchors":[]}', ""
        )

    monkeypatch.setattr(agents.subprocess, "run", run)
    assert model.ask("read", Note, "阅读", doc)["summary"] == "蓝色直方图"
    cite = {"source": "S01", "visual": True, "excerpt": "柱状图"}
    assert valid_citation(cite, {"S01": doc})
    assert not valid_citation(cite, {"S01": {"text": "柱状图"}})
    assert not valid_citation({**cite, "visual": False}, {"S01": doc})
    (fs.root / doc["images"][0]["ref"]).write_bytes(b"not original")
    with pytest.raises(ValueError, match="校验"):
        model.ask("read", Note, "阅读", doc)


def test_versions_and_html(tmp_path):
    fs = Files(tmp_path / "state")
    path = tmp_path / "source.html"
    for n in (1, 2):
        lib = Library(fs, n)
        path.write_text(f"<h1>Intro</h1><p>value {n}</p><script>hidden</script>")
        lib.ingest(str(path), True)
    ref = lib.outline()[0]["material"]
    assert "value 2" in lib.read(ref)[0]["text"]
    assert "value 1" in lib.read({**ref, "version": 1})[0]["text"]
    assert "hidden" not in lib.overview(ref)
    assert lib.search("value")["S00001"]["material"] == ref


def test_explicit_reindex_before_first_question_only(tmp_path, monkeypatch):
    pdf = sample(tmp_path / "book.pdf")
    sid = "f" * 16
    fs = runtime.create(
        tmp_path / sid,
        {
            "id": sid,
            "source": str(pdf),
            "chat": True,
            "kind": "book",
            "goal": "从第二章开始",
            "questions": [],
            "seed": "",
            "context": "",
            "industry": False,
            "web": False,
            "direct": False,
            "references": [],
        },
    )
    from auto_learn.storage import digest

    old = {
        **runtime.initial(fs.read("session.json")),
        "phase": "material",
        "ticket": "00000001-123456abcdef",
        "origin": str(pdf),
        "seq": 1,
    }
    fs.write("events/00000001.json", old)
    fs.write(
        f"runtime/inbox/{digest(old['ticket'])}.json", {"text": "继续分析", "ticket": old["ticket"]}
    )
    fs.write("sources/S01/v1/keep.txt", "old")
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    ticket = dispatch({"op": "list"}, tmp_path)["sessions"][0]["reindex_ticket"]
    request = {"op": "reindex", "ticket": ticket, "session": sid}
    started = dispatch(request, tmp_path)
    assert started["guidance"]["book"]["unit"] == "T002"
    assert started["guidance"]["book"]["materials"][0]["version"] == 2
    assert fs.read("events/00000001.json") == old and fs.read("sources/S01/v1/keep.txt") == "old"
    assert dispatch(request, tmp_path)["error"] == "stale"
    assert dispatch({"op": "resume", "session": sid}, tmp_path)["ticket"] == started["ticket"]


def test_blank_book_and_article_never_award_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "Model", lambda *_: Coach())
    writer = PdfWriter()
    writer.add_blank_page(300, 400)
    path = tmp_path / "empty.pdf"
    writer.write(path)
    request = {"op": "start", "source": str(path), "industry": False}
    article = dispatch({**request, "kind": "article"}, tmp_path)
    assert article["phase"] == "material"
    book = dispatch(request, tmp_path)
    assert book["phase"] == "done", book
    assert book["guidance"]["book"]["read_sections"] == 0
    assert not book["guidance"]["book"]["complete"]


def test_printed_contents_calibrate_page_offset(tmp_path):
    from pypdf import PdfReader

    pdf = PdfReader(sample(tmp_path / "base.pdf"))
    writer = PdfWriter()
    toc = writer.add_page(pdf.pages[0])
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 18 Tf 20 350 Td (Contents) Tj 0 -30 Td (Chapter 1 ... 1) Tj 0 -30 Td (Chapter 2 ... 2) Tj ET"
    )
    toc[NameObject("/Contents")] = writer._add_object(stream)
    for page in pdf.pages:
        writer.add_page(page)
    path = tmp_path / "no-bookmarks.pdf"
    writer.write(path)
    library = Library(Files(tmp_path / "read"), 1)
    library.ingest(str(path), True)
    rows = library.outline()
    assert [r["title"] for r in rows] == ["目录", "Chapter 1", "Chapter 2"]
    assert library.locate(rows[2]["material"])["first"] == 3
