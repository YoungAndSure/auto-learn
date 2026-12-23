import io
import zipfile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from auto_learn import research, sources
from auto_learn.contracts import Help
from auto_learn.model import Model
from auto_learn.storage import Files


def test_pdf_with_unreadable_page(tmp_path):
    writer = PdfWriter()
    page = writer.add_blank_page(300, 200)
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
    stream.set_data(b"BT /F1 12 Tf 10 150 Td (Hello) Tj ET")
    page[NameObject("/Contents")] = stream
    writer.add_blank_page(300, 200)
    writer.write(tmp_path / "book.pdf")
    fs = Files(tmp_path)
    sources.Reader(fs, "book").read(str(tmp_path / "book.pdf"))
    data = fs.read("book/manifest.json")
    assert "Hello" in fs.read(data["units"][0]["ref"])
    assert "第 2 页" in data["failed"][0]


def test_epub_order():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(
            "META-INF/container.xml", '<container><rootfile full-path="a/book.opf"/></container>'
        )
        z.writestr(
            "a/book.opf",
            '<package><manifest><item id="a" href="a.html"/><item id="b" href="b.html"/></manifest><spine><itemref idref="b"/><itemref idref="a"/></spine></package>',
        )
        z.writestr("a/a.html", "<p>alpha</p>")
        z.writestr("a/b.html", "<p>beta</p>")
    assert list(sources.epub(data.getvalue())) == [("b.html", "beta"), ("a.html", "alpha")]


def test_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("说明")
    (repo / "example.py").write_text("raise Exception('never run')")
    (repo / ".env").write_text("not included")
    (repo / "passwords.json").write_text("not included")
    (repo / "link.py").symlink_to(repo / "example.py")
    fs = Files(tmp_path / "store")
    sources.Reader(fs, "code").read(str(repo))
    data = fs.read("code/manifest.json")
    assert len(data["units"]) == 2
    assert set(data["excluded"]) == {".env", "passwords.json", "link.py"}


def test_split_retains_content():
    text = "零一二三\n" * 2000 + "a" * 9000
    assert "".join(piece for _, piece in sources.split(text)) == text


def test_public_only():
    for url in ("https://127.0.0.1/", "https://[::1]/", "file:///etc/hosts", "http://site.com"):
        with pytest.raises(ValueError):
            sources.fetch(url)


def test_web_evidence_must_be_fetched(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "search", lambda query: ["https://a", "https://b"])

    def retrieve(url, *a, **kw):
        if url == "https://b":
            raise OSError()
        return b"<article>evidence<script>no</script></article>"

    monkeypatch.setattr(research, "fetch", retrieve)
    docs, errors = research.web_documents(Files(tmp_path), ["test"], [])
    assert len(docs) == len(errors) == 1 and next(iter(docs.values()))["text"] == "evidence"


def test_model_retry_and_cache(tmp_path, monkeypatch):
    model = Model(Files(tmp_path), {"provider": "ollama", "model": "my-model"})
    responses = iter(["not valid", '{"text":"valid"}'])
    monkeypatch.setattr(model, "complete", lambda prompt: next(responses))
    for _ in range(2):
        assert model.ask("test", Help, "test", {}) == {"text": "valid"}
