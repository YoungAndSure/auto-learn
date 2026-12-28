"""Versioned material addresses and format-independent views for LangGraph nodes."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from ..sources import MIB, fetch, terms
from ..storage import digest
from .pdf import PDF
from .text import Epub, Repository, Text, Web

ADAPTERS = {a.name: a for a in (Text, Web, Epub, Repository, PDF)}


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    material_id: str = Field(pattern=r"^S[0-9]{2,8}$")
    version: int = Field(ge=1)
    anchor: str = Field(pattern=r"^A[0-9]{5,10}$")


def root_source(state):
    return f"sources/S01/v{state['source']}"


def source(state):
    return state.get("unit_base") or root_source(state)


def incoming(path, body):
    remote = path.startswith("https://")
    if body is not None:
        return Text, body.encode()
    if (not remote and Path(path).is_dir()) or re.fullmatch(
        r"https://github\.com/[\w.-]+/[\w.-]+/?", path
    ):
        return Repository, None
    raw = fetch(path, 50 * MIB, explicit=True) if remote else Path(path).read_bytes()
    ext = Path(urlsplit(path).path if remote else path).suffix.lower()
    if ext == ".pdf" or raw.startswith(b"%PDF"):
        return PDF, raw
    if ext == ".epub" or (remote and raw.startswith(b"PK")):
        return Epub, raw
    return (Web if remote or ext in {".html", ".htm"} else Text), raw


class Library:
    def __init__(self, fs, version, material_id="S01"):
        self.fs = fs
        self.version = version
        self.mid = material_id
        self.base = f"sources/{material_id}/v{version}"
        self.key = self.base + "/catalog.json"

    def ingest(self, path, book, body=None):
        if not self.fs.exists(self.key):
            cls, data = incoming(path, body)
            adapter = cls(self.fs, self.base)
            adapter.ingest(data, path, book)
            self.build_index(adapter)
        if not book and self.deferred():
            self.prepare(self.base, [row["material"] for row in self.outline()])

    def build_index(self, adapter):
        rows = adapter.build_index()
        locators = {}
        for i, row in enumerate(rows, 1):
            anchor = f"A{i:05}"
            locators[anchor] = row.pop("locator")
            row.update(
                id=f"T{i:03}",
                material={"material_id": self.mid, "version": self.version, "anchor": anchor},
            )
        # Preserve the established local S aliases within an article.
        manifest = self.fs.read(self.base + "/manifest.json")
        by_id = {uid: row["material"] for row in rows for uid in row.pop("refs", [])}
        self.fs.write(self.base + "/book/outline.json", rows)
        for unit in manifest["units"]:
            unit["material"] = by_id[unit["id"]]
        self.fs.write(self.base + "/manifest.json", manifest)
        self.fs.write(self.key, {"adapter": adapter.name, "locators": locators})

    def deferred(self):
        return bool(self.outline()) and not self.fs.read(self.base + "/manifest.json")["units"]

    def headings_only(self):
        from ..book import heading

        return all(
            heading(line.strip())
            for u in self.fs.read(self.base + "/manifest.json")["units"]
            for line in self.fs.read(u["ref"]).splitlines()
            if line.strip()
        )

    def outline(self):
        return self.fs.read(self.base + "/book/outline.json")

    def ensure_index(self):
        if not self.fs.exists(self.key):
            # Old text snapshots remain addressable without requiring the source.
            self.build_index(Text(self.fs, self.base))

    def resolve(self, reference):
        ref = Reference.model_validate(reference)
        base = f"sources/{ref.material_id}/v{ref.version}"
        path = base + "/catalog.json"
        if not self.fs.exists(path):
            raise ValueError("材料版本不存在")
        catalog = self.fs.read(path)
        if ref.anchor not in catalog["locators"]:
            raise ValueError("材料标记不存在")
        return ADAPTERS[catalog["adapter"]](self.fs, base), catalog["locators"][ref.anchor]

    def overview(self, reference):
        adapter, loc = self.resolve(reference)
        return adapter.overview(loc)

    def locate(self, reference):
        adapter, loc = self.resolve(reference)
        return adapter.locate(loc)

    def count(self, reference):
        adapter, loc = self.resolve(reference)
        return adapter.count(loc)

    def read(self, reference, offset=0, limit=None):
        adapter, loc = self.resolve(reference)
        return [dict(block, material=reference) for block in adapter.read(loc, offset, limit)]

    def prepare(self, base, references):
        units = []
        for reference in references:
            for block in self.read(reference):
                if block.get("blank"):
                    continue
                uid = f"S{len(units) + 1:05}"
                text = block.pop("text")
                ref = self.fs.write(f"{base}/units/{uid}.txt", text)
                units.append(dict(block, id=uid, ref=ref, hash=digest([text, block["images"]])))
            adapter, _ = self.resolve(reference)
            if not self.fs.exists(adapter.base + "/index.json"):
                # Incremental full-text search over material that has actually been opened.
                self.fs.write(
                    adapter.base + "/opened/" + reference["anchor"] + ".json",
                    [u for u in units if u["material"] == reference],
                )
        original = self.fs.read(self.base + "/manifest.json")
        self.fs.write(
            base + "/manifest.json",
            {**original, "units": units, "failed": [], "excluded": [], "materials": references},
        )

        return len(units)

    def search(self, query):
        if self.fs.exists(self.base + "/index.json"):
            return View(self.fs, self.base).search(query, [])
        # An outline hit is a lead. Read only the matching sections, not the entire book.
        tokens = terms(query)
        rows = self.outline()

        def score(row):
            return len(tokens & terms(row["chapter"] + " " + row["title"] + " " + row["sample"]))

        seen = []
        for path in (self.fs.root / self.base / "opened").glob("*.json"):
            for unit in self.fs.read(path):
                text = self.fs.read(unit["ref"])
                weight = len(tokens & terms(text))
                if weight:
                    seen.append((weight, unit, text))
        hits = {}
        for _, unit, text in sorted(seen, key=lambda item: -item[0])[:3]:
            hits[f"R{len(hits) + 1}"] = {**unit, "text": text, "location": unit["at"]}

        for row in sorted(rows, key=score, reverse=True)[:3]:
            if len(hits) >= 3 or not score(row):
                break
            block = self.read(row["material"], limit=1)[0]
            hits[row["id"]] = {**block, "location": block["at"]}
        return hits


class View:
    """The only local S-number namespace used by readers, search and verification."""

    def __init__(self, fs, base):
        self.fs, self.base = fs, base
        self.manifest = fs.read(base + "/manifest.json")
        self.units = self.manifest["units"]

    def content(self, unit):
        doc = {"location": unit["at"], "ref": unit["ref"], "text": self.fs.read(unit["ref"])}
        for key in ("material", "images", "page"):
            if unit.get(key):
                doc[key] = unit[key]
        return doc

    def search(self, query, refs, limit=3):
        index = self.fs.read(self.base + "/index.json")
        tokens = terms(query)

        def score(u):
            return len(tokens.intersection(index[u["id"]])) + (4 if u["id"] in refs else 0)

        return {
            u["id"]: self.content(u) for u in sorted(self.units, key=score, reverse=True)[:limit]
        }


def visible(fs, block):
    """Expose local visual attachments to the conversational client, never to web search."""
    if not block.get("images"):
        return block
    return {
        **block,
        "images": [{**img, "path": str(fs.root / img["ref"])} for img in block["images"]],
    }
