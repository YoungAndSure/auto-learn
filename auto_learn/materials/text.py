"""Adapters for files with a text representation and repositories."""

import hashlib

from ..book import index_book
from ..sources import Reader, epub, html
from ..storage import digest


class Text:
    name = "text"

    def __init__(self, fs, base):
        self.fs, self.base = fs, base

    def extract(self, reader, data, name):
        reader.add(name, data.decode("utf-8-sig"))

    def ingest(self, data, source, book):
        reader = Reader(self.fs, self.base, book)
        self.fs.write_bytes(self.base + "/original", data)
        reader.revision = hashlib.sha256(data).hexdigest()
        self.extract(reader, data, source.rsplit("/", 1)[-1])
        reader.save(source)

    def build_index(self):
        manifest = self.fs.read(self.base + "/manifest.json")
        if not manifest["units"]:
            return []
        groups = index_book(self.fs, self.base)
        return [dict(row, locator={"refs": row["refs"]}) for row in groups]

    def read(self, locator, offset=0, limit=None):
        units = {u["id"]: u for u in self.fs.read(self.base + "/manifest.json")["units"]}
        ids = locator["refs"][offset : None if limit is None else offset + limit]
        items = []
        for uid in ids:
            unit = units[uid]
            text = self.fs.read(unit["ref"])
            if digest(text) != unit["hash"]:
                raise ValueError("原文快照与存档不一致")
            items.append(
                {
                    "at": unit["at"],
                    "text": text,
                    "images": [],
                    "original": uid,
                    "original_ref": unit["ref"],
                }
            )
        return items

    def count(self, locator):
        return len(locator["refs"])

    def locate(self, locator):
        units = {u["id"]: u for u in self.fs.read(self.base + "/manifest.json")["units"]}
        return {"locations": [units[uid]["at"] for uid in locator["refs"]]}

    def overview(self, locator):
        return self.read(locator, limit=1)[0]["text"][:420]


class Web(Text):
    name = "web"

    def extract(self, reader, data, name):
        reader.add(name, html(data, reader.book))


class Epub(Text):
    name = "epub"

    def extract(self, reader, data, name):
        for member, text in epub(data, reader.book):
            reader.add(member, text)


class Repository(Text):
    name = "repository"

    def ingest(self, data, source, book):
        # Snapshot only eligible files. Do not archive secrets, .git or symlinks.
        Reader(self.fs, self.base).read(source)
