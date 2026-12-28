"""PDF adapter. Bookmark destinations are cheap. Resolve boundaries only on demand."""

import hashlib
import io
import re
from contextlib import contextmanager
from threading import RLock

import pypdfium2 as pdfium
from PIL import Image, ImageChops

# PDFium is process-global and must not run concurrently in model worker threads.
_LOCK = RLock()


def clean(value):
    return " ".join(value.split())


def location(page, label):
    human = f"（书页 {label}）" if label and label != str(page) else ""
    return f"PDF 第 {page} 页{human}"


def bookmarks(pdf):
    rows, parents = [], []
    for mark in pdf.get_toc():
        dest = mark.get_dest()
        title = clean(mark.get_title())
        parents = parents[: mark.level]
        path = [*parents, title]
        parents = path
        number = dest.get_index() if dest else None
        if number is None or not 0 <= number < len(pdf) or not title:
            continue
        page = number + 1
        mode, coords = dest.get_view()
        top = None
        if mode == pdfium.raw.PDFDEST_VIEW_XYZ and len(coords) > 1 and coords[1] > 0:
            top = coords[1]
        elif mode == pdfium.raw.PDFDEST_VIEW_FITH and coords and coords[0] > 0:
            top = coords[0]
        if rows and rows[-1]["page"] == page and rows[-1]["path"] == path:
            continue
        rows.append({"page": page, "path": path, "top": top, "via": "bookmark"})
    return sorted(rows, key=lambda x: x["page"])


def printed_contents(pdf):
    """Calibrate a printed TOC against a small sample, never search the entire body."""
    labels = {pdf.get_page_label(i): i + 1 for i in range(len(pdf))}
    cache = {}

    def lines(number):
        if number not in cache:
            page = pdf[number - 1]
            try:
                cache[number] = [
                    clean(line) for line in page.get_textpage().get_text_bounded().splitlines()
                ]
            finally:
                page.close()
        return cache[number]

    entries = []
    toc = None
    for i in range(1, min(12, len(pdf)) + 1):
        items = lines(i)
        if toc is None and any(
            re.fullmatch(r"table of contents|contents|目\s*录", line, re.IGNORECASE)
            for line in items
        ):
            toc = i
        if toc is None:
            continue
        count = 0
        for line in items:
            match = re.fullmatch(r"(.{2,110}?)(?:\s+|\.{2,}|…+)\s*(\d{1,5})", line)
            if not match:
                continue
            title = match[1].rstrip(" .…")
            number = int(match[2])
            if not title or not number or (entries and number < entries[-1][1]):
                continue
            entries.append((title, number))
            count += 1
        if not count and entries:
            break
    if not entries:
        return []

    def matches(title, number):
        bare = re.sub(r"^(?:chapter\s+)?\d+(?:\.\d+)*\.?\s+", "", title, flags=re.IGNORECASE)
        targets = {t.casefold() for t in (title, bare) if len(t) >= 2}
        return any(line.casefold() in targets for line in lines(number)[:18])

    title, first = entries[0]
    candidates = [labels.get(str(first)), first, *range(toc + 1, min(toc + 12, len(pdf)) + 1)]
    for page in dict.fromkeys(candidates):
        if page is None or not toc < page <= len(pdf) or not matches(title, page):
            continue
        delta = page - first
        if entries[-1][1] + delta > len(pdf):
            continue
        if len(entries) > 1 and not any(matches(t, n + delta) for t, n in entries[1:4]):
            continue
        rows = [{"page": toc, "path": ["目录"], "top": None, "via": "contents"}]
        parent = ""
        for title, number in entries:
            path = [title]
            if re.match(r"^(?:chapter\s+)?\d+\.?\s+|^第.+章", title, re.IGNORECASE):
                parent = title
            elif parent and re.match(r"^\d+\.\d+|^第.+节", title):
                path.insert(0, parent)
            rows.append({"page": number + delta, "path": path, "top": None, "via": "contents"})
        return rows
    return []


def navigation(pdf):
    rows = bookmarks(pdf)
    if len(rows) < 2:
        rows = printed_contents(pdf) or rows
    if len(rows) < 2 and len(pdf) > 4:
        rows = []
    # No reliable outline. Preserve every page with bounded temporary units.
    if not rows:
        rows = [
            {"page": i, "path": [f"第 {i} 页起"], "top": None, "via": "pages"}
            for i in range(1, len(pdf) + 1, 4)
        ]
    if rows[0]["page"] > 1:
        rows.insert(0, {"page": 1, "path": ["书前页"], "top": None, "via": "pages"})
    for row in rows:
        row["label"] = pdf.get_page_label(row["page"] - 1)
    return rows


def y_top(page, text, row):
    """Normalized vertical offset in displayed page coordinates."""
    left, bottom, right, top = page.get_bbox()
    angle = page.get_rotation()
    title = row["path"][-1]
    bare = re.sub(r"^(?:chapter\s+)?\d+(?:\.\d+)*\.?\s+", "", title, flags=re.IGNORECASE)
    for phrase in dict.fromkeys([title, bare]):
        if len(phrase) < 2:
            continue
        finder = text.search(phrase)
        hits = []
        while (found := finder.get_next()) and len(hits) < 12:
            x0, y0, x1, y1 = text.get_charbox(found[0])
            offset = {
                0: (top - y1) / (top - bottom),
                90: (x0 - left) / (right - left),
                180: (y0 - bottom) / (top - bottom),
                270: (right - x1) / (right - left),
            }[angle]
            if 0 <= offset < 1:
                hits.append(offset)
        if hits:
            # Running headers often repeat a title before the actual heading.
            pos = next((v for v in hits if v > 0.105), hits[0])
            return (0.0 if pos < 0.11 else round(max(0, pos - 0.008), 6)), "heading"
    if row["top"] and not angle and bottom < row["top"] <= top:
        return max(0, (top - row["top"]) / (top - bottom)), "destination"
    return 0.0, "page"


def text_region(page, text, start, stop):
    l, b, r, t = page.get_bbox()
    w, h = r - l, t - b
    rect = {
        0: (l, t - stop * h, r, t - start * h),
        90: (l + start * w, b, l + stop * w, t),
        180: (l, b + start * h, r, b + stop * h),
        270: (r - stop * w, b, r - start * w, t),
    }[page.get_rotation()]
    return text.get_text_bounded(*rect).replace("\r\n", "\n").strip()


class PDF:
    name = "pdf"

    def __init__(self, fs, base):
        self.fs, self.base = fs, base
        self.path = base + "/original.pdf"

    @contextmanager
    def open(self):
        with _LOCK:
            data = (self.fs.root / self.path).read_bytes()
            if self.fs.exists(self.base + "/navigation.json"):
                meta = self.fs.read(self.base + "/navigation.json")
                if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                    raise ValueError("PDF 副本校验失败，请重新导入。")
            with pdfium.PdfDocument(data) as pdf:
                yield pdf

    def ingest(self, data, source, book=True):
        self.fs.write_bytes(self.path, data)
        with self.open() as pdf:
            if not len(pdf):
                raise ValueError("PDF 没有可读取的页面")
            rows = navigation(pdf)
            meta = {"pages": len(pdf), "sha256": hashlib.sha256(data).hexdigest(), "entries": rows}
        self.fs.write(self.base + "/navigation.json", meta)
        self.fs.write(
            self.base + "/manifest.json",
            {
                "source": source,
                "revision": meta["sha256"],
                "units": [],
                "failed": [],
                "excluded": [],
            },
        )

    def build_index(self):
        meta = self.fs.read(self.base + "/navigation.json")
        rows = meta["entries"]
        entries = []
        for i, row in enumerate(rows):
            end = rows[i + 1] if i + 1 < len(rows) else None
            page = row["page"]
            path = row["path"]
            last = end["page"] if end else meta["pages"]
            entries.append(
                {
                    "title": path[-1],
                    "chapter": " / ".join(path[:-1]),
                    "sample": "",
                    "start": location(page, row["label"]),
                    "end": f"第 {last} 页以内",
                    "fallback": row["via"] == "pages",
                    "locator": {"index": i},
                }
            )
        return entries

    def _point(self, pdf, rows, i):
        if i >= len(rows):
            return len(pdf) + 1, 0.0, "end"
        row = rows[i]
        n = row["page"]
        if i == 0 or row["via"] == "pages":
            return n, 0.0, "page"
        key = f"{self.base}/bounds/{i:05}.json"
        if not self.fs.exists(key):
            page = pdf[n - 1]
            try:
                y, how = y_top(page, page.get_textpage(), row)
            finally:
                page.close()
            # A chapter opener may begin below a full-width illustration.
            if len(row["path"]) == 1 and y < 0.4 and rows[i - 1]["page"] != n:
                y = 0.0
            self.fs.write(key, [n, y, how])
        return tuple(self.fs.read(key))

    def _span(self, pdf, locator):
        rows = self.fs.read(self.base + "/navigation.json")["entries"]
        i = locator["index"]
        first, top, how = self._point(pdf, rows, i)
        last, end, until = self._point(pdf, rows, i + 1)
        if first == last and end <= top:
            # Two unresolved destinations on one page must not produce an empty range.
            end = 1.0
            until = "shared_page"
        if end == 0:
            last -= 1
            end = 1.0
        return {
            "first": first,
            "top": top,
            "last": last,
            "bottom": end,
            "via": how,
            "until": until,
            "start_label": pdf.get_page_label(first - 1),
            "end_label": pdf.get_page_label(last - 1),
        }

    def count(self, locator):
        span = self.locate(locator)
        return span["last"] - span["first"] + 1

    def locate(self, locator):
        with self.open() as pdf:
            return self._span(pdf, locator)

    def overview(self, locator):
        with self.open() as pdf:
            span = self._span(pdf, locator)
            page = pdf[span["first"] - 1]
            try:
                end = span["bottom"] if span["first"] == span["last"] else 1
                return clean(text_region(page, page.get_textpage(), span["top"], end))[:420]
            finally:
                page.close()

    def _image(self, page, n, start, stop):
        key = f"{self.base}/render/p{n:05}.png"
        if not self.fs.exists(key):
            longest = max(page.get_size())
            bitmap = page.render(scale=min(3, 1800 / longest))
            try:
                image = bitmap.to_pil().convert("RGB")
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                self.fs.write_bytes(key, buf.getvalue())
            finally:
                bitmap.close()
        else:
            with Image.open(self.fs.root / key) as current:
                image = current.convert("RGB")
        region = image.crop(
            (0, int(start * image.height), image.width, max(1, round(stop * image.height)))
        )
        if ImageChops.invert(region).getbbox() is None:
            return None
        return {
            "ref": key,
            "sha256": hashlib.sha256((self.fs.root / key).read_bytes()).hexdigest(),
            "region": [0, start, 1, stop],
        }

    def read(self, locator, offset=0, limit=None):
        with self.open() as pdf:
            span = self._span(pdf, locator)
            first, last = span["first"], span["last"]
            stop = last + 1 if limit is None else min(last + 1, first + offset + limit)
            result = []
            for n in range(first + offset, stop):
                start = span["top"] if n == first else 0
                end = span["bottom"] if n == last else 1
                page = pdf[n - 1]
                try:
                    text = text_region(page, page.get_textpage(), start, end)
                    image = self._image(page, n, start, end)
                finally:
                    page.close()
                label = pdf.get_page_label(n - 1)
                result.append(
                    {
                        "at": location(n, label),
                        "page": n,
                        "text": text,
                        "images": [image] if image else [],
                        "blank": not image and not text,
                    }
                )
            return result
