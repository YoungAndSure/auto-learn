"""Read materials as data. No repository code, macros or page scripts are run."""

import io
import ipaddress
import os
import posixpath
import re
import socket
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from defusedxml import ElementTree
from pypdf import PdfReader

from .storage import digest

SKIP = {
    ".git",
    ".venv",
    ".uv-cache",
    "venv",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "__pycache__",
    ".cache",
    "target",
    "learning",
    "coverage",
}
CODE = {
    "txt",
    "md",
    "rst",
    "mdx",
    "py",
    "pyi",
    "js",
    "jsx",
    "ts",
    "tsx",
    "go",
    "java",
    "kt",
    "c",
    "cpp",
    "cc",
    "h",
    "hpp",
    "m",
    "swift",
    "cs",
    "rs",
    "rb",
    "sh",
    "lua",
    "sql",
    "scala",
    "php",
    "css",
    "vue",
    "svelte",
    "html",
    "htm",
    "toml",
    "yaml",
    "yml",
    "json",
    "ipynb",
    "ex",
    "exs",
    "dart",
    "jl",
    "r",
    "zig",
}
SENSITIVE = re.compile(
    r"(?i)(secret|credential|password|private[_-]?key|^id_rsa|\.min\.|lock\.json|\.lock$)"
)
MIB = 1024 * 1024


def fetch(url, limit=12 * MIB, *, explicit=False):
    """Fetch a public HTTPS page, pinning the validated IP even across redirects."""
    for _ in range(5):
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.port not in (443, None)
        ):
            raise ValueError("仅接受公开的 HTTPS 地址")
        host = parts.hostname.encode("idna").decode()
        ips = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ip = ipaddress.ip_address(ips[0][4][0])
        # Some desktop TUN proxies answer public DNS queries in this benchmark range.
        # Trust it only for a named HTTPS source explicitly supplied by the learner.
        proxy_dns = (
            ip in ipaddress.ip_network("198.18.0.0/15")
            and host != str(ip)
            and (explicit or os.getenv("LEARN_TUN_DNS") == "1")
        )
        if (not ip.is_global or ip.is_multicast) and not proxy_dns:
            raise ValueError("拒绝访问非公网地址")
        target = httpx.URL(url).copy_with(host=str(ip))
        with (
            httpx.Client(trust_env=False) as client,
            client.stream(
                "GET", target, headers={"host": host}, extensions={"sni_hostname": host}, timeout=25
            ) as res,
        ):
            if res.is_redirect:
                url = urljoin(url, res.headers["location"])
                continue
            res.raise_for_status()
            data = bytearray()
            for piece in res.iter_bytes(65536):
                data.extend(piece)
                if len(data) > limit:
                    raise ValueError("下载内容超出大小限制")
            return bytes(data)
    raise ValueError("重定向次数过多")


def html(data, headings=False):
    soup = BeautifulSoup(data, "html.parser")
    for item in soup.select("script, style, noscript, nav, footer, svg"):
        item.decompose()
    if headings:
        for tag in soup.select("h1,h2,h3,h4,h5,h6"):
            tag.replace_with("#" * int(tag.name[1]) + " " + tag.get_text(" ", strip=True))
    return (soup.find("article") or soup.find("main") or soup).get_text("\n", strip=True)


def epub(data, headings=False):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(x.file_size for x in z.infolist()) > 200 * MIB:
            raise ValueError("EPUB 解压后超过 200 MB")
        root = ElementTree.fromstring(z.read("META-INF/container.xml"))
        path = root.find(".//{*}rootfile").attrib["full-path"]
        package = ElementTree.fromstring(z.read(path))
        items = {item.get("id"): item.get("href") for item in package.findall(".//{*}item")}
        for entry in package.findall(".//{*}itemref"):
            href = unquote(items[entry.get("idref")])
            member = posixpath.normpath(posixpath.join(posixpath.dirname(path), href))
            yield href, html(z.read(member), headings)


def excluded(name):
    p = PurePosixPath(name)
    return (
        any(x.startswith(".") or x in SKIP for x in p.parts)
        or SENSITIVE.search(name)
        or (
            p.suffix.lower()[1:] not in CODE
            and p.name.lower() not in {"readme", "makefile", "dockerfile", "license"}
        )
    )


def split(text, size=6500, first_line=1):
    start = 0
    line = first_line
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut >= 0:
                end = cut + 1
        piece = text[start:end]
        if piece.strip():
            yield f"L{line}-{line + piece.rstrip(chr(10)).count(chr(10))}", piece
        line += piece.count("\n")
        start = end


class Reader:
    def __init__(self, fs, base, book=False):
        self.book = book
        self.fs, self.base = fs, base
        self.units = []
        self.exclusions = []
        self.failures = []
        self.revision = None

    def add(self, location, text):
        if not text.strip():
            self.failures.append(f"{location} 无文本，可能需要 OCR")
            return
        if self.book:
            from .book import add_sections

            return add_sections(self, location, text)
        for lines, chunk in split(text):
            self.append(location, lines, chunk)

    def append(self, location, lines, chunk, **metadata):
        uid = f"S{len(self.units) + 1:05}"
        key = self.fs.write(f"{self.base}/units/{uid}.txt", chunk)
        self.units.append(
            {**metadata, "id": uid, "at": f"{location} {lines}", "ref": key, "hash": digest(chunk)}
        )

    def code(self, name, size, read):
        if excluded(name) or size > MIB:
            self.exclusions.append(name)
            return
        try:
            raw = read()
            if b"\0" in raw:
                self.exclusions.append(name)
                return
            self.add(name, raw.decode("utf-8-sig"))
        except (OSError, UnicodeError) as e:
            self.failures.append(f"{name} {type(e).__name__}")

    def directory(self, path):
        try:

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(path), *args], stderr=subprocess.DEVNULL
                )

            names = git("ls-files", "-z").decode().strip("\0").split("\0")
            self.revision = git("rev-parse", "HEAD").decode().strip()
        except (OSError, subprocess.CalledProcessError):
            names = []
            for directory, dirs, files in os.walk(path):
                for d in dirs.copy():
                    sub = Path(directory) / d
                    if (
                        d.startswith(".")
                        or d in SKIP
                        or sub.is_symlink()
                        or sub.resolve() == self.fs.root.resolve()
                    ):
                        dirs.remove(d)
                        self.exclusions.append(str(sub.relative_to(path)) + "/")
                names.extend(str((Path(directory) / f).relative_to(path)) for f in files)
        for name in sorted(names):
            file = path / name
            if (
                not file.is_file()
                or file.resolve() != file
                or file.is_relative_to(self.fs.root.resolve())
            ):
                self.exclusions.append(name)
                continue
            self.code(name, file.stat().st_size, file.read_bytes)

    def read(self, source):
        key = self.base + "/manifest.json"
        if self.fs.exists(key) and self.fs.read(key)["units"]:
            return
        url = source.startswith("https://")
        repo = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+)/?", source)
        if repo:
            owner, project = repo.groups()
            body = fetch(
                f"https://codeload.github.com/{owner}/{project.removesuffix('.git')}/zip/HEAD",
                50 * MIB,
                explicit=True,
            )
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                if sum(x.file_size for x in z.infolist()) > 300 * MIB:
                    raise ValueError("仓库过大，请指定本地子目录")
                self.revision = z.comment.decode(errors="replace") or digest(body.hex())
                for item in z.infolist():
                    if not item.is_dir():
                        self.code(
                            item.filename.partition("/")[2],
                            item.file_size,
                            lambda item=item: z.read(item),
                        )
        elif not url and Path(source).is_dir():
            self.directory(Path(source).resolve())
        else:
            name = Path(urlsplit(source).path if url else source)
            data = fetch(source, 50 * MIB, explicit=True) if url else name.read_bytes()
            ext = name.suffix.lower()
            if ext == ".pdf" or data.startswith(b"%PDF"):
                pdf = PdfReader(io.BytesIO(data))
                destinations = {}
                if self.book:
                    from .book import bookmarks

                    destinations = bookmarks(pdf)
                for number, page in enumerate(pdf.pages, 1):
                    try:
                        text = page.extract_text() or ""
                    except Exception as e:  # noqa: BLE001 - preserve a book even if a page fails
                        self.failures.append(f"第 {number} 页 {type(e).__name__}")
                        continue
                    start = len(self.units)
                    self.add(f"第 {number} 页", text)
                    if number in destinations and len(self.units) > start:
                        self.units[start]["bookmark"] = destinations[number]
            elif ext == ".epub" or (url and data.startswith(b"PK")):
                for member, text in epub(data, self.book):
                    self.add(member, text)
            elif ext in {".html", ".htm"} or url:
                self.add(source, html(data, self.book))
            else:
                self.add(name.name, data.decode("utf-8-sig"))
        self.save(source)

    def save(self, source):
        self.fs.write(
            self.base + "/manifest.json",
            {
                "source": source,
                "revision": self.revision,
                "units": self.units,
                "excluded": self.exclusions,
                "failed": self.failures,
            },
        )


def terms(text):
    text = text.lower()
    words = set(re.findall(r"[a-z_0-9]{2,}", text))
    for phrase in re.findall(r"[一-鿿]+", text):
        words.update(phrase[i : i + 2] for i in range(max(1, len(phrase) - 1)))
    return words
