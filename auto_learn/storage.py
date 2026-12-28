"""Atomic artifacts. A numbered event is a snapshot at a user-visible boundary."""

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Files:
    def __init__(self, root):
        self.root = Path(root)

    def exists(self, key):
        return (self.root / key).is_file()

    def read(self, key):
        text = (self.root / key).read_text(encoding="utf8")
        return json.loads(text) if str(key).endswith(".json") else text

    def write(self, key, data):
        dest = self.root / key
        if dest.suffix == ".json":
            data = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        return self.write_bytes(key, data.encode("utf8"))

    def write_bytes(self, key, data):
        dest = self.root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=dest.parent, delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, dest)
        return key

    @contextmanager
    def lock(self):
        with (self.root / "runtime/lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("任务正在另一个进程中运行") from None
            yield

    def last_event(self):
        entry = max((self.root / "events").glob("*.json"), default=None)
        return self.read(entry) if entry else None
