"""A one-shot loopback form for passing long browser text to a waiting graph."""

import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs


def receive(timeout=180, announce=None):
    route = "/" + secrets.token_urlsafe(32)
    result = []

    class Form(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=UTF-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; form-action 'self'; frame-ancestors 'none'",
            )
            self.send_header("Referrer-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            if self.path != route or self.headers.get("Host") != host:
                return self.send_error(404)
            self.reply(
                '<title>Auto Learn</title><form method="post"><label>材料正文<textarea name="article" rows="12" cols="80" required></textarea></label><button>交给本机学习任务</button></form>'
            )

        def do_POST(self):
            if (
                self.path != route
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != origin
            ):
                return self.send_error(403)
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or len(length) > 9 or not 0 < int(length) <= 8 * 1024 * 1024:
                return self.send_error(413)
            body = parse_qs(self.rfile.read(int(length)).decode("utf-8", errors="replace"))
            text = body.get("article", [""])[0].replace("\r\n", "\n")
            if not text.strip():
                return self.send_error(400)
            result.append(text)
            self.reply(f"本机已收到 {len(text)} 个字符。可以关闭本页。")

        def setup(self):
            super().setup()
            self.connection.settimeout(8)

    with HTTPServer(("127.0.0.1", 0), Form) as server:
        host = f"127.0.0.1:{server.server_port}"
        origin = "http://" + host
        if announce:
            announce(origin + route)
        else:
            print("LOCAL_FORM " + origin + route, file=sys.stderr, flush=True)
        end = time.monotonic() + timeout
        while not result and time.monotonic() < end:
            server.timeout = max(0, end - time.monotonic())
            server.handle_request()
    if not result:
        raise TimeoutError("材料交接超时")
    return result[0]
