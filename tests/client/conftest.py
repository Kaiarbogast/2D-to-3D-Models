"""Shared helpers for the black-box tests of ``sketch2piece.client``.

The client is tested against a stand-in server written here from
``contracts/server.yaml`` with the standard library only.  The stand-in

  * listens on 127.0.0.1, on a port chosen by the system, and nowhere else;
  * writes down every request it receives (method, address, headers, body);
  * behaves like a sketch2piece server by default (health, making pieces,
    asking again, files, zip, removing, password, 400/404/409/411/415, and -
    contract revision 3 - putting items on a piece, changing them and taking
    them off, with a new ``revision`` and new file contents each time);
  * can be told to misbehave: any status, any body, any header, a delay,
    hanging up without a word, raw bytes that are not a web answer at all, a
    Content-Length that lies, an answer that never ends.

Nothing in this file reads the client's source.  Every test gets a private
temporary folder (also the current folder while the test runs) that is removed
afterwards, and every stand-in server is stopped - also when the test fails.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import re
import select
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from contracts.client import TOKEN_ENV_VAR

HOST = "127.0.0.1"
ID_RE = re.compile(r"p[0-9a-f]{16}")
SAFE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
REQUEST_FIELDS = ("sketch", "description", "name", "use_model", "recipe", "height_mm", "mesh_step", "sprites", "work_size", "formats", "wait")
# items (server.yaml: ItemRequest, ItemChange, Item)
ITEM_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
ITEM_SETTINGS = ("placement", "x", "y", "scale", "rotate_deg", "flip", "thickness", "hidden")
ITEM_DEFAULTS = {"placement": "front", "x": 0.5, "y": 0.5, "scale": 1.0, "rotate_deg": 0.0, "flip": False, "thickness": None, "hidden": False}
MAX_ITEMS = 12
CANARY = "CANARY-outside-the-download-folder-41c7"
EVIL = b"EVIL-CONTENT-written-where-it-must-not-be-9e2f"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ALL_BYTES = bytes(range(256))
THREAD_PREFIX = "s2p-fake-server"
_UNSET = object()


def fake_bytes(label: str, size: int = 400) -> bytes:
    """Repeatable filler that is different for every label."""
    block = hashlib.sha256(label.encode("utf-8")).digest()
    return (block * (size // len(block) + 1))[:size]


SKETCH = PNG_SIGNATURE + ALL_BYTES + fake_bytes("the default sketch", 200)


def error_body(kind: str, message: str) -> dict:
    return {"error": {"kind": kind, "message": message}}


def chain(problem: BaseException) -> list[BaseException]:
    """An exception and everything a traceback would show with it: its cause,
    and its context unless that was switched off (``raise ... from None``)."""
    seen, todo = [], [problem]
    while todo:
        current = todo.pop()
        if current is None or any(current is other for other in seen):
            continue
        seen.append(current)
        todo.append(current.__cause__)
        if not current.__suppress_context__:
            todo.append(current.__context__)
    return seen


def chain_text(problem: BaseException) -> str:
    """Everything a traceback of ``problem`` could show: messages, reprs and
    arguments of the exception and of all exceptions chained to it."""
    parts = []
    for current in chain(problem):
        parts.extend([str(current), repr(current), repr(current.args), repr(getattr(current, "__dict__", {}))])
    return "\n".join(parts)


def snapshot(folder: Path) -> dict:
    """Every file and folder under ``folder``: relative name -> bytes (None for a folder)."""
    return {
        entry.relative_to(folder).as_posix(): (entry.read_bytes() if entry.is_file() else None)
        for entry in sorted(folder.rglob("*"))
    }


def listing(folder: Path) -> dict:
    """Like ``snapshot`` without reading the files: relative name -> (size,
    time of last change), None for a folder."""
    found = {}
    for entry in sorted(folder.rglob("*")):
        if entry.is_file():
            status = entry.stat()
            found[entry.relative_to(folder).as_posix()] = (status.st_size, status.st_mtime_ns)
        else:
            found[entry.relative_to(folder).as_posix()] = None
    return found


# --------------------------------------------------------------------------
# what the stand-in server is told to answer
# --------------------------------------------------------------------------
class Reply:
    """One answer of the stand-in server.

    status, body, headers   the ordinary parts (``json_body`` writes JSON)
    delay                   seconds to wait before answering
    close                   hang up without answering at all
    raw                     send exactly these bytes instead of a web answer
    declared_length         announce this Content-Length whatever the body is
    no_length               announce no Content-Length (the answer ends when
                            the connection closes)
    endless                 after the body keep sending filler until the
                            caller hangs up (or the server's cap is reached)
    hold                    after the body keep the connection open this long
                            (or until the caller hangs up)
    """

    def __init__(self, status: int = 200, body: bytes = b"", headers: dict | None = None, *, json_body=_UNSET,
                 content_type: str | None = None, delay: float = 0.0, close: bool = False, raw: bytes | None = None,
                 declared_length: int | None = None, no_length: bool = False, endless: bool = False, hold: float = 0.0) -> None:
        if json_body is not _UNSET:
            body = json.dumps(json_body).encode("utf-8")
            content_type = content_type or "application/json"
        self.status = status
        self.body = body
        self.headers = dict(headers or {})
        self.content_type = content_type
        self.delay = delay
        self.close = close
        self.raw = raw
        self.declared_length = declared_length
        self.no_length = no_length
        self.endless = endless
        self.hold = hold


class Seen:
    """One request as the stand-in server received it."""

    def __init__(self, method: str, target: str, headers: list[tuple[str, str]], body: bytes) -> None:
        self.method = method
        self.target = target
        self.path = target.split("?", 1)[0]
        self.headers = headers
        self.body = body
        self.fields = None  # the JSON object of a POST /api/pieces (or of an item request) that could be read
        self.sketch = None  # ... and its picture, decoded
        self.drawing = None  # the picture of an item request, decoded

    def header(self, name: str, default=None):
        for key, value in self.headers:
            if key.lower() == name.lower():
                return value
        return default

    def all_headers(self, name: str) -> list[str]:
        return [value for key, value in self.headers if key.lower() == name.lower()]

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    def __repr__(self) -> str:
        return f"<{self.method} {self.target} ({len(self.body)} bytes)>"


class FakePiece:
    """A piece as the stand-in server keeps it."""

    def __init__(self, pid: str, name: str, status: str, created: str) -> None:
        self.id = pid
        self.name = name
        self.status = status
        self.created = created
        self.finished = None
        self.error = None
        self.files: dict[str, list] = {}  # key -> [address, content]
        self.polls_left = 0  # how often it still says "not finished" when asked
        self.final = "done"
        self.asked = 0
        self.extra: dict = {}  # put on top of the document as it is (also to break it)
        self.drop: tuple = ()  # fields left out of the document (to break it)
        self.revision = 0  # how often its items were changed
        self.items: list[dict] = []  # what it wears, in the order it was put on
        self.drawings: dict[str, bytes] = {}  # item id -> the picture that was sent for it

    def wear(self, item_id: str = "sword", drawing: bytes = b"a drawing", **settings) -> dict:
        """Put an item on without a request (to prepare a test)."""
        item = {"id": item_id, **ITEM_DEFAULTS, **settings}
        self.items.append(item)
        self.drawings[item_id] = drawing
        self.rebuilt()
        return item

    def rebuilt(self) -> None:
        """One more change was made: the revision goes up and every file has
        new content under its old address."""
        self.revision += 1
        for key, (address, content) in list(self.files.items()):
            self.files[key] = [address, content[:8] + fake_bytes(f"{self.id}/{key}/revision {self.revision}")]

    def put(self, key: str, name_or_address: str, content: bytes) -> str:
        """List a file.  A plain name gets the usual address; anything else is
        listed exactly as given (for servers that misbehave)."""
        plain = re.fullmatch(r"[A-Za-z0-9._-]+", name_or_address) and name_or_address not in (".", "..")
        address = f"/api/pieces/{self.id}/files/{name_or_address}" if plain else name_or_address
        self.files[key] = [address, content]
        return address

    def finish(self, how: str = "done") -> None:
        self.status = how
        self.finished = "2026-01-05T10:00:07Z"
        if how == "failed" and self.error is None:
            self.error = {"kind": "SketchEmptyError", "message": "Nothing was drawn in the picture."}
        if how == "done" and not self.files:
            self.put("glb", f"{self.name}.glb", b"glTF" + ALL_BYTES + fake_bytes(f"{self.id}/glb"))
            self.put("preview", "preview.png", PNG_SIGNATURE + fake_bytes(f"{self.id}/preview"))
            self.put("sprites", f"{self.name}_sprites.png", PNG_SIGNATURE + fake_bytes(f"{self.id}/sprites"))
            self.put("sprites_meta", f"{self.name}_sprites.json", json.dumps({"frames": 8, "piece": self.id}).encode())
            self.put("recipe", "recipe.json", json.dumps({"version": 1, "subject": self.name}).encode())
            self.put("viewer", "viewer.html", b"<!DOCTYPE html><html><body>stand-in viewer</body></html>")

    def document(self) -> dict:
        done = self.status == "done"
        document = {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "created": self.created,
            "finished": self.finished,
            "error": self.error if self.status == "failed" else None,
            "warnings": ["sketch: stand-in warning"] if done else [],
            "recipe": {"version": 1, "subject": self.name} if done else None,
            "recipe_origin": "baseline" if done else None,
            "stats": {"vertex_count": 8, "face_count": 12, "size_mm": [20.0, 40.0, 10.0]} if done else None,
            "timings_s": {"total": 0.25} if done else None,
            "files": {key: address for key, (address, _) in self.files.items()} if done else {},
            "bundle": f"/api/pieces/{self.id}/bundle.zip" if done else None,
            "revision": self.revision,
            "items": [dict(item) for item in self.items],
        }
        document.update(self.extra)
        for field in self.drop:
            document.pop(field, None)
        return document

    def zip_bytes(self) -> bytes:
        """The piece's zip - byte for byte the same every time it is asked for
        (a fixed date inside: tests compare what the client returns with it)."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for address, content in self.files.values():
                entry = zipfile.ZipInfo(address.rsplit("/", 1)[-1] or "unnamed", date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(entry, content)
        return buffer.getvalue()


class _Rule:
    def __init__(self, method, target, reply, times) -> None:
        self.method = method
        self.target = target
        self.reply = reply
        self.times = times
        self.used = 0

    def matches(self, seen: Seen) -> bool:
        if self.times is not None and self.used >= self.times:
            return False
        if self.method not in (None, seen.method):
            return False
        if self.target is None:
            return True
        if isinstance(self.target, str):
            return seen.target == self.target
        return self.target.fullmatch(seen.target) is not None


class _Httpd(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = False
    daemon_threads = False
    block_on_close = True  # server_close() waits for every answer in progress
    request_queue_size = 128

    def __init__(self, fake: "FakeServer") -> None:
        self.fake = fake
        self.open_sockets: set = set()
        self.sockets_lock = threading.Lock()
        super().__init__((HOST, 0), _Handler)

    def process_request(self, request, client_address):
        with self.sockets_lock:
            self.open_sockets.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        with self.sockets_lock:
            self.open_sockets.discard(request)
        super().shutdown_request(request)

    def handle_error(self, request, client_address):  # a caller hanging up is not news
        pass


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        fake: FakeServer = self.server.fake
        with fake.lock:
            fake.connections += 1
        self.connection.settimeout(15.0)
        try:
            if self.connection.recv(1, socket.MSG_PEEK) == b"\x16":  # an encrypted (https) hello: this server speaks plain http
                with fake.lock:
                    fake.garbage.append(b"\x16")
                self._send(Reply(400, json_body=error_body("BadRequest", "This server speaks plain http.")))
                return
            line = self.rfile.readline(65537)
            if not line:
                return
            parts = line.decode("latin-1").rstrip("\r\n").split(" ")
            if len(parts) != 3 or not parts[2].startswith("HTTP/"):
                with fake.lock:
                    fake.garbage.append(line)
                self._send(Reply(400, json_body=error_body("BadRequest", "That was not a web request.")))
                return
            headers: list[tuple[str, str]] = []
            while True:
                header = self.rfile.readline(65537)
                if header in (b"\r\n", b"\n", b""):
                    break
                key, _, value = header.decode("latin-1").partition(":")
                headers.append((key.strip(), value.strip()))
            seen = Seen(parts[0], parts[1], headers, b"")
            length = seen.header("Content-Length")
            if (seen.header("Transfer-Encoding") or "").lower() == "chunked":
                seen.body = self._read_chunked()
            elif length is not None and length.isdigit():
                seen.body = self.rfile.read(int(length))
            with fake.lock:
                fake.requests.append(seen)
            self._send(fake.respond(seen))
        except (OSError, ValueError):
            pass

    def _read_chunked(self) -> bytes:
        body = b""
        while True:
            size = int(self.rfile.readline(1024).split(b";")[0].strip() or b"0", 16)
            if size == 0:
                self.rfile.readline(1024)
                return body
            body += self.rfile.read(size)
            self.rfile.readline(1024)

    def _send(self, reply: Reply) -> None:
        fake: FakeServer = self.server.fake
        if reply.delay and fake.stopping.wait(reply.delay):
            return
        if reply.close:
            return
        if reply.raw is not None:
            self.wfile.write(reply.raw)
            self.wfile.flush()
        else:
            names = {key.lower() for key in reply.headers}
            lines = [f"HTTP/1.1 {reply.status} Stand-In"]
            if "content-type" not in names and (reply.body or reply.content_type):
                lines.append(f"Content-Type: {reply.content_type or 'application/octet-stream'}")
            if "content-length" not in names and not reply.no_length:
                length = len(reply.body) if reply.declared_length is None else reply.declared_length
                lines.append(f"Content-Length: {length}")
            if "connection" not in names:
                lines.append("Connection: close")
            lines.extend(f"{key}: {value}" for key, value in reply.headers.items())
            self.wfile.write("\r\n".join(lines).encode("latin-1") + b"\r\n\r\n" + reply.body)
            self.wfile.flush()
        if reply.endless:
            block = b"\x00" * 65536
            self.connection.settimeout(5.0)
            while not fake.stopping.is_set() and fake.streamed < fake.stream_cap:
                try:
                    self.connection.sendall(block)
                except OSError:
                    break
                with fake.lock:
                    fake.streamed += len(block)
        if reply.hold:
            deadline = time.monotonic() + reply.hold
            while time.monotonic() < deadline and not fake.stopping.is_set():
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0.05)
                    if readable and not self.connection.recv(4096):
                        break  # the caller has hung up
                except OSError:
                    break


class FakeServer:
    """The stand-in sketch2piece server (see the top of this file)."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.lock = threading.RLock()
        self.requests: list[Seen] = []
        self.garbage: list[bytes] = []
        self.connections = 0
        self.pieces: dict[str, FakePiece] = {}
        self.rules: list[_Rule] = []
        self.stopping = threading.Event()
        self.streamed = 0
        self.stream_cap = 24 * 1024 * 1024
        self.mode = "done"  # what POST /api/pieces does: done | pending | failed | crashed | busy
        self.polls = 0  # how often a pending piece says "not finished" before it ends
        self.finish_as = "done"
        self.build_delay = 0.0
        self.failure = {"kind": "SketchEmptyError", "message": "Nothing was drawn in the picture."}
        # what a change of a piece's items does: done | failed (422) | crashed (500) | busy (503) |
        # changing (409 Busy) | notchangeable (409)
        self.item_mode = "done"
        self.item_failure = {"kind": "SketchInputError", "message": "The picture of the item is not a readable picture."}
        self.health_extra: dict = {}
        self._counter = 0
        self._httpd = _Httpd(self)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://{HOST}:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, name=f"{THREAD_PREFIX}-{self.port}", daemon=True
        )
        self._thread.start()
        self._stopped = False

    # -- for the tests ----------------------------------------------------------
    def on(self, method: str | None, target, reply, times: int | None = None) -> None:
        """From now on answer matching requests with ``reply`` (a Reply, or a
        function of the request returning one or None for "as usual").
        ``target`` is an exact address, a compiled pattern, or None for any."""
        with self.lock:
            self.rules.insert(0, _Rule(method, target, reply, times))

    def add_piece(self, name: str = "dragon", status: str = "done", pid: str | None = None, **settings) -> FakePiece:
        with self.lock:
            self._counter += 1
            pid = pid or "p" + hashlib.sha256(f"{self.port}/{self._counter}".encode()).hexdigest()[:16]
            piece = FakePiece(pid, name, "running", f"2026-01-05T10:{self._counter // 60 % 60:02d}:{self._counter % 60:02d}Z")
            if status in ("done", "failed"):
                piece.finish(status)
            else:
                piece.status = status
            for key, value in settings.items():
                setattr(piece, key, value)
            self.pieces[pid] = piece
            return piece

    def seen(self, method: str | None = None, path: str | None = None) -> list[Seen]:
        with self.lock:
            return [
                request for request in self.requests
                if method in (None, request.method) and path in (None, request.path)
            ]

    def log(self) -> list[tuple[str, str]]:
        with self.lock:
            return [(request.method, request.target) for request in self.requests]

    def forget(self) -> None:
        with self.lock:
            self.requests.clear()
            self.connections = 0

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.stopping.set()
        self._httpd.shutdown()
        with self._httpd.sockets_lock:
            for sock in list(self._httpd.open_sockets):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self._httpd.server_close()
        self._thread.join(5.0)

    # -- answering ----------------------------------------------------------------
    def respond(self, seen: Seen) -> Reply:
        with self.lock:
            for rule in self.rules:
                if not rule.matches(seen):
                    continue
                rule.used += 1
                reply = rule.reply(seen) if callable(rule.reply) else rule.reply
                if reply is not None:
                    return reply
            return self._usual(seen)

    def health_document(self) -> dict:
        document = {
            "status": "ok",
            "name": "sketch2piece",
            "api_version": 1,
            "version": "0.0-standin",
            "auth_required": self.token is not None,
            "model": "none",
            "model_name": None,
            "queued": sum(piece.status == "queued" for piece in self.pieces.values()),
            "running": sum(piece.status == "running" for piece in self.pieces.values()),
            "pieces": len(self.pieces),
        }
        document.update(self.health_extra)
        return document

    def _usual(self, seen: Seen) -> Reply:
        method, path = seen.method, seen.target
        if path == "/api/health":
            return Reply(json_body=self.health_document()) if method == "GET" else self._error(405, "MethodNotAllowed", "Not that way.")
        if path == "/":
            return Reply(body=b"<!DOCTYPE html><html><body>stand-in page</body></html>", content_type="text/html; charset=utf-8")
        if self.token is not None and seen.header("Authorization") != f"Bearer {self.token}":
            return Reply(401, json_body=error_body("Unauthorized", "The password is missing or wrong."), headers={"WWW-Authenticate": "Bearer"})
        if path == "/api/pieces":
            if method == "GET":
                return Reply(json_body={"pieces": [piece.document() for piece in reversed(list(self.pieces.values()))]})
            if method == "POST":
                return self._make(seen)
            return self._error(405, "MethodNotAllowed", "Not that way.")
        match = re.fullmatch(r"/api/pieces/(p[0-9a-f]{16})", path)
        if match:
            piece = self.pieces.get(match.group(1))
            if piece is None:
                return self._error(404, "NotFound", "There is no such piece.")
            if method == "GET":
                piece.asked += 1
                if piece.status in ("queued", "running"):
                    if piece.polls_left > 0:
                        piece.polls_left -= 1
                    else:
                        piece.finish(piece.final)
                return Reply(json_body=piece.document())
            if method == "DELETE":
                if piece.status in ("queued", "running"):
                    return self._error(409, "NotReady", "The piece is still being built.")
                del self.pieces[piece.id]
                return Reply(204)
            return self._error(405, "MethodNotAllowed", "Not that way.")
        match = re.fullmatch(r"/api/pieces/([^/]+)/items(?:/([^/]*))?", path)
        if match:
            return self._items(seen, match.group(1), match.group(2))
        match = re.fullmatch(r"/api/pieces/(p[0-9a-f]{16})/bundle\.zip", path)
        if match and method == "GET":
            piece = self.pieces.get(match.group(1))
            if piece is None:
                return self._error(404, "NotFound", "There is no such piece.")
            if piece.status != "done":
                return self._error(409, "NotReady", "The piece is not finished.")
            return Reply(body=piece.zip_bytes(), content_type="application/zip")
        if method == "GET":
            for piece in self.pieces.values():
                for address, content in piece.files.values():
                    if address == path:
                        if piece.status != "done":
                            return self._error(409, "NotReady", "The piece is not finished.")
                        return Reply(body=content, content_type=self._type_of(address))
        return self._error(404, "NotFound", "There is nothing at this address.")

    @staticmethod
    def _type_of(address: str) -> str:
        ending = address.rsplit(".", 1)[-1].lower()
        return {
            "glb": "model/gltf-binary", "stl": "model/stl", "png": "image/png", "html": "text/html; charset=utf-8",
            "json": "application/json", "txt": "text/plain; charset=utf-8",
        }.get(ending, "application/octet-stream")

    @staticmethod
    def _error(status: int, kind: str, message: str, headers: dict | None = None) -> Reply:
        return Reply(status, json_body=error_body(kind, message), headers=headers)

    def _make(self, seen: Seen) -> Reply:
        bad = lambda message: self._error(400, "BadRequest", message)  # noqa: E731
        if seen.header("Content-Length") is None:
            return self._error(411, "LengthRequired", "The request has no Content-Length.")
        if (seen.header("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._error(415, "UnsupportedMediaType", "The request is not application/json.")
        try:
            fields = json.loads(seen.body.decode("utf-8"))
        except (ValueError, UnicodeError):
            return bad("The body is not JSON.")
        if not isinstance(fields, dict):
            return bad("The body is not a JSON object.")
        for key in fields:
            if key not in REQUEST_FIELDS:
                return bad(f"Unknown field: {key}")
        sketch = fields.get("sketch")
        if not isinstance(sketch, str):
            return bad("sketch: missing")
        try:
            picture = base64.b64decode(sketch, validate=True)
        except (binascii.Error, ValueError):
            return bad("sketch: not valid base64")
        if not picture:
            return bad("sketch: empty")
        checks = (
            ("description", lambda value: isinstance(value, str) and len(value) <= 10_000),
            ("name", lambda value: isinstance(value, str) and SAFE_NAME_RE.fullmatch(value) is not None),
            ("use_model", lambda value: isinstance(value, bool)),
            ("wait", lambda value: isinstance(value, bool)),
            ("recipe", lambda value: value is None or isinstance(value, dict)),
            ("height_mm", lambda value: value is None or (_number(value) and 5 <= value <= 500)),
            ("mesh_step", lambda value: value is None or (_whole(value) and 1 <= value <= 8)),
            ("sprites", lambda value: value is None or (_whole(value) and 0 <= value <= 64)),
            ("work_size", lambda value: value is None or (_whole(value) and 16 <= value <= 512)),
            ("formats", lambda value: value is None or (isinstance(value, list) and all(fmt in ("glb", "stl", "ply", "obj") for fmt in value))),
        )
        for key, accepts in checks:
            if key in fields and not accepts(fields[key]):
                return bad(f"{key}: not acceptable")
        seen.fields = fields
        seen.sketch = picture
        if self.mode == "busy":
            return self._error(503, "Busy", "Too many requests are waiting; try again later.", {"Retry-After": "5"})
        piece = self.add_piece(fields.get("name", "piece"), status="running")
        location = {"Location": f"/api/pieces/{piece.id}"}
        waits = fields.get("wait", True)
        failing = self.mode in ("failed", "crashed") or self.finish_as == "failed"
        if self.mode == "crashed":
            piece.error = {"kind": "InternalError", "message": "Something went wrong on the server while building."}
        elif failing:
            piece.error = dict(self.failure)
        if not waits or self.mode == "pending":
            piece.status = "running" if waits else "queued"
            piece.polls_left = self.polls
            piece.final = "failed" if failing else "done"
            return Reply(202, json_body=piece.document(), headers=location, delay=self.build_delay)
        if failing:
            piece.finish("failed")
            return Reply(500 if self.mode == "crashed" else 422, json_body=piece.document(), delay=self.build_delay)
        piece.finish("done")
        return Reply(201, json_body=piece.document(), headers=location, delay=self.build_delay)


    # -- items (S19 - S23, as server.yaml describes them) --------------------------
    def _items(self, seen: Seen, pid: str, item_id: str | None) -> Reply:
        method = seen.method
        if method not in (("POST",) if item_id is None else ("PATCH", "DELETE")):
            return self._error(405, "MethodNotAllowed", "Not that way.")
        piece = self.pieces.get(pid)
        if piece is None:
            return self._error(404, "NotFound", "There is no such piece.")
        fields: dict = {}
        if method != "DELETE":
            refusal = self._item_body(seen, adding=method == "POST")
            if refusal is not None:
                return refusal
            fields = seen.fields
        if piece.status != "done":
            return self._error(409, "NotReady", "The piece is not finished.")
        worn = {item["id"]: item for item in piece.items}
        if method == "POST":
            if fields["id"] in worn:
                return self._error(409, "ItemExists", f"The piece already wears an item called {fields['id']}.")
            if len(piece.items) >= MAX_ITEMS:
                return self._error(409, "TooManyItems", f"A piece can wear at most {MAX_ITEMS} items.")
        elif item_id not in worn:
            return self._error(404, "NotFound", "The piece wears no such item.")
        refusals = {
            "busy": (503, "Busy", "Too many requests are waiting; try again later.", {"Retry-After": "5"}),
            "changing": (409, "Busy", "Another change of this piece is still running; try again.", None),
            "notchangeable": (409, "NotChangeable", "The server no longer has the drawings of this piece.", None),
            "failed": (422, self.item_failure["kind"], self.item_failure["message"], None),
            "crashed": (500, "InternalError", "Something went wrong on the server while rebuilding.", None),
        }
        if self.item_mode in refusals:
            status, kind, message, headers = refusals[self.item_mode]
            reply = self._error(status, kind, message, headers)
            reply.delay = self.build_delay if self.item_mode in ("failed", "crashed") else 0.0
            return reply
        settings = {key: value for key, value in fields.items() if key in ITEM_SETTINGS and (value is not None or method == "POST")}
        if method == "POST":
            piece.items.append({"id": fields["id"], **ITEM_DEFAULTS, **settings})
            piece.drawings[fields["id"]] = seen.drawing
        elif method == "PATCH":
            worn[item_id].update(settings)
            if seen.drawing is not None:
                piece.drawings[item_id] = seen.drawing
        else:
            piece.items.remove(worn[item_id])
            piece.drawings.pop(item_id, None)
        piece.rebuilt()
        return Reply(200, json_body=piece.document(), delay=self.build_delay)

    def _item_body(self, seen: Seen, adding: bool) -> Reply | None:
        """Read the body of an item request into ``seen.fields`` and
        ``seen.drawing`` - or say why it is refused."""
        bad = lambda message: self._error(400, "BadRequest", message)  # noqa: E731
        if seen.header("Content-Length") is None:
            return self._error(411, "LengthRequired", "The request has no Content-Length.")
        if (seen.header("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self._error(415, "UnsupportedMediaType", "The request is not application/json.")
        try:
            fields = json.loads(seen.body.decode("utf-8"))
        except (ValueError, UnicodeError):
            return bad("The body is not JSON.")
        if not isinstance(fields, dict):
            return bad("The body is not a JSON object.")
        known = (("id", "drawing") if adding else ("drawing",)) + ITEM_SETTINGS
        for key in fields:
            if key not in known:
                return bad(f"Unknown field: {key}")
        if adding and not (isinstance(fields.get("id"), str) and ITEM_ID_RE.fullmatch(fields["id"])):
            return bad("id: not a usable item id")
        drawing = fields.get("drawing")
        picture = None
        if drawing is not None or adding:
            if not isinstance(drawing, str):
                return bad("drawing: missing")
            try:
                picture = base64.b64decode(drawing, validate=True)
            except (binascii.Error, ValueError):
                return bad("drawing: not valid base64")
            if not picture:
                return bad("drawing: empty")
        checks = (
            ("placement", lambda value: value in ("front", "beside", "behind", "painted", "erase")),
            ("x", lambda value: _number(value) and -1 <= value <= 2),
            ("y", lambda value: _number(value) and -1 <= value <= 2),
            ("scale", lambda value: _number(value) and 0.05 <= value <= 4),
            ("rotate_deg", lambda value: _number(value) and -360 <= value <= 360),
            ("flip", lambda value: isinstance(value, bool)),
            ("thickness", lambda value: value in ("flat", "thin", "normal", "round")),
            ("hidden", lambda value: isinstance(value, bool)),
        )
        for key, accepts in checks:
            if key not in fields:
                continue
            nothing_is_fine = not adding or key == "thickness"  # in a change, null means "leave it"
            if fields[key] is None and nothing_is_fine:
                continue
            if isinstance(fields[key], (list, dict)) or not accepts(fields[key]):
                return bad(f"{key}: not acceptable")
        if not adding and all(value is None for value in fields.values()):
            return bad("Nothing to change: give at least one field.")
        seen.fields = fields
        seen.drawing = picture
        return None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# --------------------------------------------------------------------------
# the lab
# --------------------------------------------------------------------------
CHILD_TIMEOUT_S = 60.0


class Lab:
    """One test's private world: a temporary folder (the current folder while
    the test runs), no password in the environment, no proxy, and the stand-in
    servers it started."""

    def __init__(self) -> None:
        self.mp = pytest.MonkeyPatch()
        self.root = Path(tempfile.mkdtemp(prefix="s2p_cli_")).resolve()
        self.work = self.root / "work"
        self.work.mkdir()
        self.canary = self.root / "canary.txt"
        self.canary.write_text(CANARY, encoding="utf-8")
        self.fakes: list[FakeServer] = []
        self._count = 0
        self.mp.delenv(TOKEN_ENV_VAR, raising=False)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            self.mp.delenv(name, raising=False)
        self.mp.setenv("NO_PROXY", "*")
        self.mp.setenv("no_proxy", "*")
        self.mp.chdir(self.work)

    def fake(self, token: str | None = None, **settings) -> FakeServer:
        server = FakeServer(token)
        for key, value in settings.items():
            setattr(server, key, value)
        self.fakes.append(server)
        return server

    def client(self, fake: FakeServer | None = None, **settings):
        """A Client of the module under test, pointed at a stand-in server."""
        from sketch2piece.client import Client

        if fake is None:
            fake = self.fake()
        if "token" not in settings and fake.token is not None:
            settings["token"] = fake.token
        settings.setdefault("timeout_s", 20.0)
        return Client(fake.url, **settings)

    def dead_url(self) -> str:
        """An address on this computer where nothing listens."""
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind((HOST, 0))
            return f"http://{HOST}:{probe.getsockname()[1]}"
        finally:
            probe.close()

    def folder(self, name: str | None = None) -> Path:
        self._count += 1
        folder = self.root / (name or f"folder{self._count}")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def sketch_file(self, filename: str = "dragon.png", data: bytes = SKETCH) -> Path:
        path = self.folder("sketches") / filename
        path.write_bytes(data)
        return path

    def run_python(self, code: str, *args, cwd: Path | None = None, isolated: bool = True) -> subprocess.CompletedProcess:
        """Run ``code`` in a child Python.  ``isolated`` = with ``-I -S``:
        no site-packages, no user folders, no PYTHON* settings - only Python
        itself."""
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")}
        env.pop(TOKEN_ENV_VAR, None)
        env["NO_PROXY"] = "*"
        command = [sys.executable] + (["-I", "-S"] if isolated else []) + ["-c", code, *[str(arg) for arg in args]]
        return subprocess.run(command, cwd=str(cwd or self.work), env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)

    def close(self) -> None:
        problems = []
        for server in self.fakes:
            try:
                server.stop()
            except Exception as problem:  # noqa: BLE001
                problems.append(f"a stand-in server did not stop: {problem!r}")
        self.mp.undo()
        deadline = time.monotonic() + 8.0
        while self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
            if not self.root.exists():
                break
            if time.monotonic() >= deadline:
                problems.append(f"the test folder {self.root} could not be removed")
                break
            time.sleep(0.1)
        left = [server._thread.name for server in self.fakes if server._thread.is_alive()]
        if left:
            problems.append(f"stand-in server threads are still running: {left}")
        if problems:
            raise AssertionError("; ".join(problems))


@pytest.fixture
def lab():
    world = Lab()
    try:
        yield world
    finally:
        world.close()


@pytest.fixture(scope="module")
def shared_lab():
    """One lab for a whole test file - for tests that try many inputs
    against the same stand-in server (Hypothesis, bulk)."""
    world = Lab()
    try:
        yield world
    finally:
        world.close()


def within(seconds: float, call, *args, **kwargs):
    """Run ``call`` and give back what it returns (or raise what it raises) -
    but FAIL the test, instead of hanging the whole run for ever, when it has
    not come back after ``seconds``.

    For the few tests whose whole point is that a call gives up in time: a
    client that keeps asking for ever would otherwise freeze the test run.  A
    call that never returns cannot be stopped from outside; its helper thread
    is a daemon, loses its stand-in server when the test ends and dies with
    the run."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = call(*args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - handed to the test as it is
            box["error"] = error

    thread = threading.Thread(target=run, name="s2p-guarded-call", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        pytest.fail(f"the call had not come back after {seconds:g} s - it must give up when its time limit is over", pytrace=False)
    if "error" in box:
        raise box["error"]
    return box["value"]


@pytest.fixture(scope="session")
def kit() -> SimpleNamespace:
    """The helpers above, for test files (which cannot import this one)."""
    return SimpleNamespace(
        HOST=HOST,
        ID_RE=ID_RE,
        REQUEST_FIELDS=REQUEST_FIELDS,
        ITEM_SETTINGS=ITEM_SETTINGS,
        ITEM_DEFAULTS=ITEM_DEFAULTS,
        ITEM_ID_RE=ITEM_ID_RE,
        MAX_ITEMS=MAX_ITEMS,
        CANARY=CANARY,
        EVIL=EVIL,
        PNG_SIGNATURE=PNG_SIGNATURE,
        ALL_BYTES=ALL_BYTES,
        SKETCH=SKETCH,
        Reply=Reply,
        FakeServer=FakeServer,
        fake_bytes=fake_bytes,
        error_body=error_body,
        chain=chain,
        chain_text=chain_text,
        snapshot=snapshot,
        listing=listing,
        within=within,
    )
