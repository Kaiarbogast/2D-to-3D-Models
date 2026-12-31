"""Tools for the black-box tests of ``sketch2piece.server``.

Nothing here knows how the server works inside.  The tests talk to it the way
any program on the network would - plain web requests to 127.0.0.1 on a port
the system picked - and hand it a stand-in ``build`` function in place of the
real pipeline, so no drawing, AI or geometry work is done.

Every test gets a private "lab": one throwaway folder holding

    <lab>/s2pdata_.../   the server's data folder (the server creates it)
    <lab>/s2ptmp_.../    where temporary files go while the test runs
    <lab>/secret.txt     a file that must never be handed out

When the test ends - passed or failed - every server is stopped, every
blocked stand-in build is released, every child process is killed and the
folder is deleted.  (One kind of test kills a child server on purpose, while
it is still making a piece: contract revision 3.1 says what the next server
on the same folder must then clear away.)

Every answer that passes through :meth:`Srv.call` is also checked against the
rules that hold for *every* answer: no server folder in it (S12), no uploaded
drawing in it (S12), no password in it (S10), no Python traceback (S17),
errors are JSON error documents (S17), and the cross-origin header is there
exactly when it was switched on (S16).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import http.client
import json
import os
import re
import secrets
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import contracts
from contracts.items import OUTFIT_FILE, Outfit
from contracts.pipeline import BASE_RECIPE_FILE, BlenderMode, BuildReport, RecipeOrigin
from contracts.recipe import Recipe
from contracts.server import DEFAULT_TOKEN_ENV, DRAWINGS_DIR, PIECE_ID_PATTERN, ErrorDocument, PieceDocument, ServerConfig
from contracts.shape import ShapeStats

HOST = "127.0.0.1"
_REAL_TMP = tempfile.gettempdir()  # noted before any test points temporary files elsewhere

CANARY = "CANARY-do-not-serve-8b1f6e2d"
REPORT_SECRET = "REPORT-ONLY-5c1e77aa"
UNLISTED_SECRET = "UNLISTED-FILE-77aa0c3d"
TRACEBACK = "Traceback (most recent call last)"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EARLY_WAIT_S = 0.25
ID_RE = re.compile(PIECE_ID_PATTERN)


def fake_bytes(label: str, size: int = 600) -> bytes:
    """Repeatable filler that is different for every label."""
    block = hashlib.sha256(label.encode("utf-8")).digest()
    return (block * (size // len(block) + 1))[:size]


SKETCH = PNG_SIGNATURE + fake_bytes("the default sketch", 300)


def drawing(label: str, size: int = 220) -> bytes:
    """A made-up picture file for an item - different for every label, and
    easy to recognise should it ever turn up where it must not."""
    return PNG_SIGNATURE + b"ITEM-DRAWING:" + label.encode("utf-8") + b":" + fake_bytes("an item drawing " + label, size)


ITEM_DRAWING = drawing("default")


def fingerprints(upload: bytes) -> list[bytes]:
    """Stretches of an uploaded picture - as it was sent, and as base64 text -
    that would give it away if they turned up in an answer.  Uploads too
    short or too plain to be told from chance are left out."""
    if len(upload) < 60:
        return []
    raw = upload[8:56]
    if len(set(raw)) < 12:
        return []
    return [raw, base64.b64encode(upload)[12:60]]


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def until(condition, timeout: float = 10.0, step: float = 0.02, what: str = "the expected state"):
    """Keep asking until ``condition()`` is true; fail the test if it never is."""
    deadline = time.monotonic() + timeout
    while True:
        value = condition()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"gave up after {timeout:.0f} s waiting for {what}")
        time.sleep(step)


# --------------------------------------------------------------------------
# talking to a server
# --------------------------------------------------------------------------
class Answer:
    """One answer from the server."""

    def __init__(self, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    def header(self, name: str, default=None):
        for key, value in self.headers:
            if key.lower() == name.lower():
                return value
        return default

    @property
    def content_type(self) -> str:
        return (self.header("Content-Type") or "").split(";", 1)[0].strip().lower()

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    @property
    def blob(self) -> bytes:
        """Headers and body in one piece, for "this text appears nowhere" checks."""
        head = "\n".join(f"{key}: {value}" for key, value in self.headers).encode("latin-1", "replace")
        return head + b"\n\n" + self.body

    def __repr__(self) -> str:
        return f"<Answer {self.status} {self.content_type!r} {self.body[:300]!r}>"


def http_call(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict | None = None,
    timeout: float = 15.0,
    early: bool = False,
    send_length: bool = True,
) -> Answer:
    """One request on its own connection.

    ``early=True`` is for requests the server is expected to turn away
    without reading them (wrong password, too large, wrong type): the body is
    held back for a moment and not sent at all if the answer is already
    there, so the answer cannot get lost in a closed connection.
    """
    headers = dict(headers or {})
    named = {key.lower() for key in headers}
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.putrequest(method, path, skip_accept_encoding=True)
        for key, value in headers.items():
            conn.putheader(key, value)
        if body is not None and send_length and "content-length" not in named:
            conn.putheader("Content-Length", str(len(body)))
        if "connection" not in named:
            conn.putheader("Connection", "close")
        conn.endheaders()
        if body:
            answered = False
            if early:
                answered = bool(select.select([conn.sock], [], [], EARLY_WAIT_S)[0])
            if not answered:
                try:
                    conn.send(body)
                except OSError:
                    pass  # the server has already answered and hung up; read what it said
        response = conn.getresponse()
        data = response.read()
        return Answer(response.status, response.getheaders(), data)
    finally:
        conn.close()


def raw_exchange(port: int, data: bytes, *, timeout: float = 4.0, half_close: bool = True, limit: int = 4 * 1024 * 1024) -> bytes:
    """Send any bytes at all; return whatever comes back before the server
    hangs up (or ``timeout`` passes)."""
    received = b""
    with socket.create_connection((HOST, port), timeout=timeout) as sock:
        try:
            sock.sendall(data)
            if half_close:
                sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and len(received) < limit:
            try:
                chunk = sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            received += chunk
            if _is_whole_answer(received):  # do not wait for a server that keeps the line open
                break
    return received


def _is_whole_answer(raw: bytes) -> bool:
    if not raw.startswith(b"HTTP/") or b"\r\n\r\n" not in raw:
        return False
    head, _, rest = raw.partition(b"\r\n\r\n")
    status = head.split(b" ", 2)[1:2]
    if status in ([b"204"], [b"304"]):
        return True
    match = re.search(rb"(?im)^content-length:[ \t]*(\d+)[ \t]*$", head.replace(b"\r\n", b"\n"))
    return bool(match) and len(rest) >= int(match.group(1))


def parse_answer(raw: bytes) -> Answer | None:
    """Read bytes from :func:`raw_exchange` as an HTTP answer (None if they
    are not one)."""
    if not raw.startswith(b"HTTP/"):
        return None
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError):
        return None
    headers = []
    for line in lines[1:]:
        key, _, value = line.partition(b":")
        headers.append((key.strip().decode("latin-1"), value.strip().decode("latin-1")))
    answer = Answer(status, headers, rest)
    length = answer.header("Content-Length")
    if length is not None and length.isdigit():
        answer.body = rest[: int(length)]
    return answer


def request_bytes(method: str, target, port: int, headers: dict | None = None, body: bytes = b"") -> bytes:
    """A complete request, spelled out by hand so that nothing tidies up the
    address on the way."""
    if isinstance(target, str):
        target = target.encode("utf-8")
    lines = [method.encode("latin-1") + b" " + target + b" HTTP/1.1", f"Host: {HOST}:{port}".encode(), b"Connection: close"]
    for key, value in (headers or {}).items():
        lines.append(f"{key}: {value}".encode("latin-1"))
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


@contextlib.contextmanager
def printed_output():
    """Collect what is printed (standard output and standard error) while a
    server runs inside the test.  ``.text()`` gives all of it."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield SimpleNamespace(out=out, err=err, text=lambda: out.getvalue() + err.getvalue())


def can_bind(port: int) -> bool:
    """True when nothing holds ``port`` on 127.0.0.1 any more."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind((HOST, port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


# --------------------------------------------------------------------------
# the stand-in for the pipeline
# --------------------------------------------------------------------------
def write_piece(request, note=None, light: bool = False) -> BuildReport:
    """What a successful build leaves behind: a handful of files in
    ``request.out_dir`` and a valid BuildReport.  ``note`` (a dict) receives
    ``file name -> bytes`` of everything written.  ``light`` leaves out the
    pictures and side files (for tests that make pieces by the hundred)."""
    out = Path(request.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = request.name
    outfit = getattr(request, "outfit", None) or Outfit()
    # Every state of a piece gives different files, so the bytes alone tell
    # which build an answer came from.  A piece that never had an item gets
    # the same files as ever.
    worn = "" if not outfit.items and outfit.revision == 0 else "|" + outfit.model_dump_json()
    files: dict[str, Path] = {}
    written: dict[str, bytes] = {} if note is None else note

    def put(key, filename: str, data: bytes) -> None:
        (out / filename).write_bytes(data)
        written[filename] = data
        if key is not None:
            files[key] = (out / filename).absolute()

    formats = [fmt.value for fmt in request.formats]
    for fmt in dict.fromkeys(formats):
        put(fmt, f"{name}.{fmt}", (b"glTF" if fmt == "glb" else fmt.encode()) + fake_bytes(f"{name}.{fmt}{worn}"))
    if "obj" in formats:
        put("mtl", f"{name}.mtl", b"newmtl piece\n" + fake_bytes(f"{name}.mtl{worn}", 64).hex().encode())
        put("texture", f"{name}_texture.png", PNG_SIGNATURE + fake_bytes(f"{name}_texture{worn}"))
    if not light:
        put("preview", "preview.png", PNG_SIGNATURE + fake_bytes(f"{name}/preview{worn}"))
        put("viewer", "viewer.html", b"<!DOCTYPE html><html><body><p>stand-in viewer</p></body></html>")
    if request.sprite_frames > 0 and not light:
        put("sprites", f"{name}_sprites.png", PNG_SIGNATURE + fake_bytes(f"{name}_sprites{worn}"))
        put("sprites_meta", f"{name}_sprites.json", json.dumps({"frames": request.sprite_frames}).encode())
    if request.recipe_file is not None:
        recipe = Recipe.model_validate_json(Path(request.recipe_file).read_text(encoding="utf-8"))
        origin = RecipeOrigin.FILE
    else:
        recipe = Recipe(subject=request.description[:80])
        origin = RecipeOrigin.BASELINE if request.model.kind.value == "none" else RecipeOrigin.MODEL
    if outfit.items:
        # As the pipeline does for a piece that wears something: the piece's
        # own recipe goes to base_recipe.json, and the recipe that is reported
        # is a different, "dressed" one.
        put("base_recipe", BASE_RECIPE_FILE, recipe.model_dump_json(indent=2).encode("utf-8"))
        put("outfit", OUTFIT_FILE, outfit.model_dump_json(indent=2).encode("utf-8"))
        dressed = f"{recipe.subject[:40]} [wearing {'+'.join(item.id for item in outfit.items)}]"[:80]
        recipe = Recipe.model_validate({**recipe.model_dump(mode="json"), "subject": dressed})
    put("recipe", "recipe.json", recipe.model_dump_json(indent=2).encode("utf-8"))
    put("prompt", "prompt.txt", ("Describe this piece: " + request.description).encode("utf-8"))
    put("report", "report.json", json.dumps({"out_dir": str(out.absolute()), "note": REPORT_SECRET}).encode())
    if not light:
        put("regions", "regions.png", PNG_SIGNATURE + fake_bytes(f"{name}/regions{worn}"))
        put("schema", "reply_schema.json", json.dumps({"type": "object"}).encode())
        put(None, "leftover.bin", UNLISTED_SECRET.encode() + fake_bytes(f"{name}/leftover", 40))
    warnings = ("sketch: stand-in warning one", "export: stand-in warning two")
    if worn:
        warnings += (f"items: stand-in built revision {outfit.revision} wearing {len(outfit.items)} item(s)",)
    return BuildReport(
        out_dir=out.absolute(),
        files=files,
        recipe=recipe,
        recipe_origin=origin,
        stats=ShapeStats(
            vertex_count=8 + 4 * len(outfit.shown),
            face_count=12 + 2 * outfit.revision,
            size_mm=(20.0, float(request.height_mm or 40.0), 10.0),
            volume_mm3=1234.5,
            components=1,
            watertight=True,
            pixel_mm=0.25,
            voxel_mm=0.5,
            parts_built=("wings",) + tuple(item.id for item in outfit.shown),
        ),
        warnings=warnings,
        timings_s={"sketch": 0.01, "interpret": 0.02, "shape": 0.03, "export": 0.04, "total": 0.1 + outfit.revision / 100},
        blender_used=False,
        outfit=outfit,
    )


_UNSET = object()


class StandInBuild:
    """Plays the pipeline's ``build_piece``.

    It notes every request it is given (and what the files it names - the
    sketch, the recipe, the item pictures - held at that moment), then writes
    a few files and returns a valid report - or, as
    a test asks: raises ``error``, sleeps ``delay`` seconds, waits for
    ``gate`` (an Event) or returns ``result`` instead of a report.  ``error``
    and ``gate`` may also be functions of the request.
    """

    def __init__(self, *, error=None, delay: float = 0.0, gate=None, result=_UNSET, on_seen=None, light: bool = False) -> None:
        self.light = light
        self.error = error
        self.delay = delay
        self.gate = gate
        self.result = result
        self.on_seen = on_seen
        self.calls: list[SimpleNamespace] = []
        self.lock = threading.Lock()
        self.started = threading.Semaphore(0)
        self.active = 0
        self.max_active = 0
        self._gates: list[threading.Event] = []

    def __call__(self, request):
        seen = SimpleNamespace(
            request=request,
            sketch_path=None,
            sketch_bytes=None,
            recipe_path=None,
            recipe_text=None,
            out_dir=None,
            out_dir_existed=None,
            outfit=None,
            item_paths={},
            item_bytes={},
            problem=None,
            written={},
            report=None,
            finished=False,
        )
        with self.lock:
            self.calls.append(seen)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            try:
                seen.sketch_path = Path(request.sketch)
                seen.sketch_bytes = seen.sketch_path.read_bytes()
                seen.out_dir = Path(request.out_dir)
                seen.out_dir_existed = seen.out_dir.is_dir()
                if request.recipe_file is not None:
                    seen.recipe_path = Path(request.recipe_file)
                    seen.recipe_text = seen.recipe_path.read_text(encoding="utf-8")
                seen.outfit = getattr(request, "outfit", None)
                for item_id, picture in dict(getattr(request, "item_pictures", None) or {}).items():
                    seen.item_paths[item_id] = Path(picture)
                    seen.item_bytes[item_id] = Path(picture).read_bytes()
            except Exception as problem:  # noqa: BLE001 - the test looks at what was (not) seen
                seen.problem = problem
            if self.on_seen is not None:
                self.on_seen(seen)
            self.started.release()
            gate = self.gate(request) if callable(self.gate) else self.gate
            if gate is not None:
                with self.lock:
                    self._gates.append(gate)
                if not gate.wait(60.0):
                    raise RuntimeError("the test never released this stand-in build")
            if self.delay:
                time.sleep(self.delay)
            error = self.error(request) if callable(self.error) else self.error
            if error is not None:
                raise error
            if self.result is not _UNSET:
                return self.result
            seen.report = write_piece(request, seen.written, self.light)
            return seen.report
        finally:
            seen.finished = True
            with self.lock:
                self.active -= 1

    # -- for the tests ---------------------------------------------------------
    def wait_started(self, count: int = 1, timeout: float = 10.0) -> None:
        for _ in range(count):
            if not self.started.acquire(timeout=timeout):
                raise AssertionError(f"the server did not start {count} build(s) within {timeout:.0f} s")

    def release_all(self) -> None:
        with self.lock:
            gates = list(self._gates)
        for gate in gates:
            gate.set()
        if self.gate is not None and not callable(self.gate):
            self.gate.set()

    @property
    def count(self) -> int:
        with self.lock:
            return len(self.calls)

    def names(self) -> list[str]:
        with self.lock:
            return [seen.request.name for seen in self.calls]

    def last(self) -> SimpleNamespace:
        with self.lock:
            assert self.calls, "the server never called build"
            return self.calls[-1]

    def for_name(self, name: str) -> SimpleNamespace:
        with self.lock:
            matches = [seen for seen in self.calls if seen.request.name == name]
        assert len(matches) == 1, f"expected exactly one build named {name!r}, saw {len(matches)}"
        return matches[0]

    def rebuilds(self) -> list[SimpleNamespace]:
        """The calls that rebuilt a piece because its items changed."""
        with self.lock:
            return [seen for seen in self.calls if seen.outfit is not None and seen.outfit.revision > 0]


# --------------------------------------------------------------------------
# the OpenAPI description, and a small checker for the parts of it we use
# --------------------------------------------------------------------------
def _matches(pattern: str, value: str) -> bool:
    """A yaml ``pattern`` is read the way OpenAPI reads it (ECMA 262): ``$``
    is the very end of the text, not "the end or just before a last line
    break" as in Python."""
    if pattern.endswith("$") and not pattern.endswith("\\$"):
        pattern = pattern[:-1] + "\\Z"
    return re.search(pattern, value) is not None


class Spec:
    def __init__(self) -> None:
        path = Path(contracts.__file__).with_name("server.yaml")
        self.doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.schemas = self.doc["components"]["schemas"]

    def resolve(self, node: dict) -> dict:
        while "$ref" in node:
            target = self.doc
            for step in node["$ref"].lstrip("#/").split("/"):
                target = target[step]
            node = target
        return node

    def problems(self, value, schema, where: str = "$") -> list[str]:
        """Why ``value`` does not fit ``schema`` (empty list = it fits)."""
        schema = self.resolve(schema if isinstance(schema, dict) else self.schemas[schema])
        if value is None:
            return [] if schema.get("nullable") else [f"{where}: null is not allowed"]
        found: list[str] = []
        for part in schema.get("allOf", ()):
            found += self.problems(value, part, where)
        kind = schema.get("type")
        checks = {
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
            "string": lambda v: isinstance(v, str),
            "boolean": lambda v: isinstance(v, bool),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        }
        if kind and not checks[kind](value):
            return found + [f"{where}: expected {kind}, got {type(value).__name__}"]
        if "enum" in schema and value not in schema["enum"]:
            found.append(f"{where}: {value!r} is not one of {schema['enum']}")
        if isinstance(value, str):
            if "pattern" in schema and not _matches(schema["pattern"], value):
                found.append(f"{where}: {value!r} does not match {schema['pattern']}")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                found.append(f"{where}: longer than {schema['maxLength']}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                found.append(f"{where}: below {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                found.append(f"{where}: above {schema['maximum']}")
        if isinstance(value, list) and "items" in schema:
            for index, item in enumerate(value):
                found += self.problems(item, schema["items"], f"{where}[{index}]")
        if isinstance(value, dict):
            properties = schema.get("properties", {})
            if len(value) < schema.get("minProperties", 0):
                found.append(f"{where}: fewer than {schema['minProperties']} field(s)")
            for name in schema.get("required", ()):
                if name not in value:
                    found.append(f"{where}: '{name}' is missing")
            extra = schema.get("additionalProperties", True)
            for name, item in value.items():
                if name in properties:
                    found += self.problems(item, properties[name], f"{where}.{name}")
                elif extra is False:
                    found.append(f"{where}: unexpected field '{name}'")
                elif isinstance(extra, dict):
                    found += self.problems(item, extra, f"{where}.{name}")
        return found


# --------------------------------------------------------------------------
# child processes (for the command line and for the log)
# --------------------------------------------------------------------------
MAIN_DRIVER = r'''
import os, sys, threading, time, _thread

def _watch():
    try:
        sys.stdin.readline()            # the test writes a line (or goes away)
    finally:
        _thread.interrupt_main()        # exactly what Ctrl+C does to the program
        time.sleep(float(os.environ.get("S2P_TEST_GRACE_S", "12")))
        os._exit(97)                    # it did not stop: never leave a listener behind

threading.Thread(target=_watch, daemon=True).start()
from sketch2piece.server import main
try:
    code = main(sys.argv[1:])
except BaseException as problem:
    print("ESCAPED " + type(problem).__name__, flush=True)
    os._exit(98)
print("EXIT " + repr(code), flush=True)
sys.exit(code if isinstance(code, int) and not isinstance(code, bool) else 99)
'''

BATCH_DRIVER = r'''
import contextlib, io, json, os, sys, threading, time

def _guard():                           # a call that never returns must not outlive the test
    time.sleep(float(sys.argv[2]))
    os._exit(96)

threading.Thread(target=_guard, daemon=True).start()
from sketch2piece.server import main
with open(sys.argv[1], encoding="utf-8") as handle:
    cases = json.load(handle)
for argv in cases:
    out, err = io.StringIO(), io.StringIO()
    code = escaped = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except BaseException as problem:
            escaped = type(problem).__name__ + ": " + str(problem)
    print("CASE " + json.dumps({"argv": argv, "code": code, "escaped": escaped,
                                "out": out.getvalue(), "err": err.getvalue()}), flush=True)
print("BATCH-END", flush=True)
'''

LOG_DRIVER = r'''
import json, os, sys, threading, time
from pathlib import Path

def _guard():
    time.sleep(120)
    os._exit(95)

threading.Thread(target=_guard, daemon=True).start()
from contracts.pipeline import BuildReport, RecipeOrigin
from contracts.recipe import Recipe
from contracts.server import ServerConfig
from contracts.shape import ShapeStats
from sketch2piece.server import make_server

def build(request):
    out = Path(request.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = out / (request.name + ".glb")
    model.write_bytes(b"glTF stand-in model")
    stats = ShapeStats(vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                       watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=())
    return BuildReport(out_dir=out.absolute(), files={"glb": model.absolute()}, recipe=Recipe(),
                       recipe_origin=RecipeOrigin.BASELINE, stats=stats, timings_s={"total": 0.0}, blender_used=False,
                       outfit=request.outfit)

server = make_server(ServerConfig(**json.loads(sys.argv[1])), build)
server.start()
print("PORT=%d" % server.port, flush=True)
sys.stdin.readline()
server.stop()
print("STOPPED", flush=True)
'''

KILL_DRIVER = r'''
import json, os, sys, threading, time
from pathlib import Path

def _guard():                           # whatever happens, this program does not outlive its test by much
    time.sleep(150)
    os._exit(95)

threading.Thread(target=_guard, daemon=True).start()
from contracts.pipeline import BuildReport, RecipeOrigin
from contracts.recipe import Recipe
from contracts.server import ServerConfig
from contracts.shape import ShapeStats
from contracts.sketch import SketchEmptyError
from sketch2piece.server import make_server

def build(request):
    out = Path(request.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    worn = [item.id for item in request.outfit.items]
    if request.name == "blank":
        raise SketchEmptyError("Nothing was drawn.")
    if request.name.startswith("slow") or any(name.startswith("slow") for name in worn):
        (out / (request.name + ".glb")).write_bytes(b"glTF HALF-WRITTEN by a build that never ended")
        (out / "half.tmp").write_bytes(b"HALF-WRITTEN " + bytes(2000))
        print("BUILDING " + request.name + " " + "+".join(worn), flush=True)
        time.sleep(600)                 # never ends: the test kills this program outright
    model = out / (request.name + ".glb")
    model.write_bytes(("glTF stand-in model of %s wearing %s" % (request.name, "+".join(worn))).encode())
    stats = ShapeStats(vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                       watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=())
    return BuildReport(out_dir=out.absolute(), files={"glb": model.absolute()}, recipe=Recipe(),
                       recipe_origin=RecipeOrigin.BASELINE, stats=stats, timings_s={"total": 0.0}, blender_used=False,
                       outfit=request.outfit)

server = make_server(ServerConfig(**json.loads(sys.argv[1])), build)
server.start()
print("PORT=%d" % server.port, flush=True)
sys.stdin.readline()
server.stop()
print("STOPPED", flush=True)
'''


class Child:
    """A child Python whose output is collected line by line."""

    def __init__(self, script: Path, args, env: dict, cwd: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(script), *[str(arg) for arg in args]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(cwd),
        )
        self.out: list[str] = []
        self.err: list[str] = []
        self._readers = [
            threading.Thread(target=self._pump, args=(self.proc.stdout, self.out), daemon=True),
            threading.Thread(target=self._pump, args=(self.proc.stderr, self.err), daemon=True),
        ]
        for reader in self._readers:
            reader.start()

    @staticmethod
    def _pump(stream, into: list[str]) -> None:
        try:
            for line in iter(stream.readline, b""):
                into.append(line.decode("utf-8", "replace"))
        except (OSError, ValueError):
            pass

    @property
    def stdout(self) -> str:
        return "".join(self.out)

    @property
    def stderr(self) -> str:
        return "".join(self.err)

    def wait_line(self, pattern: str, timeout: float = 30.0, stream: str = "out"):
        """Wait until a line matching ``pattern`` has been printed."""
        lines = self.out if stream == "out" else self.err
        deadline = time.monotonic() + timeout
        while True:
            for line in list(lines):
                match = re.search(pattern, line)
                if match:
                    return match
            if self.proc.poll() is not None or time.monotonic() >= deadline:
                time.sleep(0.2)  # let the readers catch up
                for line in list(lines):
                    match = re.search(pattern, line)
                    if match:
                        return match
                raise AssertionError(
                    f"the child never printed a line matching {pattern!r} "
                    f"(exit code so far: {self.proc.poll()})\n--- stdout ---\n{self.stdout}\n--- stderr ---\n{self.stderr}"
                )
            time.sleep(0.03)

    def tell_to_stop(self) -> None:
        try:
            self.proc.stdin.write(b"stop\n")
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass

    def finish(self, timeout: float = 30.0):
        """Wait for the end; returns the exit code, or None if it had to be killed."""
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            return None
        for reader in self._readers:
            reader.join(5.0)
        return code

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        for reader in self._readers:
            reader.join(2.0)


# --------------------------------------------------------------------------
# the lab
# --------------------------------------------------------------------------
class Srv:
    """One server under test, and the plain-HTTP ways of talking to it."""

    def __init__(self, lab: "Lab", server, config: ServerConfig, build, token) -> None:
        self.lab = lab
        self.server = server
        self.config = config
        self.build = build
        self.token = token
        self.port = int(server.port)
        self.data = Path(config.data_dir)
        self.stopped = False

    # -- requests ---------------------------------------------------------------
    def call(self, method: str, path: str, *, json_body=_UNSET, body=None, headers=None, auth=_UNSET, check: bool = True, **more) -> Answer:
        headers = dict(headers or {})
        if json_body is not _UNSET:
            body = json.dumps(json_body).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        if auth is _UNSET:
            if self.token is not None:
                headers.setdefault("Authorization", f"Bearer {self.token}")
        elif auth is not None:
            headers["Authorization"] = auth
        answer = http_call(self.port, method, path, body=body, headers=headers, **more)
        if check:
            self.verify(answer, f"{method} {path[:120]}", sent=path.encode("utf-8", "replace"))
        return answer

    def get(self, path: str, **more) -> Answer:
        return self.call("GET", path, **more)

    def delete(self, path: str, **more) -> Answer:
        return self.call("DELETE", path, **more)

    def post(self, fields: dict | None = None, *, sketch: bytes | None = SKETCH, **more) -> Answer:
        """``POST /api/pieces`` with the sketch as base64 and ``fields`` on top."""
        payload = {} if sketch is None else {"sketch": b64(sketch)}
        if sketch is not None:
            self.lab.track(sketch)
        payload.update(fields or {})
        return self.call("POST", "/api/pieces", json_body=payload, **more)

    def make(self, **fields) -> dict:
        """Build one piece and wait for it; returns its document."""
        sketch = fields.pop("sketch", SKETCH)
        answer = self.post(fields, sketch=sketch)
        assert answer.status == 201, f"expected 201 for a finished piece, got {answer!r}"
        return answer.json()

    # -- items (S19) ---------------------------------------------------------------
    _CALL_OPTIONS = ("auth", "check", "headers", "timeout", "early")

    def add_item(self, pid: str, item_id="sword", picture: bytes | None = ITEM_DRAWING, **fields) -> Answer:
        """``POST /api/pieces/<pid>/items``: put an item on."""
        more = {key: fields.pop(key) for key in self._CALL_OPTIONS if key in fields}
        payload: dict = {"id": item_id}
        if picture is not None:
            payload["drawing"] = b64(picture)
            self.lab.track(picture)
        payload.update(fields)
        return self.call("POST", f"/api/pieces/{pid}/items", json_body=payload, **more)

    def change_item(self, pid: str, item_id: str, picture: bytes | None = None, **fields) -> Answer:
        """``PATCH /api/pieces/<pid>/items/<item id>``: change one."""
        more = {key: fields.pop(key) for key in self._CALL_OPTIONS if key in fields}
        payload: dict = {}
        if picture is not None:
            payload["drawing"] = b64(picture)
            self.lab.track(picture)
        payload.update(fields)
        return self.call("PATCH", f"/api/pieces/{pid}/items/{item_id}", json_body=payload, **more)

    def remove_item(self, pid: str, item_id: str, **more) -> Answer:
        """``DELETE /api/pieces/<pid>/items/<item id>``: take one off."""
        return self.call("DELETE", f"/api/pieces/{pid}/items/{item_id}", **more)

    def wear(self, pid: str, item_id="sword", picture: bytes | None = ITEM_DRAWING, **fields) -> dict:
        """Put an item on and expect it to work; returns the new document."""
        answer = self.add_item(pid, item_id, picture, **fields)
        assert answer.status == 200, f"expected 200 for putting {item_id!r} on, got {answer!r}"
        return answer.json()

    # -- a look into the server's folders -----------------------------------------
    def files_dir(self, doc: dict) -> Path:
        """Where the files of the piece as it is now lie: ``<data>/<id>/r<revision>``."""
        return self.data / doc["id"] / f"r{doc.get('revision', 0)}"

    def drawings_dir(self, pid: str) -> Path:
        return self.data / pid / DRAWINGS_DIR

    def drawings(self, pid: str) -> dict[str, bytes]:
        """What is kept under ``<data>/<id>/drawings``: name -> bytes."""
        folder = self.drawings_dir(pid)
        if not folder.is_dir():
            return {}
        return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}

    def folder_state(self, pid: str) -> dict[str, bytes]:
        """Every file in the piece's folder: relative name -> bytes."""
        folder = self.data / pid
        if not folder.is_dir():
            return {}
        return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}

    def served(self, doc: dict) -> dict[str, bytes]:
        """Everything the piece hands out right now: file key -> bytes, plus
        what is in the zip (``zip:<name>`` -> bytes)."""
        got: dict[str, bytes] = {}
        for key, address in doc["files"].items():
            answer = self.get(address)
            assert answer.status == 200, f"files[{key!r}] of {doc['id']} is listed but not served: {answer!r}"
            got[key] = answer.body
        answer = self.get(doc["bundle"])
        assert answer.status == 200, f"the zip of {doc['id']} is not served: {answer!r}"
        with zipfile.ZipFile(io.BytesIO(answer.body)) as archive:
            for name in archive.namelist():
                got["zip:" + name] = archive.read(name)
        return got

    def raw(self, data: bytes, **more) -> bytes:
        """Send any bytes; the reply (if any) is still held to the rules for
        every answer."""
        reply = raw_exchange(self.port, data, **more)
        self.verify_bytes(reply, f"the raw request {data[:80]!r}", sent=data)
        return reply

    def raw_request(self, method: str, target, headers: dict | None = None, body: bytes = b"", **more) -> Answer | None:
        headers = dict(headers or {})
        if self.token is not None:
            headers.setdefault("Authorization", f"Bearer {self.token}")
        if body:
            headers.setdefault("Content-Length", str(len(body)))
        reply = self.raw(request_bytes(method, target, self.port, headers, body), **more)
        return parse_answer(reply)

    # -- convenience ------------------------------------------------------------
    def health(self) -> dict:
        answer = self.call("GET", "/api/health", auth=None)
        assert answer.status == 200, f"/api/health must always answer 200, got {answer!r}"
        return answer.json()

    def alive(self) -> bool:
        try:
            return http_call(self.port, "GET", "/api/health", timeout=10.0).status == 200
        except OSError:
            return False

    def doc(self, pid: str) -> dict:
        answer = self.get(f"/api/pieces/{pid}")
        assert answer.status == 200, f"expected the document of {pid}, got {answer!r}"
        return answer.json()

    def listing(self) -> list[dict]:
        answer = self.get("/api/pieces")
        assert answer.status == 200, f"expected the list of pieces, got {answer!r}"
        return answer.json()["pieces"]

    def wait_for(self, pid: str, statuses=("done", "failed"), timeout: float = 15.0) -> dict:
        return until(
            lambda: (lambda doc: doc if doc["status"] in statuses else None)(self.doc(pid)),
            timeout=timeout,
            what=f"piece {pid} to be {' or '.join(statuses)}",
        )

    def piece_dirs(self) -> set[str]:
        """Folders in the data folder that are named like a piece id."""
        if not self.data.is_dir():
            return set()
        return {entry.name for entry in self.data.iterdir() if entry.is_dir() and ID_RE.fullmatch(entry.name)}

    def stop(self) -> None:
        self.stopped = True
        self.server.stop()

    # -- the rules that hold for every answer -------------------------------------
    def verify_bytes(self, blob: bytes, what: str, sent: bytes = b"") -> None:
        lowered = blob.lower()
        asked = sent.lower()
        for needle in self.lab.needles():
            if needle in asked:
                continue  # the caller named it first; saying it back gives nothing away
            assert needle not in lowered, f"S12: {what} gives away a server folder ({needle!r}): {blob[:600]!r}"
        for mark in self.lab.upload_marks():
            assert mark not in blob, f"S12: {what} hands out (part of) a drawing that was uploaded: {blob[:300]!r}"
        assert TRACEBACK.encode() not in blob, f"S17: {what} shows a Python traceback: {blob[:600]!r}"
        if self.token:
            assert self.token.encode("utf-8") not in blob, f"S10: {what} contains the password: {blob[:600]!r}"

    def verify(self, answer: Answer, what: str, sent: bytes = b"") -> None:
        self.verify_bytes(answer.blob, f"the answer to {what}", sent)
        cors = [key for key, _ in answer.headers if key.lower().startswith("access-control-")]
        if self.config.allow_browser:
            assert answer.header("Access-Control-Allow-Origin") == "*", (
                f"S16: allow_browser is on, but the answer to {what} has no 'Access-Control-Allow-Origin: *': {answer.headers}"
            )
        else:
            assert not cors, f"S16: allow_browser is off, but the answer to {what} carries {cors}"
        if answer.status >= 400:
            assert answer.content_type == "application/json", f"S17: the error answer to {what} is not JSON: {answer!r}"
            try:
                payload = answer.json()
            except ValueError:
                raise AssertionError(f"S17: the error answer to {what} is not JSON: {answer!r}") from None
            assert isinstance(payload, dict), f"S17: the error answer to {what} is not a JSON object: {answer!r}"
            if "error" in payload and "id" not in payload:
                ErrorDocument.model_validate(payload)
            else:
                document = PieceDocument.model_validate(payload)
                assert document.status.value == "failed", f"S17: {what} answered {answer.status} with a piece that did not fail"
        elif answer.content_type == "application/json" and answer.body:
            try:
                answer.json()
            except ValueError:
                raise AssertionError(f"S17: {what} says it is JSON but is not: {answer!r}") from None


class Lab:
    """One test's private world (see the top of this file)."""

    def __init__(self) -> None:
        self.mp = pytest.MonkeyPatch()
        self.root = Path(tempfile.mkdtemp(prefix="s2p_srv_", dir=_REAL_TMP)).resolve()
        self.data = self.root / ("s2pdata_" + secrets.token_hex(4))
        self.tmp = self.root / ("s2ptmp_" + secrets.token_hex(4))
        self.tmp.mkdir()
        self.secret = self.root / "secret.txt"
        self.secret.write_text(CANARY, encoding="utf-8")
        self.servers: list[Srv] = []
        self.builds: list[StandInBuild] = []
        self.gates: list[threading.Event] = []
        self.children: list[Child] = []
        self.sockets: list[socket.socket] = []
        self._extra_needles: set[bytes] = set()
        self._uploads: dict[bytes, None] = {}
        self._uploads_lock = threading.Lock()
        self.mp.setattr(tempfile, "tempdir", str(self.tmp))
        for name in ("TMP", "TEMP", "TMPDIR"):
            self.mp.setenv(name, str(self.tmp))
        self.mp.delenv(DEFAULT_TOKEN_ENV, raising=False)
        self.mp.chdir(self.root)

    # -- what must never appear in an answer --------------------------------------
    def needles(self) -> list[bytes]:
        return [self.root.name.lower().encode()] + sorted(self._extra_needles)

    def track(self, upload: bytes) -> None:
        """Remember a picture that was uploaded: from now on no answer of any
        server in this lab may contain it (S12 - drawings are never handed
        out).  Only the newest ones are kept in mind."""
        with self._uploads_lock:
            for mark in fingerprints(upload):
                self._uploads.pop(mark, None)
                self._uploads[mark] = None
            while len(self._uploads) > 160:
                self._uploads.pop(next(iter(self._uploads)))

    def upload_marks(self) -> list[bytes]:
        with self._uploads_lock:
            return list(self._uploads)

    def _note_paths(self, seen) -> None:
        """A temporary file may live outside the lab; remember where, so that
        folder cannot slip into an answer either."""
        for path in (seen.sketch_path, seen.recipe_path):
            if path is None:
                continue
            folder = Path(os.path.abspath(path)).parent
            if self.root.name.lower() in str(folder).lower() or len(folder.parts) < 3:
                continue
            for spelling in {str(folder), folder.as_posix(), str(folder).replace("\\", "\\\\")}:
                self._extra_needles.add(spelling.lower().encode("utf-8"))
                self._extra_needles.add(json.dumps(spelling)[1:-1].lower().encode("utf-8"))

    # -- making things --------------------------------------------------------------
    def gate(self) -> threading.Event:
        gate = threading.Event()
        self.gates.append(gate)
        return gate

    def builder(self, **options) -> StandInBuild:
        build = StandInBuild(on_seen=self._note_paths, **options)
        self.builds.append(build)
        return build

    def config(self, *, token=None, data=None, **settings) -> ServerConfig:
        env_name = "S2P_TEST_PW_" + secrets.token_hex(4).upper()
        if token is None:
            self.mp.delenv(env_name, raising=False)
        else:
            self.mp.setenv(env_name, token)
        values = dict(
            host=HOST,
            port=0,
            data_dir=self.data if data is None else data,
            token_env=env_name,
            blender=BlenderMode.OFF,
            max_wait_s=30.0,
        )
        values.update(settings)
        return ServerConfig(**values)

    def serve(self, build=None, *, token=None, start: bool = True, config: ServerConfig | None = None, **settings) -> Srv:
        """Make (and normally start) a server on 127.0.0.1, port chosen by the
        system.  ``token`` sets a password through a private environment
        variable; ``settings`` are ServerConfig fields."""
        from sketch2piece.server import make_server

        if build is None:
            build = self.builder()
        elif isinstance(build, StandInBuild) and build not in self.builds:
            build.on_seen = build.on_seen or self._note_paths
            self.builds.append(build)
        if config is None:
            config = self.config(token=token, **settings)
        server = make_server(config, build)
        srv = Srv(self, server, config, build, token)
        self.servers.append(srv)
        if start:
            server.start()
        return srv

    def listener(self) -> socket.socket:
        """A plain listening socket of the test's own (to occupy a port)."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind((HOST, 0))
        sock.listen(4)
        self.sockets.append(sock)
        return sock

    def child_env(self, **extra) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop(DEFAULT_TOKEN_ENV, None)
        env.update({key: str(value) for key, value in extra.items()})
        return env

    def child(self, driver: str, args, **env) -> Child:
        script = self.root / f"driver_{len(self.children)}.py"
        script.write_text(driver, encoding="utf-8")
        child = Child(script, args, self.child_env(**env), self.root)
        self.children.append(child)
        return child

    def run_main_batch(self, cases: list[list[str]], timeout: float = 40.0) -> list[dict]:
        """Call ``main`` once per argument list in ONE child Python and
        return what each call returned and printed.  A call that never
        returns is cut off and shows up as a missing result."""
        case_file = self.root / f"cases_{len(self.children)}.json"
        case_file.write_text(json.dumps(cases), encoding="utf-8")
        child = self.child(BATCH_DRIVER, [case_file, timeout])
        code = child.finish(timeout + 20.0)
        results = [json.loads(line[5:]) for line in child.out if line.startswith("CASE ")]
        if len(results) != len(cases):
            stuck = cases[len(results)] if len(results) < len(cases) else None
            raise AssertionError(
                f"main({stuck!r}) did not return (child exit code {code}); it must return 0, 1 or 2 by itself\n"
                f"--- stdout ---\n{child.stdout[-2000:]}\n--- stderr ---\n{child.stderr[-2000:]}"
            )
        return results

    # -- the end ----------------------------------------------------------------------
    def close(self) -> None:
        problems = []
        for gate in self.gates:
            gate.set()
        for build in self.builds:
            build.release_all()
        for srv in self.servers:
            try:
                srv.server.stop()
            except Exception as problem:  # noqa: BLE001
                problems.append(f"stop() raised {problem!r}")
        for child in self.children:
            child.kill()
        for sock in self.sockets:
            try:
                sock.close()
            except OSError:
                pass
        self.mp.undo()
        deadline = time.monotonic() + 8.0
        while self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
            if not self.root.exists():
                break
            if time.monotonic() >= deadline:
                problems.append(f"the test folder {self.root} could not be removed (is something still writing to it?)")
                break
            time.sleep(0.1)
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
    """One lab for a whole test file - for tests that try many inputs on the
    same server (Hypothesis, bulk)."""
    world = Lab()
    try:
        yield world
    finally:
        world.close()


@pytest.fixture(scope="session")
def spec() -> Spec:
    return Spec()


@pytest.fixture(scope="session")
def kit() -> SimpleNamespace:
    """The helpers above, for test files (which cannot import this one)."""
    return SimpleNamespace(
        HOST=HOST,
        CANARY=CANARY,
        REPORT_SECRET=REPORT_SECRET,
        UNLISTED_SECRET=UNLISTED_SECRET,
        TRACEBACK=TRACEBACK,
        SKETCH=SKETCH,
        ITEM_DRAWING=ITEM_DRAWING,
        drawing=drawing,
        fingerprints=fingerprints,
        PNG_SIGNATURE=PNG_SIGNATURE,
        ID_RE=ID_RE,
        MAIN_DRIVER=MAIN_DRIVER,
        LOG_DRIVER=LOG_DRIVER,
        KILL_DRIVER=KILL_DRIVER,
        Answer=Answer,
        StandInBuild=StandInBuild,
        b64=b64,
        fake_bytes=fake_bytes,
        until=until,
        http_call=http_call,
        raw_exchange=raw_exchange,
        parse_answer=parse_answer,
        request_bytes=request_bytes,
        can_bind=can_bind,
        printed_output=printed_output,
        write_piece=write_piece,
    )
