"""Shared helpers for the black-box tests of the ``interpret`` module.

Everything here is written from ``contracts/interpret.py`` and
``contracts/recipe.py`` only.  pytest runs with ``--import-mode=importlib``, so
test files cannot import each other; the helpers are handed out through the
session-scoped ``kit`` fixture.

Contents
    * ready-made region maps (``SketchAnalysis``) built with ``from_labels``
    * ``FakeServer`` - a recording HTTP server on 127.0.0.1 with scripted
      answers, standing in for Ollama / an OpenAI-compatible server
    * a vocabulary of filler words that trigger none of the keyword rules
    * ``check_result`` / ``check_baseline`` - the promises that hold for ANY
      result of the module
"""

from __future__ import annotations

import json
import os
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from contracts.interpret import (
    DISC_BASE_PHRASES,
    NO_BASE_PHRASES,
    PAWN_WORDS,
    ROUND_WORDS,
    SQUARE_BASE_PHRASES,
    THIN_WORDS,
    TOKEN_WORDS,
    InterpretResult,
    RecipeSource,
)
from contracts.recipe import Recipe, Tuning
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis

FIELDS = ("subject", "style", "thickness", "base", "back", "parts")

GREEN = (40, 180, 80)
RED = (225, 45, 45)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SKY = (90, 170, 250)


# --------------------------------------------------------------------------
# Environment: the tests talk to 127.0.0.1 only and must not be sent through
# a proxy, whatever the machine is configured to use.
# --------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _no_proxy_for_local_servers():
    patch = pytest.MonkeyPatch()
    for name in list(os.environ):
        if name.lower() in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
            patch.delenv(name, raising=False)
    patch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    patch.setenv("no_proxy", "127.0.0.1,localhost,::1")
    yield
    patch.undo()


@pytest.fixture(scope="module", autouse=True)
def _hypothesis_files_stay_in_tmp(tmp_path_factory):
    """Hypothesis keeps small cache files; send them to pytest's temp folder
    instead of a ``.hypothesis`` folder in whatever the current directory is."""
    from hypothesis import configuration

    configuration.set_hypothesis_home_dir(tmp_path_factory.getbasetemp() / "hypothesis-home")
    yield
    configuration.set_hypothesis_home_dir(None)


# --------------------------------------------------------------------------
# Region maps
# --------------------------------------------------------------------------
def dragon() -> SketchAnalysis:
    """Five regions: 1 green body, 2 + 3 red wings (left, right), 4 a dark
    strip under the body, 5 a white eye inside the body."""
    lab = np.zeros((20, 24), dtype=np.uint8)
    lab[4:16, 8:16] = 1
    lab[6:12, 2:8] = 2
    lab[6:12, 16:22] = 3
    lab[16:18, 8:16] = 4
    lab[6:8, 10:12] = 5
    kinds = [RegionKind.FILL, RegionKind.FILL, RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL]
    return SketchAnalysis.from_labels(lab, [GREEN, RED, RED, BLACK, WHITE], kinds)


def single() -> SketchAnalysis:
    lab = np.zeros((8, 8), dtype=np.uint8)
    lab[2:6, 2:6] = 1
    return SketchAnalysis.from_labels(lab, [SKY])


def primaries() -> SketchAnalysis:
    """Five separate blocks in pure red, blue, yellow, black and white."""
    lab = np.zeros((12, 52), dtype=np.uint8)
    for i in range(5):
        lab[2:10, 2 + i * 10 : 10 + i * 10] = i + 1
    colors = [(255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 0, 0), (255, 255, 255)]
    return SketchAnalysis.from_labels(lab, colors)


def _spread_colors(n: int) -> list[tuple[int, int, int]]:
    return [((i * 37 + 11) % 256, (i * 91 + 60) % 256, (i * 53 + 130) % 256) for i in range(n)]


def _mixed_kinds(n: int) -> list[RegionKind]:
    cycle = [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL, RegionKind.FILL]
    return [cycle[i % 4] for i in range(n)]


def grid(n: int = MAX_REGIONS) -> SketchAnalysis:
    """n separate blocks, eight to a row."""
    rows = (n + 7) // 8
    lab = np.zeros((rows * 10, 80), dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, 8)
        lab[r * 10 + 1 : r * 10 + 9, c * 10 + 1 : c * 10 + 9] = i + 1
    return SketchAnalysis.from_labels(lab, _spread_colors(n), _mixed_kinds(n))


def nested(n: int = MAX_REGIONS) -> SketchAnalysis:
    """n square rings inside each other (lots of neighbours and enclosure)."""
    size = 6 * n + 2
    lab = np.zeros((size, size), dtype=np.uint8)
    for i in range(n):
        lab[1 + 3 * i : size - 1 - 3 * i, 1 + 3 * i : size - 1 - 3 * i] = i + 1
    return SketchAnalysis.from_labels(lab, _spread_colors(n), _mixed_kinds(n))


def stripes(n: int = MAX_REGIONS) -> SketchAnalysis:
    """n touching upright stripes."""
    lab = np.zeros((32, 4 * n + 4), dtype=np.uint8)
    for i in range(n):
        lab[2:30, 2 + 4 * i : 6 + 4 * i] = i + 1
    return SketchAnalysis.from_labels(lab, _spread_colors(n), _mixed_kinds(n))


def random_analysis(seed: int, n_regions: int) -> SketchAnalysis:
    """A reproducible made-up region map with at most ``n_regions`` regions."""
    rng = np.random.default_rng(seed)
    h, w = (int(v) for v in rng.integers(8, 40, size=2))
    coarse_h, coarse_w = int(rng.integers(1, min(h, 8) + 1)), int(rng.integers(1, min(w, 8) + 1))
    coarse = rng.integers(0, n_regions + 1, size=(coarse_h, coarse_w))
    raw = coarse[np.ix_((np.arange(h) * coarse_h) // h, (np.arange(w) * coarse_w) // w)]
    present = [int(v) for v in np.unique(raw) if v != 0]
    if not present:
        raw = raw.copy()
        raw[: h // 2 + 1, : w // 2 + 1] = 1
        present = [1]
    lut = np.zeros(n_regions + 2, dtype=np.uint8)
    for new, old in enumerate(present, start=1):
        lut[old] = new
    lab = lut[raw]
    n = len(present)
    colors = [tuple(int(v) for v in rng.integers(0, 256, size=3)) for _ in range(n)]
    kinds = [list(RegionKind)[int(rng.integers(0, 3))] for _ in range(n)]
    kinds[int(rng.integers(0, n))] = RegionKind.FILL
    return SketchAnalysis.from_labels(lab, colors, kinds)


# --------------------------------------------------------------------------
# A recording HTTP server with scripted answers
# --------------------------------------------------------------------------
class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self) -> None:  # skip the reverse name lookup of the stock class
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class FakeServer:
    """Stands in for a model server on 127.0.0.1.

    ``script`` is a list of answers, used in order; the last one repeats.
    Each answer is a dict with any of
        status        HTTP status (default 200)
        body          bytes, str, or anything ``json.dumps`` can write
        content_type  default "application/json"
        delay         seconds to wait before answering (ends early on close)
    Every request is recorded in ``requests`` (method, path, headers with
    lower-case names, body bytes, and ``json`` - the parsed body or None).
    """

    def __init__(self, script=None) -> None:
        self.script: list[dict] = list(script or [])
        self.requests: list[SimpleNamespace] = []
        self._lock = threading.Lock()
        self._release = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the test output clean
                pass

            def _read_body(self) -> bytes:
                if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                    chunks = []
                    while True:
                        size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            self.rfile.readline()
                            break
                        chunks.append(self.rfile.read(size))
                        self.rfile.readline()
                    return b"".join(chunks)
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def _handle(self) -> None:
                body = self._read_body()
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    parsed = None
                record = SimpleNamespace(
                    method=self.command,
                    path=self.path,
                    headers={k.lower(): v for k, v in self.headers.items()},
                    body=body,
                    json=parsed,
                )
                with owner._lock:
                    index = len(owner.requests)
                    owner.requests.append(record)
                    answer = owner.script[min(index, len(owner.script) - 1)] if owner.script else {}
                if answer.get("delay"):
                    owner._release.wait(answer["delay"])
                payload = answer.get("body", {})
                if isinstance(payload, str):
                    payload = payload.encode("utf-8")
                elif not isinstance(payload, (bytes, bytearray)):
                    payload = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(answer.get("status", 200))
                    self.send_header("Content-Type", answer.get("content_type", "application/json"))
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(payload)
                except OSError:
                    pass  # the client gave up waiting; that is what some tests are about

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = _handle

        self._httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.port: int = self._httpd.server_address[1]
        self.url: str = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def reset(self, script=None) -> None:
        with self._lock:
            self.requests.clear()
            self.script = list(script or [])

    def close(self) -> None:
        self._release.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(5)

    def __enter__(self) -> "FakeServer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def ollama_answer(text, status: int = 200) -> dict:
    """A scripted Ollama /api/chat answer carrying ``text`` as the reply."""
    return {
        "status": status,
        "body": {"model": "fake", "message": {"role": "assistant", "content": text}, "done": True},
    }


def openai_answer(text, status: int = 200) -> dict:
    """A scripted OpenAI-style chat-completions answer carrying ``text``."""
    return {
        "status": status,
        "body": {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        },
    }


def closed_port_url() -> str:
    """An address on this computer where certainly nothing is listening."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


# --------------------------------------------------------------------------
# Filler words that set off none of the baseline keyword rules
# --------------------------------------------------------------------------
SAFE_WORDS = (
    "a", "the", "big", "happy", "small", "old", "wise", "brave", "dragon", "knight",
    "wizard", "cat", "dog", "robot", "tree", "house", "with", "and", "for", "my",
    "our", "game", "hero", "monster", "funny", "angry", "sleepy", "little", "giant",
    "magic", "forest", "castle", "river", "holding", "wearing", "sword", "hat",
    "cape", "boots", "long", "tail", "ears", "nose", "smile",
)  # fmt: skip

TRIGGER_WORDS = PAWN_WORDS + TOKEN_WORDS + ROUND_WORDS + THIN_WORDS
TRIGGER_PHRASES = NO_BASE_PHRASES + SQUARE_BASE_PHRASES + DISC_BASE_PHRASES


def filler(fake, low: int = 2, high: int = 6) -> str:
    """A few harmless words picked by a (seeded) Faker."""
    count = fake.random_int(low, high)
    return " ".join(fake.random_element(SAFE_WORDS) for _ in range(count))


# --------------------------------------------------------------------------
# Promises that hold for every result
# --------------------------------------------------------------------------
def check_baseline(recipe, analysis: SketchAnalysis) -> None:
    """B7 / B8 and plain validity of a baseline recipe."""
    assert isinstance(recipe, Recipe)
    Recipe.model_validate(recipe.model_dump())  # every rule of the data type, checked again
    assert recipe.version == 1
    assert recipe.tuning == Tuning(), "B8: tuning must be left at its defaults"
    assert len(recipe.subject) <= 80
    ids = {r.id for r in analysis.regions}
    claimed = [rid for part in recipe.parts for rid in part.regions]
    assert set(claimed) <= ids, "B7: a part refers to a region that does not exist"
    assert len(claimed) == len(set(claimed)), "B7: a region is claimed twice"
    fills = {r.id for r in analysis.regions if r.kind is RegionKind.FILL}
    assert not fills <= set(claimed), "B7: every FILL region was claimed"
    assert len(recipe.parts) <= MAX_REGIONS


def check_result(result, expected_raw, baseline: Recipe, analysis: SketchAnalysis) -> None:
    """R7 (and what follows from R4 / R6) for any InterpretResult.

    ``expected_raw`` is what ``raw_response`` must be; ``baseline`` is
    ``baseline_recipe(description, analysis)``.
    """
    assert isinstance(result, InterpretResult)
    InterpretResult.model_validate(result.model_dump())  # checked again from scratch
    recipe = result.recipe
    assert isinstance(recipe, Recipe)
    assert result.raw_response == expected_raw

    used = result.used_fields
    assert isinstance(used, tuple)
    assert set(used) <= set(FIELDS), f"unknown names in used_fields: {used}"
    assert list(used) == [f for f in FIELDS if f in used], f"used_fields out of order or repeated: {used}"
    wanted_source = RecipeSource.MODEL if used else RecipeSource.BASELINE
    assert result.source is wanted_source, "R7: source must follow used_fields"

    ids = {r.id for r in analysis.regions}
    claimed = [rid for part in recipe.parts for rid in part.regions]
    assert set(claimed) <= ids, "R7: the recipe refers to a region that does not exist"
    assert len(claimed) == len(set(claimed)), "R6: a region is claimed by two parts"
    assert len(recipe.parts) <= MAX_REGIONS
    assert recipe.tuning == Tuning(), "R7: tuning must be the default"
    assert recipe.version == 1
    assert len(recipe.subject) <= 80

    for field in FIELDS:  # R4: what was not taken from the reply is the baseline's
        if field not in used:
            assert getattr(recipe, field) == getattr(baseline, field), f"{field} changed but is not in used_fields"
    assert recipe.base_color == baseline.base_color

    assert isinstance(result.warnings, tuple)
    assert all(isinstance(w, str) for w in result.warnings)


@pytest.fixture(scope="session")
def kit() -> SimpleNamespace:
    """All helpers of this file, as one object."""
    return SimpleNamespace(
        FIELDS=FIELDS,
        GREEN=GREEN,
        RED=RED,
        WHITE=WHITE,
        BLACK=BLACK,
        dragon=dragon,
        single=single,
        primaries=primaries,
        grid=grid,
        nested=nested,
        stripes=stripes,
        random_analysis=random_analysis,
        FakeServer=FakeServer,
        ollama_answer=ollama_answer,
        openai_answer=openai_answer,
        closed_port_url=closed_port_url,
        SAFE_WORDS=SAFE_WORDS,
        TRIGGER_WORDS=TRIGGER_WORDS,
        TRIGGER_PHRASES=TRIGGER_PHRASES,
        filler=filler,
        check_baseline=check_baseline,
        check_result=check_result,
    )
