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
    * ``check_inside_wording`` - rule P2's "inside region <id>" for every
      region line of a prompt
    * revision 3: ``spinnable`` (rule B9), ``main_body`` (rule R6),
      ``what_survives`` (R6 and R9 applied to what a tidy reply asks for), and
      region maps for them - ``block`` (drawings exactly on, just above and
      just below the two limits of B9), ``crown``, and drawings with items
      stacked on them (``dressed``, ``hat_first``, ``covered_base``)
"""

from __future__ import annotations

import json
import os
import re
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
    SPIN_MIN_SOLIDITY,
    SPIN_MIN_SYMMETRY,
    SQUARE_BASE_PHRASES,
    THIN_WORDS,
    TOKEN_WORDS,
    InterpretResult,
    RecipeSource,
)
from contracts.recipe import Build, Part, Recipe, Style, Tuning
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis

FIELDS = ("subject", "style", "thickness", "base", "back", "parts")

GREEN = (40, 180, 80)
RED = (225, 45, 45)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SKY = (90, 170, 250)
YELLOW = (250, 215, 40)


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


def outlined() -> SketchAnalysis:
    """A drawing made with outlines, seven regions:

        1 green body (FILL)         - its outline touches the paper: inside nothing
        2 black body outline (OUTLINE)
        3 red wing (FILL)           - sticks out of the body's right side; all
                                      that surrounds it is its own outline (5)
        4 yellow belly patch (DETAIL) - no ring; lies directly on the body
        5 black wing outline (OUTLINE) - joined to the body outline
        6 black eye ring (OUTLINE)
        7 white eye (DETAIL)        - surrounded by its ring, lies inside the body

    So ``inside`` is 1 for the patch and the eye and None for everything else,
    while ``enclosed_by`` is 5 for the wing, 1 for the patch, 6 for the eye."""
    lab = np.zeros((24, 34), dtype=np.uint8)
    lab[2:22, 2:22] = 2
    lab[3:21, 3:21] = 1
    lab[6:11, 6:11] = 6
    lab[7:10, 7:10] = 7
    lab[14:19, 8:16] = 4
    lab[8:16, 22:32] = 5
    lab[9:15, 23:31] = 3
    fill, line, detail = RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL
    analysis = SketchAnalysis.from_labels(
        lab, [GREEN, BLACK, RED, YELLOW, BLACK, BLACK, WHITE], [fill, line, fill, detail, line, line, detail]
    )
    assert [r.inside for r in analysis.regions] == [None, None, None, 1, None, None, 1]
    assert [r.enclosed_by for r in analysis.regions] == [None, None, 5, 1, None, None, 6]
    return analysis


def red_lines() -> SketchAnalysis:
    """Colour hints meet line art: 1 green body (FILL), 2 a red wing (FILL),
    3 a red stroke under the body (OUTLINE), 4 a black stroke (OUTLINE),
    5 a black foot (FILL)."""
    lab = np.zeros((22, 30), dtype=np.uint8)
    lab[4:16, 8:18] = 1
    lab[6:12, 18:26] = 2
    lab[16:17, 4:26] = 3
    lab[2:3, 4:26] = 4
    lab[17:20, 10:14] = 5
    fill, line = RegionKind.FILL, RegionKind.OUTLINE
    return SketchAnalysis.from_labels(lab, [GREEN, RED, RED, BLACK, BLACK], [fill, fill, line, line, fill])


def colour_kinds() -> SketchAnalysis:
    """Fifteen separate blocks: red, green, blue, yellow and black, each once
    as FILL, once as OUTLINE and once as DETAIL."""
    colours = [(255, 0, 0), GREEN, (0, 0, 255), (255, 255, 0), BLACK]
    lab = np.zeros((32, 52), dtype=np.uint8)
    palette, kinds = [], []
    for row, kind in enumerate([RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL]):
        for col, colour in enumerate(colours):
            lab[2 + row * 10 : 10 + row * 10, 2 + col * 10 : 10 + col * 10] = row * 5 + col + 1
            palette.append(colour)
            kinds.append(kind)
    return SketchAnalysis.from_labels(lab, palette, kinds)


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
    if seed % 4 != 3:
        return SketchAnalysis.from_labels(lab, colors, kinds)
    # revision 3: every fourth made-up drawing is a piece with items stacked on
    # it - some of its regions come from drawing 1 or 2 instead of the base
    layers = [int(v) for v in rng.integers(0, 3, size=n)]
    return layered(lab, colors, kinds, layers)


def layered(lab, colors, kinds, layers) -> SketchAnalysis:
    """A region map whose regions come from several drawings, with the
    bookkeeping ``analyze_layers`` would give: one box per drawing (None for a
    drawing that shows nothing) and the base's regions listed as themselves."""
    lab = np.asarray(lab)
    boxes = []
    for layer in range(max(layers) + 1):
        mask = np.isin(lab, [i + 1 for i, own in enumerate(layers) if own == layer])
        if not mask.any():
            boxes.append(None)
            continue
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        boxes.append((int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])))
    base_ids = [i + 1 for i, own in enumerate(layers) if own == 0]
    return SketchAnalysis.from_labels(lab, colors, kinds, layers=layers, layer_boxes=boxes, base_ids=base_ids)


def random_nested_analysis(seed: int) -> SketchAnalysis:
    """A reproducible made-up drawing with things inside things: a body and on
    it up to three "nests" of boxes one inside the other, sometimes crossed by
    a thin line; every second drawing also has a "wing" - a box with another
    box in it - stuck on the body's right side, out on the paper.  The kinds
    are random too, so the rings are strokes in one drawing and solid bands in
    the next - ``inside`` and ``enclosed_by`` often differ."""
    rng = np.random.default_rng(seed)
    nests, cell_w = int(rng.integers(1, 4)), int(rng.integers(8, 11))
    inner_h, margin = int(rng.integers(10, 15)), int(rng.integers(0, 2))
    wing = bool(rng.integers(0, 2))
    body_w = nests * cell_w
    h, w = inner_h + 2 * margin, body_w + 2 * margin + (cell_w if wing else 0)
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[margin : h - margin, margin : margin + body_w] = 1
    rid = 1
    if wing:
        left = margin + body_w
        lab[margin + 2 : margin + inner_h - 2, left : left + cell_w - 1] = 2
        lab[margin + 3 : margin + inner_h - 3, left + 1 : left + cell_w - 2] = 3
        rid = 3
    for nest in range(nests):
        left = margin + nest * cell_w
        box = [margin, left, margin + inner_h, left + cell_w]
        first_step = int(rng.integers(1, 3))
        for depth in range(int(rng.integers(1, 5))):
            step = first_step if depth == 0 else 1
            box = [box[0] + step, box[1] + step, box[2] - step, box[3] - step]
            if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                break
            rid += 1
            lab[box[0] : box[2], box[1] : box[3]] = rid
    if rng.integers(0, 4) == 0:
        rid += 1
        start = int(rng.integers(0, w - 1))
        lab[int(rng.integers(0, h)), start : int(rng.integers(start + 1, w + 1))] = rid
    present = [int(v) for v in np.unique(lab) if v != 0]
    lut = np.zeros(256, dtype=np.uint8)
    for new, old in enumerate(present, start=1):
        lut[old] = new
    lab = lut[lab]
    n = len(present)
    colors = [tuple(int(v) for v in rng.integers(0, 256, size=3)) for _ in range(n)]
    choice = [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.OUTLINE, RegionKind.DETAIL]
    kinds = [RegionKind.FILL] + [choice[int(rng.integers(0, 4))] for _ in range(n - 1)]
    return SketchAnalysis.from_labels(lab, colors, kinds)


def eyes_grid() -> SketchAnalysis:
    """Six blocks in a row, each with a ringed eye, numbered so that two-digit
    ids matter: rings are regions 1-6 (OUTLINE), eyes 7-12 (DETAIL), blocks
    13-18 (FILL).  Eye 7+i is enclosed by ring 1+i and lies inside block 13+i."""
    lab = np.zeros((12, 62), dtype=np.uint8)
    for i in range(6):
        left = 1 + 10 * i
        lab[1:11, left : left + 9] = 13 + i
        lab[3:8, left + 2 : left + 7] = 1 + i
        lab[4:7, left + 3 : left + 6] = 7 + i
    kinds = [RegionKind.OUTLINE] * 6 + [RegionKind.DETAIL] * 6 + [RegionKind.FILL] * 6
    colors = [BLACK] * 6 + [WHITE] * 6 + [GREEN, RED, SKY, YELLOW, GREEN, RED]
    analysis = SketchAnalysis.from_labels(lab, colors, kinds)
    assert [r.inside for r in analysis.regions] == [None] * 6 + [13, 14, 15, 16, 17, 18] + [None] * 6
    assert [r.enclosed_by for r in analysis.regions][6:12] == [1, 2, 3, 4, 5, 6]
    return analysis


# --------------------------------------------------------------------------
# Revision 3: can it be spun (B9)?  what is the main body (R6)?
# --------------------------------------------------------------------------
def spinnable(analysis: SketchAnalysis) -> bool:
    """Rule B9, written down a second time."""
    return analysis.symmetry >= SPIN_MIN_SYMMETRY and analysis.row_solidity >= SPIN_MIN_SOLIDITY


def main_body(analysis: SketchAnalysis):
    """Rule R6: the lowest id whose kind is FILL and whose layer is 0 (None
    when the base drawing has no FILL region left)."""
    ids = [r.id for r in analysis.regions if r.kind is RegionKind.FILL and r.layer == 0]
    return min(ids) if ids else None


def item_ids(analysis: SketchAnalysis) -> set[int]:
    """Ids of the regions that come from items stacked on the piece."""
    return {r.id for r in analysis.regions if r.layer > 0}


def what_survives(expected: dict, analysis: SketchAnalysis) -> dict:
    """R6 and R9 applied to what a well-formed reply asks for.

    ``expected`` maps reply fields to the values a tidy reply states (parts as
    ``Part`` objects whose region ids exist and are claimed once).  Returned is
    what the module may take over: no PAWN style for a drawing that cannot be
    spun; in the parts no ids of stacked items, the main body only in PAINT
    parts, and no part that is left without regions."""
    out = dict(expected)
    if out.get("style") is Style.PAWN and not spinnable(analysis):
        del out["style"]
    if "parts" in out:
        body, items = main_body(analysis), item_ids(analysis)
        kept = []
        for part in out["parts"]:
            regions = tuple(r for r in part.regions if r not in items and not (r == body and part.build is not Build.PAINT))
            if regions:
                kept.append(Part(**{**part.model_dump(), "regions": regions}))
        out["parts"] = tuple(kept)
    return out


def block(full_rows: int, short_rows: int = 0, split_rows: int = 0) -> SketchAnalysis:
    """One sky-blue shape, 20 pixels wide, made of three kinds of rows:

        full_rows   rows drawn across the whole width
        short_rows  rows that stop 5 pixels short on the right (lopsided)
        split_rows  rows with a 4 pixel hole in the middle (two runs)

    so that  symmetry     = (20 full + 10 short + 16 split) / (20 full + 20 short + 16 split)
             row_solidity = (full + short) / (full + short + split)
    - both exactly computable, which lets a test sit on either side of the two
    limits of rule B9:  block(7, 3) has symmetry exactly 0.85,
    block(17, 0, 3) has row_solidity exactly 0.85."""
    assert full_rows >= 1
    lab = np.zeros((max(8, full_rows + short_rows + split_rows + 2), 22), dtype=np.uint8)
    row = 1
    for _ in range(split_rows):  # the split rows on top: prongs
        lab[row, 1:9] = 1
        lab[row, 13:21] = 1
        row += 1
    for _ in range(full_rows):
        lab[row, 1:21] = 1
        row += 1
    for _ in range(short_rows):
        lab[row, 1:16] = 1
        row += 1
    return SketchAnalysis.from_labels(lab, [SKY])


def crown() -> SketchAnalysis:
    """The contract's own example for B9: a crown - a band with three prongs
    and a red jewel.  Perfectly symmetric, but half of its rows are three
    separate runs: spun round, it would turn into a drum."""
    lab = np.zeros((14, 24), dtype=np.uint8)
    lab[7:13, 2:22] = 1
    for left in (2, 10, 18):
        lab[1:7, left : left + 4] = 1
    lab[9:11, 11:13] = 2
    analysis = SketchAnalysis.from_labels(lab, [YELLOW, RED], [RegionKind.FILL, RegionKind.DETAIL])
    assert analysis.symmetry == 1.0 and analysis.row_solidity == 0.5
    return analysis


def dressed() -> SketchAnalysis:
    """The dragon wearing two items.  Regions 1-5 are the dragon itself (see
    ``dragon``); 6 is a yellow hat and 8 the red band on it (both from
    drawing 1); 7 is a sky-blue shield on its belly (drawing 2)."""
    lab = np.zeros((20, 24), dtype=np.uint8)
    lab[4:16, 8:16] = 1
    lab[6:12, 2:8] = 2
    lab[6:12, 16:22] = 3
    lab[16:18, 8:16] = 4
    lab[6:8, 10:12] = 5
    lab[1:5, 9:15] = 6
    lab[3:4, 9:15] = 8
    lab[10:14, 10:14] = 7
    fill, line, detail = RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL
    analysis = layered(
        lab, [GREEN, RED, RED, BLACK, WHITE, YELLOW, SKY, RED], [fill, fill, fill, line, detail, fill, fill, fill], [0, 0, 0, 0, 0, 1, 2, 1]
    )
    assert main_body(analysis) == 1 and item_ids(analysis) == {6, 7, 8} and spinnable(analysis)
    return analysis


def hat_first() -> SketchAnalysis:
    """A small figure under a huge hat, so that the item has the lowest id:
    1 = the hat (FILL, drawing 1), 2 = the body (FILL, base), 3 = a red
    scarf (FILL, base), 4 = a black line under the body (OUTLINE, base).
    The main body is region 2."""
    lab = np.zeros((20, 24), dtype=np.uint8)
    lab[1:8, 2:22] = 1
    lab[8:17, 8:16] = 2
    lab[8:10, 8:16] = 3
    lab[17:18, 6:18] = 4
    fill, line = RegionKind.FILL, RegionKind.OUTLINE
    analysis = layered(lab, [YELLOW, GREEN, RED, BLACK], [fill, fill, fill, line], [1, 0, 0, 0])
    assert main_body(analysis) == 2 and item_ids(analysis) == {1}
    return analysis


def covered_base() -> SketchAnalysis:
    """A piece whose own FILL regions are all hidden under an item: 1 = a big
    cloak (FILL, drawing 1), 2 = the black outline still showing round it
    (OUTLINE, base), 3 = a white eye peeping through (DETAIL, base).
    The base drawing has no FILL region, so there is no main body."""
    lab = np.zeros((16, 16), dtype=np.uint8)
    lab[2:14, 2:14] = 2
    lab[3:13, 3:13] = 1
    lab[5:7, 5:7] = 3
    analysis = layered(lab, [RED, BLACK, WHITE], [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL], [1, 0, 0])
    assert main_body(analysis) is None
    return analysis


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
    outlines = {r.id for r in analysis.regions if r.kind is RegionKind.OUTLINE}
    assert not outlines & set(claimed), f"B7: OUTLINE regions {sorted(outlines & set(claimed))} were claimed by a part"
    assert len(recipe.parts) <= MAX_REGIONS
    body = main_body(analysis)
    assert body is None or body not in claimed, f"B7: the main body (region {body}) was claimed by a part"
    if recipe.style is Style.PAWN:
        assert spinnable(analysis), (
            f"B1 / B9: style PAWN for a drawing that cannot be spun "
            f"(symmetry {analysis.symmetry:.3f}, row solidity {analysis.row_solidity:.3f})"
        )


def inside_claims(line: str) -> list[int]:
    """Every id a region line names after the words 'inside region'."""
    return [int(number) for number in re.findall(r"inside\s+region\s+(\d+)", line, flags=re.IGNORECASE)]


def check_inside_wording(user: str, analysis: SketchAnalysis) -> None:
    """P2: a region's line says "inside region <id>" exactly when the region's
    ``inside`` is set, and then names that id and no other."""
    for region in analysis.regions:
        lines = re.findall(rf"^{region.id}: (.*)$", user, flags=re.MULTILINE)
        assert len(lines) == 1, f"region {region.id}: {len(lines)} lines start with '{region.id}: '"
        claims = inside_claims(lines[0])
        if region.inside is None:
            assert claims == [], (
                f"P2: region {region.id} lies inside nothing (enclosed_by={region.enclosed_by}), "
                f"but its line says: {lines[0]!r}"
            )
        else:
            assert claims and set(claims) == {region.inside}, (
                f"P2: region {region.id} lies inside region {region.inside} "
                f"(enclosed_by={region.enclosed_by}), but its line says: {lines[0]!r}"
            )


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

    # revision 3: the two answers that would wreck a drawing are never taken
    if recipe.style is Style.PAWN:
        assert spinnable(analysis), (
            f"B9 / R9: style PAWN for a drawing that cannot be spun "
            f"(symmetry {analysis.symmetry:.3f}, row solidity {analysis.row_solidity:.3f})"
        )
    body = main_body(analysis)
    for part in recipe.parts:
        if part.build is not Build.PAINT:
            assert body not in part.regions, f"R6: the main body (region {body}) is in a {part.build.value} part"
    if "parts" in used:
        stacked = item_ids(analysis) & set(claimed)
        assert not stacked, f"R6: regions {sorted(stacked)} belong to stacked items, yet the reply's parts kept them"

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
        YELLOW=YELLOW,
        dragon=dragon,
        outlined=outlined,
        red_lines=red_lines,
        colour_kinds=colour_kinds,
        eyes_grid=eyes_grid,
        spinnable=spinnable,
        main_body=main_body,
        item_ids=item_ids,
        what_survives=what_survives,
        layered=layered,
        block=block,
        crown=crown,
        dressed=dressed,
        hat_first=hat_first,
        covered_base=covered_base,
        SKY=SKY,
        random_nested_analysis=random_nested_analysis,
        inside_claims=inside_claims,
        check_inside_wording=check_inside_wording,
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
