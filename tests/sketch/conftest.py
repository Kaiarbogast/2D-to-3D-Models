"""Shared helpers for the black-box tests of the ``sketch`` module.

Everything here is written from ``contracts/sketch.py`` only.  pytest runs with
``--import-mode=importlib``, so test files cannot import each other; the
helpers are handed out through the session-scoped ``kit`` fixture instead.

The helpers fall into three groups:

* drawing tools  - make small test pictures with numpy / Pillow
* measuring tools - an independent 8-neighbour flood fill, colour matching
* ``check_guarantees`` - one place that asserts every rule (G1-G7, G11 shape,
  the built-in invariants) the contract promises for ANY result of ``analyze``
"""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from contracts.sketch import (
    MAX_RASTER,
    MAX_REGIONS,
    MIN_RASTER,
    RegionKind,
    SketchAnalysis,
    SketchOptions,
)

# --------------------------------------------------------------------------
# Colours.  All pairs are far apart (> 120 colour distance) and far from white,
# so a correct reader can never confuse them.
# --------------------------------------------------------------------------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (250, 215, 40)
SKY = (90, 170, 250)
GREEN = (40, 180, 80)
RED = (225, 45, 45)
PURPLE = (140, 60, 200)

PALETTE = {
    "white": WHITE,
    "black": BLACK,
    "yellow": YELLOW,
    "sky": SKY,
    "green": GREEN,
    "red": RED,
    "purple": PURPLE,
}


# --------------------------------------------------------------------------
# Drawing tools
# --------------------------------------------------------------------------
def canvas(height: int, width: int, color=WHITE) -> np.ndarray:
    """A flat page as an (H, W, 3) or (H, W, 4) uint8 array."""
    return np.full((height, width, len(color)), color, dtype=np.uint8)


def put_rect(img: np.ndarray, top: int, left: int, bottom: int, right: int, color) -> None:
    """Paint rows top..bottom-1, columns left..right-1 (crisp edges)."""
    img[top:bottom, left:right] = color


def put_disc(img: np.ndarray, cy: float, cx: float, radius: float, color) -> None:
    """Paint a crisp (not anti-aliased) filled circle."""
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius] = color


def encode(arr: np.ndarray, fmt: str = "PNG", **save_kw) -> bytes:
    """Encode an array as an image file of the given type, return its bytes."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **save_kw)
    return buf.getvalue()


def encode_image(image: Image.Image, fmt: str = "PNG", **save_kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **save_kw)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Measuring tools
# --------------------------------------------------------------------------
def color_distance(a, b) -> float:
    return math.sqrt(sum((int(x) - int(y)) ** 2 for x, y in zip(a, b)))


def nearest(color, names=None) -> str:
    """Name of the palette colour closest to ``color``."""
    pool = PALETTE if names is None else {n: PALETTE[n] for n in names}
    return min(pool, key=lambda n: color_distance(color, pool[n]))


def count_blobs(mask) -> int:
    """Number of 8-connected groups of True pixels (own flood fill)."""
    todo = {(int(r), int(c)) for r, c in np.argwhere(np.asarray(mask, dtype=bool))}
    blobs = 0
    while todo:
        blobs += 1
        stack = [todo.pop()]
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    p = (r + dr, c + dc)
                    if p in todo:
                        todo.remove(p)
                        stack.append(p)
    return blobs


def fill_ratio(result: SketchAnalysis) -> float:
    """Share of the silhouette's bounding box that is drawn (1.0 = solid box)."""
    c0, r0, c1, r1 = result.silhouette_bbox
    return result.silhouette_area_px / float((c1 - c0 + 1) * (r1 - r0 + 1))


def assert_identical(a: SketchAnalysis, b: SketchAnalysis) -> None:
    """G8: two analyses are the same in every field."""
    assert (a.width, a.height) == (b.width, b.height)
    assert np.array_equal(a.labels, b.labels)
    assert a.regions == b.regions
    assert a.background_color == b.background_color
    assert a.warnings == b.warnings


def check_guarantees(result, options: SketchOptions | None = None) -> None:
    """Assert everything the contract promises for ANY result of analyze()."""
    opts = SketchOptions() if options is None else options
    assert isinstance(result, SketchAnalysis)

    # ---- built-in invariants, checked again from scratch -------------------
    lab = result.labels
    assert isinstance(lab, np.ndarray)
    assert lab.dtype == np.uint8 and lab.ndim == 2
    assert lab.shape == (result.height, result.width)
    assert MIN_RASTER <= result.width <= MAX_RASTER
    assert MIN_RASTER <= result.height <= MAX_RASTER
    n = len(result.regions)
    assert 1 <= n <= MAX_REGIONS, f"G6: {n} regions"
    assert [r.id for r in result.regions] == list(range(1, n + 1))
    assert int(lab.max()) == n
    # building it again runs every validator of the contract (derived numbers)
    SketchAnalysis(
        width=result.width,
        height=result.height,
        labels=lab,
        regions=result.regions,
        background_color=result.background_color,
        warnings=result.warnings,
    )
    assert isinstance(result.warnings, tuple)
    assert all(isinstance(w, str) for w in result.warnings)
    bg = result.background_color
    assert isinstance(bg, tuple) and len(bg) == 3
    assert all(isinstance(ch, int) and 0 <= ch <= 255 for ch in bg)

    # ---- G1 ----------------------------------------------------------------
    assert max(result.width, result.height) <= opts.work_size, "G1"

    # ---- G2 ----------------------------------------------------------------
    c0, r0, c1, r1 = result.silhouette_bbox
    longer = max(c1 - c0 + 1, r1 - r0 + 1)
    assert longer >= opts.work_size - 6, f"G2: drawing spans {longer} px of work_size {opts.work_size}"
    assert not lab[0, :].any() and not lab[-1, :].any(), "G2: drawing on outermost row"
    assert not lab[:, 0].any() and not lab[:, -1].any(), "G2: drawing on outermost column"

    # ---- G3 ----------------------------------------------------------------
    areas = [r.area_px for r in result.regions]
    assert areas == sorted(areas, reverse=True), f"G3: areas {areas}"

    # ---- G4 ----------------------------------------------------------------
    for r in result.regions:
        blobs = count_blobs(lab == r.id)
        assert blobs == 1, f"G4: region {r.id} is {blobs} separate blobs"

    # ---- G5 ----------------------------------------------------------------
    silhouette = result.silhouette_area_px
    if n > 1:
        floor = max(4.0, opts.min_region_fraction * silhouette)
        for r in result.regions:
            assert r.area_px >= floor - 1e-9, f"G5: region {r.id} has {r.area_px} px, floor is {floor}"

    # ---- G6 ----------------------------------------------------------------
    fills = [r for r in result.regions if r.kind is RegionKind.FILL]
    assert fills, "G6: no FILL region"

    # ---- G7 (the part that is exact) -----------------------------------------
    # OUTLINE first, then DETAIL = "not an outline, ``inside`` is set, less than
    # 15 % of the drawing", everything else FILL.  ``inside`` itself is checked
    # against the label map by the contract's own validator (rebuilt above).
    for r in result.regions:
        assert isinstance(r.kind, RegionKind)
        if r.kind is RegionKind.OUTLINE:
            # "dark": whatever the exact threshold, a near-white or pastel
            # colour is not dark
            red, green, blue = r.color
            brightness = 0.299 * red + 0.587 * green + 0.114 * blue
            assert brightness < 200, f"G7: OUTLINE region {r.id} has the light colour {r.color}"
            assert r.inside is None, f"G7: OUTLINE region {r.id} has inside = {r.inside}"
        elif r.kind is RegionKind.DETAIL:
            assert r.inside is not None, f"G7: DETAIL region {r.id} is not inside another region"
            assert r.area_px <= 0.15 * silhouette + 1e-9, f"G7: DETAIL region {r.id} covers 15 % or more"
        else:
            small = r.area_px < 0.15 * silhouette - 1e-9
            assert not (r.inside is not None and small), (
                f"G7: region {r.id} lies inside region {r.inside} and covers less than 15 %, "
                f"so it is DETAIL, not FILL"
            )


# --------------------------------------------------------------------------
# The catalogue of standard test drawings
# --------------------------------------------------------------------------
def single_blob(color=SKY, paper=WHITE, size: int = 96) -> np.ndarray:
    img = canvas(size, size, paper)
    put_disc(img, size / 2, size / 2, size / 3, color)
    return img


def two_separate_blobs(color=RED) -> np.ndarray:
    img = canvas(100, 100)
    put_rect(img, 15, 10, 45, 40, color)
    put_rect(img, 55, 60, 85, 90, color)
    return img


def two_touching(left=YELLOW, right=SKY) -> np.ndarray:
    img = canvas(100, 100)
    put_rect(img, 25, 20, 75, 50, left)
    put_rect(img, 25, 50, 75, 80, right)
    return img


def face_with_eye(paper=WHITE, eye=WHITE, face=YELLOW) -> np.ndarray:
    """A round face with a (by default paper-coloured) eye fully inside it.
    The eye covers 3 % of the face."""
    img = canvas(120, 120, paper)
    put_disc(img, 60, 60, 50, face)
    put_disc(img, 48, 44, 9, eye)
    return img


def outlined_disc(line_color=BLACK, fill=YELLOW, size: int = 72, line: int = 2) -> np.ndarray:
    """A thin line (``line`` pixels) drawn around a filled circle.

    The picture is about as large as the working size the tests use it with
    (64), so the line is still about ``line`` pixels wide in the result.
    """
    img = canvas(size, size)
    outer = size / 2 - 5
    put_disc(img, size / 2, size / 2, outer, line_color)
    put_disc(img, size / 2, size / 2, outer - line, fill)
    return img


def blob_with_dot() -> np.ndarray:
    """A yellow square with a red dot covering 1 % of it."""
    img = canvas(140, 140)
    put_rect(img, 20, 20, 120, 120, YELLOW)  # 100 x 100
    put_rect(img, 60, 60, 70, 70, RED)  # 10 x 10 = 1 %
    return img


def square_ring(gap: int, size: int = 120, line: int = 8) -> np.ndarray:
    """A black square outline with a gap of ``gap`` pixels in its right side."""
    img = canvas(size + 40, size + 40)
    put_rect(img, 20, 20, 20 + size, 20 + size, BLACK)
    put_rect(img, 20 + line, 20 + line, 20 + size - line, 20 + size - line, WHITE)
    if gap:
        mid = 20 + size // 2
        put_rect(img, mid - gap // 2, 20 + size - line, mid - gap // 2 + gap, 20 + size, WHITE)
    return img


def stripes(colors=(RED, YELLOW, GREEN, SKY, PURPLE, BLACK)) -> np.ndarray:
    """Touching vertical stripes forming one rectangle on white paper."""
    band = 16
    img = canvas(100, band * len(colors) + 40)
    for i, color in enumerate(colors):
        put_rect(img, 20, 20 + i * band, 80, 20 + (i + 1) * band, color)
    return img


def antialiased() -> np.ndarray:
    """Soft-edged shapes: drawn four times too big, then shrunk smoothly."""
    big = Image.new("RGB", (480, 480), WHITE)
    draw = ImageDraw.Draw(big)
    draw.ellipse((60, 80, 420, 440), fill=BLACK)
    draw.ellipse((80, 100, 400, 420), fill=YELLOW)
    draw.ellipse((180, 40, 300, 160), fill=SKY)
    draw.polygon([(120, 300), (360, 300), (240, 400)], fill=RED)
    return np.asarray(big.resize((120, 120), Image.LANCZOS)).copy()


def speckled() -> np.ndarray:
    """A yellow blob sprinkled with one-pixel dots, plus dots on the paper."""
    rng = np.random.default_rng(7)
    img = canvas(120, 120)
    put_disc(img, 60, 60, 42, YELLOW)
    for _ in range(60):
        r, c = rng.integers(8, 112, size=2)
        img[r, c] = RED if (r + c) % 2 else PURPLE
    return img


def transparent_drawing() -> np.ndarray:
    """RGBA: a tall green bar is opaque; everything else is fully transparent
    but has loud colours hidden underneath."""
    img = np.zeros((90, 90, 4), dtype=np.uint8)
    for i in range(9):  # garbage under the transparent area
        img[:, i * 10 : (i + 1) * 10, :3] = [RED, SKY, BLACK, PURPLE, YELLOW, WHITE, RED, BLACK, SKY][i]
    img[15:75, 35:55, :3] = GREEN
    img[15:75, 35:55, 3] = 255
    return img


def grey_drawing() -> np.ndarray:
    img = np.full((80, 80), 255, dtype=np.uint8)
    img[15:65, 15:40] = 60
    img[15:65, 40:65] = 150
    return img


def noise(size: int = 40) -> np.ndarray:
    return np.random.default_rng(11).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def gradient() -> np.ndarray:
    ramp = np.linspace(0, 255, 120).astype(np.uint8)
    img = np.zeros((60, 120, 3), dtype=np.uint8)
    img[:, :, 0] = ramp
    img[:, :, 1] = ramp[::-1]
    img[:, :, 2] = 128
    return img


def tall_drawing() -> np.ndarray:
    img = canvas(200, 40)
    put_rect(img, 10, 12, 190, 28, GREEN)
    return img


def wide_drawing() -> np.ndarray:
    return np.ascontiguousarray(tall_drawing().transpose(1, 0, 2))


def edge_touching() -> np.ndarray:
    """A blob cut off by the top-left corner of the picture."""
    img = canvas(80, 80)
    put_disc(img, 10, 10, 30, PURPLE)
    return img


def coloured_paper() -> np.ndarray:
    img = canvas(100, 100, (200, 225, 245))
    put_disc(img, 40, 40, 22, RED)
    put_rect(img, 55, 55, 85, 85, GREEN)
    return img


def dark_paper() -> np.ndarray:
    img = canvas(100, 100, (25, 25, 30))
    put_disc(img, 50, 50, 30, WHITE)
    put_rect(img, 40, 40, 60, 60, YELLOW)
    return img


def many_squares(per_side: int = 7) -> np.ndarray:
    """per_side x per_side separate squares - more blobs than MAX_REGIONS."""
    cell, box = 16, 10
    size = per_side * cell + 8
    img = canvas(size, size)
    colors = (RED, SKY, GREEN, PURPLE, YELLOW, BLACK)
    for i in range(per_side):
        for j in range(per_side):
            top, left = 6 + i * cell, 6 + j * cell
            put_rect(img, top, left, top + box, left + box, colors[(i * per_side + j) % len(colors)])
    return img


def hairline() -> np.ndarray:
    """One pixel wide, 300 pixels long."""
    img = canvas(320, 60)
    put_rect(img, 10, 30, 310, 31, BLACK)
    return img


def blob_and_far_speck() -> np.ndarray:
    """A big blob and one tiny lonely mark far away from it."""
    img = canvas(200, 200)
    put_rect(img, 20, 20, 80, 80, SKY)
    put_rect(img, 190, 190, 193, 193, RED)  # 9 px, alone in the far corner
    return img


def outlined_figure(
    size: int = 200,
    wing: bool = True,
    eye: float = 0.055,
    ring: bool = True,
    body=GREEN,
    wing_color=RED,
    eye_color=WHITE,
    line=BLACK,
    paper=WHITE,
) -> np.ndarray:
    """A round body drawn with an outline, an eye on it and (optionally) a
    wing with its own outline that sticks out of the body's right side.

    Every measure is a share of ``size``, so the same drawing can be painted
    at any size:

        body      disc, radius 0.40 size, outline 0.035 size thick
        wing      disc, radius 0.20 size, same outline, half hidden by the body;
                  what shows is roughly a tenth of the drawing
        eye       disc of ``eye_color`` with radius ``eye`` (share of size),
                  with a ring 0.03 size thick around it when ``ring`` is True;
                  it sits well inside the body and touches no outline.
                  eye = 0.055 is 1.6 % of the drawing, eye = 0.11 about 6 %.
    """
    s = float(size)
    img = canvas(size, int(round(1.4 * size)), paper)
    stroke = 0.035 * s
    if wing:
        put_disc(img, 0.45 * s, 1.0 * s, 0.20 * s, line)
        put_disc(img, 0.45 * s, 1.0 * s, 0.20 * s - stroke, wing_color)
    put_disc(img, 0.5 * s, 0.55 * s, 0.40 * s, line)
    put_disc(img, 0.5 * s, 0.55 * s, 0.40 * s - stroke, body)
    if ring:
        put_disc(img, 0.40 * s, 0.42 * s, (eye + 0.03) * s, line)
    put_disc(img, 0.40 * s, 0.42 * s, eye * s, eye_color)
    return img


def figure_parts(result, body=GREEN, wing_color=RED, eye_color=WHITE, line=BLACK) -> dict:
    """The regions of an analysed ``outlined_figure``, sorted by which of the
    drawing's own colours each one is nearest to (largest first per group)."""
    wanted = {"body": body, "wing": wing_color, "eye": eye_color, "line": line}
    parts: dict = {name: [] for name in wanted}
    for region in result.regions:
        parts[min(wanted, key=lambda name: color_distance(region.color, wanted[name]))].append(region)
    return parts


def check_outlined_figure(result, wing: bool = True, **colours) -> None:
    """G7 for the main regions of an ``outlined_figure`` (pass the same colours
    the drawing was painted with): the body is FILL, the strokes are OUTLINE,
    the eye is DETAIL inside the body - whether or not a ring is drawn round
    it - and the outlined wing that sticks out is FILL."""
    parts = figure_parts(result, **colours)
    silhouette = result.silhouette_area_px
    assert parts["body"] and parts["line"] and parts["eye"], {k: len(v) for k, v in parts.items()}
    body = parts["body"][0]
    assert body.id == 1, "the body is the largest region"
    assert body.kind is RegionKind.FILL and body.inside is None
    strokes = [r for r in parts["line"] if r.area_px >= 0.01 * silhouette]
    assert strokes, "the outline strokes were lost"
    for stroke in strokes:
        assert stroke.kind is RegionKind.OUTLINE, f"line region {stroke.id} ({stroke.area_px} px) is {stroke.kind.value}"
    eye = parts["eye"][0]
    assert not eye.touches_background
    assert eye.area_px < 0.15 * silhouette
    assert eye.inside == body.id, f"the eye lies inside region {eye.inside}, expected the body (1)"
    assert eye.kind is RegionKind.DETAIL, f"the eye is {eye.kind.value}"
    if wing:
        assert parts["wing"], "the wing was lost"
        part = parts["wing"][0]
        assert part.inside is None, "the stroke around the wing touches the paper"
        assert part.area_px < 0.15 * silhouette  # small - and still not a DETAIL
        assert part.kind is RegionKind.FILL, f"the wing is {part.kind.value}"


def blob_and_bar(length: int, thickness: int, color=BLACK) -> np.ndarray:
    """A yellow blob and, standing apart from it, an upright bar of the given
    length and thickness (in picture pixels)."""
    img = canvas(140, 200)
    put_rect(img, 40, 20, 100, 80, YELLOW)
    top = 70 - length // 2
    put_rect(img, top, 140, top + length, 140 + thickness, color)
    return img


CATALOGUE = {
    "single_blob": single_blob,
    "two_separate_blobs": two_separate_blobs,
    "two_touching": two_touching,
    "face_with_eye": face_with_eye,
    "outlined_disc": outlined_disc,
    "blob_with_dot": blob_with_dot,
    "stripes": stripes,
    "antialiased": antialiased,
    "speckled": speckled,
    "transparent": transparent_drawing,
    "grey": grey_drawing,
    "noise": noise,
    "gradient": gradient,
    "tall": tall_drawing,
    "wide": wide_drawing,
    "edge_touching": edge_touching,
    "coloured_paper": coloured_paper,
    "dark_paper": dark_paper,
    "many_squares": many_squares,
    "hairline": hairline,
    "blob_and_far_speck": blob_and_far_speck,
    "ring_closed": lambda: square_ring(0),
    "ring_small_gap": lambda: square_ring(3),
    "ring_wide_gap": lambda: square_ring(60),
    "outlined_figure": outlined_figure,
    "belly_patch": lambda: outlined_figure(wing=False, eye=0.11),
    "blob_and_stroke": lambda: blob_and_bar(100, 3),
}


def drawing(name: str) -> np.ndarray:
    """A fresh copy of one of the standard drawings."""
    return CATALOGUE[name]()


@pytest.fixture(scope="module", autouse=True)
def _hypothesis_files_stay_in_tmp(tmp_path_factory):
    """Hypothesis keeps small cache files; send them to pytest's temp folder
    instead of a ``.hypothesis`` folder in whatever the current directory is."""
    from hypothesis import configuration

    configuration.set_hypothesis_home_dir(tmp_path_factory.getbasetemp() / "hypothesis-home")
    yield
    configuration.set_hypothesis_home_dir(None)


@pytest.fixture(scope="session")
def kit() -> SimpleNamespace:
    """All helpers of this file, as one object."""
    return SimpleNamespace(
        WHITE=WHITE,
        BLACK=BLACK,
        YELLOW=YELLOW,
        SKY=SKY,
        GREEN=GREEN,
        RED=RED,
        PURPLE=PURPLE,
        PALETTE=PALETTE,
        canvas=canvas,
        put_rect=put_rect,
        put_disc=put_disc,
        encode=encode,
        encode_image=encode_image,
        color_distance=color_distance,
        nearest=nearest,
        count_blobs=count_blobs,
        fill_ratio=fill_ratio,
        assert_identical=assert_identical,
        check_guarantees=check_guarantees,
        drawing=drawing,
        catalogue=tuple(CATALOGUE),
        single_blob=single_blob,
        two_separate_blobs=two_separate_blobs,
        two_touching=two_touching,
        face_with_eye=face_with_eye,
        outlined_disc=outlined_disc,
        blob_with_dot=blob_with_dot,
        square_ring=square_ring,
        stripes=stripes,
        many_squares=many_squares,
        outlined_figure=outlined_figure,
        figure_parts=figure_parts,
        check_outlined_figure=check_outlined_figure,
        blob_and_bar=blob_and_bar,
    )
