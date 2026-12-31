"""Shared helpers for the black-box tests of the ``sketch`` module.

Everything here is written from ``contracts/sketch.py`` only.  pytest runs with
``--import-mode=importlib``, so test files cannot import each other; the
helpers are handed out through the session-scoped ``kit`` fixture instead.

The helpers fall into three groups:

* drawing tools  - make small test pictures with numpy / Pillow
* measuring tools - an independent 8-neighbour flood fill, colour matching
* ``check_guarantees`` - one place that asserts every rule (G1-G7, G11 shape,
  the shape of the picture of G12, the built-in invariants) the contract
  promises for ANY result of ``analyze`` or ``analyze_layers``
* revision 3: ``check_picture`` (G12 fidelity, worked out from the original
  picture alone), ``edge_share`` (the one-third rule of G7), drawings with an
  opening in their outline (G13) and the pictures and arithmetic for stacks of
  drawings (``analyze_layers``)
* revision 3.1: ``picture_scale_for`` (the sum of rule G12 for the picture
  scale) and the arithmetic for items placed outside the canvas
  (``placed_box``, ``whole_box``, ``spread_box``)
"""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from contracts.sketch import (
    MAX_LAYERS,
    MAX_PICTURE_SCALE,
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
ORANGE = (250, 150, 40)  # with YELLOW and SKY: colours nobody would call dark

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


def blob_sizes(mask) -> list[int]:
    """Pixel counts of the 8-connected groups of True pixels (own flood fill)."""
    todo = {(int(r), int(c)) for r, c in np.argwhere(np.asarray(mask, dtype=bool))}
    sizes = []
    while todo:
        size = 1
        stack = [todo.pop()]
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    p = (r + dr, c + dc)
                    if p in todo:
                        todo.remove(p)
                        stack.append(p)
                        size += 1
        sizes.append(size)
    return sizes


def count_blobs(mask) -> int:
    """Number of 8-connected groups of True pixels."""
    return len(blob_sizes(mask))


def fill_ratio(result: SketchAnalysis) -> float:
    """Share of the silhouette's bounding box that is drawn (1.0 = solid box)."""
    c0, r0, c1, r1 = result.silhouette_bbox
    return result.silhouette_area_px / float((c1 - c0 + 1) * (r1 - r0 + 1))


def assert_identical(a: SketchAnalysis, b: SketchAnalysis, picture: bool = True) -> None:
    """G8 / A7: two analyses are the same in every field (``picture=False``
    leaves the player's picture out of the comparison)."""
    assert (a.width, a.height) == (b.width, b.height)
    assert np.array_equal(a.labels, b.labels)
    assert a.regions == b.regions
    assert a.background_color == b.background_color
    assert a.warnings == b.warnings
    assert a.layer_boxes == b.layer_boxes
    assert a.base_ids == b.base_ids
    if picture:
        assert (a.picture is None) == (b.picture is None)
        if a.picture is not None:
            assert a.picture.shape == b.picture.shape and np.array_equal(a.picture, b.picture)


def brightness(color) -> float:
    return 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]


def edge_share(labels, region_id: int) -> float:
    """G7, the one-third rule: of the pixel sides where the region meets
    something else, the share that meet another region (rather than paper or
    the picture border)."""
    padded = np.pad(np.asarray(labels).astype(np.int32), 1)
    mine = padded == region_id
    against_region = against_paper = 0
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        beside = np.roll(padded, step, axis=axis)
        border = mine & (beside != region_id)
        against_paper += int((border & (beside == 0)).sum())
        against_region += int((border & (beside != 0)).sum())
    total = against_region + against_paper
    return against_region / total if total else 0.0


def check_guarantees(result, options: SketchOptions | None = None, extras=None) -> None:
    """Assert everything the contract promises for ANY result of analyze() -
    or, when ``extras`` (the list of SketchLayer objects) is given, for any
    result of analyze_layers()."""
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
    # building it again runs every validator of the contract (derived numbers,
    # the shape of the picture, layer boxes inside the raster, base ids)
    SketchAnalysis(
        width=result.width,
        height=result.height,
        labels=lab,
        regions=result.regions,
        background_color=result.background_color,
        warnings=result.warnings,
        picture=result.picture,
        layer_boxes=result.layer_boxes,
        base_ids=result.base_ids,
    )

    # ---- G12: the shape of the player's picture -----------------------------
    if opts.keep_picture:
        pic = result.picture
        assert isinstance(pic, np.ndarray), "G12: keep_picture is on but there is no picture"
        assert pic.dtype == np.uint8 and pic.ndim == 3 and pic.shape[2] == 3, f"G12: picture {pic.dtype} {pic.shape}"
        scale = result.picture_scale
        assert scale in range(1, MAX_PICTURE_SCALE + 1), f"G12: picture scale {scale}"
        assert pic.shape == (result.height * scale, result.width * scale, 3), f"G12: picture shape {pic.shape}"
    else:
        assert result.picture is None and result.picture_scale is None, "G12: keep_picture is off"

    # ---- one drawing, or a stack of them (A2, A3) ----------------------------
    if extras is None:
        assert result.layer_boxes == () and result.base_ids == (), "a single drawing has no layer bookkeeping"
        assert all(r.layer == 0 for r in result.regions), "a single drawing is all layer 0"
        assert result.base_box == result.silhouette_bbox
    else:
        assert len(result.layer_boxes) == 1 + len(extras), f"A3: {len(result.layer_boxes)} layer boxes"
        assert len(extras) <= MAX_LAYERS
        assert all(0 <= r.layer <= len(extras) for r in result.regions), "A2: a layer that is no drawing of the stack"
        for position, extra in enumerate(extras, start=1):
            if extra.erase:
                assert all(r.layer != position for r in result.regions), f"A2: erase extra {position} has regions"
            if result.layer_boxes[position] is None:
                assert all(r.layer != position for r in result.regions), f"A3: extra {position} has regions but no box"
        speck = max(4.0, opts.min_region_fraction * result.silhouette_area_px)  # the smallest region G5 allows
        drawings = sum(1 for entry in result.layer_boxes if entry is not None)
        for position, box in enumerate(result.layer_boxes):
            for r in result.regions:
                # A2 + A3: a region lies within the box of the drawing it came
                # from (one pixel of slack).  Paper-coloured regions - enclosed
                # paper - are left out: the contract does not say whose they are.
                # And a leftover of another drawing that is too small to be a
                # region of its own (G5) may have been merged into this one: the
                # contract does not say what else should happen to it.  So a
                # piece outside the box is allowed as long as it is smaller than
                # one such leftover from each of the other drawings.
                if r.layer == position and color_distance(r.color, result.background_color) >= 30:
                    assert box is not None, f"A3: layer {position} has regions but no box"
                    if box[0] - 1 <= r.bbox[0] and box[1] - 1 <= r.bbox[1] and r.bbox[2] <= box[2] + 1 and r.bbox[3] <= box[3] + 1:
                        continue
                    stray = lab == r.id
                    stray[max(0, box[1] - 1) : box[3] + 2, max(0, box[0] - 1) : box[2] + 2] = False
                    sizes = blob_sizes(stray)
                    assert max(sizes) < speck * max(1, drawings - 1), (
                        f"A2/A3: region {r.id} {r.bbox} of drawing {position} has {max(sizes)} pixels in one piece "
                        f"outside that drawing's box {box}"
                    )
        assert len(result.base_ids) >= 1, "A4: the base drawing had at least one region"
        for rid in result.base_ids:  # A4: a successor is a region of the base drawing
            assert rid is None or result.region(rid).layer == 0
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
            assert r.inside is None, f"G7: OUTLINE region {r.id} has inside = {r.inside}"
            # a stroke that is not dark is an outline only when at least a third
            # of its edge lies against other regions.  "Dark" has no number in
            # the contract, so this is checked for clearly light colours only,
            # and with a little slack on the third.
            if brightness(r.color) >= 170:
                share = edge_share(lab, r.id)
                assert share >= 1 / 3 - 0.04, (
                    f"G7: light-coloured region {r.id} {r.color} is OUTLINE although only "
                    f"{share:.0%} of its edge lies against other regions"
                )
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
    "ring_wide_gap": lambda: square_ring(90),
    "outlined_figure": outlined_figure,
    "belly_patch": lambda: outlined_figure(wing=False, eye=0.11),
    "blob_and_stroke": lambda: blob_and_bar(100, 3),
}


def drawing(name: str) -> np.ndarray:
    """A fresh copy of one of the standard drawings."""
    return CATALOGUE[name]()


# --------------------------------------------------------------------------
# Revision 3: the player's picture (G12)
# --------------------------------------------------------------------------
def drawn_box(original, paper=None) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of everything drawn on a CRISP test picture,
    right and bottom exclusive.  Drawn = not transparent and not exactly the
    paper colour (the colour of the top-left pixel unless given)."""
    arr = np.asarray(original)
    if arr.ndim == 2:
        arr = np.dstack([arr, arr, arr])
    if arr.shape[2] == 4 and (arr[:, :, 3] < 255).any():
        ink = arr[:, :, 3] > 127
    else:
        paper = arr[0, 0, :3] if paper is None else paper
        ink = (arr[:, :, :3].astype(np.int32) != np.asarray(paper, dtype=np.int32)).any(axis=2)
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def raster_spot(result, box, x: float, y: float, raster_box=None) -> tuple[float, float]:
    """Where the spot (x, y) of the original picture lies on the region map,
    as (col, row).  ``box`` is the box of the drawing in the original (see
    ``drawn_box``); it is matched with the drawing's box on the raster."""
    c0, r0, c1, r1 = result.silhouette_bbox if raster_box is None else raster_box
    left, top, right, bottom = box
    return (
        c0 + (x - left) * (c1 - c0 + 1) / (right - left),
        r0 + (y - top) * (r1 - r0 + 1) / (bottom - top),
    )


def picture_scale_for(original_long: float, raster_long: int, slack: int = 2) -> int | None:
    """The picture scale rule G12 asks for - or None when that cannot be told
    from outside.

    The rule: with k = how many pixels of the original one working pixel
    covers, the scale is the smallest whole number from 1 to MAX_PICTURE_SCALE
    that is at least k (MAX_PICTURE_SCALE when k is larger); a k up to 0.05
    above a whole number may be treated as that whole number.

    From outside k is known only roughly: a drawing ``original_long`` pixels
    long shows on the region map as ``raster_long`` working pixels, but where
    exactly its two ends fall inside their pixels cannot be seen, so its true
    length there is ``raster_long`` give or take ``slack``.  The scale is
    returned only when every k in that range gives the same answer, with or
    without the 0.05 allowance - a case that sits clearly inside one band."""

    def needed(k: float) -> int:
        return int(min(MAX_PICTURE_SCALE, max(1, math.ceil(k - 1e-9))))

    least = needed(original_long / (raster_long + slack) - 0.05)
    most = needed(original_long / max(1, raster_long - slack))
    return least if least == most else None


def _one_colour_around(arr: np.ndarray, margin: int) -> np.ndarray:
    """True where every pixel within ``margin`` (a square window) has exactly
    the same value in every channel; never True closer than that to the border."""
    from numpy.lib.stride_tricks import sliding_window_view

    values = arr.reshape(arr.shape[0], arr.shape[1], -1).astype(np.int16)
    padded = np.pad(values, ((margin, margin), (margin, margin), (0, 0)), constant_values=-1)
    size = 2 * margin + 1
    low = sliding_window_view(padded, size, axis=0).min(axis=-1)
    high = sliding_window_view(padded, size, axis=0).max(axis=-1)
    low = sliding_window_view(low, size, axis=1).min(axis=-1)
    high = sliding_window_view(high, size, axis=1).max(axis=-1)
    return (low == high).all(axis=2)


def check_picture(result, original, paper=None, away: int = 4) -> int:
    """G12 fidelity, worked out from the ORIGINAL alone: wherever the original
    shows one flat colour, the picture shows that colour (each channel within
    3) - checked at every spot at least ``away`` working pixels from the edge
    of that colour (the contract promises it from two).  Transparent parts
    must show the paper colour.  Returns the number of spots compared."""
    pic = result.picture
    assert pic is not None, "G12: there is no picture"
    scale = result.picture_scale
    arr = np.asarray(original)
    if arr.ndim == 2:
        arr = np.dstack([arr, arr, arr])
    box = drawn_box(arr, paper)
    c0, r0, c1, r1 = result.silhouette_bbox
    per_pixel = (c1 - c0 + 1) / (box[2] - box[0])  # working pixels per original pixel
    margin = int(math.ceil(away / per_pixel)) + 1
    flat = _one_colour_around(arr, margin)
    if arr.shape[2] == 4:
        flat &= (arr[:, :, 3] == 0) | (arr[:, :, 3] == 255)
    step = max(1, int(round(0.7 / per_pixel)))
    ys, xs = np.nonzero(flat[::step, ::step])
    ys, xs = ys * step, xs * step
    cols = np.floor(c0 + (xs + 0.5 - box[0]) * (c1 - c0 + 1) / (box[2] - box[0])).astype(int)
    rows = np.floor(r0 + (ys + 0.5 - box[1]) * (r1 - r0 + 1) / (box[3] - box[1])).astype(int)
    keep = (cols >= 0) & (cols < result.width) & (rows >= 0) & (rows < result.height)
    ys, xs, cols, rows = ys[keep], xs[keep], cols[keep], rows[keep]
    want = arr[ys, xs, :3].astype(np.int32)
    if arr.shape[2] == 4:
        want[arr[ys, xs, 3] == 0] = result.background_color
    for offset in (0, scale - 1):  # the first and the last picture pixel of each working pixel
        got = pic[rows * scale + offset, cols * scale + offset].astype(np.int32)
        off = np.abs(got - want).max(axis=1) if len(want) else np.zeros(0)
        if len(off) and off.max() > 3:
            worst = int(off.argmax())
            raise AssertionError(
                f"G12: the original shows {tuple(want[worst])} around (x={xs[worst]}, y={ys[worst]}), "
                f"the picture shows {tuple(got[worst])} at working pixel (col={cols[worst]}, row={rows[worst]})"
            )
    return int(len(want))


# --------------------------------------------------------------------------
# Revision 3: outlines with an opening (G13)
# --------------------------------------------------------------------------
def ring_with_gap(gap_share: float, line_color=BLACK, size: int = 200, line: int = 8, paper=WHITE):
    """A ring whose right side has an opening.  Returns the picture and the
    facts about it: ``inner`` = the diameter D of the area inside the ring,
    ``gap`` = the width g of the opening (``gap_share`` x D, 0 = closed),
    ``line`` = the thickness of the stroke, ``centre`` (x, y) and ``opening``
    = the spot (x, y) in the middle of the opening, where the stroke would run
    if the ring were closed."""
    img = canvas(size, size, paper)
    centre, outer = size / 2, size * 0.4
    put_disc(img, centre, centre, outer, line_color)
    put_disc(img, centre, centre, outer - line, paper)
    inner = 2 * (outer - line)
    gap = int(round(gap_share * inner))
    if gap:
        top = int(round(centre - gap / 2))
        img[top : top + gap, int(centre) :] = paper
    facts = SimpleNamespace(
        inner=inner, gap=gap, line=line, centre=(centre, centre), opening=(centre + outer - line / 2, centre)
    )
    return img, facts


def box_with_gap(gap_share: float, size: int = 120, line: int = 8):
    """The same for a square outline (see ``square_ring``): D = size - 2 line."""
    inner = size - 2 * line
    gap = int(round(gap_share * inner))
    img = square_ring(gap, size, line)
    mid = 20 + size / 2
    facts = SimpleNamespace(inner=inner, gap=gap, line=line, centre=(mid, mid), opening=(20 + size - line / 2, mid))
    return img, facts


def _label(result, col: float, row: float) -> int:
    """The id at a (fractional) spot of the region map; 0 = paper, also for
    spots that lie outside the map."""
    c, r = int(math.floor(col)), int(math.floor(row))
    if not (0 <= c < result.width and 0 <= r < result.height):
        return 0
    return int(result.labels[r, c])


def label_at(result, box, spot) -> int:
    """The region id at a spot (x, y) of the original picture."""
    return _label(result, *raster_spot(result, box, spot[0], spot[1]))


# --------------------------------------------------------------------------
# Revision 3: stacks of drawings (analyze_layers)
# --------------------------------------------------------------------------
BODY_BOX = (60, 40, 140, 160)  # left, top, right, bottom of the body on its 200 x 200 canvas


def body_picture(color=GREEN, paper=WHITE, size=(200, 200), box=BODY_BOX) -> np.ndarray:
    """The standard base drawing: one upright rectangle."""
    img = canvas(size[0], size[1], paper)
    put_rect(img, box[1], box[0], box[3], box[2], color)
    return img


def item_picture(box, color=RED, paper=WHITE, size=(200, 200)) -> np.ndarray:
    """An item: one rectangle ``box`` = (left, top, right, bottom) on a page
    of ``size`` = (height, width)."""
    img = canvas(size[0], size[1], paper)
    put_rect(img, box[1], box[0], box[3], box[2], color)
    return img


def placed(point, frame, canvas_size, layer) -> tuple[float, float]:
    """Where a spot (u, v) of an extra drawing ends up on the base's canvas,
    following the four steps of the SketchLayer docstring.  ``frame`` is the
    extra picture's (width, height), ``canvas_size`` the base's (W, H)."""
    u, v = point
    frame_w, frame_h = frame
    width, height = canvas_size
    if layer.flip:
        u = frame_w - u
    factor = layer.scale * height / frame_h
    dx, dy = (u - frame_w / 2) * factor, (v - frame_h / 2) * factor
    turn = math.radians(layer.rotate_deg)  # clockwise on the screen (rows grow downwards)
    return (
        layer.x * width + dx * math.cos(turn) - dy * math.sin(turn),
        layer.y * height + dx * math.sin(turn) + dy * math.cos(turn),
    )


def placed_box(box, frame, canvas_size, layer) -> tuple[float, float, float, float]:
    """(left, top, right, bottom), on the base's canvas, of the rectangle
    ``box`` of an extra's page once the layer has placed it: the box around its
    four corners (see ``placed``)."""
    left, top, right, bottom = box
    spots = [placed(corner, frame, canvas_size, layer) for corner in ((left, top), (right, top), (right, bottom), (left, bottom))]
    xs, ys = [x for x, _ in spots], [y for _, y in spots]
    return min(xs), min(ys), max(xs), max(ys)


def whole_box(*boxes) -> tuple[float, float, float, float]:
    """The box around several boxes, each (left, top, right, bottom)."""
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def outside_canvas(box, canvas_size) -> bool:
    """Does the box (left, top, right, bottom, in canvas pixels) lie wholly
    beside, above or below the canvas?"""
    width, height = canvas_size
    return box[2] <= 0 or box[0] >= width or box[3] <= 0 or box[1] >= height


def spread_box(result, whole, box) -> tuple[float, float, float, float]:
    """Where the box ``box`` of the base's canvas must lie on the region map
    of a stack whose drawings TOGETHER fill the box ``whole`` of that canvas
    (both left, top, right, bottom in canvas pixels; ``whole`` may reach far
    outside the canvas).  Everything drawn is matched with ``silhouette_bbox``,
    so the answer is good to a pixel however far apart the drawings lie.
    Returns (col_min, row_min, col_max, row_max) as fractions, right and bottom
    exclusive."""
    c0, r0 = raster_spot(result, whole, box[0], box[1])
    c1, r1 = raster_spot(result, whole, box[2], box[3])
    return c0, r0, c1, r1


def stack_spot(result, base_box, x: float, y: float) -> tuple[float, float]:
    """(col, row) on the region map of a stack for the spot (x, y) of the base's
    canvas.  Uses ``layer_boxes[0]`` - the box of everything the base drew."""
    assert result.layer_boxes and result.layer_boxes[0] is not None, "A3: the base drawing has no box"
    return raster_spot(result, base_box, x, y, raster_box=result.layer_boxes[0])


def stack_scale(result, base_box) -> float:
    """Working pixels per canvas pixel in a stack."""
    c0, r0, c1, r1 = result.layer_boxes[0]
    return ((c1 - c0 + 1) / (base_box[2] - base_box[0]) + (r1 - r0 + 1) / (base_box[3] - base_box[1])) / 2


def layer_mask(result, layer: int) -> np.ndarray:
    """The pixels of all regions that came from drawing ``layer``."""
    ids = [r.id for r in result.regions if r.layer == layer]
    return np.isin(result.labels, ids)


def mask_box(mask):
    """(col_min, row_min, col_max, row_max) of a mask, or None when empty."""
    if not mask.any():
        return None
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def mask_centre(mask) -> tuple[float, float]:
    rows, cols = np.nonzero(mask)
    return float(cols.mean()), float(rows.mean())


def region_at(result, base_box, x: float, y: float):
    """The region at the spot (x, y) of the base's canvas, or None for paper."""
    rid = _label(result, *stack_spot(result, base_box, x, y))
    return None if rid == 0 else result.region(rid)


def layer_at(result, base_box, x: float, y: float):
    """Which drawing shows at the spot (x, y) of the base's canvas: its layer
    number, or None for paper."""
    region = region_at(result, base_box, x, y)
    return None if region is None else region.layer


def picture_at(result, base_box, x: float, y: float) -> tuple[int, int, int]:
    """The colour the kept picture shows at the spot (x, y) of the base's canvas."""
    assert result.picture is not None, "G12: there is no picture"
    col, row = stack_spot(result, base_box, x, y)
    assert 0 <= col < result.width and 0 <= row < result.height, f"the spot ({x}, {y}) is not on the region map"
    scale = result.picture_scale
    pixel = result.picture[int(row) * scale + scale // 2, int(col) * scale + scale // 2]
    return int(pixel[0]), int(pixel[1]), int(pixel[2])


def same_colour(found, wanted, within: int = 3) -> bool:
    """Every channel within ``within`` (the tolerance of G12)."""
    return all(abs(int(a) - int(b)) <= within for a, b in zip(found, wanted))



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
        ORANGE=ORANGE,
        brightness=brightness,
        edge_share=edge_share,
        drawn_box=drawn_box,
        raster_spot=raster_spot,
        check_picture=check_picture,
        ring_with_gap=ring_with_gap,
        box_with_gap=box_with_gap,
        label_at=label_at,
        BODY_BOX=BODY_BOX,
        body_picture=body_picture,
        item_picture=item_picture,
        placed=placed,
        stack_spot=stack_spot,
        stack_scale=stack_scale,
        layer_mask=layer_mask,
        mask_box=mask_box,
        mask_centre=mask_centre,
        layer_at=layer_at,
        region_at=region_at,
        picture_at=picture_at,
        same_colour=same_colour,
        picture_scale_for=picture_scale_for,
        placed_box=placed_box,
        whole_box=whole_box,
        outside_canvas=outside_canvas,
        spread_box=spread_box,
    )
