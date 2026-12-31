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
* revision 3.1, rule A8 (a piece keeps its detail while it wears items): the
  limit of a stack's raster (``stack_limit``), whether a stack clearly fits it
  at the base's own resolution (``stack_need``, ``stack_fits``), the rule
  itself (``check_a8``), the picture scale of a stack (``check_stack_scale``)
  and a wording-free way to tell which warnings are new (``said_beyond``);
  an item put exactly where a test wants it (``block_at``) and A4 for a piece
  that nothing covers (``check_regions_kept``)
* revision 3.1, rule A9 (paper between pictures stays paper): pictures that
  only TOGETHER surround an area of paper (``bracket_picture``,
  ``bracket_scene``, ``paper_between``), the rule itself for such a stack
  (``check_paper_between``), "every region lies inside the box of its own
  picture" (``check_regions_in_their_boxes``), how much a flat-coloured
  picture draws (``drawn_facts``, ``drawn_in_stack``) and the module's words
  for "an opening was treated as closed" (``opening_words``)
* revision 3.1, rule A10 (the piece keeps its regions): the rule itself for a
  stack against the piece read alone (``check_piece_kept``), a large item
  behind any piece (``cape_behind``), a piece with small parts
  (``small_parts_piece``), blocks with many dots for the limit of MAX_REGIONS
  (``dotted_block``) and a picture on a see-through sheet (``see_through``).
  ``check_guarantees`` holds the regions of the base of a stack to G5 and G7
  in the form A10 gives them, and a stack to "no warning sentence twice" (A9)
"""

from __future__ import annotations

import io
import math
import re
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
    STACK_GROW,
    RegionKind,
    SketchAnalysis,
    SketchLayer,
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
    """Pixel counts of the 8-connected groups of True pixels, in no particular
    order.  Its own labelling, independent of the module's: every row is cut
    into its runs of True pixels, and a run is joined with each run of the row
    above that it touches - straight or diagonally.  (It gives the same
    counts as a pixel-by-pixel flood fill and is many times faster on the
    solid shapes of these tests.)"""
    grid = np.asarray(mask, dtype=bool)
    if grid.ndim != 2 or not grid.any():
        return []
    padded = np.zeros((grid.shape[0], grid.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = grid
    change = np.diff(padded, axis=1)
    rows, starts = (found.tolist() for found in np.nonzero(change == 1))
    ends = np.nonzero(change == -1)[1].tolist()  # one past the last pixel of each run, in the order of the starts
    parent = list(range(len(rows)))
    size = [end - start for start, end in zip(starts, ends)]

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above, above_row, at = [], -2, 0
    while at < len(rows):
        row, here = rows[at], []
        while at < len(rows) and rows[at] == row:
            here.append(at)
            at += 1
        if above_row == row - 1:
            first = 0
            for run in here:
                while first < len(above) and ends[above[first]] < starts[run]:
                    first += 1  # that run of the row above ends before this one begins, even diagonally
                other = first
                while other < len(above) and starts[above[other]] <= ends[run]:
                    a, b = root(above[other]), root(run)
                    if a != b:
                        parent[b] = a
                        size[a] += size[b]
                    other += 1
        above, above_row = here, row
    return [size[i] for i in range(len(parent)) if parent[i] == i]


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
    result of analyze_layers().

    Revision 3.1, rule A8: for a stack WITH extras G1 becomes "no longer than
    ``min(MAX_RASTER, STACK_GROW * work_size)``" and G2's "fills the raster"
    does not apply (it speaks of a single drawing); the background margin
    stays.  With no extras (A1) the result is that of ``analyze`` and G1 and G2
    hold as they stand.

    Revision 3.1, rule A9: every region lies inside the box of its own picture
    (``layer_boxes[k]`` contains every pixel of every region with layer k) -
    the regions of the paper's colour too, which before A9 nothing spoke of:
    paper is enclosed by ONE picture and belongs to it.  And no warning
    sentence is repeated in a stack.

    Revision 3.1, rule A10: an item must not change how the piece itself is
    read, so for the regions of the BASE of a stack the smallest size (G5) is
    counted against the base alone and their kind (G7) is judged within the
    base alone.  The base read alone is not known here, so the regions of the
    base are held only to what follows from that whatever the base is (see
    the notes at G5 and G7 below); ``check_piece_kept`` holds a stack against
    the base read alone.  Regions of extras are measured against the whole
    stack, as before."""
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
                # A2 + A3 + A9: a region lies within the box of the drawing it
                # came from - every pixel of it, and whatever its colour (paper
                # that a picture encloses belongs to that picture, and paper
                # between two pictures is no region at all).
                # One allowance is left from before A9: a leftover of another
                # drawing that is too small to be a region of its own (G5) may
                # have been merged into this one - the contract does not say
                # what else should happen to it.  So a piece outside the box is
                # allowed as long as it is smaller than one such leftover from
                # each of the other drawings.
                if r.layer == position:
                    assert box is not None, f"A3: layer {position} has regions but no box"
                    if box[0] <= r.bbox[0] and box[1] <= r.bbox[1] and r.bbox[2] <= box[2] and r.bbox[3] <= box[3]:
                        continue
                    stray = lab == r.id
                    stray[box[1] : box[3] + 1, box[0] : box[2] + 1] = False
                    sizes = blob_sizes(stray)
                    assert max(sizes) < speck * max(1, drawings - 1), (
                        f"A2/A3/A9: region {r.id} {r.bbox} of drawing {position} has {max(sizes)} pixels in one piece "
                        f"outside that drawing's box {box}"
                    )
        assert len(result.base_ids) >= 1, "A4: the base drawing had at least one region"
        for rid in result.base_ids:  # A4: a successor is a region of the base drawing
            assert rid is None or result.region(rid).layer == 0
    assert isinstance(result.warnings, tuple)
    assert all(isinstance(w, str) for w in result.warnings)
    if extras:  # A9: a stack whose pictures give the same warning carries it once
        twice = sorted({w for w in result.warnings if result.warnings.count(w) > 1})
        assert not twice, f"A9: a warning sentence is repeated in a stack: {twice}"
    bg = result.background_color
    assert isinstance(bg, tuple) and len(bg) == 3
    assert all(isinstance(ch, int) and 0 <= ch <= 255 for ch in bg)

    # ---- G1 and G2 - for a stack in the form rule A8 gives them ---------------
    c0, r0, c1, r1 = result.silhouette_bbox
    longer = max(c1 - c0 + 1, r1 - r0 + 1)
    if extras:
        limit = stack_limit(opts)
        assert max(result.width, result.height) <= limit, (
            f"A8: the raster of a stack is {result.width} x {result.height}, the limit is {limit} "
            f"(work_size {opts.work_size})"
        )
    else:
        assert max(result.width, result.height) <= opts.work_size, "G1"
        assert longer >= opts.work_size - 6, f"G2: drawing spans {longer} px of work_size {opts.work_size}"
    assert not lab[0, :].any() and not lab[-1, :].any(), "G2 / A8: drawing on outermost row"
    assert not lab[:, 0].any() and not lab[:, -1].any(), "G2 / A8: drawing on outermost column"

    # ---- G3 ----------------------------------------------------------------
    areas = [r.area_px for r in result.regions]
    assert areas == sorted(areas, reverse=True), f"G3: areas {areas}"

    # ---- G4 ----------------------------------------------------------------
    for r in result.regions:
        blobs = count_blobs(lab == r.id)
        assert blobs == 1, f"G4: region {r.id} is {blobs} separate blobs"

    # ---- G5 ----------------------------------------------------------------
    # Rule A10: for the regions of the base of a stack the smallest size is
    # counted against the base ALONE.  How much the base draws on its own is
    # not known here, but it is never less than what is left of the base in the
    # stack (covering and rubbing out only take away, A9), and a stack that was
    # scaled down counts against the whole stack, which is larger still - so
    # "what is left of the base" is a yardstick that never asks too much.
    silhouette = result.silhouette_area_px
    stacked = bool(extras)
    base_left = sum(r.area_px for r in result.regions if r.layer == 0)
    if n > 1:
        floor = max(4.0, opts.min_region_fraction * silhouette)
        base_floor = max(4.0, opts.min_region_fraction * base_left)
        for r in result.regions:
            least = base_floor if stacked and r.layer == 0 else floor
            assert r.area_px >= least - 1e-9, f"G5: region {r.id} (drawing {r.layer}) has {r.area_px} px, the smallest allowed is {least}"

    # ---- G6 ----------------------------------------------------------------
    fills = [r for r in result.regions if r.kind is RegionKind.FILL]
    assert fills, "G6: no FILL region"

    # ---- G7 (the part that is exact) -----------------------------------------
    # OUTLINE first, then DETAIL = "not an outline, ``inside`` is set, less than
    # 15 % of the drawing", everything else FILL.  ``inside`` itself is checked
    # against the label map by the contract's own validator (rebuilt above).
    #
    # Rule A10: the kind of a region of the BASE of a stack is judged within
    # the base alone - "a region of another picture lying next to them changes
    # neither" - while ``inside`` and the size of the drawing are those of the
    # stack.  So for the regions of the base only this much is held here:
    #   * when every extra lies behind the base (nothing covers or rubs it) the
    #     base is in the stack as it is on its own: its light-coloured outlines
    #     still lie against other regions, its DETAIL regions are still inside
    #     one, and a region inside another region OF THE BASE is DETAIL, not
    #     FILL, when it is clearly less than 15 % of the base;
    #   * with an item on top or a rubber, what is left of a region may look
    #     different from the region that was judged: nothing of this is held,
    #     except that a DETAIL region is under 15 % of the stack as well (the
    #     stack is at least as large as the base unless something was rubbed).
    behind_only = stacked and all(extra.under for extra in extras)
    rubbed = stacked and any(extra.erase for extra in extras)
    outline_of_an_extra = any(r.kind is RegionKind.OUTLINE and r.layer != 0 for r in result.regions)
    for r in result.regions:
        assert isinstance(r.kind, RegionKind)
        of_base = stacked and r.layer == 0
        if r.kind is RegionKind.OUTLINE:
            assert r.inside is None, f"G7: OUTLINE region {r.id} has inside = {r.inside}"
            # a stroke that is not dark is an outline only when at least a third
            # of its edge lies against other regions.  "Dark" has no number in
            # the contract, so this is checked for clearly light colours only,
            # and with a little slack on the third.
            if brightness(r.color) >= 170 and (behind_only or not of_base):
                share = edge_share(lab, r.id)
                assert share >= 1 / 3 - 0.04, (
                    f"G7: light-coloured region {r.id} {r.color} is OUTLINE although only "
                    f"{share:.0%} of its edge lies against other regions"
                )
        elif r.kind is RegionKind.DETAIL:
            if behind_only or not of_base:
                assert r.inside is not None, f"G7: DETAIL region {r.id} is not inside another region"
            if not (of_base and rubbed):
                assert r.area_px <= 0.15 * silhouette + 1e-9, f"G7: DETAIL region {r.id} covers 15 % or more"
        elif of_base:
            inside_the_base = r.inside is not None and result.region(r.inside).layer == 0
            if behind_only and inside_the_base and not outline_of_an_extra:
                assert r.area_px >= 0.13 * base_left, (
                    f"G7 / A10: region {r.id} of the base lies inside region {r.inside} of the base and covers "
                    f"{r.area_px / base_left:.1%} of the base, so it is DETAIL, not FILL"
                )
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


# --------------------------------------------------------------------------
# Revision 3.1: a piece keeps its detail while it wears items (rule A8)
# --------------------------------------------------------------------------
def stack_limit(options: SketchOptions | None = None) -> int:
    """Rule A8: the longest side the raster of a stack may have - the limit
    that replaces G1 for a stack."""
    opts = SketchOptions() if options is None else options
    return min(MAX_RASTER, STACK_GROW * opts.work_size)


def stack_need(alone, base_box, whole) -> tuple[float, float]:
    """Rule A8: how many working pixels the longer side of everything drawn
    takes AT THE BASE'S OWN RESOLUTION, as (at least, at most).

    ``alone`` is ``analyze(base, options)``; ``base_box`` is the box of what
    the base picture shows and ``whole`` the box of everything drawn in the
    stack, both (left, top, right, bottom) in pixels of the base picture (the
    canvas; ``whole`` may reach outside it).  The base's own resolution is read
    off ``alone``: the drawing, ``base_box`` long in the picture, is
    ``silhouette_bbox`` long on the region map - give or take a pixel and a
    half, because where exactly its two ends fall inside their pixels cannot
    be seen from outside."""
    c0, r0, c1, r1 = alone.silhouette_bbox
    wide, high = base_box[2] - base_box[0], base_box[3] - base_box[1]
    on_map, drawn = (c1 - c0 + 1, wide) if wide >= high else (r1 - r0 + 1, high)
    longest = max(whole[2] - whole[0], whole[3] - whole[1])
    return longest * max(0.5, on_map - 1.5) / drawn, longest * (on_map + 1.5) / drawn


def stack_fits(alone, base_box, whole, options: SketchOptions | None = None) -> bool | None:
    """Rule A8: does everything drawn, at the base's own resolution, fit the
    limit?  True or False only when it is CLEARLY so - a tenth of the limit
    and a margin to spare; None close to the limit, where the tests assert
    nothing (the contract does not say how wide the margin is, and the base's
    own resolution is known from outside only roughly)."""
    least, most = stack_need(alone, base_box, whole)
    limit = stack_limit(options)
    if most + 6 <= 0.9 * limit:
        return True
    if least + 2 >= 1.1 * limit:
        return False
    return None


def check_a8(result, alone, base_box, whole, options: SketchOptions | None = None) -> bool | None:
    """Rule A8 for one stack.  Returns ``stack_fits`` (True / False / None), so
    that the caller can check the warning that goes with it.

    * always: the raster is no longer than the limit and its outermost rows
      and columns are paper;
    * when everything clearly fits at the base's own resolution: the base's
      box ``layer_boxes[0]`` is as wide and as high - each within 2 working
      pixels - as ``silhouette_bbox`` of ``alone``;
    * when it clearly does not fit: the longer side of the raster is within 6
      pixels of the limit, and the stack was scaled down "just enough": what
      is drawn spans that raster but for a margin (a margin of up to four
      pixels on either side is accepted - the contract gives no number).

    Rule A10 settles what G5 means on either side, and it is held here too:
    when the stack clearly fits, no region of the base is smaller than G5
    allows for the base ALONE and no region of an item smaller than it allows
    for the whole stack; when it clearly does not fit, every region is held
    against the whole stack.

    Not for stacks with a rubber: the contract does not say whether a rubber,
    or what it rubbed out, counts as "everything drawn"."""
    limit = stack_limit(options)
    longer = max(result.width, result.height)
    assert longer <= limit, f"A8: the raster of the stack is {result.width} x {result.height}, the limit is {limit}"
    lab = result.labels
    assert not lab[0, :].any() and not lab[-1, :].any(), "A8: drawing on the outermost row of the raster"
    assert not lab[:, 0].any() and not lab[:, -1].any(), "A8: drawing on the outermost column of the raster"
    box = result.layer_boxes[0] if result.layer_boxes else None
    assert box is not None, "A3: the base drawing has no box"
    wide, high = box[2] - box[0] + 1, box[3] - box[1] + 1
    c0, r0, c1, r1 = alone.silhouette_bbox
    own_wide, own_high = c1 - c0 + 1, r1 - r0 + 1
    fits = stack_fits(alone, base_box, whole, options)
    if fits is True:
        assert abs(wide - own_wide) <= 2 and abs(high - own_high) <= 2, (
            f"A8: on its own the piece is {own_wide} x {own_high} working pixels, in this stack - which fits the "
            f"limit of {limit} at that resolution - it is {wide} x {high}"
        )
    elif fits is False:
        assert longer >= limit - 6, (
            f"A8: the stack does not fit the limit of {limit} at the base's own resolution, yet the longer side "
            f"of its raster is {longer}"
        )
        s0, t0, s1, t1 = result.silhouette_bbox
        spans = max(s1 - s0 + 1, t1 - t0 + 1)
        assert spans >= limit - 14, (
            f"A8: the stack was scaled down more than 'just enough to fit': what is drawn spans {spans} of the "
            f"{limit} working pixels allowed"
        )
    if fits is not None and len(result.regions) > 1:
        fraction = (SketchOptions() if options is None else options).min_region_fraction
        of_stack = max(4.0, fraction * result.silhouette_area_px)
        of_base = max(4.0, fraction * alone.silhouette_area_px) if fits else of_stack
        for r in result.regions:
            least = of_base if r.layer == 0 else of_stack
            assert r.area_px >= least - 1e-9, (
                f"G5 / A10: region {r.id} (drawing {r.layer}) has {r.area_px} px; in a stack that "
                f"{'fits' if fits else 'was scaled down'} the smallest allowed is {least:.1f}"
            )
    return fits


def check_stack_scale(result, base_box) -> int | None:
    """G12 in a stack: the reduction k is counted in the BASE picture's pixels
    - how many pixels of the base picture one working pixel covers.  The base's
    drawing, ``base_box`` in its picture, lies in ``layer_boxes[0]`` on the
    region map, which gives k (see ``picture_scale_for``).  Asserts the picture
    scale when it can be told from outside and returns it (None when not).

    Not for stacks with a rubber or with an item that reaches the raster's
    edge on the base's far side (``layer_boxes`` is "cut to the raster")."""
    box = result.layer_boxes[0] if result.layer_boxes else None
    assert box is not None, "A3: the base drawing has no box"
    wide, high = base_box[2] - base_box[0], base_box[3] - base_box[1]
    on_map, drawn = (box[2] - box[0] + 1, wide) if wide >= high else (box[3] - box[1] + 1, high)
    expected = picture_scale_for(drawn, on_map)
    if expected is not None and result.picture is not None:
        assert result.picture_scale == expected, (
            f"G12 in a stack: the base's drawing, {drawn} pixels long in its picture, is {on_map} working pixels long "
            f"(reduced {drawn / on_map:.2f} times), yet the picture has {result.picture_scale} pixels per working pixel"
        )
    return expected


def plain_warning(text: str) -> str:
    """A warning with its numbers taken out, so that two warnings that say the
    same thing about two different stacks read the same."""
    return re.sub(r"\d+(?:[.,]\d+)*", "#", text)


def said_beyond(result, *others) -> list[str]:
    """The warnings of ``result`` that none of ``others`` has - numbers aside.
    Each of ``others`` is an analysis or a collection of warning texts.  This
    is how the tests find the warning of rule A8 ("the piece is read coarser")
    without knowing its wording: it is what a stack that does not fit says
    and the same pictures in a stack that fits do not."""
    known: set[str] = set()
    for other in others:
        texts = other.warnings if isinstance(other, SketchAnalysis) else other
        known.update(plain_warning(text) for text in texts)
    return [text for text in result.warnings if plain_warning(text) not in known]


def boxes_overlap(a, b) -> bool:
    """Do two boxes (left, top, right, bottom) share any area?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def block_at(target, color=None, canvas=(200, 200), scale: float = 1.0, page: float = 1.0, **flags):
    """An item that ends up in the box ``target`` (left, top, right, bottom in
    canvas pixels - on the canvas, across its edge or outside it): a block in
    the middle of its own page, put down where it has to go.  The page is
    ``page`` times as large as the canvas and the layer resizes it by
    ``scale``.  Returns the layer and the box the block really ends up in
    (``target`` itself unless the layer also turns or mirrors it)."""
    width, height = canvas
    frame = (int(round(width * page)), int(round(height * page)))
    factor = scale * height / frame[1]  # canvas pixels per pixel of the item's page
    wide, high = (target[2] - target[0]) / factor, (target[3] - target[1]) / factor
    assert wide == int(wide) and high == int(high), "the test's own arithmetic: a whole number of page pixels"
    left, top = (frame[0] - int(wide)) // 2, (frame[1] - int(high)) // 2
    box = (left, top, left + int(wide), top + int(high))
    assert left >= 1 and top >= 1 and box[2] < frame[0] and box[3] < frame[1], "the test's own arithmetic: the block fits its page"
    layer = SketchLayer(
        source=item_picture(box, RED if color is None else color, size=(frame[1], frame[0])),
        x=(target[0] - (left - frame[0] / 2) * factor) / width,
        y=(target[1] - (top - frame[1] / 2) * factor) / height,
        scale=scale,
        **flags,
    )
    there = placed_box(box, frame, canvas, layer)
    if not layer.rotate_deg and not layer.flip:
        assert max(abs(a - b) for a, b in zip(there, target)) < 1e-6, "the test's own arithmetic"
    return layer, there


def check_regions_kept(alone, result, base_box, *item_boxes, share: float = 0.05) -> int:
    """A4 for a stack in which nothing covers the base: every region of the
    base read alone has its own successor, of the same colour and the same
    kind (G7) - and, unless an item touches it or comes near it, of the same
    share of the base drawing.  Returns how many shares were compared.

    Two allowances, both from the contract's own words: a region inside
    another one is DETAIL only below 15 % of THE DRAWING, which is now the
    whole stack, so the kind is not compared for a region close to that mark;
    and for a thin region one pixel more or less along its edge is more than
    "a few per cent", so its share gets that much more room (and its colour,
    which is mixed with its neighbours' along that edge, twice the room)."""
    assert len(result.base_ids) == len(alone.regions), "A4: one entry per region of the base read alone"
    assert None not in result.base_ids, f"A4: a region of the base lost its successor: {result.base_ids}"
    assert len(set(result.base_ids)) == len(result.base_ids), f"A4: two regions share one successor: {result.base_ids}"
    base_area = sum(r.area_px for r in result.regions if r.layer == 0)
    c0, r0, c1, r1 = alone.silhouette_bbox
    per_col = (base_box[2] - base_box[0]) / (c1 - c0 + 1)  # canvas pixels per working pixel
    per_row = (base_box[3] - base_box[1]) / (r1 - r0 + 1)
    near = 0.05 * max(base_box[2] - base_box[0], base_box[3] - base_box[1])
    compared = 0
    for old in alone.regions:
        new = result.region(result.base_ids[old.id - 1])
        assert new.layer == 0, f"A4: the successor of region {old.id} is not a region of the base"
        edge = (old.bbox[2] - old.bbox[0] + 1) + (old.bbox[3] - old.bbox[1] + 1)
        thin = old.area_px < 20 * edge  # much of it is edge: its colour and its share move with one pixel more or less
        assert color_distance(new.color, old.color) < (40 if thin else 20), f"A4: region {old.id} {old.color} became {new.color}"
        before, after = old.area_px / alone.silhouette_area_px, new.area_px / result.silhouette_area_px
        close_to_the_mark = (old.inside is not None or new.inside is not None) and not (
            max(before, after) < 0.14 or min(before, after) > 0.16
        )
        if not close_to_the_mark:
            assert new.kind is old.kind, f"A8 / G7: region {old.id} was {old.kind.value} on its own and is {new.kind.value} in the stack"
        on_canvas = (
            base_box[0] + (old.bbox[0] - c0) * per_col - near,
            base_box[1] + (old.bbox[1] - r0) * per_row - near,
            base_box[0] + (old.bbox[2] + 1 - c0) * per_col + near,
            base_box[1] + (old.bbox[3] + 1 - r0) * per_row + near,
        )
        if any(boxes_overlap(on_canvas, item) for item in item_boxes):
            continue  # an item touches it or comes near: A4 promises the share only for the others
        room = share + edge / old.area_px if thin else share
        assert new.area_px / base_area == pytest.approx(before, rel=room), (
            f"A4: region {old.id} had {before:.1%} of the base drawing on its own and has {new.area_px / base_area:.1%} in the stack"
        )
        compared += 1
    return compared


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



# --------------------------------------------------------------------------
# Revision 3.1: paper between pictures stays paper (rule A9)
# --------------------------------------------------------------------------
def bracket_picture(box, thick: int = 15, opens: str = "left", color=RED, paper=WHITE, size=(200, 200)) -> np.ndarray:
    """A bracket that fills ``box`` = (left, top, right, bottom) of a page of
    ``size`` = (height, width): a bar with an arm at each end, all ``thick``
    pixels thick, open to the ``opens`` side - "left" gives a "]", "right" a
    "[", "up" a cup and "down" a table."""
    left, top, right, bottom = box
    img = canvas(size[0], size[1], paper)
    put_rect(img, top, left, bottom, right, color)
    hollow = {
        "left": (left, top + thick, right - thick, bottom - thick),
        "right": (left + thick, top + thick, right, bottom - thick),
        "up": (left + thick, top, right - thick, bottom - thick),
        "down": (left + thick, top + thick, right - thick, bottom),
    }[opens]
    assert hollow[0] < hollow[2] and hollow[1] < hollow[3], "the test's own arithmetic: the bracket has no inside"
    put_rect(img, hollow[1], hollow[0], hollow[3], hollow[2], paper)
    return img


def drawn_facts(picture: np.ndarray, paper=WHITE) -> tuple[int, int]:
    """What a crisp, flat-coloured picture shows, counted on the picture
    itself: (how many of its pixels are not paper, how many pixel sides lie
    between drawing and paper - the length of its edge).  A yes/no map of the
    drawn pixels may be given instead of a picture."""
    if picture.ndim == 2:
        ink = picture.astype(bool)
    else:
        ink = (picture[:, :, :3].astype(np.int32) != np.asarray(paper[:3], dtype=np.int32)).any(axis=2)
    padded = np.pad(ink, 1)
    edge = int((padded[1:, :] != padded[:-1, :]).sum() + (padded[:, 1:] != padded[:, :-1]).sum())
    return int(ink.sum()), edge


def drawn_in_stack(result, base_box, pixels: int, edge: int, factor: float = 1.0) -> tuple[float, float]:
    """Rule A9, second point: how many working pixels a crisp picture may take
    in this stack, as (at least, at most) - when it shows ``pixels`` pixels
    with an edge ``edge`` pixel sides long (``drawn_facts``) and one of its
    pixels is ``factor`` canvas pixels wide once the layer has placed it.

    The stack's resolution is read off the base's box, a pixel more or less;
    along its edge a picture may gain or lose up to a pixel (it depends on how
    a half-covered pixel is counted, which the contract leaves free); and two
    per cent are allowed on top."""
    box = result.layer_boxes[0]
    assert box is not None, "A3: the base drawing has no box"
    wide, high = base_box[2] - base_box[0], base_box[3] - base_box[1]
    on_map, drawn = (box[2] - box[0] + 1, wide) if wide >= high else (box[3] - box[1] + 1, high)
    low, top = factor * max(0.5, on_map - 1) / drawn, factor * (on_map + 1) / drawn
    return max(0.0, pixels * low * low * 0.98 - edge * low - 2), pixels * top * top * 1.02 + edge * top + 2


def layer_area(result, layer: int) -> int:
    """How many pixels of the region map belong to regions of drawing ``layer``."""
    return sum(r.area_px for r in result.regions if r.layer == layer)


def check_regions_in_their_boxes(result) -> None:
    """Rule A9, first point, to the letter: ``layer_boxes[k]`` contains every
    pixel of every region with layer k.  (For stacks of crisp pictures in
    which nothing is left over as a speck - see ``check_guarantees``.)"""
    for position, box in enumerate(result.layer_boxes):
        own = mask_box(layer_mask(result, position))
        if own is None:
            continue
        assert box is not None, f"A3 / A9: drawing {position} has regions but no box"
        assert box[0] <= own[0] and box[1] <= own[1] and own[2] <= box[2] and own[3] <= box[3], (
            f"A9: the regions of drawing {position} take up {own} of the region map, which is not inside "
            f"that drawing's own box layer_boxes[{position}] = {box}"
        )


def paper_in(result, base_box, box, margin: int = 2) -> np.ndarray:
    """The part of the region map that shows the box ``box`` (left, top, right,
    bottom in canvas pixels) of a stack, ``margin`` working pixels in from its
    sides - looked up through the base's box.  Paper there is all zeros."""
    left, top = stack_spot(result, base_box, box[0], box[1])
    right, bottom = stack_spot(result, base_box, box[2], box[3])
    rows = slice(max(0, int(math.ceil(top)) + margin), max(0, int(math.floor(bottom)) - margin))
    cols = slice(max(0, int(math.ceil(left)) + margin), max(0, int(math.floor(right)) - margin))
    return result.labels[rows, cols]


def bracket_scene(
    size=(200, 200),
    block=(40, 30, 100, 170),
    side: str = "right",
    deep: int = 75,
    thick: int = 15,
    gap: int = 6,
    inset: int = 10,
    under: bool = False,
    flip: bool = False,
    colors=(GREEN, RED),
    papers=(WHITE, WHITE),
    times: float = 1.0,
) -> SimpleNamespace:
    """A block - the piece - and a bracket on its ``side`` ("right", "left",
    "above", "below") whose two arms point at the block and stop ``gap`` pixels
    short of it; a negative gap lets them reach that far INTO the block, 0
    makes them touch.  Together the two surround a patch of paper; on its own
    the bracket is wide open.

    ``size`` = (W, H) of the canvas; ``block`` = the block's box; the bracket
    reaches ``deep`` pixels out from the block's side, is ``thick`` thick and
    stays ``inset`` pixels inside the ends of that side.  ``times``: the item
    is drawn that many times larger on a page that many times larger than the
    canvas, and the layer resizes it back (0.5 = drawn half the size).
    ``flip`` draws it mirrored and lets the layer mirror it back.

    Returns what ``check_paper_between`` needs, in canvas pixels: ``base``,
    ``base_box``, ``layers``, ``pages`` (the items' pictures), ``factors``
    (canvas pixels per pixel of each page), ``papers`` (base paper, item
    paper), ``item_boxes``, ``between`` (the box of paper the two surround),
    ``inner`` (its size D), ``gap``, ``whole`` (the box of everything drawn),
    ``overlap`` (canvas pixels of the block that the arms cover or, behind
    it, lose) and ``under``."""
    width, height = size
    left, top, right, bottom = block
    base = body_picture(colors[0], papers[0], size=(height, width), box=block)
    if side == "right":
        box, opens = (right + gap, top + inset, right + deep, bottom - inset), "left"
        between = (right, top + inset + thick, right + deep - thick, bottom - inset - thick)
    elif side == "left":
        box, opens = (left - deep, top + inset, left - gap, bottom - inset), "right"
        between = (left - deep + thick, top + inset + thick, left, bottom - inset - thick)
    elif side == "above":
        box, opens = (left + inset, top - deep, right - inset, top - gap), "down"
        between = (left + inset + thick, top - deep + thick, right - inset - thick, top)
    elif side == "below":
        box, opens = (left + inset, bottom + gap, right - inset, bottom + deep), "up"
        between = (left + inset + thick, bottom, right - inset - thick, bottom + deep - thick)
    else:
        raise AssertionError(f"the test's own mistake: no such side {side!r}")
    assert 0 <= box[0] and 0 <= box[1] and box[2] <= width and box[3] <= height, "the test's own arithmetic: the bracket is on the canvas"
    on_page = [value * times for value in box]
    frame = (width * times, height * times)
    assert all(value == int(value) for value in (*on_page, *frame, thick * times)), "the test's own arithmetic: whole pixels on the item's page"
    on_page = [int(value) for value in on_page]
    frame = (int(frame[0]), int(frame[1]))
    if flip:
        assert side in ("left", "right")
        on_page = [frame[0] - on_page[2], on_page[1], frame[0] - on_page[0], on_page[3]]
        opens = "right" if opens == "left" else "left"
    page = bracket_picture(tuple(on_page), int(thick * times), opens, colors[1], papers[1], size=(frame[1], frame[0]))
    layer = SketchLayer(source=page, under=under, flip=flip)
    there = placed_box(drawn_box(page, papers[1]), frame, size, layer)
    assert max(abs(a - b) for a, b in zip(there, box)) < 1e-6, "the test's own arithmetic: where the item ends up"
    return SimpleNamespace(
        kind=f"bracket {side}",
        gap=gap,
        under=under,
        base=base,
        base_box=block,
        layers=[layer],
        pages=[page],
        factors=[1 / times],
        papers=tuple(papers),
        item_boxes=[box],
        between=between,
        inner=min(between[2] - between[0], between[3] - between[1]),
        whole=whole_box(block, box),
        overlap=2 * thick * max(0, -gap),
    )


def paper_between(
    kind: str = "bracket",
    gap: int = 6,
    under: bool = False,
    flip: bool = False,
    base_paper=WHITE,
    item_paper=WHITE,
    colors=(GREEN, RED, PURPLE),
) -> SimpleNamespace:
    """Flat-coloured pictures on the usual 200 x 200 canvas that only TOGETHER
    surround an area of paper (rule A9) - and surround it so nearly that G13
    would enclose it if they were one drawing:

    * "bracket"   - the piece is a tall block; beside it stands a "]" whose two
                    arms point at the block and stop ``gap`` pixels short of
                    it (``bracket_scene``).  The paper between them is 60 wide
                    and 90 high.
    * "lid"       - the piece is a cup, open at the top; a bar lies ``gap``
                    pixels above its rim.  The paper inside is 70 by 95.
    * "two_items" - the piece is a slab; clear of it, above, two items face
                    each other, a "[" and a "]", ``gap`` pixels apart.  The
                    paper between THEM is 90 by 65.

    ``gap`` 0 closes the ring completely; a negative gap ("bracket" only) lets
    the arms reach that far INTO the block.  A gap of up to 12 is less than a
    fifth of the area's size D (``inner``), which is what G13 encloses with
    the default ``gap_ratio``.  On its own every one of these pictures is wide
    open - its hollow opens over its whole side - so G13 leaves it alone.

    ``under`` puts the items behind the piece; ``flip`` ("bracket") draws the
    item mirrored on its page and lets the layer mirror it back.  Returns the
    pictures and the facts about them as ``bracket_scene`` does."""
    thick = 15
    papers = (base_paper, item_paper)
    if kind == "bracket":
        scene = bracket_scene(gap=gap, under=under, flip=flip, colors=colors[:2], papers=papers)
        scene.kind = kind
        return scene
    assert gap >= 0 and not flip
    if kind == "lid":
        base_box = (50, 60, 150, 170)
        base = bracket_picture(base_box, thick, "up", colors[0], base_paper)
        boxes = [(50, 45 - gap, 150, 60 - gap)]
        pages = [item_picture(boxes[0], colors[1], item_paper)]
        between, inner = (65, 60, 135, 155), 70
    elif kind == "two_items":
        assert gap % 2 == 0
        base_box = (20, 140, 180, 195)
        base = body_picture(colors[0], base_paper, box=base_box)
        boxes = [(40, 15, 100 - gap // 2, 110), (100 + gap // 2, 15, 160, 110)]
        pages = [
            bracket_picture(boxes[0], thick, "right", colors[1], item_paper),
            bracket_picture(boxes[1], thick, "left", colors[2], item_paper),
        ]
        between, inner = (55, 30, 145, 95), 65
    else:
        raise AssertionError(f"the test's own mistake: no such scene {kind!r}")
    return SimpleNamespace(
        kind=kind,
        gap=gap,
        under=under,
        base=base,
        base_box=base_box,
        layers=[SketchLayer(source=page, under=under) for page in pages],
        pages=pages,
        factors=[1.0] * len(pages),
        papers=papers,
        item_boxes=boxes,
        between=between,
        inner=inner,
        whole=whole_box(base_box, *boxes),
        overlap=0,
    )


def check_paper_between(result, scene, alone, opening=()) -> None:
    """Rule A9 for a stack built by ``paper_between`` or ``bracket_scene``
    (``alone`` is the piece analysed on its own, ``opening`` the module's words
    for "an opening was treated as closed", see ``opening_words``):

    * the paper the pictures surround together is background, and the kept
      picture shows the base's paper there (A5);
    * no region has a paper's colour, and there is one region per picture;
    * every region lies inside the box of its own picture, and that box is the
      box of the picture's own drawing - as wide and as high, within 2 working
      pixels, and where the placement puts it;
    * no picture takes more pixels than it draws on its own there - and, where
      nothing covers it, no fewer;
    * no warning says that an opening was treated as closed."""
    base_box = scene.base_box
    box = result.layer_boxes[0]
    assert box is not None, "A3: the base drawing has no box"
    c0, r0, c1, r1 = alone.silhouette_bbox
    assert abs((box[2] - box[0]) - (c1 - c0)) <= 2 and abs((box[3] - box[1]) - (r1 - r0)) <= 2, (
        f"A8: on its own the piece is {c1 - c0 + 1} x {r1 - r0 + 1} working pixels, in this stack {box[2] - box[0] + 1} x {box[3] - box[1] + 1}"
    )

    # ---- the paper between the pictures --------------------------------------
    inside = paper_in(result, base_box, scene.between)
    assert inside.size >= 16, "the test's own arithmetic: the area between the pictures is too small to look at"
    taken = sorted(int(v) for v in np.unique(inside) if v)
    assert not taken, "A9: the paper that the pictures only TOGETHER surround became part of the model: " + ", ".join(
        f"region {rid} (layer {result.region(rid).layer}, colour {result.region(rid).color})" for rid in taken
    )
    centre = ((scene.between[0] + scene.between[2]) / 2, (scene.between[1] + scene.between[3]) / 2)
    if result.picture is not None:
        shown = picture_at(result, base_box, *centre)
        assert same_colour(shown, scene.papers[0]), f"A5 / A9: between the pictures the kept picture shows {shown}, not the base's paper"
    for paper in set(scene.papers):
        papery = [(r.id, r.layer, r.color) for r in result.regions if color_distance(r.color, paper) < 40]
        assert not papery, f"A9: region(s) of a paper's colour in a stack in which no picture encloses any paper: {papery}"
    assert sorted(r.layer for r in result.regions) == list(range(len(scene.layers) + 1)), (
        f"A9 / A2: one flat shape per picture, yet the regions are {[(r.id, r.layer, r.color, r.area_px) for r in result.regions]}"
    )

    # ---- every region inside its own picture's box, and that box where the picture is ---
    check_regions_in_their_boxes(result)
    for position, item_box in enumerate(scene.item_boxes, start=1):
        found = result.layer_boxes[position]
        assert found is not None, f"A3: item {position} has no box"
        a, b = stack_spot(result, base_box, item_box[0], item_box[1])
        c, d = stack_spot(result, base_box, item_box[2], item_box[3])
        wide, high = found[2] - found[0] + 1, found[3] - found[1] + 1
        assert abs(wide - (c - a)) <= 2 and abs(high - (d - b)) <= 2, (
            f"A9: item {position} draws {c - a:.1f} x {d - b:.1f} working pixels, yet its box layer_boxes[{position}] = {found} "
            f"is {wide} x {high} - the box of a picture is the box of its own drawing, not of paper next to it"
        )
        off = max(abs(found[0] - a), abs(found[1] - b), abs(found[2] + 1 - c), abs(found[3] + 1 - d))
        assert off <= 2.5, f"A3 / A9: layer_boxes[{position}] is {found}, expected about {tuple(round(v, 1) for v in (a, b, c, d))}"

    # ---- no picture takes more than it draws on its own -----------------------------
    covered_base = scene.overlap and not scene.under
    covered_item = scene.overlap and scene.under
    room = 2 * ((c1 - c0 + 1) + (r1 - r0 + 1)) + 4  # A8 lets the piece's box differ by two pixels each way
    base_area = layer_area(result, 0)
    assert base_area <= alone.silhouette_area_px + room, (
        f"A9: on its own the piece draws {alone.silhouette_area_px} pixels, in this stack its regions take {base_area}"
    )
    if not covered_base:
        assert base_area >= alone.silhouette_area_px - room, (
            f"A9: nothing covers the piece, yet of the {alone.silhouette_area_px} pixels it draws on its own only {base_area} are left"
        )
    most_of_all = alone.silhouette_area_px + room
    for position, (page, factor) in enumerate(zip(scene.pages, scene.factors), start=1):
        pixels, edge = drawn_facts(page, scene.papers[1])
        least, most = drawn_in_stack(result, base_box, pixels, edge, factor)
        most_of_all += most
        area = layer_area(result, position)
        assert area <= most, (
            f"A9: item {position} draws about {(least + most) / 2:.0f} working pixels on its own there (at most {most:.0f}), "
            f"yet its regions take {area}"
        )
        if not covered_item:
            assert area >= least, f"A9: nothing covers item {position}, which draws at least {least:.0f} pixels, yet its regions take only {area}"
    assert result.silhouette_area_px <= most_of_all, (
        f"A9: the stack has {result.silhouette_area_px} drawn pixels, more than the pictures draw on their own ({most_of_all:.0f} at most)"
    )

    # ---- and nothing is said about a closed opening -----------------------------------
    said = [text for text in result.warnings if plain_warning(text) in opening]
    assert not said, f"A9: no picture has an opening of its own that was closed, yet the stack says: {said}"


_OPENING_WORDS: dict = {}


def opening_words(analyze, analyze_layers) -> set:
    """How this module says that an opening in an outline was treated as closed
    (G13), numbers taken out - found without knowing the wording: it is what a
    nearly closed ring or box says and the same outline drawn closed does not,
    whether the outline is read on its own, is the base of a stack or is an
    item beside the usual body.  (``analyze`` and ``analyze_layers`` are handed
    in: this file knows the contract only.  Worked out once.)"""
    if "words" not in _OPENING_WORDS:
        words: set = set()
        options = SketchOptions(work_size=96)
        for make in (ring_with_gap, box_with_gap):
            nearly, closed = make(0.1)[0], make(0)[0]
            side = nearly.shape[0]
            beside, _there = block_at((side - 50, side - 16, side - 20, side - 2), canvas=(side, side))  # in a corner, clear of the outline
            as_item = {"scale": 0.3, "x": 0.87}  # beside the body, clear of it
            pairs = (
                (analyze(nearly, options), analyze(closed, options)),
                (analyze_layers(nearly, [beside], options), analyze_layers(closed, [beside], options)),
                (
                    analyze_layers(body_picture(), [SketchLayer(source=nearly, **as_item)], options),
                    analyze_layers(body_picture(), [SketchLayer(source=closed, **as_item)], options),
                ),
            )
            for said, quiet in pairs:
                words.update(plain_warning(text) for text in said_beyond(said, quiet))
        _OPENING_WORDS["words"] = words
    return _OPENING_WORDS["words"]


# --------------------------------------------------------------------------
# Revision 3.1: the piece keeps its regions (rule A10); the rubber's reading
# --------------------------------------------------------------------------
def see_through(picture: np.ndarray, paper=WHITE, behind=(0, 0, 0)) -> np.ndarray:
    """A crisp picture on a see-through sheet: the same picture as RGBA, with
    everything of the paper's colour fully transparent - the paper inside a
    closed outline too, as a painting program saves a drawing made on an empty
    layer.  ``behind`` is the colour stored under the transparent pixels."""
    drawn = (picture[:, :, :3].astype(np.int32) != np.asarray(paper[:3], dtype=np.int32)).any(axis=2)
    sheet = np.dstack([picture[:, :, :3], np.where(drawn, 255, 0).astype(np.uint8)])
    sheet[~drawn, :3] = behind
    return sheet


def small_parts_piece(mark: int = 6, paper=WHITE):
    """A piece with small parts, on a 200 x 200 page:

        body     green, 40 x 120 - slim: three times longer than thick, which
                 is a "stroke" in the words of G7; standing on its own it is a
                 solid shape (FILL)
        arm      orange, 50 x 10, held out to the right: a coloured stroke of
                 which only one short end lies against the body - a solid
                 shape too (FILL)
        eye      sky, ``mark`` x ``mark``, on the body (DETAIL)
        button   yellow, ``mark`` x ``mark``, on the body (DETAIL)

    Returns the picture and the facts: the box of each part and ``box``, the
    box of everything drawn (left, top, right, bottom; right and bottom
    exclusive), and a spot (x, y) in the middle of each part (``spots``)."""
    img = canvas(200, 200, paper)
    boxes = {
        "body": (80, 40, 120, 160),
        "arm": (120, 70, 170, 80),
        "eye": (90, 54, 90 + mark, 54 + mark),
        "button": (96, 108, 96 + mark, 108 + mark),
    }
    for name, color in (("body", GREEN), ("arm", ORANGE), ("eye", SKY), ("button", YELLOW)):
        left, top, right, bottom = boxes[name]
        put_rect(img, top, left, bottom, right, color)
    spots = {name: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for name, b in boxes.items()}
    spots["body"] = (100, 140)  # (the middle of the body is clear of eye and button anyway; this is clear of the arm's row too)
    return img, SimpleNamespace(box=(80, 40, 170, 160), boxes=boxes, spots=spots)


def dotted_block(box, cols: int, rows: int, dot: int = 10, color=GREEN, dot_color=YELLOW, paper=WHITE, size=(200, 200)) -> np.ndarray:
    """A block ``box`` = (left, top, right, bottom) with ``cols`` x ``rows``
    square dots on it, each ``dot`` pixels wide and at least four pixels from
    the next and from the block's edge: 1 + cols * rows areas of flat colour,
    all dots of one colour.  ``size`` = (height, width) of the page."""
    left, top, right, bottom = box
    img = canvas(size[0], size[1], paper)
    put_rect(img, top, left, bottom, right, color)
    wide, high = (right - left) / cols, (bottom - top) / rows
    assert min(wide, high) >= dot + 4, "the test's own arithmetic: the dots stand apart"
    for i in range(rows):
        for j in range(cols):
            x, y = left + int(round((j + 0.5) * wide - dot / 2)), top + int(round((i + 0.5) * high - dot / 2))
            put_rect(img, y, x, y + dot, x + dot, dot_color)
    return img


def cape_behind(base: np.ndarray, grow: float = 0.2, color=PURPLE, paper=None):
    """A LARGE item behind a crisp piece: one solid block, larger than
    everything the piece draws and sticking out all round - by ``grow`` times
    the piece's longer side - put down ``under`` the piece.  (It is drawn at
    half its size on a page as large as the piece's and put down twice as
    large, so it may be wider than the canvas.)  Returns the layer, the box the
    cape ends up in and the box of the piece's drawing, in canvas pixels."""
    height, width = base.shape[:2]
    left, top, right, bottom = base_box = drawn_box(base, paper)
    out = 2 * max(1, int(round(grow * max(right - left, bottom - top) / 2)))
    target = (left - out, top - out, right + out + (right - left) % 2, bottom + out + (bottom - top) % 2)
    layer, there = block_at(target, color, canvas=(width, height), scale=2.0, under=True)
    return layer, there, base_box


def check_piece_kept(alone, result, base_box=None, above=(), options: SketchOptions | None = None) -> int:
    """Rule A10 for a stack in which the base keeps its own resolution (the
    stack fits the limit of A8): every region of the base read alone
    (``alone`` = ``analyze(base, options)``) of which no pixel is covered or
    rubbed out by an extra is in the stack ``result`` with exactly the same
    pixels - moved by the raster's offset - the same colour and the same kind.
    ``base_ids`` says which region of the stack it is.  Returns how many
    regions were held to this.

    ``above`` lists, in canvas pixels, the boxes of what the extras that lie
    ABOVE the base draw - items on top and rubbers - with ``base_box``, the box
    of the base's drawing on its canvas.  A region of the base that reaches
    into one of them, or comes within two working pixels of it, may be covered
    or rubbed: it is left to A4.  Extras that lie ``under`` the base cover
    nothing of it and are not listed.

    * "moved by the raster's offset": ONE offset for all regions.  It is read
      off the regions themselves (what most of them moved by) - the box of the
      base would do as well, but that is promised to two pixels only (A8);
    * "the same colour": every channel within 3, the tolerance G12 uses for
      "the colours of the picture" - the same pixels of the same picture were
      read, so no more than rounding can differ;
    * the smallest size of G5 is counted against the base alone: no region of
      the base in the stack is smaller than G5 allows for ``alone``;
    * when nothing lies above the base, the base has as many drawn pixels in
      the stack as on its own (A9: no more; A10: no fewer)."""
    opts = SketchOptions() if options is None else options
    assert len(result.base_ids) == len(alone.regions), "A4: one entry per region of the base read alone"
    reach = np.zeros(alone.labels.shape, dtype=bool)  # where an extra may cover or rub the base
    for box in above:
        assert base_box is not None, "the test's own arithmetic: the box of the base's drawing is needed"
        c0, r0 = raster_spot(alone, base_box, box[0], box[1])
        c1, r1 = raster_spot(alone, base_box, box[2], box[3])
        rows = slice(max(0, int(math.floor(r0)) - 2), max(0, int(math.ceil(r1)) + 2))
        cols = slice(max(0, int(math.floor(c0)) - 2), max(0, int(math.ceil(c1)) + 2))
        reach[rows, cols] = True
    held = [r for r in alone.regions if not reach[alone.labels == r.id].any()]

    def told(r) -> str:
        return f"region {r.id} of the piece ({r.kind.value}, {r.color}, {r.area_px} px)"

    # which region of the stack each one is, and by how much it moved
    moved = []
    for old in held:
        new_id = result.base_ids[old.id - 1]
        assert new_id is not None, f"A10: {told(old)} is not covered or rubbed by any extra, yet it is gone from the stack"
        new = result.region(new_id)
        assert new.layer == 0, f"A4: the successor of {told(old)} is not a region of the base"
        moved.append((new.bbox[0] - old.bbox[0], new.bbox[1] - old.bbox[1]))
    if held:
        offset = max(set(moved), key=lambda step: (moved.count(step), -moved.index(step)))
        d_col, d_row = offset
        for old in held:
            new = result.region(result.base_ids[old.id - 1])
            before = np.argwhere(alone.labels == old.id) + np.array([d_row, d_col])
            after = np.argwhere(result.labels == new.id)
            same = before.shape == after.shape and np.array_equal(before, after)
            assert same, (
                f"A10: {told(old)}, which no extra covers or rubs, does not have the same pixels in the stack: there it is "
                f"region {new.id} with {new.area_px} px in the box {new.bbox}, on its own it has the box {old.bbox} "
                f"(the regions of the piece moved by {offset})"
            )
            assert new.kind is old.kind, f"A10 / G7: {told(old)} is {new.kind.value} in the stack although no extra covers or rubs it"
            assert same_colour(new.color, old.color), f"A10: {told(old)} has the colour {new.color} in the stack"
    if len(result.regions) > 1:
        least = max(4.0, opts.min_region_fraction * alone.silhouette_area_px)
        for r in result.regions:
            if r.layer == 0:
                assert r.area_px >= least - 1e-9, (
                    f"G5 / A10: region {r.id} of the base has {r.area_px} px; counted against the base alone the smallest allowed is {least:.1f}"
                )
    if not above:
        drawn = sum(r.area_px for r in result.regions if r.layer == 0)
        assert drawn == alone.silhouette_area_px and len(held) == len(alone.regions), (
            f"A9 / A10: nothing lies above the base, which draws {alone.silhouette_area_px} pixels on its own - "
            f"in the stack it has {drawn}"
        )
        assert sum(1 for r in result.regions if r.layer == 0) == len(alone.regions), "A10: the base has other regions than on its own"
    return len(held)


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
        stack_limit=stack_limit,
        stack_need=stack_need,
        stack_fits=stack_fits,
        check_a8=check_a8,
        check_stack_scale=check_stack_scale,
        plain_warning=plain_warning,
        said_beyond=said_beyond,
        boxes_overlap=boxes_overlap,
        block_at=block_at,
        check_regions_kept=check_regions_kept,
        bracket_picture=bracket_picture,
        drawn_facts=drawn_facts,
        drawn_in_stack=drawn_in_stack,
        layer_area=layer_area,
        check_regions_in_their_boxes=check_regions_in_their_boxes,
        paper_between=paper_between,
        bracket_scene=bracket_scene,
        paper_in=paper_in,
        check_paper_between=check_paper_between,
        opening_words=opening_words,
        see_through=see_through,
        small_parts_piece=small_parts_piece,
        dotted_block=dotted_block,
        cape_behind=cape_behind,
        check_piece_kept=check_piece_kept,
    )
