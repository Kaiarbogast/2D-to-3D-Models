"""Property-based tests for the ``sketch`` module (Hypothesis, black box).

The central property, checked from many directions: for ANY input,
``analyze`` either returns a SketchAnalysis that satisfies every guarantee of
the contract, or raises SketchInputError / SketchEmptyError.  Nothing else may
escape - no raw ValueError, TypeError, IndexError, OSError, MemoryError.

The second half checks the contract's own data types the same way.

Stacks of drawings (``analyze_layers``) are checked likewise; for revision 3.1
that includes rule A8 (a piece keeps its size while it wears items, or the
whole stack is scaled to the limit) and rule A9 (paper between a piece and an
item beside it is never enclosed; sliding an item past the piece, nothing
jumps) and rule A10 (whatever a piece wears, every region of it that nothing
covers or rubs is in the stack exactly as it is on its own).

All runs are derandomised (same examples every time) and keep no database.
"""

from __future__ import annotations

import io
import re
import string

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from PIL import Image
from pydantic import ValidationError

from contracts.common import is_safe_name
import sketch2piece.sketch as sketch_module
from contracts.sketch import (
    MAX_LAYERS,
    MAX_PICTURE_SCALE,
    MAX_RASTER,
    MAX_REGIONS,
    MIN_RASTER,
    RegionKind,
    SketchAnalysis,
    SketchEmptyError,
    SketchInputError,
    SketchLayer,
    SketchOptions,
    STACK_GROW,
    derive_regions,
)
from sketch2piece.sketch import analyze


def analyze_layers(*args, **kwargs):
    """Looked up when called, so the properties of ``analyze`` still run on a
    module that does not offer ``analyze_layers`` yet."""
    return sketch_module.analyze_layers(*args, **kwargs)


COMMON = dict(
    deadline=None,
    database=None,
    derandomize=True,
    suppress_health_check=list(HealthCheck),
)
MANY = settings(max_examples=120, **COMMON)
SOME = settings(max_examples=60, **COMMON)
FEW = settings(max_examples=30, **COMMON)

FAST = SketchOptions(work_size=32)

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
channel = st.integers(0, 255)
colors = st.tuples(channel, channel, channel)

junk_objects = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.complex_numbers(),
    st.lists(st.integers(0, 255), max_size=6),
    st.lists(st.lists(st.integers(0, 255), min_size=1, max_size=4), min_size=1, max_size=4),
    st.tuples(st.integers(), st.integers()),
    st.dictionaries(st.text(max_size=5), st.integers(), max_size=3),
    st.sets(st.integers(), max_size=4),
    st.frozensets(st.integers(), max_size=3),
    st.dates(),
    st.fractions(),
    st.uuids(),
    st.decimals(allow_nan=False, allow_infinity=False),
)

options_strategy = st.builds(
    SketchOptions,
    work_size=st.integers(16, 48),
    max_colors=st.integers(1, 16),
    background=st.none() | colors,
    background_tolerance=st.integers(1, 255),
    min_region_fraction=st.floats(0.0, 0.2, allow_nan=False),
    close_gaps_px=st.integers(0, 8),
    gap_ratio=st.floats(0.0, 0.5, allow_nan=False),
    keep_picture=st.booleans(),
)

_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}


def _could_touch_a_device_or_the_network(text: str) -> bool:
    """Path strings the tests must not hand to the operating system: Windows
    device names (reading the console would wait for a key press), network
    paths and drive letters (looking them up can take a long time)."""
    if re.match(r"^\s*[\\/]{2}", text) or re.match(r"^\s*[A-Za-z]:", text):
        return True
    for part in re.split(r"[\\/]", text):
        stem = re.split(r"[.:]", part.strip())[0].strip().upper()
        if stem in _DEVICE_NAMES or re.fullmatch(r"(COM|LPT).", stem):
            return True
    return False


path_like_text = st.text(max_size=60).filter(lambda t: not _could_touch_a_device_or_the_network(t))


@st.composite
def drawings(draw, min_side: int = 8, max_side: int = 56):
    """A random flat-colour picture: a page with up to six boxes and ovals,
    as an RGB, RGBA or grey uint8 array."""
    h = draw(st.integers(min_side, max_side))
    w = draw(st.integers(min_side, max_side))
    paper = draw(colors)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = paper
    yy, xx = np.mgrid[:h, :w]
    for _ in range(draw(st.integers(0, 6))):
        color = draw(colors)
        top = draw(st.integers(0, h - 1))
        left = draw(st.integers(0, w - 1))
        bottom = draw(st.integers(top + 1, h))
        right = draw(st.integers(left + 1, w))
        if draw(st.booleans()):
            img[top:bottom, left:right] = color
        else:
            cy, cx = (top + bottom - 1) / 2, (left + right - 1) / 2
            ry, rx = max((bottom - top) / 2, 0.5), max((right - left) / 2, 0.5)
            img[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = color
    layout = draw(st.sampled_from(["rgb", "rgb", "rgba", "rgba_band", "grey"]))
    if layout == "rgb":
        return img
    if layout == "grey":
        return img.mean(axis=2).astype(np.uint8)
    alpha = np.full((h, w), 255, dtype=np.uint8)
    if layout == "rgba_band":
        cut = draw(st.integers(0, w))
        alpha[:, :cut] = 0
    return np.dstack([img, alpha])


@st.composite
def noise_pictures(draw):
    h = draw(st.integers(1, 40))
    w = draw(st.integers(1, 40))
    depth = draw(st.sampled_from([None, 3, 4]))
    shape = (h, w) if depth is None else (h, w, depth)
    if draw(st.booleans()):
        seed = draw(st.integers(0, 2**32 - 1))
        levels = draw(st.sampled_from([2, 3, 8, 256]))
        rng = np.random.default_rng(seed)
        return (rng.integers(0, levels, size=shape) * (255 // (levels - 1))).astype(np.uint8)
    return draw(hnp.arrays(np.uint8, shape))


def outcome(source, options=None):
    """Run analyze; return ('ok', result) / ('input', exc) / ('empty', exc).
    Anything else propagates and fails the test."""
    try:
        return "ok", analyze(source, options)
    except SketchInputError as exc:
        assert str(exc).strip(), "an error needs a message"
        return "input", exc
    except SketchEmptyError as exc:
        assert str(exc).strip(), "an error needs a message"
        return "empty", exc


# ==========================================================================
# analyze(): anything goes in, only documented things come out
# ==========================================================================
@MANY
@given(junk=junk_objects)
def test_any_object_that_is_not_a_picture_is_an_input_error(junk):
    with pytest.raises(SketchInputError):
        analyze(junk, FAST)


def test_any_text_is_a_path_that_does_not_lead_to_a_picture(tmp_path, monkeypatch):
    empty = tmp_path / "empty-folder"
    empty.mkdir()
    monkeypatch.chdir(empty)  # so no generated name can exist by accident

    @MANY
    @given(text=path_like_text)
    def run(text):
        with pytest.raises(SketchInputError):
            analyze(text, FAST)

    run()
    assert list(empty.iterdir()) == []  # and nothing was written


_HEADERS = [
    b"",
    b"\x89PNG\r\n\x1a\n",
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01",
    b"\xff\xd8\xff\xdb",
    b"GIF87a",
    b"GIF89a",
    b"BM",
    b"RIFF\x00\x01\x00\x00WEBPVP8 ",
    b"RIFF\x00\x01\x00\x00WEBPVP8L",
    b"II*\x00",
    b"\x00\x00\x01\x00",
    b"P6\n",
]


@MANY
@given(header=st.sampled_from(_HEADERS), body=st.binary(max_size=600), as_bytearray=st.booleans())
def test_any_bytes_give_a_documented_outcome(kit, header, body, as_bytearray):
    data = header + body
    kind, value = outcome(bytearray(data) if as_bytearray else data, FAST)
    if kind == "ok":
        kit.check_guarantees(value, FAST)
    if not data:
        assert kind == "input"  # empty bytes are named in the contract


def _encoded_examples() -> dict[str, bytes]:
    picture = np.full((40, 40, 3), 255, dtype=np.uint8)
    picture[8:30, 6:20] = (225, 45, 45)
    picture[14:34, 18:34] = (90, 170, 250)
    picture[18:22, 10:14] = (0, 0, 0)
    out = {}
    for fmt, kw in (("PNG", {}), ("JPEG", {"quality": 90}), ("GIF", {}), ("BMP", {}), ("WEBP", {"lossless": True})):
        buf = io.BytesIO()
        Image.fromarray(picture).save(buf, format=fmt, **kw)
        out[fmt] = buf.getvalue()
    return out


_ENCODED = _encoded_examples()


@MANY
@given(
    fmt=st.sampled_from(sorted(_ENCODED)),
    mutation=st.sampled_from(["truncate", "overwrite", "insert", "delete", "none"]),
    position=st.floats(0.0, 1.0),
    payload=st.binary(min_size=1, max_size=24),
)
def test_damaged_image_files_give_a_documented_outcome(kit, fmt, mutation, position, payload):
    data = _ENCODED[fmt]
    at = int(position * (len(data) - 1))
    if mutation == "truncate":
        data = data[:at]
    elif mutation == "overwrite":
        data = data[:at] + payload + data[at + len(payload) :]
    elif mutation == "insert":
        data = data[:at] + payload + data[at:]
    elif mutation == "delete":
        data = data[:at] + data[at + len(payload) :]
    kind, value = outcome(data, FAST)
    if kind == "ok":
        kit.check_guarantees(value, FAST)
    if mutation == "none":
        assert kind == "ok"  # the undamaged file is a perfectly good drawing


_DTYPES = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64",
    "float16", "float32", "float64", "bool", "complex64",
]  # fmt: skip


def _is_valid_picture_shape(shape) -> bool:
    if len(shape) == 2:
        return shape[0] > 0 and shape[1] > 0
    if len(shape) == 3:
        return shape[0] > 0 and shape[1] > 0 and shape[2] in (3, 4)
    return False


@MANY
@given(data=st.data())
def test_any_array_gives_a_documented_outcome(kit, data):
    dtype = data.draw(st.sampled_from(_DTYPES))
    shape = data.draw(
        st.one_of(
            hnp.array_shapes(min_dims=0, max_dims=4, min_side=0, max_side=10),
            st.tuples(st.integers(0, 12), st.integers(0, 12), st.integers(0, 5)),
            st.tuples(st.integers(0, 12), st.integers(0, 12)),
        )
    )
    array = data.draw(hnp.arrays(dtype, shape))
    kind, value = outcome(array, FAST)
    if dtype == "uint8" and _is_valid_picture_shape(shape):
        assert kind != "input", "a uint8 picture of a documented shape is not an input error"
        if kind == "ok":
            kit.check_guarantees(value, FAST)
        if array.shape[0] * array.shape[1] < 16:
            assert kind == "empty"  # cannot hold 16 drawn pixels
    else:
        assert kind == "input", f"dtype {dtype}, shape {shape} is not a documented picture"


@SOME
@given(picture=drawings(), options=options_strategy)
def test_random_drawings_satisfy_every_guarantee(kit, picture, options):
    kind, value = outcome(picture, options)
    assert kind != "input", "a valid picture with valid options is never an input error"
    if kind == "ok":
        kit.check_guarantees(value, options)


@SOME
@given(picture=noise_pictures(), options=options_strategy)
def test_noise_pictures_satisfy_every_guarantee(kit, picture, options):
    kind, value = outcome(picture, options)
    assert kind != "input"
    if kind == "ok":
        kit.check_guarantees(value, options)
    if picture.shape[0] * picture.shape[1] < 16:
        assert kind == "empty"


@FEW
@given(picture=drawings(min_side=24, max_side=64), work_size=st.integers(16, 96))
def test_G1_G2_for_any_work_size(kit, picture, work_size):
    options = SketchOptions(work_size=work_size)
    kind, value = outcome(picture, options)
    assert kind != "input"
    if kind == "ok":
        assert max(value.width, value.height) <= work_size
        c0, r0, c1, r1 = value.silhouette_bbox
        assert max(c1 - c0 + 1, r1 - r0 + 1) >= work_size - 6
        assert c0 >= 1 and r0 >= 1 and c1 <= value.width - 2 and r1 <= value.height - 2
        kit.check_guarantees(value, options)


@FEW
@given(picture=drawings(), options=options_strategy)
def test_G8_same_input_same_result(kit, picture, options):
    first_kind, first = outcome(picture.copy(), options)
    second_kind, second = outcome(picture.copy(), options)
    assert first_kind == second_kind
    if first_kind == "ok":
        kit.assert_identical(first, second)


@FEW
@given(picture=drawings(), options=options_strategy)
def test_source_array_is_never_modified(picture, options):
    before = picture.copy()
    outcome(picture, options)
    assert np.array_equal(picture, before)
    assert picture.dtype == before.dtype and picture.shape == before.shape


@FEW
@given(
    picture=drawings(min_side=16, max_side=48),
    fmt=st.sampled_from(["PNG", "BMP", "GIF", "WEBP", "JPEG"]),
    as_bytearray=st.booleans(),
)
def test_random_drawings_as_encoded_files(kit, picture, fmt, as_bytearray):
    if fmt == "JPEG" and picture.ndim == 3 and picture.shape[2] == 4:
        picture = picture[:, :, :3]  # JPEG has no transparency
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, format=fmt, **({"lossless": True} if fmt == "WEBP" else {}))
    data = buf.getvalue()
    source = bytearray(data) if as_bytearray else data
    kind, value = outcome(source, FAST)
    assert kind != "input", f"a valid {fmt} file is never an input error"
    if kind == "ok":
        kit.check_guarantees(value, FAST)
    assert bytes(source) == data  # the source is never modified


@SOME
@given(junk=junk_objects.filter(lambda j: j is not None) | st.text(max_size=8) | st.binary(max_size=8))
def test_any_options_object_of_the_wrong_type_is_an_input_error(junk):
    picture = np.full((24, 24, 3), 255, dtype=np.uint8)
    picture[6:18, 6:18] = (30, 30, 200)
    with pytest.raises(SketchInputError):
        analyze(picture, junk)


@FEW
@given(color=colors, h=st.integers(1, 48), w=st.integers(1, 48), layout=st.sampled_from(["rgb", "rgba", "grey"]))
def test_any_flat_page_is_empty(color, h, w, layout):
    if layout == "grey":
        page = np.full((h, w), color[0], dtype=np.uint8)
    elif layout == "rgba":
        page = np.full((h, w, 4), color + (255,), dtype=np.uint8)
    else:
        page = np.full((h, w, 3), color, dtype=np.uint8)
    with pytest.raises(SketchEmptyError):
        analyze(page, FAST)


@FEW
@given(paper=colors, ink=colors, side=st.integers(4, 40), page=st.integers(50, 80), work_size=st.integers(16, 64))
# blobs a little bigger than the working size has room for: they are reduced,
# so their picture must have more than one pixel per working pixel (G12)
@example(paper=(255, 255, 255), ink=(30, 60, 200), side=15, page=60, work_size=16)
@example(paper=(255, 255, 255), ink=(30, 60, 200), side=16, page=60, work_size=16)
@example(paper=(250, 246, 235), ink=(200, 40, 40), side=24, page=60, work_size=24)
@example(paper=(30, 30, 40), ink=(240, 220, 60), side=32, page=60, work_size=32)
@example(paper=(255, 255, 255), ink=(20, 120, 60), side=30, page=60, work_size=16)
def test_one_clear_blob_is_always_found_as_one_region(kit, paper, ink, side, page, work_size):
    assume(kit.color_distance(paper, ink) > 120)  # far beyond the default tolerance of 48
    picture = np.full((page, page, 3), paper, dtype=np.uint8)
    picture[5 : 5 + side, 7 : 7 + side] = ink
    options = SketchOptions(work_size=work_size)
    result = analyze(picture, options)
    kit.check_guarantees(result, options)
    assert len(result.regions) == 1
    assert result.regions[0].kind is RegionKind.FILL
    # the region's colour is the ink, not the paper and not a half-way blend
    assert kit.color_distance(result.regions[0].color, ink) < 0.3 * kit.color_distance(paper, ink)
    assert kit.fill_ratio(result) > 0.85  # a square stays a solid square
    for got, want in zip(result.background_color, paper):
        assert abs(got - want) <= 12  # G11
    # G12: the picture shows the ink and the paper exactly as drawn, at every
    # spot well away from the blob's edge
    kit.check_picture(result, picture, paper=paper)
    c0, _r0, c1, _r1 = result.silhouette_bbox
    on_raster = c1 - c0 + 1  # working pixels across the blob
    # The scale of the picture follows how much the blob was reduced (revision
    # 3.1): a blob that was not reduced gets one picture pixel per working
    # pixel, one reduced k times the smallest whole number that is at least k.
    # (Blobs whose k is too close to a whole number to be told from outside
    # are not judged.)
    expected = kit.picture_scale_for(side, on_raster)
    if expected is not None:
        assert result.picture_scale == expected, (
            f"G12: a blob {side} pixels across takes {on_raster} working pixels, "
            f"yet the picture has {result.picture_scale} pixels per working pixel"
        )
    middle = result.picture[result.picture.shape[0] // 2, result.picture.shape[1] // 2]
    if side >= 8:
        assert kit.same_colour(middle, ink), f"the middle of the blob shows {tuple(middle)}, drawn {ink}"


@FEW
@given(picture=drawings(), options=options_strategy)
def test_G12_keep_picture_changes_nothing_but_the_picture(kit, picture, options):
    kept_options = options.model_copy(update={"keep_picture": True})
    bare_options = options.model_copy(update={"keep_picture": False})
    kind, kept = outcome(picture, kept_options)
    bare_kind, bare = outcome(picture, bare_options)
    assert kind == bare_kind != "input"
    if kind == "ok":
        assert kept.picture is not None and bare.picture is None
        kit.assert_identical(kept, bare, picture=False)
        kit.check_guarantees(kept, kept_options)
        kit.check_guarantees(bare, bare_options)


@FEW
@given(
    long_side=st.integers(20, 330),
    work_size=st.integers(24, 96),
    tall=st.booleans(),
    ink=colors.filter(lambda c: sum((255 - ch) ** 2 for ch in c) > 150**2),
)
def test_G12_picture_scale_never_shrinks_the_original_more_than_it_must(kit, long_side, work_size, tall, ink):
    short_side = max(8, long_side // 2)
    height, width = (long_side, short_side) if tall else (short_side, long_side)
    page = np.full((height + 20, width + 20, 3), 255, dtype=np.uint8)
    page[10 : 10 + height, 10 : 10 + width] = ink
    options = SketchOptions(work_size=work_size)
    result = analyze(page, options)
    kit.check_guarantees(result, options)
    scale = result.picture_scale
    c0, r0, c1, r1 = result.silhouette_bbox
    on_raster = (r1 - r0 + 1) if tall else (c1 - c0 + 1)  # working pixels the drawing's longer side takes
    # Revision 3.1 settles the rule: with k = how many pixels of the original
    # one working pixel covers (here long_side / on_raster, give or take the
    # rounding at the two ends), the scale is the smallest whole number from 1
    # to MAX_PICTURE_SCALE that is at least k - never smaller, so the player's
    # drawing is not shrunk, and never larger.  A length whose k is too close
    # to a whole number to be told from outside is not judged; every other one
    # must give exactly that scale.
    expected = kit.picture_scale_for(long_side, on_raster)
    assume(expected is not None)
    assert scale == expected, (
        f"G12: a drawing {long_side} pixels long takes {on_raster} working pixels (reduced about "
        f"{long_side / on_raster:.2f} times), yet the picture has {scale} pixels per working pixel"
    )
    # and the cases the contract spells out
    if long_side <= on_raster - 2:
        assert scale == 1  # not reduced
    if long_side >= MAX_PICTURE_SCALE * work_size:
        assert scale == MAX_PICTURE_SCALE  # reduced four times or more


# ==========================================================================
# The contract's own data types
# ==========================================================================
@st.composite
def label_maps(draw):
    """A valid label map: ids 1..N with no gaps, at least one region."""
    h = draw(st.integers(MIN_RASTER, 24))
    w = draw(st.integers(MIN_RASTER, 24))
    n = draw(st.integers(1, MAX_REGIONS))
    coarse_h = draw(st.integers(1, h))
    coarse_w = draw(st.integers(1, w))
    coarse = draw(hnp.arrays(np.uint8, (coarse_h, coarse_w), elements=st.integers(0, n)))
    rows = (np.arange(h) * coarse_h) // h
    cols = (np.arange(w) * coarse_w) // w
    raw = coarse[np.ix_(rows, cols)]
    present = [int(v) for v in np.unique(raw) if v != 0]
    assume(present)
    lut = np.zeros(256, dtype=np.uint8)
    for new, old in enumerate(present, start=1):
        lut[old] = new
    return lut[raw]


def slow_but_obvious_regions(lab: np.ndarray) -> dict[int, dict]:
    """The derived numbers, recomputed pixel by pixel straight from the wording
    of the Region fields."""
    h, w = lab.shape
    out: dict[int, dict] = {}
    for r in range(h):
        for c in range(w):
            rid = int(lab[r, c])
            if rid == 0:
                continue
            rec = out.setdefault(rid, {"cells": [], "neighbors": set(), "touches": False})
            rec["cells"].append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                other = int(lab[rr, cc]) if 0 <= rr < h and 0 <= cc < w else 0
                if other == 0:
                    rec["touches"] = True
                elif other != rid:
                    rec["neighbors"].add(other)
    return out


@SOME
@given(lab=label_maps())
def test_derive_regions_matches_a_pixel_by_pixel_recount(lab):
    n = int(lab.max())
    regions = derive_regions(lab, [(i, 0, 255 - i) for i in range(n)])
    expected = slow_but_obvious_regions(lab)
    assert [r.id for r in regions] == list(range(1, n + 1))
    assert sum(r.area_px for r in regions) == int(np.count_nonzero(lab))
    for region in regions:
        want = expected[region.id]
        rows = [cell[0] for cell in want["cells"]]
        cols = [cell[1] for cell in want["cells"]]
        assert region.area_px == len(rows)
        assert region.bbox == (min(cols), min(rows), max(cols), max(rows))
        assert region.centroid[0] == pytest.approx(sum(cols) / len(cols))
        assert region.centroid[1] == pytest.approx(sum(rows) / len(rows))
        assert region.neighbors == tuple(sorted(want["neighbors"]))
        assert region.touches_background is want["touches"]
        only_one = len(want["neighbors"]) == 1 and not want["touches"]
        assert region.enclosed_by == (next(iter(want["neighbors"])) if only_one else None)
        assert region.color == (region.id - 1, 0, 256 - region.id)
    for region in regions:  # neighbourhood is mutual
        for other in region.neighbors:
            assert region.id in regions[other - 1].neighbors


@st.composite
def nested_maps(draw):
    """A label map built like a drawing with eyes: one big body (region 1) and
    on it one to three "nests" - boxes sitting one inside the other, each a
    pixel smaller all round - sometimes crossed by a thin line, sometimes with
    a see-through hole, and often with a "wing": a box with another box in it,
    stuck on the body's right side out on the paper.  With random kinds, the
    rings become strokes to look through, solid bands, or a mixture."""
    nests = draw(st.integers(1, 3))
    cell_w = draw(st.integers(8, 10))
    inner_h = draw(st.integers(10, 14))
    margin = draw(st.integers(0, 1))
    wing = draw(st.booleans())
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
        box = (margin, left, margin + inner_h, left + cell_w)
        first_step = draw(st.integers(1, 2))
        for depth in range(draw(st.integers(1, 4))):
            step = first_step if depth == 0 else 1
            box = (box[0] + step, box[1] + step, box[2] - step, box[3] - step)
            if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                break
            rid += 1
            lab[box[0] : box[2], box[1] : box[3]] = rid
    if draw(st.integers(0, 3)) == 0:  # a thin line drawn across everything in its way
        rid += 1
        row = draw(st.integers(0, h - 1))
        start = draw(st.integers(0, w - 2))
        lab[row, start : draw(st.integers(start + 1, w))] = rid
    if draw(st.integers(0, 3)) == 0:  # a see-through hole
        lab[draw(st.integers(1, h - 2)), draw(st.integers(1, w - 2))] = 0
    present = [int(v) for v in np.unique(lab) if v != 0]
    lut = np.zeros(256, dtype=np.uint8)
    for new, old in enumerate(present, start=1):
        lut[old] = new
    return lut[lab]


any_label_map = st.one_of(label_maps(), nested_maps(), nested_maps())
kind_entries = st.sampled_from(
    [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.OUTLINE, RegionKind.DETAIL, "fill", "outline", "outline", "detail"]
)


def inside_by_walking(lab: np.ndarray, kinds) -> dict[int, int | None]:
    """``Region.inside`` worked out straight from its wording: walk from the
    region's neighbours on through every stroke that hangs together with them,
    note whether the paper was touched and which solid regions were met."""
    facts = slow_but_obvious_regions(lab)
    stroke = {rid: RegionKind(kinds[rid - 1]) is RegionKind.OUTLINE for rid in facts}
    answer: dict[int, int | None] = {}
    for rid, rec in facts.items():
        if stroke[rid]:
            answer[rid] = None
            continue
        reaches_paper = rec["touches"]
        met = set(rec["neighbors"])
        to_visit = [other for other in rec["neighbors"] if stroke[other]]
        walked: set[int] = set()
        while to_visit:
            current = to_visit.pop()
            if current in walked:
                continue
            walked.add(current)
            reaches_paper = reaches_paper or facts[current]["touches"]
            met |= facts[current]["neighbors"]
            to_visit.extend(other for other in facts[current]["neighbors"] if stroke[other])
        solids = {other for other in met if not stroke[other] and other != rid}
        answer[rid] = next(iter(solids)) if (not reaches_paper and len(solids) == 1) else None
    return answer


@settings(max_examples=300, **COMMON)
@given(lab=any_label_map, data=st.data())
def test_inside_matches_a_walk_through_the_outline_strokes(lab, data):
    n = int(lab.max())
    kinds = data.draw(st.lists(kind_entries, min_size=n, max_size=n))
    palette = [(5, 5, 5)] * n
    regions = derive_regions(lab, palette, kinds)
    expected = inside_by_walking(lab, kinds)
    for region in regions:
        assert region.kind is RegionKind(kinds[region.id - 1])
        assert region.inside == expected[region.id], f"region {region.id} of {n}, kinds {kinds}"
        if region.kind is RegionKind.OUTLINE:
            assert region.inside is None
        if region.inside is not None:
            assert region.inside != region.id
            assert not region.touches_background
            assert regions[region.inside - 1].kind is not RegionKind.OUTLINE
            for other in region.neighbors:  # all it borders is that region, and strokes
                assert other == region.inside or regions[other - 1].kind is RegionKind.OUTLINE
    if not any(r.kind is RegionKind.OUTLINE for r in regions):
        assert all(r.inside == r.enclosed_by for r in regions)  # no strokes to look through
    # kinds given as words or as RegionKind members: the very same records
    assert derive_regions(lab, palette, [RegionKind(k).value for k in kinds]) == regions
    assert derive_regions(lab, palette, tuple(RegionKind(k) for k in kinds)) == regions


@SOME
@given(lab=any_label_map, data=st.data())
def test_inside_depends_only_on_which_regions_are_outlines(lab, data):
    n = int(lab.max())
    kinds = data.draw(st.lists(st.sampled_from(list(RegionKind)), min_size=n, max_size=n))
    swap = {RegionKind.FILL: RegionKind.DETAIL, RegionKind.DETAIL: RegionKind.FILL, RegionKind.OUTLINE: RegionKind.OUTLINE}
    first = derive_regions(lab, data.draw(st.lists(colors, min_size=n, max_size=n)), kinds)
    second = derive_regions(lab, data.draw(st.lists(colors, min_size=n, max_size=n)), [swap[k] for k in kinds])
    assert [r.inside for r in first] == [r.inside for r in second]
    # and every other derived number is the same whatever the kinds are
    plain = derive_regions(lab, [(0, 0, 0)] * n)
    assert all(r.kind is RegionKind.FILL for r in plain)
    for with_kinds, without in zip(first, plain):
        for field in ("id", "area_px", "bbox", "centroid", "neighbors", "touches_background", "enclosed_by"):
            assert getattr(with_kinds, field) == getattr(without, field), field


@SOME
@given(lab=any_label_map, data=st.data())
def test_analysis_refuses_any_wrong_inside(lab, data):
    n = int(lab.max())
    kinds = data.draw(st.lists(st.sampled_from(list(RegionKind)), min_size=n, max_size=n))
    kinds[data.draw(st.integers(0, n - 1))] = RegionKind.FILL
    good = SketchAnalysis.from_labels(lab, [(1, 2, 3)] * n, kinds)
    index = data.draw(st.integers(0, n - 1))
    right = good.regions[index].inside
    wrong = data.draw(st.sampled_from([value for value in [None, *range(1, n + 1)] if value != right]))
    regions = list(good.regions)
    regions[index] = regions[index].model_copy(update={"inside": wrong})
    with pytest.raises(ValueError):
        SketchAnalysis(width=good.width, height=good.height, labels=lab, regions=tuple(regions))


@SOME
@given(lab=any_label_map, data=st.data())
def test_from_labels_always_gives_a_consistent_analysis(lab, data):
    n = int(lab.max())
    kinds = data.draw(st.lists(st.sampled_from(list(RegionKind)), min_size=n, max_size=n))
    kinds[data.draw(st.integers(0, n - 1))] = RegionKind.FILL
    palette = data.draw(st.lists(colors, min_size=n, max_size=n))
    as_given = [k.value if data.draw(st.booleans()) else k for k in kinds]  # words or members
    analysis = SketchAnalysis.from_labels(lab, palette, as_given)
    assert (analysis.height, analysis.width) == lab.shape
    assert np.array_equal(analysis.labels, lab)
    assert [r.kind for r in analysis.regions] == kinds
    assert all(isinstance(r.kind, RegionKind) for r in analysis.regions)
    assert [r.inside for r in analysis.regions] == [inside_by_walking(lab, kinds)[i] for i in range(1, n + 1)]
    assert [r.color for r in analysis.regions] == palette
    assert analysis.silhouette_area_px == int(np.count_nonzero(lab))
    rows, cols = np.nonzero(lab)
    assert analysis.silhouette_bbox == (cols.min(), rows.min(), cols.max(), rows.max())
    assert 0.0 <= analysis.symmetry <= 1.0
    for region in analysis.regions:
        assert analysis.region(region.id) == region
    # building it by hand from its own parts is accepted
    SketchAnalysis(width=analysis.width, height=analysis.height, labels=lab, regions=analysis.regions)
    # and it survives a trip through JSON
    again = SketchAnalysis.model_validate_json(analysis.model_dump_json())
    assert np.array_equal(again.labels, analysis.labels) and again.regions == analysis.regions


@SOME
@given(lab=label_maps())
def test_symmetry_property(lab):
    n = int(lab.max())
    palette = [(9, 9, 9)] * n
    plain = SketchAnalysis.from_labels(lab, palette)
    flipped = SketchAnalysis.from_labels(lab[:, ::-1], palette)
    assert flipped.symmetry == pytest.approx(plain.symmetry)  # mirror image: same score
    assert flipped.silhouette_area_px == plain.silhouette_area_px

    both = np.concatenate([lab, lab[:, ::-1]], axis=1)  # a shape next to its mirror image
    if both.shape[1] <= MAX_RASTER:
        assert SketchAnalysis.from_labels(both, palette).symmetry == pytest.approx(1.0)


@SOME
@given(lab=label_maps(), data=st.data())
def test_analysis_refuses_any_wrong_area(lab, data):
    n = int(lab.max())
    good = SketchAnalysis.from_labels(lab, [(1, 2, 3)] * n)
    index = data.draw(st.integers(0, n - 1))
    delta = data.draw(st.integers(-3, 3).filter(lambda d: d != 0))
    regions = list(good.regions)
    wrong_area = regions[index].area_px + delta
    assume(wrong_area >= 1)
    regions[index] = regions[index].model_copy(update={"area_px": wrong_area})
    with pytest.raises(ValueError):
        SketchAnalysis(width=good.width, height=good.height, labels=lab, regions=tuple(regions))


@MANY
@given(data=st.data())
def test_derive_regions_and_from_labels_only_ever_raise_value_error(data):
    labels = data.draw(
        st.one_of(
            junk_objects,
            st.text(max_size=5),
            st.binary(max_size=5),
            hnp.arrays(
                st.sampled_from(_DTYPES),
                hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=12),
            ),
            hnp.arrays(np.uint8, st.tuples(st.integers(1, 12), st.integers(1, 12)), elements=st.integers(0, 40)),
            st.lists(st.lists(st.integers(-2, 40) | st.floats(-2, 40), min_size=0, max_size=5), max_size=5),
        )
    )
    palette = data.draw(st.lists(colors | st.tuples(st.integers(-5, 300), channel, channel), max_size=6))
    for build in (derive_regions, SketchAnalysis.from_labels):
        try:
            built = build(labels, palette)
        except ValueError:
            continue
        regions = built if isinstance(built, tuple) else built.regions
        assert 1 <= len(regions) <= MAX_REGIONS
        assert len(regions) == len(palette)


@MANY
@given(
    work_size=st.integers(-10, 600),
    max_colors=st.integers(-3, 20),
    background=st.none() | st.tuples(st.integers(-5, 260), st.integers(-5, 260), st.integers(-5, 260)),
    background_tolerance=st.integers(-5, 300),
    min_region_fraction=st.floats(-0.5, 0.5, allow_nan=False),
    close_gaps_px=st.integers(-3, 12),
    gap_ratio=st.floats(-0.3, 0.9, allow_nan=False),
    keep_picture=st.booleans(),
)
def test_options_are_either_refused_or_within_their_limits(
    work_size, max_colors, background, background_tolerance, min_region_fraction, close_gaps_px, gap_ratio, keep_picture
):
    fields = dict(
        work_size=work_size,
        max_colors=max_colors,
        background=background,
        background_tolerance=background_tolerance,
        min_region_fraction=min_region_fraction,
        close_gaps_px=close_gaps_px,
        gap_ratio=gap_ratio,
        keep_picture=keep_picture,
    )
    should_pass = (
        16 <= work_size <= MAX_RASTER
        and 1 <= max_colors <= 16
        and (background is None or all(0 <= ch <= 255 for ch in background))
        and 1 <= background_tolerance <= 255
        and 0.0 <= min_region_fraction <= 0.2
        and 0 <= close_gaps_px <= 8
        and 0.0 <= gap_ratio <= 0.5
    )
    if should_pass:
        options = SketchOptions(**fields)
        assert options.model_dump() == fields
    else:
        with pytest.raises(ValidationError):
            SketchOptions(**fields)


# ==========================================================================
# Revision 3: layers, the picture, layer boxes, base ids, row_solidity
# ==========================================================================
def boxes_inside(height: int, width: int):
    """A strategy for a box (col_min, row_min, col_max, row_max) inside a raster."""
    return st.tuples(st.integers(0, width - 1), st.integers(0, height - 1)).flatmap(
        lambda corner: st.tuples(
            st.just(corner[0]), st.just(corner[1]), st.integers(corner[0], width - 1), st.integers(corner[1], height - 1)
        )
    )


@SOME
@given(lab=any_label_map, data=st.data())
def test_from_labels_takes_any_valid_layers_picture_boxes_and_base_ids(lab, data):
    n = int(lab.max())
    height, width = lab.shape
    layers = data.draw(st.lists(st.integers(0, MAX_LAYERS), min_size=n, max_size=n))
    scale = data.draw(st.integers(1, MAX_PICTURE_SCALE))
    seed = data.draw(st.integers(0, 2**32 - 1))
    picture = np.random.default_rng(seed).integers(0, 256, size=(height * scale, width * scale, 3), dtype=np.uint8)
    count = data.draw(st.sampled_from([0]) | st.integers(max(layers) + 1, MAX_LAYERS + 1))
    boxes = data.draw(st.lists(st.none() | boxes_inside(height, width), min_size=count, max_size=count))
    base_regions = [i + 1 for i, layer in enumerate(layers) if layer == 0]
    one_id = st.none() | st.sampled_from(base_regions) if base_regions else st.none()
    base_ids = data.draw(st.lists(one_id, max_size=MAX_REGIONS))

    analysis = SketchAnalysis.from_labels(
        lab, [(9, 9, 9)] * n, layers=layers, picture=picture, layer_boxes=boxes, base_ids=base_ids
    )
    assert [r.layer for r in analysis.regions] == layers
    assert analysis.regions == derive_regions(lab, [(9, 9, 9)] * n, None, layers)
    assert np.array_equal(analysis.picture, picture) and analysis.picture_scale == scale
    assert analysis.layer_boxes == tuple(boxes) and analysis.base_ids == tuple(base_ids)
    assert analysis.base_box == (boxes[0] if boxes and boxes[0] is not None else analysis.silhouette_bbox)
    assert 0.0 <= analysis.row_solidity <= 1.0
    # building it again from its own parts is accepted
    SketchAnalysis(
        width=width, height=height, labels=lab, regions=analysis.regions, picture=picture,
        layer_boxes=analysis.layer_boxes, base_ids=analysis.base_ids,
    )  # fmt: skip
    # the picture never goes into a dict or into JSON; everything else comes back
    assert "picture" not in analysis.model_dump() and "picture" not in analysis.model_dump(mode="json")
    again = SketchAnalysis.model_validate_json(analysis.model_dump_json())
    assert again.picture is None and again.picture_scale is None
    assert again.regions == analysis.regions and np.array_equal(again.labels, analysis.labels)
    assert again.layer_boxes == analysis.layer_boxes and again.base_ids == analysis.base_ids


BOOKKEEPING_FAULTS = [
    "layer_below_zero",
    "layer_above_the_limit",
    "layer_without_a_box",
    "box_outside",
    "box_reversed",
    "too_many_boxes",
    "base_id_of_no_region",
    "base_id_of_an_item",
    "too_many_base_ids",
    "picture_scale_too_large",
    "picture_one_row_off",
    "picture_one_column_off",
    "picture_channels",
    "picture_values",
]


@MANY
@given(lab=label_maps(), fault=st.sampled_from(BOOKKEEPING_FAULTS), data=st.data())
def test_analysis_refuses_any_bookkeeping_that_breaks_an_invariant(lab, fault, data):
    n = int(lab.max())
    height, width = lab.shape
    palette = [(9, 9, 9)] * n
    index = data.draw(st.integers(0, n - 1))
    layers: list = [0] * n
    kwargs: dict = {}
    if fault == "layer_below_zero":
        layers[index] = data.draw(st.integers(-50, -1))
    elif fault == "layer_above_the_limit":
        layers[index] = data.draw(st.integers(MAX_LAYERS + 1, 300))
    elif fault == "layer_without_a_box":
        layers[index] = data.draw(st.integers(1, MAX_LAYERS))
        kwargs["layer_boxes"] = [None] * data.draw(st.integers(1, layers[index]))
    elif fault == "box_outside":
        good = data.draw(boxes_inside(height, width))
        side = data.draw(st.integers(0, 3))
        far = data.draw(st.integers(1, 40))
        bad = list(good)
        bad[side] = (-far, -far, width - 1 + far, height - 1 + far)[side]
        kwargs["layer_boxes"] = data.draw(st.permutations([tuple(bad), good, None]))
    elif fault == "box_reversed":
        assume(width > 1 and height > 1)
        c0, c1 = sorted(data.draw(st.lists(st.integers(0, width - 1), min_size=2, max_size=2, unique=True)))
        r0, r1 = sorted(data.draw(st.lists(st.integers(0, height - 1), min_size=2, max_size=2, unique=True)))
        kwargs["layer_boxes"] = [data.draw(st.sampled_from([(c1, r0, c0, r1), (c0, r1, c1, r0)]))]
    elif fault == "too_many_boxes":
        kwargs["layer_boxes"] = [None] * data.draw(st.integers(MAX_LAYERS + 2, MAX_LAYERS + 10))
    elif fault == "base_id_of_no_region":
        wrong = data.draw(st.integers(-5, 0) | st.integers(n + 1, n + 40))
        kwargs["base_ids"] = data.draw(st.permutations([wrong, None, 1]))
    elif fault == "base_id_of_an_item":
        layers[index] = data.draw(st.integers(1, MAX_LAYERS))
        kwargs["base_ids"] = data.draw(st.permutations([index + 1, None]))
    elif fault == "too_many_base_ids":
        kwargs["base_ids"] = [None] * data.draw(st.integers(MAX_REGIONS + 1, MAX_REGIONS + 8))
    elif fault == "picture_scale_too_large":
        scale = data.draw(st.integers(MAX_PICTURE_SCALE + 1, MAX_PICTURE_SCALE + 3))
        kwargs["picture"] = np.zeros((height * scale, width * scale, 3), dtype=np.uint8)
    elif fault == "picture_one_row_off":
        scale = data.draw(st.integers(1, MAX_PICTURE_SCALE))
        kwargs["picture"] = np.zeros((height * scale + data.draw(st.sampled_from([-1, 1])), width * scale, 3), dtype=np.uint8)
    elif fault == "picture_one_column_off":
        scale = data.draw(st.integers(1, MAX_PICTURE_SCALE))
        kwargs["picture"] = np.zeros((height * scale, width * scale + data.draw(st.sampled_from([-1, 1])), 3), dtype=np.uint8)
    elif fault == "picture_channels":
        kwargs["picture"] = np.zeros((height, width, data.draw(st.sampled_from([1, 2, 4, 5]))), dtype=np.uint8)
    elif fault == "picture_values":
        bad_value = data.draw(st.sampled_from([-1, 256, 1000, 0.5, float("nan"), float("inf")]))
        kwargs["picture"] = np.full((height, width, 3), bad_value, dtype=np.float64)
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(lab, palette, layers=layers, **kwargs)
    # and the very same map is accepted without the fault
    SketchAnalysis.from_labels(lab, palette, layers=[0] * n, layer_boxes=[None], base_ids=[1, None])


def slow_row_solidity(lab: np.ndarray) -> float:
    """The contract's wording, row by row: of the rows of the drawing's
    bounding box, the share in which the drawing is one unbroken run."""
    drawn_rows = [r for r in range(lab.shape[0]) if lab[r].any()]
    top, bottom = drawn_rows[0], drawn_rows[-1]
    solid = 0
    for r in range(top, bottom + 1):
        cells = [bool(v) for v in lab[r]]
        if not any(cells):
            continue  # nothing drawn in this row: no run at all
        first = cells.index(True)
        last = len(cells) - 1 - cells[::-1].index(True)
        solid += all(cells[first : last + 1])
    return solid / (bottom - top + 1)


@MANY
@given(lab=any_label_map)
def test_row_solidity_matches_a_row_by_row_count(lab):
    n = int(lab.max())
    palette = [(9, 9, 9)] * n
    analysis = SketchAnalysis.from_labels(lab, palette)
    assert analysis.row_solidity == pytest.approx(slow_row_solidity(lab))
    assert 0.0 <= analysis.row_solidity <= 1.0
    # a mirror image is as solid; so is the same shape in one colour
    assert SketchAnalysis.from_labels(lab[:, ::-1], palette).row_solidity == pytest.approx(analysis.row_solidity)
    assert SketchAnalysis.from_labels((lab > 0).astype(np.uint8), [(9, 9, 9)]).row_solidity == pytest.approx(analysis.row_solidity)
    # layers and kinds do not matter
    layered = SketchAnalysis.from_labels(lab, palette, layers=[i % (MAX_LAYERS + 1) for i in range(n)])
    assert layered.row_solidity == analysis.row_solidity and layered.symmetry == analysis.symmetry


layer_strategy = st.builds(
    SketchLayer,
    source=st.just("item.png"),
    under=st.booleans(),
    erase=st.booleans(),
    x=st.floats(-1.0, 2.0, allow_nan=False),
    y=st.floats(-1.0, 2.0, allow_nan=False),
    scale=st.floats(0.05, 4.0, allow_nan=False),
    rotate_deg=st.floats(-360.0, 360.0, allow_nan=False),
    flip=st.booleans(),
)


@MANY
@given(
    x=st.floats(-3, 4, allow_nan=False),
    y=st.floats(-3, 4, allow_nan=False),
    scale=st.floats(-1, 6, allow_nan=False),
    rotate_deg=st.floats(-720, 720, allow_nan=False),
    under=st.booleans(),
    erase=st.booleans(),
    flip=st.booleans(),
)
def test_sketch_layers_are_either_refused_or_within_their_limits(x, y, scale, rotate_deg, under, erase, flip):
    fields = dict(under=under, erase=erase, x=x, y=y, scale=scale, rotate_deg=rotate_deg, flip=flip)
    should_pass = -1.0 <= x <= 2.0 and -1.0 <= y <= 2.0 and 0.05 <= scale <= 4.0 and -360.0 <= rotate_deg <= 360.0
    if should_pass:
        layer = SketchLayer(source="item.png", **fields)
        assert layer.model_dump(exclude={"source"}) == fields
    else:
        with pytest.raises(ValidationError):
            SketchLayer(source="item.png", **fields)


# ==========================================================================
# Revision 3: analyze_layers()
# ==========================================================================
def small_base() -> np.ndarray:
    """A green block on a white 40 x 40 page."""
    page = np.full((40, 40, 3), 255, dtype=np.uint8)
    page[8:32, 12:28] = (40, 180, 80)
    return page


@st.composite
def small_items(draw):
    """A page with one block of a clear colour, and where to put it."""
    height, width = draw(st.integers(12, 40)), draw(st.integers(12, 40))
    paper = draw(st.sampled_from([(255, 255, 255), (250, 246, 235), (30, 30, 40)]))
    ink = draw(colors.filter(lambda c: sum((a - b) ** 2 for a, b in zip(c, paper)) > 130**2))
    page = np.full((height, width, 3), paper, dtype=np.uint8)
    top, left = draw(st.integers(1, height - 8)), draw(st.integers(1, width - 8))
    bottom, right = draw(st.integers(top + 6, height - 1)), draw(st.integers(left + 6, width - 1))
    page[top:bottom, left:right] = ink
    return draw(
        st.builds(
            SketchLayer,
            source=st.just(page),
            under=st.booleans(),
            erase=st.sampled_from([False, False, False, True]),
            x=st.floats(-1.0, 2.0, allow_nan=False),
            y=st.floats(-1.0, 2.0, allow_nan=False),
            scale=st.floats(0.05, 4.0, allow_nan=False),
            rotate_deg=st.floats(-360.0, 360.0, allow_nan=False),
            flip=st.booleans(),
        )
    )


def layers_outcome(base, extras, options):
    try:
        return "ok", analyze_layers(base, extras, options)
    except SketchEmptyError as exc:
        assert str(exc).strip(), "an error needs a message"
        return "empty", exc


@SOME
@given(extras=st.lists(small_items(), max_size=3), work_size=st.integers(16, 56), keep_picture=st.booleans())
def test_layers_any_placement_gives_a_valid_stack_or_an_empty_one(kit, extras, work_size, keep_picture):
    options = SketchOptions(work_size=work_size, keep_picture=keep_picture)
    base = small_base()
    kind, result = layers_outcome(base, extras, options)
    if kind == "empty":
        assert any(layer.erase for layer in extras), "nothing was rubbed out, yet nothing is left"
        return
    kit.check_guarantees(result, options, extras=extras)
    assert len(result.base_ids) == 1  # the base read alone is one region
    if not any(layer.erase for layer in extras):
        # nothing rubs out, and the items cannot hide all of the base unless they lie on top of it
        if all(layer.under for layer in extras):
            assert result.base_ids[0] is not None
    assert np.array_equal(base, small_base())  # the source is never modified


@FEW
@given(extras=st.lists(small_items(), min_size=1, max_size=3), work_size=st.integers(16, 48))
def test_layers_same_inputs_same_result(kit, extras, work_size):
    options = SketchOptions(work_size=work_size)
    first_kind, first = layers_outcome(small_base(), extras, options)
    second_kind, second = layers_outcome(small_base(), list(extras), options)
    third_kind, third = layers_outcome(small_base(), tuple(layer.model_copy() for layer in extras), options)
    assert first_kind == second_kind == third_kind
    if first_kind == "ok":
        kit.assert_identical(first, second)
        kit.assert_identical(first, third)


@FEW
@given(
    x=st.floats(0.3, 0.7),
    y=st.floats(0.3, 0.7),
    scale=st.floats(0.5, 1.1),
    rotate_deg=st.floats(-360.0, 360.0) | st.sampled_from([0.0, 90.0, 180.0, 270.0, -90.0]),
    flip=st.booleans(),
    left=st.integers(20, 140),
    top=st.integers(20, 140),
)
def test_layers_an_item_on_top_lands_where_the_layer_says(kit, x, y, scale, rotate_deg, flip, left, top):
    box = (left, top, left + 40, top + 30)  # where the item is drawn on its own 200 x 200 page
    layer = SketchLayer(source=kit.item_picture(box), x=x, y=y, scale=scale, rotate_deg=rotate_deg, flip=flip)
    options = SketchOptions(work_size=96)
    result = analyze_layers(kit.body_picture(), [layer], options)
    kit.check_guarantees(result, options, extras=[layer])
    items = [r for r in result.regions if r.layer == 1]
    assert len(items) == 1 and kit.nearest(items[0].color) == "red"
    centre = kit.placed((left + 20, top + 15), (200, 200), (200, 200), layer)
    col, row = kit.stack_spot(result, kit.BODY_BOX, *centre)
    assert abs(items[0].centroid[0] + 0.5 - col) <= 3 and abs(items[0].centroid[1] + 0.5 - row) <= 3, (
        f"the item is at {items[0].centroid}, expected about ({col:.1f}, {row:.1f})"
    )
    per_pixel = kit.stack_scale(result, kit.BODY_BOX)
    assert items[0].area_px == pytest.approx(1200 * scale**2 * per_pixel**2, rel=0.25)


_BODY_ALONE: dict = {}
_STACK_WORDS: dict = {}


def body_alone(kit, options):
    """The standard body read without items (worked out once per working size)."""
    if options.work_size not in _BODY_ALONE:
        _BODY_ALONE[options.work_size] = analyze(kit.body_picture(), options)
    return _BODY_ALONE[options.work_size]


def stack_words(kit) -> tuple[set, set]:
    """How this module words two warnings about a stack, numbers taken out
    (worked out once, from the standard body with a block of 30 x 30):

    * "the piece is read coarser" (rule A8) - what a stack that clearly does
      not fit the limit says and the same block worn close to the piece does
      not;
    * "this extra has nothing to show" (A6) - what a blank page, a block hidden
      behind the body and a block that is completely rubbed out bring."""
    if not _STACK_WORDS:
        options = SketchOptions(work_size=96)
        base, block = kit.body_picture(), (85, 85, 115, 115)
        alone = body_alone(kit, options)
        # (worn close: beside the body, apart from it, and the two together no longer than the body alone)
        near = analyze_layers(base, [SketchLayer(source=kit.item_picture(block), x=0.8)], options)
        coarser: set = set()
        for place in ({"x": 2.0}, {"y": -1.0}, {"x": -1.0, "y": 2.0}):
            far = analyze_layers(base, [SketchLayer(source=kit.item_picture(block), **place)], options)
            coarser.update(kit.plain_warning(text) for text in kit.said_beyond(far, alone, near))
        nothing: set = set()
        rubber = SketchLayer(source=kit.item_picture((70, 75, 130, 125), kit.BLACK), x=0.85, erase=True)
        for extras in (
            [SketchLayer(source=kit.canvas(50, 50))],
            [SketchLayer(source=kit.item_picture(block), under=True)],
            [SketchLayer(source=kit.item_picture(block), x=0.85), rubber],
        ):
            nothing.update(kit.plain_warning(text) for text in kit.said_beyond(analyze_layers(base, extras, options), alone, near))
        _STACK_WORDS["coarser"], _STACK_WORDS["nothing"] = coarser, nothing
    return _STACK_WORDS["coarser"], _STACK_WORDS["nothing"]


@FEW
@given(
    side=st.sampled_from(["left", "right", "above", "below"]),
    away=st.floats(0.0, 1.0),
    along=st.floats(0.2, 0.8),
    scale=st.floats(0.8, 1.5),
    rotate_deg=st.sampled_from([0.0, 90.0, 180.0, 270.0, -90.0]) | st.floats(-360.0, 360.0),
    flip=st.booleans(),
    under=st.booleans(),
)
def test_layers_an_item_placed_outside_the_canvas_is_kept_and_shown(kit, side, away, along, scale, rotate_deg, flip, under):
    # Revision 3.1: an extra is kept WHEREVER its placement puts it.  The item
    # is a 40 x 30 block in the middle of its 200 x 200 page, so it ends up
    # around (x * 200, y * 200) and never reaches further than 38 pixels from
    # there: from x = 1.2 on (or -0.2 back) all of it lies beside the canvas.
    far = 1.2 + 0.8 * away  # 1.2 .. 2.0, the limit of x and y
    x, y = {"right": (far, along), "left": (1 - far, along), "below": (along, far), "above": (along, 1 - far)}[side]
    box = (80, 85, 120, 115)
    layer = SketchLayer(source=kit.item_picture(box), x=x, y=y, scale=scale, rotate_deg=rotate_deg, flip=flip, under=under)
    there = kit.placed_box(box, (200, 200), (200, 200), layer)
    assert kit.outside_canvas(there, (200, 200))
    whole = kit.whole_box(kit.BODY_BOX, there)  # everything drawn, in canvas pixels
    options = SketchOptions(work_size=128)
    result = analyze_layers(kit.body_picture(), [layer], options)
    kit.check_guarantees(result, options, extras=[layer])
    # A8: the piece keeps the size it has on its own when all of this fits the
    # limit of a stack's raster; if not, the stack is scaled down to that limit
    alone = body_alone(kit, options)
    fits = kit.check_a8(result, alone, kit.BODY_BOX, whole, options)

    # the item is in the result, as its own drawing, where the placement puts it
    items = [r for r in result.regions if r.layer == 1]
    assert items, "the item placed outside the canvas is not in the result"
    assert kit.nearest(max(items, key=lambda r: r.area_px).color) == "red"
    wanted = kit.spread_box(result, whole, there)
    found = kit.mask_centre(kit.layer_mask(result, 1))
    assert abs(found[0] + 0.5 - (wanted[0] + wanted[2]) / 2) <= 2.5 and abs(found[1] + 0.5 - (wanted[1] + wanted[3]) / 2) <= 2.5, (
        f"the item is at {found}, expected in the middle of {tuple(round(v, 1) for v in wanted)}"
    )
    entry = result.layer_boxes[1]
    assert entry is not None, "A3: the item is shown but has no layer box"
    off = max(abs(entry[0] - wanted[0]), abs(entry[1] - wanted[1]), abs(entry[2] + 1 - wanted[2]), abs(entry[3] + 1 - wanted[3]))
    assert off <= 3.5, f"layer_boxes[1] is {entry}, expected about {tuple(round(v, 1) for v in wanted)}"

    # the base keeps its region (A4), beside the item
    assert len(result.base_ids) == 1 and result.base_ids[0] is not None
    body = result.region(result.base_ids[0])
    assert body.layer == 0 and kit.nearest(body.color) == "green"
    body_box = kit.spread_box(result, whole, kit.BODY_BOX)
    assert abs(body.centroid[0] + 0.5 - (body_box[0] + body_box[2]) / 2) <= 2.5
    assert abs(body.centroid[1] + 0.5 - (body_box[1] + body_box[3]) / 2) <= 2.5

    # nothing is said about extra 1 having nothing to show (A6 does not apply) ...
    told = kit.said_beyond(result, alone)
    coarser, nothing = stack_words(kit)
    assert not [text for text in told if kit.plain_warning(text) in nothing], told
    # ... and the warning of A8 comes exactly when the stack does not fit
    if fits is True:
        assert not [text for text in told if kit.plain_warning(text) in coarser], told
        assert not any(re.search(r"(?<!\d)1(?!\d)", text) or "first" in text.lower() for text in told), told
    elif fits is False:
        assert told, "A8: no warning says that the piece is read coarser"
    kit.check_stack_scale(result, kit.BODY_BOX)  # G12: counted in the base picture's pixels


placements = st.tuples(
    st.floats(-1.0, 2.0),  # x
    st.floats(-1.0, 2.0),  # y
    st.floats(0.6, 2.0),  # scale
    st.sampled_from([0.0, 90.0, 180.0, 270.0]) | st.floats(-180.0, 180.0),  # rotate_deg
    st.booleans(),  # flip
    st.booleans(),  # under
)


@SOME
@given(work_size=st.sampled_from([64, 80, 96, 128, 160]), items=st.lists(placements, min_size=1, max_size=2))
@example(work_size=64, items=[(0.5, 0.5, 1.0, 0.0, False, False)])  # on the piece
@example(work_size=96, items=[(0.95, 0.5, 1.0, 0.0, False, False)])  # across the edge of the canvas: fits
@example(work_size=96, items=[(2.0, 0.5, 1.0, 0.0, False, False)])  # far to the right: does not fit
@example(work_size=128, items=[(0.5, -1.0, 2.0, 90.0, True, True), (0.5, 0.1, 0.6, 0.0, False, False)])
@example(work_size=160, items=[(-0.1, 0.5, 1.0, 0.0, False, True), (1.1, 0.5, 1.0, 0.0, False, False)])  # on both sides: fits
def test_A8_a_piece_keeps_its_size_or_the_whole_stack_is_scaled_to_the_limit(kit, work_size, items):
    """Rule A8 for one or two items put anywhere the limits of ``x`` and ``y``
    allow, at any size and angle, on top or behind.  When everything drawn
    clearly fits the limit of a stack's raster at the base's own resolution,
    the piece is as large as on its own and nothing says it is read coarser;
    when it clearly does not fit, the raster is as large as the limit allows
    and a warning says so.  (Close to the limit nothing is asserted but the
    limit itself and the margin.)"""
    box = (80, 85, 120, 115)  # a 40 x 30 block in the middle of its 200 x 200 page
    colours = (kit.RED, kit.PURPLE)
    layers = [
        SketchLayer(source=kit.item_picture(box, colours[k]), x=x, y=y, scale=scale, rotate_deg=rotate_deg, flip=flip, under=under)
        for k, (x, y, scale, rotate_deg, flip, under) in enumerate(items)
    ]
    whole = kit.whole_box(kit.BODY_BOX, *[kit.placed_box(box, (200, 200), (200, 200), layer) for layer in layers])
    options = SketchOptions(work_size=work_size)
    alone = body_alone(kit, options)
    result = analyze_layers(kit.body_picture(), layers, options)
    kit.check_guarantees(result, options, extras=layers)
    assert max(result.width, result.height) <= min(MAX_RASTER, STACK_GROW * work_size)

    fits = kit.check_a8(result, alone, kit.BODY_BOX, whole, options)
    coarser, nothing = stack_words(kit)
    told = kit.said_beyond(result, alone)
    if fits is True:
        assert not [text for text in told if kit.plain_warning(text) in coarser], f"A8: the stack fits, yet: {told}"
    elif fits is False:
        # (a block hidden behind the body or under the other block has "nothing to show": that is A6, not this)
        assert [text for text in told if kit.plain_warning(text) not in nothing], (
            f"A8: no warning says that the piece is read coarser: {result.warnings}"
        )
    kit.check_stack_scale(result, kit.BODY_BOX)  # G12: the reduction is counted in the base picture's pixels


# ---- revision 3.1, rule A9: paper between pictures stays paper -------------------------------------
_PIECES_ALONE: dict = {}


def piece_alone(base, block, options):
    """A block analysed on its own (worked out once per block and working size)."""
    key = (base.shape, tuple(block), options.work_size)
    if key not in _PIECES_ALONE:
        _PIECES_ALONE[key] = analyze(base, options)
    return _PIECES_ALONE[key]


@st.composite
def bracket_scenes(draw):
    """What ``kit.bracket_scene`` needs for a block with a bracket on one of
    its four sides - on a 200 x 200 canvas, everything in even numbers (so
    that the item can also be drawn half or twice the size on its own page)."""
    side = draw(st.sampled_from(["right", "left", "above", "below"]))
    across = 2 * draw(st.integers(20, 35))  # the block: 40..70 across,
    along = 2 * draw(st.integers(60, 75))  # 120..150 long
    near = 2 * draw(st.integers(8, 15))  # its distance from the canvas edge behind it,
    start = 2 * draw(st.integers(5, 12))  # and from the edge at its end
    thick = draw(st.sampled_from([10, 12, 16]))
    deep = 2 * draw(st.integers(25, min(42, (200 - near - across) // 2)))
    inset = 2 * draw(st.integers(1, 8))
    size_of_paper = min(deep - thick, along - 2 * inset - 2 * thick)  # the D of rule G13
    # the way out: no wider than a fifth of D, which is what G13 closes in one drawing
    way_out = draw(st.sampled_from([gap for gap in (-8, -4, 0, 0, 2, 4, 6, 8) if gap <= 0.2 * size_of_paper]))
    block = {
        "right": (near, start, near + across, start + along),
        "left": (200 - near - across, start, 200 - near, start + along),
        "below": (start, near, start + along, near + across),
        "above": (start, 200 - near - across, start + along, 200 - near),
    }[side]
    return dict(
        block=block,
        side=side,
        deep=deep,
        thick=thick,
        gap=way_out,
        inset=inset,
        under=draw(st.booleans()),
        flip=draw(st.booleans()) if side in ("left", "right") else False,
        times=draw(st.sampled_from([1, 1, 2, 0.5])),
    ), size_of_paper


@FEW
@given(scene=bracket_scenes(), work_size=st.sampled_from([48, 64, 96, 128]))
@example(scene=(dict(block=(40, 30, 100, 170), side="right", deep=75, thick=15, gap=6, inset=10), 60), work_size=64)
@example(scene=(dict(block=(100, 30, 160, 170), side="left", deep=74, thick=16, gap=-8, inset=10, under=True, times=0.5), 58), work_size=96)
@example(scene=(dict(block=(30, 120, 170, 180), side="above", deep=70, thick=10, gap=0, inset=4, times=2), 60), work_size=128)
def test_A9_paper_between_a_piece_and_an_item_beside_it_is_never_enclosed(kit, scene, work_size):
    """Rule A9 for a block with a bracket on any of its four sides - in front
    of it or behind it, its arms short of the block, touching it or reaching
    into it, drawn at the canvas's own size, half of it or twice.  The two only
    TOGETHER surround the paper between them, and the way out is narrow enough
    that G13 would enclose it in one drawing; in a stack it stays paper: no
    region there, none of a paper's colour, every region inside its own
    picture's box, no picture larger than it is on its own, and no warning
    about an opening."""
    how, size_of_paper = scene
    built = kit.bracket_scene(**how)
    assert how["gap"] <= 0.8 * 0.25 * size_of_paper and built.inner == size_of_paper
    options = SketchOptions(work_size=work_size)
    alone = piece_alone(built.base, built.base_box, options)
    result = analyze_layers(built.base, built.layers, options)
    kit.check_guarantees(result, options, extras=built.layers)
    kit.check_paper_between(result, built, alone, kit.opening_words(analyze, analyze_layers))


SLIDES = settings(max_examples=8, **COMMON)


@SLIDES
@given(
    work_size=st.sampled_from([48, 64, 96]),
    opens=st.sampled_from(["left", "right"]),
    under=st.booleans(),
    step=st.integers(12, 17),
    start=st.integers(0, 9),
    half_deep=st.integers(22, 30),
    half_high=st.integers(28, 48),
    middle=st.integers(85, 115),
)
@example(work_size=64, opens="left", under=False, step=12, start=0, half_deep=30, half_high=40, middle=100)
@example(work_size=96, opens="right", under=True, step=13, start=5, half_deep=26, half_high=46, middle=90)
def test_A9_sliding_an_item_sideways_past_the_piece_nothing_jumps(kit, work_size, opens, under, step, start, half_deep, half_high, middle):
    """A bracket slides sideways across a tall block in small steps, in front
    of the block or behind it.  On the way its hollow comes to lie across the
    block's edge, so that bracket and block TOGETHER close a ring around a
    patch of paper.  At every step (rule A9): the block and the bracket each
    take as many pixels as is still to be seen of them - worked out from the
    pictures themselves - and never more; the paper in the hollow is paper;
    the block stays the piece's main region, of its colour and kind; and
    nothing is said about an opening.  So neither the piece's regions nor the
    count of drawn pixels can jump when the ring closes."""
    thick = 12
    block = (70, 30, 130, 170)  # (60 by 140: a solid shape, not a stroke - so it is FILL whatever lies across it, G7)
    base = kit.body_picture(box=block)
    options = SketchOptions(work_size=work_size)
    alone = piece_alone(base, block, options)
    assert alone.regions[0].kind is RegionKind.FILL
    page = kit.bracket_picture((100 - half_deep, 100 - half_high, 100 + half_deep, 100 + half_high), thick, opens)
    on_page = (page != 255).any(axis=2)
    solid = np.zeros((200, 200), dtype=bool)
    solid[block[1] : block[3], block[0] : block[2]] = True
    opening = kit.opening_words(analyze, analyze_layers)
    closed_rings = 0
    for centre in range(block[0] - half_deep - 8 + start, block[2] + half_deep + 9, step):
        layer = SketchLayer(source=page, x=centre / 200, y=middle / 200, under=under)
        result = analyze_layers(base, [layer], options)
        kit.check_guarantees(result, options, extras=[layer])
        kit.check_regions_in_their_boxes(result)
        # what is to be seen of each picture, on the canvas itself (the bracket never leaves the canvas)
        assert half_deep <= centre <= 200 - half_deep, "the test's own arithmetic"
        item = np.roll(on_page, (middle - 100, centre - 100), axis=(0, 1))
        seen = (solid, item & ~solid) if under else (solid & ~item, item)
        for number, mask in enumerate(seen):
            least, most = kit.drawn_in_stack(result, block, *kit.drawn_facts(mask))
            area = kit.layer_area(result, number)
            assert least <= area <= most, (
                f"A9: with the bracket at {centre}, {'the block' if number == 0 else 'the bracket'} shows {int(mask.sum())} canvas pixels "
                f"- {least:.0f} to {most:.0f} working pixels - yet its regions take {area}"
            )
            assert len([r for r in result.regions if r.layer == number]) <= kit.count_blobs(mask)
        # the paper in the bracket's hollow, on either side of the block
        hollow_left = centre - half_deep if opens == "left" else centre - half_deep + thick
        hollow_right = centre + half_deep - thick if opens == "left" else centre + half_deep
        rows = (middle - half_high + thick, middle + half_high - thick)
        for left, right in ((hollow_left, min(hollow_right, block[0])), (max(hollow_left, block[2]), hollow_right)):
            if right - left < 8:
                continue
            patch = kit.paper_in(result, block, (left, rows[0], right, rows[1]))
            assert not patch.any(), f"A9: with the bracket at {centre}, the paper in its hollow beside the block became part of the model"
            ringed = (left >= block[2] and opens == "left") or (right <= block[0] and opens == "right")
            closed_rings += bool(ringed and patch.size)
        # the piece: its main region is the block, as on its own
        body = max((r for r in result.regions if r.layer == 0), key=lambda r: r.area_px)
        assert kit.nearest(body.color) == "green" and body.kind is RegionKind.FILL
        assert result.base_ids == (body.id,)
        assert not [text for text in result.warnings if kit.plain_warning(text) in opening], result.warnings
    assert closed_rings >= 1, "the test's own arithmetic: the slide never closed a ring"


# ---- revision 3.1, rule A10: the piece keeps its regions -------------------------------------------
MARK_COLOURS = ["sky", "yellow", "red", "white", "black", "purple"]

made_up_pieces = st.fixed_dictionaries(
    {
        # the body: its left and top edge and its size, in half pixels of a 200 x 200 page
        "left": st.integers(30, 40),
        "top": st.integers(20, 25),
        "wide": st.integers(20, 40),
        "high": st.integers(45, 60),
        # marks on the body: where (shares of the room there is), how large, which colour
        "marks": st.lists(
            st.tuples(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.integers(4, 14), st.sampled_from(MARK_COLOURS)), max_size=5
        ),
        # an arm held out to the right: how far down the body (a share), how long, how thick - or none
        "arm": st.none() | st.tuples(st.floats(0.1, 0.8), st.integers(15, 40), st.integers(6, 12)),
    }
)
worn_things = st.one_of(
    st.tuples(st.just("cape"), st.sampled_from([0.1, 0.15, 0.2, 0.25])),
    st.tuples(
        st.sampled_from(["behind", "on_top", "on_top", "rubber"]),
        st.floats(0.0, 1.0),  # where, across ...
        st.floats(0.0, 1.0),  # ... and down, as shares of the room around the piece
        st.floats(0.1, 0.4),  # how wide ...
        st.floats(0.1, 0.4),  # ... and how high, as shares of the piece's longer side
    ),
)


def draw_made_up_piece(kit, spec) -> np.ndarray:
    """The picture of one of ``made_up_pieces``: a green body with marks on it
    and maybe an orange arm."""
    left, top, wide, high = 2 * spec["left"], 2 * spec["top"], 2 * spec["wide"], 2 * spec["high"]
    page = kit.canvas(200, 200)
    kit.put_rect(page, top, left, top + high, left + wide, kit.GREEN)
    for across, down, size, colour in spec["marks"]:
        x = left + 3 + int(across * (wide - size - 6))
        y = top + 3 + int(down * (high - size - 6))
        kit.put_rect(page, y, x, y + size, x + size, kit.PALETTE[colour])
    if spec["arm"] is not None:
        down, long, thick = spec["arm"]
        y = top + int(down * (high - thick))
        kit.put_rect(page, y, left + wide, y + thick, left + wide + long, kit.ORANGE)
    return page


@settings(max_examples=24, **COMMON)
@given(spec=made_up_pieces, wears=st.lists(worn_things, min_size=1, max_size=2), work_size=st.sampled_from([48, 64, 96, 128]))
@example(  # the case that prompted the rule: small marks and an arm in front of a large cape
    spec=dict(left=40, top=20, wide=20, high=60, marks=[(0.3, 0.1, 6, "sky"), (0.5, 0.6, 6, "yellow")], arm=(0.25, 40, 10)),
    wears=[("cape", 0.2)],
    work_size=128,
)
@example(  # a rubber and an item on the piece, a cape behind it
    spec=dict(left=35, top=22, wide=35, high=50, marks=[(0.1, 0.1, 10, "white"), (0.9, 0.9, 8, "black"), (0.5, 0.5, 12, "red")], arm=None),
    wears=[("cape", 0.15), ("rubber", 0.5, 0.2, 0.2, 0.15)],
    work_size=64,
)
@example(
    spec=dict(left=30, top=25, wide=40, high=45, marks=[(0.2, 0.8, 14, "purple")], arm=(0.7, 20, 6)),
    wears=[("on_top", 0.4, 0.4, 0.3, 0.2), ("behind", 1.0, 0.0, 0.4, 0.4)],
    work_size=96,
)
def test_A10_whatever_a_piece_wears_its_untouched_regions_are_as_on_its_own(kit, spec, wears, work_size):
    """Rule A10 for made-up pieces - a body with up to five marks of any colour
    on it, paper-coloured and dark ones too, and maybe an arm - wearing one or
    two things: a large cape behind them, a block behind, a block on top, a
    rubber, anywhere on the piece or close around it.  Everything stays within
    a quarter of the piece's size around it, so the stack always fits the
    limit of A8 and the piece keeps its own resolution.  Then every region of
    the piece read alone that no item on top and no rubber reaches is in the
    stack with exactly the same pixels, colour and kind - whatever regions the
    piece has on its own - and the general promises hold for the stack."""
    base = draw_made_up_piece(kit, spec)
    left, top, right, bottom = base_box = kit.drawn_box(base)
    unit = max(right - left, bottom - top)
    room = int(0.25 * unit)
    options = SketchOptions(work_size=work_size)
    alone = analyze(base, options)
    layers, drawn, above = [], [], []
    for thing in wears:
        if thing[0] == "cape":
            layer, there, _ = kit.cape_behind(base, grow=thing[1])
        else:
            kind, across, down, wide, high = thing
            wide, high = max(4, int(wide * unit)), max(4, int(high * unit))
            x = left - room + int(across * (right - left + 2 * room - wide))
            y = top - room + int(down * (bottom - top + 2 * room - high))
            layer, there = kit.block_at((x, y, x + wide, y + high), kit.PURPLE, under=kind == "behind", erase=kind == "rubber")
        layers.append(layer)
        if not layer.erase:
            drawn.append(there)
        if not layer.under:
            above.append(there)
    assert kit.stack_fits(alone, base_box, kit.whole_box(base_box, *drawn), options) is True, "the test's own arithmetic: this stack fits"
    result = analyze_layers(base, layers, options)
    kit.check_guarantees(result, options, extras=layers)
    held = kit.check_piece_kept(alone, result, base_box, above, options)
    if not above:
        assert held == len(alone.regions)


@SOME
@given(junk=junk_objects | st.text(max_size=8) | st.binary(max_size=8))
def test_layers_extras_of_the_wrong_type_are_an_input_error(junk):
    base = small_base()
    if not (isinstance(junk, (list, tuple)) and len(junk) == 0):  # an empty list or tuple is "no extras"
        with pytest.raises(SketchInputError):
            analyze_layers(base, junk, FAST)
    with pytest.raises(SketchInputError):  # ... and nothing but a SketchLayer may be in it
        analyze_layers(base, [junk], FAST)
    with pytest.raises(SketchInputError):
        analyze_layers(base, (SketchLayer(source=small_base()), junk), FAST)


@SOME
@given(junk=junk_objects | st.binary(max_size=8), position=st.integers(1, 3), layer=layer_strategy)
def test_layers_an_unusable_source_in_any_extra_is_an_input_error(junk, position, layer):
    good = SketchLayer(source=small_base(), scale=0.5)
    extras = [good, good, good]
    extras[position - 1] = layer.model_copy(update={"source": junk})
    with pytest.raises(SketchInputError) as caught:
        analyze_layers(small_base(), extras, FAST)
    assert str(caught.value).strip()


@FEW
@given(count=st.integers(MAX_LAYERS + 1, MAX_LAYERS + 6), as_tuple=st.booleans())
def test_layers_more_than_max_layers_extras_are_an_input_error(count, as_tuple):
    extras = [SketchLayer(source=small_base(), scale=0.3)] * count
    with pytest.raises(SketchInputError):
        analyze_layers(small_base(), tuple(extras) if as_tuple else extras, FAST)


@FEW
@given(extras=st.lists(small_items(), max_size=2), color=colors, layout=st.sampled_from(["rgb", "rgba", "grey"]))
def test_layers_a_blank_base_is_empty_whatever_the_extras(extras, color, layout):
    if layout == "grey":
        page = np.full((30, 30), color[0], dtype=np.uint8)
    elif layout == "rgba":
        page = np.full((30, 30, 4), color + (255,), dtype=np.uint8)
    else:
        page = np.full((30, 30, 3), color, dtype=np.uint8)
    with pytest.raises(SketchEmptyError):
        analyze_layers(page, extras, FAST)


# ==========================================================================
# G7 at any size, and the rule for safe names
# ==========================================================================
@settings(max_examples=14, **COMMON)
@given(
    size=st.integers(110, 420),
    work_size=st.integers(96, 384),
    wing=st.booleans(),
    ring=st.booleans(),
    eye=st.floats(0.05, 0.11),
)
def test_G7_same_kinds_for_the_same_drawing_at_any_size_and_work_size(kit, size, work_size, wing, ring, eye):
    options = SketchOptions(work_size=work_size)
    result = analyze(kit.outlined_figure(size, wing=wing, ring=ring, eye=eye), options)
    kit.check_guarantees(result, options)
    kit.check_outlined_figure(result, wing=wing)


_NAME_LETTERS = string.ascii_letters + string.digits + "_-"
_WINDOWS_DEVICES = ["CON", "PRN", "AUX", "NUL"] + [f"COM{i}" for i in range(1, 10)] + [f"LPT{i}" for i in range(1, 10)]


def plainly_safe(name) -> bool:
    """The rule for a safe name, spelled out one condition at a time."""
    if not isinstance(name, str) or not 1 <= len(name) <= 64:
        return False
    if any(ch not in _NAME_LETTERS for ch in name) or name[0] in "_-":
        return False
    return name.upper() not in _WINDOWS_DEVICES


def _any_letter_case(word: str):
    return st.lists(st.booleans(), min_size=len(word), max_size=len(word)).map(
        lambda lower: "".join(ch.lower() if flag else ch for ch, flag in zip(word, lower))
    )


plain_names = st.text(alphabet=_NAME_LETTERS, min_size=0, max_size=70)
device_names = st.sampled_from(_WINDOWS_DEVICES).flatmap(_any_letter_case)
name_candidates = st.one_of(
    plain_names,
    device_names,
    st.text(max_size=70),
    st.tuples(plain_names | device_names, st.sampled_from(["\n", "\r\n", "\r", " ", ".", "\x00", "\t", "0", "_", "-", "é"])).map("".join),
    st.tuples(st.sampled_from(["\n", " ", ".", "/", "\\", "..", "x"]), plain_names | device_names).map("".join),
    st.tuples(plain_names, st.sampled_from(["/", "\\", ":", ".", " ", "\n"]), plain_names).map("".join),
)


@settings(max_examples=600, **COMMON)
@given(name=name_candidates)
def test_safe_name_agrees_with_the_rule_spelled_out(name):
    assert is_safe_name(name) is plainly_safe(name), repr(name)


@MANY
@given(thing=junk_objects | st.binary(max_size=12) | plain_names.map(lambda t: [t]) | plain_names.map(str.encode))
def test_safe_name_is_false_and_never_raises_for_anything_that_is_not_text(thing):
    assert is_safe_name(thing) is False
