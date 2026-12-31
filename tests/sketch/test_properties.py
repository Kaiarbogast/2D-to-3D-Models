"""Property-based tests for the ``sketch`` module (Hypothesis, black box).

The central property, checked from many directions: for ANY input,
``analyze`` either returns a SketchAnalysis that satisfies every guarantee of
the contract, or raises SketchInputError / SketchEmptyError.  Nothing else may
escape - no raw ValueError, TypeError, IndexError, OSError, MemoryError.

The second half checks the contract's own data types the same way.

All runs are derandomised (same examples every time) and keep no database.
"""

from __future__ import annotations

import io
import re
import string

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from PIL import Image
from pydantic import ValidationError

from contracts.common import is_safe_name
from contracts.sketch import (
    MAX_RASTER,
    MAX_REGIONS,
    MIN_RASTER,
    RegionKind,
    SketchAnalysis,
    SketchEmptyError,
    SketchInputError,
    SketchOptions,
    derive_regions,
)
from sketch2piece.sketch import analyze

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
@given(paper=colors, ink=colors, side=st.integers(4, 20), page=st.integers(30, 60), work_size=st.integers(16, 64))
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
)
def test_options_are_either_refused_or_within_their_limits(
    work_size, max_colors, background, background_tolerance, min_region_fraction, close_gaps_px
):
    fields = dict(
        work_size=work_size,
        max_colors=max_colors,
        background=background,
        background_tolerance=background_tolerance,
        min_region_fraction=min_region_fraction,
        close_gaps_px=close_gaps_px,
    )
    should_pass = (
        16 <= work_size <= MAX_RASTER
        and 1 <= max_colors <= 16
        and (background is None or all(0 <= ch <= 255 for ch in background))
        and 1 <= background_tolerance <= 255
        and 0.0 <= min_region_fraction <= 0.2
        and 0 <= close_gaps_px <= 8
    )
    if should_pass:
        options = SketchOptions(**fields)
        assert options.model_dump() == fields
    else:
        with pytest.raises(ValidationError):
            SketchOptions(**fields)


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
