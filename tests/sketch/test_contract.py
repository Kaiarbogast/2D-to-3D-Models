"""Contract tests for the ``sketch`` module (black box).

Written from ``contracts/sketch.py`` alone.  The file has two halves:

1. the data types of the contract (Region, SketchAnalysis, SketchOptions,
   derive_regions) - their documented rules and refusals;
2. ``analyze`` - every accepted input form, every numbered guarantee G1-G11,
   the documented warnings, every documented error, and "the source is never
   modified and nothing is written to disk".

Test names carry the rule they check (``test_G4_...``).
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from contracts.common import Sketch2PieceError
from contracts.sketch import (
    MAX_RASTER,
    MAX_REGIONS,
    MIN_RASTER,
    Region,
    RegionKind,
    SketchAnalysis,
    SketchAnalyzer,
    SketchEmptyError,
    SketchError,
    SketchInputError,
    SketchOptions,
    derive_regions,
)
from sketch2piece.sketch import analyze

FAST = SketchOptions(work_size=48)
MID = SketchOptions(work_size=64)

CATALOGUE = (
    "single_blob",
    "two_separate_blobs",
    "two_touching",
    "face_with_eye",
    "outlined_disc",
    "blob_with_dot",
    "stripes",
    "antialiased",
    "speckled",
    "transparent",
    "grey",
    "noise",
    "gradient",
    "tall",
    "wide",
    "edge_touching",
    "coloured_paper",
    "dark_paper",
    "many_squares",
    "hairline",
    "blob_and_far_speck",
    "ring_closed",
    "ring_small_gap",
    "ring_wide_gap",
)

FILE_TYPES = {
    "png": ("PNG", {}),
    "jpg": ("JPEG", {"quality": 95}),
    "bmp": ("BMP", {}),
    "gif": ("GIF", {}),
    "webp": ("WEBP", {"lossless": True}),
}
LOSSLESS = ("png", "bmp", "gif", "webp")


class FsPath:
    """An ``os.PathLike`` that is not a ``pathlib.Path``."""

    def __init__(self, path) -> None:
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


def hand_map() -> np.ndarray:
    """8 x 8 map: region 1 = a 4 x 4 ring, region 2 = its 2 x 2 centre,
    region 3 = two pixels standing alone on the right."""
    lab = np.zeros((8, 8), dtype=np.uint8)
    lab[1:5, 1:5] = 1
    lab[2:4, 2:4] = 2
    lab[2:4, 6] = 3
    return lab


COLORS3 = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]


def names(kit, result) -> list[str]:
    """Nearest palette colour name of each region, by id."""
    return [kit.nearest(r.color) for r in result.regions]


# ==========================================================================
# PART 1 - the data types of the contract
# ==========================================================================
def test_constants_have_the_documented_values():
    assert MAX_REGIONS == 32
    assert MIN_RASTER == 8
    assert MAX_RASTER == 512


def test_error_classes_form_the_documented_family():
    assert issubclass(SketchError, Sketch2PieceError)
    assert issubclass(SketchInputError, SketchError)
    assert issubclass(SketchEmptyError, SketchError)
    assert not issubclass(SketchInputError, SketchEmptyError)
    assert not issubclass(SketchEmptyError, SketchInputError)


def test_region_kind_words():
    assert {k.value for k in RegionKind} == {"fill", "outline", "detail"}


def test_derive_regions_hand_computed_numbers():
    r1, r2, r3 = derive_regions(hand_map(), COLORS3)

    assert (r1.id, r1.color, r1.kind) == (1, (200, 30, 30), RegionKind.FILL)
    assert r1.area_px == 12
    assert r1.bbox == (1, 1, 4, 4)
    assert r1.centroid == pytest.approx((2.5, 2.5))
    assert r1.neighbors == (2,)
    assert r1.touches_background is True
    assert r1.enclosed_by is None

    assert r2.area_px == 4
    assert r2.bbox == (2, 2, 3, 3)
    assert r2.centroid == pytest.approx((2.5, 2.5))
    assert r2.neighbors == (1,)
    assert r2.touches_background is False
    assert r2.enclosed_by == 1

    assert r3.area_px == 2
    assert r3.bbox == (6, 2, 6, 3)
    assert r3.centroid == pytest.approx((6.0, 2.5))
    assert r3.neighbors == ()
    assert r3.touches_background is True
    assert r3.enclosed_by is None


def test_derive_regions_picture_border_counts_as_background():
    lab = np.ones((8, 8), dtype=np.uint8)
    lab[3:5, 3:5] = 2
    outer, inner = derive_regions(lab, COLORS3[:2])
    assert outer.touches_background is True  # no background pixel at all, only the border
    assert outer.enclosed_by is None
    assert inner.touches_background is False
    assert inner.enclosed_by == 1


def test_derive_regions_diagonal_contact_is_not_a_neighbour():
    lab = np.zeros((8, 8), dtype=np.uint8)
    lab[1:3, 1:3] = 1
    lab[3:5, 3:5] = 2  # touches region 1 at one corner only
    a, b = derive_regions(lab, COLORS3[:2])
    assert a.neighbors == () and b.neighbors == ()


def test_derive_regions_enclosed_by_needs_exactly_one_neighbour_and_no_background():
    lab = np.ones((8, 8), dtype=np.uint8)
    lab[2:6, 2:4] = 2
    lab[2:6, 4:6] = 3
    r1, r2, r3 = derive_regions(lab, COLORS3)
    assert r2.neighbors == (1, 3) and r3.neighbors == (1, 2)
    assert r2.touches_background is False and r2.enclosed_by is None  # two neighbours
    assert r3.enclosed_by is None
    assert r1.neighbors == (2, 3)

    side = np.zeros((8, 8), dtype=np.uint8)
    side[2:6, 1:4] = 1
    side[2:6, 4:7] = 2
    left, right = derive_regions(side, COLORS3[:2])
    assert left.neighbors == (2,) and left.touches_background is True
    assert left.enclosed_by is None  # one neighbour, but it touches background
    assert right.enclosed_by is None


def test_derive_regions_kinds_default_to_fill_and_are_taken_over():
    assert [r.kind for r in derive_regions(hand_map(), COLORS3)] == [RegionKind.FILL] * 3
    kinds = [RegionKind.FILL, RegionKind.DETAIL, RegionKind.OUTLINE]
    assert [r.kind for r in derive_regions(hand_map(), COLORS3, kinds)] == kinds


def test_derive_regions_accepts_lists_and_whole_number_floats():
    as_list = hand_map().tolist()
    as_float = hand_map().astype(np.float64)
    expected = derive_regions(hand_map(), COLORS3)
    assert derive_regions(as_list, COLORS3) == expected
    assert derive_regions(as_float, COLORS3) == expected
    assert derive_regions(hand_map(), tuple(COLORS3)) == expected


BAD_LABELS = {
    "none": None,
    "text": "labels",
    "bytes": b"\x01\x02",
    "dict": {"a": 1},
    "set": {1, 2},
    "one_axis": [1, 2, 3],
    "three_axes": np.ones((2, 2, 2), dtype=np.uint8),
    "fraction": [[0.5, 1.0], [1.0, 1.0]],
    "too_big_value": [[256, 1], [1, 1]],
    "negative": [[-1, 1], [1, 1]],
    "nan": [[float("nan"), 1.0], [1.0, 1.0]],
    "infinite": [[float("inf"), 1.0], [1.0, 1.0]],
    "all_background": np.zeros((8, 8), dtype=np.uint8),
    "empty": np.zeros((0, 0), dtype=np.uint8),
    "too_many_regions": np.arange(1, 34, dtype=np.uint8).reshape(3, 11),
    "gap_in_ids": [[1, 3], [1, 3]],
    "ragged": [[1, 2], [3]],
    "objects": np.array([[object(), 1], [1, 1]], dtype=object),
    "text_cells": [["1", "1"], ["1", "1"]],
    "complex": np.ones((2, 2), dtype=np.complex64),
}


@pytest.mark.parametrize("case", sorted(BAD_LABELS))
def test_derive_regions_refuses_bad_label_maps(case):
    with pytest.raises(ValueError):
        derive_regions(BAD_LABELS[case], [(0, 0, 0)])


def test_derive_regions_refuses_wrong_number_of_colours_or_kinds():
    with pytest.raises(ValueError):
        derive_regions(hand_map(), COLORS3[:2])
    with pytest.raises(ValueError):
        derive_regions(hand_map(), COLORS3 + [(1, 1, 1)])
    with pytest.raises(ValueError):
        derive_regions(hand_map(), [])
    with pytest.raises(ValueError):
        derive_regions(hand_map(), COLORS3, [RegionKind.FILL])
    with pytest.raises(ValueError):
        derive_regions(hand_map(), COLORS3, [RegionKind.FILL] * 4)


def test_derive_regions_accepts_exactly_max_regions():
    lab = np.arange(1, MAX_REGIONS + 1, dtype=np.uint8).reshape(4, 8)
    regions = derive_regions(lab, [(i, i, i) for i in range(MAX_REGIONS)])
    assert [r.id for r in regions] == list(range(1, MAX_REGIONS + 1))
    assert all(r.area_px == 1 for r in regions)


def test_from_labels_builds_a_complete_analysis():
    analysis = SketchAnalysis.from_labels(
        hand_map(), COLORS3, background_color=(10, 20, 30), warnings=["note one", "note two"]
    )
    assert (analysis.width, analysis.height) == (8, 8)
    assert analysis.labels.dtype == np.uint8
    assert np.array_equal(analysis.labels, hand_map())
    assert analysis.regions == derive_regions(hand_map(), COLORS3)
    assert analysis.background_color == (10, 20, 30)
    assert analysis.warnings == ("note one", "note two")


def test_from_labels_defaults():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert analysis.background_color == (255, 255, 255)
    assert analysis.warnings == ()


def test_from_labels_keeps_its_own_copy_of_the_map():
    source = hand_map()
    analysis = SketchAnalysis.from_labels(source, COLORS3)
    source[:] = 0
    assert np.array_equal(analysis.labels, hand_map())


def test_from_labels_refuses_what_breaks_the_invariants():
    small = np.ones((4, 4), dtype=np.uint8)
    with pytest.raises(ValueError):  # below MIN_RASTER
        SketchAnalysis.from_labels(small, [(1, 2, 3)])
    wide = np.zeros((8, MAX_RASTER + 1), dtype=np.uint8)
    wide[2:4, 2:4] = 1
    with pytest.raises(ValueError):  # above MAX_RASTER
        SketchAnalysis.from_labels(wide, [(1, 2, 3)])
    with pytest.raises(ValueError):  # no FILL region
        SketchAnalysis.from_labels(hand_map(), COLORS3, [RegionKind.OUTLINE, RegionKind.DETAIL, RegionKind.DETAIL])
    with pytest.raises(ValueError):  # colour channel out of range
        SketchAnalysis.from_labels(hand_map(), [(300, 0, 0), (0, 0, 0), (0, 0, 0)])
    with pytest.raises(ValueError):  # colour with two channels
        SketchAnalysis.from_labels(hand_map(), [(1, 2), (0, 0, 0), (0, 0, 0)])
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, background_color=(1, 2))
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(np.zeros((8, 8), dtype=np.uint8), [])
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(None, COLORS3)


def test_from_labels_accepts_the_size_limits():
    for side in (MIN_RASTER, MAX_RASTER):
        lab = np.zeros((side, side), dtype=np.uint8)
        lab[2:6, 2:6] = 1
        analysis = SketchAnalysis.from_labels(lab, [(9, 9, 9)])
        assert (analysis.width, analysis.height) == (side, side)


WRONG_NUMBERS = {
    "area": (0, {"area_px": 13}),
    "bbox": (0, {"bbox": (1, 1, 4, 5)}),
    "centroid": (0, {"centroid": (2.6, 2.5)}),
    "neighbors": (0, {"neighbors": ()}),
    "touches_background": (0, {"touches_background": False}),
    "enclosed_by_missing": (1, {"enclosed_by": None}),
    "enclosed_by_invented": (0, {"enclosed_by": 2}),
    "id": (2, {"id": 2}),
}


@pytest.mark.parametrize("case", sorted(WRONG_NUMBERS))
def test_analysis_refuses_regions_that_disagree_with_the_label_map(case):
    good = SketchAnalysis.from_labels(hand_map(), COLORS3)
    index, change = WRONG_NUMBERS[case]
    regions = list(good.regions)
    regions[index] = Region(**{**regions[index].model_dump(), **change})
    with pytest.raises(ValueError):
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=tuple(regions))


def test_analysis_accepts_the_same_regions_when_they_are_right():
    good = SketchAnalysis.from_labels(hand_map(), COLORS3)
    again = SketchAnalysis(width=8, height=8, labels=hand_map(), regions=good.regions)
    assert again.regions == good.regions
    # a centroid that differs by less than the documented 1e-6 is still fine
    regions = list(good.regions)
    first = regions[0]
    regions[0] = Region(**{**first.model_dump(), "centroid": (first.centroid[0] + 1e-9, first.centroid[1])})
    SketchAnalysis(width=8, height=8, labels=hand_map(), regions=tuple(regions))


def test_analysis_refuses_wrong_shape_order_or_count():
    good = SketchAnalysis.from_labels(hand_map(), COLORS3)
    with pytest.raises(ValueError):  # width does not match the map
        SketchAnalysis(width=9, height=8, labels=hand_map(), regions=good.regions)
    with pytest.raises(ValueError):  # regions out of order
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=good.regions[::-1])
    with pytest.raises(ValueError):  # a region is missing
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=good.regions[:2])
    with pytest.raises(ValueError):  # no regions at all
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=())
    with pytest.raises(ValueError):  # labels that are not a 2-D array of ids
        SketchAnalysis(width=8, height=8, labels="nope", regions=good.regions)
    with pytest.raises(ValueError):  # a required field is missing
        SketchAnalysis(width=8, height=8, regions=good.regions)


def test_analysis_refuses_all_outline_or_detail():
    good = SketchAnalysis.from_labels(hand_map(), COLORS3)
    regions = tuple(Region(**{**r.model_dump(), "kind": RegionKind.OUTLINE}) for r in good.regions)
    with pytest.raises(ValueError):
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=regions)


def test_analysis_region_lookup():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert [analysis.region(i).id for i in (1, 2, 3)] == [1, 2, 3]
    assert analysis.region(2) is analysis.regions[1]
    for bad in (0, 4, -1, True, "1", 1.0, None):
        with pytest.raises(KeyError):
            analysis.region(bad)


def test_analysis_silhouette_numbers():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert analysis.silhouette_area_px == 18
    assert analysis.silhouette_bbox == (1, 1, 6, 4)
    # hand count: 12 pixels are in both the shape and its mirror image, 24 in either
    assert analysis.symmetry == pytest.approx(0.5)


def test_analysis_symmetry_of_simple_shapes():
    block = np.zeros((8, 8), dtype=np.uint8)
    block[2:6, 1:6] = 1
    assert SketchAnalysis.from_labels(block, [(1, 1, 1)]).symmetry == pytest.approx(1.0)

    ell = np.zeros((8, 8), dtype=np.uint8)
    ell[2:6, 2] = 1  # upright bar
    ell[5, 2:5] = 1  # foot to the right
    assert SketchAnalysis.from_labels(ell, [(1, 1, 1)]).symmetry == pytest.approx(1 / 3)


def test_analysis_and_region_are_frozen_and_refuse_unknown_fields():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3)
    with pytest.raises(ValidationError):
        analysis.width = 9
    with pytest.raises(ValidationError):
        analysis.regions[0].area_px = 1
    with pytest.raises(ValidationError):
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=analysis.regions, nickname="x")
    with pytest.raises(ValidationError):
        Region(**{**analysis.regions[0].model_dump(), "extra": 1})


def test_region_field_limits():
    base = SketchAnalysis.from_labels(hand_map(), COLORS3).regions[0].model_dump()
    for change in ({"id": 0}, {"id": MAX_REGIONS + 1}, {"area_px": 0}, {"color": (0, 0, 256)}, {"kind": "blob"}):
        with pytest.raises(ValidationError):
            Region(**{**base, **change})


def test_analysis_json_round_trip():
    analysis = SketchAnalysis.from_labels(
        hand_map(), COLORS3, [RegionKind.FILL, RegionKind.DETAIL, RegionKind.OUTLINE], warnings=["hello"]
    )
    again = SketchAnalysis.model_validate_json(analysis.model_dump_json())
    assert np.array_equal(again.labels, analysis.labels)
    assert again.regions == analysis.regions
    assert again.warnings == analysis.warnings
    assert (again.width, again.height) == (analysis.width, analysis.height)


def test_options_defaults():
    options = SketchOptions()
    assert options.work_size == 128
    assert options.max_colors == 8
    assert options.background is None
    assert options.background_tolerance == 48
    assert options.min_region_fraction == pytest.approx(0.003)
    assert options.close_gaps_px == 2


OPTION_LIMITS = [
    ("work_size", 16, 15),
    ("work_size", MAX_RASTER, MAX_RASTER + 1),
    ("max_colors", 1, 0),
    ("max_colors", 16, 17),
    ("background_tolerance", 1, 0),
    ("background_tolerance", 255, 256),
    ("min_region_fraction", 0.0, -0.001),
    ("min_region_fraction", 0.2, 0.2001),
    ("close_gaps_px", 0, -1),
    ("close_gaps_px", 8, 9),
    ("background", (0, 0, 0), (0, 0, -1)),
    ("background", (255, 255, 255), (256, 0, 0)),
    ("background", None, (1, 2)),
    ("background", (1, 2, 3), (1, 2, 3, 4)),
    ("background", (1, 2, 3), "white"),
]


@pytest.mark.parametrize("field,allowed,refused", OPTION_LIMITS)
def test_options_limits(field, allowed, refused):
    assert getattr(SketchOptions(**{field: allowed}), field) == allowed
    with pytest.raises(ValidationError):
        SketchOptions(**{field: refused})


def test_options_are_frozen_and_refuse_unknown_fields():
    options = SketchOptions()
    with pytest.raises(ValidationError):
        options.work_size = 32
    with pytest.raises(ValidationError):
        SketchOptions(worksize=32)


def test_module_offers_the_documented_entry_point():
    import sketch2piece.sketch as module

    assert isinstance(module, SketchAnalyzer)
    parameters = inspect.signature(analyze).parameters
    assert list(parameters) == ["source", "options"]
    assert parameters["options"].default is None
    assert parameters["source"].default is inspect.Parameter.empty


# ==========================================================================
# PART 2 - analyze(): accepted inputs
# ==========================================================================
def make_source(form: str, folder: Path, data: bytes, ext: str):
    if form == "bytes":
        return data
    if form == "bytearray":
        return bytearray(data)
    path = folder / f"sketch.{ext}"
    path.write_bytes(data)
    return {"str": str(path), "path": path, "pathlike": FsPath(path)}[form]


def assert_two_touching_found(kit, result, exact: bool) -> None:
    kit.check_guarantees(result, MID)
    assert len(result.regions) >= 2
    assert sorted(names(kit, result)[:2]) == ["sky", "yellow"]
    if exact:
        assert len(result.regions) == 2


@pytest.mark.parametrize("ext", sorted(FILE_TYPES))
@pytest.mark.parametrize("form", ["str", "path", "pathlike", "bytes", "bytearray"])
def test_accepts_every_file_type_in_every_form(kit, tmp_path, form, ext):
    fmt, save_kw = FILE_TYPES[ext]
    data = kit.encode(kit.two_touching(), fmt, **save_kw)
    result = analyze(make_source(form, tmp_path, data, ext), MID)
    assert_two_touching_found(kit, result, exact=ext in LOSSLESS)


def test_accepts_rgb_array(kit):
    result = analyze(kit.two_touching(), MID)
    assert_two_touching_found(kit, result, exact=True)


def test_accepts_rgba_array(kit):
    rgb = kit.two_touching()
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
    result = analyze(rgba, MID)
    assert_two_touching_found(kit, result, exact=True)


def test_accepts_grey_array(kit):
    result = analyze(kit.drawing("grey"), MID)
    kit.check_guarantees(result, MID)
    assert len(result.regions) == 2
    for region in result.regions:
        assert max(region.color) - min(region.color) <= 12  # grey stays grey
    tones = sorted(sum(r.color) / 3 for r in result.regions)
    assert tones[0] == pytest.approx(60, abs=30)
    assert tones[1] == pytest.approx(150, abs=30)


def test_accepts_arrays_in_any_memory_layout(kit):
    base = kit.two_touching()
    expected = analyze(base, MID)

    fortran = np.asfortranarray(base)
    kit.assert_identical(analyze(fortran, MID), expected)

    read_only = base.copy()
    read_only.setflags(write=False)
    kit.assert_identical(analyze(read_only, MID), expected)

    doubled = np.repeat(base, 2, axis=1)  # every column twice ...
    view = doubled[:, ::2]  # ... and a non-contiguous view that undoes it
    assert not view.flags["C_CONTIGUOUS"]
    kit.assert_identical(analyze(view, MID), expected)


def test_accepts_keyword_arguments_and_none_options(kit):
    picture = kit.two_touching()
    by_keyword = analyze(source=picture, options=MID)
    kit.assert_identical(by_keyword, analyze(picture, MID))


def test_none_options_means_the_defaults(kit):
    picture = kit.face_with_eye()
    with_none = analyze(picture)
    kit.check_guarantees(with_none, SketchOptions())
    kit.assert_identical(with_none, analyze(picture, None))
    kit.assert_identical(with_none, analyze(picture, SketchOptions()))


def test_accepts_a_relative_path_and_a_file_name_with_spaces(kit, tmp_path, monkeypatch):
    folder = tmp_path / "my sketches (rough)"
    folder.mkdir()
    name = "grüner drache v2.png"
    (folder / name).write_bytes(kit.encode(kit.two_touching()))
    monkeypatch.chdir(folder)
    assert_two_touching_found(kit, analyze(name, MID), exact=True)
    assert_two_touching_found(kit, analyze(str(folder / name), MID), exact=True)


def test_file_type_is_recognised_by_content_not_by_name(kit, tmp_path):
    path = tmp_path / "really_a_png.dat"
    path.write_bytes(kit.encode(kit.two_touching()))
    assert_two_touching_found(kit, analyze(path, MID), exact=True)


PNG_MODES = ["P", "L", "LA", "1", "RGBA"]


def test_accepts_a_16_bit_grey_png(kit):
    arr = np.full((80, 80), 65535, dtype=np.uint16)  # white paper, 16 bits per pixel
    arr[20:60, 20:60] = 9000  # a dark square
    image = Image.fromarray(arr)
    assert image.mode == "I;16"
    result = analyze(kit.encode_image(image, "PNG"), FAST)
    kit.check_guarantees(result, FAST)
    assert len(result.regions) == 1
    assert kit.fill_ratio(result) > 0.9


@pytest.mark.parametrize("mode", PNG_MODES)
def test_accepts_png_files_of_every_colour_mode(kit, mode):
    if mode == "1":
        arr = np.full((80, 80), 255, dtype=np.uint8)
        arr[20:60, 20:60] = 0
        image = Image.fromarray(arr).convert("1")
    elif mode in ("L", "LA"):
        arr = np.full((80, 80), 255, dtype=np.uint8)
        arr[20:60, 20:60] = 40
        image = Image.fromarray(arr).convert(mode)
    else:
        picture = kit.canvas(80, 80)
        kit.put_rect(picture, 20, 20, 60, 60, kit.PURPLE)
        image = Image.fromarray(picture)
        image = image.convert("P", palette=Image.Palette.ADAPTIVE) if mode == "P" else image.convert(mode)
    assert image.mode == mode
    result = analyze(kit.encode_image(image, "PNG"), FAST)
    kit.check_guarantees(result, FAST)
    assert len(result.regions) == 1
    assert kit.fill_ratio(result) > 0.9  # the square was found as a solid square


def test_accepts_cmyk_jpeg_and_animated_gif(kit):
    picture = kit.canvas(80, 80)
    kit.put_rect(picture, 20, 20, 60, 60, kit.PURPLE)
    cmyk = kit.encode_image(Image.fromarray(picture).convert("CMYK"), "JPEG", quality=95)
    kit.check_guarantees(analyze(cmyk, FAST), FAST)

    frames = [Image.fromarray(picture), Image.fromarray(np.roll(picture, 5, axis=1))]
    animated = kit.encode_image(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=100)
    kit.check_guarantees(analyze(animated, FAST), FAST)


def test_accepts_a_large_picture(kit):
    picture = kit.canvas(1100, 1500)
    kit.put_disc(picture, 550, 700, 400, kit.SKY)
    kit.put_disc(picture, 450, 600, 60, kit.RED)
    result = analyze(picture, MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["sky", "red"]


# ==========================================================================
# PART 2 - analyze(): the numbered guarantees
# ==========================================================================
def test_catalogue_list_matches_the_helpers(kit):
    assert set(CATALOGUE) == set(kit.catalogue)


@pytest.mark.parametrize("name", CATALOGUE)
def test_G1_to_G7_hold_for_every_standard_drawing(kit, name):
    result = analyze(kit.drawing(name), FAST)
    kit.check_guarantees(result, FAST)


@pytest.mark.parametrize("name", ["face_with_eye", "antialiased", "speckled", "noise", "many_squares"])
def test_G1_to_G7_hold_with_default_options(kit, name):
    result = analyze(kit.drawing(name))
    kit.check_guarantees(result, None)


@pytest.mark.parametrize("work_size", [16, 17, 32, 100, 128, 256])
def test_G1_raster_never_exceeds_work_size(kit, work_size):
    options = SketchOptions(work_size=work_size)
    result = analyze(kit.single_blob(), options)
    assert max(result.width, result.height) <= work_size
    assert min(result.width, result.height) >= MIN_RASTER
    kit.check_guarantees(result, options)


def test_G1_G2_largest_work_size(kit):
    options = SketchOptions(work_size=MAX_RASTER)
    result = analyze(kit.single_blob(), options)
    assert max(result.width, result.height) <= MAX_RASTER
    kit.check_guarantees(result, options)
    assert len(result.regions) == 1


def test_G2_small_drawing_on_a_big_page_is_enlarged_to_fill_the_raster(kit):
    page = kit.canvas(300, 400)
    kit.put_rect(page, 200, 300, 214, 320, kit.RED)  # 20 wide, 14 high, off in a corner
    result = analyze(page, MID)
    kit.check_guarantees(result, MID)
    c0, r0, c1, r1 = result.silhouette_bbox
    assert c1 - c0 + 1 >= 64 - 6
    assert len(result.regions) == 1
    # still a 20 : 14 box, not stretched
    assert (c1 - c0 + 1) / (r1 - r0 + 1) == pytest.approx(20 / 14, rel=0.25)


def test_G2_background_margin_on_every_side(kit):
    for name in ("single_blob", "edge_touching", "tall", "wide", "noise"):
        labels = analyze(kit.drawing(name), FAST).labels
        assert not labels[0].any() and not labels[-1].any(), name
        assert not labels[:, 0].any() and not labels[:, -1].any(), name


def test_G2_tall_and_wide_drawings_keep_their_proportions(kit):
    tall = analyze(kit.drawing("tall"), MID)  # a bar 180 high, 16 wide
    kit.check_guarantees(tall, MID)
    c0, r0, c1, r1 = tall.silhouette_bbox
    assert r1 - r0 + 1 >= 64 - 6
    assert c1 - c0 + 1 <= 12

    wide = analyze(kit.drawing("wide"), MID)
    kit.check_guarantees(wide, MID)
    c0, r0, c1, r1 = wide.silhouette_bbox
    assert c1 - c0 + 1 >= 64 - 6
    assert r1 - r0 + 1 <= 12


def test_G2_G5_still_hold_when_a_far_away_speck_is_dropped(kit):
    # the lonely 9-pixel mark is far too small to be a region of its own (G5),
    # and once it is gone the big blob must still fill the raster (G2)
    result = analyze(kit.drawing("blob_and_far_speck"), FAST)
    kit.check_guarantees(result, FAST)
    assert names(kit, result) == ["sky"]
    assert kit.fill_ratio(result) > 0.9


def test_G2_drawing_cut_off_by_the_picture_edge(kit):
    result = analyze(kit.drawing("edge_touching"), FAST)
    kit.check_guarantees(result, FAST)
    assert names(kit, result) == ["purple"]


def test_G3_regions_are_ordered_by_size(kit):
    page = kit.canvas(120, 200)
    kit.put_rect(page, 10, 150, 26, 166, kit.GREEN)  # smallest, listed first in the picture
    kit.put_rect(page, 40, 100, 70, 130, kit.RED)  # middle
    kit.put_rect(page, 50, 20, 100, 70, kit.SKY)  # largest
    result = analyze(page, MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["sky", "red", "green"]
    areas = [r.area_px for r in result.regions]
    assert areas[0] > areas[1] > areas[2]


def test_G4_two_separate_blobs_of_one_colour_are_two_regions(kit):
    result = analyze(kit.two_separate_blobs(), MID)
    kit.check_guarantees(result, MID)
    assert len(result.regions) == 2
    assert names(kit, result) == ["red", "red"]
    first, second = result.regions
    assert first.neighbors == () and second.neighbors == ()
    assert first.touches_background and second.touches_background
    assert second.area_px >= 0.8 * first.area_px  # the two blobs were the same size
    assert kit.count_blobs(result.labels > 0) == 2


@pytest.mark.parametrize("name", ["two_touching", "stripes", "antialiased", "speckled", "noise", "many_squares"])
def test_G4_every_region_is_one_connected_blob(kit, name):
    result = analyze(kit.drawing(name), MID)
    for region in result.regions:
        assert kit.count_blobs(result.labels == region.id) == 1, f"region {region.id}"


def test_G5_specks_are_merged_away_by_default(kit):
    result = analyze(kit.drawing("speckled"), MID)
    kit.check_guarantees(result, MID)
    floor = max(4, MID.min_region_fraction * result.silhouette_area_px)
    assert all(r.area_px >= floor for r in result.regions) or len(result.regions) == 1
    assert names(kit, result)[0] == "yellow"


def test_G5_a_mark_above_the_limit_stays_and_below_the_limit_is_merged(kit):
    picture = kit.blob_with_dot()  # the red dot is 1 % of the drawing

    kept = analyze(picture, MID)  # default limit 0.3 %
    kit.check_guarantees(kept, MID)
    assert names(kit, kept) == ["yellow", "red"]

    strict = SketchOptions(work_size=64, min_region_fraction=0.05)  # limit 5 %
    merged = analyze(picture, strict)
    kit.check_guarantees(merged, strict)
    assert names(kit, merged) == ["yellow"]
    # merged into its neighbour, not cut out: the square is still solid
    assert kit.fill_ratio(merged) > 0.95


def test_G5_floor_of_four_pixels_even_with_fraction_zero(kit):
    options = SketchOptions(work_size=48, min_region_fraction=0.0)
    for name in ("speckled", "noise", "antialiased"):
        result = analyze(kit.drawing(name), options)
        kit.check_guarantees(result, options)
        if len(result.regions) > 1:
            assert min(r.area_px for r in result.regions) >= 4


def test_G5_largest_fraction(kit):
    options = SketchOptions(work_size=48, min_region_fraction=0.2)
    for name in ("stripes", "noise", "face_with_eye"):
        result = analyze(kit.drawing(name), options)
        kit.check_guarantees(result, options)
        assert len(result.regions) <= 5  # each must cover a fifth of the drawing


def test_G6_never_more_than_max_regions(kit):
    picture = kit.many_squares(7)  # 49 separate squares
    for options in (MID, SketchOptions(work_size=96, min_region_fraction=0.0, max_colors=16)):
        result = analyze(picture, options)
        assert len(result.regions) <= MAX_REGIONS
        kit.check_guarantees(result, options)


def test_G6_a_drawing_of_lines_only_still_has_a_fill(kit):
    for name in ("hairline", "ring_wide_gap"):
        result = analyze(kit.drawing(name), FAST)
        kit.check_guarantees(result, FAST)
        assert any(r.kind is RegionKind.FILL for r in result.regions)


def test_G7_thin_dark_line_around_a_fill_is_outline(kit):
    result = analyze(kit.outlined_disc(), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "black"]
    fill, line = result.regions
    assert fill.kind is RegionKind.FILL  # enclosed by the line, but far more than 15 %
    assert line.kind is RegionKind.OUTLINE
    assert fill.enclosed_by == line.id
    assert line.touches_background


def test_G7_small_light_mark_inside_a_region_is_detail(kit):
    result = analyze(kit.face_with_eye(face=kit.SKY, eye=kit.YELLOW), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["sky", "yellow"]
    face, eye = result.regions
    assert face.kind is RegionKind.FILL
    assert eye.enclosed_by == face.id
    assert eye.area_px < 0.15 * result.silhouette_area_px
    assert eye.kind is RegionKind.DETAIL


def test_G7_small_dark_mark_inside_a_region_is_never_fill(kit):
    result = analyze(kit.face_with_eye(eye=kit.BLACK), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "black"]
    assert result.regions[0].kind is RegionKind.FILL
    assert result.regions[1].kind in (RegionKind.DETAIL, RegionKind.OUTLINE)


def test_G7_large_areas_are_fill_whatever_their_colour(kit):
    light = analyze(kit.two_touching(), MID)
    assert [r.kind for r in light.regions] == [RegionKind.FILL, RegionKind.FILL]

    dark = analyze(kit.two_touching(left=kit.BLACK, right=kit.YELLOW), MID)  # dark but not thin
    kit.check_guarantees(dark, MID)
    assert sorted(names(kit, dark)) == ["black", "yellow"]
    assert [r.kind for r in dark.regions] == [RegionKind.FILL, RegionKind.FILL]


def test_G7_thin_but_light_line_is_not_outline(kit):
    result = analyze(kit.outlined_disc(line_color=kit.YELLOW, fill=kit.SKY), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["sky", "yellow"]
    assert all(r.kind is not RegionKind.OUTLINE for r in result.regions)
    assert [r.kind for r in result.regions] == [RegionKind.FILL, RegionKind.FILL]


@pytest.mark.parametrize("name", ["face_with_eye", "antialiased", "speckled", "noise", "gradient", "transparent", "grey"])
def test_G8_same_input_same_result(kit, name):
    first = analyze(kit.drawing(name), FAST)
    second = analyze(kit.drawing(name), FAST)
    kit.assert_identical(first, second)
    # and an equal but separately built options object changes nothing
    kit.assert_identical(first, analyze(kit.drawing(name), SketchOptions(work_size=48)))


@pytest.mark.parametrize("ext", sorted(FILE_TYPES))
def test_G8_same_file_same_result(kit, tmp_path, ext):
    fmt, save_kw = FILE_TYPES[ext]
    data = kit.encode(kit.drawing("antialiased"), fmt, **save_kw)
    path = tmp_path / f"again.{ext}"
    path.write_bytes(data)
    first = analyze(path, FAST)
    kit.assert_identical(first, analyze(path, FAST))
    kit.assert_identical(analyze(data, FAST), analyze(bytes(data), FAST))


def test_G8_result_does_not_depend_on_earlier_calls(kit):
    target = kit.drawing("antialiased")
    first = analyze(target, FAST)
    analyze(kit.drawing("noise"), SketchOptions(work_size=32, max_colors=3))
    analyze(kit.drawing("stripes"), MID)
    kit.assert_identical(first, analyze(target, FAST))


def assert_only_the_green_bar(kit, result) -> None:
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["green"]
    c0, r0, c1, r1 = result.silhouette_bbox
    # the opaque bar is 60 high and 20 wide; the loud colours hidden under the
    # transparent area would have made the drawing square
    assert (r1 - r0 + 1) / (c1 - c0 + 1) == pytest.approx(3.0, rel=0.3)
    assert kit.fill_ratio(result) > 0.85


def test_G9_transparent_pixels_are_background_in_an_array(kit):
    assert_only_the_green_bar(kit, analyze(kit.drawing("transparent"), MID))


def test_G9_transparent_pixels_are_background_in_a_png_file(kit, tmp_path):
    data = kit.encode(kit.drawing("transparent"), "PNG")
    assert_only_the_green_bar(kit, analyze(data, MID))
    path = tmp_path / "transparent.png"
    path.write_bytes(data)
    assert_only_the_green_bar(kit, analyze(str(path), MID))


def test_G9_transparent_pixels_are_background_in_a_webp_file(kit):
    data = kit.encode(kit.drawing("transparent"), "WEBP", lossless=True, exact=True)
    assert_only_the_green_bar(kit, analyze(data, MID))


def test_G9_fully_transparent_picture_is_a_blank_page(kit):
    flat = np.zeros((60, 60, 4), dtype=np.uint8)
    flat[:, :, :3] = kit.RED
    with pytest.raises(SketchEmptyError):
        analyze(flat, FAST)

    loud = kit.drawing("transparent")
    loud[:, :, 3] = 0  # colours underneath, but every pixel see-through
    with pytest.raises(SketchEmptyError):
        analyze(loud, FAST)


def test_G10_white_eye_inside_a_face_is_a_region_not_a_hole(kit):
    result = analyze(kit.face_with_eye(), MID)  # white paper, white eye
    kit.check_guarantees(result, MID)
    assert len(result.regions) == 2
    assert names(kit, result) == ["yellow", "white"]
    face, eye = result.regions
    assert face.touches_background
    assert not eye.touches_background
    assert eye.enclosed_by == face.id
    assert eye.kind is RegionKind.DETAIL  # G7: enclosed, 3 % of the drawing, not dark
    # all the background is one piece that reaches the border: no hole
    assert kit.count_blobs(result.labels == 0) == 1


def test_G10_inside_of_a_closed_outline_is_a_region(kit):
    result = analyze(kit.drawing("ring_closed"), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["white", "black"]  # the paper inside is the larger region
    inside, line = result.regions
    assert inside.enclosed_by == line.id
    assert inside.kind is RegionKind.FILL  # far more than 15 % of the drawing
    assert kit.fill_ratio(result) > 0.9


def test_G10_wide_opening_makes_the_inside_background(kit):
    result = analyze(kit.drawing("ring_wide_gap"), MID)  # half of one side is missing
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["black"]
    assert kit.fill_ratio(result) < 0.6


def test_G11_explicit_background_colour_is_reported(kit):
    paper = (40, 60, 120)
    picture = kit.single_blob(color=kit.YELLOW, paper=paper)
    options = SketchOptions(work_size=48, background=paper)
    result = analyze(picture, options)
    kit.check_guarantees(result, options)
    assert result.background_color == paper
    assert names(kit, result) == ["yellow"]


@pytest.mark.parametrize("paper", [(255, 255, 255), (200, 225, 245), (25, 25, 30), (240, 200, 60)])
def test_G11_paper_colour_is_worked_out_from_the_border(kit, paper):
    picture = kit.single_blob(color=kit.PURPLE, paper=paper)
    result = analyze(picture, FAST)
    kit.check_guarantees(result, FAST)
    assert len(result.regions) == 1
    assert kit.color_distance(result.regions[0].color, kit.PURPLE) < 50
    for got, want in zip(result.background_color, paper):
        assert abs(got - want) <= 12


def test_G11_drawings_on_coloured_and_dark_paper(kit):
    coloured = analyze(kit.drawing("coloured_paper"), MID)
    kit.check_guarantees(coloured, MID)
    assert sorted(names(kit, coloured)) == ["green", "red"]

    dark = analyze(kit.drawing("dark_paper"), MID)
    kit.check_guarantees(dark, MID)
    assert names(kit, dark) == ["white", "yellow"]
    assert dark.regions[1].enclosed_by == 1


# ==========================================================================
# PART 2 - analyze(): the options
# ==========================================================================
def test_option_close_gaps_bridges_a_small_gap_by_default(kit):
    # 3 picture pixels are about 1.5 working pixels; the default bridges about 4
    result = analyze(kit.drawing("ring_small_gap"), MID)
    kit.check_guarantees(result, MID)
    assert kit.fill_ratio(result) > 0.9


def test_option_close_gaps_larger_value_bridges_a_larger_gap(kit):
    picture = kit.square_ring(8)  # about 4 working pixels at work_size 64
    bridging = SketchOptions(work_size=64, close_gaps_px=4)  # bridges about 8
    closed = analyze(picture, bridging)
    kit.check_guarantees(closed, bridging)
    assert kit.fill_ratio(closed) > 0.9

    never = SketchOptions(work_size=64, close_gaps_px=0)
    opened = analyze(picture, never)
    kit.check_guarantees(opened, never)
    assert kit.fill_ratio(opened) < 0.6
    assert names(kit, opened) == ["black"]


def test_option_background_tolerance_decides_what_counts_as_drawing(kit):
    page = kit.canvas(80, 80)
    kit.put_rect(page, 20, 20, 60, 60, (235, 235, 235))  # 35 away from white
    with pytest.raises(SketchEmptyError):  # default tolerance 48: not different enough
        analyze(page, FAST)
    sensitive = SketchOptions(work_size=48, background_tolerance=10)
    result = analyze(page, sensitive)
    kit.check_guarantees(result, sensitive)
    assert len(result.regions) == 1
    assert kit.fill_ratio(result) > 0.9


def test_option_max_colors_one_merges_everything_that_touches(kit):
    options = SketchOptions(work_size=64, max_colors=1)
    result = analyze(kit.stripes(), options)
    kit.check_guarantees(result, options)
    assert len(result.regions) == 1
    assert kit.fill_ratio(result) > 0.9


def test_option_default_max_colors_keeps_six_colours_apart(kit):
    result = analyze(kit.stripes(), MID)
    kit.check_guarantees(result, MID)
    assert sorted(names(kit, result)) == ["black", "green", "purple", "red", "sky", "yellow"]
    full = SketchOptions(work_size=64, max_colors=16)
    assert sorted(names(kit, analyze(kit.stripes(), full))) == ["black", "green", "purple", "red", "sky", "yellow"]


@pytest.mark.parametrize(
    "options",
    [
        SketchOptions(work_size=16, max_colors=1, close_gaps_px=0),
        SketchOptions(work_size=16, max_colors=16, close_gaps_px=8, min_region_fraction=0.2),
        SketchOptions(work_size=40, background=(255, 255, 255), background_tolerance=1),
        SketchOptions(work_size=40, background=(0, 0, 0), background_tolerance=255),
        SketchOptions(work_size=40, background_tolerance=255),
        SketchOptions(work_size=40, close_gaps_px=8),
        SketchOptions(work_size=33, max_colors=2, min_region_fraction=0.1),
    ],
    ids=lambda o: "-".join(f"{k}={v}" for k, v in o.model_dump().items() if v != SketchOptions().model_dump()[k]),
)
@pytest.mark.parametrize("name", ["antialiased", "stripes", "noise", "face_with_eye"])
def test_option_extremes_give_a_valid_result_or_a_blank_page(kit, name, options):
    try:
        result = analyze(kit.drawing(name), options)
    except SketchEmptyError:
        return  # e.g. a tolerance of 255 can swallow the whole drawing
    kit.check_guarantees(result, options)


# ==========================================================================
# PART 2 - analyze(): the documented warnings
# ==========================================================================
def test_warning_when_no_background_can_be_found(kit):
    picture = kit.canvas(60, 60, kit.RED)  # four colour fields, no paper anywhere
    kit.put_rect(picture, 0, 30, 30, 60, kit.SKY)
    kit.put_rect(picture, 30, 0, 60, 30, kit.GREEN)
    kit.put_rect(picture, 30, 30, 60, 60, kit.YELLOW)
    options = SketchOptions(work_size=48, background=(255, 0, 255))  # a colour the picture does not have
    result = analyze(picture, options)
    kit.check_guarantees(result, options)
    assert len(result.warnings) >= 1
    assert sorted(names(kit, result)) == ["green", "red", "sky", "yellow"]
    assert kit.fill_ratio(result) > 0.9  # the whole picture was used


def test_warning_when_a_very_small_picture_is_enlarged(kit):
    tiny = kit.canvas(7, 7)
    kit.put_rect(tiny, 1, 1, 6, 6, kit.RED)  # 25 pixels
    result = analyze(tiny, MID)
    kit.check_guarantees(result, MID)
    assert len(result.warnings) >= 1
    assert names(kit, result) == ["red"]


def test_warning_when_colours_are_merged_because_of_max_colors(kit):
    options = SketchOptions(work_size=64, max_colors=1)
    result = analyze(kit.stripes(), options)
    assert len(result.warnings) >= 1


def test_warnings_are_plain_text_and_never_raised(kit):
    for name in ("noise", "gradient", "many_squares"):
        result = analyze(kit.drawing(name), FAST)
        assert isinstance(result.warnings, tuple)
        assert all(isinstance(w, str) and w.strip() for w in result.warnings)


# ==========================================================================
# PART 2 - analyze(): SketchInputError
# ==========================================================================
class NotAPicture:
    pass


UNSUPPORTED = {
    "none": None,
    "int": 5,
    "zero": 0,
    "float": 3.14,
    "true": True,
    "false": False,
    "list": [],
    "nested_list": [[255, 0], [0, 255]],
    "tuple": (1, 2, 3),
    "dict": {},
    "dict_with_path": {"path": "sketch.png"},
    "set": {1, 2},
    "object": NotAPicture(),
    "class": NotAPicture,
    "function": len,
    "range": range(10),
    "complex": 1 + 2j,
    "empty_str": "",
    "empty_bytes": b"",
    "empty_bytearray": bytearray(),
}


@pytest.mark.parametrize("case", sorted(UNSUPPORTED))
def test_input_error_for_unsupported_or_empty_sources(case):
    with pytest.raises(SketchInputError):
        analyze(UNSUPPORTED[case])
    with pytest.raises(SketchInputError):
        analyze(UNSUPPORTED[case], FAST)


def test_input_error_is_a_sketch_error_with_a_message():
    with pytest.raises(SketchError) as caught:
        analyze(None)
    assert isinstance(caught.value, Sketch2PieceError)
    assert str(caught.value).strip()


def test_input_error_for_a_path_that_does_not_exist(tmp_path):
    missing = tmp_path / "nowhere" / "dragon.png"
    for source in (str(missing), missing, FsPath(missing), str(tmp_path / "dragon.png")):
        with pytest.raises(SketchInputError):
            analyze(source, FAST)


def test_input_error_for_a_folder(tmp_path):
    folder = tmp_path / "pictures.png"
    folder.mkdir()
    for source in (str(tmp_path), tmp_path, folder, str(folder), FsPath(folder)):
        with pytest.raises(SketchInputError):
            analyze(source, FAST)


@pytest.mark.parametrize("bad_path", ["dragon\x00.png", "x" * 5000 + ".png", "bad|name<>.png", " ", "\n"])
def test_input_error_for_impossible_path_names(bad_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SketchInputError):
        analyze(bad_path, FAST)


def test_input_error_for_a_text_file_renamed_png(tmp_path):
    path = tmp_path / "notes.png"
    path.write_text("this is my shopping list, not a picture\n" * 20, encoding="utf-8")
    with pytest.raises(SketchInputError):
        analyze(path, FAST)
    with pytest.raises(SketchInputError):
        analyze(str(path), FAST)
    with pytest.raises(SketchInputError):
        analyze(path.read_bytes(), FAST)


def test_input_error_for_an_empty_file(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(SketchInputError):
        analyze(path, FAST)


NOT_IMAGES = {
    "prose": b"not an image at all",
    "png_signature_only": b"\x89PNG\r\n\x1a\n",
    "jpeg_start_only": b"\xff\xd8\xff\xe0\x00\x10JFIF\x00",
    "gif_header_only": b"GIF89a",
    "bmp_header_only": b"BM" + b"\x00" * 12,
    "webp_header_only": b"RIFF\x24\x00\x00\x00WEBPVP8 ",
    "svg": b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="5" height="5"/></svg>',
    "zeros": b"\x00" * 4096,
    "pdf": b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n",
    "random": bytes(np.random.default_rng(3).integers(0, 256, size=5000, dtype=np.uint8)),
}


@pytest.mark.parametrize("case", sorted(NOT_IMAGES))
def test_input_error_for_bytes_that_are_not_an_image(case, tmp_path):
    data = NOT_IMAGES[case]
    with pytest.raises(SketchInputError):
        analyze(data, FAST)
    with pytest.raises(SketchInputError):
        analyze(bytearray(data), FAST)
    path = tmp_path / "broken.png"
    path.write_bytes(data)
    with pytest.raises(SketchInputError):
        analyze(path, FAST)


@pytest.mark.parametrize("ext", ["png", "jpg", "bmp", "gif", "webp"])
@pytest.mark.parametrize("keep", [0.5, 0.1])
def test_input_error_for_a_truncated_image(kit, tmp_path, ext, keep):
    fmt, save_kw = FILE_TYPES[ext]
    if ext == "webp":
        save_kw = {"lossless": False, "quality": 95}
    # a busy picture, so the file is long and cutting it really loses pixels
    busy = np.random.default_rng(5).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    whole = kit.encode(busy, fmt, **save_kw)
    cut = whole[: max(12, int(len(whole) * keep))]
    with pytest.raises(SketchInputError):
        analyze(cut, FAST)
    path = tmp_path / f"cut.{ext}"
    path.write_bytes(cut)
    with pytest.raises(SketchInputError):
        analyze(str(path), FAST)


BAD_DTYPES = ["float64", "float32", "float16", "int32", "int64", "int16", "int8", "uint16", "uint32", "bool", "complex64"]


@pytest.mark.parametrize("dtype", BAD_DTYPES)
def test_input_error_for_arrays_of_the_wrong_dtype(kit, dtype):
    picture = kit.two_touching()
    for arr in (picture.astype(dtype), picture[:, :, 0].astype(dtype)):
        with pytest.raises(SketchInputError):
            analyze(arr, FAST)
    if dtype.startswith("float"):
        with pytest.raises(SketchInputError):
            analyze((picture / 255.0).astype(dtype), FAST)


def test_input_error_for_object_and_text_arrays():
    with pytest.raises(SketchInputError):
        analyze(np.full((20, 20, 3), None, dtype=object), FAST)
    with pytest.raises(SketchInputError):
        analyze(np.full((20, 20), "red"), FAST)


BAD_SHAPES = [(40, 40, 2), (40, 40, 5), (40, 40, 1), (40,), (), (2, 40, 40, 3), (40, 40, 3, 1), (40, 40, 0)]


@pytest.mark.parametrize("shape", BAD_SHAPES, ids=str)
def test_input_error_for_arrays_of_the_wrong_shape(shape):
    arr = np.full(shape, 255, dtype=np.uint8)
    if arr.ndim >= 2 and arr.size:
        arr[10:30, 10:30] = 0  # there is a drawing; only the shape is wrong
    with pytest.raises(SketchInputError):
        analyze(arr, FAST)


@pytest.mark.parametrize("shape", [(0, 10, 3), (10, 0, 3), (0, 0, 3), (0, 10), (10, 0), (0, 0), (0, 10, 4)], ids=str)
def test_input_error_for_a_picture_with_a_zero_side(shape):
    with pytest.raises(SketchInputError):
        analyze(np.zeros(shape, dtype=np.uint8), FAST)


def test_input_error_for_an_array_above_64_megapixels():
    huge = np.zeros((8200, 8200), dtype=np.uint8)  # 67 megapixels, grey
    huge[100:400, 100:400] = 255  # not blank: only the size is wrong
    with pytest.raises(SketchInputError):
        analyze(huge, FAST)


def test_input_error_for_an_image_file_above_64_megapixels(tmp_path):
    image = Image.new("1", (8200, 8200), 1)  # 67 megapixels, a few kilobytes as PNG
    image.paste(0, (100, 100, 400, 400))  # not blank: only the size is wrong
    path = tmp_path / "huge.png"
    image.save(path, format="PNG")
    del image
    assert path.stat().st_size < 1_000_000
    with pytest.raises(SketchInputError):
        analyze(path, FAST)
    with pytest.raises(SketchInputError):
        analyze(path.read_bytes(), FAST)


def test_input_error_for_a_blank_image_file_above_64_megapixels(tmp_path):
    # size is checked first: an oversized picture is an input error even
    # when it would also be a blank page
    path = tmp_path / "huge_blank.png"
    Image.new("1", (8200, 8200), 1).save(path, format="PNG")
    with pytest.raises(SketchInputError):
        analyze(str(path), FAST)


def test_input_error_for_a_real_image_file_over_50_megabytes(kit, tmp_path):
    path = tmp_path / "heavy.bmp"
    try:
        image = Image.new("RGB", (4300, 4300), kit.WHITE)  # 18 megapixels: allowed
        image.paste(kit.RED, (1000, 1000, 3000, 3000))
        image.save(path, format="BMP")  # 55 MB uncompressed: not allowed
        del image
        assert path.stat().st_size > 53_000_000
        with pytest.raises(SketchInputError):
            analyze(path, FAST)
    finally:
        path.unlink(missing_ok=True)


def test_input_error_for_junk_over_50_megabytes_behind_a_png_header(tmp_path):
    path = tmp_path / "junk.png"
    try:
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n")
            handle.write(os.urandom(1 << 20))
            handle.truncate(54_000_000)
        with pytest.raises(SketchInputError):
            analyze(str(path), FAST)
    finally:
        path.unlink(missing_ok=True)


WRONG_OPTIONS = {
    "dict": {"work_size": 32},
    "int": 32,
    "str": "fast",
    "tuple": (32,),
    "list": [],
    "true": True,
    "false": False,
    "zero": 0,
    "class": SketchOptions,
    "object": NotAPicture(),
    "dumped": SketchOptions().model_dump(),
}


@pytest.mark.parametrize("case", sorted(WRONG_OPTIONS))
def test_input_error_for_options_of_the_wrong_type(kit, case):
    with pytest.raises(SketchInputError):
        analyze(kit.two_touching(), WRONG_OPTIONS[case])
    with pytest.raises(SketchInputError):
        analyze(kit.encode(kit.two_touching()), options=WRONG_OPTIONS[case])


# ==========================================================================
# PART 2 - analyze(): SketchEmptyError
# ==========================================================================
@pytest.mark.parametrize("color", [(255, 255, 255), (0, 0, 0), (225, 45, 45), (128, 128, 128)], ids=str)
def test_empty_error_for_a_page_of_one_flat_colour(kit, color):
    flat = kit.canvas(64, 64, color)
    with pytest.raises(SketchEmptyError):
        analyze(flat, FAST)
    with pytest.raises(SketchEmptyError):
        analyze(flat)
    rgba = np.dstack([flat, np.full((64, 64), 255, dtype=np.uint8)])
    with pytest.raises(SketchEmptyError):
        analyze(rgba, FAST)
    with pytest.raises(SketchEmptyError):
        analyze(np.full((64, 64), color[0], dtype=np.uint8), FAST)


@pytest.mark.parametrize("ext", sorted(FILE_TYPES))
def test_empty_error_for_a_blank_image_file(kit, tmp_path, ext):
    fmt, save_kw = FILE_TYPES[ext]
    data = kit.encode(kit.canvas(64, 64), fmt, **save_kw)
    with pytest.raises(SketchEmptyError):
        analyze(data, FAST)
    path = tmp_path / f"blank.{ext}"
    path.write_bytes(data)
    with pytest.raises(SketchEmptyError):
        analyze(path, FAST)


def test_empty_error_is_a_sketch_error_but_not_an_input_error(kit):
    with pytest.raises(SketchError) as caught:
        analyze(kit.canvas(32, 32))
    assert isinstance(caught.value, SketchEmptyError)
    assert not isinstance(caught.value, SketchInputError)


@pytest.mark.parametrize("mark", [(1, 1), (3, 3), (3, 5), (1, 15)], ids=str)
def test_empty_error_when_fewer_than_16_pixels_are_drawn(kit, mark):
    page = kit.canvas(100, 100)
    kit.put_rect(page, 40, 40, 40 + mark[0], 40 + mark[1], kit.BLACK)
    assert mark[0] * mark[1] < 16
    with pytest.raises(SketchEmptyError):
        analyze(page, FAST)
    with pytest.raises(SketchEmptyError):
        analyze(kit.encode(page), FAST)


def test_sixteen_drawn_pixels_are_enough(kit):
    page = kit.canvas(100, 100)
    kit.put_rect(page, 40, 40, 44, 44, kit.BLACK)  # exactly 16 pixels
    result = analyze(page, FAST)
    kit.check_guarantees(result, FAST)
    assert len(result.regions) == 1


@pytest.mark.parametrize("shape", [(1, 1, 3), (3, 3, 3), (3, 5, 3), (1, 15, 3), (2, 2), (3, 5, 4)], ids=str)
def test_empty_error_for_pictures_with_fewer_than_16_pixels(shape):
    # whatever is on it, a picture this small cannot hold 16 drawn pixels
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 256, size=shape, dtype=np.uint8)
    if len(shape) == 3 and shape[2] == 4:
        picture[:, :, 3] = 255
    with pytest.raises(SketchEmptyError):
        analyze(picture, FAST)


# ==========================================================================
# PART 2 - analyze(): the source is never modified, nothing is written
# ==========================================================================
@pytest.mark.parametrize("name", ["antialiased", "transparent", "grey", "noise"])
def test_array_source_is_not_modified(kit, name):
    picture = kit.drawing(name)
    before = picture.copy()
    flags = (picture.flags.writeable, picture.dtype, picture.shape)
    analyze(picture, FAST)
    assert np.array_equal(picture, before)
    assert (picture.flags.writeable, picture.dtype, picture.shape) == flags


def test_array_source_is_not_modified_when_the_call_fails(kit):
    blank = kit.canvas(40, 40)
    before = blank.copy()
    with pytest.raises(SketchEmptyError):
        analyze(blank, FAST)
    assert np.array_equal(blank, before)


def test_result_does_not_share_memory_with_the_source(kit):
    picture = kit.two_touching()
    result = analyze(picture, FAST)
    labels_before = result.labels.copy()
    picture[:] = 0  # scribbling on the source afterwards must not reach the result
    assert np.array_equal(result.labels, labels_before)


def test_bytearray_source_is_not_modified(kit):
    data = bytearray(kit.encode(kit.drawing("antialiased")))
    before = bytes(data)
    analyze(data, FAST)
    assert bytes(data) == before


def snapshot(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
    }


def test_file_source_is_not_modified_and_nothing_is_written(kit, tmp_path, monkeypatch):
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    good = pictures / "dragon.png"
    good.write_bytes(kit.encode(kit.drawing("antialiased")))
    blank = pictures / "blank.png"
    blank.write_bytes(kit.encode(kit.canvas(40, 40)))
    broken = pictures / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    content = good.read_bytes()
    before = snapshot(tmp_path)

    analyze(good, FAST)
    analyze(str(good), SketchOptions(work_size=32, max_colors=2))
    analyze(good.read_bytes(), FAST)
    with pytest.raises(SketchEmptyError):
        analyze(blank, FAST)
    with pytest.raises(SketchInputError):
        analyze(broken, FAST)
    with pytest.raises(SketchInputError):
        analyze(pictures / "missing.png", FAST)

    assert good.read_bytes() == content
    assert snapshot(tmp_path) == before  # nothing new, nothing changed, anywhere
    assert list(workdir.iterdir()) == []
