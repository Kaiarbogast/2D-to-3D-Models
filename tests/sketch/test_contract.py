"""Contract tests for the ``sketch`` module (black box).

Written from ``contracts/sketch.py`` (and, for the rule on safe file names,
``contracts/common.py``) alone.  The file has two halves:

1. the data types of the contract (Region, SketchAnalysis, SketchOptions,
   derive_regions, is_safe_name) - their documented rules and refusals;
2. ``analyze`` - every accepted input form, every numbered guarantee G1-G11,
   the documented warnings, every documented error, and "the source is never
   modified and nothing is written to disk".

Revision 3 of the contract added three more parts at the end of the file:

3. the new data: ``Region.layer``, the player's ``picture``, ``layer_boxes``,
   ``base_ids``, ``row_solidity``, ``base_box``, ``SketchLayer``;
4. ``analyze`` again: coloured outlines (G7), the picture (G12) and nearly
   closed outlines (G13);
5. ``analyze_layers`` - a base drawing with items stacked on it (A1-A7) and
   every documented error.

Revision 3.1 settled three wordings, and the tests follow: the picture scale
is given by a sum (G12 - the smallest whole number that is at least the factor
by which the drawing was reduced); an item is kept wherever it is placed, also
wholly outside the canvas, so only a blank item or one completely covered or
rubbed out has "nothing to show" (SketchLayer, A6); and every closed opening is
reported, hairline breaks included, unless ``gap_ratio`` is 0 (G13).

Revision 3.1 also added rule A8 - a piece keeps its detail while it wears
items: the raster of a stack may grow up to ``min(MAX_RASTER, STACK_GROW *
work_size)`` so that the base is read at the resolution it has on its own; only
a stack that does not fit that limit is scaled down, with a warning.  The tests
of A8 stand at the end of part 5; the earlier tests of stacks no longer hold a
stack to ``work_size`` (see ``check_guarantees`` in conftest.py).

And rule A9 - paper between pictures stays paper: every picture is read on its
own, so paper that only the pictures TOGETHER surround (the gap between a piece
and the item beside it) is never enclosed, while a picture's own nearly closed
outline still is.  The tests of A9 follow those of A8; ``check_guarantees`` now
holds every region - the paper-coloured ones too - to the box of its own
picture.

And rule A10 - the piece keeps its regions: an item must not change how the
piece itself is read.  While a stack fits the limit of A8, every region of the
piece that no extra covers or rubs is in the stack with exactly the same
pixels, colour and kind as on its own, and when there are more regions than
MAX_REGIONS it is the items that give some up.  With it came two points of A9:
a rubber is read like any other picture (a closed ring rubs out the whole
disc, on white paper and on a see-through sheet alike) and a stack carries no
warning sentence twice.  These tests follow those of A9; ``check_guarantees``
holds the regions of the base of a stack to G5 and G7 in the form A10 gives
them.

Test names carry the rule they check (``test_G4_...``, ``test_A3_...``).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from contracts.common import RESERVED_NAMES, SAFE_NAME_PATTERN, Sketch2PieceError, is_safe_name
import sketch2piece.sketch as sketch_module
from contracts.sketch import (
    MAX_LAYERS,
    MAX_PICTURE_SCALE,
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
    SketchLayer,
    SketchOptions,
    STACK_GROW,
    derive_regions,
)
from sketch2piece.sketch import analyze


def analyze_layers(*args, **kwargs):
    """The module's second entry point.  It is looked up when a test calls it,
    so that the tests of ``analyze`` still run on a module that does not offer
    ``analyze_layers`` yet (the tests that need it then fail one by one)."""
    return sketch_module.analyze_layers(*args, **kwargs)


FAST = SketchOptions(work_size=48)
MID = SketchOptions(work_size=64)
BIG = SketchOptions(work_size=128)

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
    "outlined_figure",
    "belly_patch",
    "blob_and_stroke",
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
    assert MAX_PICTURE_SCALE == 4
    assert MAX_LAYERS == 12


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
    assert r1.inside is None  # it reaches the paper

    assert r2.area_px == 4
    assert r2.bbox == (2, 2, 3, 3)
    assert r2.centroid == pytest.approx((2.5, 2.5))
    assert r2.neighbors == (1,)
    assert r2.touches_background is False
    assert r2.enclosed_by == 1
    assert r2.inside == 1

    assert r3.area_px == 2
    assert r3.bbox == (6, 2, 6, 3)
    assert r3.centroid == pytest.approx((6.0, 2.5))
    assert r3.neighbors == ()
    assert r3.touches_background is True
    assert r3.enclosed_by is None
    assert r3.inside is None


def test_derive_regions_picture_border_counts_as_background():
    lab = np.ones((8, 8), dtype=np.uint8)
    lab[3:5, 3:5] = 2
    outer, inner = derive_regions(lab, COLORS3[:2])
    assert outer.touches_background is True  # no background pixel at all, only the border
    assert outer.enclosed_by is None
    assert inner.touches_background is False
    assert inner.enclosed_by == 1
    assert outer.inside is None  # the picture border is paper
    assert inner.inside == 1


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
    # ... and each borders two solid regions, so it lies "inside" neither
    assert r2.inside is None and r3.inside is None

    side = np.zeros((8, 8), dtype=np.uint8)
    side[2:6, 1:4] = 1
    side[2:6, 4:7] = 2
    left, right = derive_regions(side, COLORS3[:2])
    assert left.neighbors == (2,) and left.touches_background is True
    assert left.enclosed_by is None  # one neighbour, but it touches background
    assert right.enclosed_by is None
    assert left.inside is None and right.inside is None


def test_derive_regions_kinds_default_to_fill_and_are_taken_over():
    assert [r.kind for r in derive_regions(hand_map(), COLORS3)] == [RegionKind.FILL] * 3
    kinds = [RegionKind.FILL, RegionKind.DETAIL, RegionKind.OUTLINE]
    assert [r.kind for r in derive_regions(hand_map(), COLORS3, kinds)] == kinds


# ---- Region.inside: "what is this region part of", looking THROUGH outlines ----
F, O, D = RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL
GREYS = [(20 * i, 20 * i, 20 * i) for i in range(1, 9)]


def boxes(size: int, *spans) -> np.ndarray:
    """A square label map.  Each span (id, top, left, bottom, right) is painted
    in turn, later ones on top: rows top..bottom-1, columns left..right-1."""
    lab = np.zeros((size, size), dtype=np.uint8)
    for rid, top, left, bottom, right in spans:
        lab[top:bottom, left:right] = rid
    return lab


def derived(lab: np.ndarray, kinds) -> tuple[Region, ...]:
    return derive_regions(lab, GREYS[: int(lab.max())], kinds)


def eye_map() -> np.ndarray:
    """Region 1 = a face, region 2 = a ring drawn on the face, region 3 = the
    eye inside the ring."""
    return boxes(12, (1, 1, 1, 11, 11), (2, 3, 3, 8, 8), (3, 4, 4, 7, 7))


def test_inside_looks_through_the_outline_around_an_eye():
    face, ring, eye = derived(eye_map(), [F, O, D])
    assert eye.enclosed_by == ring.id  # the stroke drawn around it ...
    assert eye.inside == face.id  # ... and what it is really part of
    assert ring.inside is None  # always None for an OUTLINE region
    assert ring.enclosed_by is None  # (the ring has two neighbours)
    assert face.inside is None  # the face reaches the paper


def test_inside_treats_a_ring_that_is_not_an_outline_as_a_solid_region():
    face, ring, eye = derived(eye_map(), [F, F, D])
    assert eye.inside == ring.id  # now the ring itself is what the eye sits in
    assert ring.inside is None  # it borders two solid regions: face and eye
    assert face.inside is None
    # only "is it an OUTLINE" matters - not FILL versus DETAIL, and None means all FILL
    assert [r.inside for r in derived(eye_map(), [F, D, F])] == [None, None, ring.id]
    assert [r.inside for r in derived(eye_map(), None)] == [None, None, ring.id]


def test_inside_is_none_when_the_outline_around_a_region_touches_the_paper():
    lab = boxes(12, (1, 1, 1, 11, 11), (2, 2, 2, 10, 10))  # 1 = outline, 2 = body
    outline, body = derived(lab, [O, F])
    assert body.enclosed_by == outline.id
    assert body.touches_background is False
    assert body.inside is None  # it reaches the paper through its outline
    assert outline.inside is None
    # the same map with a solid frame instead of a stroke: the body lies inside the frame
    assert [r.inside for r in derived(lab, [F, F])] == [None, 1]


def test_inside_with_two_separate_outline_groups():
    # 1 = body outline (touches the paper), 2 = body, 3 = eye ring, 4 = eye
    lab = boxes(16, (1, 1, 1, 15, 15), (2, 2, 2, 14, 14), (3, 5, 5, 10, 10), (4, 6, 6, 9, 9))
    outline, body, ring, eye = derived(lab, [O, F, O, D])
    assert eye.enclosed_by == ring.id and eye.inside == body.id
    assert body.inside is None  # its own outline touches the paper
    assert body.enclosed_by is None  # two neighbours: outline and ring
    assert outline.inside is None and ring.inside is None


def test_inside_is_none_when_the_ring_joins_an_outline_that_touches_the_paper():
    # as above, but the eye ring is drawn against the body outline: one connected group of strokes
    lab = boxes(16, (1, 1, 1, 15, 15), (2, 2, 2, 14, 14), (3, 2, 2, 7, 7), (4, 3, 3, 6, 6))
    outline, body, ring, eye = derived(lab, [O, F, O, D])
    assert ring.neighbors == (1, 2, 4)
    assert eye.enclosed_by == ring.id
    assert eye.inside is None  # through the strokes around it, it reaches the paper
    assert body.inside is None


def test_inside_looks_through_a_connected_group_of_outline_regions():
    # 1 = face, 2 and 3 = two rings drawn one inside the other (touching), 4 = eye
    lab = boxes(14, (1, 1, 1, 13, 13), (2, 3, 3, 10, 10), (3, 4, 4, 9, 9), (4, 5, 5, 8, 8))
    face, outer, inner, eye = derived(lab, [F, O, O, D])
    assert eye.enclosed_by == inner.id
    assert eye.inside == face.id  # through both strokes
    assert outer.inside is None and inner.inside is None

    # if the inner ring is a band of solid colour instead (an iris), the eye sits in the
    # band, and the band - the face on one side (through the ring), the eye on the other -
    # lies inside neither
    face, outer, band, eye = derived(lab, [F, O, F, D])
    assert eye.inside == band.id
    assert band.inside is None


def test_inside_with_nested_outlines_and_a_solid_region_between_them():
    # 1 = face, 2 = ring, 3 = iris, 4 = ring, 5 = pupil
    lab = boxes(16, (1, 1, 1, 15, 15), (2, 3, 3, 12, 12), (3, 4, 4, 11, 11), (4, 5, 5, 10, 10), (5, 6, 6, 9, 9))
    face, ring_a, iris, ring_b, pupil = derived(lab, [F, O, F, O, D])
    assert pupil.enclosed_by == ring_b.id and pupil.inside == iris.id
    assert iris.inside is None  # the face through one ring, the pupil through the other
    assert face.inside is None
    assert ring_a.inside is None and ring_b.inside is None


def test_inside_of_a_region_between_two_solid_regions_is_none():
    # 1 = face, 2 = a patch on it, 3 and 4 = short strokes on the patch's left and right edge
    lab = boxes(14, (1, 1, 1, 13, 13), (2, 5, 5, 9, 9), (3, 5, 4, 9, 5), (4, 5, 9, 9, 10))
    face, patch, left, right = derived(lab, [F, D, O, O])
    assert patch.neighbors == (1, 3, 4)
    assert patch.enclosed_by is None
    assert patch.inside == face.id  # both strokes lead to the face (and back to the patch itself)

    # make the right-hand stroke a solid region: the patch now borders two solids
    face, patch, left, right = derived(lab, [F, D, O, F])
    assert patch.inside is None
    assert right.inside is None  # the same goes for that region: face and patch


def test_inside_is_always_none_for_an_outline_region_even_when_enclosed():
    lab = boxes(12, (1, 1, 1, 11, 11), (2, 6, 3, 7, 9))  # a mouth drawn across a face
    face, mouth = derived(lab, [F, O])
    assert mouth.enclosed_by == face.id
    assert mouth.inside is None
    assert derived(lab, [F, D])[1].inside == face.id  # the same mark when it is not a stroke


def test_inside_is_not_disturbed_by_a_stroke_drawn_on_the_region_itself():
    # 1 = body, 2 = a patch on it, 3 = a stroke drawn across the patch
    lab = boxes(14, (1, 1, 1, 13, 13), (2, 3, 3, 11, 11), (3, 6, 5, 7, 9))
    body, patch, stroke = derived(lab, [F, F, O])
    assert patch.neighbors == (1, 3)
    assert patch.inside == body.id
    assert stroke.inside is None


def test_derive_regions_takes_kinds_as_words():
    words = ["fill", "outline", "detail"]
    with_words = derived(eye_map(), words)
    assert with_words == derived(eye_map(), [F, O, D])
    assert all(isinstance(r.kind, RegionKind) for r in with_words)
    assert [r.inside for r in with_words] == [None, None, 1]
    assert derived(eye_map(), tuple(words)) == with_words
    assert derived(eye_map(), ["fill", O, "detail"]) == with_words
    assert SketchAnalysis.from_labels(eye_map(), GREYS[:3], words).regions == with_words


BAD_KINDS = {
    "unknown_word": ["fill", "outline", "blob"],
    "capital_letters": ["FILL", "outline", "detail"],
    "numbers": [1, 2, 3],
    "none_entry": [None, "fill", "fill"],
    "booleans": [True, False, True],
    "nested_list": [["fill"], "fill", "fill"],
    "one_text": "fod",
    "too_few": ["fill", "outline"],
    "too_many": ["fill", "fill", "fill", "fill"],
    "empty": [],
}


@pytest.mark.parametrize("case", sorted(BAD_KINDS))
def test_derive_regions_refuses_kinds_that_are_not_kinds(case):
    with pytest.raises(ValueError):
        derived(eye_map(), BAD_KINDS[case])
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(eye_map(), GREYS[:3], BAD_KINDS[case])


WRONG_INSIDE = {
    "eye_in_nothing": (2, None),
    "eye_in_its_ring": (2, 2),  # what enclosed_by says, which is not what inside means
    "eye_in_itself": (2, 3),
    "face_in_the_eye": (0, 3),
    "ring_in_the_face": (1, 1),  # an OUTLINE region is never inside anything
}


@pytest.mark.parametrize("case", sorted(WRONG_INSIDE))
def test_analysis_refuses_a_wrong_inside(case):
    good = SketchAnalysis.from_labels(eye_map(), GREYS[:3], [F, O, D])
    assert [r.inside for r in good.regions] == [None, None, 1]
    index, value = WRONG_INSIDE[case]
    regions = list(good.regions)
    regions[index] = Region(**{**regions[index].model_dump(), "inside": value})
    with pytest.raises(ValueError):
        SketchAnalysis(width=12, height=12, labels=eye_map(), regions=tuple(regions))


def test_analysis_refuses_a_changed_outline_without_a_new_inside():
    good = SketchAnalysis.from_labels(eye_map(), GREYS[:3], [F, O, D])
    regions = list(good.regions)
    regions[1] = Region(**{**regions[1].model_dump(), "kind": F})  # the ring is no stroke any more ...
    with pytest.raises(ValueError):  # ... so the eye's stored inside (the face) is now wrong
        SketchAnalysis(width=12, height=12, labels=eye_map(), regions=tuple(regions))

    # FILL versus DETAIL makes no difference to inside: this change is accepted
    regions = list(good.regions)
    regions[2] = Region(**{**regions[2].model_dump(), "kind": F})
    SketchAnalysis(width=12, height=12, labels=eye_map(), regions=tuple(regions))
    # and so is the map with every number worked out afresh
    assert SketchAnalysis.from_labels(eye_map(), GREYS[:3], [F, F, D]).regions[2].inside == 2


def test_inside_is_written_to_json_and_read_back():
    analysis = SketchAnalysis.from_labels(eye_map(), GREYS[:3], [F, O, D])
    document = json.loads(analysis.model_dump_json())
    assert [r["inside"] for r in document["regions"]] == [None, None, 1]
    assert [r["enclosed_by"] for r in document["regions"]] == [None, None, 2]
    assert SketchAnalysis.model_validate_json(analysis.model_dump_json()).regions == analysis.regions
    document["regions"][2]["inside"] = 2  # a hand-edited file with a wrong number is refused
    with pytest.raises(ValueError):
        SketchAnalysis.model_validate(document)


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
    "inside_missing": (1, {"inside": None}),
    "inside_invented": (0, {"inside": 2}),
    "inside_wrong_region": (1, {"inside": 3}),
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
    assert options.work_size == 256
    assert options.max_colors == 8
    assert options.background is None
    assert options.background_tolerance == 48
    assert options.min_region_fraction == pytest.approx(0.003)
    assert options.close_gaps_px == 2
    assert options.gap_ratio == pytest.approx(0.25)
    assert options.keep_picture is True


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
    ("gap_ratio", 0.0, -0.001),
    ("gap_ratio", 0.5, 0.5001),
    ("gap_ratio", 0.25, float("nan")),
    ("keep_picture", False, "perhaps"),
    ("keep_picture", True, None),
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


# ---- the rule for safe file names (contracts/common.py) ---------------------
DEVICE_NAMES = ["CON", "PRN", "AUX", "NUL"] + [f"COM{i}" for i in range(1, 10)] + [f"LPT{i}" for i in range(1, 10)]

SAFE_NAMES = [
    "dragon", "Dragon_01", "a", "Z", "7", "9lives", "green-dragon", "x_-_x", "A" * 64, "piece-2026-12-31",
    "COM10", "LPT10", "CONSOLE", "NULL", "AUX1", "COM", "LPT", "nul_", "con-1", "prn2", "Icon",
]  # fmt: skip
UNSAFE_NAMES = [
    "", "-dragon", "_dragon", "dragon.png", "NUL.glb", "dra gon", " dragon", "dragon ", "dragon\n", "dragon\r\n",
    "dragon\r", "\ndragon", "dragon\t", "dragon\x00", "a/b", "a\\b", "..", ".", "../up", "A" * 65, "drágon",
    "ｄragon", "дракон", "a:b", "dragon*", "dragon?", "C:dragon", "dragon\u2028",
]  # fmt: skip


def test_safe_name_pattern_and_reserved_names_are_the_documented_ones():
    assert SAFE_NAME_PATTERN == r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
    assert set(RESERVED_NAMES) == set(DEVICE_NAMES)
    assert len(DEVICE_NAMES) == 22


@pytest.mark.parametrize("name", SAFE_NAMES)
def test_safe_name_accepts_plain_names(name):
    assert is_safe_name(name) is True


@pytest.mark.parametrize("name", UNSAFE_NAMES, ids=ascii)
def test_safe_name_refuses_anything_that_could_leave_the_folder_or_is_not_plain(name):
    assert is_safe_name(name) is False


def test_safe_name_refuses_a_trailing_line_break():
    for good in ("dragon", "a", "A" * 63, "COM10"):
        assert is_safe_name(good) is True
        for ending in ("\n", "\r\n", "\r", "\n\n"):
            assert is_safe_name(good + ending) is False, repr(good + ending)


@pytest.mark.parametrize("name", DEVICE_NAMES)
def test_safe_name_refuses_windows_device_names_in_any_letter_case(name):
    zigzag = "".join(ch.lower() if i % 2 else ch.upper() for i, ch in enumerate(name))
    for spelled in (name, name.lower(), name.capitalize(), name.swapcase(), zigzag, zigzag.swapcase()):
        assert is_safe_name(spelled) is False, spelled
    # only the exact device names: with anything added they are ordinary names again
    for longer in (name + "0", name + "_", name + "-x", "x" + name, name + name):
        assert is_safe_name(longer) is True, longer


@pytest.mark.parametrize(
    "thing",
    [None, 5, 3.5, True, b"dragon", bytearray(b"dragon"), ["dragon"], ("dragon",), {"dragon": 1}, Path("dragon"), object()],
    ids=lambda v: type(v).__name__,
)
def test_safe_name_is_false_for_anything_that_is_not_text(thing):
    assert is_safe_name(thing) is False  # and it never raises


def test_module_offers_the_documented_entry_point():
    parameters = inspect.signature(analyze).parameters
    assert list(parameters) == ["source", "options"]
    assert parameters["options"].default is None
    assert parameters["source"].default is inspect.Parameter.empty


def test_module_offers_both_documented_entry_points():
    from sketch2piece.sketch import analyze as first, analyze_layers as second  # the documented import

    assert first is analyze and callable(second)
    assert isinstance(sketch_module, SketchAnalyzer)
    parameters = inspect.signature(second).parameters
    assert list(parameters) == ["base", "extras", "options"]
    assert parameters["base"].default is inspect.Parameter.empty
    assert parameters["extras"].default is not inspect.Parameter.empty  # may be left out (A1)
    assert parameters["options"].default is None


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


def test_G1_G2_follow_the_default_work_size_of_256(kit):
    assert SketchOptions().work_size == 256
    for picture in (kit.single_blob(size=96), kit.single_blob(size=600)):  # one enlarged, one reduced
        for result in (analyze(picture), analyze(picture, None), analyze(picture, SketchOptions())):
            assert max(result.width, result.height) <= 256
            c0, r0, c1, r1 = result.silhouette_bbox
            assert max(c1 - c0 + 1, r1 - r0 + 1) >= 256 - 6
            kit.check_guarantees(result, None)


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


def by_colour(kit, result) -> dict:
    """Regions grouped by the name of the nearest palette colour, largest first."""
    groups: dict = {}
    for region in result.regions:
        groups.setdefault(kit.nearest(region.color), []).append(region)
    return groups


def assert_figure_kinds(kit, result, wing: bool = True) -> None:
    """G7 for the main regions of ``kit.outlined_figure``: the body is FILL,
    the strokes are OUTLINE, the eye is DETAIL inside the body, and the wing
    that sticks out is FILL."""
    groups = by_colour(kit, result)
    assert {"green", "black", "white"} <= set(groups), sorted(groups)
    kit.check_outlined_figure(result, wing=wing)


def test_G7_thin_dark_line_around_a_fill_is_outline(kit):
    result = analyze(kit.outlined_disc(), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "black"]
    fill, line = result.regions
    assert line.kind is RegionKind.OUTLINE
    assert line.touches_background
    assert fill.enclosed_by == line.id  # enclosed by its own outline ...
    assert fill.inside is None  # ... which touches the paper: it is inside nothing
    assert fill.kind is RegionKind.FILL


def test_G7_outlined_figure_body_fill_strokes_outline_eye_detail_wing_fill(kit):
    result = analyze(kit.outlined_figure(), BIG)
    kit.check_guarantees(result, BIG)
    assert_figure_kinds(kit, result)


def test_G7_outlined_wing_that_sticks_out_of_the_body_is_fill(kit):
    result = analyze(kit.outlined_figure(), BIG)
    groups = by_colour(kit, result)
    wing, outline = groups["red"][0], groups["black"][0]
    assert outline.kind is RegionKind.OUTLINE and outline.touches_background
    assert not wing.touches_background
    assert wing.enclosed_by == outline.id  # "enclosed" only by the stroke drawn around it ...
    assert wing.inside is None  # ... and that stroke touches the paper
    assert wing.area_px < 0.15 * result.silhouette_area_px
    assert wing.kind is RegionKind.FILL


def test_G7_outlined_eye_is_detail_inside_the_region_it_sits_in(kit):
    result = analyze(kit.outlined_figure(wing=False), BIG)
    kit.check_guarantees(result, BIG)
    assert_figure_kinds(kit, result, wing=False)
    groups = by_colour(kit, result)
    eye, body = groups["white"][0], groups["green"][0]
    assert eye.enclosed_by is not None
    ring = result.region(eye.enclosed_by)
    assert kit.nearest(ring.color) == "black" and ring.kind is RegionKind.OUTLINE
    assert not ring.touches_background
    assert eye.inside == body.id != ring.id


def test_G7_outlined_belly_patch_is_detail(kit):
    result = analyze(kit.drawing("belly_patch"), BIG)
    kit.check_guarantees(result, BIG)
    assert_figure_kinds(kit, result, wing=False)
    patch = by_colour(kit, result)["white"][0]
    assert patch.area_px > 0.04 * result.silhouette_area_px  # a patch, not a dot


def test_G7_the_ring_around_an_eye_is_outline_but_a_round_pupil_is_not(kit):
    ringed = analyze(kit.outlined_figure(wing=False), BIG)
    rings = [r for r in by_colour(kit, ringed)["black"] if not r.touches_background]
    assert len(rings) == 1 and rings[0].kind is RegionKind.OUTLINE

    result = analyze(kit.outlined_figure(wing=False, ring=False, eye_color=kit.BLACK), BIG)
    kit.check_guarantees(result, BIG)
    blacks = by_colour(kit, result)["black"]
    pupils = [r for r in blacks if not r.touches_background]
    outlines = [r for r in blacks if r.touches_background]
    assert len(pupils) == 1 and len(outlines) == 1
    assert outlines[0].kind is RegionKind.OUTLINE
    assert pupils[0].kind is RegionKind.DETAIL  # dark, but round: not a stroke
    assert pupils[0].inside == 1  # it sits in the body


def test_G7_small_mark_inside_a_region_is_detail_whatever_its_colour(kit):
    for eye_colour, name in ((kit.YELLOW, "yellow"), (kit.WHITE, "white"), (kit.RED, "red"), (kit.BLACK, "black")):
        result = analyze(kit.face_with_eye(face=kit.SKY, eye=eye_colour), MID)
        kit.check_guarantees(result, MID)
        assert names(kit, result) == ["sky", name]
        face, eye = result.regions
        assert face.kind is RegionKind.FILL
        assert eye.enclosed_by == face.id and eye.inside == face.id
        assert eye.area_px < 0.15 * result.silhouette_area_px
        assert eye.kind is RegionKind.DETAIL, f"the {name} eye is {eye.kind.value}"


def test_G7_a_region_inside_another_but_covering_15_percent_or_more_is_fill(kit):
    # a yellow blob (a square with a bump on every side - nothing like a stroke,
    # and only a quarter of its edge lies against the patch) with a red patch
    # of 20 % of the drawing in one corner of it
    picture = kit.canvas(180, 180)
    kit.put_rect(picture, 40, 40, 140, 140, kit.YELLOW)
    for top, left in ((20, 80), (140, 80), (80, 20), (80, 140)):
        kit.put_rect(picture, top, left, top + 20, left + 20, kit.YELLOW)
    kit.put_rect(picture, 50, 50, 98, 98, kit.RED)
    result = analyze(picture, MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "red"]
    blob, patch = result.regions
    assert kit.edge_share(result.labels, blob.id) < 1 / 3 - 0.04
    assert patch.inside == blob.id
    assert patch.area_px > 0.17 * result.silhouette_area_px
    assert [r.kind for r in result.regions] == [RegionKind.FILL, RegionKind.FILL]


def test_G7_a_large_core_inside_a_ring_is_never_detail(kit):
    # revision 3: the ring round the core may count as a coloured outline (it is
    # five times longer than thick and 3/8 of its edge lies against the core) or
    # as a solid region - either way the core, 36 % of the drawing, is no DETAIL
    picture = kit.canvas(120, 120)
    kit.put_disc(picture, 60, 60, 50, kit.YELLOW)
    kit.put_disc(picture, 60, 60, 30, kit.RED)
    result = analyze(picture, MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "red"]
    ring, core = result.regions
    assert core.area_px > 0.25 * result.silhouette_area_px
    assert core.kind is RegionKind.FILL
    assert ring.kind in (RegionKind.FILL, RegionKind.OUTLINE)
    assert core.inside == (ring.id if ring.kind is RegionKind.FILL else None)


def test_G7_small_mark_that_reaches_the_paper_is_fill_not_detail(kit):
    picture = kit.canvas(140, 160)
    kit.put_rect(picture, 20, 20, 120, 120, kit.YELLOW)  # 100 x 100
    kit.put_rect(picture, 60, 120, 80, 140, kit.RED)  # 20 x 20 stuck on its right side: 4 %
    result = analyze(picture, MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["yellow", "red"]
    body, bump = result.regions
    assert bump.touches_background and bump.inside is None
    assert bump.area_px < 0.15 * result.silhouette_area_px
    assert [r.kind for r in result.regions] == [RegionKind.FILL, RegionKind.FILL]


def test_G7_small_mark_between_two_regions_is_fill_not_detail(kit):
    picture = kit.two_touching()  # yellow | sky, each 30 wide and 50 high
    kit.put_rect(picture, 42, 42, 58, 58, kit.RED)  # 16 x 16 across the line between them: 8.5 %
    result = analyze(picture, MID)
    kit.check_guarantees(result, MID)
    assert sorted(names(kit, result)) == ["red", "sky", "yellow"]
    mark = result.regions[2]
    assert kit.nearest(mark.color) == "red"
    assert not mark.touches_background
    assert len(mark.neighbors) == 2 and mark.inside is None  # it borders two solid regions
    assert mark.area_px < 0.15 * result.silhouette_area_px
    assert mark.kind is RegionKind.FILL


def test_G7_a_stroke_is_at_least_three_times_longer_than_it_is_thick(kit):
    long_thin = analyze(kit.blob_and_bar(100, 3), BIG)  # 33 times longer than thick
    kit.check_guarantees(long_thin, BIG)
    assert names(kit, long_thin) == ["yellow", "black"]
    assert [r.kind for r in long_thin.regions] == [RegionKind.FILL, RegionKind.OUTLINE]

    stubby = analyze(kit.blob_and_bar(60, 40), BIG)  # only 1.5 times longer than thick
    kit.check_guarantees(stubby, BIG)
    assert names(kit, stubby) == ["yellow", "black"]
    assert [r.kind for r in stubby.regions] == [RegionKind.FILL, RegionKind.FILL]


def test_G7_large_areas_are_fill_whatever_their_colour(kit):
    light = analyze(kit.two_touching(), MID)
    assert [r.kind for r in light.regions] == [RegionKind.FILL, RegionKind.FILL]

    dark = analyze(kit.two_touching(left=kit.BLACK, right=kit.YELLOW), MID)  # dark but not a stroke
    kit.check_guarantees(dark, MID)
    assert sorted(names(kit, dark)) == ["black", "yellow"]
    assert [r.kind for r in dark.regions] == [RegionKind.FILL, RegionKind.FILL]


def test_G7_thin_light_line_around_a_fill_is_outline_too(kit):
    # revision 3: a stroke need not be dark - a light line drawn round a fill
    # has about half of its edge against the fill, and a third is enough
    result = analyze(kit.outlined_disc(line_color=kit.YELLOW, fill=kit.SKY), MID)
    kit.check_guarantees(result, MID)
    assert names(kit, result) == ["sky", "yellow"]
    fill, line = result.regions
    assert kit.edge_share(result.labels, line.id) > 1 / 3 + 0.05
    assert line.kind is RegionKind.OUTLINE
    assert fill.enclosed_by == line.id
    assert fill.inside is None  # looked through, the line reaches the paper
    assert fill.kind is RegionKind.FILL


SIZES_AND_WORK_SIZES = [
    (120, 256), (200, 256), (320, 256), (500, 256),  # the same drawing painted at four sizes
    (240, 96), (240, 128), (240, 192), (240, 384), (240, 512),  # and read at five working sizes
    (120, 384), (500, 96),  # small picture read large, large picture read small
]  # fmt: skip


@pytest.mark.parametrize("size,work_size", SIZES_AND_WORK_SIZES)
def test_G7_kinds_do_not_depend_on_the_size_of_the_drawing_or_the_work_size(kit, size, work_size):
    options = SketchOptions(work_size=work_size)
    result = analyze(kit.outlined_figure(size), options)
    kit.check_guarantees(result, options)
    assert_figure_kinds(kit, result)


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
    assert eye.enclosed_by == face.id and eye.inside == face.id
    assert eye.kind is RegionKind.DETAIL  # G7: inside the face, 3 % of the drawing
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
    result = analyze(kit.drawing("ring_wide_gap"), MID)  # three quarters of one side are missing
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

    # (revision 3: the opening is also small against the area it closes off, so
    # rule G13 has to be switched off as well to see it stay open)
    never = SketchOptions(work_size=64, close_gaps_px=0, gap_ratio=0)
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


# ==========================================================================
# PART 3 - revision 3: the new data (layers, picture, layer boxes, base ids)
# ==========================================================================
def wide_map() -> np.ndarray:
    """8 rows x 12 columns: the three regions of ``hand_map`` on a wider page."""
    lab = np.zeros((8, 12), dtype=np.uint8)
    lab[:, :8] = hand_map()
    return lab


def some_picture(height: int, width: int, scale: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height * scale, width * scale, 3), dtype=np.uint8)


def test_region_layer_defaults_to_the_base_drawing_and_has_limits():
    record = SketchAnalysis.from_labels(hand_map(), COLORS3).regions[0].model_dump()
    assert record["layer"] == 0
    without = {key: value for key, value in record.items() if key != "layer"}
    assert Region(**without).layer == 0
    for allowed in (0, 1, MAX_LAYERS):
        assert Region(**{**record, "layer": allowed}).layer == allowed
    for refused in (-1, MAX_LAYERS + 1, 1.5, "top", None, [1]):
        with pytest.raises(ValidationError):
            Region(**{**record, "layer": refused})


def test_derive_regions_layers_default_to_zero():
    assert [r.layer for r in derive_regions(hand_map(), COLORS3)] == [0, 0, 0]
    assert [r.layer for r in derive_regions(hand_map(), COLORS3, None, None)] == [0, 0, 0]
    assert [r.layer for r in derive_regions(hand_map(), COLORS3, layers=None)] == [0, 0, 0]


GOOD_LAYERS = {
    "list": lambda: [0, 1, 2],
    "tuple": lambda: (0, 0, MAX_LAYERS),
    "array": lambda: np.array([2, 0, 1]),
    "small_array": lambda: np.array([3, 3, 3], dtype=np.uint8),
    "numpy_numbers": lambda: [np.uint8(3), np.int64(0), 7],
    "one_shot": lambda: iter([1, 1, 1]),
    "all_top": lambda: [MAX_LAYERS] * 3,
}


@pytest.mark.parametrize("case", sorted(GOOD_LAYERS))
def test_derive_regions_takes_one_layer_per_region(case):
    wanted = [int(value) for value in GOOD_LAYERS[case]()]
    regions = derive_regions(hand_map(), COLORS3, None, GOOD_LAYERS[case]())
    assert [r.layer for r in regions] == wanted
    assert all(type(r.layer) is int for r in regions)
    # nothing else depends on the layers
    plain = derive_regions(hand_map(), COLORS3)
    for with_layer, without in zip(regions, plain):
        assert with_layer.model_dump(exclude={"layer"}) == without.model_dump(exclude={"layer"})


BAD_LAYERS = {
    "too_few": [0, 1],
    "too_many": [0, 1, 2, 0],
    "empty": [],
    "true": [0, 1, True],
    "false": [False, 0, 0],
    "numpy_bool": [0, np.True_, 0],
    "whole_float": [0, 1.0, 2],
    "numpy_float": [0, np.float64(1.0), 0],
    "fraction": [0, 0.5, 0],
    "text_entry": [0, "1", 2],
    "text": "012",
    "none_entry": [0, None, 2],
    "list_entry": [0, [1], 2],
    "negative": [0, -1, 2],
    "numpy_negative": [0, np.int64(-1), 2],
    "above_the_limit": [0, MAX_LAYERS + 1, 2],
    "huge": [0, 10**30, 2],
    "a_number": 5,
    "a_float": 1.5,
    "an_object": object(),
    "true_alone": True,
}


@pytest.mark.parametrize("case", sorted(BAD_LAYERS))
def test_derive_regions_refuses_layers_that_are_not_layers(case):
    with pytest.raises(ValueError):
        derive_regions(hand_map(), COLORS3, None, BAD_LAYERS[case])
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, layers=BAD_LAYERS[case])


def test_from_labels_layers_give_each_region_its_layer():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3, layers=[0, 2, 1])
    assert [r.layer for r in analysis.regions] == [0, 2, 1]
    plain = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert [r.layer for r in plain.regions] == [0, 0, 0]
    assert np.array_equal(analysis.labels, plain.labels)
    assert (plain.picture, plain.layer_boxes, plain.base_ids) == (None, (), ())  # the documented defaults


def test_layer_is_not_worked_out_from_the_label_map():
    plain = SketchAnalysis.from_labels(hand_map(), COLORS3)
    for layers in ([5, 5, 5], [0, MAX_LAYERS, 3], [1, 0, 0]):
        regions = tuple(r.model_copy(update={"layer": layer}) for r, layer in zip(plain.regions, layers))
        again = SketchAnalysis(width=8, height=8, labels=hand_map(), regions=regions)  # accepted as it is
        assert [r.layer for r in again.regions] == layers


def test_layers_are_written_to_json_and_read_back():
    analysis = SketchAnalysis.from_labels(
        hand_map(), COLORS3, layers=[0, 1, 0], layer_boxes=[(1, 1, 4, 4), (2, 2, 3, 3), None], base_ids=[1, None, 3]
    )
    data = json.loads(analysis.model_dump_json())
    assert [r["layer"] for r in data["regions"]] == [0, 1, 0]
    assert data["layer_boxes"] == [[1, 1, 4, 4], [2, 2, 3, 3], None]
    assert data["base_ids"] == [1, None, 3]
    again = SketchAnalysis.model_validate_json(analysis.model_dump_json())
    assert again.regions == analysis.regions
    assert again.layer_boxes == analysis.layer_boxes == ((1, 1, 4, 4), (2, 2, 3, 3), None)
    assert again.base_ids == analysis.base_ids == (1, None, 3)


# ---- the player's picture ---------------------------------------------------
@pytest.mark.parametrize("scale", range(1, MAX_PICTURE_SCALE + 1))
def test_picture_of_every_allowed_scale_is_accepted(scale):
    for lab in (hand_map(), wide_map()):
        height, width = lab.shape
        picture = some_picture(height, width, scale)
        analysis = SketchAnalysis.from_labels(lab, COLORS3, picture=picture)
        assert isinstance(analysis.picture, np.ndarray) and analysis.picture.dtype == np.uint8
        assert analysis.picture.shape == (height * scale, width * scale, 3)
        assert np.array_equal(analysis.picture, picture)
        assert analysis.picture_scale == scale
        # the constructor takes it too, and the regions do not care
        direct = SketchAnalysis(width=width, height=height, labels=lab, regions=analysis.regions, picture=picture)
        assert np.array_equal(direct.picture, picture)
        assert direct.regions == SketchAnalysis.from_labels(lab, COLORS3).regions


def test_no_picture_means_no_picture_scale():
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert analysis.picture is None and analysis.picture_scale is None
    assert SketchAnalysis.from_labels(hand_map(), COLORS3, picture=None).picture is None


def test_picture_is_kept_as_an_own_copy_and_takes_lists_and_whole_floats():
    picture = some_picture(8, 8, 2)
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3, picture=picture)
    picture[:] = 0  # scribbling on the source afterwards does not reach the analysis
    assert analysis.picture.any()
    with pytest.raises(ValueError):
        analysis.picture[0, 0, 0] = 1  # read-only
    as_lists = SketchAnalysis.from_labels(hand_map(), COLORS3, picture=some_picture(8, 8, 1).tolist())
    assert as_lists.picture.dtype == np.uint8 and np.array_equal(as_lists.picture, some_picture(8, 8, 1))
    as_floats = SketchAnalysis.from_labels(hand_map(), COLORS3, picture=some_picture(8, 8, 1).astype(np.float64))
    assert as_floats.picture.dtype == np.uint8 and np.array_equal(as_floats.picture, some_picture(8, 8, 1))


BAD_PICTURES = {
    "scale_5": lambda: np.zeros((40, 40, 3), np.uint8),
    "scale_8": lambda: np.zeros((64, 64, 3), np.uint8),
    "smaller_than_the_map": lambda: np.zeros((4, 4, 3), np.uint8),
    "taller_only": lambda: np.zeros((16, 8, 3), np.uint8),
    "wider_only": lambda: np.zeros((8, 16, 3), np.uint8),
    "two_and_three": lambda: np.zeros((16, 24, 3), np.uint8),
    "not_a_multiple": lambda: np.zeros((12, 12, 3), np.uint8),
    "one_row_more": lambda: np.zeros((17, 16, 3), np.uint8),
    "one_column_less": lambda: np.zeros((16, 15, 3), np.uint8),
    "swapped_sides": lambda: np.zeros((12, 8, 3), np.uint8),
    "empty": lambda: np.zeros((0, 0, 3), np.uint8),
    "four_channels": lambda: np.zeros((8, 8, 4), np.uint8),
    "one_channel": lambda: np.zeros((8, 8, 1), np.uint8),
    "two_axes": lambda: np.zeros((8, 8), np.uint8),
    "four_axes": lambda: np.zeros((1, 8, 8, 3), np.uint8),
    "above_255": lambda: np.full((8, 8, 3), 256, np.int32),
    "negative": lambda: np.full((8, 8, 3), -1, np.int16),
    "fractions": lambda: np.full((8, 8, 3), 0.5),
    "not_a_number": lambda: np.full((8, 8, 3), np.nan),
    "infinite": lambda: np.full((8, 8, 3), np.inf),
    "text": lambda: "picture.png",
    "bytes": lambda: bytes(8 * 8 * 3),
    "dict": lambda: {"pixels": []},
    "objects": lambda: np.full((8, 8, 3), None, dtype=object),
    "ragged": lambda: [[[1, 2, 3]], [[1, 2]]],
    "a_number": lambda: 7,
}


@pytest.mark.parametrize("case", sorted(BAD_PICTURES))
def test_analysis_refuses_a_picture_of_the_wrong_shape_or_content(case):
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, picture=BAD_PICTURES[case]())
    regions = SketchAnalysis.from_labels(hand_map(), COLORS3).regions
    with pytest.raises(ValidationError):
        SketchAnalysis(width=8, height=8, labels=hand_map(), regions=regions, picture=BAD_PICTURES[case]())


def test_picture_scale_must_be_the_same_for_height_and_width():
    # 8 rows x 12 columns: (16, 36) would be 2 x for the rows and 3 x for the columns
    for shape in ((16, 36, 3), (24, 24, 3), (8, 24, 3), (32, 12, 3)):
        with pytest.raises(ValueError):
            SketchAnalysis.from_labels(wide_map(), COLORS3, picture=np.zeros(shape, np.uint8))
    assert SketchAnalysis.from_labels(wide_map(), COLORS3, picture=np.zeros((16, 24, 3), np.uint8)).picture_scale == 2


def test_picture_is_left_out_of_json_and_dicts():
    picture = some_picture(8, 8, 3)
    analysis = SketchAnalysis.from_labels(hand_map(), COLORS3, warnings=["hello"], picture=picture)
    assert "picture" not in analysis.model_dump()
    assert "picture" not in analysis.model_dump(mode="json")
    text = analysis.model_dump_json()
    assert "picture" not in json.loads(text)
    assert len(text) < 2000  # the 1 700 numbers of the picture are not in it

    again = SketchAnalysis.model_validate_json(text)
    assert again.picture is None and again.picture_scale is None
    assert np.array_equal(again.labels, analysis.labels)
    assert again.regions == analysis.regions and again.warnings == analysis.warnings
    from_dict = SketchAnalysis.model_validate(analysis.model_dump())
    assert from_dict.picture is None and from_dict.regions == analysis.regions
    # the same JSON as an analysis that never had a picture
    assert json.loads(text) == json.loads(SketchAnalysis.from_labels(hand_map(), COLORS3, warnings=["hello"]).model_dump_json())


# ---- layer boxes --------------------------------------------------------------
def test_layer_boxes_are_optional_and_take_none_for_a_drawing_that_put_nothing():
    for boxes in ([(1, 1, 4, 4)], [(0, 0, 7, 7)], [None], [(1, 1, 6, 4), None, (0, 0, 0, 0), (7, 7, 7, 7)]):
        analysis = SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=boxes)
        assert analysis.layer_boxes == tuple(boxes)
    assert SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=iter([(1, 1, 4, 4)])).layer_boxes == ((1, 1, 4, 4),)


def test_layer_boxes_empty_allows_any_layers_otherwise_every_layer_needs_its_position():
    assert SketchAnalysis.from_labels(hand_map(), COLORS3, layers=[0, 5, MAX_LAYERS]).layer_boxes == ()
    box = (1, 1, 6, 4)
    for layers, count, allowed in (
        ([0, 0, 0], 1, True),
        ([0, 1, 0], 1, False),
        ([0, 1, 0], 2, True),
        ([0, 1, 2], 2, False),
        ([0, 1, 2], 3, True),
        ([2, 2, 2], 3, True),  # positions may stay unused
        ([0, 0, MAX_LAYERS], MAX_LAYERS, False),
        ([0, 0, MAX_LAYERS], MAX_LAYERS + 1, True),
    ):
        if allowed:
            analysis = SketchAnalysis.from_labels(hand_map(), COLORS3, layers=layers, layer_boxes=[box] * count)
            assert len(analysis.layer_boxes) == count
        else:
            with pytest.raises(ValueError):
                SketchAnalysis.from_labels(hand_map(), COLORS3, layers=layers, layer_boxes=[box] * count)


BAD_BOXES = {
    "right_of_the_raster": (0, 0, 8, 7),
    "below_the_raster": (0, 0, 7, 8),
    "left_of_the_raster": (-1, 0, 3, 3),
    "above_the_raster": (0, -1, 3, 3),
    "columns_reversed": (4, 1, 1, 4),
    "rows_reversed": (1, 4, 4, 1),
    "far_away": (100, 100, 120, 120),
    "three_numbers": (1, 1, 4),
    "five_numbers": (1, 1, 4, 4, 4),
    "text": "box",
    "fractions": (1.5, 1.0, 4.0, 4.0),
    "a_number": 3,
}


@pytest.mark.parametrize("case", sorted(BAD_BOXES))
def test_analysis_refuses_a_layer_box_outside_the_raster_or_malformed(case):
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=[BAD_BOXES[case]])
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=[(1, 1, 4, 4), None, BAD_BOXES[case]])


def test_layer_boxes_follow_the_width_and_height_of_the_raster():
    assert SketchAnalysis.from_labels(wide_map(), COLORS3, layer_boxes=[(0, 0, 11, 7)]).base_box == (0, 0, 11, 7)
    for box in ((0, 0, 12, 7), (0, 0, 11, 8), (0, 0, 7, 11)):
        with pytest.raises(ValueError):
            SketchAnalysis.from_labels(wide_map(), COLORS3, layer_boxes=[box])


def test_layer_boxes_hold_at_most_the_base_and_max_layers_extras():
    full = SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=[None] * (MAX_LAYERS + 1))
    assert len(full.layer_boxes) == MAX_LAYERS + 1
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=[None] * (MAX_LAYERS + 2))


# ---- base ids -----------------------------------------------------------------
def test_base_ids_name_regions_of_the_base_drawing_or_none():
    for ids in ([1, 2, 3], [3, 2, 1], [None, None], [1], [2, None, 2, 2, None, 1], [None]):
        assert SketchAnalysis.from_labels(hand_map(), COLORS3, base_ids=ids).base_ids == tuple(ids)
    # with items on: only regions of layer 0 may be named
    stacked = SketchAnalysis.from_labels(hand_map(), COLORS3, layers=[0, 1, 0], base_ids=[1, None, 3, 1])
    assert stacked.base_ids == (1, None, 3, 1)


@pytest.mark.parametrize("ids", [[0], [4], [-1], [1, 2, 3, 4], [33], [1, 2.5], ["one"], [[1]]], ids=str)
def test_analysis_refuses_base_ids_that_name_no_region(ids):
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, base_ids=ids)


def test_analysis_refuses_base_ids_that_name_a_region_of_an_item():
    for layers, ids in (([0, 1, 0], [2]), ([0, 1, 0], [1, 2, 3]), ([3, 0, 0], [None, 1]), ([0, 0, MAX_LAYERS], [3])):
        with pytest.raises(ValueError):
            SketchAnalysis.from_labels(hand_map(), COLORS3, layers=layers, base_ids=ids)
        with pytest.raises(ValueError):
            SketchAnalysis.from_labels(hand_map(), COLORS3, layers=layers, layer_boxes=[None] * 13, base_ids=ids)


def test_base_ids_hold_at_most_max_regions_entries():
    assert len(SketchAnalysis.from_labels(hand_map(), COLORS3, base_ids=[1] * MAX_REGIONS).base_ids) == MAX_REGIONS
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, base_ids=[1] * (MAX_REGIONS + 1))
    with pytest.raises(ValueError):
        SketchAnalysis.from_labels(hand_map(), COLORS3, base_ids=[None] * (MAX_REGIONS + 1))


# ---- base_box, row_solidity -----------------------------------------------------
def test_base_box_is_the_first_layer_box_or_else_the_whole_drawing():
    plain = SketchAnalysis.from_labels(hand_map(), COLORS3)
    assert plain.base_box == plain.silhouette_bbox == (1, 1, 6, 4)
    with_box = SketchAnalysis.from_labels(hand_map(), COLORS3, layers=[0, 0, 1], layer_boxes=[(1, 1, 4, 4), (6, 2, 6, 3)])
    assert with_box.base_box == (1, 1, 4, 4)
    assert with_box.silhouette_bbox == (1, 1, 6, 4)
    base_put_nothing = SketchAnalysis.from_labels(hand_map(), COLORS3, layer_boxes=[None, (6, 2, 6, 3)])
    assert base_put_nothing.base_box == (1, 1, 6, 4)


def solidity(lab) -> float:
    return SketchAnalysis.from_labels(np.asarray(lab, dtype=np.uint8), [(9, 9, 9)] * int(np.max(lab))).row_solidity


def test_row_solidity_of_simple_shapes():
    box = np.zeros((10, 10), dtype=np.uint8)
    box[2:8, 1:9] = 1
    assert solidity(box) == 1.0  # a filled shape: every row is one run

    # hand_map: rows 1 and 4 are one run, rows 2 and 3 have the lonely pixels of region 3 beside them
    assert SketchAnalysis.from_labels(hand_map(), COLORS3).row_solidity == pytest.approx(0.5)

    ring = np.zeros((12, 12), dtype=np.uint8)
    ring[1:11, 1:11] = 1
    ring[3:9, 3:9] = 0  # a real hole: 6 of its 10 rows are two runs
    assert solidity(ring) == pytest.approx(0.4)

    filled_ring = ring.copy()
    filled_ring[3:9, 3:9] = 2  # the inside is a region: nothing is broken
    assert solidity(filled_ring) == 1.0

    figure = np.zeros((14, 13), dtype=np.uint8)
    figure[1:13, 5:8] = 1  # a body 12 rows high ...
    figure[4:9, 1:3] = 2  # ... with an arm held away from it on each side, 5 rows
    figure[4:9, 10:12] = 3
    assert solidity(figure) == pytest.approx(7 / 12)

    triangle = np.zeros((10, 20), dtype=np.uint8)
    for row in range(1, 9):
        triangle[row, 10 - row : 10 + row] = 1
    assert solidity(triangle) == 1.0  # the width may change from row to row


def test_row_solidity_counts_rows_not_columns_and_ignores_which_region_is_which():
    comb = np.zeros((10, 12), dtype=np.uint8)
    comb[1:3, 1:11] = 1  # a bar ...
    comb[3:9, 1:3] = 1  # ... with three teeth hanging down
    comb[3:9, 5:7] = 2
    comb[3:9, 9:11] = 3
    assert solidity(comb) == pytest.approx(2 / 8)
    assert solidity(comb[:, ::-1]) == pytest.approx(2 / 8)  # mirrored: the same
    assert solidity(comb.T.copy()) == 1.0  # lying on its side every row is one run
    one_colour = np.where(comb > 0, 1, 0)
    assert solidity(one_colour) == pytest.approx(2 / 8)


# ---- SketchLayer ------------------------------------------------------------------
def test_sketch_layer_defaults():
    layer = SketchLayer(source="hat.png")
    assert layer.source == "hat.png"
    assert (layer.under, layer.erase, layer.flip) == (False, False, False)
    assert (layer.x, layer.y, layer.scale, layer.rotate_deg) == (0.5, 0.5, 1.0, 0.0)


LAYER_LIMITS = [
    ("x", -1.0, -1.001),
    ("x", 2.0, 2.001),
    ("y", -1.0, -1.001),
    ("y", 2.0, 2.001),
    ("scale", 0.05, 0.049),
    ("scale", 4.0, 4.001),
    ("scale", 1.0, 0.0),
    ("scale", 1.0, -1.0),
    ("rotate_deg", -360.0, -360.5),
    ("rotate_deg", 360.0, 360.5),
    ("x", 0.25, float("nan")),
    ("y", 0.25, float("inf")),
    ("scale", 2.5, float("nan")),
    ("rotate_deg", 45.0, float("inf")),
    ("x", 1, "left"),
    ("rotate_deg", 90, None),
    ("under", True, "below"),
    ("erase", True, None),
    ("flip", True, "mirror"),
]


@pytest.mark.parametrize("field,allowed,refused", LAYER_LIMITS)
def test_sketch_layer_limits(field, allowed, refused):
    assert getattr(SketchLayer(source="hat.png", **{field: allowed}), field) == allowed
    with pytest.raises(ValidationError):
        SketchLayer(source="hat.png", **{field: refused})


def test_sketch_layer_needs_a_source_but_does_not_check_it():
    with pytest.raises(ValidationError):
        SketchLayer()
    with pytest.raises(ValidationError):
        SketchLayer(x=0.5)
    # whatever the source is, it is analyze_layers that checks it
    for source in (None, 5, "", b"", "no such file.png", object(), [1, 2], np.zeros((4, 4, 3), np.uint8)):
        SketchLayer(source=source)


def test_sketch_layer_is_frozen_and_refuses_unknown_fields():
    layer = SketchLayer(source="hat.png")
    with pytest.raises(ValidationError):
        layer.x = 0.2
    with pytest.raises(ValidationError):
        SketchLayer(source="hat.png", rotation=90)
    with pytest.raises(ValidationError):
        SketchLayer(source="hat.png", z=1)


# ==========================================================================
# PART 4 - revision 3: analyze() - coloured outlines (G7)
# ==========================================================================
FILL, OUTLINE, DETAIL = RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL

# Colours nobody would call dark.  ("Dark" has no number in the contract.)
PINK = (250, 130, 200)
LIGHT_LINES = {"yellow_on_sky": ("YELLOW", "SKY"), "sky_on_yellow": ("SKY", "YELLOW"), "orange_on_green": ("ORANGE", "GREEN")}


@pytest.mark.parametrize("line", [3, 5])
@pytest.mark.parametrize("case", sorted(LIGHT_LINES))
def test_G7_coloured_line_round_a_fill_is_outline(kit, case, line):
    line_color, fill_color = (getattr(kit, name) for name in LIGHT_LINES[case])
    result = analyze(kit.outlined_disc(line_color=line_color, fill=fill_color, line=line), MID)
    kit.check_guarantees(result, MID)
    assert len(result.regions) == 2
    fill, stroke = result.regions
    assert kit.color_distance(fill.color, fill_color) < 60 and kit.color_distance(stroke.color, line_color) < 60
    # my own count on the returned map: about half of the line's edge lies against the fill
    assert 0.38 < kit.edge_share(result.labels, stroke.id) < 0.62
    assert stroke.kind is OUTLINE, f"the {case} line is {stroke.kind.value}"
    assert fill.kind is FILL and fill.enclosed_by == stroke.id and fill.inside is None


@pytest.mark.parametrize("color_name", ["SKY", "YELLOW", "ORANGE"])
def test_G7_coloured_line_standing_on_its_own_is_a_solid_shape(kit, color_name):
    color = getattr(kit, color_name)
    result = analyze(kit.blob_and_bar(100, 4, color=color), BIG)  # 25 times longer than thick, apart from the blob
    kit.check_guarantees(result, BIG)
    assert len(result.regions) == 2
    blob, bar = result.regions
    assert kit.color_distance(bar.color, color) < 60
    assert kit.edge_share(result.labels, bar.id) == 0.0  # it meets nothing but paper
    assert bar.kind is FILL, f"the lonely {color_name} line is {bar.kind.value}"
    assert blob.kind is FILL

    dark = analyze(kit.blob_and_bar(100, 4), BIG)  # the very same line in black is line art
    assert [r.kind for r in dark.regions] == [FILL, OUTLINE]


def test_G7_a_snake_drawn_as_one_coloured_stroke_is_a_solid_shape(kit):
    page = Image.new("RGB", (240, 240), kit.WHITE)
    draw = ImageDraw.Draw(page)
    draw.line([(20, 200), (60, 150), (100, 200), (140, 150), (180, 200), (220, 150)], fill=(90, 210, 90), width=9)
    draw.ellipse((90, 20, 150, 80), fill=kit.YELLOW)  # a sun, far above the snake
    result = analyze(np.asarray(page), BIG)
    kit.check_guarantees(result, BIG)
    assert len(result.regions) == 2
    snake = min(result.regions, key=lambda r: kit.color_distance(r.color, (90, 210, 90)))
    assert kit.edge_share(result.labels, snake.id) == 0.0
    assert [r.kind for r in result.regions] == [FILL, FILL]


def body_with_bar(kit, start: int, length: int = 100, thickness: int = 6, color=None) -> np.ndarray:
    """A yellow square (columns 40..140, rows 30..130) and a level bar of
    another colour, ``length`` long, that begins at column ``start``."""
    page = kit.canvas(160, 300)
    kit.put_rect(page, 30, 40, 130, 140, kit.YELLOW)
    kit.put_rect(page, 77, start, 77 + thickness, start + length, kit.SKY if color is None else color)
    return page


# where the bar begins -> is at least a third of its edge against the body?
BAR_STARTS = {
    "right_across_the_body": (40, True),  # edge to edge: 94 % of its edge
    "most_of_it_on_the_body": (80, True),  # 59 %
    "only_its_tip_on_the_body": (125, False),  # 17 %
    "beside_the_body": (150, False),  # none
}


@pytest.mark.parametrize("color", [(90, 170, 250), PINK], ids=["sky", "pink"])
@pytest.mark.parametrize("case", sorted(BAR_STARTS))
def test_G7_one_third_rule_for_a_coloured_line_across_a_body(kit, case, color):
    start, against_the_body = BAR_STARTS[case]
    result = analyze(body_with_bar(kit, start, color=color), BIG)
    kit.check_guarantees(result, BIG)
    bars = [r for r in result.regions if kit.color_distance(r.color, color) < 60]
    assert len(bars) == 1, f"{len(bars)} regions of the bar's colour"
    bar = bars[0]
    width, height = bar.bbox[2] - bar.bbox[0] + 1, bar.bbox[3] - bar.bbox[1] + 1
    assert width >= 8 * height  # a stroke by any measure
    share = kit.edge_share(result.labels, bar.id)  # counted on the returned map
    if against_the_body:
        assert share > 1 / 3 + 0.1, share
        assert bar.kind is OUTLINE, f"{share:.0%} of the line's edge lies against the body, yet it is {bar.kind.value}"
        assert bar.inside is None
    else:
        assert share < 1 / 3 - 0.1, share
        assert bar.kind is FILL, f"only {share:.0%} of the line's edge lies against the body, yet it is {bar.kind.value}"
    # the body is solid whatever the line is
    assert all(r.kind is FILL for r in result.regions if kit.nearest(r.color) == "yellow" and r.id != bar.id)


def test_G7_a_coloured_line_drawn_on_a_body_is_outline_not_detail(kit):
    # a belt that does not reach the edges: all of its edge lies against the body
    result = analyze(body_with_bar(kit, 60, length=60), BIG)
    kit.check_guarantees(result, BIG)
    assert names(kit, result) == ["yellow", "sky"]
    body, belt = result.regions
    assert kit.edge_share(result.labels, belt.id) == 1.0
    assert belt.enclosed_by == body.id
    assert belt.kind is OUTLINE and belt.inside is None  # OUTLINE is decided before DETAIL
    assert body.kind is FILL


def test_G7_a_broad_coloured_band_across_a_body_is_no_stroke(kit):
    page = kit.canvas(200, 180)
    kit.put_rect(page, 20, 40, 180, 140, kit.YELLOW)  # 100 wide, 160 high
    kit.put_rect(page, 75, 40, 125, 140, kit.SKY)  # 100 long, 50 thick: only twice as long as thick
    result = analyze(page, BIG)
    kit.check_guarantees(result, BIG)
    band = [r for r in result.regions if kit.nearest(r.color) == "sky"]
    assert len(band) == 1
    assert kit.edge_share(result.labels, band[0].id) > 0.5  # most of its edge lies against the body ...
    assert band[0].kind is FILL  # ... but it is not thin
    assert all(r.kind is FILL for r in result.regions)


# what lies along the sky-blue line (above it, below it)
LINES_ALONG = {
    "a_black_line": ("BLACK", None),
    "another_coloured_line": ("ORANGE", None),
    "a_black_line_on_either_side": ("BLACK", "BLACK"),
}


@pytest.mark.parametrize("case", sorted(LINES_ALONG))
def test_G7_edge_against_other_lines_does_not_make_a_coloured_line_an_outline(kit, case):
    # revision 3.1: only edge that lies against SOLID SHAPES counts towards the
    # one-third share - not edge against a dark line or against another stroke.
    # A sky-blue line with other lines running along it, all of them on bare
    # paper away from the blob, is drawn around or across nothing: a solid shape.
    above, below = (None if name is None else getattr(kit, name) for name in LINES_ALONG[case])
    page = kit.canvas(160, 300)
    kit.put_rect(page, 20, 30, 70, 80, kit.GREEN)  # a blob, apart from the lines
    kit.put_rect(page, 100, 100, 106, 220, above)
    kit.put_rect(page, 106, 100, 112, 220, kit.SKY)  # 120 long, 6 thick
    if below is not None:
        kit.put_rect(page, 112, 100, 118, 220, below)
    result = analyze(page, BIG)
    kit.check_guarantees(result, BIG)
    lines = [r for r in result.regions if kit.nearest(r.color) == "sky"]
    assert len(lines) == 1 and len(result.regions) == (4 if below is not None else 3)
    line = lines[0]
    # counted on the returned map: well over a third of its edge lies against other regions ...
    assert kit.edge_share(result.labels, line.id) > 1 / 3 + 0.1
    # ... but every one of them is a line itself, not a shape
    others = [result.region(i) for i in line.neighbors]
    assert others and all(r.bbox[2] - r.bbox[0] + 1 >= 8 * (r.bbox[3] - r.bbox[1] + 1) for r in others)
    assert line.kind is FILL, f"the sky-blue line lies against lines only, yet it is {line.kind.value}"
    for r in others:  # a dark line is line art whatever lies beside it; a coloured one stands on its own here too
        assert r.kind is (OUTLINE if kit.nearest(r.color) == "black" else FILL), f"{r.color} is {r.kind.value}"


@pytest.mark.parametrize("line_name", ["SKY", "ORANGE"])
def test_G7_a_figure_outlined_in_colour_reads_like_one_outlined_in_black(kit, line_name):
    colours = dict(body=kit.GREEN, wing_color=kit.RED, eye_color=kit.WHITE, line=getattr(kit, line_name))
    result = analyze(kit.outlined_figure(**colours), BIG)
    kit.check_guarantees(result, BIG)
    kit.check_outlined_figure(result, **colours)  # body FILL, strokes OUTLINE, eye DETAIL in the body, wing FILL


# ==========================================================================
# PART 4 - revision 3: analyze() - the player's own picture (G12)
# ==========================================================================
def two_tone(kit, height: int, width: int) -> np.ndarray:
    """A block ``height`` x ``width`` in two colours on a page with a margin."""
    page = kit.canvas(height + 40, width + 40)
    kit.put_rect(page, 20, 20, 20 + height, 20 + width, kit.SKY)
    kit.put_rect(page, 20, 20, 20 + height // 2, 20 + width // 2, kit.RED)
    return page


# Revision 3.1 gives the sum.  With k = how many pixels of the original one
# working pixel covers, the scale is the smallest whole number from 1 to
# MAX_PICTURE_SCALE that is at least k.  The drawing fills the raster but for a
# margin (G2: its longer side takes work_size - 6 to work_size - 2 working
# pixels), so k is known in advance to lie between side / work_size and
# side / (work_size - 8).  Every case below sits clearly inside one band: both
# ends of that range give the same scale, also with the allowance that a k up
# to 0.05 above a whole number may count as that whole number.
PICTURE_SCALES = [
    # longer side of the drawing in the original, work size, picture pixels per working pixel
    (40, 64, 1),
    (56, 64, 1),
    (70, 64, 2),  # reduced a little: already two picture pixels per working pixel
    (90, 64, 2),
    (112, 64, 2),
    (134, 64, 3),  # a little more than twice
    (150, 64, 3),
    (200, 64, 4),  # the contract's example: reduced about 3.3 times gets 4
    (230, 64, 4),
    (300, 64, 4),  # reduced more than 4 times: the cap
    (640, 64, 4),
    (100, 128, 1),
    (140, 128, 2),
    (200, 128, 2),
    (270, 128, 3),
    (330, 128, 3),
    (400, 128, 4),
    (520, 128, 4),
    (200, 256, 1),
    (400, 256, 2),
]


def test_the_picture_scale_cases_sit_clearly_inside_their_bands():
    # a check of the table itself: see the comment above it
    for side, work_size, expected in PICTURE_SCALES:
        k_low, k_high = side / work_size, side / (work_size - 8)
        assert min(MAX_PICTURE_SCALE, max(1, math.ceil(k_low - 0.05))) == expected, (side, work_size)
        assert min(MAX_PICTURE_SCALE, max(1, math.ceil(k_high))) == expected, (side, work_size)


@pytest.mark.parametrize("side,work_size,expected", PICTURE_SCALES)
def test_G12_picture_scale_is_the_smallest_that_does_not_shrink_the_original(kit, side, work_size, expected):
    options = SketchOptions(work_size=work_size)
    for height, width in ((side, side), (side, side // 3), (side // 3, side)):
        result = analyze(two_tone(kit, height, width), options)
        kit.check_guarantees(result, options)
        assert result.picture_scale == expected, f"a drawing {width} x {height} read at {work_size}"
        assert result.picture.shape == (result.height * expected, result.width * expected, 3)


@pytest.mark.parametrize("work_size,step", [(24, 1), (40, 2), (64, 3)])
def test_G12_picture_scale_follows_how_much_the_drawing_was_reduced(kit, work_size, step):
    """Drawings of every length from half the working size to 4.6 times it.
    How much each was reduced is measured on the result itself: a drawing
    ``side`` pixels long that takes ``on_raster`` working pixels was reduced
    side / on_raster times, give or take the rounding at its two ends.  Only
    the lengths that sit clearly inside one band are judged
    (``kit.picture_scale_for``); for those the scale must be exactly the one
    the sum gives - never smaller (the player's drawing would be shrunk) and
    never larger (it is the SMALLEST such number)."""
    options = SketchOptions(work_size=work_size)
    sides = list(range(work_size // 2, int(4.6 * work_size) + 1, step))
    judged = {scale: 0 for scale in range(1, MAX_PICTURE_SCALE + 1)}
    for side in sides:
        page = kit.canvas(side // 2 + 16, side + 16)
        kit.put_rect(page, 8, 8, 8 + side // 2, 8 + side, kit.SKY)  # ``side`` long, half as high
        result = analyze(page, options)
        kit.check_guarantees(result, options)
        c0, _r0, c1, _r1 = result.silhouette_bbox
        on_raster = c1 - c0 + 1
        expected = kit.picture_scale_for(side, on_raster)
        if expected is None:
            continue  # too close to a whole number to be told from outside
        assert result.picture_scale == expected, (
            f"G12: a drawing {side} pixels long takes {on_raster} working pixels at work size {work_size} - it was "
            f"reduced about {side / on_raster:.2f} times - but the picture has {result.picture_scale} pixels per working pixel"
        )
        judged[expected] += 1
    # whatever margin the reader leaves (G2), most lengths can be judged, and every scale often enough
    assert sum(judged.values()) >= 0.6 * len(sides), judged
    assert min(judged.values()) >= 5, judged


# crisp standard drawings (flat colours, nothing dropped), and their paper where
# it is not the colour of the top-left pixel
CRISP = {
    "single_blob": None,
    "two_touching": None,
    "face_with_eye": None,
    "blob_with_dot": None,
    "stripes": None,
    "coloured_paper": None,
    "dark_paper": None,
    "outlined_figure": None,
    "ring_closed": None,
    "grey": None,
    "edge_touching": (255, 255, 255),
}


# (the stripes are too narrow at 64 to leave a spot four working pixels from every edge)
CRISP_CASES = [(name, work_size) for name in sorted(CRISP) for work_size in (64, 128) if (name, work_size) != ("stripes", 64)]


@pytest.mark.parametrize("name,work_size", CRISP_CASES)
def test_G12_flat_colours_of_the_original_are_the_colours_of_the_picture(kit, name, work_size):
    options = SketchOptions(work_size=work_size)
    original = kit.drawing(name)
    result = analyze(original, options)
    kit.check_guarantees(result, options)
    compared = kit.check_picture(result, original, paper=CRISP[name])
    assert compared >= 50, f"only {compared} spots could be compared"


def test_G12_default_options_keep_the_picture(kit):
    original = kit.face_with_eye()
    result = analyze(original)
    kit.check_guarantees(result)
    assert result.picture is not None and result.picture_scale == 1  # 100 pixels across, read at 256
    assert kit.check_picture(result, original) >= 50


def test_G12_colours_are_not_reduced_in_the_picture(kit):
    colors = (kit.RED, kit.YELLOW, kit.GREEN, kit.SKY, kit.PURPLE, kit.BLACK)
    original = kit.stripes(colors)
    options = SketchOptions(work_size=96, max_colors=1)
    result = analyze(original, options)
    kit.check_guarantees(result, options)
    assert len(result.regions) == 1  # the map has one colour left ...
    assert kit.check_picture(result, original) >= 50
    box = kit.drawn_box(original)
    scale = result.picture_scale
    for i, color in enumerate(colors):  # ... the picture still has all six
        col, row = kit.raster_spot(result, box, 20 + 16 * i + 8, 50)
        shown = result.picture[int(row) * scale, int(col) * scale]
        assert kit.same_colour(shown, color), f"stripe {i + 1} is {tuple(shown)} in the picture, drawn {color}"


def test_G12_nearly_equal_colours_stay_apart_in_the_picture(kit):
    left, right = (200, 60, 60), (212, 70, 66)
    original = kit.canvas(120, 140)
    kit.put_rect(original, 20, 20, 100, 70, left)
    kit.put_rect(original, 20, 70, 100, 120, right)
    result = analyze(original, MID)
    kit.check_guarantees(result, MID)
    assert kit.check_picture(result, original) >= 50
    box = kit.drawn_box(original)
    scale = result.picture_scale
    for x, color in ((45, left), (95, right)):
        col, row = kit.raster_spot(result, box, x, 60)
        assert kit.same_colour(result.picture[int(row) * scale, int(col) * scale], color)


def see_through_page(kit) -> np.ndarray:
    """Two green bars on a fully transparent page with a loud colour hidden
    under the transparency."""
    page = np.zeros((120, 160, 4), dtype=np.uint8)
    page[:, :, :3] = (255, 0, 255)
    for left in (20, 110):
        page[20:100, left : left + 30, :3] = kit.GREEN
        page[20:100, left : left + 30, 3] = 255
    return page


@pytest.mark.parametrize("paper", [None, (200, 225, 245), (30, 30, 40)], ids=str)
def test_G12_transparent_parts_show_the_paper_colour(kit, paper):
    original = see_through_page(kit)
    options = SketchOptions(work_size=64, background=paper)
    result = analyze(original, options)
    kit.check_guarantees(result, options)
    if paper is not None:
        assert result.background_color == paper  # G11
    assert kit.check_picture(result, original) >= 50  # transparent spots are compared with the paper colour
    col, row = kit.raster_spot(result, kit.drawn_box(original), 80, 60)  # between the two bars
    assert result.labels[int(row), int(col)] == 0
    scale = result.picture_scale
    shown = result.picture[int(row) * scale, int(col) * scale]
    assert kit.same_colour(shown, result.background_color), f"{tuple(shown)} shows through, paper is {result.background_color}"


@pytest.mark.parametrize("name", ["face_with_eye", "antialiased", "noise", "transparent", "outlined_figure", "ring_small_gap"])
def test_G12_keep_picture_off_changes_nothing_else(kit, name):
    kept = analyze(kit.drawing(name), MID)
    without = SketchOptions(work_size=64, keep_picture=False)
    dropped = analyze(kit.drawing(name), without)
    kit.check_guarantees(dropped, without)
    assert kept.picture is not None
    assert dropped.picture is None and dropped.picture_scale is None
    kit.assert_identical(kept, dropped, picture=False)


def scattered(kit, unit: int) -> np.ndarray:
    """Four separate blocks, 10 units across in all, with wide gaps between them."""
    page = kit.canvas(12 * unit, 12 * unit)
    kit.put_rect(page, 1 * unit, 1 * unit, 4 * unit, 4 * unit, kit.RED)
    kit.put_rect(page, 1 * unit, 7 * unit, 3 * unit, 11 * unit, kit.SKY)
    kit.put_rect(page, 7 * unit, 2 * unit, 11 * unit, 5 * unit, kit.GREEN)
    kit.put_rect(page, 8 * unit, 8 * unit, 11 * unit, 11 * unit, kit.PURPLE)
    return page


@pytest.mark.parametrize("unit,work_size,scale", [(7, 128, 1), (9, 64, 2), (10, 48, 3), (10, 24, 4)])
def test_G12_picture_is_lined_up_with_the_region_map(kit, unit, work_size, scale):
    # each block must sit in the picture where the map has it, at every picture scale
    original = scattered(kit, unit)
    options = SketchOptions(work_size=work_size)
    result = analyze(original, options)
    kit.check_guarantees(result, options)
    assert len(result.regions) == 4
    assert result.picture_scale == scale
    away_from_white = np.sqrt(((result.picture.astype(np.float64) - 255.0) ** 2).sum(axis=2))
    for region in result.regions:
        c0, r0, c1, r1 = region.bbox
        top, left = max(0, r0 - 2) * scale, max(0, c0 - 2) * scale
        window = away_from_white[top : (r1 + 3) * scale, left : (c1 + 3) * scale] > 110
        assert window.any(), f"the picture shows nothing where region {region.id} is"
        rows, cols = np.nonzero(window)
        shown_col = (left + cols.mean() + 0.5) / scale  # in working pixels
        shown_row = (top + rows.mean() + 0.5) / scale
        assert abs(shown_col - (region.centroid[0] + 0.5)) <= 0.75, f"region {region.id} is off sideways"
        assert abs(shown_row - (region.centroid[1] + 0.5)) <= 0.75, f"region {region.id} is off up or down"


def test_G12_picture_is_the_same_every_time_and_not_tied_to_the_source(kit):
    original = kit.drawing("antialiased")
    first = analyze(original, MID)
    kept = first.picture.copy()
    original[:] = 0  # scribbling on the source afterwards must not reach the result
    assert np.array_equal(first.picture, kept)
    kit.assert_identical(first, analyze(kit.drawing("antialiased"), MID))  # G8, the picture included


# ==========================================================================
# PART 4 - revision 3: analyze() - nearly closed outlines (G13)
# ==========================================================================
# The area inside both shapes is far larger than the 12 working pixels from
# which the rule is promised.  With the default gap_ratio of 0.25 an opening
# up to 0.2 of the inside encloses and one from 0.75 stays open; nothing is
# asserted in between.
OUTLINES = {"ring": "ring_with_gap", "box": "box_with_gap"}
SOLID_SHARE = {"ring": 0.7, "box": 0.9}  # of its bounding box, once the inside counts as drawing


def inside_of(kit, result, original, facts):
    """The region at the centre of the outline - None when that spot is paper."""
    rid = kit.label_at(result, kit.drawn_box(original), facts.centre)
    return None if rid == 0 else result.region(rid)


def assert_enclosed(kit, result, original, facts, line=(0, 0, 0), paper=(255, 255, 255)) -> None:
    inner = inside_of(kit, result, original, facts)
    assert inner is not None, "G13: the area inside the nearly closed outline is still background"
    assert kit.color_distance(inner.color, paper) < 40, f"G13: the enclosed region has colour {inner.color}"
    strokes = [r.id for r in result.regions if kit.color_distance(r.color, line) < 100]
    assert strokes and inner.id not in strokes
    if not facts.gap:
        return
    # NO INK IS ADDED: no stroke region runs across the opening ...
    box = kit.drawn_box(original)
    x, y = facts.opening
    left, top = kit.raster_spot(result, box, x - facts.line / 2, y - facts.gap / 4)
    right, bottom = kit.raster_spot(result, box, x + facts.line / 2, y + facts.gap / 4)
    patch = result.labels[int(top) : int(math.ceil(bottom)) + 1, int(left) : int(math.ceil(right)) + 1]
    assert patch.size and not np.isin(patch, strokes).any(), "G13: a stroke region grew across the opening"
    # ... and the picture still shows paper there
    kit.check_picture(result, original)
    col, row = kit.raster_spot(result, box, x, y)
    scale = result.picture_scale
    shown = result.picture[int(row) * scale + scale // 2, int(col) * scale + scale // 2]
    assert kit.same_colour(shown, paper), f"G13: the picture shows {tuple(shown)} in the opening"


def assert_open(kit, result, original, facts) -> None:
    assert inside_of(kit, result, original, facts) is None, "G13: the wide-open outline was treated as closed"
    assert kit.fill_ratio(result) < 0.4


@pytest.mark.parametrize("share", [0.08, 0.15])
@pytest.mark.parametrize("shape", sorted(OUTLINES))
def test_G13_a_small_opening_in_an_outline_still_encloses(kit, shape, share):
    original, facts = getattr(kit, OUTLINES[shape])(share)
    assert 8 <= facts.gap <= 0.16 * facts.inner
    for options in (BIG, SketchOptions(work_size=128, close_gaps_px=0)):  # also without the hairline bridging
        result = analyze(original, options)
        kit.check_guarantees(result, options)
        assert_enclosed(kit, result, original, facts)
        assert kit.fill_ratio(result) > SOLID_SHARE[shape]  # the drawing is solid there


@pytest.mark.parametrize("share", [0.85, 0.92])
@pytest.mark.parametrize("shape", sorted(OUTLINES))
def test_G13_a_wide_open_outline_stays_open(kit, shape, share):
    original, facts = getattr(kit, OUTLINES[shape])(share)  # a "C"
    result = analyze(original, BIG)
    kit.check_guarantees(result, BIG)
    assert_open(kit, result, original, facts)
    assert names(kit, result) == ["black"]


@pytest.mark.parametrize("work_size", [64, 128, 256])
def test_G13_is_judged_against_the_area_at_any_work_size(kit, work_size):
    options = SketchOptions(work_size=work_size)
    for share, enclosed in ((0.12, True), (0.9, False)):
        original, facts = kit.ring_with_gap(share)
        result = analyze(original, options)
        kit.check_guarantees(result, options)
        if enclosed:
            assert_enclosed(kit, result, original, facts)
        else:
            assert_open(kit, result, original, facts)


# opening as a share of the inside, gap_ratio, enclosed?
GAP_RATIOS = [
    (0.30, 0.5, True),  # 0.30 <= 0.8 x 0.5
    (0.30, 0.08, False),  # 0.30 >= 3 x 0.08
    (0.15, 0.25, True),
    (0.15, 0.03, False),
    (0.08, 0.15, True),
    (0.12, 0.02, False),
    (0.95, 0.3, False),
]


@pytest.mark.parametrize("share,gap_ratio,enclosed", GAP_RATIOS)
def test_G13_gap_ratio_sets_how_wide_an_opening_may_be(kit, share, gap_ratio, enclosed):
    assert share <= 0.8 * gap_ratio - 0.03 if enclosed else share >= 3 * gap_ratio + 0.02
    options = SketchOptions(work_size=128, gap_ratio=gap_ratio)
    for shape in sorted(OUTLINES):
        original, facts = getattr(kit, OUTLINES[shape])(share)
        result = analyze(original, options)
        kit.check_guarantees(result, options)
        if enclosed:
            assert_enclosed(kit, result, original, facts)
        else:
            assert_open(kit, result, original, facts)


def test_G13_gap_ratio_zero_switches_it_off(kit):
    off = SketchOptions(work_size=128, gap_ratio=0)
    for shape in sorted(OUTLINES):
        original, facts = getattr(kit, OUTLINES[shape])(0.12)
        opened = analyze(original, off)
        kit.check_guarantees(opened, off)
        assert_open(kit, opened, original, facts)
        assert_enclosed(kit, analyze(original, BIG), original, facts)  # the same picture with the default
    # close_gaps_px still bridges a hairline break, as before
    hairline_break = SketchOptions(work_size=64, gap_ratio=0)
    result = analyze(kit.drawing("ring_small_gap"), hairline_break)
    kit.check_guarantees(result, hairline_break)
    assert kit.fill_ratio(result) > 0.9


def test_G13_warning_says_an_opening_was_treated_as_closed(kit):
    original, facts = kit.ring_with_gap(0.12)
    enclosed = analyze(original, BIG)
    assert_enclosed(kit, enclosed, original, facts)
    switched_off = analyze(original, SketchOptions(work_size=128, gap_ratio=0))
    closed = analyze(kit.ring_with_gap(0)[0], BIG)
    c_shape = analyze(kit.ring_with_gap(0.9)[0], BIG)

    told = set(enclosed.warnings) - set(switched_off.warnings)
    assert told, f"G13: no warning about the closed opening (warnings: {enclosed.warnings})"
    assert all(isinstance(text, str) and text.strip() for text in told)
    # and no such warning where no opening was closed
    for other in (switched_off, closed, c_shape):
        assert not told & set(other.warnings)
        assert len(other.warnings) < len(enclosed.warnings)


def test_G13_a_hairline_break_that_was_bridged_is_reported_too(kit):
    # revision 3.1: EVERY closed opening is reported, also one that is only a
    # hairline break bridged by ``close_gaps_px``; with ``gap_ratio`` 0 the
    # hairline break is bridged exactly as before, without a warning
    broken, whole = kit.square_ring(2), kit.square_ring(0)  # a break of two pixels, about two working pixels
    quiet = SketchOptions(work_size=128, gap_ratio=0)
    bridged = analyze(broken, BIG)
    kit.check_guarantees(bridged, BIG)
    assert kit.fill_ratio(bridged) > 0.9  # read as a closed, solid shape
    told = set(bridged.warnings) - set(analyze(whole, BIG).warnings)
    assert told, f"G13: the bridged hairline break was not reported (warnings: {bridged.warnings})"

    silent = analyze(broken, quiet)
    kit.check_guarantees(silent, quiet)
    assert kit.fill_ratio(silent) > 0.9  # still bridged ...
    assert silent.warnings == analyze(whole, quiet).warnings, "G13: gap_ratio 0 must bridge a hairline break without a warning"
    assert not told & set(silent.warnings)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_G13_the_opening_may_face_any_way(kit, turns):
    upright, facts = kit.ring_with_gap(0.12)
    original = np.ascontiguousarray(np.rot90(upright, turns))
    result = analyze(original, BIG)
    kit.check_guarantees(result, BIG)
    inner = inside_of(kit, result, original, facts)  # the centre stays the centre
    assert inner is not None and kit.color_distance(inner.color, kit.WHITE) < 40
    assert kit.fill_ratio(result) > SOLID_SHARE["ring"]
    assert kit.check_picture(result, original) >= 50


def test_G13_holds_for_a_coloured_outline_on_coloured_paper(kit):
    paper = (200, 225, 245)
    for line in (kit.RED, kit.PURPLE):
        original, facts = kit.ring_with_gap(0.12, line_color=line, paper=paper)
        result = analyze(original, BIG)
        kit.check_guarantees(result, BIG)
        assert_enclosed(kit, result, original, facts, line=line, paper=paper)
        wide, wide_facts = kit.ring_with_gap(0.9, line_color=line, paper=paper)
        assert_open(kit, analyze(wide, BIG), wide, wide_facts)


def test_G13_a_closed_outline_needs_no_help_and_gives_no_warning_about_openings(kit):
    for shape in sorted(OUTLINES):
        original, facts = getattr(kit, OUTLINES[shape])(0)
        with_rule = analyze(original, BIG)
        without_rule = analyze(original, SketchOptions(work_size=128, gap_ratio=0))
        assert_enclosed(kit, with_rule, original, facts)
        assert_enclosed(kit, without_rule, original, facts)
        # nothing to close: the rule has nothing to say
        assert with_rule.warnings == without_rule.warnings
        assert len(with_rule.regions) == len(without_rule.regions) == 2
        assert with_rule.labels.shape == without_rule.labels.shape
        assert (with_rule.labels != without_rule.labels).mean() < 0.01


def test_G13_same_input_same_result(kit):
    original, _ = kit.box_with_gap(0.15)
    kit.assert_identical(analyze(original, BIG), analyze(original.copy(), BIG))


# ==========================================================================
# PART 5 - revision 3: analyze_layers() - a base drawing with items on it
# ==========================================================================
# The base of most tests is ``kit.body_picture()``: a green upright block on a
# 200 x 200 page - the canvas - columns 60..140, rows 40..160.  Spots are given
# in canvas pixels and looked up on the result through ``layer_boxes[0]``, the
# box of everything the base drew (``kit.stack_spot``).
# Revision 3.1: an item is kept wherever its placement puts it, wholly outside
# the canvas too; only a blank item, or one completely covered or rubbed out,
# has "nothing to show" (A6).  Where items lie far from the base, spots are
# looked up through the box of EVERYTHING drawn instead (``kit.spread_box``).
CANVAS = (200, 200)  # width, height
ITEM_BOX = (130, 50, 170, 80)  # left, top, right, bottom of the standard item on its own page
ITEM_CENTRE = (150, 65)
PALE_BLUE = (200, 225, 245)


def stack(kit, base, extras, options=BIG):
    """analyze_layers, with every general promise checked on the result."""
    result = analyze_layers(base, extras, options)
    kit.check_guarantees(result, options, extras=list(extras))
    return result


def of_layer(result, layer: int) -> list:
    return [r for r in result.regions if r.layer == layer]


def corners(box) -> list:
    left, top, right, bottom = box
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def wanted_box(kit, result, layer, box=ITEM_BOX, frame=CANVAS, base_box=None):
    """Where the rectangle ``box`` of an extra's page must lie on the region
    map: (col_min, row_min, col_max, row_max) as fractions, right and bottom
    exclusive.  Worked out from the four steps of the SketchLayer docstring."""
    base_box = kit.BODY_BOX if base_box is None else base_box
    spots = [kit.stack_spot(result, base_box, *kit.placed(point, frame, CANVAS, layer)) for point in corners(box)]
    cols, rows = [c for c, _ in spots], [r for _, r in spots]
    return min(cols), min(rows), max(cols), max(rows)


def assert_box(found, wanted, slack: float = 3.5, what: str = "the box") -> None:
    assert found is not None, f"{what}: there is none"
    c0, r0, c1, r1 = found
    off = max(abs(c0 - wanted[0]), abs(r0 - wanted[1]), abs(c1 + 1 - wanted[2]), abs(r1 + 1 - wanted[3]))
    assert off <= slack, f"{what} is {found}, expected about {tuple(round(v, 1) for v in wanted)}"


def position_named(text: str, position: int) -> bool:
    """Does a message name this position (counting from 1)?  A number or a word."""
    words = {1: ("first", "one"), 2: ("second", "two"), 3: ("third", "three")}
    if re.search(rf"(?<!\d){position}(?!\d)", text):
        return True
    return any(re.search(rf"\b{word}\b", text.lower()) for word in words.get(position, ()))


# ---- A1: no extras, no difference ---------------------------------------------
A1_DRAWINGS = ["single_blob", "face_with_eye", "outlined_figure", "antialiased", "transparent", "coloured_paper", "stripes", "grey"]


@pytest.mark.parametrize("name", A1_DRAWINGS)
def test_A1_no_extras_no_difference(kit, name):
    alone = analyze(kit.drawing(name), MID)
    c0, r0, c1, r1 = alone.silhouette_bbox
    calls = (
        lambda: analyze_layers(kit.drawing(name), options=MID),
        lambda: analyze_layers(kit.drawing(name), [], MID),
        lambda: analyze_layers(kit.drawing(name), (), options=MID),
        lambda: analyze_layers(base=kit.drawing(name), extras=[], options=MID),
    )
    for call in calls:
        stacked = call()
        kit.check_guarantees(stacked, MID, extras=[])
        assert np.array_equal(stacked.labels, alone.labels)
        assert stacked.regions == alone.regions
        assert stacked.background_color == alone.background_color
        assert stacked.warnings == alone.warnings
        assert stacked.picture is not None and np.array_equal(stacked.picture, alone.picture)
        # the two bookkeeping fields
        assert stacked.base_ids == tuple(range(1, len(alone.regions) + 1))
        assert len(stacked.layer_boxes) == 1
        assert_box(stacked.layer_boxes[0], (c0, r0, c1 + 1, r1 + 1), slack=1, what="layer_boxes[0]")
        assert_box(stacked.base_box, (c0, r0, c1 + 1, r1 + 1), slack=1, what="base_box")


def test_A1_holds_with_the_default_options_and_without_the_picture(kit):
    base = kit.face_with_eye()
    alone = analyze(base)
    for stacked in (analyze_layers(base), analyze_layers(base, [], None), analyze_layers(base, options=None)):
        kit.check_guarantees(stacked, None, extras=[])
        assert np.array_equal(stacked.labels, alone.labels) and stacked.regions == alone.regions
        assert stacked.base_ids == (1, 2)
    without = SketchOptions(work_size=64, keep_picture=False)
    bare = analyze_layers(base, [], without)
    kit.check_guarantees(bare, without, extras=[])
    assert bare.picture is None
    assert np.array_equal(bare.labels, analyze(base, without).labels)


# ---- where an item lands (SketchLayer) ---------------------------------------------
PLACEMENTS = {
    "as_drawn": {},
    "moved_left": {"x": 0.3},
    "moved_down": {"y": 0.7},
    "moved_both_ways": {"x": 0.62, "y": 0.38},
    "half_size": {"scale": 0.5},
    "bigger": {"scale": 1.25},
    "quarter_turn": {"rotate_deg": 90},
    "quarter_turn_back": {"rotate_deg": -90},
    "half_turn": {"rotate_deg": 180},
    "three_quarter_turn": {"rotate_deg": 270},
    "eighth_turn": {"rotate_deg": 45},
    "small_turn_back": {"rotate_deg": -20},
    "full_turn": {"rotate_deg": 360},
    "full_turn_back": {"rotate_deg": -360},
    "mirrored": {"flip": True},
    "mirrored_and_turned": {"flip": True, "rotate_deg": 90},
    "everything_at_once": {"flip": True, "x": 0.4, "y": 0.58, "scale": 0.7, "rotate_deg": -30},
}


@pytest.mark.parametrize("case", sorted(PLACEMENTS))
def test_an_item_lands_where_its_layer_says(kit, case):
    layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **PLACEMENTS[case])
    result = stack(kit, kit.body_picture(), [layer])
    items = of_layer(result, 1)
    assert len(items) == 1, f"{len(items)} regions came from the item"
    item = items[0]
    assert kit.color_distance(item.color, kit.RED) < 60
    wanted = wanted_box(kit, result, layer)
    assert_box(item.bbox, wanted, what="the item's region")
    assert_box(result.layer_boxes[1], wanted, what="layer_boxes[1]")
    col, row = kit.stack_spot(result, kit.BODY_BOX, *kit.placed(ITEM_CENTRE, CANVAS, CANVAS, layer))
    assert abs(item.centroid[0] + 0.5 - col) <= 2.5, "the item is off sideways"
    assert abs(item.centroid[1] + 0.5 - row) <= 2.5, "the item is off up or down"
    # its size: 40 x 30 canvas pixels, times the scale
    per_pixel = kit.stack_scale(result, kit.BODY_BOX)
    assert item.area_px == pytest.approx(40 * 30 * layer.scale**2 * per_pixel**2, rel=0.2)
    # the rest is the base: green, layer 0
    rest = of_layer(result, 0)
    assert rest and all(kit.nearest(r.color) == "green" for r in rest)
    assert len(result.regions) == 1 + len(rest)


def test_defaults_put_a_same_canvas_drawing_exactly_where_it_was_drawn(kit):
    # the player draws a hat on a copy of the piece's page: it must sit where it was drawn
    result = stack(kit, kit.body_picture(), [SketchLayer(source=kit.item_picture((80, 20, 120, 50), kit.PURPLE))])
    assert kit.layer_at(result, kit.BODY_BOX, 100, 30) == 1  # above the body
    assert kit.layer_at(result, kit.BODY_BOX, 100, 45) == 1  # on its top edge: the item is on top
    assert kit.layer_at(result, kit.BODY_BOX, 100, 60) == 0
    assert kit.layer_at(result, kit.BODY_BOX, 70, 45) == 0
    assert kit.layer_at(result, kit.BODY_BOX, 70, 30) is None
    hat = of_layer(result, 1)
    assert len(hat) == 1 and kit.nearest(hat[0].color) == "purple"
    # the hat spans the middle half of the body's width
    left, right = kit.stack_spot(result, kit.BODY_BOX, 80, 0)[0], kit.stack_spot(result, kit.BODY_BOX, 120, 0)[0]
    assert abs(hat[0].bbox[0] - left) <= 2 and abs(hat[0].bbox[2] + 1 - right) <= 2


FRAMES = {
    # (page width, page height) and where the item is drawn on that page
    "half_size_page": ((100, 100), (65, 25, 85, 40)),
    "double_size_page": ((400, 400), (260, 100, 340, 160)),
    "narrow_page": ((50, 100), (10, 20, 30, 40)),
    "wide_page": ((300, 100), (150, 20, 180, 45)),
}


@pytest.mark.parametrize("placement", [{}, {"x": 0.45, "y": 0.55, "scale": 0.8}], ids=["as_drawn", "moved_and_shrunk"])
@pytest.mark.parametrize("case", sorted(FRAMES))
def test_an_item_page_of_another_size_is_resized_by_its_height(kit, case, placement):
    frame, box = FRAMES[case]
    layer = SketchLayer(source=kit.item_picture(box, size=(frame[1], frame[0])), **placement)
    result = stack(kit, kit.body_picture(), [layer])
    items = of_layer(result, 1)
    assert len(items) == 1
    wanted = wanted_box(kit, result, layer, box=box, frame=frame)
    assert_box(items[0].bbox, wanted, what="the item's region")
    assert_box(result.layer_boxes[1], wanted, what="layer_boxes[1]")
    if not placement and frame[0] == frame[1]:
        # a page of the same shape as the canvas: the item lands where it was drawn
        assert_box(items[0].bbox, wanted_box(kit, result, layer), what="the item's region")


@pytest.mark.parametrize("placement", [{"x": 0.75}, {"y": 0.2}, {"x": 0.72, "y": 0.22}], ids=str)
def test_what_ends_up_outside_the_canvas_is_kept_not_cut_off(kit, placement):
    # the item now straddles the right and / or the top edge of the canvas
    layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **placement)
    xs, ys = zip(*(kit.placed(point, CANVAS, CANVAS, layer) for point in corners(ITEM_BOX)))
    assert max(xs) > 200 + 8 or min(ys) < -8  # really outside ...
    assert min(xs) < 200 - 8 and max(ys) > 8  # ... and really inside
    result = stack(kit, kit.body_picture(), [layer])
    items = of_layer(result, 1)
    assert len(items) == 1
    assert_box(items[0].bbox, wanted_box(kit, result, layer), what="the item's region")
    per_pixel = kit.stack_scale(result, kit.BODY_BOX)
    width, height = items[0].bbox[2] - items[0].bbox[0] + 1, items[0].bbox[3] - items[0].bbox[1] + 1
    assert width == pytest.approx(40 * per_pixel, abs=3.5)  # all of it, not only the part on the canvas
    assert height == pytest.approx(30 * per_pixel, abs=3.5)


# ---- revision 3.1: an item is kept WHEREVER it is placed --------------------------------
# The standard item is drawn at columns 130..170, rows 50..80 of its 200 x 200
# page.  Each placement below puts ALL of it outside the 200 x 200 canvas, on
# every side, up to the limits of x, y and scale.
OUTSIDE = {
    "to_the_right": {"x": 1.6},
    "to_the_left": {"x": -0.6},
    "above": {"y": -0.6},
    "below": {"y": 1.6},
    "just_past_the_right_edge": {"x": 0.86},  # its page still overlaps the canvas, its drawing does not
    "just_above_the_top_edge": {"y": 0.08},
    "as_far_right_as_allowed": {"x": 2.0},
    "as_far_left_as_allowed": {"x": -1.0},
    "as_high_as_allowed": {"y": -1.0},
    "as_low_as_allowed": {"y": 2.0},
    "far_corner": {"x": 2.0, "y": 2.0},
    "other_far_corner": {"x": -1.0, "y": -1.0},
    "turned_and_mirrored": {"x": 1.5, "y": 0.3, "rotate_deg": 90, "flip": True, "scale": 0.8},
    "twice_the_size": {"x": 1.9, "scale": 2.0},
    "behind_the_base": {"x": -0.6, "y": 0.7, "under": True},  # "under", but nothing covers it out there
}


@pytest.fixture(scope="module")
def a6_texts(kit):
    """What the module says about an extra with nothing to show at position 1
    - a blank page, an item completely covered, an item completely rubbed out -
    and the warnings of the same stack with an ordinary item:
    (the A6 texts with their numbers taken out, the ordinary warnings)."""
    base = kit.body_picture()
    usual = analyze_layers(base, [SketchLayer(source=kit.item_picture(ITEM_BOX))], BIG)
    blank = analyze_layers(base, [SketchLayer(source=kit.canvas(64, 64))], BIG)
    texts = kit.said_beyond(blank, usual)
    assert texts and any(position_named(text, 1) for text in texts), f"A6: a blank extra is not reported: {blank.warnings}"
    hidden = SketchLayer(source=kit.item_picture((85, 70, 115, 100)), under=True)  # wholly behind the body
    rubber = SketchLayer(source=kit.item_picture((120, 40, 180, 90), kit.BLACK), erase=True)  # over all of the item
    for extras in ([hidden], [SketchLayer(source=kit.item_picture(ITEM_BOX)), rubber]):
        texts += kit.said_beyond(analyze_layers(base, extras, BIG), usual)
    return {kit.plain_warning(text) for text in texts}, usual.warnings


def nothing_to_show(kit, result, a6_texts) -> list:
    """The warnings of ``result`` that are the module's own words for an extra
    with nothing to show (A6), whatever position they name."""
    texts, _usual = a6_texts
    return [text for text in result.warnings if kit.plain_warning(text) in texts]


def picture_in(result, box) -> tuple[int, int, int]:
    """The colour the kept picture shows in the middle of a box of the region
    map (col_min, row_min, col_max, row_max as fractions)."""
    scale = result.picture_scale
    col, row = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    pixel = result.picture[row * scale + scale // 2, col * scale + scale // 2]
    return int(pixel[0]), int(pixel[1]), int(pixel[2])


@pytest.mark.parametrize("case", sorted(OUTSIDE))
def test_an_item_placed_wholly_outside_the_canvas_is_kept_and_shown_there(kit, case, a6_texts, coarser_words):
    layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **OUTSIDE[case])
    there = kit.placed_box(ITEM_BOX, CANVAS, CANVAS, layer)  # where the item ends up, in canvas pixels
    assert kit.outside_canvas(there, CANVAS)  # all of it lies beside, above or below the canvas
    whole = kit.whole_box(kit.BODY_BOX, there)  # everything drawn: the body and the item
    result = stack(kit, kit.body_picture(), [layer])

    # the item: a region of its own layer, where the placement puts it, all of it
    items = of_layer(result, 1)
    assert items, "the item placed outside the canvas is not in the result"
    assert len(items) == 1, f"{len(items)} regions came from the item"
    item = items[0]
    assert kit.color_distance(item.color, kit.RED) < 60
    wanted = kit.spread_box(result, whole, there)
    assert_box(item.bbox, wanted, slack=2.5, what="the item's region")
    assert_box(result.layer_boxes[1], wanted, slack=2.5, what="layer_boxes[1]")
    c0, r0, c1, r1 = result.silhouette_bbox
    per_pixel = max(c1 - c0 + 1, r1 - r0 + 1) / max(whole[2] - whole[0], whole[3] - whole[1])
    drawn = (there[2] - there[0]) * (there[3] - there[1])
    assert item.area_px == pytest.approx(drawn * per_pixel**2, rel=0.3), "the item was cut or resized"

    # the base: one green region, where it belongs beside the item
    rest = of_layer(result, 0)
    assert len(rest) == 1 and len(result.regions) == 2
    assert kit.nearest(rest[0].color) == "green"
    wanted_body = kit.spread_box(result, whole, kit.BODY_BOX)
    assert_box(rest[0].bbox, wanted_body, slack=2.5, what="the base's region")
    assert_box(result.layer_boxes[0], wanted_body, slack=2.5, what="layer_boxes[0]")
    assert result.base_box == result.layer_boxes[0]
    assert result.base_ids == (rest[0].id,)  # A4: the base's region keeps its successor

    # A5: the picture shows both
    assert kit.same_colour(picture_in(result, wanted), kit.RED)
    assert kit.same_colour(picture_in(result, wanted_body), kit.GREEN)

    # A8: the piece keeps the size it has on its own when all of this fits the
    # limit of a stack's raster; when it does not, the whole stack is scaled
    # down together (which the boxes above have shown) and a warning says so
    fits = kit.check_a8(result, analyze(kit.body_picture(), BIG), kit.BODY_BOX, whole, BIG)
    _texts, usual = a6_texts
    told = kit.said_beyond(result, usual)  # what an ordinary item on the canvas does not bring
    if fits is True:
        assert not said_coarser(kit, result, coarser_words), f"A8: the stack fits, yet: {result.warnings}"
    elif fits is False:
        assert told, "A8: no warning says that the piece is read coarser"

    # A6 does not apply: no warning that this extra has nothing to show
    assert not nothing_to_show(kit, result, a6_texts), f"A6: an item outside the canvas is not 'nothing to show': {told}"
    if fits is True:  # (the warning of A8 may well name the item that lies far outside)
        assert not any(position_named(text, 1) for text in told), f"a warning about extra 1, which is shown: {told}"


def test_the_placements_outside_the_canvas_lie_on_both_sides_of_the_limit_of_A8(kit):
    # the test above takes each placement as it comes; this one makes sure that
    # it meets stacks that clearly fit the limit and stacks that clearly do not
    alone = analyze(kit.body_picture(), BIG)
    verdicts = {}
    for case, placement in OUTSIDE.items():
        layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **placement)
        whole = kit.whole_box(kit.BODY_BOX, kit.placed_box(ITEM_BOX, CANVAS, CANVAS, layer))
        verdicts[case] = kit.stack_fits(alone, kit.BODY_BOX, whole, BIG)
    assert sum(verdict is True for verdict in verdicts.values()) >= 2, verdicts
    assert sum(verdict is False for verdict in verdicts.values()) >= 6, verdicts
    assert verdicts["just_past_the_right_edge"] is True and verdicts["as_far_right_as_allowed"] is False


@pytest.mark.parametrize("case", ["half_size_page", "double_size_page", "narrow_page", "wide_page"])
def test_an_item_on_a_page_of_another_size_is_kept_outside_the_canvas_too(kit, case):
    frame, box = FRAMES[case]
    for placement in ({"x": 1.7, "y": 0.4}, {"x": 0.3, "y": -0.7}):
        layer = SketchLayer(source=kit.item_picture(box, size=(frame[1], frame[0])), **placement)
        there = kit.placed_box(box, frame, CANVAS, layer)
        assert kit.outside_canvas(there, CANVAS)
        whole = kit.whole_box(kit.BODY_BOX, there)
        result = stack(kit, kit.body_picture(), [layer])
        items = of_layer(result, 1)
        assert len(items) == 1, f"{len(items)} regions came from the item"
        wanted = kit.spread_box(result, whole, there)
        assert_box(items[0].bbox, wanted, slack=2.5, what="the item's region")
        assert_box(result.layer_boxes[1], wanted, slack=2.5, what="layer_boxes[1]")
        assert result.base_ids == (of_layer(result, 0)[0].id,)
        kit.check_a8(result, analyze(kit.body_picture(), BIG), kit.BODY_BOX, whole, BIG)


def test_items_on_all_four_sides_of_the_canvas_are_all_kept(kit, a6_texts):
    colours = (kit.RED, kit.PURPLE, kit.SKY, kit.YELLOW)
    colour_names = ("red", "purple", "sky", "yellow")
    places = ({"x": 1.6}, {"x": -0.6}, {"y": -0.6}, {"y": 1.6})
    extras = [SketchLayer(source=kit.item_picture(ITEM_BOX, colour), **place) for colour, place in zip(colours, places)]
    boxes = [kit.placed_box(ITEM_BOX, CANVAS, CANVAS, layer) for layer in extras]
    assert all(kit.outside_canvas(box, CANVAS) for box in boxes)
    whole = kit.whole_box(kit.BODY_BOX, *boxes)
    options = SketchOptions(work_size=256)
    result = stack(kit, kit.body_picture(), extras, options)
    assert len(result.layer_boxes) == 5 and None not in result.layer_boxes
    for position, (there, name) in enumerate(zip(boxes, colour_names), start=1):
        found = of_layer(result, position)
        assert len(found) == 1 and kit.nearest(found[0].color) == name, f"extra {position}"
        wanted = kit.spread_box(result, whole, there)
        assert_box(found[0].bbox, wanted, slack=2.5, what=f"the region of extra {position}")
        assert_box(result.layer_boxes[position], wanted, slack=2.5, what=f"layer_boxes[{position}]")
    body = of_layer(result, 0)
    assert len(body) == 1 and kit.nearest(body[0].color) == "green" and result.base_ids == (body[0].id,)
    assert_box(body[0].bbox, kit.spread_box(result, whole, kit.BODY_BOX), slack=2.5, what="the base's region")
    assert len(result.regions) == 5
    alone = analyze(kit.body_picture(), options)
    # A8: four items this far out do not fit the limit - everything is scaled
    # down together (the boxes above) and a warning says so
    assert kit.check_a8(result, alone, kit.BODY_BOX, whole, options) is False, "the test's own arithmetic"
    told = kit.said_beyond(result, alone)
    assert told, "A8: no warning says that the piece is read coarser"
    # A6 does not apply: none of the four is said to have nothing to show
    assert not nothing_to_show(kit, result, a6_texts), told


@pytest.mark.parametrize("case", ["to_the_right", "below", "other_far_corner", "turned_and_mirrored"])
def test_an_item_outside_the_canvas_reads_like_the_same_stack_on_a_bigger_page(kit, case):
    # The same body on a page with 300 more pixels of paper on every side: on
    # THAT canvas the item's spot is inside.  It is the same stack of drawings,
    # so it must read the same - being outside the canvas makes no difference.
    pad, big = 300, 800
    outside_layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **OUTSIDE[case])
    on_the_big_page = {
        "x": (outside_layer.x * 200 + pad) / big,
        "y": (outside_layer.y * 200 + pad) / big,
        "scale": outside_layer.scale * 200 / big,
    }
    inside_layer = SketchLayer(source=kit.item_picture(ITEM_BOX), **{**OUTSIDE[case], **on_the_big_page})
    assert 0 < inside_layer.x < 1 and 0 < inside_layer.y < 1
    big_page = kit.canvas(big, big)
    big_page[pad : pad + 200, pad : pad + 200] = kit.body_picture()

    outside = stack(kit, kit.body_picture(), [outside_layer])
    inside = stack(kit, big_page, [inside_layer])
    assert abs(outside.width - inside.width) <= 1 and abs(outside.height - inside.height) <= 1
    assert len(outside.regions) == len(inside.regions) == 2
    for a, b in zip(outside.regions, inside.regions):
        assert (a.layer, a.kind) == (b.layer, b.kind)
        assert kit.color_distance(a.color, b.color) < 10
        assert a.area_px == pytest.approx(b.area_px, rel=0.05)
        assert max(abs(x - y) for x, y in zip(a.bbox, b.bbox)) <= 1
    for a, b in zip(outside.layer_boxes, inside.layer_boxes):
        assert a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b)) <= 1
    assert outside.base_ids == inside.base_ids
    assert outside.warnings == inside.warnings
    assert outside.picture_scale == inside.picture_scale


# ---- stacking: under, on top, order --------------------------------------------------
CAPE = (40, 80, 160, 120)  # wider than the body, across its middle


def test_under_puts_an_item_behind_the_base(kit):
    base = kit.body_picture()
    on_top = stack(kit, base, [SketchLayer(source=kit.item_picture(CAPE))])
    behind = stack(kit, base, [SketchLayer(source=kit.item_picture(CAPE), under=True)])
    spot = lambda result, x, y: kit.layer_at(result, kit.BODY_BOX, x, y)  # noqa: E731

    assert (spot(on_top, 100, 100), spot(on_top, 50, 100), spot(on_top, 150, 100)) == (1, 1, 1)
    assert (spot(on_top, 100, 60), spot(on_top, 100, 140)) == (0, 0)
    assert len(of_layer(on_top, 1)) == 1 and len(of_layer(on_top, 0)) == 2  # the cape cuts the body in two

    assert (spot(behind, 100, 100), spot(behind, 50, 100), spot(behind, 150, 100)) == (0, 1, 1)
    assert len(of_layer(behind, 0)) == 1  # the body is whole
    assert len(of_layer(behind, 1)) == 2  # only what sticks out on either side is seen
    for result in (on_top, behind):
        # A3: the box is that of everything the item drew, before covering
        assert_box(result.layer_boxes[1], wanted_box(kit, result, SketchLayer(source=None), box=CAPE), what="layer_boxes[1]")
        assert all(kit.nearest(r.color) == "red" for r in of_layer(result, 1))
    # A5: the picture shows what is on top
    assert kit.same_colour(kit.picture_at(on_top, kit.BODY_BOX, 100, 100), kit.RED)
    assert kit.same_colour(kit.picture_at(behind, kit.BODY_BOX, 100, 100), kit.GREEN)
    assert kit.same_colour(kit.picture_at(behind, kit.BODY_BOX, 50, 100), kit.RED)
    assert kit.same_colour(kit.picture_at(behind, kit.BODY_BOX, 50, 60), kit.WHITE)


def test_a_later_item_lies_on_top_of_an_earlier_one(kit):
    base = kit.body_picture()
    red = SketchLayer(source=kit.item_picture((70, 60, 120, 110), kit.RED))
    sky = SketchLayer(source=kit.item_picture((100, 90, 150, 140), kit.SKY))
    # the extras, the position of red and of sky in them, and what shows where they overlap
    for extras, red_at, sky_at, top_colour, top_name in (([red, sky], 1, 2, kit.SKY, "sky"), ([sky, red], 2, 1, kit.RED, "red")):
        result = stack(kit, base, extras)
        overlap = kit.region_at(result, kit.BODY_BOX, 110, 100)
        assert overlap.layer == 2 and kit.nearest(overlap.color) == top_name
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 110, 100), top_colour)
        # region.layer is the position in ``extras``
        assert kit.nearest(kit.region_at(result, kit.BODY_BOX, 80, 70).color) == "red"
        assert kit.region_at(result, kit.BODY_BOX, 80, 70).layer == red_at
        assert kit.region_at(result, kit.BODY_BOX, 130, 130).layer == sky_at
        assert kit.layer_at(result, kit.BODY_BOX, 70, 150) == 0


def test_items_marked_under_keep_their_order_below_the_base(kit):
    base = kit.body_picture()
    red = SketchLayer(source=kit.item_picture((30, 60, 120, 110), kit.RED), under=True)
    sky = SketchLayer(source=kit.item_picture((40, 90, 150, 140), kit.SKY), under=True)
    for extras, red_at, top_name in (([red, sky], 1, "sky"), ([sky, red], 2, "red")):
        result = stack(kit, base, extras)
        sticking_out = kit.region_at(result, kit.BODY_BOX, 50, 100)  # both items, left of the body
        assert sticking_out.layer == 2 and kit.nearest(sticking_out.color) == top_name
        assert kit.layer_at(result, kit.BODY_BOX, 100, 100) == 0  # the base covers both
        assert kit.region_at(result, kit.BODY_BOX, 35, 70).layer == red_at  # red alone


def test_under_items_go_below_the_base_wherever_they_stand_in_the_list(kit):
    base = kit.body_picture()
    top = SketchLayer(source=kit.item_picture((70, 60, 120, 110), kit.RED))
    below = SketchLayer(source=kit.item_picture((40, 90, 150, 140), kit.SKY), under=True)
    for extras, top_layer, below_layer in (([top, below], 1, 2), ([below, top], 2, 1)):
        result = stack(kit, base, extras)
        assert kit.layer_at(result, kit.BODY_BOX, 110, 100) == top_layer  # all three overlap: the top item shows
        assert kit.layer_at(result, kit.BODY_BOX, 100, 125) == 0  # base over the item below
        assert kit.layer_at(result, kit.BODY_BOX, 50, 100) == below_layer  # what sticks out
        assert kit.layer_at(result, kit.BODY_BOX, 145, 130) == below_layer


# ---- erase ----------------------------------------------------------------------------
RUBBER = (90, 30, 110, 70)  # a notch into the top of the body


def test_erase_rubs_out_what_lies_below_and_shows_nothing(kit):
    base = kit.body_picture(paper=PALE_BLUE)
    alone = analyze(base, BIG)
    for ink in (kit.BLACK, kit.RED, kit.GREEN):  # the rubber's own colour does not matter
        result = stack(kit, base, [SketchLayer(source=kit.item_picture(RUBBER, ink), erase=True)])
        assert kit.layer_at(result, kit.BODY_BOX, 100, 55) is None  # rubbed out: paper
        assert kit.layer_at(result, kit.BODY_BOX, 75, 55) == 0
        assert kit.layer_at(result, kit.BODY_BOX, 100, 90) == 0
        assert of_layer(result, 1) == []  # A2: an erase extra has no regions
        assert len(result.regions) == 1 and kit.nearest(result.regions[0].color) == "green"
        # 20 x 30 of the 80 x 120 body are gone
        assert result.silhouette_area_px / alone.silhouette_area_px == pytest.approx(1 - 600 / 9600, abs=0.02)
        # A5: the base's paper shows there, and the base's paper colour is reported
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 100, 55), PALE_BLUE)
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 100, 90), kit.GREEN)
        assert all(abs(got - want) <= 12 for got, want in zip(result.background_color, PALE_BLUE))


def test_erase_rubs_out_only_what_lies_below_it_in_the_stack(kit):
    base = kit.body_picture()
    patch = SketchLayer(source=kit.item_picture((85, 50, 115, 80), kit.RED))
    rubber = SketchLayer(source=kit.item_picture(RUBBER, kit.BLACK), erase=True)

    patch_above = stack(kit, base, [rubber, patch])  # the patch comes later: it lies above the rubber
    assert kit.layer_at(patch_above, kit.BODY_BOX, 100, 60) == 2
    whole = of_layer(patch_above, 2)
    assert len(whole) == 1
    per_pixel = kit.stack_scale(patch_above, kit.BODY_BOX)
    assert whole[0].area_px == pytest.approx(900 * per_pixel**2, rel=0.15)
    assert kit.layer_at(patch_above, kit.BODY_BOX, 100, 44) is None  # the body is rubbed out above the patch

    patch_below = stack(kit, base, [patch, rubber])  # now the rubber takes a bite out of the patch too
    assert kit.layer_at(patch_below, kit.BODY_BOX, 100, 60) is None
    assert kit.layer_at(patch_below, kit.BODY_BOX, 100, 75) == 1
    assert kit.layer_at(patch_below, kit.BODY_BOX, 87, 60) == 1
    bitten = of_layer(patch_below, 1)
    assert len(bitten) == 1
    per_pixel = kit.stack_scale(patch_below, kit.BODY_BOX)
    assert bitten[0].area_px == pytest.approx(500 * per_pixel**2, rel=0.2)
    assert of_layer(patch_below, 2) == [] and of_layer(patch_above, 1) == []


def test_erase_marked_under_rubs_out_the_items_behind_the_base_only(kit):
    base = kit.body_picture()
    cape = SketchLayer(source=kit.item_picture(CAPE, kit.RED), under=True)
    wide_rubber = kit.item_picture((30, 70, 65, 130), kit.BLACK)  # over the cape's left end and the body's edge
    spot = lambda result, x, y: kit.layer_at(result, kit.BODY_BOX, x, y)  # noqa: E731

    behind = stack(kit, base, [cape, SketchLayer(source=wide_rubber, under=True, erase=True)])
    assert spot(behind, 50, 100) is None  # the cape's left end is gone ...
    assert spot(behind, 62, 100) == 0  # ... the base lies above the rubber and is untouched
    assert spot(behind, 150, 100) == 1

    in_front = stack(kit, base, [cape, SketchLayer(source=wide_rubber, erase=True)])
    assert spot(in_front, 50, 100) is None
    assert spot(in_front, 62, 100) is None  # on top of everything it bites into the base as well
    assert spot(in_front, 100, 100) == 0 and spot(in_front, 150, 100) == 1

    cape_above = stack(kit, base, [SketchLayer(source=wide_rubber, under=True, erase=True), cape.model_copy()])
    assert spot(cape_above, 50, 100) == 2  # given first, the rubber lies below the cape: nothing to rub out
    assert spot(cape_above, 62, 100) == 0


# ---- A2: one drawing per region ---------------------------------------------------------
def test_A2_the_same_colour_from_two_drawings_stays_two_regions(kit):
    base = kit.body_picture()
    patch_box = (120, 60, 170, 90)  # half on the body, half beside it
    layer = SketchLayer(source=kit.item_picture(patch_box, kit.GREEN))
    result = stack(kit, base, [layer])
    assert len(result.regions) == 2
    body, patch = result.regions
    assert (body.layer, patch.layer) == (0, 1)
    assert kit.nearest(body.color) == kit.nearest(patch.color) == "green"
    assert body.neighbors == (patch.id,) and patch.neighbors == (body.id,)  # they touch, and stay apart
    assert_box(patch.bbox, wanted_box(kit, result, layer, box=patch_box), what="the item's region")

    drawn_into_the_base = kit.body_picture()
    kit.put_rect(drawn_into_the_base, 60, 120, 90, 170, kit.GREEN)
    assert len(analyze(drawn_into_the_base, BIG).regions) == 1  # in ONE drawing it would be one region


def test_A2_an_item_of_the_bodys_colour_on_the_body_is_its_own_region(kit):
    layer = SketchLayer(source=kit.item_picture((85, 70, 115, 110), kit.GREEN))
    result = stack(kit, kit.body_picture(), [layer])
    assert len(result.regions) == 2
    body, patch = result.regions
    assert (body.layer, patch.layer) == (0, 1)
    assert patch.enclosed_by == body.id
    assert_box(patch.bbox, wanted_box(kit, result, layer, box=(85, 70, 115, 110)), what="the item's region")


def test_A2_an_item_of_two_colours_keeps_both_as_its_own_regions(kit):
    page = kit.item_picture(ITEM_BOX, kit.RED)
    kit.put_rect(page, 50, 130, 66, 146, kit.SKY)  # a sky corner on the red item
    for placement in ({}, {"rotate_deg": 90}, {"flip": True}, {"x": 0.3, "scale": 0.8}):
        layer = SketchLayer(source=page, **placement)
        result = stack(kit, kit.body_picture(), [layer])
        parts = of_layer(result, 1)
        assert sorted(kit.nearest(r.color) for r in parts) == ["red", "sky"], placement
        corner = next(r for r in parts if kit.nearest(r.color) == "sky")
        col, row = kit.stack_spot(result, kit.BODY_BOX, *kit.placed((138, 58), CANVAS, CANVAS, layer))
        assert abs(corner.centroid[0] + 0.5 - col) <= 2.5 and abs(corner.centroid[1] + 0.5 - row) <= 2.5, placement


def test_every_picture_brings_its_own_paper(kit):
    base = kit.body_picture(paper=PALE_BLUE)
    see_through = np.zeros((200, 200, 4), dtype=np.uint8)
    see_through[:, :, :3] = (255, 0, 255)  # hidden under full transparency
    see_through[50:80, 130:170] = (*kit.RED, 255)
    pages = {
        "white": kit.item_picture(ITEM_BOX),
        "yellowish": kit.item_picture(ITEM_BOX, paper=(250, 240, 150)),
        "dark": kit.item_picture(ITEM_BOX, paper=(30, 30, 40)),
        "see_through": see_through,
    }
    for name, page in pages.items():
        layer = SketchLayer(source=page)
        result = stack(kit, base, [layer])
        assert len(result.regions) == 2, f"{name} page: {len(result.regions)} regions"
        items = of_layer(result, 1)
        assert len(items) == 1 and kit.nearest(items[0].color) == "red"
        assert_box(items[0].bbox, wanted_box(kit, result, layer), what=f"the item from the {name} page")
        # A5: the paper is the base's - also where the item's own page was blank
        assert all(abs(got - want) <= 12 for got, want in zip(result.background_color, PALE_BLUE))
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 150, 110), PALE_BLUE), name
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 150, 65), kit.RED), name
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 100, 130), kit.GREEN), name


def test_paper_enclosed_by_an_items_own_outline_belongs_to_the_item(kit):
    # read on its own (G10) the inside of a closed ring is drawing, not background:
    # placed on the body it covers the body; a wide-open "C" lets the body show
    base = kit.body_picture()
    closed, facts = kit.ring_with_gap(0)  # a ring 160 across on a 200 x 200 page
    layer = SketchLayer(source=closed, scale=0.4)  # 64 across, on the middle of the body
    result = stack(kit, base, [layer])
    middle = kit.region_at(result, kit.BODY_BOX, 100, 100)
    assert middle is not None and middle.layer == 1
    assert kit.color_distance(middle.color, kit.WHITE) < 40
    assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 100, 100), kit.WHITE)

    open_c, _ = kit.ring_with_gap(0.9)
    result = stack(kit, base, [SketchLayer(source=open_c, scale=0.4)])
    assert kit.layer_at(result, kit.BODY_BOX, 100, 100) == 0
    assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, 100, 100), kit.GREEN)


# ---- A3 / A4: layer boxes and base ids ------------------------------------------------------
PIECE_BOX = (60, 40, 140, 176)


def piece(kit) -> np.ndarray:
    """A base drawing of three regions: green body, yellow head, sky feet."""
    page = kit.canvas(200, 200)
    kit.put_rect(page, 80, 60, 160, 140, kit.GREEN)  # 80 x 80
    kit.put_rect(page, 40, 80, 80, 120, kit.YELLOW)  # 40 x 40, on top of it
    kit.put_rect(page, 160, 60, 176, 140, kit.SKY)  # 80 x 16, below it
    return page


def part(kit, analysis, name: str):
    found = [r for r in analysis.regions if kit.nearest(r.color) == name and r.layer == 0]
    assert len(found) == 1, f"{len(found)} {name} regions of the base"
    return found[0]


def successor(kit, alone, result, name: str):
    """The region of ``result`` that carries on the ``name`` region of the base (or None)."""
    new_id = result.base_ids[part(kit, alone, name).id - 1]
    return None if new_id is None else result.region(new_id)


def test_A3_layer_boxes_has_one_entry_per_drawing(kit):
    base = kit.body_picture()
    extras = [
        SketchLayer(source=kit.item_picture((85, 70, 115, 100))),
        SketchLayer(source=kit.item_picture(CAPE, kit.SKY), under=True),
        SketchLayer(source=kit.item_picture(ITEM_BOX, kit.PURPLE), rotate_deg=90),
    ]
    for count in range(len(extras) + 1):
        result = stack(kit, base, extras[:count])
        assert len(result.layer_boxes) == 1 + count
        # the base's own box: here the outline of the body is nowhere covered
        c0, r0, c1, r1 = kit.mask_box(kit.layer_mask(result, 0))
        assert_box(result.layer_boxes[0], (c0, r0, c1 + 1, r1 + 1), slack=1, what="layer_boxes[0]")
        assert result.base_box == result.layer_boxes[0]
        boxes = ((85, 70, 115, 100), CAPE, ITEM_BOX)
        for position, layer in enumerate(extras[:count], start=1):
            assert_box(result.layer_boxes[position], wanted_box(kit, result, layer, box=boxes[position - 1]))


def test_A4_base_ids_keep_every_region_no_item_touches(kit):
    base = piece(kit)
    alone = analyze(base, BIG)
    assert len(alone.regions) == 3
    result = stack(kit, base, [SketchLayer(source=kit.item_picture((90, 110, 110, 130)))])  # a button on the body
    assert len(result.base_ids) == 3
    assert len(set(result.base_ids)) == 3 and None not in result.base_ids
    for name in ("green", "yellow", "sky"):
        old, new = part(kit, alone, name), successor(kit, alone, result, name)
        assert new.layer == 0 and kit.color_distance(new.color, old.color) < 20
        assert new.id == part(kit, result, name).id
    for name in ("yellow", "sky"):  # head and feet: nothing came near them
        old, new = part(kit, alone, name), successor(kit, alone, result, name)
        share_before = old.area_px / alone.silhouette_area_px
        assert new.area_px / result.silhouette_area_px == pytest.approx(share_before, rel=0.05)


def test_A4_base_ids_follow_a_partly_covered_region(kit):
    base = piece(kit)
    alone = analyze(base, BIG)
    result = stack(kit, base, [SketchLayer(source=kit.item_picture((100, 30, 130, 90)))])  # over the head's right half
    assert len(result.base_ids) == 3
    head = successor(kit, alone, result, "yellow")
    assert head is not None and head.layer == 0 and kit.nearest(head.color) == "yellow"
    per_pixel = kit.stack_scale(result, PIECE_BOX)
    assert head.area_px == pytest.approx(20 * 40 * per_pixel**2, rel=0.2)  # the left half is what is left
    for name in ("green", "sky"):
        new = successor(kit, alone, result, name)
        assert new is not None and new.layer == 0 and kit.nearest(new.color) == name


def test_A4_base_ids_give_none_for_a_completely_covered_region(kit):
    base = piece(kit)
    alone = analyze(base, BIG)
    result = stack(kit, base, [SketchLayer(source=kit.item_picture((70, 30, 130, 85)))])  # a hood over the whole head
    assert len(result.base_ids) == 3
    assert successor(kit, alone, result, "yellow") is None
    assert not [r for r in of_layer(result, 0) if kit.nearest(r.color) == "yellow"]
    for name in ("green", "sky"):
        new = successor(kit, alone, result, name)
        assert new is not None and new.layer == 0 and kit.nearest(new.color) == name


def test_A4_base_ids_give_none_for_a_rubbed_out_region(kit):
    base = piece(kit)
    alone = analyze(base, BIG)
    rubber = SketchLayer(source=kit.item_picture((50, 155, 150, 190), kit.BLACK), erase=True)  # the feet and a bit more
    result = stack(kit, base, [rubber])
    assert len(result.base_ids) == 3
    assert successor(kit, alone, result, "sky") is None
    assert sorted(kit.nearest(r.color) for r in result.regions) == ["green", "yellow"]
    for name in ("green", "yellow"):
        new = successor(kit, alone, result, name)
        assert new is not None and new.layer == 0 and kit.nearest(new.color) == name


def test_A4_base_ids_are_untouched_by_an_item_behind_the_base(kit):
    base = piece(kit)
    alone = analyze(base, BIG)
    result = stack(kit, base, [SketchLayer(source=kit.item_picture((40, 100, 160, 130)), under=True)])
    assert len(result.base_ids) == 3 and None not in result.base_ids
    for name in ("green", "yellow", "sky"):
        assert successor(kit, alone, result, name).id == part(kit, result, name).id


@pytest.mark.parametrize("place", [{"x": 1.6}, {"x": -0.6}, {"y": -0.6}, {"y": 1.7}], ids=["right", "left", "above", "below"])
def test_A4_base_ids_keep_every_region_when_an_item_is_placed_outside_the_canvas(kit, place):
    # revision 3.1: the item beside the canvas is kept - and every region of
    # the base still has its successor, whether the piece keeps its resolution
    # (the stack fits the limit of rule A8) or is read coarser (it does not)
    base = piece(kit)
    options = SketchOptions(work_size=256)
    alone = analyze(base, options)
    assert len(alone.regions) == 3
    layer = SketchLayer(source=kit.item_picture(ITEM_BOX, kit.PURPLE), **place)
    there = kit.placed_box(ITEM_BOX, CANVAS, CANVAS, layer)
    assert kit.outside_canvas(there, CANVAS)
    result = stack(kit, base, [layer], options)
    fits = kit.check_a8(result, alone, PIECE_BOX, kit.whole_box(PIECE_BOX, there), options)
    assert len(of_layer(result, 1)) == 1
    assert len(result.base_ids) == 3 and None not in result.base_ids and len(set(result.base_ids)) == 3
    base_area = sum(r.area_px for r in of_layer(result, 0))
    for name in ("green", "yellow", "sky"):
        old, new = part(kit, alone, name), successor(kit, alone, result, name)
        assert new.layer == 0 and kit.color_distance(new.color, old.color) < 20
        assert new.id == part(kit, result, name).id
        # the same share of the base drawing - within the contract's "few per
        # cent" when the piece keeps its resolution, a little looser when the
        # stack had to be scaled down or lies close to the limit
        assert new.area_px / base_area == pytest.approx(old.area_px / alone.silhouette_area_px, rel=0.06 if fits else 0.1)


def test_A4_base_ids_name_the_part_that_holds_most_of_what_is_left(kit):
    base = kit.body_picture()
    band = SketchLayer(source=kit.item_picture((40, 60, 160, 80)))  # cuts the body into a small and a large part
    result = stack(kit, base, [band])
    greens = of_layer(result, 0)
    assert len(greens) == 2 and len(result.base_ids) == 1
    larger = max(greens, key=lambda r: r.area_px)
    assert result.base_ids == (larger.id,)
    assert kit.region_at(result, kit.BODY_BOX, 100, 120).id == larger.id  # the part below the band


# ---- A6: an extra with nothing to show ----------------------------------------------------------
NOTHING_TO_SHOW = {
    "white_page": lambda kit: SketchLayer(source=kit.canvas(120, 120)),
    "see_through_page": lambda kit: SketchLayer(source=np.zeros((120, 120, 4), dtype=np.uint8)),
    "coloured_page": lambda kit: SketchLayer(source=kit.canvas(80, 100, PALE_BLUE), x=0.3, rotate_deg=40),
    "grey_page": lambda kit: SketchLayer(source=np.full((90, 90), 128, dtype=np.uint8), under=True),
    # (revision 3.1: an item placed outside the canvas is NOT such a case any
    # more - see OUTSIDE above.  A blank page stays blank wherever it is put,
    # and it must not make the raster any larger.)
    "white_page_far_outside": lambda kit: SketchLayer(source=kit.canvas(120, 120), x=2.0, y=-1.0),
    "coloured_page_beside_the_canvas": lambda kit: SketchLayer(source=kit.canvas(80, 100, PALE_BLUE), x=-0.8, scale=2.0),
}


@pytest.mark.parametrize("case", sorted(NOTHING_TO_SHOW))
def test_A6_an_extra_with_nothing_to_show_gives_a_warning_and_the_rest_is_built_normally(kit, case):
    base = kit.body_picture()
    first = SketchLayer(source=kit.item_picture((85, 70, 115, 100)))  # a patch on the body
    second = SketchLayer(source=kit.item_picture((150, 110, 180, 140), kit.SKY))  # a block beside it
    without = stack(kit, base, [first, second])
    result = stack(kit, base, [first, second, NOTHING_TO_SHOW[case](kit)])

    assert np.array_equal(result.labels, without.labels)
    assert result.regions == without.regions
    assert np.array_equal(result.picture, without.picture)
    assert result.background_color == without.background_color
    assert result.base_ids == without.base_ids
    assert result.layer_boxes == without.layer_boxes + (None,)  # A3: it drew nothing there
    assert all(text in result.warnings for text in without.warnings)
    told = [text for text in result.warnings if text not in without.warnings]
    assert told, "A6: no warning about the extra with nothing to show"
    assert any(position_named(text, 3) for text in told), f"A6: no warning names extra 3: {told}"


def test_A6_a_blank_extra_keeps_its_place_in_the_numbering(kit):
    base = kit.body_picture()
    patch = SketchLayer(source=kit.item_picture((85, 70, 115, 100)))
    without = stack(kit, base, [patch])
    result = stack(kit, base, [SketchLayer(source=kit.canvas(64, 64)), patch])
    assert np.array_equal(result.labels, without.labels)
    assert [r.model_dump(exclude={"layer"}) for r in result.regions] == [r.model_dump(exclude={"layer"}) for r in without.regions]
    assert [r.layer for r in result.regions] == [2 * r.layer for r in without.regions]  # the patch is extra 2 now
    assert result.layer_boxes == (without.layer_boxes[0], None, without.layer_boxes[1])
    told = [text for text in result.warnings if text not in without.warnings]
    assert any(position_named(text, 1) for text in told), f"A6: no warning names extra 1: {told}"


def test_A6_only_blank_extras_leave_the_base_as_it_is(kit):
    base = kit.face_with_eye()
    blanks = [SketchLayer(source=kit.canvas(50, 50)), SketchLayer(source=kit.canvas(60, 40, PALE_BLUE), under=True)]
    alone = analyze_layers(base, [], MID)
    result = stack(kit, base, blanks, MID)
    assert np.array_equal(result.labels, alone.labels) and result.regions == alone.regions
    assert np.array_equal(result.picture, alone.picture)
    assert result.base_ids == alone.base_ids == (1, 2)
    assert result.layer_boxes == alone.layer_boxes + (None, None)
    told = [text for text in result.warnings if text not in alone.warnings]
    assert any(position_named(text, 1) for text in told) and any(position_named(text, 2) for text in told), told


def test_A6_a_blank_rubber_is_no_error_and_rubs_out_nothing(kit):
    # (whether a rubber with nothing on it earns the warning is not said: a
    # rubber never shows anything.  Only what is certain is checked.)
    base = kit.body_picture()
    patch = SketchLayer(source=kit.item_picture((85, 70, 115, 100)))
    without = stack(kit, base, [patch])
    for rubber in (SketchLayer(source=kit.canvas(120, 120), erase=True), SketchLayer(source=kit.canvas(50, 70), erase=True, under=True)):
        result = stack(kit, base, [patch, rubber])
        assert np.array_equal(result.labels, without.labels) and result.regions == without.regions
        assert np.array_equal(result.picture, without.picture)
        assert result.base_ids == without.base_ids
        assert result.layer_boxes == without.layer_boxes + (None,)  # A3: it drew nothing


def test_A6_a_completely_covered_extra_gives_a_warning_and_keeps_its_box(kit):
    base = kit.body_picture()
    small_box = (90, 90, 110, 110)
    small = SketchLayer(source=kit.item_picture(small_box))
    big = SketchLayer(source=kit.item_picture((80, 80, 120, 120), kit.SKY))
    elsewhere = [
        SketchLayer(source=kit.item_picture((65, 125, 85, 150), kit.PURPLE)),
        SketchLayer(source=kit.item_picture((150, 110, 180, 140), kit.SKY)),
    ]
    result = stack(kit, base, elsewhere + [small, big])  # extra 3 is hidden under extra 4
    assert of_layer(result, 3) == []
    assert [len(of_layer(result, layer)) for layer in (1, 2, 4)] == [1, 1, 1]
    assert_box(result.layer_boxes[3], wanted_box(kit, result, small, box=small_box), what="layer_boxes[3]")
    assert any(position_named(text, 3) for text in result.warnings), f"A6: no warning names extra 3: {result.warnings}"

    behind = SketchLayer(source=kit.item_picture((80, 60, 120, 100)), under=True)  # wholly behind the body
    visible = SketchLayer(source=kit.item_picture((85, 70, 115, 100), kit.SKY))
    without = stack(kit, base, [visible])
    result = stack(kit, base, [visible, behind])
    assert of_layer(result, 2) == []
    assert np.array_equal(result.labels, without.labels) and result.regions == without.regions
    assert_box(result.layer_boxes[2], wanted_box(kit, result, behind, box=(80, 60, 120, 100)), what="layer_boxes[2]")
    told = [text for text in result.warnings if text not in without.warnings]
    assert any(position_named(text, 2) for text in told), f"A6: no warning names extra 2: {told}"


def test_A6_a_completely_rubbed_out_extra_gives_a_warning_and_keeps_its_box(kit):
    base = kit.body_picture()
    badge = SketchLayer(source=kit.item_picture((65, 125, 85, 150), kit.PURPLE))  # extra 1: stays
    patch_box = (115, 90, 140, 110)  # on the body, at its right edge
    patch = SketchLayer(source=kit.item_picture(patch_box))  # extra 2
    # extra 3: a rubber over all of the patch, reaching past the body's edge (a notch, not a hole)
    rubber = SketchLayer(source=kit.item_picture((105, 80, 160, 120), kit.BLACK), erase=True)
    without = stack(kit, base, [badge, patch])
    assert len(of_layer(without, 2)) == 1
    result = stack(kit, base, [badge, patch, rubber])
    assert of_layer(result, 2) == [] and of_layer(result, 3) == []  # rubbed out; and a rubber has no regions
    assert len(of_layer(result, 1)) == 1
    assert kit.layer_at(result, kit.BODY_BOX, 128, 100) is None  # paper where the patch was
    assert kit.layer_at(result, kit.BODY_BOX, 90, 100) == 0
    # A3: its box is that of everything it drew - before rubbing out
    assert_box(result.layer_boxes[2], wanted_box(kit, result, patch, box=patch_box), what="layer_boxes[2]")
    told = [text for text in result.warnings if text not in without.warnings]
    assert any(position_named(text, 2) for text in told), f"A6: no warning names the rubbed-out extra 2: {told}"


# ---- the limits and the forms of the inputs ------------------------------------------------------
def dots(kit, count: int) -> list:
    """``count`` small items spread over the body, each from its own picture."""
    layers = []
    for i in range(count):
        colour = (kit.RED, kit.SKY, kit.PURPLE)[i % 3]
        x, y = (0.36, 0.5, 0.64)[i % 3], (0.28, 0.42, 0.58, 0.72)[(i // 3) % 4]
        layers.append(SketchLayer(source=kit.item_picture((93, 93, 107, 107), colour), x=x, y=y))
    return layers


def test_max_layers_extras_are_allowed_and_one_more_is_refused(kit):
    base = kit.body_picture()
    result = stack(kit, base, dots(kit, MAX_LAYERS), MID)
    assert len(result.layer_boxes) == MAX_LAYERS + 1 and None not in result.layer_boxes
    assert sorted(r.layer for r in result.regions if r.layer) == list(range(1, MAX_LAYERS + 1))
    too_many = dots(kit, MAX_LAYERS) + [SketchLayer(source=kit.item_picture(ITEM_BOX))]
    for extras in (too_many, tuple(too_many), too_many + too_many):
        with pytest.raises(SketchInputError):
            analyze_layers(base, extras, MID)


@pytest.mark.parametrize("form", ["str", "path", "pathlike", "bytes", "bytearray"])
def test_base_and_extras_take_every_form_of_source(kit, tmp_path, form):
    base, item = kit.body_picture(), kit.item_picture(ITEM_BOX)
    reference = stack(kit, base, [SketchLayer(source=item, x=0.4)], MID)
    (tmp_path / "base").mkdir()
    (tmp_path / "item").mkdir()
    base_source = make_source(form, tmp_path / "base", kit.encode(base), "png")
    item_source = make_source(form, tmp_path / "item", kit.encode(item), "png")
    result = stack(kit, base_source, [SketchLayer(source=item_source, x=0.4)], MID)
    kit.assert_identical(result, reference)


@pytest.mark.parametrize("ext", ["jpg", "bmp", "gif", "webp"])
def test_extras_take_every_file_type(kit, ext):
    fmt, save_kw = FILE_TYPES[ext]
    layer = SketchLayer(source=kit.encode(kit.item_picture(ITEM_BOX), fmt, **save_kw), y=0.6)
    result = stack(kit, kit.encode(kit.body_picture(), fmt, **save_kw), [layer], MID)
    items = [r for r in of_layer(result, 1) if r.area_px >= 0.5 * max(q.area_px for q in of_layer(result, 1))]
    assert len(items) == 1 and kit.nearest(items[0].color) == "red"
    assert_box(items[0].bbox, wanted_box(kit, result, layer), what="the item's region")


def test_extras_may_be_a_list_or_a_tuple_and_layers_may_be_reused(kit):
    base = kit.body_picture()
    layer = SketchLayer(source=kit.item_picture(ITEM_BOX), x=0.4)
    as_list = stack(kit, base, [layer], MID)
    kit.assert_identical(as_list, stack(kit, base, (layer,), MID))
    kit.assert_identical(as_list, analyze_layers(base=base, extras=[layer], options=MID))
    kit.assert_identical(as_list, analyze_layers(options=MID, extras=(layer,), base=base))
    # the same picture twice, placed differently, is two items
    twice = stack(kit, base, [layer, layer.model_copy(update={"x": 0.5, "y": 0.75})], MID)
    assert len(of_layer(twice, 1)) == 1 and len(of_layer(twice, 2)) == 1


def test_A7_same_inputs_same_result(kit):
    def extras() -> list:
        return [
            SketchLayer(source=kit.item_picture(ITEM_BOX), rotate_deg=30, scale=0.8),
            SketchLayer(source=kit.item_picture(CAPE, kit.SKY), under=True),
            SketchLayer(source=kit.item_picture(RUBBER, kit.BLACK), erase=True),
            SketchLayer(source=kit.encode(kit.item_picture((85, 100, 115, 130), kit.PURPLE)), flip=True),
        ]

    first = analyze_layers(kit.body_picture(), extras(), MID)
    kit.check_guarantees(first, MID, extras=extras())
    kit.assert_identical(first, analyze_layers(kit.body_picture(), extras(), MID))
    analyze_layers(kit.drawing("antialiased"), extras()[:1], FAST)  # an unrelated call in between
    analyze(kit.drawing("noise"), FAST)
    kit.assert_identical(first, analyze_layers(kit.body_picture(), tuple(extras()), SketchOptions(work_size=64)))


STACK_OPTIONS = {
    "defaults": None,
    "small": FAST,
    "few_colours": SketchOptions(work_size=200, max_colors=3),
    "no_picture": SketchOptions(work_size=64, keep_picture=False),
    "no_gap_closing": SketchOptions(work_size=96, close_gaps_px=0, gap_ratio=0),
}


@pytest.mark.parametrize("case", sorted(STACK_OPTIONS))
def test_G1_to_G13_hold_for_a_stack_with_any_options(kit, case):
    options = STACK_OPTIONS[case]
    extras = [
        SketchLayer(source=kit.outlined_figure(120), scale=0.5, x=0.7, y=0.3),
        SketchLayer(source=kit.item_picture(CAPE, kit.SKY), under=True),
        SketchLayer(source=kit.face_with_eye(), scale=0.3, y=0.75),
    ]
    result = analyze_layers(kit.body_picture(), extras, options)
    kit.check_guarantees(result, options, extras=extras)
    assert {r.layer for r in result.regions} == {0, 1, 2, 3}


def test_a_drawn_base_with_drawn_items_reads_as_one_drawing(kit):
    # an outlined figure with a hat drawn in outline on a copy of its page
    base = kit.outlined_figure(200)
    hat_page = kit.canvas(200, 280)
    kit.put_rect(hat_page, 4, 80, 56, 160, kit.BLACK)
    kit.put_rect(hat_page, 10, 86, 50, 154, kit.PURPLE)  # 68 x 40 inside a line 6 thick: a block, not a stroke
    result = stack(kit, base, [SketchLayer(source=hat_page)])
    hat = of_layer(result, 1)
    assert sorted(kit.nearest(r.color) for r in hat) == ["black", "purple"]
    fill = next(r for r in hat if kit.nearest(r.color) == "purple")
    line = next(r for r in hat if kit.nearest(r.color) == "black")
    assert fill.kind is FILL and line.kind is OUTLINE  # G7 on the stack
    body = max(of_layer(result, 0), key=lambda r: r.area_px)
    assert kit.nearest(body.color) == "green" and body.kind is FILL


# ---- revision 3.1, rule A8: the piece keeps its detail while it wears items ---------------------
# Putting an item on a piece must not make the piece coarser: the base is read
# at the resolution it has on its own and the raster GROWS to hold whatever
# sticks out - up to ``min(MAX_RASTER, STACK_GROW * work_size)`` on a side, the
# limit that replaces G1 for a stack.  Only a stack that does not fit that limit
# is scaled down, all of it together, and a warning then says so.
#
# Every placement below lies clearly on one side of the limit: ``kit.stack_fits``
# works it out from the placement arithmetic of SketchLayer and the resolution
# of the base read alone, and each test first asserts that its case is on the
# side it was written for.  Nothing is asserted close to the limit.
# The warning has no fixed wording, so it is found by comparison: it is what a
# stack that does not fit says and the same piece with the item worn close by
# does not (``kit.said_beyond``; numbers in the texts are left aside).
EDGE_BODY = (110, 40, 190, 160)  # the standard body drawn close to the right edge of its page


def overlap(a, b) -> bool:
    """Do two boxes (left, top, right, bottom) share any area?"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def block_at(kit, target, color=None, canvas=CANVAS, **how):
    """An item that ends up in the box ``target`` of the canvas (see
    ``block_at`` in conftest.py): the layer and the box it really ends up in."""
    return kit.block_at(target, color, canvas, **how)


def assert_regions_kept(kit, alone, result, base_box, *item_boxes) -> int:
    """A4 for a stack in which nothing covers the base (see ``check_regions_kept``
    in conftest.py).  Returns how many shares were compared."""
    return kit.check_regions_kept(alone, result, base_box, *item_boxes)


WORN = {
    # where the item ends up, in canvas pixels (the body: columns 60..140, rows 40..160).
    # With the body, nothing here is longer than 200 canvas pixels: it fits the limit.
    "beside_it_on_the_right": dict(target=(150, 80, 190, 110)),
    "beside_it_on_the_left": dict(target=(10, 90, 50, 120)),
    "above_it": dict(target=(80, 2, 120, 32)),
    "below_it": dict(target=(85, 168, 125, 198)),
    "on_it": dict(target=(90, 90, 110, 110)),
    "behind_it": dict(target=(30, 80, 170, 120), under=True),  # a cape: it shows on both sides
    "across_the_edge_of_the_canvas": dict(target=(180, 60, 230, 90)),
    "off_the_canvas_on_the_right": dict(target=(210, 100, 250, 130)),
    "off_the_canvas_above": dict(target=(70, -40, 110, -8)),
    "off_the_canvas_below": dict(target=(90, 206, 130, 240)),
    "off_the_canvas_and_behind": dict(target=(-50, 60, -10, 100), under=True),
    "turned_and_twice_the_size": dict(target=(150, 60, 190, 100), scale=2.0, rotate_deg=40),
    "mirrored_and_turned_over": dict(target=(20, 50, 50, 110), flip=True, rotate_deg=180),
}
TOO_FAR = {
    # with the body, each of these is at least 320 canvas pixels long: it does not fit
    "far_to_the_right": dict(target=(350, 80, 390, 110)),
    "far_to_the_left": dict(target=(-200, 80, -160, 110)),
    "far_above": dict(target=(80, -180, 120, -150)),
    "far_below": dict(target=(80, 340, 120, 370)),
    "far_off_and_behind": dict(target=(-190, 200, -150, 240), under=True),
    "in_the_far_corner": dict(target=(370, 360, 410, 400)),
    "a_very_large_item_behind_it": dict(target=(-100, -60, 300, 260), scale=4.0, under=True),
    "a_large_item_beside_it": dict(target=(220, 40, 380, 160), scale=4.0),
}
WORN_CASES = [(case, work_size) for case in sorted(WORN) for work_size in (48, 128)] + [
    (case, 256) for case in ("above_it", "behind_it", "off_the_canvas_on_the_right", "turned_and_twice_the_size")
]
FAR_CASES = [(case, work_size) for case in sorted(TOO_FAR) for work_size in (48, 128)] + [
    (case, 256) for case in ("far_to_the_right", "far_above", "a_very_large_item_behind_it")
]

_WORN_CLOSE: dict = {}


def worn_close(kit, work_size: int, under: bool = False):
    """The standard body wearing a block close by its right side - a stack that
    clearly fits the limit (at any working size up to 384).  Worked out once."""
    if (work_size, under) not in _WORN_CLOSE:
        layer, _there = block_at(kit, (150, 80, 180, 110), under=under)
        _WORN_CLOSE[(work_size, under)] = analyze_layers(kit.body_picture(), [layer], SketchOptions(work_size=work_size))
    return _WORN_CLOSE[(work_size, under)]


@pytest.fixture(scope="module")
def coarser_words(kit):
    """How this module says that a piece is read coarser (rule A8), numbers
    taken out: what stacks that clearly do not fit say and neither the piece
    alone nor the same piece with the item worn close by says.  (Empty when the
    module never says it - the tests of the stacks that do not fit then fail.)"""
    words: set = set()
    base = kit.body_picture()
    for work_size in (48, 128):
        options = SketchOptions(work_size=work_size)
        alone = analyze(base, options)
        for case in ("far_to_the_right", "far_above", "a_large_item_beside_it"):
            far = analyze_layers(base, [block_at(kit, **TOO_FAR[case])[0]], options)
            words.update(kit.plain_warning(text) for text in kit.said_beyond(far, alone, worn_close(kit, work_size)))
    return words


def said_coarser(kit, result, coarser_words) -> list:
    """The warnings of ``result`` that are the module's words for "the piece is
    read coarser"."""
    return [text for text in result.warnings if kit.plain_warning(text) in coarser_words]


def test_A8_the_limit_of_a_stack_is_twice_the_working_size_but_never_more_than_the_largest_raster(kit):
    assert (STACK_GROW, MAX_RASTER) == (2, 512)
    for work_size, limit in ((16, 32), (48, 96), (128, 256), (255, 510), (256, 512), (257, 512), (384, 512), (512, 512)):
        assert kit.stack_limit(SketchOptions(work_size=work_size)) == limit == min(MAX_RASTER, STACK_GROW * work_size)
    assert kit.stack_limit(None) == min(MAX_RASTER, STACK_GROW * SketchOptions().work_size)
    # the yardstick of these tests: clearly fits, clearly does not, and silent in between
    alone = analyze(kit.body_picture(), BIG)  # 120 canvas pixels long, about 124 working pixels

    def as_long_as(length: int) -> tuple:
        return (60, 40, 140, 40 + length)

    assert kit.stack_fits(alone, kit.BODY_BOX, as_long_as(120), BIG) is True
    assert kit.stack_fits(alone, kit.BODY_BOX, as_long_as(205), BIG) is True
    assert kit.stack_fits(alone, kit.BODY_BOX, as_long_as(245), BIG) is None  # about 253 working pixels: too close to 256 to call
    assert kit.stack_fits(alone, kit.BODY_BOX, as_long_as(280), BIG) is False
    assert kit.stack_fits(alone, kit.BODY_BOX, as_long_as(600), BIG) is False


@pytest.mark.parametrize("case,work_size", WORN_CASES)
def test_A8_the_piece_keeps_its_size_while_it_wears_an_item(kit, case, work_size, coarser_words):
    options = SketchOptions(work_size=work_size)
    base = kit.body_picture()
    alone = analyze(base, options)
    layer, there = block_at(kit, **WORN[case])
    whole = kit.whole_box(kit.BODY_BOX, there)  # everything drawn, in canvas pixels
    result = stack(kit, base, [layer], options)

    # the base's box is as wide and as high as on its own (within 2), the raster keeps to the limit and its margin
    fits = kit.check_a8(result, alone, kit.BODY_BOX, whole, options)
    assert fits is True, "the test's own arithmetic: this stack fits the limit"
    assert max(result.width, result.height) <= min(MAX_RASTER, STACK_GROW * work_size)

    # the raster grew to hold the item: nothing was cut off or squeezed, body and item lie where they belong
    slack = 3.5 if layer.rotate_deg % 90 else 2.5
    assert_box(result.layer_boxes[0], kit.spread_box(result, whole, kit.BODY_BOX), slack=2.5, what="layer_boxes[0]")
    assert_box(result.layer_boxes[1], kit.spread_box(result, whole, there), slack=slack, what="layer_boxes[1]")
    assert len(of_layer(result, 1)) >= 1, "the item is not in the result"
    body = of_layer(result, 0)
    assert len(body) == 1 and result.base_ids == (body[0].id,) and kit.nearest(body[0].color) == "green"
    if layer.under or not overlap(there, kit.BODY_BOX):
        # nothing covers the body: it has the pixels it has on its own
        assert body[0].area_px == pytest.approx(alone.regions[0].area_px, rel=0.06)

    # no warning that the piece is read coarser
    assert not said_coarser(kit, result, coarser_words), f"A8: the stack fits, yet: {result.warnings}"
    # G12: the piece was not reduced any more than on its own, so the picture keeps its scale
    assert kit.check_stack_scale(result, kit.BODY_BOX) is not None, "the test's own arithmetic: the scale can be told"
    assert result.picture_scale == alone.picture_scale


@pytest.mark.parametrize("case,work_size", FAR_CASES)
def test_A8_an_item_far_outside_or_very_large_makes_the_stack_coarser_and_a_warning_says_so(kit, case, work_size):
    options = SketchOptions(work_size=work_size)
    base = kit.body_picture()
    alone = analyze(base, options)
    layer, there = block_at(kit, **TOO_FAR[case])
    whole = kit.whole_box(kit.BODY_BOX, there)
    result = stack(kit, base, [layer], options)

    # scaled down just enough: the longer side of the raster is within 6 pixels of the limit
    fits = kit.check_a8(result, alone, kit.BODY_BOX, whole, options)
    assert fits is False, "the test's own arithmetic: this stack does not fit the limit"
    limit = min(MAX_RASTER, STACK_GROW * work_size)
    assert limit - 6 <= max(result.width, result.height) <= limit

    # scaled down TOGETHER: body and item are both there, where they belong beside each other
    assert_box(result.layer_boxes[0], kit.spread_box(result, whole, kit.BODY_BOX), slack=2.5, what="layer_boxes[0]")
    assert_box(result.layer_boxes[1], kit.spread_box(result, whole, there), slack=2.5, what="layer_boxes[1]")
    assert len(of_layer(result, 1)) == 1 and len(of_layer(result, 0)) == 1
    assert result.base_ids == (of_layer(result, 0)[0].id,)
    # ... and the piece really is smaller than on its own
    box, own = result.layer_boxes[0], alone.silhouette_bbox
    assert box[3] - box[1] + 1 < own[3] - own[1] + 1 - 2

    # a warning says so: one that neither the piece alone has nor the same piece with an item worn close by
    told = kit.said_beyond(result, alone, worn_close(kit, work_size, layer.under))
    assert told, f"A8: no warning says that the piece is read coarser: {result.warnings}"
    # G12: the reduction is counted in the base picture's pixels
    kit.check_stack_scale(result, kit.BODY_BOX)


def test_A8_the_warning_is_given_only_when_the_stack_does_not_fit(kit, coarser_words):
    # the same piece and the same item, moved step by step from the piece's
    # side to far outside: silent while it fits, said once it does not
    assert coarser_words, "A8: no stack that does not fit is said to be read coarser"
    base = kit.body_picture()
    alone = analyze(base, BIG)
    verdicts = []
    for left in (145, 165, 185, 205, 330, 350, 365, 380):
        layer, there = block_at(kit, (left, 80, left + 40, 110))
        whole = kit.whole_box(kit.BODY_BOX, there)
        result = stack(kit, base, [layer], BIG)
        fits = kit.check_a8(result, alone, kit.BODY_BOX, whole, BIG)
        verdicts.append(fits)
        if fits is True:
            assert not said_coarser(kit, result, coarser_words), f"item at column {left}: {result.warnings}"
            assert not kit.said_beyond(result, alone, worn_close(kit, 128)), f"item at column {left}: {result.warnings}"
        else:
            assert kit.said_beyond(result, alone, worn_close(kit, 128)), f"item at column {left}: {result.warnings}"
    assert verdicts == [True] * 4 + [False] * 4, "the test's own arithmetic"


LARGE = {
    # (working size, where the body is drawn - None: the standard place, the item, does the stack fit?)
    # At these working sizes the limit is MAX_RASTER, not STACK_GROW times the working size.
    "384_beside_it": (384, None, dict(target=(150, 80, 180, 110)), True),
    "384_above_it": (384, None, dict(target=(85, 24, 115, 36)), True),
    "384_behind_it": (384, None, dict(target=(40, 80, 160, 120), under=True), True),
    "384_across_the_edge_of_the_canvas": (384, EDGE_BODY, dict(target=(192, 80, 212, 100)), True),
    "384_off_the_canvas": (384, EDGE_BODY, dict(target=(204, 80, 224, 100)), True),
    "384_further_out": (384, None, dict(target=(220, 80, 260, 110)), False),
    "384_above_and_away": (384, None, dict(target=(80, -50, 120, -20)), False),
    "512_beside_it": (512, None, dict(target=(160, 80, 200, 110)), False),
    "512_above_it": (512, None, dict(target=(80, 0, 120, 30)), False),
}


@pytest.mark.parametrize("case", sorted(LARGE))
def test_A8_at_a_large_working_size_the_limit_is_the_largest_raster(kit, case, coarser_words):
    work_size, body_box, placement, fits_wanted = LARGE[case]
    body_box = kit.BODY_BOX if body_box is None else body_box
    options = SketchOptions(work_size=work_size)
    assert kit.stack_limit(options) == MAX_RASTER < STACK_GROW * work_size
    base = kit.body_picture(box=body_box)
    alone = analyze(base, options)
    layer, there = block_at(kit, **placement)
    whole = kit.whole_box(body_box, there)
    result = stack(kit, base, [layer], options)
    assert max(result.width, result.height) <= MAX_RASTER
    fits = kit.check_a8(result, alone, body_box, whole, options)
    assert fits is fits_wanted, "the test's own arithmetic: which side of the limit this stack is on"
    assert_box(result.layer_boxes[0], kit.spread_box(result, whole, body_box), slack=2.5, what="layer_boxes[0]")
    assert_box(result.layer_boxes[1], kit.spread_box(result, whole, there), slack=2.5, what="layer_boxes[1]")
    if fits_wanted:
        assert not said_coarser(kit, result, coarser_words), f"A8: the stack fits, yet: {result.warnings}"
        assert not kit.said_beyond(result, alone, worn_close(kit, work_size)), f"A8: the stack fits, yet: {result.warnings}"
    else:
        # with a limit of STACK_GROW times the working size this stack would have fitted with room to spare
        assert kit.stack_need(alone, body_box, whole)[1] + 6 <= 0.9 * STACK_GROW * work_size, "the test's own arithmetic"
        assert MAX_RASTER - 6 <= max(result.width, result.height)
        others = (alone, worn_close(kit, work_size)) if work_size == 384 else (alone,)
        assert kit.said_beyond(result, *others), f"A8: no warning says that the piece is read coarser: {result.warnings}"


def test_A8_at_the_largest_working_size_a_stack_still_keeps_to_the_largest_raster(kit):
    # work_size = MAX_RASTER: the piece alone already takes the whole raster,
    # so nothing can grow - but nothing may break either
    options = SketchOptions(work_size=MAX_RASTER)
    layer, _there = block_at(kit, (90, 90, 110, 110))  # a button on the body
    result = stack(kit, kit.body_picture(), [layer], options)
    assert max(result.width, result.height) <= MAX_RASTER
    assert len(of_layer(result, 1)) == 1 and len(result.base_ids) == 1


def test_A8_there_is_always_a_background_margin_around_a_stack(kit):
    base = kit.body_picture()
    placements = [WORN[case] for case in sorted(WORN)] + [TOO_FAR[case] for case in sorted(TOO_FAR)]
    for work_size in (32, 96):
        options = SketchOptions(work_size=work_size)
        for placement in placements:
            layer, _there = block_at(kit, **placement)
            lab = analyze_layers(base, [layer], options).labels
            assert not lab[0, :].any() and not lab[-1, :].any(), f"drawing on the outermost row: {placement}"
            assert not lab[:, 0].any() and not lab[:, -1].any(), f"drawing on the outermost column: {placement}"
    # items on every side at once, near and far
    for targets in (
        [(150, 80, 190, 110), (10, 90, 50, 120), (80, 2, 120, 32), (85, 168, 125, 198)],
        [(350, 80, 390, 110), (-200, 80, -160, 110), (80, -180, 120, -150), (80, 340, 120, 370)],
    ):
        extras = [block_at(kit, target)[0] for target in targets]
        lab = stack(kit, base, extras, SketchOptions(work_size=96)).labels
        assert not lab[0, :].any() and not lab[-1, :].any() and not lab[:, 0].any() and not lab[:, -1].any()


def test_A8_several_items_at_once(kit, coarser_words):
    # a hat above, a sword held out and a cape behind: together they still fit
    base = kit.body_picture()
    alone = analyze(base, BIG)
    hat, hat_box = block_at(kit, (80, 12, 120, 38), kit.PURPLE)
    sword, sword_box = block_at(kit, (146, 70, 200, 82), kit.SKY)
    cape, cape_box = block_at(kit, (36, 70, 164, 150), kit.RED, under=True)
    whole = kit.whole_box(kit.BODY_BOX, hat_box, sword_box, cape_box)
    result = stack(kit, base, [hat, sword, cape], BIG)
    assert kit.check_a8(result, alone, kit.BODY_BOX, whole, BIG) is True, "the test's own arithmetic"
    assert {r.layer for r in result.regions} == {0, 1, 2, 3}
    for position, there in enumerate((hat_box, sword_box, cape_box), start=1):
        assert_box(result.layer_boxes[position], kit.spread_box(result, whole, there), slack=2.5, what=f"layer_boxes[{position}]")
    assert not said_coarser(kit, result, coarser_words) and not kit.said_beyond(result, alone, worn_close(kit, 128))
    assert result.picture_scale == alone.picture_scale

    # the same with the sword held far out: now everything is read coarser, together
    far_sword, far_box = block_at(kit, (346, 70, 400, 82), kit.SKY)
    whole = kit.whole_box(kit.BODY_BOX, hat_box, far_box, cape_box)
    coarse = stack(kit, base, [hat, far_sword, cape], BIG)
    assert kit.check_a8(coarse, alone, kit.BODY_BOX, whole, BIG) is False, "the test's own arithmetic"
    for position, there in enumerate((hat_box, far_box, cape_box), start=1):
        assert_box(coarse.layer_boxes[position], kit.spread_box(coarse, whole, there), slack=2.5, what=f"layer_boxes[{position}]")
    assert kit.said_beyond(coarse, alone, result), f"A8: no warning says that the piece is read coarser: {coarse.warnings}"


def test_A8_A1_A6_without_an_item_to_show_the_raster_does_not_grow(kit):
    base = kit.body_picture()
    alone = analyze(base, BIG)
    # no extras: the result of analyze, G1 as it stands (A1)
    bare = analyze_layers(base, [], BIG)
    assert (bare.width, bare.height) == (alone.width, alone.height) and max(bare.width, bare.height) <= BIG.work_size
    # a blank item, far out: the rest is built normally (A6) - the piece as it is on its own
    blank = SketchLayer(source=kit.canvas(60, 60), x=2.0, y=-1.0)
    result = stack(kit, base, [blank], BIG)
    assert kit.check_a8(result, alone, kit.BODY_BOX, kit.BODY_BOX, BIG) is True
    assert result.layer_boxes[1] is None and len(result.regions) == len(alone.regions)


# ---- A8 and A4: the regions of the piece keep their kinds and shares -----------------------------
DETAILED = {
    "three_part_piece": lambda kit: piece(kit),  # green body, yellow head, sky feet
    "outlined_figure": lambda kit: kit.outlined_figure(200),  # outlines, a wing, an eye with its ring
    "belly_patch": lambda kit: kit.outlined_figure(200, wing=False, eye=0.11),
    "face_with_eye": lambda kit: kit.face_with_eye(),
}
AROUND = ("beside", "above", "below", "behind")


def item_around(kit, base, spot: str):
    """An item for any crisp base drawing: a block beside, above or below what
    is drawn - a tenth of its size away - or a bar behind its middle that
    shows on both sides.  Returns the layer, the box it ends up in and the box
    of the base's drawing (canvas pixels)."""
    height, width = base.shape[:2]
    left, top, right, bottom = base_box = kit.drawn_box(base)
    unit = max(right - left, bottom - top)
    gap, long, short = round(0.1 * unit), 2 * round(0.12 * unit), 2 * round(0.08 * unit)
    mid_x, mid_y = (left + right) // 2, (top + bottom) // 2
    across = 2 * ((right - left + 2 * gap + 1) // 2)  # the bar behind: wider than the drawing, an even number of pixels
    target = {
        "beside": (right + gap, mid_y - short // 2, right + gap + long, mid_y + short // 2),
        "above": (mid_x - long // 2, top - gap - short, mid_x + long // 2, top - gap),
        "below": (mid_x - long // 2, bottom + gap, mid_x + long // 2, bottom + gap + short),
        "behind": (left - gap, mid_y - short // 2, left - gap + across, mid_y + short // 2),
    }[spot]
    # (the bar may be wider than the canvas, so it is drawn at half its size and put down twice as large)
    behind = spot == "behind"
    layer, there = block_at(kit, target, kit.PURPLE, canvas=(width, height), scale=2.0 if behind else 1.0, under=behind)
    return layer, there, base_box


@pytest.mark.parametrize("work_size", [128, 256])
@pytest.mark.parametrize("spot", AROUND)
@pytest.mark.parametrize("name", sorted(DETAILED))
def test_A8_A4_A10_the_regions_of_the_piece_keep_their_kinds_and_shares(kit, name, spot, work_size, coarser_words):
    options = SketchOptions(work_size=work_size)
    base = DETAILED[name](kit)
    alone = analyze(base, options)
    assert len(alone.regions) >= 2
    layer, there, base_box = item_around(kit, base, spot)
    whole = kit.whole_box(base_box, there)
    result = stack(kit, base, [layer], options)
    assert kit.check_a8(result, alone, base_box, whole, options) is True, "the test's own arithmetic: this stack fits"
    assert not said_coarser(kit, result, coarser_words), f"A8: the stack fits, yet: {result.warnings}"
    assert of_layer(result, 1), "the item is not in the result"
    compared = assert_regions_kept(kit, alone, result, base_box, there)
    if spot != "behind":
        assert compared == len(alone.regions)  # the item is a tenth of the drawing away: it comes near nothing
    # A10: and more than their kinds and shares - no item here covers anything of the piece, so every
    # one of its regions is in the stack pixel for pixel as on its own (see the tests of A10 below)
    assert kit.check_piece_kept(alone, result, base_box, [] if layer.under else [there], options) == len(alone.regions)
    # the picture of the piece is as fine as on its own
    assert result.picture_scale == alone.picture_scale


def test_A8_the_piece_is_read_as_finely_with_an_item_as_without(kit):
    # the point of the rule, in one picture: a piece with a small eye.  On its
    # own the eye is a region.  With a sword held out to the side the drawing
    # is nearly twice as long - held to the working size everything would be
    # read at about half the resolution; under A8 the eye is as large as before.
    options = SketchOptions(work_size=64)
    base = kit.body_picture()
    kit.put_rect(base, 60, 90, 72, 102, kit.WHITE)  # a white eye, 12 x 12 canvas pixels, inside the body
    alone = analyze(base, options)
    eye = [r for r in alone.regions if kit.nearest(r.color) == "white"]
    assert len(eye) == 1 and eye[0].kind is DETAIL
    sword, there = block_at(kit, (150, 90, 250, 100), kit.SKY)  # reaches 110 pixels beyond the body
    whole = kit.whole_box(kit.BODY_BOX, there)
    result = stack(kit, base, [sword], options)
    assert kit.check_a8(result, alone, kit.BODY_BOX, whole, options) is True, "the test's own arithmetic"
    assert max(result.width, result.height) > options.work_size  # the raster grew past the working size
    new_eye = result.region(result.base_ids[eye[0].id - 1])
    assert new_eye.layer == 0 and new_eye.kind is DETAIL and kit.nearest(new_eye.color) == "white"
    assert abs(new_eye.area_px - eye[0].area_px) <= 0.25 * eye[0].area_px + 2
    assert new_eye.bbox[2] - new_eye.bbox[0] == pytest.approx(eye[0].bbox[2] - eye[0].bbox[0], abs=1)


# ---- G12 in a stack: the reduction is counted in the base picture's pixels ------------------------
G12_STACKS = {
    # ``times``: the base is the standard body painted that many times larger; ``target``: where the item
    # ends up, in pixels of the standard 200 x 200 canvas; ``page``: how many times larger than the
    # canvas the item's own page is; ``scale``: the picture scale G12 asks for
    "piece_not_reduced_item_close": dict(times=1, work_size=128, target=(150, 80, 190, 110), scale=1),
    "piece_not_reduced_item_far": dict(times=1, work_size=128, target=(350, 80, 390, 110), scale=2),
    "piece_reduced_three_times_item_close": dict(times=3, work_size=128, target=(150, 80, 190, 110), scale=3),
    "piece_reduced_three_times_item_far": dict(times=3, work_size=128, target=(350, 80, 390, 110), scale=4),
    "small_working_size_item_close": dict(times=1, work_size=48, target=(150, 80, 190, 110), scale=3),
    "small_working_size_item_far": dict(times=1, work_size=48, target=(350, 80, 390, 110), scale=4),
    "item_drawn_four_times_as_large": dict(times=1, work_size=128, target=(150, 80, 190, 112), page=4.0, scale=1),
    "item_drawn_four_times_as_small": dict(times=1, work_size=128, target=(150, 80, 190, 112), page=0.25, scale=1),
}


@pytest.mark.parametrize("case", sorted(G12_STACKS))
def test_G12_in_a_stack_the_picture_scale_is_counted_in_the_base_pictures_pixels(kit, case):
    spec = G12_STACKS[case]
    times = spec["times"]
    options = SketchOptions(work_size=spec["work_size"])
    canvas = (200 * times, 200 * times)
    body_box = tuple(value * times for value in kit.BODY_BOX)
    base = kit.body_picture(size=(canvas[1], canvas[0]), box=body_box)
    layer, there = block_at(kit, tuple(value * times for value in spec["target"]), canvas=canvas, page=spec.get("page", 1.0))
    whole = kit.whole_box(body_box, there)
    alone = analyze(base, options)
    result = stack(kit, base, [layer], options)
    fits = kit.check_a8(result, alone, body_box, whole, options)
    assert fits is (not case.endswith("far")), "the test's own arithmetic: which side of the limit this stack is on"
    # the sum of G12, with k = pixels of the BASE picture per working pixel
    assert kit.check_stack_scale(result, body_box) == spec["scale"], "the test's own arithmetic: the case sits inside one band"
    assert result.picture_scale == spec["scale"]
    assert result.picture.shape == (result.height * spec["scale"], result.width * spec["scale"], 3)
    if fits:
        assert result.picture_scale == alone.picture_scale  # the piece keeps the scale it has on its own
    else:
        assert result.picture_scale > alone.picture_scale  # read coarser: more picture pixels per working pixel
    # A5: the picture shows both drawings, each in its own colours
    assert kit.same_colour(picture_in(result, kit.spread_box(result, whole, body_box)), kit.GREEN)
    assert kit.same_colour(picture_in(result, kit.spread_box(result, whole, there)), kit.RED)


# ---- revision 3.1, rule A9: paper between pictures stays paper ----------------------------------------
# Every picture is read on its own first, so what is drawing and what is paper
# is settled picture by picture and is not judged again for the stack.  Paper
# that only the pictures TOGETHER surround or nearly surround - the gap between
# a piece and the sword held beside it, the space between two items - stays
# paper however narrow its way out, while a picture's OWN nearly closed outline
# (G13) encloses exactly as it does on its own.
#
# ``kit.paper_between`` draws the pictures (a block with a "]" beside it, a cup
# with its lid, two items facing each other) and ``kit.check_paper_between``
# holds the rule against a result.  The warning about an opening treated as
# closed has no fixed wording: ``opening_words`` finds the module's words for
# it by comparison (a nearly closed outline says it, the same outline drawn
# closed does not).
@pytest.fixture(scope="module")
def opening_words(kit):
    return kit.opening_words(analyze, analyze_layers)


def said_opening(kit, result, opening_words) -> list:
    """The warnings of ``result`` that say an opening was treated as closed."""
    return [text for text in result.warnings if kit.plain_warning(text) in opening_words]


AROUND_PAPER = {
    # the scene of ``kit.paper_between``; the way out in canvas pixels (0 = the ring is closed,
    # negative = the arms reach into the piece); how the items are put down
    "a_bracket_2_short_of_the_piece": ("bracket", 2, {}),
    "a_bracket_6_short_of_the_piece": ("bracket", 6, {}),
    "a_bracket_10_short_of_the_piece": ("bracket", 10, {}),
    "a_bracket_that_touches_the_piece": ("bracket", 0, {}),
    "a_bracket_that_reaches_into_the_piece": ("bracket", -10, {}),
    "a_bracket_behind_the_piece": ("bracket", 6, {"under": True}),
    "a_bracket_behind_and_into_the_piece": ("bracket", -10, {"under": True}),
    "a_mirrored_bracket": ("bracket", 4, {"flip": True}),
    "a_bracket_on_papers_of_their_own": ("bracket", 6, {"base_paper": PALE_BLUE, "item_paper": (250, 240, 150)}),
    "a_lid_4_above_a_cup": ("lid", 4, {}),
    "a_lid_10_above_a_cup": ("lid", 10, {}),
    "a_lid_on_a_cup": ("lid", 0, {}),
    "a_lid_behind_a_cup": ("lid", 6, {"under": True}),
    "two_items_8_apart": ("two_items", 8, {}),
    "two_items_that_touch": ("two_items", 0, {}),
    "two_items_behind_the_piece": ("two_items", 4, {"under": True}),
}
AROUND_CASES = [(case, work_size) for case in sorted(AROUND_PAPER) for work_size in (64, 128)] + [
    (case, 256) for case in ("a_bracket_6_short_of_the_piece", "a_lid_on_a_cup", "two_items_8_apart")
]
_PIECE_ALONE: dict = {}


def piece_alone(scene, options):
    """The piece of a scene analysed on its own (worked out once per working size)."""
    key = (scene.kind, scene.papers[0], options.work_size)
    if key not in _PIECE_ALONE:
        _PIECE_ALONE[key] = analyze(scene.base, options)
    return _PIECE_ALONE[key]


@pytest.mark.parametrize("case,work_size", AROUND_CASES)
def test_A9_paper_that_only_the_pictures_together_surround_stays_paper(kit, case, work_size, opening_words):
    kind, gap, how = AROUND_PAPER[case]
    scene = kit.paper_between(kind, gap, **how)
    options = SketchOptions(work_size=work_size)
    # narrow enough that G13 would enclose it in ONE drawing: the way out is no
    # wider than 0.8 x gap_ratio of the area it leads out of
    assert gap <= 0.8 * options.gap_ratio * scene.inner
    result = stack(kit, scene.base, scene.layers, options)
    kit.check_paper_between(result, scene, piece_alone(scene, options), opening_words)


def test_A9_a_wide_gap_between_two_pictures_is_paper_too(kit, opening_words):
    # the plain case, which no reading of G13 would enclose: the same check must pass it
    for kind, gap in (("bracket", 45), ("lid", 40)):
        scene = kit.paper_between(kind, gap)
        assert gap >= 3 * BIG.gap_ratio * 50
        result = stack(kit, scene.base, scene.layers)
        kit.check_paper_between(result, scene, piece_alone(scene, BIG), opening_words)


def drawn_as_one(scene) -> np.ndarray:
    """The pictures of a scene drawn into ONE picture, the items on top."""
    page = scene.base.copy()
    for item in scene.pages:
        ink = (item != np.asarray(scene.papers[1], dtype=np.uint8)).any(axis=2)
        page[ink] = item[ink]
    return page


@pytest.mark.parametrize("kind,gap", [("bracket", 6), ("bracket", 0), ("lid", 4), ("lid", 0), ("two_items", 6), ("two_items", 0)])
def test_A9_each_picture_of_these_scenes_is_wide_open_on_its_own(kit, kind, gap, opening_words):
    # the yardstick of the tests above: no picture encloses any paper by itself
    # (one region, of its ink and no larger than its ink; nothing said about an
    # opening) - so whatever shows between the pictures of a stack can only
    # come from judging them together
    scene = kit.paper_between(kind, gap)
    for picture in (scene.base, *scene.pages):
        own = analyze(picture, BIG)
        kit.check_guarantees(own, BIG)
        assert len(own.regions) == 1 and kit.color_distance(own.regions[0].color, kit.WHITE) > 100
        left, top, right, bottom = kit.drawn_box(picture)
        inked = kit.drawn_facts(picture)[0] / ((right - left) * (bottom - top))  # the share of its box that is ink
        assert kit.fill_ratio(own) == pytest.approx(inked, abs=0.06), "a hollow that is open over its whole side is background"
        assert not said_opening(kit, own, opening_words)
    if gap == 0:
        # ... while the same shapes in ONE drawing form a closed ring, and the
        # white inside a closed ring is a region, not a hole (G10)
        one = drawn_as_one(scene)
        together = analyze(one, BIG)
        kit.check_guarantees(together, BIG)
        middle = ((scene.between[0] + scene.between[2]) / 2, (scene.between[1] + scene.between[3]) / 2)
        inside = kit.label_at(together, kit.drawn_box(one), middle)
        assert inside != 0 and kit.color_distance(together.region(inside).color, kit.WHITE) < 40


A9_OPTIONS = {
    # with these options one drawing would close even wider ways out; the scenes are chosen so that
    # each picture still stays wide open on its own (its hollow opens 1.5 times as wide as it is deep)
    "gaps_close_easily": (SketchOptions(work_size=128, gap_ratio=0.4, close_gaps_px=6), (("bracket", 16), ("bracket", 5), ("two_items", 8))),
    "no_gap_closing": (SketchOptions(work_size=96, gap_ratio=0, close_gaps_px=0), (("bracket", 6), ("lid", 0), ("two_items", 0))),
    "no_picture": (SketchOptions(work_size=64, keep_picture=False), (("bracket", 6), ("lid", 10), ("two_items", 8))),
    "defaults": (None, (("bracket", 6), ("lid", 4), ("two_items", 8))),
}


@pytest.mark.parametrize("name", sorted(A9_OPTIONS))
def test_A9_holds_with_any_options(kit, name, opening_words):
    options, scenes = A9_OPTIONS[name]
    for kind, gap in scenes:
        scene = kit.paper_between(kind, gap)
        alone = analyze(scene.base, options)
        result = analyze_layers(scene.base, scene.layers, options)
        kit.check_guarantees(result, options, extras=scene.layers)
        kit.check_paper_between(result, scene, alone, opening_words)


BESIDE = {
    # a block six canvas pixels away from the body (columns 60..140, rows 40..160), and a spot in the gap
    "on_the_right": ((146, 70, 176, 130), (143, 100)),
    "on_the_left": ((24, 70, 54, 130), (57, 100)),
    "above": ((80, 4, 120, 34), (100, 37)),
    "below": ((80, 166, 120, 196), (100, 163)),
}


@pytest.mark.parametrize("side", sorted(BESIDE))
def test_A9_the_box_of_an_item_beside_the_piece_is_the_box_of_its_own_drawing(kit, side):
    target, in_the_gap = BESIDE[side]
    for work_size, under in ((48, False), (128, False), (128, True), (256, False)):
        options = SketchOptions(work_size=work_size)
        layer, there = block_at(kit, target, under=under)
        result = stack(kit, kit.body_picture(), [layer], options)
        kit.check_regions_in_their_boxes(result)
        found = result.layer_boxes[1]
        assert found is not None
        a, b = kit.stack_spot(result, kit.BODY_BOX, there[0], there[1])
        c, d = kit.stack_spot(result, kit.BODY_BOX, there[2], there[3])
        wide, high = found[2] - found[0] + 1, found[3] - found[1] + 1
        assert abs(wide - (c - a)) <= 2 and abs(high - (d - b)) <= 2, (
            f"A9: the item draws {c - a:.1f} x {d - b:.1f} working pixels, its box {found} is {wide} x {high} (work_size {work_size})"
        )
        assert_box(found, (a, b, c, d), slack=2.5, what="layer_boxes[1]")
        # the item's region is the item - no more than it draws on its own
        (item,) = of_layer(result, 1)
        least, most = kit.drawn_in_stack(result, kit.BODY_BOX, *kit.drawn_facts(layer.source))
        assert least <= item.area_px <= most, f"A9: the item draws {least:.0f} to {most:.0f} pixels there, its region has {item.area_px}"
        # and the gap between the two is still paper: the boxes do not meet
        per_pixel = kit.stack_scale(result, kit.BODY_BOX)
        if 6 * per_pixel >= 4:
            assert kit.layer_at(result, kit.BODY_BOX, *in_the_gap) is None
            base = result.layer_boxes[0]
            apart = max(found[0] - base[2], base[0] - found[2], found[1] - base[3], base[1] - found[3]) - 1
            assert apart >= 6 * per_pixel - 2.5, f"A9: the boxes {base} and {found} are {apart} pixels apart, the drawings {6 * per_pixel:.1f}"


HOLES = {
    # what a rubber takes out of the body (columns 60..140, rows 40..160): the boxes it draws
    "a_hole_in_the_middle": [(85, 80, 115, 120)],
    "a_hole_with_a_narrow_way_out": [(85, 80, 115, 120), (115, 98, 140, 102)],
    "two_holes": [(70, 55, 100, 85), (95, 110, 130, 145)],
}


@pytest.mark.parametrize("case", sorted(HOLES))
def test_A9_a_hole_rubbed_into_the_piece_stays_paper(kit, case, opening_words):
    # "no rubber has removed it": what a rubber takes away is paper and stays
    # paper - also in the middle of the piece, where ONE drawing would count a
    # white patch as a region (G10) or close its narrow way out (G13).  What is
    # drawing was settled before the stack is read, and is not judged again.
    rubbed = kit.canvas(200, 200)
    for left, top, right, bottom in HOLES[case]:
        kit.put_rect(rubbed, top, left, bottom, right, kit.BLACK)
    gone = (rubbed != 255).any(axis=2)
    body = np.zeros((200, 200), dtype=bool)
    body[40:160, 60:140] = True
    for options in (MID, BIG):
        result = stack(kit, kit.body_picture(), [SketchLayer(source=rubbed, erase=True)], options)
        for left, top, right, bottom in HOLES[case]:
            middle = ((left + right) / 2, (top + bottom) / 2)
            assert kit.layer_at(result, kit.BODY_BOX, *middle) is None, f"A9: the rubbed-out spot {middle} is part of the model again"
            assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, *middle), kit.WHITE)
        assert [(r.layer, kit.nearest(r.color)) for r in result.regions] == [(0, "green")], (
            f"A9: after rubbing, the regions are {[(r.id, r.layer, r.color, r.area_px) for r in result.regions]}"
        )
        least, most = kit.drawn_in_stack(result, kit.BODY_BOX, *kit.drawn_facts(body & ~gone))
        assert least <= result.silhouette_area_px <= most, (
            f"A9: {int((body & ~gone).sum())} canvas pixels of the body are left - {least:.0f} to {most:.0f} working pixels - "
            f"yet the stack has {result.silhouette_area_px} drawn pixels"
        )
        assert not said_opening(kit, result, opening_words), result.warnings
        kit.check_regions_in_their_boxes(result)


# ---- A9 and G13: a picture's OWN nearly closed outline encloses as it does on its own ----------------
OWN_ITEMS = ["in_a_corner", "in_front_of_the_opening", "behind_and_across_the_opening"]


@pytest.mark.parametrize("where", OWN_ITEMS)
@pytest.mark.parametrize("shape", sorted(OUTLINES))
def test_A9_G13_the_pieces_own_nearly_closed_outline_still_encloses_in_a_stack(kit, shape, where):
    nearly, facts = getattr(kit, OUTLINES[shape])(0.1)
    closed, _ = getattr(kit, OUTLINES[shape])(0)
    side = nearly.shape[0]
    box = kit.drawn_box(nearly)
    x, y = (int(v) for v in facts.opening)
    target, how = {
        "in_a_corner": ((side - 50, side - 16, side - 20, side - 2), {}),
        "in_front_of_the_opening": ((x + 8, y - 20, x + 28, y + 20), {}),  # four pixels from the outline
        "behind_and_across_the_opening": ((x - 30, y - 15, x + 30, y + 15), {"under": True}),
    }[where]
    layer, _there = block_at(kit, target, canvas=(side, side), **how)

    alone = analyze(nearly, BIG)
    assert_enclosed(kit, alone, nearly, facts)  # on its own: G13
    own_inside = inside_of(kit, alone, nearly, facts)

    result = stack(kit, nearly, [layer])
    inner = kit.region_at(result, box, *facts.centre)
    assert inner is not None, "A9 / G13: in the stack the inside of the piece's own nearly closed outline is background"
    assert inner.layer == 0 and kit.color_distance(inner.color, kit.WHITE) < 40
    assert result.base_ids[own_inside.id - 1] == inner.id  # A4: it is the successor of the inside read alone
    assert inner.area_px == pytest.approx(own_inside.area_px, rel=0.05)
    assert kit.same_colour(kit.picture_at(result, box, *facts.centre), kit.WHITE)  # no ink is added
    assert of_layer(result, 1), "the item is not shown"
    kit.check_regions_in_their_boxes(result)
    # the warning comes along: it is what this stack says and the same stack with the outline closed does not
    twin = stack(kit, closed, [layer])
    assert kit.said_beyond(result, twin), f"G13 / A9: the piece's own opening was treated as closed, yet no warning says so: {result.warnings}"


OWN_PLACES = {
    "beside_the_piece": {"x": 0.9},
    "its_opening_towards_the_piece": {"x": 0.9, "flip": True},
    "on_the_piece": {},
    "behind_and_beside_the_piece": {"x": 0.9, "under": True},
}


@pytest.mark.parametrize("place", sorted(OWN_PLACES))
@pytest.mark.parametrize("shape", sorted(OUTLINES))
def test_A9_G13_an_item_that_is_a_nearly_closed_outline_keeps_its_inside(kit, shape, place):
    nearly, facts = getattr(kit, OUTLINES[shape])(0.1)
    closed, _ = getattr(kit, OUTLINES[shape])(0)
    frame = (nearly.shape[1], nearly.shape[0])
    how = {"scale": 0.4, **OWN_PLACES[place]}  # the outline about 60 canvas pixels across
    layer = SketchLayer(source=nearly, **how)
    result = stack(kit, kit.body_picture(), [layer])
    x, y = kit.placed(facts.centre, frame, CANVAS, layer)
    inner = kit.region_at(result, kit.BODY_BOX, x, y)
    assert inner is not None, "A9 / G13: the inside of the item's own nearly closed outline is background"
    assert inner.layer == 1, "A9 / G13: the inside of the item's own outline is not the item's"
    assert kit.color_distance(inner.color, kit.WHITE) < 40
    assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, x, y), kit.WHITE)
    kit.check_regions_in_their_boxes(result)
    # the same item with its outline closed: the inside is as large (G10), nothing more is drawing,
    # and only the nearly closed one is reported
    twin = stack(kit, kit.body_picture(), [SketchLayer(source=closed, **how)])
    closed_inner = kit.region_at(twin, kit.BODY_BOX, x, y)
    assert closed_inner is not None and closed_inner.layer == 1
    assert inner.area_px == pytest.approx(closed_inner.area_px, rel=0.08)
    assert kit.layer_area(result, 1) <= kit.layer_area(twin, 1) + 2, "G13: no ink is added - an opening is never more drawing than the closed outline"
    assert kit.said_beyond(result, twin), f"G13 / A9: the item's own opening was treated as closed, yet no warning says so: {result.warnings}"


def test_A9_the_pieces_own_ring_encloses_while_the_paper_beside_it_stays_paper(kit, opening_words):
    # a nearly closed ring (its opening on the right) and, to its right, a "]"
    # whose arms stop about six pixels short of the ring: read as ONE drawing
    # the ring's inside AND the paper between ring and bracket would be
    # enclosed; in a stack only the ring's own inside is
    nearly, facts = kit.ring_with_gap(0.1)  # 160 across on a 200 x 200 page
    closed, _ = kit.ring_with_gap(0)
    box = kit.drawn_box(nearly)
    page = kit.bracket_picture((61, 40, 139, 160), 15, "left")
    layer = SketchLayer(source=page, x=1.055)
    there = kit.placed_box(kit.drawn_box(page), CANVAS, CANVAS, layer)
    assert max(abs(a - b) for a, b in zip(there, (172, 40, 250, 160))) < 1e-6, "the test's own arithmetic"
    alone = analyze(nearly, BIG)
    assert said_opening(kit, alone, opening_words), "G13: the ring's own opening is not reported"

    result = stack(kit, nearly, [layer])
    inner = kit.region_at(result, box, *facts.centre)
    assert inner is not None and inner.layer == 0, "A9 / G13: the inside of the piece's own ring is no longer a region of the piece"
    assert sorted((r.layer, kit.nearest(r.color)) for r in result.regions) == [(0, "black"), (0, "white"), (1, "red")]
    left, top = kit.stack_spot(result, box, 186, 62)  # paper: right of the ring's curve, inside the bracket
    right, bottom = kit.stack_spot(result, box, 232, 138)
    between = result.labels[int(math.ceil(top)) : int(bottom), int(math.ceil(left)) : int(right)]
    assert between.size >= 400 and not between.any(), "A9: the paper between the ring and the bracket became part of the model"
    kit.check_regions_in_their_boxes(result)
    assert kit.layer_area(result, 0) == pytest.approx(alone.silhouette_area_px, rel=0.03)
    least, most = kit.drawn_in_stack(result, box, *kit.drawn_facts(page))
    assert least <= kit.layer_area(result, 1) <= most
    # the ring's opening is reported, as on its own - and with the ring closed nothing is
    twin = stack(kit, closed, [layer])
    assert not said_opening(kit, twin, opening_words), f"A9: nothing has an opening here, yet: {twin.warnings}"
    assert kit.said_beyond(result, twin), "G13 / A9: the ring's own opening is not reported in the stack"
    twin_between = twin.labels[int(math.ceil(top)) : int(bottom), int(math.ceil(left)) : int(right)]
    assert not twin_between.any()


def test_A9_the_opening_warning_appears_only_when_a_picture_on_its_own_gives_it(kit, opening_words):
    assert opening_words, "G13: this module never says that an opening was treated as closed"
    nearly, _ = kit.ring_with_gap(0.1)
    closed, _ = kit.ring_with_gap(0)
    wide_open, _ = kit.ring_with_gap(0.9)
    body = kit.body_picture()
    corner, _there = block_at(kit, (150, 184, 180, 198))
    beside = {"scale": 0.4, "x": 0.9}
    stacks = {
        "a nearly closed ring with a block": (nearly, [corner]),
        "a closed ring with a block": (closed, [corner]),
        "a wide open ring with a block": (wide_open, [corner]),
        "the body with a nearly closed ring beside it": (body, [SketchLayer(source=nearly, **beside)]),
        "the body with a closed ring beside it": (body, [SketchLayer(source=closed, **beside)]),
        "the body with a wide open ring facing it": (body, [SketchLayer(source=wide_open, flip=True, **beside)]),
        "the body with a block": (body, [block_at(kit, (146, 70, 176, 130))[0]]),
        "the body between a closed and a nearly closed ring": (
            body,
            [SketchLayer(source=closed, scale=0.4, x=0.1), SketchLayer(source=nearly, **beside)],
        ),
    }
    for kind, gap in (("bracket", 6), ("bracket", 0), ("lid", 4), ("two_items", 8)):
        scene = kit.paper_between(kind, gap)
        stacks[f"{kind} {gap}"] = (scene.base, scene.layers)
    told = {}
    for name, (base, extras) in stacks.items():
        on_its_own = any(said_opening(kit, analyze(picture, BIG), opening_words) for picture in (base, *(extra.source for extra in extras)))
        result = stack(kit, base, extras)
        said = said_opening(kit, result, opening_words)
        assert bool(said) is on_its_own, (
            f"A9: {name}: a picture on its own {'gives' if on_its_own else 'does not give'} the warning about a closed opening, "
            f"the stack says {list(result.warnings)}"
        )
        told[name] = on_its_own
    assert sum(told.values()) == 3 and len(told) == 12, told  # the test's own cases: three with an opening of their own


# ---- revision 3.1, rule A10: the piece keeps its regions ------------------------------------------------
# An item must not change how the piece itself is read: a cape behind a piece
# must not make the piece's eyes disappear or turn a solid shape into an
# outline.  While the stack fits the limit of A8 at the piece's own resolution,
# every region of the piece read alone of which no pixel is covered or rubbed
# out is in the stack with exactly the same pixels (moved by the raster's
# offset), the same colour and the same kind - its smallest size (G5) and its
# kind (G7) are judged within the piece alone.
#
# ``kit.check_piece_kept`` holds a stack against the piece read alone.  Which
# regions an item on top or a rubber may touch is worked out from where the
# test puts it, with two working pixels to spare; those regions are left to A4.
PIECES = {**DETAILED, "small_parts": lambda kit: kit.small_parts_piece()[0]}  # (body, arm, eye and button)
WORN_HOW = ("a_large_cape_behind", "a_bar_behind", "beside", "above", "below", "on_it", "rubbed")
_READ_ALONE: dict = {}


def read_alone(kit, name: str, work_size: int):
    """A piece of PIECES analysed on its own (worked out once per working size)."""
    if (name, work_size) not in _READ_ALONE:
        _READ_ALONE[(name, work_size)] = analyze(PIECES[name](kit), SketchOptions(work_size=work_size))
    return _READ_ALONE[(name, work_size)]


def worn(kit, base, how: str):
    """What a crisp piece wears in the tests of A10: a large cape behind it
    (larger than the piece, sticking out all round), a bar behind its middle,
    a block beside, above or below it, a block on it, or a rubber on it.
    Returns the layers, the box of the piece's drawing, the boxes of what the
    extras draw and the boxes of what lies ABOVE the piece (canvas pixels)."""
    if how == "a_large_cape_behind":
        layer, there, base_box = kit.cape_behind(base)
        return [layer], base_box, [there], []
    if how in ("on_it", "rubbed"):
        height, width = base.shape[:2]
        left, top, right, bottom = base_box = kit.drawn_box(base)
        half = round(0.06 * max(right - left, bottom - top))
        x, y = (left + right) // 2, top + round(0.75 * (bottom - top))  # on its lower half
        layer, there = block_at(kit, (x - half, y - half, x + half, y + half), kit.PURPLE, canvas=(width, height), erase=how == "rubbed")
        return [layer], base_box, ([] if how == "rubbed" else [there]), [there]
    layer, there, base_box = item_around(kit, base, "behind" if how == "a_bar_behind" else how)
    return [layer], base_box, [there], ([] if layer.under else [there])


# (the four detailed pieces with a bar behind them and a block beside, above and below them are held to
# A10 where those stacks are already read: in the test of A8 and A4 above, at working sizes 128 and 256)
A10_CASES = (
    [("small_parts", how, 128) for how in WORN_HOW]
    + [(name, how, 128) for name in sorted(DETAILED) for how in ("a_large_cape_behind", "on_it", "rubbed")]
    + [(name, "a_large_cape_behind", 64) for name in sorted(PIECES)]
    + [(name, "a_large_cape_behind", 256) for name in ("outlined_figure", "small_parts")]
)


@pytest.mark.parametrize("name, how, work_size", A10_CASES)
def test_A10_the_piece_keeps_its_regions_whatever_it_wears(kit, name, how, work_size, coarser_words):
    options = SketchOptions(work_size=work_size)
    base = PIECES[name](kit)
    alone = read_alone(kit, name, work_size)
    assert len(alone.regions) >= 2
    layers, base_box, boxes, above = worn(kit, base, how)
    whole = kit.whole_box(base_box, *boxes)
    assert kit.stack_fits(alone, base_box, whole, options) is True, "the test's own arithmetic: this stack fits"
    result = stack(kit, base, layers, options)
    assert not said_coarser(kit, result, coarser_words), f"A8: the stack fits, yet: {result.warnings}"
    held = kit.check_piece_kept(alone, result, base_box, above, options)
    if how in ("on_it", "rubbed"):
        # the block lies on the largest part of the piece and takes a corner of it at most:
        # that part is left to A4 - it keeps a successor - and every other region is held
        assert 1 <= held < len(alone.regions), f"the test's own arithmetic: {held} of {len(alone.regions)} regions are clear of the block"
        assert None not in result.base_ids, f"A4: a region of the piece lost its successor: {result.base_ids}"
    else:
        assert held == len(alone.regions)
        assert of_layer(result, 1), "the item is not in the result"


@pytest.mark.parametrize("work_size, mark", [(64, 8), (128, 6), (256, 5)])
def test_A10_the_small_parts_of_a_piece_are_still_there_in_front_of_a_large_cape(kit, work_size, mark):
    # The case that prompted the rule.  A slim piece with an eye and a button
    # that are just large enough to be regions of the piece - and a LARGE cape
    # behind it.  Counted against the whole stack (G5 before A10) eye and
    # button are too small and would be merged away; and the slim body and the
    # arm - coloured strokes that are solid shapes on their own - now have the
    # cape along their whole edge, which in ONE drawing makes a stroke an
    # outline (G7).  A10: the piece is read as on its own.
    options = SketchOptions(work_size=work_size)
    base, facts = kit.small_parts_piece(mark)
    alone = analyze(base, options)
    part_of = {name: alone.region(kit.label_at(alone, facts.box, spot)) for name, spot in facts.spots.items()}
    assert len(alone.regions) == 4 and len({r.id for r in part_of.values()}) == 4, (
        f"G5: body, arm, eye and button are four regions of the piece; found {[(r.id, r.color, r.area_px) for r in alone.regions]}"
    )
    cape, there, base_box = kit.cape_behind(base)
    assert base_box == facts.box and all(there[k] < base_box[k] for k in (0, 1)) and all(there[k] > base_box[k] for k in (2, 3))
    assert kit.stack_fits(alone, base_box, kit.whole_box(base_box, there), options) is True, "the test's own arithmetic: this stack fits"
    result = stack(kit, base, [cape], options)
    assert of_layer(result, 1) and result.regions[0].layer == 1, "the cape is the largest region of the stack (G3)"

    alone_floor = max(4.0, options.min_region_fraction * alone.silhouette_area_px)
    stack_floor = max(4.0, options.min_region_fraction * result.silhouette_area_px)
    for name in ("eye", "button"):
        old = part_of[name]
        assert alone_floor <= old.area_px < stack_floor, (
            f"the test's own arithmetic: the {name} has {old.area_px} px, G5 allows {alone_floor:.1f} for the piece "
            f"alone and {stack_floor:.1f} counted against the whole stack"
        )
        assert old.kind is DETAIL
        new_id = result.base_ids[old.id - 1]
        assert new_id is not None, f"A10: the {name} of the piece ({old.area_px} px) disappeared when the cape was put behind it"
        new = result.region(new_id)
        assert (new.layer, new.kind, new.area_px) == (0, DETAIL, old.area_px), (
            f"A10: on its own the {name} is a detail of {old.area_px} px; in front of the cape it is {new.kind.value}, {new.area_px} px"
        )
        assert kit.region_at(result, base_box, *facts.spots[name]).id == new_id
    for name in ("body", "arm"):
        old = part_of[name]
        assert old.kind is FILL, f"G7: on its own the {name} is a solid shape, not {old.kind.value}"
        new_id = result.base_ids[old.id - 1]
        assert new_id is not None
        new = result.region(new_id)
        assert new.kind is FILL, (
            f"A10 / G7: the {name} of the piece is a solid shape on its own and {new.kind.value} now that the cape lies along its edge"
        )
    assert kit.check_piece_kept(alone, result, base_box, options=options) == 4
    # ids and their order are those of the stack (G3); base_ids says which is which
    assert sorted(result.base_ids) == sorted(r.id for r in of_layer(result, 0)) and 1 not in result.base_ids


def test_A10_a_coloured_stroke_is_not_made_an_outline_by_the_cape_behind_it(kit):
    bar, cloth = (50, 94, 150, 106), (20, 40, 180, 160)  # an orange stroke of 100 x 12 and a large purple shape
    # drawn in ONE picture, the stroke lies across a solid shape: an outline (G7) ...
    one = kit.item_picture(cloth, kit.PURPLE)
    kit.put_rect(one, bar[1], bar[0], bar[3], bar[2], kit.ORANGE)
    as_one = analyze(one, BIG)
    assert as_one.region(kit.label_at(as_one, cloth, (100, 100))).kind is OUTLINE, "G7: a coloured stroke across a shape"
    # ... as the PIECE, with the shape as a cape behind it, it is the solid shape it is on its own
    base = kit.item_picture(bar, kit.ORANGE)
    for options in (MID, BIG):
        alone = analyze(base, options)
        assert [r.kind for r in alone.regions] == [FILL]
        cape, there = block_at(kit, cloth, kit.PURPLE, under=True)
        assert kit.stack_fits(alone, bar, kit.whole_box(bar, there), options) is True, "the test's own arithmetic: this stack fits"
        result = stack(kit, base, [cape], options)
        stroke = result.region(result.base_ids[0])
        assert stroke.kind is FILL, f"A10 / G7: the piece, a solid shape on its own, is {stroke.kind.value} in front of its cape"
        assert kit.check_piece_kept(alone, result, bar, options=options) == 1
        assert [r.layer for r in result.regions] == [1, 0]


def test_A10_the_fifteen_per_cent_of_G7_are_counted_within_the_piece_alone(kit):
    # a patch inside the body that covers a fifth of the piece is a region in
    # its own right (FILL: not under 15 % of the drawing).  Behind the piece a
    # large cape: of the whole stack the patch is well under 15 % - in ONE
    # drawing a detail.  A10: its kind is judged within the piece alone.
    base = kit.body_picture()  # 80 x 120
    kit.put_rect(base, 60, 80, 108, 120, kit.SKY)  # 40 x 48: 20 % of the piece, inside the body
    kit.put_rect(base, 130, 94, 142, 106, kit.YELLOW)  # 12 x 12: 1.5 %, a button
    for options in (MID, BIG):
        alone = analyze(base, options)
        patch = alone.region(kit.label_at(alone, kit.BODY_BOX, (100, 84)))
        button = alone.region(kit.label_at(alone, kit.BODY_BOX, (100, 136)))
        assert len(alone.regions) == 3 and patch.id != button.id
        assert patch.inside is not None and 0.17 < patch.area_px / alone.silhouette_area_px < 0.23
        assert (patch.kind, button.kind) == (FILL, DETAIL), "G7 for the piece alone"
        cape, there, base_box = kit.cape_behind(base, grow=0.25)
        assert kit.stack_fits(alone, base_box, kit.whole_box(base_box, there), options) is True, "the test's own arithmetic: this stack fits"
        result = stack(kit, base, [cape], options)
        new_patch, new_button = (result.region(result.base_ids[r.id - 1]) for r in (patch, button))
        assert new_patch.area_px < 0.12 * result.silhouette_area_px, "the test's own arithmetic: of the stack the patch is under 15 %"
        assert new_patch.kind is FILL, f"A10 / G7: the patch covers a fifth of the piece, yet in front of the cape it is {new_patch.kind.value}"
        assert new_button.kind is DETAIL
        assert kit.check_piece_kept(alone, result, base_box, options=options) == 3


CROWDS = {
    # dots on the piece (columns, rows), dots on the item, where the item goes.  A block with its dots
    # is 1 + columns x rows regions; together piece and item always have more than MAX_REGIONS
    "many_on_the_piece_and_many_on_the_item_beside_it": ((4, 5), (4, 5), "beside"),
    "a_crowded_piece_and_a_few_on_the_item": ((5, 6), (2, 3), "beside"),
    "many_on_the_piece_and_many_on_the_cape_behind_it": ((4, 5), (3, 6), "behind"),
    "a_crowded_piece_in_front_of_a_dotted_cape": ((5, 6), (3, 6), "behind"),
}
CROWD_PIECE, CROWD_ITEM, CROWD_CAPE = (20, 30, 100, 170), (110, 30, 190, 170), (4, 10, 196, 190)


@pytest.mark.parametrize("case", sorted(CROWDS))
def test_A10_G6_regions_of_items_are_given_up_before_regions_of_the_piece(kit, case):
    piece_dots, item_dots, where = CROWDS[case]
    base = kit.dotted_block(CROWD_PIECE, *piece_dots)
    alone = analyze(base, BIG)
    assert len(alone.regions) == 1 + piece_dots[0] * piece_dots[1] <= MAX_REGIONS, f"the test's own piece: {len(alone.regions)} regions"
    if where == "beside":
        page = kit.dotted_block(CROWD_ITEM, *item_dots, color=kit.RED, dot_color=kit.SKY)
        layer, there, above = SketchLayer(source=page), CROWD_ITEM, [CROWD_ITEM]
    else:  # a cape behind the piece and larger than it, with its dots where they show: to the right of the piece
        left, top, right, bottom = CROWD_CAPE
        page = kit.dotted_block((104, top, right, bottom), *item_dots, dot=14, color=kit.RED, dot_color=kit.SKY)
        kit.put_rect(page, top, left, bottom, 104, kit.RED)
        layer, there, above = SketchLayer(source=page, under=True), CROWD_CAPE, []
    on_its_own = analyze(page, BIG)
    assert len(on_its_own.regions) == 1 + item_dots[0] * item_dots[1], f"the test's own item: {len(on_its_own.regions)} regions"
    assert len(alone.regions) + len(on_its_own.regions) > MAX_REGIONS
    assert kit.stack_fits(alone, CROWD_PIECE, kit.whole_box(CROWD_PIECE, there), BIG) is True, "the test's own arithmetic: this stack fits"

    result = stack(kit, base, [layer])
    assert len(result.regions) <= MAX_REGIONS  # G6
    kept = len(of_layer(result, 0))
    assert kept == len(alone.regions), (
        f"A10 / G6: the piece has {len(alone.regions)} regions on its own and {kept} in the stack, "
        f"while the item kept {len(of_layer(result, 1))}"
    )
    assert kit.check_piece_kept(alone, result, CROWD_PIECE, above, BIG) == len(alone.regions)
    assert of_layer(result, 1), "the item gave up ALL its regions although there is room for some"
    assert kit.layer_at(result, CROWD_PIECE, there[2] - 3, there[3] - 3) == 1, "the item is not shown where it lies"


# ---- A9: a rubber is read like any other picture ------------------------------------------------------
# "It rubs wherever its picture has drawing, and that includes the paper its own
# outline encloses - on white paper and on a see-through sheet alike."  So a
# rubber that is a closed ring takes out the whole disc: the stroke and what
# the stroke encloses.
RINGS = {
    # the middle of a ring 60 canvas pixels across, stroke 6, on the standard body (columns 60..140, rows 40..160)
    "in_the_middle_of_the_piece": (100, 100),
    "across_the_edge_of_the_piece": (134, 100),
    "across_a_corner_of_the_piece": (130, 150),
}
SHEETS = {
    "on_white_paper": None,
    "on_a_see_through_sheet": (0, 0, 0),
    "on_a_see_through_sheet_with_white_under_it": (255, 255, 255),
}
RING_OUTER, RING_LINE = 30, 6


def ring_page(kit, centre, gap: int = 0) -> np.ndarray:
    """A black ring on a white 200 x 200 page, RING_OUTER in radius with a
    stroke of RING_LINE, with an opening ``gap`` pixels wide in its right side."""
    page = kit.canvas(200, 200)
    kit.put_disc(page, centre[1], centre[0], RING_OUTER, kit.BLACK)
    kit.put_disc(page, centre[1], centre[0], RING_OUTER - RING_LINE, kit.WHITE)
    if gap:
        kit.put_rect(page, centre[1] - gap // 2, centre[0], centre[1] - gap // 2 + gap, 200, kit.WHITE)
    return page


def on_sheet(kit, page, sheet: str):
    return page if SHEETS[sheet] is None else kit.see_through(page, behind=SHEETS[sheet])


def disc_of(centre) -> np.ndarray:
    rows, cols = np.ogrid[:200, :200]
    return (rows - centre[1]) ** 2 + (cols - centre[0]) ** 2 <= RING_OUTER**2


def assert_disc_rubbed_out(kit, result, centre) -> None:
    """The whole disc of a ring rubber at ``centre`` is gone from the standard
    body: the stroke, and the paper the stroke encloses."""
    body = np.zeros((200, 200), dtype=bool)
    body[40:160, 60:140] = True
    spots = {"the middle of the ring": (0, 0), "a spot inside the ring": (12, -9), "a spot inside the ring, lower": (-10, 14)}
    spots.update({"the stroke on the left": (-27, 0), "the stroke at the top": (0, -27), "the stroke at the bottom": (0, 27)})
    checked = 0
    for what, (dx, dy) in spots.items():
        x, y = centre[0] + dx, centre[1] + dy
        if not body[y - 3 : y + 4, x - 3 : x + 4].all():
            continue  # this spot of the ring lies beside the piece: there was nothing to rub
        checked += 1
        assert kit.layer_at(result, kit.BODY_BOX, x, y) is None, (
            f"A9: a rubber that is a closed ring rubs out the whole disc, yet {what} ({x}, {y}) is still part of the model"
        )
        assert kit.same_colour(kit.picture_at(result, kit.BODY_BOX, x, y), kit.WHITE), f"A5: {what} does not show the paper"
    assert checked >= 3, "the test's own arithmetic"
    assert kit.layer_at(result, kit.BODY_BOX, 70, 50) == 0  # the rest of the piece is still there
    # a hole (background) - not a patch of paper colour, and nothing else left over
    assert [(r.layer, kit.nearest(r.color)) for r in result.regions] == [(0, "green")], (
        f"A9: after rubbing, the regions are {[(r.id, r.layer, r.color, r.area_px) for r in result.regions]}"
    )
    left = body & ~disc_of(centre)
    least, most = kit.drawn_in_stack(result, kit.BODY_BOX, *kit.drawn_facts(left))
    assert least <= result.silhouette_area_px <= most, (
        f"A9: {int(left.sum())} canvas pixels of the body are left outside the disc - {least:.0f} to {most:.0f} working "
        f"pixels - yet the stack has {result.silhouette_area_px} drawn pixels"
    )


@pytest.mark.parametrize("sheet", sorted(SHEETS))
@pytest.mark.parametrize("case", sorted(RINGS))
def test_A9_a_rubber_that_is_a_closed_ring_rubs_out_the_whole_disc(kit, case, sheet, opening_words):
    centre = RINGS[case]
    source = on_sheet(kit, ring_page(kit, centre), sheet)
    for options in (MID, BIG):
        result = stack(kit, kit.body_picture(), [SketchLayer(source=source, erase=True)], options)
        assert_disc_rubbed_out(kit, result, centre)
        assert of_layer(result, 1) == []  # A2: a rubber has no regions
        assert not said_opening(kit, result, opening_words), result.warnings
        kit.check_regions_in_their_boxes(result)


@pytest.mark.parametrize("case", sorted(RINGS))
def test_A9_a_ring_rubber_on_white_paper_and_on_a_see_through_sheet_give_the_same_result(kit, case):
    # "alike": the same hole, whichever way the rubber's picture was saved.
    # (Along the rim of the disc a pixel may fall on either side - how a
    # half-covered pixel is counted is left free - so the two region maps may
    # differ there, by no more pixels than the rim is long.)
    centre = RINGS[case]
    page = ring_page(kit, centre)
    for options in (MID, BIG):
        on_paper = stack(kit, kit.body_picture(), [SketchLayer(source=page, erase=True)], options)
        rim = 2 * math.pi * RING_OUTER * kit.stack_scale(on_paper, kit.BODY_BOX)
        for sheet in ("on_a_see_through_sheet", "on_a_see_through_sheet_with_white_under_it"):
            on_film = stack(kit, kit.body_picture(), [SketchLayer(source=on_sheet(kit, page, sheet), erase=True)], options)
            assert (on_film.width, on_film.height) == (on_paper.width, on_paper.height)
            assert on_film.layer_boxes[0] == on_paper.layer_boxes[0] and on_film.base_ids == on_paper.base_ids
            assert [(r.layer, r.kind) for r in on_film.regions] == [(r.layer, r.kind) for r in on_paper.regions]
            differ = int((on_film.labels != on_paper.labels).sum())
            assert differ <= rim, (
                f"A9: the same ring rubber {sheet} and on white paper: the two region maps differ in {differ} pixels "
                f"(the rim of the disc is {rim:.0f} pixels long)"
            )
            assert abs(on_film.silhouette_area_px - on_paper.silhouette_area_px) <= rim


def test_A9_a_rubber_that_is_a_nearly_closed_ring_rubs_out_its_inside_too(kit):
    # "the paper that picture itself encloses - G13 included": the inside of
    # this ring is 48 canvas pixels across and its opening 5 wide - a tenth,
    # which G13 encloses (up to a fifth) - so the rubber takes the inside as
    # well.  Through the opening itself nothing was drawn: the body stays there.
    centre = RINGS["in_the_middle_of_the_piece"]
    nearly = ring_page(kit, centre, gap=5)
    for options in (MID, BIG):
        own = analyze(nearly, options)
        assert kit.label_at(own, kit.drawn_box(nearly), centre) != 0, "G13: on its own the ring encloses its inside"
        result = stack(kit, kit.body_picture(), [SketchLayer(source=nearly, erase=True)], options)
        for what, (dx, dy) in {"the middle of the ring": (0, 0), "a spot inside the ring": (-10, 14), "the stroke on the left": (-27, 0)}.items():
            assert kit.layer_at(result, kit.BODY_BOX, centre[0] + dx, centre[1] + dy) is None, (
                f"A9 / G13: a rubber that is a nearly closed ring rubs out what it encloses, yet {what} is still part of the model"
            )
        assert [(r.layer, kit.nearest(r.color)) for r in result.regions] == [(0, "green")]
        whole = stack(kit, kit.body_picture(), [SketchLayer(source=ring_page(kit, centre), erase=True)], options)
        assert result.silhouette_area_px >= whole.silhouette_area_px - 2, "G13: no ink is added - the opening itself rubs nothing"


# ---- A9: no warning sentence is repeated ----------------------------------------------------------------
def test_A9_a_warning_that_several_pictures_give_is_carried_once(kit, opening_words):
    assert opening_words, "G13: this module never says that an opening was treated as closed"
    nearly, _ = kit.ring_with_gap(0.1)  # 160 across on its 200 x 200 page
    box, _ = kit.box_with_gap(0.1)
    body = kit.body_picture()
    small = {"scale": 0.3}  # the ring 48 canvas pixels across
    hole = block_at(kit, (90, 90, 110, 110), erase=True)[0]  # a plain rubber: it takes a spot out of the ring's inside
    idle = block_at(kit, (150, 184, 180, 198), erase=True)[0]  # a plain rubber in a corner, where there is nothing to rub
    stacks = {
        "a nearly closed ring with a nearly closed ring on it": (nearly, [SketchLayer(source=nearly, **small)]),
        "a nearly closed ring with a nearly closed ring beside it": (nearly, [SketchLayer(source=nearly, x=1.15, **small)]),
        "a nearly closed ring with a nearly closed box behind it": (nearly, [SketchLayer(source=box, x=1.15, under=True, **small)]),
        "the body between two nearly closed rings": (
            body,
            [SketchLayer(source=nearly, x=0.13, **small), SketchLayer(source=nearly, x=0.87, **small)],
        ),
        "a nearly closed ring with three more": (
            nearly,
            [SketchLayer(source=nearly, x=1.15, y=y, **small) for y in (0.2, 0.5)] + [SketchLayer(source=nearly, **small)],
        ),
        "a nearly closed ring and a plain rubber": (nearly, [hole]),
        "a nearly closed ring and a rubber with nothing to rub": (nearly, [idle]),
        "a nearly closed ring, a nearly closed item and a rubber": (nearly, [SketchLayer(source=nearly, x=1.15, **small), hole]),
    }
    options = SketchOptions(work_size=96)
    own_words: dict = {}  # what each picture says about an opening when it is read on its own

    def own(picture) -> list:
        if id(picture) not in own_words:
            own_words[id(picture)] = said_opening(kit, analyze(picture, options), opening_words)
        return own_words[id(picture)]

    for name, (base, extras) in stacks.items():
        sentences = {text for picture in (base, *(extra.source for extra in extras)) for text in own(picture)}
        assert sentences, "the test's own case: a picture with an opening that is treated as closed"
        result = stack(kit, base, extras, options)
        assert len(set(result.warnings)) == len(result.warnings), f"A9: {name}: a warning sentence is repeated: {list(result.warnings)}"
        said = said_opening(kit, result, opening_words)
        if len(sentences) == 1:  # every picture that gives the warning gives the same sentence: the stack carries it once
            assert len(said) == 1, (
                f"A9: {name}: the stack carries the warning about a closed opening {len(said)} times: {list(result.warnings)}"
            )
        else:
            assert 1 <= len(said) <= len(sentences), f"A9: {name}: {list(result.warnings)}"


WARNERS = {
    # pictures that bring a warning of their own (see the tests of the warnings of ``analyze``), and the options that go with it
    "colours_merged": (lambda kit: kit.stripes(), dict(work_size=64, max_colors=1)),
    "a_very_small_picture": (lambda kit: kit.item_picture((1, 1, 6, 6), size=(7, 7)), dict(work_size=64)),
    "a_nearly_closed_outline": (lambda kit: kit.box_with_gap(0.1)[0], dict(work_size=96)),
}


@pytest.mark.parametrize("case", sorted(WARNERS))
def test_A9_no_warning_sentence_is_repeated_when_a_picture_is_stacked_on_itself(kit, case):
    make, how = WARNERS[case]
    picture, options = make(kit), SketchOptions(**how)
    alone = analyze(picture, options)
    assert alone.warnings, "the test's own case: a picture that brings a warning"
    for extras in (
        [SketchLayer(source=picture, scale=0.5, x=0.75)],
        [SketchLayer(source=picture, scale=0.5, x=0.75, under=True), SketchLayer(source=picture, scale=0.4, x=0.3, y=0.3)],
        [SketchLayer(source=picture, scale=0.3, erase=True)],
    ):
        result = stack(kit, picture, extras, options)
        twice = sorted({text for text in result.warnings if result.warnings.count(text) > 1})
        assert not twice, f"A9: a warning sentence is repeated in the stack: {twice}"
        for text in alone.warnings:  # what the piece says on its own is said at most once
            assert result.warnings.count(text) <= 1


# ---- errors ------------------------------------------------------------------------------------------
def good_layer(kit) -> SketchLayer:
    return SketchLayer(source=kit.item_picture(ITEM_BOX))


NOT_A_LIST = {
    "none": lambda kit: None,
    "a_single_layer": lambda kit: good_layer(kit),
    "a_generator": lambda kit: (layer for layer in [good_layer(kit)]),
    "an_iterator": lambda kit: iter([good_layer(kit)]),
    "a_dict": lambda kit: {0: good_layer(kit)},
    "an_empty_dict": lambda kit: {},
    "a_set": lambda kit: set(),
    "text": lambda kit: "hat.png",
    "empty_text": lambda kit: "",
    "bytes": lambda kit: kit.encode(kit.item_picture(ITEM_BOX)),
    "a_number": lambda kit: 3,
    "zero": lambda kit: 0,
    "false": lambda kit: False,
    "a_picture": lambda kit: kit.item_picture(ITEM_BOX),
    "an_array_of_layers": lambda kit: np.array([good_layer(kit)], dtype=object),
    "a_range": lambda kit: range(0),
    "an_object": lambda kit: NotAPicture(),
}


@pytest.mark.parametrize("case", sorted(NOT_A_LIST))
def test_input_error_when_extras_is_not_a_list_or_tuple(kit, case):
    with pytest.raises(SketchInputError):
        analyze_layers(kit.body_picture(), NOT_A_LIST[case](kit), MID)
    with pytest.raises(SketchInputError):
        analyze_layers(kit.body_picture(), extras=NOT_A_LIST[case](kit))


NOT_A_LAYER = {
    "a_picture": lambda kit: kit.item_picture(ITEM_BOX),
    "picture_bytes": lambda kit: kit.encode(kit.item_picture(ITEM_BOX)),
    "a_dict_with_the_fields": lambda kit: {"source": kit.item_picture(ITEM_BOX)},
    "a_dumped_layer": lambda kit: SketchLayer(source="hat.png").model_dump(),
    "none": lambda kit: None,
    "a_path": lambda kit: "hat.png",
    "a_pair": lambda kit: (kit.item_picture(ITEM_BOX), 0.5),
    "a_list_of_layers": lambda kit: [good_layer(kit)],
    "options": lambda kit: SketchOptions(),
    "a_number": lambda kit: 1,
    "the_class": lambda kit: SketchLayer,
    "an_object": lambda kit: NotAPicture(),
}


@pytest.mark.parametrize("case", sorted(NOT_A_LAYER))
def test_input_error_when_an_entry_of_extras_is_not_a_sketch_layer(kit, case):
    wrong = NOT_A_LAYER[case](kit)
    for extras in ([wrong], (wrong,), [good_layer(kit), wrong], [wrong, good_layer(kit)]):
        with pytest.raises(SketchInputError):
            analyze_layers(kit.body_picture(), extras, MID)


def bad_extra_sources(tmp_path) -> dict:
    folder = tmp_path / "a_folder"
    folder.mkdir(exist_ok=True)
    text_file = tmp_path / "notes.png"
    text_file.write_text("this is not a picture", encoding="utf-8")
    return {
        "none": None,
        "a_number": 5,
        "a_list": [[255, 0], [0, 255]],
        "a_dict": {"path": "hat.png"},
        "an_object": NotAPicture(),
        "empty_text": "",
        "empty_bytes": b"",
        "empty_bytearray": bytearray(),
        "junk_bytes": b"definitely not an image",
        "a_cut_off_png": b"\x89PNG\r\n\x1a\nnot really",
        "a_missing_file": str(tmp_path / "nowhere" / "hat.png"),
        "a_missing_path": tmp_path / "hat.png",
        "a_folder": folder,
        "a_text_file": text_file,
        "two_channels": np.zeros((40, 40, 2), dtype=np.uint8),
        "floats": np.zeros((40, 40, 3), dtype=np.float64),
        "a_zero_side": np.zeros((0, 40, 3), dtype=np.uint8),
        "a_layer_as_source": SketchLayer(source="hat.png"),
    }


BAD_EXTRA_SOURCES = sorted([
    "none", "a_number", "a_list", "a_dict", "an_object", "empty_text", "empty_bytes", "empty_bytearray", "junk_bytes",
    "a_cut_off_png", "a_missing_file", "a_missing_path", "a_folder", "a_text_file", "two_channels", "floats",
    "a_zero_side", "a_layer_as_source",
])  # fmt: skip


@pytest.mark.parametrize("case", BAD_EXTRA_SOURCES)
def test_input_error_when_an_extras_source_is_not_a_usable_picture(kit, tmp_path, case):
    bad = SketchLayer(source=bad_extra_sources(tmp_path)[case])
    with pytest.raises(SketchInputError):
        analyze_layers(kit.body_picture(), [bad], MID)
    # the message says which extra, counting from 1
    with pytest.raises(SketchInputError) as caught:
        analyze_layers(kit.body_picture(), [good_layer(kit), good_layer(kit), bad, good_layer(kit)], MID)
    assert position_named(str(caught.value), 3), f"the message does not name extra 3: {caught.value}"
    with pytest.raises(SketchInputError) as caught:
        analyze_layers(kit.body_picture(), (good_layer(kit), bad), MID)
    assert position_named(str(caught.value), 2), f"the message does not name extra 2: {caught.value}"


def test_bad_extra_sources_list_is_complete(tmp_path):
    assert sorted(bad_extra_sources(tmp_path)) == BAD_EXTRA_SOURCES


@pytest.mark.parametrize("case", sorted(UNSUPPORTED))
def test_input_error_for_a_base_that_analyze_refuses(kit, case):
    for extras in ([], [good_layer(kit)]):
        with pytest.raises(SketchInputError):
            analyze_layers(UNSUPPORTED[case], extras, MID)
    with pytest.raises(SketchInputError):
        analyze_layers(UNSUPPORTED[case])


def test_input_error_for_a_base_file_that_is_missing_or_no_picture(kit, tmp_path):
    notes = tmp_path / "notes.png"
    notes.write_text("this is not a picture", encoding="utf-8")
    for base in (tmp_path / "missing.png", str(tmp_path / "missing.png"), tmp_path, notes, b"junk", np.zeros((40, 40, 2), np.uint8)):
        with pytest.raises(SketchInputError):
            analyze_layers(base, [good_layer(kit)], MID)
        with pytest.raises(SketchInputError):
            analyze_layers(base)


@pytest.mark.parametrize("case", sorted(WRONG_OPTIONS))
def test_input_error_for_layers_options_of_the_wrong_type(kit, case):
    with pytest.raises(SketchInputError):
        analyze_layers(kit.body_picture(), [good_layer(kit)], WRONG_OPTIONS[case])
    with pytest.raises(SketchInputError):
        analyze_layers(kit.body_picture(), options=WRONG_OPTIONS[case])


def test_layer_errors_are_sketch_errors_with_a_message(kit):
    for call in (
        lambda: analyze_layers(kit.body_picture(), None),
        lambda: analyze_layers(kit.body_picture(), [SketchLayer(source=None)]),
        lambda: analyze_layers(kit.canvas(60, 60), []),
    ):
        with pytest.raises(SketchError) as caught:
            call()
        assert isinstance(caught.value, Sketch2PieceError) and str(caught.value).strip()


def test_empty_error_for_a_blank_base_whatever_the_extras(kit):
    blank_pages = (kit.canvas(80, 80), kit.canvas(80, 80, PALE_BLUE), np.zeros((80, 80, 4), np.uint8), kit.encode(kit.canvas(64, 64)))
    for blank in blank_pages:
        for extras in ([], [good_layer(kit)], [good_layer(kit), SketchLayer(source=kit.face_with_eye(), under=True)]):
            with pytest.raises(SketchEmptyError) as caught:
                analyze_layers(blank, extras, MID)
            assert not isinstance(caught.value, SketchInputError)


def test_empty_error_when_everything_is_rubbed_out(kit):
    base = kit.body_picture()
    wipe = SketchLayer(source=kit.item_picture((40, 20, 160, 180), kit.BLACK), erase=True)  # larger than the body
    with pytest.raises(SketchEmptyError):
        analyze_layers(base, [wipe], MID)
    with pytest.raises(SketchEmptyError):  # the patch lies below the rubber: it goes too
        analyze_layers(base, [SketchLayer(source=kit.item_picture((85, 70, 115, 100))), wipe], MID)
    # anything that comes after the rubber is still there
    left = stack(kit, base, [wipe, SketchLayer(source=kit.item_picture((85, 70, 115, 100)))], MID)
    assert of_layer(left, 0) == [] and len(of_layer(left, 2)) == 1
    assert left.base_ids == (None,)
    # and a rubber below the base rubs out nothing of it
    safe = stack(kit, base, [wipe.model_copy(update={"under": True})], MID)
    assert len(safe.regions) == 1 and safe.base_ids == (1,)


# ---- no source is modified, nothing is written ---------------------------------------------------------
def test_layers_array_sources_are_not_modified(kit):
    base, item, rubber = kit.body_picture(), kit.item_picture(ITEM_BOX), kit.item_picture(RUBBER, kit.BLACK)
    data = bytearray(kit.encode(kit.item_picture(CAPE, kit.SKY)))
    before = (base.copy(), item.copy(), rubber.copy(), bytes(data))
    extras = [
        SketchLayer(source=item, rotate_deg=45, scale=0.7, flip=True),
        SketchLayer(source=rubber, erase=True),
        SketchLayer(source=data, under=True),
    ]
    dumped = [layer.model_dump(exclude={"source"}) for layer in extras]
    result = analyze_layers(base, extras, MID)
    assert np.array_equal(base, before[0]) and np.array_equal(item, before[1]) and np.array_equal(rubber, before[2])
    assert bytes(data) == before[3]
    assert (base.flags.writeable, item.flags.writeable) == (True, True)
    assert [layer.model_dump(exclude={"source"}) for layer in extras] == dumped and len(extras) == 3
    # the result is not tied to the sources either
    labels, picture = result.labels.copy(), result.picture.copy()
    base[:] = 0
    item[:] = 0
    assert np.array_equal(result.labels, labels) and np.array_equal(result.picture, picture)
    # and a failing call leaves them alone as well
    blank = kit.canvas(40, 40)
    with pytest.raises(SketchEmptyError):
        analyze_layers(blank, [SketchLayer(source=rubber)], MID)
    with pytest.raises(SketchInputError):
        analyze_layers(rubber, [SketchLayer(source=rubber), SketchLayer(source=b"junk")], MID)
    assert np.array_equal(blank, kit.canvas(40, 40)) and np.array_equal(rubber, before[2])


def test_layers_file_sources_are_not_modified_and_nothing_is_written(kit, tmp_path, monkeypatch):
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    base = pictures / "piece.png"
    base.write_bytes(kit.encode(kit.body_picture()))
    hat = pictures / "hat.png"
    hat.write_bytes(kit.encode(kit.item_picture(ITEM_BOX)))
    blank = pictures / "blank.png"
    blank.write_bytes(kit.encode(kit.canvas(40, 40)))
    broken = pictures / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    contents = (base.read_bytes(), hat.read_bytes())
    before = snapshot(tmp_path)

    analyze_layers(base, [SketchLayer(source=hat), SketchLayer(source=str(hat), under=True, x=0.3)], MID)
    analyze_layers(str(base), [SketchLayer(source=blank), SketchLayer(source=hat, erase=True)], FAST)
    with pytest.raises(SketchEmptyError):
        analyze_layers(blank, [SketchLayer(source=hat)], FAST)
    with pytest.raises(SketchInputError):
        analyze_layers(base, [SketchLayer(source=hat), SketchLayer(source=broken)], FAST)
    with pytest.raises(SketchInputError):
        analyze_layers(base, [SketchLayer(source=pictures / "missing.png")], FAST)

    assert (base.read_bytes(), hat.read_bytes()) == contents
    assert snapshot(tmp_path) == before  # nothing new, nothing changed, anywhere
    assert list(workdir.iterdir()) == []
