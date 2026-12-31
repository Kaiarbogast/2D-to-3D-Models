"""Contract tests for the ``shape`` module (black box).

Source of truth: contracts/shape.py (rules G1-G17, "forgiving the recipe",
errors), contracts/recipe.py (meaning of the recipe words), contracts/sketch.py
(how a drawing is described, with the player's own picture and the boxes of
stacked items) and contracts/mesh.py (the model, with its optional texture).
Every numbered rule has at least one test whose name carries the rule number.

Revision 3 of the contract is covered in the second half of the file (from
"Revision 3: a reference piece made by hand" on): the picture on the front
(G14 b), strokes on their own (G13 / G9), a flat front part (G16), stacked
items (``layer_boxes`` / ``base_box``), nothing drawn is lost (G17) and the
grid by the drawing's longer side (G15).  Where a rule is checked against the
drawing, "THE SPOT IN FRONT OF A POINT" is used exactly as written: spots are
measured DOWN from the top.

TEST DEFAULTS.  In this file ``Recipe(...)`` and ``Tuning(...)`` are small
wrappers round the contract's classes that ask for the finest grid
(``mesh_step`` 1, so one STEP is one working pixel) and the smallest texture
(256) unless a test says otherwise - that keeps the models small and makes
"a circle of radius 6 steps" mean 6 pixels.  The contract's own defaults
(``mesh_step`` 2, texture 2048, ``base_scale`` 0.85) are what ``recipe=None``
and ``ContractRecipe()`` give, and they have their own tests.

The module is reached only through ``from sketch2piece.shape import build``
(fixtures ``build`` and its remembering twin ``built`` in conftest.py).
Rasters are kept small because the builder's cost grows steeply with the
raster size; the "realistic size" cases are at the end of the file.
"""

from __future__ import annotations

import inspect
import time
import types

import numpy as np
import pytest

from contracts.common import Sketch2PieceError
from contracts.mesh import Mesh
from contracts.recipe import (
    DEFAULT_BASE_COLOR,
    BackMode,
    BaseShape,
    Build,
    Layer,
    Part,
    Style,
    Thickness,
)
from contracts.recipe import Recipe as ContractRecipe
from contracts.recipe import Tuning as ContractTuning
from contracts.shape import ShapeEmptyError, ShapeError, ShapeInputError, ShapeResult, ShapeStats
from contracts.sketch import RegionKind, SketchAnalysis

NONE = BaseShape.NONE


def Tuning(**changes) -> ContractTuning:  # noqa: N802 - stands in for the class, see TEST DEFAULTS
    return ContractTuning(**{"mesh_step": 1, "texture_size": 256, **changes})


def Recipe(**changes) -> ContractRecipe:  # noqa: N802 - stands in for the class, see TEST DEFAULTS
    changes.setdefault("tuning", Tuning())
    return ContractRecipe(**changes)


THICKNESS_ORDER = [Thickness.FLAT, Thickness.THIN, Thickness.NORMAL, Thickness.ROUND]
STAND_COLOUR = tuple(DEFAULT_BASE_COLOR)


def wings_part(build=Build.SLAB, layer=Layer.BACK, thickness=Thickness.NORMAL, regions=(2, 3), **more) -> Part:
    return Part(name="wings", regions=regions, build=build, thickness=thickness, layer=layer, **more)


# A spread of drawings and recipes.  Every drawing here contains a filled
# circle of radius 3 steps or more (6 pixels where the recipe is None and the
# contract's mesh_step of 2 applies), so by G12 each of them must build.
GALLERY = [
    ("disc-default", "disc8", None),
    ("disc-no-stand", "disc8", Recipe(base=NONE)),
    ("disc-pawn-round-square", "disc8", Recipe(style=Style.PAWN, thickness=Thickness.ROUND, base=BaseShape.SQUARE)),
    ("disc-token-flat-no-stand", "disc8", Recipe(style=Style.TOKEN, thickness=Thickness.FLAT, base=NONE)),
    ("rect-token", "rect", Recipe(style=Style.TOKEN)),
    ("gingerbread-default", "gingerbread", None),
    ("gingerbread-token-thin", "gingerbread", Recipe(style=Style.TOKEN, thickness=Thickness.THIN)),
    ("pawn-lathe", "pawn", Recipe(style=Style.PAWN, thickness=Thickness.ROUND)),
    ("pawn-lathe-no-stand", "pawn", Recipe(style=Style.PAWN, thickness=Thickness.NORMAL, base=NONE)),
    ("winged-slab-back", "winged", Recipe(parts=(wings_part(Build.SLAB, Layer.BACK),))),
    ("winged-inflate-front-no-stand", "winged", Recipe(base=NONE, parts=(wings_part(Build.INFLATE, Layer.FRONT),))),
    ("winged-lathe-middle-square", "winged", Recipe(base=BaseShape.SQUARE, parts=(wings_part(Build.LATHE, Layer.MIDDLE),))),
    ("face-plain", "face", None),
    ("face-mirror-no-stand", "face", Recipe(back=BackMode.MIRROR, base=NONE)),
    ("face-no-outlines", "face", Recipe(tuning=Tuning(paint_outlines=False))),
    ("two-blobs-no-stand", "two_blobs", Recipe(base=NONE)),
    ("two-blobs-on-disc", "two_blobs", Recipe()),
    ("grid-of-32-regions", "grid32", None),
    ("full-raster", "full16", None),
    ("shadow-skipped", "shadowed", Recipe(parts=(Part(name="shadow", regions=(2,), build=Build.SKIP),))),
    ("marker-custom-stand", "marker", Recipe(base=BaseShape.SQUARE, base_color=(0, 200, 255))),
    ("lshape-token-no-stand", "lshape", Recipe(style=Style.TOKEN, base=NONE)),
]
gallery = pytest.mark.parametrize(
    "drawing, recipe", [(d, r) for _, d, r in GALLERY], ids=[name for name, _, _ in GALLERY]
)


# ==========================================================================
# The measuring helpers themselves (no implementation involved)
# ==========================================================================
def _cube():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float32)
    i = lambda x, y, z: x * 4 + y * 2 + z  # noqa: E731
    quads = [
        (i(0, 0, 0), i(0, 0, 1), i(0, 1, 1), i(0, 1, 0)),
        (i(1, 0, 0), i(1, 1, 0), i(1, 1, 1), i(1, 0, 1)),
        (i(0, 0, 0), i(1, 0, 0), i(1, 0, 1), i(0, 0, 1)),
        (i(0, 1, 0), i(0, 1, 1), i(1, 1, 1), i(1, 1, 0)),
        (i(0, 0, 0), i(0, 1, 0), i(1, 1, 0), i(1, 0, 0)),
        (i(0, 0, 1), i(1, 0, 1), i(1, 1, 1), i(0, 1, 1)),
    ]
    f = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int32)
    return v, f


_TET_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
_TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)


def test_selfcheck_tetrahedron_and_cube_are_closed_with_positive_volume(kit):
    assert (kit.edge_use_counts(_TET_F) == 2).all()
    assert kit.signed_volume(_TET_V, _TET_F) == pytest.approx(1 / 6)
    v, f = _cube()
    assert (kit.edge_use_counts(f) == 2).all() and kit.edge_use_counts(f).size == 18
    assert kit.signed_volume(v, f) == pytest.approx(1.0)
    assert kit.components_by_point(f) == 1 and kit.components_by_edge(f) == 1


def test_selfcheck_open_cube_has_loose_edges_and_flipped_cube_is_inside_out(kit):
    v, f = _cube()
    counts = kit.edge_use_counts(f[:-2])  # one face removed
    assert int((counts == 1).sum()) == 4
    assert kit.signed_volume(v, f[:, ::-1]) == pytest.approx(-1.0)


def test_selfcheck_counting_pieces(kit):
    v, f = _cube()
    two_v, two_f = np.concatenate([v, v + 5]), np.concatenate([f, f + 8])
    assert kit.components_by_point(two_f) == 2 and kit.components_by_edge(two_f) == 2
    assert kit.signed_volume(two_v, two_f) == pytest.approx(2.0)
    # two tetrahedra touching in one shared corner: one piece by point, two by edge
    pinch_f = np.concatenate([_TET_F, np.array([[0, 4, 5], [0, 6, 4], [0, 5, 6], [4, 6, 5]])])
    assert kit.components_by_point(pinch_f) == 1 and kit.components_by_edge(pinch_f) == 2


def test_selfcheck_welding_joins_points_at_the_same_position(kit):
    v, f = _cube()
    # give every triangle its own three corner points
    loose_v = v[f.reshape(-1)]
    loose_f = np.arange(f.size).reshape(-1, 3)
    assert (kit.edge_use_counts(loose_f) == 1).all()
    assert (kit.edge_use_counts(kit.weld(loose_v, loose_f)) == 2).all()


# ==========================================================================
# The entry point
# ==========================================================================
def test_entry_point_has_the_contract_signature(build):
    params = list(inspect.signature(build).parameters.values())
    assert [p.name for p in params] == ["analysis", "recipe"]
    assert params[0].default is inspect.Parameter.empty
    assert params[1].default is None


def test_entry_point_returns_a_shape_result(built, kit):
    result = built(kit.analysis("disc8"))
    assert isinstance(result, ShapeResult)
    assert isinstance(result.mesh, Mesh)
    assert isinstance(result.stats, ShapeStats)
    assert isinstance(result.warnings, tuple)
    kit.check_types(result)


def test_entry_point_recipe_none_means_all_defaults(build, kit):
    an = kit.analysis("disc6")
    by_default = build(an)
    explicit_none = build(an, None)
    explicit_recipe = build(analysis=an, recipe=ContractRecipe())
    assert kit.mesh_bytes(by_default.mesh) == kit.mesh_bytes(explicit_none.mesh) == kit.mesh_bytes(explicit_recipe.mesh)
    assert by_default.stats == explicit_recipe.stats


def test_errors_are_typed_and_share_the_project_root_error():
    assert issubclass(ShapeError, Sketch2PieceError)
    assert issubclass(ShapeInputError, ShapeError)
    assert issubclass(ShapeEmptyError, ShapeError)


def test_default_recipe_gives_one_body_coloured_like_the_drawing_on_a_stand(built, kit):
    """recipe.py: "An empty recipe always builds something sensible: one
    puffed-up body, coloured like the drawing, on a disc"."""
    an = kit.analysis("disc8")
    result = built(an)
    kit.check_all(result, an)
    assert result.stats.parts_built == ()
    assert kit.colour_set(result.mesh) == {kit.RED, STAND_COLOUR}


# ==========================================================================
# G1 - G4, G11 on the whole gallery
# ==========================================================================
@gallery
def test_G1_surface_is_closed(built, kit, drawing, recipe):
    kit.check_G1(built(kit.analysis(drawing), recipe))


@gallery
def test_G1_every_edge_is_shared_by_exactly_two_triangles_and_watertight_is_true(built, kit, drawing, recipe):
    """Edges are pairs of vertex NUMBERS ("COUNTING EDGES AND PIECES")."""
    result = built(kit.analysis(drawing), recipe)
    counts = kit.edge_use_counts(result.mesh.faces)
    assert counts.size > 0 and (counts == 2).all()
    assert result.stats.watertight is True


@gallery
def test_G2_right_way_out_and_volume_matches_stats(built, kit, drawing, recipe):
    kit.check_G2(built(kit.analysis(drawing), recipe))


@gallery
def test_G3_placed_and_sized(built, kit, drawing, recipe):
    kit.check_G3(built(kit.analysis(drawing), recipe), recipe or ContractRecipe(), kit.analysis(drawing))


@gallery
def test_G8_with_a_stand_the_piece_is_at_least_as_wide_as_the_smallest_stand(built, kit, drawing, recipe):
    kit.check_G8(built(kit.analysis(drawing), recipe), kit.analysis(drawing), recipe or ContractRecipe())


@gallery
def test_G4_colours_come_from_the_drawing(built, kit, drawing, recipe):
    kit.check_G4(built(kit.analysis(drawing), recipe), kit.analysis(drawing), recipe or ContractRecipe())


@gallery
def test_G11_stats_describe_the_mesh(built, kit, drawing, recipe):
    result = built(kit.analysis(drawing), recipe)
    kit.check_G11(result)
    kit.check_G2(result)  # the volume part of "stats are true"
    kit.check_parts_built(result, recipe or ContractRecipe())


@gallery
def test_gallery_results_are_well_formed(built, kit, drawing, recipe):
    kit.check_all(built(kit.analysis(drawing), recipe), kit.analysis(drawing), recipe)


# ==========================================================================
# G3 - placed and sized
# ==========================================================================
@pytest.mark.parametrize("height", [5.0, 40.0, 500.0])
@pytest.mark.parametrize("base", list(BaseShape), ids=lambda b: b.value)
def test_G3_height_follows_tuning(built, kit, height, base):
    recipe = Recipe(base=base, tuning=Tuning(height_mm=height))
    result = built(kit.analysis("disc6"), recipe)
    kit.check_G3(result, recipe)
    assert result.mesh.size[1] == pytest.approx(height, rel=0.01)


@pytest.mark.parametrize("base", [BaseShape.DISC, NONE], ids=lambda b: b.value)
def test_G3_whole_piece_is_scaled_with_the_height(built, kit, base):
    """"The whole piece is scaled so its total height is tuning.height_mm":
    a piece 100 times taller is 100 times wider and deeper too."""
    an = kit.analysis("disc6")
    small = built(an, Recipe(base=base, tuning=Tuning(height_mm=5.0)))
    large = built(an, Recipe(base=base, tuning=Tuning(height_mm=500.0)))
    for axis in (0, 2):
        assert large.mesh.size[axis] == pytest.approx(100.0 * small.mesh.size[axis], rel=0.03)
    assert large.stats.voxel_mm == pytest.approx(100.0 * small.stats.voxel_mm, rel=0.03)
    assert large.stats.pixel_mm == pytest.approx(100.0 * small.stats.pixel_mm, rel=0.03)


def test_G3_lopsided_drawing_still_spans_the_axes(built, kit):
    an = kit.analysis("lshape")
    for recipe in (Recipe(), Recipe(base=NONE), Recipe(style=Style.PAWN, base=NONE)):
        kit.check_G3(built(an, recipe), recipe)


# ==========================================================================
# How the drawing maps into space (module text of contracts/shape.py)
# ==========================================================================
def test_mapping_picture_left_is_negative_x_and_picture_top_is_up(built, kit):
    an = kit.analysis("marker")
    m = built(an, Recipe(base=NONE)).mesh
    red, blue = kit.has_colour(m, kit.RED), kit.has_colour(m, kit.BLUE)
    white, green = kit.has_colour(m, kit.WHITE), kit.has_colour(m, kit.GREEN)
    assert red.any() and blue.any() and white.any() and green.any()
    assert m.vertices[red, 0].mean() < 0 < m.vertices[blue, 0].mean(), "picture-left must be -X, picture-right +X"
    assert m.vertices[white, 1].mean() > m.vertices[green, 1].mean(), "the top of the picture must be up (+Y)"
    assert m.vertices[white, 1].mean() > m.vertices[red, 1].mean()


def test_mapping_x0_is_the_middle_of_the_drawing(built, kit):
    """A slab cut to a lopsided outline reaches as far left of X = 0 as right."""
    result = built(kit.analysis("lshape"), Recipe(style=Style.TOKEN, base=NONE, tuning=Tuning(smooth=0)))
    (x0, _, _), (x1, _, _) = result.mesh.bounds
    assert abs(x0 + x1) <= 2.0 * result.stats.voxel_mm + 0.02 * (x1 - x0)


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_mapping_z0_is_the_mid_plane_of_the_body(built, kit, style):
    result = built(kit.analysis("disc8"), Recipe(style=style, base=NONE))
    (_, _, z0), (_, _, z1) = result.mesh.bounds
    assert abs(z0 + z1) <= 1.5 * result.stats.voxel_mm


def test_mapping_pixel_mm_is_the_size_one_working_pixel_became(built, kit):
    """With no stand the drawing alone fills the height, so one working pixel
    (stats.pixel_mm) is H / (pixel rows of the drawing)."""
    an = kit.analysis("rect")  # 20 pixel rows, 14 columns
    result = built(an, Recipe(style=Style.TOKEN, base=NONE, tuning=Tuning(smooth=0)))
    assert result.stats.pixel_mm == pytest.approx(40.0 / 20.0, rel=0.05)
    assert result.mesh.size[0] == pytest.approx(14 * result.stats.pixel_mm, rel=0.12), "a slab is as wide as its drawing"


# ==========================================================================
# G4 - colours
# ==========================================================================
def test_G4_default_stand_colour_only_with_a_stand(built, kit):
    an = kit.analysis("disc8")
    with_stand = kit.colour_set(built(an, Recipe(base=BaseShape.DISC)).mesh)
    square = kit.colour_set(built(an, Recipe(base=BaseShape.SQUARE)).mesh)
    without = kit.colour_set(built(an, Recipe(base=NONE)).mesh)
    assert with_stand == {kit.RED, STAND_COLOUR}
    assert square == {kit.RED, STAND_COLOUR}
    assert without == {kit.RED}


def test_G4_custom_stand_colour_replaces_the_default(built, kit):
    an = kit.analysis("disc8")
    custom = (0, 200, 255)
    with_stand = kit.colour_set(built(an, Recipe(base_color=custom)).mesh)
    assert with_stand == {kit.RED, custom}
    without = kit.colour_set(built(an, Recipe(base=NONE, base_color=custom)).mesh)
    assert without == {kit.RED}, "the stand colour may appear only when there is a stand"


def test_G4_stand_colour_equal_to_a_region_colour_is_fine(built, kit):
    an = kit.a_disc(6, color=STAND_COLOUR)
    for recipe in (Recipe(), Recipe(base=NONE)):
        result = built(an, recipe)
        kit.check_all(result, an, recipe)
        assert kit.colour_set(result.mesh) == {STAND_COLOUR}


def test_G4_every_colour_is_exactly_a_region_colour(built, kit):
    """No blending: 32 different region colours, nothing in between."""
    an = kit.analysis("grid32")
    result = built(an, Recipe(base=NONE))
    assert kit.colour_set(result.mesh) <= {tuple(r.color) for r in an.regions}


def test_G4_paint_outlines_false_removes_outline_only_colour(built, kit):
    an = kit.analysis("face")
    for style in Style:
        recipe = Recipe(style=style, tuning=Tuning(paint_outlines=False))
        result = built(an, recipe)
        kit.check_G4(result, an, recipe)
        assert kit.BLACK not in kit.colour_set(result.mesh)
        assert kit.YELLOW in kit.colour_set(result.mesh)


def test_G4_paint_outlines_true_paints_the_strokes(built, kit):
    """Tuning.paint_outlines: "False = outline strokes are not painted on" -
    so with the default (True) the black ring of the face is painted on."""
    an = kit.analysis("face")
    result = built(an, Recipe(style=Style.TOKEN, base=NONE))
    assert kit.BLACK in kit.colour_set(result.mesh)


def test_G4_outline_colour_shared_with_a_fill_may_stay(built, kit):
    """Only a colour belonging ONLY to outline regions is banned."""
    face = kit.analysis("face")
    an = kit.make(face.labels, [kit.YELLOW, kit.BLUE, kit.YELLOW], [r.kind for r in face.regions])
    recipe = Recipe(tuning=Tuning(paint_outlines=False), base=NONE)
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert kit.YELLOW in kit.colour_set(result.mesh)


def test_G4_big_regions_show_their_colour_on_the_front(built, kit):
    """shape.py: "the surface is coloured from the drawing"; recipe.py: every
    region starts out as paint on the body."""
    an = kit.analysis("marker")
    for style in (Style.FIGURE, Style.TOKEN):
        m = built(an, Recipe(style=style, base=NONE)).mesh
        front = m.vertices[:, 2] > 0
        for colour in (kit.GREEN, kit.RED, kit.BLUE, kit.WHITE):
            assert (kit.has_colour(m, colour) & front).any(), f"{colour} is missing from the front ({style.value})"


# ==========================================================================
# G5 - repeatable
# ==========================================================================
@pytest.mark.parametrize(
    "drawing, recipe",
    [
        ("disc8", None),
        ("winged", Recipe(parts=(wings_part(Build.INFLATE, Layer.BACK),), back=BackMode.MIRROR)),
        ("face", Recipe(style=Style.TOKEN, base=BaseShape.SQUARE, tuning=Tuning(smooth=5, height_mm=73.5))),
    ],
    ids=["disc", "winged-parts", "face-token"],
)
def test_G5_same_inputs_give_byte_identical_arrays(build, kit, drawing, recipe):
    an = kit.analysis(drawing)
    first, second = build(an, recipe), build(an, recipe)
    assert kit.mesh_bytes(first.mesh) == kit.mesh_bytes(second.mesh)
    assert first.stats == second.stats
    assert first.warnings == second.warnings


def test_G5_an_equal_but_separately_made_analysis_gives_the_same_arrays(build, kit):
    original = kit.analysis("gingerbread")
    twin = SketchAnalysis.from_labels(original.labels.tolist(), [tuple(r.color) for r in original.regions])
    recipe_twin = ContractRecipe.model_validate_json(Recipe().model_dump_json())
    assert kit.mesh_bytes(build(original, Recipe()).mesh) == kit.mesh_bytes(build(twin, recipe_twin).mesh)


# ==========================================================================
# G6 - thickness words are ordered
# ==========================================================================
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("drawing", ["disc6", "disc10", "gingerbread"])
def test_G6_thickness_words_are_ordered(built, kit, style, drawing):
    an = kit.analysis(drawing)  # each contains a filled circle of radius >= 6
    depths = [built(an, Recipe(style=style, thickness=word, base=NONE)).mesh.size[2] for word in THICKNESS_ORDER]
    for (thin_word, thin), (thick_word, thick) in zip(zip(THICKNESS_ORDER, depths), zip(THICKNESS_ORDER[1:], depths[1:])):
        assert thin < thick, (
            f"G6: {thin_word.value} ({thin:.3f} mm deep) must be strictly shallower than "
            f"{thick_word.value} ({thick:.3f} mm) for style {style.value}"
        )


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G6_larger_thickness_scale_is_never_shallower(built, kit, style):
    an = kit.analysis("disc8")
    scales = [0.1, 0.5, 1.0, 1.7, 3.0]
    depths = [
        built(an, Recipe(style=style, base=NONE, tuning=Tuning(thickness_scale=s))).mesh.size[2] for s in scales
    ]
    for (s_small, small), (s_big, big) in zip(zip(scales, depths), zip(scales[1:], depths[1:])):
        assert big >= small - 1e-4 * max(small, 1.0), (
            f"G6: thickness_scale {s_big} gave {big:.3f} mm, shallower than {small:.3f} mm at {s_small}"
        )
    # recipe.py: thickness_scale "makes the whole piece deeper (>1) or shallower (<1)"
    assert depths[-1] > depths[2] > depths[0]


# ==========================================================================
# G7 - pawns are round
# ==========================================================================
@pytest.mark.parametrize("drawing", ["disc8", "disc10", "pawn", "rect", "gingerbread", "lshape"])
def test_G7_pawns_are_round(built, kit, drawing):
    result = built(kit.analysis(drawing), Recipe(style=Style.PAWN, thickness=Thickness.ROUND, base=NONE))
    width, _, depth = result.mesh.size
    assert abs(depth - width) <= 0.10 * max(width, depth), f"G7: width {width:.3f} mm but depth {depth:.3f} mm"


# ==========================================================================
# G8 - the stand
# ==========================================================================
def _hull_area(points: np.ndarray) -> float:
    """Area of the convex hull of 2-D points (monotone chain + shoelace)."""
    pts = sorted(set(map(tuple, np.round(np.asarray(points, dtype=np.float64), 6).tolist())))
    if len(pts) < 3:
        return 0.0

    def half(seq):
        out: list = []
        for p in seq:
            while len(out) >= 2 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
            ) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    hull = half(pts) + half(reversed(pts))
    xs = np.array([p[0] for p in hull])
    ys = np.array([p[1] for p in hull])
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)


def test_selfcheck_hull_area():
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1], [0.5, 1.5]])
    assert _hull_area(square) == pytest.approx(4.0)
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    assert _hull_area(np.stack([np.cos(angle), np.sin(angle)], axis=1)) == pytest.approx(np.pi, rel=1e-3)


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
@pytest.mark.parametrize("height", [40.0, 120.0])
def test_G8_stand_half_width_is_at_least_018_of_the_height(built, kit, base, height):
    """A narrow drawing (8 x 32 pixels): 0.5 * base_scale * W is below
    0.18 * H, so R = 0.18 * H exactly."""
    an = kit.analysis("tall_bar")
    recipe = Recipe(base=base, tuning=Tuning(height_mm=height))
    result = built(an, recipe)
    r = 0.18 * height
    assert kit.stand_half_width(result, an, recipe) == pytest.approx(r)
    width, _, depth = result.mesh.size
    assert width >= 1.9 * r, f"G8: X size {width:.3f} mm, need at least {1.9 * r:.3f}"
    assert depth >= 1.9 * r, f"G8: Z size {depth:.3f} mm, need at least {1.9 * r:.3f}"
    kit.check_G8(result, an, recipe)  # ...and the stand is not wider than R either


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
@pytest.mark.parametrize("base_scale", [None, 0.5, 1.0, 2.0, 3.0], ids=lambda v: f"scale-{v}")
def test_G8_stand_width_follows_the_drawing_and_base_scale(built, kit, base, base_scale):
    """A wide drawing (31 x 13 pixels): R = 0.5 * base_scale * W with
    W = 31 pixels * stats.pixel_mm.  ``None`` = the default base_scale, 0.85.

    The stand is 12 mm high.  G15 (revision 3) sizes the grid by the LONGER
    side, so this drawing is built on a grid of about one working pixel
    (2 mm): the "not wider than R" half of G8 speaks only of vertices more
    than two grid spacings below the stand's top, and a stand of the default
    3.2 mm would have none."""
    an = kit.analysis("wide_ellipse")
    c0, _, c1, _ = an.silhouette_bbox
    height, stand = 40.0, 12.0
    tuning = (
        Tuning(height_mm=height, base_height_mm=stand)
        if base_scale is None
        else Tuning(height_mm=height, base_height_mm=stand, base_scale=base_scale)
    )
    scale = 0.85 if base_scale is None else base_scale
    assert tuning.base_scale == scale
    recipe = Recipe(base=base, tuning=tuning)
    result = built(an, recipe)
    w = (c1 - c0 + 1) * result.stats.pixel_mm
    r = max(0.5 * scale * w, 0.18 * height)
    assert kit.stand_half_width(result, an, recipe) == pytest.approx(r)
    width, _, depth = result.mesh.size
    assert width >= 1.9 * r * 0.9999, f"G8: X size {width:.3f} mm, need at least 1.9 R = {1.9 * r:.3f}"
    assert depth >= 1.9 * r * 0.9999, f"G8: Z size {depth:.3f} mm, need at least 1.9 R = {1.9 * r:.3f}"
    grid = result.stats.voxel_mm
    m = result.mesh
    low = m.vertices[:, 1] < stand - 2.0 * grid
    assert low.any(), "the stand is 12 mm high: its underside lies more than two grid spacings below its top"
    assert float(np.abs(m.vertices[low, 0]).max()) <= (r + grid) * 1.0001, "G8: the stand is wider than R (X)"
    assert float(np.abs(m.vertices[low, 2]).max()) <= (r + grid) * 1.0001, "G8: the stand is wider than R (Z)"


def test_G8_the_default_base_scale_is_085(build, kit):
    """recipe.py: ``base_scale`` defaults to 0.85; with ``recipe=None`` the
    stand of a wide drawing is 0.85 of the drawing's width.

    The drawing is 128 x 56 pixels: with the default recipe (mesh_step 2,
    height 40 mm) the grid is 2 working pixels = 1.3 mm, so the underside of
    the default 3.2 mm stand lies more than two grid spacings below its top
    and the "not wider than R" half of G8 has something to speak about."""
    assert ContractTuning().base_scale == 0.85 and ContractTuning().mesh_step == 2 and ContractTuning().height_mm == 40.0
    lab = np.zeros((60, 132), dtype=np.uint8)
    lab[kit.ellipse_mask(60, 132, 65.5, 29.5, 63.5, 27.5)] = 1
    an = kit.make(lab, [kit.ORANGE])
    c0, r0, c1, r1 = an.silhouette_bbox
    assert (c1 - c0 + 1, r1 - r0 + 1) == (128, 56)
    result = build(an)
    r = 0.5 * 0.85 * 128 * result.stats.pixel_mm
    assert r > 0.18 * 40.0
    m = result.mesh
    low = m.vertices[:, 1] < 0.08 * 40.0 - 2.0 * result.stats.voxel_mm
    assert low.any(), "the underside of the stand lies more than two grid spacings below its top"
    reach = float(np.abs(m.vertices[low, 2]).max())
    assert reach <= (r + result.stats.voxel_mm) * 1.0001, f"G8: the stand reaches |Z| = {reach:.3f}, R = {r:.3f}"
    assert m.size[0] >= 1.9 * r * 0.9999 and m.size[2] >= 1.9 * r * 0.9999, "G8: X and Z size are at least 1.9 R"
    kit.check_all(result, an)


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
@pytest.mark.parametrize("base_height", [None, 10.0, 20.0], ids=["default", "10mm", "20mm"])
def test_G8_stand_occupies_y_from_zero_to_base_height(built, kit, base, base_height):
    """Narrow drawing, so everything wider than 0.85 * R is the stand."""
    height = 40.0
    recipe = Recipe(base=base, tuning=Tuning(height_mm=height, base_height_mm=base_height))
    result = built(kit.analysis("tall_bar"), recipe)
    m = result.mesh
    top = 0.08 * height if base_height is None else base_height
    r = 0.18 * height
    slack = 2.0 * result.stats.voxel_mm + 0.01 * height
    reach = np.maximum(np.abs(m.vertices[:, 0]), np.abs(m.vertices[:, 2]))
    wide = reach >= 0.85 * r
    y = m.vertices[:, 1]
    assert wide.any()
    assert y[wide].max() <= top + slack, f"G8: the stand reaches Y = {y[wide].max():.3f}, base_height is {top}"
    assert y[wide].max() >= top - slack, f"G8: the stand only reaches Y = {y[wide].max():.3f}, base_height is {top}"
    assert y[wide].min() <= slack, "G8: the stand must start at Y = 0"
    above = y > top + slack + 0.05 * height
    assert above.any() and reach[above].max() < 0.85 * r, "G8: above the stand the piece is as slim as the drawing"
    bottom = y <= 0.01 * height
    span_x = np.ptp(m.vertices[bottom, 0])
    span_z = np.ptp(m.vertices[bottom, 2])
    assert span_x >= 1.5 * r and span_z >= 1.5 * r, "G8: the underside (Y = 0) is as wide as the stand"


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
def test_G8_stand_is_centred_on_x0_z0(built, kit, base):
    """Lopsided drawing; the lower half of the stand is stand only."""
    height = 40.0
    result = built(kit.analysis("lshape"), Recipe(base=base, tuning=Tuning(height_mm=height)))
    m = result.mesh
    low = m.vertices[:, 1] <= 0.5 * 0.08 * height
    assert low.sum() >= 3
    xs, zs = m.vertices[low, 0], m.vertices[low, 2]
    slack = 1.0 * result.stats.voxel_mm + 0.02 * float(np.ptp(xs))
    assert abs(xs.min() + xs.max()) <= slack, f"G8: stand spans X {xs.min():.3f}..{xs.max():.3f}, not centred"
    assert abs(zs.min() + zs.max()) <= slack, f"G8: stand spans Z {zs.min():.3f}..{zs.max():.3f}, not centred"


def test_G8_disc_stand_is_round_and_square_stand_is_square(built, kit):
    """Footprint of the lower half of the stand, compared with its bounding
    rectangle: a disc fills pi/4 of it, a square all of it (or half, if the
    square were turned by 45 degrees)."""
    an = kit.analysis("wide_ellipse")
    fill = {}
    for base in (BaseShape.DISC, BaseShape.SQUARE):
        m = built(an, Recipe(base=base)).mesh
        low = m.vertices[:, 1] <= 0.5 * 0.08 * 40.0
        footprint = m.vertices[low][:, [0, 2]]
        fill[base] = _hull_area(footprint) / (np.ptp(footprint[:, 0]) * np.ptp(footprint[:, 1]))
    assert 0.70 <= fill[BaseShape.DISC] <= 0.87, f"G8: DISC footprint fills {fill[BaseShape.DISC]:.3f} of its box"
    assert fill[BaseShape.SQUARE] >= 0.92 or fill[BaseShape.SQUARE] <= 0.60, (
        f"G8: SQUARE footprint fills {fill[BaseShape.SQUARE]:.3f} of its box - that is not a square"
    )


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("drawing", ["disc8", "gingerbread", "pawn"])
def test_G8_no_stand_means_flat_cut_bottom_and_no_stand_colour(built, kit, style, drawing):
    recipe = Recipe(style=style, base=NONE)
    result = built(kit.analysis(drawing), recipe)
    m = result.mesh
    height = recipe.tuning.height_mm
    y = m.vertices[:, 1]
    on_floor = y <= y.min() + 1e-3 * height
    assert on_floor.sum() >= 3, "G8: base NONE needs a flat face at Y = 0, found fewer than three points there"
    floor_faces = m.faces[on_floor[m.faces].all(axis=1)]
    assert len(floor_faces) >= 1, "G8: base NONE needs a flat face at Y = 0, no triangle lies in that plane"
    a, b, c = (m.vertices[floor_faces[:, k]].astype(np.float64) for k in range(3))
    normal_y = np.cross(b - a, c - a)[:, 1]
    assert (np.abs(normal_y) > 0).any(), "G8: the triangles at Y = 0 have no area"
    assert normal_y.sum() < 0, "G8: the flat bottom must face down (-Y)"
    assert STAND_COLOUR not in kit.colour_set(m)


def test_G8_stand_colour_is_on_the_stand_and_stays_there(built, kit):
    height = 40.0
    for base in (BaseShape.DISC, BaseShape.SQUARE):
        result = built(kit.analysis("tall_bar"), Recipe(base=base, base_color=(0, 200, 255)))
        m = result.mesh
        stand = kit.has_colour(m, (0, 200, 255))
        y = m.vertices[:, 1]
        underside = y <= 0.25 * 0.08 * height
        assert underside.any() and stand[underside].mean() >= 0.9, "G8: the underside of the stand has the stand colour"
        well_above = y > 0.08 * height + max(0.1 * height, 3.0 * result.stats.voxel_mm)
        assert well_above.any() and not stand[well_above].any(), "G8: the stand colour belongs to the stand only"


# ==========================================================================
# G9 - the back
# ==========================================================================
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G9_mirror_back_repeats_detail_colours(built, kit, style):
    an = kit.analysis("face")
    m = built(an, Recipe(style=style, back=BackMode.MIRROR, base=NONE)).mesh
    blue = kit.has_colour(m, kit.BLUE)
    z = m.vertices[:, 2]
    assert (blue & (z > 0)).any(), "the eye (25 pixels) should be painted on the front"
    assert (blue & (z < 0)).any(), "G9: MIRROR must repeat the eye's colour on the back"


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("base", [BaseShape.DISC, NONE], ids=lambda b: b.value)
def test_G9_plain_back_has_no_detail_or_outline_colours(built, kit, style, base):
    an = kit.analysis("face")
    recipe = Recipe(style=style, back=BackMode.PLAIN, base=base)
    result = built(an, recipe)
    m = result.mesh
    behind = m.vertices[:, 2] < -2.0 * kit.step_mm(result, recipe)
    assert behind.any(), "a face 27 pixels wide at NORMAL thickness is more than four steps deep"
    back_colours = {tuple(int(c) for c in row) for row in np.unique(m.colors[behind], axis=0)}
    assert kit.BLUE not in back_colours, "G9: PLAIN back must not carry the eye's colour"
    assert kit.BLACK not in back_colours, "G9: PLAIN back must not carry the outline's colour"
    assert kit.YELLOW in back_colours, "G9: the nearest FILL colour is used on the back instead"
    kit.check_G9_plain(result, an, recipe)


def test_G9_plain_is_the_default_back(built, kit):
    an = kit.analysis("face")
    assert ContractRecipe().back is BackMode.PLAIN
    result = built(an)
    kit.check_G9_plain(result, an, ContractRecipe())


def test_G9_plain_and_mirror_differ_only_in_colour(built, kit):
    """"back" says what the undrawn side LOOKS like; the shape is the same."""
    an = kit.analysis("face")
    plain = built(an, Recipe(back=BackMode.PLAIN, base=NONE))
    mirror = built(an, Recipe(back=BackMode.MIRROR, base=NONE))
    for a, b in zip(plain.mesh.size, mirror.mesh.size):
        assert a == pytest.approx(b, rel=1e-3)
    assert plain.stats.volume_mm3 == pytest.approx(mirror.stats.volume_mm3, rel=1e-3)


@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.SLAB, Build.LATHE], ids=lambda b: b.value)
def test_G9_separately_built_part_keeps_its_colour_on_the_back(built, kit, build_word):
    """The eye is a DETAIL; built as its own part it keeps its colour all the
    way round, PLAIN back or not."""
    an = kit.analysis("winged")
    kinds = [RegionKind.FILL, RegionKind.DETAIL, RegionKind.DETAIL]
    an = kit.make(an.labels, [kit.GREEN, kit.BLUE, kit.BLUE], kinds)
    recipe = Recipe(back=BackMode.PLAIN, base=NONE, parts=(wings_part(build_word, Layer.MIDDLE),))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("wings",)
    m = result.mesh
    blue = kit.has_colour(m, kit.BLUE)
    assert (blue & (m.vertices[:, 2] > 0)).any() and (blue & (m.vertices[:, 2] < 0)).any()


# ==========================================================================
# Layers of separately built parts
# ==========================================================================
@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.SLAB], ids=lambda b: b.value)
def test_layers_front_parts_sit_toward_plus_z_and_back_parts_toward_minus_z(built, kit, build_word):
    an = kit.analysis("winged")
    centre = {}
    for layer in Layer:
        recipe = Recipe(base=NONE, parts=(wings_part(build_word, layer),))
        result = built(an, recipe)
        assert result.stats.parts_built == ("wings",)
        red = kit.has_colour(result.mesh, kit.RED)
        assert red.any()
        centre[layer] = float(result.mesh.vertices[red, 2].mean())
    assert centre[Layer.FRONT] > centre[Layer.MIDDLE] > centre[Layer.BACK]
    assert centre[Layer.FRONT] > 0 > centre[Layer.BACK]


def test_parts_default_thickness_is_the_natural_choice_for_the_build(build, kit):
    """Part.thickness None = INFLATE -> NORMAL, LATHE -> ROUND, SLAB -> FLAT."""
    an = kit.analysis("winged")
    natural = {Build.INFLATE: Thickness.NORMAL, Build.LATHE: Thickness.ROUND, Build.SLAB: Thickness.FLAT}
    for build_word, word in natural.items():
        implied = build(an, Recipe(parts=(wings_part(build_word, Layer.BACK, thickness=None),)))
        spelled = build(an, Recipe(parts=(wings_part(build_word, Layer.BACK, thickness=word),)))
        assert kit.mesh_bytes(implied.mesh) == kit.mesh_bytes(spelled.mesh), build_word.value


def test_parts_paint_part_changes_nothing(build, kit):
    """Build.PAINT: "this is what every unlisted region is anyway; listing it
    only documents what the region is"."""
    an = kit.analysis("winged")
    plain = build(an, Recipe())
    listed = build(an, Recipe(parts=(Part(name="wings", regions=(2, 3), build=Build.PAINT),)))
    assert kit.mesh_bytes(plain.mesh) == kit.mesh_bytes(listed.mesh)
    assert listed.stats.parts_built == ()


def test_parts_deeper_part_scale_is_never_shallower(built, kit):
    an = kit.analysis("winged")
    depth = [
        built(an, Recipe(base=NONE, parts=(wings_part(Build.INFLATE, Layer.BACK, thickness_scale=s),))).mesh.size[2]
        for s in (0.3, 1.0, 3.0)
    ]
    assert depth[0] <= depth[1] + 1e-4 and depth[1] <= depth[2] + 1e-4


# ==========================================================================
# G10 - skip means gone
# ==========================================================================
def _same_model(kit, skipped, never_drawn):
    """Two builds that should be "the same piece": box and volume agree."""
    voxel = never_drawn.stats.voxel_mm
    for axis, a, b in zip("XYZ", skipped.mesh.size, never_drawn.mesh.size):
        assert abs(a - b) <= 0.02 * b + 0.5 * voxel, f"G10: {axis} size {a:.3f} vs {b:.3f} when never drawn"
    for a, b in zip(skipped.mesh.bounds[0] + skipped.mesh.bounds[1], never_drawn.mesh.bounds[0] + never_drawn.mesh.bounds[1]):
        assert abs(a - b) <= 0.02 * max(never_drawn.mesh.size) + 0.5 * voxel
    assert skipped.stats.volume_mm3 == pytest.approx(never_drawn.stats.volume_mm3, rel=0.03)


@pytest.mark.parametrize("base", [BaseShape.DISC, NONE], ids=lambda b: b.value)
def test_G10_skipped_ground_shadow_is_gone(built, kit, base):
    an = kit.analysis("shadowed")
    recipe = Recipe(base=base, parts=(Part(name="shadow", regions=(2,), build=Build.SKIP),))
    skipped = built(an, recipe)
    kit.check_all(skipped, an, recipe)
    assert kit.GREY not in kit.colour_set(skipped.mesh), "G10: a skipped region gives no colour"
    never_drawn = built(kit.without_region(an, 2), Recipe(base=base))
    _same_model(kit, skipped, never_drawn)
    # ...and it is NOT the piece with the shadow built in (the shadow is wider than the ball)
    with_shadow = built(an, Recipe(base=NONE))
    without_shadow = built(an, Recipe(base=NONE, parts=recipe.parts))
    assert without_shadow.stats.volume_mm3 != pytest.approx(with_shadow.stats.volume_mm3, rel=0.03)


def test_G10_skipped_side_region_is_gone_and_other_ids_still_work(built, kit):
    """Skip the left block (2); the right block (3) is still its own part.
    In the never-drawn twin the right block is region 2."""
    an = kit.analysis("winged")
    recipe = Recipe(
        base=NONE,
        parts=(
            Part(name="gone", regions=(2,), build=Build.SKIP),
            Part(name="wing", regions=(3,), build=Build.SLAB, thickness=Thickness.NORMAL, layer=Layer.BACK),
        ),
    )
    skipped = built(an, recipe)
    kit.check_all(skipped, an, recipe)
    twin = kit.without_region(an, 2)
    twin_recipe = Recipe(
        base=NONE,
        parts=(Part(name="wing", regions=(2,), build=Build.SLAB, thickness=Thickness.NORMAL, layer=Layer.BACK),),
    )
    never_drawn = built(twin, twin_recipe)
    _same_model(kit, skipped, never_drawn)
    assert skipped.stats.parts_built == never_drawn.stats.parts_built == ("wing",)


def test_G10_skipped_detail_is_gone(built, kit):
    an = kit.analysis("face")
    recipe = Recipe(base=NONE, back=BackMode.MIRROR, parts=(Part(name="eye", regions=(2,), build=Build.SKIP),))
    skipped = built(an, recipe)
    kit.check_all(skipped, an, recipe)
    assert kit.BLUE not in kit.colour_set(skipped.mesh)
    never_drawn = built(kit.without_region(an, 2), Recipe(base=NONE, back=BackMode.MIRROR))
    _same_model(kit, skipped, never_drawn)


def test_G10_skipped_colour_shared_with_a_kept_region_may_stay(built, kit):
    """Both side blocks are red; skipping one must not ban red."""
    an = kit.analysis("winged")
    recipe = Recipe(parts=(Part(name="gone", regions=(2,), build=Build.SKIP),))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert kit.RED in kit.colour_set(result.mesh)
    # the model no longer reaches as far left as right
    (x0, _, _), (x1, _, _) = built(an, Recipe(base=NONE, parts=recipe.parts)).mesh.bounds
    full = built(an, Recipe(base=NONE)).mesh.size[0]
    assert (x1 - x0) < 0.9 * full


# ==========================================================================
# G11 - stats (parts_built)
# ==========================================================================
def test_G11_parts_built_lists_separately_built_parts_in_recipe_order(built, kit):
    an = kit.analysis("marker")
    recipe = Recipe(
        parts=(
            Part(name="right", regions=(3,), build=Build.INFLATE, layer=Layer.BACK),
            Part(name="hat", regions=(4,), build=Build.PAINT),
            Part(name="left", regions=(2,), build=Build.SLAB, thickness=Thickness.NORMAL, layer=Layer.FRONT),
        )
    )
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("right", "left")


def test_G11_parts_built_is_empty_without_parts_and_never_lists_skipped_parts(built, kit):
    an = kit.analysis("marker")
    assert built(an).stats.parts_built == ()
    recipe = Recipe(parts=(Part(name="hat", regions=(4,), build=Build.SKIP),))
    assert built(an, recipe).stats.parts_built == ()


def test_G11_two_separate_blobs_stats_are_recomputed_from_the_mesh(built, kit):
    an = kit.analysis("two_blobs")
    for recipe in (Recipe(base=NONE), Recipe()):
        result = built(an, recipe)
        kit.check_G11(result)
        assert result.stats.components == kit.components_by_point(result.mesh.faces)


# ==========================================================================
# G12 - it always works on real drawings
# ==========================================================================
# Radius 3 is the promised limit: every style x thickness x stand.  Radius 4
# and 6: every style x thickness, the stand taking turns.
_G12_CIRCLES = [
    (radius, style, thickness, base)
    for radius in (3, 4, 6)
    for i, style in enumerate(Style)
    for j, thickness in enumerate(THICKNESS_ORDER)
    for k, base in enumerate(BaseShape)
    if radius == 3 or k == (i + j) % 3
]


@pytest.mark.parametrize(
    "radius, style, thickness, base",
    _G12_CIRCLES,
    ids=[f"{r}-{s.value}-{t.value}-{b.value}" for r, s, t, b in _G12_CIRCLES],
)
def test_G12_small_circles_always_build(built, kit, radius, style, thickness, base):
    an = kit.analysis(f"disc{radius}")
    recipe = Recipe(style=style, thickness=thickness, base=base)
    result = built(an, recipe)  # must not raise
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize(
    "dx, dy",
    [(0, 0), (-4, -2), (4, -2), (-4, 2), (4, 2), (0, -2), (0, 2), (-4, 0), (4, 0)],
    ids=["centre", "top-left", "top-right", "bottom-left", "bottom-right", "top", "bottom", "left", "right"],
)
def test_G12_circle_of_radius_3_builds_anywhere_on_the_raster(built, kit, dx, dy):
    """15 x 11 raster; the circle touches the raster's edge in most positions."""
    an = kit.a_disc(3, dx=dx, dy=dy, size=(11, 15))
    for recipe in (Recipe(), Recipe(base=NONE), Recipe(style=Style.PAWN, base=NONE)):
        kit.check_all(built(an, recipe), an, recipe)


@pytest.mark.parametrize(
    "tuning",
    [
        Tuning(thickness_scale=0.1),
        Tuning(thickness_scale=3.0),
        Tuning(smooth=0),
        Tuning(smooth=10),
        Tuning(height_mm=5.0, base_height_mm=0.5),
        Tuning(height_mm=500.0, base_height_mm=100.0),
        Tuning(height_mm=200.0, base_height_mm=100.0, base_scale=3.0),
        Tuning(base_scale=0.5),
        Tuning(base_scale=3.0),
        Tuning(thickness_scale=0.1, smooth=10, base_scale=0.5, height_mm=5.0),
    ],
    ids=lambda t: "-".join(f"{k}={v}" for k, v in t.model_dump(exclude_defaults=True).items()),
)
def test_G12_extreme_tuning_still_builds(built, kit, tuning):
    an = kit.analysis("disc3")
    for style, thickness, base in (
        (Style.FIGURE, Thickness.NORMAL, BaseShape.DISC),
        (Style.TOKEN, Thickness.FLAT, NONE),
        (Style.PAWN, Thickness.FLAT, BaseShape.SQUARE),
    ):
        recipe = Recipe(style=style, thickness=thickness, base=base, tuning=tuning)
        kit.check_all(built(an, recipe), an, recipe)


def test_G12_circle_inside_a_bigger_many_coloured_drawing(built, kit):
    """The filled circle may be made of several non-skipped regions."""
    for name in ("grid32", "full8", "full16", "face", "two_blobs"):
        an = kit.analysis(name)
        for recipe in (Recipe(), Recipe(style=Style.TOKEN, thickness=Thickness.FLAT, base=NONE)):
            kit.check_all(built(an, recipe), an, recipe)


def test_G12_minimum_raster_size(built, kit):
    an = kit.analysis("full8")  # 8 x 8, the smallest raster an analysis may have
    for style in Style:
        recipe = Recipe(style=style)
        kit.check_all(built(an, recipe), an, recipe)


# ==========================================================================
# Forgiving the recipe
# ==========================================================================
def test_forgiving_unknown_region_id_is_ignored_with_a_warning(built, kit):
    an = kit.analysis("winged")  # regions 1..3
    recipe = Recipe(parts=(wings_part(Build.SLAB, Layer.BACK, regions=(2, 3, 17)),))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert len(result.warnings) >= 1
    assert result.stats.parts_built == ("wings",)
    clean = built(an, Recipe(parts=(wings_part(Build.SLAB, Layer.BACK, regions=(2, 3)),)))
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(clean.mesh), "an unknown id must simply be ignored"


@pytest.mark.parametrize("build_word", list(Build), ids=lambda b: b.value)
def test_forgiving_part_left_with_no_regions_is_ignored_with_a_warning(built, kit, build_word):
    an = kit.analysis("face")  # regions 1..3
    recipe = Recipe(parts=(Part(name="ghost", regions=(9, 31), build=build_word),))
    result = built(an, recipe)  # in particular: SKIP of unknown ids is not "everything skipped"
    kit.check_all(result, an, recipe)
    assert len(result.warnings) >= 1
    assert "ghost" not in result.stats.parts_built
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(built(an, Recipe()).mesh)


def test_forgiving_region_in_two_parts_first_part_keeps_it_skip_first(built, kit):
    an = kit.analysis("winged")
    gone = Part(name="gone", regions=(2, 3), build=Build.SKIP)
    recipe = Recipe(parts=(gone, wings_part(Build.SLAB, Layer.BACK)))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert len(result.warnings) >= 1
    assert kit.RED not in kit.colour_set(result.mesh), "the first part (SKIP) keeps the regions"
    assert result.stats.parts_built == ()
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(built(an, Recipe(parts=(gone,))).mesh)


def test_forgiving_region_in_two_parts_first_part_keeps_it_skip_second(built, kit):
    an = kit.analysis("winged")
    gone = Part(name="gone", regions=(2, 3), build=Build.SKIP)
    recipe = Recipe(parts=(wings_part(Build.SLAB, Layer.BACK), gone))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert len(result.warnings) >= 1
    assert kit.RED in kit.colour_set(result.mesh), "the first part (SLAB) keeps the regions"
    assert result.stats.parts_built == ("wings",)
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(built(an, Recipe(parts=(wings_part(Build.SLAB, Layer.BACK),))).mesh)


def test_forgiving_region_in_two_parts_partial_overlap(built, kit):
    """Part one takes region 2; part two lists 2 and 3 and so keeps only 3."""
    an = kit.analysis("winged")
    recipe = Recipe(
        base=NONE,
        parts=(
            Part(name="gone", regions=(2,), build=Build.SKIP),
            Part(name="wing", regions=(2, 3), build=Build.SLAB, thickness=Thickness.NORMAL, layer=Layer.BACK),
        ),
    )
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert len(result.warnings) >= 1
    assert result.stats.parts_built == ("wing",)
    clean = Recipe(
        base=NONE,
        parts=(
            Part(name="gone", regions=(2,), build=Build.SKIP),
            Part(name="wing", regions=(3,), build=Build.SLAB, thickness=Thickness.NORMAL, layer=Layer.BACK),
        ),
    )
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(built(an, clean).mesh)


def _hairy(kit) -> SketchAnalysis:
    """Red ball (1) with a one-pixel-wide blue hair (2) and a lone yellow
    pixel beside it (3)."""
    lab = np.zeros((26, 21), dtype=np.uint8)
    lab[kit.disc_mask(26, 21, 10, 15, 8)] = 1
    lab[2:7, 10] = 2
    lab[3, 17] = 3
    return kit.make(lab, [kit.RED, kit.BLUE, kit.YELLOW])


@pytest.mark.parametrize("layer", list(Layer), ids=lambda v: v.value)
@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.LATHE, Build.SLAB], ids=lambda b: b.value)
def test_forgiving_part_too_thin_to_survive_is_dropped_not_fatal(built, kit, build_word, layer):
    an = _hairy(kit)
    recipe = Recipe(
        parts=(
            Part(name="hair", regions=(2,), build=build_word, thickness=Thickness.FLAT, thickness_scale=0.1, layer=layer),
            Part(name="speck", regions=(3,), build=build_word, thickness=Thickness.FLAT, thickness_scale=0.1, layer=layer),
        ),
        tuning=Tuning(thickness_scale=0.1),
    )
    result = built(an, recipe)  # never an error
    kit.check_all(result, an, recipe)
    dropped = [name for name in ("hair", "speck") if name not in result.stats.parts_built]
    if dropped:
        assert len(result.warnings) >= 1, f"parts {dropped} vanished without a note in warnings"


@pytest.mark.parametrize("layer", list(Layer), ids=lambda v: v.value)
@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.LATHE, Build.SLAB], ids=lambda b: b.value)
@pytest.mark.parametrize("shape", ["squares-apart", "discs-apart", "squares-touching-at-a-corner", "discs-touching-at-a-point"])
def test_forgiving_a_part_is_built_or_its_regions_are_painted_on_the_body_never_lost(built, kit, shape, build_word, layer):
    """"a separately built part is too small/thin to survive -> it is dropped
    and its regions are painted on the body instead".  A red block as big as
    the green body is listed as a part: it is either built (and keeps its own
    colour, G9) or dropped with a note - and then it is part of the body.
    Either way its colour is on the model."""
    lab = np.zeros((22, 40), dtype=np.uint8)
    if shape == "squares-apart":
        lab[4:17, 4:17] = 1
        lab[4:17, 22:35] = 2
    elif shape == "discs-apart":
        lab[kit.disc_mask(22, 40, 10, 10, 7)] = 1
        lab[kit.disc_mask(22, 40, 28, 10, 7)] = 2
    elif shape == "squares-touching-at-a-corner":
        lab = _NASTY["two-squares-of-two-regions-touching-at-a-corner"]
    else:
        lab = _NASTY["two-discs-of-two-regions-touching-at-one-point"]
    an = kit.make(lab, [kit.GREEN, kit.RED])
    recipe = Recipe(base=NONE, parts=(Part(name="other", regions=(2,), build=build_word, layer=layer),))
    result = built(an, recipe)
    if "other" not in result.stats.parts_built:
        assert len(result.warnings) >= 1, "a part that is dropped must be mentioned in warnings"
    used = kit.colour_set(result.mesh)
    assert kit.RED in used and kit.GREEN in used, (
        f"the part's region is gone from the model (colours {sorted(used)}, parts_built {result.stats.parts_built}, "
        f"warnings {list(result.warnings)[:2]})"
    )
    kit.check_all(result, an, recipe)


def test_forgiving_clean_recipe_on_a_clean_drawing_builds_all_its_parts(built, kit):
    """The other side of the coin: nothing to forgive, every part is built."""
    an = kit.analysis("winged")
    recipe = Recipe(parts=(wings_part(Build.INFLATE, Layer.BACK),))
    result = built(an, recipe)
    assert result.stats.parts_built == ("wings",)


# ==========================================================================
# Errors
# ==========================================================================
def _bad_analyses(kit):
    good = kit.analysis("disc6")
    duck = types.SimpleNamespace(
        width=good.width, height=good.height, labels=good.labels, regions=good.regions,
        background_color=good.background_color, warnings=(),
    )
    return [
        None,
        {},
        good.model_dump(),
        [],
        "sketch.png",
        b"\x89PNG",
        42,
        3.5,
        True,
        np.array(good.labels),
        good.labels.tolist(),
        Recipe(),
        SketchAnalysis,
        object(),
        duck,
        good.regions,
    ]


def test_error_analysis_of_the_wrong_type_is_a_shape_input_error(build, kit):
    for bad in _bad_analyses(kit):
        with pytest.raises(ShapeInputError):
            build(bad)
        with pytest.raises(ShapeInputError):
            build(bad, Recipe())


def test_error_recipe_of_the_wrong_type_is_a_shape_input_error(build, kit):
    an = kit.analysis("disc6")
    bad_recipes = [
        {},
        {"style": "pawn"},
        Recipe().model_dump(),
        Recipe().model_dump_json(),
        "pawn",
        b"{}",
        1,
        0,
        False,
        2.5,
        [],
        (Part(regions=(1,), build=Build.INFLATE),),
        Part(regions=(1,), build=Build.INFLATE),
        Tuning(),
        Style.PAWN,
        Recipe,
        an,
        object(),
    ]
    for bad in bad_recipes:
        with pytest.raises(ShapeInputError):
            build(an, bad)


def test_error_both_arguments_wrong_is_still_a_shape_input_error(build):
    with pytest.raises(ShapeInputError):
        build(None, {})


def test_error_shape_input_error_is_catchable_as_the_project_error(build):
    with pytest.raises(Sketch2PieceError):
        build("not an analysis")


def test_error_every_region_skipped_is_a_shape_empty_error(build, kit):
    with pytest.raises(ShapeEmptyError):
        build(kit.analysis("disc8"), Recipe(parts=(Part(name="all", regions=(1,), build=Build.SKIP),)))
    with pytest.raises(ShapeEmptyError):
        build(kit.analysis("winged"), Recipe(parts=(Part(name="all", regions=(1, 2, 3), build=Build.SKIP),)))
    with pytest.raises(ShapeEmptyError):
        build(
            kit.analysis("winged"),
            Recipe(
                base=NONE,
                parts=(
                    Part(name="a", regions=(1,), build=Build.SKIP),
                    Part(name="b", regions=(3, 2), build=Build.SKIP),
                ),
            ),
        )


def test_error_skip_listed_first_wins_so_everything_is_skipped(build, kit):
    """Region 1 is in a SKIP part first and an INFLATE part second: the first
    part keeps it, so nothing is left."""
    recipe = Recipe(
        parts=(
            Part(name="gone", regions=(1,), build=Build.SKIP),
            Part(name="body", regions=(1,), build=Build.INFLATE),
        )
    )
    with pytest.raises(ShapeEmptyError):
        build(kit.analysis("disc8"), recipe)


def test_error_skip_listed_second_loses_so_the_piece_is_built(built, kit):
    an = kit.analysis("disc8")
    recipe = Recipe(
        parts=(
            Part(name="body", regions=(1,), build=Build.PAINT),
            Part(name="gone", regions=(1,), build=Build.SKIP),
        )
    )
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert kit.RED in kit.colour_set(result.mesh)


def test_error_shape_empty_error_is_catchable_as_the_project_error(build, kit):
    with pytest.raises(Sketch2PieceError):
        build(kit.analysis("disc6"), Recipe(parts=(Part(regions=(1,), build=Build.SKIP),)))


# ==========================================================================
# Inputs are never modified; nothing is written to disk
# ==========================================================================
def test_inputs_are_not_modified(build, kit):
    an = kit.analysis("winged")
    recipe = Recipe(
        style=Style.TOKEN,
        parts=(wings_part(Build.INFLATE, Layer.FRONT, regions=(3, 2, 20)), Part(name="x", regions=(2,), build=Build.SKIP)),
        tuning=Tuning(smooth=4, paint_outlines=False),
    )
    labels_before = an.labels.tobytes()
    snapshot = (an.width, an.height, an.regions, an.background_color, an.warnings)
    recipe_before = recipe.model_dump_json()
    build(an, recipe)
    assert an.labels.tobytes() == labels_before
    assert not an.labels.flags.writeable
    assert (an.width, an.height, an.regions, an.background_color, an.warnings) == snapshot
    assert recipe.model_dump_json() == recipe_before


def test_inputs_are_not_modified_when_an_error_is_raised(build, kit):
    an = kit.analysis("disc6")
    recipe = Recipe(parts=(Part(regions=(1,), build=Build.SKIP),))
    labels_before, recipe_before = an.labels.tobytes(), recipe.model_dump_json()
    with pytest.raises(ShapeEmptyError):
        build(an, recipe)
    assert an.labels.tobytes() == labels_before and recipe.model_dump_json() == recipe_before


def test_result_arrays_are_read_only(built, kit):
    m = built(kit.analysis("disc6")).mesh
    for array in (m.vertices, m.faces, m.colors):
        assert not array.flags.writeable


def test_nothing_is_written_to_disk(build, kit, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build(kit.analysis("disc6"), Recipe(parts=(Part(name="p", regions=(1,), build=Build.INFLATE),)))
    assert list(tmp_path.iterdir()) == []


# ==========================================================================
# "Nothing else may escape, whatever the label map looks like"
# ==========================================================================
def _awkward_maps():
    """name -> (labels, has_circle).  ``has_circle`` is True when the map
    contains a filled circle of radius >= 3 (G12).  Since revision 3 every one
    of these maps must build: G17 says a feature too thin for the grid is
    built at the thinnest size the grid can hold, and ShapeEmptyError is left
    for "every region is skipped" alone."""
    rng = np.random.default_rng(20261231)
    z = lambda h=16, w=16: np.zeros((h, w), dtype=np.uint8)  # noqa: E731
    maps: dict = {}

    lab = z(); lab[8, 2:14] = 1; maps["horizontal-line"] = (lab, False)
    lab = z(); lab[2:14, 8] = 1; maps["vertical-line"] = (lab, False)
    maps["diagonal-line"] = (np.eye(16, dtype=np.uint8), False)
    lab = z(); lab[8, 1:15] = 1; lab[1:15, 8] = 2; maps["cross-of-two-lines"] = (lab, False)
    lab = z(); lab[7, 7] = 1; maps["single-pixel"] = (lab, False)
    lab = z(8, 8); lab[0, 0] = 1; maps["corner-pixel-on-smallest-raster"] = (lab, False)
    lab = z(); lab[7:9, 7:9] = 1; maps["two-by-two-block"] = (lab, False)
    yy, xx = np.mgrid[0:16, 0:16]
    maps["checkerboard"] = (((yy + xx) % 2).astype(np.uint8), False)
    maps["checkerboard-of-two-regions"] = ((1 + (yy + xx) % 2).astype(np.uint8), True)
    lab = z(); lab[2:14, 2:14] = 1; lab[3:13, 3:13] = 0; maps["thin-frame"] = (lab, False)
    lab = z(); lab[2:14, 2:14] = 1; lab[5:11, 5:11] = 0; maps["thick-frame-with-a-hole"] = (lab, False)
    maps["noise-on-off"] = ((rng.random((16, 16)) < 0.5).astype(np.uint8), False)
    maps["noise-dust"] = ((rng.random((20, 20)) < 0.06).astype(np.uint8), False)
    maps["noise-five-regions"] = (rng.integers(0, 6, size=(16, 16)).astype(np.uint8), False)
    full = rng.integers(1, 33, size=(16, 16)).astype(np.uint8)
    full.ravel()[:32] = np.arange(1, 33)
    maps["noise-32-regions-no-background"] = (full, True)
    maps["stripes-no-background"] = ((1 + (yy // 2) % 3).astype(np.uint8), True)
    lab = z(40, 8); lab[1:39, 4] = 1; maps["hair-on-a-tall-raster"] = (lab, False)
    lab = z(8, 40); lab[3:5, 1:39] = 1; maps["strip-on-a-wide-raster"] = (lab, False)
    ring = (xx - 7.5) ** 2 + (yy - 7.5) ** 2
    maps["one-pixel-ring"] = (((ring <= 49) & (ring >= 36)).astype(np.uint8), False)
    lab = z(); lab[0, :] = 1; lab[-1, :] = 1; lab[:, 0] = 1; lab[:, -1] = 1; maps["border-of-the-raster"] = (lab, False)
    lab = z(24, 24); lab[2:22, 2:22] = 1; lab[4:20:2, 4:20] = 2; maps["comb-of-lines-in-a-block"] = (lab, True)
    return maps


_AWKWARD = _awkward_maps()
_AWKWARD_RECIPES = {
    "default": Recipe(),
    "token-flat-no-stand": Recipe(style=Style.TOKEN, thickness=Thickness.FLAT, base=NONE),
    "pawn-round-square-smooth10": Recipe(
        style=Style.PAWN, thickness=Thickness.ROUND, base=BaseShape.SQUARE, back=BackMode.MIRROR, tuning=Tuning(smooth=10)
    ),
}


def _colours_for(n: int):
    return [((53 * i) % 256, (97 * i + 40) % 256, (193 * i + 80) % 256) for i in range(1, n + 1)]


@pytest.mark.parametrize("recipe_name", list(_AWKWARD_RECIPES))
@pytest.mark.parametrize("map_name", list(_AWKWARD))
def test_awkward_label_maps_always_give_a_model_G17(build, kit, map_name, recipe_name):
    """Lines, dust, single pixels, rings, noise: nothing is skipped, so there
    is always something to build - "too thin" is no longer a reason for
    ShapeEmptyError - and the model keeps every guarantee, G17 included."""
    labels, _ = _AWKWARD[map_name]
    an = kit.make(labels, _colours_for(int(labels.max())))
    recipe = _AWKWARD_RECIPES[recipe_name]
    try:
        result = build(an, recipe)
    except ShapeEmptyError as error:
        pytest.fail(f"ShapeEmptyError although no region is skipped (G17: too thin is no longer a reason): {error}")
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("map_name", ["noise-five-regions", "noise-32-regions-no-background", "comb-of-lines-in-a-block"])
def test_awkward_label_maps_with_mixed_kinds_and_parts(build, kit, map_name):
    """Same maps, but most regions are OUTLINE / DETAIL and the recipe lists
    odd parts.  Only region 1 is FILL."""
    labels, _ = _AWKWARD[map_name]
    n = int(labels.max())
    kinds = [RegionKind.FILL] + [(RegionKind.OUTLINE, RegionKind.DETAIL)[i % 2] for i in range(n - 1)]
    an = kit.make(labels, _colours_for(n), kinds)
    recipe = Recipe(
        back=BackMode.PLAIN,
        parts=(
            Part(name="a", regions=(2, 3), build=Build.SLAB, layer=Layer.FRONT),
            Part(name="b", regions=(3, 4, 30), build=Build.LATHE, layer=Layer.BACK),
            Part(name="c", regions=(5,), build=Build.SKIP),
            Part(name="d", regions=(1,), build=Build.PAINT),
        ),
        tuning=Tuning(paint_outlines=False),
    )
    result = build(an, recipe)  # only region 5 is skipped: there is always something left to build
    kit.check_all(result, an, recipe)


def test_awkward_all_regions_claimed_by_separate_parts(build, kit):
    """No region is left for the main body ('body' is always attempted)."""
    an = kit.analysis("winged")
    for layer in Layer:
        recipe = Recipe(
            parts=(
                Part(name="middle", regions=(1,), build=Build.LATHE, layer=layer),
                wings_part(Build.SLAB, layer),
            )
        )
        result = build(an, recipe)  # G12: the drawing contains a big filled circle
        kit.check_all(result, an, recipe)


# ==========================================================================
# The revision-2 checks themselves, tried on a piece built by hand
# ==========================================================================
def _hand_built(kit, defect: str | None = None):
    """A drawing (blue 14 x 20 block with a yellow DETAIL square) and a model
    of it made by hand: a box on a square stand, with a ring of points half-way
    back so that some vertices are side-on.  ``defect`` breaks one rule."""
    lab = np.zeros((24, 18), dtype=np.uint8)
    lab[2:22, 2:16] = 1
    lab[6:10, 6:10] = 2
    an = kit.make(lab, [kit.BLUE, kit.YELLOW], [RegionKind.FILL, RegionKind.DETAIL])
    recipe = Recipe(base=BaseShape.SQUARE)
    height, stand_top = 40.0, 3.2
    pixel = (height - stand_top) / 20.0
    if defect == "pixel_mm":
        pixel *= 1.2
    half_w, r = 7 * pixel, max(0.5 * 0.85 * 14 * pixel, 0.18 * height)
    stand_x = r * (1.3 if defect == "stand too wide" else 1.0)
    stand_z = r * (0.8 if defect == "stand too narrow" else 1.0)

    def box(x, y0, y1, z, colour):
        ring = [(-x, y0), (x, y0), (x, y1), (-x, y1)]
        v = [(px, py, pz) for pz in (z, 0.0, -z) for px, py in ring]  # front ring 0-3, middle 4-7, back 8-11
        f = [(0, 1, 2), (0, 2, 3), (8, 10, 9), (8, 11, 10)]
        for layer in (0, 4):
            for i in range(4):
                a, b = layer + i, layer + (i + 1) % 4
                f += [(a, a + 4, b + 4), (a, b + 4, b)]
        return np.array(v, dtype=np.float32), np.array(f, dtype=np.int32), np.tile(np.array(colour, dtype=np.uint8), (12, 1))

    bv, bf, bc = box(half_w, stand_top, height, 5.0, kit.BLUE)
    sv, sf, sc = box(stand_x, 0.0, stand_top, stand_z, STAND_COLOUR)
    sv[:, 0] = np.sign(sv[:, 0]) * stand_x
    bc[3] = kit.YELLOW  # one front corner shows the detail colour
    if defect == "detail on the rim":
        bc[5] = kit.YELLOW  # a point of the middle ring: side-on
    if defect == "detail on a plain back":
        bc[9] = kit.YELLOW
    if defect == "stray vertex colour":
        bc[0] = (1, 2, 3)
    vertices, colors = np.concatenate([bv, sv]), np.concatenate([bc, sc])
    faces = np.concatenate([bf, sf + 12])
    if defect == "hole":
        faces = faces[1:]
    if defect == "inside out":
        faces = faces[:, ::-1]
    texture = np.zeros((256, 256, 3), dtype=np.uint8)  # black = unused area
    texture[0:64, 0:64] = kit.BLUE
    texture[0:64, 64:128] = kit.YELLOW
    texture[0:64, 128:192] = STAND_COLOUR
    spot = {kit.BLUE: (0.125, 0.125), kit.YELLOW: (0.375, 0.125), STAND_COLOUR: (0.625, 0.125), (1, 2, 3): (0.125, 0.125)}
    uvs = np.array([[spot[tuple(int(c) for c in colors[i])] for i in tri] for tri in faces], dtype=np.float32)
    if defect == "texture shows an unused area":
        uvs[0, 0] = (0.9, 0.9)
    if defect == "texture disagrees with the vertex colours":
        uvs[:] = spot[STAND_COLOUR]
    if defect == "texture of the wrong size":
        texture = texture[:128, :128]
        uvs = np.minimum(uvs * 2.0, 1.0).astype(np.float32)
    mesh = Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=uvs, texture=texture)
    counts = kit.edge_use_counts(mesh.faces)
    stats = ShapeStats(
        vertex_count=mesh.vertex_count,
        face_count=mesh.face_count,
        size_mm=mesh.size,
        volume_mm3=abs(kit.signed_volume(mesh.vertices, mesh.faces)) * (1.05 if defect == "volume" else 1.0),
        components=3 if defect == "components" else kit.components_by_point(mesh.faces),
        watertight=bool((counts == 2).all()) if defect != "watertight flag" else False,
        pixel_mm=pixel,
        voxel_mm=pixel * (1.5 if defect == "grid coarser than a step" else 0.5),
        parts_built=("ghost",) if defect == "parts_built" else (),
    )
    return ShapeResult(mesh=mesh, stats=stats), an, recipe


def test_selfcheck_a_correct_hand_built_piece_passes_every_check(kit):
    result, an, recipe = _hand_built(kit)
    kit.check_all(result, an, recipe)
    normals, defined = kit.vertex_normals(result.mesh.vertices, result.mesh.faces)
    assert defined.all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.allclose(normals[4:8, 2], 0.0, atol=1e-9), "the middle ring of the box is side-on"
    assert (normals[0:4, 2] > 0.25).all() and (normals[8:12, 2] < -0.25).all()
    assert kit.contains_filled_circle(an, recipe, 6.0) and not kit.contains_filled_circle(an, recipe, 7.5)
    assert kit.live_bbox_px(an, recipe) == (14, 20)
    assert kit.stand_height(recipe) == pytest.approx(3.2)


@pytest.mark.parametrize(
    "defect, rule",
    [
        ("hole", "G1"),
        ("watertight flag", "G1"),
        ("inside out", "G2"),
        ("volume", "G2"),
        ("stray vertex colour", "G4"),
        ("stand too wide", "G8"),
        ("stand too narrow", "G8"),
        ("detail on a plain back", "G9"),
        ("components", "G11"),
        ("detail on the rim", "G13"),
        ("texture shows an unused area", "G14"),
        ("texture disagrees with the vertex colours", "G14"),
        ("texture of the wrong size", "G14"),
        ("pixel_mm", "G15"),
        ("grid coarser than a step", "G15"),
        ("parts_built", "parts_built"),
    ],
)
def test_selfcheck_each_defect_of_a_hand_built_piece_is_caught(kit, defect, rule):
    result, an, recipe = _hand_built(kit, defect)
    with pytest.raises(AssertionError) as caught:
        kit.check_all(result, an, recipe)
    assert rule in str(caught.value), f"the {defect!r} defect must be reported as {rule}: {caught.value}"


def test_selfcheck_filled_circle_finder(kit):
    recipe = Recipe()
    for r in (3, 6, 10):
        an = kit.a_disc(r)
        assert kit.contains_filled_circle(an, recipe, r)
        assert not kit.contains_filled_circle(an, recipe, r + 1.5)
    ring = kit.analysis("face")  # yellow disc of radius 10.5 inside a black ring
    skip_fill = Recipe(parts=(Part(regions=(1,), build=Build.SKIP),))
    assert kit.contains_filled_circle(ring, recipe, 12) and not kit.contains_filled_circle(ring, skip_fill, 3)


# ==========================================================================
# The Mesh model: texture and UVs (contracts/mesh.py)
# ==========================================================================
_TRI_V = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
_TRI_F = [[0, 1, 2], [1, 3, 2]]
_TRI_C = [[10, 20, 30]] * 4
_TRI_UV = [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]


def _texture(h=16, w=16):
    return (np.arange(h * w * 3, dtype=np.int64).reshape(h, w, 3) % 256).astype(np.uint8)


def _mesh(**changes) -> Mesh:
    return Mesh(**{"vertices": _TRI_V, "faces": _TRI_F, "colors": _TRI_C, **changes})


def test_mesh_without_a_texture_has_neither_texture_nor_uvs():
    m = _mesh()
    assert m.texture is None and m.corner_uvs is None and m.has_texture is False
    m = _mesh(texture=None, corner_uvs=None)
    assert m.has_texture is False


def test_mesh_with_a_texture_stores_read_only_copies_of_the_right_type():
    texture = _texture(16, 32)
    uvs = np.array(_TRI_UV, dtype=np.float64)
    m = _mesh(texture=texture, corner_uvs=uvs)
    assert m.has_texture is True
    assert m.texture.dtype == np.uint8 and m.texture.shape == (16, 32, 3)
    assert m.corner_uvs.dtype == np.float32 and m.corner_uvs.shape == (2, 3, 2)
    assert np.array_equal(m.texture, texture) and np.array_equal(m.corner_uvs, uvs.astype(np.float32))
    assert not m.texture.flags.writeable and not m.corner_uvs.flags.writeable
    assert not np.shares_memory(m.texture, texture) and not np.shares_memory(m.corner_uvs, uvs)
    texture[0, 0] = 255
    uvs[0, 0] = 0.5
    assert tuple(m.texture[0, 0]) == (0, 1, 2) and tuple(m.corner_uvs[0, 0]) == (0.0, 0.0), "later changes to the input do not reach the mesh"
    with pytest.raises(ValueError):
        m.texture[0, 0, 0] = 9
    with pytest.raises(ValueError):
        m.corner_uvs[0, 0, 0] = 0.5
    with pytest.raises(Exception):
        m.texture = None  # frozen


def test_mesh_texture_and_uvs_may_be_given_as_lists():
    m = _mesh(texture=_texture().tolist(), corner_uvs=_TRI_UV)
    assert m.has_texture and m.texture.dtype == np.uint8 and m.corner_uvs.dtype == np.float32


@pytest.mark.parametrize("which", ["texture", "corner_uvs"])
def test_mesh_texture_and_uvs_come_together(which):
    given = {"texture": _texture()} if which == "texture" else {"corner_uvs": _TRI_UV}
    with pytest.raises(ValueError):
        _mesh(**given)


@pytest.mark.parametrize("h, w, ok", [(16, 16, True), (15, 16, False), (16, 15, False), (4096, 16, True), (16, 4096, True), (4097, 16, False), (16, 4097, False), (17, 300, True)])
def test_mesh_texture_size_limits(h, w, ok):
    from contracts.mesh import MAX_TEXTURE, MIN_TEXTURE

    assert (MIN_TEXTURE, MAX_TEXTURE) == (16, 4096)
    texture = np.zeros((h, w, 3), dtype=np.uint8)
    if ok:
        assert _mesh(texture=texture, corner_uvs=_TRI_UV).texture.shape == (h, w, 3)
    else:
        with pytest.raises(ValueError):
            _mesh(texture=texture, corner_uvs=_TRI_UV)


@pytest.mark.parametrize(
    "texture",
    [
        np.zeros((16, 16), dtype=np.uint8),
        np.zeros((16, 16, 4), dtype=np.uint8),
        np.zeros((16, 16, 1), dtype=np.uint8),
        np.zeros((0, 16, 3), dtype=np.uint8),
        np.full((16, 16, 3), 256, dtype=np.int64),
        np.full((16, 16, 3), -1, dtype=np.int64),
        np.full((16, 16, 3), 0.5),
        np.full((16, 16, 3), np.nan),
        "picture.png",
        b"\x00" * 768,
        {"pixels": []},
        [[["red", "green", "blue"]] * 16] * 16,
    ],
    ids=["two axes", "four channels", "one channel", "empty", "above 255", "negative", "fractions", "NaN", "text", "bytes", "dict", "words"],
)
def test_mesh_refuses_a_malformed_texture(texture):
    with pytest.raises(ValueError):
        _mesh(texture=texture, corner_uvs=_TRI_UV)


def _uv(**change):
    uv = np.array(_TRI_UV, dtype=np.float64)
    for (i, j, k), value in change.get("at", {}).items():
        uv[i, j, k] = value
    return uv


@pytest.mark.parametrize(
    "uvs",
    [
        _uv(at={(0, 0, 0): -0.01}),
        _uv(at={(1, 2, 1): 1.01}),
        _uv(at={(0, 1, 0): np.nan}),
        _uv(at={(0, 1, 0): np.inf}),
        np.zeros((1, 3, 2)),
        np.zeros((3, 3, 2)),
        np.zeros((2, 3, 3)),
        np.zeros((2, 2, 2)),
        np.zeros((2, 6)),
        np.zeros(12),
        "uvs",
        [[["a", "b"]] * 3] * 2,
    ],
    ids=["below 0", "above 1", "NaN", "infinite", "a row short", "a row too many", "three numbers", "two corners", "flat rows", "flat", "text", "words"],
)
def test_mesh_refuses_malformed_uvs(uvs):
    with pytest.raises(ValueError):
        _mesh(texture=_texture(), corner_uvs=uvs)


def test_mesh_uvs_may_touch_zero_and_one_exactly():
    m = _mesh(texture=_texture(), corner_uvs=_TRI_UV)
    assert float(m.corner_uvs.min()) == 0.0 and float(m.corner_uvs.max()) == 1.0


# ==========================================================================
# G1 (revision 2) - watertight even where bits of the drawing touch at a point
# ==========================================================================
def _round(h, w, cx, cy, r, sharp=False):
    """A filled circle; ``sharp`` = its outermost pixel on each side is single."""
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + (0 if sharp else r)


def _nasty_maps() -> dict:
    """Label maps full of single-point contacts.  Each contains a filled
    circle of radius 3 pixels or more, so each must build (G12)."""
    blank = lambda h, w: np.zeros((h, w), dtype=np.uint8)  # noqa: E731
    maps: dict = {}
    h, w = 20, 32
    a, b = _round(h, w, 8, 8, 6, sharp=True), _round(h, w, 21, 9, 6, sharp=True)
    assert a[8, 14] and b[9, 15] and not a[9, 14] and not a[8, 15] and not b[8, 15] and not b[9, 14]
    lab = blank(h, w); lab[a | b] = 1; maps["two-discs-touching-at-one-point"] = lab
    lab = blank(h, w); lab[a] = 1; lab[b] = 2; maps["two-discs-of-two-regions-touching-at-one-point"] = lab
    b = _round(h, w, 21, 8, 6, sharp=True)
    lab = blank(h, w); lab[a | b] = 1; maps["two-discs-joined-by-a-one-pixel-neck"] = lab
    lab = blank(22, 22); lab[2:11, 2:11] = 1; lab[11:20, 11:20] = 1; maps["two-squares-touching-at-a-corner"] = lab
    lab = blank(22, 22); lab[2:11, 2:11] = 1; lab[11:20, 11:20] = 2; maps["two-squares-of-two-regions-touching-at-a-corner"] = lab
    lab = blank(24, 24); lab[_round(24, 24, 8, 15, 6, sharp=True)] = 1
    for k in range(5):
        lab[14 - k, 15 + k] = 1
    maps["staircase-of-diagonal-single-pixels"] = lab
    lab = blank(17, 34); lab[_round(17, 34, 7, 8, 5)] = 1; lab[_round(17, 34, 26, 8, 5)] = 1; lab[8, 12:22] = 1
    maps["dumbbell-with-a-one-pixel-bridge"] = lab
    rng = np.random.default_rng(15)
    lab = (rng.random((24, 24)) < 0.5).astype(np.uint8); lab[_round(24, 24, 12, 12, 5)] = 1
    maps["noise-round-a-disc"] = lab
    yy, xx = np.mgrid[0:22, 0:22]
    lab = ((yy + xx) % 2).astype(np.uint8); lab[_round(22, 22, 10, 10, 5)] = 1
    maps["checkerboard-round-a-disc"] = lab
    lab = blank(22, 22); lab[2:20, 2:20] = 1; lab[8, 8] = 0; lab[9, 9] = 0; lab[13, 6] = 0; lab[12, 7] = 0; lab[11, 8] = 0
    maps["block-with-holes-touching-at-their-corners"] = lab
    lab = blank(26, 26); lab[_round(26, 26, 12, 12, 6)] = 1; lab[12, 19:25] = 1; lab[1:6, 12] = 1
    for k in range(5):
        lab[19 + k, 19 + k] = 1
    maps["disc-with-one-pixel-hairs"] = lab
    noisy = rng.integers(0, 5, size=(22, 22)).astype(np.uint8); noisy[_round(22, 22, 11, 11, 4)] = 1
    maps["noise-of-four-regions-round-a-disc"] = noisy
    return maps


_NASTY = _nasty_maps()
_NASTY_RECIPES = {
    "figure-on-disc": Recipe(),
    "token-flat-unsmoothed-no-stand": Recipe(style=Style.TOKEN, thickness=Thickness.FLAT, base=NONE, tuning=Tuning(smooth=0)),
    "pawn-round-on-square": Recipe(style=Style.PAWN, thickness=Thickness.ROUND, base=BaseShape.SQUARE),
}


@pytest.mark.parametrize("recipe_name", list(_NASTY_RECIPES))
@pytest.mark.parametrize("map_name", list(_NASTY))
def test_G1_watertight_on_nasty_drawings(build, kit, map_name, recipe_name):
    """Single-point contacts, one-pixel necks and noise: still every edge is
    shared by exactly two triangles, and (G12) the piece is built."""
    labels = _NASTY[map_name]
    an = kit.make(labels, _colours_for(int(labels.max())))
    recipe = _NASTY_RECIPES[recipe_name]
    assert kit.contains_filled_circle(an, recipe, 3)
    result = build(an, recipe)
    kit.check_G1(result)
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.LATHE, Build.SLAB], ids=lambda b: b.value)
@pytest.mark.parametrize("layer", list(Layer), ids=lambda l: l.value)
def test_G1_watertight_when_a_separately_built_part_touches_the_body_at_a_point(build, kit, build_word, layer):
    for name in ("two-discs-of-two-regions-touching-at-one-point", "two-squares-of-two-regions-touching-at-a-corner"):
        an = kit.make(_NASTY[name], [kit.GREEN, kit.RED])
        recipe = Recipe(parts=(Part(name="other", regions=(2,), build=build_word, layer=layer),))
        result = build(an, recipe)
        kit.check_G1(result)
        kit.check_all(result, an, recipe)


def _touching_discs(r: int) -> np.ndarray:
    """Two filled circles of radius ``r`` whose outermost pixels touch at one
    corner only."""
    h, w = 2 * r + 8, 4 * r + 8
    a, b = _round(h, w, r + 2, r + 2, r, sharp=True), _round(h, w, 3 * r + 3, r + 3, r, sharp=True)
    assert a[r + 2, 2 * r + 2] and b[r + 3, 2 * r + 3] and not a[r + 3, 2 * r + 2] and not b[r + 2, 2 * r + 3]
    assert not (a & b).any() and not a[r + 2, 2 * r + 3] and not b[r + 3, 2 * r + 2]
    lab = np.zeros((h, w), dtype=np.uint8)
    lab[a | b] = 1
    return lab


@pytest.mark.parametrize("step", [1, 2, 4])
def test_G1_watertight_at_every_mesh_step(built, kit, step):
    """The point contact on grids of 1, 2 and 4 pixels; the discs are big
    enough (3 steps and a bit) for G12 to promise a model."""
    an = kit.make(_touching_discs(3 * step + 1), [kit.RED])
    recipe = Recipe(tuning=Tuning(mesh_step=step))
    assert kit.contains_filled_circle(an, recipe, 3 * step)
    result = built(an, recipe)
    kit.check_G1(result)
    kit.check_all(result, an, recipe)


# ==========================================================================
# G3 (revision 2) - the Z-span is promised with a main body or a stand
# ==========================================================================
@pytest.mark.parametrize("layer", list(Layer), ids=lambda l: l.value)
def test_G3_a_piece_made_only_of_parts_without_a_stand_is_still_placed_and_sized(build, kit, layer):
    """Every region belongs to a separately built part and there is no stand:
    height, Y = 0 and the X-span still hold; Z may lie on one side."""
    an = kit.analysis("winged")
    recipe = Recipe(
        base=NONE,
        parts=(Part(name="middle", regions=(1,), build=Build.INFLATE, layer=layer), wings_part(Build.SLAB, layer)),
    )
    assert not kit.has_main_body(an, recipe)
    result = build(an, recipe)
    kit.check_all(result, an, recipe)
    (x0, y0, _), (x1, y1, _) = result.mesh.bounds
    assert x0 < 0 < x1 and abs(y0) <= 0.4 and y1 - y0 == pytest.approx(40.0, rel=0.01)


def test_G3_height_is_kept_when_a_part_is_dropped_or_skipped(built, kit):
    """A hair on top of a ball is listed as its own part (too thin to build)
    or skipped: the piece is H tall either way."""
    lab = np.zeros((30, 21), dtype=np.uint8)
    lab[_round(30, 21, 10, 20, 7)] = 1
    lab[2:13, 10] = 2
    an = kit.make(lab, [kit.RED, kit.BLACK])
    for part in (Part(name="hair", regions=(2,), build=Build.SLAB), Part(name="hair", regions=(2,), build=Build.SKIP)):
        for base in (BaseShape.DISC, NONE):
            recipe = Recipe(base=base, parts=(part,))
            result = built(an, recipe)
            kit.check_all(result, an, recipe)
            kit.check_G3(result, recipe, an)  # H within 1 % (a thin hair at the very top may add a fraction of a grid spacing)
            assert result.mesh.size[1] >= 0.99 * 40.0


# ==========================================================================
# G4 (revision 2) - paint_outlines False also on separately built parts
# ==========================================================================
def _outlined_wings(kit):
    """Green body (1, FILL) with a black OUTLINE-kind block on each side (2, 3)."""
    an = kit.analysis("winged")
    return kit.make(an.labels, [kit.GREEN, kit.BLACK, kit.BLACK], [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.OUTLINE])


@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.SLAB], ids=lambda b: b.value)
def test_G4_paint_outlines_false_also_recolours_a_part_made_of_outline_regions(built, kit, build_word):
    an = _outlined_wings(kit)
    part = wings_part(build_word, Layer.BACK)
    painted = built(an, Recipe(base=NONE, parts=(part,)))
    assert kit.BLACK in kit.colour_set(painted.mesh), "G9: with paint_outlines True the part keeps its own colour"
    recipe = Recipe(base=NONE, parts=(part,), tuning=Tuning(paint_outlines=False))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("wings",)
    assert kit.colour_set(result.mesh) == {kit.GREEN}, "G4: the outline-only colour is replaced by the nearest FILL colour"
    assert result.mesh.size[0] == pytest.approx(painted.mesh.size[0], rel=0.02), "only the colour changes, not the shape"


def _no_fill_left(kit):
    """A small FILL dot (1) that the recipe skips, a big black OUTLINE-kind
    disc (2) and a blue DETAIL-kind block (3)."""
    lab = np.zeros((24, 30), dtype=np.uint8)
    lab[_round(24, 30, 10, 12, 8)] = 2
    lab[8:17, 19:27] = 3
    lab[2:4, 26:28] = 1
    an = kit.make(lab, [kit.GREEN, kit.BLACK, kit.BLUE], [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL])
    return an, Part(name="dot", regions=(1,), build=Build.SKIP)


@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
@pytest.mark.parametrize("paint_outlines", [True, False])
def test_G4_G9_G13_a_drawing_with_no_fill_region_left_keeps_its_drawn_colours(built, kit, back, paint_outlines):
    """The exemption: with no non-skipped FILL region there is nothing to
    substitute, so outline and detail colours stay - everywhere."""
    an, skip = _no_fill_left(kit)
    recipe = Recipe(base=NONE, back=back, parts=(skip,), tuning=Tuning(paint_outlines=paint_outlines))
    result = built(an, recipe)  # G12: the black disc has radius 8
    kit.check_all(result, an, recipe)
    assert kit.colour_set(result.mesh) == {kit.BLACK, kit.BLUE}
    assert kit.GREEN not in kit.colour_set(result.mesh), "G10: the skipped dot gives no colour"


# ==========================================================================
# G12 / G6 (revision 2) - "steps", not pixels
# ==========================================================================
@pytest.mark.parametrize("step", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G12_a_circle_of_radius_three_steps_always_builds(built, kit, step, style):
    an = kit.a_disc(3 * step)
    for base in (BaseShape.DISC, NONE):
        recipe = Recipe(style=style, base=base, tuning=Tuning(mesh_step=step))
        kit.check_all(built(an, recipe), an, recipe)


def test_G12_the_default_recipe_builds_a_circle_of_radius_six_pixels(build, kit):
    """recipe=None: mesh_step is 2, so three steps are six pixels."""
    assert ContractTuning().mesh_step == 2
    an = kit.analysis("disc6")
    kit.check_all(build(an), an)


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G6_thickness_words_are_ordered_at_a_coarser_step(built, kit, style):
    """A circle of radius 12 pixels is 6 steps at mesh_step 2."""
    an = kit.a_disc(12)
    depth = [
        built(an, Recipe(style=style, thickness=word, base=NONE, tuning=Tuning(mesh_step=2))).mesh.size[2]
        for word in THICKNESS_ORDER
    ]
    assert depth[0] < depth[1] < depth[2] < depth[3], f"G6: depths {depth} for FLAT, THIN, NORMAL, ROUND"


# ==========================================================================
# G13 - no dark rim
# ==========================================================================
def _banded(kit):
    """Yellow ball (1, FILL) with a black OUTLINE band right across it, rim to
    rim (2), and a blue DETAIL dot (3)."""
    lab = np.zeros((29, 29), dtype=np.uint8)
    ball = _round(29, 29, 14, 14, 12)
    lab[ball] = 1
    band = np.zeros_like(ball); band[13:16, :] = True
    lab[ball & band] = 2
    lab[6:10, 12:16] = 3
    return kit.make(kit.compact(lab), [kit.YELLOW, kit.BLACK, kit.BLUE], [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL])


@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("drawing", ["face", "banded"])
def test_G13_side_on_vertices_never_carry_outline_or_detail_colours(built, kit, drawing, style, back):
    an = kit.analysis("face") if drawing == "face" else _banded(kit)
    recipe = Recipe(style=style, back=back, base=NONE)
    result = built(an, recipe)
    m = result.mesh
    normals, defined = kit.vertex_normals(m.vertices, m.faces)
    side_on = defined & (np.abs(normals[:, 2]) < 0.25 - 1e-6)
    assert side_on.sum() >= 8, "a solid piece has a rim: vertices whose normal is side-on"
    rim_colours = {tuple(int(c) for c in row) for row in np.unique(m.colors[side_on], axis=0)}
    assert kit.BLACK not in rim_colours and kit.BLUE not in rim_colours, f"G13: the rim carries {sorted(rim_colours)}"
    assert kit.YELLOW in rim_colours, "G13: the nearest FILL colour is used on the rim"
    facing = defined & (normals[:, 2] >= 0.25)
    assert (kit.has_colour(m, kit.BLUE) & facing).any(), "the detail is still painted where the surface faces the viewer"
    kit.check_G13(result, an, recipe)


def test_G13_holds_with_the_default_recipe_and_at_a_coarse_step(built, kit):
    an = _banded(kit)
    kit.check_all(built(an), an)
    recipe = Recipe(tuning=Tuning(mesh_step=4))
    kit.check_all(built(an, recipe), an, recipe)


# ==========================================================================
# G14 - the texture
# ==========================================================================
@pytest.mark.parametrize("size", [256, 512, 1024])
def test_G14_texture_is_a_square_of_side_texture_size(built, kit, size):
    an = kit.analysis("face")
    recipe = Recipe(tuning=Tuning(texture_size=size))
    result = built(an, recipe)
    m = result.mesh
    assert m.has_texture and m.texture.shape == (size, size, 3) and m.texture.dtype == np.uint8
    assert m.corner_uvs.shape == (m.face_count, 3, 2) and m.corner_uvs.dtype == np.float32
    assert 0.0 <= float(m.corner_uvs.min()) and float(m.corner_uvs.max()) <= 1.0
    kit.check_G14(result, an, recipe)


def test_G14_the_default_texture_is_2048_pixels(build, kit):
    assert ContractTuning().texture_size == 2048
    an = kit.analysis("disc8")
    result = build(an)
    assert result.mesh.texture.shape == (2048, 2048, 3)
    kit.check_G14(result, an, ContractRecipe())


def test_G14_tuning_refuses_texture_sizes_outside_256_to_4096():
    for bad in (255, 4097, 0, -256, 300.5, "big", None):
        with pytest.raises(ValueError):
            ContractTuning(texture_size=bad)
    assert ContractTuning(texture_size=256).texture_size == 256 and ContractTuning(texture_size=4096).texture_size == 4096


@gallery
def test_G14_texture_colours_at_the_triangle_corners_are_allowed_colours(built, kit, drawing, recipe):
    kit.check_G14(built(kit.analysis(drawing), recipe), kit.analysis(drawing), recipe or ContractRecipe())


_SEVENTY = [
    ("face", 1), ("face", 2), ("marker", 1), ("gingerbread", 1), ("pawn", 1), ("winged", 1),
    ("figure64", 1), ("figure64", 2), ("figure128", 3), ("figure128", 4), ("figure256", 8),
    ("disc", 1), ("disc", 2), ("disc", 4), ("disc", 8),
]


@pytest.mark.parametrize("drawing, step", _SEVENTY, ids=lambda v: str(v))
def test_G14_most_triangle_corners_show_their_vertex_colour(built, kit, drawing, step):
    """Promised for drawings with a filled circle of radius 6 steps or more -
    every drawing and mesh_step listed here has one."""
    if drawing == "disc":
        an = kit.a_disc(6 * step)
    elif drawing.startswith("figure"):
        an = kit.a_figure(int(drawing[len("figure"):]))
    else:
        an = kit.analysis(drawing)
    recipe = Recipe(tuning=Tuning(mesh_step=step))
    assert kit.contains_filled_circle(an, recipe, 6 * step), "this drawing and mesh_step must qualify for the 70 % rule"
    result = built(an, recipe)
    m = result.mesh
    same = (kit.texture_at_corners(m) == m.colors[m.faces.reshape(-1)]).all(axis=1)
    assert same.mean() >= 0.70, f"G14: only {same.mean():.0%} of the corners show their vertex colour"
    kit.check_G14(result, an, recipe)


@pytest.mark.parametrize("step", [1, 4, 8])
def test_G14_texture_keeps_the_drawing_s_detail_however_coarse_the_surface(built, kit, step):
    """"at the full detail of the drawing, so colour edges stay crisp however
    coarse the surface is": a 5 x 5 pixel spot in the middle of a big yellow
    ball is in the picture at any step - also when it is smaller than a step."""
    lab = np.zeros((57, 57), dtype=np.uint8)
    lab[_round(57, 57, 28, 28, 26)] = 1
    lab[26:31, 26:31] = 2
    an = kit.make(lab, [kit.YELLOW, kit.BLUE], [RegionKind.FILL, RegionKind.DETAIL])
    recipe = Recipe(back=BackMode.MIRROR, tuning=Tuning(mesh_step=step))
    assert kit.contains_filled_circle(an, recipe, 3 * step), "G12 promises a model: the ball has radius 26 pixels"
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    m = result.mesh
    in_picture = {tuple(int(c) for c in row) for row in np.unique(m.texture.reshape(-1, 3), axis=0)}
    assert kit.BLUE in in_picture and kit.YELLOW in in_picture
    at_corners = {tuple(int(c) for c in row) for row in np.unique(kit.texture_at_corners(m), axis=0)}
    assert kit.YELLOW in at_corners


@pytest.mark.parametrize("drawing", ["face", "marker", "grid32"])
def test_G14_texture_repeats_the_edge_colour_around_used_areas(built, kit, drawing):
    """"Around every used area the texture repeats the edge colour for a few
    pixels": the pixels right next to any triangle corner's pixel hold allowed
    colours too (smooth sampling reads those)."""
    an = kit.analysis(drawing)
    recipe = Recipe()
    m = built(an, recipe).mesh
    side = m.texture.shape[0]
    uv = m.corner_uvs.reshape(-1, 2).astype(np.float64)
    col = np.minimum((uv[:, 0] * side).astype(np.int64), side - 1)
    row = np.minimum((uv[:, 1] * side).astype(np.int64), side - 1)
    allowed = kit.allowed_colours(an, recipe)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near = m.texture[np.clip(row + dy, 0, side - 1), np.clip(col + dx, 0, side - 1)]
            seen = {tuple(int(c) for c in rgb) for rgb in np.unique(near, axis=0)}
            assert seen <= allowed, f"G14: stray colours {sorted(seen - allowed)[:5]} one pixel ({dx}, {dy}) away from a used spot"


def test_G14_texture_follows_G9_on_a_plain_back(built, kit):
    """The texture follows "the same colouring rules as the vertex colours
    (G4, G9, G10, G13)": triangles wholly more than two steps behind Z = 0
    show no detail/outline-only colour on a PLAIN back."""
    an = kit.analysis("face")
    recipe = Recipe(back=BackMode.PLAIN, base=NONE)
    result = built(an, recipe)
    m = result.mesh
    behind = (m.vertices[m.faces, 2] < -2.0 * kit.step_mm(result, recipe)).all(axis=1)
    assert behind.any()
    seen = kit.texture_at_corners(m).reshape(-1, 3, 3)[behind].reshape(-1, 3)
    colours = {tuple(int(c) for c in rgb) for rgb in np.unique(seen, axis=0)}
    assert kit.BLUE not in colours and kit.BLACK not in colours, f"G14/G9: the back of the texture shows {sorted(colours)}"
    assert kit.YELLOW in colours


def test_G14_texture_follows_G10_a_skipped_colour_is_not_shown(built, kit):
    an = kit.analysis("shadowed")
    recipe = Recipe(parts=(Part(name="shadow", regions=(2,), build=Build.SKIP),))
    m = built(an, recipe).mesh
    seen = {tuple(int(c) for c in rgb) for rgb in np.unique(kit.texture_at_corners(m), axis=0)}
    assert kit.GREY not in seen and kit.RED in seen


def test_G5_repeatable_including_uvs_and_texture(build, kit):
    an = kit.analysis("face")
    recipe = Recipe(back=BackMode.MIRROR, tuning=Tuning(mesh_step=2, texture_size=512))
    first, second = build(an, recipe), build(an, recipe)
    assert first.mesh.corner_uvs.tobytes() == second.mesh.corner_uvs.tobytes()
    assert first.mesh.texture.tobytes() == second.mesh.texture.tobytes()
    assert kit.mesh_bytes(first.mesh) == kit.mesh_bytes(second.mesh)
    assert first.stats == second.stats and first.warnings == second.warnings


# ==========================================================================
# G15 - the grid and tuning.mesh_step
# ==========================================================================
def test_G15_tuning_mesh_step_is_a_whole_number_from_1_to_8():
    assert ContractTuning().mesh_step == 2
    for bad in (0, 9, -1, 1.5, "fine", None):
        with pytest.raises(ValueError):
            ContractTuning(mesh_step=bad)
    assert [ContractTuning(mesh_step=s).mesh_step for s in (1, 8)] == [1, 8]


@pytest.mark.parametrize("base", [BaseShape.DISC, NONE], ids=lambda b: b.value)
@pytest.mark.parametrize("drawing, rows", [("rect", 20), ("tall_bar", 32), ("wide_ellipse", 13), ("gingerbread", 36)])
def test_G15_pixel_mm_times_the_drawing_s_height_is_the_piece_without_its_stand(built, kit, drawing, rows, base):
    an = kit.analysis(drawing)
    for height, base_height in ((40.0, None), (100.0, 20.0)):
        recipe = Recipe(base=base, tuning=Tuning(height_mm=height, base_height_mm=base_height))
        result = built(an, recipe)
        stand = 0.0 if base is NONE else (0.08 * height if base_height is None else base_height)
        assert kit.live_bbox_px(an, recipe)[1] == rows
        assert result.stats.pixel_mm * rows == pytest.approx(height - stand, rel=0.05)
        kit.check_G15(result, an, recipe)


def test_G15_pixel_mm_counts_only_the_non_skipped_regions(built, kit):
    an = kit.analysis("shadowed")  # the hat (3) is the top of the drawing
    recipe = Recipe(base=NONE, parts=(Part(name="hat", regions=(3,), build=Build.SKIP),))
    result = built(an, recipe)
    rows = kit.live_bbox_px(an, recipe)[1]
    assert rows < an.silhouette_bbox[3] - an.silhouette_bbox[1] + 1
    assert result.stats.pixel_mm * rows == pytest.approx(40.0, rel=0.05)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("drawing", ["smallest-promised-disc", "disc-of-five-steps", "figure"])
def test_G15_voxel_mm_is_never_above_one_step(built, kit, drawing, step):
    """Each drawing holds a filled circle of radius 3 steps, so G12 promises a
    model at this mesh_step."""
    if drawing == "smallest-promised-disc":
        an = kit.a_disc(3 * step)
    elif drawing == "disc-of-five-steps":
        an = kit.a_disc(5 * step + 1)
    else:
        an = kit.a_figure(32 * step)
    recipe = Recipe(tuning=Tuning(mesh_step=step))
    assert kit.contains_filled_circle(an, recipe, 3 * step)
    result = built(an, recipe)
    s = result.stats
    assert s.voxel_mm <= step * s.pixel_mm * 1.01, f"G15: voxel_mm {s.voxel_mm} is above one step {step * s.pixel_mm}"
    kit.check_all(result, an, recipe)  # colours stay exact (G4) at any step


@pytest.mark.parametrize("step", [1, 2, 4, 8])
def test_G15_small_drawings_are_built_finer_than_asked(built, kit, step):
    """"smaller drawings (L below 32 * mesh_step) are built finer, on a grid
    that makes the piece roughly 32 or more grid spacings along its LONGER
    side: voxel_mm is at most pixel_mm * L / 32 (within 5 %) and at least half
    of that"."""
    an = kit.a_disc(4 * step)  # 8 steps and a pixel across: far below 32 steps
    recipe = Recipe(base=NONE, tuning=Tuning(mesh_step=step))
    longer = max(kit.live_bbox_px(an, recipe))
    assert longer == 8 * step + 1 < 32 * step
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    asked = result.stats.pixel_mm * longer / 32.0
    assert result.stats.voxel_mm <= 1.05 * asked, f"G15: voxel_mm {result.stats.voxel_mm:.4f} is above pixel_mm * L / 32 = {asked:.4f}"
    assert result.stats.voxel_mm >= 0.5 * 0.95 * asked, f"G15: voxel_mm {result.stats.voxel_mm:.4f} is below half of pixel_mm * L / 32 = {asked:.4f}"
    spacings = result.mesh.size[1] / result.stats.voxel_mm
    assert 30.0 <= spacings <= 68.0, f"G15: the piece is {spacings:.1f} grid spacings tall, expected roughly 32 to 64"


def test_G15_a_tall_enough_drawing_gets_exactly_the_grid_asked_for_and_fewer_triangles(built, kit):
    """A circle 97 pixels across: at mesh_step 1, 2 and 3 its longer side is
    at least 32 * mesh_step, so voxel_mm is exactly one step and a larger step
    gives fewer triangles."""
    an = kit.a_disc(48)
    faces = []
    for step in (1, 2, 3):
        recipe = Recipe(base=NONE, tuning=Tuning(mesh_step=step))
        result = built(an, recipe)
        s = result.stats
        assert s.voxel_mm == pytest.approx(step * s.pixel_mm, rel=0.01), f"G15: mesh_step {step}"
        kit.check_all(result, an, recipe)
        faces.append(result.mesh.face_count)
    assert faces[0] > faces[1] > faces[2], f"G15: triangle counts {faces} for mesh_step 1, 2, 3"


@pytest.mark.parametrize("drawing", ["tall_bar", "gingerbread", "pawn"])
def test_G15_at_mesh_step_1_a_drawing_32_pixels_tall_is_built_pixel_by_pixel(built, kit, drawing):
    an = kit.analysis(drawing)
    recipe = Recipe(tuning=Tuning(mesh_step=1))
    assert kit.live_bbox_px(an, recipe)[1] >= 32
    result = built(an, recipe)
    assert result.stats.voxel_mm == pytest.approx(result.stats.pixel_mm, rel=0.01)


# ==========================================================================
# A paint region inside a separately built region travels with that part
# ==========================================================================
def _shielded(kit):
    """Green body (1), a red shield beside it (2) and a yellow emblem drawn
    completely inside the shield (3)."""
    lab = np.zeros((26, 44), dtype=np.uint8)
    lab[_round(26, 44, 12, 13, 9)] = 1
    lab[5:22, 22:40] = 2
    lab[10:17, 28:35] = 3
    an = kit.make(lab, [kit.GREEN, kit.RED, kit.YELLOW])
    assert an.region(3).inside == 2 and an.region(2).inside is None
    return an


@pytest.mark.parametrize("build_word", [Build.SLAB, Build.INFLATE], ids=lambda b: b.value)
@pytest.mark.parametrize("layer", [Layer.FRONT, Layer.BACK], ids=lambda l: l.value)
def test_paint_region_inside_a_separately_built_region_travels_with_that_part(built, kit, layer, build_word):
    """"the emblem on a shield stays on the shield": the emblem's colour sits
    where the shield sits, in front of or behind the body."""
    an = _shielded(kit)
    recipe = Recipe(base=NONE, parts=(Part(name="shield", regions=(2,), build=build_word, layer=layer),))
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("shield",)
    m = result.mesh
    red, yellow = kit.has_colour(m, kit.RED), kit.has_colour(m, kit.YELLOW)
    assert red.any() and yellow.any(), "shield and emblem are both coloured"
    step = kit.step_mm(result, recipe)
    z_red, z_yellow = m.vertices[red, 2], m.vertices[yellow, 2]
    assert z_red.min() - step <= z_yellow.min() and z_yellow.max() <= z_red.max() + step, (
        f"the emblem (Z {z_yellow.min():.2f}..{z_yellow.max():.2f}) is not on the shield (Z {z_red.min():.2f}..{z_red.max():.2f})"
    )
    if layer is Layer.FRONT:
        assert z_yellow.mean() > 0.5 * step, "a FRONT shield and its emblem sit toward +Z"
    else:
        assert z_yellow.mean() < -0.5 * step, "a BACK shield and its emblem sit toward -Z"


# ==========================================================================
# Realistic sizes: the sketch module's default of 256 working pixels
# ==========================================================================
@pytest.fixture(scope="module")
def realistic(build, kit):
    """A 256-pixel character with the contract's own tuning (mesh_step 2,
    texture 2048) and wings as a separate part."""
    an = kit.a_figure(256)
    recipe = ContractRecipe(
        subject="green dragon with red wings",
        parts=(Part(name="wings", regions=(3, 4), build=Build.SLAB, thickness=Thickness.THIN, layer=Layer.BACK),),
    )
    started = time.perf_counter()
    result = build(an, recipe)
    seconds = time.perf_counter() - started
    return an, recipe, result, seconds


def test_realistic_size_256_pixels_satisfies_every_guarantee(realistic, kit):
    an, recipe, result, _ = realistic
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("wings",)
    assert kit.colour_set(result.mesh) >= {kit.GREEN, kit.YELLOW, kit.RED, STAND_COLOUR}
    assert result.mesh.texture.shape == (2048, 2048, 3)


def test_realistic_size_256_pixels_builds_quickly_with_a_sensible_triangle_count(realistic):
    """shape.py, Cost: "A 256-pixel analysis at mesh_step 2 should build in a
    few seconds on a laptop and give roughly a hundred thousand triangles" -
    tested with wide margins (a minute; between 10 thousand and a million)."""
    _, _, result, seconds = realistic
    assert seconds < 60.0, f"the 256-pixel build took {seconds:.1f} s"
    assert 10_000 <= result.mesh.face_count <= 1_000_000, f"{result.mesh.face_count} triangles"


def test_realistic_size_256_pixels_grid_is_two_working_pixels(realistic, kit):
    an, recipe, result, _ = realistic
    rows = kit.live_bbox_px(an, recipe)[1]
    assert rows >= 64, "tall enough for G15 to promise the exact grid at mesh_step 2"
    assert result.stats.pixel_mm * rows == pytest.approx(40.0 - 3.2, rel=0.05)
    assert result.stats.voxel_mm == pytest.approx(2.0 * result.stats.pixel_mm, rel=0.01)


def test_realistic_size_256_pixels_a_coarser_step_gives_a_lighter_model(realistic, build, kit):
    """mesh_step 4 on the same drawing (still at least 32 * 4 pixels tall)."""
    an, recipe, result, _ = realistic
    assert kit.live_bbox_px(an, recipe)[1] >= 128
    coarse_recipe = recipe.model_copy(update={"tuning": ContractTuning(mesh_step=4, texture_size=256)})
    coarse = build(an, coarse_recipe)
    kit.check_all(coarse, an, coarse_recipe)
    assert coarse.stats.voxel_mm == pytest.approx(4.0 * coarse.stats.pixel_mm, rel=0.01)
    assert coarse.mesh.face_count < result.mesh.face_count


# ==========================================================================
# Revision 3: a reference piece made by hand, to check the new checks
# ==========================================================================
TEXEL = 4  # texture pixels per working pixel in the reference piece


def _box(x: float, y0: float, y1: float, z: float):
    """A closed box from -x..x, y0..y1, -z..z with a ring of points half-way
    back (so some of its points are side-on): 12 points, 20 triangles."""
    ring = [(-x, y0), (x, y0), (x, y1), (-x, y1)]
    v = [(px, py, pz) for pz in (z, 0.0, -z) for px, py in ring]
    f = [(0, 1, 2), (0, 2, 3), (8, 10, 9), (8, 11, 10)]
    for layer in (0, 4):
        for i in range(4):
            a, b = layer + i, layer + (i + 1) % 4
            f += [(a, a + 4, b + 4), (a, b + 4, b)]
    return np.array(v, dtype=np.float64), np.array(f, dtype=np.int64)


def _nearest_fill_colours(kit, an, recipe) -> np.ndarray:
    """(h, w, 3): for every pixel, the colour of the nearest non-skipped FILL pixel."""
    lab = np.asarray(an.labels)
    h, w = lab.shape
    rows, cols = np.nonzero(kit.fill_mask(an, recipe))
    yy, xx = np.mgrid[0:h, 0:w]
    pick = ((yy.reshape(-1, 1) - rows[None, :]) ** 2 + (xx.reshape(-1, 1) - cols[None, :]) ** 2).argmin(axis=1)
    colours = np.array([r.color for r in an.regions], dtype=np.uint8)
    return colours[lab[rows[pick], cols[pick]] - 1].reshape(h, w, 3)


def _reference_piece(kit, an, recipe, *, depth_px=3.0, defect=None, model_mask=None, voxel_px=None):
    """A piece made by hand from the contract's own words - no builder
    involved - so that every check can be tried on a model known to be right,
    and on the same model with one thing done wrong (``defect``).

    The non-skipped pixels of the drawing (or ``model_mask``) become a slab
    ``2 * depth_px`` pixels deep, built pixel by pixel: a front face, a back
    face and walls with three rings of points in between (the rings are
    side-on).  It is placed as the contract says: X = 0 at the middle of the
    box of the drawing (of ``base_box`` when items are stacked), the top edge
    of the box at Y = H, one working pixel = (H - stand) / D millimetres.  A
    square stand goes underneath when the recipe has one.  Colours follow G4,
    G9 and G13; the texture follows G14 (a) or (b)."""
    t = recipe.tuning
    height = float(t.height_mm)
    stand_top = kit.stand_height(recipe)
    lab = np.asarray(an.labels)
    h, w = lab.shape
    live = kit.live_mask(an, recipe)
    c0, r0, c1, r1 = kit.live_box(an, recipe)
    pixel = (height - stand_top) / (r1 - r0 + 1)
    bx0, _, bx1, _ = kit.x0_box(an, recipe)
    if defect == "centred on the whole drawing":
        bx0, bx1 = c0, c1
    cx = (bx0 + bx1 + 1) / 2.0
    mask = live if model_mask is None else np.asarray(model_mask, dtype=bool)

    # ---- the colours of the drawing, pixel by pixel ----
    region_colour = np.zeros((len(an.regions) + 1, 3), dtype=np.uint8)
    for region in an.regions:
        region_colour[region.id] = region.color
    drawn = region_colour[lab]
    has_fill = bool(kit.fill_mask(an, recipe).any())
    nearest_fill = _nearest_fill_colours(kit, an, recipe) if has_fill else drawn

    def is_one_of(colours) -> np.ndarray:
        out = np.zeros((h, w), dtype=bool)
        for colour in colours:
            out |= (drawn == np.asarray(colour, dtype=np.uint8)).all(axis=2)
        return out

    front = drawn.copy()
    if not t.paint_outlines and has_fill:
        swap = is_one_of(kit.colours_only_of(an, recipe, {RegionKind.OUTLINE}))
        front[swap] = nearest_fill[swap]
    rim_right = front.copy()  # rim and PLAIN back: a stroke gives way to the nearest FILL colour where a FILL is near
    rim = front.copy()
    if has_fill:
        strokes = is_one_of(kit.colours_only_of(an, recipe, {RegionKind.DETAIL, RegionKind.OUTLINE}))
        near = kit.distance_to(kit.fill_mask(an, recipe)) <= 1.5 * kit.near_radius(an, recipe)  # between N and 2 N
        rim_right[strokes & near] = nearest_fill[strokes & near]
        if defect == "stroke on its own recoloured":
            near = np.ones_like(near)
        if defect == "dark rim":
            near = np.zeros_like(near)
        rim[strokes & near] = nearest_fill[strokes & near]
    if recipe.back is BackMode.MIRROR or defect == "detail on the plain back":
        back = front
    else:
        back = rim if defect == "stroke on its own recoloured" else rim_right

    # ---- the slab: points ----
    levels = [depth_px, depth_px - 0.5, 0.0, -(depth_px - 0.5), -depth_px]
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = mask
    touches = [padded[:-1, :-1], padded[:-1, 1:], padded[1:, :-1], padded[1:, 1:]]  # node (j, i) is the top-left corner of pixel (j, i)
    used = touches[0] | touches[1] | touches[2] | touches[3]
    edge = used & ~(touches[0] & touches[1] & touches[2] & touches[3])
    n_used, n_edge = int(used.sum()), int(edge.sum())
    number = np.full(used.shape, -1, dtype=np.int64)
    number[used] = np.arange(n_used)
    ring = np.full(used.shape, -1, dtype=np.int64)
    ring[edge] = np.arange(n_edge)

    def vid(level: int, node) -> int:
        j, i = node
        if level == 0:
            return int(number[j, i])
        if level == 4:
            return n_used + 3 * n_edge + int(number[j, i])
        return n_used + (level - 1) * n_edge + int(ring[j, i])

    jj, ii = np.nonzero(used)
    ej, ei = np.nonzero(edge)

    def xyz(j, i, z):
        return np.stack([(i - cx) * pixel, height - (j - r0) * pixel, np.full(len(j), z * pixel)], axis=1)

    vertices = np.concatenate(
        [xyz(jj, ii, levels[0]), xyz(ej, ei, levels[1]), xyz(ej, ei, levels[2]), xyz(ej, ei, levels[3]), xyz(jj, ii, levels[4])]
    )

    def own_pixel(nj, ni):
        """For each node, a pixel of the model next to it."""
        pj, pi = np.zeros_like(nj), np.zeros_like(ni)
        found = np.zeros(len(nj), dtype=bool)
        for dj, di in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            cj, ci = nj + dj, ni + di
            ok = ~found & (cj >= 0) & (cj < h) & (ci >= 0) & (ci < w)
            ok[ok] = mask[cj[ok], ci[ok]]
            pj[ok], pi[ok] = cj[ok], ci[ok]
            found |= ok
        return pj, pi

    fj, fi = own_pixel(jj, ii)
    gj, gi = own_pixel(ej, ei)
    front_points = front[fj, fi]
    if defect == "picture colours on the vertices":
        front_points = np.asarray(an.picture)[fj * an.picture_scale, fi * an.picture_scale]
    colors = np.concatenate([front_points, rim[gj, gi], rim[gj, gi], rim[gj, gi], back[fj, fi]])

    # ---- the texture ----
    side = int(t.texture_size)
    f_at = (8, 8)
    b_at = (8 + w * TEXEL + 16, 8)
    if b_at[0] + w * TEXEL + 8 > side:
        b_at = (8, 8 + h * TEXEL + 16)
    assert max(b_at[0] + w * TEXEL, b_at[1] + h * TEXEL) + 8 <= side - 48, "the reference piece needs a bigger texture"
    texture = np.zeros((side, side, 3), dtype=np.uint8)

    def blow_up(per_pixel):
        return np.repeat(np.repeat(per_pixel, TEXEL, axis=0), TEXEL, axis=1)

    if kit.texture_case(an, recipe) == "picture":
        s = int(an.picture_scale)
        ty, tx = np.mgrid[0 : h * TEXEL, 0 : w * TEXEL]

        def picture_texels(flip_rows=False, flip_cols=False, shift_cols=0):
            y = (r0 + r1 + 1) * TEXEL - 1 - ty if flip_rows else ty
            x = (c0 + c1 + 1) * TEXEL - 1 - tx if flip_cols else tx
            x = np.clip(x - shift_cols * TEXEL, 0, w * TEXEL - 1)
            y = np.clip(y, 0, h * TEXEL - 1)
            return np.asarray(an.picture)[y * s // TEXEL, x * s // TEXEL]

        front_tex = picture_texels(
            flip_rows=defect == "picture upside down",
            flip_cols=defect == "picture mirrored left to right",
            shift_cols=10 if defect == "picture shifted by 10 pixels" else 0,
        )
        if defect == "front shows flat colours":
            front_tex = blow_up(front)
        if recipe.back is BackMode.MIRROR:
            back_tex = picture_texels(flip_cols=defect == "back of the picture mirrored")
        else:
            back_tex = picture_texels() if defect == "picture on a plain back" else blow_up(back)
    else:
        front_tex, back_tex = blow_up(front), blow_up(back)
    texture[f_at[1] : f_at[1] + h * TEXEL, f_at[0] : f_at[0] + w * TEXEL] = front_tex
    texture[b_at[1] : b_at[1] + h * TEXEL, b_at[0] : b_at[0] + w * TEXEL] = back_tex
    swatches: dict = {}

    def swatch(colour) -> tuple[float, float]:
        colour = tuple(int(c) for c in colour)
        if colour not in swatches:
            n, per_row = len(swatches), (side - 16) // 20
            x, y = 8 + 20 * (n % per_row), side - 24 - 20 * (n // per_row)
            assert y >= side - 44, "the reference piece has room for two rows of colour swatches only"
            texture[y : y + 16, x : x + 16] = colour
            swatches[colour] = (x + 8.0, y + 8.0)
        return swatches[colour]

    # ---- the slab: triangles and where each corner looks in the texture ----
    faces: list = []
    texels: list = []

    def in_block(at, j, i, node):
        nj, ni = node
        return (at[0] + i * TEXEL + (0.25 if ni == i else TEXEL - 0.25), at[1] + j * TEXEL + (0.25 if nj == j else TEXEL - 0.25))

    for j, i in zip(*(axis.tolist() for axis in np.nonzero(mask))):
        tl, tr, br, bl = (j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)
        for tri in ((tl, bl, br), (tl, br, tr)):  # front, counter-clockwise seen from +Z
            faces.append([vid(0, node) for node in tri])
            texels.append([in_block(f_at, j, i, node) for node in tri])
        for tri in ((tl, br, bl), (tl, tr, br)):  # back
            faces.append([vid(4, node) for node in tri])
            texels.append([in_block(b_at, j, i, node) for node in tri])
        for (a, b), (dj, di) in (((tl, bl), (0, -1)), ((bl, br), (1, 0)), ((br, tr), (0, 1)), ((tr, tl), (-1, 0))):
            nj, ni = j + dj, i + di
            if 0 <= nj < h and 0 <= ni < w and mask[nj, ni]:
                continue
            for k in range(4):  # the wall on this side, front to back
                quad = (vid(k, a), vid(k + 1, a), vid(k + 1, b), vid(k, b))
                for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                    faces.append(list(tri))
                    if defect == "picture on the rim":
                        texels.append([(f_at[0] + i * TEXEL + 2.0, f_at[1] + j * TEXEL + 2.0)] * 3)
                    else:
                        texels.append([swatch(colors[v]) for v in tri])
    faces_all = np.array(faces, dtype=np.int64)

    # ---- the stand ----
    if recipe.base is not BaseShape.NONE:
        if an.layer_boxes and defect != "stand as wide as everything":
            width_px = an.base_box[2] - an.base_box[0] + 1
        else:
            width_px = c1 - c0 + 1
        r = max(0.5 * t.base_scale * width_px * pixel, 0.18 * height)
        stand_colour = kit.stand_colour(recipe)
        on_stand = swatch(kit.TEAL if defect == "picture on the stand" else stand_colour)
        for lower, upper in ((0.0, 0.6 * stand_top), (0.6 * stand_top, stand_top)):  # two boxes, one on the other
            sv, sf = _box(r, lower, upper, r)
            faces_all = np.concatenate([faces_all, sf + len(vertices)])
            vertices = np.concatenate([vertices, sv])
            colors = np.concatenate([colors, np.tile(np.array(stand_colour, dtype=np.uint8), (len(sv), 1))])
            for k in range(len(sf)):
                shows_picture = defect == "picture on the front of the stand" and lower == 0.0 and k < 2
                texels.append([swatch(kit.TEAL) if shows_picture else on_stand] * 3)

    mesh = Mesh(
        vertices=vertices,
        faces=faces_all,
        colors=colors,
        corner_uvs=np.array(texels, dtype=np.float64) / side,
        texture=texture,
    )
    longer = max(c1 - c0 + 1, r1 - r0 + 1)
    if voxel_px is None:
        voxel_px = float(t.mesh_step) if longer >= 32 * t.mesh_step else longer / 32.0
    stats = ShapeStats(
        vertex_count=mesh.vertex_count,
        face_count=mesh.face_count,
        size_mm=mesh.size,
        volume_mm3=kit.signed_volume(mesh.vertices, mesh.faces),
        components=kit.components_by_point(mesh.faces),
        watertight=bool((kit.edge_use_counts(mesh.faces) == 2).all()),
        pixel_mm=pixel,
        voxel_mm=voxel_px * pixel,
        parts_built=(),
    )
    return ShapeResult(mesh=mesh, stats=stats)


def _ref_tuning(**changes) -> ContractTuning:
    return ContractTuning(**{"mesh_step": 1, "texture_size": 512, **changes})


def _ref_block(kit):
    """A blue block, 30 pixels wide and 40 tall (one FILL region), not in the
    middle of its 46 x 38 raster."""
    lab = np.zeros((46, 38), dtype=np.uint8)
    lab[3:43, 4:34] = 1
    return kit.make(lab, [kit.BLUE])


def _ref_stick(kit):
    """A blue block (1, FILL) with a black stroke round it and a long black
    arm reaching far out to the right (2, OUTLINE - one region), and a yellow
    dot on the block (3, DETAIL).  N of G13 is 8 pixels here; the arm runs to
    46 pixels from the block."""
    lab = np.zeros((44, 76), dtype=np.uint8)
    lab[8:32, 4:28] = 2
    lab[18:21, 28:72] = 2
    lab[10:30, 6:26] = 1
    lab[14:17, 10:13] = 3
    return kit.make(lab, [kit.BLUE, kit.BLACK, kit.YELLOW], [RegionKind.FILL, RegionKind.OUTLINE, RegionKind.DETAIL])


def _ref_hairy(kit):
    """A red block (1) with a one-pixel hair on top (2) and two specks of
    dust beside it (3, 4)."""
    lab = np.zeros((40, 44), dtype=np.uint8)
    lab[14:36, 6:26] = 1
    lab[2:14, 15] = 2
    lab[22, 36] = 3
    lab[30, 40] = 4
    return kit.make(lab, [kit.RED, kit.BLACK, kit.GREEN, kit.GREEN])


def _ref_with_item(kit):
    """The blue block (the piece itself, drawing 0) holding a long grey bar
    (an item, drawing 1) out to the right."""
    lab = np.zeros((46, 80), dtype=np.uint8)
    lab[3:43, 4:34] = 1
    lab[20:24, 34:76] = 2
    return kit.make(lab, [kit.BLUE, kit.GREY], layers=[0, 1], layer_boxes=[(4, 3, 33, 42), (30, 20, 75, 23)])


def test_selfcheck_distance_and_dilation_agree_with_brute_force(kit):
    rng = np.random.default_rng(3)
    for shape, density in (((9, 13), 0.15), ((16, 16), 0.03), ((7, 20), 0.5)):
        mask = rng.random(shape) < density
        mask[shape[0] // 2, shape[1] // 2] = True
        rows, cols = np.nonzero(mask)
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
        exact = np.sqrt(((yy[..., None] - rows) ** 2 + (xx[..., None] - cols) ** 2).min(axis=2))
        assert np.allclose(kit.distance_to(mask), exact)
        for radius in (0.0, 1.0, 1.45, 3.45, 9.45):
            assert np.array_equal(kit.dilate_disc(mask, radius), exact <= radius + 1e-9), radius
        points_col, points_row = xx.ravel() + 0.5, yy.ravel() + 0.5
        centres = np.stack([cols + 0.5, rows + 0.5], axis=1)
        assert np.allclose(kit.distance_to_points(points_col, points_row, centres), exact.ravel())
    assert not kit.dilate_disc(np.zeros((5, 5), dtype=bool), 3.0).any()
    assert np.isinf(kit.distance_to_points([1.0], [1.0], np.zeros((0, 2)))).all()


def test_selfcheck_spots_are_measured_down_from_the_top(kit):
    """The top edge of the box of the drawing lies at Y = H; the column of
    X = 0 is (c0 + c1 + 1) / 2."""
    an = _ref_block(kit)  # box: columns 4..33, rows 3..42
    for base in (BaseShape.SQUARE, NONE):
        recipe = ContractRecipe(base=base, tuning=_ref_tuning())
        result = _reference_piece(kit, an, recipe)
        cx, r_top, pixel, top = kit.spot_frame(result, an, recipe)
        assert (cx, r_top, top) == (19.0, 3.0, 40.0)
        assert pixel == pytest.approx((40.0 - kit.stand_height(recipe)) / 40.0)
        col, row = kit.spots_of(result, an, recipe, [(0.0, 40.0, 0.0), (-15 * pixel, 40.0 - pixel, 1.0), (15 * pixel, kit.stand_height(recipe), -1.0)])
        assert np.allclose(col, [19.0, 4.0, 34.0]) and np.allclose(row, [3.0, 4.0, 43.0])
        # the slab's own corner points land on the corners of the drawing's box
        slab = result.mesh.vertices[result.mesh.vertices[:, 1] > kit.stand_height(recipe) + 1e-6] if base is not NONE else result.mesh.vertices
        col, row = kit.spots_of(result, an, recipe, slab)
        assert col.min() == pytest.approx(4.0) and col.max() == pytest.approx(34.0)
        assert row.min() == pytest.approx(3.0)


def test_selfcheck_flat_areas_of_a_picture(kit):
    picture = kit.paint_picture(20, 30, "left-right", scale=2, at=(14.5, 0))  # the border runs through working column 14
    assert picture.shape == (40, 60, 3) and picture.dtype == np.uint8
    an = kit.make(np.ones((20, 30), dtype=np.uint8), [kit.RED], picture=picture)
    assert an.picture_scale == 2
    keys = kit.picture_keys(an)
    assert (keys[:, :14] == keys[0, 0]).all() and (keys[:, 15:] == keys[0, 29]).all() and keys[0, 0] != keys[0, 29]
    assert (keys[:, 14] == -1).all(), "a working pixel showing two colours belongs to no flat area"
    sure = kit.flat_depth(keys, 41, False)
    generous = kit.flat_depth(keys, 18, True)
    # "sure": everything within 6.4 pixels (centre to centre) is the same colour and on the raster
    assert sure[10, 7] and not sure[10, 8], "column 8 is 6 pixels from the two-coloured column 14"
    assert sure[10, 6] and not sure[10, 5], "column 5 is less than 6.4 pixels from the raster's left edge"
    assert sure[6, 7] and not sure[5, 7]
    assert sure[10, 21] and not sure[10, 20]
    assert generous[0, 0] and generous[10, 9] and not generous[10, 10] and generous[10, 19] and not generous[10, 18]
    assert (sure <= generous).all()
    blocks = kit.paint_picture(32, 32, "blocks", scale=1)
    assert len({tuple(c) for c in blocks.reshape(-1, 3).tolist()}) == 4 and (blocks[0:16, 0:16] == blocks[0, 0]).all()
    quarters = kit.paint_picture(10, 10, "quarters", scale=4)
    assert quarters.shape == (40, 40, 3) and len({tuple(c) for c in quarters.reshape(-1, 3).tolist()}) == 4


@pytest.mark.parametrize("base", [BaseShape.SQUARE, NONE], ids=lambda b: b.value)
@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("pattern", ["quarters", "blocks"])
def test_selfcheck_a_reference_piece_showing_the_picture_passes_every_check(kit, pattern, scale, back, base):
    an = kit.with_picture(_ref_block(kit), pattern, scale)
    recipe = ContractRecipe(base=base, back=back, tuning=_ref_tuning())
    assert kit.texture_case(an, recipe) == "picture"
    result = _reference_piece(kit, an, recipe)
    kit.check_all(result, an, recipe)
    for facing in (1, -1) if back is BackMode.MIRROR else (1,):
        sure, at_most, wrong = kit.picture_score(result, an, recipe, facing)
        assert sure >= 150 and at_most >= sure and wrong <= 0.05 * at_most, (sure, at_most, wrong)
    normals, defined = kit.vertex_normals(result.mesh.vertices, result.mesh.faces)
    slab = result.mesh.vertices[:, 1] > kit.stand_height(recipe) + 1e-3  # the stand's own points are left out
    turn = np.abs(normals[slab, 2])
    assert defined.all() and (turn < 0.01).sum() >= 100, "the rings of the slab are side-on"
    assert not ((turn > 0.01) & (turn < 0.5)).any(), "every other point of the slab faces front or back"


@pytest.mark.parametrize(
    "defect, pattern, back, rule",
    [
        ("front shows flat colours", "quarters", BackMode.PLAIN, "G14 (b)"),
        ("front shows flat colours", "one", BackMode.MIRROR, "G14 (b)"),
        ("picture upside down", "quarters", BackMode.PLAIN, "G14 (b)"),
        ("picture upside down", "top-bottom", BackMode.PLAIN, "G14 (b)"),
        ("picture mirrored left to right", "quarters", BackMode.PLAIN, "G14 (b)"),
        ("picture mirrored left to right", "left-right", BackMode.MIRROR, "G14 (b)"),
        ("picture shifted by 10 pixels", "blocks", BackMode.PLAIN, "G14 (b)"),
        ("back of the picture mirrored", "quarters", BackMode.MIRROR, "MIRROR back"),
        ("back of the picture mirrored", "left-right", BackMode.MIRROR, "MIRROR back"),
        ("picture on a plain back", "quarters", BackMode.PLAIN, "back is PLAIN"),
        ("picture on the rim", "quarters", BackMode.PLAIN, "side-on"),
        ("picture on the stand", "quarters", BackMode.MIRROR, "G14 (b)"),
        ("picture on the front of the stand", "quarters", BackMode.PLAIN, "the stand shows"),
        ("picture colours on the vertices", "quarters", BackMode.PLAIN, "G4"),
    ],
)
def test_selfcheck_each_picture_defect_of_the_reference_piece_is_caught(kit, defect, pattern, back, rule):
    for scale in (1, 2, 4):
        an = kit.with_picture(_ref_block(kit), pattern, scale)
        # a tall stand, so that the front of the stand faces the viewer squarely
        recipe = ContractRecipe(base=BaseShape.SQUARE, back=back, tuning=_ref_tuning(base_height_mm=20.0))
        kit.check_all(_reference_piece(kit, an, recipe), an, recipe)  # right without the defect
        with pytest.raises(AssertionError) as caught:
            kit.check_all(_reference_piece(kit, an, recipe, defect=defect), an, recipe)
        assert rule in str(caught.value), f"the {defect!r} defect must be reported under {rule!r}: {caught.value}"


def test_selfcheck_a_picture_three_pixels_out_of_place_is_tolerated(kit):
    """The spot mapping is "accurate to about three working pixels": the
    check must not be stricter than that."""
    an = kit.with_picture(_ref_block(kit), "blocks", 2)
    recipe = ContractRecipe(tuning=_ref_tuning())
    assert kit.texture_case(an, recipe) == "picture"
    result = _reference_piece(kit, an, recipe)
    moved = result.mesh.vertices.copy()
    moved[:, 0] += 3.0 * result.stats.pixel_mm
    shifted = ShapeResult(mesh=result.mesh.model_copy(update={"vertices": moved}), stats=result.stats)
    kit.check_G14(shifted, an, recipe)
    kit.check_G17(shifted, an, recipe)


@pytest.mark.parametrize("flat_colors, paint_outlines", [(True, True), (False, False), (True, False)])
def test_selfcheck_the_flat_texture_case_ignores_the_picture(kit, flat_colors, paint_outlines):
    """G14 (a) applies with ``flat_colors`` True or ``paint_outlines`` False,
    picture or not; a texture showing the picture is then caught."""
    an = kit.with_picture(_ref_stick(kit), "quarters", 2)
    recipe = ContractRecipe(tuning=_ref_tuning(flat_colors=flat_colors, paint_outlines=paint_outlines))
    assert kit.texture_case(an, recipe) == "flat"
    kit.check_all(_reference_piece(kit, an, recipe), an, recipe)
    showing = ContractRecipe(tuning=_ref_tuning())
    assert kit.texture_case(an, showing) == "picture"
    picture_piece = _reference_piece(kit, an, showing)
    with pytest.raises(AssertionError) as caught:
        kit.check_G14(picture_piece, an, recipe)
    assert "G14" in str(caught.value)
    assert kit.texture_case(kit.remake(an, picture=None), showing) == "flat"


@pytest.mark.parametrize("base", [BaseShape.SQUARE, NONE], ids=lambda b: b.value)
@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
def test_selfcheck_G13_a_reference_piece_with_strokes_passes_every_check(kit, back, base):
    an = _ref_stick(kit)
    recipe = ContractRecipe(base=base, back=back, tuning=_ref_tuning())
    result = _reference_piece(kit, an, recipe)
    kit.check_all(result, an, recipe)
    alone = kit.on_its_own(result, an, recipe)
    col, _ = kit.spots_of(result, an, recipe, result.mesh.vertices[alone])
    assert alone.sum() >= 300 and col.min() >= 25 + 2 * 8, "the far end of the arm stands on its own"
    assert (result.mesh.colors[alone] == np.array(kit.BLACK, dtype=np.uint8)).all()
    normals, _ = kit.vertex_normals(result.mesh.vertices, result.mesh.faces)
    assert (alone & (np.abs(normals[:, 2]) < 0.25)).sum() >= 100 and (alone & (normals[:, 2] < -0.5)).sum() >= 50


@pytest.mark.parametrize(
    "defect, back, rule",
    [
        ("dark rim", BackMode.PLAIN, "G9"),  # the rings of the slab lie more than two steps behind Z = 0 as well
        ("dark rim", BackMode.MIRROR, "G13"),
        ("detail on the plain back", BackMode.PLAIN, "G9"),
        ("stroke on its own recoloured", BackMode.PLAIN, "stroke on its own"),
        ("stroke on its own recoloured", BackMode.MIRROR, "stroke on its own"),
    ],
)
def test_selfcheck_G13_each_stroke_defect_of_the_reference_piece_is_caught(kit, defect, back, rule):
    an = _ref_stick(kit)
    recipe = ContractRecipe(back=back, tuning=_ref_tuning())
    with pytest.raises(AssertionError) as caught:
        kit.check_all(_reference_piece(kit, an, recipe, defect=defect), an, recipe)
    assert rule in str(caught.value), f"the {defect!r} defect must be reported under {rule!r}: {caught.value}"


def test_selfcheck_G13_nothing_is_asserted_between_n_and_2n(kit):
    """The reference piece recolours a stroke up to 1.5 N from the FILL; a
    piece that stops at 1.05 N or goes on to 1.9 N is just as acceptable."""
    an = _ref_stick(kit)
    recipe = ContractRecipe(tuning=_ref_tuning())
    result = _reference_piece(kit, an, recipe)
    m = result.mesh
    col, row = kit.spots_of(result, an, recipe, m.vertices)
    gap = kit.distance_to_points(col, row, np.stack(np.nonzero(kit.fill_mask(an, recipe))[::-1], axis=1) + 0.5)
    normals, _ = kit.vertex_normals(m.vertices, m.faces)
    rim_or_back = (normals[:, 2] < 0.25) & (m.vertices[:, 1] > kit.stand_height(recipe) + 1e-6)
    for limit in (1.05 * 8 + 3.0, 1.9 * 8 - 3.0):
        colors = m.colors.copy()
        stroke = rim_or_back & (row > 18) & (row < 21) & (col > 28)
        colors[stroke & (gap <= limit)] = kit.BLUE
        colors[stroke & (gap > limit)] = kit.BLACK
        variant = ShapeResult(mesh=m.model_copy(update={"colors": colors}), stats=result.stats)
        kit.check_G9_plain(variant, an, recipe)
        kit.check_G13(variant, an, recipe)


def test_selfcheck_G17_a_reference_piece_with_a_hair_and_dust_passes(kit):
    an = _ref_hairy(kit)
    for style in Style:
        for base in (BaseShape.SQUARE, NONE):
            recipe = ContractRecipe(style=style, base=base, tuning=_ref_tuning())
            kit.check_all(_reference_piece(kit, an, recipe), an, recipe)


@pytest.mark.parametrize("left_out, region", [("hair", 2), ("near dust", 3), ("far dust", 4)])
def test_selfcheck_G17_a_feature_left_out_of_the_model_is_caught(kit, left_out, region):
    an = _ref_hairy(kit)
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    keep = np.asarray(an.labels) != region
    keep &= np.asarray(an.labels) > 0
    with pytest.raises(AssertionError) as caught:
        kit.check_G17(_reference_piece(kit, an, recipe, model_mask=keep), an, recipe)
    assert "G17" in str(caught.value) and f"[{region}]" in str(caught.value), caught.value


def test_selfcheck_G17_the_last_pixels_of_a_hair_may_be_missing_but_not_more(kit):
    """Within 2 steps: the top 2 pixels of the hair may be missing at
    mesh_step 1 (the check allows 3, see check_G17); 5 may not."""
    an = _ref_hairy(kit)
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    lab = np.asarray(an.labels)
    for missing, fine in ((2, True), (3, True), (5, False)):
        keep = lab > 0
        keep[2 : 2 + missing, 15] = False
        piece = _reference_piece(kit, an, recipe, model_mask=keep)
        if fine:
            kit.check_G17(piece, an, recipe)
        else:
            with pytest.raises(AssertionError):
                kit.check_G17(piece, an, recipe)
    coarse = ContractRecipe(base=NONE, tuning=_ref_tuning(mesh_step=4))
    keep = lab > 0
    keep[2:11, 15] = False  # 9 pixels = 2 steps and one pixel
    kit.check_G17(_reference_piece(kit, an, coarse, model_mask=keep), an, coarse)
    keep[2:14, 15] = False  # the whole hair, 12 pixels
    with pytest.raises(AssertionError):
        kit.check_G17(_reference_piece(kit, an, coarse, model_mask=keep), an, coarse)


def test_selfcheck_G17_a_spun_body_is_judged_row_by_row(kit):
    """The hair is built 8 pixels to the side of where it was drawn: wrong
    for a puffed-up or slab body (every pixel), fine for a spun one (every
    row) - and a spun body with the rows of the hair missing is caught."""
    an = _ref_hairy(kit)
    lab = np.asarray(an.labels)
    moved = lab > 0
    moved[2:14, 15] = False
    moved[2:14, 7] = True
    for style, fine in ((Style.FIGURE, False), (Style.TOKEN, False), (Style.PAWN, True)):
        recipe = ContractRecipe(style=style, base=NONE, tuning=_ref_tuning())
        piece = _reference_piece(kit, an, recipe, model_mask=moved)
        by_pixel, by_row = kit.promise_masks(piece, an, recipe)
        assert (by_row.any(), by_pixel.any()) == ((True, False) if style is Style.PAWN else (False, True))
        if fine:
            kit.check_G17(piece, an, recipe)
        else:
            with pytest.raises(AssertionError):
                kit.check_G17(piece, an, recipe)
    pawn = ContractRecipe(style=Style.PAWN, base=NONE, tuning=_ref_tuning())
    with pytest.raises(AssertionError) as caught:
        kit.check_G17(_reference_piece(kit, an, pawn, model_mask=(lab > 0) & (lab != 2)), an, pawn)
    assert "rows" in str(caught.value)


def test_selfcheck_G17_which_promise_a_region_gets(kit):
    """Per pixel for INFLATE / SLAB, per row for LATHE; a part that was
    dropped is judged like the body it is painted on."""
    an = _ref_hairy(kit)
    lab = np.asarray(an.labels)
    figure = ContractRecipe(base=NONE, parts=(Part(name="hair", regions=(2,), build=Build.LATHE),), tuning=_ref_tuning())
    piece = _reference_piece(kit, an, figure)
    built_it = ShapeResult(mesh=piece.mesh, stats=piece.stats.model_copy(update={"parts_built": ("hair",)}))
    by_pixel, by_row = kit.promise_masks(built_it, an, figure)
    assert np.array_equal(by_row, lab == 2) and np.array_equal(by_pixel, (lab > 0) & (lab != 2))
    by_pixel, by_row = kit.promise_masks(piece, an, figure)  # parts_built is empty: the hair was dropped
    assert not by_row.any() and np.array_equal(by_pixel, lab > 0)
    pawn = ContractRecipe(style=Style.PAWN, base=NONE, parts=(Part(name="hair", regions=(2,), build=Build.SLAB),), tuning=_ref_tuning())
    by_pixel, by_row = kit.promise_masks(piece, an, pawn)  # dropped on a spun body
    assert not by_pixel.any() and np.array_equal(by_row, lab > 0)
    skip = ContractRecipe(base=NONE, parts=(Part(name="dust", regions=(3, 4), build=Build.SKIP),), tuning=_ref_tuning())
    by_pixel, by_row = kit.promise_masks(piece, an, skip)
    assert np.array_equal(by_pixel, (lab == 1) | (lab == 2)) and not by_row.any()


@pytest.mark.parametrize("base", [BaseShape.SQUARE, NONE], ids=lambda b: b.value)
def test_selfcheck_a_reference_piece_holding_an_item_passes_every_check(kit, base):
    an = _ref_with_item(kit)
    assert an.base_box == (4, 3, 33, 42) and an.silhouette_bbox == (4, 3, 75, 42)
    recipe = ContractRecipe(base=base, tuning=_ref_tuning())
    result = _reference_piece(kit, an, recipe)
    kit.check_all(result, an, recipe)
    assert kit.spot_frame(result, an, recipe)[0] == 19.0, "X = 0 is the middle of the piece's own drawing"
    blue = kit.has_colour(result.mesh, kit.BLUE)
    assert result.mesh.vertices[blue, 0].min() == pytest.approx(-result.mesh.vertices[blue, 0].max())
    if base is not NONE:
        assert kit.stand_half_width(result, an, recipe) == pytest.approx(0.5 * 0.85 * 30 * result.stats.pixel_mm)


@pytest.mark.parametrize(
    "defect, base, rule",
    [
        ("centred on the whole drawing", NONE, "G17"),
        ("centred on the whole drawing", BaseShape.SQUARE, "G17"),
        ("stand as wide as everything", BaseShape.SQUARE, "G8"),
    ],
)
def test_selfcheck_each_item_defect_of_the_reference_piece_is_caught(kit, defect, base, rule):
    an = _ref_with_item(kit)
    recipe = ContractRecipe(base=base, tuning=_ref_tuning())
    with pytest.raises(AssertionError) as caught:
        kit.check_all(_reference_piece(kit, an, recipe, defect=defect), an, recipe)
    assert rule in str(caught.value), f"the {defect!r} defect must be reported as {rule}: {caught.value}"


def test_selfcheck_G3_the_x_span_of_a_piece_with_items(kit):
    an = _ref_with_item(kit)
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    assert kit.base_drawing_straddles_x0(an, recipe)
    gone = ContractRecipe(base=NONE, parts=(Part(name="piece", regions=(1,), build=Build.SKIP),), tuning=_ref_tuning())
    assert not kit.base_drawing_straddles_x0(an, gone), "nothing of the base drawing is left"
    elsewhere = kit.remake(an, layer_boxes=[(60, 3, 75, 42), (30, 20, 75, 23)])
    assert not kit.base_drawing_straddles_x0(elsewhere, recipe)
    kit.check_G3(_reference_piece(kit, an, gone), gone, an)  # only the bar is left, all of it right of X = 0: allowed


@pytest.mark.parametrize(
    "size, step, voxel_px, fine",
    [
        ((40, 30), 1, 1.0, True),      # longer side 40 >= 32: exactly one step
        ((40, 30), 1, 0.6, False),
        ((10, 64), 1, 1.0, True),      # low and wide: the longer side counts
        ((10, 64), 1, 10 / 32, False),  # ... not the height
        ((10, 64), 2, 2.0, True),
        ((10, 60), 2, 60 / 32, True),  # 60 < 64: finer, pixel_mm * L / 32
        ((10, 60), 2, 2.0, False),
        ((10, 60), 2, 0.55 * 60 / 32, True),
        ((10, 60), 2, 0.40 * 60 / 32, False),
        ((12, 10), 1, 12 / 32, True),
        ((12, 10), 1, 1.0, False),     # a small drawing left as coarse as asked
        ((12, 10), 1, 0.1, False),
    ],
)
def test_selfcheck_G15_the_grid_goes_by_the_longer_side(kit, size, step, voxel_px, fine):
    rows, cols = size
    lab = np.zeros((rows + 4, cols + 4), dtype=np.uint8)
    lab[2 : 2 + rows, 2 : 2 + cols] = 1
    an = kit.make(lab, [kit.GREEN])
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning(mesh_step=step))
    piece = _reference_piece(kit, an, recipe, depth_px=2.0, voxel_px=voxel_px)
    if fine:
        kit.check_all(piece, an, recipe)
    else:
        with pytest.raises(AssertionError) as caught:
            kit.check_all(piece, an, recipe)
        assert "G15" in str(caught.value), caught.value


def test_selfcheck_G15_a_coarser_grid_is_accepted_only_for_a_model_near_the_size_limits(kit):
    lab = np.zeros((16, 14), dtype=np.uint8)
    lab[2:14, 2:12] = 1
    an = kit.make(lab, [kit.GREEN])
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    piece = _reference_piece(kit, an, recipe, depth_px=2.0, voxel_px=1.0)
    warned = ShapeResult(mesh=piece.mesh, stats=piece.stats, warnings=("the grid was made coarser to fit the size limits",))
    with pytest.raises(AssertionError) as caught:
        kit.check_G15_grid(warned, an, recipe)
    assert "nowhere near the size limits" in str(caught.value)


def test_selfcheck_G3_a_thin_top_may_reach_a_fraction_of_a_grid_spacing_above_h(kit):
    """contracts/shape.py: "A thin feature at the very top is thickened by G17
    and may reach a fraction of a grid spacing above H."  A hair on top may
    make the piece up to one grid spacing taller; a thick top may not."""
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    hairy, block = _ref_hairy(kit), _ref_block(kit)
    assert kit.top_is_thin(hairy, recipe, 1.0) and not kit.top_is_thin(block, recipe, 1.0)
    assert not kit.top_is_thin(kit.a_disc(8), recipe, 1.0) and not kit.top_is_thin(kit.a_disc(20), recipe, 2.0)
    assert kit.top_is_thin(kit.a_disc(3), recipe, 4.0), "a ball 7 pixels across is thin for a grid of 4 pixels"
    line = np.zeros((12, 30), dtype=np.uint8)
    line[4:7, 2:28] = 1
    assert not kit.top_is_thin(kit.make(line, [kit.RED]), recipe, 1.0) and kit.top_is_thin(kit.make(line, [kit.RED]), recipe, 2.0)

    def raised(an, by_grid_spacings):
        result = _reference_piece(kit, an, recipe)
        vertices = np.array(result.mesh.vertices, dtype=np.float64)
        top = vertices[:, 1] >= vertices[:, 1].max() - 1e-6
        vertices[top, 1] += by_grid_spacings * result.stats.voxel_mm
        m = result.mesh
        mesh = Mesh(vertices=vertices, faces=m.faces, colors=m.colors, corner_uvs=m.corner_uvs, texture=m.texture)
        return ShapeResult(mesh=mesh, stats=result.stats)

    kit.check_G3(raised(hairy, 0.0), recipe, hairy)
    kit.check_G3(raised(hairy, 0.6), recipe, hairy)  # 0.6 of a grid spacing = 0.7 mm = 1.8 % of H
    kit.check_G3(raised(block, 0.0), recipe, block)
    for an, by in ((hairy, 1.5), (block, 0.6)):
        with pytest.raises(AssertionError, match="G3"):
            kit.check_G3(raised(an, by), recipe, an)
    with pytest.raises(AssertionError, match="G3"):
        kit.check_G3(raised(hairy, 0.6), recipe)  # nothing known about the drawing: no allowance


def test_selfcheck_depth_over_a_stretch_of_the_drawing(kit):
    an = _ref_block(kit)
    recipe = ContractRecipe(base=NONE, tuning=_ref_tuning())
    result = _reference_piece(kit, an, recipe, depth_px=2.5)
    pixel = result.stats.pixel_mm
    count, depth = kit.depth_over(result, an, recipe, cols=(10, 20), rows=(10, 20))
    assert count >= 2 * 11 * 11 and depth == pytest.approx(5.0 * pixel)
    assert kit.depth_over(result, an, recipe, cols=(36, 38), rows=(0, 46)) == (0, 0.0)
    # the same slab made of a handful of big triangles: no point of the model lies in the stretch, its surface does
    vertices, faces = _box(15.0 * pixel, 0.0, 40.0, 2.5 * pixel)
    coarse = ShapeResult(
        mesh=Mesh(vertices=vertices, faces=faces, colors=np.tile(np.array(kit.BLUE, dtype=np.uint8), (len(vertices), 1))),
        stats=result.stats,
    )
    count, depth = kit.depth_over(coarse, an, recipe, cols=(10, 20), rows=(10, 20))
    assert count >= 100 and depth == pytest.approx(5.0 * pixel)
    count, depth = kit.depth_over(coarse, an, recipe, cols=(33.5, 34.5), rows=(10, 20))  # across the right-hand wall
    assert count >= 10 and depth == pytest.approx(5.0 * pixel)
    assert kit.depth_over(coarse, an, recipe, cols=(36, 38), rows=(0, 46)) == (0, 0.0)


# ==========================================================================
# G14 (b) - the front of the model shows the player's own picture
# ==========================================================================
_PICTURE_PATTERNS = ["left-right", "top-bottom", "quarters", "blocks"]


def _colours_seen(seen, chosen) -> set:
    return {tuple(int(c) for c in row) for row in np.unique(seen[chosen], axis=0)} if chosen.any() else set()


def test_G14_tuning_flat_colors_is_off_by_default():
    assert ContractTuning().flat_colors is False
    assert ContractTuning(flat_colors=True).flat_colors is True
    with pytest.raises(ValueError):
        ContractTuning(flat_colors="sometimes")


def test_G14_an_analysis_carries_the_picture_at_1_2_or_4_picture_pixels_per_working_pixel(kit):
    """contracts/sketch.py: ``picture`` is (height * s, width * s, 3) for a
    whole number s from 1 to 4, ``picture_scale`` reports s."""
    plain = kit.a_disc(8)
    assert plain.picture is None and plain.picture_scale is None
    h, w = plain.labels.shape
    for scale in (1, 2, 4):
        an = kit.with_picture(plain, "quarters", scale)
        assert an.picture.shape == (h * scale, w * scale, 3) and an.picture.dtype == np.uint8
        assert an.picture_scale == scale and not an.picture.flags.writeable
    for shape in ((h * 3 + 1, w * 3, 3), (h * 5, w * 5, 3), (h, w * 2, 3), (h * 2, w * 2, 4), (h * 2, w * 2)):
        with pytest.raises(ValueError):
            kit.remake(plain, picture=np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("pattern", _PICTURE_PATTERNS)
def test_G14b_front_facing_corners_show_the_picture_colour_of_their_spot(built, kit, pattern, scale):
    """The "Checked as" sentence of G14 (b).  The ball is one red region; the
    picture is made of big flat areas in other colours, so a texture made
    from the flattened region colour cannot pass."""
    an = kit.with_picture(kit.a_disc(20), pattern, scale)
    style = list(Style)[(_PICTURE_PATTERNS.index(pattern) + scale) % 3]
    recipe = Recipe(style=style)
    assert kit.texture_case(an, recipe) == "picture"
    result = built(an, recipe)
    sure, at_most, wrong = kit.picture_score(result, an, recipe)
    assert sure >= 150, f"only {sure} corners lie well inside a flat area - the front of a ball 41 pixels across faces the viewer"
    assert wrong <= 0.10 * at_most, (
        f"G14 (b): {wrong} of about {at_most} front-facing corners well inside a flat area of the picture do not show "
        f"its colour ({style.value}, {pattern}, {scale} picture pixels per working pixel)"
    )
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("thickness", [Thickness.FLAT, Thickness.ROUND], ids=lambda t: t.value)
def test_G14b_the_picture_is_shown_for_every_style_and_thickness(built, kit, style, thickness):
    an = kit.with_picture(kit.a_disc(20), "quarters", 2)
    recipe = Recipe(style=style, thickness=thickness, base=NONE)
    result = built(an, recipe)
    sure, at_most, wrong = kit.picture_score(result, an, recipe)
    assert sure >= 150 and wrong <= 0.10 * at_most, f"G14 (b): {wrong} of about {at_most} corners ({sure} sure) are wrong"
    kit.check_all(result, an, recipe)


def test_G14b_left_is_left_and_top_is_top(built, kit):
    """Spots are measured DOWN from the top and X runs with the columns: the
    top-left quarter of the picture is at the top-left of the front.  Worked
    out here straight from millimetres, without the helper used elsewhere.
    The corners looked at lie well inside the ball and more than 8 pixels
    (5 of the rule + 3 of accuracy) from the two borders between the
    quarters, so they all belong to the corners the rule speaks of - of which
    at most 10 % may show another colour."""
    an = kit.with_picture(kit.a_disc(30), "quarters", 1)  # teal | pink over lime | navy
    recipe = Recipe(style=Style.TOKEN, base=NONE)
    result = built(an, recipe)
    _, at_most, _ = kit.picture_score(result, an, recipe)
    m = result.mesh
    vertex_nz, triangle_nz, known = kit.corner_facing(m)
    corner = m.faces.reshape(-1)
    seen = kit.texture_at_corners(m).astype(int)
    pixel = 40.0 / 61.0  # the ball is 61 pixels tall and fills the whole height
    x, y = m.vertices[corner, 0] / pixel, (m.vertices[corner, 1] - 20.0) / pixel  # in pixels from the middle of the ball
    looked_at = known & (np.minimum(vertex_nz, triangle_nz) >= 0.5 + 1e-6) & (x * x + y * y <= 26.0**2)
    off = {}
    for name, chosen, colour in (
        ("top left", (x < -8.5) & (y > 8.5), kit.TEAL),
        ("top right", (x > 8.5) & (y > 8.5), kit.PINK),
        ("bottom left", (x < -8.5) & (y < -8.5), kit.LIME),
        ("bottom right", (x > 8.5) & (y < -8.5), kit.NAVY),
    ):
        chosen = chosen & looked_at
        assert chosen.sum() >= 50, f"the {name} of a flat token's front faces the viewer"
        off[name] = int((np.abs(seen[chosen] - np.array(colour)) > 6).any(axis=1).sum())
    assert sum(off.values()) <= 0.10 * at_most, (
        f"G14 (b): front-facing corners well inside a quarter of the picture that do not show that quarter's colour: {off} "
        f"(at most 10 % of about {at_most} corners may be off) - is the picture upside down or mirrored?"
    )


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("pattern", ["left-right", "quarters"])
def test_G14b_a_mirror_back_shows_the_picture_straight_through(built, kit, pattern, style):
    """"what is at a spot on the front is at the same spot on the back" - so
    the left half of the picture is behind the left half of the front, not
    swapped over."""
    an = kit.with_picture(kit.a_disc(20), pattern, 2)
    recipe = Recipe(style=style, back=BackMode.MIRROR, base=NONE)
    result = built(an, recipe)
    sure, at_most, wrong = kit.picture_score(result, an, recipe, facing=-1)
    assert sure >= 150, f"only {sure} corners of the back lie well inside a flat area"
    assert wrong <= 0.10 * at_most, f"G14 (b): {wrong} of about {at_most} corners of the MIRROR back do not show the picture colour of their spot"
    if pattern == "left-right":  # the same again, worked out straight from millimetres
        m = result.mesh
        vertex_nz, triangle_nz, known = kit.corner_facing(m)
        corner = m.faces.reshape(-1)
        seen = kit.texture_at_corners(m).astype(int)
        pixel = 40.0 / 41.0
        x, y = m.vertices[corner, 0] / pixel, (m.vertices[corner, 1] - 20.0) / pixel
        back = known & (np.maximum(vertex_nz, triangle_nz) <= -0.5 - 1e-6) & (x * x + y * y <= 16.0**2)
        off = {}
        for name, chosen, colour in (("left", x < -8.5, kit.TEAL), ("right", x > 8.5, kit.PINK)):
            off[name] = int((np.abs(seen[chosen & back] - np.array(colour)) > 6).any(axis=1).sum())
        assert sum(off.values()) <= 0.10 * at_most, (
            f"G14 (b): corners of the MIRROR back well inside a half of the picture that do not show that half's colour: {off} "
            f"- the left of the back must show the left of the picture"
        )
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G14b_a_plain_back_the_rim_and_the_stand_keep_the_flat_colours(built, kit, style):
    """"Everywhere else the flat colours of (a) are used: where the surface is
    side-on, on the back under PLAIN, on the stand"."""
    an = kit.with_picture(kit.a_disc(20), "quarters", 2)
    recipe = Recipe(style=style, back=BackMode.PLAIN)
    result = built(an, recipe)
    m = result.mesh
    seen = kit.texture_at_corners(m)
    vertex_nz, triangle_nz, known = kit.corner_facing(m)  # a corner counts when its point and its triangle agree
    corner = m.faces.reshape(-1)
    flat = {kit.RED, STAND_COLOUR}
    away = known & (np.maximum(vertex_nz, triangle_nz) <= -0.5 - 1e-6)
    assert away.sum() >= 100
    assert _colours_seen(seen, away) <= flat, f"G14 (b): the PLAIN back shows {sorted(_colours_seen(seen, away) - flat)[:4]}"
    assert kit.RED in _colours_seen(seen, away & (m.vertices[corner, 1] > 8.0)), "the back of the ball is the ball's flat colour"
    side_on = known & (np.maximum(np.abs(vertex_nz), np.abs(triangle_nz)) < 0.25 - 1e-6)
    assert side_on.sum() >= 50
    assert _colours_seen(seen, side_on) <= flat, f"G14 (b): side-on corners show {sorted(_colours_seen(seen, side_on) - flat)[:4]}"
    low = np.repeat((m.vertices[:, 1] < 3.2 - 2.0 * result.stats.voxel_mm)[m.faces].all(axis=1), 3)
    assert low.sum() >= 12, "some triangles lie wholly inside the stand"
    assert _colours_seen(seen, low) <= flat, f"G14 (b): the stand shows {sorted(_colours_seen(seen, low) - flat)[:4]}"
    assert STAND_COLOUR in _colours_seen(seen, low)
    kit.check_all(result, an, recipe)


_UNCHANGED = {
    "ball": (lambda kit: kit.a_disc(20), Recipe()),
    "ball-token-mirror": (lambda kit: kit.a_disc(20), Recipe(style=Style.TOKEN, back=BackMode.MIRROR, base=NONE)),
    "face": (lambda kit: kit.analysis("face"), Recipe(back=BackMode.MIRROR)),
    "marker-pawn": (lambda kit: kit.analysis("marker"), Recipe(style=Style.PAWN, base=BaseShape.SQUARE)),
    "winged-parts": (lambda kit: kit.analysis("winged"), Recipe(parts=(wings_part(Build.SLAB, Layer.BACK),))),
    "figure-step-2": (lambda kit: kit.a_figure(64), Recipe(tuning=Tuning(mesh_step=2))),
}


@pytest.mark.parametrize("name", list(_UNCHANGED))
def test_G14_the_picture_never_changes_the_vertex_colours(built, kit, name):
    """"The picture never changes the vertex colours: they stay the flat
    region colours of G4" - read as: the model built with the picture has the
    very same colour per point as the one built without it."""
    make, recipe = _UNCHANGED[name]
    plain = make(kit)
    pictured = kit.with_picture(plain, "blocks", 2)
    without, with_it = built(plain, recipe), built(pictured, recipe)
    assert with_it.mesh.colors.shape == without.mesh.colors.shape, "the picture changed the number of points"
    assert np.array_equal(with_it.mesh.colors, without.mesh.colors), "G14: the picture changed vertex colours"
    kit.check_G4(with_it, pictured, recipe)
    assert not (kit.colour_set(with_it.mesh) & set(kit.PICTURE_COLOURS)), "G14: picture colours appear among the vertex colours"


@pytest.mark.parametrize("name", list(_UNCHANGED))
def test_G14a_flat_colors_true_with_a_picture_gives_the_same_arrays_as_without_one(built, kit, name):
    make, recipe = _UNCHANGED[name]
    recipe = recipe.model_copy(update={"tuning": recipe.tuning.model_copy(update={"flat_colors": True})})
    plain = make(kit)
    for scale in (1, 4):
        pictured = kit.with_picture(plain, "quarters", scale)
        assert kit.texture_case(pictured, recipe) == "flat"
        without, with_it = built(plain, recipe), built(pictured, recipe)
        assert kit.mesh_bytes(with_it.mesh) == kit.mesh_bytes(without.mesh), "flat_colors True: the picture must make no difference"
        assert with_it.stats == without.stats


@pytest.mark.parametrize(
    "pictured, flat_colors, paint_outlines",
    [(False, False, True), (False, True, True), (False, False, False), (True, True, True), (True, False, False), (True, True, False)],
    ids=["no-picture", "no-picture-flat", "no-picture-no-outlines", "picture-flat", "picture-no-outlines", "picture-flat-no-outlines"],
)
@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
def test_G14a_the_flat_colour_texture_is_used_without_a_picture_with_flat_colors_or_without_outlines(built, kit, back, pictured, flat_colors, paint_outlines):
    """Case (a): the texture follows the vertex-colour rules - every corner
    shows a colour G4 allows and most corners show their vertex colour."""
    an = kit.analysis("face")
    if pictured:
        an = kit.with_picture(an, "quarters", 2)
    recipe = Recipe(back=back, tuning=Tuning(flat_colors=flat_colors, paint_outlines=paint_outlines))
    assert kit.texture_case(an, recipe) == "flat"
    result = built(an, recipe)
    kit.check_G14_flat(result, an, recipe)
    seen = _colours_seen(kit.texture_at_corners(result.mesh), np.ones(result.mesh.face_count * 3, dtype=bool))
    allowed = {kit.YELLOW, kit.BLUE, STAND_COLOUR} | ({kit.BLACK} if paint_outlines else set())
    assert seen <= allowed, f"G14 (a): the texture shows {sorted(seen - allowed)[:4]}"
    assert kit.YELLOW in seen
    kit.check_all(result, an, recipe)


def test_G14b_a_picture_makes_a_difference_only_to_the_texture(built, kit):
    """Same drawing, same recipe: with the picture the texture differs, the
    shape and the vertex colours do not."""
    plain = kit.a_disc(20)
    pictured = kit.with_picture(plain, "quarters", 2)
    recipe = Recipe()
    without, with_it = built(plain, recipe), built(pictured, recipe)
    assert not np.array_equal(with_it.mesh.texture, without.mesh.texture)
    for a, b in zip(with_it.mesh.size, without.mesh.size):
        assert a == pytest.approx(b, rel=1e-6)
    assert with_it.stats.volume_mm3 == pytest.approx(without.stats.volume_mm3, rel=1e-6)
    seen = _colours_seen(kit.texture_at_corners(with_it.mesh), np.ones(with_it.mesh.face_count * 3, dtype=bool))
    assert {kit.TEAL, kit.PINK, kit.LIME, kit.NAVY} <= seen, "all four quarters of the picture are on the model"


def test_G14b_a_picture_whose_areas_are_the_regions_in_another_shade(built, kit):
    """A picture closer to a real one: every region drawn in its own shade,
    none of them the region's representative colour."""
    an = kit.a_figure(96)
    lab = np.asarray(an.labels)
    shade = np.array([(255, 255, 255)] + [tuple(min(255, c + 30) for c in r.color) for r in an.regions], dtype=np.uint8)
    pictured = kit.remake(an, picture=np.repeat(np.repeat(shade[lab], 2, axis=0), 2, axis=1))
    recipe = Recipe(tuning=Tuning(mesh_step=2, texture_size=512), back=BackMode.MIRROR)
    result = built(pictured, recipe)
    for facing in (1, -1):
        sure, at_most, wrong = kit.picture_score(result, pictured, recipe, facing)
        assert sure >= 150 and wrong <= 0.10 * at_most, f"G14 (b): facing {facing}: {wrong} wrong of about {at_most} ({sure} sure)"
    kit.check_all(result, pictured, recipe)


_PICTURED = [
    ("disc-default", lambda kit: kit.analysis("disc8"), None, "quarters", 1),
    ("disc-default-fine-picture", lambda kit: kit.a_disc(20), None, "blocks", 4),
    ("face-mirror-no-stand", lambda kit: kit.analysis("face"), Recipe(back=BackMode.MIRROR, base=NONE), "left-right", 2),
    ("face-default", lambda kit: kit.analysis("face"), None, "top-bottom", 2),
    ("gingerbread-token-thin", lambda kit: kit.analysis("gingerbread"), Recipe(style=Style.TOKEN, thickness=Thickness.THIN), "blocks", 1),
    ("pawn-lathe-round", lambda kit: kit.analysis("pawn"), Recipe(style=Style.PAWN, thickness=Thickness.ROUND), "top-bottom", 4),
    ("winged-slab-back", lambda kit: kit.analysis("winged"), Recipe(parts=(wings_part(Build.SLAB, Layer.BACK),)), "blocks", 2),
    ("winged-inflate-front-mirror", lambda kit: kit.analysis("winged"), Recipe(back=BackMode.MIRROR, base=NONE, parts=(wings_part(Build.INFLATE, Layer.FRONT),)), "quarters", 2),
    ("winged-lathe-middle-square", lambda kit: kit.analysis("winged"), Recipe(base=BaseShape.SQUARE, parts=(wings_part(Build.LATHE, Layer.MIDDLE),)), "left-right", 1),
    ("shadow-skipped", lambda kit: kit.analysis("shadowed"), Recipe(parts=(Part(name="shadow", regions=(2,), build=Build.SKIP),)), "quarters", 2),
    ("two-blobs-no-stand", lambda kit: kit.analysis("two_blobs"), Recipe(base=NONE), "left-right", 4),
    ("grid-of-32-regions", lambda kit: kit.analysis("grid32"), Recipe(back=BackMode.MIRROR), "blocks", 1),
    ("full-raster", lambda kit: kit.analysis("full16"), None, "one", 4),
    ("marker-custom-stand", lambda kit: kit.analysis("marker"), Recipe(base=BaseShape.SQUARE, base_color=(0, 200, 255)), "quarters", 2),
    ("lshape-token-no-stand", lambda kit: kit.analysis("lshape"), Recipe(style=Style.TOKEN, base=NONE), "blocks", 2),
    ("figure-step-2", lambda kit: kit.a_figure(64), Recipe(tuning=Tuning(mesh_step=2)), "quarters", 2),
    ("figure-step-4-mirror", lambda kit: kit.a_figure(128), Recipe(back=BackMode.MIRROR, tuning=Tuning(mesh_step=4)), "blocks", 1),
    ("hairy-token", lambda kit: _hairy(kit), Recipe(style=Style.TOKEN, base=NONE), "top-bottom", 2),
]


@pytest.mark.parametrize("make, recipe, pattern, scale", [case[1:] for case in _PICTURED], ids=[case[0] for case in _PICTURED])
def test_G1_to_G17_hold_with_a_picture_present(built, kit, make, recipe, pattern, scale):
    """Watertight, right way out, placed and sized, colours, stand, stats,
    texture, grid, nothing lost - all with the player's picture on board."""
    an = kit.with_picture(make(kit), pattern, scale)
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    assert result.stats.watertight is True
    assert not (kit.colour_set(result.mesh) & set(kit.PICTURE_COLOURS)), "vertex colours are region colours, never picture colours"


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_G5_repeatable_with_a_picture_texture_included(build, kit, scale):
    an = kit.with_picture(kit.analysis("face"), "quarters", scale)
    recipe = Recipe(back=BackMode.MIRROR, tuning=Tuning(mesh_step=2, texture_size=512))
    first, second = build(an, recipe), build(an, recipe)
    assert first.mesh.texture.tobytes() == second.mesh.texture.tobytes(), "G5: the texture made from the picture differs between two runs"
    assert kit.mesh_bytes(first.mesh) == kit.mesh_bytes(second.mesh)
    assert first.stats == second.stats and first.warnings == second.warnings
    twin = SketchAnalysis.from_labels(
        an.labels.tolist(), [tuple(r.color) for r in an.regions], [r.kind for r in an.regions], picture=an.picture.tolist()
    )
    assert kit.mesh_bytes(build(twin, recipe).mesh) == kit.mesh_bytes(first.mesh), "an equal analysis made separately gives the same arrays"


def test_G14_the_picture_is_not_modified_and_not_kept_by_reference(build, kit):
    an = kit.with_picture(kit.a_disc(10), "quarters", 2)
    before = an.picture.tobytes()
    result = build(an, Recipe())
    assert an.picture.tobytes() == before and not an.picture.flags.writeable
    assert not np.shares_memory(result.mesh.texture, an.picture)


# ==========================================================================
# G13 / G9 - a stroke on its own keeps its colour
# ==========================================================================
def _stick(kit, kind=RegionKind.OUTLINE):
    """A blue blob (1, FILL) with two strokes of another kind (2): an arm 49
    pixels long to the right and a leg 29 pixels long downward, each 3 pixels
    thick.  N of G13 is 8 pixels here, so the outer 28 pixels of the arm and
    the last pixels of the leg stand on their own (more than 2 N from the
    blob)."""
    lab = np.zeros((50, 70), dtype=np.uint8)
    lab[9:12, 10:67] = 2
    lab[10:47, 9:12] = 2
    lab[_round(50, 70, 10, 10, 7)] = 1
    return kit.make(lab, [kit.BLUE, kit.BLACK], [RegionKind.FILL, kind])


@pytest.mark.parametrize("back", list(BackMode), ids=lambda b: b.value)
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("kind", [RegionKind.OUTLINE, RegionKind.DETAIL], ids=lambda k: k.value)
def test_G13_a_stroke_on_its_own_keeps_its_colour_on_the_rim_and_the_back(built, kit, kind, style, back):
    """"the arms and legs of a stick figure stay the colour the player drew
    them" - on the rim and on the back, under PLAIN too."""
    an = _stick(kit, kind)
    recipe = Recipe(style=style, back=back, base=NONE)
    result = built(an, recipe)
    m = result.mesh
    alone = kit.on_its_own(result, an, recipe)
    assert alone.sum() >= 60, "the far ends of the strokes are in the model (G17) and far from the blob"
    carried = {tuple(int(c) for c in row) for row in np.unique(m.colors[alone], axis=0)}
    assert carried == {kit.BLACK}, f"G13: a stroke on its own must keep its drawn colour all the way round, found {sorted(carried)}"
    kit.check_G13(result, an, recipe)
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("style", [Style.FIGURE, Style.TOKEN], ids=lambda s: s.value)
def test_G13_near_the_fill_the_same_stroke_still_leaves_no_dark_rim(built, kit, style):
    """Both halves of G13 on one drawing: where the stroke leaves the blob
    (a FILL pixel within N) side-on points do not carry its colour; far out
    they do."""
    an = _stick(kit)
    recipe = Recipe(style=style, base=NONE)
    result = built(an, recipe)
    m = result.mesh
    normals, defined = kit.vertex_normals(m.vertices, m.faces)
    side_on = defined & (np.abs(normals[:, 2]) < 0.25 - 1e-6)
    count, colours = kit.banned_near_a_fill(result, an, recipe, side_on)
    assert count == 0, f"G13: {count} side-on points within N of the blob carry {sorted(colours)}"
    alone = kit.on_its_own(result, an, recipe)
    assert alone.any(), "the far end of the stroke is in the model (G17)"
    rim = alone & side_on  # a thin ridge need not have side-on points; those it has keep the stroke's colour
    assert (m.colors[rim] == np.array(kit.BLACK, dtype=np.uint8)).all(), "G13: the rim of a stroke on its own keeps the stroke's colour"


def test_G13_strokes_on_their_own_with_the_default_recipe_and_at_a_coarse_step(built, kit):
    an = _stick(kit)
    for recipe in (ContractRecipe(tuning=ContractTuning(texture_size=256)), Recipe(tuning=Tuning(mesh_step=4))):
        result = built(an, recipe)
        alone = kit.on_its_own(result, an, recipe)
        assert alone.any()
        kit.check_all(result, an, recipe)


def test_G13_with_paint_outlines_off_a_lone_outline_stroke_takes_a_fill_colour_instead(built, kit):
    """G4 comes first: "With paint_outlines False, a colour that belongs only
    to OUTLINE regions is never used"."""
    an = _stick(kit, RegionKind.OUTLINE)
    recipe = Recipe(base=NONE, tuning=Tuning(paint_outlines=False))
    result = built(an, recipe)
    assert kit.colour_set(result.mesh) == {kit.BLUE}
    kit.check_all(result, an, recipe)


# ==========================================================================
# G16 - a front part does not fatten the body
# ==========================================================================
def _sword(kit, w: int, radius: int):
    """A green ball (1) holding a grey bar of even width ``w`` (2) that starts
    at the ball's middle and sticks out to the right, 3 w + 8 pixels past the
    ball.  Returns (analysis, (first column past the ball, last column of the
    bar, top row of the bar, bottom row of the bar))."""
    h = 2 * radius + 5
    reach = 3 * w + 8
    lab = np.zeros((h, 2 * radius + 5 + reach), dtype=np.uint8)
    lab[_round(*lab.shape, radius + 2, radius + 2, radius)] = 1
    past = int(np.nonzero(lab.any(axis=0))[0].max()) + 1
    top = radius + 2 - w // 2
    lab[top : top + w, radius + 2 : past + reach] = 2
    return kit.make(lab, [kit.GREEN, kit.GREY]), (past, past + reach - 1, top, top + w - 1)


@pytest.mark.parametrize("base", [NONE, BaseShape.DISC], ids=lambda b: b.value)
@pytest.mark.parametrize("build_word", [Build.SLAB, Build.INFLATE], ids=lambda b: b.value)
@pytest.mark.parametrize("w, step", [(8, 1), (12, 1), (16, 2)])
def test_G16_a_flat_front_part_sticking_out_of_a_normal_body_stays_flat(built, kit, w, step, build_word, base):
    """The "Checked as" sentence: over the stretch of the bar that is more
    than w away from the body, the model's depth is at most 0.5 * w."""
    an, (past, last, top, bottom) = _sword(kit, w, radius=14 if step == 1 else 22)
    recipe = Recipe(
        thickness=Thickness.NORMAL,
        base=base,
        parts=(Part(name="sword", regions=(2,), build=build_word, thickness=Thickness.FLAT, layer=Layer.FRONT),),
        tuning=Tuning(mesh_step=step),
    )
    result = built(an, recipe)
    stretch = (past + w + kit.SPOT_SLACK, last + 1 - 2.0)  # more than w from the ball, in columns
    count, depth = kit.depth_over(result, an, recipe, cols=stretch, rows=(top - 3.0, bottom + 1 + 3.0))
    assert count >= 8, "G17: the bar is in the model where it was drawn"
    limit = 0.5 * w * result.stats.pixel_mm
    assert depth <= 1.01 * limit, (
        f"G16: where the flat front bar ({w} pixels wide) sticks out past the body the model is {depth:.2f} mm deep, "
        f"at most 0.5 * w = {limit:.2f} mm is allowed - the body must not continue under it there"
    )
    kit.check_all(result, an, recipe)


def test_G16_the_body_continues_under_a_front_part_that_it_surrounds(built, kit):
    """"holes that FRONT parts leave in the body's outline are filled in": a
    patch on the chest is a part of its own, and the ball behind it is whole -
    over the patch the model is about as deep as the ball alone, not just as
    deep as the thin patch."""
    lab = np.zeros((33, 33), dtype=np.uint8)
    lab[_round(33, 33, 16, 16, 14)] = 1
    lab[12:21, 12:21] = 2
    an = kit.make(lab, [kit.GREEN, kit.RED])
    plain = Recipe(base=NONE)
    recipe = Recipe(base=NONE, parts=(Part(name="patch", regions=(2,), build=Build.SLAB, thickness=Thickness.FLAT, layer=Layer.FRONT),))
    whole, result = built(an, plain), built(an, recipe)
    kit.check_all(result, an, recipe)
    stretch = dict(cols=(14.0, 19.0), rows=(14.0, 19.0))  # the middle of the patch
    found_whole, depth_whole = kit.depth_over(whole, an, plain, **stretch)
    found, depth = kit.depth_over(result, an, recipe, **stretch)
    assert found_whole and found, "G17: there is surface in the middle of the ball"
    assert depth_whole >= 4.0 * whole.stats.pixel_mm, "a ball 29 pixels across is more than 4 pixels deep in the middle"
    assert depth >= 0.6 * depth_whole, (
        f"G16: over the patch the model is {depth:.2f} mm deep, the ball alone is {depth_whole:.2f} mm deep there - "
        f"the body must continue under a front part that it surrounds"
    )


# ==========================================================================
# Items stacked on the piece: layer_boxes and base_box
# ==========================================================================
def _holding(kit, boxes=True, item_rows=(14, 19)):
    """A red ball (the piece itself, drawing 0: columns 2..30) holding a grey
    bar (an item, drawing 1) that reaches to column 66."""
    lab = np.zeros((33, 70), dtype=np.uint8)
    lab[_round(33, 70, 16, 16, 14)] = 1
    lab[item_rows[0] : item_rows[1], 31:67] = 2
    more = dict(layers=[0, 1])
    if boxes:
        more["layer_boxes"] = [(2, 2, 30, 30), (22, item_rows[0], 66, item_rows[1] - 1)]
    return kit.make(lab, [kit.RED, kit.GREY], **more)


def test_layers_an_analysis_reports_the_piece_s_own_box(kit):
    an = _holding(kit)
    assert an.base_box == (2, 2, 30, 30) and an.silhouette_bbox == (2, 2, 66, 30)
    assert [r.layer for r in an.regions] == [0, 1]
    assert _holding(kit, boxes=False).base_box == (2, 2, 66, 30), "a single drawing: base_box is the silhouette's box"
    assert kit.remake(an, layer_boxes=[None, (22, 14, 66, 18)]).base_box == (2, 2, 66, 30)
    with pytest.raises(ValueError):
        kit.remake(an, layer_boxes=[(2, 2, 30, 30)])  # region 2 says drawing 1, there is no box for it
    with pytest.raises(ValueError):
        kit.remake(an, layer_boxes=[(2, 2, 30, 30), (22, 14, 70, 18)])  # outside the raster


@pytest.mark.parametrize("style", [Style.FIGURE, Style.TOKEN], ids=lambda s: s.value)
def test_layers_x0_is_the_middle_of_the_piece_s_own_drawing(built, kit, style):
    """"X = 0 is ... when items were stacked on the piece, the middle of the
    piece's own drawing, analysis.base_box"."""
    an = _holding(kit)
    recipe = Recipe(style=style, base=NONE)
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    pixel = 40.0 / 29.0  # no stand: the 29 rows of the drawing fill the whole height
    slack = 2.0 * result.stats.voxel_mm + 2.0 * pixel
    (x0, _, _), (x1, _, _) = result.mesh.bounds
    assert abs(x0 + 14.5 * pixel) <= slack and abs(x1 - 50.5 * pixel) <= slack, (
        f"the model spans X {x0:.2f}..{x1:.2f} mm; with X = 0 at the middle of the ball (column 16.5) it should span "
        f"{-14.5 * pixel:.2f}..{50.5 * pixel:.2f} - the ball's left edge 14.5 pixels to the left, the bar's end 50.5 to the right"
    )
    # the same drawing read as ONE drawing is centred on the whole of it
    single = built(_holding(kit, boxes=False), recipe)
    (s0, _, _), (s1, _, _) = single.mesh.bounds
    assert abs(s0 + s1) <= slack


@pytest.mark.parametrize("style", [Style.FIGURE, Style.TOKEN], ids=lambda s: s.value)
def test_layers_a_piece_does_not_jump_sideways_when_it_picks_up_an_item(built, kit, style):
    an = _holding(kit)
    alone_lab = np.where(np.asarray(an.labels) == 1, 1, 0).astype(np.uint8)
    alone = kit.make(alone_lab, [kit.RED])
    recipe = Recipe(style=style, base=NONE)
    before, after = built(alone, recipe), built(an, recipe)  # the item lies within the ball's height: same scale
    was, now = float(before.mesh.bounds[0][0]), float(after.mesh.bounds[0][0])  # the left edge is the ball's, with or without the bar
    slack = 2.0 * max(before.stats.voxel_mm, after.stats.voxel_mm) + 2.0 * 40.0 / 29.0
    assert abs(now - was) <= slack, f"the piece moved sideways: its left edge went from X = {was:.2f} to {now:.2f} mm"


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
def test_G8_layers_the_stand_stays_the_size_of_the_piece_itself(built, kit, base):
    """"When items were stacked on the piece W is the width of
    analysis.base_box instead, so the stand stays the size of the piece"."""
    an = _holding(kit)
    recipe = Recipe(base=base)
    result = built(an, recipe)
    pixel, grid = result.stats.pixel_mm, result.stats.voxel_mm
    r = 0.5 * 0.85 * 29 * pixel
    assert r > 0.18 * 40.0 and kit.stand_half_width(result, an, recipe) == pytest.approx(r)
    m = result.mesh
    low = m.vertices[:, 1] < 3.2 - 2.0 * grid
    assert low.any()
    reach_x, reach_z = float(np.abs(m.vertices[low, 0]).max()), float(np.abs(m.vertices[low, 2]).max())
    assert reach_x <= (r + grid) * 1.0001 and reach_z <= (r + grid) * 1.0001, (
        f"G8: the stand reaches |X| = {reach_x:.2f}, |Z| = {reach_z:.2f} mm; with W = the piece's own 29 pixels R is {r:.2f} mm "
        f"(sized from the whole drawing with its item it would be {0.5 * 0.85 * 65 * pixel:.2f})"
    )
    assert m.size[2] >= 1.9 * r * 0.9999, "G8: the Z size is at least 1.9 R"
    xs = m.vertices[low, 0]
    assert abs(xs.min() + xs.max()) <= grid + 0.02 * float(np.ptp(xs)), "G8: the stand is centred on X = 0, under the piece itself"
    kit.check_all(result, an, recipe)


def test_G8_layers_the_stand_goes_by_base_box_even_when_part_of_the_piece_is_rubbed_out(built, kit):
    """``layer_boxes`` holds what each drawing put on the raster BEFORE
    covering and rubbing out: the left of the ball is gone, its box is not."""
    lab = np.zeros((33, 33), dtype=np.uint8)
    lab[_round(33, 33, 16, 16, 14)] = 1
    lab[:, :12] = 0
    an = kit.make(lab, [kit.RED], layers=[0], layer_boxes=[(2, 2, 30, 30)])
    assert an.silhouette_bbox[0] == 12 and an.base_box == (2, 2, 30, 30)
    recipe = Recipe()
    result = built(an, recipe)
    r = 0.5 * 0.85 * 29 * result.stats.pixel_mm
    assert r > 0.18 * 40.0
    assert result.mesh.size[2] >= 1.9 * r * 0.9999, (
        f"G8: Z size {result.mesh.size[2]:.2f} mm, need at least 1.9 R = {1.9 * r:.2f} with W = base_box's 29 pixels"
    )
    kit.check_all(result, an, recipe)
    slab = built(an, Recipe(style=Style.TOKEN, base=NONE, tuning=Tuning(smooth=0)))
    (x0, _, _), (x1, _, _) = slab.mesh.bounds
    slack = slab.stats.voxel_mm + 2.5 * slab.stats.pixel_mm
    assert abs(x0 + 4.5 * slab.stats.pixel_mm) <= slack and abs(x1 - 14.5 * slab.stats.pixel_mm) <= slack, (
        f"X = 0 is the middle of base_box (column 16.5): what is left spans columns 12..30, X {x0:.2f}..{x1:.2f} mm"
    )


def test_layers_without_layer_boxes_region_layers_change_nothing(build, kit):
    """The shape contract speaks of stacked items only "when layer_boxes is
    not empty": numbering the regions by drawing alone changes nothing."""
    numbered = _holding(kit, boxes=False)
    plain = kit.make(numbered.labels, [kit.RED, kit.GREY])
    assert [r.layer for r in numbered.regions] == [0, 1] and numbered.layer_boxes == ()
    for recipe in (Recipe(), Recipe(style=Style.TOKEN, base=NONE)):
        a, b = build(numbered, recipe), build(plain, recipe)
        assert kit.mesh_bytes(a.mesh) == kit.mesh_bytes(b.mesh)
        assert a.stats == b.stats


def test_layers_a_base_box_equal_to_the_drawing_s_box_places_the_piece_as_before(built, kit):
    plain = kit.analysis("gingerbread")
    boxed = kit.remake(plain, layer_boxes=[plain.silhouette_bbox])
    for recipe in (Recipe(), Recipe(style=Style.PAWN, base=NONE)):
        a, b = built(plain, recipe), built(boxed, recipe)
        kit.check_all(b, boxed, recipe)
        for lo_a, lo_b, hi_a, hi_b in zip(a.mesh.bounds[0], b.mesh.bounds[0], a.mesh.bounds[1], b.mesh.bounds[1]):
            assert lo_a == pytest.approx(lo_b, abs=1e-3) and hi_a == pytest.approx(hi_b, abs=1e-3)


def _stacked_cases(kit) -> dict:
    """name -> (analysis, recipe): pieces with items on every side."""
    cases: dict = {}
    held = _holding(kit)
    sword = Part(name="sword", regions=(2,), build=Build.SLAB, thickness=Thickness.FLAT, layer=Layer.FRONT)
    cases["bar-painted-on"] = (held, Recipe())
    cases["bar-as-a-flat-front-part"] = (held, Recipe(parts=(sword,)))
    cases["bar-as-a-back-part-no-stand"] = (held, Recipe(base=NONE, parts=(sword.model_copy(update={"layer": Layer.BACK, "build": Build.INFLATE}),)))
    cases["bar-skipped"] = (held, Recipe(parts=(Part(name="sword", regions=(2,), build=Build.SKIP),)))
    cases["piece-skipped-bar-left-with-a-stand"] = (held, Recipe(parts=(Part(name="piece", regions=(1,), build=Build.SKIP),)))
    cases["piece-skipped-bar-left-no-stand"] = (held, Recipe(base=NONE, parts=(Part(name="piece", regions=(1,), build=Build.SKIP),)))
    cases["token-mirror"] = (held, Recipe(style=Style.TOKEN, back=BackMode.MIRROR, base=BaseShape.SQUARE))
    cases["with-a-picture"] = (kit.with_picture(held, "quarters", 2), Recipe(back=BackMode.MIRROR))
    lab = np.zeros((44, 40), dtype=np.uint8)
    lab[_round(44, 40, 19, 26, 14)] = 1
    lab[2:12, 12:27] = 2  # a hat above the piece
    lab[8:12, 6:33] = 3  # ... with a brim
    hat = kit.make(lab, [kit.RED, kit.PURPLE, kit.PURPLE], layers=[0, 1, 1], layer_boxes=[(5, 12, 33, 40), (6, 2, 32, 14)])
    cases["hat-on-top"] = (hat, Recipe())
    cases["hat-as-a-part-pawn"] = (hat, Recipe(style=Style.PAWN, parts=(Part(name="hat", regions=(2, 3), build=Build.INFLATE),)))
    lab = np.zeros((40, 60), dtype=np.uint8)
    lab[4:36, 2:22] = 3  # a cape behind, to the left (drawing 2, stacked under)
    lab[_round(40, 60, 30, 20, 14)] = 1
    lab[30:38, 40:58] = 2  # a bag to the right (drawing 1)
    both = kit.make(
        lab, [kit.RED, kit.ORANGE, kit.BLUE], layers=[0, 1, 2], layer_boxes=[(16, 6, 44, 34), (40, 30, 57, 37), (2, 4, 30, 35)]
    )
    cases["cape-and-bag"] = (both, Recipe(parts=(Part(name="cape", regions=(3,), build=Build.SLAB, layer=Layer.BACK),)))
    cases["cape-and-bag-no-stand"] = (both, Recipe(base=NONE, back=BackMode.MIRROR))
    return cases


@pytest.mark.parametrize(
    "name",
    [
        "bar-painted-on", "bar-as-a-flat-front-part", "bar-as-a-back-part-no-stand", "bar-skipped",
        "piece-skipped-bar-left-with-a-stand", "piece-skipped-bar-left-no-stand", "token-mirror", "with-a-picture",
        "hat-on-top", "hat-as-a-part-pawn", "cape-and-bag", "cape-and-bag-no-stand",
    ],
)
def test_layers_every_guarantee_holds_for_a_piece_with_items(built, kit, name):
    an, recipe = _stacked_cases(kit)[name]
    assert an.layer_boxes
    result = built(an, recipe)
    kit.check_all(result, an, recipe)
    if recipe.base is not NONE:
        xs = result.mesh.vertices[result.mesh.vertices[:, 1] < 0.5 * 3.2, 0]
        assert abs(xs.min() + xs.max()) <= result.stats.voxel_mm + 0.02 * float(np.ptp(xs)), "G8: the stand is centred on X = 0"


# ==========================================================================
# G17 - nothing drawn is lost
# ==========================================================================
def _thin_drawings() -> dict:
    """Label maps full of things too thin for the building grid."""
    maps: dict = {}
    lab = np.zeros((30, 25), dtype=np.uint8)
    lab[_round(30, 25, 12, 19, 8)] = 1
    lab[2:11, 12] = 2
    maps["a-hair-on-a-ball"] = lab
    lab = np.zeros((21, 41), dtype=np.uint8)
    lab[_round(21, 41, 20, 10, 7)] = 1
    lab[9, 2:13] = 2
    lab[11, 28:39] = 2
    lab[7, 28:39] = 2
    maps["whiskers-left-and-right"] = lab
    lab = np.zeros((28, 32), dtype=np.uint8)
    lab[_round(28, 32, 12, 14, 7)] = 1
    for row, col in ((2, 3), (3, 27), (9, 29), (16, 26), (24, 22), (25, 4), (20, 1)):
        lab[row, col] = 2
    maps["dust-round-a-ball"] = lab
    lab = np.zeros((20, 24), dtype=np.uint8)
    for k, (row, col) in enumerate(((3, 3), (3, 12), (4, 20), (10, 7), (11, 16), (16, 3), (16, 12), (15, 21))):
        lab[row : row + 1 + k % 2, col : col + 1 + k % 2] = 1
    maps["dots-only"] = lab
    lab = np.zeros((24, 24), dtype=np.uint8)
    lab[4, 2:22] = 1
    lab[8:22, 6] = 1
    for k in range(12):
        lab[9 + k, 10 + k] = 1
    maps["one-pixel-lines"] = lab
    yy, xx = np.mgrid[0:26, 0:26]
    ring = (xx - 12.5) ** 2 + (yy - 12.5) ** 2
    maps["a-thin-ring"] = ((ring <= 110) & (ring >= 88)).astype(np.uint8)
    lab = np.zeros((26, 26), dtype=np.uint8)
    lab[(ring <= 132) & (ring >= 110)] = 2
    lab[_round(26, 26, 12.5, 12.5, 4)] = 1
    maps["a-thin-ring-round-a-dot"] = lab
    lab = np.zeros((34, 22), dtype=np.uint8)
    lab[_round(34, 22, 10, 14, 7)] = 1
    lab[2:8, 10] = 2  # a hair on top ...
    lab[22:32, 7] = 2  # ... and two one-pixel legs: the top and the bottom of the drawing are thin
    lab[22:32, 13] = 2
    maps["thin-at-the-top-and-at-the-bottom"] = lab
    return maps


_THIN = _thin_drawings()


@pytest.mark.parametrize("step", [1, 2, 4])
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("name", list(_THIN))
def test_G17_nothing_drawn_is_lost(built, kit, name, style, step):
    """The "Checked as" sentence: every pixel of a puffed-up or slab body has
    model surface within 2 steps of its spot; every row of a spun body has
    surface within 2 steps of its height.  The model also keeps every other
    guarantee - in particular it is exactly H tall (G3) and
    ``pixel_mm * D`` is right (G15), which is what G17 makes possible."""
    lab = _THIN[name]
    an = kit.make(lab, [kit.RED, kit.BLACK][: int(lab.max())])
    recipe = Recipe(style=style, base=NONE if step == 2 else BaseShape.DISC, tuning=Tuning(mesh_step=step))
    try:
        result = built(an, recipe)
    except ShapeEmptyError as error:
        pytest.fail(f"G17: ShapeEmptyError although nothing is skipped: {error}")
    kit.check_G17(result, an, recipe)
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("style", [Style.FIGURE, Style.TOKEN], ids=lambda s: s.value)
def test_G17_the_top_and_the_bottom_of_the_drawing_are_in_the_model(built, kit, style):
    """"So the top and bottom of the drawing are always in the model (which
    is what lets G3 and G15 hold together)"."""
    an = kit.make(_THIN["thin-at-the-top-and-at-the-bottom"], [kit.RED, kit.BLACK])
    for step in (1, 2):
        recipe = Recipe(style=style, base=NONE, tuning=Tuning(mesh_step=step))
        result = built(an, recipe)
        kit.check_G3(result, recipe, an)  # the piece is H tall (the thin hair may add a fraction of a grid spacing)
        assert result.stats.pixel_mm * 30 == pytest.approx(40.0, rel=0.05), "G15: pixel_mm * D is the height (D = 30 rows)"
        surface = kit.surface_cells(result, an, recipe, (0, 0, 21, 33))  # the pixels the model's surface lies in front of
        away = kit.distance_to(surface)
        reach = 2.0 * step + 1.45  # 2 steps, measured between pixel centres
        assert away[2, 10] <= reach, f"G17: no surface within 2 steps of the tip of the hair (nearest: {away[2, 10]:.1f} pixels)"
        for col in (7, 13):
            assert away[31, col] <= reach, f"G17: no surface within 2 steps of the foot in column {col} (nearest: {away[31, col]:.1f} pixels)"


@pytest.mark.parametrize("layer", list(Layer), ids=lambda v: v.value)
@pytest.mark.parametrize("build_word", [Build.INFLATE, Build.LATHE, Build.SLAB], ids=lambda b: b.value)
def test_G17_a_thin_feature_listed_as_a_part_is_built_or_painted_on_the_body_never_lost(built, kit, build_word, layer):
    """"A separately built part that has to be dropped is painted on the
    body, where the same promise holds": hair and whiskers as parts."""
    for name in ("a-hair-on-a-ball", "whiskers-left-and-right"):
        an = kit.make(_THIN[name], [kit.RED, kit.BLACK])
        recipe = Recipe(base=NONE, parts=(Part(name="thin", regions=(2,), build=build_word, layer=layer),))
        result = built(an, recipe)
        if "thin" not in result.stats.parts_built:
            assert len(result.warnings) >= 1, "a part that is dropped must be mentioned in warnings"
        kit.check_G17(result, an, recipe)
        kit.check_all(result, an, recipe)


@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_G17_what_is_left_after_skipping_the_body_is_still_built(built, kit, style):
    """Only the ball is skipped: the hair and the speck are all that is left,
    and they are built (ShapeEmptyError is for "every region is skipped")."""
    an = _hairy(kit)
    recipe = Recipe(style=style, base=NONE, parts=(Part(name="ball", regions=(1,), build=Build.SKIP),))
    try:
        result = built(an, recipe)
    except ShapeEmptyError as error:
        pytest.fail(f"ShapeEmptyError although regions 2 and 3 are not skipped: {error}")
    assert kit.RED not in kit.colour_set(result.mesh)
    kit.check_all(result, an, recipe)


@pytest.mark.parametrize("step", [1, 8])
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
def test_error_too_thin_is_no_longer_a_reason_for_shape_empty_error(build, kit, style, step):
    """contracts/shape.py, Errors: "ShapeEmptyError - nothing is left to
    build: every region is skipped (G17 means "too thin" is no longer a
    reason)"."""
    recipe = Recipe(style=style, tuning=Tuning(mesh_step=step))
    for name in ("single-pixel", "corner-pixel-on-smallest-raster", "vertical-line", "diagonal-line", "noise-dust", "one-pixel-ring"):
        labels, _ = _AWKWARD[name]
        an = kit.make(labels, _colours_for(int(labels.max())))
        try:
            result = build(an, recipe)
        except ShapeEmptyError as error:
            pytest.fail(f"{name}: ShapeEmptyError although nothing is skipped: {error}")
        kit.check_types(result)
        kit.check_G1(result)
        kit.check_G3(result, recipe, an)
        skip_all = Recipe(style=style, parts=(Part(name="all", regions=tuple(range(1, len(an.regions) + 1)), build=Build.SKIP),))
        with pytest.raises(ShapeEmptyError):
            build(an, skip_all)


# ==========================================================================
# G15 - the grid goes by the drawing's LONGER side
# ==========================================================================
def _low_wide(name: str) -> np.ndarray:
    if name == "bar-1x30":
        lab = np.zeros((9, 34), dtype=np.uint8)
        lab[4, 2:32] = 1
    elif name == "line-3x200":
        lab = np.zeros((9, 204), dtype=np.uint8)
        lab[3:6, 2:202] = 1
    elif name == "ellipse-70x12":
        yy, xx = np.mgrid[0:16, 0:74]
        lab = ((((xx - 36.5) / 35.0) ** 2 + ((yy - 7.5) / 6.0) ** 2) <= 1.0).astype(np.uint8)
    else:
        raise ValueError(name)
    return lab


@pytest.mark.parametrize("step", [1, 2, 4])
@pytest.mark.parametrize("style", list(Style), ids=lambda s: s.value)
@pytest.mark.parametrize("name", ["bar-1x30", "line-3x200"])
def test_G15_G17_low_wide_drawings_stay_small_and_complete(built, kit, name, style, step):
    """A single drawn line: the grid goes by its length, so it "stays a small,
    quick model instead of one with millions of triangles" - and by G17 every
    pixel of it is in the model."""
    lab = _low_wide(name)
    an = kit.make(lab, [kit.ORANGE])
    rows = int(lab.any(axis=1).sum())
    longer = int(lab.any(axis=0).sum())
    for base in (BaseShape.DISC, NONE) if step == 1 else ((NONE,) if style is Style.FIGURE else (BaseShape.DISC,)):
        recipe = Recipe(style=style, base=base, tuning=Tuning(mesh_step=step))
        started = time.perf_counter()
        result = built(an, recipe)
        seconds = time.perf_counter() - started
        s = result.stats
        stand = 0.0 if base is NONE else 3.2
        assert s.pixel_mm * rows == pytest.approx(40.0 - stand, rel=0.05), "G15: pixel_mm * D is H minus the stand"
        if longer >= 32 * step:
            assert s.voxel_mm == pytest.approx(step * s.pixel_mm, rel=0.01), f"G15: longer side {longer} >= 32 * {step}: exactly one step"
        else:
            asked = s.pixel_mm * longer / 32.0
            assert 0.5 * 0.95 * asked <= s.voxel_mm <= 1.05 * asked, (
                f"G15: longer side {longer} < 32 * {step}: voxel_mm {s.voxel_mm:.3f} must lie between half of and all of "
                f"pixel_mm * L / 32 = {asked:.3f}"
            )
        assert result.mesh.face_count < 1_000_000 and seconds < 60.0, (
            f"G15: a single drawn line must stay a small, quick model - {result.mesh.face_count} triangles in {seconds:.1f} s"
        )
        kit.check_G17(result, an, recipe)
        kit.check_all(result, an, recipe)


@pytest.mark.parametrize("step", [1, 2])
def test_G15_a_low_wide_drawing_is_built_exactly_as_asked(built, kit, step):
    """70 pixels wide, 12 tall: L = 70 is at least 32 * mesh_step for steps 1
    and 2, so the grid is exactly one step although the HEIGHT is far below
    32 steps - and the drawing turned on its side is built on the same grid."""
    lab = _low_wide("ellipse-70x12")
    lying, standing = kit.make(lab, [kit.ORANGE]), kit.make(np.ascontiguousarray(lab.T), [kit.ORANGE])
    recipe = Recipe(base=NONE, tuning=Tuning(mesh_step=step))
    assert kit.live_bbox_px(lying, recipe) == (70, 12) and kit.live_bbox_px(standing, recipe) == (12, 70)
    for an in (lying, standing):
        result = built(an, recipe)
        assert result.stats.voxel_mm == pytest.approx(step * result.stats.pixel_mm, rel=0.01), (
            f"G15: voxel_mm is {result.stats.voxel_mm / result.stats.pixel_mm:.3f} working pixels, expected exactly {step}"
        )
        kit.check_all(result, an, recipe)


def test_G15_a_coarser_step_gives_fewer_triangles_on_a_wide_drawing_too(built, kit):
    an = kit.make(_low_wide("ellipse-70x12"), [kit.ORANGE])
    faces = [built(an, Recipe(base=NONE, tuning=Tuning(mesh_step=step))).mesh.face_count for step in (1, 2)]
    assert faces[0] > faces[1], f"G15: triangle counts {faces} for mesh_step 1 and 2"


@pytest.mark.parametrize("step", [4, 8])
def test_G15_a_low_wide_drawing_below_32_steps_is_built_finer_by_its_longer_side(built, kit, step):
    lab = _low_wide("ellipse-70x12")
    an = kit.make(lab, [kit.ORANGE])
    recipe = Recipe(base=NONE, tuning=Tuning(mesh_step=step))
    result = built(an, recipe)
    asked = result.stats.pixel_mm * 70 / 32.0
    assert 0.5 * 0.95 * asked <= result.stats.voxel_mm <= 1.05 * asked, (
        f"G15: voxel_mm {result.stats.voxel_mm:.3f} mm, expected between half of and all of pixel_mm * L / 32 = {asked:.3f}"
    )
    kit.check_all(result, an, recipe)
