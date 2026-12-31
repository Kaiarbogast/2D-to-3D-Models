"""Contract tests for the ``shape`` module (black box).

Source of truth: contracts/shape.py (rules G1-G12, "forgiving the recipe",
errors), contracts/recipe.py (meaning of the recipe words), contracts/sketch.py
(how a drawing is described) and contracts/mesh.py (the model).  Every numbered
rule has at least one test whose name carries the rule number.

The module is reached only through ``from sketch2piece.shape import build``
(fixtures ``build`` and its remembering twin ``built`` in conftest.py).
Rasters are kept small because the builder's cost grows with the cube of the
raster size; the one "realistic size" case is at the end of the file.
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
    Recipe,
    Style,
    Thickness,
    Tuning,
)
from contracts.shape import ShapeEmptyError, ShapeError, ShapeInputError, ShapeResult, ShapeStats
from contracts.sketch import RegionKind, SketchAnalysis

NONE = BaseShape.NONE
THICKNESS_ORDER = [Thickness.FLAT, Thickness.THIN, Thickness.NORMAL, Thickness.ROUND]
STAND_COLOUR = tuple(DEFAULT_BASE_COLOR)


def wings_part(build=Build.SLAB, layer=Layer.BACK, thickness=Thickness.NORMAL, regions=(2, 3), **more) -> Part:
    return Part(name="wings", regions=regions, build=build, thickness=thickness, layer=layer, **more)


# A spread of drawings and recipes.  Every drawing here contains a filled
# circle of radius 3 or more, so by G12 each of them must build.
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
    ("two-blobs-on-disc", "two_blobs", None),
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
    explicit_recipe = build(analysis=an, recipe=Recipe())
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
def test_G1_watertight_flag_means_two_triangles_on_every_edge(built, kit, drawing, recipe):
    result = built(kit.analysis(drawing), recipe)
    by_index = bool((kit.edge_use_counts(result.mesh.faces) == 2).all())
    by_point = bool((kit.edge_use_counts(kit.weld(result.mesh.vertices, result.mesh.faces)) == 2).all())
    assert result.stats.watertight in (by_index, by_point)


@gallery
def test_G2_right_way_out_and_volume_matches_stats(built, kit, drawing, recipe):
    kit.check_G2(built(kit.analysis(drawing), recipe))


@gallery
def test_G3_placed_and_sized(built, kit, drawing, recipe):
    kit.check_G3(built(kit.analysis(drawing), recipe), recipe or Recipe(), kit.analysis(drawing))


@gallery
def test_G8_with_a_stand_the_piece_is_at_least_as_wide_as_the_smallest_stand(built, kit, drawing, recipe):
    kit.check_G8_minimum(built(kit.analysis(drawing), recipe), recipe or Recipe())


@gallery
def test_G4_colours_come_from_the_drawing(built, kit, drawing, recipe):
    kit.check_G4(built(kit.analysis(drawing), recipe), kit.analysis(drawing), recipe or Recipe())


@gallery
def test_G11_stats_describe_the_mesh(built, kit, drawing, recipe):
    result = built(kit.analysis(drawing), recipe)
    kit.check_G11(result)
    kit.check_G2(result)  # the volume part of "stats are true"
    kit.check_parts_built(result, recipe or Recipe())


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


def test_mapping_voxel_size_is_one_working_pixel(built, kit):
    """With no stand the drawing alone fills the height, so one working pixel
    (stats.voxel_mm) is about H / (pixel rows of the drawing)."""
    an = kit.analysis("rect")  # 20 pixel rows
    result = built(an, Recipe(style=Style.TOKEN, base=NONE))
    assert result.stats.voxel_mm == pytest.approx(40.0 / 20.0, rel=0.15)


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
    recipe_twin = Recipe.model_validate_json(Recipe().model_dump_json())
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
    """A narrow drawing (8 x 32 pixels): 0.5 * 1.15 * W is below 0.18 * H
    whatever the exact scale, so R = 0.18 * H."""
    recipe = Recipe(base=base, tuning=Tuning(height_mm=height))
    result = built(kit.analysis("tall_bar"), recipe)
    r = 0.18 * height
    width, _, depth = result.mesh.size
    assert width >= 1.9 * r, f"G8: X size {width:.3f} mm, need at least {1.9 * r:.3f}"
    assert depth >= 1.9 * r, f"G8: Z size {depth:.3f} mm, need at least {1.9 * r:.3f}"
    # the stand's half-width IS R: it is not far bigger either
    assert width <= 2.0 * r * 1.3 and depth <= 2.0 * r * 1.3


@pytest.mark.parametrize("base", [BaseShape.DISC, BaseShape.SQUARE], ids=lambda b: b.value)
@pytest.mark.parametrize("base_scale", [1.15, 2.0, 3.0])
def test_G8_stand_width_follows_the_drawing_and_base_scale(built, kit, base, base_scale):
    """A wide drawing (31 x 13 pixels).  The drawing stands on a stand of
    height 0.08 * H, so it is at least (H - 0.08 * H) tall and one pixel is at
    least that divided by its 13 rows: a safe lower bound for W."""
    an = kit.analysis("wide_ellipse")
    c0, r0, c1, r1 = an.silhouette_bbox
    height = 40.0
    recipe = Recipe(base=base, tuning=Tuning(height_mm=height, base_scale=base_scale))
    result = built(an, recipe)
    w_low = (c1 - c0) * (height - 0.08 * height) / (r1 - r0 + 1)
    r_low = 0.97 * max(0.5 * base_scale * w_low, 0.18 * height)
    width, _, depth = result.mesh.size
    assert width >= 1.9 * r_low, f"G8: X size {width:.3f} mm, need at least {1.9 * r_low:.3f}"
    assert depth >= 1.9 * r_low, f"G8: Z size {depth:.3f} mm, need at least {1.9 * r_low:.3f}"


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
    behind = m.vertices[:, 2] < -2.0 * result.stats.voxel_mm
    assert behind.any(), "a face 27 pixels wide at NORMAL thickness is more than four voxels deep"
    back_colours = {tuple(int(c) for c in row) for row in np.unique(m.colors[behind], axis=0)}
    assert kit.BLUE not in back_colours, "G9: PLAIN back must not carry the eye's colour"
    assert kit.BLACK not in back_colours, "G9: PLAIN back must not carry the outline's colour"
    assert kit.YELLOW in back_colours, "G9: the nearest FILL colour is used on the back instead"
    kit.check_G9_plain(result, an, recipe)


def test_G9_plain_is_the_default_back(built, kit):
    an = kit.analysis("face")
    assert Recipe().back is BackMode.PLAIN
    result = built(an)
    kit.check_G9_plain(result, an, Recipe())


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
        assert result.stats.components in kit.component_candidates(result.mesh)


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
    """name -> (labels, must_build).  ``must_build`` is True when the map
    contains a filled circle of radius >= 3, so G12 forbids ShapeEmptyError."""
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
def test_awkward_label_maps_give_a_result_or_shape_empty_error(build, kit, map_name, recipe_name):
    labels, must_build = _AWKWARD[map_name]
    an = kit.make(labels, _colours_for(int(labels.max())))
    recipe = _AWKWARD_RECIPES[recipe_name]
    try:
        result = build(an, recipe)
    except ShapeEmptyError:
        assert not must_build, "G12: this map contains a filled circle of radius >= 3, it must build"
        return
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
    try:
        result = build(an, recipe)
    except ShapeEmptyError:
        return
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
# The realistic size: 128 working pixels (the sketch module's default)
# ==========================================================================
@pytest.fixture(scope="module")
def realistic(build, kit):
    an = kit.analysis("figure128")
    recipe = Recipe(
        subject="green dragon with red wings",
        parts=(Part(name="wings", regions=(3, 4), build=Build.SLAB, thickness=Thickness.THIN, layer=Layer.BACK),),
    )
    started = time.perf_counter()
    result = build(an, recipe)
    seconds = time.perf_counter() - started
    return an, recipe, result, seconds


def test_realistic_size_128_pixels_satisfies_every_guarantee(realistic, kit):
    an, recipe, result, _ = realistic
    kit.check_all(result, an, recipe)
    assert result.stats.parts_built == ("wings",)
    assert kit.colour_set(result.mesh) >= {kit.GREEN, kit.YELLOW, kit.RED, STAND_COLOUR}


def test_realistic_size_128_pixels_builds_in_under_a_minute(realistic):
    """shape.py, Cost: "A 128-pixel analysis should build in well under a
    minute on a laptop"."""
    _, _, _, seconds = realistic
    assert seconds < 60.0, f"the 128-pixel build took {seconds:.1f} s"


def test_realistic_size_128_pixels_voxel_is_one_working_pixel(realistic):
    an, recipe, result, _ = realistic
    _, r0, _, r1 = an.silhouette_bbox
    rows = r1 - r0 + 1
    height = recipe.tuning.height_mm
    # the drawing stands on a stand 0.08 * H high: one pixel is between
    # (H - stand) / rows and H / rows, give or take smoothing
    assert 0.85 * (height - 0.08 * height) / rows <= result.stats.voxel_mm <= 1.15 * height / rows
