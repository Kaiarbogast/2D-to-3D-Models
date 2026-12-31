"""Property-based tests for the ``shape`` module (black box, Hypothesis).

The central property, from contracts/shape.py: for ANY SketchAnalysis and ANY
Recipe, ``build`` either returns a result that satisfies the contract's
guarantees or raises one of the two documented errors (ShapeInputError,
ShapeEmptyError).  Nothing else may escape.

Label maps are kept tiny (8 to 22 pixels) because the builder's cost grows
with the cube of the raster size.  The runs are derandomised and keep no
example database, so every run tries exactly the same inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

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
from contracts.mesh import MAX_TEXTURE, MIN_TEXTURE, Mesh
from contracts.shape import ShapeEmptyError, ShapeInputError
from contracts.sketch import MAX_REGIONS, RegionKind, SketchAnalysis

COMMON = dict(
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much],
)

GEOMETRY = [Build.INFLATE, Build.LATHE, Build.SLAB]
NEVER_SKIP = GEOMETRY + [Build.PAINT]

# --------------------------------------------------------------------------
# Strategies: drawings
# --------------------------------------------------------------------------
PALETTE = [
    (200, 40, 40), (40, 160, 60), (40, 60, 200), (230, 200, 40), (20, 20, 20),
    (250, 250, 250), (0, 0, 0), (255, 255, 255), tuple(DEFAULT_BASE_COLOR),
]
colours = st.one_of(
    st.sampled_from(PALETTE),
    st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255)),
)


def compact(labels: np.ndarray) -> np.ndarray:
    """Re-number the ids so they run 1..N with no gaps (0 stays background)."""
    values = np.unique(labels)
    values = values[values != 0]
    out = np.zeros(labels.shape, dtype=np.uint8)
    for new, old in enumerate(values.tolist(), start=1):
        out[labels == old] = new
    return out


@st.composite
def noise_maps(draw):
    """Every pixel chosen independently: specks, pinches, checkerboards."""
    h, w = draw(st.integers(8, 16)), draw(st.integers(8, 16))
    top = draw(st.integers(1, 6))
    return draw(hnp.arrays(np.uint8, (h, w), elements=st.integers(0, top)))


@st.composite
def blob_maps(draw):
    """A few circles, boxes, lines and dots painted over each other; sometimes
    on a completely filled raster."""
    h, w = draw(st.integers(8, 22)), draw(st.integers(8, 22))
    lab = np.zeros((h, w), dtype=np.uint8)
    if draw(st.sampled_from([False, False, False, True])):
        lab[:] = 1
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(draw(st.integers(1, 6))):
        label = draw(st.integers(0, 8))  # 0 rubs out
        what = draw(st.sampled_from(["disc", "box", "row", "column", "dot"]))
        cx, cy = draw(st.integers(0, w - 1)), draw(st.integers(0, h - 1))
        size = draw(st.integers(1, 9))
        if what == "disc":
            lab[(xx - cx) ** 2 + (yy - cy) ** 2 <= size * size] = label
        elif what == "box":
            lab[max(0, cy - size) : cy + size, max(0, cx - size // 2) : cx + size] = label
        elif what == "row":
            lab[cy, max(0, cx - size) : cx + size] = label
        elif what == "column":
            lab[max(0, cy - size) : cy + size, cx] = label
        else:
            lab[cy, cx] = label
    return lab


@st.composite
def crowded_maps(draw):
    """Up to the maximum of 32 regions on one small raster."""
    h, w = draw(st.integers(8, 14)), draw(st.integers(8, 14))
    return draw(hnp.arrays(np.uint8, (h, w), elements=st.integers(0, MAX_REGIONS)))


raw_maps = st.one_of(noise_maps(), blob_maps(), blob_maps(), crowded_maps())
label_maps = raw_maps.map(compact).filter(lambda lab: bool(lab.any()))


@st.composite
def with_a_circle(draw):
    """Any of the maps above with a filled circle of radius 3..6 stamped on."""
    lab = np.array(draw(raw_maps), dtype=np.uint8)
    h, w = lab.shape
    r = draw(st.integers(3, min(6, (min(h, w) - 1) // 2)))
    cx, cy = draw(st.integers(r, w - 1 - r)), draw(st.integers(r, h - 1 - r))
    yy, xx = np.mgrid[0:h, 0:w]
    lab[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + r] = draw(st.integers(1, 9))
    return compact(lab)


@st.composite
def analyses(draw, maps=label_maps):
    lab = draw(maps)
    n = int(lab.max())
    region_colours = draw(st.lists(colours, min_size=n, max_size=n))
    kinds = draw(st.lists(st.sampled_from(list(RegionKind)), min_size=n, max_size=n))
    kinds[draw(st.integers(0, n - 1))] = RegionKind.FILL  # an analysis needs at least one FILL
    return SketchAnalysis.from_labels(lab, region_colours, kinds)


# --------------------------------------------------------------------------
# Strategies: recipes
# --------------------------------------------------------------------------
@st.composite
def tunings(draw, big_stands: bool = True):
    """Any legal tuning.  A very wide or very tall stand is by far the slowest
    thing to build, so the properties that build every example twice ask for
    ``big_stands=False`` (the full range stays in the central property)."""
    height = draw(st.one_of(st.sampled_from([5.0, 40.0, 500.0]), st.floats(5.0, 500.0)))
    tallest = 0.5 * height if big_stands else 0.2 * height
    widest = 3.0 if big_stands else 1.5
    base_height = draw(st.one_of(st.none(), st.floats(0.5, min(100.0, tallest))))
    return Tuning(
        height_mm=height,
        base_height_mm=base_height,
        base_scale=draw(st.one_of(st.sampled_from([0.5, 0.85, widest]), st.floats(0.5, widest))),
        mesh_step=draw(st.sampled_from([1, 1, 2, 2, 3, 4, 8])),
        texture_size=draw(st.sampled_from([256, 256, 256, 512])),  # small: keeps the run quick
        thickness_scale=draw(st.one_of(st.sampled_from([0.1, 1.0, 3.0]), st.floats(0.1, 3.0))),
        smooth=draw(st.integers(0, 10)),
        paint_outlines=draw(st.booleans()),
    )


@st.composite
def parts(draw, n_regions: int, builds=tuple(Build)):
    highest = min(MAX_REGIONS, n_regions + 2)  # now and then an id the drawing does not have
    regions = draw(st.lists(st.integers(1, highest), min_size=1, max_size=4, unique=True))
    return Part(
        name=draw(st.text(min_size=1, max_size=40)),
        regions=tuple(regions),
        build=draw(st.sampled_from(list(builds))),
        thickness=draw(st.one_of(st.none(), st.sampled_from(list(Thickness)))),
        thickness_scale=draw(st.one_of(st.just(1.0), st.floats(0.1, 3.0))),
        layer=draw(st.sampled_from(list(Layer))),
    )


@st.composite
def recipes(draw, n_regions: int, builds=tuple(Build), big_stands: bool = True):
    return Recipe(
        subject=draw(st.text(max_size=80)),
        style=draw(st.sampled_from(list(Style))),
        thickness=draw(st.sampled_from(list(Thickness))),
        base=draw(st.sampled_from(list(BaseShape))),
        base_color=draw(st.one_of(st.none(), colours)),
        back=draw(st.sampled_from(list(BackMode))),
        parts=tuple(draw(st.lists(parts(n_regions, builds), max_size=4))),
        tuning=draw(tunings(big_stands)),
    )


@st.composite
def cases(draw, maps=label_maps, builds=tuple(Build), big_stands: bool = True):
    an = draw(analyses(maps))
    return an, draw(recipes(len(an.regions), builds, big_stands))


def normalised(an: SketchAnalysis, recipe: Recipe) -> Recipe:
    """The recipe with everything the contract says is ignored taken out: ids
    the drawing does not have, regions already kept by an earlier part, and
    parts left with no regions."""
    n = len(an.regions)
    taken: set[int] = set()
    kept = []
    for part in recipe.parts:
        mine = tuple(r for r in part.regions if 1 <= r <= n and r not in taken)
        taken.update(mine)
        if mine:
            kept.append(part.model_copy(update={"regions": mine}))
    return recipe.model_copy(update={"parts": tuple(kept)})


# --------------------------------------------------------------------------
# The central property
# --------------------------------------------------------------------------
@settings(max_examples=45, **COMMON)
@given(case=cases())
def test_property_any_drawing_and_recipe_give_a_valid_model_or_shape_empty_error(build, kit, case):
    an, recipe = case
    try:
        result = build(an, recipe)
    except ShapeEmptyError:
        event("ShapeEmptyError")  # shown by --hypothesis-show-statistics
        assert not kit.contains_filled_circle(an, recipe, 3 * recipe.tuning.mesh_step), (
            "G12: the non-skipped regions contain a filled circle of radius 3 steps, so build must not raise"
        )
        return  # documented: nothing left to build / everything too thin
    event("a model was built")
    kit.check_all(result, an, recipe)  # G1-G4, G8, G9 (plain), G11, G13, G14, G15


@settings(max_examples=30, **COMMON)
@given(case=cases())
def test_property_any_drawing_and_recipe_keep_the_guarantees_about_the_surface_and_its_colours(build, kit, case):
    """The same hunt as above, looking at everything EXCEPT the first point of
    G15 (the size one working pixel became).  It is separate so that a slip in
    that one number cannot hide a hole in the surface or a stray colour: a
    property test stops at the first input that breaks it."""
    an, recipe = case
    try:
        result = build(an, recipe)
    except ShapeEmptyError:
        assert not kit.contains_filled_circle(an, recipe, 3 * recipe.tuning.mesh_step), "G12: build must not raise here"
        return
    kit.check_all_but_pixel_size(result, an, recipe)  # G1-G4, G8, G9 (plain), G11, G13, G14, the grid spacing


@settings(max_examples=15, **COMMON)
@given(an=analyses())
def test_property_any_drawing_with_the_default_recipe(build, kit, an):
    try:
        result = build(an)
    except ShapeEmptyError:
        return
    kit.check_all(result, an, Recipe())


@settings(max_examples=20, **COMMON)
@given(case=cases(maps=with_a_circle(), builds=tuple(NEVER_SKIP)))
def test_property_G12_a_filled_circle_of_radius_3_always_builds(build, kit, case):
    """Nothing is skipped and the drawing contains a filled circle of radius
    3 pixels or more - 3 steps on the finest grid: ``build`` must return a
    result, whatever else the recipe says."""
    an, recipe = case
    recipe = recipe.model_copy(update={"tuning": Tuning(**{**recipe.tuning.model_dump(), "mesh_step": 1})})
    result = build(an, recipe)
    kit.check_all(result, an, recipe)


@settings(max_examples=8, **COMMON)
@given(case=cases(big_stands=False))
def test_property_G5_same_inputs_give_identical_bytes(build, kit, case):
    an, recipe = case
    try:
        first = build(an, recipe)
    except ShapeEmptyError:
        with pytest.raises(ShapeEmptyError):
            build(an, recipe)
        return
    second = build(an, recipe)
    assert kit.mesh_bytes(first.mesh) == kit.mesh_bytes(second.mesh)
    assert first.stats == second.stats
    assert first.warnings == second.warnings


@settings(max_examples=10, **COMMON)
@given(case=cases(big_stands=False))
def test_property_forgiven_recipe_entries_change_nothing(build, kit, case):
    """Unknown ids, regions already kept by an earlier part and parts left
    empty are ignored: the piece is the one the cleaned-up recipe gives."""
    an, recipe = case
    clean = normalised(an, recipe)
    try:
        expected = build(an, clean)
    except ShapeEmptyError:
        with pytest.raises(ShapeEmptyError):
            build(an, recipe)
        return
    result = build(an, recipe)
    assert kit.mesh_bytes(result.mesh) == kit.mesh_bytes(expected.mesh)
    assert result.stats.parts_built == expected.stats.parts_built
    if clean != recipe:
        assert len(result.warnings) >= 1, "an ignored recipe entry must leave a note in warnings"


@settings(max_examples=15, **COMMON)
@given(
    radius=st.integers(6, 8),
    style=st.sampled_from(list(Style)),
    thickness=st.sampled_from(list(Thickness)),
    scales=st.tuples(st.floats(0.1, 3.0), st.floats(0.1, 3.0)),
)
def test_property_G6_larger_thickness_scale_is_never_shallower(build, kit, radius, style, thickness, scales):
    low, high = sorted(scales)
    an = kit.a_disc(radius)
    depth_low = build(an, Recipe(style=style, thickness=thickness, base=BaseShape.NONE, tuning=Tuning(thickness_scale=low, mesh_step=1, texture_size=256))).mesh.size[2]
    depth_high = build(an, Recipe(style=style, thickness=thickness, base=BaseShape.NONE, tuning=Tuning(thickness_scale=high, mesh_step=1, texture_size=256))).mesh.size[2]
    assert depth_high >= depth_low - 1e-4 * max(depth_low, 1.0)


@settings(max_examples=15, **COMMON)
@given(case=cases(maps=with_a_circle(), builds=(Build.PAINT,)), height=st.floats(5.0, 500.0))
def test_property_G3_any_height_is_honoured(build, kit, case, height):
    an, recipe = case
    # mesh_step 1: the drawn circle has radius 3 pixels, and G12 promises a model for 3 STEPS
    tuning = recipe.tuning.model_copy(update={"height_mm": height, "base_height_mm": None, "mesh_step": 1})
    recipe = recipe.model_copy(update={"tuning": tuning})
    result = build(an, recipe)
    kit.check_G3(result, recipe, an)
    assert result.mesh.size[1] == pytest.approx(height, rel=0.01)


# --------------------------------------------------------------------------
# Wrong kinds of input
# --------------------------------------------------------------------------
junk = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=30),
    st.binary(max_size=30),
    st.lists(st.integers(0, 3), max_size=6),
    st.lists(st.lists(st.integers(0, 3), min_size=8, max_size=8), min_size=8, max_size=8),
    st.dictionaries(st.text(max_size=8), st.integers(), max_size=4),
    st.tuples(st.integers(), st.text(max_size=5)),
    st.builds(object),
    hnp.arrays(np.uint8, (8, 8), elements=st.integers(0, 2)),
)


@settings(max_examples=120, **COMMON)
@given(thing=junk)
def test_property_anything_but_an_analysis_is_a_shape_input_error(build, thing):
    with pytest.raises(ShapeInputError):
        build(thing)
    with pytest.raises(ShapeInputError):
        build(thing, Recipe())


@settings(max_examples=120, **COMMON)
@given(thing=junk.filter(lambda x: x is not None))
def test_property_anything_but_a_recipe_or_none_is_a_shape_input_error(build, kit, thing):
    with pytest.raises(ShapeInputError):
        build(kit.analysis("disc3"), thing)


@settings(max_examples=40, **COMMON)
@given(case=cases())
def test_property_a_recipe_as_dict_or_json_text_is_not_a_recipe(build, case):
    """The recipe FILE is JSON, but ``build`` takes a Recipe object: the dict
    and the text must be turned into one first (Recipe.model_validate...)."""
    an, recipe = case
    with pytest.raises(ShapeInputError):
        build(an, recipe.model_dump())
    with pytest.raises(ShapeInputError):
        build(an, recipe.model_dump(mode="json"))
    with pytest.raises(ShapeInputError):
        build(an, recipe.model_dump_json())


@settings(max_examples=15, **COMMON)
@given(case=cases())
def test_property_inputs_are_never_modified(build, case):
    an, recipe = case
    labels_before = an.labels.tobytes()
    regions_before = an.regions
    recipe_before = recipe.model_dump_json()
    try:
        build(an, recipe)
    except ShapeEmptyError:
        pass
    assert an.labels.tobytes() == labels_before
    assert an.regions == regions_before
    assert recipe.model_dump_json() == recipe_before


# --------------------------------------------------------------------------
# The Mesh model's texture and UVs: sane, or refused
# --------------------------------------------------------------------------
@settings(max_examples=300, **COMMON)
@given(
    height=st.integers(1, 40),
    width=st.integers(1, 40),
    channels=st.sampled_from([3, 3, 3, 3, 1, 4]),
    rows=st.integers(0, 3),
    low=st.sampled_from([0.0, 0.0, 0.0, -0.25, -(2.0**-20)]),
    high=st.sampled_from([1.0, 1.0, 1.0, 1.25, 1.0 + 2.0**-20]),
    give_texture=st.booleans(),
    give_uvs=st.booleans(),
    data=st.data(),
)
def test_property_mesh_texture_and_uvs_are_sane_or_refused(height, width, channels, rows, low, high, give_texture, give_uvs, data):
    """contracts/mesh.py: texture uint8 (H, W, 3) with 16 <= H, W <= 4096,
    corner_uvs float32 (M, 3, 2) within 0..1, both or neither - anything
    else is refused with a ValueError, and nothing else can happen."""
    assert (MIN_TEXTURE, MAX_TEXTURE) == (16, 4096)
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    faces = [[0, 1, 2], [1, 3, 2]]
    colors = [[1, 2, 3]] * 4
    texture = np.full((height, width, channels), 7, dtype=np.uint8) if give_texture else None
    uvs = None
    if give_uvs:
        uvs = data.draw(hnp.arrays(np.float64, (rows, 3, 2), elements=st.floats(low, high, width=32)))
    sane = (
        give_texture == give_uvs
        and (not give_texture or (channels == 3 and MIN_TEXTURE <= height and MIN_TEXTURE <= width))
        and (not give_uvs or (rows == 2 and float(uvs.min()) >= 0.0 and float(uvs.max()) <= 1.0))
    )
    try:
        mesh = Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=uvs, texture=texture)
    except ValueError:
        assert not sane, "a well-formed texture and UVs were refused"
        return
    assert sane, "a malformed texture or UVs were accepted"
    assert mesh.has_texture == give_texture
    if give_texture:
        assert mesh.texture.dtype == np.uint8 and mesh.texture.shape == (height, width, 3) and not mesh.texture.flags.writeable
        assert mesh.corner_uvs.dtype == np.float32 and mesh.corner_uvs.shape == (2, 3, 2) and not mesh.corner_uvs.flags.writeable
