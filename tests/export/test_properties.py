"""Property-based tests for the ``export`` module and the ``Mesh`` data type
(black box, Hypothesis).

The central property, from contracts/export.py: for ANY Mesh, folder and
ExportOptions, ``export`` either returns a result whose every listed file
exists and has the promised structure, or raises one of its documented errors
(ExportInputError, ExportIOError).  Nothing else may escape.

Random meshes include zero-area triangles, repeated triangles, coincident and
unused points - a Mesh "makes no promise about being closed or tidy".

The runs are derandomised and keep no example database, so every run tries
exactly the same inputs.  Every file goes below pytest's temporary folder.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from pydantic import ValidationError

from contracts.export import (
    PREVIEW_KEY,
    VIEWER_KEY,
    ExportError,
    ExportFormat,
    ExportInputError,
    ExportOptions,
    ExportResult,
)
from contracts.mesh import Mesh

COMMON = dict(
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much],
)

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------
byte = st.integers(0, 255)
coordinate = st.one_of(
    st.floats(-100.0, 100.0, width=32),
    st.integers(-3, 3).map(float),  # few distinct values: coincident points, zero-area triangles
    st.sampled_from([0.0, -0.0, 0.5, 1e-6, -1e-6]),
)


@st.composite
def meshes(draw, coordinates=coordinate, scales=(1.0, 1.0, 1.0, 1e-4, 1e4, 1e9)):
    n = draw(st.integers(3, 24))
    points = draw(st.lists(st.tuples(coordinates, coordinates, coordinates), min_size=n, max_size=n))
    scale = draw(st.sampled_from(list(scales)))
    m = draw(st.integers(1, 40))
    corner_triple = st.lists(st.integers(0, n - 1), min_size=3, max_size=3, unique=True)
    faces = draw(st.lists(corner_triple, min_size=m, max_size=m))
    colours = draw(st.lists(st.tuples(byte, byte, byte), min_size=n, max_size=n))
    vertices = (np.asarray(points, dtype=np.float64) * scale).astype(np.float32)
    return Mesh(vertices=vertices, faces=faces, colors=colours)


def _no_address(text: str) -> bool:
    """The contract forbids any http(s):// in viewer.html and also shows the
    title as text; a title that itself contains such an address is a case the
    contract does not settle, so the generators leave it out."""
    low = text.lower()
    return "http://" not in low and "https://" not in low


basenames = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", fullmatch=True)
nasty_bits = st.lists(
    st.sampled_from(
        ["<", ">", "&", '"', "'", "</script>", "<script>", "<!--", "-->", "]]>", "\\", "\n", "\r", "\t", "</title>",
         "<img src=x onerror=alert(1)>", "&lt;", "&#60;", "${", "`", "\u2028", "\u2029", "\x00", "a", " ", "</h1>",
         "<style>", "</style>", "javascript:", "%3C", "\\u003c", "🐉", "שלום", "<svg/onload=alert(1)>"]
    ),
    max_size=14,
).map("".join)
titles = st.one_of(st.text(max_size=120), nasty_bits).filter(lambda t: len(t) <= 120 and _no_address(t))


@st.composite
def option_sets(draw):
    return ExportOptions(
        formats=tuple(draw(st.lists(st.sampled_from(list(ExportFormat)), max_size=6))),
        basename=draw(basenames),
        preview=draw(st.booleans()),
        preview_size=draw(st.sampled_from([64, 64, 64, 65, 80, 96])),
        viewer=draw(st.booleans()),
        title=draw(titles),
    )


# --------------------------------------------------------------------------
# The central property
# --------------------------------------------------------------------------
@settings(max_examples=70, **COMMON)
@given(mesh=meshes(), options=option_sets())
def test_property_any_mesh_and_options_write_valid_files(export, kit, fresh_dir, mesh, options):
    folder = fresh_dir()
    result = export(mesh, folder, options)
    # E1-E6 for whatever was asked for; untidy meshes may have triangles without a direction
    kit.check_everything(result, mesh, folder, options, normals="finite", directions=False)
    names = {kit.expected_name(key, options) for key in kit.expected_keys(options)}
    assert set(kit.folder_listing(folder)) == names, "only the files asked for are written"


@settings(max_examples=25, **COMMON)
@given(mesh=meshes(), options=st.none())
def test_property_any_mesh_with_default_options(export, kit, fresh_dir, mesh, options):
    folder = fresh_dir()
    result = export(mesh, str(folder), options)
    kit.check_everything(result, mesh, folder, None, normals="finite", directions=False)


@settings(max_examples=20, **COMMON)
@given(mesh=meshes(), options=option_sets())
def test_property_E8_same_mesh_and_options_give_identical_bytes(export, kit, fresh_dir, mesh, options):
    first, second = fresh_dir(), fresh_dir()
    export(mesh, first, options)
    export(mesh, second, options)
    one, two = kit.folder_listing(first), kit.folder_listing(second)
    assert set(one) == set(two)
    for name in one:
        assert one[name] == two[name], f"E8: {name} differs between two identical exports"


@settings(max_examples=20, **COMMON)
@given(mesh=meshes(), other=meshes(), options=option_sets())
def test_property_E7_a_new_export_replaces_the_old_one_and_spares_other_files(export, kit, fresh_dir, mesh, other, options):
    folder = fresh_dir()
    folder.mkdir(parents=True)
    (folder / "keep.txt").write_bytes(b"not ours")
    export(other, folder, options)
    result = export(mesh, folder, options)
    kit.check_everything(result, mesh, folder, options, normals="finite", directions=False)
    assert (folder / "keep.txt").read_bytes() == b"not ours"
    names = {kit.expected_name(key, options) for key in kit.expected_keys(options)}
    assert set(kit.folder_listing(folder)) == names | {"keep.txt"}


@settings(max_examples=25, **COMMON)
@given(
    mesh=meshes(
        coordinates=st.floats(width=32, allow_nan=False, allow_infinity=False),  # all of float32, up to 3.4e38
        scales=(1.0,),
    )
)
def test_property_extreme_coordinates_give_valid_files_or_a_typed_error(export, kit, fresh_dir, mesh):
    """Any finite float32 is a valid coordinate.  Nothing but the module's
    own errors may escape, and what is written must still be well-formed."""
    folder = fresh_dir()
    options = ExportOptions(preview_size=64)
    try:
        result = export(mesh, folder, options)
    except ExportError:
        return
    kit.check_everything(result, mesh, folder, options, normals="any", directions=False)


@settings(max_examples=40, **COMMON)
@given(mesh=meshes())
def test_property_mesh_is_never_modified(export, fresh_dir, mesh):
    before = (mesh.vertices.tobytes(), mesh.faces.tobytes(), mesh.colors.tobytes())
    export(mesh, fresh_dir(), ExportOptions(preview_size=64))
    assert (mesh.vertices.tobytes(), mesh.faces.tobytes(), mesh.colors.tobytes()) == before


# --------------------------------------------------------------------------
# E6: the title is plain text, whatever it contains
# --------------------------------------------------------------------------
_HARMLESS: dict = {}


def _viewer_text(export, kit, fresh_dir, mesh, title: str) -> str:
    options = ExportOptions(formats=(), preview=False, title=title)
    result = export(mesh, fresh_dir("title"), options)
    assert set(result.files) == {VIEWER_KEY}
    return kit.check_viewer(result.files[VIEWER_KEY])


@settings(max_examples=120, **COMMON)
@given(title=titles)
def test_property_E6_title_never_changes_the_structure_of_the_page(export, kit, fresh_dir, title):
    mesh = kit.triangle()
    if not _HARMLESS:
        _HARMLESS["titled"] = kit.parse_page(_viewer_text(export, kit, fresh_dir, mesh, "Plain title")).elements
        _HARMLESS["untitled"] = kit.parse_page(_viewer_text(export, kit, fresh_dir, mesh, "")).elements
    page = kit.parse_page(_viewer_text(export, kit, fresh_dir, mesh, title))
    # the page of a harmless title - or of no title, for a title that is blank
    # or made only of characters a page cannot show
    assert page.elements in (_HARMLESS["titled"], _HARMLESS["untitled"]), (
        f"E6: the title {title!r} changed the elements of the page"
    )


@settings(max_examples=60, **COMMON)
@given(title=st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=0x2FFF, exclude_categories=["Cs", "Cc", "Zs", "Zl", "Zp"]), min_size=1, max_size=120).filter(_no_address))
def test_property_E6_title_is_shown_as_the_text_it_is(export, kit, fresh_dir, title):
    """Printable titles without spaces (so nothing can be trimmed or folded):
    letters of many scripts, digits, punctuation, < > & and quotes."""
    text = _viewer_text(export, kit, fresh_dir, kit.triangle(), title)
    assert kit.title_is_shown(text, title), f"E6: the title {title!r} is not displayed as text"


# --------------------------------------------------------------------------
# Wrong kinds of input
# --------------------------------------------------------------------------
junk = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=20),
    st.binary(max_size=20),
    st.lists(st.integers(), max_size=5),
    st.dictionaries(st.text(max_size=6), st.integers(), max_size=3),
    st.tuples(st.integers(), st.integers(), st.integers()),
    st.builds(object),
    hnp.arrays(np.float32, (4, 3), elements=st.floats(-1, 1, width=32)),
)


@settings(max_examples=100, **COMMON)
@given(thing=junk)
def test_property_anything_but_a_mesh_is_an_export_input_error(export, fresh_dir, thing):
    with pytest.raises(ExportInputError):
        export(thing, fresh_dir("badmesh"))
    with pytest.raises(ExportInputError):
        export(thing, fresh_dir("badmesh"), ExportOptions(preview_size=64))


@settings(max_examples=100, **COMMON)
@given(thing=junk.filter(lambda x: x is not None))
def test_property_anything_but_options_or_none_is_an_export_input_error(export, kit, fresh_dir, thing):
    with pytest.raises(ExportInputError):
        export(kit.triangle(), fresh_dir("badoptions"), thing)


@settings(max_examples=100, **COMMON)
@given(thing=junk.filter(lambda x: not isinstance(x, str)))
def test_property_anything_but_text_or_a_path_is_not_a_folder(export, kit, fresh_dir, thing):
    """No text here on purpose: any text is a possible folder name."""
    scratch = fresh_dir("cwd")
    scratch.mkdir(parents=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(scratch)  # should a wrong value be used as a folder name, it lands here
        with pytest.raises(ExportInputError):
            export(kit.triangle(), thing)


@settings(max_examples=40, **COMMON)
@given(options=option_sets(), mesh=meshes())
def test_property_options_as_a_dict_are_not_options(export, fresh_dir, options, mesh):
    with pytest.raises(ExportInputError):
        export(mesh, fresh_dir("dictoptions"), options.model_dump())
    with pytest.raises(ExportInputError):
        export(mesh, fresh_dir("dictoptions"), options.model_dump_json())


# --------------------------------------------------------------------------
# ExportOptions: the checks that keep unsafe values away from the exporter
# --------------------------------------------------------------------------
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
name_like = st.one_of(
    st.text(max_size=70),
    st.text(alphabet="abcXYZ019_-. /\\:\n", max_size=70),
    basenames,
    basenames.map(lambda s: s + "\n"),
    basenames.map(lambda s: "../" + s),
    basenames.map(lambda s: s + ".glb"),
    basenames.map(lambda s: s + "x" * 64),
)


@settings(max_examples=400, **COMMON)
@given(name=name_like)
def test_property_basename_is_accepted_exactly_when_it_is_safe(name):
    """Letters, digits, '-' and '_' only; 1 to 64 characters; starts with a
    letter or digit."""
    if _SAFE.fullmatch(name):
        assert ExportOptions(basename=name).basename == name
    else:
        with pytest.raises(ValidationError):
            ExportOptions(basename=name)


@settings(max_examples=200, **COMMON)
@given(size=st.one_of(st.integers(-10, 4200), st.integers()))
def test_property_preview_size_is_accepted_exactly_inside_its_limits(size):
    if 64 <= size <= 2048:
        assert ExportOptions(preview_size=size).preview_size == size
    else:
        with pytest.raises(ValidationError):
            ExportOptions(preview_size=size)


@settings(max_examples=200, **COMMON)
@given(title=st.text(max_size=140))
def test_property_title_is_accepted_up_to_120_characters(title):
    if len(title) <= 120:
        assert ExportOptions(title=title).title == title
    else:
        with pytest.raises(ValidationError):
            ExportOptions(title=title)


@settings(max_examples=100, **COMMON)
@given(names=st.lists(st.sampled_from(["glb", "stl", "ply", "obj", "GLB", "fbx", "", "gltf", 3, None]), max_size=6))
def test_property_formats_are_accepted_exactly_when_all_are_known(names):
    if all(name in ("glb", "stl", "ply", "obj") for name in names):
        assert [f.value for f in ExportOptions(formats=names).formats] == names
    else:
        with pytest.raises(ValidationError):
            ExportOptions(formats=names)


# --------------------------------------------------------------------------
# Mesh: either a sane instance or a ValidationError, never anything else
# --------------------------------------------------------------------------
loose_numbers = st.one_of(
    st.integers(-3, 300),
    st.floats(-10, 300, allow_nan=False),
    st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e300, -1e300, 2**40, 0.5]),
)
loose_tables = st.one_of(
    st.lists(st.lists(loose_numbers, min_size=3, max_size=3), max_size=12),
    st.lists(st.lists(st.integers(0, 9), min_size=3, max_size=3), min_size=1, max_size=12),
    st.lists(st.lists(loose_numbers, min_size=0, max_size=5), max_size=6),
    hnp.arrays(
        st.sampled_from([np.float32, np.float64, np.int8, np.int64, np.uint8, np.bool_]),
        hnp.array_shapes(min_dims=1, max_dims=3, min_side=0, max_side=6),
    ),
    st.none(),
    st.text(max_size=5),
    st.integers(),
)


@settings(max_examples=400, **COMMON)
@given(vertices=loose_tables, faces=loose_tables, colors=loose_tables)
def test_property_mesh_is_sane_or_refused(vertices, faces, colors):
    try:
        mesh = Mesh(vertices=vertices, faces=faces, colors=colors)
    except ValidationError:
        return
    n, m = mesh.vertex_count, mesh.face_count
    assert mesh.vertices.dtype == np.float32 and mesh.vertices.shape == (n, 3) and n >= 3
    assert mesh.faces.dtype == np.int32 and mesh.faces.shape == (m, 3) and m >= 1
    assert mesh.colors.dtype == np.uint8 and mesh.colors.shape == (n, 3)
    assert np.isfinite(mesh.vertices).all()
    assert mesh.faces.min() >= 0 and mesh.faces.max() < n
    f = mesh.faces
    assert not ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])).any()
    assert not (mesh.vertices.flags.writeable or mesh.faces.flags.writeable or mesh.colors.flags.writeable)
    lo, hi = mesh.bounds
    assert lo == tuple(float(x) for x in mesh.vertices.min(axis=0))
    assert hi == tuple(float(x) for x in mesh.vertices.max(axis=0))
    assert mesh.size == (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])


@settings(max_examples=100, **COMMON)
@given(mesh=meshes())
def test_property_valid_meshes_survive_a_round_trip_through_lists(mesh):
    twin = Mesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist(), colors=mesh.colors.tolist())
    assert np.array_equal(twin.vertices, mesh.vertices)
    assert np.array_equal(twin.faces, mesh.faces)
    assert np.array_equal(twin.colors, mesh.colors)


def test_exports_return_an_export_result_type(export, kit, fresh_dir):
    """Anchor for the properties above: the plain call works at all."""
    result = export(kit.triangle(), fresh_dir(), ExportOptions(preview_size=64))
    assert isinstance(result, ExportResult) and PREVIEW_KEY in result.files
