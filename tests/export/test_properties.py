"""Property-based tests for the ``export`` module and the ``Mesh`` data type
(black box, Hypothesis).

The central property, from contracts/export.py: for ANY Mesh, folder and
ExportOptions, ``export`` either returns a result whose every listed file
exists and has the promised structure, or raises one of its documented errors
(ExportInputError, ExportIOError).  Nothing else may escape.

Random meshes include zero-area triangles, repeated triangles, coincident and
unused points - a Mesh "makes no promise about being closed or tidy" - and
about one in three carries a texture with made-up UVs (seams everywhere).

TEST DEFAULTS: in this file ``ExportOptions(...)`` asks for the smallest
preview and for no sprite sheet unless told otherwise; ``ContractOptions`` is
the contract's own class with its own defaults.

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

from contracts.common import is_safe_name
from contracts.export import (
    PREVIEW_KEY,
    SPRITES_KEY,
    SPRITES_META_KEY,
    VIEWER_KEY,
    ExportError,
    ExportFormat,
    ExportInputError,
    ExportResult,
)
from contracts.export import ExportOptions as ContractOptions
from contracts.mesh import Mesh


def ExportOptions(**changes) -> ContractOptions:  # noqa: N802 - stands in for the class
    """The contract's options with this file's TEST DEFAULTS (see above)."""
    return ContractOptions(**{"preview_size": 64, "sprite_frames": 0, **changes})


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
def textures(draw, m: int):
    """(corner_uvs, texture) for a mesh of ``m`` triangles.  The picture is
    made from a drawn seed; the UVs are random, all on the picture's corners
    and edges, all one spot, or on a coarse grid."""
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    height, width = draw(st.sampled_from([16, 17, 32, 40])), draw(st.sampled_from([16, 24, 33]))
    picture = rng.integers(0, 256, size=(height, width, 3)).astype(np.uint8)
    kind = draw(st.sampled_from(["random", "random", "corners", "one spot", "grid"]))
    if kind == "random":
        uvs = rng.random((m, 3, 2))
    elif kind == "corners":
        uvs = rng.integers(0, 2, size=(m, 3, 2)).astype(np.float64)  # exactly 0 or 1
    elif kind == "one spot":
        uvs = np.broadcast_to(rng.random(2), (m, 3, 2))
    else:
        uvs = rng.integers(0, 9, size=(m, 3, 2)) / 8.0
    return np.asarray(uvs, dtype=np.float32), picture


@st.composite
def meshes(draw, coordinates=coordinate, scales=(1.0, 1.0, 1.0, 1e-4, 1e4, 1e9), textured=None):
    """``textured``: True / False, or None for "about one in three"."""
    n = draw(st.integers(3, 24))
    points = draw(st.lists(st.tuples(coordinates, coordinates, coordinates), min_size=n, max_size=n))
    scale = draw(st.sampled_from(list(scales)))
    m = draw(st.integers(1, 40))
    corner_triple = st.lists(st.integers(0, n - 1), min_size=3, max_size=3, unique=True)
    faces = draw(st.lists(corner_triple, min_size=m, max_size=m))
    colours = draw(st.lists(st.tuples(byte, byte, byte), min_size=n, max_size=n))
    vertices = (np.asarray(points, dtype=np.float64) * scale).astype(np.float32)
    if textured is None:
        textured = draw(st.sampled_from([False, False, True]))
    if not textured:
        return Mesh(vertices=vertices, faces=faces, colors=colours)
    uvs, picture = draw(textures(m))
    return Mesh(vertices=vertices, faces=faces, colors=colours, corner_uvs=uvs, texture=picture)


# Names Windows keeps for devices - written out here by hand, as the oracle.
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _is_safe(name) -> bool:
    """The rule of contracts/common.py, written a second time."""
    return isinstance(name, str) and _SAFE.fullmatch(name) is not None and name.upper() not in _RESERVED


basenames = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", fullmatch=True).filter(_is_safe)
ADDRESSES = ["http://", "https://", "HTTP://", "hTTps://", "http://example.com/a?b=1&c=2#d", "https://例え.jp/", "http:/", "http:", "://", "//"]
nasty_bits = st.lists(
    st.sampled_from(
        ["<", ">", "&", '"', "'", "</script>", "<script>", "<!--", "-->", "]]>", "\\", "\n", "\r", "\t", "</title>",
         "<img src=x onerror=alert(1)>", "&lt;", "&#60;", "${", "`", "\u2028", "\u2029", "\x00", "a", " ", "</h1>",
         "<style>", "</style>", "javascript:", "%3C", "\\u003c", "🐉", "שלום", "<svg/onload=alert(1)>", "&#58;", "\\x3a", ":"]
        + ADDRESSES
    ),
    max_size=14,
).map("".join)
titles = st.one_of(st.text(max_size=120), nasty_bits).filter(lambda t: len(t) <= 120)


@st.composite
def option_sets(draw):
    return ExportOptions(
        formats=tuple(draw(st.lists(st.sampled_from(list(ExportFormat)), max_size=6))),
        basename=draw(basenames),
        preview=draw(st.booleans()),
        preview_size=draw(st.sampled_from([64, 64, 64, 65, 80, 96])),
        viewer=draw(st.booleans()),
        title=draw(titles),
        sprite_frames=draw(st.sampled_from([0, 0, 1, 2, 3, 5])),
        sprite_size=draw(st.sampled_from([32, 32, 33, 48])),
        sprite_tilt_deg=draw(st.one_of(st.sampled_from([0.0, 20.0, 90.0]), st.floats(0.0, 90.0))),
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
    names = {kit.expected_name(key, options) for key in kit.expected_keys(options, mesh)}
    assert set(kit.folder_listing(folder)) == names, "E7: only the files listed in the result are created"


@settings(max_examples=12, **COMMON)
@given(mesh=meshes(), options=st.none())
def test_property_any_mesh_with_default_options(export, kit, fresh_dir, mesh, options):
    """The contract's own defaults: 1024-pixel preview, sixteen 256-pixel sprites."""
    folder = fresh_dir()
    result = export(mesh, str(folder), options)
    kit.check_everything(result, mesh, folder, None, normals="finite", directions=False)
    assert {SPRITES_KEY, SPRITES_META_KEY, PREVIEW_KEY, VIEWER_KEY} <= set(result.files)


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
    names = {kit.expected_name(key, options) for key in kit.expected_keys(options, mesh)}
    left_by_the_first = {kit.expected_name(key, options) for key in kit.expected_keys(options, other)}
    # the first export's texture files stay when the second mesh has no texture: E7 removes nothing
    assert set(kit.folder_listing(folder)) == names | left_by_the_first | {"keep.txt"}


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
    options = ExportOptions(preview_size=64, sprite_frames=3, sprite_size=32)
    try:
        result = export(mesh, folder, options)
    except ExportError:
        return
    kit.check_everything(result, mesh, folder, options, normals="any", directions=False)


def _bytes_of(mesh: Mesh) -> tuple:
    arrays = [mesh.vertices, mesh.faces, mesh.colors] + ([mesh.corner_uvs, mesh.texture] if mesh.has_texture else [])
    return tuple(array.tobytes() for array in arrays)


@settings(max_examples=40, **COMMON)
@given(mesh=meshes())
def test_property_mesh_is_never_modified(export, fresh_dir, mesh):
    before = _bytes_of(mesh)
    export(mesh, fresh_dir(), ExportOptions(preview_size=64, sprite_frames=2, sprite_size=32))
    assert _bytes_of(mesh) == before


# --------------------------------------------------------------------------
# E1 / E4 with a texture, E10
# --------------------------------------------------------------------------
@settings(max_examples=40, **COMMON)
@given(mesh=meshes(textured=True), basename=basenames)
def test_property_textured_meshes_keep_every_corner_s_uv_in_glb_and_obj(export, kit, fresh_dir, mesh, basename):
    """Seams everywhere, repeated triangles with different UVs, UVs exactly on
    0 and 1: every triangle corner keeps its own spot of the picture."""
    folder = fresh_dir()
    options = ExportOptions(formats=("glb", "obj"), basename=basename, preview=False, viewer=False)
    result = export(mesh, folder, options)
    assert set(result.files) == {"glb", "obj", "mtl", "texture"}
    kit.check_glb(result.files["glb"], mesh, normals="finite")
    kit.check_obj(result.files["obj"], mesh)
    assert set(kit.folder_listing(folder)) == {f"{basename}.glb", f"{basename}.obj", f"{basename}.mtl", f"{basename}_texture.png"}


@st.composite
def boxes(draw):
    """A solid box with one colour per side, anywhere near the axis."""
    stretch = [draw(st.floats(5.0, 30.0)) for _ in range(3)]
    shift = [draw(st.floats(-12.0, 12.0)), draw(st.floats(-5.0, 25.0)), draw(st.floats(-12.0, 12.0))]
    return stretch, shift


@settings(max_examples=40, **COMMON)
@given(
    box=boxes(),
    frames=st.integers(1, 12),
    size=st.sampled_from([48, 64, 96]),
    tilt=st.one_of(st.sampled_from([0.0, 20.0, 45.0, 90.0]), st.floats(0.0, 90.0)),
)
def test_property_E10_sprites_of_a_solid_box_match_its_geometry(export, kit, fresh_dir, box, frames, size, tilt):
    """By the JSON's one anchor and one scale, the picture in EVERY frame is
    where the box's corners say it must be: that pins down the camera's walk
    (direction and step), its tilt, the scale and the anchor."""
    stretch, shift = box
    cube = kit.cube(1.0)
    mesh = Mesh(vertices=cube.vertices * np.float32(stretch) + np.float32(shift), faces=cube.faces, colors=cube.colors)
    options = ContractOptions(formats=(), preview=False, viewer=False, sprite_frames=frames, sprite_size=size, sprite_tilt_deg=tilt)
    result = export(mesh, fresh_dir(), options)
    assert set(result.files) == {SPRITES_KEY, SPRITES_META_KEY}
    kit.check_sprites(result.files[SPRITES_KEY], result.files[SPRITES_META_KEY], mesh, options, exact=True)


@settings(max_examples=25, **COMMON)
@given(frames=st.integers(1, 64), mesh=meshes(scales=(1.0,)))
def test_property_E10_sheet_layout_for_any_number_of_frames(export, kit, fresh_dir, frames, mesh):
    options = ExportOptions(formats=(), preview=False, viewer=False, sprite_frames=frames, sprite_size=32)
    result = export(mesh, fresh_dir(), options)
    meta = kit.check_sprites(result.files[SPRITES_KEY], result.files[SPRITES_META_KEY], mesh, options)
    columns, rows = kit.sprite_layout(frames)
    assert (columns - 1) ** 2 < frames <= columns**2 and (rows - 1) * columns < frames <= rows * columns
    assert (meta["columns"], meta["rows"]) == (columns, rows)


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


_printable = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=0x2FFF, exclude_categories=["Cs", "Cc", "Zs", "Zl", "Zp"]), max_size=120
)


@settings(max_examples=60, **COMMON)
@given(title=_printable.filter(lambda t: len(t) >= 1))
def test_property_E6_title_is_shown_as_the_text_it_is(export, kit, fresh_dir, title):
    """Printable titles without spaces (so nothing can be trimmed or folded):
    letters of many scripts, digits, punctuation, < > & and quotes."""
    text = _viewer_text(export, kit, fresh_dir, kit.triangle(), title)
    assert kit.title_is_shown(text, title), f"E6: the title {title!r} is not displayed as text"


@settings(max_examples=60, **COMMON)
@given(
    parts=st.lists(st.one_of(_printable, st.sampled_from(ADDRESSES), st.sampled_from(ADDRESSES)), min_size=1, max_size=5),
    address=st.sampled_from(["http://", "https://", "HTTP://", "Https://"]),
    where=st.integers(0, 5),
)
def test_property_E6_title_with_a_web_address_is_shown_but_adds_no_address_to_the_file(export, kit, fresh_dir, parts, address, where):
    """E6: no http(s):// appears anywhere in the file - a title that itself
    contains one is written with its colon as a character code, so the reader
    still sees the title as typed."""
    parts.insert(min(where, len(parts)), address)
    title = "".join(parts)[:120]
    low_title = title.lower()
    if "http://" not in low_title and "https://" not in low_title:
        title = (address + title)[:120]
    text = _viewer_text(export, kit, fresh_dir, kit.triangle(), title)  # check_viewer: no http(s):// anywhere
    assert kit.title_is_shown(text, title), f"E6: the title {title!r} is not displayed as typed"
    if not _HARMLESS:
        _HARMLESS["titled"] = kit.parse_page(_viewer_text(export, kit, fresh_dir, kit.triangle(), "Plain title")).elements
        _HARMLESS["untitled"] = kit.parse_page(_viewer_text(export, kit, fresh_dir, kit.triangle(), "")).elements
    assert kit.parse_page(text).elements == _HARMLESS["titled"], f"E6: the title {title!r} changed the elements of the page"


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
def _any_case(word: str):
    return st.lists(st.booleans(), min_size=len(word), max_size=len(word)).map(
        lambda ups: "".join(ch.upper() if up else ch.lower() for ch, up in zip(word, ups))
    )


reserved_names = st.sampled_from(sorted(_RESERVED)).flatmap(_any_case)
name_like = st.one_of(
    st.text(max_size=70),
    st.text(alphabet="abcXYZ019_-. /\\:\n", max_size=70),
    st.text(alphabet="CONPRAUXLMT0123456789conprauxlmt", min_size=3, max_size=5),  # device names and their near misses
    basenames,
    reserved_names,
    reserved_names.map(lambda s: s + "\n"),
    reserved_names.flatmap(lambda s: st.sampled_from([s + "0", s + "_", "_" + s, s + s, s + "-1", s[:-1], " " + s, s + " ", s + ".txt"])),
    basenames.map(lambda s: s + "\n"),
    basenames.map(lambda s: "../" + s),
    basenames.map(lambda s: s + ".glb"),
    basenames.map(lambda s: s + "x" * 64),
)


@settings(max_examples=500, **COMMON)
@given(name=name_like)
def test_property_basename_is_accepted_exactly_when_it_is_safe(name):
    """Letters, digits, '-' and '_' only; 1 to 64 characters; starts with a
    letter or digit; not a name Windows keeps for a device, in any case."""
    assert is_safe_name(name) is _is_safe(name), f"is_safe_name({name!r})"
    if _is_safe(name):
        assert ExportOptions(basename=name).basename == name
    else:
        with pytest.raises(ValidationError):
            ExportOptions(basename=name)


@settings(max_examples=200, **COMMON)
@given(thing=st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=True), st.binary(max_size=8), st.lists(st.text(max_size=4), max_size=3), st.builds(object), name_like))
def test_property_is_safe_name_never_raises(thing):
    answer = is_safe_name(thing)
    assert answer is _is_safe(thing)


@settings(max_examples=200, **COMMON)
@given(frames=st.one_of(st.integers(-5, 70), st.integers()), size=st.one_of(st.integers(20, 1040), st.integers()), tilt=st.floats(allow_nan=True, allow_infinity=True) | st.floats(-5.0, 95.0))
def test_property_sprite_settings_are_accepted_exactly_inside_their_limits(frames, size, tilt):
    """sprite_frames 0..64, sprite_size 32..1024, sprite_tilt_deg 0..90."""
    for field, value, ok in (
        ("sprite_frames", frames, 0 <= frames <= 64),
        ("sprite_size", size, 32 <= size <= 1024),
        ("sprite_tilt_deg", tilt, 0.0 <= tilt <= 90.0),
    ):
        if ok:
            assert getattr(ContractOptions(**{field: value}), field) == value
        else:
            with pytest.raises(ValidationError):
                ContractOptions(**{field: value})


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
    extra = {"corner_uvs": mesh.corner_uvs.tolist(), "texture": mesh.texture.tolist()} if mesh.has_texture else {}
    twin = Mesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist(), colors=mesh.colors.tolist(), **extra)
    assert np.array_equal(twin.vertices, mesh.vertices)
    assert np.array_equal(twin.faces, mesh.faces)
    assert np.array_equal(twin.colors, mesh.colors)
    assert twin.has_texture == mesh.has_texture
    if mesh.has_texture:
        assert np.array_equal(twin.corner_uvs, mesh.corner_uvs) and np.array_equal(twin.texture, mesh.texture)
        assert twin.corner_uvs.dtype == np.float32 and twin.texture.dtype == np.uint8


def test_exports_return_an_export_result_type(export, kit, fresh_dir):
    """Anchor for the properties above: the plain call works at all."""
    result = export(kit.triangle(), fresh_dir(), ExportOptions(preview_size=64))
    assert isinstance(result, ExportResult) and PREVIEW_KEY in result.files
