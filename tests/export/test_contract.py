"""Contract tests for the ``export`` module and the ``Mesh`` data type (black box).

Source of truth: contracts/export.py (rules E1-E9, options, errors) and
contracts/mesh.py (the invariants of a Mesh).  Every numbered rule has at
least one test whose name carries the rule number.

The module is reached only through ``from sketch2piece.export import export``
(fixture ``export`` in conftest.py).  The files it writes are read back with
our own readers (conftest.py), never with the module's own code.  Everything
is written below pytest's temporary folders.
"""

from __future__ import annotations

import inspect
import itertools
import json
import os
import stat
import struct
import types
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from contracts.common import Sketch2PieceError
from contracts.export import (
    PREVIEW_KEY,
    VIEWER_KEY,
    ExportError,
    ExportFormat,
    ExportInputError,
    ExportIOError,
    ExportOptions,
    ExportResult,
)
from contracts.mesh import MAX_FACES, MAX_VERTICES, Mesh

SAMPLES = ["triangle", "tetrahedron", "cube", "ball"]
ALL_FORMATS = tuple(ExportFormat)
SMALL = 64  # smallest allowed preview_size: keeps the many small exports quick


# ==========================================================================
# Fixtures: each sample mesh is exported once and looked at by many tests
# ==========================================================================
@pytest.fixture(scope="module")
def sample(export, kit, tmp_path_factory):
    """``sample(name)`` -> namespace(mesh, options, folder, result)."""
    root = tmp_path_factory.mktemp("samples")
    makers = {"triangle": kit.triangle, "tetrahedron": kit.tetrahedron, "cube": kit.cube, "ball": kit.ball}
    done: dict = {}

    def get(name: str):
        if name not in done:
            mesh = makers[name]()
            options = ExportOptions(preview_size=96, title=f"Sample {name}")
            folder = root / name
            done[name] = types.SimpleNamespace(mesh=mesh, options=options, folder=folder, result=export(mesh, folder, options))
        return done[name]

    return get


@pytest.fixture(scope="module")
def big(export, kit, tmp_path_factory):
    """Rule E9's large mesh (about 300 000 triangles), exported once."""
    mesh = kit.big_ball()
    options = ExportOptions(preview_size=128, title="Large ball")
    folder = tmp_path_factory.mktemp("big") / "out"
    return types.SimpleNamespace(mesh=mesh, options=options, folder=folder, result=export(mesh, folder, options))


def quick(**changes) -> ExportOptions:
    """Options with the smallest preview, for tests that are not about the picture."""
    return ExportOptions(**{"preview_size": SMALL, **changes})


# ==========================================================================
# The readers and checks themselves (no implementation involved)
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_selfcheck_reference_files_pass_every_check(kit, tmp_path, name):
    mesh = {"triangle": kit.triangle, "tetrahedron": kit.tetrahedron, "cube": kit.cube, "ball": kit.ball}[name]()
    (tmp_path / "m.glb").write_bytes(kit.reference_glb(mesh))
    (tmp_path / "m.stl").write_bytes(kit.reference_stl(mesh))
    (tmp_path / "m.ply").write_bytes(kit.reference_ply(mesh))
    (tmp_path / "m.obj").write_bytes(kit.reference_obj(mesh))
    doc, _ = kit.check_glb(tmp_path / "m.glb", mesh)
    assert kit.glb_scene_meshes(doc) == [0]
    kit.check_stl(tmp_path / "m.stl", mesh)
    kit.check_ply(tmp_path / "m.ply", mesh)
    kit.check_obj(tmp_path / "m.obj", mesh)


def test_selfcheck_broken_files_are_rejected(kit, tmp_path):
    mesh = kit.cube()
    n = mesh.vertex_count
    good = kit.reference_glb(mesh)
    (json_length,) = struct.unpack_from("<I", good, 12)
    binary_at = 12 + 8 + json_length + 8
    broken = {
        "wrong total length": good[:8] + struct.pack("<I", len(good) + 4) + good[12:],
        "wrong magic": b"glTX" + good[4:],
        "moved vertex": good[:binary_at] + struct.pack("<f", 99.0) + good[binary_at + 4 :],
        "zero normals": good[: binary_at + 12 * n] + bytes(12 * n) + good[binary_at + 24 * n :],
        "srgb colours": good[: binary_at + 24 * n]
        + np.full((n, 3), 0.5, dtype="<f4").tobytes()
        + good[binary_at + 36 * n :],
    }
    for what, data in broken.items():
        (tmp_path / "bad.glb").write_bytes(data)
        with pytest.raises(AssertionError):
            kit.check_glb(tmp_path / "bad.glb", mesh)
            pytest.fail(f"check_glb accepted a file with {what}")

    stl = kit.reference_stl(mesh)
    y_up = stl[:84] + b"".join(
        struct.pack("<12fH", 0, 0, 0, *tri.reshape(-1).tolist(), 0) for tri in mesh.vertices[mesh.faces]
    )
    for data in (stl + b"\x00", stl[:80] + struct.pack("<I", 5) + stl[84:], y_up):
        (tmp_path / "bad.stl").write_bytes(data)
        with pytest.raises(AssertionError):
            kit.check_stl(tmp_path / "bad.stl", mesh)

    ply = kit.reference_ply(mesh)
    for data in (ply.replace(b"binary_little_endian", b"ascii"), ply + b"zz", ply.replace(b"uchar red", b"uchar r")):
        (tmp_path / "bad.ply").write_bytes(data)
        with pytest.raises(AssertionError):
            kit.check_ply(tmp_path / "bad.ply", mesh)

    obj = kit.reference_obj(mesh).decode("ascii")
    for text in (obj + "v 1 2 3 0 0 0\n", obj.replace("f 1 2 3", "f 0 1 2"), obj.replace("f 1 2 3", "f 1 3 2")):
        (tmp_path / "bad.obj").write_text(text, encoding="ascii")
        with pytest.raises(AssertionError):
            kit.check_obj(tmp_path / "bad.obj", mesh)


def test_selfcheck_hand_built_solids_are_closed_and_right_way_out(kit):
    assert kit.signed_volume(kit.tetrahedron().vertices, kit.tetrahedron().faces) > 0
    assert kit.signed_volume(kit.cube(20.0).vertices, kit.cube(20.0).faces) == pytest.approx(8000.0)
    ball = kit.ball()
    assert kit.signed_volume(ball.vertices - np.float32([0, 20, 0]), ball.faces) == pytest.approx(4 / 3 * np.pi * 15**3, rel=0.06)
    big = kit.big_ball()
    assert big.face_count > 300_000 and big.vertex_count > 150_000


def test_selfcheck_colour_maths(kit):
    assert kit.srgb_to_linear(128 / 255) == pytest.approx(0.2158, abs=1e-3)
    assert kit.srgb_to_linear(1.0) == pytest.approx(1.0)
    assert kit.srgb_to_linear(0.0) == 0.0


# ==========================================================================
# The entry point and its result
# ==========================================================================
def test_entry_point_has_the_contract_signature(export):
    params = list(inspect.signature(export).parameters.values())
    assert [p.name for p in params] == ["mesh", "out_dir", "options"]
    assert params[0].default is inspect.Parameter.empty
    assert params[1].default is inspect.Parameter.empty
    assert params[2].default is None


@pytest.mark.parametrize("name", SAMPLES)
def test_result_lists_exactly_what_was_written(sample, kit, name):
    s = sample(name)
    kit.check_result(s.result, s.folder, s.options)
    assert set(s.result.files) == {"glb", "stl", "ply", "obj", PREVIEW_KEY, VIEWER_KEY}
    on_disk = set(kit.folder_listing(s.folder))
    assert on_disk == {"piece.glb", "piece.stl", "piece.ply", "piece.obj", "preview.png", "viewer.html"}


def test_result_with_default_options(export, kit, tmp_path):
    """options None = ExportOptions(): four model files named 'piece', a
    768 x 768 preview and the viewer."""
    mesh = kit.tetrahedron()
    result = export(mesh, tmp_path / "out")
    assert isinstance(result, ExportResult)
    kit.check_everything(result, mesh, tmp_path / "out", ExportOptions())
    assert set(result.files) == {"glb", "stl", "ply", "obj", "preview", "viewer"}
    assert kit.check_preview(result.files["preview"], 384).shape[:2] == (768, 768)
    explicit = export(mesh, tmp_path / "explicit", ExportOptions())
    assert kit.folder_listing(tmp_path / "out") == kit.folder_listing(tmp_path / "explicit")


def test_result_options_can_be_given_by_keyword(export, kit, tmp_path):
    mesh = kit.triangle()
    options = quick(formats=(ExportFormat.OBJ,), viewer=False)
    result = export(mesh=mesh, out_dir=tmp_path / "kw", options=options)
    kit.check_everything(result, mesh, tmp_path / "kw", options)


# ==========================================================================
# E1 - GLB
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_E1_glb_container_header_and_chunks(sample, kit, name):
    s = sample(name)
    glb = kit.read_glb(s.result.files["glb"])
    assert glb.magic == b"glTF"
    assert glb.version == 2
    assert glb.length == len(glb.data) == Path(s.result.files["glb"]).stat().st_size
    assert glb.chunks[0][0] == kit.GLB_JSON_CHUNK, "first chunk must be JSON"
    assert glb.chunks[1][0] == kit.GLB_BIN_CHUNK, "second chunk must be BIN"
    assert all(size % 4 == 0 for _, size, _ in glb.chunks)
    assert glb.end == len(glb.data)


@pytest.mark.parametrize("name", SAMPLES)
def test_E1_glb_one_mesh_one_triangle_primitive_with_all_accessors(sample, kit, name):
    s = sample(name)
    kit.check_glb(s.result.files["glb"], s.mesh, normals="unit")


@pytest.mark.parametrize("name", SAMPLES)
def test_E1_glb_accessor_counts_are_n_n_n_3m(sample, kit, name):
    s = sample(name)
    glb = kit.read_glb(s.result.files["glb"])
    doc = json.loads(glb.chunks[0][2].decode("utf-8"))
    primitive = doc["meshes"][0]["primitives"][0]
    accessors = doc["accessors"]
    n, m = s.mesh.vertex_count, s.mesh.face_count
    assert accessors[primitive["attributes"]["POSITION"]]["count"] == n
    assert accessors[primitive["attributes"]["NORMAL"]]["count"] == n
    assert accessors[primitive["attributes"]["COLOR_0"]]["count"] == n
    assert accessors[primitive["indices"]]["count"] == 3 * m
    position = accessors[primitive["attributes"]["POSITION"]]
    assert position["type"] == "VEC3" and position["componentType"] == 5126


@pytest.mark.parametrize("name", SAMPLES)
def test_E1_glb_position_min_max_are_the_mesh_bounds(sample, kit, name):
    s = sample(name)
    doc, _ = kit.check_glb(s.result.files["glb"], s.mesh)
    position = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    lo, hi = s.mesh.bounds
    assert position["min"] == pytest.approx(list(lo), abs=1e-4)
    assert position["max"] == pytest.approx(list(hi), abs=1e-4)


def test_E1_glb_positions_are_the_mesh_vertices_y_up_unchanged(export, kit, tmp_path):
    """A lopsided mesh: any swapped or flipped axis would show."""
    mesh = Mesh(
        vertices=[[1.5, 20.25, -3.0], [7.0, 0.0, 0.5], [-2.0, 4.0, 9.0], [0.125, -1.0, 2.0]],
        faces=[[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]],
        colors=[[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]],
    )
    result = export(mesh, tmp_path, quick(formats=(ExportFormat.GLB,), preview=False, viewer=False))
    glb = kit.read_glb(result.files["glb"])
    doc = json.loads(glb.chunks[0][2].decode("utf-8"))
    primitive = doc["meshes"][0]["primitives"][0]
    _, positions = kit.glb_accessor(doc, glb.chunks[1][2], primitive["attributes"]["POSITION"])
    assert np.array_equal(positions, mesh.vertices)
    _, index = kit.glb_accessor(doc, glb.chunks[1][2], primitive["indices"])
    assert np.array_equal(kit.canonical_faces(index.reshape(-1, 3)), kit.canonical_faces(mesh.faces))


def test_E1_glb_colours_are_stored_in_linear_light(export, kit, tmp_path):
    """Mid-grey sRGB 128 is 0.216 in linear light; white stays 1, black 0."""
    mesh = kit.tetrahedron(colors=[(128, 128, 128), (255, 255, 255), (0, 0, 0), (255, 0, 64)])
    result = export(mesh, tmp_path, quick(formats=(ExportFormat.GLB,), preview=False, viewer=False))
    glb = kit.read_glb(result.files["glb"])
    doc = json.loads(glb.chunks[0][2].decode("utf-8"))
    accessor, colour = kit.glb_accessor(doc, glb.chunks[1][2], doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"])
    colour = colour.astype(np.float64)
    if accessor["componentType"] != 5126:
        assert accessor.get("normalized") is True
        colour /= 255.0 if accessor["componentType"] == 5121 else 65535.0
    assert colour[0, :3] == pytest.approx([0.2158, 0.2158, 0.2158], abs=0.01), "sRGB 128 must come back near 0.216"
    assert colour[1, :3] == pytest.approx([1.0, 1.0, 1.0], abs=0.01)
    assert colour[2, :3] == pytest.approx([0.0, 0.0, 0.0], abs=0.01)
    assert colour[3, :3] == pytest.approx([1.0, 0.0, 0.0513], abs=0.01)


def test_E1_glb_normals_are_unit_and_point_out_of_a_ball(sample, kit):
    s = sample("ball")
    _, normal = kit.check_glb(s.result.files["glb"], s.mesh, normals="unit")
    outward = s.mesh.vertices.astype(np.float64) - np.array([0.0, 20.0, 0.0])
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    agreement = np.einsum("ij,ij->i", normal.astype(np.float64), outward)
    assert agreement.min() > 0.5, "normals of a ball must point away from its centre"


def test_E1_glb_normals_of_flat_sides_are_the_side_normals(sample, kit):
    s = sample("cube")
    _, normal = kit.check_glb(s.result.files["glb"], s.mesh, normals="unit")
    for k, (side, (direction, _)) in enumerate(kit.CUBE_SIDES.items()):
        assert np.allclose(normal[4 * k : 4 * k + 4], direction, atol=1e-3), f"normals of the {side} side"
    s = sample("triangle")
    _, normal = kit.check_glb(s.result.files["glb"], s.mesh, normals="unit")
    assert np.allclose(normal, [0.0, 0.0, 1.0], atol=1e-3), "a counter-clockwise triangle in the X-Y plane faces +Z"


@pytest.mark.parametrize("name", SAMPLES)
def test_E1_glb_scene_shows_the_mesh(sample, kit, name):
    """"Opens in Blender, the Windows 3D Viewer, PowerPoint...": the mesh must
    hang on a node of the file's scene, or a viewer shows nothing."""
    s = sample(name)
    doc, _ = kit.check_glb(s.result.files["glb"], s.mesh)
    assert 0 in kit.glb_scene_meshes(doc)


def test_E1_glb_with_degenerate_triangles_is_still_valid(export, kit, tmp_path):
    """Zero-area triangles and coincident points are valid Mesh objects."""
    mesh = Mesh(
        vertices=[[0, 0, 0], [0, 0, 0], [5, 0, 0], [10, 0, 0], [0, 5, 0], [0, 5, 0]],
        faces=[[0, 1, 2], [0, 2, 3], [0, 2, 4], [4, 5, 1]],
        colors=[[1, 2, 3]] * 6,
    )
    options = quick()
    result = export(mesh, tmp_path, options)
    kit.check_everything(result, mesh, tmp_path, options, normals="finite", directions=False)


# ==========================================================================
# E2 - STL
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_E2_stl_size_count_and_z_up_triangles(sample, kit, name):
    s = sample(name)
    stl = kit.check_stl(s.result.files["stl"], s.mesh)
    m = s.mesh.face_count
    assert Path(s.result.files["stl"]).stat().st_size == 84 + 50 * m
    assert stl.count == m


def test_E2_stl_piece_stands_on_z0_and_its_front_faces_minus_y(export, kit, tmp_path):
    """A box 2 wide (X), 10 high (Y), 4 deep (Z) standing on Y = 0.  In the
    file it must be 2 x 4 x 10, stand on z = 0, and the front (+Z in the
    mesh, drawn red) must be the side at the smallest y."""
    cube = kit.cube(2.0)
    vertices = cube.vertices * np.float32([1.0, 5.0, 2.0]) + np.float32([0.0, 5.0, 0.0])
    mesh = Mesh(vertices=vertices, faces=cube.faces, colors=cube.colors)
    result = export(mesh, tmp_path, quick(formats=(ExportFormat.STL,), preview=False, viewer=False))
    stl = kit.check_stl(result.files["stl"], mesh)
    points = stl.corners.reshape(-1, 3)
    assert points.min(axis=0) == pytest.approx([-1.0, -2.0, 0.0])
    assert points.max(axis=0) == pytest.approx([1.0, 2.0, 10.0])
    front = stl.corners[:2] if np.array_equal(stl.corners, kit.to_z_up(mesh.vertices)[mesh.faces]) else None
    if front is not None:  # the first two triangles are the red front side
        assert np.allclose(front[:, :, 1], -2.0), "the front must face -y in the file"


def test_E2_stl_has_no_colour_and_differently_coloured_meshes_give_the_same_file(export, kit, tmp_path):
    red = kit.ball(color=(255, 0, 0))
    blue = kit.ball(color=(0, 0, 255))
    options = quick(formats=(ExportFormat.STL,), preview=False, viewer=False)
    first = export(red, tmp_path / "red", options).files["stl"]
    second = export(blue, tmp_path / "blue", options).files["stl"]
    assert Path(first).read_bytes() == Path(second).read_bytes()


# ==========================================================================
# E3 - PLY
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_E3_ply_header_declares_vertices_colours_and_faces(sample, kit, name):
    s = sample(name)
    ply = kit.check_ply(s.result.files["ply"], s.mesh)
    lines = ply.header.splitlines()
    assert lines[0].strip() == "ply"
    assert "format binary_little_endian 1.0" in [line.strip() for line in lines]
    assert f"element vertex {s.mesh.vertex_count}" in [line.strip() for line in lines]
    assert f"element face {s.mesh.face_count}" in [line.strip() for line in lines]
    assert lines[-1].strip() == "end_header"


@pytest.mark.parametrize("name", SAMPLES)
def test_E3_ply_file_size_matches_its_header(sample, kit, name):
    s = sample(name)
    ply = kit.read_ply(s.result.files["ply"])
    sizes = {"char": 1, "uchar": 1, "int8": 1, "uint8": 1, "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
             "int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4, "float32": 4, "double": 8, "float64": 8}
    expected = 0
    for element in ply.elements:
        per_item = sum(sizes[kind] for _, kind in element["scalars"])
        per_item += sum(sizes[count_type] + 3 * sizes[index_type] for _, count_type, index_type in element["lists"])
        expected += per_item * element["count"]
    assert len(ply.body) == expected


def test_E3_ply_is_z_up_with_the_mesh_colours(export, kit, tmp_path):
    mesh = Mesh(
        vertices=[[1.5, 20.25, -3.0], [7.0, 0.0, 0.5], [-2.0, 4.0, 9.0], [0.125, -1.0, 2.0]],
        faces=[[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]],
        colors=[[10, 20, 30], [40, 50, 60], [70, 80, 90], [255, 0, 128]],
    )
    result = export(mesh, tmp_path, quick(formats=(ExportFormat.PLY,), preview=False, viewer=False))
    kit.check_ply(result.files["ply"], mesh)
    first = kit.ply_tables(kit.read_ply(result.files["ply"]))["vertex"][0]
    assert (float(first["x"]), float(first["y"]), float(first["z"])) == (1.5, 3.0, 20.25)  # (x, -z, y)
    assert (int(first["red"]), int(first["green"]), int(first["blue"])) == (10, 20, 30)


# ==========================================================================
# E4 - OBJ
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_E4_obj_has_n_vertex_lines_with_colour_and_m_face_lines(sample, kit, name):
    s = sample(name)
    numbers, index = kit.check_obj(s.result.files["obj"], s.mesh)
    assert numbers.shape == (s.mesh.vertex_count, 6)
    assert index.shape == (s.mesh.face_count, 3)
    assert index.min() >= 1 and index.max() <= s.mesh.vertex_count


@pytest.mark.parametrize("name", SAMPLES)
def test_E4_obj_is_plain_text(sample, name):
    data = Path(sample(name).result.files["obj"]).read_bytes()
    text = data.decode("utf-8")  # must not raise
    assert "\x00" not in text
    vertex_lines = [line for line in text.splitlines() if line.startswith("v ")]
    face_lines = [line for line in text.splitlines() if line.startswith("f ")]
    assert len(vertex_lines) == sample(name).mesh.vertex_count
    assert len(face_lines) == sample(name).mesh.face_count


def test_E4_obj_is_y_up_and_colours_are_0_to_1_decimals(export, kit, tmp_path):
    mesh = Mesh(
        vertices=[[1.5, 20.25, -3.0], [7.0, 0.0, 0.5], [-2.0, 4.0, 9.0]],
        faces=[[0, 1, 2]],
        colors=[[255, 255, 255], [0, 0, 0], [255, 0, 0]],
    )
    result = export(mesh, tmp_path, quick(formats=(ExportFormat.OBJ,), preview=False, viewer=False))
    numbers, index = kit.check_obj(result.files["obj"], mesh)
    assert numbers[0, :3] == pytest.approx([1.5, 20.25, -3.0], abs=1e-3)
    assert numbers[0, 3:] == pytest.approx([1.0, 1.0, 1.0], abs=0.005)
    assert numbers[1, 3:] == pytest.approx([0.0, 0.0, 0.0], abs=0.005)
    assert numbers[2, 3:] == pytest.approx([1.0, 0.0, 0.0], abs=0.005)
    assert index.tolist() in ([[1, 2, 3]], [[2, 3, 1]], [[3, 1, 2]])


# ==========================================================================
# E5 - preview picture
# ==========================================================================
@pytest.mark.parametrize("preview_size", [64, 97, 200])
def test_E5_preview_is_a_png_of_exactly_twice_the_view_size(export, kit, tmp_path, preview_size):
    options = ExportOptions(formats=(), viewer=False, preview_size=preview_size)
    result = export(kit.tetrahedron(), tmp_path, options)
    pixels = kit.check_preview(result.files[PREVIEW_KEY], preview_size)
    assert pixels.shape == (2 * preview_size, 2 * preview_size, 3)
    assert Path(result.files[PREVIEW_KEY]).name == "preview.png"


@pytest.mark.parametrize("name", SAMPLES)
def test_E5_preview_background_is_plain_and_light(sample, kit, name):
    s = sample(name)
    pixels = kit.check_preview(s.result.files[PREVIEW_KEY], s.options.preview_size)
    background = kit.background_of(pixels)
    assert background.mean() >= 160 and background.min() >= 120, f"background {background.tolist()} is not light"
    plain = (pixels.astype(np.int64) == background).all(axis=2).mean()
    assert plain >= 0.10, "a plain background: at least a tenth of the picture is exactly the background colour"
    corners = pixels[[0, 0, -1, -1], [0, -1, 0, -1]].astype(np.int64)
    assert np.abs(corners - background).max() <= 40, "the picture's corners should be background"


def _one_colour_solids(kit) -> dict:
    """Solids in strong colours, so the model can be told from anything else
    in the picture (captions, frames) by its hue."""
    return {
        "tetrahedron": (kit.tetrahedron(colors=[kit.MAGENTA] * 4), [kit.MAGENTA]),
        "cube": (kit.cube(), [colour for _, colour in kit.CUBE_SIDES.values()]),
        "ball": (kit.ball(color=kit.CYAN), [kit.CYAN]),
        "flat-token": (
            Mesh(vertices=kit.cube().vertices * np.float32([1.0, 1.0, 0.1]), faces=kit.cube().faces, colors=[kit.GREEN] * 24),
            [kit.GREEN],
        ),
    }


@pytest.mark.parametrize("name", ["tetrahedron", "cube", "ball", "flat-token"])
def test_E5_preview_shows_the_model_in_every_quarter(export, kit, tmp_path, name):
    mesh, hues = _one_colour_solids(kit)[name]
    result = export(mesh, tmp_path, ExportOptions(formats=(), viewer=False, preview_size=96))
    pixels = kit.check_preview(result.files[PREVIEW_KEY], 96)
    for view, quarter in kit.quarters(pixels).items():
        in_model_colour = sum(int(kit.hue_mask(quarter, hue).sum()) for hue in hues)
        assert in_model_colour >= 0.01 * quarter.shape[0] * quarter.shape[1], (
            f"E5: the {view} view shows (almost) nothing of the {name} ({in_model_colour} pixels in its colour)"
        )


def test_E5_preview_of_a_single_triangle_is_not_blank(export, kit, tmp_path):
    one = kit.triangle()
    mesh = Mesh(vertices=one.vertices, faces=one.faces, colors=[kit.YELLOW] * 3)
    result = export(mesh, tmp_path, ExportOptions(formats=(), viewer=False, preview_size=96))
    pixels = kit.check_preview(result.files[PREVIEW_KEY], 96)
    assert kit.hue_mask(pixels, kit.YELLOW).sum() >= 40, "E5: a single triangle must still be drawn"
    assert kit.hue_mask(kit.quarters(pixels)["front"], kit.YELLOW).sum() >= 20, "E5: the front view faces the triangle"


def test_E5_preview_views_are_front_right_back_three_quarter(sample, kit):
    """The cube has one colour per side: front (+Z) red, back blue, right
    (+X) green, left magenta."""
    s = sample("cube")
    pixels = kit.check_preview(s.result.files[PREVIEW_KEY], s.options.preview_size)
    views = kit.quarters(pixels)
    seen = {
        view: {side for side, (_, colour) in kit.CUBE_SIDES.items() if kit.hue_mask(quarter, colour).sum() >= 12}
        for view, quarter in views.items()
    }
    assert "front" in seen["front"] and "back" not in seen["front"], f"top-left must be the front view, shows {seen['front']}"
    assert "back" in seen["back"] and "front" not in seen["back"], f"bottom-left must be the back view, shows {seen['back']}"
    sides = seen["right"] & {"right", "left"}
    assert len(sides) == 1, f"top-right must be a side view (exactly one of the two side faces), shows {seen['right']}"
    assert "front" not in seen["right"] or "back" not in seen["right"]
    assert len(seen["three_quarter"]) >= 2, f"bottom-right must show at least two sides, shows {seen['three_quarter']}"


def test_E5_preview_draws_the_model_in_its_own_colours_with_shading(export, kit, tmp_path):
    options = ExportOptions(formats=(), viewer=False, preview_size=128)
    result = export(kit.ball(n_lat=24, n_lon=32, color=(255, 0, 0)), tmp_path, options)
    pixels = kit.check_preview(result.files[PREVIEW_KEY], 128)
    background = kit.background_of(pixels)
    for view, quarter in kit.quarters(pixels).items():
        red = kit.hue_mask(quarter, (255, 0, 0))
        shown = kit.drawn(quarter, background)
        assert shown.sum() >= 100
        assert red.sum() >= 0.6 * shown.sum(), f"E5: the red ball is not red in the {view} view"
        shades = np.unique(quarter[red][:, 0])
        assert shades.size >= 4, f"E5: 'simple shading' - the ball has one flat brightness in the {view} view"


def test_E5_preview_is_not_written_when_switched_off(export, kit, tmp_path):
    result = export(kit.tetrahedron(), tmp_path, quick(preview=False))
    assert PREVIEW_KEY not in result.files
    assert not (tmp_path / "preview.png").exists()


# ==========================================================================
# E6 - viewer page
# ==========================================================================
def _viewer(export, kit, folder, title: str) -> str:
    options = ExportOptions(formats=(), preview=False, title=title)
    result = export(kit.tetrahedron(), folder, options)
    assert set(result.files) == {VIEWER_KEY}
    assert Path(result.files[VIEWER_KEY]).name == "viewer.html"
    return kit.check_viewer(result.files[VIEWER_KEY])


@pytest.mark.parametrize("name", SAMPLES)
def test_E6_viewer_is_one_self_contained_page_without_network_addresses(sample, kit, name):
    s = sample(name)
    text = kit.check_viewer(s.result.files[VIEWER_KEY])
    low = text.lower()
    assert "http://" not in low and "https://" not in low
    assert "webgl" in low
    assert "<html" in low or "<!doctype html" in low


def test_E6_viewer_embeds_the_model(export, kit, tmp_path):
    """The page grows with the model: at least a few bytes per corner point."""
    options = ExportOptions(formats=(), preview=False)
    small = Path(export(kit.triangle(), tmp_path / "small", options).files[VIEWER_KEY]).stat().st_size
    ball = kit.ball(n_lat=50, n_lon=60)
    large = Path(export(ball, tmp_path / "large", options).files[VIEWER_KEY]).stat().st_size
    assert large >= small + 3 * ball.vertex_count, f"viewer.html is {small} bytes for 3 points and {large} for {ball.vertex_count}"


def test_E6_viewer_reacts_to_the_mouse(sample, kit):
    low = kit.check_viewer(sample("ball").result.files[VIEWER_KEY]).lower()
    assert any(word in low for word in ("mousedown", "pointerdown", "mousemove", "pointermove")), (
        "E6: the mouse rotates the model - the page must listen to mouse or pointer events"
    )


def test_E6_viewer_shows_the_title_as_text(export, kit, tmp_path):
    text = _viewer(export, kit, tmp_path, "Green Dragon 42")
    assert "Green Dragon 42" in text


def test_E6_viewer_without_a_title_still_works(export, kit, tmp_path):
    _viewer(export, kit, tmp_path, "")


PAYLOADS = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "</title><script>alert(2)</script>",
    "</h1></div><script>alert(3)</script>",
    "\"><svg onload=alert(4)>",
    "'><iframe src=javascript:alert(5)>",
    "</script><script>alert(6)</script>",
    "<!-- <b>bold</b> -->",
    "<b>Tom</b> &amp; <i>Jerry</i>",
    "]]></style><style>*{display:none}</style>",
]


@pytest.mark.parametrize("payload", PAYLOADS)
def test_E6_viewer_title_html_is_displayed_never_executed(export, kit, tmp_path, payload):
    """A title is plain text.  Whatever it contains, the page must have the
    same elements as the page with a harmless title: the title may not create
    a tag, an attribute or a script."""
    harmless = kit.parse_page(_viewer(export, kit, tmp_path / "harmless", "Plain title"))
    text = _viewer(export, kit, tmp_path / "attack", payload)
    attacked = kit.parse_page(text)
    assert attacked.elements == harmless.elements, "E6: HTML in the title changed the structure of the page"
    if "<script>" in payload:
        start = payload.index("<script>")
        assert payload[start:] not in text, "E6: a script from the title appears in the page unescaped"


@pytest.mark.parametrize("payload", ["<script>alert(1)</script>", "<img src=x onerror=alert(1)>"])
def test_E6_viewer_title_is_shown_literally(export, kit, tmp_path, payload):
    """Displayed, not swallowed: the title's own characters reach the reader,
    either as escaped page text or as a text string the page's script shows."""
    text = _viewer(export, kit, tmp_path, payload)
    assert kit.title_is_shown(text, payload), "E6: the title must be displayed as the text it is"


def test_E6_viewer_title_of_full_length_and_odd_characters(export, kit, tmp_path):
    for number, title in enumerate(["x" * 120, "ünïcødé 漢字 🐉 שלום", "line one\nline two\ttabbed", "back\\slash 'quote' \"double\" `tick` ${x}"]):
        _viewer(export, kit, tmp_path / f"t{number}", title)


def test_E6_viewer_is_not_written_when_switched_off(export, kit, tmp_path):
    result = export(kit.tetrahedron(), tmp_path, quick(viewer=False))
    assert VIEWER_KEY not in result.files
    assert not (tmp_path / "viewer.html").exists()


# ==========================================================================
# E7 - overwriting, and leaving everything else alone
# ==========================================================================
def test_E7_existing_files_with_the_same_names_are_overwritten(export, kit, tmp_path):
    names = ["piece.glb", "piece.stl", "piece.ply", "piece.obj", "preview.png", "viewer.html"]
    for name in names:
        (tmp_path / name).write_bytes(b"old junk that is not a model " * 50)
    mesh = kit.cube()
    options = quick()
    result = export(mesh, tmp_path, options)
    kit.check_everything(result, mesh, tmp_path, options)
    for name in names:
        assert b"old junk" not in (tmp_path / name).read_bytes()[:64]


def test_E7_a_second_export_replaces_the_first(export, kit, tmp_path):
    options = quick()
    export(kit.ball(), tmp_path, options)
    mesh = kit.triangle()
    result = export(mesh, tmp_path, options)
    kit.check_everything(result, mesh, tmp_path, options)  # sizes and counts are the triangle's, nothing left of the ball


def test_E7_nothing_else_in_the_folder_is_touched(export, kit, tmp_path):
    others = {
        "notes.txt": b"keep me",
        "piece.glb.bak": b"backup",
        "other.stl": b"someone else's model",
        "recipe.json": b"{}",
        "preview.jpg": b"not ours",
        "sub/piece.glb": b"in a subfolder",
        "sub/deeper/viewer.html": b"<html>old</html>",
    }
    for name, data in others.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    stamps = {name: (tmp_path / name).stat().st_mtime_ns for name in others}
    options = quick()
    result = export(kit.tetrahedron(), tmp_path, options)
    kit.check_result(result, tmp_path, options)
    after = kit.folder_listing(tmp_path)
    for name, data in others.items():
        assert after[name] == data, f"E7: {name} was changed"
        assert (tmp_path / name).stat().st_mtime_ns == stamps[name], f"E7: {name} was rewritten"
    ours = {"piece.glb", "piece.stl", "piece.ply", "piece.obj", "preview.png", "viewer.html"}
    assert set(after) == set(others) | ours, "E7: only the files asked for may appear"


def test_E7_files_of_formats_not_asked_for_are_left_alone(export, kit, tmp_path):
    (tmp_path / "piece.stl").write_bytes(b"an older export")
    (tmp_path / "preview.png").write_bytes(b"an older picture")
    (tmp_path / "viewer.html").write_bytes(b"an older page")
    options = quick(formats=(ExportFormat.GLB,), preview=False, viewer=False)
    result = export(kit.tetrahedron(), tmp_path, options)
    assert set(result.files) == {"glb"}
    assert (tmp_path / "piece.stl").read_bytes() == b"an older export"
    assert (tmp_path / "preview.png").read_bytes() == b"an older picture"
    assert (tmp_path / "viewer.html").read_bytes() == b"an older page"
    assert set(kit.folder_listing(tmp_path)) == {"piece.glb", "piece.stl", "preview.png", "viewer.html"}


# ==========================================================================
# E8 - same input, same bytes
# ==========================================================================
@pytest.mark.parametrize("name", SAMPLES)
def test_E8_same_mesh_and_options_give_byte_identical_files(export, kit, tmp_path, sample, name):
    s = sample(name)
    again = export(s.mesh, tmp_path / "again", s.options)
    kit.check_result(again, tmp_path / "again", s.options)
    first, second = kit.folder_listing(s.folder), kit.folder_listing(tmp_path / "again")
    assert set(first) == set(second)
    for file_name in first:
        assert first[file_name] == second[file_name], f"E8: {file_name} differs between two identical exports"


def test_E8_exporting_twice_into_the_same_folder_changes_nothing(export, kit, tmp_path):
    mesh, options = kit.cube(), quick(title="Twice")
    export(mesh, tmp_path, options)
    first = kit.folder_listing(tmp_path)
    export(mesh, tmp_path, options)
    assert kit.folder_listing(tmp_path) == first


def test_E8_an_equal_mesh_built_separately_gives_the_same_bytes(export, kit, tmp_path):
    original = kit.ball()
    twin = Mesh(vertices=original.vertices.tolist(), faces=original.faces.tolist(), colors=original.colors.tolist())
    options = quick(title="Twin")
    export(original, tmp_path / "a", options)
    export(twin, str(tmp_path / "b"), ExportOptions(**options.model_dump()))
    assert kit.folder_listing(tmp_path / "a") == kit.folder_listing(tmp_path / "b")


# ==========================================================================
# E9 - tiny and large
# ==========================================================================
def test_E9_tiny_mesh_of_one_triangle_works(sample, kit):
    s = sample("triangle")
    assert s.mesh.face_count == 1 and s.mesh.vertex_count == 3
    kit.check_everything(s.result, s.mesh, s.folder, s.options)
    assert Path(s.result.files["stl"]).stat().st_size == 134


def test_E9_large_mesh_result_lists_all_six_files(big, kit):
    assert big.mesh.face_count > 300_000
    kit.check_result(big.result, big.folder, big.options)


def test_E9_large_mesh_glb_is_valid(big, kit):
    kit.check_glb(big.result.files["glb"], big.mesh, normals="unit")


def test_E9_large_mesh_stl_is_valid(big, kit):
    kit.check_stl(big.result.files["stl"], big.mesh)
    assert Path(big.result.files["stl"]).stat().st_size == 84 + 50 * big.mesh.face_count


def test_E9_large_mesh_ply_is_valid(big, kit):
    kit.check_ply(big.result.files["ply"], big.mesh)


def test_E9_large_mesh_obj_is_valid(big, kit):
    kit.check_obj(big.result.files["obj"], big.mesh)


def test_E9_large_mesh_preview_and_viewer_are_valid(big, kit):
    pixels = kit.check_preview(big.result.files[PREVIEW_KEY], big.options.preview_size)
    background = kit.background_of(pixels)
    for view, quarter in kit.quarters(pixels).items():
        assert kit.drawn(quarter, background).mean() >= 0.05, f"the large ball is missing from the {view} view"
    kit.check_viewer(big.result.files[VIEWER_KEY])
    assert Path(big.result.files[VIEWER_KEY]).stat().st_size >= 3 * big.mesh.vertex_count


# ==========================================================================
# Options
# ==========================================================================
_SUBSETS = [combo for size in range(5) for combo in itertools.combinations(ALL_FORMATS, size)]


@pytest.mark.parametrize("formats", _SUBSETS, ids=lambda combo: "+".join(f.value for f in combo) or "none")
def test_options_every_subset_of_formats(export, kit, tmp_path, formats):
    mesh = kit.tetrahedron()
    preview, viewer = len(formats) % 2 == 0, len(formats) % 3 != 1
    options = quick(formats=formats, preview=preview, viewer=viewer)
    result = export(mesh, tmp_path / "out", options)
    kit.check_everything(result, mesh, tmp_path / "out", options)
    assert set(result.files) == kit.expected_keys(options)
    expected_names = {kit.expected_name(key, options) for key in kit.expected_keys(options)}
    assert set(kit.folder_listing(tmp_path / "out")) == expected_names, "only the files asked for are written"


def test_options_formats_in_any_order_and_repeats_are_ignored(export, kit, tmp_path):
    mesh = kit.tetrahedron()
    repeated = quick(formats=(ExportFormat.STL, ExportFormat.GLB, ExportFormat.STL, ExportFormat.GLB, ExportFormat.STL))
    result = export(mesh, tmp_path / "repeated", repeated)
    kit.check_everything(result, mesh, tmp_path / "repeated", repeated)
    assert set(result.files) == {"glb", "stl", PREVIEW_KEY, VIEWER_KEY}
    once = quick(formats=(ExportFormat.GLB, ExportFormat.STL))
    export(mesh, tmp_path / "once", once)
    assert kit.folder_listing(tmp_path / "repeated") == kit.folder_listing(tmp_path / "once")


def test_options_formats_may_be_given_as_plain_words(export, kit, tmp_path):
    options = ExportOptions(formats=["obj", "ply"], preview=False, viewer=False)
    assert options.formats == (ExportFormat.OBJ, ExportFormat.PLY)
    result = export(kit.triangle(), tmp_path, options)
    assert set(result.files) == {"obj", "ply"}


def test_options_nothing_asked_for_writes_nothing_but_still_makes_the_folder(export, kit, tmp_path):
    options = ExportOptions(formats=(), preview=False, viewer=False)
    target = tmp_path / "empty" / "nested"
    result = export(kit.tetrahedron(), target, options)
    kit.check_result(result, target, options)
    assert result.files == {}
    assert target.is_dir() and list(target.iterdir()) == []


@pytest.mark.parametrize("basename", ["a", "A-b_9", "0start", "UPPER", "x" * 64, "dragon-v2_final"])
def test_options_basename_names_the_model_files_only(export, kit, tmp_path, basename):
    mesh = kit.triangle()
    options = quick(basename=basename)
    result = export(mesh, tmp_path, options)
    kit.check_everything(result, mesh, tmp_path, options)
    assert set(kit.folder_listing(tmp_path)) == {
        f"{basename}.glb", f"{basename}.stl", f"{basename}.ply", f"{basename}.obj", "preview.png", "viewer.html",
    }


def test_options_two_basenames_can_share_a_folder(export, kit, tmp_path):
    first, second = kit.cube(), kit.ball()
    only_models = dict(preview=False, viewer=False)
    export(first, tmp_path, quick(basename="cube", **only_models))
    export(second, tmp_path, quick(basename="ball", **only_models))
    kit.check_glb(tmp_path / "cube.glb", first)
    kit.check_glb(tmp_path / "ball.glb", second)
    kit.check_stl(tmp_path / "cube.stl", first)
    kit.check_stl(tmp_path / "ball.stl", second)


class _Folder(os.PathLike):
    """A path-like that is neither str nor pathlib.Path."""

    def __init__(self, where):
        self._where = os.fspath(where)

    def __fspath__(self) -> str:
        return self._where


@pytest.mark.parametrize("form", ["str", "path", "pathlike", "trailing-separator"])
def test_options_out_dir_as_text_path_or_path_like(export, kit, tmp_path, form):
    target = tmp_path / "out dir with spaces"
    given = {
        "str": str(target),
        "path": target,
        "pathlike": _Folder(target),
        "trailing-separator": str(target) + os.sep,
    }[form]
    mesh, options = kit.tetrahedron(), quick()
    result = export(mesh, given, options)
    kit.check_everything(result, mesh, target, options)
    assert isinstance(result.out_dir, Path) and result.out_dir.is_absolute()
    assert all(isinstance(path, Path) for path in result.files.values())


def test_options_out_dir_is_created_with_its_parents(export, kit, tmp_path):
    target = tmp_path / "a" / "b" / "c" / "dragon"
    assert not (tmp_path / "a").exists()
    mesh, options = kit.tetrahedron(), quick()
    result = export(mesh, target, options)
    kit.check_everything(result, mesh, target, options)


def test_options_out_dir_may_already_exist(export, kit, tmp_path):
    target = tmp_path / "there"
    target.mkdir()
    mesh, options = kit.tetrahedron(), quick()
    kit.check_everything(export(mesh, target, options), mesh, target, options)


def test_options_out_dir_with_unicode_name(export, kit, tmp_path):
    target = tmp_path / "模型 ñandú dragón"
    mesh, options = kit.tetrahedron(), quick()
    kit.check_everything(export(mesh, target, options), mesh, target, options)


def test_options_relative_out_dir_gives_absolute_paths(export, kit, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mesh, options = kit.tetrahedron(), quick()
    result = export(mesh, os.path.join("out", "dragon"), options)
    kit.check_everything(result, mesh, tmp_path / "out" / "dragon", options)
    assert Path(result.out_dir).is_absolute()
    assert all(Path(path).is_absolute() for path in result.files.values())


# ==========================================================================
# Errors
# ==========================================================================
def test_errors_are_typed_and_share_the_project_root_error():
    assert issubclass(ExportError, Sketch2PieceError)
    assert issubclass(ExportInputError, ExportError)
    assert issubclass(ExportIOError, ExportError)


def test_error_mesh_of_the_wrong_type_is_an_export_input_error(export, kit, tmp_path):
    good = kit.tetrahedron()
    duck = types.SimpleNamespace(vertices=good.vertices, faces=good.faces, colors=good.colors, vertex_count=4, face_count=4)
    bad_meshes = [
        None,
        {},
        good.model_dump(),
        np.array(good.vertices),
        [good.vertices, good.faces, good.colors],
        (good.vertices, good.faces, good.colors),
        "piece.glb",
        b"glTF",
        42,
        Mesh,
        duck,
        object(),
    ]
    for number, bad in enumerate(bad_meshes):
        with pytest.raises(ExportInputError):
            export(bad, tmp_path / f"m{number}")
        with pytest.raises(ExportInputError):
            export(bad, tmp_path / f"m{number}", quick())


def test_error_out_dir_of_the_wrong_type_or_empty_is_an_export_input_error(export, kit, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # should a wrong value be used as a folder name, it lands here
    mesh = kit.tetrahedron()
    for bad in [None, 123, 1.5, "", b"bytes-are-not-text", ["out"], ("out",), {"out_dir": "x"}, object(), True, _Folder("")]:
        with pytest.raises(ExportInputError):
            export(mesh, bad)
        with pytest.raises(ExportInputError):
            export(mesh, bad, quick())


def test_error_options_of_the_wrong_type_is_an_export_input_error(export, kit, tmp_path):
    mesh = kit.tetrahedron()
    bad_options = [
        {},
        {"basename": "x"},
        ExportOptions().model_dump(),
        "glb",
        ExportFormat.GLB,
        (ExportFormat.GLB,),
        1,
        0,
        False,
        [],
        ExportOptions,
        object(),
    ]
    for number, bad in enumerate(bad_options):
        with pytest.raises(ExportInputError):
            export(mesh, tmp_path / f"o{number}", bad)


def test_error_input_errors_are_catchable_as_the_project_error(export, tmp_path):
    with pytest.raises(Sketch2PieceError):
        export("not a mesh", tmp_path)


def test_error_out_dir_is_an_existing_file_is_an_export_io_error(export, kit, tmp_path):
    target = tmp_path / "taken"
    target.write_bytes(b"I am a file")
    with pytest.raises(ExportIOError):
        export(kit.tetrahedron(), target, quick())
    with pytest.raises(ExportIOError):
        export(kit.tetrahedron(), str(target))
    assert target.read_bytes() == b"I am a file"


def test_error_out_dir_below_a_file_cannot_be_created_is_an_export_io_error(export, kit, tmp_path):
    blocker = tmp_path / "blocker.txt"
    blocker.write_bytes(b"file in the way")
    with pytest.raises(ExportIOError):
        export(kit.tetrahedron(), blocker / "sub" / "dragon", quick())
    assert blocker.read_bytes() == b"file in the way"


@pytest.mark.parametrize("name", ["piece.glb", "piece.stl", "piece.ply", "piece.obj", "preview.png", "viewer.html"])
def test_error_a_file_that_cannot_be_written_is_an_export_io_error(export, kit, tmp_path, name):
    """A folder sits where one of the files should go."""
    (tmp_path / name).mkdir()
    with pytest.raises(ExportIOError):
        export(kit.tetrahedron(), tmp_path, quick())
    assert (tmp_path / name).is_dir()


def test_error_io_errors_are_catchable_as_the_project_error(export, kit, tmp_path):
    target = tmp_path / "taken"
    target.write_bytes(b"x")
    with pytest.raises(Sketch2PieceError):
        export(kit.tetrahedron(), target)


@pytest.mark.parametrize(
    "name",
    ["nul", "con", "aux", "a<b", "a|b", "a?b", "a*b", 'a"b', "a:b", "trail. ", "a\x00b", " lead", "x" * 300, "é漢字😀", "tab\tname", "new\nline"],
    ids=lambda text: repr(text[:12]),
)
def test_error_awkward_folder_names_give_a_result_or_a_typed_error(export, kit, tmp_path, name):
    """Names some systems refuse.  Either the export works or it raises one
    of the module's own errors - a raw OSError / ValueError may not escape."""
    mesh, options = kit.tetrahedron(), quick()
    target = str(tmp_path) + os.sep + name
    try:
        result = export(mesh, target, options)
    except ExportError:
        return
    assert isinstance(result, ExportResult)
    assert set(result.files) == kit.expected_keys(options)
    for path in result.files.values():
        assert Path(path).is_file() and Path(path).stat().st_size > 0, "every listed file exists and is not empty"
    kit.check_glb(result.files["glb"], mesh)


def test_error_read_only_existing_file_gives_a_result_or_an_export_io_error(export, kit, tmp_path):
    locked = tmp_path / "piece.glb"
    locked.write_bytes(b"locked")
    locked.chmod(stat.S_IREAD)
    mesh, options = kit.tetrahedron(), quick()
    try:
        try:
            result = export(mesh, tmp_path, options)
        except ExportIOError:
            return
        kit.check_everything(result, mesh, tmp_path, options)
    finally:
        locked.chmod(stat.S_IWRITE | stat.S_IREAD)


def test_mesh_is_never_modified(export, kit, tmp_path):
    mesh = kit.ball()
    before = (mesh.vertices.tobytes(), mesh.faces.tobytes(), mesh.colors.tobytes())
    export(mesh, tmp_path, quick())
    assert (mesh.vertices.tobytes(), mesh.faces.tobytes(), mesh.colors.tobytes()) == before
    assert not mesh.vertices.flags.writeable and not mesh.faces.flags.writeable and not mesh.colors.flags.writeable


# ==========================================================================
# ExportOptions (validated data: bad values never reach the exporter)
# ==========================================================================
def test_options_defaults():
    options = ExportOptions()
    assert options.formats == (ExportFormat.GLB, ExportFormat.STL, ExportFormat.PLY, ExportFormat.OBJ)
    assert options.basename == "piece"
    assert options.preview is True and options.viewer is True
    assert options.preview_size == 384
    assert options.title == ""


@pytest.mark.parametrize(
    "basename",
    ["", "../x", "..", ".", ".x", "a b", "a/b", "a\\b", "a.b", "x" * 65, "-x", "_x", "é", "a\n", "a\x00", "C:x", "piece.glb", " piece", "piece ", "a*", "nul.", "漢字"],
    ids=repr,
)
def test_options_unsafe_basename_is_refused(basename):
    with pytest.raises(ValidationError):
        ExportOptions(basename=basename)


@pytest.mark.parametrize("basename", [None, 5, 1.5, ["piece"], {"name": "piece"}], ids=repr)
def test_options_basename_must_be_text(basename):
    with pytest.raises(ValidationError):
        ExportOptions(basename=basename)


@pytest.mark.parametrize("basename", ["a", "Z", "0", "piece", "A-b_9", "x" * 64, "con", "9-_-_"])
def test_options_safe_basename_is_accepted(basename):
    assert ExportOptions(basename=basename).basename == basename


@pytest.mark.parametrize("size", [64, 65, 384, 2047, 2048])
def test_options_preview_size_inside_the_limits(size):
    assert ExportOptions(preview_size=size).preview_size == size


@pytest.mark.parametrize("size", [63, 0, -1, 2049, 10**9, 100.5, "big", None, float("nan"), float("inf")], ids=repr)
def test_options_preview_size_outside_the_limits_is_refused(size):
    with pytest.raises(ValidationError):
        ExportOptions(preview_size=size)


def test_options_title_length_limit():
    assert ExportOptions(title="x" * 120).title == "x" * 120
    with pytest.raises(ValidationError):
        ExportOptions(title="x" * 121)
    with pytest.raises(ValidationError):
        ExportOptions(title=None)


@pytest.mark.parametrize("formats", [("gltf",), ("GLB",), "glb", (1,), None, ("glb", "fbx"), 7], ids=repr)
def test_options_unknown_formats_are_refused(formats):
    with pytest.raises(ValidationError):
        ExportOptions(formats=formats)


def test_options_unknown_fields_are_refused():
    with pytest.raises(ValidationError):
        ExportOptions(base_name="piece")
    with pytest.raises(ValidationError):
        ExportOptions(format=("glb",))
    with pytest.raises(ValidationError):
        ExportOptions.model_validate({"basename": "piece", "colour": "red"})


def test_options_cannot_be_changed_after_creation():
    options = ExportOptions()
    with pytest.raises(ValidationError):
        options.basename = "other"
    with pytest.raises(ValidationError):
        options.preview_size = 128


def test_options_validation_error_is_a_value_error():
    with pytest.raises(ValueError):
        ExportOptions(basename="../escape")


# ==========================================================================
# The Mesh data type (contracts/mesh.py)
# ==========================================================================
_V = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_F = [[0, 1, 2], [0, 2, 3]]
_C = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9]]


def test_mesh_invariant_arrays_have_the_documented_types_and_shapes():
    mesh = Mesh(vertices=_V, faces=_F, colors=_C)
    assert mesh.vertices.dtype == np.float32 and mesh.vertices.shape == (4, 3)
    assert mesh.faces.dtype == np.int32 and mesh.faces.shape == (2, 3)
    assert mesh.colors.dtype == np.uint8 and mesh.colors.shape == (4, 3)


def test_mesh_invariant_lists_are_accepted_in_place_of_arrays():
    from_lists = Mesh(vertices=_V, faces=_F, colors=_C)
    from_arrays = Mesh(vertices=np.array(_V), faces=np.array(_F), colors=np.array(_C))
    from_tuples = Mesh(vertices=tuple(map(tuple, _V)), faces=tuple(map(tuple, _F)), colors=tuple(map(tuple, _C)))
    for other in (from_arrays, from_tuples):
        assert np.array_equal(from_lists.vertices, other.vertices)
        assert np.array_equal(from_lists.faces, other.faces)
        assert np.array_equal(from_lists.colors, other.colors)


def test_mesh_invariant_other_number_types_are_converted():
    mesh = Mesh(
        vertices=np.array(_V, dtype=np.float64),
        faces=np.array(_F, dtype=np.int64),
        colors=np.array(_C, dtype=np.int16),
    )
    assert (mesh.vertices.dtype, mesh.faces.dtype, mesh.colors.dtype) == (np.float32, np.int32, np.uint8)
    whole_floats = Mesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0.0, 1.0, 2.0]], colors=[[1.0, 2.0, 3.0]] * 3)
    assert whole_floats.faces.tolist() == [[0, 1, 2]] and whole_floats.vertices.dtype == np.float32


def test_mesh_invariant_arrays_are_read_only_copies():
    source_v, source_f, source_c = np.array(_V, dtype=np.float32), np.array(_F, dtype=np.int32), np.array(_C, dtype=np.uint8)
    mesh = Mesh(vertices=source_v, faces=source_f, colors=source_c)
    for array in (mesh.vertices, mesh.faces, mesh.colors):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0, 0] = 1
    source_v[0, 0], source_f[0, 0], source_c[0, 0] = 99.0, 3, 7  # changing the source later does not reach the mesh
    assert mesh.vertices[0, 0] == 0.0 and mesh.faces[0, 0] == 0 and mesh.colors[0, 0] == 255


def test_mesh_invariant_is_frozen_and_takes_no_extra_fields():
    mesh = Mesh(vertices=_V, faces=_F, colors=_C)
    with pytest.raises(ValidationError):
        mesh.vertices = np.zeros((3, 3), dtype=np.float32)
    with pytest.raises(ValidationError):
        Mesh(vertices=_V, faces=_F, colors=_C, normals=_V)


def test_mesh_invariant_smallest_mesh_is_three_points_one_triangle():
    mesh = Mesh(vertices=_V[:3], faces=[[0, 1, 2]], colors=_C[:3])
    assert (mesh.vertex_count, mesh.face_count) == (3, 1)


def test_mesh_properties_counts_bounds_and_size():
    mesh = Mesh(vertices=[[-1.0, 0.0, 2.0], [3.0, 5.0, 2.5], [0.0, -4.0, -6.0]], faces=[[0, 1, 2]], colors=_C[:3])
    assert mesh.vertex_count == 3 and mesh.face_count == 1
    assert mesh.bounds == ((-1.0, -4.0, -6.0), (3.0, 5.0, 2.5))
    assert mesh.size == (4.0, 9.0, 8.5)
    assert all(isinstance(x, float) for corner in mesh.bounds for x in corner)


_BAD_MESHES = {
    "vertices: two points only": dict(vertices=_V[:2], faces=[[0, 1, 0]], colors=_C[:2]),
    "vertices: none": dict(vertices=np.zeros((0, 3)), faces=_F, colors=np.zeros((0, 3))),
    "vertices: two columns": dict(vertices=[[0, 0], [1, 0], [0, 1]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: four columns": dict(vertices=[[0, 0, 0, 1]] * 3, faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: flat list": dict(vertices=[0, 0, 0, 1, 0, 0, 0, 1, 0], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: NaN": dict(vertices=[[float("nan"), 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: infinity": dict(vertices=[[float("inf"), 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: minus infinity": dict(vertices=[[0, 0, float("-inf")], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: too large for float32": dict(vertices=[[1e300, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: text": dict(vertices=[["a", "b", "c"]] * 3, faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: a string": dict(vertices="0 0 0 1 0 0 0 1 0", faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: None": dict(vertices=None, faces=_F, colors=_C),
    "vertices: a dict": dict(vertices={"x": 1}, faces=_F, colors=_C),
    "vertices: ragged": dict(vertices=[[0, 0, 0], [1, 0], [0, 1, 0]], faces=[[0, 1, 2]], colors=_C[:3]),
    "vertices: complex numbers": dict(vertices=np.zeros((3, 3), dtype=complex), faces=[[0, 1, 2]], colors=_C[:3]),
    "faces: none": dict(vertices=_V, faces=np.zeros((0, 3), dtype=np.int32), colors=_C),
    "faces: empty list": dict(vertices=_V, faces=[], colors=_C),
    "faces: quads": dict(vertices=_V, faces=[[0, 1, 2, 3]], colors=_C),
    "faces: pairs": dict(vertices=_V, faces=[[0, 1], [1, 2]], colors=_C),
    "faces: index too high": dict(vertices=_V, faces=[[0, 1, 4]], colors=_C),
    "faces: negative index": dict(vertices=_V, faces=[[0, 1, -1]], colors=_C),
    "faces: same corner twice (a a b)": dict(vertices=_V, faces=[[0, 0, 1]], colors=_C),
    "faces: same corner twice (a b a)": dict(vertices=_V, faces=[[2, 1, 2]], colors=_C),
    "faces: same corner twice (a b b)": dict(vertices=_V, faces=[[0, 1, 2], [3, 1, 1]], colors=_C),
    "faces: fractional index": dict(vertices=_V, faces=[[0, 1, 1.5]], colors=_C),
    "faces: index beyond int32": dict(vertices=_V, faces=[[0, 1, 2**40]], colors=_C),
    "faces: NaN": dict(vertices=_V, faces=[[0, 1, float("nan")]], colors=_C),
    "faces: None": dict(vertices=_V, faces=None, colors=_C),
    "faces: flat list": dict(vertices=_V, faces=[0, 1, 2], colors=_C),
    "colors: one too few": dict(vertices=_V, faces=_F, colors=_C[:3]),
    "colors: one too many": dict(vertices=_V, faces=_F, colors=_C + [[1, 1, 1]]),
    "colors: four channels": dict(vertices=_V, faces=_F, colors=[[1, 2, 3, 255]] * 4),
    "colors: one channel": dict(vertices=_V, faces=_F, colors=[[1]] * 4),
    "colors: 256": dict(vertices=_V, faces=_F, colors=[[256, 0, 0]] * 4),
    "colors: negative": dict(vertices=_V, faces=_F, colors=[[-1, 0, 0]] * 4),
    "colors: fractional": dict(vertices=_V, faces=_F, colors=[[0.5, 0.5, 0.5]] * 4),
    "colors: text": dict(vertices=_V, faces=_F, colors=["#ff0000"] * 4),
    "colors: None": dict(vertices=_V, faces=_F, colors=None),
    "colors: bytes": dict(vertices=_V, faces=_F, colors=b"\xff\x00\x00" * 4),
}


@pytest.mark.parametrize("fields", list(_BAD_MESHES.values()), ids=list(_BAD_MESHES))
def test_mesh_invariant_refuses(fields):
    with pytest.raises(ValidationError):
        Mesh(**fields)


def test_mesh_invariant_validation_error_is_a_value_error():
    with pytest.raises(ValueError):
        Mesh(vertices=_V, faces=[[0, 1, 9]], colors=_C)


@pytest.mark.parametrize("missing", ["vertices", "faces", "colors"])
def test_mesh_invariant_every_field_is_required(missing):
    fields = dict(vertices=_V, faces=_F, colors=_C)
    del fields[missing]
    with pytest.raises(ValidationError):
        Mesh(**fields)


def test_mesh_invariant_caps_on_points_and_triangles():
    assert (MAX_VERTICES, MAX_FACES) == (2_000_000, 4_000_000)
    too_many_points = np.zeros((MAX_VERTICES + 1, 3), dtype=np.float32)
    with pytest.raises(ValidationError):
        Mesh(vertices=too_many_points, faces=[[0, 1, 2]], colors=np.zeros((MAX_VERTICES + 1, 3), dtype=np.uint8))
    too_many_triangles = np.tile(np.array([[0, 1, 2]], dtype=np.int32), (MAX_FACES + 1, 1))
    with pytest.raises(ValidationError):
        Mesh(vertices=_V, faces=too_many_triangles, colors=_C)


def test_mesh_invariant_makes_no_promise_about_being_closed_or_tidy():
    """Open, doubled, zero-area and unused-point meshes are all valid."""
    Mesh(vertices=_V, faces=[[0, 1, 2]], colors=_C)  # an open surface with an unused point
    Mesh(vertices=_V, faces=[[0, 1, 2], [0, 1, 2], [2, 1, 0]], colors=_C)  # the same triangle three times
    Mesh(vertices=[[0, 0, 0]] * 3, faces=[[0, 1, 2]], colors=_C[:3])  # all points in one place
    Mesh(vertices=[[0, 0, 0], [1, 0, 0], [2, 0, 0]], faces=[[0, 1, 2]], colors=_C[:3])  # points on one line
