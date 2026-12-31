"""Shared helpers for the black-box tests of the ``export`` module.

Everything here is written from contracts/export.py and contracts/mesh.py
only.  The module is reached through its one public entry point,
``from sketch2piece.export import export`` (fixture ``export``).

pytest runs with ``--import-mode=importlib``, so test files cannot import each
other; the helpers are handed out through the session fixture ``kit``.

What is in here
    * meshes built by hand: one triangle, a tetrahedron, a cube with one
      colour per side, a ball, a very large ball
    * our own readers for the four file types (GLB, STL, PLY, OBJ), written
      with ``struct`` / ``json`` from the public format descriptions
    * ``check_*`` functions: one per rule E1-E6, plus ``check_everything``
    * tiny reference writers, used only to prove that the readers and checks
      accept a correct file and reject a broken one
"""

from __future__ import annotations

import html
import html.parser
import itertools
import json
import os
import re
import struct
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from contracts.export import PREVIEW_KEY, VIEWER_KEY, ExportFormat, ExportOptions, ExportResult
from contracts.mesh import Mesh

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
MAGENTA = (255, 0, 255)
YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)

GLB_JSON_CHUNK = 0x4E4F534A
GLB_BIN_CHUNK = 0x004E4942


# --------------------------------------------------------------------------
# Meshes built by hand
# --------------------------------------------------------------------------
def triangle() -> Mesh:
    """The smallest possible mesh: one triangle in the X-Y plane, facing +Z."""
    return Mesh(
        vertices=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        faces=[[0, 1, 2]],
        colors=[RED, GREEN, BLUE],
    )


def tetrahedron(scale: float = 10.0, colors=None) -> Mesh:
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32) * scale
    f = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    if colors is None:
        colors = [(128, 128, 128), (255, 255, 255), (0, 0, 0), (255, 0, 0)]
    return Mesh(vertices=v, faces=f, colors=colors)


CUBE_SIDES = {
    "front": ((0, 0, 1), RED),
    "back": ((0, 0, -1), BLUE),
    "right": ((1, 0, 0), GREEN),
    "left": ((-1, 0, 0), MAGENTA),
    "top": ((0, 1, 0), YELLOW),
    "bottom": ((0, -1, 0), CYAN),
}


def cube(size: float = 20.0) -> Mesh:
    """A cube centred on the origin; each side has its own four corner points
    and its own colour: front (+Z) red, back blue, right (+X) green, left
    magenta, top yellow, bottom cyan."""
    h = size / 2.0
    corners = {
        "front": [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)],
        "back": [(h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h)],
        "right": [(h, -h, h), (h, -h, -h), (h, h, -h), (h, h, h)],
        "left": [(-h, -h, -h), (-h, -h, h), (-h, h, h), (-h, h, -h)],
        "top": [(-h, h, h), (h, h, h), (h, h, -h), (-h, h, -h)],
        "bottom": [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)],
    }
    vertices, faces, colors = [], [], []
    for side, (_, colour) in CUBE_SIDES.items():
        first = len(vertices)
        vertices += corners[side]
        colors += [colour] * 4
        faces += [(first, first + 1, first + 2), (first, first + 2, first + 3)]
    return Mesh(vertices=vertices, faces=faces, colors=colors)


def ball(n_lat: int = 12, n_lon: int = 16, radius: float = 15.0, center=(0.0, 20.0, 0.0), color=None) -> Mesh:
    """A closed ball (poles on the Y axis), triangles counter-clockwise seen
    from outside.  ``2 * n_lon * (n_lat - 1)`` triangles.  ``color`` None
    gives a smooth colour gradient over the surface."""
    theta = np.pi * np.arange(1, n_lat) / n_lat
    phi = 2.0 * np.pi * np.arange(n_lon) / n_lon
    ring = np.stack(
        [
            np.sin(theta)[:, None] * np.cos(phi)[None, :],
            np.cos(theta)[:, None] * np.ones((1, n_lon)),
            np.sin(theta)[:, None] * np.sin(phi)[None, :],
        ],
        axis=-1,
    ).reshape(-1, 3)
    unit = np.concatenate([[[0.0, 1.0, 0.0]], ring, [[0.0, -1.0, 0.0]]])
    vertices = (unit * radius + np.asarray(center, dtype=np.float64)).astype(np.float32)
    j = np.arange(n_lon)
    jn = (j + 1) % n_lon
    rows = np.arange(n_lat - 2)
    a = 1 + rows[:, None] * n_lon + j[None, :]
    b = 1 + rows[:, None] * n_lon + jn[None, :]
    c, d = b + n_lon, a + n_lon
    last = 1 + (n_lat - 2) * n_lon
    bottom = vertices.shape[0] - 1
    faces = np.concatenate(
        [
            np.stack([np.zeros(n_lon, dtype=np.int64), 1 + jn, 1 + j], axis=-1),
            np.stack([a, b, c], axis=-1).reshape(-1, 3),
            np.stack([a, c, d], axis=-1).reshape(-1, 3),
            np.stack([np.full(n_lon, bottom), last + j, last + jn], axis=-1),
        ]
    )
    if color is None:
        colors = np.clip((unit + 1.0) * 127.5, 0, 255).astype(np.uint8)
    else:
        colors = np.tile(np.asarray(color, dtype=np.uint8), (vertices.shape[0], 1))
    return Mesh(vertices=vertices, faces=faces, colors=colors)


def big_ball() -> Mesh:
    """About 300 000 triangles and 150 000 points (rule E9's "large" mesh)."""
    return ball(n_lat=388, n_lon=388, radius=20.0, center=(0.0, 20.0, 0.0))


# --------------------------------------------------------------------------
# Small maths
# --------------------------------------------------------------------------
def srgb_to_linear(srgb_0_1) -> np.ndarray:
    """The sRGB transfer function (IEC 61966-2-1), values in 0..1."""
    c = np.asarray(srgb_0_1, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_z_up(vertices) -> np.ndarray:
    """The contract's axis change for STL and PLY: file (x, y, z) = mesh (x, -z, y)."""
    v = np.asarray(vertices, dtype=np.float32)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1) + np.float32(0.0)


def signed_volume(vertices, faces) -> float:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def canonical_faces(faces) -> np.ndarray:
    """Triangles as index triples, each turned so its smallest index comes
    first (the winding is kept), then sorted: equal for two files that list
    the same triangles in any order."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    k = f.argmin(axis=1)
    rows = np.arange(f.shape[0])
    turned = np.stack([f[rows, k], f[rows, (k + 1) % 3], f[rows, (k + 2) % 3]], axis=1)
    order = np.lexsort((turned[:, 2], turned[:, 1], turned[:, 0]))
    return turned[order]


def canonical_soup(triangles) -> list:
    """Triangles given by corner POSITIONS (M, 3, 3), each turned to its
    smallest rotation, then sorted."""
    t = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3) + 0.0
    out = []
    for tri in t.tolist():
        a, b, c = (tuple(p) for p in tri)
        out.append(min((a, b, c), (b, c, a), (c, a, b)))
    out.sort()
    return out


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------
def read_glb(path):
    data = Path(path).read_bytes()
    assert len(data) >= 20, "GLB: the file is too short to hold a header and a chunk"
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    chunks = []
    offset = 12
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunks.append((kind, size, data[offset + 8 : offset + 8 + size]))
        offset += 8 + size
    return types.SimpleNamespace(data=data, magic=magic, version=version, length=length, chunks=chunks, end=offset)


def _no_constants(name):
    raise AssertionError(f"GLB: the JSON contains {name}, which is not valid JSON")


_COMPONENT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def glb_accessor(doc: dict, binary: bytes, index: int):
    """Follow accessor -> bufferView -> binary chunk.  Returns (accessor, array
    of shape (count, components))."""
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    assert view.get("buffer", 0) == 0, "GLB: data must live in the file's own binary chunk (buffer 0)"
    code = _COMPONENT[accessor["componentType"]]
    width = _WIDTH[accessor["type"]]
    count = int(accessor["count"])
    dtype = np.dtype("<" + code)
    element = dtype.itemsize * width
    stride = int(view.get("byteStride") or element)
    view_start = int(view.get("byteOffset", 0))
    start = view_start + int(accessor.get("byteOffset", 0))
    assert start % dtype.itemsize == 0, "GLB: accessor data is not aligned to its component size"
    needed = (count - 1) * stride + element if count else 0
    assert int(accessor.get("byteOffset", 0)) + needed <= int(view["byteLength"]), "GLB: accessor runs past its bufferView"
    assert view_start + int(view["byteLength"]) <= len(binary), "GLB: bufferView runs past the binary chunk"
    array = np.ndarray(shape=(count, width), dtype=dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize))
    return accessor, np.array(array)


def read_stl(path):
    data = Path(path).read_bytes()
    assert len(data) >= 84, "STL: the file is shorter than a binary STL header"
    (count,) = struct.unpack_from("<I", data, 80)
    record = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    assert record.itemsize == 50
    available = (len(data) - 84) // 50
    body = np.frombuffer(data, dtype=record, count=min(count, available), offset=84)
    return types.SimpleNamespace(size=len(data), header=data[:80], count=count, normals=body["normal"], corners=body["corners"])


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path):
    data = Path(path).read_bytes()
    marker = data.find(b"end_header")
    assert marker >= 0, "PLY: no end_header line"
    newline = data.find(b"\n", marker)
    assert newline >= 0, "PLY: end_header line is not finished"
    header = data[: newline + 1].decode("ascii")
    lines = [line.strip() for line in header.splitlines()]
    assert lines[0] == "ply", "PLY: the file must start with the line 'ply'"
    fmt, elements = None, []
    for line in lines[1:]:
        words = line.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "format":
            fmt = words[1:]
        elif words[0] == "element":
            elements.append({"name": words[1], "count": int(words[2]), "scalars": [], "lists": [], "order": []})
        elif words[0] == "property":
            assert elements, "PLY: property before any element"
            if words[1] == "list":
                elements[-1]["lists"].append((words[4], words[2], words[3]))
                elements[-1]["order"].append("list")
            else:
                elements[-1]["scalars"].append((words[2], words[1]))
                elements[-1]["order"].append("scalar")
    body = data[newline + 1 :]
    return types.SimpleNamespace(format=fmt, elements=elements, body=body, size=len(data), header=header)


def ply_tables(ply) -> dict:
    """The binary part of a PLY as one record array per element (faces are
    read as triangles: a count followed by three indices)."""
    offset, tables = 0, {}
    for element in ply.elements:
        if element["lists"]:
            _, count_type, index_type = element["lists"][0]
            record = np.dtype([("n", "<" + _PLY_TYPES[count_type]), ("index", "<" + _PLY_TYPES[index_type], (3,))])
        else:
            record = np.dtype([(name, "<" + _PLY_TYPES[kind]) for name, kind in element["scalars"]])
        size = record.itemsize * element["count"]
        assert offset + size <= len(ply.body), f"E3: the file is too short for element {element['name']}"
        tables[element["name"]] = np.frombuffer(ply.body, dtype=record, count=element["count"], offset=offset)
        offset += size
    assert offset == len(ply.body), f"E3: {len(ply.body) - offset} bytes left over after the declared data"
    return tables


def read_obj(path):
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    v_lines, f_lines = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            v_lines.append(line.split()[1:])
        elif line.startswith("f "):
            f_lines.append(line.split()[1:])
    return v_lines, f_lines


def read_png(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "PNG: wrong file signature"
    with Image.open(path) as picture:
        picture.load()
        return picture.format, picture.size, np.asarray(picture.convert("RGB"))


# --------------------------------------------------------------------------
# Checks, one per rule
# --------------------------------------------------------------------------
def check_glb(path, mesh: Mesh, normals: str = "unit"):
    """E1.  ``normals``: 'unit' (every normal has length 1), 'finite' (meshes
    with zero-area triangles, where a direction cannot be computed) or 'any'."""
    n, m = mesh.vertex_count, mesh.face_count
    glb = read_glb(path)
    assert glb.magic == b"glTF", "E1: the file must start with the bytes 'glTF'"
    assert glb.version == 2, f"E1: container version must be 2, got {glb.version}"
    assert glb.length == len(glb.data), f"E1: header says {glb.length} bytes, the file has {len(glb.data)}"
    assert len(glb.chunks) >= 2, "E1: a JSON chunk and a BIN chunk are needed"
    (kind0, size0, json_bytes), (kind1, size1, binary) = glb.chunks[0], glb.chunks[1]
    assert kind0 == GLB_JSON_CHUNK, "E1: the first chunk must be JSON"
    assert kind1 == GLB_BIN_CHUNK, "E1: the second chunk must be BIN"
    assert size0 % 4 == 0 and size1 % 4 == 0, "E1: chunk lengths must be multiples of 4"
    assert len(json_bytes) == size0 and len(binary) == size1, "E1: a chunk is cut short"
    assert glb.end == len(glb.data), "E1: the chunks do not add up to the file size"

    doc = json.loads(json_bytes.decode("utf-8"), parse_constant=_no_constants)
    assert isinstance(doc, dict), "E1: the JSON chunk must hold an object"
    assert (doc.get("asset") or {}).get("version") == "2.0", "E1: asset.version must be '2.0'"
    for section in ("meshes", "accessors", "bufferViews", "buffers"):
        assert doc.get(section), f"E1: the JSON has no '{section}'"
    assert len(doc["meshes"]) == 1, "E1: exactly one mesh"
    primitives = doc["meshes"][0]["primitives"]
    assert len(primitives) == 1, "E1: exactly one primitive"
    primitive = primitives[0]
    assert primitive.get("mode", 4) == 4, "E1: the primitive must be triangles (mode 4)"
    attributes = primitive["attributes"]
    for name in ("POSITION", "NORMAL", "COLOR_0"):
        assert name in attributes, f"E1: attribute {name} is missing"
    assert "indices" in primitive, "E1: the primitive has no index accessor"
    assert "uri" not in doc["buffers"][0], "E1: a GLB keeps its data in the BIN chunk, not in another file"
    assert int(doc["buffers"][0]["byteLength"]) <= len(binary), "E1: buffer is longer than the BIN chunk"

    accessor, positions = glb_accessor(doc, binary, attributes["POSITION"])
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3", "E1: POSITION must be float vec3"
    assert accessor["count"] == n, f"E1: POSITION count {accessor['count']}, expected {n}"
    assert np.array_equal(positions, mesh.vertices), "E1: positions must be the mesh vertices unchanged"
    lo, hi = mesh.bounds
    assert "min" in accessor and "max" in accessor, "E1: POSITION needs min and max"
    assert len(accessor["min"]) == 3 and len(accessor["max"]) == 3, "E1: POSITION min and max need three numbers each"
    for got, want in zip(list(accessor["min"]) + list(accessor["max"]), lo + hi):
        assert abs(got - want) <= 1e-5 * max(1.0, abs(want)), f"E1: POSITION min/max {got} should be {want}"

    accessor, normal = glb_accessor(doc, binary, attributes["NORMAL"])
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3", "E1: NORMAL must be float vec3"
    assert accessor["count"] == n, f"E1: NORMAL count {accessor['count']}, expected {n}"
    if normals != "any":
        assert np.isfinite(normal).all(), "E1: a normal is NaN or infinite"
    if normals == "unit":
        length = np.linalg.norm(normal.astype(np.float64), axis=1)
        assert np.allclose(length, 1.0, atol=1e-3), "E1: normals must have length 1"

    accessor, colour = glb_accessor(doc, binary, attributes["COLOR_0"])
    assert accessor["count"] == n, f"E1: COLOR_0 count {accessor['count']}, expected {n}"
    assert accessor["type"] in ("VEC3", "VEC4"), "E1: COLOR_0 must be vec3 or vec4"
    if accessor["componentType"] == 5126:
        colour = colour.astype(np.float64)
    else:
        assert accessor["componentType"] in (5121, 5123), "E1: COLOR_0 must be float or unsigned normalised"
        assert accessor.get("normalized") is True, "E1: integer colours must be marked normalized"
        colour = colour.astype(np.float64) / (255.0 if accessor["componentType"] == 5121 else 65535.0)
    expected = srgb_to_linear(mesh.colors.astype(np.float64) / 255.0)
    worst = float(np.abs(colour[:, :3] - expected).max())
    assert worst <= 0.02, f"E1: colours must be stored in linear light (largest difference {worst:.3f})"
    if colour.shape[1] == 4:
        assert np.allclose(colour[:, 3], 1.0, atol=0.01), "E1: the model is opaque, alpha must be 1"

    accessor, index = glb_accessor(doc, binary, primitive["indices"])
    assert accessor["type"] == "SCALAR" and accessor["componentType"] in (5121, 5123, 5125), "E1: bad index accessor"
    assert accessor["count"] == 3 * m, f"E1: index count {accessor['count']}, expected {3 * m}"
    assert int(index.max()) < n
    assert np.array_equal(canonical_faces(index.reshape(-1, 3)), canonical_faces(mesh.faces)), (
        "E1: the indices must describe the mesh's triangles"
    )
    return doc, normal


def glb_scene_meshes(doc: dict) -> list:
    """Mesh numbers reachable from the file's scene (what a viewer shows)."""
    scenes = doc.get("scenes") or []
    if not scenes:
        return []
    scene = scenes[doc.get("scene", 0)]
    nodes = doc.get("nodes") or []
    seen, todo, found = set(), list(scene.get("nodes", [])), []
    while todo:
        number = todo.pop()
        if number in seen:
            continue
        seen.add(number)
        node = nodes[number]
        if "mesh" in node:
            found.append(node["mesh"])
        todo.extend(node.get("children", []))
    return found


def check_stl(path, mesh: Mesh, directions: bool = True):
    """E2."""
    m = mesh.face_count
    stl = read_stl(path)
    assert stl.size == 84 + 50 * m, f"E2: file is {stl.size} bytes, expected 84 + 50 * {m} = {84 + 50 * m}"
    assert stl.count == m, f"E2: triangle count at byte 80 is {stl.count}, expected {m}"
    expected = to_z_up(mesh.vertices)[mesh.faces]
    got = stl.corners + np.float32(0.0)
    if not np.array_equal(got, expected):
        assert canonical_soup(got) == canonical_soup(expected), (
            "E2: the triangles must be the mesh's, with file (x, y, z) = mesh (x, -z, y)"
        )
    assert np.isfinite(stl.normals).all(), "E2: a facet normal is NaN or infinite"
    if directions and np.array_equal(got, expected):
        a, b, c = (expected[:, k].astype(np.float64) for k in range(3))
        true_normal = np.cross(b - a, c - a)
        stored = stl.normals.astype(np.float64)
        given = (np.linalg.norm(stored, axis=1) > 0) & (np.linalg.norm(true_normal, axis=1) > 0)
        agreement = np.einsum("ij,ij->i", stored[given], true_normal[given])
        assert (agreement > 0).all(), "E2: a stored facet normal points the wrong way"
    return stl


def check_ply(path, mesh: Mesh):
    """E3."""
    n, m = mesh.vertex_count, mesh.face_count
    ply = read_ply(path)
    assert ply.format == ["binary_little_endian", "1.0"], f"E3: format line is {ply.format}"
    by_name = {element["name"]: element for element in ply.elements}
    assert "vertex" in by_name and "face" in by_name, "E3: the header needs 'element vertex' and 'element face'"
    assert by_name["vertex"]["count"] == n, f"E3: element vertex {by_name['vertex']['count']}, expected {n}"
    assert by_name["face"]["count"] == m, f"E3: element face {by_name['face']['count']}, expected {m}"
    declared = dict(by_name["vertex"]["scalars"])
    for axis in ("x", "y", "z"):
        assert _PLY_TYPES.get(declared.get(axis)) == "f4", f"E3: property float {axis} is missing"
    for channel in ("red", "green", "blue"):
        assert _PLY_TYPES.get(declared.get(channel)) == "u1", f"E3: property uchar {channel} is missing"
    assert not by_name["vertex"]["lists"], "E3: unexpected list property on vertices"
    assert len(by_name["face"]["lists"]) == 1 and not by_name["face"]["scalars"], (
        "E3: faces must be one list property of vertex indices"
    )

    tables = ply_tables(ply)
    vertex, face = tables["vertex"], tables["face"]
    positions = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1) + np.float32(0.0)
    assert np.array_equal(positions, to_z_up(mesh.vertices)), "E3: vertices must be Z-up: file (x, y, z) = mesh (x, -z, y)"
    colours = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1)
    assert np.array_equal(colours, mesh.colors), "E3: red/green/blue must be the mesh colours"
    assert (face["n"] == 3).all(), "E3: every face must be a triangle"
    assert np.array_equal(canonical_faces(face["index"]), canonical_faces(mesh.faces)), "E3: faces must be the mesh's triangles"
    return ply


def check_obj(path, mesh: Mesh):
    """E4."""
    n, m = mesh.vertex_count, mesh.face_count
    v_lines, f_lines = read_obj(path)
    assert len(v_lines) == n, f"E4: {len(v_lines)} lines start with 'v ', expected {n}"
    assert len(f_lines) == m, f"E4: {len(f_lines)} lines start with 'f ', expected {m}"
    assert all(len(words) == 6 for words in v_lines), "E4: every vertex line must be 'v x y z r g b'"
    numbers = np.array(v_lines, dtype=np.float64)
    assert np.isfinite(numbers).all()
    assert np.allclose(numbers[:, :3], mesh.vertices.astype(np.float64), rtol=1e-4, atol=1e-3), (
        "E4: positions must be the mesh vertices (Y-up, unchanged)"
    )
    colour = numbers[:, 3:]
    assert colour.min() >= 0.0 and colour.max() <= 1.0, "E4: colours must be decimals between 0 and 1"
    srgb = mesh.colors.astype(np.float64) / 255.0
    # the contract says "0-1 decimals" without naming sRGB or linear: accept either
    assert np.allclose(colour, srgb, atol=0.01) or np.allclose(colour, srgb_to_linear(srgb), atol=0.01), (
        "E4: colours must be the mesh colours as 0-1 decimals"
    )
    assert all(len(words) == 3 for words in f_lines), "E4: every face line must name three corners"
    index = np.array([[int(word.split("/")[0]) for word in words] for words in f_lines], dtype=np.int64)
    assert index.min() >= 1 and index.max() <= n, "E4: face indices are 1-based and must be in range"
    assert np.array_equal(canonical_faces(index - 1), canonical_faces(mesh.faces)), "E4: faces must be the mesh's triangles"
    return numbers, index


def check_preview(path, preview_size: int) -> np.ndarray:
    """E5: a PNG of exactly 2 * preview_size squared.  Returns the pixels (RGB)."""
    fmt, size, pixels = read_png(path)
    assert fmt == "PNG"
    assert size == (2 * preview_size, 2 * preview_size), f"E5: picture is {size}, expected {2 * preview_size} square"
    return pixels


def background_of(pixels: np.ndarray) -> np.ndarray:
    """The most common colour of the picture."""
    packed = pixels[..., 0].astype(np.int64) << 16 | pixels[..., 1].astype(np.int64) << 8 | pixels[..., 2]
    values, counts = np.unique(packed, return_counts=True)
    top = int(values[counts.argmax()])
    return np.array([top >> 16 & 255, top >> 8 & 255, top & 255], dtype=np.int64)


def quarters(pixels: np.ndarray) -> dict:
    """The four views by the contract's layout."""
    s = pixels.shape[0] // 2
    return {
        "front": pixels[:s, :s],
        "right": pixels[:s, s:],
        "back": pixels[s:, :s],
        "three_quarter": pixels[s:, s:],
    }


def drawn(view: np.ndarray, background: np.ndarray, threshold: int = 40) -> np.ndarray:
    """Mask of pixels that clearly differ from the background."""
    return np.abs(view.astype(np.int64) - background).max(axis=2) > threshold


def hue_mask(view: np.ndarray, colour) -> np.ndarray:
    """Pixels that have the hue of one of the six cube colours, whatever the
    shading made of their brightness."""
    v = view.astype(np.int64)
    on = [v[..., k] for k in range(3) if colour[k] == 255]
    off = [v[..., k] for k in range(3) if colour[k] == 0]
    low_on = np.minimum.reduce(on)
    high_on = np.maximum.reduce(on)
    high_off = np.maximum.reduce(off)
    mask = (low_on >= 30) & (low_on >= 2 * high_off + 15)
    if len(on) == 2:  # two channels on: they must be about equally strong
        mask &= high_on <= low_on * 1.3 + 10
    return mask


_SCRIPT_SRC = re.compile(r"<script\b[^>]*\bsrc\s*=", re.IGNORECASE)
_LINK_HREF = re.compile(r"<link\b[^>]*\bhref\s*=\s*[\"']?(?!data:)", re.IGNORECASE)


def check_viewer(path) -> str:
    """E6, the parts that can be checked without a browser.  Returns the text."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8", errors="replace")
    low = text.lower()
    assert "http://" not in low and "https://" not in low, "E6: the page must not contain any http(s):// address"
    assert "webgl" in low, "E6: the page must draw with WebGL"
    assert "<script" in low and "canvas" in low, "E6: a WebGL page needs a script and a canvas"
    assert not _SCRIPT_SRC.search(text), "E6: self-contained means no <script src=...>"
    assert not _LINK_HREF.search(text), "E6: self-contained means no <link href=...> to another file"
    return text


class _Page(html.parser.HTMLParser):
    """Records a page's elements (tag name + attribute names), the text
    outside scripts and the text of the scripts."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements: list = []
        self.text: list = []
        self.script: list = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, tuple(sorted(name for name, _ in attrs))))
        self._in_script = tag == "script"

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        (self.script if self._in_script else self.text).append(data)


def parse_page(text: str):
    """namespace(elements, text, script) for an HTML page given as text."""
    page = _Page()
    page.feed(text)
    page.close()
    return types.SimpleNamespace(elements=page.elements, text="".join(page.text), script="".join(page.script))


_JS_ESCAPE = re.compile(r"\\(u\{[0-9a-fA-F]{1,6}\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", re.DOTALL)
_JS_SIMPLE = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "v": "\v", "0": "\x00"}


def js_unescape(script_text: str) -> str:
    """Script text with the backslash escapes of text constants turned back
    into the characters they stand for (unicode escapes, hex escapes, escaped
    slashes, quotes and backslashes)."""

    def one(match):
        body = match.group(1)
        if body[0] == "u":
            return chr(int(body[1:].strip("{}"), 16))
        if body[0] == "x" and len(body) == 3:
            return chr(int(body[1:], 16))
        return _JS_SIMPLE.get(body, body)

    out = _JS_ESCAPE.sub(one, script_text)
    return out.encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # join surrogate pairs


def title_is_shown(page_text: str, title: str) -> bool:
    """True when the title's own characters reach the reader: as (escaped)
    page text, or as a text constant in the page's script."""
    page = parse_page(page_text)
    in_script = js_unescape(page.script)
    return title in page.text or title in in_script or title in html.unescape(in_script)


def expected_keys(options: ExportOptions) -> set:
    keys = {fmt.value for fmt in options.formats}
    if options.preview:
        keys.add(PREVIEW_KEY)
    if options.viewer:
        keys.add(VIEWER_KEY)
    return keys


def expected_name(key: str, options: ExportOptions) -> str:
    if key == PREVIEW_KEY:
        return "preview.png"
    if key == VIEWER_KEY:
        return "viewer.html"
    return f"{options.basename}.{key}"


def check_result(result, out_dir, options: ExportOptions | None = None) -> None:
    """The ExportResult itself: keys, absolute paths inside out_dir, files exist."""
    options = ExportOptions() if options is None else options
    assert isinstance(result, ExportResult), f"export must return an ExportResult, got {type(result).__name__}"
    assert isinstance(result.warnings, tuple) and all(isinstance(w, str) for w in result.warnings)
    folder = Path(result.out_dir)
    assert folder.is_absolute(), "ExportResult.out_dir must be absolute"
    assert folder.is_dir()
    assert os.path.samefile(folder, os.fspath(out_dir)), "ExportResult.out_dir must be the folder that was asked for"
    assert set(result.files) == expected_keys(options), (
        f"files has keys {sorted(result.files)}, asked for {sorted(expected_keys(options))}"
    )
    for key, path in result.files.items():
        path = Path(path)
        assert path.is_absolute(), f"files[{key!r}] must be an absolute path"
        assert path.is_file(), f"files[{key!r}] = {path} does not exist"
        assert path.stat().st_size > 0, f"files[{key!r}] is empty"
        assert os.path.samefile(path.parent, folder), f"files[{key!r}] is not inside out_dir"
        assert path.name == expected_name(key, options), f"files[{key!r}] is called {path.name}"


def check_everything(result, mesh: Mesh, out_dir, options: ExportOptions | None = None, normals: str = "unit", directions: bool = True) -> None:
    """Result + every file that was asked for (E1-E6, structural)."""
    options = ExportOptions() if options is None else options
    check_result(result, out_dir, options)
    files = result.files
    if "glb" in files:
        check_glb(files["glb"], mesh, normals=normals)
    if "stl" in files:
        check_stl(files["stl"], mesh, directions=directions)
    if "ply" in files:
        check_ply(files["ply"], mesh)
    if "obj" in files:
        check_obj(files["obj"], mesh)
    if PREVIEW_KEY in files:
        check_preview(files[PREVIEW_KEY], options.preview_size)
    if VIEWER_KEY in files:
        check_viewer(files[VIEWER_KEY])


def folder_listing(folder) -> dict:
    """relative path -> file bytes, for every file below ``folder``."""
    folder = Path(folder)
    return {
        str(path.relative_to(folder)).replace(os.sep, "/"): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


# --------------------------------------------------------------------------
# Reference writers - only to prove the readers and checks above
# --------------------------------------------------------------------------
def reference_glb(mesh: Mesh) -> bytes:
    n, m = mesh.vertex_count, mesh.face_count
    position = mesh.vertices.astype("<f4").tobytes()
    normal = np.tile(np.array([0.0, 0.0, 1.0], dtype="<f4"), (n, 1)).tobytes()
    colour = srgb_to_linear(mesh.colors / 255.0).astype("<f4").tobytes()
    index = mesh.faces.astype("<u4").tobytes()
    binary = position + normal + colour + index
    lo, hi = mesh.bounds
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 12 * n},
            {"buffer": 0, "byteOffset": 12 * n, "byteLength": 12 * n},
            {"buffer": 0, "byteOffset": 24 * n, "byteLength": 12 * n},
            {"buffer": 0, "byteOffset": 36 * n, "byteLength": 12 * m},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": list(lo), "max": list(hi)},
            {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": 3, "componentType": 5125, "count": 3 * m, "type": "SCALAR"},
        ],
    }
    text = json.dumps(doc).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<II", len(text), GLB_JSON_CHUNK) + text
        + struct.pack("<II", len(binary), GLB_BIN_CHUNK) + binary
    )


def reference_stl(mesh: Mesh) -> bytes:
    corners = to_z_up(mesh.vertices)[mesh.faces]
    out = [b"reference".ljust(80, b" "), struct.pack("<I", mesh.face_count)]
    for tri in corners:
        out.append(struct.pack("<12fH", 0.0, 0.0, 0.0, *tri.reshape(-1).tolist(), 0))
    return b"".join(out)


def reference_ply(mesh: Mesh) -> bytes:
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment reference\n"
        f"element vertex {mesh.vertex_count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {mesh.face_count}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    body = []
    for position, colour in zip(to_z_up(mesh.vertices), mesh.colors):
        body.append(struct.pack("<3f3B", *position.tolist(), *colour.tolist()))
    for face in mesh.faces:
        body.append(struct.pack("<B3i", 3, *face.tolist()))
    return header + b"".join(body)


def reference_obj(mesh: Mesh) -> bytes:
    lines = ["# reference"]
    for position, colour in zip(mesh.vertices, mesh.colors):
        lines.append("v " + " ".join(f"{x:.6f}" for x in position.tolist()) + " " + " ".join(f"{c / 255:.4f}" for c in colour.tolist()))
    for face in mesh.faces:
        lines.append("f " + " ".join(str(i + 1) for i in face.tolist()))
    return ("\n".join(lines) + "\n").encode("ascii")


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def export():
    """The module under test: its one public entry point."""
    from sketch2piece.export import export as entry_point

    return entry_point


@pytest.fixture(scope="session")
def fresh_dir(tmp_path_factory):
    """``fresh_dir()`` -> a new, not yet existing folder path below pytest's
    temporary folder (for tests that cannot use ``tmp_path``, e.g. Hypothesis)."""
    root = tmp_path_factory.mktemp("export_runs")
    counter = itertools.count()

    def make(name: str = "run") -> Path:
        return root / f"{name}_{next(counter):05d}"

    return make


@pytest.fixture(scope="session")
def kit():
    """The helper functions of this file, as one namespace."""
    return types.SimpleNamespace(
        RED=RED, GREEN=GREEN, BLUE=BLUE, MAGENTA=MAGENTA, YELLOW=YELLOW, CYAN=CYAN,
        CUBE_SIDES=CUBE_SIDES,
        GLB_JSON_CHUNK=GLB_JSON_CHUNK,
        GLB_BIN_CHUNK=GLB_BIN_CHUNK,
        triangle=triangle,
        tetrahedron=tetrahedron,
        cube=cube,
        ball=ball,
        big_ball=big_ball,
        srgb_to_linear=srgb_to_linear,
        to_z_up=to_z_up,
        signed_volume=signed_volume,
        canonical_faces=canonical_faces,
        canonical_soup=canonical_soup,
        read_glb=read_glb,
        glb_accessor=glb_accessor,
        glb_scene_meshes=glb_scene_meshes,
        read_stl=read_stl,
        read_ply=read_ply,
        ply_tables=ply_tables,
        read_obj=read_obj,
        read_png=read_png,
        check_glb=check_glb,
        check_stl=check_stl,
        check_ply=check_ply,
        check_obj=check_obj,
        check_preview=check_preview,
        check_viewer=check_viewer,
        parse_page=parse_page,
        js_unescape=js_unescape,
        title_is_shown=title_is_shown,
        check_result=check_result,
        check_everything=check_everything,
        background_of=background_of,
        quarters=quarters,
        drawn=drawn,
        hue_mask=hue_mask,
        expected_keys=expected_keys,
        expected_name=expected_name,
        folder_listing=folder_listing,
        reference_glb=reference_glb,
        reference_stl=reference_stl,
        reference_ply=reference_ply,
        reference_obj=reference_obj,
    )
