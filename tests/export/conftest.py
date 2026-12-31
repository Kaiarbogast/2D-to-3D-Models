"""Shared helpers for the black-box tests of the ``export`` module.

Everything here is written from contracts/export.py and contracts/mesh.py
only.  The module is reached through its one public entry point,
``from sketch2piece.export import export`` (fixture ``export``).

pytest runs with ``--import-mode=importlib``, so test files cannot import each
other; the helpers are handed out through the session fixture ``kit``.

What is in here
    * meshes built by hand: one triangle, a tetrahedron, a cube with one
      colour per side (also with those colours in a texture), a ball, a very
      large ball
    * our own readers for the four file types (GLB, STL, PLY, OBJ), written
      with ``struct`` / ``json`` from the public format descriptions
    * ``check_*`` functions: one per rule E1-E6 and E10, plus ``check_everything``
    * tiny reference writers, used only to prove that the readers and checks
      accept a correct file and reject a broken one
"""

from __future__ import annotations

import html
import html.parser
import io
import itertools
import json
import math
import os
import re
import struct
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from contracts.export import (
    MTL_KEY,
    PREVIEW_KEY,
    SPRITES_KEY,
    SPRITES_META_KEY,
    TEXTURE_KEY,
    VIEWER_KEY,
    ExportFormat,
    ExportOptions,
    ExportResult,
)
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
# Textured meshes (revision 2)
# --------------------------------------------------------------------------
SIDE_ORDER = list(CUBE_SIDES)  # front, back, right, left, top, bottom


def side_texture() -> np.ndarray:
    """A picture 96 wide and 64 high made of six 32 x 32 blocks, one per cube
    side: top row front, back, right; bottom row left, top, bottom."""
    picture = np.zeros((64, 96, 3), dtype=np.uint8)
    for k, side in enumerate(SIDE_ORDER):
        row, col = divmod(k, 3)
        picture[32 * row : 32 * row + 32, 32 * col : 32 * col + 32] = CUBE_SIDES[side][1]
    return picture


def _side_uvs(k: int) -> list:
    """UVs for the four corners of side ``k``, well inside its colour block."""
    row, col = divmod(k, 3)
    u0, u1 = (32 * col + 8) / 96.0, (32 * col + 24) / 96.0
    v0, v1 = (32 * row + 8) / 64.0, (32 * row + 24) / 64.0
    return [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]


def textured_cube(size: float = 20.0, welded: bool = False) -> Mesh:
    """The cube of :func:`cube`, but its six side colours live in a TEXTURE
    and every point is mid-grey - so any side colour seen in a file or picture
    came from the texture.  ``welded`` = only eight points, each shared by
    three sides, so the texture has a seam at every edge of the cube."""
    plain = cube(size)
    uvs = []
    for k in range(6):
        q = _side_uvs(k)
        uvs += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    vertices, faces = plain.vertices, plain.faces
    if welded:
        vertices, inverse = np.unique(plain.vertices, axis=0, return_inverse=True)
        faces = np.asarray(inverse).reshape(-1)[plain.faces]
    colors = np.full((len(vertices), 3), 128, dtype=np.uint8)
    return Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=uvs, texture=side_texture())


def with_texture(mesh: Mesh, height: int = 32, width: int = 48, seed: int = 0) -> Mesh:
    """Any mesh with a made-up texture: a patterned picture, and UVs taken
    from each corner's X and Y position (plus a per-triangle shift, so
    neighbouring triangles disagree and the texture has seams)."""
    rng = np.random.default_rng(seed)
    picture = rng.integers(0, 256, size=(height, width, 3)).astype(np.uint8)
    lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    unit = (mesh.vertices.astype(np.float64) - lo) / span
    uvs = unit[mesh.faces][:, :, :2] * 0.8
    uvs = uvs + rng.random((mesh.face_count, 1, 2)) * 0.2
    return Mesh(vertices=mesh.vertices, faces=mesh.faces, colors=mesh.colors, corner_uvs=np.clip(uvs, 0.0, 1.0), texture=picture)


def decode_png(data: bytes) -> tuple:
    """(mode, pixels as RGB) of PNG bytes."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG (wrong file signature)"
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        assert picture.format == "PNG"
        return picture.mode, np.asarray(picture.convert("RGB"))


# --------------------------------------------------------------------------
# Checks, one per rule
# --------------------------------------------------------------------------
def check_glb(path, mesh: Mesh, normals: str = "unit"):
    """E1, without or with a texture (``mesh.has_texture``).  ``normals``:
    'unit' (every normal has length 1), 'finite' (meshes with zero-area
    triangles, where a direction cannot be computed) or 'any'."""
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
    textured = mesh.has_texture
    for name in ("POSITION", "NORMAL", "TEXCOORD_0" if textured else "COLOR_0"):
        assert name in attributes, f"E1: attribute {name} is missing"
    assert "indices" in primitive, "E1: the primitive has no index accessor"
    for buffer in doc["buffers"]:
        assert "uri" not in buffer, "E1: a GLB keeps its data in the BIN chunk, not in another file"
    for image in doc.get("images") or []:
        assert "uri" not in image, "E1: a picture must be inside the file, never a separate file or a web address"
    assert int(doc["buffers"][0]["byteLength"]) <= len(binary), "E1: buffer is longer than the BIN chunk"

    accessor, positions = glb_accessor(doc, binary, attributes["POSITION"])
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3", "E1: POSITION must be float vec3"
    p = accessor["count"]
    if textured:
        assert p >= n, f"E1: with a texture POSITION has P >= N entries, got {p} for N = {n}"
    else:
        assert p == n, f"E1: POSITION count {p}, expected {n}"
        assert np.array_equal(positions, mesh.vertices), "E1: positions must be the mesh vertices unchanged"
    assert "min" in accessor and "max" in accessor, "E1: POSITION needs min and max"
    assert len(accessor["min"]) == 3 and len(accessor["max"]) == 3, "E1: POSITION min and max need three numbers each"
    lo, hi = positions.min(axis=0).tolist(), positions.max(axis=0).tolist()
    for got, want in zip(list(accessor["min"]) + list(accessor["max"]), lo + hi):
        assert abs(got - want) <= 1e-5 * max(1.0, abs(want)), f"E1: POSITION min/max {got} should be {want}"

    accessor, normal = glb_accessor(doc, binary, attributes["NORMAL"])
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3", "E1: NORMAL must be float vec3"
    assert accessor["count"] == p, f"E1: NORMAL count {accessor['count']}, expected {p}"
    if normals != "any":
        assert np.isfinite(normal).all(), "E1: a normal is NaN or infinite"
    if normals == "unit":
        length = np.linalg.norm(normal.astype(np.float64), axis=1)
        assert np.allclose(length, 1.0, atol=1e-3), "E1: normals must have length 1"

    accessor, index = glb_accessor(doc, binary, primitive["indices"])
    assert accessor["type"] == "SCALAR" and accessor["componentType"] in (5121, 5123, 5125), "E1: bad index accessor"
    assert accessor["count"] == 3 * m, f"E1: index count {accessor['count']}, expected {3 * m}"
    assert int(index.max()) < p
    index = index.astype(np.int64).reshape(-1, 3)

    if not textured:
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
        assert np.array_equal(canonical_faces(index), canonical_faces(mesh.faces)), (
            "E1: the indices must describe the mesh's triangles"
        )
        return doc, normal

    # ---- with a texture
    assert "COLOR_0" not in attributes, "E1: with a texture there is no COLOR_0 (it would be multiplied into the texture)"
    accessor, uv = glb_accessor(doc, binary, attributes["TEXCOORD_0"])
    assert accessor["type"] == "VEC2" and accessor["count"] == p, f"E1: TEXCOORD_0 must hold {p} vec2 values"
    if accessor["componentType"] == 5126:
        uv, slack = uv.astype(np.float64), 1e-6
    else:
        assert accessor["componentType"] in (5121, 5123) and accessor.get("normalized") is True, "E1: bad TEXCOORD_0 type"
        scale = 255.0 if accessor["componentType"] == 5121 else 65535.0
        uv, slack = uv.astype(np.float64) / scale, 0.51 / scale
    # Triangle i of the file is triangle i of the mesh.  The file may start a
    # triangle at another of its corners (same winding); positions and UVs
    # must then be turned together.
    mesh_faces = mesh.faces.astype(np.int64)
    wanted_uv = mesh.corner_uvs.astype(np.float64)
    turn = np.full(m, -1, dtype=np.int64)
    places = np.zeros(m, dtype=bool)
    for r in (2, 1, 0):
        cols = (np.arange(3) + r) % 3
        same_place = (positions[index] == mesh.vertices[mesh_faces[:, cols]]).all(axis=(1, 2))
        same_uv = (np.abs(uv[index] - wanted_uv[:, cols]) <= slack).all(axis=(1, 2))
        places |= same_place
        turn[same_place & same_uv] = r
    assert places.all(), "E1: triangle i of the file must be triangle i of the mesh, with the mesh's three positions"
    assert (turn >= 0).all(), (
        f"E1: the TEXCOORD_0 values of triangle i must be mesh.corner_uvs[i] (no flip); "
        f"{int((turn < 0).sum())} of {m} triangles have other values"
    )
    aligned = mesh_faces[np.arange(m)[:, None], (np.arange(3)[None, :] + turn[:, None]) % 3]
    # "Normals are those of the welded mesh": copies of one mesh point share its normal
    origin = np.full(p, -1, dtype=np.int64)
    origin[index.reshape(-1)] = aligned.reshape(-1)
    used = origin >= 0
    first = np.full(n, -1, dtype=np.int64)
    rows = np.nonzero(used)[0]
    first[origin[rows][::-1]] = rows[::-1]
    spread = float(np.abs(normal[rows].astype(np.float64) - normal[first[origin[rows]]].astype(np.float64)).max())
    if normals != "any":
        assert spread <= 1e-4, "E1: the copies of one mesh point must share one normal (smooth shading across texture seams)"

    assert "material" in primitive and doc.get("materials"), "E1: a textured mesh needs a material"
    material = doc["materials"][primitive["material"]]
    slot = (material.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
    assert slot is not None, "E1: the material must have a baseColorTexture"
    assert slot.get("texCoord", 0) == 0
    image = doc["images"][doc["textures"][slot["index"]]["source"]]
    assert image.get("mimeType") == "image/png", "E1: the texture must be stored as PNG (mimeType image/png)"
    assert "bufferView" in image, "E1: the texture must be stored inside the file (an image with a bufferView)"
    view = doc["bufferViews"][image["bufferView"]]
    start = int(view.get("byteOffset", 0))
    _, pixels = decode_png(bytes(binary[start : start + int(view["byteLength"])]))
    assert pixels.shape == mesh.texture.shape and np.array_equal(pixels, mesh.texture), (
        "E1: the embedded PNG must decode to exactly mesh.texture"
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


def read_obj_lines(path) -> dict:
    """The words of an OBJ file's lines, grouped by their first word."""
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    groups: dict = {"v": [], "vt": [], "f": [], "mtllib": [], "usemtl": []}
    for line in text.splitlines():
        words = line.split()
        if words and words[0] in groups and line.startswith(words[0] + " "):
            groups[words[0]].append(words[1:])
    return groups


def check_obj(path, mesh: Mesh):
    """E4, without or with a texture.  With one, the companion ``.mtl`` and
    ``_texture.png`` next to the OBJ are checked too."""
    path = Path(path)
    n, m = mesh.vertex_count, mesh.face_count
    lines = read_obj_lines(path)
    v_lines, f_lines = lines["v"], lines["f"]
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
    worst = float(np.abs(colour - mesh.colors.astype(np.float64) / 255.0).max())
    assert worst <= 0.002, f"E4: colours must be the mesh's colour numbers divided by 255 (off by {worst:.4f})"
    assert all(len(words) == 3 for words in f_lines), "E4: every face line must name three corners"

    if not mesh.has_texture:
        assert all(word.isdigit() for words in f_lines for word in words), "E4: without a texture the face lines are 'f a b c'"
        index = np.array(f_lines, dtype=np.int64)
        assert index.min() >= 1 and index.max() <= n, "E4: face indices are 1-based and must be in range"
        assert np.array_equal(canonical_faces(index - 1), canonical_faces(mesh.faces)), "E4: faces must be the mesh's triangles"
        return numbers, index

    # ---- with a texture
    pairs = [[word.split("/") for word in words] for words in f_lines]
    assert all(len(pair) == 2 and pair[0].isdigit() and pair[1].isdigit() for corner in pairs for pair in corner), (
        "E4: with a texture the face lines are 'f a/ta b/tb c/tc'"
    )
    both = np.array(pairs, dtype=np.int64)  # (M, 3, 2)
    index, uv_index = both[:, :, 0], both[:, :, 1]
    assert index.min() >= 1 and index.max() <= n, "E4: face indices are 1-based and must be in range"
    assert np.array_equal(canonical_faces(index - 1), canonical_faces(mesh.faces)), "E4: faces must be the mesh's triangles"
    vt = lines["vt"]
    assert vt, "E4: with a texture there are 'vt u v' lines"
    assert all(len(words) >= 2 for words in vt)
    vt = np.array([words[:2] for words in vt], dtype=np.float64)
    assert uv_index.min() >= 1 and uv_index.max() <= len(vt), "E4: a face names a 'vt' line that does not exist"
    wanted = np.concatenate([mesh.corner_uvs[..., :1], 1.0 - mesh.corner_uvs[..., 1:]], axis=-1).astype(np.float64)
    worst = _uv_mismatch(index - 1, vt[uv_index - 1], mesh.faces.astype(np.int64), wanted)
    assert worst <= 2e-4, f"E4: the 'vt' of a corner must be (u, 1 - v) of mesh.corner_uvs (off by {worst:.5f})"

    stem = path.name[: -len(".obj")]
    assert [stem + ".mtl"] in lines["mtllib"], f"E4: a line 'mtllib {stem}.mtl' is needed"
    assert lines["usemtl"] and all(len(words) == 1 for words in lines["usemtl"]), "E4: a 'usemtl <name>' line is needed"
    mtl_path, png_path = path.with_name(stem + ".mtl"), path.with_name(stem + "_texture.png")
    assert mtl_path.is_file(), f"E4: {mtl_path.name} must be written next to the OBJ"
    assert png_path.is_file(), f"E4: {png_path.name} must be written next to the OBJ"
    mtl = [line.split() for line in mtl_path.read_bytes().decode("utf-8", errors="replace").splitlines()]
    maps = [words[1:] for words in mtl if words and words[0] == "map_Kd"]
    assert maps and all(words and words[-1] == stem + "_texture.png" for words in maps), (
        f"E4: the .mtl needs a line 'map_Kd {stem}_texture.png'"
    )
    defined = {words[1] for words in mtl if len(words) == 2 and words[0] == "newmtl"}
    assert {words[0] for words in lines["usemtl"]} <= defined, "E4: the material the OBJ uses must be defined in the .mtl"
    _, pixels = decode_png(png_path.read_bytes())
    assert pixels.shape == mesh.texture.shape and np.array_equal(pixels, mesh.texture), (
        "E4: the texture PNG must decode to exactly mesh.texture"
    )
    return numbers, index


def _rotated(faces: np.ndarray, *others):
    """Each triangle turned so that its smallest corner number comes first
    (the winding is kept).  ``others`` - arrays with one row of three entries
    per triangle - are turned the same way and returned as well."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    cols = (f.argmin(axis=1)[:, None] + np.arange(3)[None, :]) % 3
    rows = np.arange(len(f))[:, None]
    if not others:
        return f[rows, cols]
    return (f[rows, cols],) + tuple(np.asarray(other)[rows, cols] for other in others)


def _uv_mismatch(file_faces, file_uv, mesh_faces, mesh_uv) -> float:
    """The largest difference between the UVs the file gives a corner and the
    UVs the mesh gives it.  The file may list the triangles in any order and
    start each at any corner; where the mesh has the same triangle more than
    once (with different UVs), the best pairing counts."""
    ff, fu = _rotated(file_faces, file_uv)
    mf, mu = _rotated(mesh_faces, mesh_uv)
    order_f, order_m = np.lexsort(ff.T[::-1]), np.lexsort(mf.T[::-1])
    ff, fu, mf, mu = ff[order_f], fu[order_f], mf[order_m], mu[order_m]
    assert np.array_equal(ff, mf), "E4: faces must be the mesh's triangles"
    off = np.abs(fu - mu).reshape(len(ff), -1).max(axis=1)
    again = np.zeros(len(ff), dtype=bool)
    again[1:] = (ff[1:] == ff[:-1]).all(axis=1)
    again[:-1] |= again[1:]
    worst = float(off[~again].max()) if (~again).any() else 0.0
    rows = np.nonzero(again)[0]
    start = 0
    while start < len(rows):  # runs of one triangle listed several times
        stop = start + 1
        while stop < len(rows) and rows[stop] == rows[stop - 1] + 1 and (ff[rows[stop]] == ff[rows[start]]).all():
            stop += 1
        run = rows[start:stop]
        cost = np.abs(fu[run][:, None] - mu[run][None, :]).reshape(len(run), len(run), -1).max(axis=2)
        if len(run) <= 6:
            best = min(max(cost[i, j] for i, j in enumerate(order)) for order in itertools.permutations(range(len(run))))
        else:  # many copies: pair each file triangle with the nearest copy still free
            free, best = list(range(len(run))), 0.0
            for i in range(len(run)):
                j = min(free, key=lambda c: cost[i, c])
                free.remove(j)
                best = max(best, cost[i, j])
        worst = max(worst, float(best))
        start = stop
    return worst


# --------------------------------------------------------------------------
# E10: the sprite sheet
# --------------------------------------------------------------------------
SPRITE_META_KEYS = {
    "image", "frames", "columns", "rows", "frame_width", "frame_height", "step_deg", "tilt_deg", "anchor", "mm_per_pixel",
}


def sprite_layout(frames: int) -> tuple[int, int]:
    """(columns, rows) = (ceil(sqrt(F)), ceil(F / columns))."""
    columns = math.isqrt(frames)
    if columns * columns < frames:
        columns += 1
    return columns, -(-frames // columns)


def sprite_axes(k: int, frames: int, tilt_deg: float):
    """The camera of frame ``k`` as three unit vectors (right, up, toward the
    camera).  It has walked ``k * 360 / F`` degrees round the vertical axis,
    starting on the +Z side and setting off toward +X, and looks down by
    ``tilt_deg``."""
    a, t = math.radians(k * 360.0 / frames), math.radians(tilt_deg)
    right = np.array([math.cos(a), 0.0, -math.sin(a)])
    up = np.array([-math.sin(a) * math.sin(t), math.cos(t), -math.cos(a) * math.sin(t)])
    toward = np.array([math.sin(a) * math.cos(t), math.sin(t), math.cos(a) * math.cos(t)])
    return right, up, toward


def sprite_projection(vertices, k: int, frames: int, tilt_deg: float, anchor, mm_per_pixel: float) -> np.ndarray:
    """Where the points land in frame ``k``: (x from the frame's left edge,
    y from its top edge) in pixels.  Every frame uses the same scale, and the
    ground point under the axis (0, 0, 0) lands on the anchor."""
    right, up, _ = sprite_axes(k, frames, tilt_deg)
    v = np.asarray(vertices, dtype=np.float64)
    return np.stack([anchor[0] + (v @ right) / mm_per_pixel, anchor[1] - (v @ up) / mm_per_pixel], axis=1)


def _largest_inradius(xy: np.ndarray, faces) -> float:
    """Radius of the biggest circle that fits inside one projected triangle
    that FACES the camera (0.0 when none does).  ``xy`` is in pixels with y
    downward, so a triangle whose outside faces the camera has its corners in
    clockwise order on the picture."""
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = xy[f[:, 0]], xy[f[:, 1]], xy[f[:, 2]]
    ab, ac = b - a, c - a
    twice = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    area = 0.5 * np.where(twice < 0, -twice, 0.0)
    around = np.linalg.norm(ab, axis=1) + np.linalg.norm(ac, axis=1) + np.linalg.norm(c - b, axis=1)
    return float((2.0 * area / np.maximum(around, 1e-300)).max())


def read_sprites(png_path) -> tuple:
    """(mode, RGBA pixels) of the sprite sheet."""
    data = Path(png_path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "E10: the sprite sheet is not a PNG"
    with Image.open(io.BytesIO(data)) as picture:
        picture.load()
        return picture.mode, np.asarray(picture.convert("RGBA"))


def sprite_frame(rgba: np.ndarray, k: int, frames: int, size: int) -> np.ndarray:
    columns, _ = sprite_layout(frames)
    row, col = divmod(k, columns)
    return rgba[row * size : (row + 1) * size, col * size : (col + 1) * size]


def check_sprites(png_path, json_path, mesh: Mesh, options: ExportOptions, exact: bool = False) -> dict:
    """E10.  The sheet's layout and transparency, the JSON's keys and values,
    and - from the JSON's own anchor and scale - that the piece lies fully
    inside every frame and nothing is drawn outside its outline.  ``exact``
    (for solid, simple meshes) also demands that what is drawn reaches the
    piece's outline on every side, which pins down the camera's walk, its
    tilt, the scale and the anchor.  Returns the JSON."""
    frames, size, tilt = options.sprite_frames, options.sprite_size, options.sprite_tilt_deg
    columns, rows = sprite_layout(frames)
    mode, rgba = read_sprites(png_path)
    assert mode == "RGBA", f"E10: the sprite sheet must be an RGBA PNG, it is {mode}"
    assert rgba.shape[:2] == (rows * size, columns * size), (
        f"E10: the sheet is {rgba.shape[1]} x {rgba.shape[0]}, expected {columns} x {rows} frames of {size} pixels"
    )
    meta = json.loads(Path(json_path).read_bytes().decode("utf-8"), parse_constant=_no_constants)
    assert isinstance(meta, dict), "E10: the JSON file must hold an object"
    assert set(meta) == SPRITE_META_KEYS, f"E10: JSON keys {sorted(meta)}, expected exactly {sorted(SPRITE_META_KEYS)}"
    assert meta["image"] == Path(png_path).name, "E10: 'image' must be the PNG's file name"
    numbers = {"frames": frames, "columns": columns, "rows": rows, "frame_width": size, "frame_height": size}
    for key, want in numbers.items():
        assert not isinstance(meta[key], bool) and meta[key] == want, f"E10: '{key}' is {meta[key]!r}, expected {want}"
    assert _is_number(meta["step_deg"]) and abs(meta["step_deg"] - 360.0 / frames) <= 1e-6, "E10: 'step_deg' must be 360 / F"
    assert _is_number(meta["tilt_deg"]) and abs(meta["tilt_deg"] - tilt) <= 1e-6, "E10: 'tilt_deg' must be sprite_tilt_deg"
    anchor = meta["anchor"]
    assert isinstance(anchor, list) and len(anchor) == 2 and all(_is_number(c) for c in anchor), "E10: 'anchor' must be [x, y]"
    assert 0 <= anchor[0] <= size and 0 <= anchor[1] <= size, f"E10: the anchor {anchor} must be a pixel inside a frame"
    scale = meta["mm_per_pixel"]
    assert _is_number(scale) and scale > 0 and math.isfinite(scale), "E10: 'mm_per_pixel' must be a positive number"

    alpha = rgba[..., 3]
    slack = max(2.0, 0.02 * size) + 1e-6  # how closely a solid's picture must follow its outline
    # ... and how far any picture may spill over it: a little more, because a
    # triangle without area may be drawn as a thin stroke so that it shows
    spill = max(3.0, 0.02 * size) + 1e-6
    # "the piece" is its surface: a point no triangle uses draws nothing and
    # need not be inside the frame
    in_use = np.zeros(mesh.vertex_count, dtype=bool)
    in_use[mesh.faces.reshape(-1)] = True
    for k in range(columns * rows):
        cell = sprite_frame(alpha, k, frames, size)
        if k >= frames:
            assert not cell.any(), f"E10: cell {k} is unused and must be fully transparent"
            continue
        xy = sprite_projection(mesh.vertices, k, frames, tilt, anchor, scale)
        (x0, y0), (x1, y1) = xy[in_use].min(axis=0), xy[in_use].max(axis=0)
        assert x0 >= -0.5 and y0 >= -0.5 and x1 <= size + 0.5 and y1 <= size + 0.5, (
            f"E10: frame {k}: by the JSON's anchor and mm_per_pixel the piece spans x {x0:.1f}..{x1:.1f}, "
            f"y {y0:.1f}..{y1:.1f} - not fully inside a frame of {size} pixels"
        )
        ys, xs = np.nonzero(cell)
        # "Visible in every frame" is demanded wherever the camera sees the
        # OUTSIDE of a triangle that is big enough to cover a pixel or two (a
        # flat piece seen edge-on cannot be drawn, and whether the inside of
        # an open surface is drawn is not something E10 settles).
        if _largest_inradius(xy, mesh.faces) >= 1.5:
            assert xs.size > 0, f"E10: frame {k} shows nothing, the piece must be visible in every frame"
        if xs.size:
            drawn_box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            assert drawn_box[0] >= x0 - spill and drawn_box[1] >= y0 - spill and drawn_box[2] <= x1 + spill and drawn_box[3] <= y1 + spill, (
                f"E10: frame {k}: pixels are drawn at {drawn_box}, outside the piece's outline "
                f"({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) - wrong camera, scale or anchor, or the background is not transparent"
            )
            if exact:
                off = max(abs(drawn_box[0] - x0), abs(drawn_box[1] - y0), abs(drawn_box[2] - x1), abs(drawn_box[3] - y1))
                assert off <= slack, (
                    f"E10: frame {k}: the piece is drawn at {drawn_box} but its outline is "
                    f"({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) - wrong camera direction, tilt, scale or anchor"
                )
    return meta


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def reference_sprites(mesh: Mesh, options: ExportOptions, basename: str = "piece", **wrong) -> tuple[bytes, bytes]:
    """A plain sprite renderer written from E10, used only to prove
    ``check_sprites``.  Returns (PNG bytes, JSON bytes).  ``wrong`` switches on
    one deliberate mistake."""
    frames, size, tilt = options.sprite_frames, options.sprite_size, options.sprite_tilt_deg
    columns, rows = sprite_layout(frames)
    if wrong.get("one_row"):
        columns, rows = frames, 1
    v = mesh.vertices.astype(np.float64)
    t = math.radians(tilt)
    reach = float(np.sqrt(v[:, 0] ** 2 + v[:, 2] ** 2).max())
    top = max(float(v[:, 1].max()) * math.cos(t) + reach * math.sin(t), 0.0)  # the ground point is in the frame too
    bottom = min(float(v[:, 1].min()) * math.cos(t) - reach * math.sin(t), 0.0)
    scale = max(2.0 * reach, top - bottom, 1e-9) / (size - 6.0)
    anchor = [size / 2.0, 3.0 + top / scale]
    sheet = np.zeros((rows * size, columns * size, 4), dtype=np.uint8)
    if wrong.get("opaque_background"):
        sheet[..., :] = (255, 255, 255, 255)
    face_colour = mesh.colors[mesh.faces].astype(np.float64).mean(axis=1)
    if mesh.has_texture:
        th, tw = mesh.texture.shape[:2]
        centre = mesh.corner_uvs.astype(np.float64).mean(axis=1)
        face_colour = mesh.texture[np.minimum((centre[:, 1] * th).astype(int), th - 1), np.minimum((centre[:, 0] * tw).astype(int), tw - 1)]
    for k in range(frames):
        turn = -k if wrong.get("walks_the_other_way") else k
        xy = sprite_projection(v, turn, frames, 0.0 if wrong.get("no_tilt") else tilt, anchor, scale)
        depth = v @ sprite_axes(turn, frames, tilt)[2]
        row, col = divmod(k, columns)
        cell = sheet[row * size : (row + 1) * size, col * size : (col + 1) * size]
        nearest = np.full((size, size), -np.inf)
        for i, (a, b, c) in enumerate(mesh.faces.tolist()):
            pa, pb, pc = xy[a], xy[b], xy[c]
            x_lo, x_hi = int(max(0, math.floor(min(pa[0], pb[0], pc[0])))), int(min(size, math.ceil(max(pa[0], pb[0], pc[0]))))
            y_lo, y_hi = int(max(0, math.floor(min(pa[1], pb[1], pc[1])))), int(min(size, math.ceil(max(pa[1], pb[1], pc[1]))))
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            gx, gy = np.meshgrid(np.arange(x_lo, x_hi) + 0.5, np.arange(y_lo, y_hi) + 0.5)
            det = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if abs(det) < 1e-12:
                continue
            w1 = ((gx - pa[0]) * (pc[1] - pa[1]) - (gy - pa[1]) * (pc[0] - pa[0])) / det
            w2 = ((pb[0] - pa[0]) * (gy - pa[1]) - (pb[1] - pa[1]) * (gx - pa[0])) / det
            inside = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
            z = depth[a] + w1 * (depth[b] - depth[a]) + w2 * (depth[c] - depth[a])
            window = nearest[y_lo:y_hi, x_lo:x_hi]
            win = inside & (z > window)
            window[win] = z[win]
            cell[y_lo:y_hi, x_lo:x_hi][win] = (*[int(round(x)) for x in face_colour[i]], 255)
    if wrong.get("dirty_unused_cell") and columns * rows > frames:
        sheet[-1, -1] = (9, 9, 9, 255)
    picture = Image.fromarray(sheet, "RGBA")
    if wrong.get("no_alpha"):
        picture = picture.convert("RGB")
    out = io.BytesIO()
    picture.save(out, format="PNG")
    meta = {
        "image": f"{basename}_sprites.png", "frames": frames, "columns": columns, "rows": rows,
        "frame_width": size, "frame_height": size, "step_deg": 360.0 / frames, "tilt_deg": tilt,
        "anchor": [anchor[0] + (6.0 if wrong.get("anchor_off") else 0.0), anchor[1]],
        "mm_per_pixel": scale * (1.25 if wrong.get("scale_off") else 1.0),
    }
    if wrong.get("extra_key"):
        meta["author"] = "nobody"
    if wrong.get("missing_key"):
        del meta["mm_per_pixel"]
    return out.getvalue(), json.dumps(meta).encode("utf-8")


def reference_obj_textured(mesh: Mesh, basename: str = "piece", **wrong) -> dict:
    """file name -> bytes of a correct textured OBJ with its two companion
    files (to prove ``check_obj``).  ``wrong`` switches on one mistake."""
    lines = [f"mtllib {basename}.mtl", "usemtl skin"]
    for (x, y, z), (r, g, b) in zip(mesh.vertices.tolist(), mesh.colors.tolist()):
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f} {r / 255:.6f} {g / 255:.6f} {b / 255:.6f}")
    for u, v in mesh.corner_uvs.reshape(-1, 2).tolist():
        lines.append(f"vt {u:.6f} {(v if wrong.get('v_not_flipped') else 1.0 - v):.6f}")
    for i, (a, b, c) in enumerate(mesh.faces.tolist()):
        t = [3 * i + 1, 3 * i + 2, 3 * i + 3]
        if wrong.get("uvs_shuffled"):
            t = [t[1], t[2], t[0]]
        lines.append(f"f {a + 1}/{t[0]} {b + 1}/{t[1]} {c + 1}/{t[2]}")
    picture = mesh.texture[::-1] if wrong.get("picture_upside_down") else mesh.texture
    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(picture), "RGB").save(out, format="PNG")
    target = "other.png" if wrong.get("mtl_names_another_picture") else f"{basename}_texture.png"
    return {
        f"{basename}.obj": ("\n".join(lines) + "\n").encode("ascii"),
        f"{basename}.mtl": f"newmtl skin\nKd 1 1 1\nmap_Kd {target}\n".encode("ascii"),
        f"{basename}_texture.png": out.getvalue(),
    }


def reference_glb_textured(mesh: Mesh, **wrong) -> bytes:
    """A correct textured GLB (every triangle corner its own point, normals of
    the welded mesh), to prove ``check_glb``.  ``wrong`` switches on one mistake."""
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces.astype(np.int64)
    weighted = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    total = np.zeros_like(v)
    for corner in range(3):
        np.add.at(total, f[:, corner], weighted)
    length = np.linalg.norm(total, axis=1, keepdims=True)
    welded_normals = np.where(length > 0, total / np.maximum(length, 1e-300), np.array([0.0, 0.0, 1.0]))
    flat = f.reshape(-1)
    positions = mesh.vertices[flat].astype("<f4")
    normals = welded_normals[flat].astype("<f4")
    if wrong.get("flat_normals"):
        face_normal = weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-300)
        normals = np.repeat(face_normal, 3, axis=0).astype("<f4")
    uvs = mesh.corner_uvs.reshape(-1, 2).astype("<f4")
    if wrong.get("v_flipped"):
        uvs = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1).astype("<f4")
    order = np.arange(len(flat), dtype="<u4")
    if wrong.get("triangles_reordered") and len(f) > 1:
        order = np.concatenate([order[3:], order[:3]]).astype("<u4")
    picture = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(mesh.texture[::-1] if wrong.get("picture_upside_down") else mesh.texture), "RGB").save(picture, format="PNG")
    png = picture.getvalue()
    parts, views, offset = [], [], 0
    for blob in (positions.tobytes(), normals.tobytes(), uvs.tobytes(), order.tobytes(), png):
        blob += b"\x00" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob)})
        parts.append(blob)
        offset += len(blob)
    views[-1]["byteLength"] = len(png)
    count = len(flat)
    attributes = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3", "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": count, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": count, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5125, "count": count, "type": "SCALAR"},
    ]
    if wrong.get("with_color_0"):
        accessors.append({"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3"})
        attributes["COLOR_0"] = 4
    image = {"bufferView": 4, "mimeType": "image/png"}
    if wrong.get("picture_in_another_file"):
        image = {"uri": "piece_texture.png"}
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 3, "material": 0, "mode": 4}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}],
        "textures": [{"source": 0}],
        "images": [image],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    if wrong.get("no_material"):
        del doc["meshes"][0]["primitives"][0]["material"]
    text = json.dumps(doc).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = b"".join(parts)
    body = struct.pack("<II", len(text), GLB_JSON_CHUNK) + text + struct.pack("<II", len(binary), GLB_BIN_CHUNK) + binary
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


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


def expected_keys(options: ExportOptions, mesh: Mesh | None = None) -> set:
    """The keys ``ExportResult.files`` must have - one per file written.
    Without ``mesh`` the mesh is taken to have no texture."""
    keys = {fmt.value for fmt in options.formats}
    if ExportFormat.OBJ in options.formats and mesh is not None and mesh.has_texture:
        keys |= {MTL_KEY, TEXTURE_KEY}
    if options.preview:
        keys.add(PREVIEW_KEY)
    if options.viewer:
        keys.add(VIEWER_KEY)
    if options.sprite_frames > 0:
        keys |= {SPRITES_KEY, SPRITES_META_KEY}
    return keys


def expected_name(key: str, options: ExportOptions) -> str:
    special = {
        PREVIEW_KEY: "preview.png",
        VIEWER_KEY: "viewer.html",
        MTL_KEY: f"{options.basename}.mtl",
        TEXTURE_KEY: f"{options.basename}_texture.png",
        SPRITES_KEY: f"{options.basename}_sprites.png",
        SPRITES_META_KEY: f"{options.basename}_sprites.json",
    }
    return special.get(key, f"{options.basename}.{key}")


def check_result(result, out_dir, options: ExportOptions | None = None, mesh: Mesh | None = None) -> None:
    """The ExportResult itself: keys, absolute paths inside out_dir, files exist."""
    options = ExportOptions() if options is None else options
    assert isinstance(result, ExportResult), f"export must return an ExportResult, got {type(result).__name__}"
    assert isinstance(result.warnings, tuple) and all(isinstance(w, str) for w in result.warnings)
    folder = Path(result.out_dir)
    assert folder.is_absolute(), "ExportResult.out_dir must be absolute"
    assert folder.is_dir()
    assert os.path.samefile(folder, os.fspath(out_dir)), "ExportResult.out_dir must be the folder that was asked for"
    assert set(result.files) == expected_keys(options, mesh), (
        f"files has keys {sorted(result.files)}, expected {sorted(expected_keys(options, mesh))}"
    )
    for key, path in result.files.items():
        path = Path(path)
        assert path.is_absolute(), f"files[{key!r}] must be an absolute path"
        assert path.is_file(), f"files[{key!r}] = {path} does not exist"
        assert path.stat().st_size > 0, f"files[{key!r}] is empty"
        assert os.path.samefile(path.parent, folder), f"files[{key!r}] is not inside out_dir"
        assert path.name == expected_name(key, options), f"files[{key!r}] is called {path.name}"


def check_everything(result, mesh: Mesh, out_dir, options: ExportOptions | None = None, normals: str = "unit", directions: bool = True) -> None:
    """Result + every file that was asked for (E1-E6 and E10, structural)."""
    options = ExportOptions() if options is None else options
    check_result(result, out_dir, options, mesh)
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
    if SPRITES_KEY in files:
        check_sprites(files[SPRITES_KEY], files[SPRITES_META_KEY], mesh, options)


def small_options(**changes) -> ExportOptions:
    """The options most tests use: a small preview (64) and a small sprite
    sheet (4 frames of 32 pixels) unless told otherwise, to keep the runs
    quick.  The contract's own defaults are tested with ``options=None``."""
    return ExportOptions(**{"preview_size": 64, "sprite_frames": 4, "sprite_size": 32, **changes})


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
        SIDE_ORDER=SIDE_ORDER,
        SPRITE_META_KEYS=SPRITE_META_KEYS,
        side_texture=side_texture,
        textured_cube=textured_cube,
        with_texture=with_texture,
        decode_png=decode_png,
        read_obj_lines=read_obj_lines,
        sprite_layout=sprite_layout,
        sprite_axes=sprite_axes,
        sprite_projection=sprite_projection,
        read_sprites=read_sprites,
        sprite_frame=sprite_frame,
        check_sprites=check_sprites,
        reference_sprites=reference_sprites,
        reference_obj_textured=reference_obj_textured,
        reference_glb_textured=reference_glb_textured,
        small_options=small_options,
    )
