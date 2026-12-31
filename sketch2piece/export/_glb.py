"""Binary glTF 2.0 (.glb) writer, written from the published file layout.

    12-byte header   magic "glTF", version 2, total length
    JSON chunk       the description, padded with spaces to a multiple of 4
    BIN chunk        the numbers, padded with zero bytes to a multiple of 4

The binary part holds, in this order: positions, normals and linear-light
colours (each N x 3 float32) and the triangle corner indices (3 * M uint32).
"""

from __future__ import annotations

import json
import struct

import numpy as np

from ._geometry import srgb_to_linear

__all__ = ["glb_chunks"]

_MAGIC = 0x46546C67  # "glTF"
_JSON = 0x4E4F534A  # "JSON"
_BIN = 0x004E4942  # "BIN\0"
_FLOAT = 5126
_UNSIGNED_INT = 5125
_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963


def glb_chunks(
    vertices: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray,
    name: str,
) -> list[bytes]:
    """Return the pieces of a .glb file, in the order they must be written.

    vertices float32 (N, 3) are stored unchanged (Y-up); normals float32
    (N, 3) must be unit length; colors uint8 sRGB (N, 3) are converted to
    linear light; faces int32 (M, 3).  ``name`` labels the node and the mesh.
    The output depends only on the arguments (no dates, no random ids).
    """
    n = int(vertices.shape[0])
    m = int(faces.shape[0])

    position_bytes = np.ascontiguousarray(vertices, dtype="<f4").tobytes()
    normal_bytes = np.ascontiguousarray(normals, dtype="<f4").tobytes()
    color_bytes = np.ascontiguousarray(srgb_to_linear(colors), dtype="<f4").tobytes()
    index_bytes = np.ascontiguousarray(faces, dtype="<u4").tobytes()

    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)

    views = []
    offset = 0
    for length, target in (
        (len(position_bytes), _ARRAY_BUFFER),
        (len(normal_bytes), _ARRAY_BUFFER),
        (len(color_bytes), _ARRAY_BUFFER),
        (len(index_bytes), _ELEMENT_ARRAY_BUFFER),
    ):
        # Every block is a whole number of 4-byte values, so each one starts
        # on a 4-byte boundary without any filler in between.
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": length, "target": target})
        offset += length
    bin_length = offset
    bin_padding = (-bin_length) % 4

    document = {
        "asset": {"version": "2.0", "generator": "sketch2piece"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "sketch colours",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
                # shown from both sides, so an open or inside-out model is
                # never invisible in a viewer
                "doubleSided": True,
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": _FLOAT,
                "count": n,
                "type": "VEC3",
                "min": [float(lo[0]), float(lo[1]), float(lo[2])],
                "max": [float(hi[0]), float(hi[1]), float(hi[2])],
            },
            {"bufferView": 1, "componentType": _FLOAT, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": _FLOAT, "count": n, "type": "VEC3"},
            {"bufferView": 3, "componentType": _UNSIGNED_INT, "count": 3 * m, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": bin_length + bin_padding}],
    }
    text = json.dumps(document, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    json_bytes = text.encode("ascii")
    json_bytes += b" " * ((-len(json_bytes)) % 4)

    total = 12 + 8 + len(json_bytes) + 8 + bin_length + bin_padding
    return [
        struct.pack("<III", _MAGIC, 2, total),
        struct.pack("<II", len(json_bytes), _JSON),
        json_bytes,
        struct.pack("<II", bin_length + bin_padding, _BIN),
        position_bytes,
        normal_bytes,
        color_bytes,
        index_bytes,
        b"\x00" * bin_padding,
    ]
