"""Binary glTF 2.0 (.glb) writer, written from the published file layout.

    12-byte header   magic "glTF", version 2, total length
    JSON chunk       the description, padded with spaces to a multiple of 4
    BIN chunk        the numbers, padded with zero bytes to a multiple of 4

WITHOUT A TEXTURE the binary part holds, in this order: positions, normals
and linear-light colours (each N x 3 float32) and the triangle corner indices
(3 * M uint32).

WITH A TEXTURE it holds positions and normals (each P x 3 float32), texture
coordinates (P x 2 float32), the indices (3 * M uint32) and then the texture
picture itself as a PNG file, byte for byte.  The description points at that
picture through an "image" with a ``bufferView`` and the type "image/png", so
the .glb is one file that carries everything.  There are no per-point
colours in this case: a viewer would multiply them into the texture.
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
_LINEAR = 9729  # blend neighbouring texture pixels; no mipmaps needed
_CLAMP_TO_EDGE = 33071  # never wrap round to the opposite border of the picture


def glb_chunks(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    name: str,
    colors: np.ndarray | None = None,
    texcoords: np.ndarray | None = None,
    texture_png: bytes | None = None,
) -> list[bytes]:
    """Return the pieces of a .glb file, in the order they must be written.

    vertices float32 (P, 3) are stored unchanged (Y-up); normals float32
    (P, 3) must be unit length; faces (M, 3) hold point numbers below P.
    ``name`` labels the node and the mesh.  The surface colour comes from
    exactly one of:

        colors                    uint8 sRGB (P, 3), one colour per point;
                                  stored as COLOR_0, converted to linear light
        texcoords + texture_png   float32 (P, 2) texture spots (u right, v
                                  down from the top-left corner, as glTF
                                  counts them) and the bytes of the PNG
                                  picture; stored as TEXCOORD_0 and an image
                                  inside the file

    For a mesh with texture seams the caller passes the points already
    repeated at the seams (see ``_geometry.split_at_seams``).  The output
    depends only on the arguments (no dates, no random ids).
    """
    textured = texture_png is not None
    count = int(vertices.shape[0])
    m = int(faces.shape[0])

    position_bytes = np.ascontiguousarray(vertices, dtype="<f4").tobytes()
    normal_bytes = np.ascontiguousarray(normals, dtype="<f4").tobytes()
    if textured:
        paint_bytes = np.ascontiguousarray(texcoords, dtype="<f4").tobytes()
    else:
        paint_bytes = np.ascontiguousarray(srgb_to_linear(colors), dtype="<f4").tobytes()
    index_bytes = np.ascontiguousarray(faces, dtype="<u4").tobytes()

    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)

    views = []
    offset = 0
    for length, target in (
        (len(position_bytes), _ARRAY_BUFFER),
        (len(normal_bytes), _ARRAY_BUFFER),
        (len(paint_bytes), _ARRAY_BUFFER),
        (len(index_bytes), _ELEMENT_ARRAY_BUFFER),
    ):
        # Every block is a whole number of 4-byte values, so each one starts
        # on a 4-byte boundary without any filler in between.
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": length, "target": target})
        offset += length
    blocks = [position_bytes, normal_bytes, paint_bytes, index_bytes]
    if textured:
        # the picture goes last: its length need not be a multiple of 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(texture_png)})
        offset += len(texture_png)
        blocks.append(texture_png)
    bin_length = offset
    bin_padding = (-bin_length) % 4

    surface: dict = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}
    if textured:
        surface["baseColorTexture"] = {"index": 0, "texCoord": 0}
    # not metallic and fairly rough: the flat colours of the sketch are shown
    # without mirror-like highlights
    surface["metallicFactor"] = 0.0
    surface["roughnessFactor"] = 0.8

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
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            ("TEXCOORD_0" if textured else "COLOR_0"): 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "sketch texture" if textured else "sketch colours",
                "pbrMetallicRoughness": surface,
                # shown from both sides, so an open or inside-out model is
                # never invisible in a viewer
                "doubleSided": True,
            }
        ],
    }
    if textured:
        document["textures"] = [{"sampler": 0, "source": 0}]
        document["images"] = [{"name": "sketch texture", "bufferView": 4, "mimeType": "image/png"}]
        document["samplers"] = [
            {
                "magFilter": _LINEAR,
                "minFilter": _LINEAR,
                "wrapS": _CLAMP_TO_EDGE,
                "wrapT": _CLAMP_TO_EDGE,
            }
        ]
    document["accessors"] = [
        {
            "bufferView": 0,
            "componentType": _FLOAT,
            "count": count,
            "type": "VEC3",
            "min": [float(lo[0]), float(lo[1]), float(lo[2])],
            "max": [float(hi[0]), float(hi[1]), float(hi[2])],
        },
        {"bufferView": 1, "componentType": _FLOAT, "count": count, "type": "VEC3"},
        {"bufferView": 2, "componentType": _FLOAT, "count": count, "type": "VEC2" if textured else "VEC3"},
        {"bufferView": 3, "componentType": _UNSIGNED_INT, "count": 3 * m, "type": "SCALAR"},
    ]
    document["bufferViews"] = views
    document["buffers"] = [{"byteLength": bin_length + bin_padding}]

    text = json.dumps(document, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    json_bytes = text.encode("ascii")
    json_bytes += b" " * ((-len(json_bytes)) % 4)

    total = 12 + 8 + len(json_bytes) + 8 + bin_length + bin_padding
    return [
        struct.pack("<III", _MAGIC, 2, total),
        struct.pack("<II", len(json_bytes), _JSON),
        json_bytes,
        struct.pack("<II", bin_length + bin_padding, _BIN),
        *blocks,
        b"\x00" * bin_padding,
    ]
