"""End-to-end tests: rough sketch + a few words in, a board-game piece out.

Everything goes through the public command line (``main`` and
``python -m sketch2piece``) with the real modules, the built-in rules
(``--model none``) or a hand-written model reply (``--model file``), and
Blender switched off.  The results are checked the way a user would check
them: the files are there and open, the model is closed and the right height,
the description steered the shape, the drawing itself is on the front of the
model (as a texture picture packed into the .glb and lying next to the .obj),
the sprite sheet shows the piece from all round, and the page loads nothing
from the internet.

Three deliberately wobbly drawings are made with Pillow:

    pawn       one colour, symmetric                 "a chess pawn ..."
    character  green body, two red side blobs,       "a green monster ..."
               black eye dots, black outline
    token      a blue disc with a yellow star        "a flat token ..."

The builds are run once (module fixture) and shared by all tests:

    pawn, token       everything at its default except a smaller working size
    character         a plain default build: nothing but sketch, words, height
    character_reply   the same with a model's reply and ``--sprites 0``
    character_again   rebuilt from the recipe.json the first build saved
    pawn_fine/coarse  the pawn at ``--mesh-step 1`` and ``--mesh-step 4``

Revision 3 adds real drawings from ``examples/`` (copied into the temporary
folder first, so nothing can be written next to the originals):

    gallery    three finger doodles from ``examples/doodles/`` - the cat (whose
               head outline is not quite closed), the mushroom and the house
    quilt      (drawn here) twelve patches in twelve flat colours - more
               colours than the tool's region map keeps
    wardrobe   the example dragon on its own, with a helmet drawn on a copy of
               its own canvas, with a sword that is a picture of its own placed
               with x / y / scale, with a very tall pole, and rebuilt from
               base_recipe.json with nothing on
    quiz       the robot doodle with ``--questions basic`` and a reply file

Revision 3.1: the sword is also held out WHOLLY beside the dragon's picture
(such an item is kept and shown there - contracts/sketch.py A6), and the
dragon's own drawing must be read the same whatever it wears (A8).  And:

    close_by   the dragon holding the sword at five places close beside it:
               the blank paper between the two stays paper and is never built
               (contracts/sketch.py A9)
    answers    six small builds about what a model's answer can and cannot
               do (contracts/interpret.py): an answer cut off half way (R10),
               an answer that wants to leave something out (R11), "no base"
               in the description against a model's "disc" (I12), and a pawn
               word for a drawing that cannot be spun (I11)

and two doodles whose own drawing gives a warning, built with an item: the
report and the printed summary say it once (contracts/pipeline.py L7).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

import contracts
from contracts.interpret import SPIN_MIN_SOLIDITY, SPIN_MIN_SYMMETRY
from contracts.items import Item, Outfit, Placement
from contracts.recipe import Recipe
from contracts.sketch import MAX_RASTER, STACK_GROW, SketchOptions

PROJECT = Path(contracts.__file__).resolve().parent.parent
EXAMPLES = PROJECT / "examples"
DOODLES = EXAMPLES / "doodles"

TRACEBACK = "Traceback (most recent call last)"
HEIGHTS = {"pawn": 45.0, "character": 60.0, "token": 30.0}
WORDS = {
    "pawn": "a chess pawn for my board game",
    "character": "a green monster with two wings and big eyes",
    "token": "a flat token with a yellow star on it",
}
EXPECTED_STYLE = {"pawn": "pawn", "character": "figure", "token": "token"}
PIECES = ("pawn", "character", "token")
# The character is built with every setting at its default (working size 256);
# the other two only get a smaller working size, to keep the tests quick.
SIZE = {"pawn": ("--work-size", "96"), "character": (), "token": ("--work-size", "96")}
# For the mesh-step comparison the drawing has to be at least 32 x 4 working
# pixels tall (then the building grid is exactly as asked, contracts/shape.py
# G15).  The pawn is taller than wide, so it fills all but 6 of these pixels.
STEP_WORK_SIZE = "136"

SPRITE_KEYS = {"sprites", "sprites_meta"}
OBJ_COMPANION_KEYS = {"mtl", "texture"}
ALL_KEYS = {
    "glb", "stl", "ply", "obj", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report",
} | OBJ_COMPANION_KEYS | SPRITE_KEYS
SPRITE_META_KEYS = {
    "image", "frames", "columns", "rows", "frame_width", "frame_height", "step_deg", "tilt_deg", "anchor",
    "mm_per_pixel",
}
EXPORT_FILES = ("{name}.glb", "{name}.stl", "{name}.ply", "{name}.obj", "{name}.mtl", "{name}_texture.png",
                "{name}_sprites.png", "{name}_sprites.json", "preview.png", "viewer.html")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------
# drawing the sketches
# --------------------------------------------------------------------------
def _wobbly_blob(pen, rng, cx, cy, rx, ry, fill, wobble=0.06, points=44, outline=None, width=0):
    outline_points = []
    for k in range(points):
        angle = 2 * math.pi * k / points
        stretch = 1 + rng.uniform(-wobble, wobble)
        outline_points.append((cx + rx * stretch * math.cos(angle), cy + ry * stretch * math.sin(angle)))
    pen.polygon(outline_points, fill=fill)
    if outline is not None:
        pen.line(outline_points + outline_points[:2], fill=outline, width=width, joint="curve")


def draw_pawn(path: Path) -> Path:
    """One colour, the same on the left and on the right (but hand-wobbly)."""
    rng = random.Random(11)
    image = Image.new("RGB", (240, 320), (255, 255, 255))
    half = []  # (distance from the centre line, y) down the right-hand side
    for y in range(34, 104, 6):  # round head
        half.append((math.sqrt(max(36.0**2 - (y - 70.0) ** 2, 9.0)), y))
    half += [(15, 108), (16, 124)]  # neck
    for y in range(136, 250, 12):  # body, widening
        half.append((18 + (y - 136) * 0.30, y))
    half += [(64, 252), (66, 270), (62, 288)]  # foot
    half = [(x + rng.uniform(-2.0, 2.0), y) for x, y in half]
    outline = [(120 + x, y) for x, y in half] + [(120 - x, y) for x, y in reversed(half)]
    ImageDraw.Draw(image).polygon(outline, fill=(172, 38, 44))
    image.save(path)
    return path


def draw_character(path: Path) -> Path:
    """A body, two side blobs of another colour, eye dots, a black outline."""
    rng = random.Random(22)
    image = Image.new("RGB", (320, 320), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    _wobbly_blob(pen, rng, 76, 150, 42, 58, (205, 40, 36))  # left side blob
    _wobbly_blob(pen, rng, 244, 150, 42, 58, (205, 40, 36))  # right side blob
    _wobbly_blob(pen, rng, 160, 172, 64, 98, (58, 160, 72), outline=(0, 0, 0), width=4)  # body
    _wobbly_blob(pen, rng, 138, 128, 10, 10, (0, 0, 0), wobble=0.15, points=14)  # eyes
    _wobbly_blob(pen, rng, 184, 130, 10, 10, (0, 0, 0), wobble=0.15, points=14)
    image.save(path)
    return path


def draw_token(path: Path) -> Path:
    """A disc with a symbol on it."""
    rng = random.Random(33)
    image = Image.new("RGB", (280, 280), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    _wobbly_blob(pen, rng, 140, 140, 108, 108, (38, 92, 200), wobble=0.03)
    star = []
    for k in range(10):
        angle = -math.pi / 2 + k * math.pi / 5
        radius = (58 if k % 2 == 0 else 24) + rng.uniform(-3, 3)
        star.append((140 + radius * math.cos(angle), 140 + radius * math.sin(angle)))
    pen.polygon(star, fill=(245, 215, 40))
    image.save(path)
    return path


# --------------------------------------------------------------------------
# running the tool
# --------------------------------------------------------------------------
def run_cli(argv) -> SimpleNamespace:
    """Call ``main(argv)``, capturing the return value, the printed text and
    anything that (wrongly) escapes."""
    from sketch2piece.pipeline import main

    out, err = io.StringIO(), io.StringIO()
    code = error = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - SystemExit included, on purpose
            error = exc
    return SimpleNamespace(code=code, error=error, out=out.getvalue(), err=err.getvalue(), argv=list(argv))


def region_ids_named(prompt_text: str, word: str) -> tuple[list[int], list[int]]:
    """(all region ids, those whose line mentions ``word``) from the region
    table of a prompt: one line per region, starting with "<id>: "."""
    everything, matching = [], []
    for line in prompt_text.splitlines():
        found = re.match(r"^\s*(\d{1,2}): (.*)$", line)
        if not found:
            continue
        region_id = int(found.group(1))
        if not 1 <= region_id <= 32 or region_id in everything:
            continue
        everything.append(region_id)
        if re.search(rf"\b{word}\b", found.group(2), flags=re.IGNORECASE):
            matching.append(region_id)
    return everything, matching


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """Draw the three sketches and build every piece once."""
    root = tmp_path_factory.mktemp("end_to_end")
    (root / "sketches").mkdir()
    sketches = {
        "pawn": draw_pawn(root / "sketches" / "pawn.png"),
        "character": draw_character(root / "sketches" / "character.png"),
        "token": draw_token(root / "sketches" / "token.png"),
    }
    runs: dict[str, SimpleNamespace] = {}
    (root / "current_folder").mkdir()

    def build(key: str, piece: str, *extra: str) -> SimpleNamespace:
        out = root / "out" / key
        # (anything a faulty tool writes "here" lands in the temporary folder)
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(root / "current_folder")
            run = run_cli(
                ["build", "--sketch", str(sketches[piece]), "--out", str(out), "--name", piece,
                 "--blender", "off", *extra]
            )
        run.out_dir, run.name, run.piece, run.cache = out, piece, piece, {}
        run.sketch = sketches[piece]
        run.work_size = int(extra[extra.index("--work-size") + 1]) if "--work-size" in extra else 256
        runs[key] = run
        return run

    # The three pieces: sketch, words, height - everything else as it comes.
    for piece in PIECES:
        build(piece, piece, "--desc", WORDS[piece], "--model", "none", "--height", str(HEIGHTS[piece]), *SIZE[piece])

    # The same character again, this time with a (hand-written) model reply
    # that turns the two red side blobs into thin parts behind the body - and
    # without a sprite sheet.
    wing_ids: list[int] = []
    prompt_file = runs["character"].out_dir / "prompt.txt"
    if prompt_file.is_file():
        everything, red = region_ids_named(prompt_file.read_text(encoding="utf-8", errors="replace"), "red")
        wing_ids = red or [i for i in everything if i != 1][:2]
    if wing_ids:
        reply = root / "reply from the model.txt"
        reply_text = (
            "<think>Two blobs stick out left and right of the body. Wings, probably.</think>\n"
            "Here is the recipe:\n"
            "```json\n"
            + json.dumps(
                {
                    "subject": "winged monster",
                    "style": "figure",
                    "thickness": "normal",
                    "base": "disc",
                    "back": "plain",
                    "parts": [
                        {"name": "wings", "regions": wing_ids, "build": "slab", "thickness": "thin", "layer": "back"}
                    ],
                },
                indent=2,
            )
            + "\n```\n"
        )
        reply.write_text(reply_text, encoding="utf-8")
        run = build("character_reply", "character", "--desc", WORDS["character"], "--model", "file",
                    "--response", str(reply), "--height", str(HEIGHTS["character"]), "--sprites", "0",
                    *SIZE["character"])
        run.reply_text = reply_text

    # ... and once more from the recipe.json the first build saved (no AI, no rules).
    saved_recipe = runs["character"].out_dir / "recipe.json"
    if saved_recipe.is_file():
        build("character_again", "character", "--recipe", str(saved_recipe), *SIZE["character"])

    # The pawn twice more: the finest surface and a coarse one, model file only.
    for key, step in (("pawn_fine", "1"), ("pawn_coarse", "4")):
        build(key, "pawn", "--desc", WORDS["pawn"], "--model", "none", "--height", str(HEIGHTS["pawn"]),
              "--work-size", STEP_WORK_SIZE, "--mesh-step", step, "--formats", "glb", "--sprites", "0")

    return SimpleNamespace(root=root, sketches=sketches, runs=runs, wing_ids=wing_ids)


def the_run(studio, key: str) -> SimpleNamespace:
    assert key in studio.runs, (
        f"the build {key!r} could not be started: the first character build left no usable "
        "prompt.txt / recipe.json to work from"
    )
    run = studio.runs[key]
    assert run.error is None, f"main raised {run.error!r} for {run.argv}"
    assert run.code == 0, f"build {key!r} returned {run.code}\nstdout: {run.out[-800:]}\nstderr: {run.err[-800:]}"
    return run


def inside(path, folder) -> bool:
    path = os.path.normcase(os.path.realpath(os.fspath(path)))
    folder = os.path.normcase(os.path.realpath(os.fspath(folder)))
    return os.path.commonpath([path, folder]) == folder and path != folder


def load_report(run) -> dict:
    return json.loads((run.out_dir / "report.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# opening the files the way another program would
# --------------------------------------------------------------------------
def read_obj(path: Path) -> SimpleNamespace:
    """The points (with their colours), texture coordinates and triangles of
    an .obj file.  ``corners`` are the raw ``a/ta`` words of the face lines."""
    vertices, colors, uvs, faces, face_uvs, corners, other = [], [], [], [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            numbers = [float(value) for value in line.split()[1:]]
            vertices.append(numbers[:3])
            colors.append(numbers[3:6])
        elif line.startswith("vt "):
            uvs.append([float(value) for value in line.split()[1:3]])
        elif line.startswith("f "):
            words = [word.split("/") for word in line.split()[1:]]
            corners.append(words)
            faces.append([int(word[0]) - 1 for word in words[:3]])
            if all(len(word) > 1 and word[1] for word in words[:3]):
                face_uvs.append([int(word[1]) - 1 for word in words[:3]])
        elif line.strip():
            other.append(line.strip())
    return SimpleNamespace(
        vertices=np.array(vertices, dtype=np.float64).reshape(-1, 3),
        colors=colors,
        uvs=np.array(uvs, dtype=np.float64).reshape(-1, 2),
        faces=np.array(faces, dtype=np.int64).reshape(-1, 3),
        face_uvs=np.array(face_uvs, dtype=np.int64).reshape(-1, 3),
        corners=corners,
        other=other,
    )


def the_obj(run) -> SimpleNamespace:
    if "obj" not in run.cache:
        run.cache["obj"] = read_obj(run.out_dir / f"{run.name}.obj")
    return run.cache["obj"]


def obj_corners(obj) -> tuple[np.ndarray, np.ndarray]:
    """For every triangle corner of an .obj with a texture: the colour of its
    point as 0..255 numbers (M, 3, 3), and its place on the texture picture
    with v counted from the TOP (M, 3, 2) - the file itself counts from the
    bottom."""
    assert len(obj.face_uvs) == len(obj.faces), "every face line must name a texture coordinate for each corner"
    assert len(obj.uvs) and obj.face_uvs.min() >= 0 and obj.face_uvs.max() < len(obj.uvs)
    colors = np.rint(np.array(obj.colors, dtype=np.float64) * 255.0).astype(np.int64)[obj.faces]
    file_uvs = obj.uvs[obj.face_uvs]
    return colors, np.stack([file_uvs[..., 0], 1.0 - file_uvs[..., 1]], axis=-1)


_GLB_NUMBERS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLB_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path: Path) -> SimpleNamespace:
    """Take a binary glTF file apart: header, the JSON part, the binary part."""
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    json_length, json_type = struct.unpack_from("<I4s", data, 12)
    document = json.loads(data[20 : 20 + json_length].decode("utf-8"))
    bin_length, bin_type = struct.unpack_from("<I4s", data, 20 + json_length)
    binary = data[28 + json_length : 28 + json_length + bin_length]
    return SimpleNamespace(
        magic=magic, version=version, length=length, size=len(data), json_type=json_type, bin_type=bin_type,
        json_length=json_length, bin_length=bin_length, document=document, binary=binary,
    )


def the_glb(run) -> SimpleNamespace:
    if "glb" not in run.cache:
        run.cache["glb"] = read_glb(run.out_dir / f"{run.name}.glb")
    return run.cache["glb"]


def glb_numbers(glb, accessor_index: int) -> np.ndarray:
    """The rows of numbers one accessor of the file describes."""
    accessor = glb.document["accessors"][accessor_index]
    view = glb.document["bufferViews"][accessor["bufferView"]]
    number = np.dtype(_GLB_NUMBERS[accessor["componentType"]])
    width = _GLB_WIDTHS[accessor["type"]]
    count = accessor["count"]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    row_bytes = number.itemsize * width
    stride = view.get("byteStride") or row_bytes
    if stride == row_bytes:
        return np.frombuffer(glb.binary, dtype=number, count=count * width, offset=start).reshape(count, width)
    raw = np.frombuffer(glb.binary, dtype=np.uint8, count=(count - 1) * stride + row_bytes, offset=start)
    picked = raw[np.arange(count)[:, None] * stride + np.arange(row_bytes)[None, :]]
    return np.ascontiguousarray(picked).view(number).reshape(count, width)


def glb_primitive(glb) -> dict:
    meshes = glb.document["meshes"]
    assert len(meshes) == 1 and len(meshes[0]["primitives"]) == 1, "one mesh with one triangle primitive"
    primitive = meshes[0]["primitives"][0]
    assert primitive.get("mode", 4) == 4, "the primitive must be a list of triangles"
    return primitive


def glb_image(glb) -> tuple[dict, bytes]:
    """The picture the model's material points at: its entry in the JSON part
    and its bytes from the binary part."""
    document = glb.document
    material = document["materials"][glb_primitive(glb)["material"]]
    texture = document["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    image = document["images"][texture["source"]]
    assert "bufferView" in image, "the texture picture must be stored inside the .glb"
    view = document["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    return image, glb.binary[start : start + view["byteLength"]]


def glb_texture(glb) -> np.ndarray:
    _, png = glb_image(glb)
    with Image.open(io.BytesIO(png)) as picture:
        return np.asarray(picture.convert("RGB"))


def glb_corner_uvs(glb) -> np.ndarray:
    """(M, 3, 2): where each triangle corner lies on the texture (v from the top)."""
    primitive = glb_primitive(glb)
    uvs = glb_numbers(glb, primitive["attributes"]["TEXCOORD_0"]).astype(np.float64)
    indices = glb_numbers(glb, primitive["indices"]).astype(np.int64).reshape(-1, 3)
    return uvs[indices]


def picture_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as picture:
        return np.asarray(picture.convert("RGB"))


def colours_at(texture: np.ndarray, uv_from_top: np.ndarray) -> np.ndarray:
    """The texture colour (nearest pixel) at each (u, v) - v counted from the top."""
    height, width = texture.shape[:2]
    columns = np.clip(np.floor(uv_from_top[..., 0] * width).astype(np.int64), 0, width - 1)
    rows = np.clip(np.floor(uv_from_top[..., 1] * height).astype(np.int64), 0, height - 1)
    return texture[rows, columns].astype(np.int64)


def share(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / max(mask.size, 1)


# --------------------------------------------------------------------------
# comparing the model with the drawing it was made from
# --------------------------------------------------------------------------
def read_drawing(run):
    """The drawing as the tool read it: the real sketch module, asked the same
    way the command line asks it (only the working size is ever changed)."""
    from sketch2piece.sketch import analyze

    if "analysis" not in run.cache:
        run.cache["analysis"] = analyze(run.sketch, SketchOptions(work_size=run.work_size))
    return run.cache["analysis"]


def read_stack(run):
    """The piece's drawing with its item drawings stacked on it, as the tool
    read it: the outfit the build saved, the real items and sketch modules."""
    from sketch2piece.items import item_layers
    from sketch2piece.sketch import analyze_layers

    if "stack" not in run.cache:
        outfit = Outfit.model_validate_json((run.out_dir / "outfit.json").read_bytes())
        layers = item_layers(outfit, run.pictures)
        run.cache["stack"] = analyze_layers(run.sketch, layers, SketchOptions(work_size=run.work_size))
    return run.cache["stack"]


def stand_height(report: dict) -> float:
    """How thick the stand is (contracts/shape.py, G8); 0 without a stand."""
    recipe = report["recipe"]
    if recipe["base"] == "none":
        return 0.0
    given = recipe["tuning"]["base_height_mm"]
    return float(given) if given is not None else 0.08 * recipe["tuning"]["height_mm"]


def stand_volume(report: dict, width_px: int) -> float:
    """The room the stand takes (G8): a disc or a square slab of half-width
    R = max(0.5 * base_scale * W, 0.18 * H) under a piece W wide."""
    recipe, tuning = report["recipe"], report["recipe"]["tuning"]
    if recipe["base"] == "none":
        return 0.0
    half_width = max(0.5 * tuning["base_scale"] * width_px * report["stats"]["pixel_mm"], 0.18 * tuning["height_mm"])
    area = math.pi * half_width**2 if recipe["base"] == "disc" else (2 * half_width) ** 2
    return area * stand_height(report)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """For every point the direction its surface faces: the normals of the
    triangles around it, each weighted by the triangle's area, scaled to
    length 1 (contracts/shape.py, "VERTEX NORMALS").  Pointing outward."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    weighted = np.cross(b - a, c - a)  # as long as twice the triangle's area
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], weighted)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(length > 0, length, 1.0)
    signed_volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    return normals if signed_volume >= 0 else -normals


def drawn_box(picture: Path) -> SimpleNamespace:
    """Where the drawing is on its picture, in the picture's own pixels:
    everything that is clearly not paper (the paper is the corner's colour;
    "clearly" as contracts/sketch.py puts it: a colour distance above 48)."""
    pixels = picture_rgb(picture).astype(np.int64)
    ink = np.sqrt(((pixels - pixels[0, 0]) ** 2).sum(axis=2)) > 48
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return SimpleNamespace(
        left=int(columns[0]), right=int(columns[-1]), top=int(rows[0]), bottom=int(rows[-1]),
        width=pixels.shape[1], height=pixels.shape[0],
    )


def flat_areas(pixels: np.ndarray, reach: int) -> np.ndarray:
    """True wherever a picture is one flat colour for ``reach`` pixels all
    round (no channel differs by more than 2 in that neighbourhood)."""
    view = np.lib.stride_tricks.sliding_window_view
    low = high = pixels.astype(np.int64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0), (0, 0)]
        pad[axis] = (reach, reach)
        low = view(np.pad(low, pad, mode="edge"), 2 * reach + 1, axis=axis).min(axis=-1)
        high = view(np.pad(high, pad, mode="edge"), 2 * reach + 1, axis=axis).max(axis=-1)
    return ((high - low) <= 2).all(axis=-1)


def spots_of_the_corners(run, analysis, report) -> SimpleNamespace:
    """For every triangle corner of the built model: where it is, which way
    its surface faces, where it lies on the texture, and the spot of the
    drawing in front of it (contracts/shape.py, "THE SPOT IN FRONT OF A
    POINT"):  col = cx + X / pixel_mm,  row = r_top + (H - Y) / pixel_mm.
    ``across`` and ``down`` are the same spot measured from the left and the
    top edge of the piece's own drawing, in working pixels."""
    assert not any(part["build"] == "skip" for part in report["recipe"]["parts"]), "(no part of these pieces is left out)"
    obj = the_obj(run)
    _, uv = obj_corners(obj)
    normals = vertex_normals(obj.vertices, obj.faces)
    x, y = obj.vertices[obj.faces, 0], obj.vertices[obj.faces, 1]
    pixel_mm = report["stats"]["pixel_mm"]
    everything = analysis.silhouette_bbox
    own = analysis.base_box if analysis.layer_boxes else everything
    across = (own[2] - own[0] + 1) / 2 + x / pixel_mm
    down = (report["recipe"]["tuning"]["height_mm"] - y) / pixel_mm
    column = np.floor(own[0] + across).astype(np.int64)
    row = np.floor(everything[1] + down).astype(np.int64)
    on_the_raster = (column >= 0) & (column < analysis.width) & (row >= 0) & (row < analysis.height)
    return SimpleNamespace(
        x=x, y=y, z=obj.vertices[obj.faces, 2], n_z=normals[obj.faces, 2], uv=uv,
        column=np.clip(column, 0, analysis.width - 1), row=np.clip(row, 0, analysis.height - 1),
        on_the_raster=on_the_raster, across=across, down=down,
    )


def front_showing_the_drawing(run, analysis, report, tolerance: int = 10) -> tuple[int, float]:
    """Does the front of the model show the picture the player drew?

    contracts/shape.py G14(b), checked the way it says - but against the
    ORIGINAL picture file, not against the copy the tool carries along: of
    the triangle corners that lie above the stand, face the viewer
    (n_z >= 0.5) and whose spot of the drawing lies in a region and well
    inside an area the picture shows in one flat colour - how many there are,
    and the share of them at which the texture shows that colour of the
    picture.

    Slack: "well inside" is 8 working pixels here (the contract says more
    than 5), and each channel may differ by ``tolerance`` (the contract allows
    6 between texture and the tool's copy of the picture, and 3 between that
    copy and the original - contracts/sketch.py G12)."""
    assert not analysis.layer_boxes, "(this comparison is for a piece on its own)"
    original = picture_rgb(run.sketch).astype(np.int64)
    ink = drawn_box(run.sketch)
    c0, r0, c1, r1 = analysis.silhouette_bbox
    per_column = (ink.right - ink.left + 1) / (c1 - c0 + 1)  # picture pixels per working pixel
    per_row = (ink.bottom - ink.top + 1) / (r1 - r0 + 1)
    assert per_column == pytest.approx(per_row, rel=0.06), (
        "(the test and the tool do not agree about where the drawing is on its picture: "
        f"{per_column:.3f} against {per_row:.3f} picture pixels per working pixel)"
    )
    flat = flat_areas(original, math.ceil(8 * max(per_column, per_row)))

    corners = spots_of_the_corners(run, analysis, report)
    picture_column = np.floor(ink.left + corners.across * per_column).astype(np.int64)
    picture_row = np.floor(ink.top + corners.down * per_row).astype(np.int64)
    on_the_picture = (
        (picture_column >= 0) & (picture_column < ink.width) & (picture_row >= 0) & (picture_row < ink.height)
    )
    picture_column, picture_row = np.clip(picture_column, 0, ink.width - 1), np.clip(picture_row, 0, ink.height - 1)

    above_the_stand = corners.y > stand_height(report) + report["stats"]["voxel_mm"]
    judged = corners.on_the_raster & on_the_picture & (corners.n_z >= 0.5) & above_the_stand
    judged &= flat[picture_row, picture_column] & (analysis.labels[corners.row, corners.column] > 0)
    texture = picture_rgb(run.out_dir / f"{run.name}_texture.png")
    seen = colours_at(texture, corners.uv[judged])
    drawn = original[picture_row[judged], picture_column[judged]]
    return int(np.count_nonzero(judged)), share((np.abs(seen - drawn) <= tolerance).all(axis=-1))


def reddish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 0] > colours[..., 1] + 40) & (colours[..., 0] > colours[..., 2] + 40)


def more_red_than_anything_else(colours: np.ndarray) -> np.ndarray:
    """True for every shade of the pawn's one colour (also a pale or a dark one)."""
    return (colours[..., 0] > colours[..., 1]) & (colours[..., 0] > colours[..., 2])


def greenish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 1] > colours[..., 0] + 40) & (colours[..., 1] > colours[..., 2] + 40)


def bluish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 2] > colours[..., 0] + 40) & (colours[..., 2] > colours[..., 1] + 40)


def yellowish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 0] > colours[..., 2] + 80) & (colours[..., 1] > colours[..., 2] + 80)


# the colours each drawing was painted with (the black of the character's
# eyes and outline is left out: whether outlines are painted is a setting)
PAINTED = {
    "pawn": {"red": reddish},
    "character": {"green": greenish, "red": reddish},
    "token": {"blue": bluish, "yellow": yellowish},
}


def read_sprites(folder: Path, name: str) -> SimpleNamespace:
    """The sprite sheet of a piece: its description file and its picture."""
    meta = json.loads((folder / f"{name}_sprites.json").read_text(encoding="utf-8"))
    with Image.open(folder / f"{name}_sprites.png") as picture:
        picture_format, mode, size = picture.format, picture.mode, picture.size
        pixels = np.asarray(picture.convert("RGBA"))
    return SimpleNamespace(meta=meta, format=picture_format, mode=mode, size=size, pixels=pixels)


def sprite_frame(sprites, index: int) -> np.ndarray:
    """Frame ``index`` (0-based; left to right, top to bottom) of the sheet."""
    meta = sprites.meta
    row, column = divmod(index, int(meta["columns"]))
    width, height = int(meta["frame_width"]), int(meta["frame_height"])
    return sprites.pixels[row * height : (row + 1) * height, column * width : (column + 1) * width]


def check_sprite_sheet(sprites, name: str, frames: int) -> None:
    """Everything contracts/export.py (E10) says about a sheet of ``frames`` frames."""
    meta = sprites.meta
    assert isinstance(meta, dict) and set(meta) == SPRITE_META_KEYS
    assert meta["image"] == f"{name}_sprites.png"
    columns = math.ceil(math.sqrt(frames))
    rows = math.ceil(frames / columns)
    assert (meta["frames"], meta["columns"], meta["rows"]) == (frames, columns, rows)
    assert meta["step_deg"] == pytest.approx(360.0 / frames)
    width, height = meta["frame_width"], meta["frame_height"]
    assert width == int(width) and width == height and 32 <= width <= 1024, "frames are squares of 32 to 1024 pixels"
    assert 0.0 <= meta["tilt_deg"] <= 90.0
    assert meta["mm_per_pixel"] > 0
    anchor_x, anchor_y = meta["anchor"]
    assert 0 <= anchor_x <= width and 0 <= anchor_y <= height, "the anchor is a pixel inside a frame"
    assert sprites.format == "PNG" and sprites.mode == "RGBA"
    assert sprites.size == (columns * width, rows * height)
    for index in range(frames):
        alpha = sprite_frame(sprites, index)[..., 3]
        assert alpha.max() > 0, f"frame {index} is empty: the piece must be visible in every frame"
        assert alpha.min() == 0, f"frame {index} has no transparent background"
    for index in range(frames, columns * rows):
        assert sprite_frame(sprites, index)[..., 3].max() == 0, f"unused cell {index} must be fully transparent"


# --------------------------------------------------------------------------
# the three pieces, built with the built-in rules
# --------------------------------------------------------------------------
@pytest.mark.parametrize("piece", PIECES)
def test_e2e_build_succeeds_and_says_so_in_plain_words(studio, piece):
    run = the_run(studio, piece)
    assert run.out.strip(), "progress and the summary go to standard output"
    assert TRACEBACK not in run.out and TRACEBACK not in run.err


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_report_lists_every_file_and_every_file_is_there(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    assert set(report["files"]) == ALL_KEYS, "built-in rules: every documented file except response.txt"
    for key, path in report["files"].items():
        path = Path(path)
        assert path.is_absolute(), key
        assert path.is_file() and path.stat().st_size > 0, f"{key}: {path} is missing or empty"
        assert inside(path, run.out_dir), f"{key}: {path} is outside the piece's folder"
    expected = [pattern.format(name=piece) for pattern in EXPORT_FILES] + [
        "recipe.json", "regions.png", "prompt.txt", "reply_schema.json", "report.json"]
    for name in expected:
        assert (run.out_dir / name).is_file(), name
    assert sorted(p.name for p in run.out_dir.iterdir()) == sorted(expected), (
        "the folder holds what the report lists and nothing else"
    )
    assert sorted(Path(path).name for path in report["files"].values()) == sorted(expected)
    assert not (run.out_dir / "response.txt").exists()
    assert report["recipe_origin"] == "baseline"
    assert report["blender_used"] is False
    assert not list(run.out_dir.glob("*.blend"))


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_glb_is_a_valid_binary_gltf_matching_the_report(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    glb = the_glb(run)
    assert glb.magic == b"glTF"
    assert glb.version == 2
    assert glb.length == glb.size, "the length in the GLB header must be the file size"
    assert glb.json_type == b"JSON"
    assert glb.bin_type == b"BIN\x00"
    assert 20 + glb.json_length + 8 + glb.bin_length == glb.size
    assert glb.document["asset"]["version"] == "2.0"
    primitive = glb_primitive(glb)
    accessors = glb.document["accessors"]
    points = accessors[primitive["attributes"]["POSITION"]]["count"]
    # a point is repeated wherever the texture has a seam, so there may be
    # more points in the file than in the model
    assert points >= stats["vertex_count"]
    assert accessors[primitive["attributes"]["NORMAL"]]["count"] == points
    assert accessors[primitive["indices"]]["count"] == 3 * stats["face_count"]
    indices = glb_numbers(glb, primitive["indices"])
    assert int(indices.min()) >= 0 and int(indices.max()) < points


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_glb_carries_its_colours_as_a_texture_packed_inside(studio, piece):
    """ONE file that carries everything: the picture is inside the .glb, the
    model has a place on it for every corner, and there are no per-point
    colours left that would be multiplied into the picture."""
    run = the_run(studio, piece)
    report = load_report(run)
    glb = the_glb(run)
    primitive = glb_primitive(glb)
    attributes = primitive["attributes"]
    assert "TEXCOORD_0" in attributes
    assert "COLOR_0" not in attributes
    accessors = glb.document["accessors"]
    assert accessors[attributes["TEXCOORD_0"]]["count"] == accessors[attributes["POSITION"]]["count"]
    uvs = glb_numbers(glb, attributes["TEXCOORD_0"])
    assert uvs.shape[1] == 2 and float(uvs.min()) >= 0.0 and float(uvs.max()) <= 1.0

    image, png = glb_image(glb)
    assert image.get("mimeType") == "image/png"
    assert "uri" not in image, "never a separate file or a web address"
    assert png[:8] == PNG_SIGNATURE
    packed = glb_texture(glb)
    side = report["recipe"]["tuning"]["texture_size"]
    assert side == 2048, "nothing asked for another texture size"
    assert packed.shape == (side, side, 3), "the texture is a square picture of the size the recipe says"
    beside_the_obj = picture_rgb(run.out_dir / f"{piece}_texture.png")
    assert np.array_equal(packed, beside_the_obj), "the .glb and the .obj must carry the very same picture"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_glb_holds_the_piece_the_report_describes(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    glb = the_glb(run)
    position = glb_primitive(glb)["attributes"]["POSITION"]
    accessor = glb.document["accessors"][position]
    points = glb_numbers(glb, position).astype(np.float64)
    low, high = points.min(axis=0), points.max(axis=0)
    assert accessor["min"] == pytest.approx(low.tolist(), abs=1e-4)
    assert accessor["max"] == pytest.approx(high.tolist(), abs=1e-4)
    # the .glb is Y-up and in millimetres, like the model itself
    assert (high - low).tolist() == pytest.approx(report["stats"]["size_mm"], rel=1e-4, abs=1e-3)
    assert abs(low[1]) <= 0.011 * HEIGHTS[piece], "the piece stands on the ground"
    assert high[1] - low[1] == pytest.approx(HEIGHTS[piece], rel=0.011)


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_texture_shows_the_colours_of_the_drawing(studio, piece):
    """The picture wrapped onto the model is painted in the drawing's colours,
    and the places the model takes its colours from show every one of them."""
    run = the_run(studio, piece)
    glb = the_glb(run)
    texture = glb_texture(glb)
    on_the_model = colours_at(texture, glb_corner_uvs(glb))
    for colour, looks_like in PAINTED[piece].items():
        assert looks_like(texture).any(), f"no {colour} anywhere in the texture"
        assert looks_like(on_the_model).any(), f"no part of the model shows the drawing's {colour}"
    if piece == "pawn":
        report = load_report(run)
        assert report["recipe"]["base"] == "none"  # (so there is no stand in another colour)
        # (not every single corner: where the texture shows the player's own picture
        # the very edge of the drawing may carry a little of the paper's white)
        assert share(more_red_than_anything_else(on_the_model)) >= 0.9, "the pawn was drawn in one red colour"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_obj_comes_with_its_material_file_and_texture_picture(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    obj = the_obj(run)
    assert len(obj.vertices) == stats["vertex_count"]
    assert len(obj.faces) == stats["face_count"]
    assert f"mtllib {piece}.mtl" in obj.other, "the .obj must name its material file"
    assert any(line.startswith("usemtl ") for line in obj.other), "the .obj must switch its material on"
    assert len(obj.uvs) > 0, "no texture coordinates (vt lines) in the .obj"
    for words in obj.corners:
        assert len(words) == 3 and all(len(word) == 2 and word[0] and word[1] for word in words), (
            f"face lines are written 'f a/ta b/tb c/tc', found {words}"
        )
    assert obj.faces.min() >= 0 and obj.faces.max() < len(obj.vertices)
    assert obj.face_uvs.min() >= 0 and obj.face_uvs.max() < len(obj.uvs)
    assert float(obj.uvs.min()) >= 0.0 and float(obj.uvs.max()) <= 1.0

    material = (run.out_dir / f"{piece}.mtl").read_text(encoding="utf-8")
    pictures = [line.split()[-1] for line in material.splitlines() if line.strip().startswith("map_Kd")]
    assert pictures == [f"{piece}_texture.png"], "the material file must name the texture picture next to it"
    with Image.open(run.out_dir / f"{piece}_texture.png") as picture:
        assert picture.format == "PNG"
        assert picture.size == (2048, 2048)


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_obj_and_glb_wrap_the_same_picture_the_same_way(studio, piece):
    """Two programs opening the two files must see the same painted piece.
    (Compared without relying on the order of the triangles.)"""
    run = the_run(studio, piece)
    texture = picture_rgb(run.out_dir / f"{piece}_texture.png")
    _, from_obj = obj_corners(the_obj(run))
    from_glb = glb_corner_uvs(the_glb(run))
    assert from_obj.shape == from_glb.shape
    for label, value in (
        ("u", lambda uv: uv[..., 0].mean()),
        ("v", lambda uv: uv[..., 1].mean()),
        ("u * v", lambda uv: (uv[..., 0] * uv[..., 1]).mean()),
        ("v * v", lambda uv: (uv[..., 1] ** 2).mean()),
    ):
        assert value(from_obj) == pytest.approx(value(from_glb), abs=2e-4), (
            f"the average of {label} over all corners differs between the .obj and the .glb "
            "(the .obj counts v from the bottom, the .glb from the top)"
        )
    seen_obj = colours_at(texture, from_obj).reshape(-1, 3)
    seen_glb = colours_at(texture, from_glb).reshape(-1, 3)
    for colour, looks_like in PAINTED[piece].items():
        assert share(looks_like(seen_obj)) == pytest.approx(share(looks_like(seen_glb)), abs=0.005), colour


@pytest.mark.parametrize("piece", ("character", "token"))
def test_e2e_front_of_the_model_shows_the_drawing_itself(studio, piece):
    """Wherever the model faces the viewer the texture shows the player's own
    picture at that spot (contracts/shape.py G14(b)).  Both drawings are flat
    colours over large areas, which is what the rule is checked on."""
    run = the_run(studio, piece)
    judged, showing = front_showing_the_drawing(run, read_drawing(run), load_report(run))
    assert judged >= 300, f"only {judged} corners of the model could be compared with the drawing"
    assert showing >= 0.85, f"only {showing:.0%} of the front shows the colour the drawing has at that spot"


@pytest.mark.parametrize("piece", ("character", "token"))
def test_e2e_colour_per_point_is_a_colour_of_the_drawing(studio, piece):
    """The .ply / .obj colour per point stays the simplified copy for programs
    that cannot show a texture: only colours the drawing was painted with, or
    the stand's (the black of eyes and outline included)."""
    run = the_run(studio, piece)
    colours = np.rint(np.array(the_obj(run).colors, dtype=np.float64) * 255.0).astype(np.int64)
    assert len(colours) == load_report(run)["stats"]["vertex_count"]
    for colour, looks_like in PAINTED[piece].items():
        assert looks_like(colours).any(), f"no point of the model carries the drawing's {colour}"
    assert len(np.unique(colours, axis=0)) <= 33, "more colours per point than a drawing has regions"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_stl_size_matches_the_face_count(studio, piece):
    run = the_run(studio, piece)
    faces = load_report(run)["stats"]["face_count"]
    data = (run.out_dir / f"{piece}.stl").read_bytes()
    assert len(data) == 84 + 50 * faces
    assert struct.unpack_from("<I", data, 80)[0] == faces


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_ply_header_matches_the_report(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    head = (run.out_dir / f"{piece}.ply").read_bytes()[:2000]
    assert head.startswith(b"ply")
    assert b"format binary_little_endian" in head
    assert f"element vertex {stats['vertex_count']}".encode() in head
    assert f"element face {stats['face_count']}".encode() in head


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_preview_is_a_square_picture_of_four_views(studio, piece):
    run = the_run(studio, piece)
    with Image.open(run.out_dir / "preview.png") as picture:
        assert picture.format == "PNG"
        width, height = picture.size
        colours = picture.convert("RGB").getcolors(maxcolors=1 << 24)
    # twice the preview size each way; the allowed preview sizes are 64 .. 2048
    assert width == height and width % 2 == 0 and 128 <= width <= 4096, (width, height)
    assert colours is None or len(colours) > 1, "the preview is one flat colour: nothing was drawn"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_viewer_is_one_page_that_loads_nothing_from_the_internet(studio, piece):
    run = the_run(studio, piece)
    page = (run.out_dir / "viewer.html").read_text(encoding="utf-8")
    assert "http://" not in page and "https://" not in page
    assert "<html" in page.lower()
    assert "webgl" in page.lower(), "the page draws with the browser's built-in WebGL"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_sprite_sheet_shows_the_piece_from_sixteen_directions(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    assert Path(report["files"]["sprites"]).name == f"{piece}_sprites.png"
    assert Path(report["files"]["sprites_meta"]).name == f"{piece}_sprites.json"
    sprites = read_sprites(run.out_dir, piece)
    check_sprite_sheet(sprites, piece, 16)
    assert (sprites.meta["columns"], sprites.meta["rows"]) == (4, 4)
    assert sprites.meta["step_deg"] == pytest.approx(22.5)

    # The piece is drawn in the drawing's colours ...
    visible = sprites.pixels[sprites.pixels[..., 3] == 255][:, :3].astype(np.int64)
    assert len(visible), "nothing in the sprite sheet is fully opaque"
    for colour, looks_like in PAINTED[piece].items():
        if colour == "yellow":
            continue  # (shading may tint a small bright symbol; the big areas are enough here)
        assert looks_like(visible).any(), f"no {colour} in the sprite sheet"

    # ... at a believable size: the scale written in the description file
    # turns the picture of the piece back into about its real height.
    # (How exactly the scale is measured is not laid down, so only the order
    # of magnitude is checked - it must be millimetres per pixel, not the
    # other way round.)
    width_mm, height_mm, depth_mm = report["stats"]["size_mm"]
    tilt = math.radians(sprites.meta["tilt_deg"])
    rows_used = np.flatnonzero(sprite_frame(sprites, 0)[..., 3].max(axis=1) > 0)
    drawn_mm = (rows_used[-1] - rows_used[0] + 1) * sprites.meta["mm_per_pixel"]
    least = height_mm * math.cos(tilt)
    most = least + math.hypot(width_mm, depth_mm) * math.sin(tilt)
    assert 0.5 * least <= drawn_mm <= 2.0 * most + 2.0, (drawn_mm, least, most)


def test_e2e_sprite_frames_differ_as_the_camera_walks_round_the_character(studio):
    """Front (two eyes, both wings), side and back are different pictures."""
    run = the_run(studio, "character")
    sprites = read_sprites(run.out_dir, "character")
    front, side, back = (sprite_frame(sprites, index) for index in (0, 4, 8))
    assert not np.array_equal(front, side), "the front view and the side view are the same picture"
    assert not np.array_equal(front, back), "the front view and the back view are the same picture"
    # seen from the side the piece is narrower than seen from the front: the
    # wings stick out left and right, and nothing is as deep as that is wide
    report = load_report(run)
    width_mm, _, depth_mm = report["stats"]["size_mm"]
    if depth_mm < 0.95 * width_mm:
        def columns_used(frame):
            return int(np.count_nonzero(frame[..., 3].max(axis=0) > 0))

        assert columns_used(side) < columns_used(front)


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_regions_picture_and_prompt_are_there_for_the_user(studio, piece):
    run = the_run(studio, piece)
    with Image.open(run.out_dir / "regions.png") as picture:
        assert picture.format == "PNG"
        assert max(picture.size) <= 512
    prompt = (run.out_dir / "prompt.txt").read_text(encoding="utf-8")
    assert WORDS[piece] in prompt, "prompt.txt shows exactly what a model would be asked"
    everything, _ = region_ids_named(prompt, "anything")
    assert 1 in everything, "the prompt lists the regions by number"
    schema = json.loads((run.out_dir / "reply_schema.json").read_text(encoding="utf-8"))
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"subject", "style", "thickness", "base", "back", "parts"}


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_model_is_closed_and_the_report_says_so(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    obj = the_obj(run)
    assert len(obj.vertices) == stats["vertex_count"]
    assert len(obj.faces) == stats["face_count"]
    # every edge (a pair of point numbers) must be used by exactly two triangles
    ends = np.concatenate([obj.faces[:, [0, 1]], obj.faces[:, [1, 2]], obj.faces[:, [2, 0]]])
    ends.sort(axis=1)
    _, uses = np.unique(ends, axis=0, return_counts=True)
    loose = int(np.count_nonzero(uses != 2))
    assert loose == 0, f"{loose} edges are not shared by exactly two triangles: the surface is not closed"
    assert stats["watertight"] is True, "report.json must say the model is watertight"
    assert stats["volume_mm3"] > 0
    assert stats["components"] >= 1


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_report_tells_how_big_a_pixel_of_the_drawing_became(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    stats = report["stats"]
    step = report["recipe"]["tuning"]["mesh_step"]
    assert step == 2, "nothing asked for another mesh step"
    assert stats["pixel_mm"] > 0 and stats["voxel_mm"] > 0
    # the building grid is never coarser than asked for (it may be finer for a small drawing)
    assert stats["voxel_mm"] <= step * stats["pixel_mm"] * 1.011
    # no working pixel can be bigger than the piece is tall, and the drawing
    # is at most as many working pixels tall as the working size
    work_size = int(SIZE[piece][1]) if SIZE[piece] else 256
    assert stats["pixel_mm"] < HEIGHTS[piece]
    assert stats["pixel_mm"] * work_size >= 0.6 * HEIGHTS[piece]


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_model_has_the_requested_height_and_stands_on_the_ground(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    wanted = HEIGHTS[piece]
    assert report["recipe"]["tuning"]["height_mm"] == wanted
    assert report["stats"]["size_mm"][1] == pytest.approx(wanted, rel=0.01)
    vertices = the_obj(run).vertices
    xs, ys, zs = vertices[:, 0], vertices[:, 1], vertices[:, 2]  # OBJ is written Y-up, like the model itself
    assert ys.max() - ys.min() == pytest.approx(wanted, rel=0.011)
    assert abs(ys.min()) <= 0.011 * wanted, "the lowest point of the piece is at height 0"
    assert xs.min() < 0 < xs.max() and zs.min() < 0 < zs.max(), "the piece is centred"


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_description_decides_the_style(studio, piece):
    run = the_run(studio, piece)
    recipe = Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes())
    assert recipe.style.value == EXPECTED_STYLE[piece]
    assert recipe.subject == WORDS[piece]
    assert Recipe.model_validate(load_report(run)["recipe"]) == recipe


def test_e2e_pawn_is_round_and_keeps_its_one_colour(studio):
    run = the_run(studio, "pawn")
    report = load_report(run)
    recipe = report["recipe"]
    assert (recipe["thickness"], recipe["base"], recipe["back"]) == ("round", "none", "mirror")
    width, _, depth = report["stats"]["size_mm"]
    if not recipe["parts"]:
        assert depth == pytest.approx(width, rel=0.10), "a pawn is as deep as it is wide"
    colors = the_obj(run).colors
    assert colors and all(r > g and r > b for r, g, b in colors), "the pawn was drawn in one red colour"


def test_e2e_token_is_a_flat_slab(studio):
    run = the_run(studio, "token")
    report = load_report(run)
    assert (report["recipe"]["thickness"], report["recipe"]["base"]) == ("flat", "none")
    width, _, depth = report["stats"]["size_mm"]
    assert depth < width, "a flat token is thinner than it is wide"


def test_e2e_character_stands_on_a_disc(studio):
    run = the_run(studio, "character")
    report = load_report(run)
    assert report["recipe"]["base"] == "disc"
    width, height, depth = report["stats"]["size_mm"]
    # the stand's half-width is at least 0.18 x the height, so the piece is
    # at least 1.9 x that wide and deep
    assert width >= 1.9 * 0.18 * height * 0.99
    assert depth >= 1.9 * 0.18 * height * 0.99


# --------------------------------------------------------------------------
# the same character with a model's reply, and rebuilt from the saved recipe
# --------------------------------------------------------------------------
def test_e2e_model_reply_from_a_file_is_used(studio):
    run = the_run(studio, "character_reply")
    report = load_report(run)
    assert report["recipe_origin"] == "model"
    assert set(report["files"]) == (ALL_KEYS - SPRITE_KEYS) | {"response"}
    recipe = Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes())
    assert recipe.subject == "winged monster"
    assert len(recipe.parts) == 1
    wings = recipe.parts[0]
    assert wings.name == "wings"
    assert wings.build.value == "slab" and wings.thickness.value == "thin" and wings.layer.value == "back"
    assert sorted(wings.regions) == sorted(studio.wing_ids)
    saved_reply = (run.out_dir / "response.txt").read_text(encoding="utf-8")
    assert saved_reply.replace("\r", "").strip() == run.reply_text.strip(), "response.txt is what the model answered"
    assert report["stats"]["size_mm"][1] == pytest.approx(HEIGHTS["character"], rel=0.01)
    assert report["stats"]["watertight"] is True


def test_e2e_sprites_0_writes_no_sprite_files(studio):
    run = the_run(studio, "character_reply")  # built with --sprites 0
    report = load_report(run)
    assert not SPRITE_KEYS & set(report["files"])
    assert not (run.out_dir / "character_sprites.png").exists()
    assert not (run.out_dir / "character_sprites.json").exists()
    assert not [p.name for p in run.out_dir.iterdir() if "sprite" in p.name.lower()]
    # everything else is still made, texture and all
    for pattern in EXPORT_FILES:
        name = pattern.format(name="character")
        if "sprites" not in name:
            assert (run.out_dir / name).is_file() and (run.out_dir / name).stat().st_size > 0, name
    assert "TEXCOORD_0" in glb_primitive(the_glb(run))["attributes"]
    # and the build that did not say --sprites 0 has them
    assert SPRITE_KEYS <= set(load_report(the_run(studio, "character"))["files"])


def test_e2e_model_reply_changes_the_piece(studio):
    plain = load_report(the_run(studio, "character"))
    winged = load_report(the_run(studio, "character_reply"))
    assert winged["recipe"]["parts"] != plain["recipe"]["parts"] or winged["recipe"]["subject"] != plain["recipe"]["subject"]
    for report in (plain, winged):
        assert report["stats"]["face_count"] >= 4 and report["stats"]["volume_mm3"] > 0


def test_e2e_rebuilding_from_the_saved_recipe_gives_the_same_piece(studio):
    first = the_run(studio, "character")
    again = the_run(studio, "character_again")
    first_report, again_report = load_report(first), load_report(again)
    assert again_report["recipe_origin"] == "file"
    assert again_report["recipe"] == first_report["recipe"]
    assert again_report["stats"]["face_count"] == first_report["stats"]["face_count"]
    assert again_report["stats"]["vertex_count"] == first_report["stats"]["vertex_count"]
    assert set(again_report["files"]) == ALL_KEYS
    different = [
        name
        for name in (pattern.format(name="character") for pattern in EXPORT_FILES)
        if (again.out_dir / name).read_bytes() != (first.out_dir / name).read_bytes()
    ]
    assert not different, f"the same drawing and the same recipe must give the same files; these differ: {different}"
    assert not (again.out_dir / "response.txt").exists()


# --------------------------------------------------------------------------
# --mesh-step: how fine the surface is
# --------------------------------------------------------------------------
def test_e2e_mesh_step_4_gives_fewer_triangles_than_mesh_step_1(studio):
    fine_run, coarse_run = the_run(studio, "pawn_fine"), the_run(studio, "pawn_coarse")
    fine, coarse = load_report(fine_run), load_report(coarse_run)
    assert fine["recipe"]["tuning"]["mesh_step"] == 1
    assert coarse["recipe"]["tuning"]["mesh_step"] == 4
    assert coarse["stats"]["face_count"] < fine["stats"]["face_count"]
    assert coarse["stats"]["vertex_count"] < fine["stats"]["vertex_count"]
    for run, report, step in ((fine_run, fine, 1), (coarse_run, coarse, 4)):
        stats = report["stats"]
        assert Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes()).tuning.mesh_step == step
        # the drawing is tall enough for the grid to be exactly as asked
        assert stats["voxel_mm"] == pytest.approx(step * stats["pixel_mm"], rel=0.011)
        assert stats["watertight"] is True
        assert stats["size_mm"][1] == pytest.approx(HEIGHTS["pawn"], rel=0.01)
        glb = the_glb(run)
        assert glb.document["accessors"][glb_primitive(glb)["indices"]]["count"] == 3 * stats["face_count"]
    assert coarse["stats"]["voxel_mm"] > 3.0 * fine["stats"]["voxel_mm"]


def test_e2e_a_coarse_surface_keeps_the_full_size_texture(studio):
    """The colours stay sharp whatever the mesh step: they live in the
    texture picture, which keeps its size."""
    for key in ("pawn_fine", "pawn_coarse"):
        run = the_run(studio, key)
        report = load_report(run)
        assert set(report["files"]) == {"glb", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"}
        assert not list(run.out_dir.glob("*.mtl")) and not list(run.out_dir.glob("*_texture.png"))
        texture = glb_texture(the_glb(run))
        side = report["recipe"]["tuning"]["texture_size"]
        assert texture.shape == (side, side, 3) and side == 2048
        on_the_model = colours_at(texture, glb_corner_uvs(the_glb(run)))
        assert share(more_red_than_anything_else(on_the_model)) >= 0.9, "the pawn was drawn in one red colour"


# --------------------------------------------------------------------------
# the installed command: python -m sketch2piece
# --------------------------------------------------------------------------
def _python_m(args, cwd: Path) -> subprocess.CompletedProcess:
    project = Path(contracts.__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "sketch2piece", *args],
        cwd=cwd, env=env, capture_output=True, timeout=300, stdin=subprocess.DEVNULL,
    )


def test_e2e_python_m_sketch2piece_builds_into_out_name_by_default(studio, tmp_path):
    done = _python_m(
        ["build", "--sketch", str(studio.sketches["token"]), "--desc", WORDS["token"], "--work-size", "40",
         "--blender", "off", "--formats", "glb,stl", "--sprites", "5"],
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert TRACEBACK.encode() not in done.stdout + done.stderr
    assert done.stdout.strip(), "progress and the summary go to standard output"
    folder = tmp_path / "out" / "token"
    expected = ["token.glb", "token.stl", "token_sprites.png", "token_sprites.json", "preview.png", "viewer.html",
                "recipe.json", "regions.png", "prompt.txt", "reply_schema.json", "report.json"]
    for name in expected:
        assert (folder / name).is_file() and (folder / name).stat().st_size > 0, name
    assert sorted(p.name for p in folder.iterdir()) == sorted(expected), (
        "no .obj was asked for, so neither it nor its two companion files are written"
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]
    # five frames: three columns, two rows, the last cell left empty
    sprites = read_sprites(folder, "token")
    check_sprite_sheet(sprites, "token", 5)
    assert (sprites.meta["columns"], sprites.meta["rows"]) == (3, 2)


def test_e2e_python_m_sketch2piece_check(tmp_path):
    done = _python_m(["check"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert done.stdout.strip()
    assert TRACEBACK.encode() not in done.stdout + done.stderr


def test_e2e_python_m_sketch2piece_refuses_nonsense_without_a_traceback(tmp_path):
    for args in (["frobnicate"], ["build"], ["build", "--sketch", str(tmp_path / "missing.png")],
                 ["build", "--sketch", str(tmp_path / "missing.png"), "--sprites", "65"],
                 ["build", "--sketch", str(tmp_path / "missing.png"), "--mesh-step", "0"]):
        done = _python_m(args, cwd=tmp_path)
        assert TRACEBACK.encode() not in done.stdout + done.stderr, args
        assert done.stderr.strip(), f"{args}: the problem must be explained on standard error"


def test_e2e_description_in_another_alphabet_does_not_crash_the_command(studio, tmp_path):
    """Printing the summary must not fall over when the console cannot show
    the description's letters (a common situation on Windows)."""
    words = "\u7dd1\u306e\u30c9\u30e9\u30b4\u30f3 \u0437\u0435\u043b\u0451\u043d\u044b\u0439 \u0434\u0440\u0430\u043a\u043e\u043d"
    out = tmp_path / "dragon"
    done = _python_m(
        ["build", "--sketch", str(studio.sketches["pawn"]), "--desc", words, "--out", str(out), "--name", "dragon",
         "--work-size", "40", "--blender", "off", "--formats", "glb", "--sprites", "0"],
        cwd=tmp_path,
    )
    assert TRACEBACK.encode() not in done.stdout + done.stderr, done.stderr.decode(errors="replace")[-800:]
    assert done.returncode in (0, 1), done.returncode
    assert (out / "dragon.glb").is_file() and (out / "report.json").is_file(), "the piece itself must have been built"
    recipe = Recipe.model_validate_json((out / "recipe.json").read_bytes())
    assert recipe.subject == words


# ==========================================================================
# revision 3 - real drawings from examples/
# ==========================================================================
def words_of(picture: Path) -> str:
    """The description that comes with an example drawing (its .txt file)."""
    return picture.with_suffix(".txt").read_text(encoding="utf-8").strip()


def borrow(picture: Path, folder: Path) -> Path:
    """A copy of an example drawing (and its words) in the temporary folder."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(picture.with_suffix(".txt"), folder / picture.with_suffix(".txt").name)
    return Path(shutil.copyfile(picture, folder / picture.name))


def run_build(root: Path, key: str, sketch: Path, name: str, *extra: str) -> SimpleNamespace:
    """One build through ``main``; the files go to ``root/out/<key>``."""
    out = root / "out" / key
    (root / "current_folder").mkdir(exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root / "current_folder")
        run = run_cli(["build", "--sketch", str(sketch), "--out", str(out), "--name", name, "--blender", "off", *extra])
    run.out_dir, run.name, run.piece, run.cache = out, name, key, {}
    run.sketch = sketch
    run.work_size = int(extra[extra.index("--work-size") + 1]) if "--work-size" in extra else 256
    return run


def built(runs: dict, key: str) -> SimpleNamespace:
    assert key in runs, f"the build {key!r} could not be started: an earlier build left nothing to work from"
    run = runs[key]
    assert run.error is None, f"main raised {run.error!r} for {run.argv}"
    assert run.code == 0, f"build {key!r} returned {run.code}\nstdout: {run.out[-800:]}\nstderr: {run.err[-800:]}"
    assert TRACEBACK not in run.out and TRACEBACK not in run.err
    return run


def corner_points(run) -> SimpleNamespace:
    """Every triangle corner of the built model: where it is, and the colour
    the texture shows there."""
    obj = the_obj(run)
    _, uv = obj_corners(obj)
    texture = picture_rgb(run.out_dir / f"{run.name}_texture.png")
    points = obj.vertices[obj.faces]
    return SimpleNamespace(x=points[..., 0], y=points[..., 1], z=points[..., 2], colour=colours_at(texture, uv))


def cyanish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 1] > colours[..., 0] + 80) & (colours[..., 2] > colours[..., 0] + 80)


def brownish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 0] > colours[..., 1] + 30) & (colours[..., 1] > colours[..., 2] + 30)


def magentaish(colours: np.ndarray) -> np.ndarray:
    return (colours[..., 0] > colours[..., 1] + 80) & (colours[..., 2] > colours[..., 1] + 80)


# --------------------------------------------------------------------------
# finger doodles: the piece is what the player drew
# --------------------------------------------------------------------------
GALLERY = {"cat": (), "mushroom": ("--work-size", "128"), "house": ("--work-size", "128")}


@pytest.fixture(scope="module")
def gallery(tmp_path_factory):
    """Three of the example doodles, built with nothing but the drawing and
    its few words (the cat exactly as it comes, the others at a smaller
    working size to keep the tests quick)."""
    root = tmp_path_factory.mktemp("doodles")
    runs = {}
    for key, size in GALLERY.items():
        picture = borrow(DOODLES / f"{key}.png", root / "drawings")
        runs[key] = run_build(root, key, picture, key, "--desc", words_of(picture), "--formats", "glb,obj",
                              "--sprites", "0", *size)
    return SimpleNamespace(root=root, runs=runs)


@pytest.mark.parametrize("doodle", GALLERY)
def test_e2e_doodle_builds_a_closed_model_with_its_files(gallery, doodle):
    run = built(gallery.runs, doodle)
    report = load_report(run)
    assert set(report["files"]) == {
        "glb", "obj", "mtl", "texture", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"
    }
    for key, path in report["files"].items():
        assert Path(path).is_file() and Path(path).stat().st_size > 0, key
    assert report["recipe_origin"] == "baseline"
    assert report["recipe"]["subject"] == words_of(run.sketch)
    assert report["stats"]["watertight"] is True and report["stats"]["volume_mm3"] > 0
    assert report["stats"]["size_mm"][1] == pytest.approx(report["recipe"]["tuning"]["height_mm"], rel=0.011)
    assert run.sketch.read_bytes() == (DOODLES / f"{doodle}.png").read_bytes(), "the drawing itself must be left alone"


@pytest.mark.parametrize("doodle", GALLERY)
def test_e2e_doodle_front_shows_what_the_player_drew(gallery, doodle):
    """Fidelity: looking at the model from the front one sees the drawing.
    The texture at the front-facing corners is compared with the player's own
    picture at the spot of the drawing in front of each corner
    (contracts/shape.py G14(b)): wherever the picture is one flat colour, the
    model shows that colour."""
    run = built(gallery.runs, doodle)
    judged, showing = front_showing_the_drawing(run, read_drawing(run), load_report(run))
    assert judged >= 100, f"only {judged} corners of the model could be compared with the drawing"
    assert showing >= 0.85, f"only {showing:.0%} of the front shows the colour the drawing has at that spot"


QUILT_COLOURS = (
    (200, 30, 30), (30, 150, 50), (30, 60, 200), (240, 200, 40),
    (150, 40, 170), (30, 170, 190), (240, 130, 30), (110, 70, 30),
    (30, 30, 30), (130, 130, 130), (240, 130, 170), (150, 210, 90),
)
"""Twelve clearly different colours - more than the region map is reduced to
(``SketchOptions.max_colors`` is 8)."""


def draw_quilt(path: Path) -> Path:
    """A square of twelve patches (four across, three down), each one flat colour."""
    image = Image.new("RGB", (300, 300), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    for number, colour in enumerate(QUILT_COLOURS):
        left, top = 30 + 60 * (number % 4), 30 + 80 * (number // 4)
        pen.rectangle([left, top, left + 59, top + 79], fill=colour)
    image.save(path)
    return path


@pytest.fixture(scope="module")
def quilt(tmp_path_factory):
    root = tmp_path_factory.mktemp("quilt")
    (root / "drawings").mkdir()
    picture = draw_quilt(root / "drawings" / "quilt.png")
    run = run_build(root, "quilt", picture, "quilt", "--desc", "a patchwork quilt", "--formats", "glb,obj",
                    "--sprites", "0", "--work-size", "128")
    return SimpleNamespace(root=root, runs={"quilt": run})


def test_e2e_front_keeps_every_colour_the_player_used(quilt):
    """Fidelity over tidiness: a drawing with twelve flat colours.  The region
    map is reduced to eight colours at most, so a model painted with region
    colours would show four patches in a colour nobody drew.  The front of
    the model shows the picture itself (contracts/shape.py G14(b)): all twelve
    colours, each where it was drawn."""
    run = built(quilt.runs, "quilt")
    report = load_report(run)
    judged, showing = front_showing_the_drawing(run, read_drawing(run), report)
    assert judged >= 300, f"only {judged} corners of the model could be compared with the drawing"
    assert showing >= 0.85, f"only {showing:.0%} of the front shows the colour the drawing has at that spot"

    # ... and patch by patch: each colour is found on the front, in its own patch
    scale = (report["recipe"]["tuning"]["height_mm"] - stand_height(report)) / 240.0  # (the quilt is 240 pixels high)
    corners = corner_points(run)
    front = corners.z > 0
    missing = []
    for number, colour in enumerate(QUILT_COLOURS):
        middle_x = (60 * (number % 4) + 30 - 120) * scale
        middle_y = report["recipe"]["tuning"]["height_mm"] - (80 * (number // 4) + 40) * scale
        here = front & (np.abs(corners.x - middle_x) <= 12 * scale) & (np.abs(corners.y - middle_y) <= 12 * scale)
        same = (np.abs(corners.colour[here] - np.array(colour)) <= 12).all(axis=-1)
        if not np.count_nonzero(here) or share(same) < 0.8:
            missing.append(colour)
    assert not missing, f"these colours of the drawing are not on the model where they were drawn: {missing}"


def test_e2e_doodle_cat_is_one_solid_piece(gallery):
    """The cat's head outline is not quite closed at the bottom.  The head
    still counts as closed (contracts/sketch.py G13), so the piece is ONE
    lump: head, ears, whiskers and stand all hang together."""
    report = load_report(built(gallery.runs, "cat"))
    assert report["stats"]["components"] == 1, (
        f"the cat came out in {report['stats']['components']} separate pieces instead of one solid piece"
    )
    assert report["stats"]["watertight"] is True


def paper_coloured(analysis) -> list:
    """The regions that have the paper's own colour: areas the drawing closes
    off without filling them in (the inside of the cat's head)."""
    paper = np.array(analysis.background_color, dtype=np.int64)
    return [region for region in analysis.regions if np.abs(np.array(region.color, dtype=np.int64) - paper).max() <= 30]


def test_e2e_doodle_cat_head_is_filled_and_not_a_wire_loop(gallery):
    run = built(gallery.runs, "cat")
    report = load_report(run)
    analysis = read_drawing(run)
    pixel_mm = report["stats"]["pixel_mm"]
    closed_off = paper_coloured(analysis)
    assert closed_off, "the inside of the cat's head was not read as part of the drawing"
    head = max(closed_off, key=lambda region: region.area_px)
    box = analysis.silhouette_bbox
    assert head.area_px >= 0.1 * (box[2] - box[0] + 1) * (box[3] - box[1] + 1), "the head's inside is far too small"

    # 1. Volume.  Built from the strokes alone - a wire loop with ears and
    #    whiskers - the piece could not hold more than every inked pixel made
    #    12 working pixels deep (no stroke of this drawing is that wide).  A
    #    filled head holds many times that.
    inked = sum(region.area_px for region in analysis.regions if region not in closed_off)
    wire_at_most = inked * 12 * pixel_mm**3
    solid = report["stats"]["volume_mm3"] - stand_volume(report, box[2] - box[0] + 1)
    assert solid >= 3 * wire_at_most, (
        f"the piece (without its stand) holds {solid:.0f} mm3 - no more than a wire loop of the strokes "
        f"(at most {wire_at_most:.0f} mm3) would: the head is not filled"
    )

    # 2. The middle of the head: there is surface in front and behind, and the
    #    piece is deeper there than any stroke is wide.
    corners = spots_of_the_corners(run, analysis, report)
    radius = 0.15 * math.sqrt(head.area_px / math.pi)
    near = np.hypot(corners.column - head.centroid[0], corners.row - head.centroid[1]) <= radius
    near &= corners.on_the_raster
    assert np.count_nonzero(near & (corners.n_z >= 0.5)) >= 10, "no front surface in the middle of the cat's head"
    assert np.count_nonzero(near & (corners.n_z <= -0.5)) >= 10, "no back surface in the middle of the cat's head"
    depth = corners.z[near].max() - corners.z[near].min()
    assert depth >= 12 * pixel_mm, f"the middle of the head is only {depth:.1f} mm deep"


def test_e2e_doodle_cat_report_says_an_opening_was_treated_as_closed(gallery):
    report = load_report(built(gallery.runs, "cat"))
    about_the_drawing = [w for w in report["warnings"] if w.startswith("sketch:")]
    assert any("opening" in w.lower() or "closed" in w.lower() for w in about_the_drawing), (
        f"no warning says that an opening in an outline was treated as closed: {report['warnings']}"
    )


# --------------------------------------------------------------------------
# items: the example dragon picks things up
# --------------------------------------------------------------------------
DRAGON_HEIGHT = 50.0
WARDROBE_SIZE = ("--work-size", "128")
WARDROBE_KEYS = {"glb", "obj", "mtl", "texture", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"}
WARDROBE_FILES = ["dragon.glb", "dragon.obj", "dragon.mtl", "dragon_texture.png", "preview.png", "viewer.html",
                  "recipe.json", "regions.png", "prompt.txt", "reply_schema.json", "report.json"]

HELMET = SimpleNamespace(left=90, top=30, right=150, bottom=62, colour=(40, 80, 220))
"""Drawn on a see-through copy of the dragon's own canvas: on its head,
sticking out a little above it."""
SWORD = SimpleNamespace(width=60, height=200, left=14, top=10, right=46, bottom=190, x=1.0, y=0.5, scale=0.5)
"""A picture of its own on white paper (60 x 200): a cyan blade over a brown
grip.  Put beside the dragon at half the canvas's height, with its middle on
the canvas's right edge: half of it lies on the narrow strip of paper right of
the dragon, the other half sticks out of the canvas - and "whatever ends up
outside the canvas is kept, not cut off" (contracts/sketch.py, SketchLayer)."""
SWORD_SHAPES = ((22, SWORD.top, 38, 150), (SWORD.left, 150, SWORD.right, SWORD.bottom))
"""The two shapes painted on the sword's picture - the blade, then the grip -
as (left, top, right, bottom), every edge included."""
SWORD_BESIDE =SimpleNamespace(**{**vars(SWORD), "x": 1.05})
"""The same sword held a little farther out: now ALL of it lies beyond the
canvas's right edge, beside the picture - and "an extra placed wholly beside,
above or below the base picture is kept and shown there" (contracts/sketch.py,
A6 and SketchLayer)."""
POLE = SimpleNamespace(width=40, height=400, left=14, top=10, right=26, bottom=390, x=0.99, y=0.19, scale=1.6)
"""A picture of its own (40 x 400): one magenta pole.  Placed so that it
stands next to the dragon and reaches far above its head."""


def paint_items(folder: Path, canvas: SimpleNamespace) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    helmet = Image.new("RGBA", (canvas.width, canvas.height), (0, 0, 0, 0))
    ImageDraw.Draw(helmet).rectangle([HELMET.left, HELMET.top, HELMET.right, HELMET.bottom], fill=(*HELMET.colour, 255))
    helmet.save(folder / "helmet.png")
    sword = Image.new("RGB", (SWORD.width, SWORD.height), (255, 255, 255))
    pen = ImageDraw.Draw(sword)
    blade, grip = SWORD_SHAPES
    pen.rectangle(list(blade), fill=(30, 190, 210))
    pen.rectangle(list(grip), fill=(120, 70, 20))
    sword.save(folder / "my sword.png")
    pole = Image.new("RGB", (POLE.width, POLE.height), (255, 255, 255))
    ImageDraw.Draw(pole).rectangle([POLE.left, POLE.top, POLE.right, POLE.bottom], fill=(200, 40, 200))
    pole.save(folder / "pole.png")
    return {"helmet": folder / "helmet.png", "sword": folder / "my sword.png", "pole": folder / "pole.png"}


def on_the_canvas(item: SimpleNamespace, canvas: SimpleNamespace) -> SimpleNamespace:
    """Where a stand-alone item drawing lands on the piece's canvas
    (contracts/sketch.py, SketchLayer): its frame is made ``scale`` canvas
    heights high and put down with its centre at (x * W, y * H).  Edges in
    canvas pixels (a pixel k reaches from k to k + 1)."""
    factor = item.scale * canvas.height / item.height
    frame_left = item.x * canvas.width - factor * item.width / 2
    frame_top = item.y * canvas.height - factor * item.height / 2
    return SimpleNamespace(
        left=frame_left + factor * item.left, right=frame_left + factor * (item.right + 1),
        top=frame_top + factor * item.top, bottom=frame_top + factor * (item.bottom + 1),
    )


def paper_between(dragon: Path, canvas: SimpleNamespace, sword: SimpleNamespace, margin: float) -> SimpleNamespace:
    """The dragon's picture and the sword held beside it, laid on ONE sheet of
    the dragon's own picture pixels (wider than the picture, because the sword
    may lie beside it) - judged from the two pictures alone, without the tool:

    * ``ink``: where either picture has ink - everything of the dragon that
      is clearly not paper, and the sword's two shapes where the placing
      rules put them (contracts/sketch.py, SketchLayer);
    * ``gap``: THE PAPER BETWEEN THEM - in every row in which both have ink,
      the paper from the dragon's last ink to the sword's first;
    * ``deep``: the part of the gap that lies more than ``margin`` picture
      pixels away from all ink."""
    pixels = picture_rgb(dragon).astype(np.int64)
    factor = sword.scale * canvas.height / sword.height
    frame_left = sword.x * canvas.width - factor * sword.width / 2
    frame_top = sword.y * canvas.height - factor * sword.height / 2
    width = max(canvas.width, int(math.ceil(frame_left + factor * sword.width))) + 2
    dragon_ink = np.zeros((canvas.height, width), dtype=bool)
    dragon_ink[:, : canvas.width] = np.sqrt(((pixels - pixels[0, 0]) ** 2).sum(axis=2)) > 48
    sword_ink = np.zeros_like(dragon_ink)
    for left, top, right, bottom in SWORD_SHAPES:
        rows = slice(max(int(math.floor(frame_top + factor * top)), 0),
                     min(int(math.ceil(frame_top + factor * (bottom + 1))), canvas.height))
        columns = slice(max(int(math.floor(frame_left + factor * left)), 0),
                        min(int(math.ceil(frame_left + factor * (right + 1))), width))
        sword_ink[rows, columns] = True
    gap = np.zeros_like(dragon_ink)
    for row in np.flatnonzero(dragon_ink.any(axis=1) & sword_ink.any(axis=1)):
        last_of_the_dragon = int(np.flatnonzero(dragon_ink[row])[-1])
        first_of_the_sword = int(np.flatnonzero(sword_ink[row])[0])
        gap[row, last_of_the_dragon + 1: first_of_the_sword] = True
    ink = dragon_ink | sword_ink
    reach = int(math.ceil(margin))
    padded = np.pad(ink, reach)
    near_ink = np.zeros_like(ink)
    for down in range(-reach, reach + 1):
        for right in range(-reach, reach + 1):
            if down * down + right * right <= margin * margin:
                near_ink |= padded[reach + down: reach + down + ink.shape[0], reach + right: reach + right + ink.shape[1]]
    return SimpleNamespace(ink=ink, gap=gap, deep=gap & ~near_ink)


def picture_pixels_per_working_pixel(canvas: SimpleNamespace, box) -> tuple[float, float]:
    """How many of the dragon's picture pixels one working pixel stands for
    (left-right, up-down), given the box the dragon's drawing got on the
    working raster."""
    return (
        (canvas.right - canvas.left + 1) / (box[2] - box[0] + 1),
        (canvas.bottom - canvas.top + 1) / (box[3] - box[1] + 1),
    )


def corners_on(mask: np.ndarray, run, canvas: SimpleNamespace, box) -> np.ndarray:
    """For every triangle corner of a built dragon: does the spot of the
    drawing it lies in front of (contracts/shape.py, "THE SPOT IN FRONT OF A
    POINT": columns counted from the middle of the piece's own box, rows DOWN
    from the top of the drawing, which lies at the height that was asked for;
    accurate to about three working pixels) fall on ``mask`` - a sheet in the
    dragon's own picture pixels?  ``box`` is the box of the dragon's own
    drawing on the working raster.  (Only for builds in which nothing reaches
    above the dragon's head.)"""
    report = load_report(run)
    pixel_mm, height = report["stats"]["pixel_mm"], report["recipe"]["tuning"]["height_mm"]
    across, down = picture_pixels_per_working_pixel(canvas, box)
    obj = the_obj(run)
    points = obj.vertices[obj.faces]
    middle = (canvas.left + canvas.right + 1) / 2
    columns = np.floor(middle + points[..., 0] / pixel_mm * across).astype(np.int64)
    rows = np.floor(canvas.top + (height - points[..., 1]) / pixel_mm * down).astype(np.int64)
    on_the_sheet = (columns >= 0) & (columns < mask.shape[1]) & (rows >= 0) & (rows < mask.shape[0])
    found = np.zeros(columns.shape, dtype=bool)
    found[on_the_sheet] = mask[rows[on_the_sheet], columns[on_the_sheet]]
    return found


@pytest.fixture(scope="module")
def wardrobe(tmp_path_factory):
    """The example dragon built six times: on its own, wearing a helmet,
    holding a sword (half on its canvas, and wholly beside it), next to a
    very tall pole - and once more from the base_recipe.json the helmet build
    saved, with nothing on."""
    root = tmp_path_factory.mktemp("wardrobe")
    dragon = borrow(EXAMPLES / "dragon.png", root / "drawings")
    canvas = drawn_box(dragon)
    pictures = paint_items(root / "items", canvas)
    words = words_of(dragon)
    runs = {}

    def build(key: str, *extra: str, described: bool = True) -> SimpleNamespace:
        about = ("--desc", words, "--height", str(DRAGON_HEIGHT)) if described else ()
        runs[key] = run_build(root, key, dragon, "dragon", *about, "--formats", "glb,obj", "--sprites", "0",
                              *WARDROBE_SIZE, *extra)
        return runs[key]

    build("plain")
    build("helmet", "--item", str(pictures["helmet"])).pictures = {"helmet": pictures["helmet"]}
    build(
        "sword", "--item",
        f"{pictures['sword']},id=blade,placement=beside,x={SWORD.x},y={SWORD.y},scale={SWORD.scale}",
    ).pictures = {"blade": pictures["sword"]}
    build(
        "sword_beside", "--item",
        f"{pictures['sword']},id=blade,placement=beside,x={SWORD_BESIDE.x},y={SWORD_BESIDE.y},scale={SWORD_BESIDE.scale}",
    ).pictures = {"blade": pictures["sword"]}
    build(
        "pole", "--item", f"{pictures['pole']},placement=beside,x={POLE.x},y={POLE.y},scale={POLE.scale}"
    ).pictures = {"pole": pictures["pole"]}
    saved = runs["helmet"].out_dir / "base_recipe.json"
    if saved.is_file():
        build("stripped", "--recipe", str(saved), described=False)
    return SimpleNamespace(root=root, runs=runs, dragon=dragon, canvas=canvas, pictures=pictures)


def dragon_scale(wardrobe) -> SimpleNamespace:
    """How the plain dragon's own picture maps into space: millimetres per
    picture pixel, the picture column that became X = 0, and the height Y of
    a picture row."""
    report = load_report(built(wardrobe.runs, "plain"))
    canvas = wardrobe.canvas
    height = report["recipe"]["tuning"]["height_mm"]
    stand = stand_height(report)
    per_pixel = (height - stand) / (canvas.bottom - canvas.top + 1)
    middle = (canvas.left + canvas.right + 1) / 2
    return SimpleNamespace(
        per_pixel=per_pixel, height=height, stand=stand,
        x=lambda column: (column - middle) * per_pixel,
        y=lambda row: height - (row - canvas.top) * per_pixel,
    )


def test_e2e_plain_dragon_is_the_piece_to_compare_with(wardrobe):
    run = built(wardrobe.runs, "plain")
    report = load_report(run)
    assert set(report["files"]) == WARDROBE_KEYS
    assert sorted(p.name for p in run.out_dir.iterdir()) == sorted(WARDROBE_FILES)
    assert report["recipe"]["tuning"]["height_mm"] == DRAGON_HEIGHT
    assert not bluish(corner_points(run).colour).any(), "(the dragon itself has no blue on it)"


def test_e2e_item_drawn_on_the_pieces_canvas_writes_outfit_and_base_recipe(wardrobe):
    run = built(wardrobe.runs, "helmet")
    report = load_report(run)
    assert set(report["files"]) == WARDROBE_KEYS | {"base_recipe", "outfit"}
    assert sorted(p.name for p in run.out_dir.iterdir()) == sorted(WARDROBE_FILES + ["base_recipe.json", "outfit.json"])
    for key, path in report["files"].items():
        path = Path(path)
        assert path.is_absolute() and path.is_file() and path.stat().st_size > 0, key
        assert inside(path, run.out_dir), key
    assert Path(report["files"]["outfit"]).name == "outfit.json"
    assert Path(report["files"]["base_recipe"]).name == "base_recipe.json"

    # what it wears: one item called after its file, worn the default way
    outfit = Outfit.model_validate_json((run.out_dir / "outfit.json").read_bytes())
    assert outfit.items == (Item(id="helmet"),)
    assert Outfit.model_validate(report["outfit"]) == outfit

    # the piece's own recipe is the plain dragon's; the recipe that was built adds the helmet
    plain = Recipe.model_validate_json((built(wardrobe.runs, "plain").out_dir / "recipe.json").read_bytes())
    base = Recipe.model_validate_json((run.out_dir / "base_recipe.json").read_bytes())
    dressed = Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes())
    assert base == plain, "base_recipe.json must be the recipe of the piece on its own"
    assert Recipe.model_validate(report["recipe"]) == dressed

    def manner(part):
        return (part.name, part.build, part.thickness, part.thickness_scale, part.layer)

    assert [manner(part) for part in dressed.parts[:-1]] == [manner(part) for part in base.parts]
    helmet = dressed.parts[-1]
    assert (helmet.name, helmet.build.value, helmet.thickness.value, helmet.layer.value) == ("helmet", "inflate", "thin", "front")
    assert (dressed.subject, dressed.style, dressed.thickness, dressed.base, dressed.back) == (
        base.subject, base.style, base.thickness, base.base, base.back
    )
    assert "helmet" in report["stats"]["parts_built"], "the helmet did not make it into the model"
    assert report["stats"]["watertight"] is True
    assert "items" in report["timings_s"]


def test_e2e_item_is_seen_on_the_front_of_the_model_where_it_was_drawn(wardrobe):
    run = built(wardrobe.runs, "helmet")
    report = load_report(run)
    corners = corner_points(run)
    blue = bluish(corners.colour)
    assert np.count_nonzero(blue) >= 50, "the helmet's blue is not on the model"
    height = report["stats"]["size_mm"][1]
    width = report["stats"]["size_mm"][0]
    assert corners.y[blue].mean() >= 0.75 * height, "the helmet was drawn on the dragon's head, at the top"
    assert abs(corners.x[blue].mean()) <= 0.1 * width, "the helmet was drawn in the middle, on the head"
    assert corners.z[blue].mean() > 0, "an item worn in front lies on the front of the piece"


def test_e2e_taking_the_item_off_gives_back_the_plain_piece(wardrobe):
    """Rebuilding from base_recipe.json WITHOUT the item gives the model of
    the piece as it was before it wore anything."""
    plain = built(wardrobe.runs, "plain")
    again = built(wardrobe.runs, "stripped")
    plain_report, again_report = load_report(plain), load_report(again)
    assert again_report["recipe_origin"] == "file"
    assert set(again_report["files"]) == WARDROBE_KEYS
    assert sorted(p.name for p in again.out_dir.iterdir()) == sorted(WARDROBE_FILES), "no outfit, no base recipe"
    assert again_report["recipe"] == plain_report["recipe"]
    for number in ("face_count", "vertex_count", "components"):
        assert again_report["stats"][number] == plain_report["stats"][number], number
    assert again_report["stats"]["size_mm"] == pytest.approx(plain_report["stats"]["size_mm"])
    assert again_report["stats"]["volume_mm3"] == pytest.approx(plain_report["stats"]["volume_mm3"])
    different = [
        name for name in ("dragon.glb", "dragon.obj", "dragon.mtl", "dragon_texture.png", "preview.png", "viewer.html")
        if (again.out_dir / name).read_bytes() != (plain.out_dir / name).read_bytes()
    ]
    assert not different, f"the piece without its item must be the plain piece again; these files differ: {different}"
    assert not bluish(corner_points(again).colour).any(), "something of the helmet is still on the piece"


@pytest.mark.parametrize(
    "key, sword", [("sword", SWORD), ("sword_beside", SWORD_BESIDE)],
    ids=["half on the canvas", "wholly beside the picture"],
)
def test_e2e_stand_alone_item_picture_is_placed_with_x_y_and_scale(wardrobe, key, sword):
    """A sword that is a picture of its own (60 x 200 on white paper), put
    beside the dragon with ``y=0.5,scale=0.5`` and

    * ``x=1.0``: half of it on the canvas, half beyond the canvas's edge;
    * ``x=1.05``: all of it beyond the edge, beside the picture.

    Either way it is kept and built where it was put - right of the wing,
    half a canvas high - and the dragon stays where and as big as it was."""
    plain, run = built(wardrobe.runs, "plain"), built(wardrobe.runs, key)
    report = load_report(run)
    outfit = Outfit.model_validate_json((run.out_dir / "outfit.json").read_bytes())
    assert outfit.items == (Item(id="blade", placement=Placement.BESIDE, x=sword.x, y=sword.y, scale=sword.scale),)
    dressed = Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes())
    base = Recipe.model_validate_json((run.out_dir / "base_recipe.json").read_bytes())
    blade = dressed.parts[-1]
    assert (blade.name, blade.build.value, blade.layer.value) == ("blade", "inflate", "middle")
    assert "blade" in report["stats"]["parts_built"], "the sword did not make it into the model"
    # the sword is no taller than the dragon, so nothing about the piece's size changes (items W7)
    assert dressed.tuning == base.tuning
    assert report["stats"]["size_mm"][1] == pytest.approx(DRAGON_HEIGHT, rel=0.011)

    scale = dragon_scale(wardrobe)
    spot = on_the_canvas(sword, wardrobe.canvas)
    if sword is SWORD_BESIDE:
        assert spot.left >= wardrobe.canvas.width, "(all of the sword lies right of the canvas)"
    else:
        assert spot.left < wardrobe.canvas.width < spot.right, "(the sword straddles the canvas's right edge)"
    # The model follows the drawing to about three working pixels, and the
    # size a working pixel gets may be 5 % off its nominal size
    # (contracts/shape.py G15) - which shows the more the farther a spot is
    # from the middle (left-right) and from the top (up-down).
    close = 4 * report["stats"]["pixel_mm"]

    def about(value: float, far: float):
        return pytest.approx(value, abs=close + 0.05 * abs(far))

    corners = corner_points(run)
    # everything right of the dragon's own right edge (plus a margin) can only be the sword
    edge = scale.x(wardrobe.canvas.right + 1)
    beyond = corners.x > edge + close + 0.05 * edge
    assert np.count_nonzero(beyond) >= 30, "nothing was built right of the dragon, where the sword was put"
    assert corners.x[beyond].max() == about(scale.x(spot.right), scale.x(spot.right)), "left-right place or size of the sword"
    assert corners.y[beyond].max() == about(scale.y(spot.top), scale.height - scale.y(spot.top)), "the top of the sword"
    assert corners.y[beyond].min() == about(scale.y(spot.bottom), scale.height - scale.y(spot.bottom)), "the bottom of the sword"
    # ... and its size: as long as ``scale`` made it (both ends to about three working pixels)
    length = scale.y(spot.top) - scale.y(spot.bottom)
    assert corners.y[beyond].max() - corners.y[beyond].min() == pytest.approx(
        length, abs=6 * report["stats"]["pixel_mm"] + 0.05 * length
    ), "the sword is not the size its scale asked for"
    # It shows its own colours, the blade above the grip.  Everything right of the dragon IS the
    # sword: the paper between the two is never built (contracts/sketch.py A9), so nothing else
    # can be there.
    blade_colour, grip_colour = cyanish(corners.colour[beyond]), brownish(corners.colour[beyond])
    its_own = blade_colour | grip_colour
    assert share(its_own) >= 0.8, (
        f"only {share(its_own):.0%} of what was built right of the dragon shows the colours the sword was drawn in"
    )
    # ... from behind too: the sword is a part built on its own, and such a part
    # "keeps its own colours all the way round" (contracts/shape.py G9)
    obj = the_obj(run)
    back = vertex_normals(obj.vertices, obj.faces)[obj.faces, 2][beyond] <= -0.5
    assert np.count_nonzero(back) >= 30, "(the sword has a back)"
    assert share(its_own[back]) >= 0.8, (
        f"seen from behind only {share(its_own[back]):.0%} of the sword shows the colours it was drawn in"
    )
    assert blade_colour.any() and grip_colour.any()
    assert corners.y[beyond][blade_colour].mean() > corners.y[beyond][grip_colour].mean(), "the sword is upside down"
    # the dragon did not move: its left wing tip is where it was
    before = the_obj(plain).vertices[:, 0].min()
    assert the_obj(run).vertices[:, 0].min() == about(before, 2 * before), "the piece jumped sideways"
    assert not cyanish(corner_points(plain).colour).any()


@pytest.mark.parametrize("key", ["helmet", "sword", "sword_beside", "pole"])
def test_e2e_the_piece_itself_is_read_the_same_whatever_it_wears(wardrobe, key):
    """THE PIECE KEEPS ITS DETAIL (contracts/sketch.py A8).  The dragon's own
    drawing is read at the same resolution with an item as without: its box
    in the stacked drawing is as wide and as high - each within 2 working
    pixels - as the drawing read on its own.  (The stand's width and the
    place of the piece's middle both go by that box - contracts/shape.py G8.)
    Only a stack too big for the raster may be read coarser, and then a
    warning says so."""
    plain, run = built(wardrobe.runs, "plain"), built(wardrobe.runs, key)
    own = read_drawing(plain).silhouette_bbox
    stack = read_stack(run)
    limit = min(MAX_RASTER, STACK_GROW * run.work_size)
    assert max(stack.width, stack.height) <= limit
    if max(stack.width, stack.height) >= limit - 6:
        # everything did not fit at the dragon's own resolution: read coarser, with a word about it
        # (how the warning is worded is not laid down, so any word from the sketch stage counts)
        warnings = [w for w in load_report(run)["warnings"] if w.startswith("sketch:")]
        assert warnings, "the piece was read coarser to make room for the item, and no warning says so"
        return
    box = stack.base_box
    wide, high = own[2] - own[0] + 1, own[3] - own[1] + 1
    wide_now, high_now = box[2] - box[0] + 1, box[3] - box[1] + 1
    assert abs(wide_now - wide) <= 2, (
        f"on its own the dragon's drawing is {wide} working pixels wide; with the item its own box is {wide_now} wide"
    )
    assert abs(high_now - high) <= 2, (
        f"on its own the dragon's drawing is {high} working pixels high; with the item its own box is {high_now} high"
    )


# --------------------------------------------------------------------------
# the paper between a piece and the item it holds stays paper (sketch A9)
# --------------------------------------------------------------------------
CLOSE_BY = (0.95, 1.0, 1.02, 1.05, 1.07)
"""Where the sword is held (``x``; ``y`` and ``scale`` as for SWORD): from
right next to the dragon's wing to wholly beside the picture.  At every one
of these places the dragon and the sword have a wide bay of blank paper
between them, with a way out at the top and at the bottom."""
GAP_MARGIN = 5.0
"""How deep in the paper between dragon and sword - in working pixels from
the nearest ink of either picture - a spot has to lie before something built
there counts as "built in the gap": the model follows the drawing to about
three working pixels (contracts/shape.py)."""


def sword_at(x: float) -> SimpleNamespace:
    return SimpleNamespace(**{**vars(SWORD), "x": x})


@pytest.fixture(scope="module")
def close_by(wardrobe):
    """The dragon holding the sword at each of the CLOSE_BY places (the two
    builds the wardrobe already has are taken from there)."""
    have = {SWORD.x: "sword", SWORD_BESIDE.x: "sword_beside"}
    words = words_of(wardrobe.dragon)
    runs = {}
    for x in CLOSE_BY:
        if x in have:
            if have[x] in wardrobe.runs:
                runs[x] = wardrobe.runs[have[x]]
            continue
        runs[x] = run_build(
            wardrobe.root, f"sword at {x}", wardrobe.dragon, "dragon", "--desc", words, "--height", str(DRAGON_HEIGHT),
            "--formats", "glb,obj", "--sprites", "0", *WARDROBE_SIZE,
            "--item", f"{wardrobe.pictures['sword']},id=blade,placement=beside,x={x},y={SWORD.y},scale={SWORD.scale}",
        )
        runs[x].pictures = {"blade": wardrobe.pictures["sword"]}
    return SimpleNamespace(runs=runs)


@pytest.mark.parametrize("x", CLOSE_BY)
def test_e2e_nothing_is_built_between_the_piece_and_the_item_held_beside_it(wardrobe, close_by, x):
    """PAPER BETWEEN PICTURES STAYS PAPER (contracts/sketch.py A9).  Held
    close beside the dragon, the sword and the dragon together nearly
    surround the blank paper between them.  That paper "is never enclosed
    and never becomes part of the model, however narrow its way out": deep
    in the gap the model has nothing that the dragon on its own does not
    have there."""
    plain, run = built(wardrobe.runs, "plain"), built(close_by.runs, x)
    canvas, sword = wardrobe.canvas, sword_at(x)
    spot = on_the_canvas(sword, canvas)
    assert canvas.top < spot.top and spot.bottom < canvas.bottom, "(the sword reaches neither above nor below the dragon)"
    box = read_drawing(plain).silhouette_bbox
    across, _ = picture_pixels_per_working_pixel(canvas, box)
    sheet = paper_between(wardrobe.dragon, canvas, sword, GAP_MARGIN * across)
    assert np.count_nonzero(sheet.deep) >= 400, "(there is a wide stretch of blank paper between dragon and sword)"
    there = corners_on(sheet.deep, run, canvas, box)
    on_its_own = corners_on(sheet.deep, plain, canvas, box)
    white = int(np.count_nonzero(corner_points(run).colour[there].min(axis=-1) > 235))
    assert np.count_nonzero(there) <= np.count_nonzero(on_its_own), (
        f"sword held at x={x}: {np.count_nonzero(there)} triangle corners of the model ({white} of them paper white) "
        f"lie deep in the blank paper between the dragon and the sword; the dragon on its own has "
        f"{np.count_nonzero(on_its_own)} there - the gap between them was built solid"
    )


@pytest.mark.parametrize("x", CLOSE_BY)
def test_e2e_the_item_held_beside_the_piece_is_no_bigger_than_it_was_drawn(wardrobe, close_by, x):
    """A9 in numbers - "every region lies inside what its own picture drew":

    * the sword's part of the recipe is about as wide and as high as the sword;
    * the box of the sword's drawing (``layer_boxes``) is the sword's own -
      "not of paper next to it" - and holds every region of the sword;
    * the stack has no more drawn pixels than the dragon alone and the sword
      alone have together."""
    plain, run = built(wardrobe.runs, "plain"), built(close_by.runs, x)
    canvas, sword = wardrobe.canvas, sword_at(x)
    spot = on_the_canvas(sword, canvas)
    alone, stack = read_drawing(plain), read_stack(run)
    labels = np.asarray(stack.labels)
    across, down = picture_pixels_per_working_pixel(canvas, stack.base_box)
    wide, high = (spot.right - spot.left) / across, (spot.bottom - spot.top) / down  # the sword, in working pixels

    def size_of(mask: np.ndarray) -> tuple[int, int]:
        columns, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
        return int(columns[-1] - columns[0] + 1), int(rows[-1] - rows[0] + 1)

    # 1. the part that was built for the sword
    blade = Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes()).parts[-1]
    assert blade.name == "blade"
    part_wide, part_high = size_of(np.isin(labels, blade.regions))
    assert part_wide == pytest.approx(wide, abs=3), (
        f"sword held at x={x}: the sword was drawn {wide:.1f} working pixels wide; its part of the recipe "
        f"(regions {list(blade.regions)}) is {part_wide} wide"
    )
    assert part_high == pytest.approx(high, abs=3), (
        f"sword held at x={x}: the sword was drawn {high:.1f} working pixels high; its part of the recipe is {part_high} high"
    )

    # 2. the box of the sword's own drawing
    box = stack.layer_boxes[1]
    assert box is not None, "the sword put nothing on the raster"
    assert (box[2] - box[0] + 1, box[3] - box[1] + 1) == (pytest.approx(wide, abs=3), pytest.approx(high, abs=3)), (
        f"sword held at x={x}: the sword was drawn {wide:.1f} x {high:.1f} working pixels; the box of its drawing is {box}"
    )
    of_the_sword = np.isin(labels, [region.id for region in stack.regions if region.layer == 1])
    assert of_the_sword.any(), "the stack has no region of the sword"
    beside_the_box = of_the_sword.copy()
    beside_the_box[box[1]: box[3] + 1, box[0]: box[2] + 1] = False
    assert not beside_the_box.any(), "a region of the sword lies outside the box of the sword's own drawing"

    # 3. nothing was added: the stack draws what its pictures draw
    own, now = alone.silhouette_bbox, stack.base_box
    resized = ((now[2] - now[0] + 1) * (now[3] - now[1] + 1)) / ((own[2] - own[0] + 1) * (own[3] - own[1] + 1))
    dragon_alone = int(np.count_nonzero(np.asarray(alone.labels))) * resized
    factor = sword.scale * canvas.height / sword.height
    sword_alone = sum((r - l + 1) * (b - t + 1) for l, t, r, b in SWORD_SHAPES) * factor**2 / (across * down)
    edges = 2 * (wide + high) + 0.01 * dragon_alone  # pixels on an edge may count either way
    drawn = int(np.count_nonzero(labels))
    assert drawn <= dragon_alone + sword_alone + edges, (
        f"sword held at x={x}: the stack has {drawn} drawn working pixels; the dragon alone has {dragon_alone:.0f} "
        f"and the sword about {sword_alone:.0f} - about {drawn - dragon_alone - sword_alone:.0f} pixels of paper were made drawing"
    )


def about_a_closed_opening(warnings) -> list[str]:
    """The warnings that say an opening in an outline was treated as closed
    (contracts/sketch.py G13)."""
    return [w for w in warnings if "opening" in w.lower() or "closed" in w.lower()]


@pytest.mark.parametrize("x", CLOSE_BY)
def test_e2e_holding_an_item_close_closes_no_opening(wardrobe, close_by, x):
    """A9: "the warning about an opening treated as closed appears only when
    one of the pictures on its own gives it"."""
    from sketch2piece.sketch import analyze

    plain, run = built(wardrobe.runs, "plain"), built(close_by.runs, x)

    def of_the_sketch(a_run) -> list[str]:
        return [w for w in load_report(a_run)["warnings"] if w.startswith("sketch:")]

    dragon_alone = about_a_closed_opening(of_the_sketch(plain))
    sword_alone = about_a_closed_opening(
        analyze(wardrobe.pictures["sword"], SketchOptions(work_size=run.work_size)).warnings
    )
    together = about_a_closed_opening(of_the_sketch(run))
    assert len(together) <= len(dragon_alone) + len(sword_alone), (
        f"sword held at x={x}: read on their own the two pictures give {len(dragon_alone) + len(sword_alone)} "
        f"warning(s) about a closed opening; together they give {len(together)}: {together}"
    )


def test_e2e_a_tall_item_does_not_shrink_the_piece(wardrobe):
    """The pole reaches far above the dragon's head.  The model gets taller
    by that much; the dragon itself stays the size it was (items W7)."""
    plain, run = built(wardrobe.runs, "plain"), built(wardrobe.runs, "pole")
    plain_report, report = load_report(plain), load_report(run)
    canvas, scale = wardrobe.canvas, dragon_scale(wardrobe)
    spot = on_the_canvas(POLE, canvas)
    assert spot.bottom <= canvas.bottom + 1 and spot.top < canvas.top - 100, "(the pole stands no lower than the dragon)"

    # 1. the whole piece is taller by what the pole adds on top - and the stand keeps its thickness
    drawing_before = canvas.bottom + 1 - canvas.top
    drawing_now = canvas.bottom + 1 - spot.top
    expected = scale.stand + (scale.height - scale.stand) * drawing_now / drawing_before
    tuning = report["recipe"]["tuning"]
    assert tuning["height_mm"] == pytest.approx(expected, rel=0.04)
    assert tuning["height_mm"] > 1.5 * DRAGON_HEIGHT
    assert report["stats"]["size_mm"][1] == pytest.approx(tuning["height_mm"], rel=0.011)
    assert stand_height(report) == pytest.approx(scale.stand, rel=0.01), "the stand must keep its thickness"
    base = Recipe.model_validate_json((run.out_dir / "base_recipe.json").read_bytes())
    assert base.tuning.height_mm == DRAGON_HEIGHT, "the piece's own recipe keeps the height that was asked for"

    # 2. the dragon's own size, measured with the size one working pixel became:
    #    as many millimetres tall with the pole as without
    own = read_drawing(plain).silhouette_bbox
    stacked = read_stack(run)
    own_now = stacked.base_box
    tall_before = plain_report["stats"]["pixel_mm"] * (own[3] - own[1] + 1)
    tall_now = report["stats"]["pixel_mm"] * (own_now[3] - own_now[1] + 1)
    # (within 11 %: each of the two builds may be 5 % off its nominal size, contracts/shape.py G15)
    assert tall_now == pytest.approx(tall_before, rel=0.11), "the dragon changed size when it was given the pole"
    wide_before = plain_report["stats"]["pixel_mm"] * (own[2] - own[0] + 1)
    wide_now = report["stats"]["pixel_mm"] * (own_now[2] - own_now[0] + 1)
    assert wide_now == pytest.approx(wide_before, rel=0.11)

    # 3. and measured on the model itself: the head still ends where it did,
    #    the left wing tip is where it was, the pole towers above
    #    (to about three working pixels, and the size of a working pixel may
    #    be 5 % off its nominal size - contracts/shape.py G15)
    slack = 4 * report["stats"]["pixel_mm"]
    corners = corner_points(run)
    over_the_head = np.abs(corners.x) <= 0.1 * plain_report["stats"]["size_mm"][0]
    above = tuning["height_mm"] - DRAGON_HEIGHT  # how far the pole reaches over the dragon's head
    assert corners.y[over_the_head].max() == pytest.approx(DRAGON_HEIGHT, abs=slack + 0.05 * above), (
        "the dragon's head is not where it was"
    )
    wing_tip = the_obj(plain).vertices[:, 0].min()
    assert the_obj(run).vertices[:, 0].min() == pytest.approx(wing_tip, abs=slack + 0.1 * abs(wing_tip))
    pole = magentaish(corners.colour)
    assert pole.any(), "the pole's colour is not on the model"
    assert corners.y[pole].max() == pytest.approx(tuning["height_mm"], abs=slack)
    assert corners.x[pole].mean() > scale.x(canvas.right - 20), "the pole stands at the dragon's right"


# --------------------------------------------------------------------------
# --questions basic: the three-question reply of a very small model
# --------------------------------------------------------------------------
SHORT_REPLY = 'Sure:\n```json\n{"style": "token", "thickness": "flat", "base": "none"}\n```\n'


@pytest.fixture(scope="module")
def quiz(tmp_path_factory):
    root = tmp_path_factory.mktemp("questions")
    robot = borrow(DOODLES / "robot.png", root / "drawings")
    reply = root / "short reply.txt"
    reply.write_text(SHORT_REPLY, encoding="utf-8")
    run = run_build(root, "robot", robot, "robot", "--desc", words_of(robot), "--model", "file", "--response", str(reply),
                    "--questions", "basic", "--formats", "glb", "--sprites", "0", "--work-size", "128")
    return SimpleNamespace(root=root, runs={"robot": run})


def test_e2e_questions_basic_with_a_reply_file(quiz):
    run = built(quiz.runs, "robot")
    report = load_report(run)
    assert report["recipe_origin"] == "model"
    recipe = report["recipe"]
    assert (recipe["style"], recipe["thickness"], recipe["base"]) == ("token", "flat", "none")
    assert recipe["subject"] == "a robot", "what the short question does not ask comes from the built-in rules"
    assert set(report["files"]) == {"glb", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report", "response"}
    assert (run.out_dir / "response.txt").read_text(encoding="utf-8").replace("\r", "").strip() == SHORT_REPLY.strip()
    # the files show the question that was really asked: the short one
    schema = json.loads((run.out_dir / "reply_schema.json").read_text(encoding="utf-8"))
    assert set(schema["properties"]) == {"style", "thickness", "base"}
    assert sorted(schema["required"]) == ["base", "style", "thickness"]
    prompt = (run.out_dir / "prompt.txt").read_text(encoding="utf-8")
    assert "a robot" in prompt
    # and the piece is what the reply said: a flat slab without a stand
    width, height, depth = report["stats"]["size_mm"]
    assert depth < 0.5 * min(width, height), "a flat token is much thinner than it is wide or tall"
    assert report["stats"]["watertight"] is True


# --------------------------------------------------------------------------
# revision 3.1 - what a small model's answer can and cannot do
# (contracts/interpret.py R10, R11, I11, I12)
# --------------------------------------------------------------------------
CUT_OFF_REPLY = 'Sure, here is the recipe:\n{\n  "subject": "tin robot",\n  "style": "token",\n  "thick'
"""A small model that stopped in the middle: it had finished the subject and
the style, and was just starting on the thickness."""
WHOLE_REPLY = '{"subject": "tin robot", "style": "token"}'
"""What the cut-off answer had finished, as a complete answer."""
STAND_REPLY = '{"style": "figure", "thickness": "normal", "base": "disc"}'
"""The answer to the short question: a model has to say something about the
stand, and says the everyday thing."""


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    """Six small builds, each with an answer file (or a description) that
    one of the rules of revision 3.1 is about."""
    root = tmp_path_factory.mktemp("answers")
    runs: dict[str, SimpleNamespace] = {}
    quick = ("--formats", "glb", "--sprites", "0", "--work-size", "96")

    def answered(key: str, sketch: Path, name: str, text: str, *extra: str) -> SimpleNamespace:
        reply = root / f"reply {key}.txt"
        reply.write_text(text, encoding="utf-8")
        runs[key] = run_build(root, key, sketch, name, "--model", "file", "--response", str(reply), *extra)
        return runs[key]

    robot = borrow(DOODLES / "robot.png", root / "drawings")
    answered("cut off", robot, "robot", CUT_OFF_REPLY, "--desc", "a robot", *quick)
    answered("whole", robot, "robot", WHOLE_REPLY, "--desc", "a robot", *quick)
    answered("no base", robot, "robot", STAND_REPLY, "--desc", "a robot, no base", "--questions", "basic", *quick)

    # The character with its two red side blobs: an answer that wants to leave them out, and the
    # same answer saying "paint" instead.
    character = draw_character(root / "drawings" / "character.png")
    reading = read_drawing(SimpleNamespace(sketch=character, work_size=128, cache={}))
    fills = [region for region in reading.regions if region.kind.value == "fill"]
    body = min(region.id for region in fills)  # the main body: the lowest FILL id (contracts/interpret.py R6)
    side_blobs = [region.id for region in fills if region.id != body and bool(reddish(np.asarray(region.color)))]
    if side_blobs:
        for word in ("skip", "paint"):
            text = "```json\n" + json.dumps(
                {"style": "figure", "parts": [{"name": "shadow", "regions": side_blobs, "build": word}]}, indent=2
            ) + "\n```\n"
            answered(word, character, "monster", text, "--desc", WORDS["character"], "--formats", "glb,obj",
                     "--sprites", "0", "--work-size", "128")

    # A pawn word for a drawing that cannot be spun - and no model at all.
    dragon = borrow(EXAMPLES / "dragon.png", root / "drawings")
    runs["pawn word"] = run_build(root, "pawn word", dragon, "dragon", "--desc", "a dragon pawn for my game",
                                  "--model", "none", *quick)
    return SimpleNamespace(root=root, runs=runs, side_blobs=side_blobs)


def interpret_warnings(run) -> list[str]:
    return [w for w in load_report(run)["warnings"] if w.startswith("interpret:")]


def test_e2e_a_cut_off_answer_is_used_as_far_as_it_got(answers):
    """A CUT-OFF ANSWER IS STILL AN ANSWER (contracts/interpret.py R10).  What
    the model had finished before it stopped - here the subject and the style
    - is used exactly as if that had been the whole answer, and one more
    warning says that the answer was cut off."""
    run, whole = built(answers.runs, "cut off"), built(answers.runs, "whole")
    report, whole_report = load_report(run), load_report(whole)
    assert report["recipe_origin"] == "model", (
        f"the answer was thrown away although the model had finished two entries; warnings: {report['warnings']}"
    )
    recipe = report["recipe"]
    assert (recipe["subject"], recipe["style"]) == ("tin robot", "token")
    assert recipe == whole_report["recipe"], "a cut-off answer is read as if it held just what was finished"
    cut_off = [w for w in interpret_warnings(run) if "cut off" in w.lower()]
    assert len(cut_off) == 1, f'exactly one warning with the words "cut off" is expected: {interpret_warnings(run)}'
    assert [w for w in interpret_warnings(run) if w not in cut_off] == interpret_warnings(whole)
    assert not [w for w in interpret_warnings(whole) if "cut off" in w.lower()], "(the whole answer was not cut off)"
    # the piece is the one the finished part of the answer describes, and the answer is kept as it came
    assert (run.out_dir / "robot.glb").read_bytes() == (whole.out_dir / "robot.glb").read_bytes()
    assert (run.out_dir / "response.txt").read_text(encoding="utf-8").replace("\r", "").strip() == CUT_OFF_REPLY.strip()


def test_e2e_a_model_cannot_leave_out_what_the_player_drew(answers):
    """THE MODEL CANNOT LEAVE OUT WHAT THE PLAYER DREW (contracts/interpret.py
    R11).  An answer that says "skip" for the character's two red side blobs
    is read as "paint": they stay on the piece as colour, and a warning says
    so.  The question never offered that choice either (P3)."""
    run, same = built(answers.runs, "skip"), built(answers.runs, "paint")
    report = load_report(run)
    assert report["recipe_origin"] == "model"
    parts = [(part["name"], part["build"], sorted(part["regions"])) for part in report["recipe"]["parts"]]
    assert parts == [("shadow", "paint", sorted(answers.side_blobs))], 'a model\'s "skip" is read as "paint"'
    assert report["recipe"] == load_report(same)["recipe"], 'the same recipe as if the answer had said "paint"'
    assert len(interpret_warnings(run)) > len(interpret_warnings(same)), (
        f"no warning says that the model wanted to leave something out: {interpret_warnings(run)}"
    )
    # on the model: the red the player drew is still there
    assert np.count_nonzero(reddish(corner_points(run).colour)) >= 50, "the red side blobs are gone from the model"
    assert (run.out_dir / "monster.glb").read_bytes() == (same.out_dir / "monster.glb").read_bytes()
    # and the question: neither the answer format nor the instructions offer "skip"
    assert '"skip"' not in (run.out_dir / "reply_schema.json").read_text(encoding="utf-8")
    assert "skip" not in (run.out_dir / "prompt.txt").read_text(encoding="utf-8", errors="replace").lower()


def test_e2e_no_base_in_the_description_beats_the_models_answer(answers):
    """AN EXPLICIT STAND COMES FIRST (contracts/interpret.py I12).  The player
    typed "no base"; the model, asked the short question, answered "disc".
    The player's own words are kept, the rest of the answer is used, and a
    warning says what happened."""
    run = built(answers.runs, "no base")
    report = load_report(run)
    recipe = report["recipe"]
    assert recipe["base"] == "none", 'the description says "no base"; the model\'s "disc" must not win'
    assert Recipe.model_validate_json((run.out_dir / "recipe.json").read_bytes()).base.value == "none"
    assert report["recipe_origin"] == "model", "the style and the thickness of the answer are still used"
    assert (recipe["style"], recipe["thickness"]) == ("figure", "normal")
    assert interpret_warnings(run), "no warning says that the description's own words were kept for the stand"


def test_e2e_a_pawn_word_that_cannot_be_followed_is_reported(answers):
    """A WORD THAT COULD NOT BE FOLLOWED IS REPORTED (contracts/interpret.py
    I11, B9).  "pawn" asks for a spun piece; the dragon is neither symmetric
    nor solid enough to be spun, so it is built as a figure - and a warning
    with the word "spun" tells the player why, also when no model was asked."""
    run = built(answers.runs, "pawn word")
    reading = read_drawing(run)
    assert reading.symmetry < SPIN_MIN_SYMMETRY or reading.row_solidity < SPIN_MIN_SOLIDITY, "(the dragon cannot be spun)"
    report = load_report(run)
    assert report["recipe_origin"] == "baseline"
    assert report["recipe"]["style"] == "figure"
    assert [w for w in interpret_warnings(run) if "spun" in w.lower()], (
        f'no warning with the word "spun" says why the piece is not a pawn: {report["warnings"]}'
    )


# --------------------------------------------------------------------------
# revision 3.1 - the build report does not say the same thing twice
# (contracts/pipeline.py L7)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "doodle, size",
    [("robot", ()), ("cat", ("--work-size", "128"))],
    ids=["the robot, as the tool reads it by default", "the cat, read smaller"],
)
def test_e2e_what_the_pieces_own_drawing_has_to_say_is_listed_once_when_it_wears_an_item(tmp_path, doodle, size):
    """The outline of these two doodles does not quite join up, so reading
    them gives a warning (the robot's at the tool's own working size, the
    cat's at any).  A piece that wears an item is read twice - on its own,
    then with the item - and still the report and the printed summary say it
    once: exactly as for the piece on its own."""
    drawing = borrow(DOODLES / f"{doodle}.png", tmp_path / "drawings")
    with Image.open(drawing) as picture:
        width, height = picture.size
    badge = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(badge).ellipse(
        [0.44 * width, 0.5 * height, 0.56 * width, 0.5 * height + 0.12 * width], fill=(200, 40, 40, 255)
    )
    badge.save(tmp_path / "badge.png")
    quick = ("--desc", words_of(drawing), "--formats", "glb", "--sprites", "0", *size)
    runs = {
        "plain": run_build(tmp_path, "plain", drawing, doodle, *quick),
        "worn": run_build(tmp_path, "worn", drawing, doodle, *quick, "--item", str(tmp_path / "badge.png")),
    }
    plain, worn = built(runs, "plain"), built(runs, "worn")
    own = [w for w in load_report(plain)["warnings"] if w.startswith("sketch:")]
    assert own, f"(reading the {doodle} doodle gives a warning: an opening in its outline is treated as closed)"
    warnings = load_report(worn)["warnings"]
    assert len(set(warnings)) == len(warnings), f"report.json lists a warning twice: {warnings}"

    def times_printed(run, warning: str) -> int:
        sentence = " ".join(warning.partition(":")[2].split())[:40]
        return " ".join(run.out.split()).count(sentence)

    for warning in own:
        assert warnings.count(warning) == 1, f"report.json lists {warning!r} {warnings.count(warning)} times"
        assert times_printed(plain, warning) >= 1, "(the summary lists the warnings)"
        assert times_printed(worn, warning) == times_printed(plain, warning), (
            f"the printed summary says it {times_printed(worn, warning)} time(s) for the {doodle} with an item and "
            f"{times_printed(plain, warning)} time(s) for the {doodle} on its own"
        )
