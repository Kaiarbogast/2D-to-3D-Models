"""End-to-end tests: rough sketch + a few words in, a board-game piece out.

Everything goes through the public command line (``main`` and
``python -m sketch2piece``) with the real modules, the built-in rules
(``--model none``) or a hand-written model reply (``--model file``), and
Blender switched off.  The results are checked the way a user would check
them: the files are there and open, the model is closed and the right height,
the description steered the shape, the colours of the drawing are on the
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
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

import contracts
from contracts.recipe import Recipe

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
        assert more_red_than_anything_else(on_the_model).all(), "the pawn was drawn in one red colour"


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
def test_e2e_texture_agrees_with_the_colour_per_point(studio, piece):
    """The .ply / .obj colour per point and the texture tell the same story:
    at (at least) 70 % of the triangle corners the texture has exactly the
    corner's own colour (contracts/shape.py G14; both drawings are far bigger
    than the smallest it is promised for)."""
    run = the_run(studio, piece)
    texture = picture_rgb(run.out_dir / f"{piece}_texture.png")
    point_colours, uv = obj_corners(the_obj(run))
    # (one step of slack for however many decimals the .obj writes its colours with)
    same = (np.abs(colours_at(texture, uv) - point_colours) <= 1).all(axis=-1)
    assert share(same) >= 0.70, f"only {share(same):.0%} of the corners have their own colour in the texture"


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
        assert more_red_than_anything_else(on_the_model).all(), "the pawn was drawn in one red colour"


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
