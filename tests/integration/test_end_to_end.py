"""End-to-end tests: rough sketch + a few words in, a board-game piece out.

Everything goes through the public command line (``main`` and
``python -m sketch2piece``) with the real modules, the built-in rules
(``--model none``) or a hand-written model reply (``--model file``), and
Blender switched off.  The results are checked the way a user would check
them: the files are there and open, the model is closed and the right height,
the description steered the shape, the page loads nothing from the internet.

Three deliberately wobbly drawings are made with Pillow:

    pawn       one colour, symmetric                 "a chess pawn ..."
    character  green body, two red side blobs,       "a green monster ..."
               black eye dots, black outline
    token      a blue disc with a yellow star        "a flat token ..."

The five builds are run once (module fixture) and shared by all tests.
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
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

import contracts
from contracts.recipe import Recipe

TRACEBACK = "Traceback (most recent call last)"
WORK_SIZE = "56"
HEIGHTS = {"pawn": 45.0, "character": 60.0, "token": 30.0}
WORDS = {
    "pawn": "a chess pawn for my board game",
    "character": "a green monster with two wings and big eyes",
    "token": "a flat token with a yellow star on it",
}
EXPECTED_STYLE = {"pawn": "pawn", "character": "figure", "token": "token"}
PIECES = ("pawn", "character", "token")
ALL_KEYS = {"glb", "stl", "ply", "obj", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"}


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
                 "--work-size", WORK_SIZE, "--blender", "off", *extra]
            )
        run.out_dir, run.name, run.piece = out, piece, piece
        runs[key] = run
        return run

    for piece in PIECES:
        build(piece, piece, "--desc", WORDS[piece], "--model", "none", "--height", str(HEIGHTS[piece]))

    # The same character again, this time with a (hand-written) model reply
    # that turns the two red side blobs into thin parts behind the body.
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
                    "--response", str(reply), "--height", str(HEIGHTS["character"]))
        run.reply_text = reply_text

    # ... and once more from the recipe.json the first build saved (no AI, no rules).
    saved_recipe = runs["character"].out_dir / "recipe.json"
    if saved_recipe.is_file():
        build("character_again", "character", "--recipe", str(saved_recipe))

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


def read_obj(path: Path):
    vertices, colors, faces = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            numbers = [float(value) for value in line.split()[1:]]
            vertices.append(numbers[:3])
            colors.append(numbers[3:6])
        elif line.startswith("f "):
            faces.append([int(token.split("/")[0]) - 1 for token in line.split()[1:4]])
    return vertices, colors, faces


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
    for name in (f"{piece}.glb", f"{piece}.stl", f"{piece}.ply", f"{piece}.obj", "preview.png", "viewer.html",
                 "recipe.json", "regions.png", "prompt.txt", "reply_schema.json", "report.json"):
        assert (run.out_dir / name).is_file(), name
    assert not (run.out_dir / "response.txt").exists()
    assert report["recipe_origin"] == "baseline"
    assert report["blender_used"] is False
    assert not list(run.out_dir.glob("*.blend"))


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_glb_is_a_valid_binary_gltf_matching_the_report(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    data = (run.out_dir / f"{piece}.glb").read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF"
    assert version == 2
    assert length == len(data), "the length in the GLB header must be the file size"
    json_length, json_type = struct.unpack_from("<I4s", data, 12)
    assert json_type == b"JSON"
    document = json.loads(data[20 : 20 + json_length].decode("utf-8"))
    bin_length, bin_type = struct.unpack_from("<I4s", data, 20 + json_length)
    assert bin_type == b"BIN\x00"
    assert 20 + json_length + 8 + bin_length == len(data)
    assert document["asset"]["version"] == "2.0"
    primitive = document["meshes"][0]["primitives"][0]
    accessors = document["accessors"]
    assert accessors[primitive["attributes"]["POSITION"]]["count"] == stats["vertex_count"]
    assert accessors[primitive["attributes"]["COLOR_0"]]["count"] == stats["vertex_count"]
    assert accessors[primitive["indices"]]["count"] == 3 * stats["face_count"]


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
def test_e2e_model_is_closed_and_the_report_says_so_truthfully(studio, piece):
    run = the_run(studio, piece)
    stats = load_report(run)["stats"]
    vertices, _, faces = read_obj(run.out_dir / f"{piece}.obj")
    assert len(vertices) == stats["vertex_count"]
    assert len(faces) == stats["face_count"]
    edges = Counter()
    for a, b, c in faces:
        for edge in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(edge))] += 1
    odd = [edge for edge, count in edges.items() if count % 2]
    assert not odd, f"{len(odd)} edges are not shared by an even number of triangles: the surface has a hole"
    assert isinstance(stats["watertight"], bool)
    assert stats["watertight"] == all(count == 2 for count in edges.values())
    assert stats["volume_mm3"] > 0
    assert stats["components"] >= 1


@pytest.mark.parametrize("piece", PIECES)
def test_e2e_model_has_the_requested_height_and_stands_on_the_ground(studio, piece):
    run = the_run(studio, piece)
    report = load_report(run)
    wanted = HEIGHTS[piece]
    assert report["recipe"]["tuning"]["height_mm"] == wanted
    assert report["stats"]["size_mm"][1] == pytest.approx(wanted, rel=0.01)
    vertices, _, _ = read_obj(run.out_dir / f"{piece}.obj")
    ys = [v[1] for v in vertices]  # OBJ is written Y-up, like the model itself
    assert max(ys) - min(ys) == pytest.approx(wanted, rel=0.011)
    assert abs(min(ys)) <= 0.011 * wanted, "the lowest point of the piece is at height 0"
    xs, zs = [v[0] for v in vertices], [v[2] for v in vertices]
    assert min(xs) < 0 < max(xs) and min(zs) < 0 < max(zs), "the piece is centred"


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
    _, colors, _ = read_obj(run.out_dir / "pawn.obj")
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
    assert set(report["files"]) == ALL_KEYS | {"response"}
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
    assert (again.out_dir / "character.stl").read_bytes() == (first.out_dir / "character.stl").read_bytes(), (
        "the same drawing and the same recipe must give the same model"
    )
    assert not (again.out_dir / "response.txt").exists()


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
         "--blender", "off", "--formats", "glb,stl"],
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert TRACEBACK.encode() not in done.stdout + done.stderr
    assert done.stdout.strip(), "progress and the summary go to standard output"
    folder = tmp_path / "out" / "token"
    for name in ("token.glb", "token.stl", "preview.png", "viewer.html", "recipe.json", "report.json"):
        assert (folder / name).is_file() and (folder / name).stat().st_size > 0, name
    assert not (folder / "token.obj").exists() and not (folder / "token.ply").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_e2e_python_m_sketch2piece_check(tmp_path):
    done = _python_m(["check"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert done.stdout.strip()
    assert TRACEBACK.encode() not in done.stdout + done.stderr


def test_e2e_python_m_sketch2piece_refuses_nonsense_without_a_traceback(tmp_path):
    for args in (["frobnicate"], ["build"], ["build", "--sketch", str(tmp_path / "missing.png")]):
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
         "--work-size", "40", "--blender", "off", "--formats", "glb"],
        cwd=tmp_path,
    )
    assert TRACEBACK.encode() not in done.stdout + done.stderr, done.stderr.decode(errors="replace")[-800:]
    assert done.returncode in (0, 1), done.returncode
    assert (out / "dragon.glb").is_file() and (out / "report.json").is_file(), "the piece itself must have been built"
    recipe = Recipe.model_validate_json((out / "recipe.json").read_bytes())
    assert recipe.subject == words
