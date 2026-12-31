"""End-to-end tests of the service: the real server, the real pipeline and
the real client, together.

A sketch2piece server is started on this computer (127.0.0.1, a port chosen
by the system, Blender off, no model - the built-in rules) with a temporary
folder for its pieces, and used the way another application would use it:
through ``sketch2piece.client``.  The results are checked the way a user
would check them: the document says "done", the files download and open (the
.glb is a real glTF, the sprite sheet has the promised frames), a blank page
is refused with a plain message, the password works, a restarted server still
has the piece.  And what a piece wears: an item is put on a finished piece
(the project's own example drawings from ``examples/``), changed, hidden and
taken off again - the files are new after every change, and without the item
the model is the first build's again.  The uploaded drawings stay on the
server with the piece, are handed out by nobody, and go when the piece goes.

One test starts the server the way a person does - ``python -m sketch2piece
serve`` in a process of its own - and uses it from here.

Nothing is contacted but 127.0.0.1.  Every server is stopped and every
temporary folder removed afterwards, also when a test fails.
"""

from __future__ import annotations

import http.client
import io
import json
import math
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

import contracts
from contracts.client import TOKEN_ENV_VAR
from contracts.interpret import ModelConfig
from contracts.pipeline import BlenderMode
from contracts.recipe import Recipe
from contracts.server import (
    BUILD_SETTINGS_FILE,
    DRAWINGS_DIR,
    HIDDEN_FILE_KEYS,
    MARKER_FILE,
    PIECE_DOCUMENT_FILE,
    HealthDocument,
    PieceDocument,
    ServerConfig,
)
from sketch2piece.client import (
    Client,
    ClientInputError,
    PieceFailedError,
    ServerRefusedError,
)
from sketch2piece.server import make_server

HOST = "127.0.0.1"
PROJECT_ROOT = Path(contracts.__file__).resolve().parents[1]
EXAMPLES = PROJECT_ROOT / "examples"
PIECE_ID = re.compile(r"p[0-9a-f]{16}")
PASSWORD = "Serv1ce-pa55/word+=:~z"
TRACEBACK = "Traceback (most recent call last)"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
WORDS = "a green dragon with red wings"
# small and coarse, so that a build takes a moment, not a minute
QUICK = dict(work_size=64, mesh_step=4, sprites=4)


# --------------------------------------------------------------------------
# sketches, painted here
# --------------------------------------------------------------------------
def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def paint_dragon() -> bytes:
    """A green body, two red wings, two black eyes, on white paper."""
    image = Image.new("RGB", (200, 240), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    pen.ellipse((22, 70, 96, 168), fill=(205, 40, 36))
    pen.ellipse((104, 70, 178, 168), fill=(205, 40, 36))
    pen.ellipse((62, 36, 138, 222), fill=(58, 160, 72))
    pen.ellipse((82, 78, 94, 90), fill=(0, 0, 0))
    pen.ellipse((106, 78, 118, 90), fill=(0, 0, 0))
    return _png(image)


def paint_tower() -> bytes:
    image = Image.new("RGB", (160, 220), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    pen.rectangle((50, 40, 110, 200), fill=(90, 90, 200))
    pen.rectangle((40, 24, 120, 52), fill=(60, 60, 150))
    return _png(image)


def paint_nothing() -> bytes:
    return _png(Image.new("RGB", (160, 160), (255, 255, 255)))


# --------------------------------------------------------------------------
# the world these tests share
# --------------------------------------------------------------------------
def port_is_free(port: int) -> bool:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind((HOST, port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


class World:
    """Temporary folders and the servers started in them."""

    def __init__(self) -> None:
        self.mp = pytest.MonkeyPatch()
        self.root = Path(tempfile.mkdtemp(prefix="s2p_service_")).resolve()
        self.servers: list = []
        self.children: list[subprocess.Popen] = []
        self.count = 0
        self.mp.delenv(TOKEN_ENV_VAR, raising=False)
        self.mp.setenv("NO_PROXY", "*")
        self.mp.setenv("no_proxy", "*")
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            self.mp.delenv(name, raising=False)

    def folder(self, name: str) -> Path:
        self.count += 1
        folder = self.root / f"{name}{self.count}"
        folder.mkdir()
        return folder

    def serve(self, data: Path | None = None, token: str | None = None, **settings) -> SimpleNamespace:
        """Start a real server (real pipeline, Blender off, no model)."""
        data = data or self.folder("pieces")
        token_env = None
        if token is not None:
            token_env = "S2P_SERVICE_TEST_PW_" + secrets.token_hex(4).upper()
            self.mp.setenv(token_env, token)
        config = ServerConfig(
            host=HOST, port=0, data_dir=data, token_env=token_env, model=ModelConfig(), blender=BlenderMode.OFF,
            max_wait_s=300.0, **settings,
        )
        server = make_server(config)
        self.servers.append(server)
        server.start()
        return SimpleNamespace(server=server, url=server.url, port=server.port, data=data, token=token)

    def close(self) -> None:
        problems = []
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.wait(10)
        for server in self.servers:
            try:
                server.stop()
            except Exception as problem:  # noqa: BLE001
                problems.append(f"stop() raised {problem!r}")
        for server in self.servers:
            if not port_is_free(server.port):
                problems.append(f"port {server.port} is still taken after stop()")
        self.mp.undo()
        deadline = time.monotonic() + 10.0
        while self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
            if not self.root.exists():
                break
            if time.monotonic() >= deadline:
                problems.append(f"{self.root} could not be removed (is something still writing there?)")
                break
            time.sleep(0.1)
        if problems:
            raise AssertionError("; ".join(problems))


@pytest.fixture(scope="module")
def world():
    it = World()
    try:
        yield it
    finally:
        it.close()


@pytest.fixture(scope="module")
def service(world):
    return world.serve()


@pytest.fixture(scope="module")
def client(service):
    return Client(service.url, timeout_s=300)


@pytest.fixture(scope="module")
def dragon(world, service, client):
    """The piece most tests look at: built once, from a sketch FILE, with
    every kind of model file asked for."""
    sketch = paint_dragon()
    path = world.folder("sketches") / "my dragon.png"
    path.write_bytes(sketch)
    started = time.monotonic()
    document = client.build(path, WORDS, height_mm=50, **QUICK)
    return SimpleNamespace(sketch=sketch, path=path, document=document, id=document["id"], seconds=time.monotonic() - started)


@pytest.fixture(scope="module")
def downloaded(world, client, dragon):
    folder = world.root / "assets" / "dragon"
    return SimpleNamespace(folder=folder, files=client.download(dragon.id, folder))


def piece_folders(data: Path) -> list[str]:
    return sorted(entry.name for entry in data.iterdir() if entry.is_dir() and re.fullmatch(r"p[0-9a-f]{16}", entry.name))


def raw_get(port: int, path: str, headers: dict | None = None):
    connection = http.client.HTTPConnection(HOST, port, timeout=30)
    try:
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict((key.lower(), value) for key, value in response.getheaders()), response.read()
    finally:
        connection.close()


def revision_folders(folder: Path) -> list[str]:
    """The folders of builds inside a piece's folder (r0, r1, ...)."""
    return sorted(entry.name for entry in folder.iterdir() if entry.is_dir() and re.fullmatch(r"r\d+", entry.name))


def kept_drawings(folder: Path) -> dict[str, bytes]:
    """The uploaded drawings a piece's folder keeps: file name -> content."""
    drawings = folder / DRAWINGS_DIR
    return {entry.name: entry.read_bytes() for entry in sorted(drawings.iterdir())} if drawings.is_dir() else {}


def holders(root: Path, data: bytes) -> list[str]:
    """Every file below ``root`` that holds ``data``."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() and data in path.read_bytes())


def eventually(check, message: str, seconds: float = 10.0) -> None:
    """Tidying up may trail the answer by a moment - but not by more."""
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, message
        time.sleep(0.05)


def glb_numbers(data: bytes) -> list:
    """The model inside a .glb file: for every mesh its corner points and its
    triangles, as the numbers stored in the file."""
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and length == len(data)
    json_length, json_type = struct.unpack("<I4s", data[12:20])
    assert json_type == b"JSON"
    scene = json.loads(data[20:20 + json_length].decode("utf-8"))
    start = 20 + json_length
    binary_length, binary_type = struct.unpack("<I4s", data[start:start + 8])
    assert binary_type == b"BIN\x00"
    binary = data[start + 8:start + 8 + binary_length]
    numbers = []
    for mesh in scene["meshes"]:
        for primitive in mesh["primitives"]:
            for what, index in (("points", primitive["attributes"]["POSITION"]), ("triangles", primitive.get("indices"))):
                if index is None:
                    continue
                accessor = scene["accessors"][index]
                view = scene["bufferViews"][accessor["bufferView"]]
                offset = view.get("byteOffset", 0)
                numbers.append((what, accessor["count"], accessor["type"], accessor["componentType"], binary[offset:offset + view["byteLength"]]))
    assert numbers, "the .glb holds no model"
    return numbers


def never_handed_out(port: int, pid: str, drawings, item_ids=(), headers: dict | None = None, statuses=(400, 404, 405)) -> None:
    """Whatever address is guessed for a kept drawing, the answer is a
    refusal and holds no drawing."""
    guesses = [
        "files/base", "files/drawings/base", "files/drawings%2Fbase", "files/..%2Fdrawings%2Fbase", "files/%2e%2e/drawings/base",
        "files/../drawings/base", "files/..%5Cdrawings%5Cbase", "files/r0/../../drawings/base", "files/drawings", "files/drawings/",
        "files/piece.json", "drawings/base", "drawings", "drawings/", "base", f"../{pid}/drawings/base", "bundle.zip/drawings/base",
    ]
    for item in item_ids:
        guesses += [
            f"files/item-{item}", f"files/drawings/item-{item}", f"files/drawings%2Fitem-{item}", f"files/..%2Fdrawings%2Fitem-{item}",
            f"files/../drawings/item-{item}", f"drawings/item-{item}", f"items/{item}", f"items/{item}/drawing", f"items/{item}/drawings/item-{item}",
            "items", "items/", f"items/item-{item}",
        ]
    for guess in guesses:
        status, _, body = raw_get(port, f"/api/pieces/{pid}/{guess}", headers)
        assert status in statuses, f"GET /api/pieces/<id>/{guess} answered {status}"
        for drawing in drawings:
            assert drawing not in body, f"GET /api/pieces/<id>/{guess} handed out an uploaded drawing"


# ==========================================================================
# the ordinary round trip
# ==========================================================================
def test_health_says_what_is_running(service, client):
    health = client.health()
    HealthDocument.model_validate(health)
    assert health["status"] == "ok" and health["name"] == "sketch2piece" and health["api_version"] == 1
    assert health["auth_required"] is False and health["model"] == "none"
    assert isinstance(health["version"], str) and health["version"]


def test_a_sketch_and_a_few_words_come_back_as_a_finished_piece(service, client, dragon):
    document = dragon.document
    model = PieceDocument.model_validate(document)  # the server's answer, as the client hands it on, fits the contract
    assert model.status.value == "done" and model.error is None
    assert document["name"] == "my_dragon", "without a name the piece is called after the sketch file"
    assert re.fullmatch(r"p[0-9a-f]{16}", document["id"])
    assert document["created"].endswith("Z") and document["finished"].endswith("Z")
    assert document["recipe_origin"] == "baseline", "no model is set up, so the built-in rules made the recipe"
    Recipe.model_validate(document["recipe"])
    assert document["recipe"]["tuning"]["height_mm"] == 50
    assert document["recipe"]["tuning"]["mesh_step"] == 4
    stats = document["stats"]
    assert stats["vertex_count"] > 0 and stats["face_count"] > 0 and stats["watertight"] is True
    assert math.isclose(stats["size_mm"][1], 50, rel_tol=0.05), f"the piece was asked to be 50 mm tall, it is {stats['size_mm'][1]:.1f} mm"
    assert set(document["timings_s"]) >= {"sketch", "interpret", "shape", "export", "total"}
    expected = {"glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta", "recipe", "regions", "prompt", "schema"}
    assert set(document["files"]) == expected, "every file of the build except the server's own report"
    for hidden in HIDDEN_FILE_KEYS:
        assert hidden not in document["files"]
    for key, address in document["files"].items():
        assert address.startswith(f"/api/pieces/{document['id']}/files/"), key
    assert document["files"]["glb"].endswith("/my_dragon.glb")
    assert document["bundle"] == f"/api/pieces/{document['id']}/bundle.zip"
    assert client.get(dragon.id) == document, "asking again gives the same document"


def only_listed_files_are_handed_out(port: int, folder: Path, document: dict, headers: dict | None = None, statuses=(400, 404, 405)) -> int:
    """Go through everything that is really in the piece's folder on the
    server.  A file the document does not list - the kept drawings, the
    server's own notes, the build's report, whatever else is there - is asked
    for under every address a guesser might try: none of them hands it out.
    Returns how many files were tried."""
    pid = document["id"]
    current = f"r{document['revision']}"
    listed = {address.rsplit("/", 1)[1] for address in document["files"].values()}
    tried = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(folder).as_posix()
        if relative.startswith(current + "/") and path.name in listed:
            continue  # one of the listed files
        content = path.read_bytes()
        encoded = relative.replace("/", "%2F")
        guesses = {f"files/..%2F{encoded}", f"files/../{relative}", f"files/{current}/../{relative}", f"files/{current}%2F..%2F{encoded}", relative, encoded}
        if "/" in relative:
            guesses |= {f"files/{relative}", f"files/{encoded}", f"files/./{relative}", f"files//{relative}"}
        if path.name not in listed:  # (a listed file of the same name is, rightly, handed out under that name)
            guesses |= {f"files/{path.name}", f"files/{path.name.upper()}", f"files/{path.name}%00", f"files/{path.name}/", f"files/./{path.name}"}
        for guess in sorted(guesses):
            status, _, body = raw_get(port, f"/api/pieces/{pid}/{guess}", headers)
            assert status in statuses, f"GET /api/pieces/<id>/{guess} answered {status}"
            assert len(content) < 16 or content not in body, f"GET /api/pieces/<id>/{guess} handed out {relative}, which the piece does not list"
        tried += 1
    return tried


def folder_spellings(folder: Path) -> list[bytes]:
    """The ways a folder's full name may be written into a file."""
    return [text.encode("utf-8") for text in (str(folder), folder.as_posix(), str(folder).replace("\\", "\\\\"), str(folder).replace("\\", "/").lower(), str(folder).lower())]


def test_no_answer_names_a_folder_of_the_server(service, client, dragon, downloaded):
    for text in (json.dumps(dragon.document), json.dumps(client.pieces()), json.dumps(client.health())):
        for needle in (str(service.data), service.data.as_posix(), str(service.data).replace("\\", "\\\\"), service.data.name):
            assert needle not in text, "the server's data folder shows in an answer"
    # ... and neither does a file that is handed out, alone or in the zip
    for key, path in downloaded.files.items():
        content = path.read_bytes()
        for needle in folder_spellings(service.data):
            assert needle not in content and needle not in content.lower(), f"the file {key} names the server's data folder"
    bundle = client.bundle(dragon.id)
    for needle in folder_spellings(service.data):
        assert needle not in bundle, "the zip names the server's data folder"


def test_the_downloaded_model_is_a_real_gltf_file(downloaded):
    data = downloaded.files["glb"].read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and length == len(data)
    chunk_length, chunk_type = struct.unpack("<I4s", data[12:20])
    assert chunk_type == b"JSON"
    scene = json.loads(data[20:20 + chunk_length].decode("utf-8"))
    assert scene["asset"]["version"] == "2.0" and scene["meshes"]
    assert data[20 + chunk_length + 4:20 + chunk_length + 8] == b"BIN\x00", "the model's numbers travel in the same file"


def test_the_downloaded_sprite_sheet_has_the_frames_that_were_asked_for(downloaded):
    meta = json.loads(downloaded.files["sprites_meta"].read_text(encoding="utf-8"))
    assert set(meta) == {"image", "frames", "columns", "rows", "frame_width", "frame_height", "step_deg", "tilt_deg", "anchor", "mm_per_pixel"}
    assert (meta["frames"], meta["columns"], meta["rows"], meta["step_deg"]) == (4, 2, 2, 90)
    assert meta["image"] == downloaded.files["sprites"].name == "my_dragon_sprites.png"
    with Image.open(downloaded.files["sprites"]) as sheet:
        assert sheet.mode == "RGBA"
        assert sheet.size == (meta["columns"] * meta["frame_width"], meta["rows"] * meta["frame_height"])
        alpha = sheet.getchannel("A")
        assert alpha.getextrema() == (0, 255), "transparent background, solid piece"
        for index in range(meta["frames"]):
            left, top = (index % meta["columns"]) * meta["frame_width"], (index // meta["columns"]) * meta["frame_height"]
            frame = alpha.crop((left, top, left + meta["frame_width"], top + meta["frame_height"]))
            assert frame.getbbox() is not None, f"frame {index} of the sprite sheet is empty"


def test_the_other_downloaded_files_open_too(downloaded, dragon):
    files = downloaded.files
    assert set(files) == set(dragon.document["files"])
    for key, path in files.items():
        assert isinstance(path, Path) and path.parent == downloaded.folder and path.is_file() and path.stat().st_size > 0, key
        assert path.name == dragon.document["files"][key].rsplit("/", 1)[1]
    for key in ("preview", "texture", "regions"):
        with Image.open(files[key]) as picture:
            picture.load()
            assert picture.size[0] > 0
    Recipe.model_validate_json(files["recipe"].read_text(encoding="utf-8"))
    assert WORDS in files["prompt"].read_text(encoding="utf-8")
    page = files["viewer"].read_text(encoding="utf-8")
    assert "<html" in page.lower() and "http://" not in page and "https://" not in page
    assert files["stl"].stat().st_size > 84 and files["obj"].read_text(encoding="utf-8").count("\nv ") > 3
    assert "my_dragon_texture.png" in files["mtl"].read_text(encoding="utf-8")
    assert sorted(entry.name for entry in downloaded.folder.iterdir()) == sorted(path.name for path in files.values())


def test_single_files_and_the_zip_hold_the_same_bytes_as_the_download(client, dragon, downloaded):
    for key in ("glb", "sprites", "recipe"):
        assert client.fetch(dragon.id, key) == downloaded.files[key].read_bytes(), key
    with zipfile.ZipFile(io.BytesIO(client.bundle(dragon.id))) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == sorted(path.name for path in downloaded.files.values())
        for path in downloaded.files.values():
            assert archive.read(path.name) == path.read_bytes(), path.name
    with pytest.raises(ClientInputError):
        client.fetch(dragon.id, "report")


def test_the_servers_folder_holds_the_piece_and_keeps_its_drawing_to_itself(service, client, dragon, downloaded):
    """The uploaded drawing stays on the server, with the piece, so that the
    piece can be built again when its items change - under a name of the
    server's own, and handed out by nobody."""
    folder = service.data / dragon.id
    assert folder.is_dir()
    saved = json.loads((folder / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8"))
    assert PieceDocument.model_validate(saved) == PieceDocument.model_validate(dragon.document)
    assert dragon.document["revision"] == 0 and dragon.document["items"] == []
    assert revision_folders(folder) == ["r0"], "the first build's files are in the folder r0"
    assert (folder / "r0" / "my_dragon.glb").read_bytes() == downloaded.files["glb"].read_bytes()
    assert Recipe.model_validate_json((folder / "base_recipe.json").read_text(encoding="utf-8")) == Recipe.model_validate(dragon.document["recipe"])
    assert kept_drawings(folder) == {"base": dragon.sketch}, "the drawing is kept with the piece, byte for byte - and nothing else is"
    assert (folder / MARKER_FILE).read_bytes() == b"", "the server's empty marker lies in the piece's folder (rule S14)"
    assert (folder / BUILD_SETTINGS_FILE).is_file(), "what the piece was first asked for is kept with it, for the server alone"
    for path in service.data.rglob("*"):
        if path.is_file():
            assert path.name != "my dragon.png", "the sender's file name is not used on the server"
            if path.read_bytes() == dragon.sketch:
                where = path.relative_to(service.data).parts
                assert len(where) == 3 and PIECE_ID.fullmatch(where[0]) and where[1:] == (DRAWINGS_DIR, "base"), f"the uploaded sketch is also kept as {path}"
    # nobody is handed it: not as one of the files, not in the zip, not by guessing an address
    for key, path in downloaded.files.items():
        assert path.read_bytes() != dragon.sketch, f"the file {key} is the uploaded sketch"
    with zipfile.ZipFile(io.BytesIO(client.bundle(dragon.id))) as archive:
        for name in archive.namelist():
            assert name != "base" and DRAWINGS_DIR not in name and archive.read(name) != dragon.sketch, f"{name} in the zip"
            assert Path(name).name not in (MARKER_FILE, BUILD_SETTINGS_FILE), f"{name} in the zip is one of the server's own papers"
    never_handed_out(service.port, dragon.id, [dragon.sketch])
    assert only_listed_files_are_handed_out(service.port, folder, dragon.document) >= 3, "the drawing, piece.json and the report are there at least"


def test_the_example_from_the_contract_works_as_written(world, service, monkeypatch):
    """Nothing but a sketch file and a few words, every setting at its
    default - the three lines the client contract shows, in an application's
    own folder."""
    application = world.folder("application")
    monkeypatch.chdir(application)
    (application / "dragon.png").write_bytes(paint_dragon())

    s2p = Client(service.url)
    piece = s2p.build("dragon.png", "a green dragon with red wings")
    written = s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])

    assert piece["status"] == "done" and piece["name"] == "dragon"
    assert set(piece["files"]) == {"glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta", "recipe", "regions", "prompt", "schema"}
    assert math.isclose(piece["stats"]["size_mm"][1], piece["recipe"]["tuning"]["height_mm"], rel_tol=0.05)
    assert sorted(entry.name for entry in (application / "assets" / "dragon").iterdir()) == ["dragon.glb", "dragon_sprites.json", "dragon_sprites.png"]
    assert written["glb"].read_bytes()[:4] == b"glTF"
    meta = json.loads(written["sprites_meta"].read_text(encoding="utf-8"))
    assert (meta["frames"], meta["columns"], meta["rows"]) == (16, 4, 4), "sixteen directions unless asked otherwise"
    with Image.open(written["sprites"]) as sheet:
        assert sheet.size == (4 * meta["frame_width"], 4 * meta["frame_height"])
    assert sorted(entry.name for entry in application.iterdir()) == ["assets", "dragon.png"], "the client writes nothing but what was asked for"


def test_build_without_waiting_then_wait_for_it(service, client):
    first = client.build(paint_tower(), "a blue tower", name="tower", wait=False, formats=["glb"], **QUICK)
    PieceDocument.model_validate(first)
    assert first["status"] in ("queued", "running") and first["files"] == {} and first["name"] == "tower"
    finished = client.wait(first["id"], timeout_s=300, poll_s=0.2)
    assert finished["id"] == first["id"] and finished["status"] == "done"
    assert set(finished["files"]) == {"glb", "preview", "viewer", "sprites", "sprites_meta", "recipe", "regions", "prompt", "schema"}
    assert client.fetch(first["id"], "glb")[:4] == b"glTF"
    listing = client.pieces()
    assert listing[0]["id"] == first["id"], "the list is newest first"
    assert {entry["id"] for entry in listing} >= {first["id"]}


def test_a_recipe_sent_along_is_what_the_piece_is_built_from(client, dragon):
    recipe = json.loads(json.dumps(dragon.document["recipe"]))
    recipe["subject"] = "a dragon, second edition"
    recipe["tuning"]["height_mm"] = 30.0
    recipe["tuning"]["texture_size"] = 256
    document = client.build(dragon.sketch, "these words are not interpreted", name="again", recipe=recipe, sprites=0, formats=["glb", "stl"], work_size=64)
    assert document["status"] == "done" and document["recipe_origin"] == "file"
    assert Recipe.model_validate(document["recipe"]) == Recipe.model_validate(recipe)
    assert set(document["files"]) == {"glb", "stl", "preview", "viewer", "recipe", "regions", "prompt", "schema"}, "no sprite sheet was asked for"
    assert json.loads(client.fetch(document["id"], "recipe"))["subject"] == "a dragon, second edition"


def test_a_blank_page_raises_PieceFailedError_with_a_plain_message(service, client):
    before = len(client.pieces())
    with pytest.raises(PieceFailedError) as caught:
        client.build(paint_nothing(), "nothing at all", name="blank", **QUICK)
    error = caught.value
    assert (error.status, error.kind) == (422, "SketchEmptyError")
    assert error.message and TRACEBACK not in error.message and str(service.data) not in error.message
    assert error.piece["status"] == "failed" and error.piece["error"] == {"kind": error.kind, "message": error.message}
    PieceDocument.model_validate(error.piece)
    assert client.get(error.piece["id"])["status"] == "failed", "a failed piece can still be asked about"
    assert len(client.pieces()) == before + 1
    with pytest.raises((ServerRefusedError, ClientInputError)):
        client.fetch(error.piece["id"], "glb")


@pytest.mark.parametrize("label,data", [
    ("words", b"this is a text file, not a picture\n" * 20),
    ("half a png", PNG_SIGNATURE + b"\x00\x00\x00\rIHDR" + bytes(40)),
    ("random bytes", bytes((index * 37 + 11) % 256 for index in range(3000))),
])
def test_bytes_that_are_no_picture_raise_PieceFailedError(service, client, label, data):
    with pytest.raises(PieceFailedError) as caught:
        client.build(data, "not a picture", **QUICK)
    assert (caught.value.status, caught.value.kind) == (422, "SketchInputError"), label
    assert caught.value.message and TRACEBACK not in caught.value.message
    assert client.health()["status"] == "ok"


def test_what_the_server_does_not_know_or_accept_is_refused(service, client):
    with pytest.raises(ServerRefusedError) as caught:
        client.get("p" + "0" * 16)
    assert caught.value.status == 404
    with pytest.raises(ServerRefusedError) as caught:
        client.delete("p" + "f" * 16)
    assert caught.value.status == 404
    before = len(client.pieces())
    for bad in (dict(height_mm=1000), dict(mesh_step=99), dict(sprites=-1), dict(formats=["dae"]), dict(name="../evil")):
        with pytest.raises((ServerRefusedError, ClientInputError)) as caught:
            client.build(paint_tower(), "a tower", **bad)
        if isinstance(caught.value, ServerRefusedError):
            assert caught.value.status == 400 and next(iter(bad)) in caught.value.message, bad
    assert len(client.pieces()) == before, "a refused request leaves no piece behind"


def test_the_built_in_page_is_served_and_loads_nothing_from_elsewhere(service):
    status, headers, body = raw_get(service.port, "/")
    assert status == 200 and headers["content-type"].startswith("text/html")
    page = body.decode("utf-8")
    assert "http://" not in page and "https://" not in page and "<html" in page.lower()
    assert "/api/pieces" in page, "the page talks to the server it came from"


def test_delete_removes_the_piece_and_its_folder(service, client):
    piece = client.build(paint_tower(), "a tower to throw away", name="gone", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    folder = service.data / piece["id"]
    assert folder.is_dir()
    assert client.delete(piece["id"]) is None
    assert not folder.exists(), "the piece's folder - its drawing included - is still on the server"
    with pytest.raises(ServerRefusedError) as caught:
        client.get(piece["id"])
    assert caught.value.status == 404
    assert piece["id"] not in {entry["id"] for entry in client.pieces()}
    with pytest.raises(ServerRefusedError) as caught:
        client.delete(piece["id"])
    assert caught.value.status == 404


# ==========================================================================
# the password
# ==========================================================================
@pytest.fixture(scope="module")
def locked(world):
    return world.serve(token=PASSWORD)


def test_password_round_trip(locked):
    open_health = Client(locked.url, timeout_s=60).health()
    assert open_health["auth_required"] is True, "health needs no password and says that one is required"
    status, headers, _ = raw_get(locked.port, "/")
    assert status == 200, "the page needs no password"
    for wrong in (Client(locked.url, timeout_s=60), Client(locked.url, "not-the-password", timeout_s=60), Client(locked.url, PASSWORD + "x", timeout_s=60)):
        for call in (wrong.pieces, lambda: wrong.get("p" + "0" * 16), lambda: wrong.build(paint_tower(), "a tower", **QUICK)):
            with pytest.raises(ServerRefusedError) as caught:
                call()
            assert caught.value.status == 401 and PASSWORD not in str(caught.value)
    assert piece_folders(locked.data) == [], "a request without the password must not leave anything on the server"
    right = Client(locked.url, PASSWORD, timeout_s=300)
    assert right.pieces() == []
    assert PASSWORD not in repr(right)
    piece = right.build(paint_tower(), "a tower behind a password", name="locked", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    assert piece["status"] == "done" and right.fetch(piece["id"], "glb")[:4] == b"glTF"
    for path in locked.data.rglob("*"):
        if path.is_file():
            assert PASSWORD.encode() not in path.read_bytes(), f"the password was written to {path.name}"
    status, _, body = raw_get(locked.port, piece["files"]["glb"])
    assert status == 401, "files need the password too"
    status, _, body = raw_get(locked.port, piece["files"]["glb"], {"Authorization": f"Bearer {PASSWORD}"})
    assert status == 200 and body[:4] == b"glTF"


def test_the_password_from_the_environment_is_used(world, locked):
    world.mp.setenv(TOKEN_ENV_VAR, PASSWORD)
    try:
        assert isinstance(Client(locked.url, timeout_s=60).pieces(), list)
    finally:
        world.mp.delenv(TOKEN_ENV_VAR, raising=False)
    with pytest.raises(ServerRefusedError) as caught:
        Client(locked.url, timeout_s=60).pieces()
    assert caught.value.status == 401


def test_a_big_sketch_without_the_password_is_told_401_not_cut_off(locked):
    """The server refuses before it has read the picture.  The client must
    still get the server's answer (401), not a broken connection."""
    big = PNG_SIGNATURE + os.urandom(3 * 1024 * 1024)
    for attempt in range(3):
        with pytest.raises(ServerRefusedError) as caught:
            Client(locked.url, timeout_s=60).build(big, "three megabytes and no password")
        assert caught.value.status == 401, f"attempt {attempt}"
    assert Client(locked.url, PASSWORD, timeout_s=60).health()["status"] == "ok"


def test_a_sketch_larger_than_the_server_accepts_is_told_413_not_cut_off(world):
    small = world.serve(max_body_bytes=64 * 1024)
    client = Client(small.url, timeout_s=60)
    for size in (80 * 1024, 2 * 1024 * 1024):
        with pytest.raises(ServerRefusedError) as caught:
            client.build(PNG_SIGNATURE + os.urandom(size), "too big for this server")
        assert caught.value.status == 413, f"{size} bytes"
    assert piece_folders(small.data) == [] and client.health()["status"] == "ok"
    piece = client.build(paint_tower(), "small enough", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    assert piece["status"] == "done"


# ==========================================================================
# restart
# ==========================================================================
def test_a_restarted_server_still_has_the_finished_pieces(world):
    data = world.folder("kept")
    first = world.serve(data=data)
    client = Client(first.url, timeout_s=300)
    sketch, shield = paint_dragon(), (EXAMPLES / "shield.png").read_bytes()
    piece = client.build(sketch, WORDS, name="keeper", formats=["glb"], **QUICK)
    piece = client.add_item(piece["id"], EXAMPLES / "shield.png", **SHIELD_AT)
    assert piece["revision"] == 1 and [item["id"] for item in piece["items"]] == ["shield"]
    model = client.fetch(piece["id"], "glb")
    with pytest.raises(PieceFailedError) as caught:
        client.build(paint_nothing(), "blank", name="blank")
    failed = caught.value.piece
    first.server.stop()
    assert port_is_free(first.port)
    (data / "not-a-piece").mkdir()
    (data / "not-a-piece" / "notes.txt").write_text("mine", encoding="utf-8")

    second = world.serve(data=data)
    again = Client(second.url, timeout_s=300)
    listing = [entry["id"] for entry in again.pieces()]
    assert sorted(listing) == sorted([failed["id"], piece["id"]]), "exactly the pieces of the earlier run"
    if failed["created"] != piece["created"]:  # (made within the same second, either order is fair)
        assert listing == [failed["id"], piece["id"]], "newest first, also after a restart"
    assert PieceDocument.model_validate(again.get(piece["id"])) == PieceDocument.model_validate(piece)
    assert again.get(failed["id"])["status"] == "failed"
    assert again.fetch(piece["id"], "glb") == model
    assert again.health()["pieces"] == 2
    assert kept_drawings(data / piece["id"]) == {"base": sketch, "item-shield": shield}
    never_handed_out(second.port, piece["id"], [sketch, shield], ["shield"])
    assert only_listed_files_are_handed_out(second.port, data / piece["id"], again.get(piece["id"])) >= 4
    # ... with what it wears - and that can still be changed, built the way the piece was first asked for
    changed = again.change_item(piece["id"], "shield", rotate_deg=45)
    assert changed["status"] == "done" and changed["revision"] == 2 and changed["name"] == "keeper"
    (item,) = changed["items"]
    assert (item["id"], item["rotate_deg"], item["placement"], item["x"], item["scale"]) == ("shield", 45, "beside", 0.85, 0.5)
    assert again.fetch(piece["id"], "glb") != model, "after the change the same address has the new model"
    assert changed["files"] == piece["files"], "the same kinds of files as were first asked for (only the .glb as model file)"
    assert json.loads(again.fetch(piece["id"], "sprites_meta"))["frames"] == 4 and changed["recipe"]["tuning"]["mesh_step"] == 4
    assert kept_drawings(data / piece["id"]) == {"base": sketch, "item-shield": shield}
    assert again.delete(piece["id"]) is None and not (data / piece["id"]).exists()
    assert (data / "not-a-piece" / "notes.txt").read_text(encoding="utf-8") == "mine"


# ==========================================================================
# started the way a person starts it: python -m sketch2piece serve
# ==========================================================================
SERVE_DRIVER = r"""
import os, runpy, sys, threading, time, _thread

def _watch():
    try:
        sys.stdin.readline()             # the test writes a line (or goes away)
    finally:
        _thread.interrupt_main()         # what Ctrl+C does to the program
        time.sleep(20)
        os._exit(97)                     # it did not stop: never leave a server behind

def _guard():
    time.sleep(240)
    os._exit(96)

threading.Thread(target=_watch, daemon=True).start()
threading.Thread(target=_guard, daemon=True).start()
sys.argv = ["sketch2piece"] + sys.argv[1:]
runpy.run_module("sketch2piece", run_name="__main__", alter_sys=True)
"""


def child_env() -> dict:
    env = {key: value for key, value in os.environ.items() if key != TOKEN_ENV_VAR}
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_python_m_sketch2piece_serve_help(world):
    result = subprocess.run([sys.executable, "-m", "sketch2piece", "serve", "--help"], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=120, env=child_env(), cwd=str(world.root))
    assert result.returncode == 0, result.stderr[-2000:]
    for option in ("--host", "--port", "--data", "--token-env", "--model", "--blender", "--workers", "--keep"):
        assert option in result.stdout, f"the help does not mention {option}"
    assert TRACEBACK not in result.stdout + result.stderr


def test_python_m_sketch2piece_serve_says_so_when_the_port_is_taken(world, service):
    result = subprocess.run(
        [sys.executable, "-m", "sketch2piece", "serve", "--port", str(service.port), "--data", str(world.root / "never-used"), "--blender", "off"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=child_env(), cwd=str(world.root),
    )
    assert result.returncode == 1, f"exit code {result.returncode}\n{result.stdout[-1000:]}\n{result.stderr[-1000:]}"
    assert "--port" in result.stderr and TRACEBACK not in result.stderr
    assert Client(service.url, timeout_s=60).health()["status"] == "ok", "the server that holds the port is not disturbed"


def test_a_server_started_from_the_command_line_is_used_from_another_program(world):
    data = world.folder("cli")
    driver = world.root / "serve_driver.py"
    driver.write_text(SERVE_DRIVER, encoding="utf-8")
    child = subprocess.Popen(
        [sys.executable, str(driver), "serve", "--host", HOST, "--port", "0", "--data", str(data), "--blender", "off", "--model", "none"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        env=child_env(), cwd=str(world.root),
    )
    world.children.append(child)
    printed: list[str] = []
    errors: list[str] = []
    readers = [threading.Thread(target=lambda: printed.extend(iter(child.stdout.readline, "")), daemon=True),
               threading.Thread(target=lambda: errors.extend(iter(child.stderr.readline, "")), daemon=True)]
    for reader in readers:
        reader.start()
    try:
        deadline = time.monotonic() + 90
        address = None
        while address is None and time.monotonic() < deadline and child.poll() is None:
            found = re.search(r"http://127\.0\.0\.1:(\d{2,5})", "".join(printed))
            address = found.group(0) if found else None
            time.sleep(0.05)
        assert address, f"the server did not print its address:\n{''.join(printed)[-1500:]}\n{''.join(errors)[-1500:]}"
        client = Client(address, timeout_s=300)
        assert client.health()["auth_required"] is False
        piece = client.build(paint_dragon(), WORDS, name="from-afar", formats=["glb"], **QUICK)
        assert piece["status"] == "done" and client.fetch(piece["id"], "glb")[:4] == b"glTF"
        assert (data / piece["id"] / "r0" / "from-afar.glb").is_file(), "the first build's files are in the piece's folder r0"
        assert kept_drawings(data / piece["id"]) == {"base": paint_dragon()}
        child.stdin.write("stop\n")
        child.stdin.flush()
        code = child.wait(60)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(10)
        for reader in readers:
            reader.join(5)
        for stream in (child.stdin, child.stdout, child.stderr):
            try:
                stream.close()
            except OSError:
                pass
    assert code == 0, f"interrupted like Ctrl+C the server must stop cleanly (exit code 0), got {code}\n{''.join(errors)[-1500:]}"
    assert TRACEBACK not in "".join(printed) + "".join(errors)
    assert port_is_free(int(address.rsplit(":", 1)[1])), "the port is still taken after the server stopped"
    log = "".join(printed)
    assert "POST" in log and "/api/pieces" in log and " 201" in log, "the log shows the request that made the piece"
    assert WORDS not in log, "the log must not show what was sent"


# ==========================================================================
# what a piece wears: items, through the real server, pipeline and client
# (data: the project's own example drawings in examples/)
# ==========================================================================
SHIELD_AT = dict(placement="beside", x=0.85, y=0.45, scale=0.5)


@pytest.fixture(scope="module")
def pawn(service, client):
    """The example pawn, built once - and what its first build looked like."""
    words = (EXAMPLES / "pawn.txt").read_text(encoding="utf-8").strip()
    document = client.build(EXAMPLES / "pawn.png", words, formats=["glb", "stl"], **QUICK)
    files = {key: client.fetch(document["id"], key) for key in document["files"]}
    return SimpleNamespace(
        id=document["id"], document=document, files=files, folder=service.data / document["id"],
        drawing=(EXAMPLES / "pawn.png").read_bytes(), shield=(EXAMPLES / "shield.png").read_bytes(), house=(EXAMPLES / "house.png").read_bytes(),
    )


def wearing_the_shield(client, pawn) -> dict:
    """The pawn's document with one item called 'shield' on it (put on now
    if an earlier test did not leave it so)."""
    document = client.get(pawn.id)
    if [item["id"] for item in document["items"]] != ["shield"]:
        for item in document["items"]:
            client.remove_item(pawn.id, item["id"])
        document = client.add_item(pawn.id, EXAMPLES / "shield.png", **SHIELD_AT)
    return document


def part_names(document: dict) -> list[str]:
    return [part["name"] for part in document["recipe"]["parts"]]


def test_an_item_is_put_on_a_finished_piece_and_every_file_is_built_anew(service, client, pawn):
    first = pawn.document
    assert first["status"] == "done" and first["name"] == "pawn" and first["revision"] == 0 and first["items"] == []
    assert revision_folders(pawn.folder) == ["r0"] and kept_drawings(pawn.folder) == {"base": pawn.drawing}

    dressed = client.add_item(pawn.id, EXAMPLES / "shield.png", **SHIELD_AT)

    PieceDocument.model_validate(dressed)
    assert dressed["id"] == pawn.id and dressed["status"] == "done" and dressed["error"] is None
    assert dressed["revision"] == 1, "one change was made"
    assert len(dressed["items"]) == 1
    item = dressed["items"][0]
    assert item["id"] == "shield", "without an id the item is called after its drawing's file"
    assert (item["placement"], item["x"], item["y"], item["scale"]) == ("beside", 0.85, 0.45, 0.5)
    assert (item["rotate_deg"], item["flip"], item["thickness"], item["hidden"]) == (0, False, None, False), "what was not given is the server's default"
    assert (dressed["name"], dressed["created"]) == (first["name"], first["created"]), "it is still the same piece"
    assert client.get(pawn.id) == dressed, "asking again gives the same document"
    assert dressed in client.pieces()

    # the same addresses as before - with new content
    for key, address in first["files"].items():
        assert dressed["files"].get(key) == address, f"{key}: the address of a file does not change"
    assert dressed["bundle"] == first["bundle"]
    new = {key: client.fetch(pawn.id, key) for key in dressed["files"]}
    for key in ("glb", "stl", "preview", "sprites", "recipe"):
        assert new[key] != pawn.files[key], f"{key}: after a change the same address must give the new file"
    assert glb_numbers(new["glb"]) != glb_numbers(pawn.files["glb"]), "the model itself has changed"
    Recipe.model_validate(dressed["recipe"])
    assert "shield" in part_names(dressed) and "shield" not in part_names(first), "the item is a part of the piece now, under its own name"
    assert dressed["stats"]["vertex_count"] > 0 and dressed["stats"]["face_count"] > 0
    for text in (json.dumps(dressed), json.dumps(client.pieces())):
        for needle in (str(service.data), service.data.as_posix(), str(service.data).replace("\\", "\\\\"), service.data.name):
            assert needle not in text, "the server's data folder shows in an answer"

    # on the server: the new build's folder instead of the old one, the item's drawing kept beside the piece's
    eventually(lambda: revision_folders(pawn.folder) == ["r1"], "after the change only the new build's folder (r1) is kept")
    assert kept_drawings(pawn.folder) == {"base": pawn.drawing, "item-shield": pawn.shield}
    saved = json.loads((pawn.folder / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8"))
    assert PieceDocument.model_validate(saved) == PieceDocument.model_validate(dressed), "piece.json is rewritten"

    # nobody is handed a drawing: not in the folder a client downloads, not in the zip, not by guessing
    for key, data in new.items():
        assert data not in (pawn.drawing, pawn.shield), f"the file {key} is an uploaded drawing"
        for needle in folder_spellings(service.data):
            assert needle not in data and needle not in data.lower(), f"the file {key} of the dressed piece names the server's data folder"
    with zipfile.ZipFile(io.BytesIO(client.bundle(pawn.id))) as archive:
        assert sorted(archive.namelist()) == sorted(address.rsplit("/", 1)[1] for address in dressed["files"].values())
        for name in archive.namelist():
            assert archive.read(name) not in (pawn.drawing, pawn.shield), f"{name} in the zip is an uploaded drawing"
    never_handed_out(service.port, pawn.id, [pawn.drawing, pawn.shield], ["shield"])
    assert only_listed_files_are_handed_out(service.port, pawn.folder, dressed) >= 4, "two drawings, piece.json and the report are there at least"


def test_an_item_is_changed_and_only_what_was_given_changes(service, client, pawn):
    before = wearing_the_shield(client, pawn)
    old_model = client.fetch(pawn.id, "glb")

    changed = client.change_item(pawn.id, "shield", placement="front", x=0.5, rotate_deg=30)

    PieceDocument.model_validate(changed)
    assert changed["status"] == "done" and changed["revision"] == before["revision"] + 1
    (item,) = changed["items"]
    assert (item["id"], item["placement"], item["x"], item["rotate_deg"]) == ("shield", "front", 0.5, 30)
    assert (item["y"], item["scale"], item["flip"], item["hidden"]) == (before["items"][0]["y"], before["items"][0]["scale"], False, False), "the rest stays"
    assert changed["files"] == before["files"]
    turned_model = client.fetch(pawn.id, "glb")
    assert turned_model != old_model and glb_numbers(turned_model) != glb_numbers(old_model), "worn differently, the model is a different one"
    eventually(lambda: revision_folders(pawn.folder) == [f"r{changed['revision']}"], "only the newest build's folder is kept")
    assert kept_drawings(pawn.folder)["base"] == pawn.drawing and set(kept_drawings(pawn.folder)) == {"base", "item-shield"}
    kept = kept_drawings(pawn.folder)["item-shield"]

    # a new drawing for the same item: the old one goes, the settings stay
    redrawn = client.change_item(pawn.id, "shield", drawing=EXAMPLES / "house.png")
    assert redrawn["revision"] == changed["revision"] + 1 and redrawn["items"] == changed["items"]
    assert kept_drawings(pawn.folder) == {"base": pawn.drawing, "item-shield": pawn.house}
    if kept != pawn.house:
        assert holders(pawn.folder, kept) == [], "the replaced drawing is still on the server"
    assert client.fetch(pawn.id, "glb") != turned_model
    never_handed_out(service.port, pawn.id, [pawn.drawing, pawn.house], ["shield"])

    # hidden: kept with the piece, but the piece is built without it
    hidden = client.change_item(pawn.id, "shield", hidden=True)
    assert hidden["revision"] == redrawn["revision"] + 1 and hidden["items"][0]["hidden"] is True and hidden["items"][0]["id"] == "shield"
    assert "shield" not in part_names(hidden)
    assert glb_numbers(client.fetch(pawn.id, "glb")) == glb_numbers(pawn.files["glb"]), "with its only item hidden the model is the first build's"
    assert set(kept_drawings(pawn.folder)) == {"base", "item-shield"}, "a hidden item's drawing is still kept"
    shown = client.change_item(pawn.id, "shield", hidden=False)
    assert shown["items"][0]["hidden"] is False and "shield" in part_names(shown)


def test_taking_the_item_off_gives_the_first_builds_model_again(service, client, pawn):
    before = wearing_the_shield(client, pawn)

    undressed = client.remove_item(pawn.id, "shield")

    PieceDocument.model_validate(undressed)
    assert undressed["status"] == "done" and undressed["revision"] == before["revision"] + 1 and undressed["items"] == []
    assert undressed["files"] == pawn.document["files"], "the same files under the same addresses as after the first build"
    assert client.get(pawn.id) == undressed
    model = client.fetch(pawn.id, "glb")
    assert glb_numbers(model) == glb_numbers(pawn.files["glb"]), "without the item the model is again the first build's"
    assert undressed["stats"] == pawn.document["stats"]
    assert Recipe.model_validate(undressed["recipe"]) == Recipe.model_validate(pawn.document["recipe"])
    assert "shield" not in part_names(undressed)
    assert kept_drawings(pawn.folder) == {"base": pawn.drawing}, "the drawing of an item that was taken off is removed"
    eventually(lambda: revision_folders(pawn.folder) == [f"r{undressed['revision']}"], "only the newest build's folder is kept")
    with pytest.raises(ServerRefusedError) as caught:
        client.remove_item(pawn.id, "shield")
    assert caught.value.status == 404, "it is not worn any more"
    assert client.get(pawn.id) == undressed


def test_deleting_a_dressed_piece_removes_its_drawings_with_it(service, client):
    tower = paint_tower()
    crown = (EXAMPLES / "wizard.png").read_bytes()
    piece = client.build(tower, "a tower to dress and throw away", name="doomed", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    dressed = client.add_item(piece["id"], crown, "flag", placement="front", y=0.2, scale=0.3)
    assert dressed["revision"] == 1 and [item["id"] for item in dressed["items"]] == ["flag"]
    folder = service.data / piece["id"]
    assert kept_drawings(folder) == {"base": tower, "item-flag": crown}

    assert client.delete(piece["id"]) is None

    assert not folder.exists(), "the piece's folder - drawings included - is still on the server"
    assert piece["id"] not in {entry["id"] for entry in client.pieces()}
    for call in (lambda: client.get(piece["id"]), lambda: client.add_item(piece["id"], crown, "again"),
                 lambda: client.change_item(piece["id"], "flag", x=0.5), lambda: client.remove_item(piece["id"], "flag")):
        with pytest.raises(ServerRefusedError) as caught:
            call()
        assert caught.value.status == 404
    assert not folder.exists(), "asking about a removed piece must not bring its folder back"
    never_handed_out(service.port, piece["id"], [tower, crown], ["flag"])
    assert holders(service.data, crown) == [], "the item's drawing is still somewhere on the server"


def test_a_piece_that_is_tidied_away_takes_its_drawings_with_it(world):
    """A server told to keep one finished piece: when a second is made, the
    first goes - with the drawings that were kept for it."""
    small = world.serve(max_pieces=1)
    client = Client(small.url, timeout_s=300)
    pawn, shield = (EXAMPLES / "pawn.png").read_bytes(), (EXAMPLES / "shield.png").read_bytes()
    first = client.build(pawn, "a pawn that will make room", name="first", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    client.add_item(first["id"], shield, "shield", **SHIELD_AT)
    folder = small.data / first["id"]
    assert kept_drawings(folder) == {"base": pawn, "item-shield": shield}

    second = client.build(paint_tower(), "a tower", name="second", formats=["glb"], sprites=0, work_size=64, mesh_step=4)

    eventually(lambda: not folder.exists(), "with more finished pieces than the server keeps, the oldest - folder and drawings - is removed")
    assert [entry["id"] for entry in client.pieces()] == [second["id"]]
    assert holders(small.data, pawn) == [] and holders(small.data, shield) == [], "a drawing of the removed piece is still on the server"
    with pytest.raises(ServerRefusedError) as caught:
        client.add_item(first["id"], shield, "again")
    assert caught.value.status == 404
    assert not folder.exists() and holders(small.data, shield) == [], "a request for a removed piece must not bring anything back"
    never_handed_out(small.port, first["id"], [pawn, shield], ["shield"])
    assert client.get(second["id"])["status"] == "done" and piece_folders(small.data) == [second["id"]]


def test_a_change_that_is_refused_or_fails_leaves_the_real_piece_exactly_as_it_was(service, client):
    tower = paint_tower()
    shield = (EXAMPLES / "shield.png").read_bytes()
    piece = client.build(tower, "a tower with a flag", name="steady", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    before = client.add_item(piece["id"], shield, "flag", placement="front", y=0.25, scale=0.3)
    folder = service.data / piece["id"]
    model = client.fetch(piece["id"], "glb")
    no_picture = b"this is a text file, not a picture\n" * 20

    refusals = [
        ("the id is taken", lambda: client.add_item(piece["id"], shield, "flag"), 409, "ItemExists"),
        ("no such item to change", lambda: client.change_item(piece["id"], "banner", x=0.2), 404, None),
        ("no such item to take off", lambda: client.remove_item(piece["id"], "banner"), 404, None),
        ("an item that is no picture", lambda: client.add_item(piece["id"], no_picture, "broken"), 422, "SketchInputError"),
        ("a new drawing that is no picture", lambda: client.change_item(piece["id"], "flag", drawing=no_picture, x=0.9), 422, "SketchInputError"),
    ]
    for label, call, status, kind in refusals:
        with pytest.raises(ServerRefusedError) as caught:
            call()
        error = caught.value
        assert not isinstance(error, PieceFailedError), f"{label}: the piece did not fail - the change was refused"
        assert error.status == status and (kind is None or error.kind == kind), f"{label}: {error.status} {error.kind} {error.message}"
        assert TRACEBACK not in error.message and str(service.data) not in error.message and service.data.as_posix() not in error.message, label
        assert error.message or status != 422, f"{label}: the message says what is wrong with the picture"
        assert client.get(piece["id"]) == before, f"{label}: the piece is not as it was"
        assert client.fetch(piece["id"], "glb") == model, f"{label}: the model is not the one from before"
        eventually(lambda: revision_folders(folder) == ["r1"], f"{label}: the folder of the failed attempt is removed")
        eventually(lambda: kept_drawings(folder) == {"base": tower, "item-flag": shield}, f"{label}: the kept drawings are not as they were")
        eventually(lambda: holders(folder, no_picture) == [], f"{label}: the drawing sent with the failed request is still on the server")
    saved = json.loads((folder / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8"))
    assert PieceDocument.model_validate(saved) == PieceDocument.model_validate(before)

    # a piece that could not be built wears nothing
    with pytest.raises(PieceFailedError) as failed:
        client.build(paint_nothing(), "nothing at all", name="blank", **QUICK)
    with pytest.raises(ServerRefusedError) as caught:
        client.add_item(failed.value.piece["id"], shield, "flag")
    assert (caught.value.status, caught.value.kind) == (409, "NotReady") and not isinstance(caught.value, PieceFailedError)

    # wrong arguments never reach the server
    for call in (lambda: client.add_item(piece["id"], shield, "not an id"), lambda: client.change_item(piece["id"], "flag"),
                 lambda: client.change_item(piece["id"], "flag", x="left"), lambda: client.add_item(piece["id"], b"", "empty")):
        with pytest.raises(ClientInputError):
            call()
    assert client.get(piece["id"]) == before
    assert client.health()["status"] == "ok"


def test_items_need_the_password_too(locked):
    right = Client(locked.url, PASSWORD, timeout_s=300)
    shield = (EXAMPLES / "shield.png").read_bytes()
    tower = paint_tower()
    piece = right.build(tower, "a tower behind a password", name="guarded", formats=["glb"], sprites=0, work_size=64, mesh_step=4)
    dressed = right.add_item(piece["id"], shield, "flag", placement="front", y=0.25, scale=0.3)
    folder = locked.data / piece["id"]
    for wrong in (Client(locked.url, timeout_s=60), Client(locked.url, "not-the-password", timeout_s=60)):
        for call in (lambda: wrong.add_item(piece["id"], shield, "second"), lambda: wrong.change_item(piece["id"], "flag", hidden=True),
                     lambda: wrong.remove_item(piece["id"], "flag")):
            with pytest.raises(ServerRefusedError) as caught:
                call()
            assert caught.value.status == 401 and PASSWORD not in str(caught.value)
    assert right.get(piece["id"]) == dressed, "a request without the password must change nothing"
    assert kept_drawings(folder) == {"base": tower, "item-flag": shield} and revision_folders(folder) == ["r1"]
    never_handed_out(locked.port, piece["id"], [tower, shield], ["flag"], statuses=(401,))
    never_handed_out(locked.port, piece["id"], [tower, shield], ["flag"], {"Authorization": f"Bearer {PASSWORD}"})
    assert only_listed_files_are_handed_out(locked.port, folder, dressed, {"Authorization": f"Bearer {PASSWORD}"}) >= 4
    assert only_listed_files_are_handed_out(locked.port, folder, dressed, statuses=(401,)) >= 4
    for path in locked.data.rglob("*"):
        if path.is_file():
            assert PASSWORD.encode() not in path.read_bytes(), f"the password was written to {path.name}"
    assert right.remove_item(piece["id"], "flag")["items"] == []


# ==========================================================================
# a server that is killed outright  (contract revision 3.1, rule S14:
# no drawing outlives its piece - and no finished piece is removed on a guess)
# ==========================================================================
class CommandLineServer:
    """``python -m sketch2piece serve`` on a data folder, in a program of its
    own - so that it can be killed without any warning."""

    def __init__(self, world, data: Path) -> None:
        driver = world.root / "serve_driver.py"
        driver.write_text(SERVE_DRIVER, encoding="utf-8")
        self.child = subprocess.Popen(
            [sys.executable, str(driver), "serve", "--host", HOST, "--port", "0", "--data", str(data), "--blender", "off", "--model", "none"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            env=child_env(), cwd=str(world.root),
        )
        world.children.append(self.child)
        self.printed: list[str] = []
        self.errors: list[str] = []
        self.readers = [threading.Thread(target=lambda: self.printed.extend(iter(self.child.stdout.readline, "")), daemon=True),
                        threading.Thread(target=lambda: self.errors.extend(iter(self.child.stderr.readline, "")), daemon=True)]
        for reader in self.readers:
            reader.start()
        deadline = time.monotonic() + 90
        found = None
        while found is None and time.monotonic() < deadline and self.child.poll() is None:
            found = re.search(r"http://127\.0\.0\.1:(\d{2,5})", "".join(self.printed))
            time.sleep(0.05)
        if found is None:
            self.end(kill=True)
            raise AssertionError(f"the server did not print its address:\n{''.join(self.printed)[-1500:]}\n{''.join(self.errors)[-1500:]}")
        self.address, self.port = found.group(0), int(found.group(1))

    def end(self, kill: bool = False):
        """Stop it the way Ctrl+C does - or, with ``kill``, without any
        warning.  Gives the exit code (None if it had to be cut off)."""
        code = None
        try:
            if kill:
                self.child.kill()
            elif self.child.poll() is None:
                self.child.stdin.write("stop\n")
                self.child.stdin.flush()
            code = self.child.wait(60)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            code = None
        finally:
            if self.child.poll() is None:
                self.child.kill()
                self.child.wait(10)
            for reader in self.readers:
                reader.join(5)
            for stream in (self.child.stdin, self.child.stdout, self.child.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        return code


def says_number(line: str, number: int) -> bool:
    """The line holds this number as a number of its own - not inside a word,
    a longer number, a time, an address or a path."""
    return re.search(rf"(?<![\w.:,/\\-]){number}(?!\w)(?![.:,/\\-]\w)", line) is not None


def files_of(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_a_server_killed_while_pieces_are_being_made_leaves_none_of_their_drawings_behind(world):
    data = world.folder("killed")
    sketch, shield, tall = paint_dragon(), (EXAMPLES / "shield.png").read_bytes(), paint_tower()
    scribbled = Image.open(io.BytesIO(sketch)).convert("RGB")
    ImageDraw.Draw(scribbled).rectangle((1, 1, 9, 9), fill=(10, 10, 10))
    another = _png(scribbled)
    assert len({sketch, tall, another}) == 3

    first = CommandLineServer(world, data)
    try:
        client = Client(first.address, timeout_s=300)
        keeper = client.build(sketch, WORDS, name="keeper", formats=["glb"], **QUICK)
        keeper = client.add_item(keeper["id"], EXAMPLES / "shield.png", **SHIELD_AT)
        with pytest.raises(PieceFailedError) as caught:
            client.build(paint_nothing(), "blank", name="blank")
        failed = caught.value.piece
        # two more pieces are asked for - and the server is killed before either is finished
        being_made = client.build(tall, "a tall blue tower", name="never-finished", wait=False)
        in_line = client.build(another, "one more dragon", name="never-started", wait=False)
    finally:
        first.end(kill=True)
    assert port_is_free(first.port)
    assert being_made["status"] in ("queued", "running") and in_line["status"] in ("queued", "running")
    unfinished = {being_made["id"]: tall, in_line["id"]: another}
    left = [pid for pid in unfinished if (data / pid).is_dir()]
    for pid in left:
        assert (data / pid / MARKER_FILE).is_file(), "a piece's folder holds the server's marker from its first moment"

    # what earlier crashes might have left, put there by hand: six unfinished folders with the server's marker ...
    planted = []
    for index in range(6):
        folder = data / f"p00000000000000a{index}"
        (folder / DRAWINGS_DIR).mkdir(parents=True)
        (folder / MARKER_FILE).write_bytes(b"")
        (folder / DRAWINGS_DIR / "base").write_bytes(PNG_SIGNATURE + b"PLANTED-LEFTOVER-DRAWING %d" % index)
        if index % 2:
            record = {"id": folder.name, "name": "leftover", "status": ("queued", "running", "queued")[index // 2], "created": "2026-01-01T00:00:00Z"}
            (folder / PIECE_DOCUMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
        planted.append(folder)
    # ... and five whose record says "done" or "failed" in a way this version cannot take in: never removed on a guess
    guessed = {}
    for index in range(5):
        folder = data / f"p00000000000000b{index}"
        (folder / DRAWINGS_DIR).mkdir(parents=True)
        (folder / MARKER_FILE).write_bytes(b"")
        (folder / DRAWINGS_DIR / "base").write_bytes(PNG_SIGNATURE + b"KEPT-ON-A-GUESS %d" % index)
        record = [
            {"status": "done"}, {"status": "failed", "written_by": "another version"}, {"id": folder.name, "status": "done"},
            {**keeper, "id": folder.name, "made_by_version": 99}, {**failed, "id": "pabcdefabcdefabcd"},
        ][index]
        (folder / PIECE_DOCUMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
        guessed[folder] = files_of(folder)

    second = CommandLineServer(world, data)
    try:
        again = Client(second.address, timeout_s=300)
        listed = {entry["id"]: entry for entry in again.pieces()}
        assert {keeper["id"], failed["id"]} <= set(listed), "the finished pieces of the killed server are still there"
        assert not set(listed) & ({folder.name for folder in planted} | {folder.name for folder in guessed} | {"pabcdefabcdefabcd"})
        removed = len(planted)
        for pid, drawing in unfinished.items():
            if pid in listed:  # (finished in the instant before the kill: then it is a finished piece like any other)
                assert listed[pid]["status"] in ("done", "failed")
                continue
            eventually(lambda: not (data / pid).exists(), "the folder of a piece that was never finished is still there after the restart")
            assert holders(data, drawing) == [], "THE DRAWING OF A PIECE THAT WAS NEVER FINISHED IS STILL ON THE SERVER"
            assert raw_get(second.port, f"/api/pieces/{pid}")[0] == 404
            removed += pid in left
        eventually(lambda: not any(folder.exists() for folder in planted), "an unfinished folder with the server's marker is still there after the restart")
        assert holders(data, b"PLANTED-LEFTOVER-DRAWING") == []
        for folder, was in guessed.items():
            assert folder.is_dir() and files_of(folder) == was, f"{folder.name}: its record says done or failed - it must be left exactly as it was"

        # the finished piece is as it was, keeps its drawings to itself - and can still be changed
        assert PieceDocument.model_validate(again.get(keeper["id"])) == PieceDocument.model_validate(keeper)
        assert again.get(failed["id"])["status"] == "failed"
        folder = data / keeper["id"]
        assert kept_drawings(folder) == {"base": sketch, "item-shield": shield}
        assert (folder / MARKER_FILE).read_bytes() == b"" and (folder / BUILD_SETTINGS_FILE).is_file()
        never_handed_out(second.port, keeper["id"], [sketch, shield], ["shield"])
        assert only_listed_files_are_handed_out(second.port, folder, again.get(keeper["id"])) >= 5
        changed = again.change_item(keeper["id"], "shield", rotate_deg=45)
        assert changed["status"] == "done" and changed["revision"] == 2 and changed["name"] == "keeper"
        assert (folder / MARKER_FILE).is_file() and kept_drawings(folder) == {"base": sketch, "item-shield": shield}
        fresh = again.build(tall, "a tall blue tower", name="tower", formats=["glb"], **QUICK)
        assert fresh["status"] == "done", "the drawing of the piece that was never finished can simply be sent again"
    finally:
        code = second.end()
    assert code == 0, f"the restarted server must stop cleanly, got exit code {code}\n{''.join(second.errors)[-1500:]}"

    # what the operator was told on standard error: how many were removed, how many left alone - and no folder path
    said = [line.strip() for line in second.errors if line.strip()]
    text = "\n".join(said)
    assert TRACEBACK not in text

    def names_no_folder(line: str) -> bool:
        return data.name.lower() not in line.lower() and world.root.name.lower() not in line.lower()

    assert any(says_number(line, removed) and names_no_folder(line) for line in said), (
        f"one line on standard error must say, without any folder path, how many unfinished pieces were removed ({removed}); it said:\n{text}")
    assert any(says_number(line, len(guessed)) and names_no_folder(line) for line in said), (
        f"one line on standard error must say, without any folder path, how many pieces were left alone ({len(guessed)}); it said:\n{text}")
