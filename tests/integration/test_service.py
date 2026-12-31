"""End-to-end tests of the service: the real server, the real pipeline and
the real client, together.

A sketch2piece server is started on this computer (127.0.0.1, a port chosen
by the system, Blender off, no model - the built-in rules) with a temporary
folder for its pieces, and used the way another application would use it:
through ``sketch2piece.client``.  The results are checked the way a user
would check them: the document says "done", the files download and open (the
.glb is a real glTF, the sprite sheet has the promised frames), a blank page
is refused with a plain message, the password works, a restarted server still
has the piece.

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
from contracts.server import HIDDEN_FILE_KEYS, PIECE_DOCUMENT_FILE, HealthDocument, PieceDocument, ServerConfig
from sketch2piece.client import (
    Client,
    ClientInputError,
    PieceFailedError,
    ServerRefusedError,
)
from sketch2piece.server import make_server

HOST = "127.0.0.1"
PROJECT_ROOT = Path(contracts.__file__).resolve().parents[1]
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


def test_no_answer_names_a_folder_of_the_server(service, client, dragon):
    for text in (json.dumps(dragon.document), json.dumps(client.pieces()), json.dumps(client.health())):
        for needle in (str(service.data), service.data.as_posix(), str(service.data).replace("\\", "\\\\"), service.data.name):
            assert needle not in text, "the server's data folder shows in an answer"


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


def test_the_servers_folder_holds_the_piece_and_not_the_upload(service, dragon, downloaded):
    folder = service.data / dragon.id
    assert folder.is_dir()
    saved = json.loads((folder / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8"))
    assert PieceDocument.model_validate(saved) == PieceDocument.model_validate(dragon.document)
    assert (folder / "my_dragon.glb").read_bytes() == downloaded.files["glb"].read_bytes()
    for path in service.data.rglob("*"):
        if path.is_file():
            assert path.read_bytes() != dragon.sketch, f"the uploaded sketch was kept on the server as {path.name}"
            assert path.name != "my dragon.png"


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
    assert not folder.exists(), "the piece's folder is still on the server"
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
    piece = client.build(paint_dragon(), WORDS, name="keeper", formats=["glb"], **QUICK)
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
        assert (data / piece["id"] / "from-afar.glb").is_file()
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
