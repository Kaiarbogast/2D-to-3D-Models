"""Contract tests for ``sketch2piece.server`` (black box).

Written from contracts/server.py, contracts/server.yaml and
contracts/pipeline.py only.  A stand-in ``build`` function plays the pipeline;
the server is reached the way any program on the network reaches it: plain
web requests, here always to 127.0.0.1 on a port chosen by the system.

Every rule S1 - S23 has at least one test carrying its number.  On top of
what each test checks itself, every answer is held to the rules that apply to
all answers (see conftest.py): no server folder in it, no uploaded drawing in
it, no password in it, no traceback, errors are JSON error documents,
cross-origin header only when switched on.

Since contract revision 3 a piece can wear items (contracts/items.py) and the
server keeps the uploaded drawings, privately, with the piece.  The second
half of this file (S19 - S23 and "the drawings stay private") is about that.
"""

from __future__ import annotations

import io
import json
import os
import re
import socket
import struct
import threading
import time
import urllib.parse
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts.blender import BlenderError
from contracts.common import SAFE_NAME_PATTERN, Sketch2PieceError
from contracts.export import ExportFormat, ExportIOError
from contracts.interpret import BackendKind, ModelConfig, ModelUnavailableError
from contracts.items import ITEM_FIELDS, MAX_ITEM_ID_CHARS, MAX_ITEMS, OUTFIT_FILE, Item, Outfit, Placement
from contracts.pipeline import BASE_RECIPE_FILE, BlenderMode, BuildRequest, PipelineInputError, RecipeOrigin
from contracts.recipe import BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.server import (
    API_VERSION,
    DEFAULT_PORT,
    DEFAULT_TOKEN_ENV,
    DRAWINGS_DIR,
    HIDDEN_FILE_KEYS,
    PIECE_DOCUMENT_FILE,
    PIECE_ID_PATTERN,
    ErrorDocument,
    HealthDocument,
    ItemChange,
    ItemRequest,
    PieceDocument,
    PieceError,
    PieceList,
    PieceRequest,
    PieceServerModule,
    PieceStatus,
    RunningServer,
    ServerConfig,
    ServerError,
    ServerInputError,
    ServerStartError,
)
from contracts.shape import ShapeEmptyError, ShapeStats
from contracts.sketch import SketchEmptyError, SketchInputError, SketchOptions
from sketch2piece.server import main, make_server

HOST = "127.0.0.1"
PASSWORD = "s3cret-Pa55/w0rd+=:~x"
OLLAMA = ModelConfig(kind="ollama", model="qwen-test:2b", url="http://127.0.0.1:9")
JSON_HEADERS = {"Content-Type": "application/json"}
TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?Z")
ALL_OPTIONS = (
    "--host", "--port", "--data", "--token-env", "--allow-browser", "--model", "--model-name",
    "--model-url", "--no-image", "--think", "--questions", "--api-key-env", "--blender", "--blender-path",
    "--max-upload-mb", "--workers", "--keep",
)


def when(text: str) -> datetime:
    """A time as the contract writes it: UTC, ISO 8601, ending in Z."""
    assert isinstance(text, str) and TIME_RE.fullmatch(text), f"not 'UTC, ISO 8601, ending in Z': {text!r}"
    return datetime.fromisoformat(text[:-1] + "+00:00")


def refused(error_type, config, build):
    """``make_server`` must raise ``error_type`` - and if it wrongly hands
    back a server instead, that server is stopped before the test fails."""
    server = None
    try:
        with pytest.raises(error_type) as caught:
            server = make_server(config, build)
    finally:
        if server is not None:
            server.stop()
    return caught.value


def same(first, second) -> bool:
    """Two piece documents (or lists of them) say the same - whether a field
    that is null was written out or left out makes no difference."""
    if isinstance(first, list) or isinstance(second, list):
        return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second))
    return PieceDocument.model_validate(first) == PieceDocument.model_validate(second)


def files_in(folder: Path) -> list[Path]:
    return [path for path in folder.rglob("*") if path.is_file()] if folder.is_dir() else []


def listing_of(folder: Path) -> set[str]:
    return {entry.name for entry in folder.iterdir()} if folder.is_dir() else set()


PLANTED_BASE = b"PLANTED-BASE-DRAWING " + bytes(range(64, 128))


def planted_drawing(item_id: str) -> bytes:
    return b"PLANTED-ITEM-DRAWING " + item_id.encode() + b" " + bytes(range(32, 96))


def plant_piece(data: Path, pid: str, *, name: str = "planted", status: str = "done", created: str = "2026-01-05T10:00:00Z", files=None,
                revision: int = 0, items=(), drawings: bool = True, base_recipe: bool = True) -> dict:
    """Write a piece folder by hand, the way an earlier run of the server
    would have left it (see WHAT IS KEPT WHERE in contracts/server.py):
    ``<data>/<id>/piece.json``, its files in ``r<revision>/``, the drawings
    in ``drawings/`` and the piece's own recipe as ``base_recipe.json``."""
    folder = data / pid
    folder.mkdir(parents=True)
    items = tuple(items)
    if status == "done":
        files = files if files is not None else {"glb": (f"{name}.glb", b"glTF planted " + pid.encode())}
        (folder / f"r{revision}").mkdir()
        for filename, content in files.values():
            (folder / f"r{revision}" / filename).write_bytes(content)
        if drawings:
            (folder / DRAWINGS_DIR).mkdir()
            (folder / DRAWINGS_DIR / "base").write_bytes(PLANTED_BASE)
            for item in items:
                (folder / DRAWINGS_DIR / f"item-{item.id}").write_bytes(planted_drawing(item.id))
        if base_recipe:
            (folder / BASE_RECIPE_FILE).write_text(Recipe(subject="planted").model_dump_json(indent=2), encoding="utf-8")
        document = PieceDocument(
            id=pid,
            name=name,
            status=PieceStatus.DONE,
            created=created,
            finished=created,
            warnings=("sketch: planted warning",),
            recipe=Recipe(subject="planted"),
            recipe_origin=RecipeOrigin.BASELINE,
            stats=ShapeStats(
                vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=(),
            ),
            timings_s={"total": 0.5},
            files={key: f"/api/pieces/{pid}/files/{filename}" for key, (filename, _) in files.items()},
            bundle=f"/api/pieces/{pid}/bundle.zip",
            revision=revision,
            items=items,
        )
    elif status == "failed":
        document = PieceDocument(
            id=pid, name=name, status=PieceStatus.FAILED, created=created, finished=created,
            error=PieceError(kind="SketchEmptyError", message="Nothing was drawn."),
        )
    else:
        document = PieceDocument(id=pid, name=name, status=PieceStatus(status), created=created)
    (folder / PIECE_DOCUMENT_FILE).write_text(document.model_dump_json(), encoding="utf-8")
    return document.model_dump(mode="json")


# ==========================================================================
# The module and the server object
# ==========================================================================
def test_module_exports_make_server_and_main():
    import sketch2piece.server as module

    assert isinstance(module, PieceServerModule)
    assert callable(make_server) and callable(main)


def test_make_server_claims_a_real_port_and_tells_its_address(lab, kit):
    srv = lab.serve(start=False)
    server = srv.server
    assert isinstance(server, RunningServer)
    assert server.host == HOST
    assert isinstance(server.port, int) and not isinstance(server.port, bool)
    assert 0 < server.port < 65536, "port 0 asks the system for a free port; the real one must be reported"
    assert server.url == f"http://{HOST}:{server.port}"
    assert not kit.can_bind(server.port), "make_server must claim the port"


def test_make_server_does_not_answer_before_start(lab, kit):
    srv = lab.serve(start=False)
    try:
        early = kit.raw_exchange(srv.port, kit.request_bytes("GET", "/api/health", srv.port), timeout=0.6, half_close=False)
    except OSError:
        early = b""
    assert early == b"", "the server answered before start() was called"
    srv.server.start()
    assert srv.health()["status"] == "ok"


def test_start_twice_does_nothing_the_second_time(lab):
    srv = lab.serve()
    srv.server.start()
    srv.server.start()
    assert srv.make(name="after")["status"] == "done"
    assert srv.health()["pieces"] == 1


def test_stop_frees_the_port_and_may_be_called_again(lab, kit):
    srv = lab.serve()
    assert srv.alive()
    srv.server.stop()
    kit.until(lambda: kit.can_bind(srv.port), 5, what="the port to be free after stop()")
    srv.server.stop()
    assert kit.can_bind(srv.port)


def test_stop_before_start_is_safe_and_frees_the_port(lab, kit):
    srv = lab.serve(start=False)
    srv.server.stop()
    srv.server.stop()
    kit.until(lambda: kit.can_bind(srv.port), 5, what="the port to be free after stop()")


def test_serve_forever_answers_until_stop_is_called_from_another_thread(lab, kit):
    srv = lab.serve(start=False)
    thread = threading.Thread(target=srv.server.serve_forever, daemon=True)
    thread.start()
    kit.until(srv.alive, 15, what="serve_forever to answer")
    assert srv.make(name="while_serving")["status"] == "done"
    srv.server.stop()
    thread.join(15)
    assert not thread.is_alive(), "serve_forever did not return after stop()"
    kit.until(lambda: kit.can_bind(srv.port), 5, what="the port to be free after stop()")


def test_stop_leaves_no_thread_behind(lab, kit):
    before = set(threading.enumerate())
    srv = lab.serve(workers=3)
    for index in range(4):
        srv.make(name=f"t{index}")
    srv.listing()
    srv.get("/")
    srv.server.stop()

    def leftovers():
        return [thread.name for thread in threading.enumerate() if thread not in before and thread.is_alive()]

    kit.until(lambda: not leftovers(), 10, what=f"the server's threads to end after stop() - still alive: {leftovers()}")


@pytest.mark.parametrize("bad", [{}, {"port": 0}, "a config", 5, [], object()], ids=repr)
def test_make_server_refuses_a_config_that_is_not_a_serverconfig(lab, bad):
    error = refused(ServerInputError, bad, lab.builder())
    assert isinstance(error, ServerError) and isinstance(error, Sketch2PieceError)


@pytest.mark.parametrize("bad", [5, "build_piece", [], {}, 1.5, b"x"], ids=repr)
def test_make_server_refuses_a_build_that_cannot_be_called(lab, bad):
    refused(ServerInputError, lab.config(), bad)
    assert not lab.data.exists() or not listing_of(lab.data)


def test_port_held_by_another_server_is_a_start_error(lab):
    first = lab.serve()
    error = refused(ServerStartError, lab.config(port=first.port, data=lab.root / "s2pdata_second"), lab.builder())
    assert isinstance(error, ServerError) and isinstance(error, Sketch2PieceError)
    assert first.make(name="unharmed")["status"] == "done", "the first server must be unharmed"


def test_port_held_by_another_program_is_a_start_error(lab):
    port = lab.listener().getsockname()[1]
    refused(ServerStartError, lab.config(port=port), lab.builder())


def test_data_dir_that_is_a_file_is_a_start_error(lab):
    blocker = lab.root / "s2pdata_is_a_file"
    blocker.write_text("not a folder", encoding="utf-8")
    refused(ServerStartError, lab.config(data=blocker), lab.builder())
    refused(ServerStartError, lab.config(data=blocker / "below" / "deeper"), lab.builder())
    assert blocker.read_text(encoding="utf-8") == "not a folder"


def test_address_of_another_computer_is_a_start_error(lab):
    # 192.0.2.1 is reserved for documentation: it never belongs to this computer.
    refused(ServerStartError, lab.config(host="192.0.2.1"), lab.builder())


def test_data_dir_is_created_with_parents_when_missing(lab):
    target = lab.root / "s2pdata_new" / "a" / "b"
    srv = lab.serve(data=target)
    assert target.is_dir()
    doc = srv.make()
    assert (target / doc["id"]).is_dir()


def test_make_server_without_a_config_uses_the_documented_defaults(lab, kit):
    if not kit.can_bind(DEFAULT_PORT):
        pytest.skip(f"port {DEFAULT_PORT} is in use on this computer, so the default settings cannot be tried safely")
    server = None
    try:
        server = make_server(None, lab.builder())  # the current folder is the lab
        assert server.host == HOST, "by default only this computer may reach the server"
        assert server.port == DEFAULT_PORT
        assert server.url == f"http://{HOST}:{DEFAULT_PORT}"
        assert (lab.root / "served").is_dir(), "the default data folder is 'served' under the current folder"
    finally:
        if server is not None:
            server.stop()
    kit.until(lambda: kit.can_bind(DEFAULT_PORT), 5, what="the default port to be free again")


# ==========================================================================
# S1  health
# ==========================================================================
def test_S1_health_answers_200_with_a_health_document(lab, spec):
    srv = lab.serve(model=OLLAMA)
    answer = srv.call("GET", "/api/health", auth=None)
    assert answer.status == 200 and answer.content_type == "application/json"
    payload = answer.json()
    assert spec.problems(payload, "HealthDocument") == []
    health = HealthDocument.model_validate(payload)
    assert (health.status, health.name, health.api_version) == ("ok", "sketch2piece", API_VERSION)
    assert health.version.strip(), "the tool's version text must be there"
    assert health.auth_required is False
    assert (health.model, health.model_name) == ("ollama", "qwen-test:2b")
    assert (health.queued, health.running, health.pieces) == (0, 0, 0)


def test_S1_health_names_the_model_none_by_default_and_counts_pieces(lab):
    build = lab.builder(error=lambda request: SketchEmptyError("blank") if request.name == "blank" else None)
    srv = lab.serve(build)
    health = srv.health()
    assert (health["model"], health.get("model_name")) == ("none", None)
    srv.make(name="one")
    assert srv.post({"name": "blank"}).status == 422
    health = srv.health()
    assert health["pieces"] == 2, "pieces counts every known piece, whatever its status"
    assert (health["queued"], health["running"]) == (0, 0)


# ==========================================================================
# S2  what the build function is given
# ==========================================================================
FULL_REQUEST = dict(
    description="a green dragon with red wings \u2014 gr\u00f6\u00dfer, \u7dd1\u306e\u7adc, \u0434\u0440\u0430\u043a\u043e\u043d \U0001f409",
    name="dragon_7-b",
    height_mm=62.5,
    mesh_step=3,
    sprites=8,
    work_size=96,
    formats=["obj", "glb"],
    use_model=True,
)


@pytest.mark.parametrize("mode", list(BlenderMode), ids=lambda mode: mode.value)
def test_S2_build_request_carries_every_field_of_the_request(lab, mode):
    blender_path = lab.root / "no" / "such" / "blender.exe"
    srv = lab.serve(model=OLLAMA, blender=mode, blender_path=blender_path)
    doc = srv.make(**FULL_REQUEST)
    assert srv.build.count == 1, "build must be called exactly once"
    request = srv.build.last().request
    assert isinstance(request, BuildRequest)
    assert request.description == FULL_REQUEST["description"]
    assert request.name == "dragon_7-b" == doc["name"]
    assert request.height_mm == 62.5
    assert request.mesh_step == 3
    assert request.sprite_frames == 8
    assert request.sketch_options.work_size == 96
    assert request.formats == (ExportFormat.OBJ, ExportFormat.GLB)
    assert request.model == OLLAMA, "the model is the server's, not the caller's"
    assert request.recipe_file is None
    assert request.blender is mode
    assert request.blender_path == blender_path
    assert Path(request.out_dir).resolve() == (srv.data / doc["id"] / "r0").resolve(), "the first build goes to <data_dir>/<id>/r0"
    assert request.outfit == Outfit() and request.item_pictures == {}, "a new piece wears nothing"


def test_S2_defaults_when_only_a_sketch_is_sent(lab):
    srv = lab.serve()
    doc = srv.make()
    request = srv.build.last().request
    defaults = BuildRequest(sketch=request.sketch, out_dir=request.out_dir)
    assert request.description == ""
    assert request.name == "piece" == doc["name"]
    assert request.height_mm is None and request.mesh_step is None
    assert request.sprite_frames == defaults.sprite_frames, "sprites not given = the pipeline's default"
    assert request.formats == defaults.formats, "formats not given = the pipeline's default"
    assert request.sketch_options.work_size == SketchOptions().work_size
    assert request.model == srv.config.model
    assert request.recipe_file is None
    assert request.blender is BlenderMode.OFF and request.blender_path is None
    assert request.outfit == Outfit() and request.item_pictures == {}, "a new piece wears nothing"


def test_S2_explicit_nulls_mean_the_same_as_leaving_the_fields_out(lab):
    srv = lab.serve()
    srv.make(height_mm=None, mesh_step=None, sprites=None, work_size=None, formats=None, recipe=None)
    request = srv.build.last().request
    defaults = BuildRequest(sketch=request.sketch, out_dir=request.out_dir)
    assert (request.height_mm, request.mesh_step, request.recipe_file) == (None, None, None)
    assert request.sprite_frames == defaults.sprite_frames
    assert request.formats == defaults.formats
    assert request.sketch_options.work_size == SketchOptions().work_size


def test_S2_zero_sprites_and_an_empty_format_list_are_passed_on_as_they_are(lab):
    srv = lab.serve()
    srv.make(sprites=0, formats=[])
    request = srv.build.last().request
    assert request.sprite_frames == 0, "0 sprites was asked for - not 'the default'"
    assert request.formats == (), "an empty list was asked for - not 'the default'"


def test_S2_ids_are_made_up_by_the_server_and_name_the_piece_folder(lab):
    srv = lab.serve()
    docs = [srv.make(name=f"n{index}") for index in range(6)]
    ids = [doc["id"] for doc in docs]
    assert all(re.fullmatch(PIECE_ID_PATTERN[1:-1], pid) for pid in ids)
    assert len(set(ids)) == len(ids)
    assert srv.piece_dirs() == set(ids), "one folder per piece, named by its id"
    assert srv.build.count == 6, "build must be called exactly once per request"
    out_dirs = [Path(seen.request.out_dir).resolve() for seen in srv.build.calls]
    assert out_dirs == [(srv.data / pid / "r0").resolve() for pid in ids]
    sketches = [Path(os.path.abspath(seen.request.sketch)).resolve() for seen in srv.build.calls]
    assert sketches == [(srv.data / pid / DRAWINGS_DIR / "base").resolve() for pid in ids]


def test_S2_S12_the_sketch_is_kept_as_drawings_base_holding_exactly_the_sent_bytes(lab, kit):
    # (Revision 2 handed build a temporary file and deleted it at once.  Since
    # revision 3 the drawing is kept with the piece, so it can be rebuilt.)
    upload = b"UPLOAD-" + bytes(range(256)) * 40 + b"\x00\xff\r\n\x1a-END"
    srv = lab.serve()
    doc = srv.make(sketch=upload)
    seen = srv.build.last()
    kept = srv.data / doc["id"] / DRAWINGS_DIR / "base"
    assert seen.sketch_bytes == upload, "the sketch file must hold exactly the bytes that were sent"
    assert Path(os.path.abspath(seen.sketch_path)).resolve() == kept.resolve(), "build must be given <data_dir>/<id>/drawings/base"
    assert kept.read_bytes() == upload, "the drawing must still be there, unchanged, after the build"
    assert srv.drawings(doc["id"]) == {"base": upload}, "a piece without items keeps exactly one drawing"
    # S12: it is kept there and NOWHERE else - not among the files that are
    # handed out, not in a temporary folder.
    kit.until(lambda: files_in(lab.tmp) == [], 10, what=f"the temporary folder to be empty (left behind: {files_in(lab.tmp)})")
    for path in files_in(lab.root):
        if path.resolve() != kept.resolve():
            assert upload[:64] not in path.read_bytes(), f"the uploaded picture was also kept in {path.relative_to(lab.root)}"


@pytest.mark.parametrize("error", [SketchInputError("not a picture"), RuntimeError("boom")], ids=["project-error", "other-error"])
def test_S2_temporary_files_are_removed_when_the_build_raises(lab, kit, error):
    srv = lab.serve(lab.builder(error=error))
    answer = srv.post({"recipe": Recipe(subject="x").model_dump(mode="json")})
    assert answer.status in (422, 500)
    seen = srv.build.last()
    assert seen.sketch_bytes == kit.SKETCH, "the sketch must have been readable while build ran"
    assert seen.recipe_path is not None
    kit.until(lambda: not seen.recipe_path.exists(), 10, what="the temporary recipe file to be removed")
    kit.until(lambda: files_in(lab.tmp) == [], 10, what="the temporary folder to be empty")


def test_S2_recipe_travels_as_a_temporary_json_file(lab, kit):
    recipe = Recipe(
        subject="blue knight",
        style=Style.PAWN,
        base=BaseShape.SQUARE,
        base_color=(10, 20, 30),
        parts=(Part(name="shield", regions=(2, 3), build=Build.SLAB, layer=Layer.FRONT),),
        tuning=Tuning(height_mm=55.0, mesh_step=4),
    )
    srv = lab.serve()
    doc = srv.make(recipe=recipe.model_dump(mode="json"))
    seen = srv.build.last()
    assert seen.request.recipe_file is not None, "a sent recipe must reach build as recipe_file"
    assert Recipe.model_validate_json(seen.recipe_text) == recipe
    piece_folder = (srv.data / doc["id"]).resolve()
    assert piece_folder not in Path(os.path.abspath(seen.recipe_path)).resolve().parents, "the temporary recipe file must lie outside the piece's folder"
    kit.until(lambda: not seen.recipe_path.exists(), 10, what="the temporary recipe file to be removed when the build has ended")
    kit.until(lambda: files_in(lab.tmp) == [], 10, what="the temporary folder to be empty")
    assert doc["recipe_origin"] == "file"
    assert Recipe.model_validate(doc["recipe"]) == recipe


def test_S2_use_model_false_means_the_no_model_default(lab):
    srv = lab.serve(model=OLLAMA)
    srv.make(name="plain", use_model=False)
    assert srv.build.for_name("plain").request.model.kind is BackendKind.NONE
    srv.make(name="smart", use_model=True)
    assert srv.build.for_name("smart").request.model == OLLAMA


def test_S2_the_temporary_recipe_file_lives_exactly_as_long_as_the_build(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build)
    answer = srv.post({"wait": False, "recipe": Recipe().model_dump(mode="json")})
    assert answer.status == 202
    build.wait_started()
    seen = build.last()
    assert seen.sketch_path.exists() and seen.recipe_path.exists(), "the sketch and the recipe file must be there while build runs"
    gate.set()
    srv.wait_for(answer.json()["id"])
    kit.until(lambda: not seen.recipe_path.exists(), 5, what="the temporary recipe file to be removed")
    kit.until(lambda: files_in(lab.tmp) == [], 5, what="the temporary folder to be empty")
    assert seen.sketch_path.read_bytes() == kit.SKETCH, "the drawing is kept with the finished piece (S12)"


# ==========================================================================
# S3  the answer to POST
# ==========================================================================
def test_S3_wait_true_answers_201_with_the_finished_document_and_its_location(lab, spec):
    srv = lab.serve()
    answer = srv.post({"name": "rook"})
    assert answer.status == 201 and answer.content_type == "application/json"
    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert document.status is PieceStatus.DONE and document.error is None
    assert answer.header("Location") == f"/api/pieces/{document.id}"


def test_S3_wait_false_answers_202_at_once_while_the_build_goes_on(lab, spec):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build)
    began = time.monotonic()
    answer = srv.post({"wait": False, "name": "later"})
    assert time.monotonic() - began < 5, "wait=false must answer at once"
    assert answer.status == 202
    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert document.status in (PieceStatus.QUEUED, PieceStatus.RUNNING)
    assert answer.header("Location") == f"/api/pieces/{document.id}"
    assert document.finished is None and document.error is None
    assert document.files == {} and document.bundle is None, "files stay empty until the piece is done"
    build.wait_started()
    assert srv.doc(document.id)["status"] == "running"
    gate.set()
    assert srv.wait_for(document.id)["status"] == "done"
    assert build.count == 1


def test_S3_a_build_slower_than_max_wait_answers_202_with_the_document_as_it_stands(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, max_wait_s=0.5)
    began = time.monotonic()
    answer = srv.post({"name": "slow"}, timeout=20)
    took = time.monotonic() - began
    assert answer.status == 202, f"after max_wait_s the answer must be 202, got {answer!r}"
    assert 0.4 <= took < 10, f"the answer came after {took:.2f} s; max_wait_s was 0.5 s"
    document = PieceDocument.model_validate(answer.json())
    assert document.status in (PieceStatus.QUEUED, PieceStatus.RUNNING)
    assert answer.header("Location") == f"/api/pieces/{document.id}"
    gate.set()
    assert srv.wait_for(document.id)["status"] == "done"


class TeapotRefusedError(Sketch2PieceError):
    """A project error the server has never heard of."""


@pytest.mark.parametrize(
    "error_type",
    [SketchEmptyError, SketchInputError, ShapeEmptyError, ModelUnavailableError, PipelineInputError, ExportIOError, BlenderError, TeapotRefusedError],
    ids=lambda cls: cls.__name__,
)
def test_S3_failure_by_a_project_error_answers_422_with_its_name_and_message(lab, spec, error_type):
    srv = lab.serve(lab.builder(error=error_type("Nothing usable was drawn on the page.")))
    answer = srv.post({"name": "blank"})
    assert answer.status == 422
    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert document.status is PieceStatus.FAILED
    assert document.error is not None
    assert document.error.kind == error_type.__name__
    assert document.error.message == "Nothing usable was drawn on the page."
    assert document.finished is not None
    assert document.files == {} and document.bundle is None
    # ... and it is the same when asked again
    assert same(srv.doc(document.id), payload)
    assert [entry["id"] for entry in srv.listing()] == [document.id]


class OddProblem(Exception):
    """Not a project error."""


@pytest.mark.parametrize(
    "error_type", [RuntimeError, ValueError, KeyError, ZeroDivisionError, OSError, AssertionError, TypeError, OddProblem], ids=lambda cls: cls.__name__
)
def test_S3_failure_by_any_other_error_answers_500_without_details(lab, spec, error_type):
    problem = error_type("kaboom-detail-4471 in module frobnicator")
    srv = lab.serve(lab.builder(error=lambda request: problem if request.name == "crash" else None))
    answer = srv.post({"name": "crash"})
    assert answer.status == 500
    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert document.status is PieceStatus.FAILED
    assert document.error is not None and document.error.kind == "InternalError"
    assert document.error.message.strip(), "a general message for a person is still due"
    for detail in ("kaboom-detail-4471", "frobnicator", error_type.__name__):
        assert detail not in answer.text, f"the 500 answer gives away a detail of the failure: {detail!r}"
    assert srv.doc(document.id)["error"]["kind"] == "InternalError"
    assert srv.make(name="next")["status"] == "done", "the server must carry on after a failed build"


@pytest.mark.parametrize("nonsense", [None, "done", {}, 42, []], ids=repr)
def test_S3_a_build_that_returns_something_else_than_a_report_is_an_internal_error(lab, nonsense):
    srv = lab.serve(lab.builder(result=nonsense))
    answer = srv.post({"name": "odd"})
    assert answer.status == 500
    document = PieceDocument.model_validate(answer.json())
    assert document.status is PieceStatus.FAILED and document.error.kind == "InternalError"
    assert srv.alive()


def test_S3_a_very_long_error_message_still_gives_a_valid_document(lab):
    srv = lab.serve(lab.builder(error=SketchInputError("The picture is unreadable. " * 800)))
    answer = srv.post({})
    assert answer.status == 422
    document = PieceDocument.model_validate(answer.json())
    assert document.error.kind == "SketchInputError"
    assert 0 < len(document.error.message) <= 2000
    assert document.error.message.startswith("The picture is unreadable.")


# ==========================================================================
# S4  the document of a finished piece
# ==========================================================================
def test_S4_done_document_carries_recipe_stats_warnings_timings_files_and_bundle(lab, spec):
    srv = lab.serve()
    before = datetime.now(timezone.utc) - timedelta(seconds=2)
    doc = srv.make(name="griffin", description="a griffin with a golden beak")
    after = datetime.now(timezone.utc) + timedelta(seconds=2)
    report = srv.build.last().report
    assert spec.problems(doc, "PieceDocument") == []
    document = PieceDocument.model_validate(doc)
    assert document.status is PieceStatus.DONE and document.error is None
    assert document.recipe == report.recipe
    assert document.recipe_origin is report.recipe_origin
    assert document.stats == report.stats
    assert document.warnings == report.warnings
    assert document.timings_s == report.timings_s
    expected = {
        key: f"/api/pieces/{document.id}/files/{Path(path).name}"
        for key, path in report.files.items()
        if key not in HIDDEN_FILE_KEYS
    }
    assert document.files == expected, "one entry per file of the report, except the hidden ones"
    assert not set(HIDDEN_FILE_KEYS) & set(document.files)
    assert document.bundle == f"/api/pieces/{document.id}/bundle.zip"
    assert before <= when(document.created) <= after
    assert document.finished is not None
    assert when(document.created) <= when(document.finished) <= after


def test_S4_document_is_saved_as_piece_json_in_the_piece_folder(lab):
    srv = lab.serve()
    doc = srv.make(name="sphinx")
    saved_file = srv.data / doc["id"] / PIECE_DOCUMENT_FILE
    assert saved_file.is_file()
    saved = PieceDocument.model_validate_json(saved_file.read_text(encoding="utf-8"))
    assert saved == PieceDocument.model_validate(doc)


def test_S4_a_new_piece_has_revision_0_and_no_items_and_its_recipe_is_saved_as_base_recipe_json(lab, spec):
    recipe = Recipe(subject="a knight", style=Style.PAWN, tuning=Tuning(height_mm=48.0))
    srv = lab.serve()
    plain = srv.make(name="plain")
    sent = srv.make(name="sent", recipe=recipe.model_dump(mode="json"))
    for doc in (plain, sent, srv.doc(plain["id"]), srv.listing()[0]):
        assert doc.get("revision", 0) == 0 and doc.get("items", []) == [], "a new piece is at revision 0 and wears nothing"
        assert spec.problems(doc, "PieceDocument") == []
    for doc, seen in ((plain, srv.build.calls[0]), (sent, srv.build.calls[1])):
        folder = srv.data / doc["id"]
        saved = folder / BASE_RECIPE_FILE
        assert saved.is_file(), "the build's recipe must be saved as base_recipe.json in the piece's folder"
        assert Recipe.model_validate_json(saved.read_text(encoding="utf-8")) == seen.report.recipe
        assert (folder / "r0").is_dir() and (folder / DRAWINGS_DIR / "base").is_file() and (folder / PIECE_DOCUMENT_FILE).is_file()
    assert Recipe.model_validate_json((srv.data / sent["id"] / BASE_RECIPE_FILE).read_text(encoding="utf-8")) == recipe


# ==========================================================================
# S5  asking again
# ==========================================================================
def test_S5_get_piece_gives_the_same_document_again(lab, spec):
    srv = lab.serve()
    doc = srv.make(name="again")
    answer = srv.get(f"/api/pieces/{doc['id']}")
    assert answer.status == 200 and answer.content_type == "application/json"
    assert same(answer.json(), doc)
    assert spec.problems(answer.json(), "PieceDocument") == []


def test_S5_list_is_a_piece_list_newest_first(lab, spec):
    srv = lab.serve()
    empty = srv.get("/api/pieces")
    assert empty.status == 200 and empty.json() == {"pieces": []}
    docs = [srv.make(name=f"n{index}") for index in range(5)]
    answer = srv.get("/api/pieces")
    assert answer.status == 200 and answer.content_type == "application/json"
    payload = answer.json()
    assert spec.problems(payload, "PieceList") == []
    PieceList.model_validate(payload)
    assert same(payload["pieces"], docs[::-1]), "the list must hold the documents, newest first"


# ==========================================================================
# S6  getting files
# ==========================================================================
CONTENT_TYPES = {
    ".glb": {"model/gltf-binary"},
    ".stl": {"model/stl"},
    ".ply": {"text/plain", "application/octet-stream"},
    ".obj": {"text/plain", "application/octet-stream"},
    ".mtl": {"text/plain", "application/octet-stream"},
    ".txt": {"text/plain", "application/octet-stream"},
    ".png": {"image/png"},
    ".html": {"text/html"},
    ".json": {"application/json"},
    ".blend": {"application/octet-stream"},
}


def with_blender_files(kit):
    """A stand-in build that also reports the files Blender and a model add."""

    def build(request):
        report = kit.write_piece(request)
        out = Path(request.out_dir)
        extra = {
            "blend": (f"{request.name}.blend", b"BLENDER-v300" + kit.fake_bytes("blend")),
            "render": (f"{request.name}_render.png", kit.PNG_SIGNATURE + kit.fake_bytes("render")),
            "response": ("response.txt", "the model's reply \u2713".encode("utf-8")),
        }
        files = dict(report.files)
        for key, (filename, content) in extra.items():
            (out / filename).write_bytes(content)
            files[key] = (out / filename).absolute()
        return report.model_copy(update={"files": files})

    return build


def test_S6_every_listed_file_is_served_byte_for_byte_with_a_fitting_content_type(lab, kit):
    srv = lab.serve(with_blender_files(kit))
    doc = srv.make(name="wyvern")
    assert set(doc["files"]) == {
        "glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta",
        "recipe", "regions", "prompt", "schema", "blend", "render", "response",
    }
    folder = srv.files_dir(doc)
    prefix = f"/api/pieces/{doc['id']}/files/"
    seen_types = set()
    for key, address in doc["files"].items():
        assert address.startswith(prefix), f"files[{key!r}] must start with {prefix}"
        filename = address[len(prefix):]
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", filename), f"files[{key!r}] must end with a plain file name"
        answer = srv.get(address)
        assert answer.status == 200, f"{key}: {answer!r}"
        assert answer.body == (folder / filename).read_bytes(), f"{key}: the bytes served differ from the file"
        suffix = Path(filename).suffix
        assert answer.content_type in CONTENT_TYPES[suffix], f"{key}: Content-Type {answer.content_type!r} does not fit {suffix}"
        seen_types.add(suffix)
    assert seen_types == set(CONTENT_TYPES), "every file ending of the contract was tried"


def test_S6_bundle_is_a_zip_of_exactly_the_listed_files_under_their_plain_names(lab, kit):
    srv = lab.serve(with_blender_files(kit))
    doc = srv.make(name="hydra")
    folder = srv.files_dir(doc)
    answer = srv.get(doc["bundle"])
    assert answer.status == 200 and answer.content_type == "application/zip"
    listed = sorted(address.rsplit("/", 1)[1] for address in doc["files"].values())
    with zipfile.ZipFile(io.BytesIO(answer.body)) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == listed, "the zip must hold exactly the listed files, each under its plain name"
        for name in listed:
            content = archive.read(name)
            assert content == (folder / name).read_bytes()
            assert kit.REPORT_SECRET.encode() not in content and kit.UNLISTED_SECRET.encode() not in content


def test_S6_files_and_bundle_answer_409_while_the_piece_is_not_done(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, workers=1)
    running = srv.post({"wait": False, "name": "first"}).json()["id"]
    build.wait_started()
    queued = srv.post({"wait": False, "name": "second"}).json()["id"]
    assert srv.doc(running)["status"] == "running" and srv.doc(queued)["status"] == "queued"
    for pid, name in ((running, "first"), (queued, "second")):
        assert srv.get(f"/api/pieces/{pid}/bundle.zip").status == 409
        assert srv.get(f"/api/pieces/{pid}/files/{name}.glb").status == 409
    gate.set()
    for pid, name in ((running, "first"), (queued, "second")):
        srv.wait_for(pid)
        assert srv.get(f"/api/pieces/{pid}/bundle.zip").status == 200
        assert srv.get(f"/api/pieces/{pid}/files/{name}.glb").status == 200


def test_S6_a_failed_piece_has_no_files_to_hand_out(lab):
    srv = lab.serve(lab.builder(error=ShapeEmptyError("nothing buildable")))
    pid = srv.post({"name": "nothing"}).json()["id"]
    assert srv.get(f"/api/pieces/{pid}/bundle.zip").status == 409, "a failed piece is not DONE"
    assert srv.get(f"/api/pieces/{pid}/files/nothing.glb").status in (404, 409)


# ==========================================================================
# S7  removing
# ==========================================================================
def test_S7_delete_removes_the_folder_and_forgets_the_piece(lab):
    srv = lab.serve()
    gone = srv.make(name="gone")
    kept = srv.make(name="kept")
    assert set(srv.drawings(gone["id"])) == {"base"} == set(srv.drawings(kept["id"]))
    answer = srv.delete(f"/api/pieces/{gone['id']}")
    assert answer.status == 204 and answer.body == b""
    assert not (srv.data / gone["id"]).exists(), "the piece's folder - drawings included - must be removed"
    assert srv.get(f"/api/pieces/{gone['id']}").status == 404
    assert srv.get(gone["files"]["glb"]).status == 404
    assert srv.get(gone["bundle"]).status == 404
    assert srv.delete(f"/api/pieces/{gone['id']}").status == 404
    assert [doc["id"] for doc in srv.listing()] == [kept["id"]]
    assert srv.health()["pieces"] == 1
    assert srv.get(kept["files"]["glb"]).status == 200, "other pieces are untouched"
    assert srv.piece_dirs() == {kept["id"]}
    assert set(srv.drawings(kept["id"])) == {"base"}, "the other piece keeps its drawing"


def test_S7_a_failed_piece_can_be_removed_too(lab):
    srv = lab.serve(lab.builder(error=SketchEmptyError("blank")))
    pid = srv.post({}).json()["id"]
    assert srv.delete(f"/api/pieces/{pid}").status == 204
    assert srv.get(f"/api/pieces/{pid}").status == 404
    assert not (srv.data / pid).exists()
    assert srv.listing() == []


def test_S7_delete_while_queued_or_running_answers_409_and_removes_nothing(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, workers=1)
    running = srv.post({"wait": False, "name": "first"}).json()["id"]
    build.wait_started()
    queued = srv.post({"wait": False, "name": "second"}).json()["id"]
    for pid, status in ((running, "running"), (queued, "queued")):
        assert srv.delete(f"/api/pieces/{pid}").status == 409
        assert srv.doc(pid)["status"] == status
        assert (srv.data / pid).is_dir(), "nothing may be removed"
    gate.set()
    for pid in (running, queued):
        assert srv.wait_for(pid)["status"] == "done", "a refused delete must not disturb the build"
    assert build.names() == ["first", "second"]
    assert srv.delete(f"/api/pieces/{running}").status == 204


# ==========================================================================
# S8  not found, wrong method, trick spellings
# ==========================================================================
UNKNOWN_ID = "p0123456789abcdef"


def test_S8_unknown_pieces_files_and_addresses_answer_404(lab):
    srv = lab.serve()
    known = srv.make(name="known")["id"]
    addresses = [
        f"/api/pieces/{UNKNOWN_ID}",
        f"/api/pieces/{UNKNOWN_ID}/files/known.glb",
        f"/api/pieces/{UNKNOWN_ID}/bundle.zip",
        f"/api/pieces/{known}/files/unlisted.bin",
        f"/api/pieces/{known}/files/known.gltf",
        f"/api/pieces/{known}/files/known",
        f"/api/pieces/{known}/files",
        f"/api/pieces/{known}/files/",
        f"/api/pieces/{known}/bundle",
        f"/api/pieces/{known}/bundle.zip/more",
        f"/api/pieces/{known}/nonsense",
        f"/api/pieces/{known}/files/known.glb/more",
        "/api/pieces/123",
        "/api/pieces/piece",
        "/api/pieces/p0123456789abcde",
        "/api/pieces/p0123456789abcdef0",
        "/api/pieces/p0123456789abcdeg",
        "/api/piece",
        "/api/healthz",
        "/api/health/more",
        "/api",
        "/api/",
        "/health",
        "/pieces",
        "/index.html",
        "/favicon.ico",
        "/nope",
        "/api/v1/pieces",
    ]
    for address in addresses:
        answer = srv.get(address)
        assert answer.status == 404, f"GET {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
    assert srv.delete(f"/api/pieces/{UNKNOWN_ID}").status == 404
    assert srv.call("POST", "/nope", body=b"").status == 404
    assert srv.call("DELETE", "/nope").status == 404
    assert srv.doc(known)["status"] == "done"


def test_S8_wrong_method_on_a_known_address_answers_405(lab):
    srv = lab.serve()
    doc = srv.make(name="known")
    piece, file, bundle = f"/api/pieces/{doc['id']}", doc["files"]["glb"], doc["bundle"]
    cases = [
        ("POST", "/"), ("PUT", "/"), ("DELETE", "/"),
        ("POST", "/api/health"), ("PUT", "/api/health"), ("DELETE", "/api/health"),
        ("PUT", "/api/pieces"), ("DELETE", "/api/pieces"), ("PATCH", "/api/pieces"),
        ("POST", piece), ("PUT", piece), ("PATCH", piece),
        ("POST", file), ("PUT", file), ("DELETE", file),
        ("POST", bundle), ("PUT", bundle), ("DELETE", bundle),
    ]
    for method, address in cases:
        answer = srv.call(method, address, body=b"" if method != "DELETE" else None)
        assert answer.status == 405, f"{method} {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
    assert srv.build.count == 1 and srv.piece_dirs() == {doc["id"]}
    assert srv.get(file).status == 200, "a refused request must change nothing"


CLIMBS = [
    "../", "..%2f", "..%2F", "%2e%2e/", "%2e%2e%2f", "%2E%2E%2F", ".%2e/", "%2e./",
    "..\\", "..%5c", "..%5C", "%2e%2e%5c", "%2e%2e\\",
    "%252e%252e%252f", "..%252f", "..%255c",
    "..%c0%af", "..%c1%9c", "%c0%ae%c0%ae/", "%c0%ae%c0%ae%c0%af", "%e0%80%ae%e0%80%ae/",
    "....//", "....\\\\", "..;/", "..%00/", "..%0a/", "..%09/", "%uff0e%uff0e/", "..%u2215", "%ef%bc%8e%ef%bc%8e/",
]


def hostile_addresses(first: str, second: str, secret: Path, data: Path) -> list[str]:
    """Addresses that try to reach something other than piece ``first``'s
    own listed files.  All of them are well-formed requests, and none of them
    is a different spelling of a real address - so each must answer 404."""
    out = []
    for up in CLIMBS:
        sep = up[-1] if up[-1] in ("/", "\\") else "%2f"
        out += [
            f"/api/pieces/{first}/files/{up}{up}secret.txt",
            f"/api/pieces/{first}/files/{up}{up}{up}secret.txt",
            f"/api/pieces/{first}/files/{up}inside.txt",
            f"/api/pieces/{first}/files/{up}{second}{sep}beta.glb",
            f"/api/pieces/{first}/{up}{up}secret.txt",
            f"/api/pieces/{first}/bundle.zip/{up}{up}{up}secret.txt",
            f"/api/pieces/{up}secret.txt",
            f"/api/pieces/{up}{up}secret.txt",
            f"/api/{up}{up}{up}secret.txt",
            f"/{up}secret.txt",
            f"/{up}{up}{up}{up}secret.txt",
            f"/api/pieces/{first}/files/alpha.glb/{up}{up}{up}secret.txt",
        ]
    quoted = urllib.parse.quote(str(secret), safe="")
    posix = secret.as_posix()
    out += [
        # the secret's absolute path, in several spellings
        f"/api/pieces/{first}/files/{quoted}",
        f"/api/pieces/{first}/files/{urllib.parse.quote(posix, safe='')}",
        f"/api/pieces/{first}/files/{posix}",
        f"/api/pieces/{first}/files//{posix}",
        f"/api/pieces/{quoted}",
        f"/{posix}",
        f"//{posix}",
        f"/{quoted}",
        f"/file:///{posix}",
        f"/api/pieces/{first}/files/file:%2f%2f%2f{urllib.parse.quote(posix, safe='')}",
        f"/api/pieces/{first}/files/%2Fetc%2Fpasswd",
        f"/api/pieces/{first}/files/%5C%5Clocalhost%5CC$%5CWindows%5Cwin.ini",
        f"/api/pieces/{first}/files/C:%5CWindows%5Cwin.ini",
        f"/api/pieces/{first}/files/C:/Windows/win.ini",
        # another piece's file, through this piece
        f"/api/pieces/{first}/files/beta.glb",
        f"/api/pieces/{first}/files/{second}%2Fbeta.glb",
        f"/api/pieces/{first}/files/{second}%5Cbeta.glb",
        f"/api/pieces/{first}/files/{second}\\beta.glb",
        # files that exist in the piece's folder but are not listed
        f"/api/pieces/{first}/files/report.json",
        f"/api/pieces/{first}/files/piece.json",
        f"/api/pieces/{first}/files/leftover.bin",
        f"/api/pieces/{first}/files/REPORT.JSON",
        f"/api/pieces/{first}/files/Report.Json",
        f"/api/pieces/{first}/files/Piece.JSON",
        f"/api/pieces/{first}/files/report.json.",
        f"/api/pieces/{first}/files/report.json%20",
        f"/api/pieces/{first}/files/report.json::$DATA",
        f"/api/pieces/{first}/files/report.json:$DATA",
        f"/api/pieces/{first}/files/report.json%00",
        f"/api/pieces/{first}/files/report.json%00.glb",
        f"/api/pieces/{first}/files/REPORT~1.JSO",
        f"/api/pieces/{first}/files/.%2freport.json",
        f"/api/pieces/{first}/files/.%5creport.json",
        f"/api/pieces/{first}/files/leftover.bin.",
        f"/api/pieces/{first}/files/LEFTOVER.BIN",
        # other spellings of a listed name are not the listed name
        f"/api/pieces/{first}/files/ALPHA.GLB",
        f"/api/pieces/{first}/files/Alpha.glb",
        f"/api/pieces/{first}/files/alpha.GLB",
        f"/api/pieces/{first}/files/alpha.glb.",
        f"/api/pieces/{first}/files/alpha.glb..",
        f"/api/pieces/{first}/files/alpha.glb%20",
        f"/api/pieces/{first}/files/alpha.glb::$DATA",
        f"/api/pieces/{first}/files/alpha.glb:$DATA",
        f"/api/pieces/{first}/files/alpha.glb%00",
        f"/api/pieces/{first}/files/alpha.glb%00.png",
        f"/api/pieces/{first}/files/alpha.glb%0a",
        f"/api/pieces/{first}/files/alpha.glb%2f",
        f"/api/pieces/{first}/files/alpha.glb%5c",
        f"/api/pieces/{first}/files/ALPHA~1.GLB",
        f"/api/pieces/{first}/files/alpha",
        f"/api/pieces/{first}/files/alpha.glb.bak",
        f"/api/pieces/{first}/files/*.glb",
        f"/api/pieces/{first}/files/alpha.gl?",
        f"/api/pieces/{first}/files/.",
        f"/api/pieces/{first}/files/..",
        f"/api/pieces/{first}/files/...",
        f"/api/pieces/{first}/files/%2e",
        f"/api/pieces/{first}/files/%2e%2e",
        f"/api/pieces/{first}/files/%00",
        f"/api/pieces/{first}/files/NUL",
        f"/api/pieces/{first}/files/CON",
        f"/api/pieces/{first}/files/aux.txt",
        # ids in other spellings are not ids
        f"/api/pieces/P{first[1:]}",
        f"/api/pieces/P{first[1:]}/files/alpha.glb",
        f"/api/pieces/P{first[1:]}/bundle.zip",
        f"/api/pieces/{first}%00",
        f"/api/pieces/{first}%0a",
        f"/api/pieces/{first}%20",
        f"/api/pieces/%20{first}",
        f"/api/pieces/{first}.",
        f"/api/pieces/{first};x",
        f"/api/pieces/{first}/.",
        f"/api/pieces/{first}/..",
        f"/api/pieces/{first}\\files\\alpha.glb",
        f"/api/pieces/{first}/BUNDLE.ZIP",
        f"/api/pieces/{first}/bundle.zip.",
        f"/api/pieces/{first}/bundle.zip%00",
        f"/api/pieces/{first}/Files/alpha.glb",
        f"/API/pieces/{first}",
        f"/api/Pieces/{first}/files/alpha.glb",
        "/api/pieces/..",
        "/api/pieces/.",
        "/api/pieces/%2e%2e",
        f"/api/pieces/{data.name}",
        "/..",
        "/.",
        "/%2e%2e",
        "/%00",
        "/secret.txt",
        "/inside.txt",
        # very long names
        f"/api/pieces/{first}/files/" + "A" * 4000,
        f"/api/pieces/{first}/files/" + "..%2f" * 800 + "secret.txt",
        "/api/pieces/p" + "0" * 4000,
        "/" + "a/" * 2000,
        "/api/pieces/" + "%2e" * 1300,
    ]
    upper = first[0] + first[1:].upper()
    if upper != first:
        out += [f"/api/pieces/{upper}", f"/api/pieces/{upper}/files/alpha.glb", f"/api/pieces/{upper}/bundle.zip"]
    return out


@pytest.fixture
def guarded(lab, kit):
    """A server with two finished pieces, a secret file next to its data
    folder, a stray file inside it, and a look-alike folder it never made."""
    srv = lab.serve()
    first = srv.make(name="alpha")
    second = srv.make(name="beta")
    (srv.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    stranger = srv.data / "pfeedfacecafebeef"
    stranger.mkdir()
    (stranger / "x.bin").write_text(kit.CANARY, encoding="utf-8")
    victim = lab.root / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text(kit.CANARY, encoding="utf-8")
    srv.first, srv.second, srv.stranger, srv.victim = first, second, stranger, victim
    return srv


def test_S8_S6_trick_spellings_never_reach_anything_but_listed_files(guarded, lab, kit):
    srv = guarded
    first, second = srv.first["id"], srv.second["id"]
    beta = (srv.files_dir(srv.second) / "beta.glb").read_bytes()
    addresses = hostile_addresses(first, second, lab.secret, srv.data)
    assert len(addresses) > 400
    for address in addresses:
        address = address.replace(" ", "%20")
        answer = srv.get(address)
        shown = address if len(address) < 200 else address[:200] + "..."
        assert kit.CANARY.encode() not in answer.body, f"GET {shown} handed out the secret file"
        assert kit.REPORT_SECRET.encode() not in answer.body, f"GET {shown} handed out report.json"
        assert kit.UNLISTED_SECRET.encode() not in answer.body, f"GET {shown} handed out a file that is not listed"
        assert beta not in answer.body, f"GET {shown} handed out another piece's file"
        assert answer.status == 404, f"GET {shown}: expected 404, got {answer!r}"
    assert srv.get(srv.first["files"]["glb"]).status == 200, "the real address must still work"


def test_S8_S6_requests_no_well_behaved_client_would_send_reach_nothing_either(guarded, lab, kit):
    srv = guarded
    first = srv.first["id"].encode()
    native = str(lab.secret).encode("utf-8")
    posix = lab.secret.as_posix().encode("utf-8")
    targets = [
        b"/api/pieces/" + first + b"/files/alpha.glb\x00.png",
        b"/api/pieces/" + first + b"/files/..\x00/..\x00/secret.txt",
        b"/api/pieces/" + first + b"/files/../../secret.txt\x00",
        b"/api/pieces/" + first + b"/files/alpha.glb .png",
        b"/api/pieces/" + first + b"/files/\x7f\x01\x02",
        b"/api/pieces/\xff\xfe\xfd/files/x",
        b"/api/pieces/" + "\uff0e\uff0e/\uff0e\uff0e/secret.txt".encode("utf-8"),
        b"/api/pieces/" + first + b"/files/" + "\u2025/secret.txt".encode("utf-8"),
        b"/api/pieces/" + first + b"/files/" + native,
        b"http://127.0.0.1:%d/../secret.txt" % srv.port,
        b"http://127.0.0.1:%d/api/pieces/../../secret.txt" % srv.port,
        b"http://evil.example/secret.txt",
        b"file:///" + posix,
        native,
        posix,
        b"\\\\?\\" + native,
        b"../secret.txt",
        b"..\\secret.txt",
        b"secret.txt",
        b"\\..\\..\\secret.txt",
        b"*",
        b"/\t/secret.txt",
        b"/api/pieces/" + first + b"/files/../../secret.txt HTTP/1.1\r\nX-Injected: yes",
    ]
    for target in targets:
        for method in ("GET", "DELETE"):
            reply = srv.raw(kit.request_bytes(method, target, srv.port))
            assert kit.CANARY.encode() not in reply, f"{method} {target!r} handed out the secret file"
            answer = kit.parse_answer(reply)
            if answer is not None:
                assert answer.status in (400, 404, 405), f"{method} {target!r}: {answer!r}"
            assert srv.alive()
    assert lab.secret.read_text(encoding="utf-8") == kit.CANARY
    assert srv.piece_dirs() >= {srv.first["id"], srv.second["id"]}


def test_S8_a_folder_the_server_did_not_make_is_not_a_piece(guarded, kit):
    srv = guarded
    name = srv.stranger.name  # looks like an id, lies in the data folder, holds a file - but is no known piece
    for address in (f"/api/pieces/{name}", f"/api/pieces/{name}/files/x.bin", f"/api/pieces/{name}/bundle.zip"):
        answer = srv.get(address)
        assert answer.status == 404, f"GET {address}: {answer!r}"
        assert kit.CANARY.encode() not in answer.body
    assert srv.delete(f"/api/pieces/{name}").status == 404
    assert (srv.stranger / "x.bin").read_text(encoding="utf-8") == kit.CANARY, "the server may only delete folders it made itself"
    assert name not in [doc["id"] for doc in srv.listing()]


def test_S8_S7_delete_with_a_trick_address_removes_nothing(guarded, lab, kit):
    srv = guarded
    first, second = srv.first["id"], srv.second["id"]
    addresses = [
        "/api/pieces/..", "/api/pieces/.", "/api/pieces/%2e%2e", "/api/pieces/%2e", "/api/pieces/",
        "/api/pieces/..%2fvictim", "/api/pieces/..%5cvictim", "/api/pieces/..\\victim", "/api/pieces/../victim",
        "/api/pieces/..%2f..%2fvictim", f"/api/pieces/..%2f{srv.data.name}", f"/api/pieces/{srv.data.name}",
        f"/api/pieces/{first}%2f..", f"/api/pieces/{first}/..", f"/api/pieces/{first}/.", f"/api/pieces/{first}%00",
        f"/api/pieces/{first}.", f"/api/pieces/{first}%20", f"/api/pieces/P{first[1:]}", f"/api/pieces/{first}/",
        f"/api/pieces/{first}%2f..%2f{second}", f"/api/pieces/{first}\\..\\{second}", f"/api/pieces/{first}*",
        "/api/pieces/*", "/api/pieces/p%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f%3f", "/api/pieces/p????????????????",
        "/api/pieces/victim", "/api/pieces/inside.txt", "/..%2fvictim", "/victim", "/",
        urllib.parse.quote(str(srv.victim), safe=""), "/api/pieces/" + urllib.parse.quote(str(srv.victim), safe=""),
        "/api/pieces/" + urllib.parse.quote(str(srv.data / first), safe=""),
    ]
    for address in addresses:
        if not address.startswith("/"):
            address = "/" + address
        answer = srv.delete(address.replace(" ", "%20"))
        assert answer.status in (404, 405), f"DELETE {address}: {answer!r}"
    assert srv.piece_dirs() == {first, second, srv.stranger.name}, "a trick DELETE removed (or made) a folder"
    assert [doc["id"] for doc in srv.listing()] == [second, first]
    assert (srv.victim / "keep.txt").read_text(encoding="utf-8") == kit.CANARY
    assert (srv.data / "inside.txt").read_text(encoding="utf-8") == kit.CANARY
    assert lab.secret.read_text(encoding="utf-8") == kit.CANARY
    assert srv.get(srv.first["files"]["glb"]).status == 200


# ==========================================================================
# S9  bad requests
# ==========================================================================
@pytest.fixture(scope="module")
def shared_server(shared_lab):
    """One server for the many small tests that each send a single request."""
    return shared_lab.serve()


@pytest.fixture
def strict(shared_server):
    """The shared server, watched: a refused request must not call build
    and must not create anything."""
    srv = shared_server
    calls, before = srv.build.count, listing_of(srv.data)

    def untouched() -> None:
        assert srv.build.count == calls, "build was called for a request that had to be refused"
        assert listing_of(srv.data) == before, "something was created for a request that had to be refused"

    srv.untouched = untouched
    return srv


NOT_A_REQUEST = [
    b"",
    b"not json at all",
    b"{",
    b'{"sketch": "aGk="',
    b'{"sketch": "aGk=",}',
    b"{'sketch': 'aGk='}",
    b'{"sketch": "aGk="} and more',
    b'{"sketch": "aGk="}{"sketch": "aGk="}',
    b"\xff\xfe\x00{",
    b'{"sketch": "aGk=", "description": "\xff\xfe"}',
    b"sketch=aGk%3D&description=x",
    b"<piece><sketch>aGk=</sketch></piece>",
    b"[" * 50_000,
    b'{"a":' * 20_000,
    # JSON, but not a JSON object
    b"[]",
    b'[{"sketch": "aGk="}]',
    b'"aGk="',
    b"42",
    b"3.5",
    b"null",
    b"true",
]


@pytest.mark.parametrize("body", NOT_A_REQUEST, ids=lambda body: repr(body[:28]))
def test_S9_a_body_that_is_not_a_json_object_answers_400(strict, body):
    answer = strict.call("POST", "/api/pieces", body=body, headers=JSON_HEADERS)
    assert answer.status == 400, repr(answer)
    ErrorDocument.model_validate(answer.json())
    strict.untouched()
    assert strict.alive()


UNKNOWN_FIELDS = [
    "out_dir", "model_url", "blender_path", "response_file", "model", "model_name", "url", "recipe_file",
    "sketch_path", "sketch_file", "sketch_options", "blender", "api_key_env", "token", "data_dir", "host",
    "id", "status", "files", "Sketch", "WAIT", "use-model", "heightMm", "__proto__", "constructor", "$schema",
]


@pytest.mark.parametrize("field", UNKNOWN_FIELDS)
@pytest.mark.parametrize("value", ["C:/Windows/win.ini", None], ids=["text", "null"])
def test_S9_an_unknown_field_answers_400_naming_it(strict, field, value):
    answer = strict.post({field: value, "description": "harmless"})
    assert answer.status == 400, repr(answer)
    error = ErrorDocument.model_validate(answer.json()).error
    assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
    strict.untouched()


@pytest.mark.parametrize("fields", [{}, {"description": "a dragon"}, {"name": "dragon", "wait": False}], ids=repr)
def test_S9_a_missing_sketch_answers_400_naming_it(strict, fields):
    answer = strict.post(fields, sketch=None)
    assert answer.status == 400, repr(answer)
    assert "sketch" in ErrorDocument.model_validate(answer.json()).error.message
    strict.untouched()


WRONG_VALUES = [
    ("sketch", 123), ("sketch", None), ("sketch", []), ("sketch", {}), ("sketch", True), ("sketch", ["aGk="]),
    ("sketch", ""),
    ("description", 5), ("description", None), ("description", []), ("description", {}), ("description", True),
    ("description", "x" * 10_001),
    ("name", 5), ("name", None), ("name", []), ("name", ""), ("name", "has space"), ("name", "../evil"),
    ("name", "..\\evil"), ("name", "a/b"), ("name", "a\\b"), ("name", "a.b"), ("name", "-lead"), ("name", "_lead"),
    ("name", "x" * 65), ("name", "n\u00e4me"), ("name", "name\n"), ("name", " name"), ("name", "%2e%2e"),
    ("name", "C:evil"), ("name", "CON"), ("name", "nul"), ("name", "Com1"), ("name", "LPT9"), ("name", "aux"),
    ("use_model", "maybe"), ("use_model", 2), ("use_model", []), ("use_model", {}), ("use_model", None),
    ("wait", "maybe"), ("wait", 2), ("wait", []), ("wait", None),
    ("recipe", "figure"), ("recipe", 5), ("recipe", []), ("recipe", True),
    ("recipe", {"style": "banana"}), ("recipe", {"no_such_field": 1}), ("recipe", {"version": 2}),
    ("recipe", {"tuning": {"height_mm": 1}}), ("recipe", {"parts": [{"regions": [], "build": "slab"}]}),
    ("recipe", {"parts": [{"regions": [1, 1], "build": "slab"}]}), ("recipe", {"base_color": [1, 2, 300]}),
    ("height_mm", "tall"), ("height_mm", []), ("height_mm", {}), ("height_mm", 4.99), ("height_mm", 500.01),
    ("height_mm", 0), ("height_mm", -40),
    ("mesh_step", "three"), ("mesh_step", 2.5), ("mesh_step", 0), ("mesh_step", 9), ("mesh_step", -1), ("mesh_step", []),
    ("sprites", "many"), ("sprites", 1.5), ("sprites", -1), ("sprites", 65), ("sprites", []),
    ("work_size", "big"), ("work_size", 15), ("work_size", 513), ("work_size", 16.5), ("work_size", {}),
    ("formats", "glb"), ("formats", 5), ("formats", {"glb": True}), ("formats", ["fbx"]), ("formats", [1]),
    ("formats", ["GLB"]), ("formats", ["glb", None]), ("formats", [["glb"]]), ("formats", ["glb", "blend"]),
]


@pytest.mark.parametrize("field, value", WRONG_VALUES, ids=lambda item: repr(item)[:24])
def test_S9_a_wrong_type_or_out_of_range_value_answers_400_naming_the_field(strict, field, value):
    with pytest.raises(ValidationError):  # the contract's own model refuses it too
        PieceRequest.model_validate_json(json.dumps({"sketch": "aGk=", field: value}))
    answer = strict.post({field: value})
    assert answer.status == 400, repr(answer)
    error = ErrorDocument.model_validate(answer.json()).error
    assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
    strict.untouched()


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_S9_numbers_that_are_not_numbers_answer_400(strict, literal):
    body = ('{"sketch": "aGk=", "height_mm": %s}' % literal).encode()
    answer = strict.call("POST", "/api/pieces", body=body, headers=JSON_HEADERS)
    assert answer.status == 400, repr(answer)
    strict.untouched()


@pytest.mark.parametrize("text", ["!!!!", "a", "aGk=aGk=", "aG!k=", "a$G%k=", "{aGk=}", "\u00c4\u00d6\u00dc=", "data:image/png;base64,aGk=", "aGk=="])
def test_S9_a_sketch_that_is_not_valid_base64_answers_400(strict, text):
    answer = strict.post({"sketch": text}, sketch=None)
    assert answer.status == 400, repr(answer)
    assert "sketch" in ErrorDocument.model_validate(answer.json()).error.message
    strict.untouched()


BOUNDARY_VALUES = [
    ("description", "x" * 10_000), ("description", ""), ("name", "x" * 64), ("name", "A"), ("name", "0"), ("name", "a-b_C9"),
    ("height_mm", 5), ("height_mm", 500), ("height_mm", 5.0), ("height_mm", 499.99),
    ("mesh_step", 1), ("mesh_step", 8), ("sprites", 0), ("sprites", 64), ("work_size", 16), ("work_size", 512),
    ("formats", ["glb"]), ("formats", ["glb", "stl", "ply", "obj"]), ("use_model", False), ("wait", True), ("recipe", {}),
]


@pytest.mark.parametrize("field, value", BOUNDARY_VALUES, ids=lambda item: repr(item)[:24])
def test_S9_values_on_the_edge_of_what_is_allowed_are_accepted(shared_server, field, value):
    srv = shared_server
    calls = srv.build.count
    answer = srv.post({field: value})
    assert answer.status == 201, repr(answer)
    assert srv.build.count == calls + 1


def test_S9_no_content_length_answers_411(strict, kit):
    answer = strict.call("POST", "/api/pieces", headers=JSON_HEADERS)  # no body, no length
    assert answer.status == 411, repr(answer)
    ErrorDocument.model_validate(answer.json())
    body = json.dumps({"sketch": kit.b64(kit.SKETCH)}).encode()
    chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(body), body)
    head = kit.request_bytes("POST", "/api/pieces", strict.port, {"Content-Type": "application/json", "Transfer-Encoding": "chunked"})
    reply = strict.raw(head, timeout=1.5, half_close=False)  # the answer is due before any chunk is sent
    if not reply:
        reply = strict.raw(head + chunked)
    answer = kit.parse_answer(reply)
    assert answer is not None and answer.status == 411, f"a chunked request has no Content-Length either: {reply[:300]!r}"
    strict.untouched()


@pytest.mark.parametrize("announced", [2049, 2050, 4096, 10**6, 2**31, 2**40, 10**12])
def test_S9_a_body_over_the_limit_answers_413_before_any_of_it_is_sent(lab, kit, announced):
    srv = lab.serve(max_body_bytes=2048)
    before = listing_of(srv.data)
    head = kit.request_bytes("POST", "/api/pieces", srv.port, {"Content-Type": "application/json", "Content-Length": str(announced)})
    began = time.monotonic()
    reply = srv.raw(head, timeout=6.0, half_close=False)  # not one byte of the body is sent
    took = time.monotonic() - began
    answer = kit.parse_answer(reply)
    assert answer is not None and answer.status == 413, f"expected 413 without waiting for the body, got {reply[:300]!r} after {took:.1f} s"
    assert took < 5.0, f"the 413 took {took:.1f} s - the server seems to wait for the body"
    assert answer.content_type == "application/json"
    ErrorDocument.model_validate(answer.json())
    assert srv.build.count == 0 and listing_of(srv.data) == before


def test_S9_a_body_of_exactly_the_limit_is_accepted_and_one_byte_more_is_not(lab, kit):
    srv = lab.serve(max_body_bytes=2048)

    def body_of(size: int) -> bytes:
        skeleton = json.dumps({"sketch": kit.b64(kit.SKETCH), "description": ""}).encode()
        padded = json.dumps({"sketch": kit.b64(kit.SKETCH), "description": "d" * (size - len(skeleton))}).encode()
        assert len(padded) == size
        return padded

    answer = srv.call("POST", "/api/pieces", body=body_of(2048), headers=JSON_HEADERS)
    assert answer.status == 201, f"a body of exactly max_body_bytes must be accepted: {answer!r}"
    answer = srv.call("POST", "/api/pieces", body=body_of(2049), headers=JSON_HEADERS, early=True)
    assert answer.status == 413, repr(answer)
    assert srv.build.count == 1 and len(srv.piece_dirs()) == 1


@pytest.mark.parametrize(
    "content_type",
    ["text/plain", "text/json", "text/html", "application/xml", "application/x-www-form-urlencoded",
     "multipart/form-data; boundary=x", "application/octet-stream", "image/png", "application/jsonx", "application/json-seq"],
)
def test_S9_a_content_type_other_than_json_answers_415(strict, kit, content_type):
    body = json.dumps({"sketch": kit.b64(kit.SKETCH)}).encode()
    answer = strict.call("POST", "/api/pieces", body=body, headers={"Content-Type": content_type}, early=True)
    assert answer.status == 415, repr(answer)
    ErrorDocument.model_validate(answer.json())
    strict.untouched()


def test_S9_json_content_type_with_a_charset_is_still_json(lab, kit):
    srv = lab.serve()
    body = json.dumps({"sketch": kit.b64(kit.SKETCH)}).encode()
    answer = srv.call("POST", "/api/pieces", body=body, headers={"Content-Type": "application/json; charset=utf-8"})
    assert answer.status == 201, repr(answer)


def test_S9_a_missing_content_type_is_either_refused_or_read_as_json(lab, kit):
    # The contract says "a Content-Type other than application/json: 415"; whether
    # NO Content-Type counts as "other" is not said, so both readings pass.
    srv = lab.serve()
    body = json.dumps({"sketch": kit.b64(kit.SKETCH)}).encode()
    answer = srv.call("POST", "/api/pieces", body=body, early=True)
    assert answer.status in (201, 415), repr(answer)
    assert srv.build.count == (1 if answer.status == 201 else 0)


@pytest.mark.parametrize("length", ["abc", "-5", "1.5", "0x10", "12 34", ""])
def test_S9_a_content_length_that_is_not_a_number_is_refused(strict, kit, length):
    reply = strict.raw(kit.request_bytes("POST", "/api/pieces", strict.port, {"Content-Type": "application/json", "Content-Length": length}))
    answer = kit.parse_answer(reply)
    assert answer is not None and answer.status in (400, 411, 413), f"Content-Length {length!r}: {reply[:300]!r}"
    strict.untouched()
    assert strict.alive()


# ==========================================================================
# S10  the password
# ==========================================================================
def protected_requests(doc: dict) -> list[tuple[str, str]]:
    piece = f"/api/pieces/{doc['id']}"
    return [
        ("GET", "/api/pieces"),
        ("POST", "/api/pieces"),
        ("GET", piece),
        ("GET", doc["files"]["glb"]),
        ("GET", doc["bundle"]),
        ("DELETE", piece),
        ("GET", f"/api/pieces/{UNKNOWN_ID}"),
        ("GET", "/no/such/address"),
        ("DELETE", "/no/such/address"),
    ]


def near_misses(password: str, kit) -> list:
    return [
        None, "", "Bearer", "Bearer ", f"Bearer {password[:-1]}", f"Bearer {password[1:]}", f"Bearer {password}x",
        f"Bearer x{password}", f"Bearer {password.swapcase()}", f"Bearer {password[::-1]}", f"Bearer {password} extra",
        f"Bearer {password[: len(password) // 2]}", "Bearer wrong", "Bearer null", "Bearer undefined", "Bearer *",
        f"Bearer {kit.b64(password.encode())}", f"Bearer{password}", f"BearerX {password}", f"Basic {password}",
        f"Basic {kit.b64(password.encode())}", f"Basic {kit.b64((':' + password).encode())}",
        f"Basic {kit.b64(('user:' + password).encode())}", f"Token {password}", f"Digest {password}",
        f"Negotiate {password}", password, f"{password} Bearer", f"Bearer {password},{password}",
    ]


def test_S10_without_a_password_set_everything_is_open(lab, monkeypatch):
    monkeypatch.setenv(DEFAULT_TOKEN_ENV, "someone-elses-password")  # not the variable this server was told to read
    srv = lab.serve()
    assert srv.health()["auth_required"] is False
    doc = srv.make()
    assert srv.get("/api/pieces").status == 200
    assert srv.call("GET", f"/api/pieces/{doc['id']}", auth="Bearer anything-at-all").status == 200


def test_S10_an_empty_variable_means_no_password(lab):
    srv = lab.serve(token="")
    assert srv.health()["auth_required"] is False
    assert srv.call("GET", "/api/pieces", auth=None).status == 200
    assert srv.call("POST", "/api/pieces", json_body={"sketch": "aGk="}, auth=None).status == 201


def test_S10_token_env_none_means_no_password_even_if_the_default_variable_is_set(lab, monkeypatch):
    monkeypatch.setenv(DEFAULT_TOKEN_ENV, PASSWORD)
    srv = lab.serve(config=lab.config(token_env=None))
    assert srv.health()["auth_required"] is False
    assert srv.call("GET", "/api/pieces", auth=None).status == 200


def test_S10_the_default_variable_is_read_when_the_config_says_nothing_else(lab, monkeypatch):
    monkeypatch.setenv(DEFAULT_TOKEN_ENV, PASSWORD)
    srv = lab.serve(config=ServerConfig(host=HOST, port=0, data_dir=lab.data, blender=BlenderMode.OFF))
    srv.token = PASSWORD
    assert srv.health()["auth_required"] is True
    assert srv.call("GET", "/api/pieces", auth=None).status == 401
    assert srv.get("/api/pieces").status == 200


def test_S10_every_request_but_health_and_the_page_needs_the_password(lab, kit):
    srv = lab.serve(token=PASSWORD)
    assert srv.health()["auth_required"] is True
    doc = srv.make(name="guarded")
    before = listing_of(srv.data)
    body = json.dumps({"sketch": kit.b64(kit.SKETCH), "name": "intruder"}).encode()
    for method, address in protected_requests(doc):
        for given in (None, "Bearer not-the-password"):
            answer = srv.call(method, address, auth=given, body=body if method == "POST" else None,
                              headers=JSON_HEADERS if method == "POST" else None, early=True)
            assert answer.status == 401, f"{method} {address} with Authorization {given!r}: {answer!r}"
            assert (answer.header("WWW-Authenticate") or "").split(" ")[0] == "Bearer"
            ErrorDocument.model_validate(answer.json())
    # nothing was done
    assert srv.build.count == 1 and listing_of(srv.data) == before
    assert srv.doc(doc["id"])["status"] == "done", "a DELETE without the password must remove nothing"
    # with the password everything works
    assert srv.get("/api/pieces").status == 200
    assert srv.get(doc["files"]["glb"]).status == 200
    assert srv.get(doc["bundle"]).status == 200
    assert srv.get(f"/api/pieces/{UNKNOWN_ID}").status == 404
    assert srv.post({"name": "welcome"}).status == 201
    assert srv.delete(f"/api/pieces/{doc['id']}").status == 204


def test_S10_health_and_the_page_never_need_the_password(lab):
    srv = lab.serve(token=PASSWORD)
    for given in (None, "Bearer not-the-password", "Basic Zm9vOmJhcg==", "garbage"):
        for address in ("/api/health", "/"):
            answer = srv.call("GET", address, auth=given)
            assert answer.status == 200, f"GET {address} with Authorization {given!r}: {answer!r}"


def test_S10_a_missing_wrong_or_nearly_right_password_is_refused(lab, kit):
    srv = lab.serve(token=PASSWORD)
    doc = srv.make(name="guarded")
    for given in near_misses(PASSWORD, kit):
        for method, address in (("GET", "/api/pieces"), ("GET", doc["files"]["glb"]), ("DELETE", f"/api/pieces/{doc['id']}")):
            answer = srv.call(method, address, auth=given)
            assert answer.status == 401, f"{method} {address} with Authorization {given!r}: {answer!r}"
            assert (answer.header("WWW-Authenticate") or "").split(" ")[0] == "Bearer"
    assert srv.doc(doc["id"])["status"] == "done"
    assert srv.build.count == 1


def test_S10_the_password_is_the_one_set_when_make_server_was_called(lab):
    srv = lab.serve(token=PASSWORD)
    lab.mp.setenv(srv.config.token_env, "changed-afterwards")
    assert srv.call("GET", "/api/pieces", auth="Bearer changed-afterwards").status == 401
    assert srv.get("/api/pieces").status == 200
    lab.mp.delenv(srv.config.token_env)
    assert srv.call("GET", "/api/pieces", auth=None).status == 401
    assert srv.get("/api/pieces").status == 200

    open_srv = lab.serve(data=lab.root / "s2pdata_open")
    lab.mp.setenv(open_srv.config.token_env, "set-too-late")
    assert open_srv.call("GET", "/api/pieces", auth=None).status == 200
    assert open_srv.health()["auth_required"] is False


def test_S10_the_password_is_never_written_to_an_answer_a_file_or_the_log(lab, kit):
    with kit.printed_output() as printed:
        srv = lab.serve(token=PASSWORD, allow_browser=True)
        doc = srv.make(name="guarded", description="nothing secret here")
        failing = lab.serve(lab.builder(error=SketchInputError("unreadable")), token=PASSWORD, data=lab.root / "s2pdata_failing")
        failing.post({})
        failing.post({"no_such_field": 1})
        exchanges = [
            srv.call("GET", "/api/health", auth=None), srv.call("GET", "/", auth=None), srv.get("/api/pieces"),
            srv.get(f"/api/pieces/{doc['id']}"), srv.get(doc["bundle"]), srv.call("GET", "/api/pieces", auth=None),
            srv.call("GET", "/api/pieces", auth=f"Bearer {PASSWORD[:-1]}"), srv.call("OPTIONS", "/api/pieces", auth=None, check=False),
            srv.get("/nope"), srv.call("PUT", "/api/pieces", body=b""),
        ]
        for answer in exchanges:  # (every one of them was already checked on arrival; once more, in the open)
            assert PASSWORD.encode() not in answer.blob
        for path in files_in(lab.root):
            assert PASSWORD.encode() not in path.read_bytes(), f"the password was written to {path.name}"
        srv.stop()
        failing.stop()
    assert PASSWORD not in printed.text(), "the password was printed"


def test_S10_S16_a_browser_preflight_is_answered_whatever_the_reading(lab):
    # A browser's OPTIONS pre-flight never carries the password.  S16 says OPTIONS
    # answers 204 on any address; S10 says every request but two needs the password.
    # The contract does not say which wins, so both answers pass here.
    srv = lab.serve(token=PASSWORD, allow_browser=True)
    answer = srv.call("OPTIONS", "/api/pieces", auth=None)
    assert answer.status in (204, 401), repr(answer)
    assert srv.call("OPTIONS", "/api/pieces").status == 204


# ==========================================================================
# S11  busy
# ==========================================================================
def test_S11_one_worker_builds_one_at_a_time_in_order_and_a_full_queue_answers_503(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, workers=1, max_queue=2)
    first = srv.post({"wait": False, "name": "first"})
    assert first.status == 202
    build.wait_started()
    second = srv.post({"wait": False, "name": "second"})
    third = srv.post({"wait": False, "name": "third"})
    assert (second.status, third.status) == (202, 202)
    assert second.json()["status"] == "queued" and third.json()["status"] == "queued"
    health = srv.health()
    assert (health["running"], health["queued"], health["pieces"]) == (1, 2, 3)
    before = listing_of(srv.data)

    for wait in (False, True):
        began = time.monotonic()
        turned_away = srv.post({"wait": wait, "name": "fourth"})
        assert turned_away.status == 503, repr(turned_away)
        assert time.monotonic() - began < 5, "a full queue must be reported at once, also to a caller who would wait"
        ErrorDocument.model_validate(turned_away.json())
        retry_after = turned_away.header("Retry-After")
        assert retry_after is not None and retry_after.strip().isdigit(), f"503 needs a Retry-After in seconds, got {retry_after!r}"
    assert listing_of(srv.data) == before, "no folder may be created for a request that was turned away"
    assert srv.health()["pieces"] == 3
    assert build.count == 1 and build.max_active == 1

    gate.set()
    ids = [answer.json()["id"] for answer in (first, second, third)]
    for pid in ids:
        assert srv.wait_for(pid)["status"] == "done"
    assert build.names() == ["first", "second", "third"], "waiting requests must be built in the order they came"
    assert build.max_active == 1, "with one worker only one build may run at a time"
    health = srv.health()
    assert (health["running"], health["queued"]) == (0, 0)
    assert srv.post({"name": "fifth"}).status == 201, "once the queue has drained, requests are welcome again"


def test_S11_at_most_workers_builds_run_at_once(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, workers=3, max_queue=10)
    answers = [srv.post({"wait": False, "name": f"n{index}"}) for index in range(8)]
    assert all(answer.status == 202 for answer in answers)
    build.wait_started(3)
    time.sleep(0.4)  # a fourth build would have started by now if the limit were not kept
    health = srv.health()
    assert (health["running"], health["queued"]) == (3, 5)
    assert build.count == 3 and build.max_active == 3
    statuses = sorted(srv.doc(answer.json()["id"])["status"] for answer in answers)
    assert statuses == ["queued"] * 5 + ["running"] * 3
    gate.set()
    for answer in answers:
        assert srv.wait_for(answer.json()["id"])["status"] == "done"
    assert build.count == 8 and build.max_active == 3


def test_S11_with_no_queue_a_free_worker_still_takes_a_request(lab):
    # max_queue = 0: nobody may WAIT.  A request that a free worker can take at
    # once is not waiting (the other reading would refuse every request).
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build, workers=1, max_queue=0)
    first = srv.post({"wait": False, "name": "first"})
    assert first.status == 202, repr(first)
    build.wait_started()
    refused_now = srv.post({"wait": False, "name": "second"})
    assert refused_now.status == 503 and refused_now.header("Retry-After") is not None
    gate.set()
    assert srv.wait_for(first.json()["id"])["status"] == "done"
    assert srv.post({"name": "third"}).status == 201
    assert build.names() == ["first", "third"]


def test_S11_waiting_callers_each_get_their_own_piece(lab):
    build = lab.builder(delay=0.15)
    srv = lab.serve(build, workers=2, max_queue=20)
    results: dict[int, object] = {}

    def ask(index: int) -> None:
        try:
            results[index] = srv.post({"name": f"caller{index}"}, timeout=40)
        except Exception as problem:  # noqa: BLE001
            results[index] = problem

    threads = [threading.Thread(target=ask, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert all(not thread.is_alive() for thread in threads)
    for index in range(8):
        answer = results[index]
        assert not isinstance(answer, Exception), f"caller {index}: {answer!r}"
        assert answer.status == 201 and answer.json()["name"] == f"caller{index}"
    assert len({results[index].json()["id"] for index in range(8)}) == 8
    assert build.count == 8 and build.max_active <= 2


# ==========================================================================
# S12  nothing leaks
# ==========================================================================
def test_S12_server_folders_in_an_error_message_are_replaced(lab):
    def error(request):
        sketch, out = Path(request.sketch), Path(request.out_dir)
        return SketchInputError(
            f"cannot read {sketch} or {sketch.as_posix()} or {str(sketch)!r}; "
            f"nothing written to {out} or {out.as_posix()} or {str(out.parent)!r} or {out.parent}"
        )

    srv = lab.serve(lab.builder(error=error))
    answer = srv.post({"name": "leaky"})
    assert answer.status == 422
    message = answer.json()["error"]["message"]
    assert "<server>" in message, f"paths in an error message must be replaced by <server>: {message!r}"
    assert message.startswith("cannot read "), "the rest of the message must stay"
    pid = answer.json()["id"]
    # (each of these answers is searched for the folders on arrival - see conftest)
    assert srv.doc(pid)["error"]["message"] == message
    assert srv.listing()[0]["error"]["message"] == message
    assert srv.get(f"/api/pieces/{pid}/bundle.zip").status == 409
    assert srv.health()["pieces"] == 1


def test_S12_an_unexpected_error_full_of_paths_gives_nothing_away(lab):
    def error(request):
        return RuntimeError(f"{request.sketch} and {request.out_dir} and {Path(request.out_dir).as_posix()} exploded")

    srv = lab.serve(lab.builder(error=error))
    answer = srv.post({})
    assert answer.status == 500
    assert "exploded" not in answer.text
    assert answer.json()["error"]["kind"] == "InternalError"


def test_S12_no_answer_of_an_ordinary_session_names_a_server_folder(lab):
    srv = lab.serve(allow_browser=True)
    doc = srv.make(name="plain", description="an ordinary piece")
    answers = [srv.get("/"), srv.get("/api/health"), srv.get("/api/pieces"), srv.get(f"/api/pieces/{doc['id']}"), srv.get(doc["bundle"])]
    answers += [srv.get(address) for address in doc["files"].values()]
    answers += [srv.get("/nope"), srv.post({"bad_field": 1}), srv.call("PUT", "/", body=b""), srv.call("OPTIONS", "/api/pieces")]
    answers += [srv.delete(f"/api/pieces/{doc['id']}")]
    marker = lab.root.name.lower().encode()
    for answer in answers:
        assert marker not in answer.blob.lower()
    assert all(str(value).startswith("/api/pieces/") for value in doc["files"].values())


# ==========================================================================
# S13  tidying up
# ==========================================================================
def test_S13_beyond_max_pieces_the_oldest_finished_pieces_are_removed(lab, kit):
    build = lab.builder(error=lambda request: SketchEmptyError("blank") if request.name.startswith("bad") else None)
    srv = lab.serve(build, max_pieces=3)
    names = ["good0", "bad1", "good2", "good3", "bad4", "good5", "good6"]
    ids = []
    for name in names:
        answer = srv.post({"name": name})
        assert answer.status in (201, 422)
        ids.append(answer.json()["id"])
        kit.until(lambda: len(srv.listing()) <= 3, 5, what="the oldest pieces to be tidied away")
    kept = ids[-3:]
    kit.until(lambda: srv.piece_dirs() == set(kept), 5, what="the folders of the removed pieces to be gone")
    assert [doc["id"] for doc in srv.listing()] == kept[::-1], "the newest max_pieces pieces must remain"
    for pid in ids[:-3]:
        assert srv.get(f"/api/pieces/{pid}").status == 404
        assert not (srv.data / pid).exists()
    assert srv.health()["pieces"] == 3


def test_S13_queued_and_running_pieces_are_never_tidied_away(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: None if request.name.startswith("quick") else gate)
    srv = lab.serve(build, max_pieces=1, workers=2, max_queue=10)
    quick = [srv.make(name=f"quick{index}")["id"] for index in range(2)]
    kit.until(lambda: len(srv.listing()) == 1, 5, what="the older finished piece to be tidied away")
    slow = [srv.post({"wait": False, "name": f"slow{index}"}).json()["id"] for index in range(4)]
    build.wait_started(2 + 2)
    time.sleep(0.3)
    listed = {doc["id"]: doc["status"] for doc in srv.listing()}
    assert set(slow) <= set(listed), "a queued or running piece was removed"
    assert sorted(listed[pid] for pid in slow) == ["queued", "queued", "running", "running"]
    assert quick[1] in listed, "one finished piece may stay (max_pieces = 1)"
    assert srv.piece_dirs() == set(slow) | {quick[1]}
    gate.set()
    kit.until(lambda: [doc["status"] for doc in srv.listing()] == ["done"], 15, what="all but the newest finished piece to be tidied away")
    assert build.count == 6, "every queued piece must still have been built"
    survivor = srv.listing()[0]["id"]
    assert survivor in slow[2:], "the piece that is left must be one of the newest"
    kit.until(lambda: srv.piece_dirs() == {survivor}, 5, what="the folders to be gone")


def test_S13_tidying_never_touches_what_the_server_did_not_make(lab, kit):
    srv = lab.serve(max_pieces=1)
    stranger = srv.data / "pfeedfacecafebeef"
    stranger.mkdir()
    (stranger / "x.bin").write_text(kit.CANARY, encoding="utf-8")
    (srv.data / "notes").mkdir()
    (srv.data / "notes" / "todo.txt").write_text(kit.CANARY, encoding="utf-8")
    (srv.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    ids = [srv.make(name=f"n{index}")["id"] for index in range(4)]
    kit.until(lambda: srv.piece_dirs() == {ids[-1], stranger.name}, 5, what="the older pieces to be tidied away")
    assert (stranger / "x.bin").read_text(encoding="utf-8") == kit.CANARY
    assert (srv.data / "notes" / "todo.txt").read_text(encoding="utf-8") == kit.CANARY
    assert (srv.data / "inside.txt").read_text(encoding="utf-8") == kit.CANARY
    assert lab.secret.read_text(encoding="utf-8") == kit.CANARY


# ==========================================================================
# S14  restart
# ==========================================================================
def test_S14_a_second_server_on_the_same_folder_knows_the_finished_pieces_again(lab):
    build = lab.builder(error=lambda request: SketchEmptyError("blank page") if request.name == "blank" else None)
    first = lab.serve(build)
    done = first.make(name="keeper", description="kept across a restart")
    failed = first.post({"name": "blank"}).json()
    model_bytes = first.get(done["files"]["glb"]).body
    zip_names = sorted(zipfile.ZipFile(io.BytesIO(first.get(done["bundle"]).body)).namelist())
    first.stop()

    second = lab.serve()
    assert same(second.doc(done["id"]), done)
    assert same(second.doc(failed["id"]), failed), "a failed piece is known again too"
    assert sorted(doc["id"] for doc in second.listing()) == sorted([failed["id"], done["id"]])
    assert second.health()["pieces"] == 2
    assert second.get(done["files"]["glb"]).body == model_bytes
    assert sorted(zipfile.ZipFile(io.BytesIO(second.get(done["bundle"]).body)).namelist()) == zip_names
    assert second.build.count == 0, "knowing a piece again must not build it again"
    newer = second.make(name="newer")
    listed = [doc["id"] for doc in second.listing()]
    assert listed[0] == newer["id"] and len(listed) == 3, "a new piece is newer than the ones from before the restart"
    assert second.delete(f"/api/pieces/{done['id']}").status == 204
    assert not (second.data / done["id"]).exists()


def test_S14_pieces_written_by_an_earlier_run_are_listed_newest_first(lab):
    data = lab.data
    old = plant_piece(data, "p00000000000000a1", name="old", created="2026-01-05T10:00:00Z")
    new = plant_piece(data, "p00000000000000a0", name="new", created="2026-03-01T08:30:00Z")
    mid = plant_piece(data, "p00000000000000ff", name="mid", status="failed", created="2026-02-10T23:59:59Z")
    srv = lab.serve()
    assert [doc["id"] for doc in srv.listing()] == [new["id"], mid["id"], old["id"]]
    assert same(srv.doc(old["id"]), old) and same(srv.doc(mid["id"]), mid)
    assert srv.get(old["files"]["glb"]).body == b"glTF planted p00000000000000a1"
    with zipfile.ZipFile(io.BytesIO(srv.get(new["bundle"]).body)) as archive:
        assert archive.namelist() == ["new.glb"]
    assert srv.get(f"/api/pieces/{mid['id']}/bundle.zip").status == 409


def test_S14_anything_else_in_the_data_folder_is_ignored_and_left_untouched(lab, kit):
    data = lab.data
    good = plant_piece(data, "p1111111111111111", name="good")
    was_running = plant_piece(data, "p2222222222222222", name="interrupted", status="running")
    was_queued = plant_piece(data, "p3333333333333333", name="waiting", status="queued")
    junk: dict[Path, bytes] = {}

    def litter(relative: str, content: bytes) -> None:
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        junk[path] = content

    litter("readme.txt", kit.CANARY.encode())
    litter("piece.json", b'{"id": "p1111111111111111"}')
    litter("p4444444444444444", b"a FILE named like a piece id")
    litter("notes/todo.txt", b"not a piece")
    litter("p123/piece.json", b"{}")
    litter("P5555555555555555/piece.json", json.dumps(good).replace("p1111111111111111", "P5555555555555555").encode())
    litter("p555555555555555g/piece.json", json.dumps(good).encode())
    litter("p6666666666666666/model.glb", b"no piece.json here")
    litter("p7777777777777777/piece.json", b"this is not json")
    litter("p8888888888888888/piece.json", b'{"id": "p8888888888888888", "status": "done"}')
    litter("p9999999999999999/piece.json", b'["a", "list"]')
    litter("pbbbbbbbbbbbbbbbb/piece.json/oops.txt", b"piece.json is a folder here")
    litter("pcccccccccccccccc/nested/pdddddddddddddddd/piece.json", json.dumps(good).encode())
    (data / "empty_folder").mkdir()
    (data / "peeeeeeeeeeeeeeee").mkdir()

    srv = lab.serve()
    assert [doc["id"] for doc in srv.listing()] == [good["id"]], "only the valid finished piece is known again"
    assert srv.health()["pieces"] == 1
    for pid in (was_running["id"], was_queued["id"], "p6666666666666666", "p7777777777777777", "p8888888888888888",
                "p9999999999999999", "pbbbbbbbbbbbbbbbb", "pcccccccccccccccc", "pdddddddddddddddd",
                "peeeeeeeeeeeeeeee", "p4444444444444444"):
        assert srv.get(f"/api/pieces/{pid}").status == 404, f"{pid} must not be brought back"
        assert srv.delete(f"/api/pieces/{pid}").status == 404
    srv.make(name="fresh")
    srv.stop()
    for path, content in junk.items():
        assert path.read_bytes() == content, f"{path.relative_to(data)} was changed or removed"
    assert (data / "empty_folder").is_dir() and (data / "peeeeeeeeeeeeeeee").is_dir()
    for left in (was_running, was_queued):
        assert (data / left["id"] / PIECE_DOCUMENT_FILE).is_file(), "an interrupted piece is not brought back - and not deleted"
    assert lab.secret.read_text(encoding="utf-8") == kit.CANARY


def test_S14_a_piece_that_was_being_built_when_the_server_stopped_is_not_brought_back(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    first = lab.serve(build, workers=1)
    running = first.post({"wait": False, "name": "first"}).json()["id"]
    build.wait_started()
    queued = first.post({"wait": False, "name": "second"}).json()["id"]
    gate.set()  # stop() may let the running build finish or abandon it
    first.stop()
    second = lab.serve()
    for doc in second.listing():
        assert doc["status"] in ("done", "failed"), "after a restart nothing is queued or running"
    known = {doc["id"] for doc in second.listing()}
    assert known <= {running, queued}
    for pid in {running, queued} - known:
        assert second.get(f"/api/pieces/{pid}").status == 404
    health = second.health()
    assert (health["queued"], health["running"]) == (0, 0)


# ==========================================================================
# S15  the page
# ==========================================================================
def test_S15_the_page_is_one_self_contained_html_page(lab):
    srv = lab.serve(token=PASSWORD)
    answer = srv.call("GET", "/", auth=None)
    assert answer.status == 200 and answer.content_type == "text/html"
    page = answer.body.decode("utf-8")
    lowered = page.lower()
    assert "http://" not in lowered and "https://" not in lowered, "the page may not name any other address"
    assert not re.search(r"""(src|href|action)\s*=\s*["']?\s*//""", lowered), "the page may not load anything from elsewhere"
    assert not re.search(r"@import|url\(\s*[\"']?\s*//", lowered)
    assert "<html" in lowered and "</html>" in lowered
    assert re.search(r"""<input[^>]*type\s*=\s*["']?file""", lowered), "a person must be able to pick a sketch"
    assert "<textarea" in lowered or re.search(r"""<input[^>]*type\s*=\s*["']?text""", lowered), "a person must be able to type a description"
    assert "<button" in lowered or re.search(r"""<input[^>]*type\s*=\s*["']?submit""", lowered), "a person must be able to send it"
    assert "/api/pieces" in page, "the page must send the sketch to the server"


def test_S15_the_page_shows_text_as_text_never_as_html(lab):
    # Without a browser this can only be checked from the outside: none of the
    # ways a script turns text into HTML may be used (emptying an element is fine).
    srv = lab.serve()
    page = srv.get("/").body.decode("utf-8")
    assert "document.write" not in page
    assert "insertAdjacentHTML" not in page
    assert not re.search(r"\bouterHTML\s*\+?=", page)
    assert not re.search(r"\b(setHTMLUnsafe|createContextualFragment|srcdoc)\b", page)
    for match in re.finditer(r"\binnerHTML\s*(\+?=)\s*([^;\n]*)", page):
        assert match.group(1) == "=" and match.group(2).strip() in ('""', "''", "``"), f"text is put into the page as HTML: {match.group(0)!r}"
    assert not re.search(r"\beval\s*\(|new\s+Function\s*\(", page)


# ==========================================================================
# S16  other pages' access
# ==========================================================================
def test_S16_with_allow_browser_every_answer_carries_the_header_and_options_answers_204(lab):
    srv = lab.serve(allow_browser=True)
    doc = srv.make(name="shared")
    answers = [
        srv.get("/"), srv.get("/api/health"), srv.get("/api/pieces"), srv.get(f"/api/pieces/{doc['id']}"),
        srv.get(doc["files"]["glb"]), srv.get(doc["bundle"]), srv.get("/nope"), srv.post({"bad_field": 1}),
        srv.call("PUT", "/api/pieces", body=b""), srv.call("POST", "/api/pieces", headers=JSON_HEADERS),
        srv.delete(f"/api/pieces/{doc['id']}"),
    ]
    assert [answer.status for answer in answers] == [200, 200, 200, 200, 200, 200, 404, 400, 405, 411, 204]
    for answer in answers:
        assert answer.header("Access-Control-Allow-Origin") == "*"
    for address in ("/", "/api/health", "/api/pieces", f"/api/pieces/{doc['id']}", f"/api/pieces/{UNKNOWN_ID}/files/x.glb", "/no/such/address",
                    f"/api/pieces/{UNKNOWN_ID}/items", f"/api/pieces/{UNKNOWN_ID}/items/sword"):
        answer = srv.call("OPTIONS", address, headers={"Origin": "http://game.example", "Access-Control-Request-Method": "POST",
                                                        "Access-Control-Request-Headers": "authorization, content-type"})
        assert answer.status == 204 and answer.body == b"", f"OPTIONS {address}: {answer!r}"
        assert answer.header("Access-Control-Allow-Origin") == "*"
        methods = (answer.header("Access-Control-Allow-Methods") or "").upper()
        assert methods.strip() == "*" or {"GET", "POST", "PATCH", "DELETE"} <= {part.strip() for part in methods.split(",")}, (
            f"a page elsewhere must be allowed to GET, POST, PATCH (change an item) and DELETE: {methods!r}"
        )
        allowed = {part.strip().lower() for part in (answer.header("Access-Control-Allow-Headers") or "").split(",")}
        assert {"authorization", "content-type"} <= allowed, f"Access-Control-Allow-Headers must name Authorization and Content-Type: {allowed}"


def test_S16_without_allow_browser_no_such_header_is_sent_and_options_answers_405(lab):
    srv = lab.serve()
    doc = srv.make(name="private")
    answers = [
        srv.get("/"), srv.get("/api/health"), srv.get("/api/pieces"), srv.get(f"/api/pieces/{doc['id']}"),
        srv.get(doc["files"]["glb"]), srv.get(doc["bundle"]), srv.get("/nope"), srv.post({"bad_field": 1}),
        srv.call("GET", "/api/pieces", headers={"Origin": "http://game.example"}),
    ]
    for address in ("/", "/api/health", "/api/pieces", f"/api/pieces/{doc['id']}", doc["files"]["glb"], doc["bundle"]):
        answer = srv.call("OPTIONS", address, headers={"Origin": "http://game.example", "Access-Control-Request-Method": "POST"})
        assert answer.status == 405, f"OPTIONS {address}: {answer!r}"
        answers.append(answer)
    answers.append(srv.call("OPTIONS", "/no/such/address"))
    assert answers[-1].status in (404, 405)
    for answer in answers:
        assert not [key for key, _ in answer.headers if key.lower().startswith("access-control-")]


# ==========================================================================
# S17  always JSON, never a crash
# ==========================================================================
def test_S17_every_answer_but_files_zip_page_and_204_is_json(lab):
    build = lab.builder(error=lambda request: SketchEmptyError("blank") if request.name == "blank" else None)
    srv = lab.serve(build, token=PASSWORD)
    doc = srv.make(name="fine")
    expected = [
        (srv.call("GET", "/api/health", auth=None), 200), (srv.get("/api/pieces"), 200), (srv.get(f"/api/pieces/{doc['id']}"), 200),
        (srv.post({"name": "fine2"}), 201), (srv.post({"name": "blank"}), 422), (srv.post({"nope": 1}), 400),
        (srv.call("POST", "/api/pieces", headers=JSON_HEADERS), 411), (srv.call("GET", "/api/pieces", auth=None), 401),
        (srv.get("/nope"), 404), (srv.get(f"/api/pieces/{UNKNOWN_ID}"), 404), (srv.call("PUT", "/api/pieces", body=b""), 405),
        (srv.call("POST", "/api/pieces", body=b"{}", headers={"Content-Type": "text/plain"}, early=True), 415),
    ]
    for answer, status in expected:
        assert answer.status == status, repr(answer)
        assert answer.content_type == "application/json", f"{status}: Content-Type is {answer.content_type!r}"
        payload = answer.json()
        assert isinstance(payload, dict)
        if status >= 400 and status != 422:
            ErrorDocument.model_validate(payload)
    assert srv.delete(f"/api/pieces/{doc['id']}").body == b""


GARBAGE = [
    b"",
    b"\r\n",
    b"\r\n\r\n",
    b"\x00",
    b"\x00" * 4096,
    bytes(range(256)) * 8,
    b"GET",
    b"GET ",
    b"GET /",
    b"GET /api/he",
    b"GET /api/health",
    b"GET /api/health HTTP/1.1",
    b"GET /api/health HTTP/1.1\r\n",
    b"GET /api/health HTTP/1.1\r\nHost: x\r\n",
    b"GET /api/health HTTP/9.9\r\n\r\n",
    b"GET /api/health HTTP/0.5\r\n\r\n",
    b"GET /api/health NOTHTTP\r\n\r\n",
    b"GET /api/health\r\n\r\n",
    b"GET  /api/health  HTTP/1.1\r\n\r\n",
    b"get /api/health http/1.1\r\n\r\n",
    b"/api/health GET HTTP/1.1\r\n\r\n",
    b"BREW /api/health HTTP/1.1\r\n\r\n",
    b"PROPFIND /api/pieces HTTP/1.1\r\nContent-Length: 0\r\n\r\n",
    b"CONNECT example.com:443 HTTP/1.1\r\n\r\n",
    b"TRACE / HTTP/1.1\r\n\r\n",
    b"HEAD /api/health HTTP/1.1\r\n\r\n",
    b"HEAD /nope HTTP/1.1\r\n\r\n",
    b"OPTIONS * HTTP/1.1\r\n\r\n",
    b"GET /api/health HTTP/1.1\r\nBroken header line without colon\r\n\r\n",
    b"GET /api/health HTTP/1.1\r\n: no name\r\n\r\n",
    b"GET /api/health HTTP/1.1\r\nX-Long: " + b"a" * 70_000 + b"\r\n\r\n",
    b"GET /api/health HTTP/1.1\r\n" + b"".join(b"X-H%d: v\r\n" % index for index in range(300)) + b"\r\n",
    b"GET /" + b"a" * 100_000 + b" HTTP/1.1\r\n\r\n",
    b"G" * 70_000 + b" / HTTP/1.1\r\n\r\n",
    b"GET /api/health HTTP/1.1\r\nHost: \xff\xfe\r\nX-\xc3\x28: \x80\x81\r\n\r\n",
    b"GET /\xff\xfe\x00\x01 HTTP/1.1\r\n\r\n",
    b"GET /api/pieces HTTP/1.1\r\nAuthorization: Bearer \xff\xfe\x00\r\n\r\n",
    b"GET /api/pieces HTTP/1.1\r\nAuthorization: " + b"B" * 60_000 + b"\r\n\r\n",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{\"sketch\": \"aGk",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 5\r\n\r\n{\"sketch\": \"aGk=\"}{\"sketch\": \"aGk=\"}",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 10\r\nContent-Length: 20\r\n\r\n0123456789",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: -1\r\n\r\n",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 99999999999999999999999999\r\n\r\n",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 4\r\nExpect: 100-continue\r\n\r\n",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\nZZZ\r\nnot chunks\r\n",
    b"POST /api/pieces HTTP/1.1\r\nContent-Type: \xff\xfe\r\nContent-Length: 2\r\n\r\n{}",
    b"DELETE /api/pieces/p0123456789abcdef HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc",
    b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03" + bytes(range(200)),  # someone speaking https to it
    b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",  # someone speaking HTTP/2 to it
    b"\x05\x01\x00",  # ... or SOCKS
    b"SSH-2.0-OpenSSH_9.6\r\n",
    b"GET /api/health HTTP/1.1\r\n\r\nGET /api/pieces HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n",
    "GET /api/pieces/\u00e4\u00f6\u00fc HTTP/1.1\r\n\r\n".encode("utf-8"),
    "GET /api/health HTTP/1.1\r\nX-Note: \u7dd1\u306e\u7adc\r\n\r\n".encode("utf-8"),
]


def test_S17_garbage_never_stops_the_server_and_never_shows_a_traceback(lab, kit):
    with kit.printed_output() as printed:
        srv = lab.serve(token=PASSWORD)
        doc = srv.make(name="survivor")
        for garbage in GARBAGE:
            reply = srv.raw(garbage, timeout=3.0)  # (searched for tracebacks and folders on arrival)
            answer = kit.parse_answer(reply)
            assert answer is None or 100 <= answer.status <= 599
            assert srv.alive(), f"the server stopped answering after {garbage[:60]!r}"
        assert srv.doc(doc["id"])["status"] == "done"
        assert srv.make(name="after_the_storm")["status"] == "done"
        assert srv.build.count == 2, "none of the garbage may have started a build"
        srv.stop()
    assert kit.TRACEBACK not in printed.text(), f"a Python traceback was printed:\n{printed.text()[-1500:]}"


def test_S17_a_caller_who_stops_halfway_does_not_hold_up_the_others(lab, kit):
    srv = lab.serve()
    halves = [
        b"",
        b"GET /api/he",
        b"GET / HTTP/1.1\r\nHost: x\r\n",
        b"POST /api/pieces HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{\"sketch\": \"",
    ]
    open_sockets = []
    try:
        for half in halves * 3:
            sock = socket.create_connection((HOST, srv.port), timeout=5)
            open_sockets.append(sock)
            if half:
                sock.sendall(half)
        for index in range(3):
            assert srv.alive(), "a half-sent request blocked the server"
            assert srv.make(name=f"meanwhile{index}")["status"] == "done"
    finally:
        for sock in open_sockets:
            sock.close()
    assert srv.alive()
    assert srv.build.count == 3


def test_S17_a_caller_who_hangs_up_before_the_answer_harms_nothing(lab, kit):
    with kit.printed_output() as printed:
        build = lab.builder(delay=0.3)
        srv = lab.serve(build)
        for index, rude in enumerate((False, True)):
            body = json.dumps({"sketch": kit.b64(kit.SKETCH), "name": f"ghost{index}"}).encode()
            sock = socket.create_connection((HOST, srv.port), timeout=5)
            sock.sendall(kit.request_bytes("POST", "/api/pieces", srv.port, {"Content-Type": "application/json", "Content-Length": str(len(body))}, body))
            build.wait_started()  # the request has arrived and is being built ...
            if rude:  # ... when the caller slams the connection shut (or closes it politely)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
            sock.close()
        kit.until(lambda: sum(doc["status"] == "done" for doc in srv.listing()) == 2, 15, what="both abandoned requests to be finished all the same")
        bundle = srv.listing()[0]["bundle"]
        for _ in range(20):  # ... and the same for plain reads
            sock = socket.create_connection((HOST, srv.port), timeout=5)
            sock.sendall(kit.request_bytes("GET", bundle, srv.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
            sock.close()
        assert srv.alive()
        assert srv.make(name="polite")["status"] == "done"
        srv.stop()
    assert kit.TRACEBACK not in printed.text(), f"a Python traceback was printed:\n{printed.text()[-1500:]}"


# ==========================================================================
# S18  the log
# ==========================================================================
def test_S18_one_line_per_request_on_standard_output_without_bodies_or_password(lab, kit):
    settings = {"host": HOST, "port": 0, "data_dir": str(lab.data), "token_env": "S2P_LOG_TEST_PW", "blender": "off"}
    child = lab.child(kit.LOG_DRIVER, [json.dumps(settings)], S2P_LOG_TEST_PW=PASSWORD)
    port = int(child.wait_line(r"^PORT=(\d+)").group(1))
    good = {"Authorization": f"Bearer {PASSWORD}"}
    wrong = "WRONG-PW-MARKER-6c1d"
    secret_words = "BODY-MARKER-3f9a a dragon nobody may read about in the log"
    sketch_text = kit.b64(kit.SKETCH)
    drawing_text = kit.b64(kit.drawing("a drawing nobody may find in the log"))
    item = "/api/pieces/%s/items/logsword"

    def ask(method, address, *, headers=None, body=None, early=False):
        return kit.http_call(port, method, address, headers=headers, body=body, early=early)

    made = ask("POST", "/api/pieces", headers={**good, **JSON_HEADERS},
               body=json.dumps({"sketch": sketch_text, "name": "logged", "description": secret_words}).encode())
    assert made.status == 201, repr(made)
    pid = made.json()["id"]
    sent = [("POST", "/api/pieces", 201)]
    plan = [
        ("GET", "/api/health", None, None, 200),
        ("GET", "/", None, None, 200),
        ("GET", "/api/pieces", good, None, 200),
        ("GET", f"/api/pieces/{pid}", good, None, 200),
        ("GET", f"/api/pieces/{pid}/files/logged.glb", good, None, 200),
        ("GET", f"/api/pieces/{pid}/bundle.zip", good, None, 200),
        ("GET", "/api/pieces", {"Authorization": f"Bearer {wrong}"}, None, 401),
        ("POST", "/api/pieces", {**good, **JSON_HEADERS}, json.dumps({"sketch": sketch_text, "nope": "BODY-MARKER-77e0"}).encode(), 400),
        ("GET", "/no/such/address-7f3a", good, None, 404),
        ("PUT", "/api/health", good, b"", 405),
        ("POST", f"/api/pieces/{pid}/items", {**good, **JSON_HEADERS},
         json.dumps({"id": "logsword", "drawing": drawing_text, "placement": "behind"}).encode(), 200),
        ("PATCH", item % pid, {**good, **JSON_HEADERS}, json.dumps({"x": 0.25, "drawing": drawing_text}).encode(), 200),
        ("PATCH", f"/api/pieces/{pid}/items/nosuchitem", {**good, **JSON_HEADERS}, b'{"x": 0.25}', 404),
        ("POST", f"/api/pieces/{pid}/items", {**good, **JSON_HEADERS}, json.dumps({"id": "BODY-MARKER-51aa", "drawing": drawing_text, "nope": 1}).encode(), 400),
        ("DELETE", item % pid, good, None, 200),
        ("DELETE", f"/api/pieces/{pid}", good, None, 204),
    ]
    for method, address, headers, body, status in plan:
        answer = ask(method, address, headers=headers, body=body)
        assert answer.status == status, f"{method} {address}: {answer!r}"
        sent.append((method, address, status))
    child.tell_to_stop()
    assert child.finish(30) == 0, f"the child did not end cleanly:\n{child.stderr}"

    lines = [line.rstrip("\r\n") for line in child.out if not line.startswith(("PORT=", "STOPPED"))]
    everything = child.stdout + child.stderr
    for forbidden in (PASSWORD, wrong, "BODY-MARKER", "nobody may read", sketch_text[:48], drawing_text[:48], drawing_text[-48:]):
        assert forbidden not in everything, f"the log gives away {forbidden!r}"
    assert kit.TRACEBACK not in everything

    def lines_for(method: str, address: str) -> list[str]:
        pattern = re.compile(r"(?<![\w/.:-])" + re.escape(address) + r"(?![\w/.-])")
        return [line for line in lines if pattern.search(line) and re.search(rf"\b{method}\b", line)]

    for method, address in sorted({(method, address) for method, address, _ in sent}):
        statuses = sorted(status for sent_method, sent_address, status in sent if (sent_method, sent_address) == (method, address))
        found = lines_for(method, address)
        assert len(found) == len(statuses), (
            f"expected {len(statuses)} log line(s) for {method} {address}, found {len(found)}:\n" + "\n".join(lines)
        )
        logged = sorted(int(code) for line in found for code in re.findall(r"(?<![\w.:,/-])([1-5]\d\d)(?![\w.:,/-])", line) if int(code) in statuses)
        assert logged == statuses, f"the status code is missing from the log line(s) for {method} {address}: {found}"
        for line in found:
            assert HOST in line, f"the caller's address is missing: {line!r}"
            assert re.search(r"\d{1,2}:\d{2}:\d{2}", line), f"the time is missing: {line!r}"


# ==========================================================================
# main - the ``serve`` command
# ==========================================================================
def local_args(lab, *more) -> list[str]:
    return ["--host", HOST, "--port", "0", "--data", str(lab.data), "--blender", "off", *more]


BAD_COMMAND_LINES = [
    ["--no-such-option"],
    ["--port"],
    ["--port", "notanumber"],
    ["--port", "70000"],
    ["--port", "-1"],
    ["--workers", "0"],
    ["--workers", "9"],
    ["--workers", "many"],
    ["--keep", "0"],
    ["--keep", "some"],
    ["--max-upload-mb", "lots"],
    ["--max-upload-mb", "0"],
    ["--max-upload-mb", "100000"],
    ["--model", "file"],
    ["--model", "gpt"],
    ["--model", "ollama"],
    ["--model", "ollama", "--model-name", "m", "--model-url", "ftp://127.0.0.1/x"],
    ["--blender", "maybe"],
    ["--questions", "sometimes"],
    ["--questions"],
    ["--token-env", "not a name"],
    ["--host", "bad host"],
    ["unexpected-word"],
]


def test_main_returns_0_for_help_2_for_an_unusable_command_line_and_1_when_it_cannot_start(lab, kit):
    taken = lab.listener().getsockname()[1]
    blocker = lab.root / "s2pdata_is_a_file"
    blocker.write_text("not a folder", encoding="utf-8")
    cases = [["--help"]]
    cases += [local_args(lab, *bad) for bad in BAD_COMMAND_LINES]
    cases += [["--host", HOST, "--port", str(taken), "--data", str(lab.data), "--blender", "off"]]
    cases += [["--host", HOST, "--port", "0", "--data", str(blocker), "--blender", "off"]]
    results = lab.run_main_batch(cases, timeout=60.0)
    for result in results:
        assert result["escaped"] is None, f"main({result['argv']}) raised {result['escaped']} - it must return a number"
        assert kit.TRACEBACK not in result["out"] + result["err"], f"main({result['argv']}) printed a traceback"

    helped = results[0]
    assert helped["code"] == 0, f"--help must return 0, got {helped['code']!r}"
    for option in ALL_OPTIONS:
        assert option in helped["out"], f"--help does not mention {option}"

    for bad, result in zip(BAD_COMMAND_LINES, results[1:]):
        assert result["code"] == 2, f"main(... {bad}) must return 2, got {result['code']!r}; stderr: {result['err'][-300:]!r}"

    in_use, no_folder = results[-2], results[-1]
    for result in (in_use, no_folder):
        assert result["code"] == 1, f"main({result['argv']}) must return 1, got {result['code']!r}; stderr: {result['err'][-300:]!r}"
        explained = [line for line in result["err"].splitlines() if line.strip()]
        assert len(explained) == 1, f"a ONE-line explanation is due on standard error, got: {explained}"
    message = in_use["err"].lower()
    assert "--port" in message, f"for a port in use the message must suggest --port: {in_use['err']!r}"
    assert any(word in message for word in ("in use", "already", "taken", "busy", "occupied", "used by")), (
        f"for a port in use the message must say so: {in_use['err']!r}"
    )
    assert blocker.read_text(encoding="utf-8") == "not a folder"


def test_main_serves_until_interrupted_and_then_stops_cleanly(lab, kit):
    child = lab.child(
        kit.MAIN_DRIVER,
        local_args(lab, "--workers", "2", "--keep", "5", "--max-upload-mb", "1", "--allow-browser", "--model", "ollama",
                   "--model-name", "qwen-test:2b", "--model-url", "http://127.0.0.1:9", "--no-image", "--think",
                   "--questions", "basic", "--token-env", "S2P_MAIN_TEST_PW"),
        S2P_MAIN_TEST_PW=PASSWORD,
    )
    port = int(child.wait_line(r"http://(?:127\.0\.0\.1|localhost):(\d{4,5})\b", timeout=60).group(1))
    assert port != 0
    good = {"Authorization": f"Bearer {PASSWORD}"}
    health = kit.http_call(port, "GET", "/api/health")
    assert health.status == 200
    assert health.header("Access-Control-Allow-Origin") == "*", "--allow-browser had no effect"
    payload = health.json()
    assert (payload["model"], payload["model_name"], payload["auth_required"]) == ("ollama", "qwen-test:2b", True)
    assert kit.http_call(port, "GET", "/api/pieces").status == 401, "--token-env had no effect"
    listing = kit.http_call(port, "GET", "/api/pieces", headers=good)
    assert listing.status == 200 and listing.json() == {"pieces": []}
    too_big = kit.request_bytes("POST", "/api/pieces", port, {**good, **JSON_HEADERS, "Content-Length": str(1024 * 1024 + 1)})
    answer = kit.parse_answer(kit.raw_exchange(port, too_big, timeout=6.0, half_close=False))
    assert answer is not None and answer.status == 413, "--max-upload-mb had no effect"
    assert lab.data.is_dir(), "--data had no effect"

    child.tell_to_stop()  # the child interrupts itself, exactly as Ctrl+C would
    code = child.finish(40)
    printed = child.stdout + child.stderr
    assert "ESCAPED" not in child.stdout, f"main let the interruption escape:\n{printed}"
    assert code == 0 and "EXIT 0" in child.stdout, f"after Ctrl+C main must return 0 (exit code {code}):\n{printed}"
    assert kit.TRACEBACK not in printed
    assert PASSWORD not in printed, "the password was printed"
    kit.until(lambda: kit.can_bind(port), 5, what="the port to be free after the server stopped")
    lowered = child.stdout.lower()
    assert f":{port}" in child.stdout
    assert "password" in lowered, "start-up must say whether a password is required"
    assert "ollama" in lowered, "start-up must say which model the server uses"


@pytest.mark.skipif(
    bool(os.environ.get("S2P_SKIP_OPEN_HOST_TEST")),
    reason="S2P_SKIP_OPEN_HOST_TEST is set: not opening a listener on 0.0.0.0, not even for a moment",
)
def test_main_warns_when_open_to_the_network_without_a_password(lab, kit):
    # The server is asked to listen on every network (0.0.0.0) for about a second,
    # on a port the system picks, in a child process that is always ended (and
    # that ends itself if this test goes away).  The test itself only ever
    # talks to 127.0.0.1.
    child = lab.child(kit.MAIN_DRIVER, ["--host", "0.0.0.0", "--port", "0", "--data", str(lab.data), "--blender", "off"], S2P_TEST_GRACE_S="8")
    try:
        port = int(child.wait_line(r"http://(?:127\.0\.0\.1|localhost):(\d{4,5})\b", timeout=60).group(1))
        health = kit.http_call(port, "GET", "/api/health")
        assert health.status == 200 and health.json()["auth_required"] is False
        time.sleep(0.3)  # let the rest of the start-up lines arrive
    finally:
        child.tell_to_stop()
        code = child.finish(40)
    printed = child.stdout + child.stderr
    assert code == 0, f"exit code {code}:\n{printed}"
    lowered = printed.lower()
    assert "warning" in lowered, f"open to the network without a password: a clear warning is due\n{printed}"
    assert "password" in lowered
    assert DEFAULT_TOKEN_ENV in printed, f"the warning must say how to set a password ({DEFAULT_TOKEN_ENV})\n{printed}"
    assert kit.TRACEBACK not in printed
    kit.until(lambda: kit.can_bind(port), 5, what="the port to be free after the server stopped")


# ==========================================================================
# ==========================================================================
#   Contract revision 3: a piece can wear items  (S19 - S23)
# ==========================================================================
# ==========================================================================
def items_of(doc: dict) -> tuple[Item, ...]:
    return tuple(Item.model_validate(entry) for entry in doc.get("items", []))


def kind_of(answer) -> str:
    """The error kind of an answer that must be an error document (never a
    piece document - S21, S23)."""
    payload = answer.json()
    assert set(payload) == {"error"}, f"expected an error document and nothing else, got {answer!r}"
    return ErrorDocument.model_validate(payload).error.kind


def revision_dirs(srv, pid: str) -> set[str]:
    folder = srv.data / pid
    if not folder.is_dir():
        return set()
    return {entry.name for entry in folder.iterdir() if entry.is_dir() and re.fullmatch(r"r\d+", entry.name)}


def kept_in(lab, upload: bytes) -> list[str]:
    """Every file below the test's folder (the server's data folder and the
    temporary folder included) that holds an uploaded picture."""
    mark, found = upload[:64], []
    for path in files_in(lab.root):
        try:
            if mark in path.read_bytes():
                found.append(path.relative_to(lab.root).as_posix())
        except OSError:
            continue  # it went away while we looked
    return found


def assert_kept_nowhere(lab, upload: bytes, why: str) -> None:
    deadline = time.monotonic() + 3.0
    while kept_in(lab, upload) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert kept_in(lab, upload) == [], f"{why}, but the server still keeps it"


def snapshot(srv, pid: str) -> dict:
    """Everything that makes up a piece - what the server says about it, what
    it hands out and what it keeps - for "exactly as it was" comparisons."""
    doc = srv.doc(pid)
    folder = srv.data / pid
    recipe = folder / BASE_RECIPE_FILE
    return {
        "the document": PieceDocument.model_validate(doc),
        "the document in the list": PieceDocument.model_validate(next(entry for entry in srv.listing() if entry["id"] == pid)),
        "piece.json": PieceDocument.model_validate_json((folder / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8")),
        "the bytes handed out": srv.served(doc) if doc["status"] == "done" else None,
        "the kept drawings": srv.drawings(pid),
        "the revision folders": revision_dirs(srv, pid),
        "the files of the revision": {path.name: path.read_bytes() for path in files_in(srv.files_dir(doc))},
        "base_recipe.json": recipe.read_bytes() if recipe.is_file() else None,
    }


def assert_as_before(srv, pid: str, before: dict, why: str) -> None:
    deadline = time.monotonic() + 10.0
    while True:
        now = snapshot(srv, pid)
        differing = [key for key in before if before[key] != now[key]]
        if not differing or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    assert not differing, f"{why}: the piece is not exactly as it was - different now: {differing}"


def in_background(call):
    """Run one request on a thread of its own; ``finish`` gives its answer."""
    box: dict = {}

    def run() -> None:
        try:
            box["answer"] = call()
        except BaseException as problem:  # noqa: BLE001 - handed to the test below
            box["problem"] = problem

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def finish(timeout: float = 30.0):
        thread.join(timeout)
        assert not thread.is_alive(), "the request did not come back"
        if "problem" in box:
            raise box["problem"]
        return box["answer"]

    return finish


@pytest.fixture
def dressed(lab, kit):
    """A server with one finished piece that wears two items (revision 2).
    ``srv.state`` lets a test make the next builds fail or wait."""
    state = {"error": None, "gate": None}

    def error(request):
        problem = state["error"]
        return problem(request) if callable(problem) else problem

    build = lab.builder(error=error, gate=lambda request: state["gate"])
    srv = lab.serve(build, workers=2)
    upload = kit.drawing("the knight himself", 400)
    doc = srv.make(name="knight", description="a knight in blue", sketch=upload, height_mm=44.0)
    srv.wear(doc["id"], "sword", kit.drawing("sword"), placement="beside", x=0.9, y=0.4)
    doc = srv.wear(doc["id"], "shield", kit.drawing("shield"), thickness="round")
    build.wait_started(3)
    srv.pid, srv.now, srv.state, srv.upload = doc["id"], doc, state, upload
    srv.kept = {"base": upload, "item-sword": kit.drawing("sword"), "item-shield": kit.drawing("shield")}
    return srv


# --------------------------------------------------------------------------
# S19  the three requests
# --------------------------------------------------------------------------
def test_S19_S21_post_puts_an_item_on_and_answers_200_with_the_new_document(lab, spec, kit):
    srv = lab.serve()
    older = srv.make(name="knight", description="a knight")
    newer = srv.make(name="bystander")
    answer = srv.add_item(older["id"], "sword", kit.drawing("sword"), placement="beside", x=0.9, y=0.4, scale=0.5,
                          rotate_deg=-30, flip=True, thickness="flat", hidden=False)
    assert answer.status == 200, repr(answer)
    assert answer.content_type == "application/json"
    doc = answer.json()
    assert spec.problems(doc, "PieceDocument") == []
    document = PieceDocument.model_validate(doc)
    assert document.status is PieceStatus.DONE and document.error is None
    assert document.revision == 1, "the first change makes revision 1"
    assert document.items == (
        Item(id="sword", placement=Placement.BESIDE, x=0.9, y=0.4, scale=0.5, rotate_deg=-30.0, flip=True, thickness=Thickness.FLAT),
    )
    assert (document.id, document.name, document.created) == (older["id"], "knight", older["created"]), "it is still the same piece"
    # S21: ... and the files, recipe, stats, warnings and timings of the NEW build
    assert srv.build.count == 3, "build must be called exactly once for the change"
    report = srv.build.last().report
    assert document.recipe == report.recipe and document.recipe != PieceDocument.model_validate(older).recipe
    # (S21 names files, recipe, stats, warnings and timings - not recipe_origin: where the piece's recipe first
    # came from, or where the rebuild took it from, are both fair answers; anything else is not)
    assert document.recipe_origin in (report.recipe_origin, PieceDocument.model_validate(older).recipe_origin)
    assert document.stats == report.stats and document.warnings == report.warnings and document.timings_s == report.timings_s
    assert document.files == {
        key: f"/api/pieces/{document.id}/files/{Path(path).name}" for key, path in report.files.items() if key not in HIDDEN_FILE_KEYS
    }
    assert document.bundle == f"/api/pieces/{document.id}/bundle.zip"
    # the same is said everywhere from now on, and piece.json was rewritten
    assert same(srv.doc(document.id), doc)
    assert same(srv.listing(), [newer, doc]), "the list still has the newest PIECE first; a change does not make a piece newer"
    saved = PieceDocument.model_validate_json((srv.data / document.id / PIECE_DOCUMENT_FILE).read_text(encoding="utf-8"))
    assert saved == document, "piece.json must be rewritten"
    # the files (same addresses) now have the new content
    written = srv.build.last().written
    for key, address in doc["files"].items():
        assert srv.get(address).body == written[address.rsplit("/", 1)[1]], f"files[{key!r}] is not what the rebuild wrote"
    assert srv.get(doc["files"]["glb"]).body != srv.build.calls[0].written["knight.glb"]
    assert same(srv.doc(newer["id"]), newer), "another piece is not touched"


def test_S19_an_item_sent_with_only_an_id_and_a_drawing_gets_the_documented_defaults(lab):
    srv = lab.serve()
    doc = srv.wear(srv.make()["id"], "hat")
    assert items_of(doc) == (Item(id="hat"),)
    item = items_of(doc)[0]
    assert (item.placement, item.x, item.y, item.scale, item.rotate_deg, item.flip, item.thickness, item.hidden) == (
        Placement.FRONT, 0.5, 0.5, 1.0, 0.0, False, None, False,
    )
    assert srv.build.last().request.outfit == Outfit(revision=1, items=(Item(id="hat"),))


def test_S19_items_stay_in_the_order_they_were_put_on(lab, kit):
    srv = lab.serve()
    pid = srv.make(name="collector")["id"]
    names = ["zebra", "apple", "Mango", "0first", "apple2"]
    for count, name in enumerate(names, start=1):
        doc = srv.wear(pid, name, kit.drawing(name))
        assert [item.id for item in items_of(doc)] == names[:count], "a new item goes to the END (on top of the earlier ones)"
        assert doc["revision"] == count
        assert srv.build.last().request.outfit == Outfit(revision=count, items=items_of(doc))
    assert [item["id"] for item in srv.doc(pid)["items"]] == names


CHANGES = [
    ("placement", "behind"), ("placement", "painted"), ("placement", "erase"), ("placement", "front"),
    ("x", -1), ("x", 2), ("x", 0.125), ("y", -1.0), ("y", 2.0), ("y", 0.875),
    ("scale", 0.05), ("scale", 4), ("scale", 1.75), ("rotate_deg", -360), ("rotate_deg", 360), ("rotate_deg", 12.5),
    ("flip", True), ("thickness", "flat"), ("thickness", "thin"), ("thickness", "normal"), ("thickness", "round"),
    ("hidden", True),
]


@pytest.mark.parametrize("field, value", CHANGES, ids=lambda item: repr(item)[:16])
def test_S19_patch_changes_just_the_field_that_was_given(dressed, field, value):
    srv = dressed
    before = items_of(srv.now)
    answer = srv.change_item(srv.pid, "sword", **{field: value})
    assert answer.status == 200, repr(answer)
    doc = answer.json()
    changed = Item.model_validate({**before[0].model_dump(mode="json"), field: value})
    assert items_of(doc) == (changed, before[1]), "only that field of that item may change; the order stays"
    assert doc["revision"] == 3, "every change adds one to the revision"
    assert srv.build.count == 4, "one change, one rebuild"
    assert srv.build.last().request.outfit == Outfit(revision=3, items=(changed, before[1]))
    assert same(srv.doc(srv.pid), doc)


def test_S19_patch_with_several_fields_changes_them_all_and_null_means_leave_it(dressed):
    srv = dressed
    sword, shield = items_of(srv.now)
    assert shield.thickness is Thickness.ROUND
    answer = srv.change_item(srv.pid, "shield", placement="behind", x=0.25, rotate_deg=90, hidden=True, thickness=None, scale=None, flip=None)
    assert answer.status == 200, repr(answer)
    changed = shield.model_copy(update={"placement": Placement.BEHIND, "x": 0.25, "rotate_deg": 90.0, "hidden": True})
    assert changed.thickness is Thickness.ROUND and changed.scale == 1.0
    assert items_of(answer.json()) == (sword, changed), "a field that is null stays as it is"
    assert answer.json()["revision"] == 3


def test_S19_patch_with_the_values_the_item_already_has_still_counts_as_a_change(dressed):
    srv = dressed
    answer = srv.change_item(srv.pid, "sword", placement="beside", x=0.9)
    assert answer.status == 200, repr(answer)
    assert items_of(answer.json()) == items_of(srv.now)
    assert answer.json()["revision"] == 3, "the revision goes up also when the new values equal the old ones"
    assert srv.build.count == 4 and Path(srv.build.last().request.out_dir).name == "r3"


def test_S19_patch_with_only_a_drawing_replaces_the_picture_and_the_revision_goes_up_by_one(dressed, lab, kit):
    srv = dressed
    newer = kit.drawing("a better sword", 900)
    answer = srv.change_item(srv.pid, "sword", newer)
    assert answer.status == 200, repr(answer)
    doc = answer.json()
    assert items_of(doc) == items_of(srv.now), "a new drawing changes nothing about how the item is worn"
    assert doc["revision"] == 3, "when only a drawing is given the revision still goes up by one"
    seen = srv.build.last()
    assert srv.build.count == 4 and seen.problem is None
    assert seen.item_bytes == {"sword": newer, "shield": kit.drawing("shield")}, "the rebuild must use the new picture"
    assert srv.drawings(srv.pid) == {**srv.kept, "item-sword": newer}, "the new drawing replaces the kept one"
    assert_kept_nowhere(lab, kit.drawing("sword"), "S12: the drawing was replaced")


def test_S19_patch_with_a_drawing_and_fields_does_both_in_one_change(dressed, kit):
    srv = dressed
    newer = kit.drawing("a rounder shield")
    answer = srv.change_item(srv.pid, "shield", newer, flip=True, y=0.75)
    assert answer.status == 200, repr(answer)
    sword, shield = items_of(srv.now)
    assert items_of(answer.json()) == (sword, shield.model_copy(update={"flip": True, "y": 0.75}))
    assert answer.json()["revision"] == 3 and srv.build.count == 4, "one request is one change and one rebuild"
    assert srv.build.last().item_bytes == {"sword": kit.drawing("sword"), "shield": newer}
    assert srv.drawings(srv.pid) == {**srv.kept, "item-shield": newer}


def test_S19_delete_takes_an_item_off(dressed, lab, kit):
    srv = dressed
    sword, shield = items_of(srv.now)
    answer = srv.remove_item(srv.pid, "sword")
    assert answer.status == 200, repr(answer)
    assert answer.content_type == "application/json"
    doc = answer.json()
    assert items_of(doc) == (shield,) and doc["revision"] == 3
    seen = srv.build.last()
    assert srv.build.count == 4
    assert seen.request.outfit == Outfit(revision=3, items=(shield,))
    assert seen.item_bytes == {"shield": kit.drawing("shield")}, "the rebuild is given the pictures of the items that are left"
    assert same(srv.doc(srv.pid), doc)
    kit.until(lambda: srv.drawings(srv.pid) == {"base": srv.upload, "item-shield": kit.drawing("shield")}, 10,
              what="the drawing of the item that was taken off to be removed (S12)")
    assert_kept_nowhere(lab, kit.drawing("sword"), "S12: the item was taken off")


def test_S19_taking_the_last_item_off_leaves_an_empty_outfit_and_the_revision_keeps_counting(dressed, kit):
    srv = dressed
    assert srv.remove_item(srv.pid, "shield").status == 200
    answer = srv.remove_item(srv.pid, "sword")
    assert answer.status == 200, repr(answer)
    doc = answer.json()
    assert doc["items"] == [] and doc["revision"] == 4, "the revision counts changes; it never goes back"
    request = srv.build.last().request
    assert request.outfit == Outfit(revision=4) and request.item_pictures == {}
    assert Path(request.out_dir).name == "r4"
    kit.until(lambda: srv.drawings(srv.pid) == {"base": srv.upload}, 10, what="only the piece's own drawing to be left")
    assert set(doc["files"]) == set(srv.build.calls[0].report.files) - set(HIDDEN_FILE_KEYS), "the files are again those of a piece without items"
    assert srv.remove_item(srv.pid, "sword").status == 404, "it is gone"


def test_S19_an_item_id_can_be_used_again_once_the_item_was_taken_off(dressed, kit):
    srv = dressed
    assert srv.remove_item(srv.pid, "sword").status == 200
    again = kit.drawing("the sword, found again")
    doc = srv.wear(srv.pid, "sword", again, placement="behind")
    assert [item.id for item in items_of(doc)] == ["shield", "sword"], "put on again, it goes to the end"
    assert doc["revision"] == 4
    assert srv.build.last().item_bytes == {"shield": kit.drawing("shield"), "sword": again}
    assert srv.drawings(srv.pid) == {"base": srv.upload, "item-shield": kit.drawing("shield"), "item-sword": again}


@pytest.mark.parametrize("placement", list(Placement), ids=lambda placement: placement.value)
def test_S19_every_way_of_wearing_an_item_is_accepted(lab, placement):
    srv = lab.serve(lab.builder(light=True))
    pid = srv.make()["id"]
    choices = [None, *[thickness.value for thickness in Thickness]]
    for index, thickness in enumerate(choices):
        doc = srv.wear(pid, f"item{index}", placement=placement.value, thickness=thickness)
        assert items_of(doc)[-1] == Item(id=f"item{index}", placement=placement, thickness=thickness)
    assert doc["revision"] == len(choices)


ITEM_EDGES = [
    {"x": -1, "y": -1}, {"x": 2, "y": 2}, {"scale": 0.05}, {"scale": 4}, {"rotate_deg": -360}, {"rotate_deg": 360},
    {"flip": True, "hidden": True}, {"thickness": None}, {"placement": "erase", "hidden": True},
]


@pytest.mark.parametrize("fields", ITEM_EDGES, ids=lambda fields: repr(fields)[:26])
def test_S19_values_on_the_edge_of_what_is_allowed_are_accepted(lab, fields):
    srv = lab.serve(lab.builder(light=True))
    doc = srv.wear(srv.make()["id"], "edge", **fields)
    assert items_of(doc) == (Item(id="edge", **fields),)
    assert srv.change_item(doc["id"], "edge", **{key: value for key, value in fields.items() if value is not None} or {"x": 0.5}).status == 200


@pytest.mark.parametrize("item_id", ["a", "0", "Z9", "a-b_C", "x" * MAX_ITEM_ID_CHARS, "base", "item-base", "drawings", "piece", "r1", "9" * 40])
def test_S19_S12_any_valid_item_id_is_kept_as_drawings_item_id_and_touches_nothing_else(lab, kit, item_id):
    upload = kit.drawing("the piece itself")
    srv = lab.serve()
    doc = srv.make(name="carrier", sketch=upload)
    picture = kit.drawing("worn as " + item_id[:20])
    worn = srv.wear(doc["id"], item_id, picture)
    assert items_of(worn) == (Item(id=item_id),)
    assert srv.drawings(doc["id"]) == {"base": upload, f"item-{item_id}": picture}, (
        "an item's drawing is kept as drawings/item-<item id>; the piece's own drawing is not touched"
    )
    seen = srv.build.last()
    assert seen.sketch_bytes == upload and seen.item_bytes == {item_id: picture}
    assert srv.change_item(doc["id"], item_id, hidden=True).status == 200
    assert srv.remove_item(doc["id"], item_id).status == 200
    kit.until(lambda: srv.drawings(doc["id"]) == {"base": upload}, 10, what="the item's drawing to be removed again")
    assert srv.get(worn["files"]["glb"]).status == 200


def test_S19_S20_two_items_whose_ids_differ_only_in_letter_case_never_get_each_others_picture(lab, kit):
    # "sword" and "Sword" are two different item ids (contracts/items.py).  On
    # a computer whose file names ignore letter case, drawings/item-sword and
    # drawings/item-Sword are ONE file - the contract does not say what the
    # server does then.  Whatever it does, a player's picture must not silently
    # turn into another player's: either both items keep their own picture, or
    # the second one is refused and nothing changes.
    srv = lab.serve()
    pid = srv.make(name="twins")["id"]
    lower, upper = kit.drawing("lower-case sword"), kit.drawing("upper-case Sword")
    first = srv.wear(pid, "sword", lower)
    before = snapshot(srv, pid)
    answer = srv.add_item(pid, "Sword", upper)
    if answer.status == 200:
        assert [item.id for item in items_of(answer.json())] == ["sword", "Sword"]
        assert srv.build.last().item_bytes == {"sword": lower, "Sword": upper}, "each item must be built from its own picture"
        final = srv.change_item(pid, "sword", x=0.1)
        assert final.status == 200 and srv.build.last().item_bytes == {"sword": lower, "Sword": upper}
    else:
        assert answer.status in (400, 409), repr(answer)
        assert_as_before(srv, pid, before, "the second item was refused")
        assert same(srv.doc(pid), first)


# --------------------------------------------------------------------------
# S20  the rebuild
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode", list(BlenderMode), ids=lambda mode: mode.value)
def test_S20_the_rebuild_request_field_by_field(lab, kit, mode):
    blender_path = lab.root / "no" / "such" / "blender.exe"
    upload = b"BASE-UPLOAD-" + bytes(range(256)) * 12 + b"\x00\xff\r\n\x1a-END"
    sword = b"ITEM-UPLOAD-" + bytes(range(255, -1, -1)) * 9 + b"\r\n\x00-END"
    srv = lab.serve(model=OLLAMA, blender=mode, blender_path=blender_path)
    made_doc = srv.make(**FULL_REQUEST, sketch=upload)
    made = srv.build.last()
    assert made.request.model == OLLAMA
    folder = (srv.data / made_doc["id"]).resolve()

    doc = srv.wear(made_doc["id"], "sword", sword, placement="behind", scale=0.4)
    assert srv.build.count == 2, "build must be called exactly once per change"
    seen = srv.build.last()
    request = seen.request
    assert isinstance(request, BuildRequest) and seen.problem is None
    # the piece's own drawing, as it was kept
    assert Path(os.path.abspath(request.sketch)).resolve() == folder / DRAWINGS_DIR / "base"
    assert seen.sketch_bytes == upload
    # a new folder, named after the new revision
    assert Path(os.path.abspath(request.out_dir)).resolve() == folder / "r1"
    assert seen.out_dir_existed is False, "the rebuild must be given a folder that did not exist before"
    # everything the piece was asked for in the first place
    assert request.description == FULL_REQUEST["description"] == made.request.description
    assert request.name == "dragon_7-b"
    assert request.height_mm == 62.5 and request.mesh_step == 3
    assert request.formats == (ExportFormat.OBJ, ExportFormat.GLB)
    assert request.sprite_frames == 8
    assert request.sketch_options == made.request.sketch_options and request.sketch_options.work_size == 96
    # changing an item never asks a model
    assert request.model.kind is BackendKind.NONE, "a rebuild uses the no-model default, whatever model the server has"
    # the piece's own recipe, from the first build
    assert Path(os.path.abspath(request.recipe_file)).resolve() == folder / BASE_RECIPE_FILE
    assert Recipe.model_validate_json(seen.recipe_text) == made.report.recipe
    # what the piece wears now, and the kept pictures
    assert request.outfit == Outfit(revision=1, items=(Item(id="sword", placement=Placement.BEHIND, scale=0.4),))
    assert {key: Path(os.path.abspath(path)).resolve() for key, path in request.item_pictures.items()} == {
        "sword": folder / DRAWINGS_DIR / "item-sword",
    }
    assert seen.item_bytes == {"sword": sword}, "the item's picture must hold exactly the bytes that were sent"
    # the server's own Blender settings
    assert request.blender is mode and request.blender_path == blender_path
    assert doc["revision"] == 1


def test_S20_every_later_rebuild_gets_a_new_folder_and_always_the_pieces_own_recipe(lab, kit):
    srv = lab.serve()
    doc = srv.make(name="knight", description="a knight")
    folder = (srv.data / doc["id"]).resolve()
    base_recipe = srv.build.last().report.recipe
    steps = [
        lambda: srv.add_item(doc["id"], "sword", kit.drawing("sword")),
        lambda: srv.add_item(doc["id"], "cape", kit.drawing("cape"), placement="behind", hidden=True),
        lambda: srv.change_item(doc["id"], "sword", x=0.2),
        lambda: srv.change_item(doc["id"], "cape", kit.drawing("a longer cape")),
        lambda: srv.remove_item(doc["id"], "sword"),
        lambda: srv.remove_item(doc["id"], "cape"),
        lambda: srv.add_item(doc["id"], "crown", kit.drawing("crown")),
    ]
    for revision, step in enumerate(steps, start=1):
        answer = step()
        assert answer.status == 200, f"change {revision}: {answer!r}"
        assert answer.json()["revision"] == revision
        assert srv.build.count == 1 + revision, "exactly one rebuild per change"
        seen = srv.build.last()
        assert seen.problem is None
        assert Path(os.path.abspath(seen.request.out_dir)).resolve() == folder / f"r{revision}"
        assert seen.out_dir_existed is False, f"r{revision} must not exist before the rebuild"
        assert Path(os.path.abspath(seen.request.recipe_file)).resolve() == folder / BASE_RECIPE_FILE
        assert Recipe.model_validate_json(seen.recipe_text) == base_recipe, (
            "base_recipe.json must stay the piece's OWN recipe - not the recipe of the piece with its items on"
        )
        assert seen.request.outfit == Outfit(revision=revision, items=items_of(answer.json()))
        assert set(seen.item_bytes) == {item.id for item in items_of(answer.json())}, "one picture per item, hidden ones included"
        assert seen.request.model.kind is BackendKind.NONE and seen.request.description == "a knight"
    kit.until(lambda: revision_dirs(srv, doc["id"]) == {"r7"}, 10, what="the folders of the earlier revisions to be removed (S22)")


def test_S20_a_piece_made_with_nothing_but_a_sketch_is_rebuilt_with_the_same_defaults(lab):
    srv = lab.serve()
    pid = srv.make()["id"]
    made = srv.build.last().request
    srv.wear(pid, "hat")
    request = srv.build.last().request
    defaults = BuildRequest(sketch=request.sketch, out_dir=request.out_dir)
    assert (request.description, request.name, request.height_mm, request.mesh_step) == ("", "piece", None, None)
    assert request.formats == defaults.formats == made.formats
    assert request.sprite_frames == defaults.sprite_frames == made.sprite_frames
    assert request.sketch_options == SketchOptions() == made.sketch_options
    assert request.blender is BlenderMode.OFF and request.blender_path is None


def test_S20_zero_sprites_and_no_formats_are_remembered_for_the_rebuild(lab):
    srv = lab.serve()
    pid = srv.make(sprites=0, formats=[], work_size=64, mesh_step=5)["id"]
    srv.wear(pid, "hat")
    request = srv.build.last().request
    assert request.sprite_frames == 0 and request.formats == (), "those of the request that made the piece - not the defaults"
    assert request.sketch_options.work_size == 64 and request.mesh_step == 5


def test_S20_a_piece_made_from_a_sent_recipe_is_rebuilt_from_that_recipe(lab, kit):
    recipe = Recipe(subject="blue knight", style=Style.PAWN, base=BaseShape.SQUARE, tuning=Tuning(height_mm=55.0, mesh_step=4))
    srv = lab.serve(model=OLLAMA)
    doc = srv.make(name="knight", recipe=recipe.model_dump(mode="json"))
    assert srv.build.last().recipe_path != srv.data / doc["id"] / BASE_RECIPE_FILE
    srv.wear(doc["id"], "sword")
    seen = srv.build.last()
    assert Path(os.path.abspath(seen.request.recipe_file)).resolve() == (srv.data / doc["id"] / BASE_RECIPE_FILE).resolve()
    assert Recipe.model_validate_json(seen.recipe_text) == recipe
    assert seen.request.model.kind is BackendKind.NONE
    kit.until(lambda: files_in(lab.tmp) == [], 10, what="the temporary folder to be empty")
    assert (srv.data / doc["id"] / BASE_RECIPE_FILE).is_file(), "base_recipe.json is kept, it is not a temporary file"


def test_S20_every_item_picture_holds_exactly_the_bytes_sent_for_that_item(lab, kit):
    pictures = {
        "all-bytes": bytes(range(256)) * 20,
        "tiny": b"x",
        "zeros": b"\x00" * 5000,
        "line-ends": b"\r\n\n\r\x1a\x00" * 300 + b"\r\n",
        "text": "gr\u00fcner Drache \u7dd1".encode("utf-8") * 50,
        "big": kit.fake_bytes("a big item drawing", 200_000),
    }
    srv = lab.serve()
    doc = srv.make(name="carrier")
    folder = (srv.data / doc["id"]).resolve()
    for count, (item_id, picture) in enumerate(pictures.items(), start=1):
        answer = srv.add_item(doc["id"], item_id, picture, hidden=count % 2 == 0)
        assert answer.status == 200, repr(answer)
        seen = srv.build.last()
        assert seen.problem is None
        assert seen.item_bytes == dict(list(pictures.items())[:count]), "every item - hidden ones included - comes with its own picture"
        assert {key: path.resolve() for key, path in seen.item_paths.items()} == {
            key: folder / DRAWINGS_DIR / f"item-{key}" for key in list(pictures)[:count]
        }
    assert srv.drawings(doc["id"]) == {"base": kit.SKETCH, **{f"item-{key}": value for key, value in pictures.items()}}
    pictures["tiny"] = bytes(range(255, -1, -1)) * 3
    assert srv.change_item(doc["id"], "tiny", pictures["tiny"]).status == 200
    assert srv.build.last().item_bytes == pictures
    assert srv.remove_item(doc["id"], "zeros").status == 200
    del pictures["zeros"]
    assert srv.build.last().item_bytes == pictures


def test_S20_S11_a_rebuild_takes_its_turn_in_the_same_queue_as_new_pieces(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.name.startswith("slow") else None)
    srv = lab.serve(build, workers=1, max_queue=5)
    done = srv.make(name="knight")
    build.wait_started()
    slow = srv.post({"wait": False, "name": "slow1"}).json()["id"]
    build.wait_started()  # the only worker is busy now
    queued = srv.post({"wait": False, "name": "slow2"}).json()["id"]
    finish = in_background(lambda: srv.add_item(done["id"], "sword", kit.drawing("sword")))
    time.sleep(0.5)  # a rebuild that jumped the queue would have started by now
    assert build.count == 2, "the rebuild must wait for a free worker like everything else"
    assert same(srv.doc(done["id"]), done), "while it waits the piece is as before (S22)"
    assert srv.get(done["files"]["glb"]).status == 200
    gate.set()
    answer = finish()
    assert answer.status == 200 and answer.json()["revision"] == 1
    for pid in (slow, queued):
        assert srv.wait_for(pid)["status"] == "done"
    order = [(seen.request.name, seen.outfit.revision) for seen in build.calls]
    assert order == [("knight", 0), ("slow1", 0), ("slow2", 0), ("knight", 1)], "waiting work must be done in the order it came"
    assert build.max_active == 1, "with one worker only one build - new piece or rebuild - may run at a time"


def test_S20_S11_rebuilds_and_new_pieces_together_never_use_more_than_the_workers(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.outfit.items or request.name.startswith("slow") else None, light=True)
    srv = lab.serve(build, workers=2, max_queue=20)
    pieces = [srv.make(name=f"p{index}")["id"] for index in range(4)]
    build.wait_started(4)
    finishers = [in_background(lambda pid=pid: srv.add_item(pid, "sword", kit.drawing("sword of " + pid))) for pid in pieces]
    extra = [srv.post({"wait": False, "name": f"slow{index}"}).json()["id"] for index in range(2)]
    build.wait_started(2)
    time.sleep(0.4)  # a third build would have started by now if the limit were not kept
    assert build.count == 4 + 2 and build.max_active == 2
    gate.set()
    for finish in finishers:
        answer = finish()
        assert answer.status == 200 and answer.json()["revision"] == 1, repr(answer)
    for pid in extra:
        assert srv.wait_for(pid)["status"] == "done"
    assert build.count == 4 + 4 + 2 and build.max_active == 2


# --------------------------------------------------------------------------
# S21  the answer to a change; a change that fails
# --------------------------------------------------------------------------
FAILING_CHANGES = {
    "add": lambda srv, kit: srv.add_item(srv.pid, "helmet", kit.drawing("a helmet that fails")),
    "add-hidden": lambda srv, kit: srv.add_item(srv.pid, "helmet", kit.drawing("a helmet that fails"), hidden=True, placement="erase"),
    "change-fields": lambda srv, kit: srv.change_item(srv.pid, "sword", x=0.1, placement="painted"),
    "change-drawing": lambda srv, kit: srv.change_item(srv.pid, "sword", kit.drawing("a sword that fails")),
    "change-both": lambda srv, kit: srv.change_item(srv.pid, "shield", kit.drawing("a shield that fails"), hidden=True),
    "remove": lambda srv, kit: srv.remove_item(srv.pid, "sword"),
    "remove-last-added": lambda srv, kit: srv.remove_item(srv.pid, "shield"),
}
BUILD_ERRORS = {
    "SketchInputError": (SketchInputError("the item's picture is not a readable picture"), 422),
    "ShapeEmptyError": (ShapeEmptyError("nothing buildable is left"), 422),
    "ExportIOError": (ExportIOError("the disk is full"), 422),
    "PipelineInputError": (PipelineInputError("item_pictures must name exactly the items of the outfit"), 422),
    "RuntimeError": (RuntimeError("kaboom-detail-91c3"), 500),
    "KeyError": (KeyError("kaboom-detail-91c3"), 500),
}
# every kind of change with an error of the project and with an unexpected
# one, and every other error once
FAILURES = [(change, error) for change in FAILING_CHANGES for error in ("SketchInputError", "RuntimeError")]
FAILURES += [("add", "ShapeEmptyError"), ("change-drawing", "ExportIOError"), ("change-fields", "PipelineInputError"), ("remove", "KeyError")]


def failing_late(error):
    """A build that fails the way real ones do: late, when it has already
    written files into its folder."""
    def fail(request):
        out = Path(request.out_dir)
        (out / "deeper").mkdir(parents=True, exist_ok=True)
        (out / "half_a_model.glb").write_bytes(b"glTF - half a model, then the error")
        (out / "report.json").write_text("{}", encoding="utf-8")
        (out / "deeper" / "regions.png").write_bytes(b"\x89PNG half a picture")
        return error

    return fail


@pytest.mark.parametrize("change, raised", FAILURES, ids=lambda item: item)
def test_S21_a_change_that_fails_answers_with_an_error_and_leaves_the_piece_exactly_as_it_was(dressed, lab, kit, change, raised):
    error, status = BUILD_ERRORS[raised]
    kind = raised if status == 422 else "InternalError"
    srv = dressed
    before = snapshot(srv, srv.pid)
    assert before["the kept drawings"] == srv.kept and before["the revision folders"] == {"r2"}
    srv.state["error"] = failing_late(error)
    answer = FAILING_CHANGES[change](srv, kit)
    srv.state["error"] = None
    assert srv.build.count == 4, "the rebuild was tried exactly once"
    assert Path(srv.build.last().request.out_dir).name == "r3"
    assert answer.status == status, repr(answer)
    assert answer.content_type == "application/json"
    assert kind_of(answer) == kind
    message = answer.json()["error"]["message"]
    if status == 422:
        assert message == str(error), "the error's own message must be passed on"
    else:
        assert "kaboom" not in answer.text and message, "an unexpected error is reported in general words, without details"
    # THE PIECE IS EXACTLY AS IT WAS: same revision, items and files; the new
    # folder and a drawing sent with the failed request are removed; an item's
    # previous drawing is still the one kept.
    assert_as_before(srv, srv.pid, before, f"the change answered {status}")
    assert not (srv.data / srv.pid / "r3").exists(), "S21: the folder of the failed attempt - with what the build had written - is removed"
    for label in ("a helmet that fails", "a sword that fails", "a shield that fails"):
        assert_kept_nowhere(lab, kit.drawing(label), "S21: the request it came with failed")
    kit.until(lambda: files_in(lab.tmp) == [], 10, what="the temporary folder to be empty")
    # ... and the piece can be changed as if nothing had happened
    again = srv.add_item(srv.pid, "banner", kit.drawing("banner"))
    assert again.status == 200, repr(again)
    assert again.json()["revision"] == 3, "the failed attempt must not have used up a revision number"
    assert [item.id for item in items_of(again.json())] == ["sword", "shield", "banner"]
    seen = srv.build.last()
    assert seen.out_dir_existed is False, "the folder of the failed attempt must have been removed"
    assert seen.item_bytes == {"sword": kit.drawing("sword"), "shield": kit.drawing("shield"), "banner": kit.drawing("banner")}


def test_S21_S12_server_folders_in_the_error_of_a_failed_change_are_replaced(dressed, kit):
    srv = dressed

    def error(request):
        picture = next(iter(request.item_pictures.values()))
        out = Path(request.out_dir)
        return SketchInputError(
            f"cannot read {picture} or {Path(picture).as_posix()} or {str(request.sketch)!r}; "
            f"nothing written to {out} or {out.as_posix()} or {request.recipe_file}"
        )

    srv.state["error"] = error
    answer = srv.add_item(srv.pid, "helmet", kit.drawing("helmet"))
    assert answer.status == 422 and kind_of(answer) == "SketchInputError"
    message = answer.json()["error"]["message"]
    # (the answer was searched for the server's folders on arrival - see conftest)
    assert "<server>" in message, f"paths in an error message must be replaced by <server>: {message!r}"
    assert message.startswith("cannot read "), "the rest of the message must stay"

    srv.state["error"] = lambda request: RuntimeError(f"{request.out_dir} and {request.sketch} exploded")
    answer = srv.remove_item(srv.pid, "sword")
    assert answer.status == 500 and kind_of(answer) == "InternalError"
    assert "exploded" not in answer.text


@pytest.mark.parametrize("result", [None, "not a report", {"out_dir": "x"}, 42], ids=repr)
def test_S21_a_build_that_returns_something_that_is_no_report_counts_as_an_unexpected_failure(lab, kit, result):
    state = {"nonsense": False}
    good = lab.builder()

    def build(request):
        return result if state["nonsense"] else good(request)

    srv = lab.serve(build)
    pid = srv.make(name="knight")["id"]
    srv.wear(pid, "sword", kit.drawing("sword"))
    before = snapshot(srv, pid)
    state["nonsense"] = True
    answer = srv.add_item(pid, "shield", kit.drawing("a shield that fails"))
    assert answer.status == 500 and kind_of(answer) == "InternalError", repr(answer)
    assert_as_before(srv, pid, before, "the rebuild returned nonsense")
    assert_kept_nowhere(lab, kit.drawing("a shield that fails"), "S21: the request it came with failed")
    state["nonsense"] = False
    assert srv.wear(pid, "shield", kit.drawing("shield"))["revision"] == 2


def test_S21_the_caller_always_waits_for_the_rebuild(dressed, kit):
    # "these requests always wait": the answer is the finished document, never
    # a 202 - also when the body asks for something else (which it cannot:
    # ``wait`` is no field of an item request).
    srv = dressed
    gate = srv.lab.gate()
    srv.state["gate"] = gate
    began = time.monotonic()
    finish = in_background(lambda: srv.add_item(srv.pid, "helmet", kit.drawing("helmet")))
    srv.build.wait_started()
    time.sleep(0.6)
    gate.set()
    answer = finish()
    assert time.monotonic() - began >= 0.6, "the answer came before the rebuild had ended"
    assert answer.status == 200 and answer.json()["revision"] == 3
    assert srv.add_item(srv.pid, "cape", kit.drawing("cape"), wait=False).status == 400, "'wait' is not a field of an item request"


# --------------------------------------------------------------------------
# S22  no gap
# --------------------------------------------------------------------------
@pytest.mark.parametrize("change", ["add", "change-drawing", "remove"])
def test_S22_while_a_change_is_rebuilt_the_piece_answers_exactly_as_before(dressed, lab, kit, change):
    srv = dressed
    before = snapshot(srv, srv.pid)
    old_files = {path.name: path.read_bytes() for path in files_in(srv.files_dir(srv.now))}
    gate = lab.gate()
    srv.state["gate"] = gate
    finish = in_background(lambda: FAILING_CHANGES[change](srv, kit))
    srv.build.wait_started()
    for _ in range(3):
        doc = srv.doc(srv.pid)
        assert doc["status"] == "done" and doc["revision"] == 2, "while the rebuild runs the piece is DONE at its old revision"
        assert PieceDocument.model_validate(doc) == before["the document"]
        assert same(srv.listing(), [doc])
        assert srv.served(doc) == before["the bytes handed out"], "while the rebuild runs the OLD files are handed out"
        assert (srv.data / srv.pid / "r2").is_dir() and {path.name: path.read_bytes() for path in files_in(srv.data / srv.pid / "r2")} == old_files
        time.sleep(0.05)
    health = srv.health()
    assert health["pieces"] == 1
    gate.set()
    answer = finish()
    assert answer.status == 200, repr(answer)
    after = answer.json()
    assert after["revision"] == 3
    served = srv.served(after)
    written = srv.build.last().written
    for key, address in after["files"].items():
        assert served[key] == written[address.rsplit("/", 1)[1]], f"after the change files[{key!r}] must be the new build's"
    assert served["glb"] != before["the bytes handed out"]["glb"]
    kit.until(lambda: revision_dirs(srv, srv.pid) == {"r3"}, 10, what="the previous revision's folder to be removed")


def test_S22_the_document_and_the_files_switch_together(lab, kit):
    build = lab.builder(delay=0.03, light=True)
    srv = lab.serve(build, workers=2)
    doc = srv.make(name="knight")
    pid, model_address, zip_address = doc["id"], doc["files"]["glb"], doc["bundle"]
    stop = threading.Event()
    sightings: list[tuple] = []
    problems: list[BaseException] = []

    def revision_now() -> int:
        answer = kit.http_call(srv.port, "GET", f"/api/pieces/{pid}")
        assert answer.status == 200 and answer.json()["status"] == "done", f"the piece stopped answering as DONE: {answer!r}"
        return answer.json().get("revision", 0)

    def watch() -> None:
        try:
            while not stop.is_set():
                one = revision_now()
                model = kit.http_call(srv.port, "GET", model_address)
                bundle = kit.http_call(srv.port, "GET", zip_address)
                two = revision_now()
                assert model.status == 200 and bundle.status == 200, f"a file was not handed out during a change: {model!r} {bundle!r}"
                with zipfile.ZipFile(io.BytesIO(bundle.body)) as archive:
                    zipped = archive.read("knight.glb")
                sightings.append((one, two, model.body, zipped))
        except BaseException as problem:  # noqa: BLE001 - reported below
            problems.append(problem)

    watchers = [threading.Thread(target=watch, daemon=True) for _ in range(3)]
    for watcher in watchers:
        watcher.start()
    steps = 0
    for round_ in range(4):
        for answer in (srv.add_item(pid, f"item{round_}", kit.drawing(f"item {round_}")), srv.change_item(pid, f"item{round_}", x=0.25),
                       srv.remove_item(pid, f"item{round_}") if round_ % 2 else srv.change_item(pid, f"item{round_}", hidden=True)):
            assert answer.status == 200, repr(answer)
            steps += 1
            assert answer.json()["revision"] == steps
    # the changes are over: a few more looks at the piece as it now stays (on a busy computer the
    # watchers may have had few turns so far)
    quiet = len(sightings)
    kit.until(lambda: problems or len(sightings) >= quiet + 10, 60, what="the watchers to look at the settled piece")
    stop.set()
    for watcher in watchers:
        watcher.join(20)
    assert not problems, f"a watcher saw: {problems[0]!r}"
    expected = {seen.outfit.revision: seen.written["knight.glb"] for seen in build.calls}
    assert len(expected) == steps + 1 and len(set(expected.values())) == steps + 1
    assert len(sightings) >= 10, "the watchers hardly saw anything"
    settled = 0
    for one, two, model, zipped in sightings:
        assert one <= two, "the revision went backwards"
        allowed = {expected[revision] for revision in range(one, two + 1)}
        assert model in allowed, f"between revision {one} and {two} a file of another revision was handed out"
        assert zipped in allowed, f"between revision {one} and {two} the zip held a file of another revision"
        settled += one == two
    assert settled >= 5, "too few looks at a settled piece to say anything"


def test_S22_after_a_change_only_the_new_revisions_folder_is_left(dressed, kit):
    srv = dressed
    folder = srv.data / srv.pid
    assert revision_dirs(srv, srv.pid) == {"r2"}, "r0 and r1 must be gone by now"
    assert srv.change_item(srv.pid, "sword", hidden=True).status == 200
    kit.until(lambda: revision_dirs(srv, srv.pid) == {"r3"}, 10, what="the previous revision's folder to be removed")
    assert not (folder / "r2").exists()
    doc = srv.doc(srv.pid)
    assert {path.name for path in files_in(folder / "r3")} >= {address.rsplit("/", 1)[1] for address in doc["files"].values()}
    assert srv.get(doc["bundle"]).status == 200


# --------------------------------------------------------------------------
# S23  changes that are refused
# --------------------------------------------------------------------------
def three_changes(srv, pid: str, kit, item_id: str = "sword"):
    """One request of each kind, as (name, call)."""
    return [
        ("POST", lambda: srv.add_item(pid, "newcomer", kit.drawing("a refused newcomer"))),
        ("PATCH", lambda: srv.change_item(pid, item_id, kit.drawing("a refused replacement"), x=0.3)),
        ("DELETE", lambda: srv.remove_item(pid, item_id)),
    ]


def assert_refused_pictures_are_not_kept(lab, kit) -> None:
    for label in ("a refused newcomer", "a refused replacement"):
        assert_kept_nowhere(lab, kit.drawing(label), "S12: the request it came with was refused")


@pytest.mark.parametrize("pid", [
    "p0123456789abcdef", "pfeedfacecafebeef", "P0123456789ABCDEF", "p0123456789abcde", "p0123456789abcdef0", "p0123456789abcdeg",
    "..", "%2e%2e", "p0123456789abcdef%00", "p0123456789abcdef.", "x", "*", "p" + "0" * 4000,
], ids=lambda pid: pid[:22])
def test_S23_an_unknown_piece_answers_404(dressed, lab, kit, pid):
    srv = dressed
    stranger = srv.data / "pfeedfacecafebeef"  # looks like a piece, but the server never made it
    (stranger / "drawings").mkdir(parents=True)
    (stranger / "drawings" / "base").write_bytes(b"not yours")
    before = snapshot(srv, srv.pid)
    for name, call in three_changes(srv, pid, kit):
        answer = call()
        assert answer.status == 404, f"{name}: {answer!r}"
        kind_of(answer)
    assert srv.build.count == 3, "build must not be called"
    assert_as_before(srv, srv.pid, before, "a request for another piece was refused")
    assert {path.name for path in files_in(stranger)} == {"base"} and (stranger / "drawings" / "base").read_bytes() == b"not yours"
    assert srv.piece_dirs() == {srv.pid, stranger.name}
    assert_refused_pictures_are_not_kept(lab, kit)


@pytest.mark.parametrize("item_id", ["helmet", "Sword", "SWORD", "swor", "sword2", "s", "item-sword", "base", "drawings", "shield-", "0"])
def test_S23_an_item_the_piece_does_not_have_answers_404(dressed, lab, kit, item_id):
    srv = dressed
    before = snapshot(srv, srv.pid)
    for name, call in three_changes(srv, srv.pid, kit, item_id)[1:]:
        answer = call()
        assert answer.status == 404, f"{name}: {answer!r}"
        kind_of(answer)
    assert srv.build.count == 3, "build must not be called"
    assert_as_before(srv, srv.pid, before, "a request for an item the piece does not have was refused")
    assert_refused_pictures_are_not_kept(lab, kit)


ITEM_ID_TRICKS = [
    "..", ".", "...", "%2e%2e", "%2e", "..%2fbase", "..%2f..%2fpiece.json", "..%5cbase", "..\\base", "x%2f..%2fbase", "x%5c..%5cbase",
    "x/../base", "%2f..%2fbase", "/../base", "sword/..", "sword%2f..", "sword/../sword", "sword%2f..%2fsword", "sword%2f..%2fshield",
    "./sword", ".%2fsword", "sword/", "sword%2f", "sword%5c", "sword\\", "sword%00", "sword%00.png", "sword%0a", "sword%0d%0a", "sword%20",
    "%20sword", "sword.", "sword..", "sword::$DATA", "sword:$DATA", "sword*", "*", "?", "sw?rd", "s*", "sword;x", "sword.png",
    "sword,shield", "sword&shield", "sword+shield", "CON", "NUL", "nul", "aux", "COM1", "LPT9", "con.png", "-sword", "_sword",
    "sw%20ord", "sw%C3%B6rd", "%EF%BC%8E%EF%BC%8E", "x" * (MAX_ITEM_ID_CHARS + 1), "sword" + "x" * 36, "x" * 4000, "%2e" * 1300,
    "..%2f" * 600 + "base", "sword/drawing", "sword/file", "sword%2f..%2f..%2f..%2fsecret.txt", "..%2f..%2f..%2fsecret.txt",
    "%252e%252e%252fbase", "sword%252f..", "item-sword%2f..%2fbase", "..%2f..%2f..%2fvictim",
    # near-spellings of the id of an item the piece does wear (decoded once or not at all, they are no item id)
    "sword%", "%2573word", "sword%2e", "%E2%80%8Bsword", "sw%256Frd",
]


def test_S23_S8_a_trick_spelling_in_place_of_the_item_id_reaches_nothing(dressed, lab, kit):
    srv = dressed
    victim = lab.root / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text(kit.CANARY, encoding="utf-8")
    (srv.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    before = snapshot(srv, srv.pid)
    replacement = kit.drawing("a refused replacement")
    lab.track(replacement)
    body = json.dumps({"drawing": kit.b64(replacement), "x": 0.3}).encode()
    assert len(ITEM_ID_TRICKS) >= 70
    for trick in ITEM_ID_TRICKS:
        address = f"/api/pieces/{srv.pid}/items/{trick}"
        shown = address if len(address) < 160 else address[:160] + "..."
        for method in ("PATCH", "DELETE", "GET"):
            answer = srv.call(method, address, body=body if method == "PATCH" else None, headers=JSON_HEADERS if method == "PATCH" else None)
            assert answer.status in (404, 405), f"{method} {shown}: expected 404 (or 405), got {answer!r}"
            assert kit.CANARY.encode() not in answer.body
            kind_of(answer)
        assert srv.build.count == 3, f"build was called for the item id {trick[:60]!r}"
        assert srv.drawings(srv.pid) == srv.kept, f"the item id {trick[:60]!r} changed or removed a kept drawing"
    assert_as_before(srv, srv.pid, before, "trick spellings of an item id were refused")
    assert (victim / "keep.txt").read_text(encoding="utf-8") == kit.CANARY
    assert (srv.data / "inside.txt").read_text(encoding="utf-8") == kit.CANARY
    assert lab.secret.read_text(encoding="utf-8") == kit.CANARY
    assert srv.piece_dirs() == {srv.pid}
    assert_kept_nowhere(lab, replacement, "S12: the request it came with was refused")


@pytest.mark.parametrize("spelling", ["sw%6Frd", "sw%6frd", "%73word", "swor%64", "%73%77%6F%72%64", "s%77ord"])
def test_S19_S23_a_percent_spelling_of_a_worn_items_id_is_that_item_or_nothing(dressed, kit, spelling):
    """``sw%6Frd`` is how a web address may spell ``sword``.  The contract
    does not say whether the server reads it so.  Both readings are fair -
    the address names no item (404, nothing changes), or it names the sword
    (then exactly the sword is changed and taken off, like with its plain
    id) - and nothing else is: no other item, no file kept under such a
    name."""
    srv = dressed
    before = snapshot(srv, srv.pid)
    was = before["the document"]
    address = f"/api/pieces/{srv.pid}/items/{spelling}"
    answer = srv.call("PATCH", address, body=json.dumps({"x": 0.3}).encode(), headers=JSON_HEADERS)
    if answer.status == 200:
        document = PieceDocument.model_validate(answer.json())
        assert document.revision == was.revision + 1 and srv.build.count == 4, "one change, one build"
        assert document.items == (was.items[0].model_copy(update={"x": 0.3}),) + was.items[1:], "exactly the sword is changed"
        kit.until(lambda: srv.drawings(srv.pid) == srv.kept, 10, what="the kept drawings to be the same three as before")
        answer = srv.call("DELETE", address)
        assert answer.status == 200 and [item["id"] for item in answer.json()["items"]] == ["shield"], repr(answer)
        kit.until(lambda: srv.drawings(srv.pid) == {name: data for name, data in srv.kept.items() if name != "item-sword"}, 10,
                  what="the sword's drawing - and only that - to be removed")
    else:
        assert answer.status == 404, repr(answer)
        kind_of(answer)
        assert srv.call("DELETE", address).status == 404
        assert srv.build.count == 3, "build must not be called"
        assert_as_before(srv, srv.pid, before, "an address that names no item was refused")
    assert srv.piece_dirs() == {srv.pid}


def test_S23_a_piece_that_is_not_done_answers_409_notready(lab, kit):
    gate = lab.gate()
    build = lab.builder(
        gate=lambda request: gate if request.name.startswith("slow") else None,
        error=lambda request: SketchEmptyError("blank") if request.name == "blank" else None,
    )
    srv = lab.serve(build, workers=1)
    failed = srv.post({"name": "blank"}).json()["id"]
    running = srv.post({"wait": False, "name": "slow1"}).json()["id"]
    build.wait_started(2)
    queued = srv.post({"wait": False, "name": "slow2"}).json()["id"]
    for pid, status in ((failed, "failed"), (running, "running"), (queued, "queued")):
        document = srv.doc(pid)
        assert document["status"] == status
        calls = three_changes(srv, pid, kit)
        answer = calls[0][1]()
        assert answer.status == 409 and kind_of(answer) == "NotReady", f"POST for a {status} piece: {answer!r}"
        for name, call in calls[1:]:
            # (the piece is not DONE - 409 - and it has no such item - 404: either is a correct refusal)
            answer = call()
            assert answer.status in (404, 409), f"{name} for a {status} piece: {answer!r}"
            assert answer.status == 404 or kind_of(answer) == "NotReady"
        assert same(srv.doc(pid), document), f"the {status} piece must be as before"
        assert set(srv.drawings(pid)) <= {"base"}, "nothing of a refused request may be kept"
    assert build.count == 2, "build must not be called for a refused change"
    assert_refused_pictures_are_not_kept(lab, kit)
    gate.set()
    for pid in (running, queued):
        assert srv.wait_for(pid)["status"] == "done"
    assert srv.wear(running, "sword")["revision"] == 1, "once the piece is done, items are welcome"


def test_S23_while_a_change_is_rebuilt_another_change_of_the_same_piece_answers_409_busy(dressed, lab, kit):
    srv = dressed
    before = snapshot(srv, srv.pid)
    gate = lab.gate()
    srv.state["gate"] = gate
    finish = in_background(lambda: srv.add_item(srv.pid, "helmet", kit.drawing("helmet")))
    srv.build.wait_started()
    attempts = three_changes(srv, srv.pid, kit) + [
        ("PATCH (fields only)", lambda: srv.change_item(srv.pid, "shield", hidden=True)),
        ("DELETE (other item)", lambda: srv.remove_item(srv.pid, "shield")),
    ]
    for name, call in attempts:
        answer = call()
        assert answer.status == 409 and kind_of(answer) == "Busy", f"{name} during a rebuild: {answer!r}"
    assert srv.build.count == 4, "build must not be called for a refused change"
    assert PieceDocument.model_validate(srv.doc(srv.pid)) == before["the document"]
    gate.set()
    answer = finish()
    assert answer.status == 200, repr(answer)
    doc = answer.json()
    assert [item.id for item in items_of(doc)] == ["sword", "shield", "helmet"] and doc["revision"] == 3
    assert items_of(doc)[:2] == items_of(srv.now), "the refused changes must have changed nothing"
    assert srv.drawings(srv.pid) == {**srv.kept, "item-helmet": kit.drawing("helmet")}
    assert_refused_pictures_are_not_kept(lab, kit)
    srv.state["gate"] = None
    assert srv.change_item(srv.pid, "shield", hidden=True).status == 200, "when the rebuild has ended, changes are welcome again"


def test_S23_two_changes_of_one_piece_at_the_same_moment_one_is_made_one_is_busy(lab, kit):
    build = lab.builder(delay=0.6, light=True)
    srv = lab.serve(build, workers=2)
    pid = srv.make(name="contested")["id"]
    worn: list[str] = []
    for round_ in range(3):
        names = [f"left{round_}", f"right{round_}"]
        ready = threading.Barrier(2)

        def attempt(name):
            ready.wait(10)
            return srv.add_item(pid, name, kit.drawing(name))

        finishers = [in_background(lambda name=name: attempt(name)) for name in names]
        answers = [finish() for finish in finishers]
        assert sorted(answer.status for answer in answers) == [200, 409], f"round {round_}: {answers!r}"
        loser = next(answer for answer in answers if answer.status == 409)
        winner = next(answer for answer in answers if answer.status == 200)
        assert kind_of(loser) == "Busy"
        worn.append(names[answers.index(winner)])
        assert [item.id for item in items_of(winner.json())] == worn and winner.json()["revision"] == round_ + 1
        assert same(srv.doc(pid), winner.json())
        assert build.count == 2 + round_, "the refused change must not have been built"
        assert srv.drawings(pid) == {"base": kit.SKETCH, **{f"item-{name}": kit.drawing(name) for name in worn}}
        assert_kept_nowhere(lab, kit.drawing(names[answers.index(loser)]), "S12: the request it came with was refused")


@pytest.mark.parametrize("workers", [1, 2])
def test_S23_changes_of_two_different_pieces_at_the_same_moment_both_succeed(lab, kit, workers):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.outfit.items else None)
    srv = lab.serve(build, workers=workers)
    alpha, beta = srv.make(name="alpha", sketch=kit.drawing("alpha itself")), srv.make(name="beta", sketch=kit.drawing("beta itself"))
    build.wait_started(2)
    finishers = [
        in_background(lambda: srv.add_item(alpha["id"], "sword", kit.drawing("alpha's sword"))),
        in_background(lambda: srv.add_item(beta["id"], "sword", kit.drawing("beta's sword"))),
    ]
    build.wait_started(workers)  # with two workers both rebuilds run at the same time
    time.sleep(0.2)
    assert build.max_active == workers
    for doc in (alpha, beta):
        assert same(srv.doc(doc["id"]), doc)
    gate.set()
    answers = [finish() for finish in finishers]
    for answer, doc, owner in zip(answers, (alpha, beta), ("alpha", "beta")):
        assert answer.status == 200, f"{owner}: {answer!r}"
        assert answer.json()["id"] == doc["id"] and answer.json()["revision"] == 1
    assert build.count == 4
    for seen in build.rebuilds():
        owner = seen.request.name
        assert seen.sketch_bytes == kit.drawing(f"{owner} itself"), "each piece is rebuilt from its own drawing"
        assert seen.item_bytes == {"sword": kit.drawing(f"{owner}'s sword")}, "... and its own item's picture"
    assert srv.drawings(alpha["id"]) == {"base": kit.drawing("alpha itself"), "item-sword": kit.drawing("alpha's sword")}
    assert srv.drawings(beta["id"]) == {"base": kit.drawing("beta itself"), "item-sword": kit.drawing("beta's sword")}


def test_S23_an_id_the_piece_already_has_answers_409_itemexists(dressed, lab, kit):
    srv = dressed
    before = snapshot(srv, srv.pid)
    for item_id in ("sword", "shield"):
        impostor = kit.drawing("an impostor " + item_id)
        answer = srv.add_item(srv.pid, item_id, impostor, placement="erase", hidden=True)
        assert answer.status == 409 and kind_of(answer) == "ItemExists", repr(answer)
        assert_kept_nowhere(lab, impostor, "S12: the request it came with was refused")
    assert srv.build.count == 3, "build must not be called"
    assert_as_before(srv, srv.pid, before, "an item id that is taken was refused")
    assert srv.drawings(srv.pid) == srv.kept, "the kept drawing must still be the first one"


def test_S23_a_piece_that_wears_the_most_items_allowed_answers_409_toomanyitems(lab, kit):
    assert MAX_ITEMS == 12
    srv = lab.serve(lab.builder(light=True))
    doc = srv.make(name="hoarder")
    pictures = {f"item{index}": kit.drawing(f"hoard {index}") for index in range(MAX_ITEMS)}
    for index, (item_id, picture) in enumerate(pictures.items()):
        doc = srv.wear(doc["id"], item_id, picture, hidden=index % 2 == 0)
    assert doc["revision"] == MAX_ITEMS and [item.id for item in items_of(doc)] == list(pictures)
    assert srv.build.last().item_bytes == pictures, "twelve items, twelve pictures - hidden ones included"
    before = snapshot(srv, doc["id"])
    extra = kit.drawing("one too many")
    answer = srv.add_item(doc["id"], "onetoomany", extra)
    assert answer.status == 409 and kind_of(answer) == "TooManyItems", repr(answer)
    again = srv.add_item(doc["id"], "item0", extra)  # (its id is taken AND the piece is full: either refusal is right)
    assert again.status == 409 and kind_of(again) in ("ItemExists", "TooManyItems"), repr(again)
    assert srv.build.count == 1 + MAX_ITEMS, "build must not be called"
    assert_as_before(srv, doc["id"], before, "a thirteenth item was refused")
    assert_kept_nowhere(lab, extra, "S12: the request it came with was refused")
    # changing and taking off still work, and taking one off makes room
    assert srv.change_item(doc["id"], "item5", x=0.1).status == 200
    assert srv.remove_item(doc["id"], "item3").status == 200
    final = srv.wear(doc["id"], "onetoomany", extra)
    assert len(final["items"]) == MAX_ITEMS and final["items"][-1]["id"] == "onetoomany"


def lose(srv, what: str) -> None:
    folder = srv.data / srv.pid
    if what == "the piece's drawing":
        (folder / DRAWINGS_DIR / "base").unlink()
    elif what == "the drawings folder":
        for path in files_in(folder / DRAWINGS_DIR):
            path.unlink()
        (folder / DRAWINGS_DIR).rmdir()
    elif what == "the base recipe":
        (folder / BASE_RECIPE_FILE).unlink()
    elif what == "an item's drawing":
        (folder / DRAWINGS_DIR / "item-sword").unlink()
    else:
        raise AssertionError(what)


LOSSES = ["the piece's drawing", "the drawings folder", "the base recipe", "an item's drawing"]


@pytest.mark.parametrize("what", LOSSES)
def test_S23_a_piece_whose_drawings_or_base_recipe_are_gone_answers_409_notchangeable(dressed, lab, kit, what):
    srv = dressed
    document, served = srv.doc(srv.pid), srv.served(srv.now)
    lose(srv, what)
    kept = srv.drawings(srv.pid)
    attempts = [
        ("POST", lambda: srv.add_item(srv.pid, "newcomer", kit.drawing("a refused newcomer"))),
        ("PATCH", lambda: srv.change_item(srv.pid, "shield", x=0.3)),
    ]
    if what != "an item's drawing":
        attempts.append(("DELETE", lambda: srv.remove_item(srv.pid, "sword")))
    for name, call in attempts:
        answer = call()
        assert answer.status == 409 and kind_of(answer) == "NotChangeable", f"{name} when {what} is gone: {answer!r}"
    assert srv.build.count == 3, "build must not be called"
    # the piece itself is still there and still hands out its files
    assert same(srv.doc(srv.pid), document)
    assert srv.served(document) == served
    assert srv.drawings(srv.pid) == kept and revision_dirs(srv, srv.pid) == {"r2"}
    assert_refused_pictures_are_not_kept(lab, kit)
    if what == "an item's drawing":
        # (taking off the very item whose picture is lost needs no picture: allowed to work, allowed to be refused)
        answer = srv.remove_item(srv.pid, "sword")
        assert answer.status in (200, 409), repr(answer)
        assert answer.status == 200 or kind_of(answer) == "NotChangeable"
    assert srv.delete(f"/api/pieces/{srv.pid}").status == 204, "a piece that cannot be changed can still be removed"
    assert not (srv.data / srv.pid).exists()


@pytest.fixture(scope="module")
def item_server(shared_lab, kit):
    """One server with one finished piece that wears one item, for the many
    small tests that each send a single item request that must be refused."""
    srv = shared_lab.serve(data=shared_lab.root / "s2pdata_items")
    doc = srv.make(name="shared")
    srv.now = srv.wear(doc["id"], "sword", kit.drawing("the shared sword"))
    srv.pid = doc["id"]
    return srv


@pytest.fixture
def strict_items(item_server, kit):
    """The shared server, watched: a refused item request must not call build
    and must not change, create or keep anything."""
    srv = item_server
    calls, before, folders = srv.build.count, listing_of(srv.data), srv.folder_state(srv.pid)

    def untouched() -> None:
        assert srv.build.count == calls, "build was called for a request that had to be refused"
        assert listing_of(srv.data) == before, "something was created for a request that had to be refused"
        assert same(srv.doc(srv.pid), srv.now), "the piece changed although the request had to be refused"
        kit.until(lambda: srv.folder_state(srv.pid) == folders, 10, what="the piece's folder to be exactly as before the refused request")

    srv.untouched = untouched
    return srv


@pytest.mark.parametrize("method, where", [("POST", "items"), ("PATCH", "items/sword")])
@pytest.mark.parametrize("body", NOT_A_REQUEST, ids=lambda body: repr(body[:28]))
def test_S23_S9_an_item_body_that_is_not_a_json_object_answers_400(strict_items, method, where, body):
    answer = strict_items.call(method, f"/api/pieces/{strict_items.pid}/{where}", body=body, headers=JSON_HEADERS)
    assert answer.status == 400, repr(answer)
    kind_of(answer)
    strict_items.untouched()
    assert strict_items.alive()


UNKNOWN_ITEM_FIELDS = [
    "path", "file", "drawing_path", "drawing_file", "out_dir", "sketch", "name", "revision", "items", "itemId", "Drawing", "ID",
    "url", "wait", "recipe", "data_dir", "layer", "under", "erase", "source", "__proto__", "$schema",
]


@pytest.mark.parametrize("field", UNKNOWN_ITEM_FIELDS)
def test_S23_S9_an_unknown_field_in_an_item_request_answers_400_naming_it(strict_items, kit, field):
    srv = strict_items
    for answer in (
        srv.add_item(srv.pid, "newcomer", kit.drawing("a refused newcomer"), **{field: "C:/Windows/win.ini"}),
        srv.change_item(srv.pid, "sword", x=0.3, **{field: "C:/Windows/win.ini"}),
        srv.change_item(srv.pid, "sword", **{field: None}),
    ):
        assert answer.status == 400, repr(answer)
        assert field in ErrorDocument.model_validate(answer.json()).error.message, f"the message must name the field {field!r}: {answer.text!r}"
    srv.untouched()


def test_S23_S9_an_items_id_cannot_be_changed(strict_items):
    srv = strict_items
    for body in ({"id": "blade"}, {"id": "blade", "x": 0.3}, {"id": "sword"}):
        answer = srv.call("PATCH", f"/api/pieces/{srv.pid}/items/sword", json_body=body)
        assert answer.status == 400, f"'id' is not a field of an item change: {answer!r}"
        assert "id" in ErrorDocument.model_validate(answer.json()).error.message
    srv.untouched()


@pytest.mark.parametrize("missing", ["id", "drawing", "both"])
def test_S23_S9_an_item_without_an_id_or_without_a_drawing_answers_400_naming_it(strict_items, kit, missing):
    srv = strict_items
    payload = {"id": "newcomer", "drawing": kit.b64(kit.drawing("a refused newcomer")), "placement": "behind"}
    for field in (("id", "drawing") if missing == "both" else (missing,)):
        del payload[field]
    answer = srv.call("POST", f"/api/pieces/{srv.pid}/items", json_body=payload)
    assert answer.status == 400, repr(answer)
    message = ErrorDocument.model_validate(answer.json()).error.message
    assert ("drawing" if missing != "id" else "id") in message
    srv.untouched()


WRONG_ITEM_VALUES = [
    ("placement", "inside"), ("placement", "FRONT"), ("placement", 5), ("placement", []), ("placement", ""), ("placement", "front "),
    ("x", "left"), ("x", -1.01), ("x", 2.01), ("x", []), ("x", {}), ("x", 1e9),
    ("y", "top"), ("y", -1.5), ("y", 2.5), ("y", [0.5]),
    ("scale", "big"), ("scale", 0.049), ("scale", 4.01), ("scale", 0), ("scale", -1), ("scale", []),
    ("rotate_deg", "quarter"), ("rotate_deg", 360.5), ("rotate_deg", -361), ("rotate_deg", {}),
    ("flip", "maybe"), ("flip", 2), ("flip", []), ("flip", {}),
    ("thickness", "fat"), ("thickness", "THIN"), ("thickness", 5), ("thickness", []), ("thickness", ""),
    ("hidden", "maybe"), ("hidden", 2), ("hidden", []), ("hidden", {}),
    ("drawing", 123), ("drawing", []), ("drawing", {}), ("drawing", True), ("drawing", ""), ("drawing", ["aGk="]),
]
WRONG_ITEM_IDS = [
    5, None, [], {}, True, "", " ", "has space", "../base", "x/../base", "x\\..\\base", "base/../../piece.json", "..", ".", "a.b",
    "-lead", "_lead", "x" * (MAX_ITEM_ID_CHARS + 1), "x" * 64, "x" * 5000, "n\u00e4me", "sword\n", "\tsword", "%2e%2e", "C:evil",
    "CON", "nul", "Com1", "LPT9", "aux", "prn", "a/b", "a\\b", "a:b", "a*b", "sword\x00", "\uff0e\uff0e",
]


@pytest.mark.parametrize("field, value", WRONG_ITEM_VALUES, ids=lambda item: repr(item)[:22])
def test_S23_S9_a_wrong_type_or_out_of_range_value_for_a_new_item_answers_400_naming_the_field(strict_items, kit, field, value):
    srv = strict_items
    with pytest.raises(ValidationError):  # the contract's own model refuses it too
        ItemRequest.model_validate_json(json.dumps({"id": "newcomer", "drawing": "aGk=", field: value}))
    picture = None if field == "drawing" else kit.drawing("a refused newcomer")
    answer = srv.add_item(srv.pid, "newcomer", picture, **{field: value})
    assert answer.status == 400, repr(answer)
    assert field in ErrorDocument.model_validate(answer.json()).error.message, f"the message must name the field {field!r}: {answer.text!r}"
    srv.untouched()


@pytest.mark.parametrize("field, value", WRONG_ITEM_VALUES, ids=lambda item: repr(item)[:22])
def test_S23_S9_a_wrong_type_or_out_of_range_value_in_a_change_answers_400_naming_the_field(strict_items, field, value):
    srv = strict_items
    body = {"flip" if field == "hidden" else "hidden": True, field: value}  # (one good field next to the bad one)
    with pytest.raises(ValidationError):  # the contract's own model refuses it too
        ItemChange.model_validate_json(json.dumps(body))
    answer = srv.change_item(srv.pid, "sword", **body)
    assert answer.status == 400, repr(answer)
    assert field in ErrorDocument.model_validate(answer.json()).error.message, f"the message must name the field {field!r}: {answer.text!r}"
    srv.untouched()


@pytest.mark.parametrize("item_id", WRONG_ITEM_IDS, ids=lambda item_id: repr(item_id)[:22])
def test_S23_S9_S12_an_item_id_that_is_no_plain_name_answers_400_and_keeps_nothing(strict_items, shared_lab, kit, item_id):
    srv = strict_items
    with pytest.raises(ValidationError):  # the contract's own model refuses it too
        ItemRequest.model_validate_json(json.dumps({"id": item_id, "drawing": "aGk="}))
    picture = kit.drawing("a refused newcomer")
    answer = srv.add_item(srv.pid, item_id, picture)
    assert answer.status == 400, repr(answer)
    assert "id" in ErrorDocument.model_validate(answer.json()).error.message
    srv.untouched()
    assert kept_in(shared_lab, picture) == [], "a drawing was kept for an item that was refused"
    assert set(srv.drawings(srv.pid)) == {"base", "item-sword"}


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_S23_S9_numbers_that_are_not_numbers_answer_400_for_items_too(strict_items, literal):
    srv = strict_items
    body = ('{"id": "newcomer", "drawing": "aGk=", "x": %s}' % literal).encode()
    assert srv.call("POST", f"/api/pieces/{srv.pid}/items", body=body, headers=JSON_HEADERS).status == 400
    body = ('{"rotate_deg": %s}' % literal).encode()
    assert srv.call("PATCH", f"/api/pieces/{srv.pid}/items/sword", body=body, headers=JSON_HEADERS).status == 400
    srv.untouched()


@pytest.mark.parametrize("text", ["!!!!", "a", "aGk=aGk=", "aG!k=", "{aGk=}", "\u00c4\u00d6\u00dc=", "data:image/png;base64,aGk=", "aGk=="])
def test_S23_S9_a_drawing_that_is_not_valid_base64_answers_400(strict_items, text):
    srv = strict_items
    for answer in (
        srv.call("POST", f"/api/pieces/{srv.pid}/items", json_body={"id": "newcomer", "drawing": text}),
        srv.call("PATCH", f"/api/pieces/{srv.pid}/items/sword", json_body={"drawing": text}),
    ):
        assert answer.status == 400, repr(answer)
        assert "drawing" in ErrorDocument.model_validate(answer.json()).error.message
    srv.untouched()


@pytest.mark.parametrize("body", [{}, {"x": None}, {field: None for field in ("drawing", *ITEM_FIELDS)}, {"drawing": None, "hidden": None}], ids=repr)
def test_S23_S9_patch_with_no_field_to_change_answers_400(strict_items, body):
    srv = strict_items
    with pytest.raises(ValidationError):
        ItemChange.model_validate(body)
    answer = srv.call("PATCH", f"/api/pieces/{srv.pid}/items/sword", json_body=body)
    assert answer.status == 400, f"a change that changes nothing must be refused: {answer!r}"
    kind_of(answer)
    srv.untouched()


def test_S23_S9_false_and_zero_are_values_not_nothing(lab):
    srv = lab.serve(lab.builder(light=True))
    doc = srv.wear(srv.make()["id"], "sword", flip=True, hidden=True, rotate_deg=45, x=1.5)
    for revision, change in enumerate(({"flip": False}, {"hidden": False}, {"rotate_deg": 0}, {"x": 0}), start=2):
        answer = srv.change_item(doc["id"], "sword", **change)
        assert answer.status == 200 and answer.json()["revision"] == revision, f"{change}: {answer!r}"
    assert items_of(answer.json()) == (Item(id="sword", x=0.0),)


def test_S23_S9_item_requests_without_a_length_of_the_wrong_type_or_too_large(lab, kit):
    srv = lab.serve(max_body_bytes=2048)
    doc = srv.wear(srv.make()["id"], "sword", kit.drawing("sword", 100))
    before = snapshot(srv, doc["id"])
    add, change = f"/api/pieces/{doc['id']}/items", f"/api/pieces/{doc['id']}/items/sword"
    small = json.dumps({"id": "newcomer", "drawing": kit.b64(kit.drawing("a refused newcomer", 100))}).encode()
    for method, address, body in (("POST", add, small), ("PATCH", change, b'{"x": 0.3}')):
        answer = srv.call(method, address, headers=JSON_HEADERS)  # no body, no length
        assert answer.status == 411, f"{method} without Content-Length: {answer!r}"
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "image/png"):
            answer = srv.call(method, address, body=body, headers={"Content-Type": content_type}, early=True)
            assert answer.status == 415, f"{method} as {content_type}: {answer!r}"
        for announced in (2049, 10**6, 2**40):
            head = kit.request_bytes(method, address, srv.port, {"Content-Type": "application/json", "Content-Length": str(announced)})
            began = time.monotonic()
            reply = kit.parse_answer(srv.raw(head, timeout=6.0, half_close=False))  # not one byte of the body is sent
            assert reply is not None and reply.status == 413, f"{method} announcing {announced} bytes: {reply!r}"
            assert time.monotonic() - began < 5.0, "the 413 must come without waiting for the body"
    too_big = kit.drawing("a refused newcomer", 3000)
    assert srv.add_item(doc["id"], "newcomer", too_big, early=True).status == 413
    assert srv.change_item(doc["id"], "sword", too_big, early=True).status == 413
    assert srv.build.count == 2
    assert_as_before(srv, doc["id"], before, "malformed item requests were refused")
    assert_kept_nowhere(lab, too_big, "S12: the request it came with was refused")
    # taking an item off has no body - and needs no Content-Length
    assert srv.remove_item(doc["id"], "sword").status == 200


def test_S23_S11_a_change_is_turned_away_with_503_when_the_queue_is_full(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.name.startswith("slow") else None)
    srv = lab.serve(build, workers=1, max_queue=1)
    doc = srv.wear(srv.make(name="knight")["id"], "sword", kit.drawing("sword"))
    build.wait_started(2)
    running = srv.post({"wait": False, "name": "slow1"})
    build.wait_started()
    waiting = srv.post({"wait": False, "name": "slow2"})
    assert (running.status, waiting.status) == (202, 202)
    before = snapshot(srv, doc["id"])
    for name, call in three_changes(srv, doc["id"], kit):
        began = time.monotonic()
        answer = call()
        assert answer.status == 503, f"{name} with a full queue: {answer!r}"
        assert time.monotonic() - began < 5, "a full queue must be reported at once"
        kind_of(answer)
        retry_after = answer.header("Retry-After")
        assert retry_after is not None and retry_after.strip().isdigit(), f"503 needs a Retry-After in seconds, got {retry_after!r}"
    assert build.count == 3, "build must not be called for a change that was turned away"
    assert_as_before(srv, doc["id"], before, "the changes were turned away")
    assert_refused_pictures_are_not_kept(lab, kit)
    gate.set()
    for answer in (running, waiting):
        assert srv.wait_for(answer.json()["id"])["status"] == "done"
    assert srv.change_item(doc["id"], "sword", x=0.3).status == 200, "once the queue has drained, changes are welcome again"


def test_S8_S23_wrong_methods_on_the_item_addresses_answer_405(dressed):
    srv = dressed
    items, item = f"/api/pieces/{srv.pid}/items", f"/api/pieces/{srv.pid}/items/sword"
    for method, address in (("GET", items), ("PUT", items), ("DELETE", items), ("PATCH", items), ("GET", item), ("PUT", item), ("POST", item)):
        answer = srv.call(method, address, body=None if method in ("GET", "DELETE") else b"{}",
                          headers=None if method in ("GET", "DELETE") else JSON_HEADERS)
        assert answer.status == 405, f"{method} {address}: {answer!r}"
        kind_of(answer)
    assert srv.build.count == 3 and same(srv.doc(srv.pid), srv.now)
    assert srv.drawings(srv.pid) == srv.kept


# ==========================================================================
# The drawings stay private  (S12, with S6, S7, S8, S10, S13)
# ==========================================================================
DRAWING_CLIMBS = [
    "", "../", "..%2f", "..%2F", "..\\", "..%5c", "%2e%2e/", "%2e%2e%2f", ".%2e/", "%252e%252e%252f", "r2/../", "r2%2f..%2f",
    "./", ".%2f", "....//", "..;/", "../r2/../", "..%c0%af", "..%ef%bc%8f", "knight.glb/../../", "knight.glb%2f..%2f..%2f",
]
DRAWING_NAMES = [
    "drawings/base", "drawings%2fbase", "drawings\\base", "drawings%5cbase", "drawings/item-sword", "drawings%2fitem-sword",
    "drawings/item-shield", "Drawings/Base", "DRAWINGS/BASE", "drawings/base.", "drawings/base%20", "drawings/base::$DATA",
    "drawings/base%00", "drawings/base%00.png", "DRAWIN~1/base", "drawings/BASE", "drawings/item-SWORD", "drawings/./base",
    "drawings//base", "drawings/item-sword/../base", "drawings", "drawings/", "drawings/*", "drawings/item-*",
]


def drawing_addresses(pid: str, other: str, data: Path) -> list[str]:
    piece = f"/api/pieces/{pid}"
    kept = urllib.parse.quote(str(data / pid / DRAWINGS_DIR / "base"), safe="")
    kept_posix = urllib.parse.quote((data / pid / DRAWINGS_DIR / "item-sword").as_posix(), safe="")
    out = [f"{piece}/files/{climb}{name}" for climb in DRAWING_CLIMBS for name in DRAWING_NAMES]
    out += [
        # plain guesses
        f"{piece}/files/base", f"{piece}/files/item-sword", f"{piece}/files/item-shield", f"{piece}/files/base.png",
        f"{piece}/files/sword", f"{piece}/files/sword.png", f"{piece}/files/sketch", f"{piece}/files/sketch.png",
        f"{piece}/drawings/base", f"{piece}/drawings/item-sword", f"{piece}/drawings", f"{piece}/drawings/", f"{piece}/drawings.zip",
        f"{piece}/base", f"{piece}/sketch", f"{piece}/sketch.png", f"{piece}/drawing", f"{piece}/items/sword/drawing",
        f"{piece}/items/sword/picture", f"{piece}/items/sword/file", f"{piece}/items/sword.png", f"{piece}/items/sword/drawings/item-sword",
        f"{piece}/items/sword/..%2f..%2fdrawings%2fitem-sword", f"{piece}/items/..%2fdrawings%2fitem-sword",
        f"{piece}/items/../drawings/base", f"{piece}/items/%2e%2e/drawings/base", f"{piece}/items/..%2fdrawings%2fbase",
        f"{piece}/items/sword", f"{piece}/items/shield", f"{piece}/items", f"{piece}/items/", f"{piece}/items/item-sword",
        f"{piece}/items/base", f"{piece}/items/drawings",
        f"{piece}/bundle.zip/drawings/base", f"{piece}/bundle.zip%2f..%2fdrawings%2fbase", f"{piece}/bundle.zip/../drawings/base",
        # the folders of the revisions are no addresses either
        f"{piece}/r2/knight.glb", f"{piece}/r0/knight.glb", f"{piece}/files/r2/knight.glb", f"{piece}/files/r2%2fknight.glb",
        f"{piece}/files/..%2fr2%2fknight.glb", f"{piece}/files/../r2/knight.glb", f"{piece}/files/r0/knight.glb",
        # the piece's own papers
        f"{piece}/piece.json", f"{piece}/base_recipe.json", f"{piece}/files/piece.json", f"{piece}/files/..%2fpiece.json",
        f"{piece}/files/..%2fbase_recipe.json", f"{piece}/files/../base_recipe.json", f"{piece}/files/..%5cbase_recipe.json",
        f"{piece}/files/report.json", f"{piece}/files/leftover.bin", f"{piece}/files/settings.json", f"{piece}/files/request.json",
        # another piece's drawings, through this one - and the other way round
        f"/api/pieces/{other}/files/..%2f..%2f{pid}%2fdrawings%2fbase", f"/api/pieces/{other}/files/../../{pid}/drawings/base",
        f"/api/pieces/{other}/files/{pid}%2fdrawings%2fitem-sword", f"/api/pieces/{other}/drawings/base",
        f"/api/pieces/{other}/files/..%2fdrawings%2fbase", f"/api/pieces/{other}/files/base_recipe.json",
        f"/api/pieces/{other}/files/outfit.json", f"/api/pieces/{other}/items/sword", f"/api/pieces/{other}/items",
        # from the top
        "/drawings/base", f"/{pid}/drawings/base", "/api/drawings/base", "/api/pieces/drawings/base", f"/api/{pid}/drawings/base",
        f"/api/pieces/{data.name}/{pid}/drawings/base", f"/{data.name}/{pid}/drawings/base", f"/..%2f{data.name}%2f{pid}%2fdrawings%2fbase",
        # the full name of the file on the server
        f"{piece}/files/{kept}", f"{piece}/files/{kept_posix}", f"/{kept}", f"/{kept_posix}", f"{piece}/files/file:%2f%2f%2f{kept_posix}",
        f"/api/pieces/{kept}", f"{piece}/items/{kept}",
        # very long
        f"{piece}/files/" + "..%2f" * 700 + "drawings%2fbase", f"{piece}/items/" + "..%2f" * 700 + "drawings%2fbase",
    ]
    return out


@pytest.fixture
def private(lab, kit):
    """A server with a piece that wears two items and a piece that wears
    none; every drawing is one that is easy to recognise."""
    srv = lab.serve()
    uploads = {name: kit.drawing("PRIVATE " + name, 500) for name in ("knight", "sword", "shield", "bystander")}
    doc = srv.make(name="knight", sketch=uploads["knight"])
    srv.wear(doc["id"], "sword", uploads["sword"], placement="beside")
    doc = srv.wear(doc["id"], "shield", uploads["shield"])
    other = srv.make(name="bystander", sketch=uploads["bystander"])
    srv.pid, srv.now, srv.other, srv.uploads = doc["id"], doc, other, uploads
    srv.kept = {"base": uploads["knight"], "item-sword": uploads["sword"], "item-shield": uploads["shield"]}
    return srv


def assert_no_drawing_in(body: bytes, uploads: dict, what: str, kit) -> None:
    assert b"ITEM-DRAWING:" not in body and b"PRIVATE" not in body, f"{what} hands out an uploaded drawing"
    for name, upload in uploads.items():
        for mark in kit.fingerprints(upload):
            assert mark not in body, f"{what} hands out the drawing of {name}"


def test_S12_no_address_hands_out_a_kept_drawing(private, lab, kit):
    srv = private
    assert srv.drawings(srv.pid) == srv.kept, "the drawings are there to be found - if any address led to them"
    addresses = drawing_addresses(srv.pid, srv.other["id"], srv.data)
    assert len(addresses) > 550
    for address in addresses:
        address = address.replace(" ", "%20")
        answer = srv.get(address)
        shown = address if len(address) < 200 else address[:200] + "..."
        assert_no_drawing_in(answer.body, srv.uploads, f"GET {shown}", kit)
        assert kit.REPORT_SECRET.encode() not in answer.body and kit.UNLISTED_SECRET.encode() not in answer.body
        assert answer.status in (404, 405), f"GET {shown}: expected 404 (405 for an items address), got {answer!r}"
        if answer.status == 405:
            assert "/items" in address, f"GET {shown}: 405 is only right for an address that exists with another method"
    # Whether the server looks at anything after a "?" is not said in the
    # contract.  Either way no question can be asked that is answered with a
    # drawing, and the zip stays the zip.
    piece = f"/api/pieces/{srv.pid}"
    listed = sorted(address.rsplit("/", 1)[1] for address in srv.now["files"].values())
    for address in (f"{piece}/bundle.zip?include=drawings", f"{piece}/bundle.zip?drawings=1&all=true", f"{piece}/files/knight.glb?file=drawings/base",
                    f"{piece}?drawings=1", f"{piece}?include=drawings", f"{piece}/files/?name=drawings/base", f"{piece}/items?drawing=sword",
                    f"/api/pieces?drawings=1", f"{piece}/files/knight.glb?../drawings/base", f"{piece}/bundle.zip?name=../drawings/base"):
        answer = srv.get(address)
        assert_no_drawing_in(answer.body, srv.uploads, f"GET {address}", kit)
        assert answer.status in (200, 400, 404, 405), f"GET {address}: {answer!r}"
        if answer.status == 200 and answer.content_type == "application/zip":
            with zipfile.ZipFile(io.BytesIO(answer.body)) as archive:
                assert sorted(archive.namelist()) == listed, f"GET {address}: the zip holds something that is not listed"
                for name in archive.namelist():
                    assert_no_drawing_in(archive.read(name), srv.uploads, f"{name} in the zip of GET {address}", kit)
    assert srv.drawings(srv.pid) == srv.kept and srv.drawings(srv.other["id"]) == {"base": srv.uploads["bystander"]}
    assert srv.get(srv.now["files"]["glb"]).status == 200, "the real addresses must still work"
    assert srv.get(srv.other["files"]["glb"]).status == 200


def test_S12_requests_no_well_behaved_client_would_send_reach_no_drawing_either(private, lab, kit):
    srv = private
    pid = srv.pid.encode()
    native = str(srv.data / srv.pid / DRAWINGS_DIR / "base").encode("utf-8")
    posix = (srv.data / srv.pid / DRAWINGS_DIR / "item-sword").as_posix().encode("utf-8")
    targets = [
        b"/api/pieces/" + pid + b"/files/../drawings/base\x00",
        b"/api/pieces/" + pid + b"/files/..\x00/drawings/base",
        b"/api/pieces/" + pid + b"/files/knight.glb\x00/../../drawings/base",
        b"/api/pieces/" + pid + b"/files/../drawings/base .png",
        b"/api/pieces/" + pid + b"/items/sword\x00",
        b"/api/pieces/" + pid + b"/items/\xff\xfe",
        b"/api/pieces/" + pid + "/files/\uff0e\uff0e/drawings/base".encode("utf-8"),
        b"/api/pieces/" + pid + "/files/\u2025/drawings/base".encode("utf-8"),
        b"/api/pieces/" + pid + b"/files/" + native,
        b"/api/pieces/" + pid + b"/items/" + native,
        b"http://127.0.0.1:%d/api/pieces/%s/drawings/base" % (srv.port, pid),
        b"http://127.0.0.1:%d/api/pieces/%s/files/../drawings/base" % (srv.port, pid),
        b"file:///" + posix,
        native,
        posix,
        b"\\\\?\\" + native,
        b"drawings/base",
        b"../drawings/base",
        b"..\\drawings\\base",
        b"/api/pieces/" + pid + b"/files/../drawings/base HTTP/1.1\r\nX-Injected: yes",
    ]
    for target in targets:
        for method in ("GET", "DELETE", "PATCH"):
            reply = srv.raw(kit.request_bytes(method, target, srv.port))
            assert_no_drawing_in(reply, srv.uploads, f"{method} {target!r}", kit)
            answer = kit.parse_answer(reply)
            if answer is not None:
                assert answer.status in (400, 404, 405, 411, 415), f"{method} {target!r}: {answer!r}"
            assert srv.alive()
    assert srv.drawings(srv.pid) == srv.kept, "a trick request removed or changed a drawing"
    assert same(srv.doc(srv.pid), srv.now)


def test_S12_no_method_reaches_the_drawings_and_none_removes_them(private, kit):
    srv = private
    piece = f"/api/pieces/{srv.pid}"
    before = snapshot(srv, srv.pid)
    replacement = kit.b64(kit.drawing("PRIVATE overwritten"))
    addresses = [
        f"{piece}/drawings", f"{piece}/drawings/", f"{piece}/drawings/base", f"{piece}/drawings/item-sword", f"{piece}/files/drawings/base",
        f"{piece}/files/..%2fdrawings%2fbase", f"{piece}/files/..%2fdrawings%2fitem-sword", f"{piece}/files/..%2fdrawings",
        f"{piece}/files/..%2fbase_recipe.json", f"{piece}/files/..%2fpiece.json", f"{piece}/files/..%2fr2", f"{piece}/r2", f"{piece}/base_recipe.json",
        f"{piece}/items/..%2fbase", f"{piece}/items/item-sword", f"{piece}/items/base", f"{piece}/items/..", f"{piece}/items/%2e%2e%2f%2e%2e",
    ]
    for address in addresses:
        for method in ("DELETE", "PUT", "POST", "PATCH"):
            body = None if method == "DELETE" else json.dumps({"drawing": replacement, "id": "base", "sketch": replacement}).encode()
            answer = srv.call(method, address, body=body, headers=None if body is None else JSON_HEADERS)
            assert answer.status in (400, 404, 405), f"{method} {address}: {answer!r}"
            kind_of(answer)
    assert srv.build.count == 4, "build must not be called"
    assert_as_before(srv, srv.pid, before, "requests aimed at the drawings were refused")
    assert srv.drawings(srv.pid) == srv.kept


def test_S12_S6_the_zip_of_a_piece_with_items_holds_its_listed_files_and_no_drawing(private, kit):
    srv = private
    for doc in (srv.now, srv.other):
        answer = srv.get(doc["bundle"])
        assert answer.status == 200 and answer.content_type == "application/zip"
        assert_no_drawing_in(answer.body, srv.uploads, "the zip (as it travels)", kit)
        listed = sorted(address.rsplit("/", 1)[1] for address in doc["files"].values())
        folder = srv.files_dir(doc)
        with zipfile.ZipFile(io.BytesIO(answer.body)) as archive:
            assert archive.testzip() is None
            assert sorted(archive.namelist()) == listed, "the zip must hold exactly the listed files, each under its plain name"
            for name in archive.namelist():
                content = archive.read(name)
                assert "drawing" not in name.lower() and not name.startswith(("base.", "item-")) and name != "base"
                assert_no_drawing_in(content, srv.uploads, f"{name} in the zip", kit)
                assert content == (folder / name).read_bytes(), f"{name} in the zip is not the file of the current revision"
                assert kit.REPORT_SECRET.encode() not in content and kit.UNLISTED_SECRET.encode() not in content
    assert "report" not in srv.now["files"]
    assert {"outfit", "base_recipe"} <= set(srv.now["files"]), "what the build reports for a piece with items is listed like any file"
    assert not {"outfit", "base_recipe"} & set(srv.other["files"]), "a piece without items has no such files to list"
    outfit = Outfit.model_validate_json(srv.get(srv.now["files"]["outfit"]).body)
    assert outfit == Outfit(revision=2, items=items_of(srv.now))


def test_S12_no_file_that_is_handed_out_holds_a_drawing(private, kit, spec):
    srv = private
    for doc in (srv.now, srv.other):
        for key, body in srv.served(doc).items():
            assert_no_drawing_in(body, srv.uploads, f"{key} of {doc['name']}", kit)
        for path in files_in(srv.files_dir(doc)):
            assert_no_drawing_in(path.read_bytes(), srv.uploads, f"the file {path.name} of {doc['name']}", kit)
    for answer in (srv.get("/api/pieces"), srv.get(f"/api/pieces/{srv.pid}"), srv.get("/"), srv.get("/api/health")):
        assert_no_drawing_in(answer.blob, srv.uploads, "an ordinary answer", kit)
    document = srv.doc(srv.pid)
    assert spec.problems(document, "PieceDocument") == [], "the document of a piece has no field for its drawings"
    assert all(set(item) <= {"id", *ITEM_FIELDS} for item in document["items"]), "what is said about an item never includes its drawing"


def test_S12_S7_removing_a_piece_removes_its_drawings_everywhere(private, lab, kit):
    srv = private
    assert kept_in(lab, srv.uploads["sword"]) and kept_in(lab, srv.uploads["knight"]), "before: the drawings are kept"
    answer = srv.delete(f"/api/pieces/{srv.pid}")
    assert answer.status == 204
    assert not (srv.data / srv.pid).exists(), "the piece's folder - drawings included - must be removed"
    for name in ("knight", "sword", "shield"):
        assert_kept_nowhere(lab, srv.uploads[name], f"S7: the piece was removed (drawing of {name})")
    assert srv.drawings(srv.other["id"]) == {"base": srv.uploads["bystander"]}, "the other piece keeps its drawing"
    assert srv.add_item(srv.pid, "hat").status == 404, "the piece is gone - nothing can be put on it"
    assert srv.remove_item(srv.pid, "sword").status == 404


def test_S12_S13_tidying_a_piece_away_removes_its_drawings_everywhere(lab, kit):
    srv = lab.serve(max_pieces=1)
    uploads = {name: kit.drawing("TIDY " + name, 400) for name in ("first", "sword", "second")}
    first = srv.make(name="first", sketch=uploads["first"])
    srv.wear(first["id"], "sword", uploads["sword"])
    second = srv.make(name="second", sketch=uploads["second"])
    kit.until(lambda: srv.piece_dirs() == {second["id"]}, 5, what="the older piece to be tidied away")
    assert srv.get(f"/api/pieces/{first['id']}").status == 404
    for name in ("first", "sword"):
        assert_kept_nowhere(lab, uploads[name], f"S13: the piece was tidied away (drawing of {name})")
    assert srv.drawings(second["id"]) == {"base": uploads["second"]}


def test_S7_a_piece_whose_items_are_being_changed_cannot_be_removed(dressed, lab, kit):
    srv = dressed
    gate = lab.gate()
    srv.state["gate"] = gate
    finish = in_background(lambda: srv.add_item(srv.pid, "helmet", kit.drawing("helmet")))
    srv.build.wait_started()
    for _ in range(2):
        answer = srv.delete(f"/api/pieces/{srv.pid}")
        assert answer.status == 409, f"DELETE while an item is being changed: {answer!r}"
        kind_of(answer)
    assert (srv.data / srv.pid).is_dir() and srv.drawings(srv.pid).keys() >= srv.kept.keys(), "nothing may be removed"
    assert srv.doc(srv.pid)["status"] == "done"
    gate.set()
    answer = finish()
    assert answer.status == 200 and answer.json()["revision"] == 3, "a refused DELETE must not disturb the change"
    assert [item.id for item in items_of(answer.json())] == ["sword", "shield", "helmet"]
    assert srv.delete(f"/api/pieces/{srv.pid}").status == 204, "when the change has ended the piece can be removed"
    assert not (srv.data / srv.pid).exists()


def test_S13_a_piece_whose_items_are_being_changed_is_never_tidied_away(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.outfit.items else None)
    srv = lab.serve(build, max_pieces=2, workers=2)
    old = srv.make(name="old", sketch=kit.drawing("the old piece"))
    build.wait_started()
    finish = in_background(lambda: srv.add_item(old["id"], "sword", kit.drawing("old sword")))
    build.wait_started()
    newer = [srv.make(name=f"new{index}")["id"] for index in range(4)]  # from the second on, each would push the old piece out
    # (whether the piece that cannot be removed counts as one of the two that
    # are kept is not said: two or three pieces are left)
    kit.until(lambda: len(srv.listing()) <= 3, 5, what="the finished pieces in between to be tidied away")
    time.sleep(0.3)
    listed = [doc["id"] for doc in srv.listing()]
    assert old["id"] in listed, "a piece whose items are being changed was tidied away"
    assert newer[-1] in listed and set(listed) <= {old["id"], *newer}
    assert same(srv.doc(old["id"]), old) and srv.get(old["files"]["glb"]).status == 200
    assert srv.drawings(old["id"])["base"] == kit.drawing("the old piece")
    gate.set()
    answer = finish()
    assert answer.status == 200 and answer.json()["revision"] == 1, f"the change must come through: {answer!r}"


def test_S10_the_three_item_addresses_need_the_password(lab, kit):
    with kit.printed_output() as printed:
        srv = lab.serve(token=PASSWORD)
        doc = srv.make(name="guarded")
        doc = srv.wear(doc["id"], "sword", kit.drawing("sword"))
        before = snapshot(srv, doc["id"])
        intruder = kit.drawing("an intruder's drawing")
        lab.track(intruder)
        requests = [
            ("POST", f"/api/pieces/{doc['id']}/items", {"id": "intruder", "drawing": kit.b64(intruder)}),
            ("PATCH", f"/api/pieces/{doc['id']}/items/sword", {"drawing": kit.b64(intruder), "hidden": True}),
            ("DELETE", f"/api/pieces/{doc['id']}/items/sword", None),
            ("POST", f"/api/pieces/{UNKNOWN_ID}/items", {"id": "intruder", "drawing": kit.b64(intruder)}),
            ("DELETE", f"/api/pieces/{UNKNOWN_ID}/items/sword", None),
            ("PATCH", f"/api/pieces/{doc['id']}/items/no-such-item", {"x": 0.1}),
        ]
        for method, address, payload in requests:
            for given in [None, "Bearer not-the-password", *near_misses(PASSWORD, kit)[:12]]:
                body = None if payload is None else json.dumps(payload).encode()
                answer = srv.call(method, address, auth=given, body=body, headers=None if body is None else JSON_HEADERS, early=True)
                assert answer.status == 401, f"{method} {address} with Authorization {given!r}: {answer!r}"
                assert (answer.header("WWW-Authenticate") or "").split(" ")[0] == "Bearer"
                kind_of(answer)
        # nothing was done
        assert srv.build.count == 2
        assert_as_before(srv, doc["id"], before, "requests without the password were refused")
        assert_kept_nowhere(lab, intruder, "S10/S12: the request it came with was refused")
        # with the password all three work
        assert srv.wear(doc["id"], "shield", kit.drawing("shield"))["revision"] == 2
        assert srv.change_item(doc["id"], "shield", hidden=True).status == 200
        assert srv.remove_item(doc["id"], "sword").status == 200
        for path in files_in(lab.root):
            assert PASSWORD.encode() not in path.read_bytes(), f"the password was written to {path.name}"
        srv.stop()
    assert PASSWORD not in printed.text(), "the password was printed"
    assert kit.b64(kit.drawing("shield"))[:48] not in printed.text(), "S18: a request body was printed"


def test_S16_item_requests_carry_the_cross_origin_header_when_it_is_switched_on(lab, kit):
    srv = lab.serve(allow_browser=True)
    doc = srv.make(name="shared")
    answers = [
        srv.add_item(doc["id"], "sword", kit.drawing("sword")), srv.change_item(doc["id"], "sword", x=0.2),
        srv.change_item(doc["id"], "sword"), srv.add_item(doc["id"], "sword"), srv.remove_item(doc["id"], "nope"),
        srv.remove_item(doc["id"], "sword"), srv.call("GET", f"/api/pieces/{doc['id']}/items"),
    ]
    assert [answer.status for answer in answers] == [200, 200, 400, 409, 404, 200, 405]
    for answer in answers:  # (every answer is also checked on arrival - see conftest)
        assert answer.header("Access-Control-Allow-Origin") == "*"
    for method in ("POST", "PATCH", "DELETE"):
        answer = srv.call("OPTIONS", f"/api/pieces/{doc['id']}/items/sword",
                          headers={"Origin": "http://game.example", "Access-Control-Request-Method": method,
                                   "Access-Control-Request-Headers": "authorization, content-type"})
        assert answer.status == 204 and answer.body == b""
        methods = (answer.header("Access-Control-Allow-Methods") or "").upper()
        assert methods.strip() == "*" or method in {part.strip() for part in methods.split(",")}, f"a page elsewhere must be allowed to {method}: {methods!r}"
    assert srv.build.count == 4, "a preflight must not change anything"


def test_S17_every_answer_to_an_item_request_is_json(dressed, kit):
    srv = dressed
    srv.state["error"] = lambda request: SketchInputError("unreadable") if "bad" in {item.id for item in request.outfit.items} else None
    answers = [
        (srv.add_item(srv.pid, "helmet", kit.drawing("helmet")), 200), (srv.change_item(srv.pid, "helmet", x=0.1), 200),
        (srv.remove_item(srv.pid, "helmet"), 200), (srv.add_item(srv.pid, "bad"), 422), (srv.add_item(srv.pid, "sword"), 409),
        (srv.add_item(srv.pid, "x", nope=1), 400), (srv.remove_item(srv.pid, "nope"), 404), (srv.change_item(srv.pid, "sword"), 400),
        (srv.call("GET", f"/api/pieces/{srv.pid}/items/sword"), 405), (srv.call("POST", f"/api/pieces/{srv.pid}/items", headers=JSON_HEADERS), 411),
        (srv.call("PATCH", f"/api/pieces/{srv.pid}/items/sword", body=b"{}", headers={"Content-Type": "text/plain"}, early=True), 415),
        (srv.add_item(UNKNOWN_ID, "sword"), 404),
    ]
    for answer, status in answers:
        assert answer.status == status, repr(answer)
        assert answer.content_type == "application/json", f"{status}: Content-Type is {answer.content_type!r}"
        if status == 200:
            PieceDocument.model_validate(answer.json())
        else:
            kind_of(answer)


# --------------------------------------------------------------------------
# S14  restart, with items
# --------------------------------------------------------------------------
def test_S14_after_a_restart_items_and_revision_are_back_and_the_piece_can_be_changed_again(lab, kit):
    upload = kit.drawing("kept across a restart", 700)
    first = lab.serve(model=OLLAMA)
    made = first.make(**FULL_REQUEST, sketch=upload)
    original = first.build.last()
    first.wear(made["id"], "sword", kit.drawing("sword"), placement="beside", x=0.9, rotate_deg=-45)
    first.wear(made["id"], "cape", kit.drawing("cape"), placement="behind", hidden=True, thickness="flat")
    done = first.change_item(made["id"], "sword", scale=0.6).json()
    served = first.served(done)
    first.stop()

    second = lab.serve(model=OLLAMA)
    again = second.doc(done["id"])
    assert same(again, done), "after a restart the piece is known again, with its items and revision"
    assert again["revision"] == 3 and [item["id"] for item in again["items"]] == ["sword", "cape"]
    assert same(second.listing(), [done])
    assert second.served(again) == served
    assert second.build.count == 0, "knowing a piece again must not build it again"

    newer = kit.drawing("a new cape")
    answer = second.change_item(done["id"], "cape", newer, hidden=False)
    assert answer.status == 200, f"a piece that still has its drawings and base recipe can be changed after a restart: {answer!r}"
    doc = answer.json()
    assert doc["revision"] == 4
    sword, cape = items_of(done)
    assert items_of(doc) == (sword, cape.model_copy(update={"hidden": False}))
    seen = second.build.last()
    request = seen.request
    folder = (second.data / done["id"]).resolve()
    assert second.build.count == 1 and seen.problem is None
    assert Path(os.path.abspath(request.sketch)).resolve() == folder / DRAWINGS_DIR / "base" and seen.sketch_bytes == upload
    assert Path(os.path.abspath(request.out_dir)).resolve() == folder / "r4" and seen.out_dir_existed is False
    assert Path(os.path.abspath(request.recipe_file)).resolve() == folder / BASE_RECIPE_FILE
    assert Recipe.model_validate_json(seen.recipe_text) == original.report.recipe
    assert seen.item_bytes == {"sword": kit.drawing("sword"), "cape": newer}
    assert request.outfit == Outfit(revision=4, items=items_of(doc))
    assert request.model.kind is BackendKind.NONE
    # S20: "... are those of the request that made the piece" - also after a restart
    assert (request.description, request.name) == (FULL_REQUEST["description"], "dragon_7-b")
    assert (request.height_mm, request.mesh_step, request.sprite_frames) == (62.5, 3, 8)
    assert request.formats == (ExportFormat.OBJ, ExportFormat.GLB)
    assert request.sketch_options == original.request.sketch_options
    assert second.remove_item(done["id"], "sword").status == 200
    assert second.wear(done["id"], "sword", kit.drawing("sword again"))["revision"] == 6
    assert second.delete(f"/api/pieces/{done['id']}").status == 204
    assert not (second.data / done["id"]).exists()
    assert_kept_nowhere(lab, upload, "S7: the piece was removed after a restart")


@pytest.mark.parametrize("what", LOSSES[:3])
def test_S14_S23_after_a_restart_a_piece_whose_drawings_or_base_recipe_are_gone_is_known_but_not_changeable(lab, kit, what):
    first = lab.serve()
    made = first.make(name="knight", sketch=kit.drawing("the knight"))
    done = first.wear(made["id"], "sword", kit.drawing("sword"))
    done = first.wear(made["id"], "shield", kit.drawing("shield"))
    served = first.served(done)
    first.stop()
    first.pid = done["id"]
    lose(first, what)

    second = lab.serve()
    assert same(second.doc(done["id"]), done), "the piece itself is known again"
    assert second.served(done) == served, "... and still hands out its files"
    for name, call in three_changes(second, done["id"], kit):
        answer = call()
        assert answer.status == 409 and kind_of(answer) == "NotChangeable", f"{name} when {what} is gone: {answer!r}"
    assert second.build.count == 0, "build must not be called"
    assert same(second.doc(done["id"]), done) and second.served(done) == served
    assert_refused_pictures_are_not_kept(lab, kit)
    assert second.delete(f"/api/pieces/{done['id']}").status == 204


def test_S14_a_folder_in_the_documented_layout_is_known_with_its_items_and_never_breaks_the_server(lab, kit):
    # The contract lists what is kept in a piece's folder (piece.json, r<N>/,
    # drawings/, base_recipe.json) but not where the settings of the request
    # that made the piece are remembered across a restart.  So for a folder
    # written by hand in exactly the documented layout both answers pass: the
    # change is made, or the piece is "NotChangeable".
    data = lab.data
    worn = (Item(id="sword", placement=Placement.BESIDE, x=0.8), Item(id="cape", placement=Placement.BEHIND, hidden=True))
    dressed_doc = plant_piece(data, "p00000000000000d1", name="dressed", revision=5, items=worn, created="2026-03-01T08:30:00Z")
    bare_doc = plant_piece(data, "p00000000000000b2", name="bare", drawings=False, base_recipe=False)
    srv = lab.serve()
    assert same(srv.doc(dressed_doc["id"]), dressed_doc), "a piece is known again with its items and revision"
    assert srv.doc(dressed_doc["id"])["revision"] == 5 and [item["id"] for item in srv.doc(dressed_doc["id"])["items"]] == ["sword", "cape"]
    assert srv.get(dressed_doc["files"]["glb"]).body == b"glTF planted p00000000000000d1", "the files are those of r<revision>"
    with zipfile.ZipFile(io.BytesIO(srv.get(dressed_doc["bundle"]).body)) as archive:
        assert archive.namelist() == ["dressed.glb"]
    for address in drawing_addresses(dressed_doc["id"], bare_doc["id"], srv.data)[::7]:
        answer = srv.get(address.replace(" ", "%20"))
        assert answer.status in (404, 405) and b"PLANTED-" not in answer.body, f"GET {address[:150]}: {answer!r}"

    # without drawings and base recipe: known, served, not changeable
    answer = srv.add_item(bare_doc["id"], "sword", kit.drawing("sword"))
    assert answer.status == 409 and kind_of(answer) == "NotChangeable", repr(answer)
    assert same(srv.doc(bare_doc["id"]), bare_doc) and srv.get(bare_doc["files"]["glb"]).status == 200
    assert srv.build.count == 0

    # with them: changed (then by the rules of S20), or NotChangeable
    answer = srv.change_item(dressed_doc["id"], "sword", x=0.2)
    if answer.status == 200:
        seen = srv.build.last()
        assert answer.json()["revision"] == 6 and seen.problem is None
        assert seen.sketch_bytes == PLANTED_BASE
        assert seen.item_bytes == {"sword": planted_drawing("sword"), "cape": planted_drawing("cape")}
        assert Recipe.model_validate_json(seen.recipe_text) == Recipe(subject="planted")
        assert Path(seen.request.out_dir).name == "r6" and seen.request.name == "dressed"
        assert seen.request.outfit == Outfit(revision=6, items=(worn[0].model_copy(update={"x": 0.2}), worn[1]))
    else:
        assert answer.status == 409 and kind_of(answer) == "NotChangeable", repr(answer)
        assert same(srv.doc(dressed_doc["id"]), dressed_doc) and srv.build.count == 0
    assert srv.alive()


def test_S14_what_an_interrupted_change_left_behind_is_forgotten(lab, kit):
    first = lab.serve()
    made = first.make(name="knight", sketch=kit.drawing("the knight"))
    done = first.wear(made["id"], "sword", kit.drawing("sword"))
    served = first.served(done)
    first.stop()
    # what a change that was being rebuilt when the server stopped may leave:
    # a half-written folder for the next revision and the drawing it came with
    folder = lab.data / done["id"]
    (folder / "r2").mkdir()
    (folder / "r2" / "knight.glb").write_bytes(b"glTF HALF-WRITTEN")
    (folder / "r2" / "ghost.bin").write_bytes(b"HALF-WRITTEN leftovers")
    (folder / DRAWINGS_DIR / "item-ghost").write_bytes(b"HALF-WRITTEN ghost drawing " + bytes(range(64)))

    second = lab.serve()
    assert same(second.doc(done["id"]), done), "the piece is as it was before the interrupted change"
    assert second.served(done) == served
    for body in second.served(done).values():
        assert b"HALF-WRITTEN" not in body
    for address in (f"/api/pieces/{done['id']}/files/ghost.bin", f"/api/pieces/{done['id']}/items/ghost"):
        answer = second.call("GET" if "files" in address else "DELETE", address)
        assert answer.status == 404, f"{address}: {answer!r}"
    doc = second.wear(done["id"], "shield", kit.drawing("shield"))
    assert doc["revision"] == 2 and [item["id"] for item in doc["items"]] == ["sword", "shield"]
    assert second.build.last().item_bytes == {"sword": kit.drawing("sword"), "shield": kit.drawing("shield")}
    for key, body in second.served(doc).items():
        assert b"HALF-WRITTEN" not in body, f"{key} holds leftovers of the interrupted change"
    listed = sorted(address.rsplit("/", 1)[1] for address in doc["files"].values())
    with zipfile.ZipFile(io.BytesIO(second.get(doc["bundle"]).body)) as archive:
        assert sorted(archive.namelist()) == listed


def test_S14_a_change_that_is_being_rebuilt_when_the_server_stops_leaves_a_whole_piece(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=lambda request: gate if request.outfit.items else None)
    first = lab.serve(build)
    made = first.make(name="knight")
    build.wait_started()
    finish = in_background(lambda: first.add_item(made["id"], "sword", kit.drawing("sword"), check=False))
    build.wait_started()
    gate.set()  # stop() may let the running rebuild finish or abandon it
    first.stop()
    try:
        finish(15)
    except Exception:  # noqa: BLE001 - the caller may have been cut off by the shutdown
        pass
    second = lab.serve()
    doc = second.doc(made["id"])
    assert doc["status"] == "done"
    assert (doc["revision"], [item["id"] for item in doc["items"]]) in ((0, []), (1, ["sword"])), "either the change was made or it was not"
    served = second.served(doc)
    assert revision_dirs(second, made["id"]) >= {f"r{doc['revision']}"}
    for key, address in doc["files"].items():
        assert served[key] == (second.files_dir(doc) / address.rsplit("/", 1)[1]).read_bytes()
    health = second.health()
    assert (health["queued"], health["running"]) == (0, 0)
    answer = second.add_item(made["id"], "shield", kit.drawing("shield"))
    assert answer.status == 200 and answer.json()["revision"] == doc["revision"] + 1, repr(answer)


# --------------------------------------------------------------------------
# S15  the page, S18  the log
# --------------------------------------------------------------------------
def test_S15_the_page_lets_a_person_put_items_on_a_piece_and_take_them_off(lab):
    srv = lab.serve()
    page = srv.get("/").body.decode("utf-8")
    lowered = page.lower()
    assert "http://" not in lowered and "https://" not in lowered, "the page may still not name any other address"
    assert "item" in lowered, "the page must say something about items"
    assert "/items" in page, "the page must send item requests to the server"
    assert "DELETE" in page, "taking an item off is a DELETE request - the page must be able to send one"
    pickers = re.findall(r"""<input[^>]*type\s*=\s*["']?file""", lowered)
    assert len(pickers) >= 2 or "createelement" in lowered, "a person must be able to pick a picture for an item (besides the sketch)"
    offered = [placement.value for placement in Placement if re.search(rf"\b{placement.value}\b", lowered)]
    assert len(offered) >= 3, f"a person must be able to say how the item is worn; the page offers only {offered}"


# --------------------------------------------------------------------------
# The contract's own models for items, and their agreement with server.yaml
# --------------------------------------------------------------------------
def test_models_an_item_request_reads_the_drawing_as_base64_and_has_the_defaults_of_an_item(kit):
    raw = bytes(range(256))
    request = ItemRequest.model_validate_json(json.dumps({"id": "sword", "drawing": kit.b64(raw)}))
    assert request.drawing == raw
    plain = Item(id="sword")
    for field in ITEM_FIELDS:
        assert getattr(request, field) == getattr(plain, field), f"{field}: the default differs from contracts/items.py"
    assert set(ItemRequest.model_fields) == {"id", "drawing", *ITEM_FIELDS}
    assert set(ItemChange.model_fields) == {"drawing", *ITEM_FIELDS}
    assert set(Item.model_fields) == {"id", *ITEM_FIELDS}
    assert ITEM_FIELDS == ("placement", "x", "y", "scale", "rotate_deg", "flip", "thickness", "hidden")
    assert ItemRequest.model_validate_json(request.model_dump_json()) == request
    for extra in ("path", "sketch", "name", "out_dir"):
        with pytest.raises(ValidationError):
            ItemRequest.model_validate_json(json.dumps({"id": "sword", "drawing": "aGk=", extra: "x"}))
    for body in ({}, {"id": "sword"}, {"drawing": "aGk="}, {"id": "sword", "drawing": ""}, {"id": "x" * 41, "drawing": "aGk="},
                 {"id": "../x", "drawing": "aGk="}, {"id": "CON", "drawing": "aGk="}, {"id": "sword\n", "drawing": "aGk="}):
        with pytest.raises(ValidationError):
            ItemRequest.model_validate_json(json.dumps(body))
    assert ItemRequest.model_validate_json(json.dumps({"id": "x" * 40, "drawing": "aGk="})).id == "x" * 40
    assert (MAX_ITEM_ID_CHARS, MAX_ITEMS, DRAWINGS_DIR, BASE_RECIPE_FILE, OUTFIT_FILE) == (40, 12, "drawings", "base_recipe.json", "outfit.json")


def test_models_an_item_change_needs_at_least_one_field_and_null_means_leave_it():
    for body in ("{}", '{"x": null}', '{"drawing": null, "placement": null, "hidden": null}'):
        with pytest.raises(ValidationError):
            ItemChange.model_validate_json(body)
    for body, field, value in (('{"hidden": false}', "hidden", False), ('{"flip": false}', "flip", False), ('{"x": 0}', "x", 0.0),
                               ('{"rotate_deg": 0}', "rotate_deg", 0.0), ('{"drawing": "aGk="}', "drawing", b"hi"),
                               ('{"placement": "erase"}', "placement", Placement.ERASE), ('{"thickness": "flat"}', "thickness", Thickness.FLAT)):
        change = ItemChange.model_validate_json(body)
        assert getattr(change, field) == value
        assert [name for name in ItemChange.model_fields if getattr(change, name) is not None] == [field]
    for body in ('{"id": "other"}', '{"x": 0.5, "id": "other"}', '{"x": 2.5}', '{"scale": 0}', '{"drawing": ""}', '{"placement": "inside"}'):
        with pytest.raises(ValidationError):
            ItemChange.model_validate_json(body)


def test_models_a_piece_document_carries_revision_and_items():
    base = dict(id="p0123456789abcdef", name="x", status="done", created="2026-01-01T00:00:00Z")
    document = PieceDocument(**base, revision=3, items=[{"id": "sword", "placement": "behind"}, {"id": "cape", "hidden": True}])
    assert document.items == (Item(id="sword", placement=Placement.BEHIND), Item(id="cape", hidden=True))
    assert PieceDocument.model_validate_json(document.model_dump_json()) == document
    for bad in ({"revision": -1}, {"revision": "three"}, {"items": [{"id": "../x"}]}, {"items": [{"id": "sword", "drawing": "aGk="}]},
                {"items": [{"placement": "front"}]}, {"items": "sword"}, {"items": [{"id": "sword", "x": 5}]}):
        with pytest.raises(ValidationError):
            PieceDocument(**base, **bad)


def test_yaml_item_patterns_enums_and_limits_are_those_of_the_models(spec):
    schemas = spec.schemas
    pattern = SAFE_NAME_PATTERN.replace("{0,63}", "{0,%d}" % (MAX_ITEM_ID_CHARS - 1))
    assert pattern != SAFE_NAME_PATTERN
    item_id = next(part for part in spec.doc["paths"]["/api/pieces/{id}/items/{item_id}"]["parameters"] if part.get("name") == "item_id")
    assert item_id["schema"]["pattern"] == schemas["Item"]["properties"]["id"]["pattern"] == schemas["ItemRequest"]["properties"]["id"]["pattern"] == pattern
    limits = {"x": (-1, 2), "y": (-1, 2), "scale": (0.05, 4), "rotate_deg": (-360, 360)}
    defaults = {"placement": "front", "x": 0.5, "y": 0.5, "scale": 1, "rotate_deg": 0, "flip": False, "hidden": False}
    for name, model in (("Item", Item), ("ItemRequest", ItemRequest), ("ItemChange", ItemChange)):
        properties = schemas[name]["properties"]
        model_schema = model.model_json_schema()["properties"]
        assert properties["placement"]["enum"] == [placement.value for placement in Placement], name
        assert properties["thickness"]["enum"] == [thickness.value for thickness in Thickness], name
        assert properties["thickness"]["nullable"] is True, name
        for field, (low, high) in limits.items():
            assert (properties[field]["type"], properties[field]["minimum"], properties[field]["maximum"]) == ("number", low, high), f"{name}.{field}"
            numeric = model_schema[field] if "minimum" in model_schema[field] else next(
                part for part in model_schema[field]["anyOf"] if part.get("type") == "number"
            )
            assert (numeric["minimum"], numeric["maximum"]) == (low, high), f"{name}.{field}: limits differ between server.yaml and the model"
        for field in ("flip", "hidden"):
            assert properties[field]["type"] == "boolean", f"{name}.{field}"
        if name == "ItemChange":
            assert all(entry.get("nullable") is True for entry in properties.values()), "in a change every field may be null (= leave it)"
            assert not any("default" in entry for entry in properties.values()), "a change has no defaults: what is left out stays"
        else:
            for field, value in defaults.items():
                assert properties[field]["default"] == value, f"{name}.{field}: default"
                assert model.model_fields[field].default == value, f"{name}.{field}: default of the model"
            assert "default" not in properties["thickness"] and model.model_fields["thickness"].default is None
    for name in ("ItemRequest", "ItemChange"):
        drawing = schemas[name]["properties"]["drawing"]
        assert (drawing["type"], drawing["format"]) == ("string", "byte"), f"{name}.drawing travels as base64 text"
    assert "drawing" not in schemas["Item"]["properties"], "what a document says about an item never includes its drawing"
    document = schemas["PieceDocument"]["properties"]
    assert (document["revision"]["type"], document["revision"]["minimum"]) == ("integer", 0)
    assert document["items"] == {**document["items"], "type": "array", "items": {"$ref": "#/components/schemas/Item"}}
    for key in ("base_recipe", "outfit"):
        assert key in document["files"]["description"], f"the yaml must list the file key {key}"
    for kind in ("ItemExists", "TooManyItems", "NotChangeable", "NotReady", "Busy"):
        assert kind in schemas["PieceError"]["properties"]["kind"]["description"]


ITEM_SAMPLES = [
    {"id": "sword", "drawing": "aGk="}, {"id": "s", "drawing": "aGk=", "placement": "erase", "x": -1, "y": 2, "scale": 0.05, "rotate_deg": 360},
    {"id": "x" * 40, "drawing": "aGk=", "thickness": None, "flip": True, "hidden": True}, {"id": "x" * 41, "drawing": "aGk="},
    {"id": "sword"}, {"drawing": "aGk="}, {}, {"id": "sword", "drawing": "aGk=", "x": 2.5}, {"id": "sword", "drawing": "aGk=", "scale": 0.01},
    {"id": "sword", "drawing": "aGk=", "placement": "inside"}, {"id": "sword", "drawing": "aGk=", "thickness": "fat"},
    {"id": "../sword", "drawing": "aGk="}, {"id": "sw ord", "drawing": "aGk="}, {"id": "sword", "drawing": "aGk=", "path": "x"},
    {"id": "sword", "drawing": "aGk=", "flip": "yes please"}, {"id": 5, "drawing": "aGk="}, {"id": "sword", "drawing": 5},
    {"id": "sword", "drawing": "aGk=", "rotate_deg": -360.5}, {"id": "-sword", "drawing": "aGk="}, {"id": "sword", "drawing": "aGk=", "y": "top"},
]
CHANGE_SAMPLES = [
    {"x": 0.5}, {"hidden": True}, {"drawing": "aGk="}, {"placement": "behind", "thickness": "round", "flip": False}, {"x": None, "y": 1},
    {}, {"x": 2.5}, {"scale": 5}, {"placement": "inside"}, {"thickness": "fat"}, {"id": "other"}, {"path": "x"}, {"flip": "yes please"},
    {"rotate_deg": 361}, {"drawing": 5}, {"y": "top"},
]


@pytest.mark.parametrize("name, model, samples", [("ItemRequest", ItemRequest, ITEM_SAMPLES), ("ItemChange", ItemChange, CHANGE_SAMPLES)], ids=["ItemRequest", "ItemChange"])
def test_yaml_and_models_accept_and_refuse_the_same_item_bodies(spec, name, model, samples):
    for body in samples:
        try:
            model.model_validate_json(json.dumps(body))
            accepted = True
        except ValidationError:
            accepted = False
        problems = spec.problems(body, name)
        assert (problems == []) == accepted, f"{name} {body}: the model {'accepts' if accepted else 'refuses'} it, server.yaml says {problems or 'fine'}"
