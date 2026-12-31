"""Contract tests for ``sketch2piece.server`` (black box).

Written from contracts/server.py, contracts/server.yaml and
contracts/pipeline.py only.  A stand-in ``build`` function plays the pipeline;
the server is reached the way any program on the network reaches it: plain
web requests, here always to 127.0.0.1 on a port chosen by the system.

Every rule S1 - S18 has at least one test carrying its number.  On top of
what each test checks itself, every answer is held to the rules that apply to
all answers (see conftest.py): no server folder in it, no password in it, no
traceback, errors are JSON error documents, cross-origin header only when
switched on.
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
from contracts.pipeline import BlenderMode, BuildRequest, PipelineInputError, RecipeOrigin
from contracts.recipe import BaseShape, Build, Layer, Part, Recipe, Style, Tuning
from contracts.server import (
    API_VERSION,
    DEFAULT_PORT,
    DEFAULT_TOKEN_ENV,
    HIDDEN_FILE_KEYS,
    PIECE_DOCUMENT_FILE,
    PIECE_ID_PATTERN,
    ErrorDocument,
    HealthDocument,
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
    "--model-url", "--no-image", "--think", "--api-key-env", "--blender", "--blender-path",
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


def plant_piece(data: Path, pid: str, *, name: str = "planted", status: str = "done", created: str = "2026-01-05T10:00:00Z", files=None) -> dict:
    """Write a piece folder by hand, the way an earlier run of the server
    would have left it: ``<data>/<id>/`` with its files and piece.json."""
    folder = data / pid
    folder.mkdir(parents=True)
    if status == "done":
        files = files if files is not None else {"glb": (f"{name}.glb", b"glTF planted " + pid.encode())}
        for filename, content in files.values():
            (folder / filename).write_bytes(content)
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
    assert Path(request.out_dir).resolve() == (srv.data / doc["id"]).resolve()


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
    assert out_dirs == [(srv.data / pid).resolve() for pid in ids]


def test_S2_sketch_file_holds_exactly_the_sent_bytes_and_is_gone_afterwards(lab, kit):
    upload = b"UPLOAD-" + bytes(range(256)) * 40 + b"\x00\xff\r\n\x1a-END"
    srv = lab.serve()
    doc = srv.make(sketch=upload)
    seen = srv.build.last()
    assert seen.sketch_bytes == upload, "the temporary sketch file must hold exactly the bytes that were sent"
    kit.until(lambda: not seen.sketch_path.exists(), 3, what="the temporary sketch file to be removed when the build has ended")
    piece_folder = (srv.data / doc["id"]).resolve()
    assert piece_folder not in Path(os.path.abspath(seen.sketch_path)).resolve().parents, "the sketch file must lie outside the piece's folder"
    # S12: the server keeps the results, not the upload - nowhere.
    kit.until(lambda: files_in(lab.tmp) == [], 3, what=f"the temporary folder to be empty (left behind: {files_in(lab.tmp)})")
    for path in files_in(lab.root):
        assert upload[:64] not in path.read_bytes(), f"the uploaded picture was kept in {path.name}"


@pytest.mark.parametrize("error", [SketchInputError("not a picture"), RuntimeError("boom")], ids=["project-error", "other-error"])
def test_S2_temporary_files_are_removed_when_the_build_raises(lab, kit, error):
    srv = lab.serve(lab.builder(error=error))
    answer = srv.post({"recipe": Recipe(subject="x").model_dump(mode="json")})
    assert answer.status in (422, 500)
    seen = srv.build.last()
    assert seen.sketch_bytes == kit.SKETCH, "the sketch must have been readable while build ran"
    assert seen.recipe_path is not None
    kit.until(lambda: not seen.sketch_path.exists() and not seen.recipe_path.exists(), 3, what="the temporary files to be removed")
    kit.until(lambda: files_in(lab.tmp) == [], 3, what="the temporary folder to be empty")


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
    kit.until(lambda: not seen.recipe_path.exists(), 3, what="the temporary recipe file to be removed when the build has ended")
    kit.until(lambda: files_in(lab.tmp) == [], 3, what="the temporary folder to be empty")
    assert doc["recipe_origin"] == "file"
    assert Recipe.model_validate(doc["recipe"]) == recipe


def test_S2_use_model_false_means_the_no_model_default(lab):
    srv = lab.serve(model=OLLAMA)
    srv.make(name="plain", use_model=False)
    assert srv.build.for_name("plain").request.model.kind is BackendKind.NONE
    srv.make(name="smart", use_model=True)
    assert srv.build.for_name("smart").request.model == OLLAMA


def test_S2_temporary_files_live_exactly_as_long_as_the_build(lab, kit):
    gate = lab.gate()
    build = lab.builder(gate=gate)
    srv = lab.serve(build)
    answer = srv.post({"wait": False, "recipe": Recipe().model_dump(mode="json")})
    assert answer.status == 202
    build.wait_started()
    seen = build.last()
    assert seen.sketch_path.exists() and seen.recipe_path.exists(), "the temporary files must be there while build runs"
    gate.set()
    srv.wait_for(answer.json()["id"])
    kit.until(lambda: not seen.sketch_path.exists() and not seen.recipe_path.exists(), 5, what="the temporary files to be removed")
    kit.until(lambda: files_in(lab.tmp) == [], 5, what="the temporary folder to be empty")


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
    folder = srv.data / doc["id"]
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
    folder = srv.data / doc["id"]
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
    answer = srv.delete(f"/api/pieces/{gone['id']}")
    assert answer.status == 204 and answer.body == b""
    assert not (srv.data / gone["id"]).exists(), "the piece's folder must be removed"
    assert srv.get(f"/api/pieces/{gone['id']}").status == 404
    assert srv.get(gone["files"]["glb"]).status == 404
    assert srv.get(gone["bundle"]).status == 404
    assert srv.delete(f"/api/pieces/{gone['id']}").status == 404
    assert [doc["id"] for doc in srv.listing()] == [kept["id"]]
    assert srv.health()["pieces"] == 1
    assert srv.get(kept["files"]["glb"]).status == 200, "other pieces are untouched"
    assert srv.piece_dirs() == {kept["id"]}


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
    beta = (srv.data / second / "beta.glb").read_bytes()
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
    for address in ("/", "/api/health", "/api/pieces", f"/api/pieces/{doc['id']}", f"/api/pieces/{UNKNOWN_ID}/files/x.glb", "/no/such/address"):
        answer = srv.call("OPTIONS", address, headers={"Origin": "http://game.example", "Access-Control-Request-Method": "POST",
                                                        "Access-Control-Request-Headers": "authorization, content-type"})
        assert answer.status == 204 and answer.body == b"", f"OPTIONS {address}: {answer!r}"
        assert answer.header("Access-Control-Allow-Origin") == "*"
        methods = (answer.header("Access-Control-Allow-Methods") or "").upper()
        assert methods.strip() == "*" or {"GET", "POST", "DELETE"} <= {part.strip() for part in methods.split(",")}, methods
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
    for forbidden in (PASSWORD, wrong, "BODY-MARKER", "nobody may read", sketch_text[:48]):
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
                   "--token-env", "S2P_MAIN_TEST_PW"),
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
# The contract's own data models, and their agreement with server.yaml
# ==========================================================================
def test_models_serverconfig_defaults_are_the_safe_ones():
    config = ServerConfig()
    assert config.host == "127.0.0.1", "by default only this computer may reach the server"
    assert config.port == DEFAULT_PORT == 8765
    assert config.data_dir == Path("served")
    assert config.token_env == DEFAULT_TOKEN_ENV == "SKETCH2PIECE_TOKEN"
    assert config.allow_browser is False
    assert config.model == ModelConfig() and config.model.kind is BackendKind.NONE
    assert config.blender is BlenderMode.AUTO and config.blender_path is None
    assert config.max_body_bytes == 16 * 1024 * 1024
    assert (config.workers, config.max_queue, config.max_pieces, config.max_wait_s) == (1, 16, 200, 600.0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("host", ""), ("host", "bad host"), ("host", "a/b"), ("host", "a\\b"), ("host", "user@host"), ("host", "host?x"),
        ("host", "host#x"), ("host", "host\n"), ("host", "\x7f"), ("host", "h" * 256),
        ("port", -1), ("port", 65536), ("port", "http"),
        ("token_env", "not a name"), ("token_env", "1ABC"), ("token_env", ""), ("token_env", "A-B"), ("token_env", "A=B"),
        ("model", ModelConfig(kind="file", response_file=Path("reply.txt"))),
        ("max_body_bytes", 1023), ("max_body_bytes", 64 * 1024 * 1024 + 1),
        ("workers", 0), ("workers", 9), ("max_queue", -1), ("max_queue", 1001),
        ("max_pieces", 0), ("max_pieces", 100_001), ("max_wait_s", 0), ("max_wait_s", -1.0), ("max_wait_s", 3600.5),
        ("blender", "sometimes"), ("no_such_setting", 1),
    ],
    ids=lambda item: repr(item)[:24],
)
def test_models_serverconfig_refuses_unusable_settings(field, value):
    with pytest.raises(ValidationError):
        ServerConfig(**{field: value})


def test_models_serverconfig_accepts_the_edges_and_cannot_be_changed():
    config = ServerConfig(host="0.0.0.0", port=0, token_env=None, max_body_bytes=1024, workers=8, max_queue=0, max_pieces=1, max_wait_s=3600.0)
    assert (config.port, config.token_env, config.max_queue) == (0, None, 0)
    ServerConfig(port=65535, max_body_bytes=64 * 1024 * 1024, max_queue=1000, max_pieces=100_000, token_env="_X9")
    with pytest.raises(ValidationError):
        config.port = 1


def test_models_piecerequest_reads_the_sketch_as_base64_and_refuses_unknown_fields(kit):
    raw = bytes(range(256))
    request = PieceRequest.model_validate_json(json.dumps({"sketch": kit.b64(raw)}))
    assert request.sketch == raw
    assert (request.description, request.name, request.use_model, request.wait) == ("", "piece", True, True)
    assert (request.recipe, request.height_mm, request.mesh_step, request.sprites, request.work_size, request.formats) == (None,) * 6
    assert PieceRequest.model_validate_json(request.model_dump_json()) == request
    for extra in ("out_dir", "model_url", "blender_path", "response_file"):
        with pytest.raises(ValidationError):
            PieceRequest.model_validate_json(json.dumps({"sketch": "aGk=", extra: "x"}))
    with pytest.raises(ValidationError):
        PieceRequest.model_validate_json("{}")


def test_models_documents_hold_what_the_contract_says():
    with pytest.raises(ValidationError):
        PieceDocument(id="P0123456789abcdef", name="x", status="done", created="2026-01-01T00:00:00Z")
    for bad_id in ("p0123456789abcde", "p0123456789abcdef0", "p0123456789abcdeg", "p0123456789ABCDEF", "p0123456789abcdef\n", "", "../p0123456789abcd"):
        with pytest.raises(ValidationError):
            PieceDocument(id=bad_id, name="x", status="done", created="2026-01-01T00:00:00Z")
    document = PieceDocument(id="p0123456789abcdef", name="x", status="queued", created="2026-01-01T00:00:00Z")
    assert document.files == {} and document.bundle is None and document.error is None and document.warnings == ()
    assert [status.value for status in PieceStatus] == ["queued", "running", "done", "failed"]
    with pytest.raises(ValidationError):
        PieceError(kind="", message="x")
    with pytest.raises(ValidationError):
        PieceError(kind="k" * 81, message="x")
    with pytest.raises(ValidationError):
        PieceError(kind="k", message="m" * 2001)
    with pytest.raises(ValidationError):
        HealthDocument(version="1", auth_required=False, model="none", queued=-1, running=0, pieces=0)
    health = HealthDocument(version="1", auth_required=False, model="none", queued=0, running=0, pieces=0)
    assert (health.status, health.name, health.api_version, health.model_name) == ("ok", "sketch2piece", API_VERSION, None)
    assert PieceList(pieces=()).pieces == ()
    assert ErrorDocument(error=PieceError(kind="NotFound", message="no such piece")).error.kind == "NotFound"
    assert issubclass(ServerInputError, ServerError) and issubclass(ServerStartError, ServerError)
    assert issubclass(ServerError, Sketch2PieceError)
    assert HIDDEN_FILE_KEYS == ("report",) and PIECE_DOCUMENT_FILE == "piece.json"


def test_yaml_schemas_have_the_same_fields_as_the_models(spec):
    pairs = {
        "PieceRequest": PieceRequest, "PieceError": PieceError, "ErrorDocument": ErrorDocument,
        "PieceDocument": PieceDocument, "PieceList": PieceList, "HealthDocument": HealthDocument,
    }
    assert set(spec.schemas) == set(pairs)
    for name, model in pairs.items():
        schema = spec.schemas[name]
        assert schema["type"] == "object" and schema["additionalProperties"] is False, f"{name}: unknown fields must be refused"
        assert set(schema["properties"]) == set(model.model_fields), f"{name}: field names differ between server.yaml and server.py"
        needed = {field for field, info in model.model_fields.items() if info.is_required()}
        assert needed <= set(schema["required"]) <= set(model.model_fields), f"{name}: 'required' differs"
    assert spec.schemas["PieceRequest"]["required"] == ["sketch"]
    assert set(spec.schemas["PieceDocument"]["required"]) == {"id", "name", "status", "created"}
    assert set(spec.schemas["HealthDocument"]["required"]) == set(HealthDocument.model_fields) - {"model_name"}


def test_yaml_patterns_enums_and_limits_are_those_of_the_models(spec):
    request = spec.schemas["PieceRequest"]["properties"]
    document = spec.schemas["PieceDocument"]["properties"]
    health = spec.schemas["HealthDocument"]["properties"]
    assert spec.doc["components"]["parameters"]["PieceId"]["schema"]["pattern"] == PIECE_ID_PATTERN
    assert document["id"]["pattern"] == PIECE_ID_PATTERN
    assert request["name"]["pattern"] == SAFE_NAME_PATTERN
    assert document["status"]["enum"] == [status.value for status in PieceStatus]
    assert document["recipe_origin"]["enum"] == [origin.value for origin in RecipeOrigin]
    assert request["formats"]["items"]["enum"] == [fmt.value for fmt in ExportFormat]
    assert set(health["model"]["enum"]) == {kind.value for kind in BackendKind} - {"file"}
    assert health["api_version"]["enum"] == [API_VERSION]
    assert (health["status"]["enum"], health["name"]["enum"]) == (["ok"], ["sketch2piece"])
    assert request["sketch"] == {**request["sketch"], "type": "string", "format": "byte"}
    assert (request["description"]["maxLength"], request["description"]["default"]) == (10_000, "")
    assert (request["name"]["default"], request["use_model"]["default"], request["wait"]["default"]) == ("piece", True, True)
    limits = {"height_mm": (5, 500), "mesh_step": (1, 8), "sprites": (0, 64), "work_size": (16, 512)}
    model_schema = PieceRequest.model_json_schema()["properties"]
    for field, (low, high) in limits.items():
        assert (request[field]["minimum"], request[field]["maximum"]) == (low, high)
        numeric = next(part for part in model_schema[field]["anyOf"] if part.get("type") in ("number", "integer"))
        assert (numeric["minimum"], numeric["maximum"]) == (low, high), f"{field}: limits differ between server.yaml and server.py"
        assert request[field]["nullable"] is True
    assert spec.doc["servers"][0]["url"] == f"http://127.0.0.1:{DEFAULT_PORT}"
    assert DEFAULT_TOKEN_ENV in spec.doc["components"]["securitySchemes"]["password"]["description"]
    assert spec.doc["components"]["securitySchemes"]["password"] == {
        **spec.doc["components"]["securitySchemes"]["password"], "type": "http", "scheme": "bearer",
    }


def test_yaml_addresses_and_answers_are_those_of_the_rules(spec):
    paths = spec.doc["paths"]
    methods = {path: sorted(set(item) - {"parameters"}) for path, item in paths.items()}
    assert methods == {
        "/": ["get"],
        "/api/health": ["get"],
        "/api/pieces": ["get", "post"],
        "/api/pieces/{id}": ["delete", "get"],
        "/api/pieces/{id}/files/{filename}": ["get"],
        "/api/pieces/{id}/bundle.zip": ["get"],
    }
    assert spec.doc["security"] == [{"password": []}]
    assert paths["/"]["get"]["security"] == [] and paths["/api/health"]["get"]["security"] == [], "S10: these two never need the password"
    for path, item in paths.items():
        for method in methods[path]:
            if path not in ("/", "/api/health"):
                assert "security" not in item[method], f"{method} {path} must need the password"
                assert "401" in item[method]["responses"]
    assert set(paths["/api/pieces"]["post"]["responses"]) == {"201", "202", "400", "401", "411", "413", "415", "422", "500", "503"}
    assert set(paths["/api/pieces/{id}"]["delete"]["responses"]) == {"204", "401", "404", "409"}
    assert set(paths["/api/pieces/{id}/files/{filename}"]["get"]["responses"]) == {"200", "401", "404", "409"}
    assert set(paths["/api/pieces/{id}/bundle.zip"]["get"]["responses"]) == {"200", "401", "404", "409"}
    assert "Retry-After" in paths["/api/pieces"]["post"]["responses"]["503"]["headers"]
    assert "Location" in paths["/api/pieces"]["post"]["responses"]["201"]["headers"]
    assert "Location" in paths["/api/pieces"]["post"]["responses"]["202"]["headers"]
    assert "WWW-Authenticate" in spec.doc["components"]["responses"]["Unauthorized"]["headers"]
    for code in ("422", "500"):
        schema = paths["/api/pieces"]["post"]["responses"][code]["content"]["application/json"]["schema"]
        assert schema == {"$ref": "#/components/schemas/PieceDocument"}, "a failed build answers with the piece's document"


def test_yaml_checker_itself_notices_wrong_documents(spec):
    good = {"id": "p0123456789abcdef", "name": "x", "status": "done", "created": "2026-01-01T00:00:00Z"}
    assert spec.problems(good, "PieceDocument") == []
    assert spec.problems({**good, "id": "P0123456789ABCDEF"}, "PieceDocument")
    assert spec.problems({**good, "status": "finished"}, "PieceDocument")
    assert spec.problems({**good, "surprise": 1}, "PieceDocument")
    assert spec.problems({key: value for key, value in good.items() if key != "created"}, "PieceDocument")
    assert spec.problems({**good, "files": {"glb": 5}}, "PieceDocument")
    assert spec.problems({**good, "error": {"kind": "x"}}, "PieceDocument")
    assert spec.problems({"error": {"kind": "NotFound", "message": "no"}}, "ErrorDocument") == []
    assert spec.problems({"sketch": "aGk=", "mesh_step": 9}, "PieceRequest")
    assert spec.problems({"sketch": "aGk=", "out_dir": "x"}, "PieceRequest")
