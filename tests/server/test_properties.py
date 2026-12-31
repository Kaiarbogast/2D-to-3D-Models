"""Property-based tests for ``sketch2piece.server`` (black box, Hypothesis).

The boundary is hammered with generated input: valid requests in every
combination, requests that are wrong in every way the generator can think of,
arbitrary bytes on the wire, addresses built from trick fragments, passwords
that are nearly right, error messages stuffed with server folders, and random
sequences of making / failing / removing pieces checked against a small model
of what the server must then hold.  The same for the items a piece can wear
(contract revision 3): any item on any piece, item requests that are wrong in
any way, anything at all in place of an item id, and random sequences of
putting on / changing / redrawing / taking off checked against a model of the
outfit - with a constant eye on the drawings the server keeps, which no
address may ever hand out.  And (revision 3.1) data folders left behind in
every state the generator can think of, checked against the rule for what a
starting server removes, knows again or leaves untouched.

Hypothesis runs derandomised and without an example database, so every run
tries the same inputs.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import string
import urllib.parse
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, assume, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from contracts.common import RESERVED_NAMES, is_safe_name
from contracts.export import ExportFormat
from contracts.interpret import BackendKind, ModelConfig
from contracts.items import ITEM_FIELDS, MAX_ITEM_ID_CHARS, Item, Outfit, Placement
from contracts.pipeline import BASE_RECIPE_FILE, BuildRequest, RecipeOrigin
from contracts.recipe import BackMode, BaseShape, Recipe, Style, Thickness
from contracts.server import (
    BUILD_SETTINGS_FILE,
    DRAWINGS_DIR,
    MARKER_FILE,
    PIECE_DOCUMENT_FILE,
    PIECE_ID_PATTERN,
    ErrorDocument,
    HealthDocument,
    ItemChange,
    ItemRequest,
    PieceDocument,
    PieceError,
    PieceRequest,
    PieceStatus,
    ServerConfig,
)
from contracts.shape import ShapeStats
from contracts.sketch import SketchEmptyError, SketchInputError, SketchOptions
from sketch2piece.server import make_server  # noqa: F401 - the module under test must be importable

PASSWORD = "Pr0perty-pa55/word+=:~z"
OLLAMA = ModelConfig(kind="ollama", model="qwen-test:2b", url="http://127.0.0.1:9")
JSON_HEADERS = {"Content-Type": "application/json"}
LIMIT = 4096
STRANGER = "pfeedfacecafebeef"  # a folder named like a piece that no server ever made


def props(examples: int, shrink: bool = True):
    """``shrink=False`` for the tests where a failing try costs seconds of
    waiting and a smaller example would explain nothing more."""
    return settings(
        max_examples=examples,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=list(HealthCheck),
        print_blob=False,
        phases=list(Phase) if shrink else [Phase.explicit, Phase.reuse, Phase.generate],
    )


# --------------------------------------------------------------------------
# the servers these tests share
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(shared_lab, kit):
    lab = shared_lab
    state = {"template": None, "raise": None, "item_error": None}

    def error(request):
        if state["raise"] is not None:
            return state["raise"]
        template = state["template"]
        if template is None:
            return None
        sketch, out = Path(request.sketch), Path(request.out_dir)
        piece = out.parent  # <data>/<id>  (out_dir is <data>/<id>/r<revision>)
        pictures = [Path(picture) for picture in dict(request.item_pictures).values()]
        places = {
            "sketch": sketch,
            "out": out,
            "piece": piece,
            "data": piece.parent,
            "drawings": sketch.parent,
            "picture": pictures[0] if pictures else sketch,
            "recipe": Path(request.recipe_file) if request.recipe_file is not None else piece / BASE_RECIPE_FILE,
        }
        spelled = {}
        for name, place in places.items():
            spelled[name] = place
            spelled[name + "_posix"] = place.as_posix()
            spelled[name + "_repr"] = repr(str(place))
        return SketchInputError(template.format(**spelled))

    def item_error(request):
        return state["item_error"]

    # Every drawing these servers are given to keep is marked PRIVATE: none of
    # them may ever come back (S12).
    private = {name: kit.drawing("PRIVATE " + name) for name in ("alpha", "alpha's sword", "beta", "guarded", "guarded's sword", "leaky", "leaky's sword")}
    plain = lab.serve(model=OLLAMA, max_pieces=100_000)
    known = plain.wear(plain.make(name="alpha", sketch=private["alpha"])["id"], "sword", private["alpha's sword"])
    other = plain.make(name="beta", sketch=private["beta"])
    kept = {
        known["id"]: {"base": private["alpha"], "item-sword": private["alpha's sword"]},
        other["id"]: {"base": private["beta"]},
    }
    (plain.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    locked = lab.serve(token=PASSWORD, data=lab.root / "s2pdata_locked")
    small = lab.serve(max_body_bytes=LIMIT, data=lab.root / "s2pdata_small")
    leaky = lab.serve(lab.builder(error=error), data=lab.root / "s2pdata_leaky", max_pieces=100_000)
    items = lab.serve(lab.builder(error=item_error, light=True), data=lab.root / "s2pdata_items", max_pieces=100_000)
    return type("World", (), dict(
        lab=lab, kit=kit, plain=plain, known=known, other=other, kept=kept, private=private,
        locked=locked, small=small, leaky=leaky, items=items, state=state,
    ))


def guarded(world) -> str:
    """The one piece the server with a password looks after (made on first
    use; it wears one item); nothing in these tests may reach, change or
    remove it."""
    if not hasattr(world, "guarded_piece"):
        document = world.locked.make(name="guarded", sketch=world.private["guarded"])
        document = world.locked.wear(document["id"], "sword", world.private["guarded's sword"])
        world.guarded_piece = document["id"]
        world.guarded_doc = document
        world.guarded_file = document["files"]["glb"]
        world.guarded_kept = {"base": world.private["guarded"], "item-sword": world.private["guarded's sword"]}
        (world.locked.data / STRANGER / DRAWINGS_DIR).mkdir(parents=True)
        (world.locked.data / STRANGER / "guarded.glb").write_text("not the server's to hand out or remove", encoding="utf-8")
        (world.locked.data / STRANGER / DRAWINGS_DIR / "base").write_text("not the server's to hand out or remove", encoding="utf-8")
    return world.guarded_piece


def assert_guarded_untouched(world) -> None:
    srv = world.locked
    assert same(srv.doc(world.guarded_piece), world.guarded_doc), "nothing may be done to the piece"
    assert srv.drawings(world.guarded_piece) == world.guarded_kept, "a kept drawing was changed or removed"
    assert (srv.data / STRANGER / "guarded.glb").is_file(), "a folder the server did not make was removed"
    assert (srv.data / STRANGER / DRAWINGS_DIR / "base").is_file(), "a folder the server did not make was removed"


def wearer(world) -> str:
    """One piece wearing a sword on the items server (made on first use) for
    the tests that send it requests which are refused, or undone again."""
    if not hasattr(world, "wearer_piece"):
        document = world.items.make(name="wearer", sketch=world.kit.drawing("PRIVATE wearer"))
        world.wearer_piece = world.items.wear(document["id"], "sword", world.kit.drawing("PRIVATE wearer's sword"))["id"]
    return world.wearer_piece


def leaky_piece(world) -> str:
    """One piece wearing a sword on the server whose builds can be told to
    fail with server folders in the message (made on first use)."""
    if not hasattr(world, "leaky_doc"):
        document = world.leaky.make(name="wearer", sketch=world.private["leaky"])
        world.leaky_doc = world.leaky.wear(document["id"], "sword", world.private["leaky's sword"])
    return world.leaky_doc["id"]


def same(one, other) -> bool:
    """Two piece documents say the same (as the contract's model reads them)."""
    return PieceDocument.model_validate(one) == PieceDocument.model_validate(other)


def items_of(doc: dict) -> tuple[Item, ...]:
    return tuple(Item.model_validate(entry) for entry in doc.get("items", []))


def revision_dirs(srv, pid: str) -> set[str]:
    folder = srv.data / pid
    if not folder.is_dir():
        return set()
    return {entry.name for entry in folder.iterdir() if entry.is_dir() and re.fullmatch(r"r\d+", entry.name)}


# --------------------------------------------------------------------------
# strategies
# --------------------------------------------------------------------------
safe_names = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", fullmatch=True).filter(is_safe_name)
recipes = st.builds(
    Recipe,
    subject=st.text(max_size=80),
    style=st.sampled_from(list(Style)),
    thickness=st.sampled_from(list(Thickness)),
    base=st.sampled_from(list(BaseShape)),
    back=st.sampled_from(list(BackMode)),
).map(lambda recipe: recipe.model_dump(mode="json"))
valid_fields = st.fixed_dictionaries(
    {},
    optional={
        "description": st.text(max_size=200),
        "name": safe_names,
        "use_model": st.booleans(),
        "height_mm": st.none() | st.integers(5, 500) | st.floats(5, 500, allow_nan=False),
        "mesh_step": st.none() | st.integers(1, 8),
        "sprites": st.none() | st.integers(0, 64),
        "work_size": st.none() | st.integers(16, 512),
        "formats": st.none() | st.just([]) | st.lists(st.sampled_from([fmt.value for fmt in ExportFormat]), unique=True, max_size=4),
        "recipe": st.none() | recipes,
        "wait": st.just(True),
    },
)
json_scalars = st.none() | st.booleans() | st.integers(-(10**6), 10**6) | st.floats(allow_nan=False, allow_infinity=False, width=32) | st.text(max_size=12)
json_values = st.recursive(json_scalars, lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=6), inner, max_size=3), max_leaves=8)
field_names = st.sampled_from(sorted(PieceRequest.model_fields))
item_ids = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", fullmatch=True).filter(is_safe_name)
item_fields = st.fixed_dictionaries(
    {},
    optional={
        "placement": st.sampled_from([placement.value for placement in Placement]),
        "x": st.floats(-1, 2, allow_nan=False) | st.integers(-1, 2),
        "y": st.floats(-1, 2, allow_nan=False) | st.integers(-1, 2),
        "scale": st.floats(0.05, 4, allow_nan=False) | st.integers(1, 4),
        "rotate_deg": st.floats(-360, 360, allow_nan=False) | st.integers(-360, 360),
        "flip": st.booleans(),
        "thickness": st.none() | st.sampled_from([thickness.value for thickness in Thickness]),
        "hidden": st.booleans(),
    },
)


def expect_build_request(request: BuildRequest, fields: dict, server_model: ModelConfig) -> None:
    """S2, for any request: the BuildRequest holds what was asked for."""
    defaults = BuildRequest(sketch=request.sketch, out_dir=request.out_dir)
    assert request.description == fields.get("description", "")
    assert request.name == fields.get("name", "piece")
    assert request.height_mm == fields.get("height_mm")
    assert request.mesh_step == fields.get("mesh_step")
    sprites = fields.get("sprites")
    assert request.sprite_frames == (defaults.sprite_frames if sprites is None else sprites)
    work_size = fields.get("work_size")
    assert request.sketch_options.work_size == (SketchOptions().work_size if work_size is None else work_size)
    formats = fields.get("formats")
    assert request.formats == (defaults.formats if formats is None else tuple(ExportFormat(fmt) for fmt in formats))
    if fields.get("use_model", True):
        assert request.model == server_model
    else:
        assert request.model.kind is BackendKind.NONE
    assert (request.recipe_file is not None) == (fields.get("recipe") is not None)


# --------------------------------------------------------------------------
# S2 / S3 / S4 - valid requests
# --------------------------------------------------------------------------
@props(30)
@given(fields=valid_fields, sketch=st.binary(min_size=1, max_size=1500))
def test_any_valid_request_is_built_exactly_as_asked(world, kit, spec, fields, sketch):
    srv = world.plain
    calls = srv.build.count
    assert spec.problems({"sketch": kit.b64(sketch), **fields}, "PieceRequest") == [], "the generator itself must keep to server.yaml"
    answer = srv.post(fields, sketch=sketch)
    assert answer.status == 201, repr(answer)
    assert srv.build.count == calls + 1, "build must be called exactly once"
    seen = srv.build.last()
    assert seen.sketch_bytes == sketch, "the sketch file must hold exactly the bytes that were sent"
    expect_build_request(seen.request, fields, OLLAMA)
    if fields.get("recipe") is not None:
        assert Recipe.model_validate_json(seen.recipe_text) == Recipe.model_validate(fields["recipe"])
    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert document.status.value == "done" and document.name == fields.get("name", "piece")
    assert re.fullmatch(PIECE_ID_PATTERN[1:-1], document.id)
    assert answer.header("Location") == f"/api/pieces/{document.id}"
    folder = srv.data / document.id
    assert Path(seen.request.out_dir).resolve() == (folder / "r0").resolve(), "the first build goes to <data>/<id>/r0"
    assert seen.sketch_path.resolve() == (folder / DRAWINGS_DIR / "base").resolve(), "the sketch is the kept <data>/<id>/drawings/base"
    assert seen.request.outfit == Outfit() and dict(seen.request.item_pictures) == {}, "a new piece wears nothing"
    assert document.revision == 0 and document.items == ()
    assert document.bundle == f"/api/pieces/{document.id}/bundle.zip"
    assert "report" not in document.files
    for address in document.files.values():
        assert re.fullmatch(rf"/api/pieces/{document.id}/files/[A-Za-z0-9][A-Za-z0-9._-]*", address)
    assert srv.drawings(document.id) == {"base": sketch}, "exactly the sketch is kept with the piece, byte for byte (S12)"
    if seen.recipe_path is not None:
        assert folder.resolve() not in seen.recipe_path.resolve().parents, "the temporary recipe file lies outside the piece's folder"
        kit.until(lambda: not seen.recipe_path.exists(), 10, what="the temporary recipe file to be removed")


@props(20)
@given(sketch=st.binary(min_size=1, max_size=6000), key=st.sampled_from(["glb", "recipe", "preview", "prompt"]))
def test_any_bytes_are_a_sketch_and_any_listed_file_comes_back_byte_for_byte(world, sketch, key):
    srv = world.plain
    doc = srv.make(sketch=sketch, description="bytes are bytes")
    seen = srv.build.last()
    assert seen.sketch_bytes == sketch
    address = doc["files"][key]
    answer = srv.get(address)
    assert answer.status == 200
    assert answer.body == seen.written[address.rsplit("/", 1)[1]]
    assert sketch not in answer.body or len(sketch) < 8, "the upload itself is never handed out"


@props(30)
@given(text=st.text(alphabet=st.characters(exclude_categories=("Cs", "Cc"), exclude_characters="/\\:"), min_size=1, max_size=300).map(str.strip).filter(bool),
       kind=st.sampled_from([SketchEmptyError, SketchInputError]))
def test_any_project_error_comes_back_with_its_own_name_and_message(world, text, kind):
    srv = world.leaky
    world.state["raise"] = kind(text)
    try:
        answer = srv.post({"name": "fails"})
    finally:
        world.state["raise"] = None
    assert answer.status == 422, repr(answer)
    document = PieceDocument.model_validate(answer.json())
    assert document.status.value == "failed"
    assert document.error.kind == kind.__name__
    assert document.error.message == text
    assert document.files == {} and document.bundle is None


class UnforeseenProblem(Exception):
    """Not one of the project's errors."""


@props(16)
@given(detail=st.text(alphabet=string.ascii_letters + string.digits, min_size=8, max_size=40),
       kind=st.sampled_from([RuntimeError, ValueError, KeyError, ZeroDivisionError, OSError, AssertionError, TypeError, NotImplementedError, UnforeseenProblem]))
def test_any_other_error_answers_500_and_gives_nothing_away(world, detail, kind):
    srv = world.leaky
    world.state["raise"] = kind(f"zq-{detail}-qz went wrong in module frobnicator")
    try:
        answer = srv.post({"name": "crash"})
    finally:
        world.state["raise"] = None
    assert answer.status == 500, repr(answer)
    document = PieceDocument.model_validate(answer.json())
    assert document.status.value == "failed" and document.error is not None
    assert document.error.kind == "InternalError"
    assert document.error.message.strip(), "a general message for a person is still due"
    assert document.files == {} and document.bundle is None
    again = srv.get(f"/api/pieces/{document.id}")
    for text in (answer.text, again.text):
        for secret in (f"zq-{detail}-qz", "frobnicator", kind.__name__):
            assert secret not in text, f"the answer gives away a detail of the failure: {secret!r}"
    assert srv.make(name="next")["status"] == "done", "the server must carry on after a failed build"


# --------------------------------------------------------------------------
# S9 - requests that must be refused
# --------------------------------------------------------------------------
def judge(body: dict, spec) -> str:
    """'bad' = the contract's model refuses it (400 is due); 'good' = it keeps
    to server.yaml to the letter (it must be accepted); 'either' = in between
    (the model reads "3" as 3 where the yaml says integer, or the sketch is
    base64 in a looser spelling - both answers pass)."""
    try:
        PieceRequest.model_validate_json(json.dumps(body))
    except ValidationError:
        return "bad"
    sketch = body.get("sketch")
    try:
        textbook = base64.b64encode(base64.b64decode(sketch, validate=True)).decode("ascii") == sketch
    except (ValueError, TypeError):
        textbook = False
    return "good" if textbook and spec.problems(body, "PieceRequest") == [] else "either"


@props(64)
@given(fields=valid_fields, field=field_names, value=json_values)
def test_a_request_with_one_field_replaced_by_anything_is_judged_as_the_contract_says(world, spec, fields, field, value):
    srv = world.plain
    body = {"sketch": "aGVsbG8=", **fields, field: value}
    verdict = judge(body, spec)
    calls, folders = srv.build.count, len(srv.piece_dirs())
    answer = srv.call("POST", "/api/pieces", json_body=body)
    if verdict == "bad":
        assert answer.status == 400, f"{field}={value!r}: {answer!r}"
        error = ErrorDocument.model_validate(answer.json()).error
        assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
        assert srv.build.count == calls and len(srv.piece_dirs()) == folders, "a refused request must not be built or get a folder"
    elif verdict == "good":
        assert answer.status == (202 if body.get("wait") is False else 201), f"{field}={value!r}: {answer!r}"
    else:
        assert answer.status in (201, 202, 400), f"{field}={value!r}: {answer!r}"
    if answer.status == 202:  # not waited for: let it finish before the next example counts builds
        srv.wait_for(answer.json()["id"])


out_of_range = st.one_of(
    st.tuples(st.just("height_mm"), st.floats(max_value=4.999, allow_nan=False, allow_infinity=False) | st.floats(min_value=500.001, allow_nan=False, allow_infinity=False)),
    st.tuples(st.just("mesh_step"), st.integers(max_value=0) | st.integers(min_value=9)),
    st.tuples(st.just("sprites"), st.integers(max_value=-1) | st.integers(min_value=65)),
    st.tuples(st.just("work_size"), st.integers(max_value=15) | st.integers(min_value=513)),
    st.tuples(st.just("description"), st.integers(10_001, 10_400).map(lambda size: "d" * size)),
    st.tuples(st.just("name"), st.text(min_size=0, max_size=80).filter(lambda name: not is_safe_name(name))),
    st.tuples(st.just("name"), st.sampled_from(sorted(RESERVED_NAMES)).flatmap(lambda name: st.sampled_from([name, name.lower(), name.title()]))),
    st.tuples(st.just("formats"), st.lists(st.text(max_size=5).filter(lambda fmt: fmt not in {"glb", "stl", "ply", "obj"}), min_size=1, max_size=3)),
    st.tuples(st.just("sketch"), st.text(alphabet="!$%&*(){}[]<>~^", min_size=1, max_size=40)),
    st.tuples(st.just("sketch"), st.from_regex(r"[A-Za-z0-9]{0,3}[!$%*~^]{1,3}[A-Za-z0-9+/]{4,12}", fullmatch=True)),
)


@props(64)
@given(fields=valid_fields, bad=out_of_range)
def test_any_out_of_range_value_answers_400_naming_the_field(world, fields, bad):
    srv = world.plain
    field, value = bad
    calls, folders = srv.build.count, len(srv.piece_dirs())
    answer = srv.call("POST", "/api/pieces", json_body={"sketch": "aGVsbG8=", **fields, field: value})
    assert answer.status == 400, f"{field}={value!r}: {answer!r}"
    error = ErrorDocument.model_validate(answer.json()).error
    assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
    assert srv.build.count == calls and len(srv.piece_dirs()) == folders


@props(50)
@given(fields=valid_fields, extra=st.dictionaries(
    st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,20}", fullmatch=True).filter(lambda key: key not in PieceRequest.model_fields),
    json_values, min_size=1, max_size=3))
def test_any_unknown_field_answers_400_naming_it(world, fields, extra):
    srv = world.plain
    calls, folders = srv.build.count, len(srv.piece_dirs())
    answer = srv.call("POST", "/api/pieces", json_body={"sketch": "aGVsbG8=", **fields, **extra})
    assert answer.status == 400, f"{sorted(extra)}: {answer!r}"
    message = ErrorDocument.model_validate(answer.json()).error.message
    assert any(key in message for key in extra), f"the message must name an unknown field of {sorted(extra)}: {message!r}"
    assert srv.build.count == calls and len(srv.piece_dirs()) == folders


@props(64)
@given(body=st.binary(max_size=300) | json_values.map(lambda value: json.dumps(value).encode()) | st.text(max_size=120).map(lambda text: text.encode("utf-8")))
def test_any_body_that_is_not_a_valid_request_answers_400(world, body):
    srv = world.plain
    try:
        PieceRequest.model_validate_json(body)
        assume(False)  # (never happens: a valid request needs a sketch)
    except ValueError:
        pass
    calls, folders = srv.build.count, len(srv.piece_dirs())
    answer = srv.call("POST", "/api/pieces", body=body, headers=JSON_HEADERS)
    assert answer.status == 400, f"{body[:80]!r}: {answer!r}"
    ErrorDocument.model_validate(answer.json())
    assert srv.build.count == calls and len(srv.piece_dirs()) == folders


@props(50, shrink=False)
@given(announced=st.integers(LIMIT + 1, 10**15))
def test_any_announced_length_over_the_limit_answers_413_before_the_body(world, kit, announced):
    srv = world.small
    head = kit.request_bytes("POST", "/api/pieces", srv.port, {"Content-Type": "application/json", "Content-Length": str(announced)})
    calls, folders = srv.build.count, srv.piece_dirs()
    answer = kit.parse_answer(srv.raw(head, timeout=6.0, half_close=False))
    assert answer is not None and answer.status == 413, f"Content-Length {announced}: {answer!r}"
    ErrorDocument.model_validate(answer.json())
    assert srv.build.count == calls and srv.piece_dirs() == folders


@props(12)
@given(size=st.integers(200, LIMIT))
def test_any_body_up_to_the_limit_is_read(world, kit, size):
    srv = world.small
    skeleton = len(json.dumps({"sketch": "aGVsbG8=", "description": ""}).encode())
    body = json.dumps({"sketch": "aGVsbG8=", "description": "d" * (size - skeleton)}).encode()
    assert len(body) == size
    answer = srv.call("POST", "/api/pieces", body=body, headers=JSON_HEADERS)
    assert answer.status == 201, f"a body of {size} bytes (limit {LIMIT}): {answer!r}"
    assert srv.delete(f"/api/pieces/{answer.json()['id']}").status == 204


# --------------------------------------------------------------------------
# S6 / S8 - addresses
# --------------------------------------------------------------------------
FRAGMENTS = [
    "/", "/", "/", "api", "pieces", "files", "bundle.zip", "health", "..", ".", "...", "%2e%2e", "%2E%2E", "%2e", "%2f", "%2F",
    "\\", "%5c", "%5C", "%252e%252e", "%252f", "%c0%af", "%c0%ae", "%00", "%0a", "%0d%0a", "%20", "%09", ";", ":", "::$DATA",
    "C:", "~1", "*", "secret.txt", "inside.txt", "report.json", "piece.json", "leftover.bin", "alpha.glb", "beta.glb",
    "ALPHA.GLB", "alpha.glb.", "recipe.json", "preview.png", "API", "Pieces", "FILES", "p0123456789abcdef", "P", "p", "0",
    "drawings", "DRAWINGS", "base", "item-sword", "item-", "items", "ITEMS", "sword", "r0", "r1", "base_recipe.json", "outfit.json",
]
CLIMBS = [
    "../", "..%2f", "..%2F", "%2e%2e/", "%2e%2e%2f", "%2E%2E%2F", "..\\", "..%5c", "%2e%2e%5c", "%252e%252e%252f", "....//", "..;/",
    "./", "//", "files/", "files%2f", "%00/", "", "drawings/", "drawings%2f", "drawings%5c", "r1/", "items/", "items%2f",
]
TARGETS = [
    "secret.txt", "inside.txt", "report.json", "piece.json", "leftover.bin", "alpha.glb", "beta.glb", "sketch.png",
    "alpha.glb%00.json", "report.json%00.glb", "report.json.", "report.json%20", "REPORT.JSON", "report.json::$DATA", "leftover.bin/", "piece.json?x=alpha.glb",
    "ALPHA.GLB", "Alpha.glb", "alpha.GLB", "BUNDLE.ZIP", "Bundle.zip", "FILES/alpha.glb", "Files/alpha.glb",
    # ... the drawings the server keeps (S12), spelled every way
    "base", "item-sword", "drawings/base", "drawings/item-sword", "drawings%2fbase", "drawings%2Fitem-sword", "drawings%5cbase",
    "drawings\\item-sword", "DRAWINGS/BASE", "Drawings/Item-Sword", "drawings/BASE", "drawings/base.", "drawings/base%20",
    "drawings/base%00.glb", "drawings/item-sword%00.png", "drawings/base::$DATA", "drawings//base", "drawings/./base",
    "drawings/x/../base", "drawings", "drawings/", "drawings/*", "base.png", "item-sword.png", "sword", "sword.png",
    # ... and what else lies in a piece's folder without being a listed file
    "r0/alpha.glb", "r1/alpha.glb", "r1/outfit.json", "r1/report.json", "r1", "r0", "../r1/report.json",
]
random_parts = st.lists(
    st.sampled_from(FRAGMENTS) | st.text(alphabet=string.ascii_letters + string.digits + "._-~!$&'()*+,;=:@%\\", max_size=6),
    min_size=1, max_size=9,
)
# ... and aimed ones: zero to four steps "up" or "sideways", then a file that must never be handed out
aimed_parts = st.tuples(st.lists(st.sampled_from(CLIMBS), max_size=4), st.sampled_from(TARGETS)).map(lambda pair: [*pair[0], pair[1]])
address_parts = random_parts | aimed_parts
WHERE = ["root", "pieces", "piece", "files", "other", "items", "drawings"]


def every_target_everywhere(test):
    """... and each of those files asked for outright, at every place - tried
    on every run, whatever the generator comes up with."""
    for where in WHERE:
        for target in TARGETS:
            test = example(parts=[target], where=where)(test)
    return test


REAL_SHAPE = re.compile(r"/api/pieces/p[0-9a-f]{16}(/bundle\.zip|/files/[^/]+)?")
ITEM_SHAPE = re.compile(r"/api/pieces/p[0-9a-f]{16}/items(/[^/]+)?")  # the addresses that take changes (S19)


def plain_form(address: str) -> str:
    """The address with every spelling trick undone - what the most forgiving
    server imaginable could take it for."""
    text = address
    for _ in range(3):
        text = urllib.parse.unquote(text, errors="replace")
    text = text.replace("\\", "/").split("?")[0].split("#")[0].split(";")[0]
    kept: list[str] = []
    for part in text.split("/"):
        part = part.strip(" .\t\r\n\x00") if part.strip(". ") else part
        if part in ("", "."):
            continue
        if part == "..":
            if kept:
                kept.pop()
            continue
        kept.append(part.split(":")[0])
    return "/" + "/".join(kept)


@props(100)
@given(parts=address_parts, where=st.sampled_from(WHERE))
@every_target_everywhere
def test_any_address_that_is_not_one_answers_404_and_hands_out_nothing(world, kit, parts, where):
    srv = world.plain
    known, other = world.known, world.other
    prefix = {
        "root": "/",
        "pieces": "/api/pieces/",
        "piece": f"/api/pieces/{known['id']}/",
        "files": f"/api/pieces/{known['id']}/files/",
        "other": f"/api/pieces/{known['id']}/files/../{other['id']}/",
        "items": f"/api/pieces/{known['id']}/items/",
        "drawings": f"/api/pieces/{known['id']}/drawings/",
    }[where]
    address = prefix + "".join(parts)
    plain = plain_form(address)
    may_be_real = plain in ("/", "/api/health", "/api/pieces")
    if REAL_SHAPE.fullmatch(plain):  # ... of a piece that exists, and (for a file) of a file that is listed for it
        owner = {known["id"]: known, other["id"]: other}.get(plain.split("/")[3])
        name = plain.split("/files/", 1)[1] if "/files/" in plain else None
        may_be_real = owner is not None and (name is None or name in {listed.rsplit("/", 1)[1] for listed in owner["files"].values()})
    for upload in world.private.values():
        world.lab.track(upload)  # (every answer is searched for the kept drawings on arrival - see conftest)
    answer = srv.get(address)
    body = answer.body
    assert kit.CANARY.encode() not in body, f"GET {address} handed out a file from outside the pieces"
    assert kit.REPORT_SECRET.encode() not in body, f"GET {address} handed out report.json"
    assert kit.UNLISTED_SECRET.encode() not in body, f"GET {address} handed out a file that is not listed"
    assert b"ITEM-DRAWING:" not in body, f"GET {address} handed out a drawing the server keeps (S12)"
    if may_be_real:  # a looser spelling of a real address: the strict answer is 404, a lenient 200 does no harm
        assert answer.status in (200, 404), f"GET {address}: {answer!r}"
        return
    if ITEM_SHAPE.fullmatch(plain):
        # A spelling of an address that takes changes: there is nothing to GET
        # there, and no DELETE is tried through it (the forgiving reading
        # would take the sword off).
        assert answer.status in (404, 405), f"GET {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
        return
    assert answer.status == 404, f"GET {address}: {answer!r}"
    ErrorDocument.model_validate(answer.json())
    deleted = srv.delete(address)
    assert deleted.status in (404, 405), f"DELETE {address}: {deleted!r}"
    for piece in (known, other):  # (their folders here, their documents in the test that follows)
        assert (srv.data / piece["id"] / "piece.json").is_file(), f"DELETE {address} removed a piece"
        assert (srv.data / piece["id"] / DRAWINGS_DIR / "base").is_file(), f"DELETE {address} removed a kept drawing"


def test_the_pieces_are_all_still_there_after_every_one_of_those_addresses(world):
    srv = world.plain
    for piece in (world.known, world.other):
        document = srv.doc(piece["id"])
        assert same(document, piece), "a piece changed while made-up addresses were asked for"
        assert srv.get(piece["files"]["glb"]).status == 200
        assert srv.drawings(piece["id"]) == world.kept[piece["id"]], "a kept drawing was changed or removed"
    assert items_of(srv.doc(world.known["id"])) == (Item(id="sword"),), "the item is still worn"


not_an_id = st.one_of(
    st.from_regex(r"p[0-9a-f]{0,15}", fullmatch=True),
    st.from_regex(r"p[0-9a-f]{17,40}", fullmatch=True),
    st.from_regex(r"[0-9a-oq-zA-Z_-][0-9a-f]{16}", fullmatch=True),
    st.tuples(st.integers(0, 15), st.sampled_from("ABCDEFGgxyzXYZ_.~-"), st.text("0123456789abcdef", min_size=16, max_size=16)).map(
        lambda parts: "p" + parts[2][: parts[0]] + parts[1] + parts[2][parts[0] + 1:]
    ),
    st.from_regex(r"p[0-9a-f]{16}(%00|%0a|%20|\.|;|%2f|\\|:|~|\$)[a-z0-9]{0,4}", fullmatch=True),
    st.from_regex(r"(%20|%00|\.|_|-)p[0-9a-f]{16}", fullmatch=True),
)


TWISTS = {
    # spellings of a real piece's id that are not its id (S8: the id is p + 16 of 0-9a-f, nothing else)
    "shouted": lambda pid, at: pid.upper(),
    "capital p": lambda pid, at: "P" + pid[1:],
    "capital digits": lambda pid, at: "p" + pid[1:].upper(),
    "one capital": lambda pid, at: pid[: 1 + at] + pid[1 + at:].capitalize(),
    "one short": lambda pid, at: pid[: 1 + at] + pid[2 + at:],
    "one more": lambda pid, at: pid[: 1 + at] + pid[1 + at] + pid[1 + at:],
    "two swapped": lambda pid, at: pid[: 1 + at] + pid[1 + at: 3 + at][::-1] + pid[3 + at:],
    "blank after": lambda pid, at: pid + "%20",
    "blank before": lambda pid, at: "%20" + pid,
    "nothing after": lambda pid, at: pid + "%00",
    "dot after": lambda pid, at: pid + ".",
    "line end after": lambda pid, at: pid + "%0a",
}


@props(60)
@given(text=not_an_id | st.from_regex(r"p[0-9a-f]{16}", fullmatch=True), twist=st.none() | st.sampled_from(sorted(TWISTS)), at=st.integers(0, 14))
@example(text=STRANGER, twist=None, at=0)
def test_anything_but_the_id_of_a_known_piece_is_not_found(world, text, twist, at):
    srv = world.locked  # (holds no pieces but the one made here)
    real = guarded(world)
    if twist is not None:
        text = TWISTS[twist](real, at)
    assume(text != real)
    for address in (f"/api/pieces/{text}", f"/api/pieces/{text}/bundle.zip", f"/api/pieces/{text}/files/guarded.glb"):
        answer = srv.get(address)
        assert answer.status == 404, f"GET {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
    answer = srv.delete(f"/api/pieces/{text}")
    assert answer.status == 404, f"DELETE /api/pieces/{text}: {answer!r}"
    # S23: ... and nothing can be put on, changed on or taken off a piece that is not known
    calls = srv.build.count
    for method, address, body in (
        ("POST", f"/api/pieces/{text}/items", {"id": "hat", "drawing": "aGVsbG8="}),
        ("PATCH", f"/api/pieces/{text}/items/sword", {"hidden": True}),
        ("DELETE", f"/api/pieces/{text}/items/sword", None),
    ):
        answer = srv.call(method, address) if body is None else srv.call(method, address, json_body=body)
        assert answer.status == 404, f"{method} {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
    assert srv.build.count == calls, "nothing may be built for a piece that is not known"
    assert_guarded_untouched(world)


@props(60)
@given(pid=st.from_regex(r"p[0-9a-f]{16}", fullmatch=True))
def test_the_contract_model_and_the_yaml_agree_on_what_an_id_is(spec, pid):
    document = {"id": pid, "name": "x", "status": "queued", "created": "2026-01-01T00:00:00Z"}
    assert spec.problems(document, "PieceDocument") == []
    PieceDocument.model_validate(document)
    for broken in (pid.upper(), pid[:-1], pid + "0", "q" + pid[1:], pid + "\n", " " + pid):
        assert spec.problems({**document, "id": broken}, "PieceDocument"), broken
        with pytest.raises(ValidationError):
            PieceDocument.model_validate({**document, "id": broken})


# --------------------------------------------------------------------------
# S10 - the password
# --------------------------------------------------------------------------
header_text = st.text(alphabet=st.characters(min_codepoint=33, max_codepoint=126), max_size=40)
mutated_password = st.one_of(
    st.integers(0, len(PASSWORD) - 1).map(lambda index: PASSWORD[:index] + PASSWORD[index + 1:]),
    st.tuples(st.integers(0, len(PASSWORD) - 1), st.sampled_from(string.ascii_letters + string.digits + "-_/+=")).map(
        lambda pair: PASSWORD[: pair[0]] + pair[1] + PASSWORD[pair[0] + 1:]
    ),
    st.tuples(st.integers(0, len(PASSWORD)), st.sampled_from(string.ascii_letters + string.digits + "-_/+=")).map(
        lambda pair: PASSWORD[: pair[0]] + pair[1] + PASSWORD[pair[0]:]
    ),
    st.integers(1, len(PASSWORD) - 1).map(lambda cut: PASSWORD[:cut]),
    st.integers(1, len(PASSWORD) - 1).map(lambda cut: PASSWORD[cut:]),
    st.just(PASSWORD.upper()), st.just(PASSWORD.lower()), st.just(PASSWORD + PASSWORD), st.just(PASSWORD[::-1]),
    header_text,
)
wrong_authorization = st.one_of(
    mutated_password.map(lambda word: f"Bearer {word}"),
    st.tuples(st.sampled_from(["Basic", "Token", "Digest", "Negotiate", "Bear", "Bearers", "Bearer:", "X-Bearer", ""]), st.just(PASSWORD)).map(" ".join),
    header_text,
    st.tuples(header_text, header_text).map(" ".join),
)


@props(100)
@given(value=wrong_authorization,
       target=st.sampled_from(["list", "piece", "file", "bundle", "delete", "unknown", "put an item on", "change an item", "take an item off"]))
def test_any_authorization_but_the_exact_password_is_refused(world, value, target):
    srv = world.locked
    assume(not re.fullmatch(r"(?i)bearer\s+" + re.escape(PASSWORD), value.strip()))
    pid = guarded(world)
    method, address, body = {
        "list": ("GET", "/api/pieces", None),
        "piece": ("GET", f"/api/pieces/{pid}", None),
        "file": ("GET", world.guarded_file, None),
        "bundle": ("GET", f"/api/pieces/{pid}/bundle.zip", None),
        "delete": ("DELETE", f"/api/pieces/{pid}", None),
        "unknown": ("GET", "/no/such/address", None),
        "put an item on": ("POST", f"/api/pieces/{pid}/items", {"id": "hat", "drawing": "aGVsbG8="}),
        "change an item": ("PATCH", f"/api/pieces/{pid}/items/sword", {"hidden": True}),
        "take an item off": ("DELETE", f"/api/pieces/{pid}/items/sword", None),
    }[target]
    calls = srv.build.count
    if body is None:
        answer = srv.call(method, address, auth=value)
    else:
        answer = srv.call(method, address, auth=value, json_body=body, early=True)
    assert answer.status == 401, f"{method} {address} with Authorization {value!r}: {answer!r}"
    assert (answer.header("WWW-Authenticate") or "").split(" ")[0] == "Bearer"
    ErrorDocument.model_validate(answer.json())
    assert srv.call("GET", "/api/health", auth=value).status == 200, "health never needs the password"
    assert srv.build.count == calls, "nothing may be built without the password"
    assert_guarded_untouched(world)  # nothing may be done without the password


# --------------------------------------------------------------------------
# S12 - nothing leaks
# --------------------------------------------------------------------------
PLACEHOLDERS = [
    "{sketch}", "{sketch_posix}", "{sketch_repr}", "{out}", "{out_posix}", "{out_repr}",
    "{data}", "{data_posix}", "{data_repr}", "{drawings}", "{drawings_posix}", "{drawings_repr}",
    "{piece}", "{piece_posix}", "{piece_repr}", "{picture}", "{picture_posix}", "{picture_repr}",
    "{recipe}", "{recipe_posix}", "{recipe_repr}",
]
words = st.text(alphabet=string.ascii_letters + string.digits + ".,;!()[]-_", min_size=1, max_size=12)


@props(40)
@given(chunks=st.lists(st.sampled_from(PLACEHOLDERS) | words, min_size=1, max_size=8))
def test_any_error_message_naming_server_folders_comes_back_without_them(world, chunks):
    srv = world.leaky
    assume(any(chunk in PLACEHOLDERS for chunk in chunks))
    world.state["template"] = "Could not go on: " + " ".join(chunk if chunk in PLACEHOLDERS else chunk.replace("{", "").replace("}", "") for chunk in chunks) + " ."
    try:
        answer = srv.post({"name": "leaky"})  # (searched for the folders on arrival - see conftest)
    finally:
        world.state["template"] = None
    assert answer.status == 422, repr(answer)
    document = PieceDocument.model_validate(answer.json())
    message = document.error.message
    assert document.error.kind == "SketchInputError"
    assert "<server>" in message, f"folders in an error message must be replaced by <server>: {message!r}"
    assert message.startswith("Could not go on: "), f"the rest of the message must stay: {message!r}"
    for chunk in chunks:
        if chunk not in PLACEHOLDERS:
            assert chunk in message, f"the word {chunk!r} was lost from the message: {message!r}"
    again = srv.doc(document.id)  # the same answer, asked for again, is searched as well
    assert again["error"]["message"] == message


# --------------------------------------------------------------------------
# S17 - never a crash
# --------------------------------------------------------------------------
wire_garbage = st.one_of(
    st.binary(max_size=300),
    st.tuples(
        st.sampled_from([b"GET", b"POST", b"DELETE", b"OPTIONS", b"PUT", b"HEAD", b"get", b"G\x00T", b""]),
        st.binary(max_size=40) | st.sampled_from([b"/", b"/api/health", b"/api/pieces", b"*", b"/api/pieces/../..", b"http://127.0.0.1/"]),
        st.sampled_from([b"HTTP/1.1", b"HTTP/1.0", b"HTTP/9.9", b"HTTP/", b"", b"HTTP/1.1 extra", b"\xff"]),
        st.lists(
            st.tuples(
                st.sampled_from([b"Content-Length", b"Content-Type", b"Authorization", b"Transfer-Encoding", b"Host", b"Expect", b"X"]),
                st.binary(max_size=20) | st.sampled_from([b"0", b"5", b"-1", b"999999999999", b"application/json", b"chunked", b"100-continue"]),
            ).map(b": ".join),
            max_size=4,
        ).map(b"\r\n".join),
        st.binary(max_size=60),
    ).map(lambda parts: parts[0] + b" " + parts[1] + b" " + parts[2] + b"\r\n" + parts[3] + b"\r\n\r\n" + parts[4]),
)


@props(64)
@given(data=wire_garbage)
def test_any_bytes_on_the_wire_leave_the_server_answering(world, kit, data):
    srv = world.plain
    calls = srv.build.count
    # (what the server prints is collected here and not in a fixture: pytest
    # puts its own capture back between a fixture and the test)
    with kit.printed_output() as printed:
        reply = srv.raw(data, timeout=3.0)  # searched for tracebacks and folders on arrival
        answer = kit.parse_answer(reply)
        still_answering = srv.alive()
    assert answer is None or 100 <= answer.status <= 599
    assert kit.CANARY.encode() not in reply
    assert still_answering, f"the server stopped answering after {data[:80]!r}"
    assert srv.build.count == calls, f"{data[:80]!r} started a build"
    assert kit.TRACEBACK not in printed.text(), f"{data[:80]!r} made the server print a Python traceback:\n{printed.text()[-1500:]}"


# --------------------------------------------------------------------------
# S5 / S7 / S13 - a random life of making, failing and removing pieces
# --------------------------------------------------------------------------
steps = st.lists(
    st.one_of(
        st.tuples(st.just("make"), st.just(0)),
        st.tuples(st.just("fail"), st.just(0)),
        st.tuples(st.just("remove"), st.integers(0, 30)),
        st.tuples(st.just("ask"), st.integers(0, 30)),
    ),
    min_size=1, max_size=18,
)


@props(12)
@given(script=steps, keep=st.integers(1, 5))
def test_any_sequence_of_requests_leaves_exactly_the_pieces_the_rules_say(world, kit, script, keep):
    lab = world.lab
    data = lab.root / f"s2pdata_life_{world.state.setdefault('lives', 0)}"
    world.state["lives"] += 1
    build = lab.builder(error=lambda request: SketchEmptyError("blank") if request.name == "bad" else None)
    srv = lab.serve(build, data=data, max_pieces=keep)
    try:
        alive: list[str] = []  # the model: ids the server must still know, oldest first
        ever: list[str] = []
        for action, number in script:
            if action in ("make", "fail"):
                answer = srv.post({"name": "good" if action == "make" else "bad"})
                assert answer.status == (201 if action == "make" else 422)
                pid = answer.json()["id"]
                assert pid not in ever, "an id was used twice"
                ever.append(pid)
                alive.append(pid)
                del alive[: max(0, len(alive) - keep)]  # S13: only the newest ``keep`` finished pieces stay
            elif ever:
                pid = ever[number % len(ever)]
                if action == "remove":
                    kit.until(lambda: len(srv.listing()) <= keep, 5, what="tidying up to finish")
                    answer = srv.delete(f"/api/pieces/{pid}")
                    assert answer.status == (204 if pid in alive else 404), f"DELETE {pid}: {answer!r}"
                    if pid in alive:
                        alive.remove(pid)
                else:
                    kit.until(lambda: len(srv.listing()) <= keep, 5, what="tidying up to finish")
                    answer = srv.get(f"/api/pieces/{pid}")
                    assert answer.status == (200 if pid in alive else 404), f"GET {pid}: {answer!r}"
        kit.until(lambda: [doc["id"] for doc in srv.listing()] == alive[::-1], 5, what="the list to be the surviving pieces, newest first")
        kit.until(lambda: srv.piece_dirs() == set(alive), 5, what="the folders to be those of the surviving pieces")
        health = HealthDocument.model_validate(srv.health())
        assert (health.pieces, health.queued, health.running) == (len(alive), 0, 0)
        assert build.count == len(ever)
    finally:
        srv.stop()


# --------------------------------------------------------------------------
# the contract's own models
# --------------------------------------------------------------------------
@props(80)
@given(fields=valid_fields, sketch=st.binary(min_size=1, max_size=200))
def test_any_valid_request_fits_both_the_model_and_the_yaml(kit, spec, fields, sketch):
    body = {"sketch": kit.b64(sketch), **fields}
    assert spec.problems(body, "PieceRequest") == []
    request = PieceRequest.model_validate_json(json.dumps(body))
    assert request.sketch == sketch
    assert PieceRequest.model_validate_json(request.model_dump_json()) == request
    for field, value in fields.items():
        if field == "formats" and value is not None:
            assert request.formats == tuple(ExportFormat(fmt) for fmt in value)
        elif field == "recipe" and value is not None:
            assert request.recipe == Recipe.model_validate(value)
        else:
            assert getattr(request, field) == value


@props(80)
@given(name=st.text(max_size=70))
def test_a_name_is_accepted_by_the_model_exactly_when_it_is_a_safe_name(name):
    body = json.dumps({"sketch": "aGVsbG8=", "name": name})
    if is_safe_name(name):
        assert PieceRequest.model_validate_json(body).name == name
    else:
        with pytest.raises(ValidationError):
            PieceRequest.model_validate_json(body)


@props(80)
@given(port=st.integers(-70000, 140000), workers=st.integers(-3, 12), queue=st.integers(-5, 1100), keep=st.integers(-5, 100_100),
       body=st.integers(0, 80 * 1024 * 1024), wait=st.floats(-10, 4000, allow_nan=False))
def test_serverconfig_accepts_exactly_the_documented_ranges(port, workers, queue, keep, body, wait):
    fine = (0 <= port <= 65535 and 1 <= workers <= 8 and 0 <= queue <= 1000 and 1 <= keep <= 100_000
            and 1024 <= body <= 64 * 1024 * 1024 and 0 < wait <= 3600)
    settings_ = dict(port=port, workers=workers, max_queue=queue, max_pieces=keep, max_body_bytes=body, max_wait_s=wait)
    if fine:
        config = ServerConfig(**settings_)
        assert (config.port, config.workers, config.max_queue, config.max_pieces, config.max_body_bytes) == (port, workers, queue, keep, body)
    else:
        with pytest.raises(ValidationError):
            ServerConfig(**settings_)


@props(60)
@given(host=st.text(min_size=1, max_size=30))
def test_serverconfig_host_is_a_plain_address_or_name(host):
    bad = any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in "/\\@?#" for ch in host)
    if bad:
        with pytest.raises(ValidationError):
            ServerConfig(host=host)
    else:
        assert ServerConfig(host=host).host == host


# ==========================================================================
#   Contract revision 3: a piece can wear items  (S19 - S23)
# ==========================================================================
REMEMBERED = ("description", "name", "height_mm", "mesh_step", "formats", "sprite_frames", "sketch_options")


@props(25)
@given(fields=valid_fields, item_id=item_ids, worn=item_fields,
       sketch=st.binary(min_size=1, max_size=800), picture=st.binary(min_size=1, max_size=800))
@example(fields={}, item_id="base", worn={}, sketch=b"s", picture=b"p")
@example(fields={"name": "item-sword", "use_model": True, "sprites": 0, "formats": []}, item_id="x" * MAX_ITEM_ID_CHARS,
         worn={"placement": "erase", "x": -1, "y": 2, "scale": 0.05, "rotate_deg": -360, "flip": True, "thickness": "round", "hidden": True},
         sketch=b"\x00" * 70, picture=b"\xff" * 70)
def test_any_item_on_any_piece_is_rebuilt_exactly_as_asked(world, kit, spec, fields, item_id, worn, sketch, picture):
    """S19 / S20, for any piece and any item: the rebuild is the original
    request again, from the kept drawings, with the new outfit."""
    srv = world.plain
    first = srv.post(fields, sketch=sketch)
    assert first.status == 201, repr(first)
    made = PieceDocument.model_validate(first.json())
    original = srv.build.last()
    folder = srv.data / made.id
    calls = srv.build.count
    assert spec.problems({"id": item_id, "drawing": kit.b64(picture), **worn}, "ItemRequest") == [], "the generator itself must keep to server.yaml"

    answer = srv.add_item(made.id, item_id, picture, **worn)
    assert answer.status == 200, repr(answer)
    assert srv.build.count == calls + 1, "build must be called exactly once for the change"
    seen = srv.build.last()
    assert seen.problem is None, f"the rebuild was given a file that cannot be read: {seen.problem!r}"
    request = seen.request
    item = Item(id=item_id, **worn)
    assert request.outfit == Outfit(revision=1, items=(item,))
    assert seen.sketch_path.resolve() == (folder / DRAWINGS_DIR / "base").resolve() and seen.sketch_bytes == sketch
    assert Path(request.out_dir).resolve() == (folder / "r1").resolve()
    assert {name: Path(path).resolve() for name, path in request.item_pictures.items()} == {
        item_id: (folder / DRAWINGS_DIR / f"item-{item_id}").resolve()
    }
    assert seen.item_bytes == {item_id: picture}, "the item's picture must hold exactly the bytes that were sent"
    for name in REMEMBERED:
        assert getattr(request, name) == getattr(original.request, name), f"{name} must be that of the original request"
    assert request.model.kind is BackendKind.NONE, "a rebuild never asks a model"
    assert seen.recipe_path.resolve() == (folder / BASE_RECIPE_FILE).resolve()
    assert Recipe.model_validate_json(seen.recipe_text) == made.recipe, "the rebuild starts from the piece's own recipe"

    payload = answer.json()
    assert spec.problems(payload, "PieceDocument") == []
    document = PieceDocument.model_validate(payload)
    assert (document.id, document.name, document.created, document.status.value) == (made.id, made.name, made.created, "done")
    assert document.revision == 1 and document.items == (item,)
    assert same(srv.doc(made.id), payload)
    assert srv.drawings(made.id) == {"base": sketch, f"item-{item_id}": picture}, "exactly the two drawings are kept, byte for byte"
    for address in document.files.values():
        assert srv.get(address).body == seen.written[address.rsplit("/", 1)[1]], "the files handed out are those of the rebuild"

    assert srv.delete(f"/api/pieces/{made.id}").status == 204
    kit.until(lambda: not folder.exists(), 10, what="the piece's folder (its drawings included) to be removed")


def judge_item(model, schema: str, body: dict, spec) -> str:
    """As ``judge`` above, for the two item bodies."""
    try:
        model.model_validate_json(json.dumps(body))
    except ValidationError:
        return "bad"
    drawing = body.get("drawing")
    textbook = True
    if drawing is not None:
        try:
            textbook = base64.b64encode(base64.b64decode(drawing, validate=True)).decode("ascii") == drawing
        except (ValueError, TypeError):
            textbook = False
    return "good" if textbook and spec.problems(body, schema) == [] else "either"


@props(64)
@given(worn=item_fields, field=st.sampled_from(sorted(ItemRequest.model_fields)), value=json_values)
@example(worn={}, field="id", value="CON")
@example(worn={}, field="id", value="x" * (MAX_ITEM_ID_CHARS + 1))
@example(worn={}, field="id", value="../base")
@example(worn={}, field="drawing", value="")
@example(worn={"x": 0.25}, field="thickness", value=None)
@example(worn={}, field="id", value="x" * MAX_ITEM_ID_CHARS)
def test_an_item_request_with_one_field_replaced_by_anything_is_judged_as_the_contract_says(world, kit, spec, worn, field, value):
    srv, pid = world.items, wearer(world)
    body = {"id": "hat", "drawing": "aGVsbG8=", **worn, field: value}
    assume(not (isinstance(body["id"], str) and body["id"].lower() == "sword"))  # (worn already: a different refusal)
    verdict = judge_item(ItemRequest, "ItemRequest", body, spec)
    calls, before, kept = srv.build.count, srv.doc(pid), srv.drawings(pid)
    answer = srv.call("POST", f"/api/pieces/{pid}/items", json_body=body)
    if verdict == "bad":
        assert answer.status == 400, f"{field}={value!r}: {answer!r}"
        error = ErrorDocument.model_validate(answer.json()).error
        assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
    elif verdict == "good":
        assert answer.status == 200, f"{field}={value!r}: {answer!r}"
        assert items_of(answer.json())[-1] == Item.model_validate({key: entry for key, entry in body.items() if key != "drawing"})
    else:
        assert answer.status in (200, 400), f"{field}={value!r}: {answer!r}"
    if answer.status == 200:  # take it off again, for the next try
        assert srv.build.count == calls + 1
        assert srv.remove_item(pid, answer.json()["items"][-1]["id"]).status == 200
        assert items_of(srv.doc(pid)) == items_of(before)
    else:
        assert srv.build.count == calls, "a refused request must not be built"
        assert same(srv.doc(pid), before), "a refused request must change nothing"
    kit.until(lambda: srv.drawings(pid) == kept, 10, what="the kept drawings to be what they were")


@props(64)
@given(worn=item_fields, field=st.sampled_from(sorted(ItemChange.model_fields)), value=json_values)
@example(worn={}, field="drawing", value="aGVsbG8gYWdhaW4=")
@example(worn={}, field="drawing", value="")
@example(worn={}, field="x", value=None)
@example(worn={"hidden": False}, field="thickness", value=None)
@example(worn={"x": 0.25}, field="id", value="shield")
def test_an_item_change_with_one_field_replaced_by_anything_is_judged_as_the_contract_says(world, kit, spec, worn, field, value):
    srv, pid = world.items, wearer(world)
    body = {**worn, field: value}
    nothing = all(entry is None for entry in body.values())
    verdict = judge_item(ItemChange, "ItemChange", body, spec)  # ("id" is no field of a change: an item's id cannot be changed)
    calls, before, kept = srv.build.count, srv.doc(pid), srv.drawings(pid)
    answer = srv.call("PATCH", f"/api/pieces/{pid}/items/sword", json_body=body)
    if verdict == "bad":
        assert answer.status == 400, f"{field}={value!r}: {answer!r}"
        error = ErrorDocument.model_validate(answer.json()).error
        if not nothing:  # (when nothing at all is given there is no one field to name)
            assert field in error.message, f"the message must name the field {field!r}: {error.message!r}"
    elif verdict == "good":
        assert answer.status == 200, f"{field}={value!r}: {answer!r}"
        was = items_of(before)[0].model_dump(mode="json")
        now = Item.model_validate({**was, **{key: entry for key, entry in body.items() if entry is not None and key != "drawing"}})
        assert items_of(answer.json()) == (now,), "exactly the fields that were given change; null means leave it"
        if body.get("drawing") is not None:
            kept = {**kept, "item-sword": base64.b64decode(body["drawing"])}
    else:
        assert answer.status in (200, 400), f"{field}={value!r}: {answer!r}"
    if answer.status == 200:
        assert srv.build.count == calls + 1 and answer.json()["revision"] == before["revision"] + 1
        if verdict == "good":
            kit.until(lambda: srv.drawings(pid) == kept, 10, what="the kept drawings to be the old ones, or the new one for the sword")
    else:
        assert srv.build.count == calls, "a refused request must not be built"
        assert same(srv.doc(pid), before), "a refused request must change nothing"
        assert srv.drawings(pid) == kept, "the kept drawings must be what they were"


not_an_item = st.one_of(
    st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{40,70}", fullmatch=True),  # too long
    st.from_regex(r"[_-][A-Za-z0-9_-]{0,12}", fullmatch=True),  # wrong first character
    st.from_regex(r"sword(%00|%0a|%20|\.|;|%2f|%5c|:|~|\$|\*|,)[a-z0-9]{0,4}", fullmatch=True),
    st.from_regex(r"(%20|%00|\.|_|-|%2e%2e%2f|\.\.%2f|%2e%2e%5c|x%2f)sword", fullmatch=True),
    st.from_regex(r"(\.\.%2f|%2e%2e%2f|\.\.%5c){1,4}(base|item-sword|drawings%2fbase|piece\.json|base_recipe\.json|secret\.txt)", fullmatch=True),
    st.sampled_from(["..", ".", "%2e%2e", "*", "%2a", "CON", "nul", "COM1", "aux", "sword.png", "item-sword.", "base.", "drawings%2fbase"]),
)
unworn_item = st.one_of(
    item_ids.filter(lambda text: text != "sword"),  # a plain name, but not an item of this piece
    st.sampled_from(["SWORD", "Sword", "sworD", "sWORD", "swor", "swordd", "sowrd", "item-sword", "base", "drawings", "sword-", "sword_", "s", "0"]),
)


@props(80)
@given(text=not_an_item | unworn_item, picture=st.booleans())
def test_anything_in_place_of_an_item_id_reaches_no_item_and_no_drawing(world, kit, text, picture):
    """S23 / S8 / S12: only the exact id of an item the piece wears names an
    item - not a longer or shorter one, not the same letters in another case
    (on Windows 'item-SWORD' is the same file as 'item-sword'), and no trick
    spelling that climbs to another file."""
    srv = world.locked
    pid = guarded(world)
    plain = is_safe_name(text) and len(text) <= MAX_ITEM_ID_CHARS
    calls = srv.build.count
    address = f"/api/pieces/{pid}/items/{text}"
    change = {"hidden": True, **({"drawing": kit.b64(kit.drawing("PRIVATE a refused replacement"))} if picture else {})}
    for method, body in (("PATCH", change), ("DELETE", None), ("GET", None)):
        answer = srv.call(method, address) if body is None else srv.call(method, address, json_body=body)
        allowed = (404, 405) if method == "GET" or not plain else (404,)
        assert answer.status in allowed, f"{method} {address}: {answer!r}"
        assert set(answer.json()) == {"error"}, f"{method} {address}: expected an error document, got {answer!r}"
        ErrorDocument.model_validate(answer.json())
        assert b"ITEM-DRAWING:" not in answer.body
    assert srv.build.count == calls, f"build was called for the item id {text!r}"
    assert_guarded_untouched(world)


POOL = ["sword", "shield", "hat", "cape", "wand", "boots"]
item_steps = st.lists(
    st.tuples(
        st.sampled_from(["add", "add", "change", "redraw", "remove"]),
        st.sampled_from(POOL),
        item_fields,
        st.sampled_from([False, False, False, True]),  # ... and now and then the build fails
    ),
    min_size=1, max_size=14,
)


@props(14)
@given(script=item_steps, sketch=st.binary(min_size=1, max_size=300))
def test_any_sequence_of_item_changes_leaves_exactly_the_outfit_the_rules_say(world, kit, script, sketch):
    """S19 - S23 against a small model: what the piece wears, its revision,
    the drawings that are kept and the one folder of files that is left."""
    srv = world.items
    life = world.state["item_lives"] = world.state.get("item_lives", 0) + 1
    name = f"life{life}"
    pid = srv.make(name=name, sketch=sketch)["id"]
    folder = srv.data / pid
    worn: list[Item] = []  # the model: the items, in the order they were put on ...
    pictures: dict[str, bytes] = {}  # ... the picture kept for each ...
    revision = 0  # ... and how many changes were made
    for number, (action, item_id, fields, fails) in enumerate(script, start=1):
        picture = kit.drawing(f"{name} step {number}")
        has = item_id in pictures
        calls = srv.build.count
        world.state["item_error"] = SketchInputError("The stand-in build was told to fail.") if fails else None
        try:
            if action == "add":
                answer = srv.add_item(pid, item_id, picture, **fields)
                expected = 409 if has else 422 if fails else 200
                if expected == 200:
                    worn.append(Item(id=item_id, **fields))
                    pictures[item_id] = picture
            elif action == "remove":
                answer = srv.remove_item(pid, item_id)
                expected = 404 if not has else 422 if fails else 200
                if expected == 200:
                    worn = [item for item in worn if item.id != item_id]
                    del pictures[item_id]
            else:
                if action == "change" and all(value is None for value in fields.values()):
                    fields = {**fields, "flip": True}  # (a change must give at least one field)
                answer = srv.change_item(pid, item_id, picture if action == "redraw" else None, **fields)
                expected = 404 if not has else 422 if fails else 200
                if expected == 200:
                    given = {key: value for key, value in fields.items() if value is not None}
                    worn = [Item.model_validate({**item.model_dump(mode="json"), **given}) if item.id == item_id else item for item in worn]
                    if action == "redraw":
                        pictures[item_id] = picture
        finally:
            world.state["item_error"] = None
        what = f"step {number} ({action} {item_id} {fields}{', build fails' if fails else ''})"
        assert answer.status == expected, f"{what}: expected {expected}, got {answer!r}"
        assert srv.build.count == calls + (1 if expected in (200, 422) else 0), f"{what}: wrong number of builds"
        if expected == 200:
            revision += 1
        else:
            assert set(answer.json()) == {"error"}, f"{what}: a refused or failed change answers with an error document"
            kind = ErrorDocument.model_validate(answer.json()).error.kind
            if expected == 409:
                assert kind == "ItemExists", what
            if expected == 422:
                assert kind == "SketchInputError", what
        document = srv.doc(pid)
        assert document["revision"] == revision and items_of(document) == tuple(worn), f"after {what}"
        if expected == 200:
            assert same(answer.json(), document)

    kit.until(lambda: srv.drawings(pid) == {"base": sketch, **{f"item-{item_id}": picture for item_id, picture in pictures.items()}}, 10,
              what="exactly the piece's drawing and one drawing per item it wears to be kept")
    kit.until(lambda: revision_dirs(srv, pid) == {f"r{revision}"}, 10, what="only the folder of the newest revision to be left")
    document = srv.doc(pid)
    built = [seen for seen in srv.build.calls if seen.report is not None and seen.out_dir.parent.name == pid][-1]
    assert Path(built.request.out_dir).name == f"r{revision}"
    assert built.request.outfit == Outfit(revision=revision, items=tuple(worn))
    assert built.item_bytes == pictures, "the last good build was given a wrong picture"
    assert srv.get(document["files"]["glb"]).body == built.written[f"{name}.glb"], "the model handed out is not that of the last good build"
    assert srv.delete(f"/api/pieces/{pid}").status == 204
    kit.until(lambda: not folder.exists(), 10, what="the piece's folder (its drawings included) to be removed")


@props(40)
@given(chunks=st.lists(st.sampled_from(PLACEHOLDERS) | words, min_size=1, max_size=8),
       change=st.sampled_from(["put on", "change", "redraw", "take off"]))
def test_any_failed_change_whose_error_names_server_folders_comes_back_without_them(world, kit, chunks, change):
    """S21 / S12: a rebuild that fails answers 422 with the error's own name
    and message - minus every server folder - and the piece stays as it was."""
    srv = world.leaky
    assume(any(chunk in PLACEHOLDERS for chunk in chunks))
    pid = leaky_piece(world)
    calls = srv.build.count
    world.state["template"] = "Could not go on: " + " ".join(chunk if chunk in PLACEHOLDERS else chunk.replace("{", "").replace("}", "") for chunk in chunks) + " ."
    try:
        if change == "put on":
            answer = srv.add_item(pid, "hat", kit.drawing("PRIVATE a hat that is never worn"))
        elif change == "change":
            answer = srv.change_item(pid, "sword", x=0.25, hidden=True)
        elif change == "redraw":
            answer = srv.change_item(pid, "sword", kit.drawing("PRIVATE a sword that is never worn"))
        else:
            answer = srv.remove_item(pid, "sword")  # (searched for the folders on arrival - see conftest)
    finally:
        world.state["template"] = None
    assert answer.status == 422, repr(answer)
    assert srv.build.count == calls + 1
    assert set(answer.json()) == {"error"}, f"a failed change answers with an error document, not with a piece: {answer!r}"
    error = ErrorDocument.model_validate(answer.json()).error
    assert error.kind == "SketchInputError"
    assert "<server>" in error.message, f"folders in an error message must be replaced by <server>: {error.message!r}"
    assert error.message.startswith("Could not go on: "), f"the rest of the message must stay: {error.message!r}"
    for chunk in chunks:
        if chunk not in PLACEHOLDERS:
            assert chunk in error.message, f"the word {chunk!r} was lost from the message: {error.message!r}"
    assert same(srv.doc(pid), world.leaky_doc), "after a failed change the piece is exactly as it was"
    kit.until(lambda: srv.drawings(pid) == {"base": world.private["leaky"], "item-sword": world.private["leaky's sword"]}, 10,
              what="the kept drawings to be exactly those from before the failed change")
    kit.until(lambda: revision_dirs(srv, pid) == {"r1"}, 10, what="the folder of the failed attempt to be removed")


# --------------------------------------------------------------------------
# the contract's own models, for items
# --------------------------------------------------------------------------
@props(80)
@given(item_id=item_ids, worn=item_fields, picture=st.binary(min_size=1, max_size=200))
def test_any_valid_item_fits_both_the_models_and_the_yaml(kit, spec, item_id, worn, picture):
    body = {"id": item_id, "drawing": kit.b64(picture), **worn}
    assert spec.problems(body, "ItemRequest") == []
    request = ItemRequest.model_validate_json(json.dumps(body))
    assert request.id == item_id and request.drawing == picture
    assert ItemRequest.model_validate_json(request.model_dump_json()) == request
    item = Item(id=item_id, **worn)
    for field in ITEM_FIELDS:
        assert getattr(request, field) == getattr(item, field), field
    assert spec.problems(item.model_dump(mode="json"), "Item") == []
    document = {"id": "p0123456789abcdef", "name": "x", "status": "done", "created": "2026-01-01T00:00:00Z",
                "revision": 3, "items": [item.model_dump(mode="json")]}
    assert spec.problems(document, "PieceDocument") == []
    assert PieceDocument.model_validate(document).items == (item,)
    given_ = {key: value for key, value in worn.items() if value is not None}
    if given_:
        assert spec.problems(worn, "ItemChange") == []
        change = ItemChange.model_validate_json(json.dumps(worn))
        for field in ITEM_FIELDS:
            assert getattr(change, field) == (getattr(item, field) if field in given_ else None), field
    else:
        with pytest.raises(ValidationError):
            ItemChange.model_validate_json(json.dumps(worn))


@props(120)
@given(text=st.text(max_size=50) | st.from_regex(r"[A-Za-z0-9_-]{1,45}", fullmatch=True)
       | st.sampled_from(sorted(RESERVED_NAMES)).flatmap(lambda name: st.sampled_from([name, name.lower(), name.title()])))
def test_an_item_id_is_accepted_exactly_when_it_is_a_plain_name_of_at_most_40_characters(spec, text):
    fine = is_safe_name(text) and len(text) <= MAX_ITEM_ID_CHARS
    body = {"id": text, "drawing": "aGVsbG8="}
    document = {"id": "p0123456789abcdef", "name": "x", "status": "done", "created": "2026-01-01T00:00:00Z", "items": [{"id": text}]}
    if fine:
        assert ItemRequest.model_validate_json(json.dumps(body)).id == text
        assert Item(id=text).id == text
        assert spec.problems(body, "ItemRequest") == [] and spec.problems(document, "PieceDocument") == []
        return
    for refused in (lambda: ItemRequest.model_validate_json(json.dumps(body)), lambda: Item(id=text), lambda: PieceDocument.model_validate(document)):
        with pytest.raises(ValidationError):
            refused()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", text):  # (the yaml cannot spell out the device names; its pattern says the rest)
        assert spec.problems(body, "ItemRequest") and spec.problems(document, "PieceDocument"), text


# ==========================================================================
# S14 (contract revision 3.1): what a starting server removes, and what not
# ==========================================================================
TIDY_NAMES = {
    "a piece id": lambda base: base,
    "capital P": lambda base: "P" + base[1:],
    "capital digits": lambda base: "p" + base[1:].upper(),
    "one short": lambda base: base[:-1],
    "one long": lambda base: base + "0",
    "not hexadecimal": lambda base: base[:-1] + "g",
    "an ending": lambda base: base + ".bak",
    "a start": lambda base: "x" + base,
    "another alphabet": lambda base: base[:-1] + "\uff11",
}
TIDY_EXTRAS = [f"{DRAWINGS_DIR}/base", f"{DRAWINGS_DIR}/item-hat", "r0/half.glb", "r0/deep/er/x.bin", BASE_RECIPE_FILE, BUILD_SETTINGS_FILE, "notes.txt"]
TIDY_MARKERS = ["yes", "yes", "yes", "not empty", "no", "a similar name", "deeper in the folder", "a folder of that name"]
# what piece.json holds: nothing that says "finished" ...
TIDY_NOT_FINISHED = ["none", "queued", "running", "cut off", "empty", "a list", "a bare text", "no status", "a status that is no text", "another status"]
# ... a record this server can take in ...
TIDY_FINISHED = ["done", "failed"]
# ... or one that says "done"/"failed" but cannot be taken in: never removed on a guess, never listed
TIDY_SAYS_FINISHED = ["done and nothing else", "failed and little else", "done, with an unknown field", "done, of another piece", "failed, of another piece"]
tidy_entries = st.fixed_dictionaries({
    "name": st.sampled_from(sorted(TIDY_NAMES) + ["a piece id"] * 9),
    "marker": st.sampled_from(TIDY_MARKERS),
    "document": st.sampled_from(TIDY_NOT_FINISHED + TIDY_FINISHED * 2 + TIDY_SAYS_FINISHED),
    "extras": st.dictionaries(st.sampled_from(TIDY_EXTRAS), st.binary(max_size=60), max_size=4),
})


def tree(folder: Path) -> dict:
    """Everything below a folder: relative name -> its bytes (None for a folder)."""
    return {path.relative_to(folder).as_posix(): (path.read_bytes() if path.is_file() else None) for path in sorted(folder.rglob("*"))}


def tidy_document(pid: str, status: str, name: str, created: str) -> PieceDocument:
    if status == "done":
        return PieceDocument(
            id=pid, name=name, status=PieceStatus.DONE, created=created, finished=created, recipe=Recipe(subject=name),
            recipe_origin=RecipeOrigin.BASELINE, timings_s={"total": 0.5},
            stats=ShapeStats(vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                             watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=()),
            files={"glb": f"/api/pieces/{pid}/files/{name}.glb"}, bundle=f"/api/pieces/{pid}/bundle.zip",
        )
    if status == "failed":
        return PieceDocument(id=pid, name=name, status=PieceStatus.FAILED, created=created, finished=created,
                             error=PieceError(kind="SketchEmptyError", message="Nothing was drawn."))
    return PieceDocument(id=pid, name=name, status=PieceStatus(status), created=created)


@props(40, shrink=False)
@given(entries=st.lists(tidy_entries, min_size=1, max_size=8),
       loose=st.lists(st.sampled_from(["readme.txt", MARKER_FILE, "p0123456789abcdef", PIECE_DOCUMENT_FILE]), unique=True, max_size=3))
@example(entries=[{"name": "a piece id", "marker": "yes", "document": "none", "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}}], loose=[])
@example(entries=[{"name": "a piece id", "marker": "no", "document": "running", "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}}], loose=[MARKER_FILE])
@example(entries=[{"name": "a piece id", "marker": "yes", "document": "failed", "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}},
                  {"name": "capital P", "marker": "yes", "document": "running", "extras": {}},
                  {"name": "a piece id", "marker": "deeper in the folder", "document": "queued", "extras": {"r0/half.glb": b"half"}},
                  {"name": "a piece id", "marker": "no", "document": "done", "extras": {}}], loose=["readme.txt"])
@example(entries=[{"name": "a piece id", "marker": "yes", "document": "done and nothing else", "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}},
                  {"name": "a piece id", "marker": "yes", "document": "done, of another piece", "extras": {}},
                  {"name": "a piece id", "marker": "not empty", "document": "a status that is no text", "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}},
                  {"name": "a piece id", "marker": "a folder of that name", "document": "none", "extras": {"notes.txt": b"mine"}},
                  {"name": "a piece id", "marker": "yes", "document": "done, with an unknown field", "extras": {}},
                  {"name": "a piece id", "marker": "yes", "document": "a bare text", "extras": {}}], loose=[])
@example(entries=[{"name": name, "marker": "yes", "document": ["none", "running", "queued", "cut off"][index % 4], "extras": {f"{DRAWINGS_DIR}/base": b"a drawing"}}
                  for index, name in enumerate(sorted(set(TIDY_NAMES) - {"a piece id"}))], loose=[MARKER_FILE, "p0123456789abcdef"])
def test_any_data_folder_is_tidied_on_start_exactly_as_the_rule_says(world, kit, entries, loose):
    """S14 for generated data folders.  A folder directly in the data folder
    whose name is a piece id is KNOWN AGAIN when it holds a valid piece.json
    of its own saying done or failed; it is LEFT EXACTLY AS IT WAS (and not
    listed) when its piece.json says done or failed but cannot be taken in;
    else it is REMOVED when it holds the marker - a plain file, empty or not;
    and everything else - any other folder, any file - is left as it was."""
    lab = world.lab
    world.tidied = getattr(world, "tidied", 0) + 1
    data = lab.root / f"s2pdata_tidy_{world.tidied}"
    data.mkdir()
    fate, documents, before = {}, {}, {}
    for index, entry in enumerate(entries):
        base = f"p{index:x}abcdef" + f"{index:x}" * 9
        name = TIDY_NAMES[entry["name"]](base)
        folder = data / name
        folder.mkdir()
        if entry["marker"] in ("yes", "not empty"):
            (folder / MARKER_FILE).write_bytes(b"" if entry["marker"] == "yes" else b"someone wrote into the marker\n")
        elif entry["marker"] == "a folder of that name":
            (folder / MARKER_FILE).mkdir()
            (folder / MARKER_FILE / "inside.txt").write_bytes(b"a folder is not the marker")
        elif entry["marker"] == "a similar name":
            (folder / (MARKER_FILE + ".txt")).write_bytes(b"")
        elif entry["marker"] == "deeper in the folder":
            (folder / DRAWINGS_DIR).mkdir()
            (folder / DRAWINGS_DIR / MARKER_FILE).write_bytes(b"")
        for relative, blob in entry["extras"].items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        kind = entry["document"]
        created = f"2026-03-01T10:{index:02d}:00Z"
        if kind in ("queued", "running", "done", "failed"):
            document = tidy_document(base, kind, f"n{index}", created)
            if kind == "done":
                (folder / "r0").mkdir(exist_ok=True)
                (folder / "r0" / f"n{index}.glb").write_bytes(b"glTF tidy " + base.encode())
            (folder / PIECE_DOCUMENT_FILE).write_text(document.model_dump_json(), encoding="utf-8")
        elif kind != "none":
            other = "pffffffffffffff" + f"{index:02x}"
            (folder / PIECE_DOCUMENT_FILE).write_bytes({
                "cut off": lambda: ('{"id": "%s", "name": "cut", "status": "done", "created": "2026-01-05T10:00:00Z", "fil' % base).encode(),
                "empty": lambda: b"",
                "a list": lambda: b'["done"]',
                "a bare text": lambda: b'"done"',
                "no status": lambda: json.dumps({"id": base, "name": "n", "created": created}).encode(),
                "a status that is no text": lambda: json.dumps({"id": base, "name": "n", "created": created, "status": ["done"]}).encode(),
                "another status": lambda: json.dumps({"id": base, "name": "n", "created": created, "status": "finished"}).encode(),
                "done and nothing else": lambda: b'{"status": "done"}',
                "failed and little else": lambda: json.dumps({"status": "failed", "id": base}).encode(),
                "done, with an unknown field": lambda: json.dumps({**tidy_document(base, "done", "n", created).model_dump(mode="json"), "made_by_version": 99}).encode(),
                "done, of another piece": lambda: tidy_document(other, "done", "n", created).model_dump_json().encode(),
                "failed, of another piece": lambda: tidy_document(other, "failed", "n", created).model_dump_json().encode(),
            }[kind]())
        if entry["name"] == "a piece id" and kind in TIDY_FINISHED:
            fate[name], documents[name] = "known again", document.model_dump(mode="json")
        elif entry["name"] == "a piece id" and kind not in TIDY_SAYS_FINISHED and entry["marker"] in ("yes", "not empty"):
            fate[name] = "removed"
        else:
            fate[name] = "left untouched"
        before[name] = tree(folder)
    for name in loose:
        (data / name).write_bytes(b"loose " + name.encode())
    shown = {name: (entry["marker"], entry["document"], fate[name]) for name, entry in zip(fate, entries)}

    srv = lab.serve(data=data)
    try:
        listing = srv.listing()
        assert {document["id"] for document in listing} == {name for name in fate if fate[name] == "known again"}, f"{shown}"
        for document in listing:
            assert same(document, documents[document["id"]])
        for name in fate:
            if fate[name] == "removed":
                kit.until(lambda: not (data / name).exists(), 10, what=f"the unfinished folder {name} to be removed on start - {shown}")
                assert srv.get(f"/api/pieces/{name}").status == 404
        assert srv.build.count == 0, "tidying up builds nothing"
        srv.make(name="fresh")
    finally:
        srv.stop()
    for name in fate:
        folder = data / name
        if fate[name] == "removed":
            assert not folder.exists(), f"{name} came back - {shown}"
        elif fate[name] == "left untouched":
            assert folder.is_dir(), f"{name!r} was removed, though it is not the server's to remove - {shown}"
            assert tree(folder) == before[name], f"{name!r} was changed, though it is not the server's to touch - {shown}"
        else:
            assert folder.is_dir(), f"the folder of the finished piece {name} was removed - {shown}"
    for name in loose:
        assert (data / name).read_bytes() == b"loose " + name.encode(), f"the file {name!r} in the data folder was changed or removed"
    shutil.rmtree(data, ignore_errors=True)
