"""Property-based tests for ``sketch2piece.client`` (black box, Hypothesis).

Generated input on both sides of the client: whatever a caller may pass in
(pictures, descriptions, field values, ids, addresses, passwords, time
limits, items and how they are worn) and whatever a server may send back
(documents, files, error answers - also ones that say the password back -,
bytes that are no answer at all, file names meant to escape the download
folder).

Hypothesis runs derandomised and without an example database, so every run
tries the same inputs.  All of it happens against one stand-in server on
127.0.0.1.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import string

import pytest
from hypothesis import HealthCheck, Phase, assume, example, given, settings
from hypothesis import strategies as st

from sketch2piece.client import (
    TOKEN_ENV_VAR,
    Client,
    ClientError,
    ClientInputError,
    PieceFailedError,
    ServerRefusedError,
    ServerUnreachableError,
)

GOOD_ID = "p0123456789abcdef"
OTHER_ID = "pfedcba9876543210"
PICTURE = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{n}" for n in range(1, 10)} | {f"LPT{n}" for n in range(1, 10)}
OPTIONAL = ("recipe", "height_mm", "mesh_step", "sprites", "work_size", "formats")
ALWAYS_ALLOWED = {"sketch", "description", "name", "use_model", "wait"}


def props(examples: int, shrink: bool = True):
    """``shrink=False`` for the tests where a failing try may cost seconds of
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


@pytest.fixture(scope="module")
def world(shared_lab):
    lab = shared_lab
    fake = lab.fake()
    fake.add_piece("dragon", pid=GOOD_ID)
    client = Client(fake.url, timeout_s=10)
    return type("World", (), dict(lab=lab, fake=fake, client=client, counter=[0]))


def fresh(world):
    """The stand-in server as it was at the start: one finished piece that
    wears one item (a sword), no special answers, nothing written down."""
    fake = world.fake
    with fake.lock:
        fake.rules.clear()
        fake.requests.clear()
        fake.connections = 0
        fake.mode, fake.polls, fake.finish_as = "done", 0, "done"
        fake.failure = {"kind": "SketchEmptyError", "message": "Nothing was drawn in the picture."}
        fake.item_mode, fake.build_delay = "done", 0.0
        fake.item_failure = {"kind": "SketchInputError", "message": "The picture of the item is not a readable picture."}
        for pid in list(fake.pieces):
            if pid != GOOD_ID:
                del fake.pieces[pid]
        piece = fake.pieces[GOOD_ID]
        piece.extra, piece.drop = {}, ()
        piece.files = {}
        piece.revision, piece.items, piece.drawings = 0, [], {}
        piece.status = "running"
        piece.finish("done")
        piece.wear("sword")
    return fake


json_scalars = st.none() | st.booleans() | st.integers(-(10**9), 10**9) | st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=20)
json_values = st.recursive(json_scalars, lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3), max_leaves=10)
safe_names = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", fullmatch=True).filter(lambda name: name.upper() not in RESERVED)
given_fields = st.fixed_dictionaries(
    {},
    optional={
        "name": safe_names,
        "use_model": st.booleans(),
        "recipe": st.dictionaries(st.text(max_size=8), json_values, max_size=4),
        "height_mm": st.integers(5, 500) | st.floats(5, 500, allow_nan=False),
        "mesh_step": st.integers(1, 8),
        "sprites": st.integers(0, 64),
        "work_size": st.integers(16, 512),
        "formats": st.lists(st.sampled_from(["glb", "stl", "ply", "obj"]), max_size=5),
        "wait": st.booleans(),
    },
)


# --------------------------------------------------------------------------
# what the caller passes in
# --------------------------------------------------------------------------
@props(24)
@given(data=st.binary(min_size=1, max_size=6000), as_file=st.booleans())
def test_any_picture_arrives_byte_for_byte(world, data, as_file):
    fake = fresh(world)
    sketch = data
    if as_file:
        sketch = world.lab.sketch_file("any.png", data)
    world.client.build(sketch)
    (request,) = fake.seen("POST", "/api/pieces")
    assert request.sketch == data
    assert json.loads(request.body)["sketch"] == base64.b64encode(data).decode("ascii")


@props(30)
@given(description=st.text(max_size=400), fields=given_fields)
def test_any_description_and_any_mix_of_fields_arrive_exactly_as_given(world, description, fields):
    fake = fresh(world)
    document = world.client.build(PICTURE, description, **fields)
    (request,) = fake.seen("POST", "/api/pieces")
    assert request.fields is not None, f"the stand-in server could not read the request: {request.body[:200]!r}"
    body = request.fields
    assert body.get("description", "") == description
    for key, value in fields.items():
        if key in ("use_model", "wait"):  # True is also what the server assumes when the field is left out
            assert body.get(key, True) is value, f"{key}={value!r} was given, {body.get(key, 'nothing')!r} was sent"
        else:
            assert key in body and body[key] == value, f"{key}={value!r} was given, {body.get(key, 'nothing')!r} was sent"
            assert isinstance(body[key], bool) == isinstance(value, bool)
    for key in OPTIONAL:
        if key not in fields:
            assert key not in body, f"{key} was not given, yet {body[key]!r} was sent"
    assert set(body) <= ALWAYS_ALLOWED | set(fields)
    assert document["name"] == fields.get("name", "piece")
    assert fake.log() == [("POST", "/api/pieces")]


stems = st.text(alphabet=string.ascii_letters + string.digits + " -_.,()+=!@#$%&'[]{}~", min_size=1, max_size=40).filter(
    lambda stem: stem[0].isalnum() and stem[-1] not in " ." and stem.upper().split(".")[0].strip() not in RESERVED
)


@props(20)
@given(stem=stems, ending=st.sampled_from([".png", ".PNG", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]))
def test_any_file_name_gives_a_default_name_by_the_rule(world, stem, ending):
    """The file name without its ending, every character that is not a
    letter, digit, '-' or '_' replaced by '_'."""
    fake = fresh(world)
    path = world.lab.sketch_file(stem + ending, PICTURE)
    try:
        world.client.build(path)
    finally:
        path.unlink()
    (request,) = fake.seen("POST", "/api/pieces")
    assert request.fields["name"] == re.sub(r"[^A-Za-z0-9_-]", "_", stem)


@props(150)
@given(text=st.text(max_size=24) | st.from_regex(r"[pP][0-9a-fA-F]{14,18}\s?", fullmatch=True) | st.integers() | st.none() | st.binary(max_size=17),
       method=st.sampled_from(["get", "wait", "fetch", "download", "bundle", "delete", "add_item", "change_item", "remove_item"]))
def test_anything_but_a_piece_id_is_refused_before_a_request_is_sent(world, text, method):
    assume(not (isinstance(text, str) and re.fullmatch(r"p[0-9a-f]{16}", text)))
    fake = fresh(world)
    client = world.client
    calls = {
        "get": lambda: client.get(text),
        "wait": lambda: client.wait(text, timeout_s=1.0, poll_s=0.05),
        "fetch": lambda: client.fetch(text, "glb"),
        "download": lambda: client.download(text, world.lab.root / "never"),
        "bundle": lambda: client.bundle(text),
        "delete": lambda: client.delete(text),
        "add_item": lambda: client.add_item(text, PICTURE, "hat"),
        "change_item": lambda: client.change_item(text, "sword", x=0.25),
        "remove_item": lambda: client.remove_item(text, "sword"),
    }
    with pytest.raises(ClientInputError):
        calls[method]()
    assert fake.connections == 0, f"{method}({text!r}) sent {fake.log()}"
    assert GOOD_ID in fake.pieces and [item["id"] for item in fake.pieces[GOOD_ID].items] == ["sword"]


url_parts = st.sampled_from(["http", "https", "ftp", "://", ":", "/", "//", "127.0.0.1", "localhost", "game-pc", "8765", "0", "99999",
                             " ", "\n", "\t", "\x00", "@", "?", "#", "x", "..", "\\", "[", "]", "%20", "\u00e9"])


@props(200)
@given(url=st.lists(url_parts, max_size=7).map("".join) | st.text(max_size=30))
def test_any_text_as_the_address_is_accepted_or_refused_and_nothing_else(url):
    """Creating a client never does anything but return one or raise
    ClientInputError - and what has blanks, control characters or no
    http(s):// in front is always refused."""
    clearly_bad = (
        not url.startswith(("http://", "https://"))
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url)
        or url in ("http://", "https://")
    )
    try:
        client = Client(url)
    except ClientInputError:
        return
    assert not clearly_bad, f"{url!r} was accepted as a server address"
    assert isinstance(repr(client), str)


@props(80)
@given(value=st.none() | st.text(max_size=5) | st.floats(max_value=0) | st.just(float("nan")) | st.integers(max_value=0) | st.lists(st.integers(), max_size=2) | st.binary(max_size=3))
def test_any_time_limit_that_is_not_a_positive_number_is_refused(world, value):
    fake = fresh(world)
    with pytest.raises(ClientInputError):
        Client(fake.url, None, value)
    with pytest.raises(ClientInputError):
        world.client.wait(GOOD_ID, poll_s=value)
    assert fake.connections == 0


@props(60)
@given(tail=st.text(alphabet=st.characters(min_codepoint=0x21, max_codepoint=0x7E), min_size=8, max_size=60))
def test_any_password_stays_out_of_sight_and_travels_whole(world, kit, tail):
    fake = fresh(world)
    token = "tk-" + tail
    client = Client(fake.url, token, timeout_s=10)
    assert token not in repr(client) and token not in str(client)
    assert client.get(GOOD_ID)["id"] == GOOD_ID
    assert fake.requests[-1].all_headers("Authorization") == [f"Bearer {token}"]
    # ... and it shows in none of the three kinds of error: a wrong argument,
    # a refusal by the server, an answer that is no answer (or none at all)
    fake.on("GET", "/api/health", kit.Reply(body=b"<html>not a sketch2piece server</html>", content_type="text/html"))
    fake.on("GET", "/api/pieces", kit.Reply(401, json_body=kit.error_body("Unauthorized", "Wrong password.")))
    fake.on("DELETE", None, kit.Reply(close=True))
    for call, kind in ((lambda: client.get("not-an-id"), ClientInputError), (lambda: client.get(OTHER_ID), ServerRefusedError),
                       (client.pieces, ServerRefusedError), (client.health, ServerUnreachableError),
                       (lambda: client.delete(GOOD_ID), ServerUnreachableError),
                       (lambda: client.add_item(GOOD_ID, PICTURE, "not an id"), ClientInputError),
                       (lambda: client.add_item(GOOD_ID, PICTURE, "sword"), ServerRefusedError),
                       (lambda: client.change_item(GOOD_ID, "nothing-like-it", x=0.5), ServerRefusedError),
                       (lambda: client.change_item(GOOD_ID, "sword", x="left"), ClientInputError),
                       (lambda: client.remove_item(GOOD_ID, "sword"), ServerUnreachableError)):
        with pytest.raises(kind) as caught:
            call()
        assert token not in kit.chain_text(caught.value), f"the password shows in {caught.value!r} or in what is chained to it"
    assert all(request.all_headers("Authorization") == [f"Bearer {token}"] for request in fake.requests)


# --------------------------------------------------------------------------
# what the server sends back
# --------------------------------------------------------------------------
@props(60)
@given(content=st.binary(max_size=30_000), key=st.sampled_from(["glb", "texture", "sprites", "prompt"]))
def test_any_file_content_comes_back_byte_for_byte(world, content, key):
    fake = fresh(world)
    piece = fake.pieces[GOOD_ID]
    piece.put(key, f"dragon_{key}.bin", content)
    assert world.client.fetch(GOOD_ID, key) == content
    dest = world.lab.root / "content"
    try:
        written = world.client.download(GOOD_ID, dest, keys=[key])
        assert written[key].read_bytes() == content and written[key].name == f"dragon_{key}.bin"
    finally:
        shutil.rmtree(dest, ignore_errors=True)


@props(80)
@given(extra=st.dictionaries(st.text(max_size=10).map(lambda key: "x_" + key), json_values, max_size=5),
       status=st.sampled_from(["queued", "running", "done", "failed"]))
def test_any_document_is_handed_back_exactly_as_the_server_sent_it(world, extra, status):
    fake = fresh(world)
    piece = fake.add_piece("any", status=status, polls_left=10**9)
    piece.extra = extra
    expected = json.loads(json.dumps(piece.document()))
    assert world.client.get(piece.id) == expected
    listing = world.client.pieces()
    assert listing[0] == expected and len(listing) == 2


@props(120)
@given(status=st.integers(400, 599), kind=st.text(min_size=1, max_size=40), message=st.text(max_size=300),
       method=st.sampled_from(["health", "build", "get", "wait", "pieces", "fetch", "download", "bundle", "delete",
                               "add_item", "change_item", "remove_item", "add_item", "change_item", "remove_item"]))
@example(status=409, kind="ItemExists", message="", method="add_item")
@example(status=409, kind="Busy", message="Another change of this piece is still running; try again.", method="change_item")
@example(status=409, kind="NotChangeable", message="The server no longer has the drawings of this piece.", method="remove_item")
@example(status=422, kind="SketchInputError", message="The picture of the item is not a readable picture.", method="change_item")
@example(status=422, kind=" ", message="\n", method="add_item")
@example(status=503, kind="Busy", message="Too many requests are waiting; try again later.", method="remove_item")
@example(status=500, kind="InternalError", message="Something went wrong on the server while rebuilding.", method="add_item")
@example(status=404, kind="NotFound", message="The piece wears no such item.", method="remove_item")
@example(status=503, kind="Busy", message="Too many pieces are waiting; try again in a moment.", method="build")
@example(status=429, kind="Busy", message="Slow down.", method="build")
@example(status=500, kind="InternalError", message="Something unexpected went wrong.", method="build")
@example(status=401, kind="Unauthorized", message="This server needs its password.", method="fetch")
@example(status=413, kind="TooLarge", message="", method="build")
def test_any_error_answer_is_carried_by_ServerRefusedError(world, kit, status, kind, message, method):
    fake = fresh(world)
    client = world.client
    fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
    calls = {
        "health": client.health,
        "build": lambda: client.build(PICTURE, "x"),
        "get": lambda: client.get(GOOD_ID),
        "wait": lambda: client.wait(GOOD_ID, timeout_s=2.0, poll_s=0.05),
        "pieces": client.pieces,
        "fetch": lambda: client.fetch(GOOD_ID, "glb"),
        "download": lambda: client.download(GOOD_ID, world.lab.root / "never"),
        "bundle": lambda: client.bundle(GOOD_ID),
        "delete": lambda: client.delete(GOOD_ID),
        "add_item": lambda: client.add_item(GOOD_ID, PICTURE, "hat"),
        "change_item": lambda: client.change_item(GOOD_ID, "sword", x=0.25),
        "remove_item": lambda: client.remove_item(GOOD_ID, "sword"),
    }
    with pytest.raises(ServerRefusedError) as caught:
        calls[method]()
    error = caught.value
    assert (error.status, error.kind, error.message) == (status, kind, message)
    assert not isinstance(error, PieceFailedError)
    if method == "build":
        assert fake.log() == [("POST", "/api/pieces")]
    if method.endswith("_item"):  # K11/K12: one request, and a refused change is not tried again
        items_at = f"/api/pieces/{GOOD_ID}/items"
        assert fake.log() == [{"add_item": ("POST", items_at), "change_item": ("PATCH", items_at + "/sword"),
                               "remove_item": ("DELETE", items_at + "/sword")}[method]], f"{method} sent {fake.log()}"


@props(24)
@given(kind=st.text(min_size=1, max_size=40), message=st.text(max_size=300), polled=st.booleans())
def test_any_failed_piece_raises_PieceFailedError_with_its_document(world, kind, message, polled):
    fake = fresh(world)
    fake.failure = {"kind": kind, "message": message}
    if polled:
        piece = fake.add_piece("blank", status="running", final="failed")
        piece.error = dict(fake.failure)
        call = lambda: world.client.wait(piece.id, timeout_s=5.0, poll_s=0.05)  # noqa: E731
    else:
        fake.mode = "failed"
        call = lambda: world.client.build(PICTURE, "blank")  # noqa: E731
    with pytest.raises(PieceFailedError) as caught:
        call()
    error = caught.value
    (document,) = [piece.document() for piece in fake.pieces.values() if piece.id != GOOD_ID]
    assert (error.kind, error.message) == (kind, message)
    assert error.piece == json.loads(json.dumps(document)) and error.piece["status"] == "failed"
    assert isinstance(error.status, int) and (polled or error.status == 422)


@props(120)
@given(raw=st.binary(max_size=200) | st.binary(max_size=200).map(lambda tail: b"HTTP/1.1 200 OK\r\n" + tail)
       | st.binary(max_size=200).map(lambda tail: b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + tail)
       | st.text(max_size=80).map(lambda text: b"HTTP/1.1 200 OK\r\n\r\n" + json.dumps(text).encode()),
       method=st.sampled_from(["health", "build", "get", "pieces", "fetch", "download", "bundle", "delete", "add_item", "change_item", "remove_item"]))
def test_any_bytes_for_an_answer_raise_nothing_but_the_clients_own_errors(world, kit, raw, method):
    fake = fresh(world)
    client = Client(fake.url, timeout_s=3)
    fake.on(None, None, kit.Reply(raw=raw))
    calls = {
        "health": client.health,
        "build": lambda: client.build(PICTURE, "x"),
        "get": lambda: client.get(GOOD_ID),
        "pieces": client.pieces,
        "fetch": lambda: client.fetch(GOOD_ID, "glb"),
        "download": lambda: client.download(GOOD_ID, world.lab.root / "never"),
        "bundle": lambda: client.bundle(GOOD_ID),
        "delete": lambda: client.delete(GOOD_ID),
        "add_item": lambda: client.add_item(GOOD_ID, PICTURE, "hat"),
        "change_item": lambda: client.change_item(GOOD_ID, "sword", x=0.25),
        "remove_item": lambda: client.remove_item(GOOD_ID, "sword"),
    }
    try:
        result = calls[method]()
    except ClientError as problem:
        assert isinstance(problem, (ServerUnreachableError, ServerRefusedError)), f"{method}: {problem!r}"
    else:
        assert method in ("bundle", "delete"), f"{method} made {result!r} of the answer {raw[:60]!r}"


name_parts = st.sampled_from(["..", ".", "/", "\\", ":", "%2e", "%2f", "%5c", "%00", "a", "evil.txt", "\x00", "\n", "\x1f", "\x7f", " ", "C:", "sub", "~", "$", "\u00e9", "+", "="])


@props(120)
@given(parts=st.lists(name_parts, max_size=6), all_keys=st.booleans())
def test_any_file_name_from_the_server_never_writes_outside_dest_dir(world, kit, parts, all_keys):
    """K10 for generated names: a name that is not a plain file name is
    refused and nothing is written for it; whatever else the server calls a
    file, nothing ever lands outside the download folder."""
    fake = fresh(world)
    lab = world.lab
    piece = fake.pieces[GOOD_ID]
    tail = "".join(parts)
    address = f"/api/pieces/{GOOD_ID}/files/{tail}"
    usual = {a for a, _ in piece.files.values()}
    piece.files = {"evil": [address, kit.EVIL]} if not all_keys else {**piece.files, "evil": [address, kit.EVIL]}
    fake.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if "/files/" in seen.target and seen.target not in usual else None)
    last = address.rsplit("/", 1)[1]
    hostile = last in ("", ".", "..") or any(ch in last for ch in "\\:") or any(ord(ch) < 32 for ch in last)
    plain = "/" not in tail and re.fullmatch(r"[a-z]+(\.[a-z]+)*", tail) is not None  # one ordinary name, nothing else
    world.counter[0] += 1
    dest = lab.root / "inner" / f"dest{world.counter[0]}"
    before = kit.listing(lab.root)
    try:
        try:
            written = world.client.download(GOOD_ID, dest, keys=None if all_keys else ["evil"])
        except ServerUnreachableError:
            written = None
        after = kit.listing(lab.root)
        inside = f"inner/dest{world.counter[0]}/"
        new = {path for path, data in after.items() if path not in before and data is not None}
        outside = {path for path in new if not path.startswith(inside)}
        assert outside == set(), f"{tail!r}: written outside dest_dir: {sorted(outside)}"
        assert {path: data for path, data in after.items() if path in before} == before, f"{tail!r}: an existing file was changed"
        if hostile:
            assert written is None, f"{last!r} is not a plain file name, yet download() went through with it"
            assert not any((lab.root / path).read_bytes() == kit.EVIL for path in new), f"{last!r}: its content was saved"
        elif plain and not hostile:
            assert written is not None, f"{last!r} is a plain file name, yet download() refused it"
        if written is not None:
            assert written["evil"].resolve().parent == dest.resolve() and written["evil"].read_bytes() == kit.EVIL
            if plain:
                assert written["evil"].name == last
    finally:
        shutil.rmtree(lab.root / "inner", ignore_errors=True)


@props(100, shrink=False)
@given(address=st.text(max_size=60) | st.lists(st.sampled_from(["/", "api", "pieces", "files", GOOD_ID, "..", "http://127.0.0.1:9", "//", "x.glb", "?", "#", "%2f", " "]), max_size=8).map("".join))
def test_any_text_as_a_file_address_is_used_only_under_api_pieces(world, kit, address):
    """K4 for generated addresses: one that does not start with /api/pieces/
    is refused; nothing but the client's own errors ever comes out; and no
    request leaves for anything that does not start with /api/pieces/."""
    fake = fresh(world)
    piece = fake.pieces[GOOD_ID]
    piece.files = {"glb": [address, kit.EVIL]}
    fake.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if seen.target != f"/api/pieces/{GOOD_ID}" else None)
    try:
        data = world.client.fetch(GOOD_ID, "glb")
    except ClientError as problem:
        data = None
        assert isinstance(problem, (ServerUnreachableError, ServerRefusedError)), repr(problem)
        if not address.startswith("/api/pieces/"):
            assert isinstance(problem, ServerUnreachableError)
    else:
        assert address.startswith("/api/pieces/"), f"fetch() used the address {address!r}"
        assert isinstance(data, bytes)
    for method, target in fake.log():
        assert target.startswith("/api/pieces/"), f"the client asked for {target!r}"


# ==========================================================================
# ==========================================================================
#   Contract revision 3: what a piece wears  (K11, K12, and K5 with K2)
# ==========================================================================
# ==========================================================================
ITEMS_AT = f"/api/pieces/{GOOD_ID}/items"
ITEM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
ITEM_REQUESTS = {"add_item": ("POST", ITEMS_AT), "change_item": ("PATCH", ITEMS_AT + "/sword"), "remove_item": ("DELETE", ITEMS_AT + "/sword")}

item_ids = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", fullmatch=True).filter(lambda name: name.upper() not in RESERVED and name != "sword")
shares = st.floats(-1, 2, allow_nan=False) | st.integers(-1, 2)
item_settings = st.fixed_dictionaries(
    {},
    optional={
        "placement": st.sampled_from(["front", "beside", "behind", "painted", "erase"]),
        "x": shares,
        "y": shares,
        "scale": st.floats(0.05, 4, allow_nan=False) | st.integers(1, 4),
        "rotate_deg": st.floats(-360, 360, allow_nan=False) | st.integers(-360, 360),
        "flip": st.booleans(),
        "thickness": st.sampled_from(["flat", "thin", "normal", "round"]),
        "hidden": st.booleans(),
    },
)


def as_json(document):
    """A document as it looks after its journey through JSON."""
    return json.loads(json.dumps(document))


def sent_as_given(body: dict, given: dict, what: str) -> None:
    """True stays true and 0 stays 0: a yes/no setting is never sent as a
    number, a number never as yes/no."""
    for key, value in given.items():
        assert isinstance(body[key], bool) == isinstance(value, bool), f"{what}: {key}={value!r} was given, {body[key]!r} was sent"


@props(60)
@given(item_id=item_ids, given_settings=item_settings, drawing=st.binary(min_size=1, max_size=3000), as_file=st.booleans())
@example(item_id="a", given_settings={"x": 0, "y": 0.0, "flip": False, "hidden": False, "rotate_deg": 0, "scale": 1}, drawing=b"\x00", as_file=False)
@example(item_id="A" * 40, given_settings={}, drawing=b"\r\n", as_file=True)
@example(item_id="0-_", given_settings={"placement": "erase", "x": -1, "y": 2, "scale": 0.05, "rotate_deg": -360.0, "flip": True, "thickness": "round", "hidden": True},
         drawing=bytes(range(256)), as_file=True)
def test_any_item_with_any_mix_of_settings_is_put_on_exactly_as_given(world, kit, item_id, given_settings, drawing, as_file):
    """K11: one POST; the id, the picture and exactly the settings that were
    given - nothing made up for the ones left out; back comes the server's
    new document."""
    fake = fresh(world)
    before = fake.pieces[GOOD_ID].document()
    picture = world.lab.sketch_file("anything.png", drawing) if as_file else drawing
    document = world.client.add_item(GOOD_ID, picture, item_id, **given_settings)
    assert fake.log() == [("POST", ITEMS_AT)], f"exactly one request per call, saw {fake.log()}"
    request = fake.requests[0]
    body = request.json()
    assert body == {"id": item_id, "drawing": base64.b64encode(drawing).decode("ascii"), **given_settings}
    sent_as_given(body, given_settings, "add_item")
    assert request.drawing == drawing
    assert document == as_json(fake.pieces[GOOD_ID].document()), "the document comes back exactly as the server sent it"
    assert document["revision"] == before["revision"] + 1 and document["status"] == "done"
    assert document["items"] == as_json(before["items"] + [{"id": item_id, **kit.ITEM_DEFAULTS, **given_settings}])
    assert document["files"] == before["files"]


@props(60)
@given(given_settings=item_settings, drawing=st.none() | st.binary(min_size=1, max_size=3000), as_file=st.booleans())
@example(given_settings={"hidden": False}, drawing=None, as_file=False)
@example(given_settings={"x": 0}, drawing=None, as_file=False)
@example(given_settings={}, drawing=b"\x00", as_file=False)
def test_any_change_of_an_item_sends_exactly_what_was_given(world, given_settings, drawing, as_file):
    """K11: one PATCH with only the fields that were given (a new drawing
    included when there is one)."""
    assume(given_settings or drawing is not None)
    fake = fresh(world)
    before = fake.pieces[GOOD_ID].document()
    arguments = dict(given_settings)
    expected = dict(given_settings)
    if drawing is not None:
        arguments["drawing"] = world.lab.sketch_file("new.png", drawing) if as_file else drawing
        expected["drawing"] = base64.b64encode(drawing).decode("ascii")
    document = world.client.change_item(GOOD_ID, "sword", **arguments)
    assert fake.log() == [("PATCH", ITEMS_AT + "/sword")], f"exactly one request per call, saw {fake.log()}"
    request = fake.requests[0]
    body = request.json()
    assert body == expected, "only what was given is sent"
    sent_as_given(body, given_settings, "change_item")
    assert request.drawing == drawing
    assert document == as_json(fake.pieces[GOOD_ID].document())
    assert document["revision"] == before["revision"] + 1
    assert document["items"] == as_json([{**before["items"][0], **given_settings}])
    assert fake.pieces[GOOD_ID].drawings["sword"] == (drawing if drawing is not None else b"a drawing")


def test_changing_nothing_is_refused_whatever_else_is_right(world):
    fake = fresh(world)
    with pytest.raises(ClientInputError):
        world.client.change_item(GOOD_ID, "sword")
    with pytest.raises(ClientInputError):
        world.client.change_item(GOOD_ID, "sword", drawing=None, placement=None, x=None, y=None, scale=None, rotate_deg=None, flip=None,
                                 thickness=None, hidden=None)
    assert fake.connections == 0


spoilers = st.sampled_from([" ", "\n", "\r\n", "\t", "/", "\\", ".", "..", "%2f", "%00", "?", "#", "\x00", "\x7f", ":", "+", "'", '"', "*", "<", "&", ";", "@", "!"])
odd_item_ids = (
    st.text(max_size=45)
    | st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,44}", fullmatch=True)
    | st.from_regex(r"[_-][A-Za-z0-9_-]{0,10}", fullmatch=True)
    | st.tuples(item_ids, spoilers, st.sampled_from(["front", "middle", "end"])).map(
        lambda parts: {"front": parts[1] + parts[0], "middle": parts[0][: len(parts[0]) // 2] + parts[1] + parts[0][len(parts[0]) // 2:], "end": parts[0] + parts[1]}[parts[2]]
    )
    | st.integers()
    | st.floats(allow_nan=False)
    | st.booleans()
    | st.binary(max_size=8)
    | st.lists(st.text(max_size=3), max_size=2)
)


def maybe_a_name_elsewhere(text) -> bool:
    """Not an item id by the letters A-Z, but one if 'letters and digits'
    were read to include other alphabets - which the contract does not
    spell out."""
    return (isinstance(text, str) and 0 < len(text) <= 40 and not text.isascii() and text[0].isalnum()
            and all(ch.isalnum() or ch in "-_" for ch in text))


@props(250)
@given(text=odd_item_ids)
@example(text="")
@example(text="h" * 40)
@example(text="h" * 41)
@example(text="hat\n")
@example(text="-hat")
@example(text="_hat")
@example(text="Hat_2-b")
@example(text="7")
@example(text="sword/../sword")
@example(text="h\u00e4t")
@example(text="\uff48\uff41\uff54")
def test_any_text_as_an_item_id_is_used_exactly_when_it_is_a_plain_name(world, text):
    """K12: 1-40 letters, digits, '-' or '_', starting with a letter or
    digit.  Such an id goes into the request exactly as it is; anything else
    is refused before a request is sent."""
    assume(not (isinstance(text, str) and (text == "sword" or text.upper() in RESERVED)))
    fake = fresh(world)
    client = world.client
    before = fake.pieces[GOOD_ID].document()
    calls = (lambda: client.add_item(GOOD_ID, PICTURE, text), lambda: client.change_item(GOOD_ID, text, flip=True),
             lambda: client.remove_item(GOOD_ID, text))
    if isinstance(text, str) and ITEM_ID.fullmatch(text):
        document = calls[0]()
        assert fake.log() == [("POST", ITEMS_AT)] and fake.requests[0].json()["id"] == text
        assert [item["id"] for item in document["items"]] == ["sword", text]
        document = calls[1]()
        assert fake.log()[1:] == [("PATCH", f"{ITEMS_AT}/{text}")], f"the id goes into the address as it is, saw {fake.log()[1:]}"
        assert document["items"][-1]["flip"] is True and document["items"][-1]["id"] == text
        document = calls[2]()
        assert fake.log()[2:] == [("DELETE", f"{ITEMS_AT}/{text}")], f"the id goes into the address as it is, saw {fake.log()[2:]}"
        assert fake.requests[2].body == b"", "taking an item off needs no body"
        assert [item["id"] for item in document["items"]] == ["sword"]
    elif maybe_a_name_elsewhere(text):
        for call in calls:
            with pytest.raises(ClientError) as caught:
                call()
            assert isinstance(caught.value, (ClientInputError, ServerRefusedError)), repr(caught.value)
            if isinstance(caught.value, ServerRefusedError):
                assert caught.value.status in (400, 404)
        assert fake.pieces[GOOD_ID].document() == before
    else:
        for call in calls:
            with pytest.raises(ClientInputError):
                call()
        assert fake.connections == 0, f"item_id={text!r} is not an item id, yet this was sent: {fake.log()}"
        assert fake.pieces[GOOD_ID].document() == before


@props(30)
@given(drawing=st.binary(min_size=1, max_size=600), given_settings=item_settings, as_bytearray=st.booleans())
def test_any_bytes_without_an_item_id_are_called_item(world, drawing, given_settings, as_bytearray):
    """Bytes have no file name to call the item after: the id is "item"."""
    fake = fresh(world)
    document = world.client.add_item(GOOD_ID, bytearray(drawing) if as_bytearray else drawing, **given_settings)
    assert fake.log() == [("POST", ITEMS_AT)]
    assert fake.requests[0].json() == {"id": "item", "drawing": base64.b64encode(drawing).decode("ascii"), **given_settings}
    assert document["items"][-1]["id"] == "item"


def default_item_id(stem: str) -> str:
    """The rule of contracts/client.py (revision 3.1), step by step: every
    character that is not a letter, digit, '-' or '_' replaced by '_', any
    '_' and '-' at the start dropped, cut to 40 characters; "item" when
    nothing usable is left."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem).lstrip("_-")[:40] or "item"


# file names as people write them: any start, blanks and signs anywhere,
# letters and digits of other alphabets, often longer than an id may be
long_stems = st.text(
    alphabet=string.ascii_letters + string.digits + " -_.,()+=!@#$%&'[]{}~" + "\u00e9\u00df\u00c4\u043c\u0435\u0447\u5263\uff11\u0663", min_size=1, max_size=70,
).filter(
    lambda stem: not stem.startswith(".") and stem[-1] not in " ." and stem.upper().split(".")[0].strip() not in RESERVED
    and default_item_id(stem).upper() not in RESERVED and default_item_id(stem) != "sword"
)


@props(120)
@given(stem=long_stems, ending=st.sampled_from([".png", ".PNG", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]), as_text=st.booleans())
@example(stem="x" * 41, ending=".png", as_text=True)
@example(stem="my sword (final).v2", ending=".PNG", as_text=False)
@example(stem="_hat", ending=".png", as_text=False)
@example(stem="-_- hat", ending=".png", as_text=True)
@example(stem="(1) " + "y" * 60, ending=".jpg", as_text=False)
@example(stem="!" * 41 + "z", ending=".png", as_text=True)
@example(stem="\u043c\u0435\u0447", ending=".png", as_text=False)
@example(stem="\u00e9p\u00e9e \uff11", ending=".webp", as_text=True)
@example(stem="___", ending=".gif", as_text=False)
def test_any_file_name_gives_the_default_item_id_by_the_rule(world, stem, ending, as_text):
    """The file name without its ending, every character that is not a
    letter, digit, '-' or '_' replaced by '_', any '_' and '-' at the start
    dropped, cut to 40 characters - and "item" when nothing usable is left.
    Whatever the name, what comes out is an id the server takes."""
    fake = fresh(world)
    path = world.lab.sketch_file(stem + ending, PICTURE)
    expected = default_item_id(stem)
    assert ITEM_ID.fullmatch(expected), "(the rule itself always gives a usable id)"
    try:
        document = world.client.add_item(GOOD_ID, str(path) if as_text else path)
    finally:
        path.unlink()
    assert fake.log() == [("POST", ITEMS_AT)]
    assert fake.requests[0].json() == {"id": expected, "drawing": base64.b64encode(PICTURE).decode("ascii")}, f"{stem + ending!r} should give the id {expected!r}"
    assert document["items"][-1]["id"] == expected


wrong_values = st.one_of(
    st.tuples(st.sampled_from(["placement", "thickness"]), st.integers() | st.booleans() | st.floats(allow_nan=False) | st.binary(max_size=4) | st.lists(st.text(max_size=3), max_size=2)),
    st.tuples(st.sampled_from(["x", "y", "scale", "rotate_deg"]), st.text(max_size=6) | st.binary(max_size=4) | st.lists(st.integers(), max_size=2) | st.dictionaries(st.text(max_size=2), st.integers(), max_size=1)),
    st.tuples(st.sampled_from(["flip", "hidden"]), st.text(max_size=6) | st.binary(max_size=4) | st.floats(allow_nan=False).filter(lambda value: value not in (0, 1)) | st.lists(st.booleans(), max_size=2)),
)


@props(120)
@given(wrong=wrong_values, good=item_settings, method=st.sampled_from(["add_item", "change_item"]))
@example(wrong=("x", "0.5"), good={}, method="add_item")
@example(wrong=("flip", "yes"), good={"x": 0.5}, method="change_item")
@example(wrong=("placement", 3), good={"hidden": True}, method="add_item")
def test_any_setting_of_the_wrong_type_stops_the_request_before_it_is_sent(world, wrong, good, method):
    """K12: a text where a number is due, a number where a word is due, a
    text where yes/no is due - refused by the client itself, also when every
    other setting is fine."""
    fake = fresh(world)
    settings = {**good, wrong[0]: wrong[1]}
    with pytest.raises(ClientInputError):
        if method == "add_item":
            world.client.add_item(GOOD_ID, PICTURE, "hat", **settings)
        else:
            world.client.change_item(GOOD_ID, "sword", **settings)
    assert fake.connections == 0, f"{method}({wrong[0]}={wrong[1]!r}) sent {fake.log()}"


not_pictures = st.one_of(
    st.one_of(st.integers(), st.floats(allow_nan=False), st.booleans(), st.lists(st.binary(max_size=3), max_size=2),
              st.dictionaries(st.text(max_size=3), st.integers(), max_size=1), st.just(b""), st.just(bytearray())).map(lambda value: ("value", value)),
    st.tuples(st.sampled_from(["missing", "missing as text", "folder", "folder as text", "empty file", "empty file as text"]),
              st.text(alphabet=string.ascii_letters + string.digits + "_-", min_size=1, max_size=20)),
)


@props(80)
@given(what=not_pictures, method=st.sampled_from(["add_item", "change_item"]), good=item_settings)
@example(what=("value", b""), method="change_item", good={"x": 0.5})
@example(what=("empty file", "hat"), method="add_item", good={})
@example(what=("folder as text", "hat"), method="change_item", good={"flip": True})
def test_any_drawing_that_is_no_picture_to_send_stops_the_request_before_it_is_sent(world, what, method, good):
    """K12: neither a path nor bytes, a file that is not there, a folder, an
    empty file, empty bytes - also when everything else is fine."""
    fake = fresh(world)
    lab = world.lab
    kind, value = what
    made = None
    if kind == "value":
        drawing = value
    else:
        if kind.startswith("missing"):
            drawing = lab.folder("sketches") / f"no_such_{value}.png"
        elif kind.startswith("folder"):
            drawing = made = lab.folder(f"folder_{value}.png")
        else:
            drawing = made = lab.sketch_file(f"empty_{value}.png", b"")
        if kind.endswith("as text"):
            drawing = str(drawing)
    try:
        with pytest.raises(ClientInputError):
            if method == "add_item":
                world.client.add_item(GOOD_ID, drawing, "hat", **good)
            else:
                world.client.change_item(GOOD_ID, "sword", drawing=drawing, **good)
    finally:
        if made is not None:
            made.rmdir() if made.is_dir() else made.unlink()
    assert fake.connections == 0, f"{method}(drawing={drawing!r}) sent {fake.log()}"


# --------------------------------------------------------------------------
# K5 with K2: the password said back by a server
# --------------------------------------------------------------------------
SECRET_LETTERS = string.ascii_lowercase + string.digits
secrets = st.text(alphabet=SECRET_LETTERS, min_size=5, max_size=40).map(lambda tail: "tk9" + tail)
around = st.text(alphabet=st.characters(blacklist_characters=SECRET_LETTERS, blacklist_categories=("Cs",)), max_size=30)


def blotted(got: str, sent: str, secret: str, what: str) -> None:
    """``got`` is ``sent`` with every occurrence of ``secret`` blotted out
    and everything else still there, in order - and simply ``sent`` when the
    secret is not in it."""
    assert isinstance(got, str), f"{what}: {got!r}"
    if secret not in sent:
        assert got == sent, f"{what}: the password is not in it, so it is passed on exactly as it came"
        return
    assert secret not in got, f"{what}: the password shows"
    rest = sent.split(secret)
    assert got.startswith(rest[0]) and got.endswith(rest[-1]), f"{what}: what was around the password must stay ({got!r})"
    position = 0
    for part in rest:
        found = got.find(part, position)
        assert found >= 0, f"{what}: {part!r} was lost from {got!r}"
        position = found + len(part)


def every_call(client, world) -> dict:
    return {
        "health": client.health,
        "build": lambda: client.build(PICTURE, "x"),
        "get": lambda: client.get(GOOD_ID),
        "wait": lambda: client.wait(GOOD_ID, timeout_s=2.0, poll_s=0.05),
        "pieces": client.pieces,
        "fetch": lambda: client.fetch(GOOD_ID, "glb"),
        "download": lambda: client.download(GOOD_ID, world.lab.root / "never"),
        "bundle": lambda: client.bundle(GOOD_ID),
        "delete": lambda: client.delete(GOOD_ID),
        "add_item": lambda: client.add_item(GOOD_ID, PICTURE, "hat"),
        "change_item": lambda: client.change_item(GOOD_ID, "sword", x=0.25),
        "remove_item": lambda: client.remove_item(GOOD_ID, "sword"),
    }


@props(150)
@given(secret=secrets, kind_parts=st.lists(around, min_size=1, max_size=3), message_parts=st.lists(around, min_size=1, max_size=4),
       status=st.integers(400, 599), method=st.sampled_from(sorted(ITEM_REQUESTS) * 3 + ["health", "build", "get", "wait", "pieces", "fetch", "download", "bundle", "delete"]),
       from_environment=st.booleans())
@example(secret="tk9secret", kind_parts=["Unauthorized"], message_parts=["'Bearer ", "' is not the password."], status=401, method="add_item", from_environment=False)
@example(secret="tk9secret", kind_parts=["", ""], message_parts=["", "", ""], status=409, method="change_item", from_environment=True)
@example(secret="tk9secret", kind_parts=["Busy"], message_parts=[""], status=503, method="remove_item", from_environment=False)
@example(secret="tk9secret", kind_parts=["Sketch", "Error"], message_parts=["  ", "\n"], status=422, method="add_item", from_environment=True)
def test_any_password_a_server_says_back_is_blotted_out_and_everything_around_it_stays(world, kit, secret, kind_parts, message_parts, status, method, from_environment):
    """K5: kind and message exactly as the server gave them - except that
    the password's text, if it occurs in them, is blotted out (K2 first).
    Whether the password came as an argument or from the environment."""
    kind, message = secret.join(kind_parts), secret.join(message_parts)
    assume(kind)
    fake = fresh(world)
    try:
        if from_environment:
            world.lab.mp.setenv(TOKEN_ENV_VAR, secret)
            client = Client(fake.url, timeout_s=10)
        else:
            client = Client(fake.url, secret, timeout_s=10)
        fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
        with pytest.raises(ServerRefusedError) as caught:
            every_call(client, world)[method]()
    finally:
        world.lab.mp.delenv(TOKEN_ENV_VAR, raising=False)
    error = caught.value
    assert error.status == status and not isinstance(error, PieceFailedError)
    assert fake.requests and all(request.all_headers("Authorization") == [f"Bearer {secret}"] for request in fake.requests)
    assert secret not in kit.chain_text(error) and secret not in repr(error.args), f"{method}: the password shows in the error"
    blotted(error.kind, kind, secret, f"{method}: kind")
    blotted(error.message, message, secret, f"{method}: message")
    if method in ITEM_REQUESTS:
        assert fake.log() == [ITEM_REQUESTS[method]], f"a refused change is not sent again: {fake.log()}"


@props(24)
@given(secret=secrets, kind_parts=st.lists(around, min_size=1, max_size=3), message_parts=st.lists(around, min_size=1, max_size=3), polled=st.booleans())
@example(secret="tk9secret", kind_parts=["SketchEmptyError"], message_parts=["Nothing (", ") was drawn."], polled=True)
@example(secret="tk9secret", kind_parts=["Sketch", "Error"], message_parts=["", ""], polled=False)
def test_any_password_in_a_failed_pieces_error_is_blotted_out_too(world, secret, kind_parts, message_parts, polled):
    """K5: 'The same holds for PieceFailedError.'"""
    kind, message = secret.join(kind_parts), secret.join(message_parts)
    assume(kind)
    fake = fresh(world)
    fake.failure = {"kind": kind, "message": message}
    client = Client(fake.url, secret, timeout_s=10)
    if polled:
        piece = fake.add_piece("blank", status="running", final="failed")
        piece.error = dict(fake.failure)
        call = lambda: client.wait(piece.id, timeout_s=5.0, poll_s=0.05)  # noqa: E731
    else:
        fake.mode = "failed"
        call = lambda: client.build(PICTURE, "blank")  # noqa: E731
    with pytest.raises(PieceFailedError) as caught:
        call()
    error = caught.value
    assert secret not in str(error), "the password shows in the error's text"
    blotted(error.kind, kind, secret, "kind")
    blotted(error.message, message, secret, "message")
    assert error.piece["status"] == "failed"


@props(60)
@given(status=st.sampled_from([200, 201, 202]), answer=json_values, method=st.sampled_from(sorted(ITEM_REQUESTS)))
@example(status=200, answer=None, method="remove_item")
@example(status=200, answer={}, method="add_item")
@example(status=200, answer={"id": GOOD_ID}, method="change_item")
@example(status=200, answer=[], method="add_item")
@example(status=200, answer="", method="remove_item")
@example(status=200, answer={"status": "done", "items": [], "revision": 1}, method="change_item")
def test_any_answer_to_a_change_that_is_not_a_piece_document_is_not_passed_off_as_one(world, kit, status, answer, method):
    """K6 for the item methods: JSON that is not the piece's document (a
    missing field) is not what the server contract describes."""
    assume(not (isinstance(answer, dict) and "id" in answer and "status" in answer))
    fake = fresh(world)
    fake.on(None, None, kit.Reply(status, json_body=answer))
    with pytest.raises(ServerUnreachableError):
        every_call(world.client, world)[method]()
    assert fake.log() == [ITEM_REQUESTS[method]], f"the change is not sent again: {fake.log()}"
