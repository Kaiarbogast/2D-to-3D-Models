"""Property-based tests for ``sketch2piece.client`` (black box, Hypothesis).

Generated input on both sides of the client: whatever a caller may pass in
(pictures, descriptions, field values, ids, addresses, passwords, time
limits) and whatever a server may send back (documents, files, error answers,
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
    """The stand-in server as it was at the start: one finished piece, no
    special answers, nothing written down."""
    fake = world.fake
    with fake.lock:
        fake.rules.clear()
        fake.requests.clear()
        fake.connections = 0
        fake.mode, fake.polls, fake.finish_as = "done", 0, "done"
        fake.failure = {"kind": "SketchEmptyError", "message": "Nothing was drawn in the picture."}
        for pid in list(fake.pieces):
            if pid != GOOD_ID:
                del fake.pieces[pid]
        piece = fake.pieces[GOOD_ID]
        piece.extra, piece.drop = {}, ()
        piece.files = {}
        piece.status = "running"
        piece.finish("done")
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
       method=st.sampled_from(["get", "wait", "fetch", "download", "bundle", "delete"]))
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
    }
    with pytest.raises(ClientInputError):
        calls[method]()
    assert fake.connections == 0, f"{method}({text!r}) sent {fake.log()}"
    assert GOOD_ID in fake.pieces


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
                       (lambda: client.delete(GOOD_ID), ServerUnreachableError)):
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
       method=st.sampled_from(["health", "build", "get", "wait", "pieces", "fetch", "download", "bundle", "delete"]))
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
    }
    with pytest.raises(ServerRefusedError) as caught:
        calls[method]()
    error = caught.value
    assert (error.status, error.kind, error.message) == (status, kind, message)
    assert not isinstance(error, PieceFailedError)
    if method == "build":
        assert fake.log() == [("POST", "/api/pieces")]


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
       method=st.sampled_from(["health", "build", "get", "pieces", "fetch", "download", "bundle", "delete"]))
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
