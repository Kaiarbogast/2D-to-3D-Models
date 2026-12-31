"""Contract tests for ``sketch2piece.client`` (black box).

Written from ``contracts/client.py`` and ``contracts/server.yaml`` only.  The
client talks to the stand-in server of conftest.py, which keeps a record of
every request and can be told to misbehave.  Each rule K1 - K12 has tests
named after it; the methods and the "stands on its own" promise follow, and
at the end what contract revision 3 added: the three methods for the items a
piece wears (K11, K12) and K5 as it is now spelled out (the server's own
words exactly - minus the password).

Nothing here contacts anything but 127.0.0.1, on ports chosen by the system.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path, PurePath

import pytest

import contracts.client as contract
from contracts.client import MAX_DOWNLOAD_BYTES, PieceClient

import sketch2piece.client as module
from sketch2piece.client import (
    DEFAULT_URL,
    TOKEN_ENV_VAR,
    Client,
    ClientError,
    ClientInputError,
    PieceFailedError,
    ServerRefusedError,
    ServerUnreachableError,
)

PASSWORD = "Cl1ent-pa55/word+=:~z"
GOOD_ID = "p0123456789abcdef"
OTHER_ID = "pfedcba9876543210"
PICTURE = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) + b"the test picture"
METHODS = ("health", "build", "get", "wait", "pieces", "fetch", "download", "bundle", "delete", "add_item", "change_item", "remove_item")

CALLS = {
    "health": lambda client, lab: client.health(),
    "build": lambda client, lab: client.build(PICTURE, "a green dragon"),
    "build_nowait": lambda client, lab: client.build(PICTURE, "a green dragon", wait=False),
    "get": lambda client, lab: client.get(GOOD_ID),
    "wait": lambda client, lab: client.wait(GOOD_ID, timeout_s=5.0, poll_s=0.05),
    "pieces": lambda client, lab: client.pieces(),
    "fetch": lambda client, lab: client.fetch(GOOD_ID, "glb"),
    "download": lambda client, lab: client.download(GOOD_ID, lab.root / "downloaded"),
    "bundle": lambda client, lab: client.bundle(GOOD_ID),
    "delete": lambda client, lab: client.delete(GOOD_ID),
    "add_item": lambda client, lab: client.add_item(GOOD_ID, PICTURE, "hat"),
    "change_item": lambda client, lab: client.change_item(GOOD_ID, "sword", x=0.25),
    "remove_item": lambda client, lab: client.remove_item(GOOD_ID, "sword"),
}


def served(lab, token=None, **settings):
    """A stand-in server that already knows one finished piece, GOOD_ID,
    which wears one item, "sword"."""
    fake = lab.fake(token, **settings)
    fake.add_piece("dragon", pid=GOOD_ID).wear("sword")
    return fake


def tour(client, lab):
    """Use every method once."""
    client.health()
    piece = client.build(PICTURE, "a green dragon with red wings", name="dragon")
    client.get(piece["id"])
    client.wait(piece["id"], timeout_s=10.0, poll_s=0.05)
    client.pieces()
    client.fetch(piece["id"], "glb")
    client.download(piece["id"], lab.folder(), keys=["glb", "recipe"])
    client.bundle(piece["id"])
    client.add_item(piece["id"], PICTURE, "hat", placement="beside")
    client.change_item(piece["id"], "hat", rotate_deg=30)
    client.remove_item(piece["id"], "hat")
    client.delete(piece["id"])
    return piece


# ==========================================================================
# The module: names, family tree, signatures
# ==========================================================================
def test_module_exports_the_promised_names():
    for name in ("Client", "DEFAULT_URL", "TOKEN_ENV_VAR", "ClientError", "ClientInputError",
                 "ServerUnreachableError", "ServerRefusedError", "PieceFailedError"):
        assert hasattr(module, name), f"sketch2piece.client must export {name}"
    assert DEFAULT_URL == contract.DEFAULT_URL == "http://127.0.0.1:8765"
    assert TOKEN_ENV_VAR == contract.TOKEN_ENV_VAR == "SKETCH2PIECE_TOKEN"


def test_errors_have_the_promised_family_tree():
    assert issubclass(ClientError, Exception)
    assert issubclass(ClientInputError, ClientError)
    assert issubclass(ServerUnreachableError, ClientError)
    assert issubclass(ServerRefusedError, ClientError)
    assert issubclass(PieceFailedError, ServerRefusedError)
    assert not issubclass(ClientInputError, (ServerRefusedError, ServerUnreachableError))
    assert not issubclass(ServerUnreachableError, (ServerRefusedError, ClientInputError))
    assert not issubclass(ServerRefusedError, (ServerUnreachableError, ClientInputError))


def test_errors_are_the_modules_own_classes_not_the_contracts():
    """The file must stand on its own, so it defines its errors itself."""
    for name in ("ClientError", "ClientInputError", "ServerUnreachableError", "ServerRefusedError", "PieceFailedError"):
        assert getattr(module, name) is not getattr(contract, name), f"{name} must be defined in the client file itself"


def test_client_can_be_created_as_the_contract_shows():
    parameters = inspect.signature(Client).parameters
    assert list(parameters)[:3] == ["url", "token", "timeout_s"]
    assert parameters["url"].default == DEFAULT_URL
    assert parameters["token"].default is None
    assert parameters["timeout_s"].default == 600.0
    assert isinstance(Client(), PieceClient)
    assert isinstance(Client("http://127.0.0.1:8765", None, 30.0), PieceClient)
    assert isinstance(Client(url="http://127.0.0.1:8765", token="x", timeout_s=30), PieceClient)


@pytest.mark.parametrize("name", METHODS)
def test_methods_take_the_arguments_the_contract_shows(name):
    promised = inspect.signature(getattr(PieceClient, name)).parameters
    actual = inspect.signature(getattr(Client, name)).parameters
    assert list(actual) == list(promised), f"{name}: argument names and order"
    for key, parameter in promised.items():
        if key == "self":
            continue
        assert actual[key].kind == parameter.kind, f"{name}({key}): positional / keyword-only as in the contract"
        assert actual[key].default == parameter.default, f"{name}({key}): default value"


# ==========================================================================
# K1  the address
# ==========================================================================
@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8765", "http://127.0.0.1:8765/", "https://127.0.0.1:8765", "http://192.168.1.50:8765",
    "http://localhost:1", "http://game-pc:65535", "https://pieces.home.lan:443/", "http://10.0.0.7:80",
])
def test_K1_addresses_with_http_or_https_host_and_port_are_accepted(url):
    assert isinstance(Client(url), PieceClient)


@pytest.mark.parametrize("url", [
    "", " ", "127.0.0.1:8765", "//127.0.0.1:8765", "ftp://127.0.0.1:8765", "file:///C:/Windows/win.ini", "ws://127.0.0.1:8765",
    "http://", "http:///", "http://:8765", "http:127.0.0.1:8765", "http//127.0.0.1:8765",
    "http://127.0.0.1:port", "http://127.0.0.1:99999", "http://127.0.0.1:-1",
    "http://127.0.0.1 :8765", "http://127.0.0.1:8765 ", " http://127.0.0.1:8765", "http://my host:8765", "http://127.0.0.1:87 65",
    "http://127.0.0.1:8765\n", "http://127.0.0.1:8765\r\nX-Injected: yes", "http://127.0.0.1\t:8765", "http://127.0.0.1:8765\x00",
    "http://127.0.0.1:8765\x7f", "http://127.0.0.1:8765/\x1f",
])
def test_K1_an_address_that_is_not_one_raises_ClientInputError(url):
    with pytest.raises(ClientInputError):
        Client(url)


@pytest.mark.parametrize("url", [None, 8765, 1.5, b"http://127.0.0.1:8765", ["http://127.0.0.1:8765"], ("127.0.0.1", 8765), {"url": "x"}, True])
def test_K1_an_address_of_the_wrong_type_raises_ClientInputError(url):
    with pytest.raises(ClientInputError):
        Client(url)


def test_K1_a_trailing_slash_is_ignored(lab):
    fake = served(lab)
    client = Client(fake.url + "/", timeout_s=20)
    assert client.health()["status"] == "ok"
    assert client.get(GOOD_ID)["id"] == GOOD_ID
    assert fake.log() == [("GET", "/api/health"), ("GET", f"/api/pieces/{GOOD_ID}")]


def test_K1_nothing_is_contacted_when_the_client_is_created(lab):
    fake = served(lab, PASSWORD)
    Client(fake.url)
    Client(fake.url + "/", PASSWORD, 5)
    Client(fake.url, token=PASSWORD, timeout_s=0.5)
    Client(lab.dead_url())
    Client()
    time.sleep(0.3)
    assert fake.connections == 0 and fake.requests == [], "creating a client must not contact the server"


# ==========================================================================
# K2  the password
# ==========================================================================
def test_K2_the_password_goes_with_every_request_as_a_bearer_header(lab):
    fake = served(lab, PASSWORD)
    tour(Client(fake.url, PASSWORD, timeout_s=20), lab)
    assert len(fake.requests) >= 9
    for request in fake.requests:
        assert request.all_headers("Authorization") == [f"Bearer {PASSWORD}"], f"{request!r} went without the password"


def test_K2_the_password_is_read_from_the_environment_when_none_is_given(lab):
    fake = served(lab, PASSWORD)
    lab.mp.setenv(TOKEN_ENV_VAR, PASSWORD)
    tour(Client(fake.url, timeout_s=20), lab)
    for request in fake.requests:
        assert request.all_headers("Authorization") == [f"Bearer {PASSWORD}"], f"{request!r} went without the password"


def test_K2_a_given_password_wins_over_the_environment(lab):
    fake = served(lab, PASSWORD)
    lab.mp.setenv(TOKEN_ENV_VAR, "the-password-from-the-environment")
    client = Client(fake.url, PASSWORD, timeout_s=20)
    assert client.get(GOOD_ID)["id"] == GOOD_ID
    assert fake.requests[-1].all_headers("Authorization") == [f"Bearer {PASSWORD}"]


@pytest.mark.parametrize("environment", [None, ""])
def test_K2_without_a_password_no_authorization_header_is_sent(lab, environment):
    fake = served(lab)
    if environment is not None:
        lab.mp.setenv(TOKEN_ENV_VAR, environment)
    tour(Client(fake.url, timeout_s=20), lab)
    for request in fake.requests:
        assert request.all_headers("Authorization") == [], f"{request!r} carries a password nobody set"


def test_K2_a_wrong_or_missing_password_is_reported_as_401(lab):
    fake = served(lab, PASSWORD)
    for client in (Client(fake.url, timeout_s=20), Client(fake.url, "not-the-password", timeout_s=20)):
        for name in ("build", "get", "pieces", "fetch", "download", "bundle", "delete", "wait"):
            with pytest.raises(ServerRefusedError) as caught:
                CALLS[name](client, lab)
            assert caught.value.status == 401 and caught.value.kind == "Unauthorized", name
        assert client.health()["auth_required"] is True, "health needs no password"
    assert GOOD_ID in fake.pieces and len(fake.pieces) == 1


@pytest.mark.parametrize("token", [5, 1.5, True, b"secret", ["secret"], ("secret",), {"token": "secret"}, object()])
def test_K2_a_password_that_is_not_text_raises_ClientInputError(token):
    with pytest.raises(ClientInputError):
        Client("http://127.0.0.1:8765", token)


def test_K2_the_password_never_shows_in_repr(lab):
    lab.mp.setenv(TOKEN_ENV_VAR, "environment-pa55word-7731")
    for client, secret in ((Client("http://127.0.0.1:8765", PASSWORD), PASSWORD), (Client("http://127.0.0.1:8765"), "environment-pa55word-7731")):
        for text in (repr(client), str(client), f"{client}", f"{client!r}", repr([client]), repr({"client": client})):
            assert secret not in text, "the password is visible when the client is printed"


def test_K2_the_password_never_shows_in_an_error_or_in_what_is_chained_to_it(lab, kit):
    fake = served(lab, "the-servers-own-password")
    lab.mp.setenv(TOKEN_ENV_VAR, PASSWORD)
    waiting = fake.add_piece("slow", status="running", polls_left=10**6)
    failed = fake.add_piece("blank", status="failed")
    hostile = fake.add_piece("hostile")
    hostile.put("evil", f"/api/pieces/{hostile.id}/files/..\\evil.txt", kit.EVIL)
    hostile.put("away", "http://127.0.0.1:9/api/pieces/x/files/away.glb", kit.EVIL)
    open_fake = lab.fake()
    open_fake.on("GET", "/api/health", kit.Reply(body=b"<html>not a sketch2piece server</html>", content_type="text/html"))
    open_fake.on("GET", "/api/pieces", kit.Reply(raw=b"\x00\x01 this is not a web answer \xff\r\n\r\n"))
    open_fake.on("POST", None, kit.Reply(close=True))
    open_fake.on("DELETE", None, kit.Reply(delay=30.0))
    def play(scenes):
        for label, scene in scenes:
            with pytest.raises(ClientError) as caught:
                scene()
            assert PASSWORD not in kit.chain_text(caught.value), f"{label}: the password shows in the error ({type(caught.value).__name__})"

    scenes = []
    for how in ("argument", "environment"):
        make = (lambda url, **more: Client(url, PASSWORD, **more)) if how == "argument" else (lambda url, **more: Client(url, **more))
        wrong = make(fake.url, timeout_s=20)
        scenes += [
            (f"{how}: 401", lambda c=wrong: c.get(GOOD_ID)),
            (f"{how}: 401 on build", lambda c=wrong: c.build(PICTURE)),
            (f"{how}: 401 on an item", lambda c=wrong: c.add_item(GOOD_ID, PICTURE, "hat")),
            (f"{how}: 401 on a change", lambda c=wrong: c.change_item(GOOD_ID, "sword", x=0.5)),
            (f"{how}: 401 on taking off", lambda c=wrong: c.remove_item(GOOD_ID, "sword")),
            (f"{how}: bad id", lambda c=wrong: c.get("not an id")),
            (f"{how}: bad item id", lambda c=wrong: c.remove_item(GOOD_ID, "not an item id")),
            (f"{how}: nothing to change", lambda c=wrong: c.change_item(GOOD_ID, "sword")),
            (f"{how}: bad sketch", lambda c=wrong: c.build(lab.root / "no-such-picture.png")),
            (f"{how}: bad drawing", lambda c=wrong: c.add_item(GOOD_ID, lab.root / "no-such-picture.png", "hat")),
            (f"{how}: bad setting", lambda c=wrong: c.add_item(GOOD_ID, PICTURE, "hat", x="left")),
            (f"{how}: not a server", lambda c=make(open_fake.url, timeout_s=20): c.health()),
            (f"{how}: not a web answer", lambda c=make(open_fake.url, timeout_s=20): c.pieces()),
            (f"{how}: hung up", lambda c=make(open_fake.url, timeout_s=20): c.build(PICTURE)),
            (f"{how}: too slow", lambda c=make(open_fake.url, timeout_s=0.3): c.delete(GOOD_ID)),
        ]
    play(scenes)
    # scenes in which the client's password is the right one (it travels, things still go wrong)
    fake.token = PASSWORD
    good = Client(fake.url, PASSWORD, timeout_s=20)
    play([
        ("unknown piece", lambda: good.get(OTHER_ID)),
        ("unknown item", lambda: good.remove_item(GOOD_ID, "helmet")),
        ("item id taken", lambda: good.add_item(GOOD_ID, PICTURE, "sword")),
        ("unknown key", lambda: good.fetch(GOOD_ID, "no-such-key")),
        ("failed piece", lambda: good.wait(failed.id, timeout_s=5, poll_s=0.05)),
        ("never finished", lambda: good.wait(waiting.id, timeout_s=0.3, poll_s=0.05)),
        ("hostile file name", lambda: good.download(hostile.id, lab.root / "dl", keys=["evil"])),
        ("file somewhere else", lambda: good.fetch(hostile.id, "away")),
    ])


@pytest.mark.parametrize("token", [
    "sekrit-7731\r\nX-Injected: yes", "sekrit-7731\nX-Injected: yes", "sekrit-7731\rX-Injected: yes", "sekrit-7731\x00tail",
    "sekrit-7731-\u043f\u0430\u0440\u043e\u043b\u044c-\u5bc6\u7801",
])
def test_K2_a_password_that_cannot_travel_as_a_header_never_breaks_out(lab, kit, token):
    """Whatever is given as the password: it is refused, or it is sent as one
    header - it never adds headers of its own, and nothing but a ClientError
    comes out."""
    fake = served(lab)
    try:
        Client(fake.url, token, timeout_s=10).get(GOOD_ID)
    except ClientError as problem:
        assert "sekrit-7731" not in kit.chain_text(problem), "the password shows in the error"
    for request in fake.requests:
        assert request.header("X-Injected") is None, "the password added a header of its own to the request"
        assert len(request.all_headers("Authorization")) <= 1


# ==========================================================================
# K3  the time limit
# ==========================================================================
@pytest.mark.parametrize("timeout", [0, 0.0, -1, -0.5, "5", "", None, float("nan"), [5], (5,), b"5", {"s": 5}])
def test_K3_a_time_limit_that_is_not_a_positive_number_raises_ClientInputError(timeout):
    with pytest.raises(ClientInputError):
        Client("http://127.0.0.1:8765", None, timeout)


@pytest.mark.parametrize("timeout", [5, 1, 0.25, 600.0, 3600])
def test_K3_whole_and_fractional_time_limits_are_accepted(lab, timeout):
    fake = served(lab)
    assert Client(fake.url, timeout_s=timeout).health()["status"] == "ok"


@pytest.mark.parametrize("name", ["health", "build", "fetch", "delete"])
def test_K3_a_request_that_takes_longer_than_the_limit_raises_ServerUnreachableError(lab, kit, name):
    fake = served(lab)
    target = {"health": "/api/health", "build": "/api/pieces", "fetch": fake.pieces[GOOD_ID].files["glb"][0], "delete": f"/api/pieces/{GOOD_ID}"}[name]
    fake.on(None, target, kit.Reply(delay=30.0, json_body={}))
    client = Client(fake.url, timeout_s=0.4)
    started = time.monotonic()
    with pytest.raises(ServerUnreachableError):
        CALLS[name](client, lab)
    assert time.monotonic() - started < 6.0, "the time limit was not kept"
    assert GOOD_ID in fake.pieces


def test_K3_an_answer_that_starts_and_never_finishes_runs_into_the_limit(lab, kit):
    fake = served(lab)
    fake.on("GET", "/api/health", kit.Reply(body=b'{"status": "ok", ', declared_length=4000, content_type="application/json", hold=30.0))
    fake.on("GET", f"/api/pieces/{GOOD_ID}/bundle.zip", kit.Reply(body=b"PK\x03\x04", declared_length=10**6, content_type="application/zip", hold=30.0))
    client = Client(fake.url, timeout_s=0.5)
    for call in (client.health, lambda: client.bundle(GOOD_ID)):
        started = time.monotonic()
        with pytest.raises(ServerUnreachableError):
            call()
        assert time.monotonic() - started < 8.0, "the time limit was not kept"


def test_K3_a_slow_answer_within_the_limit_is_waited_for(lab):
    fake = served(lab, build_delay=0.7)
    client = Client(fake.url, timeout_s=15)
    started = time.monotonic()
    piece = client.build(PICTURE, "slow but fine")
    assert piece["status"] == "done" and time.monotonic() - started >= 0.6


# ==========================================================================
# K4  only the address the client was created with
# ==========================================================================
def test_K4_every_method_asks_at_the_address_the_contract_gives(lab):
    fake = lab.fake()
    client = Client(fake.url, timeout_s=20)
    piece = tour(client, lab)
    pid = piece["id"]
    expected = {
        ("GET", "/api/health"), ("POST", "/api/pieces"), ("GET", f"/api/pieces/{pid}"), ("GET", "/api/pieces"),
        ("GET", piece["files"]["glb"]), ("GET", piece["files"]["recipe"]), ("GET", f"/api/pieces/{pid}/bundle.zip"),
        ("POST", f"/api/pieces/{pid}/items"), ("PATCH", f"/api/pieces/{pid}/items/hat"), ("DELETE", f"/api/pieces/{pid}/items/hat"),
        ("DELETE", f"/api/pieces/{pid}"),
    }
    assert set(fake.log()) == expected
    for request in fake.requests:
        assert request.header("Host", "").split(":")[0] == "127.0.0.1"


@pytest.mark.parametrize("name,allowed", [
    ("health", {("GET", "/api/health")}),
    ("pieces", {("GET", "/api/pieces")}),
    ("get", {("GET", f"/api/pieces/{GOOD_ID}")}),
    ("build", {("POST", "/api/pieces")}),
    ("build_nowait", {("POST", "/api/pieces")}),
    ("bundle", {("GET", f"/api/pieces/{GOOD_ID}/bundle.zip"), ("GET", f"/api/pieces/{GOOD_ID}")}),
    ("delete", {("DELETE", f"/api/pieces/{GOOD_ID}"), ("GET", f"/api/pieces/{GOOD_ID}")}),
    ("add_item", {("POST", f"/api/pieces/{GOOD_ID}/items")}),
    ("change_item", {("PATCH", f"/api/pieces/{GOOD_ID}/items/sword")}),
    ("remove_item", {("DELETE", f"/api/pieces/{GOOD_ID}/items/sword")}),
])
def test_K4_a_method_sends_nothing_but_its_own_requests(lab, name, allowed):
    fake = served(lab)
    CALLS[name](Client(fake.url, timeout_s=20), lab)
    assert set(fake.log()) <= allowed and fake.log(), fake.log()
    assert len(fake.seen("POST")) == (1 if name.startswith("build") or name == "add_item" else 0)
    assert len(fake.seen("DELETE")) == (1 if name in ("delete", "remove_item") else 0)
    assert len(fake.seen("PATCH")) == (1 if name == "change_item" else 0)
    if name.endswith("_item"):
        assert len(fake.log()) == 1, f"K11: {name} sends exactly one request, saw {fake.log()}"


def hostile_addresses(other_url: str) -> list[str]:
    return [
        f"{other_url}/api/pieces/{GOOD_ID}/files/dragon.glb",
        f"{other_url}/stolen",
        f"//127.0.0.1:{other_url.rsplit(':', 1)[1]}/api/pieces/{GOOD_ID}/files/dragon.glb",
        f"http:{other_url.split(':', 1)[1]}",
        "/secret.txt",
        "/",
        "/api/health",
        "/api/piecesX/files/dragon.glb",
        "/api/pieces",
        "api/pieces/" + GOOD_ID + "/files/dragon.glb",
        "dragon.glb",
        "../../secret.txt",
        "\\\\127.0.0.1\\share\\dragon.glb",
        "file:///C:/Windows/win.ini",
        "C:\\Windows\\win.ini",
        "",
    ]


def test_K4_a_file_address_that_does_not_start_with_api_pieces_is_refused(lab, kit):
    fake = served(lab, PASSWORD)
    other = lab.fake()
    other.on(None, None, kit.Reply(body=kit.EVIL))
    fake.on("GET", "/secret.txt", kit.Reply(body=kit.EVIL))
    piece = fake.pieces[GOOD_ID]
    client = Client(fake.url, PASSWORD, timeout_s=10)
    for index, address in enumerate(hostile_addresses(other.url)):
        piece.files = {"glb": [address, kit.EVIL]}
        fake.forget()
        for label, call in (("fetch", lambda: client.fetch(GOOD_ID, "glb")),
                            ("download", lambda: client.download(GOOD_ID, lab.root / f"dl{index}", keys=["glb"])),
                            ("download all", lambda: client.download(GOOD_ID, lab.root / f"all{index}"))):
            with pytest.raises(ServerUnreachableError):
                call()
                pytest.fail(f"{label} used the address {address!r} from the server's answer")
        assert set(fake.log()) <= {("GET", f"/api/pieces/{GOOD_ID}")}, f"{address!r}: the client asked for {fake.log()}"
        assert other.connections == 0, f"{address!r}: the client went to another address"
    assert not any(kit.EVIL in path.read_bytes() for path in lab.root.rglob("*") if path.is_file())


def test_K4_non_text_file_addresses_are_refused_too(lab, kit):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    client = Client(fake.url, timeout_s=10)
    for address in (None, 5, ["/api/pieces/x"], {"path": "/api/pieces/x"}, True):
        piece.extra = {"files": {"glb": address}}
        with pytest.raises(ServerUnreachableError):
            client.fetch(GOOD_ID, "glb")
        with pytest.raises(ServerUnreachableError):
            client.download(GOOD_ID, lab.root / "dl", keys=["glb"])


def test_K4_the_zip_never_comes_from_another_address(lab, kit):
    fake = served(lab, PASSWORD)
    other = lab.fake()
    other.on(None, None, kit.Reply(body=kit.EVIL))
    fake.on("GET", "/elsewhere.zip", kit.Reply(body=kit.EVIL))
    piece = fake.pieces[GOOD_ID]
    client = Client(fake.url, PASSWORD, timeout_s=10)
    for address in (f"{other.url}/api/pieces/{GOOD_ID}/bundle.zip", "/elsewhere.zip", f"//127.0.0.1:{other.port}/bundle.zip", "bundle.zip"):
        piece.extra = {"bundle": address}
        try:
            data = client.bundle(GOOD_ID)
        except ServerUnreachableError:
            data = None
        assert data is None or data == piece.zip_bytes(), f"bundle() used the address {address!r} from the server's answer"
        assert other.connections == 0, f"{address!r}: the client went to another address"


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_K4_a_redirect_to_another_address_is_not_followed(lab, kit, status):
    fake = served(lab, PASSWORD)
    other = lab.fake()
    other.add_piece("dragon", pid=GOOD_ID)
    fake.on(None, None, lambda seen: kit.Reply(status, headers={"Location": other.url + seen.target}))
    client = Client(fake.url, PASSWORD, timeout_s=10)
    for name, call in CALLS.items():
        with pytest.raises(ServerUnreachableError):
            call(client, lab)
            pytest.fail(f"{name}: followed a {status} redirect to another address")
    assert other.connections == 0, "the client went where a redirect sent it (and would have carried the password and the sketch along)"
    # (two builds and one new item; one piece and one item removed; one item changed - each tried once, none sent again)
    assert (len(fake.seen("POST")), len(fake.seen("DELETE")), len(fake.seen("PATCH"))) == (3, 2, 1)


def test_K4_a_redirect_spelled_without_http_is_not_followed_either(lab, kit):
    fake = served(lab)
    other = lab.fake()
    fake.on(None, None, lambda seen: kit.Reply(302, headers={"Location": f"//127.0.0.1:{other.port}{seen.target}"}))
    client = Client(fake.url, timeout_s=10)
    for name in ("health", "get", "bundle", "build"):
        with pytest.raises(ServerUnreachableError):
            CALLS[name](client, lab)
    assert other.connections == 0


def test_K4_a_redirect_within_the_same_server_does_no_harm(lab, kit):
    """Not promised either way: the client may follow it or call it unusable -
    but nothing else may happen."""
    fake = served(lab)
    fake.on("GET", f"/api/pieces/{GOOD_ID}", kit.Reply(307, headers={"Location": f"/api/pieces/{GOOD_ID}"}), times=1)
    client = Client(fake.url, timeout_s=10)
    try:
        assert client.get(GOOD_ID)["id"] == GOOD_ID
    except ServerUnreachableError:
        pass


def test_K4_a_location_header_pointing_elsewhere_is_not_used(lab, kit):
    fake = lab.fake(PASSWORD, mode="pending")
    other = lab.fake()
    usual = fake._usual

    def elsewhere(seen):
        reply = usual(seen)
        reply.headers["Location"] = f"{other.url}/api/pieces/{GOOD_ID}"
        return reply

    fake.on("POST", "/api/pieces", elsewhere)
    client = Client(fake.url, PASSWORD, timeout_s=10)
    try:
        piece = client.build(PICTURE, "a dragon")
        assert piece["status"] == "done" and piece["id"] in fake.pieces
    except ServerUnreachableError:
        pass
    assert other.connections == 0, "the client followed a Location header to another address"


# ==========================================================================
# K5  error answers
# ==========================================================================
ERRORS = [
    (400, "BadRequest", "height_mm: must be between 5 and 500."),
    (401, "Unauthorized", "The password is missing or wrong."),
    (403, "Forbidden", "Not for you."),
    (404, "NotFound", "There is no such piece."),
    (405, "MethodNotAllowed", "This address does not take that kind of request."),
    (409, "NotReady", "The piece is still being built."),
    (411, "LengthRequired", "The request has no Content-Length."),
    (413, "TooLarge", "The request is larger than the server accepts."),
    (415, "UnsupportedMediaType", "The request is not application/json."),
    (429, "Slow", "Too many requests."),
    (500, "InternalError", "Something went wrong on the server."),
    (503, "Busy", "Too many requests are already waiting; try again later."),
    (599, "Odd", "Für später: 残念 ☂ \"quoted\" <b>not html</b>\nsecond line"),
]


@pytest.mark.parametrize("name", list(CALLS))
def test_K5_an_error_answer_raises_ServerRefusedError_with_status_kind_and_message(lab, kit, name):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for status, kind, message in ERRORS:
        fake.rules.clear()
        fake.forget()
        fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message), headers={"Retry-After": "1"} if status in (429, 503) else None))
        with pytest.raises(ServerRefusedError) as caught:
            CALLS[name](client, lab)
        error = caught.value
        assert (error.status, error.kind, error.message) == (status, kind, message), f"{name}: {status}"
        assert type(error.status) is int and not isinstance(error, PieceFailedError)
        if name.startswith("build"):
            assert fake.log() == [("POST", "/api/pieces")], f"a refused build must not be sent again ({fake.log()})"
        if name.endswith("_item"):
            assert len(fake.log()) == 1, f"a refused change must not be sent again ({fake.log()})"


def test_K5_an_error_on_the_file_itself_is_reported(lab, kit):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    client = Client(fake.url, timeout_s=10)
    for status, kind, message in ERRORS:
        fake.rules.clear()
        fake.on("GET", piece.files["glb"][0], kit.Reply(status, json_body=kit.error_body(kind, message)))
        fake.on("GET", f"/api/pieces/{GOOD_ID}/bundle.zip", kit.Reply(status, json_body=kit.error_body(kind, message)))
        for call in (lambda: client.fetch(GOOD_ID, "glb"), lambda: client.download(GOOD_ID, lab.root / "dl", keys=["glb"]), lambda: client.bundle(GOOD_ID)):
            with pytest.raises(ServerRefusedError) as caught:
                call()
            assert (caught.value.status, caught.value.kind, caught.value.message) == (status, kind, message)
    assert not (lab.root / "dl" / "dragon.glb").exists(), "an error answer must not be saved as if it were the file"


def test_K5_busy_is_reported_and_the_sketch_is_not_sent_again(lab):
    fake = lab.fake(mode="busy")
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(ServerRefusedError) as caught:
        client.build(PICTURE, "a dragon")
    assert caught.value.status == 503 and caught.value.kind == "Busy"
    assert fake.log() == [("POST", "/api/pieces")]


@pytest.mark.parametrize("mode,status,kind", [("failed", 422, "SketchEmptyError"), ("crashed", 500, "InternalError")])
@pytest.mark.parametrize("wait", [True, False])
def test_K5_a_piece_that_could_not_be_built_raises_PieceFailedError_with_its_document(lab, mode, status, kind, wait):
    fake = lab.fake(mode=mode)
    if not wait:  # a server may also fail a piece at once although it was told not to wait
        usual = fake._usual

        def at_once(seen):
            seen_fields = json.loads(seen.body)
            seen.body = json.dumps({**seen_fields, "wait": True}).encode()
            return usual(seen)

        fake.on("POST", "/api/pieces", at_once)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(PieceFailedError) as caught:
        client.build(PICTURE, "nothing at all", wait=wait)
    error = caught.value
    document = next(iter(fake.pieces.values())).document()
    assert isinstance(error, ServerRefusedError)
    assert (error.status, error.kind, error.message) == (status, kind, document["error"]["message"])
    assert isinstance(error.piece, dict) and error.piece == document
    assert error.piece["status"] == "failed"
    assert fake.log() == [("POST", "/api/pieces")]


def test_K5_kind_and_message_are_carried_exactly_also_when_they_are_odd_or_empty(lab, kit):
    """The error carries the server's kind and message - not a tidied-up
    version of them.  (An empty message is a valid message in the contract.)"""
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for kind, message in (("NotFound", ""), ("X", " "), ("0", "0"), ("Busy", "  padded  "), ("K" * 80, "m" * 2000), ("Né", "line one\nline two\ttab")):
        fake.rules.clear()
        fake.on("GET", None, kit.Reply(404, json_body=kit.error_body(kind, message)))
        with pytest.raises(ServerRefusedError) as caught:
            client.get(GOOD_ID)
        assert (caught.value.kind, caught.value.message) == (kind, message)
        # ... and the same for a piece that failed
        fake.rules.clear()
        fake.failure = {"kind": kind, "message": message}
        fake.mode = "failed"
        with pytest.raises(PieceFailedError) as caught:
            client.build(PICTURE, "blank")
        assert (caught.value.kind, caught.value.message) == (kind, message), "a failed piece's kind and message must be carried as the server sent them"
        assert caught.value.piece["error"] == {"kind": kind, "message": message}


@pytest.mark.parametrize("reply", [
    dict(status=502, body=b"<html><body><h1>502 Bad Gateway</h1></body></html>", content_type="text/html"),
    dict(status=500, body=b""),
    dict(status=404, body=b"404 page not found", content_type="text/plain"),
    dict(status=400, json_body={"detail": "some other program's error"}),
    dict(status=403, json_body=["forbidden"]),
    dict(status=500, json_body={"error": "just text"}),
    dict(status=422, json_body={"id": GOOD_ID, "name": "x", "status": "failed", "created": "2026-01-05T10:00:00Z"}),
    dict(status=418, body=b"\xff\xfe\x00\x01"),
])
def test_K5_an_error_answer_without_the_servers_error_document_is_still_a_ClientError(lab, kit, reply):
    """Not promised which: the status is an error, yet whatever answered does
    not speak like a sketch2piece server."""
    fake = served(lab)
    fake.on(None, None, kit.Reply(**reply))
    client = Client(fake.url, timeout_s=10)
    for name, call in CALLS.items():
        with pytest.raises((ServerRefusedError, ServerUnreachableError)) as caught:
            call(client, lab)
        if isinstance(caught.value, ServerRefusedError):
            assert caught.value.status == reply["status"], name


# ==========================================================================
# K6  no usable answer; nothing else escapes; bad arguments never travel
# ==========================================================================
def test_K6_nothing_listening_raises_ServerUnreachableError(lab, kit):
    """The server was there and has gone: nothing listens at the address any
    more.  (One attempt only - a refused connection takes Windows two
    seconds.)"""
    fake = served(lab, PASSWORD)
    client = Client(fake.url, PASSWORD, timeout_s=10)
    assert client.get(GOOD_ID)["id"] == GOOD_ID
    fake.stop()
    with pytest.raises(ServerUnreachableError) as caught:
        client.build(lab.sketch_file(), "a dragon")
    assert PASSWORD not in kit.chain_text(caught.value), "the password shows in the error"


@pytest.mark.parametrize("name", list(CALLS))
def test_K6_a_server_that_hangs_up_without_answering_raises_ServerUnreachableError(lab, kit, name):
    fake = served(lab)
    fake.on(None, None, kit.Reply(close=True))
    with pytest.raises(ServerUnreachableError):
        CALLS[name](Client(fake.url, timeout_s=10), lab)


NOT_JSON = [
    b"", b" ", b"<html><body>It works!</body></html>", b"not json at all", b'{"status": "ok"', b'{"status": ok}', b"\xff\xfe\x00garbage",
    b"\x89PNG\r\n\x1a\n", b"[" * 100_000, b'{"a":' * 50_000, b"'single quotes'", b"{'id': 'x'}", b'{"id": "\xff"}',
]
WRONG_SHAPE = [b"[]", b"null", b"42", b'"text"', b"true", b"NaN", b"{}", b'{"hello": "world"}', b'[{"id": "p0123456789abcdef", "status": "done"}]']


@pytest.mark.parametrize("name", ["health", "build", "build_nowait", "get", "wait", "pieces", "fetch", "download",
                                  "add_item", "change_item", "remove_item"])
def test_K6_an_answer_that_is_not_the_promised_json_raises_ServerUnreachableError(lab, kit, name):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for body in (NOT_JSON + WRONG_SHAPE)[:: 3 if name == "build_nowait" else 1]:
        fake.rules.clear()
        status = 201 if name == "build" else 202 if name == "build_nowait" else 200
        fake.on(None, None, kit.Reply(status, body=body, content_type="application/json"))
        with pytest.raises(ServerUnreachableError):
            CALLS[name](client, lab)
            pytest.fail(f"{name} accepted {body[:40]!r} as an answer")


def test_K6_a_health_answer_from_something_that_is_not_a_sketch2piece_server(lab, kit):
    fake = lab.fake()
    client = Client(fake.url, timeout_s=10)
    for document in ({"status": "ok"}, {"status": "ok", "version": "0.5.1"}, {"models": []}, {"message": "Ollama is running"}):
        fake.rules.clear()
        fake.on("GET", "/api/health", kit.Reply(json_body=document))
        with pytest.raises(ServerUnreachableError):
            client.health()
            pytest.fail(f"health() took {document} for a sketch2piece server")
    fake.rules.clear()
    fake.on("GET", "/api/health", kit.Reply(body=b"Ollama is running", content_type="text/plain"))
    with pytest.raises(ServerUnreachableError):
        client.health()


@pytest.mark.parametrize("missing", ["id", "status"])
def test_K6_a_piece_document_without_its_id_or_status_raises_ServerUnreachableError(lab, missing):
    fake = served(lab)
    fake.pieces[GOOD_ID].drop = (missing,)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(ServerUnreachableError):
        client.get(GOOD_ID)
    with pytest.raises(ServerUnreachableError):
        client.wait(GOOD_ID, timeout_s=1.0, poll_s=0.05)
    usual = fake._usual

    def broken(seen):
        reply = usual(seen)
        document = json.loads(reply.body)
        document.pop(missing, None)
        reply.body = json.dumps(document).encode()
        return reply

    for mode in ("done", "pending"):
        fake.mode = mode
        fake.rules.clear()
        fake.on("POST", "/api/pieces", broken)
        with pytest.raises(ServerUnreachableError):
            client.build(PICTURE, "a dragon")


@pytest.mark.parametrize("listing", [{}, {"pieces": None}, {"pieces": "none"}, {"pieces": {}}, {"pieces": 3}, {"items": []}])
def test_K6_a_list_answer_without_a_list_raises_ServerUnreachableError(lab, kit, listing):
    fake = lab.fake()
    fake.on("GET", "/api/pieces", kit.Reply(json_body=listing))
    with pytest.raises(ServerUnreachableError):
        Client(fake.url, timeout_s=10).pieces()


@pytest.mark.parametrize("raw", [
    b"\x00\x01\x02 not a web answer \xff\xfe",
    b"SSH-2.0-OpenSSH_9.6\r\n",
    b"HTTP/1.1 200 OK\r\n",
    b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{\"status\":",
    b"HTTP/1.1 200 OK\r\nContent-Length: banana\r\n\r\n{}",
    b"HTTP/1.1 two hundred OK\r\n\r\n{}",
    b"HTTP/9.9 200 OK\r\nContent-Length: 2\r\n\r\n{}",
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nZZZ\r\n{}\r\n0\r\n\r\n",
    b"HTTP/1.1 200 OK\r\n" + b"X-Filler: " + b"a" * 200_000 + b"\r\n\r\n{}",
    b"HTTP/1.1 200 OK\r\n" + b"".join(b"X-H%d: v\r\n" % index for index in range(2000)) + b"\r\n{}",
    b"\r\n\r\n",
    b"HTTP/1.1 100 Continue\r\n\r\n",
    b"HTTP/1.1 204 No Content\r\n\r\n",
])
def test_K6_bytes_that_are_not_a_proper_web_answer_never_let_another_error_out(lab, kit, raw):
    fake = served(lab)
    fake.on(None, None, kit.Reply(raw=raw))
    client = Client(fake.url, timeout_s=3)
    for name in ("health", "build", "get", "pieces", "fetch", "download"):
        with pytest.raises(ServerUnreachableError):
            CALLS[name](client, lab)
            pytest.fail(f"{name} made something of {raw[:40]!r}")
    try:  # the zip is not JSON: some of these could pass for an (empty) file - but no other error may come out
        assert isinstance(client.bundle(GOOD_ID), bytes)
    except ServerUnreachableError:
        pass


def test_K6_https_towards_a_server_that_speaks_plain_http_raises_ServerUnreachableError(lab):
    fake = served(lab)
    client = Client(fake.url.replace("http://", "https://"), timeout_s=5)
    for name in ("health", "build", "get", "delete"):
        with pytest.raises(ServerUnreachableError):
            CALLS[name](client, lab)
    assert fake.requests == [] and GOOD_ID in fake.pieces


@pytest.mark.parametrize("name", ["fetch", "bundle", "health", "get", "pieces", "download"])
def test_K6_an_answer_announced_as_larger_than_the_limit_is_refused_without_reading_it(lab, kit, name):
    """The server announces one byte more than MAX_DOWNLOAD_BYTES and then
    keeps sending for as long as the caller listens.  The client must give up
    - and must not have swallowed megabytes before it does."""
    fake = served(lab)
    target = {
        "fetch": fake.pieces[GOOD_ID].files["glb"][0], "download": fake.pieces[GOOD_ID].files["glb"][0],
        "bundle": f"/api/pieces/{GOOD_ID}/bundle.zip", "health": "/api/health", "get": f"/api/pieces/{GOOD_ID}", "pieces": "/api/pieces",
    }[name]
    content_type = "application/json" if name in ("health", "get", "pieces") else "application/octet-stream"
    fake.on("GET", target, kit.Reply(body=b"", declared_length=MAX_DOWNLOAD_BYTES + 1, content_type=content_type, endless=True))
    client = Client(fake.url, timeout_s=30)
    started = time.monotonic()
    with pytest.raises(ServerUnreachableError):
        CALLS[name](client, lab)
    assert fake.streamed < 8 * 1024 * 1024, f"the client read {fake.streamed} bytes of an answer it should have refused"
    assert time.monotonic() - started < 20.0
    leftovers = [path for path in lab.root.rglob("*") if path.is_file() and path.stat().st_size > 1024 * 1024]
    assert leftovers == [], "part of the refused answer was left on disk"


@pytest.mark.skipif(
    os.environ.get("S2P_TEST_HUGE_ANSWER") != "1",
    reason="sends more than 512 MiB through 127.0.0.1 and may need that much memory: too heavy for every run. "
           "Set S2P_TEST_HUGE_ANSWER=1 to run it.  (The contract offers no way to lower MAX_DOWNLOAD_BYTES for a test.)",
)
def test_K6_an_answer_that_never_ends_is_cut_off_at_the_limit(lab, kit):
    fake = served(lab)
    fake.stream_cap = MAX_DOWNLOAD_BYTES + 64 * 1024 * 1024
    fake.on("GET", f"/api/pieces/{GOOD_ID}/bundle.zip", kit.Reply(body=b"PK", no_length=True, content_type="application/zip", endless=True))
    client = Client(fake.url, timeout_s=300)
    with pytest.raises(ServerUnreachableError):
        client.bundle(GOOD_ID)
    assert fake.streamed < MAX_DOWNLOAD_BYTES + 48 * 1024 * 1024, "the client kept reading beyond MAX_DOWNLOAD_BYTES"


BAD_IDS = [
    "", " ", "p", "p0123456789abcde", "p0123456789abcdef0", "P0123456789ABCDEF", "p0123456789ABCDEF", "p0123456789abcdeg",
    "q0123456789abcdef", "0123456789abcdef0", "p0123456789abcdef\n", " p0123456789abcdef", "p0123456789abcdef ", "p0123456789abcde\u0661",
    "../p0123456789abcdef", "p0123456789abcdef/../x", "p0123456789abcdef?x=1", "p0123456789abcdef#x", "p0123456789abcdef/files/x",
    "%70" + "0123456789abcdef", "dragon", None, 5, 0x0123456789ABCDEF, 1.5, True, b"p0123456789abcdef", ["p0123456789abcdef"], {"id": "p0123456789abcdef"},
]


def test_K6_something_that_is_not_a_piece_id_raises_ClientInputError_before_anything_is_sent(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for bad in BAD_IDS:
        for label, call in (
            ("get", lambda: client.get(bad)),
            ("wait", lambda: client.wait(bad, timeout_s=1.0, poll_s=0.05)),
            ("fetch", lambda: client.fetch(bad, "glb")),
            ("download", lambda: client.download(bad, lab.root / "dl")),
            ("bundle", lambda: client.bundle(bad)),
            ("delete", lambda: client.delete(bad)),
            ("add_item", lambda: client.add_item(bad, PICTURE, "hat")),
            ("change_item", lambda: client.change_item(bad, "sword", hidden=True)),
            ("remove_item", lambda: client.remove_item(bad, "sword")),
        ):
            with pytest.raises(ClientInputError):
                call()
                pytest.fail(f"{label}({bad!r}) was accepted")
    assert fake.connections == 0, f"a request was sent for something that is not a piece id: {fake.log()}"
    assert not (lab.root / "dl").exists() or list((lab.root / "dl").iterdir()) == []


WRONG_ARGUMENTS = {
    "sketch is a number": lambda c, lab: c.build(5),
    "sketch is None": lambda c, lab: c.build(None),
    "sketch is a list": lambda c, lab: c.build([PICTURE]),
    "sketch is a dict": lambda c, lab: c.build({"sketch": PICTURE}),
    "sketch is an open file": lambda c, lab: c.build(io.BytesIO(PICTURE)),
    "sketch is empty bytes": lambda c, lab: c.build(b""),
    "sketch is an empty bytearray": lambda c, lab: c.build(bytearray()),
    "sketch file does not exist": lambda c, lab: c.build(str(lab.root / "nowhere" / "dragon.png")),
    "sketch path does not exist": lambda c, lab: c.build(lab.root / "missing.png"),
    "sketch path is a folder": lambda c, lab: c.build(lab.root),
    "sketch file is empty": lambda c, lab: c.build(lab.sketch_file("empty.png", b"")),
    "sketch is an empty path": lambda c, lab: c.build(""),
    "description is a number": lambda c, lab: c.build(PICTURE, 5),
    "description is None": lambda c, lab: c.build(PICTURE, None),
    "description is bytes": lambda c, lab: c.build(PICTURE, b"a dragon"),
    "description is a list": lambda c, lab: c.build(PICTURE, ["a", "dragon"]),
    "name is a number": lambda c, lab: c.build(PICTURE, name=5),
    "name is bytes": lambda c, lab: c.build(PICTURE, name=b"dragon"),
    "name is a list": lambda c, lab: c.build(PICTURE, name=["dragon"]),
    "use_model is text": lambda c, lab: c.build(PICTURE, use_model="yes"),
    "use_model is None": lambda c, lab: c.build(PICTURE, use_model=None),
    "recipe is text": lambda c, lab: c.build(PICTURE, recipe='{"version": 1}'),
    "recipe is a list": lambda c, lab: c.build(PICTURE, recipe=[("version", 1)]),
    "recipe is a number": lambda c, lab: c.build(PICTURE, recipe=1),
    "height_mm is text": lambda c, lab: c.build(PICTURE, height_mm="40"),
    "height_mm is a list": lambda c, lab: c.build(PICTURE, height_mm=[40]),
    "mesh_step is text": lambda c, lab: c.build(PICTURE, mesh_step="2"),
    "mesh_step is a list": lambda c, lab: c.build(PICTURE, mesh_step=[2]),
    "sprites is text": lambda c, lab: c.build(PICTURE, sprites="8"),
    "sprites is a dict": lambda c, lab: c.build(PICTURE, sprites={"frames": 8}),
    "work_size is text": lambda c, lab: c.build(PICTURE, work_size="256"),
    "work_size is a tuple": lambda c, lab: c.build(PICTURE, work_size=(256,)),
    "formats is a number": lambda c, lab: c.build(PICTURE, formats=5),
    "formats holds numbers": lambda c, lab: c.build(PICTURE, formats=[1, 2]),
    "formats holds None": lambda c, lab: c.build(PICTURE, formats=["glb", None]),
    "wait is text": lambda c, lab: c.build(PICTURE, wait="yes"),
    "wait is None": lambda c, lab: c.build(PICTURE, wait=None),
    "fetch key is a number": lambda c, lab: c.fetch(GOOD_ID, 5),
    "fetch key is None": lambda c, lab: c.fetch(GOOD_ID, None),
    "fetch key is a list": lambda c, lab: c.fetch(GOOD_ID, ["glb"]),
    "fetch key is bytes": lambda c, lab: c.fetch(GOOD_ID, b"glb"),
    "download folder is a number": lambda c, lab: c.download(GOOD_ID, 5),
    "download folder is None": lambda c, lab: c.download(GOOD_ID, None),
    "download folder is a list": lambda c, lab: c.download(GOOD_ID, [str(lab.root / "dl")]),
    "download keys is a number": lambda c, lab: c.download(GOOD_ID, lab.root / "dl", keys=5),
    "download keys holds numbers": lambda c, lab: c.download(GOOD_ID, lab.root / "dl", keys=[1, 2]),
    "download keys holds None": lambda c, lab: c.download(GOOD_ID, lab.root / "dl", keys=["glb", None]),
    "wait timeout is text": lambda c, lab: c.wait(GOOD_ID, timeout_s="10"),
    "wait timeout is None": lambda c, lab: c.wait(GOOD_ID, timeout_s=None),
    "wait poll is text": lambda c, lab: c.wait(GOOD_ID, poll_s="1"),
    "wait poll is None": lambda c, lab: c.wait(GOOD_ID, poll_s=None),
    "wait poll is zero": lambda c, lab: c.wait(GOOD_ID, poll_s=0),
    "wait poll is negative": lambda c, lab: c.wait(GOOD_ID, poll_s=-1.0),
}


@pytest.mark.parametrize("label", list(WRONG_ARGUMENTS))
def test_K6_a_wrong_argument_raises_ClientInputError_before_anything_is_sent(lab, label):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(ClientInputError):
        WRONG_ARGUMENTS[label](client, lab)
    assert fake.connections == 0, f"{label}: a request was sent all the same ({fake.log()})"


# ==========================================================================
# K7  build: finished, not finished yet, never finished, failed
# ==========================================================================
def test_K7_build_returns_the_finished_document_exactly_as_the_server_sent_it(lab):
    fake = lab.fake()
    client = Client(fake.url, timeout_s=10)
    piece = client.build(PICTURE, "a green dragon with red wings", name="dragon")
    assert isinstance(piece, dict)
    assert piece == fake.pieces[piece["id"]].document(), "the document must be handed back as plain data, unchanged"
    assert piece["status"] == "done" and piece["name"] == "dragon"
    assert fake.log() == [("POST", "/api/pieces")], "a piece that is finished at once needs no further request"


def test_K7_unknown_fields_in_a_document_are_handed_back_as_they_came(lab):
    fake = lab.fake()
    usual = fake._usual
    extra = {"added_later": [1, 2.5, None, {"deep": ["x", True]}], "note": "Grüße ☂", "count": 10**12}

    def with_more(seen):
        reply = usual(seen)
        reply.body = json.dumps({**json.loads(reply.body), **extra}).encode()
        return reply

    fake.on("POST", "/api/pieces", with_more)
    piece = Client(fake.url, timeout_s=10).build(PICTURE)
    for key, value in extra.items():
        assert piece[key] == value


def test_K7_not_finished_yet_means_keep_asking_until_done(lab):
    fake = lab.fake(mode="pending", polls=1)
    client = Client(fake.url, timeout_s=30)
    piece = client.build(PICTURE, "takes a while")
    assert piece["status"] == "done" and piece == fake.pieces[piece["id"]].document()
    log = fake.log()
    assert log[0] == ("POST", "/api/pieces") and len(fake.seen("POST")) == 1, "exactly one POST, also when the piece takes a while"
    assert set(log[1:]) == {("GET", f"/api/pieces/{piece['id']}")} and len(log) >= 3, log


def test_K7_a_piece_that_never_finishes_raises_ServerUnreachableError_when_the_time_is_up(lab, kit):
    fake = lab.fake(mode="pending", polls=10**9)
    client = Client(fake.url, timeout_s=1.5)
    started = time.monotonic()
    with pytest.raises(ServerUnreachableError):
        kit.within(40, client.build, PICTURE, "never done")
    elapsed = time.monotonic() - started
    assert 0.8 <= elapsed < 10.0, f"timeout_s was 1.5 s, the call took {elapsed:.1f} s"
    assert len(fake.seen("POST")) == 1 and len(fake.seen("GET")) >= 1
    assert len(fake.pieces) == 1, "giving up waiting must not ask for the piece a second time"


def test_K7_a_piece_that_fails_while_the_client_keeps_asking_raises_PieceFailedError(lab):
    fake = lab.fake(mode="pending", polls=0, finish_as="failed")
    client = Client(fake.url, timeout_s=30)
    with pytest.raises(PieceFailedError) as caught:
        client.build(PICTURE, "blank paper")
    document = next(iter(fake.pieces.values())).document()
    assert caught.value.piece == document and document["status"] == "failed"
    assert (caught.value.kind, caught.value.message) == (document["error"]["kind"], document["error"]["message"])
    assert isinstance(caught.value.status, int)
    assert len(fake.seen("POST")) == 1


@pytest.mark.parametrize("polls", [0, 5])
def test_K7_without_wait_the_document_comes_back_at_once_whatever_its_status(lab, polls):
    fake = lab.fake(polls=polls)
    client = Client(fake.url, timeout_s=10)
    piece = client.build(PICTURE, "no waiting", wait=False)
    assert piece["status"] in ("queued", "running") and piece["files"] == {}
    assert kit_id(piece["id"])
    assert fake.log() == [("POST", "/api/pieces")], "with wait=False the client must not keep asking"
    assert fake.requests[0].fields["wait"] is False
    finished = client.wait(piece["id"], timeout_s=10, poll_s=0.05)
    assert finished["status"] == "done" and finished["id"] == piece["id"]


def kit_id(text) -> bool:
    return isinstance(text, str) and re.fullmatch(r"p[0-9a-f]{16}", text) is not None


def test_K7_without_wait_a_piece_that_is_already_done_is_returned_as_it_is(lab):
    fake = lab.fake()
    usual = fake._usual

    def eager(seen):
        fields = json.loads(seen.body)
        assert fields["wait"] is False
        seen.body = json.dumps({**fields, "wait": True}).encode()
        return usual(seen)

    fake.on("POST", "/api/pieces", eager)
    piece = Client(fake.url, timeout_s=10).build(PICTURE, wait=False)
    assert piece["status"] == "done" and fake.log() == [("POST", "/api/pieces")]


# ==========================================================================
# K8  what build sends
# ==========================================================================
ALWAYS_ALLOWED = {"sketch", "description", "name", "use_model", "wait"}
OPTIONAL = ("recipe", "height_mm", "mesh_step", "sprites", "work_size", "formats")


def sent(fake) -> dict:
    posts = fake.seen("POST", "/api/pieces")
    assert len(posts) == 1, f"exactly one POST /api/pieces per build, saw {len(posts)}"
    assert posts[0].fields is not None, f"the stand-in server could not read the request: {posts[0].body[:200]!r}"
    return posts[0]


def test_K8_exactly_one_post_with_a_json_body_holding_the_picture_as_base64(lab):
    fake = lab.fake()
    Client(fake.url, timeout_s=10).build(PICTURE, "a green dragon")
    request = sent(fake)
    assert request.header("Content-Type", "").split(";")[0].strip().lower() == "application/json"
    assert request.header("Content-Length") == str(len(request.body))
    body = json.loads(request.body.decode("utf-8"))
    assert isinstance(body, dict)
    assert base64.b64decode(body["sketch"], validate=True) == PICTURE, "the picture must travel as plain base64, byte for byte"
    assert body["sketch"] == base64.b64encode(PICTURE).decode("ascii")


def test_K8_a_plain_build_sends_only_the_picture_and_what_has_a_fixed_default(lab):
    fake = lab.fake()
    Client(fake.url, timeout_s=10).build(PICTURE)
    body = sent(fake).fields
    assert set(body) <= ALWAYS_ALLOWED, f"fields nobody gave were sent: {sorted(set(body) - ALWAYS_ALLOWED)}"
    assert body.get("description", "") == "" and body.get("name", "piece") == "piece"
    assert body.get("use_model", True) is True and body.get("wait", True) is True
    for field in OPTIONAL:
        assert field not in body, f"{field} was not given, yet it was sent (as {body[field]!r})"


@pytest.mark.parametrize("field,value", [
    ("recipe", {"version": 1, "subject": "dragon", "style": "figure", "parts": [], "tuning": {"height_mm": 40.0}}),
    ("recipe", {}),
    ("height_mm", 28.5), ("height_mm", 5), ("height_mm", 500.0),
    ("mesh_step", 1), ("mesh_step", 8),
    ("sprites", 0), ("sprites", 8), ("sprites", 64),
    ("work_size", 16), ("work_size", 512),
    ("formats", ["glb"]), ("formats", ["obj", "glb", "stl", "ply"]), ("formats", []),
])
def test_K8_a_given_field_is_sent_as_it_is_and_the_others_are_not(lab, field, value):
    fake = lab.fake()
    Client(fake.url, timeout_s=10).build(PICTURE, "a dragon", **{field: value})
    body = sent(fake).fields
    assert field in body, f"{field}={value!r} was given but not sent"
    assert body[field] == value and type(body[field]) is type(value)
    for other in OPTIONAL:
        if other != field:
            assert other not in body, f"{other} was not given, yet it was sent"
    assert set(body) <= ALWAYS_ALLOWED | {field}


def test_K8_every_field_given_at_once_arrives(lab):
    fake = lab.fake()
    recipe = {"version": 1, "subject": "red knight", "base": "disc"}
    piece = Client(fake.url, timeout_s=10).build(
        PICTURE, "ein roter Ritter \u2658 \u8d64\u3044\u9a0e\u58eb", name="Red-Knight_2", use_model=False, recipe=recipe,
        height_mm=32, mesh_step=3, sprites=12, work_size=128, formats=("glb", "obj"), wait=True,
    )
    body = sent(fake).fields
    assert body == {
        "sketch": base64.b64encode(PICTURE).decode("ascii"),
        "description": "ein roter Ritter \u2658 \u8d64\u3044\u9a0e\u58eb", "name": "Red-Knight_2", "use_model": False, "recipe": recipe,
        "height_mm": 32, "mesh_step": 3, "sprites": 12, "work_size": 128, "formats": ["glb", "obj"], "wait": True,
    }
    assert piece["name"] == "Red-Knight_2"


def test_K8_use_model_false_and_wait_false_are_sent(lab):
    fake = lab.fake()
    Client(fake.url, timeout_s=10).build(PICTURE, use_model=False, wait=False)
    body = sent(fake).fields
    assert body["use_model"] is False and body["wait"] is False


def test_K8_a_recipe_may_be_any_mapping(lab):
    from collections import OrderedDict
    from types import MappingProxyType

    for recipe in (OrderedDict(version=1, subject="x"), MappingProxyType({"version": 1, "subject": "x"})):
        fake = lab.fake()
        Client(fake.url, timeout_s=10).build(PICTURE, recipe=recipe)
        assert sent(fake).fields["recipe"] == {"version": 1, "subject": "x"}


class _PathLike:
    def __init__(self, path) -> None:
        self.path = str(path)

    def __fspath__(self) -> str:
        return self.path


@pytest.mark.parametrize("form", ["str", "Path", "PathLike", "bytes", "bytearray"])
def test_K8_the_sketch_may_be_a_path_or_the_bytes_and_arrives_byte_for_byte(lab, kit, form):
    fake = lab.fake()
    data = kit.PNG_SIGNATURE + kit.ALL_BYTES * 40 + b"\r\n\x00\x1a tail \r\n"
    path = lab.sketch_file("dragon.png", data)
    sketch = {"str": str(path), "Path": path, "PathLike": _PathLike(path), "bytes": data, "bytearray": bytearray(data)}[form]
    Client(fake.url, timeout_s=10).build(sketch, "a dragon")
    request = sent(fake)
    assert request.sketch == data
    assert path.read_bytes() == data, "the sketch file must be left as it was"
    assert request.fields.get("name", "piece") == ("piece" if form.startswith("byte") else "dragon")


@pytest.mark.parametrize("filename,expected", [
    ("dragon.png", "dragon"),
    ("Red-Knight_2.PNG", "Red-Knight_2"),
    ("my dragon.png", "my_dragon"),
    ("tower.final.jpeg", "tower_final"),
    ("queen (v2)!.webp", "queen__v2__"),
    ("a+b=c.bmp", "a_b_c"),
    ("pawn", "pawn"),
    ("7.gif", "7"),
    ("rook&bishop,2.png", "rook_bishop_2"),
])
def test_K8_without_a_name_the_piece_is_called_after_the_sketch_file(lab, filename, expected):
    fake = lab.fake()
    path = lab.sketch_file(filename, PICTURE)
    piece = Client(fake.url, timeout_s=10).build(path, "named after its file")
    assert sent(fake).fields.get("name") == expected
    assert piece["name"] == expected


def test_K8_a_given_name_wins_over_the_file_name(lab):
    fake = lab.fake()
    path = lab.sketch_file("my dragon.png", PICTURE)
    Client(fake.url, timeout_s=10).build(str(path), name="custom-name")
    assert sent(fake).fields["name"] == "custom-name"


def test_K8_a_file_name_in_another_alphabet_does_no_harm(lab):
    """What counts as a 'letter' is not spelled out: the client may send
    underscores, 'piece', or the letters themselves (which the server then
    refuses) - but it must not fall over."""
    fake = lab.fake()
    path = lab.sketch_file("\u0434\u0440\u0430\u043a\u043e\u043d \u9f8d.png", PICTURE)
    try:
        Client(fake.url, timeout_s=10).build(path)
    except ServerRefusedError as refused:
        assert refused.status == 400
    else:
        assert re.fullmatch(r"[A-Za-z0-9_-]+", sent(fake).fields.get("name", "piece"))


def test_K8_a_name_the_server_would_refuse_is_refused_one_way_or_the_other(lab):
    """A name with the right type but unusable characters: the client may
    refuse it itself or pass the server's refusal on."""
    fake = lab.fake()
    for name in ("../evil", "my dragon", "", "a" * 65, "dragon.glb"):
        with pytest.raises((ClientInputError, ServerRefusedError)) as caught:
            Client(fake.url, timeout_s=10).build(PICTURE, name=name)
        if isinstance(caught.value, ServerRefusedError):
            assert caught.value.status == 400
    assert fake.pieces == {}


def test_K8_a_refused_build_is_not_sent_again(lab, kit):
    fake = lab.fake()
    client = Client(fake.url, timeout_s=10)
    for status in (400, 401, 409, 413, 429, 500, 503):
        fake.rules.clear()
        fake.forget()
        fake.on("POST", None, kit.Reply(status, json_body=kit.error_body("Nope", "No."), headers={"Retry-After": "1"}))
        with pytest.raises(ServerRefusedError):
            client.build(PICTURE, "once only")
        assert fake.log() == [("POST", "/api/pieces")], f"after a {status} the sketch was sent again"


# ==========================================================================
# K9  wait
# ==========================================================================
def test_K9_wait_keeps_asking_until_the_piece_is_done(lab):
    fake = lab.fake()
    piece = fake.add_piece("slow", status="queued", polls_left=3)
    client = Client(fake.url, timeout_s=10)
    started = time.monotonic()
    document = client.wait(piece.id, timeout_s=20.0, poll_s=0.3)
    elapsed = time.monotonic() - started
    assert document["status"] == "done" and document == piece.document()
    assert piece.asked == 4, f"three times 'not yet', then done: four requests, saw {piece.asked}"
    assert set(fake.log()) == {("GET", f"/api/pieces/{piece.id}")}
    assert elapsed >= 0.8, f"with poll_s=0.3 three pauses take 0.9 s; wait() returned after {elapsed:.2f} s"


def test_K9_wait_does_not_ask_more_often_than_every_poll_s(lab, kit):
    fake = lab.fake()
    piece = fake.add_piece("slow", status="running", polls_left=10**9)
    client = Client(fake.url, timeout_s=10)
    started = time.monotonic()
    with pytest.raises(ServerUnreachableError):
        kit.within(40, client.wait, piece.id, timeout_s=1.2, poll_s=0.3)
    elapsed = time.monotonic() - started
    assert 0.8 <= elapsed < 8.0, f"timeout_s was 1.2 s, wait() took {elapsed:.1f} s"
    assert 2 <= piece.asked <= elapsed / 0.3 + 2, f"asked {piece.asked} times in {elapsed:.2f} s with poll_s=0.3"
    assert piece.id in fake.pieces


def test_K9_wait_raises_PieceFailedError_when_the_piece_fails(lab):
    fake = lab.fake()
    piece = fake.add_piece("blank", status="running", polls_left=2, final="failed")
    piece.error = {"kind": "ShapeEmptyError", "message": "Nothing could be built from this sketch."}
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(PieceFailedError) as caught:
        client.wait(piece.id, timeout_s=20.0, poll_s=0.05)
    error = caught.value
    assert error.piece == piece.document() and error.piece["status"] == "failed"
    assert (error.kind, error.message) == ("ShapeEmptyError", "Nothing could be built from this sketch.")
    assert isinstance(error.status, int) and piece.asked == 3


def test_K9_wait_returns_a_piece_that_is_already_done(lab):
    fake = served(lab)
    document = Client(fake.url, timeout_s=10).wait(GOOD_ID, timeout_s=5.0, poll_s=0.05)
    assert document == fake.pieces[GOOD_ID].document()


def test_K9_wait_passes_on_what_the_server_refuses(lab, kit):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    started = time.monotonic()
    with pytest.raises(ServerRefusedError) as caught:
        client.wait(OTHER_ID, timeout_s=30.0, poll_s=0.05)
    assert caught.value.status == 404 and time.monotonic() - started < 5.0, "an unknown piece is not waited for"
    piece = fake.add_piece("slow", status="running", polls_left=10**9)
    fake.on("GET", f"/api/pieces/{piece.id}", kit.Reply(401, json_body=kit.error_body("Unauthorized", "No.")))
    with pytest.raises(ServerRefusedError) as caught:
        client.wait(piece.id, timeout_s=30.0, poll_s=0.05)
    assert caught.value.status == 401


# ==========================================================================
# get / pieces
# ==========================================================================
@pytest.mark.parametrize("status", ["queued", "running", "done", "failed"])
def test_get_returns_the_document_of_a_piece_in_any_status(lab, status):
    fake = lab.fake()
    piece = fake.add_piece("any", status=status, polls_left=10**9)
    document = Client(fake.url, timeout_s=10).get(piece.id)
    assert isinstance(document, dict) and document == piece.document() and document["status"] == status


def test_get_of_an_unknown_piece_raises_ServerRefusedError_404(lab):
    fake = served(lab)
    with pytest.raises(ServerRefusedError) as caught:
        Client(fake.url, timeout_s=10).get(OTHER_ID)
    assert (caught.value.status, caught.value.kind) == (404, "NotFound")
    assert not isinstance(caught.value, PieceFailedError)


def test_pieces_returns_the_servers_list_in_its_order(lab):
    fake = lab.fake()
    client = Client(fake.url, timeout_s=10)
    assert client.pieces() == []
    made = [fake.add_piece(f"piece{index}", status=("done", "failed", "running")[index % 3], polls_left=10**9) for index in range(7)]
    listing = client.pieces()
    assert isinstance(listing, list)
    assert listing == [piece.document() for piece in reversed(made)], "newest first, exactly as the server lists them"


# ==========================================================================
# fetch / bundle / delete
# ==========================================================================
def test_fetch_returns_the_bytes_of_every_listed_file(lab, kit):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    piece.put("texture", "dragon_texture.png", kit.ALL_BYTES * 3 + b"\r\n\x00\r\n")
    piece.put("mtl", "dragon.mtl", b"")
    piece.put("stl", "dragon.stl", kit.fake_bytes("big", 3 * 1024 * 1024 + 17))
    client = Client(fake.url, timeout_s=20)
    for key, (address, content) in piece.files.items():
        fake.forget()
        data = client.fetch(GOOD_ID, key)
        assert isinstance(data, bytes) and data == content, f"{key}: not the bytes the server holds"
        assert ("GET", address) in fake.log()


def test_fetch_of_a_key_the_piece_does_not_have_raises_ClientInputError(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for key in ("blend", "render", "", "GLB", "glb ", "dragon.glb", "bundle", "report", "../glb"):
        with pytest.raises(ClientInputError):
            client.fetch(GOOD_ID, key)
    assert set(fake.log()) <= {("GET", f"/api/pieces/{GOOD_ID}")}, "nothing may be fetched for a key the piece does not have"


def test_fetch_from_a_piece_that_is_not_finished_is_refused(lab, kit):
    """The contract names 409 for this; a piece that is not finished lists no
    files, so 'no file under that key' (ClientInputError) is accepted too."""
    fake = lab.fake()
    piece = fake.add_piece("slow", status="running", polls_left=10**9)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises((ServerRefusedError, ClientInputError)) as caught:
        client.fetch(piece.id, "glb")
    if isinstance(caught.value, ServerRefusedError):
        assert caught.value.status == 409
    with pytest.raises(ServerRefusedError) as caught:
        client.bundle(piece.id)
    assert caught.value.status == 409 and caught.value.kind == "NotReady"
    # ... and when the server itself answers 409 for the file
    done = fake.add_piece("odd")
    fake.on("GET", done.files["glb"][0], kit.Reply(409, json_body=kit.error_body("NotReady", "The piece is not finished.")))
    with pytest.raises(ServerRefusedError) as caught:
        client.fetch(done.id, "glb")
    assert caught.value.status == 409


def test_fetch_and_bundle_of_an_unknown_piece_raise_ServerRefusedError_404(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for call in (lambda: client.fetch(OTHER_ID, "glb"), lambda: client.bundle(OTHER_ID), lambda: client.download(OTHER_ID, lab.root / "dl")):
        with pytest.raises(ServerRefusedError) as caught:
            call()
        assert caught.value.status == 404


def test_bundle_returns_the_zip_as_the_server_sent_it(lab):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    data = Client(fake.url, timeout_s=10).bundle(GOOD_ID)
    assert isinstance(data, bytes) and data == piece.zip_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert sorted(archive.namelist()) == sorted(address.rsplit("/", 1)[1] for address, _ in piece.files.values())
        for address, content in piece.files.values():
            assert archive.read(address.rsplit("/", 1)[1]) == content
    assert ("GET", f"/api/pieces/{GOOD_ID}/bundle.zip") in fake.log()


def test_delete_removes_the_piece_and_returns_none(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    assert client.delete(GOOD_ID) is None
    assert GOOD_ID not in fake.pieces
    assert len(fake.seen("DELETE", f"/api/pieces/{GOOD_ID}")) == 1 and len(fake.seen("DELETE")) == 1
    with pytest.raises(ServerRefusedError) as caught:
        client.delete(GOOD_ID)
    assert caught.value.status == 404


def test_delete_of_a_piece_still_being_built_raises_ServerRefusedError_409(lab):
    fake = lab.fake()
    piece = fake.add_piece("slow", status="running", polls_left=10**9)
    with pytest.raises(ServerRefusedError) as caught:
        Client(fake.url, timeout_s=10).delete(piece.id)
    assert (caught.value.status, caught.value.kind) == (409, "NotReady") and piece.id in fake.pieces


# ==========================================================================
# download and K10
# ==========================================================================
def test_download_saves_every_file_under_the_name_the_server_gave_it(lab, kit):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    piece.put("texture", "dragon_texture.png", kit.ALL_BYTES * 2 + b"\r\n\x00")
    piece.put("mtl", "dragon.mtl", b"")
    dest = lab.root / "assets" / "pieces" / "dragon"
    written = Client(fake.url, timeout_s=10).download(GOOD_ID, dest)
    assert isinstance(written, dict) and set(written) == set(piece.files)
    for key, (address, content) in piece.files.items():
        path = written[key]
        assert isinstance(path, Path), f"{key}: the value must be a pathlib.Path, got {type(path).__name__}"
        assert path.name == address.rsplit("/", 1)[1]
        assert path.resolve().parent == dest.resolve(), f"{key} was not written into dest_dir"
        assert path.read_bytes() == content, f"{key}: the saved file differs from what the server holds"
    assert sorted(entry.name for entry in dest.iterdir()) == sorted(address.rsplit("/", 1)[1] for address, _ in piece.files.values())


@pytest.mark.parametrize("keys", [["glb"], ["sprites", "sprites_meta"], ("recipe",), ["glb", "preview", "viewer"], []])
def test_download_with_keys_saves_only_those(lab, keys):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    dest = lab.root / "some"
    written = Client(fake.url, timeout_s=10).download(GOOD_ID, dest, keys=keys)
    assert set(written) == set(keys)
    names = sorted(piece.files[key][0].rsplit("/", 1)[1] for key in keys)
    assert sorted(entry.name for entry in dest.iterdir()) == names if dest.exists() else names == []
    asked = {target for method, target in fake.log() if "/files/" in target}
    assert asked == {piece.files[key][0] for key in keys}, "only the files asked for are fetched"
    for key in keys:
        assert written[key].read_bytes() == piece.files[key][1]


@pytest.mark.parametrize("form", ["str", "Path", "PathLike", "relative"])
def test_download_takes_the_folder_as_text_or_path_and_creates_it(lab, form):
    fake = served(lab)
    dest = lab.work / "new" / "deeper" / "folder"
    given = {"str": str(dest), "Path": dest, "PathLike": _PathLike(dest), "relative": os.path.join("new", "deeper", "folder")}[form]
    written = Client(fake.url, timeout_s=10).download(GOOD_ID, given, keys=["glb"])
    assert dest.is_dir() and (dest / "dragon.glb").read_bytes() == fake.pieces[GOOD_ID].files["glb"][1]
    assert isinstance(written["glb"], Path) and written["glb"].resolve() == (dest / "dragon.glb").resolve()


def test_download_replaces_files_of_the_same_name_and_leaves_the_rest(lab):
    fake = served(lab)
    dest = lab.folder("existing")
    (dest / "dragon.glb").write_bytes(b"an older model, much longer than nothing" * 100)
    (dest / "notes.txt").write_text("mine", encoding="utf-8")
    (dest / "sub").mkdir()
    (dest / "sub" / "keep.bin").write_bytes(b"keep")
    Client(fake.url, timeout_s=10).download(GOOD_ID, dest, keys=["glb"])
    assert (dest / "dragon.glb").read_bytes() == fake.pieces[GOOD_ID].files["glb"][1]
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "mine" and (dest / "sub" / "keep.bin").read_bytes() == b"keep"
    assert sorted(entry.name for entry in dest.iterdir()) == ["dragon.glb", "notes.txt", "sub"]


def test_download_of_a_key_the_piece_does_not_have_raises_ClientInputError(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for keys in (["blend"], ["glb", "no-such-key"], ["GLB"], [""], ["bundle"]):
        with pytest.raises(ClientInputError):
            client.download(GOOD_ID, lab.root / "dl", keys=keys)


def test_download_into_something_that_is_a_file_raises_ClientInputError(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    blocker = lab.root / "a-file"
    blocker.write_text("in the way", encoding="utf-8")
    for dest in (blocker, str(blocker), blocker / "below"):
        with pytest.raises(ClientInputError):
            client.download(GOOD_ID, dest)
    assert blocker.read_text(encoding="utf-8") == "in the way"


HOSTILE_NAMES = [
    "",
    ".",
    "..",
    "..\\evil.txt",
    "..\\..\\evil.txt",
    "sub\\evil.txt",
    "\\evil.txt",
    "\\\\127.0.0.1\\share\\evil.txt",
    "C:evil.txt",
    "C:\\evil.txt",
    "evil.txt:stream",
    ":evil.txt",
    "evil\x00.txt",
    "evil\n.txt",
    "evil\r.txt",
    "evil\t.txt",
    "evil\x1f.txt",
    "\x01",
]


@pytest.mark.parametrize("name", HOSTILE_NAMES, ids=[repr(name) for name in HOSTILE_NAMES])
def test_K10_a_file_name_that_is_not_plain_is_refused_and_nothing_is_written(lab, kit, name):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    piece.put("evil", f"/api/pieces/{GOOD_ID}/files/{name}", kit.EVIL)
    good = {address for key, (address, _) in piece.files.items() if key != "evil"}
    fake.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if "/files/" in seen.target and seen.target not in good else None)
    client = Client(fake.url, timeout_s=10)
    dest = lab.root / "inner" / "dest"
    before = kit.snapshot(lab.root)
    with pytest.raises(ServerUnreachableError):
        client.download(GOOD_ID, dest, keys=["evil"])
    after = kit.snapshot(lab.root)
    extra = {path: data for path, data in after.items() if path not in before and data is not None}
    assert extra == {}, f"something was written for the refused name {name!r}: {sorted(extra)}"
    assert {path: data for path, data in after.items() if path in before} == before, "an existing file was changed"
    assert lab.canary.read_text(encoding="utf-8") == kit.CANARY
    # the same when every file is asked for: the bad name stops the download, and nothing lands outside dest_dir
    with pytest.raises(ServerUnreachableError):
        client.download(GOOD_ID, dest)
    after = kit.snapshot(lab.root)
    outside = {path for path, data in after.items() if path not in before and data is not None and not path.startswith("inner/dest/")}
    assert outside == set(), f"files were written outside dest_dir: {sorted(outside)}"
    assert not any(data == kit.EVIL for data in after.values()), "the content under the refused name was saved somewhere"


CONTAINED_NAMES = ["..%2f..%2fevil.txt", "%2e%2e", "..%5c..%5cevil.txt", "%2e", "evil%00.txt", "%2Fevil.txt", "sub/../../evil.txt", "a/b/c.txt", "evil\x7f.txt"]


@pytest.mark.parametrize("name", CONTAINED_NAMES, ids=[repr(name) for name in CONTAINED_NAMES])
def test_K10_whatever_the_server_calls_a_file_nothing_lands_outside_dest_dir(lab, kit, name):
    """Names the rule does not spell out (percent-escapes, addresses with
    more folders in them): the client may refuse them or save a file inside
    dest_dir - never anywhere else."""
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    address = f"/api/pieces/{GOOD_ID}/files/{name}"
    piece.files = {"evil": [address, kit.EVIL]}
    fake.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if "/files/" in seen.target or "evil" in seen.target else None)
    client = Client(fake.url, timeout_s=10)
    dest = lab.root / "inner" / "dest"
    before = kit.snapshot(lab.root)
    try:
        written = client.download(GOOD_ID, dest)
    except ServerUnreachableError:
        written = None
    after = kit.snapshot(lab.root)
    outside = {path for path, data in after.items() if path not in before and data is not None and not path.startswith("inner/dest/")}
    assert outside == set(), f"{name!r}: files were written outside dest_dir: {sorted(outside)}"
    assert {path: data for path, data in after.items() if path in before} == before
    if written is not None:
        path = written["evil"]
        assert path.resolve().parent == dest.resolve() and path.read_bytes() == kit.EVIL


def test_K10_a_good_and_a_bad_name_together_never_write_outside_dest_dir(lab, kit):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    piece.put("zz_evil", f"/api/pieces/{GOOD_ID}/files/..\\..\\canary.txt", kit.EVIL)
    piece.put("aa_evil", f"/api/pieces/{GOOD_ID}/files/..", kit.EVIL)
    fake.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if seen.target.endswith(("canary.txt", "/..")) else None)
    client = Client(fake.url, timeout_s=10)
    dest = lab.root / "inner" / "dest"
    dest.mkdir(parents=True)
    (lab.root / "inner" / "canary.txt").write_text(kit.CANARY, encoding="utf-8")
    with pytest.raises(ServerUnreachableError):
        client.download(GOOD_ID, dest)
    assert lab.canary.read_text(encoding="utf-8") == kit.CANARY
    assert (lab.root / "inner" / "canary.txt").read_text(encoding="utf-8") == kit.CANARY
    assert not any(path.read_bytes() == kit.EVIL for path in lab.root.rglob("*") if path.is_file())
    good = client.download(GOOD_ID, dest, keys=["glb", "recipe"])
    assert sorted(path.name for path in good.values()) == ["dragon.glb", "recipe.json"]


# ==========================================================================
# Standing on its own
# ==========================================================================
ALONE = r"""
import importlib.util, json, sys
before = set(sys.modules)
spec = importlib.util.spec_from_file_location("client_on_its_own", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["client_on_its_own"] = module
spec.loader.exec_module(module)
names = ["Client", "DEFAULT_URL", "TOKEN_ENV_VAR", "ClientError", "ClientInputError", "ServerUnreachableError", "ServerRefusedError", "PieceFailedError"]
print(json.dumps({
    "new": sorted(set(sys.modules) - before - {"client_on_its_own"}),
    "standard": sorted(sys.stdlib_module_names),
    "missing": [name for name in names if not hasattr(module, name)],
    "no_site": bool(sys.flags.no_site),
}))
"""

AS_PACKAGE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
before = set(sys.modules)
from sketch2piece.client import Client
import sketch2piece.client as module
print(json.dumps({
    "new": sorted(set(sys.modules) - before),
    "standard": sorted(sys.stdlib_module_names),
    "file": module.__file__,
    "repr": repr(Client("http://127.0.0.1:8765")),
}))
"""

COPIED = r"""
import json, pathlib, sys
sys.path.insert(0, ".")
import sketch2piece_client as s2p
out = {}
client = s2p.Client(sys.argv[1], token=sys.argv[2], timeout_s=30)
out["health"] = client.health()
piece = client.build(pathlib.Path(sys.argv[3]), "a green dragon with red wings", sprites=4)
out["piece"] = piece
out["glb"] = client.fetch(piece["id"], "glb").hex()
out["written"] = {key: str(path) for key, path in client.download(piece["id"], "got", keys=["glb", "recipe"]).items()}
out["zip"] = client.bundle(piece["id"]).hex()
out["listed"] = [entry["id"] for entry in client.pieces()]
try:
    client.get("p" + "0" * 16)
except s2p.ServerRefusedError as refused:
    out["refused"] = [refused.status, refused.kind, isinstance(refused, s2p.ClientError)]
try:
    s2p.Client(sys.argv[1], token="wrong", timeout_s=30).pieces()
except s2p.ServerRefusedError as refused:
    out["wrong_password"] = refused.status
try:
    client.get("not an id")
except s2p.ClientInputError:
    out["input_error"] = True
out["dressed"] = client.add_item(piece["id"], pathlib.Path(sys.argv[3]), placement="beside", x=0.85)
out["changed"] = client.change_item(piece["id"], "green_dragon", rotate_deg=30)
out["glb_dressed"] = client.fetch(piece["id"], "glb").hex()
try:
    client.add_item(piece["id"], b"a picture", "green_dragon")
except s2p.ServerRefusedError as refused:
    out["taken"] = [refused.status, refused.kind]
try:
    client.change_item(piece["id"], "green_dragon")
except s2p.ClientInputError:
    out["nothing_to_change"] = True
out["undressed"] = client.remove_item(piece["id"], "green_dragon")
out["deleted"] = client.delete(piece["id"])
out["foreign"] = sorted(name for name in sys.modules if name.split(".")[0] not in sys.stdlib_module_names and name not in ("sketch2piece_client", "__main__"))
print(json.dumps(out))
"""

THIRD_PARTY = ("numpy", "PIL", "pydantic", "pydantic_core", "requests", "urllib3", "httpx", "yaml", "typing_extensions", "annotated_types")


def _foreign(report: dict, allowed=()) -> list[str]:
    standard = set(report["standard"])
    return [name for name in report["new"] if name.split(".")[0] not in standard and name not in allowed]


def test_the_client_file_alone_imports_nothing_but_python_itself(lab):
    """Run in a child Python without site-packages (-I -S): the file is
    loaded by its path, so nothing else of this project is in reach."""
    result = lab.run_python(ALONE, module.__file__)
    assert result.returncode == 0, f"the client file does not load in a bare Python:\n{result.stderr[-3000:]}"
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["no_site"] is True
    assert report["missing"] == []
    assert _foreign(report) == [], f"the client imports more than Python itself: {_foreign(report)}"
    for name in report["new"]:
        assert name.split(".")[0] not in THIRD_PARTY + ("sketch2piece", "contracts")


def test_from_sketch2piece_client_import_client_works_in_a_bare_python(lab):
    """The line from the contract's example, in a Python that has nothing
    installed: it must work and must pull in nothing else of this project
    and no third-party package."""
    package_root = Path(module.__file__).resolve().parents[2]
    result = lab.run_python(AS_PACKAGE, package_root)
    assert result.returncode == 0, (
        "'from sketch2piece.client import Client' fails in a Python without third-party packages:\n" + result.stderr[-3000:]
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(report["file"]).resolve() == Path(module.__file__).resolve()
    extra = _foreign(report, allowed=("sketch2piece", "sketch2piece.client"))
    assert extra == [], f"importing the client pulled in more than Python itself: {extra}"


def test_the_file_copied_alone_under_another_name_works_against_a_server(lab, kit):
    fake = lab.fake(PASSWORD)
    alone = lab.folder("alone")
    shutil.copyfile(module.__file__, alone / "sketch2piece_client.py")
    assert [entry.name for entry in alone.iterdir()] == ["sketch2piece_client.py"]
    sketch = lab.sketch_file("green dragon.png", PICTURE)
    result = lab.run_python(COPIED, fake.url, PASSWORD, sketch, cwd=alone)
    assert result.returncode == 0, f"the copied file does not work on its own:\n{result.stderr[-3000:]}"
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["foreign"] == [], f"the copied file pulled in {out['foreign']}"
    assert out["health"]["name"] == "sketch2piece" and out["health"]["auth_required"] is True
    post = sent(fake)
    assert post.sketch == PICTURE and post.fields["sprites"] == 4 and post.fields["name"] == "green_dragon"
    assert post.fields["description"] == "a green dragon with red wings"
    piece = out["piece"]
    assert piece["status"] == "done" and piece["name"] == "green_dragon"
    glb = kit.ALL_BYTES  # every byte value is in the stand-in model
    assert glb in bytes.fromhex(out["glb"])
    assert (alone / "got" / "green_dragon.glb").read_bytes() == bytes.fromhex(out["glb"])
    assert json.loads((alone / "got" / "recipe.json").read_text(encoding="utf-8"))["subject"] == "green_dragon"
    assert sorted(PurePath(path).name for path in out["written"].values()) == ["green_dragon.glb", "recipe.json"]
    assert zipfile.ZipFile(io.BytesIO(bytes.fromhex(out["zip"]))).read("green_dragon.glb") == bytes.fromhex(out["glb"])
    assert out["listed"] == [piece["id"]]
    assert out["refused"] == [404, "NotFound", True] and out["wrong_password"] == 401 and out["input_error"] is True
    # ... and the three item methods (the item is named after the drawing's file)
    assert out["dressed"]["revision"] == 1 and out["dressed"]["status"] == "done"
    assert [(item["id"], item["placement"], item["x"]) for item in out["dressed"]["items"]] == [("green_dragon", "beside", 0.85)]
    assert out["changed"]["revision"] == 2 and out["changed"]["items"][0]["rotate_deg"] == 30
    assert out["glb_dressed"] != out["glb"], "after a change the same address has new content"
    assert out["taken"] == [409, "ItemExists"] and out["nothing_to_change"] is True
    assert out["undressed"]["revision"] == 3 and out["undressed"]["items"] == []
    put_on = fake.seen("POST", f"/api/pieces/{piece['id']}/items")[0]
    assert put_on.drawing == PICTURE and put_on.json() == {
        "id": "green_dragon", "drawing": base64.b64encode(PICTURE).decode("ascii"), "placement": "beside", "x": 0.85,
    }
    assert out["deleted"] is None and fake.pieces == {}
    for request in fake.requests:
        assert request.header("Authorization") in (f"Bearer {PASSWORD}", "Bearer wrong")


# ==========================================================================
# ==========================================================================
#   Contract revision 3: what a piece wears  (K11, K12, and K5 spelled out)
# ==========================================================================
# ==========================================================================
DRAWING = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 3 + b"\r\n\x00\x1a the drawing of an item \r\n"
DRAWING_B64 = base64.b64encode(DRAWING).decode("ascii")
ITEMS_AT = f"/api/pieces/{GOOD_ID}/items"
ITEM_CALLS = {name: CALLS[name] for name in ("add_item", "change_item", "remove_item")}
ITEM_REQUESTS = {"add_item": ("POST", ITEMS_AT), "change_item": ("PATCH", ITEMS_AT + "/sword"), "remove_item": ("DELETE", ITEMS_AT + "/sword")}


def only_request(fake, method: str, path: str):
    """K11: the call sent exactly this one request and nothing else."""
    assert fake.log() == [(method, path)], f"exactly one request ({method} {path}) per call, saw {fake.log()}"
    return fake.requests[0]


def worn(document: dict, item_id: str) -> dict:
    (item,) = [item for item in document["items"] if item["id"] == item_id]
    return item


# --------------------------------------------------------------------------
# K11  one request each, only what was given, the new document comes back
# --------------------------------------------------------------------------
def test_K11_add_item_sends_one_post_with_the_id_the_drawing_and_nothing_else(lab):
    fake = served(lab)
    before = fake.pieces[GOOD_ID].document()
    document = Client(fake.url, timeout_s=10).add_item(GOOD_ID, DRAWING, "hat")
    request = only_request(fake, "POST", ITEMS_AT)
    assert request.header("Content-Type", "").split(";")[0].strip().lower() == "application/json"
    assert request.header("Content-Length") == str(len(request.body))
    assert json.loads(request.body.decode("utf-8")) == {"id": "hat", "drawing": DRAWING_B64}, "only the fields that were given are sent"
    assert request.drawing == DRAWING, "the drawing must travel as plain base64, byte for byte"
    # ... and the piece's new document comes back, as the server sent it
    assert document == fake.pieces[GOOD_ID].document()
    assert document["status"] == "done" and document["revision"] == before["revision"] + 1
    assert [item["id"] for item in document["items"]] == ["sword", "hat"]
    assert document["files"] == before["files"], "the addresses of the files stay the same"


def test_K11_change_item_sends_one_patch_at_the_items_address(lab):
    fake = served(lab)
    before = fake.pieces[GOOD_ID].document()
    document = Client(fake.url, timeout_s=10).change_item(GOOD_ID, "sword", rotate_deg=30)
    request = only_request(fake, "PATCH", ITEMS_AT + "/sword")
    assert request.header("Content-Type", "").split(";")[0].strip().lower() == "application/json"
    assert json.loads(request.body.decode("utf-8")) == {"rotate_deg": 30}, "only what is to change is sent"
    assert document == fake.pieces[GOOD_ID].document()
    assert document["revision"] == before["revision"] + 1 and worn(document, "sword")["rotate_deg"] == 30


def test_K11_remove_item_sends_one_delete_without_a_body(lab):
    fake = served(lab)
    before = fake.pieces[GOOD_ID].document()
    document = Client(fake.url, timeout_s=10).remove_item(GOOD_ID, "sword")
    request = only_request(fake, "DELETE", ITEMS_AT + "/sword")
    assert request.body == b"" and request.header("Content-Length", "0") == "0", "taking an item off sends no body"
    assert document == fake.pieces[GOOD_ID].document()
    assert document["items"] == [] and document["revision"] == before["revision"] + 1 and document["status"] == "done"


SETTINGS = [
    ("placement", "front"), ("placement", "beside"), ("placement", "behind"), ("placement", "painted"), ("placement", "erase"),
    ("x", 0), ("x", 0.85), ("x", -1), ("x", 2.0), ("y", 0), ("y", 0.45), ("y", 1),
    ("scale", 0.05), ("scale", 0.5), ("scale", 4),
    ("rotate_deg", 0), ("rotate_deg", 30), ("rotate_deg", -360), ("rotate_deg", 12.5),
    ("flip", True), ("flip", False),
    ("thickness", "flat"), ("thickness", "thin"), ("thickness", "normal"), ("thickness", "round"),
    ("hidden", True), ("hidden", False),
]


@pytest.mark.parametrize("field,value", SETTINGS, ids=lambda entry: repr(entry))
def test_K11_a_given_setting_is_sent_as_it_is_and_the_others_are_not(lab, kit, field, value):
    """Also the "nothing" values count as given: 0, 0.0 and False are sent."""
    for name in ("add_item", "change_item"):
        fake = served(lab)
        client = Client(fake.url, timeout_s=10)
        if name == "add_item":
            document = client.add_item(GOOD_ID, DRAWING, "hat", **{field: value})
            body = only_request(fake, "POST", ITEMS_AT).json()
            assert body == {"id": "hat", "drawing": DRAWING_B64, field: value}, f"{name}: {field}={value!r}"
        else:
            document = client.change_item(GOOD_ID, "sword", **{field: value})
            body = only_request(fake, "PATCH", ITEMS_AT + "/sword").json()
            assert body == {field: value}, f"{name}: {field}={value!r}"
        assert isinstance(body[field], bool) == isinstance(value, bool), f"{name}: {field}={value!r} arrived as {body[field]!r}"
        assert document == fake.pieces[GOOD_ID].document()
        assert worn(document, "hat" if name == "add_item" else "sword")[field] == value


def test_K11_every_setting_given_at_once_arrives(lab):
    settings = dict(placement="beside", x=0.85, y=0.45, scale=0.5, rotate_deg=-30, flip=True, thickness="thin", hidden=False)
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    document = client.add_item(GOOD_ID, DRAWING, "hat", **settings)
    assert only_request(fake, "POST", ITEMS_AT).json() == {"id": "hat", "drawing": DRAWING_B64, **settings}
    assert worn(document, "hat") == {"id": "hat", **settings}
    fake.forget()
    newer = DRAWING + b"redrawn"
    changed = dict(placement="behind", x=0, y=1, scale=4, rotate_deg=0, flip=False, thickness="round", hidden=True)
    document = client.change_item(GOOD_ID, "hat", drawing=newer, **changed)
    request = only_request(fake, "PATCH", ITEMS_AT + "/hat")
    assert request.json() == {"drawing": base64.b64encode(newer).decode("ascii"), **changed}
    assert request.drawing == newer and fake.pieces[GOOD_ID].drawings["hat"] == newer
    assert worn(document, "hat") == {"id": "hat", **changed}


def test_K11_change_item_with_only_a_new_drawing_sends_just_the_drawing(lab):
    fake = served(lab)
    document = Client(fake.url, timeout_s=10).change_item(GOOD_ID, "sword", drawing=DRAWING)
    request = only_request(fake, "PATCH", ITEMS_AT + "/sword")
    assert request.json() == {"drawing": DRAWING_B64}
    assert request.drawing == DRAWING
    assert document == fake.pieces[GOOD_ID].document()


@pytest.mark.parametrize("form", ["str", "Path", "PathLike", "bytes", "bytearray"])
def test_K11_the_drawing_may_be_a_path_or_the_bytes_and_arrives_byte_for_byte(lab, kit, form):
    data = kit.PNG_SIGNATURE + kit.ALL_BYTES * 40 + b"\r\n\x00\x1a tail \r\n\x00"
    path = lab.sketch_file("sword.png", data)
    drawing = {"str": str(path), "Path": path, "PathLike": _PathLike(path), "bytes": data, "bytearray": bytearray(data)}[form]
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    client.add_item(GOOD_ID, drawing, "hat")
    assert only_request(fake, "POST", ITEMS_AT).drawing == data
    fake.forget()
    client.change_item(GOOD_ID, "hat", drawing=drawing)
    assert only_request(fake, "PATCH", ITEMS_AT + "/hat").drawing == data
    assert path.read_bytes() == data, "the drawing's file must be left as it was"


@pytest.mark.parametrize("item_id", ["a", "0", "Z9", "a-b_C", "sword", "x" * 40, "9" * 40, "item", "base", "CamelCase-1_2"])
def test_K11_the_item_id_goes_into_the_address_exactly_as_given(lab, item_id):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    document = client.add_item(GOOD_ID, DRAWING, item_id) if item_id != "sword" else fake.pieces[GOOD_ID].document()
    assert [item["id"] for item in document["items"]][-1] == item_id
    fake.forget()
    client.change_item(GOOD_ID, item_id, hidden=True)
    only_request(fake, "PATCH", f"{ITEMS_AT}/{item_id}")
    fake.forget()
    client.remove_item(GOOD_ID, item_id)
    only_request(fake, "DELETE", f"{ITEMS_AT}/{item_id}")
    assert item_id not in [item["id"] for item in fake.pieces[GOOD_ID].items]


@pytest.mark.parametrize("filename,expected", [
    ("staff.png", "staff"),
    ("Red-Hat_2.PNG", "Red-Hat_2"),
    ("my sword.png", "my_sword"),
    ("cape.final.jpeg", "cape_final"),
    ("wand (v2)!.webp", "wand__v2__"),
    ("a+b=c.bmp", "a_b_c"),
    ("shield", "shield"),
    ("7.gif", "7"),
    ("bow&arrow,2.png", "bow_arrow_2"),
    ("x" * 40 + ".png", "x" * 40),
    ("a" * 55 + ".png", "a" * 40),
    ("b" * 39 + " and more.png", "b" * 39 + "_"),
    ("c" * 38 + "!t!.png", "c" * 38 + "_t"),
])
def test_K11_without_an_item_id_the_item_is_called_after_the_drawings_file(lab, filename, expected):
    """The file name without its ending, every character that is not a
    letter, digit, '-' or '_' replaced by '_', cut to 40 characters."""
    fake = served(lab)
    path = lab.sketch_file(filename, DRAWING)
    document = Client(fake.url, timeout_s=10).add_item(GOOD_ID, path)
    assert only_request(fake, "POST", ITEMS_AT).json() == {"id": expected, "drawing": DRAWING_B64}
    assert document["items"][-1]["id"] == expected


def default_id_sent_for(lab, filename: str, as_text: bool = False) -> str:
    """Put an item on from a drawing FILE without naming the item; returns
    the id the client made up from the file's name and sent."""
    fake = served(lab)
    path = lab.sketch_file(filename, DRAWING)
    document = Client(fake.url, timeout_s=10).add_item(GOOD_ID, str(path) if as_text else path)
    sent = only_request(fake, "POST", ITEMS_AT).json()
    assert set(sent) == {"id", "drawing"} and sent["drawing"] == DRAWING_B64
    assert document["items"][-1]["id"] == sent["id"], "the id that was sent is the id the item got"
    return sent["id"]


# Contract revision 3.1 spells the default out in full: the file name without
# ending, every character that is not a letter, digit, '-' or '_' replaced by
# '_', any '_' and '-' at the start dropped, cut to 40 characters; "item" when
# nothing usable is left.  (Letters and digits are those an item id may hold:
# A-Z, a-z, 0-9 - contracts/items.py.)
@pytest.mark.parametrize("filename,expected", [
    ("_private.png", "private"),
    ("-dash.png", "dash"),
    ("__init__.png", "init__"),
    ("-_-wand-_-.png", "wand-_-"),
    ("(old) hat.png", "old__hat"),
    (" blade.png", "blade"),
    ("~$draft 2.png", "draft_2"),
    ("#1 shield.png", "1_shield"),
    ("_9lives.png", "9lives"),
    ("--.-- 7.gif", "7"),
    ("[final] cape_.jpeg", "final__cape_"),
])
def test_K11_what_no_item_id_may_start_with_is_dropped_from_the_default_id(lab, filename, expected):
    """Any '_' and '-' at the start go - also the '_' that stand for
    replaced characters.  Nothing is dropped anywhere else."""
    assert default_id_sent_for(lab, filename) == expected
    assert default_id_sent_for(lab, filename, as_text=True) == expected


@pytest.mark.parametrize("filename,expected", [
    ("\u043c\u0435\u0447 blade.png", "blade"),
    ("\u00e9p\u00e9e.png", "p_e"),
    ("\u00c4rmel-2.png", "rmel-2"),
    ("caf\u00e9.png", "caf_"),
    ("blade \u5263.png", "blade__"),
    ("hat\u0663.png", "hat_"),
    ("\uff48\uff41\uff54 hat.png", "hat"),
    ("na\u00efve_\u0445\u0443\u0434\u043e\u0436\u043d\u0438\u043a.png", "na_ve" + "_" * 9),
])
def test_K11_letters_and_digits_of_other_alphabets_are_replaced_in_the_default_id(lab, filename, expected):
    """An item id holds only A-Z, a-z, 0-9, '-' and '_'.  A letter with an
    accent, a letter or digit of another alphabet: each is replaced by '_'
    like any other character - and dropped when it stood at the start."""
    assert default_id_sent_for(lab, filename) == expected


@pytest.mark.parametrize("filename,expected", [
    ("_" + "a" * 45 + ".png", "a" * 40),
    ("--" + "b" * 39 + "!!.png", "b" * 39 + "_"),
    ("!" * 40 + "tail.png", "tail"),
    ("\u043c\u0435\u0447" * 15 + " long sword of the north.png", "long_sword_of_the_north"),
    ("_" * 5 + "c" * 38 + " and more.png", "c" * 38 + "_a"),
    ("x" + "_" * 60 + ".png", "x" + "_" * 39),
    ("(" + "d" * 40 + ").png", "d" * 40),
    ("-" + "e" * 40 + "f.png", "e" * 40),
    ("0" * 41 + ".png", "0" * 40),
], ids=lambda value: None if len(value) > 30 else value)
def test_K11_a_long_file_name_is_cut_to_40_characters_after_its_start_was_cleaned(lab, filename, expected):
    """The order is the contract's: replace, drop at the start, THEN cut.
    So what is dropped at the start does not count towards the 40."""
    sent = default_id_sent_for(lab, filename)
    assert sent == expected, f"{filename!r} should give {expected!r}, the client sent {sent!r}"
    assert len(sent) <= 40


@pytest.mark.parametrize("drawing", [DRAWING, bytearray(DRAWING)], ids=["bytes", "bytearray"])
def test_K11_without_an_item_id_bytes_are_called_item(lab, drawing):
    fake = served(lab)
    document = Client(fake.url, timeout_s=10).add_item(GOOD_ID, drawing, placement="behind")
    assert only_request(fake, "POST", ITEMS_AT).json() == {"id": "item", "drawing": DRAWING_B64, "placement": "behind"}
    assert document["items"][-1]["id"] == "item"


@pytest.mark.parametrize("filename", [
    "!!!.png", "( ).png", "+++", "=.jpeg", "___.png", "-_-.png", "--__--.png", "- -.png", "_" * 50 + ".png", "!" * 45 + ".png",
    "\u00e9\u00e8\u00ea.png", "\u9f8d.png", "\uff48\uff41\uff54.png", "\u043c\u0435\u0447.png", "\u0663\u0664\u0665.png", "\u043c\u0435\u0447 (\u5263).png",
], ids=lambda value: None if len(value) > 30 else value)
def test_K11_a_file_name_with_nothing_usable_in_it_gives_item(lab, filename):
    """Not one letter or digit (A-Z, a-z, 0-9) in it: when every other
    character has been replaced and the '_' and '-' at the start dropped,
    nothing is left."""
    fake = served(lab)
    path = lab.sketch_file(filename, DRAWING)
    Client(fake.url, timeout_s=10).add_item(GOOD_ID, path)
    assert only_request(fake, "POST", ITEMS_AT).json()["id"] == "item"


def test_K11_a_given_item_id_wins_over_the_file_name(lab):
    fake = served(lab)
    path = lab.sketch_file("my sword.png", DRAWING)
    Client(fake.url, timeout_s=10).add_item(GOOD_ID, str(path), "custom-id")
    assert only_request(fake, "POST", ITEMS_AT).json()["id"] == "custom-id"


@pytest.mark.parametrize("filename", ["_nul.png", "-con.png", "(prn.png", "__COM1.png", "-_lpt9.jpeg"])
def test_K11_a_default_id_that_comes_out_as_a_device_name_does_no_harm(lab, filename):
    """By the rule the id would be 'nul', 'con', 'prn' ... - names Windows
    keeps for devices, which the server takes for no item (contracts/
    common.py).  What the client does then is not spelled out: it may refuse,
    it may send the id and pass the server's refusal on, or it may send
    another usable id - but nothing else may come out, and nothing unusable
    may be accepted."""
    fake = served(lab)
    path = lab.sketch_file(filename, DRAWING)
    before = fake.pieces[GOOD_ID].document()
    try:
        document = Client(fake.url, timeout_s=10).add_item(GOOD_ID, path)
    except ClientInputError:
        assert fake.connections == 0
    except ServerRefusedError as refused:
        assert refused.status == 400 and fake.pieces[GOOD_ID].document() == before
    else:
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", document["items"][-1]["id"])
    assert len(fake.requests) <= 1


def test_K11_the_new_document_is_handed_back_exactly_as_the_server_sent_it(lab):
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    piece.extra = {"future_field": {"nested": [1, 2.5, None, "text"]}, "warnings": ["items: 'hat' covers the face"]}
    client = Client(fake.url, timeout_s=10)
    for call in (lambda: client.add_item(GOOD_ID, DRAWING, "hat", x=0.25), lambda: client.change_item(GOOD_ID, "hat", flip=True),
                 lambda: client.remove_item(GOOD_ID, "hat")):
        document = call()
        assert document == json.loads(json.dumps(piece.document()))
        assert document["future_field"] == {"nested": [1, 2.5, None, "text"]}
        assert type(document) is dict and type(document["items"]) is list


def test_K11_the_example_from_the_contract(lab, kit):
    """The lines from the top of contracts/client.py, one after the other."""
    fake = lab.fake()
    sketches = lab.folder("pictures")
    (sketches / "dragon.png").write_bytes(PICTURE)
    (sketches / "sword.png").write_bytes(DRAWING)
    lab.mp.chdir(sketches)
    s2p = Client(fake.url)
    piece = s2p.build("dragon.png", "a green dragon with red wings")
    first = s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])
    plain = first["glb"].read_bytes()
    fake.forget()

    piece = s2p.add_item(piece["id"], "sword.png", "sword", placement="beside", x=0.85, y=0.45, scale=0.5)
    assert only_request(fake, "POST", f"/api/pieces/{piece['id']}/items").json() == {
        "id": "sword", "drawing": DRAWING_B64, "placement": "beside", "x": 0.85, "y": 0.45, "scale": 0.5,
    }
    assert (piece["status"], piece["revision"]) == ("done", 1)
    assert piece["items"] == [{**kit.ITEM_DEFAULTS, "id": "sword", "placement": "beside", "x": 0.85, "y": 0.45, "scale": 0.5}]
    second = s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])
    assert second.keys() == first.keys() and [path.name for path in second.values()] == [path.name for path in first.values()]
    assert second["glb"].read_bytes() != plain, "the same address has new content after a change: fetch or download it again"
    assert second["glb"].read_bytes() == fake.pieces[piece["id"]].files["glb"][1]

    piece = s2p.change_item(piece["id"], "sword", rotate_deg=30)
    assert piece["revision"] == 2 and piece["items"][0]["rotate_deg"] == 30 and piece["items"][0]["placement"] == "beside"
    piece = s2p.remove_item(piece["id"], "sword")
    assert piece["revision"] == 3 and piece["items"] == [] and piece["status"] == "done"
    assert s2p.get(piece["id"]) == piece


def test_K11_K3_a_slow_rebuild_within_the_limit_is_waited_for_and_one_beyond_it_is_not_sent_again(lab, kit):
    fake = served(lab, build_delay=0.6)
    document = Client(fake.url, timeout_s=20).add_item(GOOD_ID, DRAWING, "cape")
    assert document["revision"] == 2 and only_request(fake, "POST", ITEMS_AT)
    fake.forget()
    fake.build_delay = 30.0
    impatient = Client(fake.url, timeout_s=0.4)
    for name, call in ITEM_CALLS.items():
        fake.forget()
        with pytest.raises(ServerUnreachableError):
            kit.within(15, call, impatient, lab)
        assert len(fake.log()) == 1, f"{name}: a change that ran into the time limit must not be sent again ({fake.log()})"


def test_K11_K2_the_password_travels_with_the_three_requests(lab):
    fake = served(lab, PASSWORD)
    client = Client(fake.url, PASSWORD, timeout_s=10)
    client.add_item(GOOD_ID, DRAWING, "hat")
    client.change_item(GOOD_ID, "hat", x=0.25)
    client.remove_item(GOOD_ID, "hat")
    assert [request.method for request in fake.requests] == ["POST", "PATCH", "DELETE"]
    assert all(request.all_headers("Authorization") == [f"Bearer {PASSWORD}"] for request in fake.requests)
    without = Client(fake.url, timeout_s=10)
    for call in ITEM_CALLS.values():
        with pytest.raises(ServerRefusedError) as caught:
            call(without, lab)
        assert caught.value.status == 401


# --------------------------------------------------------------------------
# K12  refusals and failures
# --------------------------------------------------------------------------
REFUSALS = [
    (404, "NotFound", "There is no such piece."),
    (404, "NotFound", "The piece wears no such item."),
    (409, "ItemExists", "The piece already wears an item called sword."),
    (409, "TooManyItems", "A piece can wear at most 12 items."),
    (409, "Busy", "Another change of this piece is still running; try again."),
    (409, "NotReady", "The piece is not finished."),
    (409, "NotChangeable", "The server no longer has the drawings of this piece."),
    (422, "SketchInputError", "The picture of the item is not a readable picture."),
    (422, "SketchEmptyError", "Nothing was drawn in the picture."),
    (422, "ItemsInputError", "An item cannot be placed there."),
    (400, "BadRequest", "x: must be between -1 and 2."),
    (401, "Unauthorized", "The password is missing or wrong."),
    (413, "TooLarge", "The request is larger than the server accepts."),
    (500, "InternalError", "Something went wrong on the server while rebuilding."),
    (503, "Busy", "Too many requests are already waiting; try again later."),
]


@pytest.mark.parametrize("name", list(ITEM_CALLS))
def test_K12_a_refused_or_failed_change_raises_ServerRefusedError_saying_why_and_is_not_sent_again(lab, kit, name):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    before = fake.pieces[GOOD_ID].document()
    for status, kind, message in REFUSALS:
        fake.rules.clear()
        fake.forget()
        fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message), headers={"Retry-After": "1"} if status == 503 else None))
        with pytest.raises(ServerRefusedError) as caught:
            ITEM_CALLS[name](client, lab)
        error = caught.value
        assert (error.status, error.kind, error.message) == (status, kind, message), f"{name}: {status} {kind}"
        assert type(error.status) is int
        assert not isinstance(error, PieceFailedError), (
            f"{name}: {status} {kind} - a change that fails leaves the piece as it was; there is no failed piece to report"
        )
        assert fake.log() == [ITEM_REQUESTS[name]], f"{name}: after a {status} {kind} the request must not be sent again ({fake.log()})"
    assert fake.pieces[GOOD_ID].document() == before


def test_K12_the_servers_own_refusals_arrive_as_they_are(lab, kit):
    """Not forced answers this time: the stand-in server decides as a
    sketch2piece server would."""
    fake = served(lab)
    piece = fake.pieces[GOOD_ID]
    unfinished = fake.add_piece("slow", status="running", polls_left=10**6)
    client = Client(fake.url, timeout_s=10)

    def refused(call, status, kind):
        before = piece.document()
        with pytest.raises(ServerRefusedError) as caught:
            call()
        assert (caught.value.status, caught.value.kind) == (status, kind), repr(caught.value)
        assert not isinstance(caught.value, PieceFailedError)
        assert piece.document() == before, "after a refusal the piece on the server is exactly as it was"

    refused(lambda: client.add_item(OTHER_ID, DRAWING, "hat"), 404, "NotFound")
    refused(lambda: client.change_item(OTHER_ID, "sword", x=0.5), 404, "NotFound")
    refused(lambda: client.remove_item(OTHER_ID, "sword"), 404, "NotFound")
    refused(lambda: client.change_item(GOOD_ID, "helmet", x=0.5), 404, "NotFound")
    refused(lambda: client.remove_item(GOOD_ID, "helmet"), 404, "NotFound")
    refused(lambda: client.remove_item(GOOD_ID, "SWORD"), 404, "NotFound")
    refused(lambda: client.add_item(GOOD_ID, DRAWING, "sword"), 409, "ItemExists")
    refused(lambda: client.add_item(unfinished.id, DRAWING, "hat"), 409, "NotReady")
    for mode, status, kind in (("changing", 409, "Busy"), ("notchangeable", 409, "NotChangeable"), ("failed", 422, "SketchInputError"),
                               ("crashed", 500, "InternalError"), ("busy", 503, "Busy")):
        fake.item_mode = mode
        for call in (lambda: client.add_item(GOOD_ID, DRAWING, "hat"), lambda: client.change_item(GOOD_ID, "sword", drawing=DRAWING),
                     lambda: client.remove_item(GOOD_ID, "sword")):
            refused(call, status, kind)
    fake.item_mode = "done"
    for number in range(kit.MAX_ITEMS - 1):
        client.add_item(GOOD_ID, DRAWING, f"item{number}")
    assert len(piece.items) == kit.MAX_ITEMS
    refused(lambda: client.add_item(GOOD_ID, DRAWING, "onemore"), 409, "TooManyItems")
    assert client.remove_item(GOOD_ID, "sword")["revision"] == piece.revision, "what is allowed still works afterwards"


def test_K12_values_of_the_right_type_that_the_server_refuses_are_refused_one_way_or_the_other(lab):
    """A placement that does not exist, a number out of range: the client
    may refuse it itself or pass the server's refusal on."""
    fake = served(lab)
    before = fake.pieces[GOOD_ID].document()
    client = Client(fake.url, timeout_s=10)
    for settings in ({"placement": "sideways"}, {"placement": ""}, {"x": 5}, {"y": -1.5}, {"scale": 0}, {"scale": 4.5}, {"rotate_deg": 1000},
                     {"thickness": "fat"}, {"x": float("nan")}, {"scale": float("inf")}, {"rotate_deg": float("-inf")}):
        for call in (lambda: client.add_item(GOOD_ID, DRAWING, "hat", **settings), lambda: client.change_item(GOOD_ID, "sword", **settings)):
            with pytest.raises((ClientInputError, ServerRefusedError)) as caught:
                call()
                pytest.fail(f"{settings} was accepted")
            if isinstance(caught.value, ServerRefusedError):
                assert caught.value.status == 400
    assert fake.pieces[GOOD_ID].document() == before


BAD_ITEM_IDS = [
    "", " ", "-hat", "_hat", "my hat", "hat.png", "hat.", "../hat", "hat/..", "..", ".", "h" * 41, "h" * 64, "hat\n", "\thut",
    " hat", "hat ", "a/b", "a\\b", "a:b", "a*b", "hat?x=1", "hat#x", "%68at", "hat%00", "hat\x00", "sword/../sword", "sword/", "/sword",
    5, 1.5, True, b"hat", ["hat"], ("hat",), {"id": "hat"},
]


def test_K12_something_that_is_not_an_item_id_raises_ClientInputError_before_anything_is_sent(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for bad in BAD_ITEM_IDS + [None]:
        calls = [("change_item", lambda: client.change_item(GOOD_ID, bad, x=0.5)), ("remove_item", lambda: client.remove_item(GOOD_ID, bad))]
        if bad is not None:  # (for add_item, None means "name it after the drawing")
            calls.append(("add_item", lambda: client.add_item(GOOD_ID, DRAWING, bad)))
        for label, call in calls:
            with pytest.raises(ClientInputError):
                call()
                pytest.fail(f"{label}(item_id={bad!r}) was accepted")
    assert fake.connections == 0, f"a request was sent for something that is not an item id: {fake.log()}"


@pytest.mark.parametrize("item_id", ["h\u00e4t", "\uff48\uff41\uff54", "\u043c\u0435\u0447", "\u5263", "sw\u00f6rd"])
def test_K12_an_item_id_in_another_alphabet_is_refused_one_way_or_the_other(lab, item_id):
    """What counts as a 'letter' is not spelled out.  The server takes only
    A-Z, a-z: so the client refuses such an id itself, or the server's
    refusal comes back - nothing is changed, and nothing but the client's own
    errors comes out."""
    fake = served(lab)
    before = fake.pieces[GOOD_ID].document()
    client = Client(fake.url, timeout_s=10)
    for call in (lambda: client.add_item(GOOD_ID, DRAWING, item_id), lambda: client.change_item(GOOD_ID, item_id, x=0.5),
                 lambda: client.remove_item(GOOD_ID, item_id)):
        with pytest.raises(ClientError) as caught:
            call()
        if isinstance(caught.value, ServerRefusedError):
            assert caught.value.status in (400, 404)
    assert fake.pieces[GOOD_ID].document() == before


def test_K12_something_that_is_not_a_piece_id_raises_ClientInputError_before_anything_is_sent(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for bad in BAD_IDS:
        for label, call in (
            ("add_item", lambda: client.add_item(bad, DRAWING, "hat")),
            ("change_item", lambda: client.change_item(bad, "sword", x=0.5)),
            ("remove_item", lambda: client.remove_item(bad, "sword")),
        ):
            with pytest.raises(ClientInputError):
                call()
                pytest.fail(f"{label}(piece_id={bad!r}) was accepted")
    assert fake.connections == 0, f"a request was sent for something that is not a piece id: {fake.log()}"


WRONG_ITEM_ARGUMENTS = {
    "drawing is a number": lambda c, lab: c.add_item(GOOD_ID, 5, "hat"),
    "drawing is None": lambda c, lab: c.add_item(GOOD_ID, None, "hat"),
    "drawing is a list": lambda c, lab: c.add_item(GOOD_ID, [DRAWING], "hat"),
    "drawing is a dict": lambda c, lab: c.add_item(GOOD_ID, {"drawing": DRAWING}, "hat"),
    "drawing is an open file": lambda c, lab: c.add_item(GOOD_ID, io.BytesIO(DRAWING), "hat"),
    "drawing is empty bytes": lambda c, lab: c.add_item(GOOD_ID, b"", "hat"),
    "drawing is an empty bytearray": lambda c, lab: c.add_item(GOOD_ID, bytearray(), "hat"),
    "drawing file does not exist": lambda c, lab: c.add_item(GOOD_ID, str(lab.root / "nowhere" / "hat.png"), "hat"),
    "drawing path does not exist": lambda c, lab: c.add_item(GOOD_ID, lab.root / "missing.png"),
    "drawing path is a folder": lambda c, lab: c.add_item(GOOD_ID, lab.root, "hat"),
    "drawing file is empty": lambda c, lab: c.add_item(GOOD_ID, lab.sketch_file("empty.png", b""), "hat"),
    "drawing is an empty path": lambda c, lab: c.add_item(GOOD_ID, "", "hat"),
    "new drawing is a number": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=5),
    "new drawing is a list": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=[DRAWING]),
    "new drawing is empty bytes": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=b""),
    "new drawing does not exist": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=lab.root / "missing.png"),
    "new drawing file is empty": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=lab.sketch_file("empty.png", b"")),
    "new drawing is a folder": lambda c, lab: c.change_item(GOOD_ID, "sword", drawing=str(lab.root), x=0.5),
    "nothing to change": lambda c, lab: c.change_item(GOOD_ID, "sword"),
    "nothing to change, spelled out": lambda c, lab: c.change_item(
        GOOD_ID, "sword", drawing=None, placement=None, x=None, y=None, scale=None, rotate_deg=None, flip=None, thickness=None, hidden=None),
}
for _method, _first in (("add_item", (DRAWING, "hat")), ("change_item", ("sword",))):
    for _field, _values in {
        "placement": (5, b"beside", ["beside"], {"placement": "beside"}, True),
        "x": ("0.5", [0.5], {"x": 0.5}, b"1"),
        "y": ("top", (0.5,), b"0"),
        "scale": ("big", [1], {}),
        "rotate_deg": ("30", [30], b"30"),
        "flip": ("yes", "", [True], {}),
        "thickness": (5, ["thin"], b"thin", 1.5),
        "hidden": ("no", "", [False], ()),
    }.items():
        for _value in _values:
            WRONG_ITEM_ARGUMENTS[f"{_method}: {_field} is {_value!r}"] = (
                lambda c, lab, method=_method, first=_first, field=_field, value=_value: getattr(c, method)(GOOD_ID, *first, **{field: value})
            )


@pytest.mark.parametrize("label", list(WRONG_ITEM_ARGUMENTS))
def test_K12_a_wrong_argument_raises_ClientInputError_before_anything_is_sent(lab, label):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(ClientInputError):
        WRONG_ITEM_ARGUMENTS[label](client, lab)
    assert fake.connections == 0, f"{label}: a request was sent all the same ({fake.log()})"


def test_K12_one_wrong_setting_among_good_ones_stops_the_whole_request(lab):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    with pytest.raises(ClientInputError):
        client.add_item(GOOD_ID, DRAWING, "hat", placement="beside", x=0.5, y=0.5, scale=1, rotate_deg=0, flip=False, thickness="thin", hidden="no")
    with pytest.raises(ClientInputError):
        client.change_item(GOOD_ID, "sword", drawing=DRAWING, x="left", flip=True)
    with pytest.raises(ClientInputError):
        client.change_item(GOOD_ID, "sword", drawing=lab.root / "missing.png", flip=True)
    assert fake.connections == 0


@pytest.mark.parametrize("name", list(ITEM_CALLS))
def test_K12_K6_an_answer_to_a_change_that_is_no_piece_document_raises_ServerUnreachableError(lab, kit, name):
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    answers = [kit.Reply(200, json_body=body) for body in ({}, [], None, "done", 5, {"items": []}, {"id": GOOD_ID}, {"status": "done"}, {"error": None})]
    answers += [kit.Reply(200, body=b""), kit.Reply(200, body=b"<html>ok</html>", content_type="text/html"), kit.Reply(204), kit.Reply(close=True),
                kit.Reply(raw=b"\x00\x01 not a web answer \xff\r\n\r\n")]
    for reply in answers:
        fake.rules.clear()
        fake.forget()
        fake.on(None, None, reply)
        with pytest.raises(ServerUnreachableError):
            ITEM_CALLS[name](client, lab)
            pytest.fail(f"{name} accepted {reply.body[:40]!r} ({reply.status}) as the piece's new document")
        assert len(fake.log()) <= 1


# --------------------------------------------------------------------------
# K5 spelled out: the server's own words - minus the password
# --------------------------------------------------------------------------
ODD_WORDS = [("NotFound", ""), ("X", " "), ("0", "0"), ("Busy", "  padded  "), ("K" * 80, "m" * 2000), ("N\u00e9", "line one\nline two\ttab"),
             (" ", "\u00a0"), ("ItemExists", "null"), ("not a name at all!", "The piece already wears 'sword'.\r\n"), ("\u2602", "\u6b8b\u5ff5 \u2602")]


@pytest.mark.parametrize("name", list(CALLS))
def test_K5_every_method_carries_odd_and_empty_kinds_and_messages_exactly(lab, kit, name):
    """Not tidied up, not trimmed, not replaced by wording of the client's
    own - and that for every method, old and new."""
    fake = served(lab)
    client = Client(fake.url, timeout_s=10)
    for status in (409, 422):
        for kind, message in ODD_WORDS:
            fake.rules.clear()
            fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
            with pytest.raises(ServerRefusedError) as caught:
                CALLS[name](client, lab)
            assert (caught.value.status, caught.value.kind, caught.value.message) == (status, kind, message), f"{name}: {kind!r} / {message!r}"


def assert_blotted(got: str, sent: str, secret: str, what: str) -> None:
    """``got`` is ``sent`` with every occurrence of ``secret`` blotted out
    and everything else still there, in order."""
    assert secret not in got, f"{what}: the password shows"
    rest = sent.split(secret)
    assert got.startswith(rest[0]) and got.endswith(rest[-1]), f"{what}: what was around the password must stay ({got!r})"
    position = 0
    for part in rest:
        found = got.find(part, position)
        assert found >= 0, f"{what}: {part!r} was lost from {got!r}"
        position = found + len(part)


def shown(problem: BaseException, kit) -> str:
    """What a person gets to see of an error: its text, kind and message, and
    the texts of everything chained to it."""
    parts = [str(current) for current in kit.chain(problem)] + [repr(problem.args)]
    parts += [str(getattr(problem, "kind", "")), str(getattr(problem, "message", ""))]
    return "\n".join(parts)


ECHOES = [
    (401, "Unauthorized", "'Bearer {pw}' is not the password of this server."),
    (403, "Forbidden", "{pw}"),
    (400, "Bad{pw}", "the password is in the kind"),
    (409, "Busy", "start {pw} middle {pw}{pw} end"),
    (422, "SketchInputError", "  {pw}\n"),
    (500, "{pw}", "{pw}"),
]


@pytest.mark.parametrize("how", ["argument", "environment"])
@pytest.mark.parametrize("name", list(CALLS))
def test_K5_K2_the_password_is_blotted_out_of_kind_and_message_and_the_rest_stays(lab, kit, name, how):
    """A server that says the password back (in its error's kind or message)
    must not get it into the caller's error text, log or screen."""
    fake = served(lab, PASSWORD)
    if how == "environment":
        lab.mp.setenv(TOKEN_ENV_VAR, PASSWORD)
        client = Client(fake.url, timeout_s=10)
    else:
        client = Client(fake.url, PASSWORD, timeout_s=10)
    for status, kind, message in ECHOES:
        kind, message = kind.format(pw=PASSWORD), message.format(pw=PASSWORD)
        fake.rules.clear()
        fake.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
        with pytest.raises(ServerRefusedError) as caught:
            CALLS[name](client, lab)
        error = caught.value
        assert error.status == status
        assert PASSWORD not in shown(error, kit), f"{name}: the password shows in the error for {status}"
        assert_blotted(error.kind, kind, PASSWORD, f"{name}: kind of {status}")
        assert_blotted(error.message, message, PASSWORD, f"{name}: message of {status}")
    # ... while words that merely look like it, or hold a part of it, are the server's own and stay
    for kind, message in (("Unauthorized", PASSWORD[:-1]), ("Unauthorized", PASSWORD[1:] + " " + PASSWORD.upper()), ("NotFound", "")):
        fake.rules.clear()
        fake.on(None, None, kit.Reply(404, json_body=kit.error_body(kind, message)))
        with pytest.raises(ServerRefusedError) as caught:
            CALLS[name](client, lab)
        assert (caught.value.kind, caught.value.message) == (kind, message), f"{name}: only the password itself is blotted out"


def test_K5_K2_the_password_is_blotted_out_of_a_failed_pieces_error_too(lab, kit):
    fake = served(lab, PASSWORD)
    client = Client(fake.url, PASSWORD, timeout_s=10)
    kind, message = f"Sketch{PASSWORD}Error", f"Nothing was drawn ({PASSWORD}) in the picture."
    fake.failure = {"kind": kind, "message": message}
    fake.mode = "failed"
    failed = fake.add_piece("blank", status="failed")
    failed.error = dict(fake.failure)
    later = fake.add_piece("later", status="running", final="failed")
    later.error = dict(fake.failure)
    for label, call in (("build", lambda: client.build(PICTURE, "blank")), ("wait", lambda: client.wait(failed.id, timeout_s=5, poll_s=0.05)),
                        ("wait, later", lambda: client.wait(later.id, timeout_s=5, poll_s=0.05))):
        with pytest.raises(PieceFailedError) as caught:
            call()
        error = caught.value
        assert PASSWORD not in str(error) and PASSWORD not in repr(error.args), f"{label}: the password shows in the error"
        assert_blotted(error.kind, kind, PASSWORD, f"{label}: kind")
        assert_blotted(error.message, message, PASSWORD, f"{label}: message")
        assert error.piece["status"] == "failed" and error.piece["id"]


def test_K5_K2_without_a_password_nothing_is_blotted(lab, kit):
    fake = served(lab)
    lab.mp.delenv(TOKEN_ENV_VAR, raising=False)
    client = Client(fake.url, timeout_s=10)
    for name, call in CALLS.items():
        fake.rules.clear()
        fake.on(None, None, kit.Reply(409, json_body=kit.error_body("Busy", f"{PASSWORD} and [password] and *** and <hidden>")))
        with pytest.raises(ServerRefusedError) as caught:
            call(client, lab)
        assert caught.value.message == f"{PASSWORD} and [password] and *** and <hidden>", name
