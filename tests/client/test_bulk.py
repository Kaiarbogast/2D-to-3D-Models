"""Bulk tests for ``sketch2piece.client`` (black box, Faker).

Realistic volumes through the client: an evening of builds with descriptions
in many languages, several programs using the server at once, a long list of
pieces, a long run of mixed good and bad answers, big files in both
directions, and file names of every kind coming back from the server.  And
what a piece wears: an evening of putting items on, changing them and taking
them off, several programs doing so at once, and a long run of changes that
are answered in every way the contract names.

Every Faker is seeded, so every run uses the same data.  Everything happens
against the stand-in server of conftest.py on 127.0.0.1.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from faker import Faker

from sketch2piece.client import (
    Client,
    ClientError,
    ClientInputError,
    PieceFailedError,
    ServerRefusedError,
    ServerUnreachableError,
)

RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{n}" for n in range(1, 10)} | {f"LPT{n}" for n in range(1, 10)}
LOCALES = ["en_US", "de_DE", "fr_FR", "es_MX", "ru_RU", "ja_JP", "zh_CN", "el_GR", "he_IL", "th_TH", "pl_PL", "uk_UA", "fa_IR", "vi_VN"]
PASSWORD = "Bulk-cl1ent/pa55+word"


def fakers(seed: int) -> dict[str, Faker]:
    made = {}
    for offset, locale in enumerate(LOCALES):
        fake = Faker(locale)
        fake.seed_instance(seed * 1000 + offset)
        made[locale] = fake
    return made


def test_bulk_an_evening_of_builds_described_in_many_languages(lab, kit):
    server = lab.fake(PASSWORD)
    client = Client(server.url, PASSWORD, timeout_s=30)
    people = fakers(1)
    rng = random.Random(1)
    asked = []
    for index in range(28):
        fake = people[LOCALES[index % len(LOCALES)]]
        description = (fake.name() + ": " + " ".join(fake.sentences(nb=rng.randint(1, 4))))[:10_000]
        sketch = kit.PNG_SIGNATURE + kit.fake_bytes(f"evening/{index}", rng.randint(1, 20_000))
        given = {"name": f"player{index:03d}"}
        if index % 2:
            given["sprites"] = rng.choice([0, 4, 8, 16])
        if index % 3 == 0:
            given["formats"] = rng.sample(["glb", "stl", "ply", "obj"], rng.randint(0, 4))
        if index % 4 == 0:
            given["height_mm"] = rng.choice([5, 28, 40.5, 120, 500])
        if index % 5 == 0:
            given["recipe"] = {"version": 1, "subject": fake.word(), "note": fake.sentence()}
        if index % 6 == 0:
            given["use_model"] = False
        if index % 7 == 0:
            sketch_input = lab.sketch_file(f"sketch{index}.png", sketch)
        else:
            sketch_input = sketch
        document = client.build(sketch_input, description, **given)
        asked.append((description, sketch, given, document))

    posts = server.seen("POST", "/api/pieces")
    assert len(posts) == len(asked), "exactly one POST per build"
    assert len(server.requests) == len(asked), "a finished build needs no further request"
    for index, (request, (description, sketch, given, document)) in enumerate(zip(posts, asked)):
        assert request.fields is not None, f"#{index}: the request could not be read by the server"
        assert request.sketch == sketch, f"#{index}: the picture did not arrive byte for byte"
        assert request.fields["description"] == description, f"#{index}: the description did not arrive as typed"
        for key, value in given.items():
            assert request.fields[key] == value, f"#{index}: {key}"
        for key in ("recipe", "height_mm", "mesh_step", "sprites", "work_size", "formats"):
            assert (key in request.fields) == (key in given), f"#{index}: {key} was {'not ' if key in given else ''}sent"
        assert request.header("Authorization") == f"Bearer {PASSWORD}"
        assert document == server.pieces[document["id"]].document() and document["status"] == "done"
        assert document["name"] == given["name"]

    # the list, every model, a sample of folders and zips - then everything is removed again
    listing = client.pieces()
    assert [entry["id"] for entry in listing] == [document["id"] for *_, document in reversed(asked)]
    assert listing == [document for *_, document in reversed(asked)]
    for index, (_, _, given, document) in enumerate(asked):
        piece = server.pieces[document["id"]]
        assert client.fetch(document["id"], "glb") == piece.files["glb"][1]
        if index % 8 == 0:
            written = client.download(document["id"], lab.root / "assets" / given["name"])
            assert set(written) == set(piece.files)
            for key, path in written.items():
                assert path.read_bytes() == piece.files[key][1] and path.parent.name == given["name"]
            with zipfile.ZipFile(io.BytesIO(client.bundle(document["id"]))) as archive:
                assert sorted(archive.namelist()) == sorted(path.name for path in written.values())
    for _, _, _, document in asked:
        assert client.delete(document["id"]) is None
    assert client.pieces() == [] and server.pieces == {}
    assert client.health()["pieces"] == 0


def test_bulk_several_programs_using_the_server_at_once(lab, kit):
    server = lab.fake(PASSWORD)
    people = fakers(2)
    plans = []
    for worker in range(8):
        fake = people[LOCALES[worker]]
        plans.append([(f"w{worker}n{index}", fake.sentence(), kit.PNG_SIGNATURE + kit.fake_bytes(f"crowd/{worker}/{index}", 500 + 97 * index)) for index in range(5)])

    def one_program(plan):
        client = Client(server.url, PASSWORD, timeout_s=60)
        results = []
        for name, description, sketch in plan:
            document = client.build(sketch, description, name=name)
            results.append((document, client.fetch(document["id"], "glb"), client.get(document["id"])))
        return results

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(one_program, plans))

    posts = {request.fields["name"]: request for request in server.seen("POST", "/api/pieces")}
    assert len(posts) == 40 and len(server.pieces) == 40
    for plan, results in zip(plans, outcomes):
        for (name, description, sketch), (document, model, again) in zip(plan, results):
            assert document["name"] == name and document["status"] == "done" and again == document
            assert posts[name].sketch == sketch and posts[name].fields["description"] == description
            assert model == server.pieces[document["id"]].files["glb"][1], f"{name} was handed somebody else's model"


def test_bulk_a_long_list_of_pieces_comes_back_whole(lab):
    server = lab.fake()
    fake = Faker("en_US")
    fake.seed_instance(3)
    for index in range(1500):
        piece = server.add_piece(f"piece{index:04d}", status=("done", "done", "failed", "running", "queued")[index % 5], polls_left=10**9)
        piece.extra = {"warnings": [fake.sentence() for _ in range(index % 3)]}
    client = Client(server.url, timeout_s=60)
    listing = client.pieces()
    expected = [piece.document() for piece in reversed(list(server.pieces.values()))]
    assert len(listing) == 1500 and listing == json.loads(json.dumps(expected))
    assert client.health()["pieces"] == 1500
    for piece in list(server.pieces.values())[::150]:
        assert client.get(piece.id) == json.loads(json.dumps(piece.document()))


def test_bulk_a_long_run_of_good_and_bad_answers(lab, kit):
    server = lab.fake()
    done = server.add_piece("dragon")
    client = Client(server.url, timeout_s=10)
    people = fakers(4)
    rng = random.Random(4)
    outcomes = ["ok", "refused", "failed", "not_json", "hung_up", "bad_id", "unknown_key"]
    counts = dict.fromkeys(outcomes, 0)
    calls = {
        "get": lambda: client.get(done.id),
        "pieces": client.pieces,
        "health": client.health,
        "fetch": lambda: client.fetch(done.id, "glb"),
        "bundle": lambda: client.bundle(done.id),
        "wait": lambda: client.wait(done.id, timeout_s=5, poll_s=0.05),
    }
    for index in range(320):
        fake = people[LOCALES[index % len(LOCALES)]]
        outcome = rng.choice(outcomes)
        method = rng.choice(sorted(calls))
        counts[outcome] += 1
        server.rules.clear()
        if outcome == "ok":
            result = calls[method]()
            assert result is not None, f"#{index} {method}"
        elif outcome == "refused":
            status, kind, message = rng.choice([400, 401, 403, 404, 409, 429, 500, 503]), fake.word() or "Error", fake.sentence()
            server.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
            with pytest.raises(ServerRefusedError) as caught:
                calls[method]()
            assert (caught.value.status, caught.value.kind, caught.value.message) == (status, kind, message), f"#{index} {method}"
            assert not isinstance(caught.value, PieceFailedError)
        elif outcome == "failed":
            piece = server.add_piece(f"blank{index}", status="running", final="failed")
            piece.error = {"kind": "SketchEmptyError", "message": fake.sentence()}
            with pytest.raises(PieceFailedError) as caught:
                client.wait(piece.id, timeout_s=5, poll_s=0.05)
            assert caught.value.message == piece.error["message"] and caught.value.piece == piece.document(), f"#{index}"
            assert client.get(piece.id)["status"] == "failed", "asking for a failed piece's document is not an error"
        elif outcome == "not_json":
            body = rng.choice([fake.sentence().encode("utf-8"), f"<html><body>{fake.word()}</body></html>".encode("utf-8"), b"", fake.csv(num_rows=2).encode("utf-8")])
            server.on(None, None, kit.Reply(200, body=body, content_type=rng.choice(["application/json", "text/html", "text/plain"])))
            if method == "bundle":  # bytes are due here, not JSON: handed back as they came, or called unusable
                try:
                    assert client.bundle(done.id) == body
                except ServerUnreachableError:
                    pass
            else:
                with pytest.raises(ServerUnreachableError):
                    calls[method]()
        elif outcome == "hung_up":
            server.on(None, None, kit.Reply(close=True))
            with pytest.raises(ServerUnreachableError):
                calls[method]()
        elif outcome == "bad_id":
            requests = len(server.requests)
            with pytest.raises(ClientInputError):
                client.get(rng.choice([fake.word(), fake.uuid4(), fake.file_name(), "p" + fake.hexify("^" * 15), "P" + fake.hexify("^" * 16, upper=True)]))
            assert len(server.requests) == requests
        else:
            with pytest.raises(ClientInputError):
                client.fetch(done.id, fake.word() + "-" + str(index))
    assert min(counts.values()) >= 20, f"the run should hold plenty of every kind: {counts}"
    assert client.get(done.id)["status"] == "done", "after all that the client still works"


def test_bulk_big_files_in_both_directions(lab, kit):
    server = lab.fake()
    client = Client(server.url, timeout_s=120)
    rng = random.Random(5)
    sketch = rng.randbytes(5 * 1024 * 1024 + 3)
    document = client.build(sketch, "a very detailed sketch", name="big")
    (request,) = server.seen("POST", "/api/pieces")
    assert request.sketch == sketch, "a 5 MB picture did not arrive byte for byte"
    piece = server.pieces[document["id"]]
    model = rng.randbytes(12 * 1024 * 1024 + 1)
    piece.put("stl", "big.stl", model)
    assert client.fetch(document["id"], "stl") == model
    written = client.download(document["id"], lab.root / "big", keys=["stl"])
    assert written["stl"].stat().st_size == len(model) and written["stl"].read_bytes() == model
    assert client.bundle(document["id"]) == piece.zip_bytes()


def test_bulk_file_names_of_every_kind_stay_inside_the_folder(lab, kit):
    """The server names the files.  Ordinary names are saved under exactly
    that name; whatever else comes (other alphabets, blanks, odd signs) is
    saved inside the folder or refused - never written anywhere else."""
    server = lab.fake()
    piece = server.add_piece("dragon")
    usual = {address for address, _ in piece.files.values()}
    server.on("GET", None, lambda seen: kit.Reply(body=kit.EVIL) if "/files/" in seen.target and seen.target not in usual else None)
    client = Client(server.url, timeout_s=10)
    people = fakers(6)
    dest = lab.root / "inner" / "dest"
    before = kit.listing(lab.root)
    saved = refused = 0
    for index in range(216):
        fake = people[LOCALES[index % len(LOCALES)]]
        name = [
            fake.file_name(),
            fake.file_name(category="image"),
            fake.word() + "_" + str(index) + ".glb",
            fake.first_name() + " " + fake.last_name() + ".png",
            fake.file_path(depth=2, absolute=False),
            "..\\" + fake.file_name(),
            fake.file_name() + ":" + fake.word(),
            "..%2f..%2f" + fake.file_name(),
            "%2e%2e%5c%2e%2e%5c" + fake.file_name(),
        ][index % 9]
        if name.split(".")[0].upper() in RESERVED:
            continue  # a name Windows keeps for a device; what then happens is nobody's promise
        piece.files = {"odd": [f"/api/pieces/{piece.id}/files/{name}", kit.EVIL]}
        last = name.rsplit("/", 1)[-1]
        ordinary = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", name) is not None
        hostile = any(ch in last for ch in "\\:")
        try:
            written = client.download(piece.id, dest)
        except ClientError as problem:
            assert not ordinary, f"{name!r} is an ordinary file name, yet it was refused: {problem!r}"
            if hostile:
                assert isinstance(problem, ServerUnreachableError), f"{name!r}: {problem!r}"
            refused += 1
        else:
            assert not hostile, f"{name!r} is not a plain file name, yet it was saved as {written['odd']}"
            assert written["odd"].resolve().parent == dest.resolve() and written["odd"].read_bytes() == kit.EVIL
            if ordinary:
                assert written["odd"].name == name
            saved += 1
    after = kit.listing(lab.root)
    outside = {path for path in after if path not in before and not path.startswith("inner")}
    assert outside == set(), f"files were written outside the download folder: {sorted(outside)}"
    assert {path: data for path, data in after.items() if path in before} == before
    assert lab.canary.read_text(encoding="utf-8") == kit.CANARY
    assert saved >= 30 and refused >= 60, f"{saved} saved, {refused} refused"


def test_bulk_sketch_files_with_everyday_names(lab):
    server = lab.fake()
    client = Client(server.url, timeout_s=30)
    fake = Faker("en_US")
    fake.seed_instance(7)
    rng = random.Random(7)
    expected = []
    for index in range(18):
        stem = [
            fake.word(),
            fake.first_name() + " " + fake.last_name(),
            fake.word() + "-" + fake.word() + "_" + str(fake.random_int(1, 99)),
            fake.word() + " (" + str(index) + ")",
            fake.word() + ".v" + str(fake.random_int(1, 9)),
            fake.catch_phrase().replace("/", " "),
        ][index % 6][:48]
        stem = stem.rstrip(" .") or "sketch"
        path = lab.sketch_file(stem + rng.choice([".png", ".jpg", ".JPEG", ".webp"]), b"\x89PNG\r\n\x1a\n" + bytes([index]))
        document = client.build(path, fake.sentence())
        expected.append(re.sub(r"[^A-Za-z0-9_-]", "_", stem))
        assert document["name"] == expected[-1], f"{path.name!r} should give the name {expected[-1]!r}"
    assert [request.fields["name"] for request in server.seen("POST", "/api/pieces")] == expected


# ==========================================================================
# ==========================================================================
#   Contract revision 3: what a piece wears  (K11, K12, K5)
# ==========================================================================
# ==========================================================================
SETTING_CHOICES = {
    "placement": ["front", "beside", "behind", "painted", "erase"],
    "x": [0, 0.25, 0.5, 0.85, 1, -0.5, 2],
    "y": [0.0, 0.1, 0.45, 1.0, 1.5],
    "scale": [0.05, 0.5, 1, 1.25, 4],
    "rotate_deg": [-360, -90, 0, 30, 45.5, 180, 360],
    "flip": [True, False],
    "thickness": ["flat", "thin", "normal", "round"],
    "hidden": [True, False],
}
WRONG_SETTINGS = [("x", "left"), ("y", [0.5]), ("scale", "big"), ("rotate_deg", "30"), ("flip", "yes"), ("hidden", "no"), ("placement", 3), ("thickness", 2)]


def some_settings(rng: random.Random, least: int = 0, most: int = 4) -> dict:
    keys = rng.sample(sorted(SETTING_CHOICES), rng.randint(least, most))
    return {key: rng.choice(SETTING_CHOICES[key]) for key in keys}


def maybe_a_name_elsewhere(text: str) -> bool:
    """Not an item id by the letters A-Z, but one if 'letters and digits'
    were read to include other alphabets - which the contract does not
    spell out."""
    return 0 < len(text) <= 40 and not text.isascii() and text[0].isalnum() and all(ch.isalnum() or ch in "-_" for ch in text)


def default_item_id(stem: str) -> str:
    """The rule of contracts/client.py (revision 3.1): every character that
    is not a letter, digit, '-' or '_' replaced by '_', any '_' and '-' at
    the start dropped, cut to 40 characters; "item" when nothing usable is
    left."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem).lstrip("_-")[:40] or "item"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def as_json(document):
    return json.loads(json.dumps(document))


def same_request(request, method: str, path: str, body, password: str | None, what: str) -> None:
    assert (request.method, request.target) == (method, path), f"{what}: {request!r}"
    if body is None:
        assert request.body == b"", f"{what}: taking an item off needs no body"
    else:
        sent = request.json()
        assert sent == body, f"{what}: exactly what was given is sent"
        for key, value in body.items():
            assert isinstance(sent[key], bool) == isinstance(value, bool), f"{what}: {key}"
    if password is not None:
        assert request.all_headers("Authorization") == [f"Bearer {password}"], what


def test_bulk_an_evening_of_dressing_up_through_the_client(lab, kit):
    """Ten players, a few hundred changes of what their pieces wear, good
    ones and refused ones mixed.  After every single one the client's answer,
    the request it sent and the piece on the server are compared with a list
    kept by hand."""
    server = lab.fake(PASSWORD)
    client = Client(server.url, PASSWORD, timeout_s=30)
    people = fakers(8)
    english = people["en_US"]
    rng = random.Random(8)
    players = []
    for index in range(10):
        fake = people[LOCALES[index % len(LOCALES)]]
        document = client.build(kit.PNG_SIGNATURE + kit.fake_bytes(f"dress/{index}", 600), fake.sentence(), name=f"guest{index:02d}")
        players.append(SimpleNamespace(id=document["id"], items=[], drawings={}, revision=0, first=client.fetch(document["id"], "glb")))
    actions = ["add", "add", "add", "add file", "add file", "change", "change", "new drawing", "remove", "again", "unknown", "foreign", "bad setting"]
    counts = dict.fromkeys(actions, 0)
    posts_with_file_names = []
    odd_starts = []
    for step in range(280):
        player = players[rng.randrange(len(players))]
        fake = people[LOCALES[step % len(LOCALES)]]
        action = rng.choice(actions)
        worn = [item["id"] for item in player.items]
        if action in ("change", "new drawing", "remove", "again") and not worn:
            action = "add"
        if action in ("add", "add file") and len(worn) >= kit.MAX_ITEMS:
            action = "remove"
        counts[action] += 1
        what = f"step {step} ({action})"
        drawing = kit.PNG_SIGNATURE + kit.fake_bytes(f"item/{step}", rng.randint(1, 4000))
        items_at = f"/api/pieces/{player.id}/items"
        piece = server.pieces[player.id]
        server.forget()
        if action in ("add", "add file", "change", "new drawing", "remove"):
            if action == "add":
                item_id = f"{english.word()}-{step}"[:40]
                settings = some_settings(rng)
                document = client.add_item(player.id, drawing, item_id, **settings)
                expected = ("POST", items_at, {"id": item_id, "drawing": b64(drawing), **settings})
                player.items.append({"id": item_id, **kit.ITEM_DEFAULTS, **settings})
                player.drawings[item_id] = drawing
            elif action == "add file":
                # as people name their files: often longer than an id may be, with a start no id may have, or a word of their own language
                start = ["", "", "_", "-", "(new) ", "__draft--", fake.word() + " ", " "][step % 8]
                stem = f"{start}{step} {english.catch_phrase().replace('/', ' ')} ({english.color_name()})"
                item_id = default_item_id(stem)
                odd_starts.append(stem[: len(start) + 1])
                settings = some_settings(rng)
                path = lab.sketch_file(stem + rng.choice([".png", ".jpg", ".PNG", ".webp"]), drawing)
                document = client.add_item(player.id, path if step % 2 else str(path), **settings)
                posts_with_file_names.append(server.requests[0])
                expected = ("POST", items_at, {"id": item_id, "drawing": b64(drawing), **settings})
                player.items.append({"id": item_id, **kit.ITEM_DEFAULTS, **settings})
                player.drawings[item_id] = drawing
            elif action in ("change", "new drawing"):
                item_id = rng.choice(worn)
                settings = some_settings(rng, least=1 if action == "change" else 0, most=3)
                body = dict(settings)
                arguments = dict(settings)
                if action == "new drawing":
                    arguments["drawing"] = lab.sketch_file(f"again{step}.png", drawing) if step % 2 else drawing
                    body["drawing"] = b64(drawing)
                    player.drawings[item_id] = drawing
                document = client.change_item(player.id, item_id, **arguments)
                expected = ("PATCH", f"{items_at}/{item_id}", body)
                next(item for item in player.items if item["id"] == item_id).update(settings)
            else:
                item_id = rng.choice(worn)
                document = client.remove_item(player.id, item_id)
                expected = ("DELETE", f"{items_at}/{item_id}", None)
                player.items = [item for item in player.items if item["id"] != item_id]
                del player.drawings[item_id]
            player.revision += 1
            assert len(server.requests) == 1, f"{what}: exactly one request, saw {server.log()}"
            same_request(server.requests[0], *expected, PASSWORD, what)
            assert document == as_json(piece.document()), f"{what}: the document comes back as the server sent it"
            assert document["revision"] == player.revision and document["status"] == "done", what
        else:
            before = piece.document()
            if action == "again":
                with pytest.raises(ServerRefusedError) as caught:
                    client.add_item(player.id, drawing, rng.choice(worn), **some_settings(rng))
                assert (caught.value.status, caught.value.kind) == (409, "ItemExists"), what
                assert server.log() == [("POST", items_at)], f"{what}: a refused change is not sent again"
            elif action == "unknown":
                missing = f"{english.word()}-not-worn"
                with pytest.raises(ServerRefusedError) as caught:
                    if step % 2:
                        client.change_item(player.id, missing, **some_settings(rng, least=1))
                    else:
                        client.remove_item(player.id, missing)
                assert (caught.value.status, caught.value.kind) == (404, "NotFound"), what
                assert server.log() == [("PATCH" if step % 2 else "DELETE", f"{items_at}/{missing}")], what
            elif action == "foreign":
                # a name in the player's own language: a usable id only when it happens to be plain A-Z, 0-9, '-', '_'
                item_id = [fake.first_name(), fake.word(), fake.last_name() + " " + fake.first_name(), fake.city()][step % 4]
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", item_id) and item_id.upper() not in RESERVED and item_id not in worn:
                    if len(worn) >= kit.MAX_ITEMS:
                        continue
                    document = client.add_item(player.id, drawing, item_id)
                    player.items.append({"id": item_id, **kit.ITEM_DEFAULTS})
                    player.drawings[item_id] = drawing
                    player.revision += 1
                    same_request(server.requests[0], "POST", items_at, {"id": item_id, "drawing": b64(drawing)}, PASSWORD, what)
                    assert document["items"][-1]["id"] == item_id and len(server.requests) == 1, what
                elif not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", item_id) and not maybe_a_name_elsewhere(item_id):
                    with pytest.raises(ClientInputError):
                        client.add_item(player.id, drawing, item_id)
                    assert server.connections == 0, f"{what}: {item_id!r} is not an item id, yet a request was sent"
                else:
                    with pytest.raises(ClientError) as caught:
                        client.add_item(player.id, drawing, item_id)
                    assert isinstance(caught.value, (ClientInputError, ServerRefusedError)), f"{what}: {caught.value!r}"
                    assert len(server.requests) <= 1, what
            else:
                key, value = rng.choice(WRONG_SETTINGS)
                with pytest.raises(ClientInputError):
                    if step % 2 and worn:
                        client.change_item(player.id, rng.choice(worn), **{**some_settings(rng), key: value})
                    else:
                        client.add_item(player.id, drawing, f"new-{step}", **{**some_settings(rng), key: value})
                assert server.connections == 0, f"{what}: {key}={value!r} must stop the request before it is sent"
            if action != "foreign":
                assert piece.document() == before, f"{what}: a refused change leaves the piece as it was"
        assert as_json(piece.document())["items"] == as_json(player.items), f"{what}: the piece wears what the list says"
        assert piece.drawings == player.drawings and piece.revision == player.revision, what
        if step % 15 == 0 and player.revision:
            model = client.fetch(player.id, "glb")
            assert model == piece.files["glb"][1] and model != player.first, f"{what}: after a change the same address has new content"
    assert min(counts.values()) >= 8, f"the evening should hold plenty of every kind of step: {counts}"
    cut = [request.json()["id"] for request in posts_with_file_names if len(request.json()["id"]) == 40]
    assert len(cut) >= 5, "the evening should hold file names longer than an item id may be"
    assert len([start for start in odd_starts if not re.match(r"[A-Za-z0-9]", start)]) >= 8, "the evening should hold file names that start as no item id may"
    assert len([start for start in odd_starts if not start.isascii()]) >= 2, "the evening should hold file names in other alphabets"
    for request in posts_with_file_names:
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", request.json()["id"]), "whatever the file was called, the id that is sent is one the server takes"

    # one player wants everything: twelve items are worn, the thirteenth is refused
    collector = max(players, key=lambda player: len(player.items))
    piece = server.pieces[collector.id]
    while len(collector.items) < kit.MAX_ITEMS:
        item_id = f"more-{len(collector.items)}"
        client.add_item(collector.id, b"one more", item_id)
        collector.items.append({"id": item_id, **kit.ITEM_DEFAULTS})
    assert len(client.get(collector.id)["items"]) == kit.MAX_ITEMS
    before = piece.document()
    server.forget()
    with pytest.raises(ServerRefusedError) as caught:
        client.add_item(collector.id, b"one too many", "thirteenth")
    assert (caught.value.status, caught.value.kind) == (409, "TooManyItems") and server.log() == [("POST", f"/api/pieces/{collector.id}/items")]
    assert piece.document() == before

    # what the client says at the end is what the server has - then everything is removed again
    listing = {entry["id"]: entry for entry in client.pieces()}
    for player in players:
        document = client.get(player.id)
        assert document == as_json(server.pieces[player.id].document()) == listing[player.id]
        assert document["items"] == as_json(player.items)
        assert client.delete(player.id) is None
    assert client.pieces() == [] and server.pieces == {}


def test_bulk_several_programs_dressing_their_own_pieces_at_once(lab, kit):
    """Eight programs, each with its own client and its own piece, all at
    the same time: nobody's item, setting or drawing lands on another's
    piece, and every answer shows the caller's own piece as it then was."""
    server = lab.fake(PASSWORD)
    first = Client(server.url, PASSWORD, timeout_s=60)
    plans = []
    for worker in range(8):
        rng = random.Random(900 + worker)
        document = first.build(kit.PNG_SIGNATURE + kit.fake_bytes(f"crowd/{worker}", 300), name=f"w{worker}")
        steps, items, drawings = [], [], {}
        for index in range(18):
            drawing = kit.PNG_SIGNATURE + kit.fake_bytes(f"crowd/{worker}/{index}", 200 + 53 * index)
            if index < 6 or not items:
                item_id = f"w{worker}-item{index}"
                settings = some_settings(rng)
                steps.append(("add", item_id, drawing, settings))
                items.append({"id": item_id, **kit.ITEM_DEFAULTS, **settings})
                drawings[item_id] = drawing
            elif index % 3 == 0:
                item_id = rng.choice(items)["id"]
                steps.append(("remove", item_id, None, {}))
                items = [item for item in items if item["id"] != item_id]
                del drawings[item_id]
            elif index % 3 == 1:
                item_id, settings = rng.choice(items)["id"], some_settings(rng, least=1)
                steps.append(("change", item_id, None, settings))
                items = [{**item, **settings} if item["id"] == item_id else item for item in items]
            else:
                item_id, settings = rng.choice(items)["id"], some_settings(rng, most=2)
                steps.append(("change", item_id, drawing, settings))
                items = [{**item, **settings} if item["id"] == item_id else item for item in items]
                drawings[item_id] = drawing
            steps[-1] = steps[-1] + ([dict(item) for item in items],)
        plans.append((document["id"], steps, items, drawings))
    server.forget()

    def one_program(plan):
        pid, steps, _, _ = plan
        client = Client(server.url, PASSWORD, timeout_s=60)
        answers = []
        for action, item_id, drawing, settings, _ in steps:
            if action == "add":
                answers.append(client.add_item(pid, drawing, item_id, **settings))
            elif action == "remove":
                answers.append(client.remove_item(pid, item_id))
            elif drawing is None:
                answers.append(client.change_item(pid, item_id, **settings))
            else:
                answers.append(client.change_item(pid, item_id, drawing=drawing, **settings))
        return answers

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(one_program, plans))

    assert len(server.requests) == 8 * 18, "exactly one request per change"
    for (pid, steps, items, drawings), answers in zip(plans, outcomes):
        piece = server.pieces[pid]
        for number, ((action, item_id, drawing, settings, then), answer) in enumerate(zip(steps, answers), start=1):
            assert answer["id"] == pid and answer["revision"] == number and answer["status"] == "done", f"{pid}: answer {number} ({action} {item_id})"
            assert answer["items"] == as_json(then), f"{pid}: answer {number} shows somebody else's piece, or not what it wore at that moment"
        assert as_json(piece.document())["items"] == as_json(items) and piece.drawings == drawings and piece.revision == 18
        mine = [request for request in server.requests if request.target.startswith(f"/api/pieces/{pid}/items")]
        assert len(mine) == 18
        for request, (action, item_id, drawing, settings, _) in zip(mine, steps):
            body = dict(settings)
            if drawing is not None:
                body["drawing"] = b64(drawing)
            if action == "add":
                same_request(request, "POST", f"/api/pieces/{pid}/items", {"id": item_id, **body}, PASSWORD, f"{pid}: {action} {item_id}")
            elif action == "remove":
                same_request(request, "DELETE", f"/api/pieces/{pid}/items/{item_id}", None, PASSWORD, f"{pid}: {action} {item_id}")
            else:
                same_request(request, "PATCH", f"/api/pieces/{pid}/items/{item_id}", body, PASSWORD, f"{pid}: {action} {item_id}")


def test_bulk_a_long_run_of_good_and_refused_item_requests(lab, kit):
    """Whatever the server answers to a change - done, refused in every way
    the contract names, in words of many languages, saying the password
    back, no answer at all - the right error comes out, the request is sent
    once, and the next call works again."""
    server = lab.fake(PASSWORD)
    piece = server.add_piece("dragon")
    piece.wear("sword")
    client = Client(server.url, PASSWORD, timeout_s=10)
    people = fakers(9)
    rng = random.Random(9)
    items_at = f"/api/pieces/{piece.id}/items"
    modes = {"failed": (422, "SketchInputError"), "crashed": (500, "InternalError"), "busy": (503, "Busy"), "changing": (409, "Busy"), "notchangeable": (409, "NotChangeable")}
    outcomes = ["ok", "refused", "mode", "echo", "not_json", "hung_up", "bad_piece_id", "bad_item_id", "bad_drawing", "not_ready"]
    counts = dict.fromkeys(outcomes, 0)

    def as_at_the_start() -> None:
        server.rules.clear()
        server.item_mode = "done"
        piece.status = "done"
        if "sword" not in [item["id"] for item in piece.items]:
            piece.wear("sword")
        for item in list(piece.items):
            if item["id"] != "sword":
                piece.items.remove(item)
                piece.drawings.pop(item["id"], None)

    for index in range(360):
        fake = people[LOCALES[index % len(LOCALES)]]
        outcome = rng.choice(outcomes)
        method = rng.choice(["add_item", "change_item", "remove_item"])
        counts[outcome] += 1
        what = f"#{index} {outcome} {method}"
        as_at_the_start()
        drawing = kit.PNG_SIGNATURE + kit.fake_bytes(f"run/{index}", 300)
        calls = {
            "add_item": lambda pid=piece.id, item="hat": client.add_item(pid, drawing, item, x=0.5),
            "change_item": lambda pid=piece.id, item="sword": client.change_item(pid, item, rotate_deg=index % 360),
            "remove_item": lambda pid=piece.id, item="sword": client.remove_item(pid, item),
        }
        request = {"add_item": ("POST", items_at), "change_item": ("PATCH", items_at + "/sword"), "remove_item": ("DELETE", items_at + "/sword")}[method]
        before = piece.document()
        server.forget()
        if outcome == "ok":
            document = calls[method]()
            assert document == as_json(piece.document()) and document["revision"] == before["revision"] + 1, what
            assert server.log() == [request], what
            before = piece.document()
        elif outcome == "refused":
            status = rng.choice([400, 401, 403, 404, 409, 413, 422, 429, 500, 503])
            kind, message = fake.word() or "Error", rng.choice([fake.sentence(), "", " " + fake.name() + " ", fake.paragraph()])
            server.on(None, None, kit.Reply(status, json_body=kit.error_body(kind, message)))
            with pytest.raises(ServerRefusedError) as caught:
                calls[method]()
            assert (caught.value.status, caught.value.kind, caught.value.message) == (status, kind, message), what
            assert not isinstance(caught.value, PieceFailedError), what
            assert server.log() == [request], f"{what}: a refused change is not sent again"
        elif outcome == "mode":
            server.item_mode = rng.choice(sorted(modes))
            server.item_failure = {"kind": rng.choice(["SketchInputError", "SketchEmptyError", "RecipeError"]), "message": fake.sentence()}
            with pytest.raises(ServerRefusedError) as caught:
                calls[method]()
            status, kind = modes[server.item_mode]
            if server.item_mode == "failed":
                kind = server.item_failure["kind"]
                assert caught.value.message == server.item_failure["message"], what
            assert (caught.value.status, caught.value.kind) == (status, kind), what
            assert not isinstance(caught.value, PieceFailedError), f"{what}: the piece itself did not fail - the change was refused"
            assert server.log() == [request], f"{what}: a refused change is not sent again"
        elif outcome == "echo":
            around = (fake.sentence(), fake.sentence())
            kind, message = rng.choice(["Unauthorized", f"Bad{PASSWORD}", fake.word() or "Error"]), f"{around[0]} {PASSWORD} {around[1]}{PASSWORD}"
            server.on(None, None, kit.Reply(rng.choice([401, 403, 409, 500]), json_body=kit.error_body(kind, message)))
            with pytest.raises(ServerRefusedError) as caught:
                calls[method]()
            error = caught.value
            assert PASSWORD not in str(error) and PASSWORD not in error.kind and PASSWORD not in error.message, f"{what}: the password shows"
            assert error.message.startswith(around[0] + " ") and around[1] in error.message, f"{what}: the rest of the message stays ({error.message!r})"
            assert error.kind == kind or PASSWORD in kind, f"{what}: a kind without the password in it is passed on as it is"
            assert server.log() == [request], what
        elif outcome == "not_json":
            body = rng.choice([fake.sentence().encode("utf-8"), f"<html><body>{fake.word()}</body></html>".encode("utf-8"), b"", fake.csv(num_rows=2).encode("utf-8"),
                               json.dumps({"detail": fake.sentence()}).encode("utf-8"), json.dumps([fake.word()]).encode("utf-8")])
            server.on(None, None, kit.Reply(200, body=body, content_type=rng.choice(["application/json", "text/html", "text/plain"])))
            with pytest.raises(ServerUnreachableError):
                calls[method]()
            assert server.log() == [request], f"{what}: the change is not sent again"
        elif outcome == "hung_up":
            server.on(None, None, kit.Reply(close=True))
            with pytest.raises(ServerUnreachableError):
                calls[method]()
            assert len(server.log()) <= 1, f"{what}: one request per call - a change that may have arrived is not sent again ({server.log()})"
        elif outcome == "bad_piece_id":
            bad = rng.choice([fake.word(), fake.uuid4(), fake.file_name(), "p" + fake.hexify("^" * 15), "P" + fake.hexify("^" * 16, upper=True), piece.id + "/items"])
            with pytest.raises(ClientInputError):
                calls[method](pid=bad)
            assert server.connections == 0, f"{what}: {bad!r} is not a piece id, yet a request was sent"
        elif outcome == "bad_item_id":
            bad = rng.choice([fake.file_name(), fake.name(), fake.word() + "/" + fake.word(), "../" + fake.word(), fake.word() * 9, "", " ", fake.sentence(), fake.email(),
                              fake.word() + "\n"])
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", bad):
                continue  # (a name that happens to be a usable id is no bad id)
            with pytest.raises(ClientError) as caught:
                calls[method](item=bad)
            if maybe_a_name_elsewhere(bad):
                assert isinstance(caught.value, (ClientInputError, ServerRefusedError)), f"{what}: {caught.value!r}"
            else:
                assert isinstance(caught.value, ClientInputError), f"{what}: {bad!r} is not an item id ({caught.value!r})"
                assert server.connections == 0, f"{what}: {bad!r} is not an item id, yet a request was sent"
        elif outcome == "bad_drawing":
            bad = rng.choice([b"", bytearray(), lab.root / f"no-such-{fake.uuid4()}.png", str(lab.root / "nowhere" / f"{index}.png"), lab.root, str(lab.root),
                              lab.sketch_file(f"empty{index}.png", b""), 5, None, [drawing]])
            with pytest.raises(ClientInputError):
                if method == "change_item":
                    client.change_item(piece.id, "sword", drawing=bad)
                else:
                    client.add_item(piece.id, bad, "hat", x=0.5)
            assert server.connections == 0, f"{what}: {bad!r} is no picture to send, yet a request was sent"
        else:
            piece.status = rng.choice(["queued", "running", "failed"])
            before = piece.document()
            with pytest.raises(ServerRefusedError) as caught:
                calls[method]()
            assert (caught.value.status, caught.value.kind) == (409, "NotReady"), what
            assert not isinstance(caught.value, PieceFailedError), f"{what}: asked to change a piece, not to wait for it"
            assert server.log() == [request], what
        assert piece.document() == before, f"{what}: the piece is as it was"
        assert all(request.all_headers("Authorization") == [f"Bearer {PASSWORD}"] for request in server.requests), f"{what}: the password travels with every request"
    assert min(counts.values()) >= 20, f"the run should hold plenty of every kind: {counts}"
    as_at_the_start()
    document = client.change_item(piece.id, "sword", hidden=True)
    assert document["items"][0]["hidden"] is True, "after all that the client still works"
