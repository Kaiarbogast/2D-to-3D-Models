"""Bulk tests for ``sketch2piece.client`` (black box, Faker).

Realistic volumes through the client: an evening of builds with descriptions
in many languages, several programs using the server at once, a long list of
pieces, a long run of mixed good and bad answers, big files in both
directions, and file names of every kind coming back from the server.

Every Faker is seeded, so every run uses the same data.  Everything happens
against the stand-in server of conftest.py on 127.0.0.1.
"""

from __future__ import annotations

import io
import json
import random
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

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
