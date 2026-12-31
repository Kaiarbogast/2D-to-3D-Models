"""Bulk tests for ``sketch2piece.server`` (black box, Faker).

Realistic volumes: an evening's worth of pieces described in many languages,
many callers at once, a mixed crowd of good and bad requests, a data folder
left behind by an earlier run with a lot in it, long lists of made-up file
paths.  The pipeline is played by the stand-in from conftest.py, so nothing
here draws or computes anything; what is tested is the server's bookkeeping.

Every Faker is seeded, so every run sends the same data.  The request body is
sent in both spellings of JSON the server has to accept: non-ASCII text as
``\\uXXXX`` escapes and as plain UTF-8.
"""

from __future__ import annotations

import io
import json
import random
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from faker import Faker

from contracts.common import is_safe_name
from contracts.export import ExportFormat
from contracts.pipeline import RecipeOrigin
from contracts.recipe import BackMode, BaseShape, Recipe, Style, Thickness
from contracts.server import (
    PIECE_DOCUMENT_FILE,
    ErrorDocument,
    HealthDocument,
    PieceDocument,
    PieceError,
    PieceList,
    PieceStatus,
)
from contracts.shape import ShapeStats
from contracts.sketch import SketchEmptyError
from sketch2piece.server import make_server  # noqa: F401 - the module under test must be importable

LOCALES = ["en_US", "de_DE", "fr_FR", "es_MX", "ru_RU", "ja_JP", "zh_CN", "el_GR", "he_IL", "th_TH", "pl_PL", "uk_UA", "fa_IR", "vi_VN"]
PASSWORD = "Bulk-pa55word/for+the=party"


def fakers(seed: int) -> dict[str, Faker]:
    """One seeded Faker per language."""
    made = {}
    for offset, locale in enumerate(LOCALES):
        fake = Faker(locale)
        fake.seed_instance(seed * 1000 + offset)
        made[locale] = fake
    return made


def as_model(document: dict) -> PieceDocument:
    return PieceDocument.model_validate(document)


def post_utf8(srv, payload: dict):
    """The same request, with non-ASCII text sent as plain UTF-8 and the
    character set named in the Content-Type."""
    return srv.call(
        "POST",
        "/api/pieces",
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )


# ==========================================================================
# an evening of pieces, in many languages
# ==========================================================================
def test_bulk_an_evening_of_pieces_described_in_many_languages(lab, kit):
    srv = lab.serve(lab.builder(light=True), max_pieces=1000)
    people = fakers(1)
    rng = random.Random(1)
    asked = []
    for index in range(42):
        locale = LOCALES[index % len(LOCALES)]
        fake = people[locale]
        description = (fake.name() + ": " + " ".join(fake.sentences(nb=rng.randint(1, 4))))[:10_000]
        sketch = kit.PNG_SIGNATURE + kit.fake_bytes(f"evening/{index}", rng.randint(1, 5000))
        fields = {"name": f"player{index:03d}", "description": description}
        if index % 7:
            fields["formats"] = ["glb"]  # what a game asks for; every seventh takes the default set
        if index % 3 == 0:
            fields["recipe"] = Recipe(
                subject=fake.word()[:80],
                style=rng.choice(list(Style)),
                thickness=rng.choice(list(Thickness)),
                base=rng.choice(list(BaseShape)),
                back=rng.choice(list(BackMode)),
            ).model_dump(mode="json")
        if index % 4 == 0:
            fields["height_mm"] = rng.choice([5, 28, 40.5, 120, 500])
        if index % 2:
            answer = post_utf8(srv, {"sketch": kit.b64(sketch), **fields})
        else:
            answer = srv.post(fields, sketch=sketch)
        assert answer.status == 201, f"{locale} #{index}: {answer!r}"
        asked.append((fields, sketch, answer.json()))

    assert srv.build.count == len(asked), "every request is built exactly once"
    ids = [document["id"] for _, _, document in asked]
    assert len(set(ids)) == len(ids), "every piece gets an id of its own"
    for index, (fields, sketch, document) in enumerate(asked):
        seen = srv.build.for_name(fields["name"])
        assert seen.sketch_bytes == sketch, f"#{index}: the sketch did not arrive byte for byte"
        assert seen.request.description == fields["description"], f"#{index}: the description did not arrive as typed"
        model = as_model(document)
        assert model.status is PieceStatus.DONE and model.name == fields["name"]
        if "recipe" in fields:
            assert Recipe.model_validate_json(seen.recipe_text) == Recipe.model_validate(fields["recipe"])
            assert model.recipe == Recipe.model_validate(fields["recipe"]) and model.recipe_origin is RecipeOrigin.FILE
        else:
            assert seen.request.recipe_file is None
            assert model.recipe == seen.report.recipe, "text must survive the trip in every language"
        if "height_mm" in fields:
            assert seen.request.height_mm == fields["height_mm"]
        assert not seen.sketch_path.exists(), f"#{index}: the uploaded sketch is still on the server"

    # the list: everything, newest first, each document as it was first given
    listing = srv.get("/api/pieces").json()
    PieceList.model_validate(listing)
    assert [document["id"] for document in listing["pieces"]] == ids[::-1]
    for listed, (_, _, document) in zip(listing["pieces"], reversed(asked)):
        assert as_model(listed) == as_model(document)
    health = HealthDocument.model_validate(srv.health())
    assert (health.pieces, health.queued, health.running) == (len(asked), 0, 0)

    # a sample of the files, byte for byte, and one zip per language
    for index in range(0, len(asked), 5):
        fields, _, document = asked[index]
        written = srv.build.for_name(fields["name"]).written
        for key in ("glb", "prompt", "recipe"):
            answer = srv.get(document["files"][key])
            filename = document["files"][key].rsplit("/", 1)[1]
            assert answer.status == 200 and answer.body == written[filename], f"#{index} {key}"
        assert ("Describe this piece: " + fields["description"]).encode("utf-8") == written["prompt.txt"]
    for index in range(len(LOCALES)):
        fields, _, document = asked[index]
        written = srv.build.for_name(fields["name"]).written
        answer = srv.get(document["bundle"])
        assert answer.status == 200, repr(answer)
        with zipfile.ZipFile(io.BytesIO(answer.body)) as bundle:
            listed = {address.rsplit("/", 1)[1] for address in document["files"].values()}
            assert sorted(bundle.namelist()) == sorted(listed)
            for filename in listed:
                assert bundle.read(filename) == written[filename]

    # and everything can be removed again
    for pid in ids:
        assert srv.delete(f"/api/pieces/{pid}").status == 204
    assert srv.listing() == [] and srv.health()["pieces"] == 0
    assert srv.piece_dirs() == set(), "removed pieces must leave no folder behind"
    assert srv.get(f"/api/pieces/{ids[0]}").status == 404


# ==========================================================================
# many callers at once
# ==========================================================================
def test_bulk_many_callers_at_once_each_get_their_own_piece(lab, kit):
    build = lab.builder(delay=0.005, light=True)
    srv = lab.serve(build, workers=4, max_queue=1000, max_pieces=1000)
    people = fakers(2)
    plans = []
    for index in range(96):
        fake = people[LOCALES[index % len(LOCALES)]]
        plans.append((f"caller{index:03d}", fake.sentence(), kit.PNG_SIGNATURE + kit.fake_bytes(f"crowd/{index}", 200 + 37 * index)))

    def one(plan):
        name, description, sketch = plan
        answer = srv.post({"name": name, "description": description, "formats": ["glb"]}, sketch=sketch, timeout=60.0)
        assert answer.status == 201, f"{name}: {answer!r}"
        document = answer.json()
        model = srv.get(document["files"]["glb"], timeout=60.0)
        return name, document, model

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(one, plans))

    assert build.count == len(plans)
    assert build.max_active <= 4, f"workers is 4, but {build.max_active} builds ran at the same time"
    assert len({document["id"] for _, document, _ in results}) == len(plans)
    for (name, description, sketch), (_, document, model) in zip(plans, results):
        seen = build.for_name(name)
        assert document["name"] == name and document["status"] == "done"
        assert seen.sketch_bytes == sketch, f"{name} was built from somebody else's sketch"
        assert seen.request.description == description
        assert Path(seen.request.out_dir).name == document["id"], f"{name} was told about somebody else's piece"
        assert model.status == 200 and model.body == seen.written[f"{name}.glb"], f"{name} was handed somebody else's model"
    health = srv.health()
    assert (health["pieces"], health["queued"], health["running"]) == (len(plans), 0, 0)
    assert srv.piece_dirs() == {document["id"] for _, document, _ in results}
    assert len(srv.listing()) == len(plans)


def test_bulk_a_full_queue_turns_away_exactly_the_overflow(lab):
    gate = lab.gate()
    build = lab.builder(gate=gate, light=True)
    srv = lab.serve(build, workers=2, max_queue=10, max_pieces=1000)
    accepted, refused = [], 0
    for index in range(45):
        answer = srv.post({"name": f"line{index:02d}", "wait": False})
        if index < 2:
            assert answer.status == 202, repr(answer)
            build.wait_started()  # a worker has taken it: it is being built, not waiting
        if answer.status == 202:
            accepted.append(answer.json()["id"])
            continue
        assert answer.status == 503, f"request {index}: {answer!r}"
        assert answer.header("Retry-After"), "503 must come with a Retry-After header"
        ErrorDocument.model_validate(answer.json())
        refused += 1
    assert (len(accepted), refused) == (12, 33), "two are being built, ten may wait, everyone else is turned away"
    health = srv.health()
    assert (health["running"], health["queued"], health["pieces"]) == (2, 10, 12)
    assert srv.piece_dirs() <= set(accepted), "a request that was turned away must not get a folder"
    assert build.count == 2
    for pid in accepted:
        assert srv.delete(f"/api/pieces/{pid}").status == 409, "a piece that is waiting or being built cannot be removed"

    gate.set()
    for pid in accepted:
        assert srv.wait_for(pid)["status"] == "done"
    assert build.count == 12 and build.max_active <= 2
    assert sorted(build.names()) == [f"line{index:02d}" for index in range(12)], "exactly the first twelve are built"
    assert srv.piece_dirs() == set(accepted)
    assert srv.make(name="afterwards")["status"] == "done", "once the queue has emptied, requests are welcome again"


# ==========================================================================
# good and bad requests, mixed
# ==========================================================================
def test_bulk_a_mixed_crowd_of_good_and_bad_requests(lab, kit):
    def error(request):
        return SketchEmptyError("Nothing was drawn on this sketch.") if request.name.startswith("blank") else None

    build = lab.builder(error=error, light=True)
    srv = lab.serve(build, token=PASSWORD, max_pieces=1000)
    fake = Faker("en_US")
    fake.seed_instance(3)
    rng = random.Random(3)
    kinds = ["good", "blank", "unknown_field", "bad_name", "bad_height", "not_json", "wrong_type", "no_password", "wrong_password", "unknown_piece"]
    made, failed, order = [], [], []
    counts = dict.fromkeys(kinds, 0)
    for index in range(200):
        kind = rng.choice(kinds)
        counts[kind] += 1
        calls, folders = build.count, srv.piece_dirs()
        sketch = kit.PNG_SIGNATURE + kit.fake_bytes(f"mixed/{index}", 64)
        fields = {"name": f"mixed{index:03d}", "description": fake.sentence(), "formats": ["glb"]}
        if kind == "good":
            answer = srv.post(fields, sketch=sketch)
            assert answer.status == 201, f"#{index}: {answer!r}"
            made.append(answer.json()["id"])
            order.append(made[-1])
            continue
        if kind == "blank":
            answer = srv.post({**fields, "name": f"blank{index:03d}"}, sketch=sketch)
            assert answer.status == 422, f"#{index}: {answer!r}"
            document = as_model(answer.json())
            assert document.status is PieceStatus.FAILED and document.error.kind == "SketchEmptyError"
            assert document.error.message == "Nothing was drawn on this sketch."
            failed.append(document.id)
            order.append(document.id)
            continue
        if kind == "unknown_field":
            extra = "x_" + fake.word()
            answer = srv.post({**fields, extra: fake.word()}, sketch=sketch)
            assert answer.status == 400 and extra in answer.json()["error"]["message"], f"#{index} {extra}: {answer!r}"
        elif kind == "bad_name":
            name = rng.choice([fake.file_name(), fake.file_path(depth=2), fake.name(), "../" + fake.word(), fake.email(), ""])
            assert not is_safe_name(name)
            answer = srv.post({**fields, "name": name}, sketch=sketch)
            assert answer.status == 400 and "name" in answer.json()["error"]["message"], f"#{index} {name!r}: {answer!r}"
        elif kind == "bad_height":
            height = rng.choice([0, 4.99, 500.5, -40, 10_000, fake.word()])
            answer = srv.post({**fields, "height_mm": height}, sketch=sketch)
            assert answer.status == 400 and "height_mm" in answer.json()["error"]["message"], f"#{index} {height!r}: {answer!r}"
        elif kind == "not_json":
            text = rng.choice([fake.sentence(), fake.csv(data_columns=("{{name}}", "{{word}}"), num_rows=3), "name=" + fake.word(), "<piece/>"])
            answer = srv.call("POST", "/api/pieces", body=text.encode("utf-8"), headers={"Content-Type": "application/json"})
            assert answer.status == 400, f"#{index} {text[:40]!r}: {answer!r}"
        elif kind == "wrong_type":
            content_type = rng.choice(["text/plain", "text/csv", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "image/png", "application/xml"])
            answer = srv.call("POST", "/api/pieces", body=json.dumps({"sketch": kit.b64(sketch), **fields}).encode(), headers={"Content-Type": content_type})
            assert answer.status == 415, f"#{index} {content_type}: {answer!r}"
        elif kind == "no_password":
            answer = srv.post(fields, sketch=sketch, auth=None)
            assert answer.status == 401 and answer.header("WWW-Authenticate", "").startswith("Bearer"), f"#{index}: {answer!r}"
        elif kind == "wrong_password":
            answer = srv.post(fields, sketch=sketch, auth="Bearer " + fake.password(length=rng.randint(8, 40), special_chars=False))
            assert answer.status == 401, f"#{index}: {answer!r}"
        else:
            pid = "p" + fake.hexify("^" * 16)
            assert pid not in made and pid not in failed
            answer = srv.get(f"/api/pieces/{pid}")
            assert answer.status == 404, f"#{index}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
        assert build.count == calls, f"#{index} ({kind}) was refused, yet something was built"
        assert srv.piece_dirs() == folders, f"#{index} ({kind}) was refused, yet a folder appeared"

    assert min(counts.values()) >= 10, f"the mix should hold plenty of every kind: {counts}"
    assert build.count == len(made) + len(failed)
    listing = srv.listing()
    assert [document["id"] for document in listing] == order[::-1], "the list holds every piece that was taken on, newest first"
    assert {document["id"] for document in listing if document["status"] == "failed"} == set(failed)
    assert set(made) <= srv.piece_dirs() <= set(made) | set(failed)
    assert srv.health()["pieces"] == len(made) + len(failed)


# ==========================================================================
# tidying up under volume
# ==========================================================================
def test_bulk_tidying_up_keeps_exactly_the_newest(lab):
    def error(request):
        return SketchEmptyError("Nothing was drawn.") if request.name.startswith("blank") else None

    keep = 12
    srv = lab.serve(lab.builder(error=error, light=True), max_pieces=keep)
    ids, done = [], set()
    for index in range(60):
        blank = index % 7 == 3
        answer = srv.post({"name": f"{'blank' if blank else 'kept'}{index:03d}", "formats": ["glb"]})
        assert answer.status == (422 if blank else 201), f"#{index}: {answer!r}"
        ids.append(answer.json()["id"])
        if not blank:
            done.add(ids[-1])
        if index % 10 == 9:
            assert [document["id"] for document in srv.listing()] == ids[::-1][:keep], f"after {index + 1} pieces"
            assert srv.health()["pieces"] == min(keep, index + 1)
    newest = ids[-keep:]
    assert [document["id"] for document in srv.listing()] == newest[::-1]
    dirs = srv.piece_dirs()
    assert dirs <= set(newest), f"{len(dirs - set(newest))} folders of removed pieces are still there"
    assert (done & set(newest)) <= dirs, "a kept piece lost its folder"
    for pid in ids[:-keep][::9]:
        assert srv.get(f"/api/pieces/{pid}").status == 404, "a removed piece is forgotten"
        assert srv.get(f"/api/pieces/{pid}/bundle.zip").status == 404
        assert srv.get(f"/api/pieces/{pid}/files/kept000.glb").status == 404
    for pid in newest:
        document = srv.doc(pid)
        if document["status"] == "done":
            assert srv.get(document["files"]["glb"]).status == 200


# ==========================================================================
# a data folder left by an earlier run, with a lot in it
# ==========================================================================
def plant(data: Path, pid: str, name: str, created: str, status: str, content: bytes) -> dict:
    """Write one piece folder the way an earlier run would have left it."""
    folder = data / pid
    folder.mkdir(parents=True)
    if status == "done":
        (folder / f"{name}.glb").write_bytes(content)
        document = PieceDocument(
            id=pid, name=name, status=PieceStatus.DONE, created=created, finished=created,
            recipe=Recipe(subject=name), recipe_origin=RecipeOrigin.BASELINE,
            stats=ShapeStats(vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                             watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=()),
            timings_s={"total": 0.5},
            files={"glb": f"/api/pieces/{pid}/files/{name}.glb"},
            bundle=f"/api/pieces/{pid}/bundle.zip",
        )
    elif status == "failed":
        document = PieceDocument(id=pid, name=name, status=PieceStatus.FAILED, created=created, finished=created,
                                 error=PieceError(kind="SketchEmptyError", message="Nothing was drawn."))
    else:
        document = PieceDocument(id=pid, name=name, status=PieceStatus(status), created=created)
    (folder / PIECE_DOCUMENT_FILE).write_text(document.model_dump_json(), encoding="utf-8")
    return document.model_dump(mode="json")


def snapshot(folder: Path) -> dict:
    return {
        entry.relative_to(folder).as_posix(): (entry.read_bytes() if entry.is_file() else None)
        for entry in sorted(folder.rglob("*"))
    }


def test_bulk_restart_finds_a_full_data_folder_again_and_leaves_the_rest_alone(lab, kit):
    data = lab.data
    data.mkdir()
    fake = Faker("en_US")
    fake.seed_instance(4)
    rng = random.Random(4)
    start = datetime(2025, 3, 1, 18, 0, 0, tzinfo=timezone.utc)
    minutes = rng.sample(range(100_000), 130)
    planted, lost, contents = {}, [], {}
    for index in range(130):
        pid = "p" + fake.unique.hexify("^" * 16)
        name = "".join(ch for ch in fake.user_name() if ch.isalnum())[:40]
        name = name if is_safe_name(name) else "piece"
        created = (start + timedelta(minutes=minutes[index])).strftime("%Y-%m-%dT%H:%M:%SZ")
        status = "done" if index < 90 else "failed" if index < 114 else "queued" if index < 122 else "running"
        content = b"glTF planted " + kit.fake_bytes(pid, 100 + index)
        document = plant(data, pid, name, created, status, content)
        if status in ("done", "failed"):
            planted[pid] = document
            contents[pid] = content
        else:
            lost.append(pid)

    # things that are not pieces: loose files, other folders, look-alikes
    junk_names = []
    for index in range(36):
        if index % 3 == 0:
            entry = data / f"{index:02d}_{fake.file_name()}"
            entry.write_bytes(kit.CANARY.encode() + kit.fake_bytes(f"junk/{index}", 50))
        elif index % 3 == 1:
            entry = data / f"{fake.word()}_{index:02d}"
            entry.mkdir()
            (entry / fake.file_name()).write_text(kit.CANARY, encoding="utf-8")
            (entry / PIECE_DOCUMENT_FILE).write_text(json.dumps(next(iter(planted.values()))), encoding="utf-8")
        else:
            entry = data / ("p" + fake.unique.hexify("^" * 16))  # named like a piece, but holding no valid piece.json
            entry.mkdir()
            if index % 2:
                (entry / PIECE_DOCUMENT_FILE).write_text(rng.choice(["", "{", "[]", "null", '{"id": 5}', fake.sentence()]), encoding="utf-8")
            (entry / "stray.glb").write_bytes(kit.CANARY.encode())
        junk_names.append(entry.name)
    before = {name: snapshot(data / name) if (data / name).is_dir() else (data / name).read_bytes() for name in junk_names}

    srv = lab.serve(max_pieces=1000)
    listing = srv.listing()
    assert {document["id"] for document in listing} == set(planted), "exactly the finished pieces of the earlier run are known again"
    expected_order = sorted(planted, key=lambda pid: planted[pid]["created"], reverse=True)
    assert [document["id"] for document in listing] == expected_order, "the list is newest first, also after a restart"
    for document in listing:
        assert as_model(document) == as_model(planted[document["id"]])
    assert srv.health()["pieces"] == len(planted) and srv.health()["queued"] == 0 and srv.health()["running"] == 0
    assert srv.build.count == 0, "nothing is built again on a restart"
    for pid in lost:
        assert srv.get(f"/api/pieces/{pid}").status == 404, "a piece that was not finished is not brought back"
    for name in junk_names:
        if kit.ID_RE.fullmatch(name):
            assert srv.get(f"/api/pieces/{name}").status == 404
            assert srv.get(f"/api/pieces/{name}/files/stray.glb").status == 404
            assert srv.delete(f"/api/pieces/{name}").status == 404
    for pid in expected_order[::6]:
        document = planted[pid]
        if document["status"] == "done":
            answer = srv.get(document["files"]["glb"])
            assert answer.status == 200 and answer.body == contents[pid]
            with zipfile.ZipFile(io.BytesIO(srv.get(document["bundle"]).body)) as bundle:
                assert bundle.namelist() == [document["name"] + ".glb"]
        else:
            assert srv.get(f"/api/pieces/{pid}/bundle.zip").status in (404, 409)

    newest = srv.make(name="tonight")
    assert srv.listing()[0]["id"] == newest["id"], "a piece made now is newer than anything from the earlier run"
    gone = expected_order[-1]
    assert srv.delete(f"/api/pieces/{gone}").status == 204 and not (data / gone).exists()
    srv.stop()
    after = {name: snapshot(data / name) if (data / name).is_dir() else (data / name).read_bytes() for name in junk_names}
    assert after == before, "what is not a piece must be left exactly as it was"


# ==========================================================================
# made-up paths and names
# ==========================================================================
def test_bulk_made_up_paths_in_many_languages_are_all_not_found(lab, kit):
    srv = lab.serve()
    known = srv.make(name="known")
    (srv.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    listed = {address.rsplit("/", 1)[1] for address in known["files"].values()}
    people = fakers(5)
    prefixes = ["/", "/api/", "/api/pieces/", f"/api/pieces/{known['id']}/", f"/api/pieces/{known['id']}/files/", "/api/health/", "/static/"]
    tried = 0
    for index in range(330):
        fake = people[LOCALES[index % len(LOCALES)]]
        made_up = [
            fake.file_name(),
            fake.file_path(depth=index % 4 + 1).lstrip("/"),
            fake.uri_path(),
            fake.file_path(depth=2, absolute=True),
            "C:\\" + fake.file_path(depth=2).lstrip("/").replace("/", "\\"),
            "~" + fake.user_name() + "/" + fake.file_name(),
        ][index % 6]
        if made_up in listed:
            continue
        address = prefixes[index % len(prefixes)] + urllib.parse.quote(made_up, safe="/\\:~")
        answer = srv.get(address)
        assert answer.status == 404, f"GET {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
        assert kit.CANARY.encode() not in answer.body
        tried += 1
    assert tried >= 300
    assert srv.doc(known["id"])["status"] == "done" and srv.alive()


def test_bulk_names_in_many_languages_are_accepted_exactly_when_they_are_safe(lab):
    srv = lab.serve(lab.builder(light=True), max_pieces=1000)
    people = fakers(6)
    accepted = refused = 0
    for index in range(112):
        fake = people[LOCALES[index % len(LOCALES)]]
        name = [
            fake.first_name(),
            fake.user_name(),
            fake.word(),
            fake.slug(),
            fake.file_name(),
            fake.last_name() + "_" + str(fake.random_int(1, 99)),
            fake.name(),
            fake.user_name().replace(".", "-")[:64],
        ][index % 8]
        calls, folders = srv.build.count, srv.piece_dirs()
        answer = srv.post({"name": name, "formats": ["glb"]})
        if is_safe_name(name):
            assert answer.status == 201, f"{name!r} is a safe name: {answer!r}"
            document = answer.json()
            assert document["name"] == name and srv.build.last().request.name == name
            assert document["files"]["glb"] == f"/api/pieces/{document['id']}/files/{name}.glb"
            model = srv.get(document["files"]["glb"])
            assert model.status == 200 and model.body == srv.build.last().written[f"{name}.glb"]
            accepted += 1
        else:
            assert answer.status == 400, f"{name!r} is not a safe name: {answer!r}"
            assert "name" in ErrorDocument.model_validate(answer.json()).error.message
            assert srv.build.count == calls and srv.piece_dirs() == folders
            refused += 1
    assert accepted >= 35 and refused >= 35, f"the list should hold plenty of both: {accepted} accepted, {refused} refused"


# ==========================================================================
# sizes and combinations
# ==========================================================================
def test_bulk_sketches_of_every_size_arrive_byte_for_byte(lab):
    srv = lab.serve()
    rng = random.Random(7)
    for size in (1, 2, 3, 1023, 65_536, 300_001, 1_500_000, 3_000_000):
        sketch = rng.randbytes(size)
        answer = srv.post({"name": f"size{size}"}, sketch=sketch, timeout=60.0)
        assert answer.status == 201, f"{size} bytes: {answer.status}"
        seen = srv.build.for_name(f"size{size}")
        assert seen.sketch_bytes == sketch, f"a sketch of {size} bytes did not arrive byte for byte"
        assert not seen.sketch_path.exists()


def test_bulk_every_combination_of_formats(lab, kit):
    srv = lab.serve(max_pieces=1000)
    rng = random.Random(8)
    values = [fmt.value for fmt in ExportFormat]
    combinations = [[]] + [
        [value for bit, value in enumerate(values) if mask >> bit & 1] for mask in range(1, 2 ** len(values))
    ]
    for index, formats in enumerate(combinations):
        formats = rng.sample(formats, len(formats))
        sprites = index % 3
        document = srv.make(name=f"combo{index:02d}", formats=formats, sprites=sprites)
        seen = srv.build.for_name(f"combo{index:02d}")
        assert [fmt.value for fmt in seen.request.formats] == formats, "the formats (and their order) are the caller's"
        assert seen.request.sprite_frames == sprites
        expected = {key: path.name for key, path in seen.report.files.items() if key != "report"}
        assert set(formats) <= set(expected)
        assert ("sprites" in expected) == (sprites > 0)
        assert document["files"] == {key: f"/api/pieces/{document['id']}/files/{filename}" for key, filename in expected.items()}
        for key, filename in expected.items():
            answer = srv.get(document["files"][key])
            assert answer.status == 200 and answer.body == seen.written[filename], f"{formats} {key}"
        with zipfile.ZipFile(io.BytesIO(srv.get(document["bundle"]).body)) as bundle:
            assert sorted(bundle.namelist()) == sorted(expected.values())
            assert all(bundle.read(filename) == seen.written[filename] for filename in expected.values())
        assert srv.get(f"/api/pieces/{document['id']}/files/report.json").status == 404
        assert srv.get(f"/api/pieces/{document['id']}/files/leftover.bin").status == 404
