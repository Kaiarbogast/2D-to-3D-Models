"""Bulk tests for ``sketch2piece.server`` (black box, Faker).

Realistic volumes: an evening's worth of pieces described in many languages,
many callers at once, a mixed crowd of good and bad requests, a data folder
left behind by an earlier run with a lot in it, long lists of made-up file
paths - and (contract revision 3) evenings of dressing pieces up: hundreds of
items put on, changed, redrawn and taken off, by one caller after another and
by many at once.  The pipeline is played by the stand-in from conftest.py, so
nothing here draws or computes anything; what is tested is the server's
bookkeeping - above all that every drawing it keeps stays private, stays with
its own piece, and goes when its piece or its item goes.

Every Faker is seeded, so every run sends the same data.  The request body is
sent in both spellings of JSON the server has to accept: non-ASCII text as
``\\uXXXX`` escapes and as plain UTF-8.
"""

from __future__ import annotations

import io
import json
import random
import re
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from faker import Faker

from contracts.common import is_safe_name
from contracts.export import ExportFormat
from contracts.items import MAX_ITEM_ID_CHARS, MAX_ITEMS, Item, Outfit, Placement
from contracts.pipeline import BASE_RECIPE_FILE, RecipeOrigin
from contracts.recipe import BackMode, BaseShape, Recipe, Style, Thickness
from contracts.server import (
    DRAWINGS_DIR,
    MARKER_FILE,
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


def post_utf8(srv, payload: dict, address: str = "/api/pieces"):
    """The same request, with non-ASCII text sent as plain UTF-8 and the
    character set named in the Content-Type."""
    return srv.call(
        "POST",
        address,
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )


def items_of(document: dict) -> tuple[Item, ...]:
    return tuple(Item.model_validate(entry) for entry in document.get("items", []))


def revision_dirs(srv, pid: str) -> set[str]:
    folder = srv.data / pid
    if not folder.is_dir():
        return set()
    return {entry.name for entry in folder.iterdir() if entry.is_dir() and re.fullmatch(r"r\d+", entry.name)}


def holders(root: Path, uploads) -> list[str]:
    """Every file below ``root`` (the server's data folder and the temporary
    folder are both in there) that holds one of the uploaded pictures."""
    marks = [upload[:64] for upload in uploads if len(upload) >= 64]
    found = []
    for path in sorted(root.rglob("*")):
        try:
            data = path.read_bytes() if path.is_file() else b""
        except OSError:
            continue  # it went away while we looked
        if any(mark in data for mark in marks):
            found.append(path.relative_to(root).as_posix())
    return found


def kept_for(guest) -> dict[str, bytes]:
    """What the server must keep for a piece: its own drawing and one per item."""
    return {"base": guest.sketch, **{f"item-{item_id}": picture for item_id, picture in guest.pictures.items()}}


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
        assert srv.drawings(model.id) == {"base": sketch}, f"#{index}: the sketch must be kept with its piece, byte for byte, and nothing else"
        assert Path(seen.request.out_dir).parent.name == model.id and Path(seen.request.out_dir).name == "r0"
        assert (model.revision, model.items) == (0, ())
    everything = [sketch for _, sketch, _ in asked]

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
            assert sorted(bundle.namelist()) == sorted(listed), "the zip holds the listed files and nothing else - no drawing"
            for filename in listed:
                assert bundle.read(filename) == written[filename]

    # and everything can be removed again - the kept sketches with it
    for pid in ids:
        assert srv.delete(f"/api/pieces/{pid}").status == 204
    assert srv.listing() == [] and srv.health()["pieces"] == 0
    kit.until(lambda: srv.piece_dirs() == set(), 10, what="removed pieces to leave no folder behind")
    assert holders(lab.root, everything) == [], "the sketch of a removed piece is still on the server"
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
        assert Path(seen.request.out_dir).parent.name == document["id"], f"{name} was told about somebody else's piece"
        assert seen.sketch_path.parent.parent.name == document["id"], f"{name} was built from a drawing kept with somebody else's piece"
        assert srv.drawings(document["id"]) == {"base": sketch}, f"{name}: the kept drawing is not the one that was sent"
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
def test_bulk_tidying_up_keeps_exactly_the_newest(lab, kit):
    def error(request):
        return SketchEmptyError("Nothing was drawn.") if request.name.startswith("blank") else None

    keep = 12
    srv = lab.serve(lab.builder(error=error, light=True), max_pieces=keep)
    ids, done, sketches, pictures = [], set(), [], {}
    for index in range(60):
        blank = index % 7 == 3
        sketches.append(kit.drawing(f"tidy {index}"))
        answer = srv.post({"name": f"{'blank' if blank else 'kept'}{index:03d}", "formats": ["glb"]}, sketch=sketches[-1])
        assert answer.status == (422 if blank else 201), f"#{index}: {answer!r}"
        ids.append(answer.json()["id"])
        if not blank:
            done.add(ids[-1])
            if index % 2:  # every other piece wears something by the time it is tidied away
                pictures[index] = kit.drawing(f"tidy item {index}")
                assert srv.add_item(ids[-1], "hat", pictures[index]).status == 200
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
    # S12 / S13: what was tidied away took its drawings with it; what stayed kept its own
    removed = [sketches[index] for index in range(60 - keep)] + [picture for index, picture in pictures.items() if index < 60 - keep]
    kit.until(lambda: holders(lab.root, removed) == [], 10, what="the drawings of the pieces that were tidied away to be gone")
    for index in range(60 - keep, 60):
        if ids[index] in done:
            expected = {"base": sketches[index], **({"item-hat": pictures[index]} if index in pictures else {})}
            assert srv.drawings(ids[index]) == expected, f"piece #{index} lost or gained a drawing"


# ==========================================================================
# a data folder left by an earlier run, with a lot in it
# ==========================================================================
def planted_drawing(pid: str, what: str = "base") -> bytes:
    return b"\x89PNG\r\n\x1a\nITEM-DRAWING:planted:" + f"{pid}/{what}".encode()


def plant(data: Path, pid: str, name: str, created: str, status: str, content: bytes, items: tuple = (), marker: bool = True) -> dict:
    """Write one piece folder the way an earlier run would have left it (the
    layout in contracts/server.py: piece.json, r<revision>/ with the files,
    drawings/ with the kept pictures, base_recipe.json, the empty marker).
    ``marker=False``: a folder that does not carry the server's marker;
    bytes: a marker somebody wrote into.  A piece that was not finished has
    its drawing and nothing built yet."""
    folder = data / pid
    folder.mkdir(parents=True)
    if marker is not False:
        (folder / MARKER_FILE).write_bytes(b"" if marker is True else marker)
    if status in ("queued", "running"):
        (folder / DRAWINGS_DIR).mkdir()
        (folder / DRAWINGS_DIR / "base").write_bytes(planted_drawing(pid))
    if status == "done":
        revision = 2 * len(items)
        (folder / f"r{revision}").mkdir()
        (folder / f"r{revision}" / f"{name}.glb").write_bytes(content)
        (folder / DRAWINGS_DIR).mkdir()
        (folder / DRAWINGS_DIR / "base").write_bytes(planted_drawing(pid))
        for item in items:
            (folder / DRAWINGS_DIR / f"item-{item.id}").write_bytes(planted_drawing(pid, item.id))
        (folder / BASE_RECIPE_FILE).write_text(Recipe(subject=name).model_dump_json(), encoding="utf-8")
        document = PieceDocument(
            id=pid, name=name, status=PieceStatus.DONE, created=created, finished=created,
            recipe=Recipe(subject=name), recipe_origin=RecipeOrigin.BASELINE,
            stats=ShapeStats(vertex_count=8, face_count=12, size_mm=(1.0, 2.0, 3.0), volume_mm3=6.0, components=1,
                             watertight=True, pixel_mm=0.5, voxel_mm=0.5, parts_built=()),
            timings_s={"total": 0.5},
            files={"glb": f"/api/pieces/{pid}/files/{name}.glb"},
            bundle=f"/api/pieces/{pid}/bundle.zip",
            revision=revision,
            items=items,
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
    cleared, spared = [], []  # unfinished folders: with the server's marker (to be removed on start) and without (not to be touched)
    guessed = []  # marked folders whose record says "finished" but cannot be used (not to be touched either)
    for index in range(130):
        pid = "p" + fake.unique.hexify("^" * 16)
        name = "".join(ch for ch in fake.user_name() if ch.isalnum())[:40]
        name = name if is_safe_name(name) else "piece"
        created = (start + timedelta(minutes=minutes[index])).strftime("%Y-%m-%dT%H:%M:%SZ")
        status = "done" if index < 90 else "failed" if index < 114 else "queued" if index < 122 else "running"
        content = b"glTF planted " + kit.fake_bytes(pid, 100 + index)
        worn = ()
        if index % 4 == 1:  # every fourth piece of the earlier run wears something
            worn = (Item(id="hat", y=0.1), Item(id=f"cape{index}", placement=Placement.BEHIND, hidden=bool(index % 8 == 1)))[: 1 + index % 3 % 2]
        # most folders carry the marker; some - as if made before there was one - do not
        marked = index % 5 != 3 if status in ("done", "failed") else index % 2 == 0
        if marked and status in ("queued", "running") and index % 4 == 0:
            marked = b"written into by somebody\n"  # the marker is a plain file of that name, empty or not
        document = plant(data, pid, name, created, status, content, worn, marker=marked)
        if status in ("done", "failed"):
            planted[pid] = document
            contents[pid] = content
        else:
            lost.append(pid)
            (cleared if marked else spared).append(pid)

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
            (entry / DRAWINGS_DIR).mkdir(parents=True)
            if index % 2:
                (entry / PIECE_DOCUMENT_FILE).write_text(rng.choice(["", "{", "[]", "null", '{"id": 5}', fake.sentence()]), encoding="utf-8")
            (entry / "stray.glb").write_bytes(kit.CANARY.encode())
            (entry / DRAWINGS_DIR / "base").write_bytes(planted_drawing(entry.name))
            if (index // 3) % 4 == 0:  # the server's own leftovers: its marker, and no record that says "finished"
                (entry / MARKER_FILE).write_bytes(b"")
                cleared.append(entry.name)
                continue
            if (index // 3) % 4 == 1:  # its marker and a record that says "finished" but cannot be used: never removed on a guess
                (entry / MARKER_FILE).write_bytes(b"")
                (entry / PIECE_DOCUMENT_FILE).write_text(
                    ['{"status": "done"}', '{"status": "failed", "written_by": "another version"}',
                     json.dumps(next(iter(planted.values()))).replace(next(iter(planted)), "p" + "e" * 16)][index // 12],  # the last: a whole record - of another piece
                    encoding="utf-8")
                guessed.append(entry.name)
        junk_names.append(entry.name)
    assert (len(cleared), len(spared), len(guessed), len(junk_names)) == (11, 8, 3, 33)
    before = {name: snapshot(data / name) if (data / name).is_dir() else (data / name).read_bytes() for name in junk_names + spared}
    left_marks = [f"planted:{pid}/".encode() for pid in cleared]  # what the drawings of the folders to be removed hold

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
    # S14, revision 3.1: the server's own unfinished folders - those with its marker - are removed on start, drawing and all
    kit.until(lambda: not [pid for pid in cleared if (data / pid).exists()], 10,
              what="the marked folders of pieces that were never finished to be removed on start")
    still_kept = [path.relative_to(lab.root).as_posix() for path in lab.root.rglob("*")
                  if path.is_file() and any(mark in path.read_bytes() for mark in left_marks)]
    assert still_kept == [], "the drawing of a piece that was never finished is still on the server"
    for pid in cleared + guessed + ["p" + "e" * 16]:
        assert srv.get(f"/api/pieces/{pid}").status == 404 and srv.delete(f"/api/pieces/{pid}").status == 404
    assert srv.piece_dirs() == set(planted) | set(spared) | {name for name in junk_names if kit.ID_RE.fullmatch(name)}
    for pid in planted:
        assert (data / pid).is_dir(), "a finished piece's folder is kept - with or without the marker"
    for name in junk_names:
        if kit.ID_RE.fullmatch(name):
            assert srv.get(f"/api/pieces/{name}").status == 404
            assert srv.get(f"/api/pieces/{name}/files/stray.glb").status == 404
            assert srv.delete(f"/api/pieces/{name}").status == 404
            assert srv.add_item(name, "hat").status == 404, "nothing can be put on what is not a piece"
            assert srv.remove_item(name, "base").status == 404
    dressed = [pid for pid in expected_order if planted[pid].get("items")]
    assert len(dressed) >= 15, "the earlier run should have left plenty of pieces that wear something"
    for pid in expected_order[::6] + dressed:
        document = planted[pid]
        if document["status"] == "done":
            answer = srv.get(document["files"]["glb"])
            assert answer.status == 200 and answer.body == contents[pid], "the files of a piece lie in the folder of its revision"
            with zipfile.ZipFile(io.BytesIO(srv.get(document["bundle"]).body)) as bundle:
                assert bundle.namelist() == [document["name"] + ".glb"], "the zip holds the listed files and nothing else"
            # the kept drawings and the base recipe are not files of the piece (S12)
            for hidden in ("base", "drawings/base", "drawings%2fbase", "..%2fdrawings%2fbase", "item-hat", "drawings/item-hat",
                           BASE_RECIPE_FILE, f"../{BASE_RECIPE_FILE}", f"r{document['revision']}/{document['name']}.glb"):
                answer = srv.get(f"/api/pieces/{pid}/files/{hidden}")
                assert answer.status == 404, f"GET .../files/{hidden}: {answer!r}"
                assert b"ITEM-DRAWING" not in answer.body
            assert srv.get(f"/api/pieces/{pid}/{DRAWINGS_DIR}/base").status == 404
        else:
            assert srv.get(f"/api/pieces/{pid}/bundle.zip").status in (404, 409)

    # A piece of the earlier run can be dressed further when the server finds
    # all it needs for that in its folder; if it does not, it says so (409
    # 'NotChangeable') - it never fails in any other way, and never loses the piece.
    changed = 0
    for pid in dressed:
        document = planted[pid]
        answer = srv.change_item(pid, document["items"][0]["id"], x=0.25)
        assert answer.status in (200, 409), f"changing an item of a piece from an earlier run: {answer!r}"
        if answer.status == 409:
            assert ErrorDocument.model_validate(answer.json()).error.kind == "NotChangeable"
            assert as_model(srv.doc(pid)) == as_model(document), "a refused change must leave the piece as it was"
            assert srv.get(document["files"]["glb"]).body == contents[pid]
        else:
            changed += 1
            assert answer.json()["revision"] == document["revision"] + 1
            assert items_of(answer.json())[0] == Item.model_validate({**document["items"][0], "x": 0.25})
            assert srv.build.last().sketch_bytes == planted_drawing(pid), "the rebuild must start from the piece's own kept drawing"
            assert srv.build.last().item_bytes == {item["id"]: planted_drawing(pid, item["id"]) for item in document["items"]}
        assert srv.drawings(pid) == {"base": planted_drawing(pid), **{f"item-{item['id']}": planted_drawing(pid, item["id"]) for item in document["items"]}}
    assert srv.build.count == changed, "nothing but the changes that were accepted is built"

    newest = srv.make(name="tonight")
    assert srv.listing()[0]["id"] == newest["id"], "a piece made now is newer than anything from the earlier run"
    for gone in (expected_order[-1], dressed[0]):
        assert srv.delete(f"/api/pieces/{gone}").status == 204
        kit.until(lambda: not (data / gone).exists(), 10, what="the folder of a removed piece (its drawings included) to be gone")
    srv.stop()
    after = {name: snapshot(data / name) if (data / name).is_dir() else (data / name).read_bytes() for name in junk_names + spared}
    assert after == before, "what is not a piece - and what does not carry the server's marker - must be left exactly as it was"
    assert not [pid for pid in cleared if (data / pid).exists()], "a removed folder came back"


# ==========================================================================
# made-up paths and names
# ==========================================================================
def test_bulk_made_up_paths_in_many_languages_are_all_not_found(lab, kit):
    srv = lab.serve()
    kept = {"base": kit.drawing("the known piece"), "item-sword": kit.drawing("its sword")}
    known = srv.wear(srv.make(name="known", sketch=kept["base"])["id"], "sword", kept["item-sword"])
    (srv.data / "inside.txt").write_text(kit.CANARY, encoding="utf-8")
    listed = {address.rsplit("/", 1)[1] for address in known["files"].values()}
    people = fakers(5)
    prefixes = ["/", "/api/", "/api/pieces/", f"/api/pieces/{known['id']}/", f"/api/pieces/{known['id']}/files/", "/api/health/", "/static/",
                f"/api/pieces/{known['id']}/{DRAWINGS_DIR}/", f"/api/pieces/{known['id']}/files/{DRAWINGS_DIR}/", f"/api/pieces/{known['id']}/items/"]
    tried = 0
    for index in range(450):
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
        takes_changes = address.startswith(f"/api/pieces/{known['id']}/items/")  # (nothing to GET there: 404, or 405)
        assert answer.status in ((404, 405) if takes_changes else (404,)), f"GET {address}: {answer!r}"
        ErrorDocument.model_validate(answer.json())
        assert kit.CANARY.encode() not in answer.body
        assert b"ITEM-DRAWING:" not in answer.body, f"GET {address} handed out a drawing the server keeps"
        tried += 1
    assert tried >= 420
    assert as_model(srv.doc(known["id"])) == as_model(known) and srv.alive()
    assert srv.drawings(known["id"]) == kept, "a kept drawing was changed or removed"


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
def test_bulk_sketches_and_item_pictures_of_every_size_arrive_and_are_kept_byte_for_byte(lab, kit):
    srv = lab.serve()
    rng = random.Random(7)
    sent = []
    for size in (1, 2, 3, 1023, 65_536, 300_001, 1_500_000, 3_000_000):
        sketch = rng.randbytes(size)
        answer = srv.post({"name": f"size{size}"}, sketch=sketch, timeout=60.0)
        assert answer.status == 201, f"{size} bytes: {answer.status}"
        seen = srv.build.for_name(f"size{size}")
        assert seen.sketch_bytes == sketch, f"a sketch of {size} bytes did not arrive byte for byte"
        pid = answer.json()["id"]
        assert srv.drawings(pid) == {"base": sketch}, f"a sketch of {size} bytes is not kept byte for byte"
        # ... and an item's picture of the same size, on top
        picture = rng.randbytes(size)
        answer = srv.add_item(pid, "big", picture, timeout=60.0)
        assert answer.status == 200, f"an item picture of {size} bytes: {answer.status}"
        assert srv.build.last().item_bytes == {"big": picture} and srv.build.last().sketch_bytes == sketch
        assert srv.drawings(pid) == {"base": sketch, "item-big": picture}
        assert srv.delete(f"/api/pieces/{pid}").status == 204
        sent += [sketch, picture]
    kit.until(lambda: srv.piece_dirs() == set(), 10, what="removed pieces to leave no folder behind")
    assert holders(lab.root, sent) == [], "a drawing of a removed piece is still on the server"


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


# ==========================================================================
# contract revision 3: evenings of dressing pieces up
# ==========================================================================
def random_settings(rng: random.Random, for_change: bool = False) -> dict:
    """A handful of an item's settings, as a caller might send them."""
    choices = {
        "placement": lambda: rng.choice([placement.value for placement in Placement]),
        "x": lambda: round(rng.uniform(-1, 2), 3),
        "y": lambda: round(rng.uniform(-1, 2), 3),
        "scale": lambda: round(rng.uniform(0.05, 4), 3),
        "rotate_deg": lambda: rng.choice([-360, -90, -12.5, 0, 45, 180, 360]),
        "flip": lambda: rng.random() < 0.5,
        "thickness": lambda: rng.choice([thickness.value for thickness in Thickness]),
        "hidden": lambda: rng.random() < 0.2,
    }
    names = rng.sample(sorted(choices), rng.randint(1 if for_change else 0, 4))
    return {name: choices[name]() for name in names}


def plain_id(text: str, fallback: str) -> str:
    """Whatever Faker came up with, cut down to something that is an item id."""
    cut = re.sub(r"[^a-z0-9_-]", "", text.lower())[:MAX_ITEM_ID_CHARS]
    return cut if is_safe_name(cut) else fallback


def test_bulk_an_evening_of_dressing_up(lab, kit):
    """Ten pieces, some 170 requests to put items on, change them, redraw
    them and take them off - checked against a plain model of what every
    piece must wear and what the server must keep for it.  Then the server is
    restarted, and at the end half of the pieces are removed."""
    build = lab.builder(light=True)
    srv = lab.serve(build, max_pieces=1000)
    fake = Faker("en_US")
    fake.seed_instance(9)
    rng = random.Random(9)
    guests = {}
    for number in range(10):
        name = f"guest{number:02d}"
        sketch = kit.drawing(f"guest {number}", rng.randint(60, 3000))
        description = fake.sentence()
        document = srv.make(name=name, description=description, formats=["glb"], height_mm=20 + number, sketch=sketch)
        guests[document["id"]] = SimpleNamespace(name=name, sketch=sketch, description=description, worn=[], pictures={}, revision=0)
    order = list(guests)
    dropped = []  # pictures that must be kept nowhere any more: refused, replaced, or their item was taken off
    counts = dict.fromkeys(["put on", "refused", "changed", "redrawn", "taken off", "not found"], 0)
    for step in range(170):
        pid = rng.choice(order)
        guest = guests[pid]
        action = rng.choice(["add", "add", "add", "again", "change", "change", "redraw", "remove", "stranger"])
        picture = kit.drawing(f"step {step}", rng.randint(60, 2000))
        calls = build.count
        if action == "add" or (action == "again" and guest.worn):
            item_id = plain_id(rng.choice([fake.word(), fake.user_name(), fake.color_name(), fake.first_name()]), f"item{step}")
            if action == "again":  # an id the piece already wears
                item_id = rng.choice(guest.worn).id
            fields = random_settings(rng)
            answer = srv.add_item(pid, item_id, picture, **fields)
            if item_id in guest.pictures or len(guest.worn) >= MAX_ITEMS:
                assert answer.status == 409, f"step {step}: {answer!r}"
                kind = ErrorDocument.model_validate(answer.json()).error.kind
                allowed = ({"ItemExists"} if item_id in guest.pictures else set()) | ({"TooManyItems"} if len(guest.worn) >= MAX_ITEMS else set())
                assert kind in allowed, f"step {step}: wrong reason {kind!r} for refusing {item_id!r}"
                dropped.append(picture)
                counts["refused"] += 1
                assert build.count == calls
                continue
            guest.worn.append(Item(id=item_id, **fields))
            guest.pictures[item_id] = picture
            counts["put on"] += 1
        elif action == "stranger" or not guest.worn:
            answer = rng.choice([
                lambda: srv.change_item(pid, "nosuchitem", picture, hidden=True),
                lambda: srv.remove_item(pid, "nosuchitem"),
                lambda: srv.change_item("p" + fake.hexify("^" * 16), "hat", x=0.5),
            ])()
            assert answer.status == 404, f"step {step}: {answer!r}"
            ErrorDocument.model_validate(answer.json())
            dropped.append(picture)
            counts["not found"] += 1
            assert build.count == calls
            continue
        else:
            item = rng.choice(guest.worn)
            if action == "remove":
                answer = srv.remove_item(pid, item.id)
                guest.worn = [other for other in guest.worn if other.id != item.id]
                dropped.append(guest.pictures.pop(item.id))
                counts["taken off"] += 1
            else:
                fields = random_settings(rng, for_change=action == "change")
                answer = srv.change_item(pid, item.id, picture if action == "redraw" else None, **fields)
                changed = Item.model_validate({**item.model_dump(mode="json"), **fields})
                guest.worn = [changed if other.id == item.id else other for other in guest.worn]
                if action == "redraw":
                    dropped.append(guest.pictures[item.id])
                    guest.pictures[item.id] = picture
                counts["redrawn" if action == "redraw" else "changed"] += 1
        assert answer.status == 200, f"step {step} ({action}): {answer!r}"
        guest.revision += 1
        assert build.count == calls + 1, f"step {step}: one change, one rebuild"
        document = answer.json()
        assert document["revision"] == guest.revision and items_of(document) == tuple(guest.worn), f"step {step} ({action})"
        seen = build.last()
        assert seen.problem is None and seen.request.name == guest.name
        assert seen.outfit == Outfit(revision=guest.revision, items=tuple(guest.worn))
        assert seen.sketch_bytes == guest.sketch and seen.item_bytes == guest.pictures, f"step {step}: the rebuild was given a wrong picture"
    assert min(counts.values()) >= 8, f"the evening should hold plenty of everything: {counts}"

    def check(server, pid, guest):
        document = server.doc(pid)
        assert document["revision"] == guest.revision and items_of(document) == tuple(guest.worn), guest.name
        assert server.drawings(pid) == kept_for(guest), f"{guest.name}: the kept drawings are not exactly the piece's own and one per item"
        assert revision_dirs(server, pid) == {f"r{guest.revision}"}, f"{guest.name}: only the newest revision's folder may be left"
        handed_out = server.served(document)
        listed = {address.rsplit("/", 1)[1] for address in document["files"].values()}
        assert {name[4:] for name in handed_out if name.startswith("zip:")} == listed, "the zip holds the listed files and nothing else"
        for name, data in handed_out.items():
            assert b"ITEM-DRAWING:" not in data, f"{guest.name}: {name} holds a drawing"
        return document, handed_out

    before = {}
    for pid, guest in guests.items():
        kit.until(lambda: srv.drawings(pid) == kept_for(guest), 10, what="the drawings of items that were taken off or redrawn to be gone")
        document, handed_out = check(srv, pid, guest)
        last = [seen for seen in build.calls if seen.request.name == guest.name and seen.report is not None][-1]
        assert handed_out["glb"] == last.written[f"{guest.name}.glb"], f"{guest.name}: the model is not that of the last rebuild"
        before[pid] = (document, handed_out)
    assert build.count == len(guests) + sum(guest.revision for guest in guests.values())
    assert holders(lab.root, dropped) == [], "a picture that was refused, replaced, or whose item was taken off is still on the server"
    assert srv.health()["pieces"] == len(guests)

    # S14: after a restart everything is as it was - and can be dressed further
    srv.stop()
    rebuild = lab.builder(light=True)
    again = lab.serve(rebuild, max_pieces=1000)
    assert {document["id"] for document in again.listing()} == set(order), "every piece is known again after the restart"
    for pid in order:
        assert (again.data / pid / MARKER_FILE).read_bytes() == b"", "every piece folder carries the empty marker - also after many changes and a restart"
    for pid, guest in guests.items():
        document, handed_out = check(again, pid, guest)
        assert as_model(document) == as_model(before[pid][0]) and handed_out == before[pid][1], f"{guest.name} changed over the restart"
    assert rebuild.count == 0, "nothing is built again on a restart"
    for pid in order[:5]:
        guest = guests[pid]
        if len(guest.worn) < MAX_ITEMS and "afterparty" not in guest.pictures:
            guest.pictures["afterparty"] = kit.drawing(f"after the restart {guest.name}")
            guest.worn.append(Item(id="afterparty", placement=Placement.BESIDE))
            answer = again.add_item(pid, "afterparty", guest.pictures["afterparty"], placement="beside")
        else:
            dropped.append(guest.pictures.pop(guest.worn[0].id))
            answer = again.remove_item(pid, guest.worn.pop(0).id)
        assert answer.status == 200, f"{guest.name} must still be changeable after a restart: {answer!r}"
        guest.revision += 1
        seen = rebuild.last()
        assert seen.outfit == Outfit(revision=guest.revision, items=tuple(guest.worn))
        assert seen.sketch_bytes == guest.sketch and seen.item_bytes == guest.pictures
        assert (seen.request.name, seen.request.description, seen.request.height_mm) == (guest.name, guest.description, 20 + order.index(pid)), (
            "also after a restart a rebuild uses the settings of the original request"
        )
        assert [fmt.value for fmt in seen.request.formats] == ["glb"]
        kit.until(lambda: again.drawings(pid) == kept_for(guest), 10, what="the kept drawings to follow the change")
        check(again, pid, guest)

    # S7 / S12: when a piece goes, its drawings go - and nobody else's
    for pid in order[5:]:
        assert again.delete(f"/api/pieces/{pid}").status == 204
    kit.until(lambda: again.piece_dirs() == set(order[:5]), 10, what="the folders of the removed pieces to be gone")
    gone = [picture for pid in order[5:] for picture in kept_for(guests[pid]).values()]
    assert holders(lab.root, gone + dropped) == [], "drawings of removed pieces are still on the server"
    for pid in order[:5]:
        check(again, pid, guests[pid])
    assert sorted(path.parent.name for path in lab.root.rglob(MARKER_FILE)) == sorted(order[:5]), "one marker per piece that is still there, none for one that is gone"


def test_bulk_many_players_dress_their_own_pieces_at_once(lab, kit):
    build = lab.builder(delay=0.005, light=True)
    srv = lab.serve(build, workers=4, max_queue=1000, max_pieces=1000)
    players = []
    for index in range(24):
        name = f"player{index:02d}"
        sketch = kit.drawing(f"{name} base", 100 + 31 * index)
        players.append(SimpleNamespace(
            name=name, sketch=sketch, pid=srv.make(name=name, formats=["glb"], sketch=sketch)["id"],
            hat=kit.drawing(f"{name} hat"), cape=kit.drawing(f"{name} cape"), better=kit.drawing(f"{name} better hat"),
        ))

    def evening(player):
        return [
            srv.add_item(player.pid, "hat", player.hat, x=0.5, y=0.125, timeout=60.0),
            srv.add_item(player.pid, "cape", player.cape, placement="behind", timeout=60.0),
            srv.change_item(player.pid, "hat", player.better, rotate_deg=15, timeout=60.0),
            srv.remove_item(player.pid, "cape", timeout=60.0),
        ]

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(evening, players))

    assert build.max_active <= 4, f"workers is 4, but {build.max_active} builds ran at the same time"
    assert build.count == len(players) * 5, "every piece is built once and rebuilt once per change"
    for player, answers in zip(players, results):
        assert [answer.status for answer in answers] == [200] * 4, f"{player.name}: {answers!r}"
        assert [answer.json()["revision"] for answer in answers] == [1, 2, 3, 4]
        document = srv.doc(player.pid)
        assert document["revision"] == 4 and items_of(document) == (Item(id="hat", x=0.5, y=0.125, rotate_deg=15),), player.name
        assert as_model(document) == as_model(answers[-1].json())
        kit.until(lambda: srv.drawings(player.pid) == {"base": player.sketch, "item-hat": player.better}, 10,
                  what=f"exactly {player.name}'s own drawing and newest hat to be kept")
        mine = sorted((seen for seen in build.calls if seen.request.name == player.name), key=lambda seen: seen.outfit.revision)
        assert [seen.outfit.revision for seen in mine] == [0, 1, 2, 3, 4]
        expected = [{}, {"hat": player.hat}, {"hat": player.hat, "cape": player.cape},
                    {"hat": player.better, "cape": player.cape}, {"hat": player.better}]
        for seen, pictures in zip(mine, expected):
            assert seen.problem is None
            assert seen.sketch_bytes == player.sketch, f"{player.name} was rebuilt from somebody else's drawing"
            assert seen.item_bytes == pictures, f"{player.name} was rebuilt with a wrong or somebody else's item picture"
            assert seen.out_dir.parent.name == player.pid and seen.out_dir.name == f"r{seen.outfit.revision}"
        model = srv.get(document["files"]["glb"])
        assert model.status == 200 and model.body == mine[-1].written[f"{player.name}.glb"], f"{player.name} was handed somebody else's model"
        assert revision_dirs(srv, player.pid) == {"r4"}
    health = srv.health()
    assert (health["pieces"], health["queued"], health["running"]) == (len(players), 0, 0)
    replaced = [picture for player in players for picture in (player.hat, player.cape)]
    kit.until(lambda: holders(lab.root, replaced) == [], 10, what="the replaced pictures, and those of the items that were taken off, to be gone")


def test_bulk_a_crowd_changing_one_piece_at_once_never_mixes_anything_up(lab, kit):
    """Sixteen callers at a time all try to put an item on the same piece.
    One change is made at a time: everyone else is told 409 'Busy' (S23) and
    leaves no trace.  The waves go on until the piece wears all it can."""
    build = lab.builder(delay=0.02, light=True)
    srv = lab.serve(build, workers=4, max_queue=1000)
    sketch = kit.drawing("the shared piece")
    pid = srv.make(name="shared", formats=["glb"], sketch=sketch)["id"]
    winners, turned_away, reasons = [], [], set()
    wave = 0
    while len(winners) < MAX_ITEMS:
        wave += 1
        assert wave <= 60, "the piece never got its items"
        crowd = [(f"w{wave:02d}n{number:02d}", kit.drawing(f"wave {wave} number {number}")) for number in range(16)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            answers = list(pool.map(lambda entry: srv.add_item(pid, entry[0], entry[1], timeout=60.0), crowd))
        won = 0
        for (item_id, picture), answer in zip(crowd, answers):
            if answer.status == 200:
                winners.append((answer.json()["revision"], item_id, picture))
                assert answer.json()["items"][-1]["id"] == item_id, "the answer to a change shows that change"
                won += 1
                continue
            assert answer.status == 409, f"{item_id}: {answer!r}"
            reasons.add(ErrorDocument.model_validate(answer.json()).error.kind)
            turned_away.append(picture)
        assert won >= 1, "when nobody else is changing the piece, one of the callers must get through"
    assert reasons <= {"Busy", "TooManyItems"}, f"unexpected reasons for turning a caller away: {reasons}"
    assert "Busy" in reasons, "sixteen at once were never told to wait their turn"

    winners.sort()
    assert [revision for revision, _, _ in winners] == list(range(1, MAX_ITEMS + 1)), "every change that was made got the next revision"
    document = srv.doc(pid)
    assert document["revision"] == MAX_ITEMS
    assert [item["id"] for item in document["items"]] == [item_id for _, item_id, _ in winners], "the items are worn in the order they were put on"
    assert build.count == 1 + MAX_ITEMS, "a caller who was turned away must not cause a build"
    pictures = {item_id: picture for _, item_id, picture in winners}
    kit.until(lambda: srv.drawings(pid) == {"base": sketch, **{f"item-{item_id}": picture for item_id, picture in pictures.items()}}, 10,
              what="exactly the pictures of the items that were put on to be kept")
    kit.until(lambda: holders(lab.root, turned_away) == [], 10, what="the pictures of the callers who were turned away to be gone")
    last = build.last()
    assert last.outfit.revision == MAX_ITEMS and last.item_bytes == pictures and last.sketch_bytes == sketch
    assert srv.get(document["files"]["glb"]).body == last.written["shared.glb"]
    assert revision_dirs(srv, pid) == {f"r{MAX_ITEMS}"}

    # full: from now on everybody is told so
    late = kit.drawing("one too many")
    answer = srv.add_item(pid, "onemore", late)
    assert answer.status == 409 and ErrorDocument.model_validate(answer.json()).error.kind == "TooManyItems", repr(answer)
    assert build.count == 1 + MAX_ITEMS and holders(lab.root, [late]) == []
    assert as_model(srv.doc(pid)) == as_model(document)


def test_bulk_item_ids_in_many_languages_are_accepted_exactly_when_they_are_plain_names(lab, kit):
    srv = lab.serve(lab.builder(light=True))
    sketch = kit.drawing("the model")
    pid = srv.make(name="model", formats=["glb"], sketch=sketch)["id"]
    people = fakers(10)
    accepted = refused = 0
    for index in range(112):
        fake = people[LOCALES[index % len(LOCALES)]]
        item_id = [
            fake.first_name(),
            fake.user_name(),
            fake.word(),
            fake.slug(),
            fake.file_name(),
            fake.last_name() + "_" + str(fake.random_int(1, 99)),
            fake.name(),
            fake.user_name().replace(".", "-")[:MAX_ITEM_ID_CHARS],
        ][index % 8]
        picture = kit.drawing(f"candidate {index}")
        lab.track(picture)
        calls = srv.build.count
        payload = {"id": item_id, "drawing": kit.b64(picture), "placement": "beside"}
        address = f"/api/pieces/{pid}/items"
        answer = post_utf8(srv, payload, address) if index % 2 else srv.call("POST", address, json_body=payload)
        if is_safe_name(item_id) and len(item_id) <= MAX_ITEM_ID_CHARS:
            assert answer.status == 200, f"{item_id!r} is a plain name: {answer!r}"
            assert items_of(answer.json()) == (Item(id=item_id, placement=Placement.BESIDE),)
            assert srv.build.last().item_bytes == {item_id: picture}
            assert srv.drawings(pid) == {"base": sketch, f"item-{item_id}": picture}
            assert srv.remove_item(pid, item_id).status == 200
            accepted += 1
        else:
            assert answer.status == 400, f"{item_id!r} is not a plain name: {answer!r}"
            assert "id" in ErrorDocument.model_validate(answer.json()).error.message
            assert srv.build.count == calls, "a refused item must not be built"
            refused += 1
        kit.until(lambda: srv.drawings(pid) == {"base": sketch}, 10, what="nothing but the piece's own drawing to be kept")
    assert accepted >= 30 and refused >= 30, f"the list should hold plenty of both: {accepted} accepted, {refused} refused"
    assert srv.doc(pid)["items"] == [] and srv.doc(pid)["revision"] == 2 * accepted
    assert [path.name for path in srv.drawings_dir(pid).iterdir()] == ["base"], "the drawings folder holds one file again"
