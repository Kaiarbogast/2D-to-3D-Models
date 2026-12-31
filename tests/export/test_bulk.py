"""Bulk fake-data tests for the ``export`` module (black box, Faker, seeded).

Many made-up meshes with made-up titles and file names go through ``export``
in every form the contract says the inputs may arrive in:

* the mesh built from numpy arrays (several number types) or from plain lists
* the folder as text, as a ``pathlib.Path`` and as another path-like object
* the options as an ExportOptions (built directly or from a dict) or as None

Titles come from Faker in many languages - including right-to-left text,
emoji, and the longest allowed title - and every title is checked to be shown
as plain text on the viewer page.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest
from faker import Faker

from contracts.export import PREVIEW_KEY, VIEWER_KEY, ExportFormat, ExportOptions
from contracts.mesh import Mesh

SEED = 20261231
N_MESHES = 72
N_TITLES = 60
LOCALES = ["en_US", "ja_JP", "ar_AA", "he_IL", "ru_RU", "zh_CN", "hi_IN", "el_GR", "de_DE", "ko_KR", "th_TH", "fa_IR"]


_FAKER: list = []


def _faker(index: int) -> Faker:
    """The one Faker of this file (many languages), re-seeded for ``index``:
    the same index always gives the same made-up data, in any test order."""
    if not _FAKER:
        _FAKER.append(Faker(LOCALES))
    _FAKER[0].seed_instance(SEED + index)
    return _FAKER[0]


def _rgb(fake: Faker) -> tuple[int, int, int]:
    text = fake["en_US"].hex_color()
    return tuple(int(text[i : i + 2], 16) for i in (1, 3, 5))


class _Folder(os.PathLike):
    def __init__(self, where):
        self._where = os.fspath(where)

    def __fspath__(self) -> str:
        return self._where


def fake_mesh(index: int, kit):
    """(mesh, tidy).  ``tidy`` is True for closed solids with well-defined
    surface directions, False for random triangle soups."""
    fake = _faker(index)
    rnd = fake["en_US"].random
    kind = index % 4
    if kind == 0:  # a ball
        mesh = kit.ball(
            n_lat=rnd.randint(4, 14),
            n_lon=rnd.randint(5, 18),
            radius=rnd.uniform(2.0, 60.0),
            center=(rnd.uniform(-20, 20), rnd.uniform(0, 80), rnd.uniform(-20, 20)),
            color=_rgb(fake) if rnd.random() < 0.5 else None,
        )
        return mesh, True
    if kind == 1:  # a box with one colour per side
        box = kit.cube(1.0)
        stretch = np.float32([rnd.uniform(1, 40), rnd.uniform(1, 80), rnd.uniform(1, 40)])
        shift = np.float32([rnd.uniform(-10, 10), rnd.uniform(0, 40), rnd.uniform(-10, 10)])
        colours = np.repeat(np.array([_rgb(fake) for _ in range(6)], dtype=np.uint8), 4, axis=0)
        return Mesh(vertices=box.vertices * stretch + shift, faces=box.faces, colors=colours), True
    if kind == 2:  # a lumpy ball: every point pushed in or out a little
        ball = kit.ball(n_lat=rnd.randint(6, 12), n_lon=rnd.randint(8, 16), radius=1.0, center=(0, 0, 0))
        push = np.array([rnd.uniform(0.8, 1.25) for _ in range(ball.vertex_count)], dtype=np.float32)[:, None]
        size = rnd.uniform(5.0, 30.0)
        vertices = ball.vertices * push * np.float32(size) + np.float32([0.0, size * 1.3, 0.0])
        colours = np.array([_rgb(fake) for _ in range(ball.vertex_count)], dtype=np.uint8)
        return Mesh(vertices=vertices, faces=ball.faces, colors=colours), True
    n = rnd.randint(3, 40)  # a random soup of triangles
    vertices = [[round(rnd.uniform(-50, 50), 3) for _ in range(3)] for _ in range(n)]
    faces = [rnd.sample(range(n), 3) for _ in range(rnd.randint(1, 60))]
    colours = [_rgb(fake) for _ in range(n)]
    return Mesh(vertices=vertices, faces=faces, colors=colours), False


def fake_title(index: int) -> str:
    """A title a person might type, at most 120 characters, in one of many
    languages; now and then with emoji, HTML-looking text or at full length."""
    fake = _faker(10_000 + index)
    rnd = fake["en_US"].random
    local = fake[LOCALES[index % len(LOCALES)]]
    style = index % 6
    if style == 0:
        title = local.name()
    elif style == 1:
        title = local.sentence(nb_words=4)
    elif style == 2:
        title = f"{local.city()} {fake['en_US'].emoji()} {local.name()}"
    elif style == 3:
        title = f"<{fake['en_US'].word()}> {local.name()} & {fake['en_US'].company()} \"{fake['en_US'].color_name()}\""
    elif style == 4:
        title = (local.text(max_nb_chars=200) + " " + local.text(max_nb_chars=200)).replace("\n", " ")
    else:
        title = " ".join(fake[rnd.choice(LOCALES)].word() for _ in range(rnd.randint(1, 6)))
    title = re.sub(r"\s+", " ", title).strip()[:120].strip()
    return title or "piece"


def fake_basename(index: int) -> str:
    """A file name made safe the way the contract demands: letters, digits,
    '-' and '_', starting with a letter or digit, at most 64 characters."""
    fake = _faker(20_000 + index)["en_US"]
    raw = [fake.slug(), fake.user_name(), fake.file_name().rsplit(".", 1)[0], fake.color_name() + str(index), fake.word().upper()][index % 5]
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw).lstrip("_-")[:60]
    return f"{safe or 'piece'}{index:02d}"


def fake_options(index: int) -> ExportOptions | None:
    if index % 12 == 11:
        return None  # the defaults, now and then
    fake = _faker(30_000 + index)
    rnd = fake["en_US"].random
    formats = rnd.sample(["glb", "stl", "ply", "obj"], rnd.randint(0, 4)) + (["glb"] if rnd.random() < 0.2 else [])
    as_dict = {
        "formats": formats,
        "basename": fake_basename(index),
        "preview": rnd.random() < 0.7,
        "preview_size": rnd.choice([64, 64, 72, 100]),
        "viewer": rnd.random() < 0.7,
        "title": fake_title(index),
    }
    return ExportOptions.model_validate(as_dict) if index % 2 else ExportOptions(**as_dict)


def mesh_in_format(mesh: Mesh, which: int) -> Mesh:
    """The same model handed over the different ways a Mesh accepts."""
    if which == 0:
        return mesh
    if which == 1:
        return Mesh(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist(), colors=mesh.colors.tolist())
    if which == 2:
        return Mesh(vertices=mesh.vertices.astype(np.float64), faces=mesh.faces.astype(np.int64), colors=mesh.colors.astype(np.int64))
    return Mesh(
        vertices=tuple(map(tuple, mesh.vertices.tolist())),
        faces=tuple(map(tuple, mesh.faces.tolist())),
        colors=tuple(map(tuple, mesh.colors.tolist())),
    )


def folder_in_format(folder: Path, which: int):
    return [str(folder), folder, _Folder(folder)][which % 3]


# --------------------------------------------------------------------------
# The generators themselves
# --------------------------------------------------------------------------
def test_bulk_generators_are_seeded_and_repeatable(kit):
    for index in (0, 1, 2, 3, 17):
        first, second = fake_mesh(index, kit)[0], fake_mesh(index, kit)[0]
        assert first.vertices.tobytes() == second.vertices.tobytes() and first.faces.tobytes() == second.faces.tobytes()
        assert fake_title(index) == fake_title(index) and fake_basename(index) == fake_basename(index)
        assert fake_options(index) == fake_options(index)


def test_bulk_generated_titles_and_names_are_what_the_contract_allows():
    titles = [fake_title(i) for i in range(N_TITLES)]
    assert all(1 <= len(t) <= 120 for t in titles)
    assert len(set(titles)) >= N_TITLES - 3
    assert any(len(t) == 120 for t in titles), "some titles reach the full length"
    assert any(re.search(r"[\u0590-\u08ff]", t) for t in titles), "some titles are right-to-left"
    assert any(re.search(r"[\u3040-\u9fff\uac00-\ud7af]", t) for t in titles), "some titles are East Asian"
    assert any(ord(ch) > 0xFFFF for t in titles for ch in t), "some titles contain emoji"
    assert not any("http" in t.lower() for t in titles)
    names = [fake_basename(i) for i in range(N_MESHES)]
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) for name in names)
    assert len({name.lower() for name in names}) == N_MESHES


# --------------------------------------------------------------------------
# The bulk runs
# --------------------------------------------------------------------------
@pytest.mark.parametrize("index", range(N_MESHES))
def test_bulk_made_up_meshes_export_in_every_input_form(export, kit, tmp_path, index):
    mesh, tidy = fake_mesh(index, kit)
    mesh = mesh_in_format(mesh, index % 4)
    options = fake_options(index)
    folder = tmp_path / f"piece {index}"
    result = export(mesh, folder_in_format(folder, index), options)
    kit.check_everything(result, mesh, folder, options, normals="unit" if tidy else "finite", directions=tidy)
    wanted = ExportOptions() if options is None else options
    names = {kit.expected_name(key, wanted) for key in kit.expected_keys(wanted)}
    assert set(kit.folder_listing(folder)) == names, "only the files asked for are written"
    if VIEWER_KEY in result.files and wanted.title:
        text = Path(result.files[VIEWER_KEY]).read_bytes().decode("utf-8", errors="replace")
        assert kit.title_is_shown(text, wanted.title), f"E6: the title {wanted.title!r} is not displayed as text"


def test_bulk_many_pieces_share_one_folder_without_clobbering_each_other(export, kit, tmp_path):
    """Thirty models with thirty different base names in ONE folder."""
    kept = {}
    for index in range(30):
        mesh, tidy = fake_mesh(index, kit)
        options = ExportOptions(basename=fake_basename(index), preview=False, viewer=False)
        result = export(mesh, tmp_path, options)
        kit.check_result(result, tmp_path, options)
        kept[index] = (mesh, tidy, options)
    listing = kit.folder_listing(tmp_path)
    assert len(listing) == 30 * 4
    for index, (mesh, tidy, options) in kept.items():
        base = options.basename
        kit.check_glb(tmp_path / f"{base}.glb", mesh, normals="unit" if tidy else "finite")
        kit.check_stl(tmp_path / f"{base}.stl", mesh, directions=tidy)
        kit.check_ply(tmp_path / f"{base}.ply", mesh)
        kit.check_obj(tmp_path / f"{base}.obj", mesh)


@pytest.mark.parametrize("index", range(N_TITLES))
def test_bulk_made_up_titles_are_shown_as_plain_text(export, kit, tmp_path, index):
    """Viewer page only; the page built for a harmless title is the yardstick:
    no title may add an element or an attribute to it."""
    title = fake_title(index)
    mesh = kit.tetrahedron()
    plain = export(mesh, tmp_path / "plain", ExportOptions(formats=(), preview=False, title="Plain title"))
    result = export(mesh, str(tmp_path / "titled"), ExportOptions(formats=(), preview=False, title=title))
    text = kit.check_viewer(result.files[VIEWER_KEY])
    assert kit.parse_page(text).elements == kit.parse_page(kit.check_viewer(plain.files[VIEWER_KEY])).elements
    assert kit.title_is_shown(text, title), f"E6: the title {title!r} is not displayed as text"


def test_bulk_same_piece_exported_three_ways_gives_the_same_bytes(export, kit, tmp_path):
    """Lists or arrays, text or Path: the files are the same (E8)."""
    for index in range(0, 24, 5):
        mesh, _ = fake_mesh(index, kit)
        options = ExportOptions(preview_size=64, title=fake_title(index), basename=fake_basename(index))
        listings = []
        for which in range(4):
            folder = tmp_path / f"m{index}_{which}"
            export(mesh_in_format(mesh, which), folder_in_format(folder, which), options)
            listings.append(kit.folder_listing(folder))
        assert all(listing == listings[0] for listing in listings[1:]), f"mesh {index}"


def test_bulk_one_larger_made_up_scene(export, kit, tmp_path):
    """Volume in one mesh: 40 made-up solids merged into a single model of a
    few thousand triangles (several separate pieces, many colours)."""
    vertices, faces, colours, offset = [], [], [], 0
    fake = _faker(40_000)
    for index in range(40):
        mesh, tidy = fake_mesh(index, kit)
        if not tidy:
            continue
        shift = np.float32([fake["en_US"].random.uniform(-60, 60), 0.0, fake["en_US"].random.uniform(-60, 60)])
        vertices.append(mesh.vertices + shift)
        faces.append(mesh.faces + offset)
        colours.append(mesh.colors)
        offset += mesh.vertex_count
    scene = Mesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces), colors=np.concatenate(colours))
    assert scene.face_count > 2000
    options = ExportOptions(preview_size=160, title=fake_title(4), formats=tuple(ExportFormat))
    result = export(scene, tmp_path, options)
    kit.check_everything(result, scene, tmp_path, options, normals="unit")
    pixels = kit.check_preview(result.files[PREVIEW_KEY], 160)
    background = kit.background_of(pixels)
    for view, quarter in kit.quarters(pixels).items():
        assert kit.drawn(quarter, background).mean() >= 0.03, f"the scene is missing from the {view} view"
