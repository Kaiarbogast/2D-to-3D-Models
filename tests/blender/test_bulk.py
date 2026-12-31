"""Bulk tests for the ``blender`` module: realistic volume, Faker-driven.

Folder names as people really type them (company names, Japanese, Russian,
accents, spaces), base names, meshes of realistic size - and every input
format the module accepts: the output folder as ``str``, ``pathlib.Path`` and
any other path-like object; the program given in the options or found through
the environment; meshes built from arrays and from plain lists, with a
texture picture and without one.

Rule F6 at volume too: a temporary directory in which killed jobs have piled
up over weeks, next to everything else that lives in such a folder.  Like
every test here these run in a temporary directory of their own
(``blender_free_env.temp``), never in the user's real one.

Faker and NumPy are seeded, so every run uses the same data.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest
from faker import Faker

from contracts.blender import BLENDER_ENV_VAR, STALE_TEMP_HOURS, TEMP_PREFIX, BlenderOptions, BlenderRunError
from contracts.common import is_safe_name
from contracts.mesh import Mesh
from sketch2piece.blender import find_blender, finish

SEED = 20261231
LOCALES = ["en_US", "de_DE", "fr_FR", "ja_JP", "ru_RU"]
_FORBIDDEN_IN_FOLDER_NAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class FsPath:
    def __init__(self, path):
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


@pytest.fixture
def fake() -> Faker:
    faker = Faker(LOCALES)
    faker.seed_instance(SEED)
    return faker


def folder_name(fake: Faker, index: int) -> str:
    """A folder name a person might pick, legal on every operating system."""
    locale = LOCALES[index % len(LOCALES)]
    kind = index % 3
    raw = (fake[locale].company(), fake[locale].name(), fake[locale].street_name())[kind]
    # kept short: two of these nest inside pytest's (already long) temporary path
    name = _FORBIDDEN_IN_FOLDER_NAMES.sub("_", raw).strip(" .")[:24].strip(" .")
    return name or f"folder {index}"


def base_name(fake: Faker) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", fake["en_US"].slug())[:24]
    return slug if is_safe_name(slug) else "p" + slug


def painted_picture(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """A texture as the tool makes them: a few flat colour areas, not noise."""
    palette = rng.integers(0, 256, size=(6, 3), dtype=np.uint8)
    rows, cols = np.mgrid[0:height, 0:width]
    blocks = (rows // max(1, height // 5) + 2 * (cols // max(1, width // 7))) % len(palette)
    picture = palette[blocks]
    picture[rng.integers(0, height, 40), rng.integers(0, width, 40)] = rng.integers(0, 256, size=(40, 3), dtype=np.uint8)
    return np.ascontiguousarray(picture)


def random_mesh(rng: np.random.Generator, as_lists: bool, textured: bool = False) -> Mesh:
    n = int(rng.integers(20, 300))
    m = int(rng.integers(20, 500))
    vertices = rng.uniform(-80.0, 80.0, size=(n, 3)).astype(np.float32)
    first = rng.integers(0, n, size=m)
    faces = np.stack([first, (first + rng.integers(1, n // 2, size=m)) % n, (first + n // 2 + rng.integers(0, n // 2 - 1, size=m)) % n], axis=1)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    faces = faces.astype(np.int32)
    colors = rng.integers(0, 256, size=(n, 3)).astype(np.uint8)
    extras = {}
    if textured:
        texture = painted_picture(rng, int(rng.integers(16, 400)), int(rng.integers(16, 400)))
        corner_uvs = rng.random((len(faces), 3, 2), dtype=np.float32)
        extras = dict(corner_uvs=corner_uvs, texture=texture)
    if as_lists:
        extras = {key: value.tolist() for key, value in extras.items()}
        return Mesh(vertices=vertices.tolist(), faces=faces.tolist(), colors=colors.tolist(), **extras)
    return Mesh(vertices=vertices, faces=faces, colors=colors, **extras)


def as_format(path: Path, index: int):
    return (str(path), path, FsPath(path))[index % 3]


def test_bulk_many_pieces_into_faker_named_folders(standins, kit, tmp_path, fake, monkeypatch):
    standin = standins("ok")
    rng = np.random.default_rng(SEED)
    flag_combinations = [(True, True), (True, False), (False, True)]
    for index in range(10):
        standin.clear()
        out_dir = tmp_path / f"run {index:02d}" / folder_name(fake, index) / folder_name(fake, index + 7)
        save_blend, render = flag_combinations[index % 3]
        # two in three carry a texture picture, as every piece the tool builds does
        mesh = random_mesh(rng, as_lists=index % 2 == 1, textured=index % 3 != 2)
        settings = dict(
            basename=base_name(fake),
            save_blend=save_blend,
            render=render,
            render_size=int(rng.integers(64, 4097)),
            timeout_s=60.0,
        )
        if index % 4 == 0:
            # found through the environment instead of being named in the options
            monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
            options = BlenderOptions(**settings)
        else:
            monkeypatch.delenv(BLENDER_ENV_VAR, raising=False)
            options = BlenderOptions(blender_path=standin.path, **settings)

        result = finish(mesh, as_format(out_dir, index), options)

        kit.check_result(result, standin.path, out_dir, options)
        assert result.version == "4.5.3"
        starts = standin.starts()
        assert [c["kind"] for c in starts] == ["version", "job"], f"run {index}"
        assert starts[1]["argv"] == kit.expected_job_arguments(starts[1])
        kit.check_job(starts[1], out_dir, options)
        assert (starts[1]["job"]["texture"] is not None) is mesh.has_texture, f"run {index}"
        kit.check_mesh_file(starts[1], mesh)
        kit.check_temp_files_gone(starts[1])
        assert standin.marker in result.log_tail


def test_bulk_many_failing_runs_are_all_run_errors(standins, kit, tmp_path, fake):
    modes = ["exit3", "no_output", "empty_output", "exit3_with_outputs"]
    programs = {mode: standins(mode) for mode in modes}
    rng = np.random.default_rng(SEED + 1)
    for index in range(6):
        mode = modes[index % len(modes)]
        standin = programs[mode]
        standin.clear()
        out_dir = tmp_path / f"fail {index:02d}" / folder_name(fake, index)
        options = BlenderOptions(blender_path=standin.path, basename=base_name(fake), timeout_s=60.0)
        with pytest.raises(BlenderRunError) as caught:
            finish(random_mesh(rng, as_lists=False, textured=index % 3 != 1), as_format(out_dir, index), options)
        assert standin.marker in str(caught.value), f"run {index} ({mode})"
        assert len(standin.jobs()) == 1
        kit.check_temp_files_gone(standin.jobs()[0])


def test_bulk_large_mesh_travels_intact(standins, kit, tmp_path):
    """A model of realistic size: a 150 x 150 grid, about 44 000 triangles,
    with a 1024 x 1024 texture picture and a UV pair for every corner."""
    side = 150
    rng = np.random.default_rng(SEED + 2)
    xs, ys = np.meshgrid(np.arange(side, dtype=np.float32), np.arange(side, dtype=np.float32))
    heights = rng.normal(0.0, 3.0, size=(side, side)).astype(np.float32)
    vertices = np.stack([xs.ravel() * 0.4 - 30.0, ys.ravel() * 0.4, heights.ravel()], axis=1)
    index = np.arange(side * side).reshape(side, side)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1)]).astype(np.int32)
    colors = rng.integers(0, 256, size=(side * side, 3)).astype(np.uint8)
    corner_uvs = rng.random((len(faces), 3, 2), dtype=np.float32)
    mesh = Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=corner_uvs,
                texture=painted_picture(rng, 1024, 1024))
    assert mesh.face_count == 2 * (side - 1) ** 2 and mesh.has_texture

    standin = standins("ok")
    out_dir = tmp_path / "large piece"
    options = BlenderOptions(blender_path=standin.path, basename="large", timeout_s=120.0)
    result = finish(mesh, out_dir, options)

    kit.check_result(result, standin.path, out_dir, options)
    call = standin.jobs()[0]
    kit.check_job(call, out_dir, options)
    kit.check_mesh_file(call, mesh)
    kit.check_temp_files_gone(call)


def test_bulk_find_many_missing_paths_are_none(tmp_path, fake):
    for index in range(300):
        locale = LOCALES[index % len(LOCALES)]
        missing = tmp_path / "nothing here" / fake[locale].file_path(depth=index % 4 + 1).lstrip("/\\")
        assert find_blender(as_format(missing, index)) is None, missing


def test_bulk_find_many_existing_files_are_returned(kit, tmp_path, fake):
    for index in range(90):
        folder = tmp_path / f"install {index:02d}" / folder_name(fake, index)
        program = kit.dummy_program(folder)
        found = find_blender(as_format(program, index))
        assert isinstance(found, Path), program
        assert kit.same_path(found, program)


def test_bulk_find_through_the_environment_variable(kit, tmp_path, fake, monkeypatch):
    for index in range(60):
        folder = tmp_path / f"env {index:02d}" / folder_name(fake, index)
        if index % 3 == 2 and os.name == "nt":
            # a variable naming a missing file is skipped; with nothing else
            # installed (which only Windows lets a test arrange) that is None
            monkeypatch.setenv(BLENDER_ENV_VAR, str(folder / "not there" / "blender.exe"))
            assert find_blender() is None
            continue
        program = kit.dummy_program(folder)
        monkeypatch.setenv(BLENDER_ENV_VAR, str(program))
        found = find_blender()
        assert isinstance(found, Path), program
        assert kit.same_path(found, program)
        assert os.path.isfile(found)


# --------------------------------------------------------------------------
# F6 - leftovers at volume
# --------------------------------------------------------------------------
_TEMP_LETTERS = np.array(list("abcdefghijklmnopqrstuvwxyz0123456789_"))


def random_tail(rng: np.random.Generator) -> str:
    """Eight characters, like the random part of a temporary folder's name."""
    return "".join(rng.choice(_TEMP_LETTERS, size=8))


def fill_like_a_killed_job(folder: Path, rng: np.random.Generator) -> None:
    """Put into a planted folder what a job of realistic size leaves behind:
    a mesh file and a texture picture."""
    from PIL import Image

    mesh = random_mesh(rng, as_lists=False, textured=True)
    np.savez(folder / "piece_mesh.npz", vertices=mesh.vertices, faces=mesh.faces, colors=mesh.colors,
             corner_uvs=mesh.corner_uvs)
    Image.fromarray(mesh.texture, "RGB").save(folder / "piece_texture.png", format="PNG")


def test_bulk_a_pile_of_old_leftovers_is_cleared_by_one_run(standins, kit, tmp_path, fake, blender_free_env):
    """150 old leftovers of killed jobs, 40 folders of jobs that may still be
    running, 60 unrelated folders and files with names from five languages,
    and a dozen things that only look like leftovers (old FILES named like
    them, old folders named like them one level down): one run removes the
    150 and nothing else."""
    temp = blender_free_env.temp
    rng = np.random.default_rng(SEED + 6)
    stale = float(STALE_TEMP_HOURS)
    leftovers = kit.Leftovers(temp)
    for index in range(150):
        age = float(rng.uniform(stale + 0.1, 24.0 * 90))
        folder = leftovers.old(f"{random_tail(rng)}{index:03d}", age)
        if index % 5 == 0:
            fill_like_a_killed_job(folder, rng)
            kit.set_age(folder, age)
    for index in range(40):
        age = None if index % 4 == 0 else float(rng.uniform(0.0, stale - 0.1))
        leftovers.young(f"{random_tail(rng)}{index:03d}y", age)
    for index in range(60):
        name = f"{index:02d} {folder_name(fake, index)}"
        age = float(rng.uniform(0.0, 24.0 * 90))
        leftovers.add(name + (".txt" if index % 3 == 2 else ""), age, kind="file" if index % 3 == 2 else "folder")
    for index in range(6):
        leftovers.add(f"{TEMP_PREFIX}{random_tail(rng)}{index}.log", 100.0 + index, kind="file")
        leftovers.add(f"backup {index} {folder_name(fake, index + 11)}/{TEMP_PREFIX}{random_tail(rng)}", 100.0 + index)
    assert len(leftovers.names(goes=True)) == 150 and len(leftovers.names(goes=False)) == 112

    standin = standins("ok", watch=temp)
    out_dir = tmp_path / "out"
    options = BlenderOptions(blender_path=standin.path, timeout_s=120.0)
    result = finish(random_mesh(rng, as_lists=False, textured=True), out_dir, options)

    kit.check_result(result, standin.path, out_dir, options)
    leftovers.check_at_job_start(standin.jobs()[0])
    leftovers.check_after_a_job()


def test_bulk_many_runs_keep_the_temporary_directory_tidy(standins, kit, tmp_path, fake, blender_free_env):
    """A dozen runs of every kind, one after the other, while killed jobs keep
    leaving folders behind: after every run the temporary directory holds
    exactly what the rule says - no run leaves anything of its own, old
    leftovers go with the next run that starts Blender, the rest stays."""
    temp = blender_free_env.temp
    rng = np.random.default_rng(SEED + 7)
    stale = float(STALE_TEMP_HOURS)
    kinds = ["ok", "exit3", "nothing asked", "ok", "no_output", "refused", "empty_output", "ok", "nothing asked", "chatty"]
    programs = {mode: standins(mode, watch=temp) for mode in set(kinds) - {"nothing asked", "refused"}}
    leftovers = kit.Leftovers(temp)
    for index in range(6):
        leftovers.young(f"{random_tail(rng)}run", float(rng.uniform(0.0, stale - 0.1)))
    for index in range(10):
        name = f"{index:02d} {folder_name(fake, index + 3)}"
        leftovers.add(name + (".log" if index % 4 == 3 else ""), 50.0 + index, kind="file" if index % 4 == 3 else "folder")

    for index in range(12):
        kind = kinds[index % len(kinds)]
        # two more jobs were killed some hours ago ...
        for _ in range(2):
            leftovers.old(f"{random_tail(rng)}{index:02d}", float(rng.uniform(stale + 0.1, 500.0)))
        mesh = random_mesh(rng, as_lists=index % 2 == 1, textured=index % 3 != 2)
        out_dir = tmp_path / f"run {index:02d}" / folder_name(fake, index)
        if kind in ("nothing asked", "refused"):
            standin = programs["ok"]
            standin.clear()
            if kind == "refused":
                with pytest.raises(Exception) as caught:
                    finish(None, out_dir, BlenderOptions(blender_path=standin.path, timeout_s=60.0))
                assert type(caught.value).__name__ == "BlenderInputError"
            else:
                options = BlenderOptions(blender_path=standin.path, save_blend=False, render=False, timeout_s=60.0)
                assert finish(mesh, as_format(out_dir, index), options).files == {}
            assert standin.jobs() == [], f"run {index}"
            # ... and stay until a run starts Blender
            leftovers.check_nothing_removed()
            continue
        standin = programs[kind]
        standin.clear()
        options = BlenderOptions(blender_path=standin.path, basename=base_name(fake), timeout_s=60.0)
        if kind in ("ok", "chatty"):
            kit.check_result(finish(mesh, as_format(out_dir, index), options), standin.path, out_dir, options)
        else:
            with pytest.raises(BlenderRunError):
                finish(mesh, as_format(out_dir, index), options)
        assert len(standin.jobs()) == 1, f"run {index}"
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()
        leftovers.forget_the_removed()
