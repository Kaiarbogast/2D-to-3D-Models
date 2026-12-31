"""Bulk tests for the ``pipeline`` module: realistic volume, Faker-driven.

Many pieces in a row with descriptions, names and folders as people really
type them (five languages, spaces, accents), in every input format the module
accepts:

* requests with paths given as text and as ``pathlib.Path``
* the recipe from the interpreter and from ``recipe.json`` files in several
  JSON layouts
* drawings as PNG, JPEG, BMP, GIF and WebP files (real runs through ``main``)
* the description typed on the command line and read from a text file

Faker and ``random`` are seeded, so every run uses the same data.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
from faker import Faker
from PIL import Image

from contracts.blender import BlenderNotFoundError, BlenderRunError
from contracts.common import is_safe_name
from contracts.export import ExportFormat
from contracts.interpret import InterpretResult, RecipeSource
from contracts.pipeline import (
    PROMPT_FILE,
    RECIPE_FILE,
    REGIONS_FILE,
    REPORT_FILE,
    SCHEMA_FILE,
    BlenderMode,
    BuildRequest,
    PipelineInputError,
    RecipeOrigin,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from sketch2piece.pipeline import build_piece, main, write_prompt

SEED = 20261231
LOCALES = ["en_US", "de_DE", "fr_FR", "ja_JP", "ru_RU"]
TRACEBACK = "Traceback (most recent call last)"
_FORBIDDEN_IN_FOLDER_NAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@pytest.fixture
def fake() -> Faker:
    faker = Faker(LOCALES)
    faker.seed_instance(SEED)
    return faker


@pytest.fixture
def rng() -> random.Random:
    return random.Random(SEED)


def folder_name(fake: Faker, index: int) -> str:
    locale = LOCALES[index % len(LOCALES)]
    raw = (fake[locale].company(), fake[locale].name(), fake[locale].city())[index % 3]
    # kept short: it nests inside pytest's (already long) temporary path
    name = _FORBIDDEN_IN_FOLDER_NAMES.sub("_", raw).strip(" .")[:24].strip(" .")
    return name or f"folder {index}"


def piece_name(fake: Faker) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", fake["en_US"].slug())[:24]
    return slug if is_safe_name(slug) else "p" + slug


def description(fake: Faker, index: int) -> str:
    return fake[LOCALES[index % len(LOCALES)]].sentence(nb_words=6)


def faker_recipe(fake: Faker, rng: random.Random, index: int) -> Recipe:
    height = round(rng.uniform(5.0, 500.0), 2)
    parts = tuple(
        Part(
            name=fake[LOCALES[(index + k) % len(LOCALES)]].word()[:40] or "part",
            regions=tuple(rng.sample(range(1, 33), rng.randint(1, 4))),
            build=rng.choice(list(Build)),
            thickness=rng.choice([None, *Thickness]),
            thickness_scale=round(rng.uniform(0.1, 3.0), 3),
            layer=rng.choice(list(Layer)),
        )
        for k in range(rng.randint(0, 4))
    )
    return Recipe(
        subject=description(fake, index)[:80],
        style=rng.choice(list(Style)),
        thickness=rng.choice(list(Thickness)),
        base=rng.choice(list(BaseShape)),
        base_color=rng.choice([None, (rng.randrange(256), rng.randrange(256), rng.randrange(256))]),
        back=rng.choice(list(BackMode)),
        parts=parts,
        tuning=Tuning(
            height_mm=height,
            base_height_mm=rng.choice([None, round(rng.uniform(0.5, min(100.0, height / 2)), 3)]),
            base_scale=round(rng.uniform(0.5, 3.0), 3),
            thickness_scale=round(rng.uniform(0.1, 3.0), 3),
            smooth=rng.randint(0, 10),
            paint_outlines=rng.choice([True, False]),
            mesh_step=rng.randint(1, 8),
            texture_size=rng.choice([256, 512, 1024, 2048, 4096]),
        ),
    )


def recipe_text(recipe: Recipe, layout: int) -> bytes:
    """The same recipe as a person, an editor or a program might save it."""
    data = json.loads(recipe.model_dump_json())
    text = (
        recipe.model_dump_json(),
        recipe.model_dump_json(indent=2),
        json.dumps(data, indent="\t", ensure_ascii=False, sort_keys=True),
        json.dumps(data, ensure_ascii=True),
        json.dumps(data, indent=2, ensure_ascii=False).replace("\n", "\r\n") + "\r\n",
    )[layout % 5]
    return text.encode("utf-8")


# --------------------------------------------------------------------------
# build_piece / write_prompt with the stand-in stages
# --------------------------------------------------------------------------
def test_bulk_many_pieces_through_build_piece(kit, sketch_file, tmp_path, fake, rng):
    all_formats = list(ExportFormat)
    outcomes = {"built": 0, "with blender": 0, "blender missing": 0, "blender failed": 0, "from file": 0}
    for index in range(100):
        world = kit.World()
        textured = index % 4 != 3
        if not textured:
            world.use_mesh(kit.plain_mesh())
        out_dir = tmp_path / f"n{index:03d}" / folder_name(fake, index)
        out_dir.parent.mkdir()
        formats = tuple(rng.sample(all_formats, rng.randint(1, 4)))
        mesh_step = rng.choice([None, None, 1, 2, 3, 4, 5, 6, 7, 8])
        sprite_frames = rng.choice([16, 16, 0, 1, 8, 24, 64])
        mode = rng.choice(list(BlenderMode))
        found = rng.random() < 0.6
        fails = rng.random() < 0.25
        world.blender_found = tmp_path / "blender-program" if found else None
        trouble = BlenderRunError("STANDIN-BLENDER-TROUBLE") if fails else None
        if trouble is not None:
            world.raise_in["finish_in_blender"] = trouble
        recipe = faker_recipe(fake, rng, index)
        from_file = index % 3 == 0
        settings = dict(
            description=description(fake, index),
            name=piece_name(fake),
            formats=formats if index % 2 else tuple(f.value for f in formats),
            # a height the recipe's stand still fits under (at most half the height)
            height_mm=rng.choice(
                [None, None, round(rng.uniform(max(5.0, 2 * (recipe.tuning.base_height_mm or 0) + 0.2), 500.0), 1)]
            ),
            blender=mode if index % 2 else mode.value,
            mesh_step=mesh_step,
            sprite_frames=sprite_frames,
        )
        if from_file:
            recipe_file = out_dir.parent / "saved recipe.json"
            recipe_file.write_bytes(recipe_text(recipe, index))
            settings["recipe_file"] = recipe_file if index % 2 else str(recipe_file)
        else:
            world.interpret_result = InterpretResult(
                recipe=recipe,
                source=rng.choice(list(RecipeSource)),
                warnings=(fake["en_US"].sentence(),),
                raw_response=rng.choice([None, fake[LOCALES[index % len(LOCALES)]].paragraph()]),
            )
        # every format a request accepts for its paths: text and pathlib.Path
        if index % 2:
            request = BuildRequest(sketch=sketch_file, out_dir=out_dir, **settings)
        else:
            request = BuildRequest(sketch=str(sketch_file), out_dir=str(out_dir), **settings)

        runs_blender = mode is not BlenderMode.OFF and found
        if mode is BlenderMode.REQUIRE and not found:
            with pytest.raises(BlenderNotFoundError):
                build_piece(request, world.deps())
            assert (out_dir / REPORT_FILE).is_file() and (out_dir / RECIPE_FILE).is_file()
            outcomes["blender missing"] += 1
            continue
        if mode is BlenderMode.REQUIRE and runs_blender and fails:
            with pytest.raises(BlenderRunError) as caught:
                build_piece(request, world.deps())
            assert caught.value is trouble
            assert (out_dir / REPORT_FILE).is_file() and (out_dir / RECIPE_FILE).is_file()
            outcomes["blender failed"] += 1
            continue

        report = build_piece(request, world.deps())

        changes = {}
        if request.height_mm is not None:
            changes["height_mm"] = request.height_mm
        if mesh_step is not None:
            changes["mesh_step"] = mesh_step
        wanted = recipe.model_copy(update={"tuning": recipe.tuning.model_copy(update=changes)})
        assert report.recipe == wanted, f"piece {index}"
        assert world.call("build_shape").args["recipe"] == wanted, f"piece {index}"
        assert report.recipe_origin is (RecipeOrigin.FILE if from_file else RecipeOrigin(world.interpret_result.source.value))
        export_options = world.call("export").args["options"]
        assert export_options.basename == request.name
        assert export_options.sprite_frames == sprite_frames, f"piece {index}"
        assert ("sprites" in report.files) is (sprite_frames > 0), f"piece {index}"
        assert ("texture" in report.files) is (textured and ExportFormat.OBJ in formats), f"piece {index}"
        kit.check_report(
            report, request, world,
            blender_ran=runs_blender and not fails,
            blender_failed=runs_blender and fails,
        )
        outcomes["built"] += 1
        outcomes["with blender"] += int(runs_blender and not fails)
        outcomes["from file"] += int(from_file)
    # the seeded mix really exercised every route
    print("bulk outcomes:", outcomes)
    assert outcomes["built"] >= 50 and outcomes["with blender"] >= 8 and outcomes["from file"] >= 10, outcomes
    assert outcomes["blender missing"] >= 2 and outcomes["blender failed"] >= 2, outcomes


def test_bulk_many_prompts_through_write_prompt(kit, sketch_file, tmp_path, fake):
    for index in range(60):
        world = kit.World()
        out_dir = tmp_path / f"q{index:03d}" / folder_name(fake, index)
        out_dir.parent.mkdir()
        words = description(fake, index)
        request = BuildRequest(
            sketch=sketch_file if index % 2 else str(sketch_file),
            out_dir=out_dir if index % 2 else str(out_dir),
            description=words,
            name=piece_name(fake),
        )
        report = write_prompt(request, world.deps())
        assert world.names() == ["analyze", "build_prompt"]
        kit.check_prompt_report(report, request, world)
        assert kit.contains_text(out_dir / PROMPT_FILE, words), f"prompt {index}: the description is not in prompt.txt"


def test_bulk_recipe_files_in_every_layout(kit, make_request, tmp_path, fake, rng):
    for index in range(60):
        recipe = faker_recipe(fake, rng, index)
        recipe_file = tmp_path / f"recipe {index:03d} {folder_name(fake, index)}.json"
        recipe_file.write_bytes(recipe_text(recipe, index))
        world = kit.World()
        request = make_request(recipe_file=recipe_file)
        report = build_piece(request, world.deps())
        assert report.recipe == recipe, f"recipe {index} (layout {index % 5}) did not survive"
        assert report.recipe_origin is RecipeOrigin.FILE
        assert not world.ran("interpret")
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == recipe


def test_bulk_broken_recipe_files_are_always_input_errors(kit, make_request, tmp_path, fake, rng):
    for index in range(60):
        recipe = faker_recipe(fake, rng, index)
        data = json.loads(recipe.model_dump_json())
        kind = index % 5
        offender = None
        if kind == 0:  # prose instead of JSON
            raw = fake[LOCALES[index % len(LOCALES)]].paragraph().encode("utf-8")
        elif kind == 1:  # a field name that does not exist (a typo, or made up)
            offender = "x_" + fake["en_US"].word()
            data[offender] = data.pop("style")
            raw = json.dumps(data).encode("utf-8")
        elif kind == 2:  # a word that is not on the list
            offender = rng.choice(["style", "thickness", "base", "back"])
            data[offender] = fake["en_US"].word() + "-ish"
            raw = json.dumps(data).encode("utf-8")
        elif kind == 3:  # a file cut off half way
            raw = recipe.model_dump_json(indent=2).encode("utf-8")
            raw = raw[: max(1, len(raw) // 2)]
        else:  # somebody else's JSON
            raw = json.dumps(fake["en_US"].simple_profile(), default=str).encode("utf-8")
        recipe_file = tmp_path / f"broken {index:03d}.json"
        recipe_file.write_bytes(raw)
        world = kit.World()
        with pytest.raises(PipelineInputError) as caught:
            build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert not world.ran("build_shape"), f"file {index}"
        if offender is not None:
            assert offender in str(caught.value), f"file {index}: the message does not name {offender!r}: {caught.value}"


# --------------------------------------------------------------------------
# the real command line
# --------------------------------------------------------------------------
PICTURE_TYPES = [("png", "PNG"), ("jpg", "JPEG"), ("jpeg", "JPEG"), ("bmp", "BMP"), ("gif", "GIF"), ("webp", "WEBP")]


def test_bulk_cli_builds_drawings_of_every_picture_type(kit, tmp_path, fake):
    with Image.open(kit.draw_sketch(tmp_path / "master.png")) as opened:
        source = opened.convert("RGB")
    for index, (extension, picture_format) in enumerate(PICTURE_TYPES):
        sketch = tmp_path / "drawings" / f"{folder_name(fake, index)} {index}.{extension}"
        sketch.parent.mkdir(exist_ok=True)
        if picture_format == "JPEG":
            source.save(sketch, format=picture_format, quality=92)
        else:
            source.save(sketch, format=picture_format)
        words = " ".join(fake["en_US"].words(4))[:60].strip()
        out = tmp_path / "pieces" / f"{index} {folder_name(fake, index + 3)}"
        argv = ["build", "--sketch", str(sketch), "--out", str(out), "--name", f"piece-{extension}",
                "--work-size", "32", "--blender", "off"]
        with_sprites = index == 0  # the first one as the tool does it by default, the rest without a sprite sheet
        if not with_sprites:
            argv += ["--sprites", "0"]
        if index % 2:
            # the description read from a text file ...
            words_file = tmp_path / f"words {index}.txt"
            words_file.write_text(words + "\n", encoding="utf-8")
            argv += ["--desc-file", str(words_file)]
        else:
            # ... or typed on the command line
            argv += ["--desc", words]
        run = kit.run_cli(argv)
        assert run.error is None and run.code == 0, f"{extension}: {run.code} {run.error!r} {run.err[-300:]}"
        assert TRACEBACK not in run.out + run.err
        report = kit.load_report(out)
        expected = {"glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer",
                    "recipe", "regions", "prompt", "schema", "report"}
        if with_sprites:
            expected |= {"sprites", "sprites_meta"}
        assert set(report["files"]) == expected, f"{extension}"
        for key in expected:
            assert Path(report["files"][key]).stat().st_size > 0, f"{extension}: {key}"
        assert (out / f"piece-{extension}.glb").is_file()
        assert (out / f"piece-{extension}_texture.png").is_file()
        assert report["stats"]["watertight"] is True and report["stats"]["pixel_mm"] > 0
        assert kit.contains_text(out / PROMPT_FILE, words), f"{extension}: the description is not in prompt.txt"
        assert report["stats"]["face_count"] >= 1


def test_bulk_cli_descriptions_in_many_languages(kit, sketch_file, tmp_path, fake):
    for index in range(5):
        words = description(fake, index)[:60].strip()
        out = tmp_path / "pieces" / f"{index} {folder_name(fake, index)}"
        run = kit.run_cli(["build", "--sketch", str(sketch_file), "--out", str(out), "--work-size", "32",
                           "--sprites", str(index % 3), "--blender", "off", "--formats", "glb", "--desc", words])
        assert run.error is None and run.code == 0, f"{words!r}: {run.code} {run.error!r} {run.err[-300:]}"
        assert kit.contains_text(out / PROMPT_FILE, words), f"{words!r} is not in prompt.txt"
        recipe = Recipe.model_validate_json((out / RECIPE_FILE).read_bytes())
        report = kit.load_report(out)
        assert recipe == Recipe.model_validate(report["recipe"])
        assert ("sprites" in report["files"]) is (index % 3 > 0), f"--sprites {index % 3}"
        assert set(report["files"]) - {"sprites", "sprites_meta"} == {
            "glb", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"
        }
        for name in (REGIONS_FILE, SCHEMA_FILE, "preview.png", "viewer.html"):
            assert (out / name).stat().st_size > 0, name


def test_bulk_cli_nonsense_command_lines_never_crash(kit, fake):
    for index in range(150):
        argv = fake[LOCALES[index % len(LOCALES)]].sentence(nb_words=index % 7 + 1).rstrip(".\u3002").split()
        if index % 4 == 0:
            argv = [fake["en_US"].word(), "--" + fake["en_US"].word(), *argv]
        if argv and argv[0].lower() == "serve":
            # that word starts the network service, which is handed over before
            # ``main`` is called (contracts/pipeline.py) - not ``main``'s business
            argv[0] = "serving"
        run = kit.run_cli(argv)
        assert run.error is None, f"main({argv!r}) raised {run.error!r}"
        assert run.code in (0, 1, 2), f"main({argv!r}) returned {run.code!r}"
        assert TRACEBACK not in run.out + run.err
        if argv and argv[0].lower() not in ("build", "prompt", "check"):
            assert run.code == 2, f"main({argv!r}) returned {run.code}, expected 2 for an unknown command"
            assert run.err.strip()
