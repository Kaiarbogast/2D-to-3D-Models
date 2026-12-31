"""Property-based tests for the ``pipeline`` module (contracts/pipeline.py).

Central properties:

* ``build_piece`` / ``write_prompt``: for ANY input - a piece with or without
  items, asked the full or the short question - the call either returns a
  report that satisfies L1-L9 or raises one of the documented errors
  (``PipelineInputError``, or a stage's own error passed through unchanged) -
  never anything else.
* ``main``: whatever argument list it is given (random text, option soup,
  unicode, empty strings, huge values) it NEVER raises and never exits the
  interpreter; it returns 0, 1 or 2.

The stage functions are the recording stand-ins from conftest.py, except in
the ``main`` tests, which go through the real tool.
"""

from __future__ import annotations

import json
import os
import string
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from contracts.blender import BlenderError, BlenderInputError, BlenderNotFoundError, BlenderRunError
from contracts.common import RESERVED_NAMES, Sketch2PieceError, is_safe_name
from contracts.export import ExportFormat, ExportInputError, ExportIOError
from contracts.interpret import (
    InterpretInputError,
    InterpretResult,
    ModelConfig,
    ModelUnavailableError,
    Questions,
    RecipeSource,
)
from contracts.items import OUTFIT_FILE, Item, ItemsInputError, Outfit, Placement
from contracts.pipeline import (
    BASE_RECIPE_FILE,
    PROMPT_FILE,
    REGIONS_FILE,
    REPORT_FILE,
    SCHEMA_FILE,
    BlenderMode,
    BuildReport,
    BuildRequest,
    PipelineInputError,
    PromptReport,
    RecipeOrigin,
)
from contracts.recipe import BackMode, BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.shape import ShapeEmptyError, ShapeInputError
from contracts.sketch import SketchEmptyError, SketchInputError
from sketch2piece.pipeline import build_piece, main, write_prompt

_QUIET = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow, HealthCheck.data_too_large]
MANY = settings(max_examples=60, deadline=None, database=None, suppress_health_check=_QUIET)
SOME = settings(max_examples=30, deadline=None, database=None, suppress_health_check=_QUIET)
REAL_RUNS = settings(max_examples=10, deadline=None, database=None, suppress_health_check=_QUIET)

TRACEBACK = "Traceback (most recent call last)"


# --------------------------------------------------------------------------
# strategies
# --------------------------------------------------------------------------
_NAME_FIRST = string.ascii_letters + string.digits
safe_names = st.builds(
    lambda first, rest: first + rest,
    st.sampled_from(_NAME_FIRST),
    st.text(alphabet=_NAME_FIRST + "-_", max_size=30),
).filter(lambda name: name.upper() not in RESERVED_NAMES)  # CON, NUL, COM1 ... are refused

# one line of visible text, as a stage would word a warning
one_line = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs", "Zl", "Zp")), min_size=1, max_size=60
).map(str.strip).filter(bool)

colors = st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255))

parts = st.builds(
    Part,
    name=st.text(min_size=1, max_size=40),
    regions=st.lists(st.integers(1, 32), min_size=1, max_size=5, unique=True).map(tuple),
    build=st.sampled_from(Build),
    thickness=st.one_of(st.none(), st.sampled_from(Thickness)),
    thickness_scale=st.floats(0.1, 3.0),
    layer=st.sampled_from(Layer),
)


@st.composite
def tunings(draw) -> Tuning:
    height = draw(st.floats(5.0, 500.0))
    base_height = draw(st.one_of(st.none(), st.floats(0.5, min(100.0, 0.5 * height))))
    return Tuning(
        height_mm=height,
        base_height_mm=base_height,
        base_scale=draw(st.floats(0.5, 3.0)),
        thickness_scale=draw(st.floats(0.1, 3.0)),
        smooth=draw(st.integers(0, 10)),
        paint_outlines=draw(st.booleans()),
        mesh_step=draw(st.integers(1, 8)),
        texture_size=draw(st.sampled_from([256, 512, 1024, 2048, 4096, 300, 1999])),
    )


recipes = st.builds(
    Recipe,
    subject=st.text(max_size=80),
    style=st.sampled_from(Style),
    thickness=st.sampled_from(Thickness),
    base=st.sampled_from(BaseShape),
    base_color=st.one_of(st.none(), colors),
    back=st.sampled_from(BackMode),
    parts=st.lists(parts, max_size=4).map(tuple),
    tuning=tunings(),
)

format_tuples = st.lists(st.sampled_from(ExportFormat), unique=True, max_size=4).map(tuple)

item_ids = st.builds(
    lambda first, rest: first + rest,
    st.sampled_from(_NAME_FIRST),
    st.text(alphabet=_NAME_FIRST + "-_", max_size=12),
)
items = st.builds(
    Item,
    id=item_ids,
    placement=st.sampled_from(Placement),
    x=st.floats(-1.0, 2.0),
    y=st.floats(-1.0, 2.0),
    scale=st.floats(0.05, 4.0),
    rotate_deg=st.floats(-360.0, 360.0),
    flip=st.booleans(),
    thickness=st.one_of(st.none(), st.sampled_from(Thickness)),
    hidden=st.booleans(),
)
outfits = st.builds(
    Outfit,
    revision=st.integers(0, 500),
    items=st.lists(items, max_size=12, unique_by=lambda item: item.id).map(tuple),
)
"""Anything a piece may wear: nothing at all, items that are all put away,
up to the twelve a piece can carry."""

junk = st.one_of(
    st.none(),
    st.integers(),
    st.floats(allow_nan=True),
    st.booleans(),
    st.text(max_size=20),
    st.binary(max_size=20),
    st.lists(st.text(max_size=5), max_size=3),
    st.dictionaries(st.sampled_from(["sketch", "out_dir", "name", "analyze", "x"]), st.text(max_size=8), max_size=3),
    st.builds(object),
)

STAGE_ERRORS = [
    ("analyze", SketchInputError),
    ("analyze", SketchEmptyError),
    ("build_prompt", InterpretInputError),
    ("interpret", ModelUnavailableError),
    ("interpret", InterpretInputError),
    ("item_layers", ItemsInputError),
    ("analyze_layers", SketchInputError),
    ("analyze_layers", SketchEmptyError),
    ("dress", ItemsInputError),
    ("build_shape", ShapeEmptyError),
    ("build_shape", ShapeInputError),
    ("export", ExportIOError),
    ("export", ExportInputError),
]
ITEM_STEPS = ["item_layers", "analyze_layers", "dress"]


def route(from_file: bool, worn: bool) -> list[str]:
    """The functions ``build_piece`` calls up to and including export, in
    order (L1, L2, L9)."""
    return (
        ["analyze", "build_prompt"]
        + ([] if from_file else ["interpret"])
        + (ITEM_STEPS if worn else [])
        + ["build_shape", "export"]
    )


def pictures_for(folder: Path, outfit: Outfit) -> dict[str, Path]:
    """One picture path per item (the stand-ins never open them)."""
    return {item.id: folder / f"item {index}.png" for index, item in enumerate(outfit.items)}


def fresh(tmp_path: Path) -> Path:
    """A folder not used by any earlier example of the same test."""
    folder = tmp_path / f"case_{uuid.uuid4().hex[:10]}"
    folder.mkdir()
    return folder


def height_fits(recipe: Recipe, height) -> bool:
    if height is None:
        return True
    base = recipe.tuning.base_height_mm
    return base is None or base <= 0.5 * height


def overridden(recipe: Recipe, height, mesh_step) -> Recipe:
    """The recipe L3 says is used: the two overrides applied, the rest kept."""
    changes = {}
    if height is not None:
        changes["height_mm"] = height
    if mesh_step is not None:
        changes["mesh_step"] = mesh_step
    return recipe.model_copy(update={"tuning": recipe.tuning.model_copy(update=changes)}) if changes else recipe


# --------------------------------------------------------------------------
# build_piece
# --------------------------------------------------------------------------
@MANY
@given(
    description=st.text(max_size=200),
    name=safe_names,
    formats=format_tuples,
    height=st.one_of(st.none(), st.floats(5.0, 500.0)),
    mesh_step=st.one_of(st.none(), st.integers(1, 8)),
    sprite_frames=st.one_of(st.just(16), st.integers(0, 64)),
    textured=st.booleans(),
    recipe=recipes,
    from_file=st.booleans(),
    source=st.sampled_from(RecipeSource),
    reply=st.one_of(st.none(), st.text(max_size=300).filter(lambda s: s.strip() != "")),
    stage_warnings=st.lists(one_line, min_size=7, max_size=10, unique=True),
    mode=st.sampled_from(BlenderMode),
    found=st.booleans(),
    blender_error=st.one_of(st.none(), st.sampled_from([BlenderRunError, BlenderNotFoundError, BlenderInputError, BlenderError])),
    version=st.one_of(st.none(), st.just("4.5.3"), st.just("5.0.1")),
    outfit=st.one_of(st.just(Outfit()), outfits),
    questions=st.sampled_from(Questions),
)
def test_property_build_piece_report_or_documented_error(
    kit, sketch_file, tmp_path, description, name, formats, height, mesh_step, sprite_frames, textured, recipe,
    from_file, source, reply, stage_warnings, mode, found, blender_error, version, outfit, questions,
):
    case = fresh(tmp_path)
    world = kit.World()
    if not textured:
        world.use_mesh(kit.plain_mesh())
    # (numbered, so that no warning's words can be mistaken for another's)
    stage_warnings = [f"<{index}> {text}" for index, text in enumerate(stage_warnings)]
    world.analysis = kit.make_analysis(warnings=tuple(stage_warnings[:2]))
    world.interpret_result = InterpretResult(
        recipe=recipe, source=source, warnings=tuple(stage_warnings[2:3]), raw_response=reply
    )
    world.shape_result = world.shape_result.model_copy(update={"warnings": tuple(stage_warnings[3:4])})
    world.stacked_analysis = kit.make_stacked_analysis(warnings=tuple(stage_warnings[4:5]))
    world.dress_warnings = tuple(stage_warnings[5:6])
    world.export_warnings = tuple(stage_warnings[6:])
    worn = len(outfit.items) > 0
    world.blender_found = case / "blender-program" if found else None
    world.blender_version = version
    trouble = blender_error("STANDIN-BLENDER-TROUBLE") if blender_error is not None else None
    if trouble is not None:
        world.raise_in["finish_in_blender"] = trouble

    settings_ = dict(
        sketch=sketch_file, out_dir=case / "the piece", description=description, name=name,
        formats=formats, height_mm=height, mesh_step=mesh_step, sprite_frames=sprite_frames, blender=mode,
        outfit=outfit, item_pictures=pictures_for(case, outfit), model=ModelConfig(questions=questions),
    )
    if from_file:
        recipe_file = case / "recipe to use.json"
        recipe_file.write_bytes(recipe.model_dump_json(indent=2).encode("utf-8"))
        settings_["recipe_file"] = recipe_file
    request = BuildRequest(**settings_)

    expected_calls = route(from_file, worn)
    blender_runs = mode is not BlenderMode.OFF and found
    if mode is not BlenderMode.OFF:
        expected_calls.append("find_blender")
        if found:
            expected_calls.append("finish_in_blender")

    try:
        report = build_piece(request, world.deps())
    except PipelineInputError:
        assert not height_fits(recipe, height), "PipelineInputError for a request that is perfectly usable"
        assert not world.ran("build_shape")
        return
    except BlenderNotFoundError as error:
        if error is trouble:
            assert mode is BlenderMode.REQUIRE and blender_runs
        else:
            assert mode is BlenderMode.REQUIRE and not found
        assert (request.out_dir / REPORT_FILE).is_file(), "report.json must be written before the error is raised"
        return
    except BlenderError as error:
        assert mode is BlenderMode.REQUIRE and blender_runs and error is trouble
        assert (request.out_dir / REPORT_FILE).is_file(), "report.json must be written before the error is raised"
        return

    assert height_fits(recipe, height), "a recipe the height does not fit must be refused"
    assert not (mode is BlenderMode.REQUIRE and (not found or trouble is not None)), "REQUIRE must fail without Blender"
    assert world.names() == expected_calls

    # L2 / L3 / L9: the recipe that was used
    base = overridden(recipe, height, mesh_step)
    wanted = kit.standin_dressed(base) if worn else base
    assert report.recipe == wanted
    assert world.call("build_shape").args["recipe"] == wanted
    assert report.recipe_origin.value == ("file" if from_file else source.value)
    if worn:
        assert world.call("dress").args["recipe"] == base
        assert Recipe.model_validate_json((request.out_dir / BASE_RECIPE_FILE).read_bytes()) == base
        assert Outfit.model_validate_json((request.out_dir / OUTFIT_FILE).read_bytes()) == outfit
        assert tuple(world.call("analyze_layers").args["extras"]) == world.extras
    assert ("outfit" in report.files) is worn and ("base_recipe" in report.files) is worn

    # L1: the fourth argument, exactly when the short question is asked
    prompt_call = world.call("build_prompt")
    assert prompt_call.args["questions_given"] is (questions is not Questions.FULL)
    assert prompt_call.args["questions"] == questions

    # L4
    options = world.call("export").args["options"]
    assert options.basename == name and tuple(options.formats) == formats
    assert options.sprite_frames == sprite_frames
    assert options.preview is True and options.viewer is True
    assert ("sprites" in report.files) is (sprite_frames > 0)
    assert ("mtl" in report.files) is (textured and ExportFormat.OBJ in formats)
    if wanted.subject == "":
        assert options.title == name
    elif wanted.subject.strip() != "":
        # (blanks around the subject, or a subject of blanks only, are not judged)
        assert options.title.strip() == wanted.subject.strip()

    # L5
    if blender_runs:
        blender_options = world.call("finish_in_blender").args["options"]
        assert blender_options.blender_path == world.blender_found and blender_options.basename == name
    if mode is not BlenderMode.OFF and (not found or trouble is not None):
        assert any(w.startswith("blender:") for w in report.warnings)

    # L6 - L8
    kit.check_report(
        report, request, world,
        blender_ran=blender_runs and trouble is None,
        blender_failed=blender_runs and trouble is not None,
    )


@SOME
@given(not_a_request=junk, with_deps=st.booleans())
def test_property_build_piece_anything_but_a_request_raises_input_error(kit, not_a_request, with_deps):
    world = kit.World()
    with pytest.raises(PipelineInputError):
        build_piece(not_a_request, world.deps() if with_deps else None)
    with pytest.raises(PipelineInputError):
        write_prompt(not_a_request, world.deps() if with_deps else None)
    assert world.calls == []


@SOME
@given(not_deps=junk.filter(lambda value: value is not None))
def test_property_build_piece_anything_but_deps_raises_input_error(kit, make_request, not_deps):
    with pytest.raises(PipelineInputError):
        build_piece(make_request(), not_deps)
    with pytest.raises(PipelineInputError):
        write_prompt(make_request(), not_deps)


@MANY
@given(pick=st.sampled_from(STAGE_ERRORS), message=st.text(max_size=80), from_file=st.booleans(),
       outfit=st.one_of(st.just(Outfit()), outfits))
def test_property_stage_errors_always_pass_through_unchanged(kit, make_request, tmp_path, pick, message, from_file, outfit):
    stage, error_type = pick
    world = kit.World()
    trouble = error_type(message)
    world.raise_in[stage] = trouble
    case = fresh(tmp_path)
    settings_ = dict(outfit=outfit, item_pictures=pictures_for(case, outfit))
    if from_file:
        recipe_file = case / "saved.json"
        recipe_file.write_text(kit.standin_recipe().model_dump_json(), encoding="utf-8")
        settings_["recipe_file"] = recipe_file
    order = route(from_file, worn=len(outfit.items) > 0)
    if stage not in order:
        # that function is not called at all on this route, so nothing can fail there
        report = build_piece(make_request(**settings_), world.deps())
        assert isinstance(report, BuildReport)
        assert world.names() == order
        return
    with pytest.raises(Sketch2PieceError) as caught:
        build_piece(make_request(**settings_), world.deps())
    assert caught.value is trouble
    assert world.names() == order[: order.index(stage) + 1]


# --------------------------------------------------------------------------
# L7: no sentence twice
# --------------------------------------------------------------------------
_STOCK_SENTENCES = [
    "the outline does not quite join up",
    "The outline does not quite join up",
    "the outline does not quite join up.",
    "item 2 has nothing to show",
    "item 3 has nothing to show",
    "sketch: the outline does not quite join up",
    "items: nothing of 'cape_2' is visible",
    "x",
]
"""A small stock, so that the stages keep saying the same things - and things
that only look the same."""
stage_warnings_lists = st.lists(st.one_of(st.sampled_from(_STOCK_SENTENCES), one_line), max_size=5).map(tuple)
"""What one stage warns about: a few sentences, repeats included."""


@MANY
@given(
    own=stage_warnings_lists,
    reply=stage_warnings_lists,
    stacked=stage_warnings_lists,
    dressed=stage_warnings_lists,
    shaped=stage_warnings_lists,
    exported=stage_warnings_lists,
    worn=st.booleans(),
    from_file=st.booleans(),
    blender=st.sampled_from(["off", "not found", "fails", "works"]),
)
@example(
    own=("x", "x"), reply=("x",), stacked=("x", "the outline does not quite join up", "x"), dressed=("x", "x"),
    shaped=("x",), exported=("x", "x"), worn=True, from_file=False, blender="off",
)
@example(
    own=("the outline does not quite join up",), reply=(), stacked=("the outline does not quite join up",),
    dressed=(), shaped=(), exported=(), worn=True, from_file=True, blender="not found",
)
@example(
    own=("x", "The outline does not quite join up", "x"), reply=("x", "x"), stacked=("x",), dressed=("x",),
    shaped=("x", "x", "x"), exported=("x",), worn=False, from_file=False, blender="fails",
)
def test_property_L7_the_report_lists_the_stage_order_list_without_later_repeats(
    kit, sketch_file, tmp_path, own, reply, stacked, dressed, shaped, exported, worn, from_file, blender
):
    """Whatever the stages warn about, and however often they say the same
    thing: ``BuildReport.warnings`` is the list of all their warnings in the
    order the steps ran, each with its stage's prefix, with every later
    repeat of a sentence already collected (prefix included) left out - and
    report.json lists the same."""
    case = fresh(tmp_path)
    world = kit.World()
    for step, warnings in (("analyze", own), ("interpret", reply), ("analyze_layers", stacked), ("dress", dressed),
                           ("build_shape", shaped), ("export", exported)):
        world.say(step, warnings)
    outfit = kit.standin_outfit() if worn else Outfit()
    settings_ = dict(
        sketch=sketch_file, out_dir=case / "the piece", name="piece", outfit=outfit,
        item_pictures=pictures_for(case, outfit), blender=BlenderMode.OFF if blender == "off" else BlenderMode.AUTO,
    )
    if from_file:
        recipe_file = case / "saved.json"
        recipe_file.write_text(kit.standin_recipe().model_dump_json(), encoding="utf-8")
        settings_["recipe_file"] = recipe_file
    world.blender_found = None if blender in ("off", "not found") else case / "blender-program"
    if blender == "fails":
        world.raise_in["finish_in_blender"] = BlenderRunError("STANDIN-BLENDER-TROUBLE")
    request = BuildRequest(**settings_)

    report = build_piece(request, world.deps())

    assert len(set(report.warnings)) == len(report.warnings), f"a warning is listed twice: {report.warnings!r}"
    got = kit.said(report.warnings)
    # Blender's own word (L5) comes last and is not a stage's sentence
    of_blender = [pair for pair in got if pair[0] == "blender"]
    if blender in ("not found", "fails"):
        assert len(of_blender) >= 1 and got[-len(of_blender):] == of_blender, report.warnings
    if of_blender:
        assert got[-len(of_blender):] == of_blender, f"a 'blender:' warning that is not at the end: {report.warnings!r}"
        got = got[: -len(of_blender)]
    allowed = kit.warnings_by_the_book(world, worn=worn, interpreted=not from_file)
    assert got in allowed, f"reported: {got!r}\nby the rule: {allowed[0]!r}"
    data = json.loads(kit.read_text(request.out_dir / REPORT_FILE))
    assert list(data["warnings"]) == list(report.warnings), "report.json must list what the report lists"


# --------------------------------------------------------------------------
# recipe files
# --------------------------------------------------------------------------
@SOME
@given(recipe=recipes, height=st.one_of(st.none(), st.floats(5.0, 500.0)), mesh_step=st.one_of(st.none(), st.integers(1, 8)),
       layout=st.sampled_from(["compact", "indented", "sorted", "ascii"]))
def test_property_valid_recipes_survive_the_recipe_file_route(kit, make_request, tmp_path, recipe, height, mesh_step, layout):
    """L2 + L3 + L6: file -> build -> recipe.json is a lossless round trip."""
    recipe_file = fresh(tmp_path) / "recipe.json"
    data = json.loads(recipe.model_dump_json())
    text = {
        "compact": recipe.model_dump_json(),
        "indented": recipe.model_dump_json(indent=4),
        "sorted": json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1),
        "ascii": json.dumps(data, ensure_ascii=True),
    }[layout]
    recipe_file.write_bytes(text.encode("utf-8"))
    world = kit.World()
    request = make_request(recipe_file=recipe_file, height_mm=height, mesh_step=mesh_step)
    if not height_fits(recipe, height):
        with pytest.raises(PipelineInputError):
            build_piece(request, world.deps())
        return
    report = build_piece(request, world.deps())
    wanted = overridden(recipe, height, mesh_step)
    assert report.recipe == wanted
    assert report.recipe_origin is RecipeOrigin.FILE
    assert not world.ran("interpret")
    kit.check_report(report, request, world)


_json_values = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6), st.floats(allow_nan=False, allow_infinity=False),
              st.text(max_size=12), st.sampled_from(["figure", "pawn", "token", "thin", "disc", "mirror", "skip"])),
    lambda children: st.one_of(st.lists(children, max_size=3), st.dictionaries(st.text(max_size=8), children, max_size=3)),
    max_leaves=8,
)
_recipe_like = st.dictionaries(
    st.one_of(
        st.sampled_from(["version", "subject", "style", "thickness", "base", "base_color", "back", "parts", "tuning"]),
        st.text(max_size=10),
    ),
    _json_values,
    max_size=5,
)
_file_contents = st.one_of(
    st.binary(max_size=120),
    st.text(max_size=120).map(lambda s: s.encode("utf-8")),
    _json_values.map(lambda v: json.dumps(v).encode("utf-8")),
    _recipe_like.map(lambda v: json.dumps(v).encode("utf-8")),
    recipes.map(lambda r: r.model_dump_json().encode("utf-8")),
).filter(lambda raw: not raw.startswith(b"\xef\xbb\xbf"))  # a byte-order mark: not for us to judge


def _reads_as_recipe(raw: bytes):
    """(strict, lenient): the recipe as the two natural ways of reading the
    file give it, or None where that way refuses the file."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, None
    try:
        strict = Recipe.model_validate_json(text)
    except ValueError:
        strict = None
    try:
        lenient = Recipe.model_validate(json.loads(text))
    except (ValueError, RecursionError):
        lenient = None
    return strict, lenient


@MANY
@given(raw=_file_contents)
@example(raw=b"")
@example(raw=b"{}")
@example(raw=b"null")
@example(raw=b'{"style": "pawn"')
@example(raw=b'{"stile": "pawn"}')
@example(raw=b"\xff\xfe\xfd")
@example(raw=b'{"tuning": {"height_mm": 10, "base_height_mm": 9}}')
@example(raw=b'{"tuning": {"mesh_step": 4, "texture_size": 512}}')
@example(raw=b'{"tuning": {"mesh_step": 0}}')
@example(raw=b'{"tuning": {"mesh_step": 9}}')
@example(raw=b'{"tuning": {"texture_size": 100}}')
def test_property_any_recipe_file_content_gives_a_report_or_input_error(kit, make_request, tmp_path, raw):
    recipe_file = fresh(tmp_path) / "recipe.json"
    recipe_file.write_bytes(raw)
    world = kit.World()
    strict, lenient = _reads_as_recipe(raw)
    try:
        report = build_piece(make_request(recipe_file=recipe_file), world.deps())
    except PipelineInputError:
        assert strict is None or lenient is None, "a file holding a valid recipe was refused"
        return
    assert isinstance(report, BuildReport)
    assert strict is not None or lenient is not None, "a file that is not a valid recipe was accepted"
    assert report.recipe in [r for r in (strict, lenient) if r is not None]
    assert report.recipe_origin is RecipeOrigin.FILE


# --------------------------------------------------------------------------
# write_prompt
# --------------------------------------------------------------------------
@SOME
@given(description=st.text(max_size=300), name=safe_names, mode=st.sampled_from(BlenderMode),
       outfit=st.one_of(st.just(Outfit()), outfits), questions=st.sampled_from(Questions), item_functions=st.booleans())
def test_property_write_prompt_any_description(
    kit, sketch_file, tmp_path, description, name, mode, outfit, questions, item_functions
):
    world = kit.World()
    case = fresh(tmp_path)
    request = BuildRequest(
        sketch=sketch_file, out_dir=case / "question", description=description, name=name, blender=mode,
        outfit=outfit, item_pictures=pictures_for(case, outfit), model=ModelConfig(questions=questions),
    )
    report = write_prompt(request, world.deps(item_functions=item_functions))
    assert isinstance(report, PromptReport)
    assert world.names() == ["analyze", "build_prompt"], "an outfit is ignored: only the piece's own drawing is read"
    call = world.call("build_prompt")
    assert call.args["description"] == description
    assert call.args["questions_given"] is (questions is not Questions.FULL)
    assert call.args["questions"] == questions
    kit.check_prompt_report(report, request, world)
    assert not (request.out_dir / OUTFIT_FILE).exists() and not (request.out_dir / BASE_RECIPE_FILE).exists()


# --------------------------------------------------------------------------
# what a request may wear
# --------------------------------------------------------------------------
@MANY
@given(outfit=outfits, drop=st.integers(0, 11), extra=st.one_of(st.none(), item_ids), as_text=st.booleans())
def test_property_a_request_takes_exactly_one_picture_per_item(tmp_path, outfit, drop, extra, as_text):
    """BuildRequest: ``item_pictures`` must name exactly the items of the
    outfit - hidden ones included, no others."""
    pictures = pictures_for(tmp_path, outfit)
    if as_text:
        pictures = {item_id: str(path) for item_id, path in pictures.items()}
    good = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=pictures)
    assert good.outfit == outfit
    assert set(good.item_pictures) == {item.id for item in outfit.items}
    assert all(isinstance(path, Path) for path in good.item_pictures.values())

    if outfit.items:
        left_out = outfit.items[drop % len(outfit.items)].id
        fewer = {item_id: path for item_id, path in pictures.items() if item_id != left_out}
        with pytest.raises(ValidationError) as caught:
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=fewer)
        assert left_out in str(caught.value)
    if extra is not None and extra not in pictures:
        more = {**pictures, extra: tmp_path / "one too many.png"}
        with pytest.raises(ValidationError) as caught:
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=more)
        assert extra in str(caught.value)


# --------------------------------------------------------------------------
# main - never raises, never exits, returns 0, 1 or 2
# --------------------------------------------------------------------------
OPTIONS = [
    "--sketch", "--desc", "--desc-file", "--out", "--name", "--model", "--model-name", "--model-url",
    "--response", "--no-image", "--api-key-env", "--strict-model", "--think", "--recipe", "--height", "--work-size",
    "--mesh-step", "--sprites", "--formats", "--blender", "--blender-path", "--help", "-h", "--version", "--", "-",
    "--sketch=", "--height=1e999", "--mesh-step=0", "--sprites=-1", "--think=yes",
    "--questions", "--item", "--questions=maybe", "--item=", "--item=,x=1",
]
COMMANDS = ["build", "prompt", "check", "Build", "", "help", "--help"]
# values that never name a real drawing and never point outside the (temporary) current folder
_relative_garbage = st.text(
    alphabet=st.characters(blacklist_characters="\\/:\x00", blacklist_categories=("Cs",)), max_size=30
)
_values = st.one_of(
    _relative_garbage,
    st.sampled_from(["", " ", "0", "-1", "1e999", "nan", "inf", "9" * 400, "none", "file", "ollama", "openai",
                     "auto", "off", "require", "glb", "glb,stl", "glb,,", ",", "x" * 5000, "\u30c9\u30e9\u30b4\u30f3",
                     "no such file.png", "http://", "http://127.0.0.1:1", "piece", "..", ".",
                     "full", "basic", "no such item.png,placement=beside,x=0.85", "a.png,x=1e999", ",,,", "=,=",
                     "a.png,id=", "a.png,flip=maybe,hidden=", "x=1"]),
    st.integers(-10**12, 10**12).map(str),
    st.floats(allow_nan=True, allow_infinity=True).map(str),
)


def call_main(kit, argv):
    run = kit.run_cli(argv)
    assert run.error is None, f"main({argv!r}) raised {run.error!r}"
    assert type(run.code) is int and run.code in (0, 1, 2), f"main({argv!r}) returned {run.code!r}"
    assert TRACEBACK not in run.out and TRACEBACK not in run.err, f"main({argv!r}) printed a traceback"
    return run


@MANY
@given(argv=st.lists(st.text(max_size=40), max_size=8))
@example(argv=[])
@example(argv=[""])
@example(argv=["--"])
@example(argv=["-"])
@example(argv=["build", ""])
@example(argv=["\x00"])
@example(argv=["build", "--sketch", "\x00"])
@example(argv=["x" * 100000])
def test_property_main_any_list_of_strings_returns_0_1_or_2(kit, argv):
    if argv and argv[0] == "serve":
        return  # the network service: handed over before ``main`` is called, so ``main`` never sees it
    call_main(kit, argv)


@MANY
@given(
    command=st.sampled_from(COMMANDS),
    pieces=st.lists(st.one_of(st.sampled_from(OPTIONS), _values, st.tuples(st.sampled_from(OPTIONS), _values)), max_size=10),
)
def test_property_main_option_soup_returns_0_1_or_2(kit, command, pieces):
    argv = [command] if command else []
    for piece in pieces:
        argv.extend(piece if isinstance(piece, tuple) else [piece])
    call_main(kit, argv)


@SOME
@given(
    command=st.sampled_from(["build", "prompt"]),
    sketch=st.sampled_from(["missing", "folder", "words", "empty-file", "empty-text"]),
    extras=st.lists(
        st.tuples(st.sampled_from(["--desc", "--name", "--out", "--work-size", "--mesh-step", "--sprites"]), _values), max_size=3
    ),
)
def test_property_main_unusable_sketch_never_builds(kit, tmp_path, command, sketch, extras):
    """Without a readable drawing nothing can be built: never 0, never a crash."""
    case = fresh(tmp_path)
    if sketch == "missing":
        given_sketch = str(case / "no such drawing.png")
    elif sketch == "folder":
        given_sketch = str(case)
    elif sketch == "words":
        (case / "words.png").write_text("only words here\n" * 10, encoding="utf-8")
        given_sketch = str(case / "words.png")
    elif sketch == "empty-file":
        (case / "empty.png").write_bytes(b"")
        given_sketch = str(case / "empty.png")
    else:
        given_sketch = ""
    argv = [command, "--sketch", given_sketch, "--out", str(case / "out")]
    for option, value in extras:
        argv += [option, value]
    if command == "build":
        argv += ["--blender", "off"]
    run = call_main(kit, argv)
    assert run.code != 0, f"main({argv!r}) reported success without a drawing"


_harmless = st.one_of(
    st.tuples(st.just("--desc"), st.text(max_size=60).filter(lambda s: not s.startswith("-"))),
    st.tuples(st.just("--name"), st.one_of(safe_names, _relative_garbage.filter(lambda s: not s.startswith("-")))),
    st.tuples(st.just("--height"), st.sampled_from(["5", "40", "62.5", "500", "4.9", "501", "0", "-3", "tall", "nan", "1e999"])),
    st.tuples(st.just("--formats"), st.sampled_from(["glb", "stl", "glb,stl", "obj,ply", "glb,stl,ply,obj", "fbx", "", ",", "glb,"])),
    st.tuples(st.just("--work-size"), st.sampled_from(["16", "24", "32", "15", "0", "-8", "abc", "513", "99999"])),
    st.tuples(st.just("--model"), st.sampled_from(["none", "banana", ""])),
    st.tuples(st.just("--no-image")),
    st.tuples(st.just("--strict-model")),
    st.tuples(st.just("--think")),
    st.tuples(st.just("--mesh-step"), st.sampled_from(["1", "2", "4", "8", "0", "9", "-1", "2.5", "coarse", ""])),
    st.tuples(st.just("--sprites"), st.sampled_from(["0", "1", "2", "3", "-1", "65", "1e3", "lots", ""])),
    st.tuples(st.just("--name"), st.sampled_from(["CON", "nul", "com1", "LPT9", "piece\n", "con_1"])),
    st.tuples(st.just("--recipe"), st.just("no such recipe.json")),
    st.tuples(st.just("--questions"), st.sampled_from(["full", "basic", "maybe", ""])),
    # "@sword" stands for a real item picture (see the test)
    st.tuples(st.just("--item"), st.sampled_from([
        "@sword", "@sword,placement=beside,x=0.8,y=0.4,scale=0.6,rotate=20", "@sword,hidden=true", "@sword,id=blade,flip=true",
        "@sword,placement=above", "@sword,x=far", "@sword,scale=0", "@sword,colour=red", "@sword,id=has space",
        "no such item.png", "no such item.png,placement=beside", ",x=1", "",
    ])),
)


# the values of the sampled lists above that are plainly outside what the
# contract allows (borderline spellings such as "glb," are not judged)
INVALID_VALUES = {
    "--height": ("4.9", "501", "0", "-3", "tall", "nan", "1e999"),
    "--mesh-step": ("0", "9", "-1", "2.5", "coarse", ""),
    "--sprites": ("-1", "65", "1e3", "lots", ""),
    "--work-size": ("15", "0", "-8", "abc", "513", "99999"),
    "--formats": ("fbx",),
    "--model": ("banana", ""),
    "--questions": ("maybe", ""),
    "--item": (
        "@sword,placement=above", "@sword,x=far", "@sword,scale=0", "@sword,colour=red", "@sword,id=has space",
        "no such item.png", "no such item.png,placement=beside", ",x=1", "",
    ),
}


@REAL_RUNS
@given(extras=st.lists(_harmless, max_size=4))
def test_property_main_real_sketch_with_any_options_returns_0_1_or_2(kit, sketch_file, item_files, tmp_path, extras):
    """With a real drawing: every combination of option values either builds
    the piece (0, and then the report is there) or is refused (1 or 2)."""
    out = fresh(tmp_path) / "piece"
    argv = ["build", "--sketch", str(sketch_file), "--work-size", "32"]
    if not any(extra[0] == "--sprites" for extra in extras):
        argv += ["--sprites", "0"]  # no sprite sheet unless an example asks for one: keeps the real runs quick
    for extra in extras:
        argv.extend(part.replace("@sword", str(item_files["sword"])) for part in extra)
    # last word wins: Blender stays off and the files stay in the temporary folder
    argv += ["--out", str(out), "--blender", "off"]
    run = call_main(kit, argv)
    # options that were given exactly once (what a repeated option means is not for us to judge)
    counts = {}
    for extra in extras:
        counts[extra[0]] = counts.get(extra[0], 0) + 1
    given = {extra[0]: extra[1] for extra in extras if len(extra) == 2 and counts[extra[0]] == 1}
    invalid = [option for option, bad in INVALID_VALUES.items() if given.get(option) in bad]
    if given.get("--name") and not is_safe_name(given["--name"]):
        invalid.append("--name")
    if run.code == 0:
        assert not invalid, f"a piece was built although {invalid} had an invalid value: {argv!r}"
        report = kit.load_report(out)
        assert report["blender_used"] is False
        for key, path in report["files"].items():
            assert Path(path).is_file(), key
        # what was built is what was asked for
        if "--mesh-step" in given:
            assert report["recipe"]["tuning"]["mesh_step"] == int(given["--mesh-step"])
        if "--sprites" in given:
            assert ("sprites" in report["files"]) is (given["--sprites"] != "0")
            assert ("sprites_meta" in report["files"]) is (given["--sprites"] != "0")
        if "--height" in given and "--item" not in counts:
            # (with an item the piece may be built taller than asked: the item is extra)
            assert report["recipe"]["tuning"]["height_mm"] == float(given["--height"])
        # a piece has an outfit and a recipe of its own exactly when it wears something
        assert ("outfit" in report["files"]) is ("--item" in counts), argv
        assert ("base_recipe" in report["files"]) is ("--item" in counts), argv
        if "--item" in given:
            worn = Outfit.model_validate_json((out / OUTFIT_FILE).read_bytes())
            assert len(worn.items) == 1
            assert worn.items[0].id == ("blade" if "id=blade" in given["--item"] else "sword")
            assert worn.items[0].hidden is ("hidden=true" in given["--item"])
    else:
        assert run.err.strip(), "a refused command must say why on standard error"
        if invalid:
            assert run.code == 2, f"an invalid value for {invalid} must give 2, not {run.code}: {argv!r}"


# --------------------------------------------------------------------------
# main - "prompt --questions" (revision 3.1)
# --------------------------------------------------------------------------
@REAL_RUNS
@given(value=st.one_of(st.sampled_from(["full", "basic", "full", "basic"]), _values),
       words=st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs")), max_size=60).filter(lambda s: not s.startswith("-")))
@example(value="basic", words="")
@example(value="full", words="a dragon")
@example(value="maybe", words="a dragon")
@example(value="", words="a dragon")
def test_property_main_prompt_with_any_questions_value(kit, sketch_file, tmp_path, value, words):
    """``prompt --questions X``: the short question for ``basic``, the full
    one for ``full``, and 2 - nothing else - for anything else."""
    out = fresh(tmp_path) / "question"
    argv = ["prompt", "--sketch", str(sketch_file), "--work-size", "32", "--desc", words, "--out", str(out),
            "--questions", value]
    run = call_main(kit, argv)
    if value in ("full", "basic"):
        assert run.code == 0, f"main({argv!r}) returned {run.code}: {run.err[-300:]}"
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (out / name).is_file() and (out / name).stat().st_size > 0, name
        schema = json.loads((out / SCHEMA_FILE).read_bytes().decode("utf-8-sig"))
        wanted = {"style", "thickness", "base"} if value == "basic" else {"subject", "style", "thickness", "base", "back", "parts"}
        assert set(schema["properties"]) == wanted
    elif value.strip().lower() not in ("full", "basic"):  # (another spelling of the two words is not judged)
        assert run.code == 2, f"--questions {value!r} must give 2, not {run.code}"
        assert run.err.strip(), "a refused command must say why on standard error"


# --------------------------------------------------------------------------
# main - the id of an item that was given none (revision 3.1)
# --------------------------------------------------------------------------
_ID_CHARACTERS = frozenset(string.ascii_letters + string.digits + "-_")


def default_id_by_the_book(file_name: str) -> str:
    """contracts/pipeline.py, ``--item``: "the file name without ending, with
    every character that is not a letter, digit, '-' or '_' replaced by '_',
    any '_' and '-' at the start dropped, and cut to 40 characters; "item" if
    nothing usable is left"."""
    stem = Path(file_name).stem
    cleaned = "".join(ch if ch in _ID_CHARACTERS else "_" for ch in stem).lstrip("_-")
    return cleaned[:40] or "item"


# What people put into file names - everything a file name may hold on every
# operating system, except the comma and '=' that separate an item's settings.
_FILE_NAME_CHARACTERS = (
    string.ascii_letters + string.digits + "____----    ...()[]{}!#$%&'+;@^~`"
    + "\u00e9\u00fc\u00df\u00f1\u00c5\u0436\u0434\u5263\u30c9\u30e9\u03b1"
)
file_stems = st.text(alphabet=_FILE_NAME_CHARACTERS, min_size=1, max_size=64).filter(
    lambda stem: stem.strip(".") != ""  # (what the "ending" of a name made of dots is, is not for us to judge)
    and stem.split(".")[0].strip().upper() not in RESERVED_NAMES  # CON.png, nul.png ... are not files on Windows
)


@REAL_RUNS
@given(stems=st.lists(file_stems, min_size=1, max_size=8,
                      unique_by=(lambda stem: default_id_by_the_book(stem + ".png").lower(), lambda stem: stem.lower())))
@example(stems=["_sword", "---", "my sword", "my.best.sword", "s" * 60])
@example(stems=["__" + "k" * 58, "-" * 50 + "x", " ", "(1", "0"])
def test_property_main_default_item_ids_follow_the_rule(kit, sketch_file, item_files, tmp_path, stems):
    """Whatever the item pictures are called: each item that was given no id
    gets exactly the id the rule makes from its file name - an id an item can
    have - and the piece is built."""
    case = fresh(tmp_path)
    picture_bytes = item_files["sword"].read_bytes()
    argv = ["build", "--sketch", str(sketch_file), "--work-size", "32", "--sprites", "0", "--blender", "off",
            "--formats", "glb", "--out", str(case / "piece")]
    wanted = []
    for stem in stems:
        picture = case / "items" / f"{stem}.png"
        picture.parent.mkdir(parents=True, exist_ok=True)
        picture.write_bytes(picture_bytes)
        argv += ["--item", f"{picture},hidden=true"]
        wanted.append(default_id_by_the_book(picture.name))
    run = call_main(kit, argv)
    assert run.code == 0, f"main returned {run.code} for the item pictures {stems!r}: {run.err[-300:]}"
    worn = Outfit.model_validate_json((case / "piece" / OUTFIT_FILE).read_bytes())
    assert [item.id for item in worn.items] == wanted, stems
    for item in worn.items:
        assert 1 <= len(item.id) <= 40 and item.id[0] in string.ascii_letters + string.digits
