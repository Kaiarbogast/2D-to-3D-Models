"""The conductor: runs the stages in order and saves one folder per piece.

Private implementation behind ``sketch2piece.pipeline.build_piece`` and
``sketch2piece.pipeline.write_prompt`` (contract: ``contracts/pipeline.py``).

This file does no image work, no AI work and no geometry.  It calls the other
modules - only through the functions their contracts name - checks what comes
back, writes the pipeline's own small files (recipe.json, regions.png,
prompt.txt, reply_schema.json, response.txt, report.json - and, for a piece
that wears items, base_recipe.json and outfit.json) and collects warnings and
timings.
"""

from __future__ import annotations

import errno
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from contracts.blender import BlenderError, BlenderNotFoundError, BlenderOptions, BlenderResult
from contracts.export import ExportOptions, ExportResult
from contracts.interpret import InterpretResult, PromptBundle, Questions
from contracts.items import OUTFIT_FILE, DressResult
from contracts.pipeline import (
    BASE_RECIPE_FILE,
    PROMPT_FILE,
    RECIPE_FILE,
    REGIONS_FILE,
    REPORT_FILE,
    RESPONSE_FILE,
    SCHEMA_FILE,
    BlenderMode,
    BuildReport,
    BuildRequest,
    Deps,
    PipelineError,
    PipelineInputError,
    PromptReport,
    RecipeOrigin,
)
from contracts.recipe import Recipe
from contracts.shape import ShapeResult
from contracts.sketch import SketchAnalysis, SketchLayer

from ._explain import explain_validation, one_line

__all__ = ["build_piece", "write_prompt", "default_deps"]

MAX_RECIPE_FILE_BYTES = 2_000_000
"""A recipe is a few hundred characters; anything this big is not a recipe."""


# --------------------------------------------------------------------------
# The real modules, looked up only at the moment they are needed
# --------------------------------------------------------------------------
def _real(module_name: str, function_name: str) -> Callable[..., Any]:
    """A function that loads ``module_name.function_name`` when first called.

    Loading late keeps this package importable (and usable with stand-in
    Deps) even if another module is missing or broken; a build that does not
    need the broken module still works.  A module that cannot be loaded
    raises PipelineError; whatever the real function raises passes through.
    """

    def call(*args: Any) -> Any:
        try:
            function = getattr(importlib.import_module(module_name), function_name)
        except Exception as exc:  # missing module, broken import, missing name
            part = module_name.rsplit(".", 1)[-1]
            raise PipelineError(
                f"The '{part}' part of sketch2piece could not be loaded "
                f"({type(exc).__name__}: {one_line(exc, 200)})."
            ) from exc
        return function(*args)

    call.__name__ = function_name
    call.__qualname__ = function_name
    return call


def default_deps() -> Deps:
    """The real modules as a Deps, wired through their public entry points.

    Inputs: none.  Output: a Deps whose functions import the real module the
    first time they are called (nothing is imported here).  The three
    functions that only a piece with items needs are left at None, which
    means "the real one"; they are looked up by ``_item_stage`` only when a
    request has items.  Never raises.
    """
    return Deps(
        analyze=_real("sketch2piece.sketch", "analyze"),
        build_prompt=_real("sketch2piece.interpret", "build_prompt"),
        interpret=_real("sketch2piece.interpret", "interpret"),
        build_shape=_real("sketch2piece.shape", "build"),
        export=_real("sketch2piece.export", "export"),
        find_blender=_real("sketch2piece.blender", "find_blender"),
        finish_in_blender=_real("sketch2piece.blender", "finish"),
    )


# --------------------------------------------------------------------------
# Checking what comes in
# --------------------------------------------------------------------------
def _check_arguments(request: object, deps: object) -> tuple[BuildRequest, Deps]:
    """Reject anything that is not a BuildRequest / a Deps (or None)."""
    if not isinstance(request, BuildRequest):
        raise PipelineInputError(
            f"The request must be a BuildRequest, but a {type(request).__name__} was given."
        )
    if deps is None:
        return request, default_deps()
    if not isinstance(deps, Deps):
        raise PipelineInputError(f"deps must be None or a Deps, but a {type(deps).__name__} was given.")
    return request, deps


def _stage(deps: Deps, name: str) -> Callable[..., Any]:
    """The function ``deps.<name>``, or PipelineInputError if it is not callable."""
    function = getattr(deps, name, None)
    if not callable(function):
        raise PipelineInputError(f"deps.{name} must be a function, but it is a {type(function).__name__}.")
    return function


# The functions only a piece with items needs, and where the real ones live.
_ITEM_FUNCTIONS = {
    "analyze_layers": ("sketch2piece.sketch", "analyze_layers"),
    "item_layers": ("sketch2piece.items", "item_layers"),
    "dress": ("sketch2piece.items", "dress"),
}


def _item_stage(deps: Deps, name: str) -> Callable[..., Any]:
    """One of the three item functions: ``deps.<name>``, or the real one when
    that is None.  Called only for a request that has items, so the real
    module is never loaded for a plain piece.  Anything else that is not
    callable raises PipelineInputError."""
    function = getattr(deps, name, None)
    if function is None:
        return _real(*_ITEM_FUNCTIONS[name])
    if not callable(function):
        raise PipelineInputError(
            f"deps.{name} must be a function or None, but it is a {type(function).__name__}."
        )
    return function


def _ask_for_prompt(deps: Deps, request: BuildRequest, analysis: SketchAnalysis) -> PromptBundle:
    """Call ``build_prompt`` the way rule L1 says: with three arguments for
    the full question, and with the model's ``questions`` as a fourth one
    when a shorter question is asked."""
    build_prompt = _stage(deps, "build_prompt")
    questions = request.model.questions
    if questions == Questions.FULL:
        made = build_prompt(request.description, analysis, True)
    else:
        made = build_prompt(request.description, analysis, True, questions)
    return _expect(made, PromptBundle, "interpret")


def _expect(value: Any, kind: type, stage: str) -> Any:
    """Return ``value`` if it is the type its contract promises, else PipelineError."""
    if not isinstance(value, kind):
        raise PipelineError(
            f"The {stage} step returned a {type(value).__name__} instead of a {kind.__name__}. "
            "This is a fault inside the tool, not in your sketch."
        )
    return value


def _reason(exc: BaseException) -> str:
    """The short human reason inside an OSError (or any exception)."""
    return one_line(getattr(exc, "strerror", None) or exc, 200) or type(exc).__name__


# --------------------------------------------------------------------------
# The output folder and the pipeline's own files
# --------------------------------------------------------------------------
def _plan_out_dir(raw: object) -> Path:
    """Make the folder path absolute and refuse it if it (or a parent) is a file.

    Nothing is created here.  A request that already holds an absolute path
    keeps exactly that path.
    """
    try:
        out_dir = _absolute(raw)
    except (OSError, ValueError, TypeError) as exc:
        raise PipelineInputError(f"The output folder {raw!r} is not a usable folder name ({_reason(exc)}).") from exc
    probe = out_dir
    while True:
        if os.path.lexists(probe):
            if not os.path.isdir(probe):
                if probe == out_dir:
                    raise PipelineInputError(
                        f"The output folder '{out_dir}' already exists as a file. "
                        "Choose a different folder, or move that file away."
                    )
                raise PipelineInputError(
                    f"The output folder '{out_dir}' cannot be made because '{probe}' is a file, not a folder."
                )
            break
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return out_dir


def _create_out_dir(out_dir: Path) -> None:
    """Create the folder (with parents) if it is missing."""
    try:
        os.makedirs(out_dir, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as exc:
        raise PipelineInputError(
            f"The output folder '{out_dir}' cannot be made because something with that name is a file."
        ) from exc
    except ValueError as exc:
        raise PipelineInputError(f"The output folder '{out_dir}' is not a usable folder name ({_reason(exc)}).") from exc
    except OSError as exc:
        bad_name = getattr(exc, "winerror", None) == 123 or exc.errno in (errno.EINVAL, errno.ENAMETOOLONG)
        if bad_name:
            raise PipelineInputError(
                f"The output folder '{out_dir}' is not a usable folder name ({_reason(exc)})."
            ) from exc
        raise PipelineError(f"The output folder '{out_dir}' could not be created ({_reason(exc)}).") from exc


def _write(path: Path, data: bytes) -> Path:
    """Write one of the pipeline's own files, replacing an older one in one step.

    The bytes go to a temporary name in the same folder first, so a half
    written file never takes the place of a good one.  If that route fails
    the file is written directly.  A file that cannot be written at all
    raises PipelineError.
    """
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp, "wb") as handle:
            handle.write(data)
        for attempt in range(3):
            try:
                os.replace(temp, path)
                return path
            except PermissionError:
                # Windows: a virus scanner or viewer may hold the old file for a moment.
                if attempt == 2:
                    raise
                time.sleep(0.05)
    except OSError:
        try:
            os.remove(temp)
        except OSError:
            pass
    try:
        with open(path, "wb") as handle:
            handle.write(data)
    except OSError as exc:
        raise PipelineError(
            f"Could not write {path.name} in '{path.parent}' ({_reason(exc)}). Check that the folder "
            "can be written to and that the file is not open in another program."
        ) from exc
    return path


def _utf8(text: str) -> bytes:
    """Text as UTF-8 bytes, exactly as it is (no line-ending changes)."""
    return text.encode("utf-8", errors="replace")


def _prompt_text(prompt: PromptBundle) -> str:
    """The content of prompt.txt: both texts of the prompt, word for word."""
    return (
        "sketch2piece - the question for an AI model\n"
        "The text under SYSTEM and under USER is exactly what a model is given.\n"
        f"The picture that goes with it is {REGIONS_FILE}; the answer format is {SCHEMA_FILE}.\n"
        "\n"
        "=== SYSTEM ===\n"
        f"{prompt.system}\n"
        "\n"
        "=== USER ===\n"
        f"{prompt.user}\n"
        "\n"
        "=== END ===\n"
    )


def _write_prompt_files(out_dir: Path, prompt: PromptBundle) -> dict[str, Path]:
    """Write prompt.txt, regions.png and reply_schema.json; return their keys.

    A prompt without a picture simply gets no regions.png (and no 'regions'
    key).  A schema that cannot be written as JSON raises PipelineError.
    """
    files: dict[str, Path] = {}
    files["prompt"] = _write(out_dir / PROMPT_FILE, _utf8(_prompt_text(prompt)))
    if prompt.image_png is not None:
        files["regions"] = _write(out_dir / REGIONS_FILE, bytes(prompt.image_png))
    try:
        schema_text = json.dumps(prompt.json_schema, indent=2, ensure_ascii=True)
    except (TypeError, ValueError, RecursionError) as exc:
        raise PipelineError(
            f"The answer format for the model could not be saved as JSON ({_reason(exc)}). "
            "This is a fault inside the tool, not in your sketch."
        ) from exc
    files["schema"] = _write(out_dir / SCHEMA_FILE, _utf8(schema_text))
    return files


def _model_json(model: Any) -> bytes:
    """A contract object as indented JSON bytes (UTF-8)."""
    try:
        return model.model_dump_json(indent=2).encode("utf-8")
    except Exception:
        # Text that cannot be written as UTF-8 (stray half characters): fall
        # back to an all-ASCII JSON file, which reads back to the same data.
        return json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=True, default=str).encode("ascii")


# --------------------------------------------------------------------------
# The recipe
# --------------------------------------------------------------------------
def _load_recipe(path: Path) -> Recipe:
    """Read an edited recipe file.  Anything wrong with it -> PipelineInputError."""
    shown = str(path)
    try:
        if os.path.isdir(path):
            raise PipelineInputError(f"The recipe file '{shown}' is a folder, not a file.")
        with open(path, "rb") as handle:
            data = handle.read(MAX_RECIPE_FILE_BYTES + 1)
    except FileNotFoundError as exc:
        raise PipelineInputError(f"The recipe file '{shown}' was not found.") from exc
    except (OSError, ValueError) as exc:
        raise PipelineInputError(f"The recipe file '{shown}' could not be read ({_reason(exc)}).") from exc
    if len(data) > MAX_RECIPE_FILE_BYTES:
        raise PipelineInputError(f"The recipe file '{shown}' is far too large to be a recipe.")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raise PipelineInputError(
            f"The recipe file '{shown}' is saved as UTF-16 text. Save it again as UTF-8 "
            "(in Notepad: Save as, Encoding: UTF-8)."
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PipelineInputError(
            f"The recipe file '{shown}' is not UTF-8 text, so it cannot be read as a recipe."
        ) from exc
    if not text.strip():
        raise PipelineInputError(f"The recipe file '{shown}' is empty.")
    try:
        return Recipe.model_validate_json(text)
    except ValidationError as exc:
        raise PipelineInputError(
            f"The recipe file '{shown}' is not a valid recipe: {explain_validation(exc, model=Recipe)}."
        ) from exc


def _with_overrides(recipe: Recipe, request: BuildRequest) -> Recipe:
    """The recipe with the request's overrides applied, checked again as a whole.

    ``request.height_mm`` replaces ``tuning.height_mm`` and
    ``request.mesh_step`` replaces ``tuning.mesh_step`` when they are given;
    every other setting is kept.  With no override the recipe is returned as
    it is.  A combination the recipe cannot hold (for example a stand that is
    now more than half the height) raises PipelineInputError.
    """
    changes: dict[str, Any] = {}
    asked: list[str] = []
    if request.height_mm is not None:
        changes["height_mm"] = float(request.height_mm)
        asked.append(f"a height of {float(request.height_mm):g} mm")
    if request.mesh_step is not None:
        changes["mesh_step"] = request.mesh_step
        asked.append(f"a mesh step of {request.mesh_step}")
    if not changes:
        return recipe
    data = recipe.model_dump()
    data["tuning"] = {**(data.get("tuning") or {}), **changes}
    try:
        return Recipe.model_validate(data)
    except ValidationError as exc:
        raise PipelineInputError(
            f"The requested change ({' and '.join(asked)}) does not fit this recipe: "
            f"{explain_validation(exc, model=Recipe)}."
        ) from exc


# --------------------------------------------------------------------------
# The two public operations
# --------------------------------------------------------------------------
def _prefixed(stage: str, notes: Any) -> list[str]:
    """Stage warnings as 'stage: text' lines."""
    return [f"{stage}: {note}" for note in (notes or ())]


def _without_repeats(notes: list[str]) -> tuple[str, ...]:
    """The collected warnings with no sentence twice (rule L7).

    A warning whose whole text, prefix included, was already collected is
    left out; the first one keeps its place.  Texts that differ in any
    character are different warnings and both stay.  An empty list gives an
    empty tuple.
    """
    return tuple(dict.fromkeys(notes))


def _since(start: float) -> float:
    """Seconds since ``start`` (never negative)."""
    return max(0.0, time.perf_counter() - start)


def _absolute(path: Any) -> Path:
    """A path made absolute (against the current folder) if it was not already.

    An absolute path is returned exactly as given; links and short names are
    never followed or rewritten.
    """
    as_path = Path(os.fspath(path))
    return as_path if as_path.is_absolute() else Path(os.path.abspath(as_path))


def write_prompt(request: BuildRequest, deps: Deps | None = None) -> PromptReport:
    """Implementation of ``sketch2piece.pipeline.write_prompt`` (documented there).

    Inputs: a BuildRequest and None or a Deps.  Output: a PromptReport.
    Errors: PipelineInputError for a wrong request / deps / output folder;
    stage errors pass through unchanged; PipelineError if a file cannot be
    written.  An outfit in the request is ignored: the question is always
    about the piece on its own.
    """
    request, deps = _check_arguments(request, deps)
    out_dir = _plan_out_dir(request.out_dir)

    analysis = _expect(_stage(deps, "analyze")(request.sketch, request.sketch_options), SketchAnalysis, "sketch")
    prompt = _ask_for_prompt(deps, request, analysis)

    _create_out_dir(out_dir)
    files = _write_prompt_files(out_dir, prompt)
    return PromptReport(out_dir=out_dir, files=files, prompt=prompt)


def build_piece(request: BuildRequest, deps: Deps | None = None) -> BuildReport:
    """Implementation of ``sketch2piece.pipeline.build_piece`` (documented there).

    Inputs: a BuildRequest and None or a Deps.  Output: a BuildReport.
    Errors: PipelineInputError for a wrong request / deps / recipe file /
    output folder / override; stage errors pass through unchanged;
    PipelineError if one of the pipeline's own files cannot be written.

    A request whose outfit has no items runs exactly the five usual steps.
    One whose outfit has items (hidden ones count) takes the extra step 3b
    below, and only then are the three item functions looked up and called.
    """
    request, deps = _check_arguments(request, deps)
    started = time.perf_counter()
    out_dir = _plan_out_dir(request.out_dir)
    timings: dict[str, float] = {}
    warnings: list[str] = []

    # An unusable request is refused before any work is done: an edited recipe
    # file is read and checked (with the overrides, if any) up front.
    file_recipe: Recipe | None = None
    if request.recipe_file is not None:
        file_recipe = _with_overrides(_load_recipe(request.recipe_file), request)

    # 1. sketch - read the drawing
    clock = time.perf_counter()
    analysis = _expect(_stage(deps, "analyze")(request.sketch, request.sketch_options), SketchAnalysis, "sketch")
    timings["sketch"] = _since(clock)
    warnings += _prefixed("sketch", analysis.warnings)

    # 2. the question a model is (or would be) asked - saved for every build
    clock = time.perf_counter()
    prompt = _ask_for_prompt(deps, request, analysis)
    prompt_seconds = _since(clock)
    _create_out_dir(out_dir)
    prompt_files = _write_prompt_files(out_dir, prompt)

    # 3. the recipe - from an edited file, or from the interpret step
    raw_response: str | None = None
    if file_recipe is not None:
        recipe = file_recipe
        origin = RecipeOrigin.FILE
    else:
        clock = time.perf_counter()
        interpreted = _expect(
            _stage(deps, "interpret")(request.description, analysis, request.model), InterpretResult, "interpret"
        )
        timings["interpret"] = prompt_seconds + _since(clock)
        recipe = interpreted.recipe
        origin = RecipeOrigin(interpreted.source.value)
        raw_response = interpreted.raw_response
        warnings += _prefixed("interpret", interpreted.warnings)
        recipe = _with_overrides(recipe, request)

    # A plain piece: this recipe is the one that is built.  A piece that wears
    # items: it is the piece's OWN recipe, kept as base_recipe.json so the
    # piece can be built again with other items without asking a model.
    wears_items = len(request.outfit.items) > 0
    item_files: dict[str, Path] = {}
    if wears_items:
        item_files["base_recipe"] = _write(out_dir / BASE_RECIPE_FILE, _model_json(recipe))
    else:
        recipe_path = _write(out_dir / RECIPE_FILE, _model_json(recipe))
    response_path = None
    if raw_response is not None:
        response_path = _write(out_dir / RESPONSE_FILE, _utf8(raw_response))

    # 3b. items (only for a piece that wears some) - stack the item drawings
    #     on the piece's drawing and extend the recipe to build them
    if wears_items:
        clock = time.perf_counter()
        extras = _item_stage(deps, "item_layers")(request.outfit, request.item_pictures)
        if not isinstance(extras, (tuple, list)) or not all(isinstance(layer, SketchLayer) for layer in extras):
            raise PipelineError(
                f"The items step returned a {type(extras).__name__} instead of the list of drawings to stack. "
                "This is a fault inside the tool, not in your sketch."
            )
        analysis = _expect(
            _item_stage(deps, "analyze_layers")(request.sketch, extras, request.sketch_options),
            SketchAnalysis,
            "sketch",
        )
        warnings += _prefixed("sketch", analysis.warnings)
        dressed = _expect(_item_stage(deps, "dress")(recipe, request.outfit, analysis), DressResult, "items")
        timings["items"] = _since(clock)
        warnings += _prefixed("items", dressed.warnings)
        recipe = dressed.recipe
        recipe_path = _write(out_dir / RECIPE_FILE, _model_json(recipe))
        item_files["outfit"] = _write(out_dir / OUTFIT_FILE, _model_json(request.outfit))

    # 4. shape - build the 3D model
    clock = time.perf_counter()
    shaped = _expect(_stage(deps, "build_shape")(analysis, recipe), ShapeResult, "shape")
    timings["shape"] = _since(clock)
    warnings += _prefixed("shape", shaped.warnings)

    # 5. export - model files, preview picture, viewer page, sprite sheet
    try:
        export_options = ExportOptions(
            formats=request.formats,
            basename=request.name,
            preview=True,
            viewer=True,
            title=recipe.subject if recipe.subject != "" else request.name,
            sprite_frames=request.sprite_frames,
        )
    except ValidationError as exc:
        raise PipelineInputError(f"The request cannot be exported: {explain_validation(exc)}.") from exc
    clock = time.perf_counter()
    exported = _expect(_stage(deps, "export")(shaped.mesh, out_dir, export_options), ExportResult, "export")
    timings["export"] = _since(clock)
    warnings += _prefixed("export", exported.warnings)

    # 6. blender - optional .blend and render
    blender_used = False
    blender_version: str | None = None
    blender_files: dict[str, Path] = {}
    blender_failure: Exception | None = None
    if request.blender is not BlenderMode.OFF:
        required = request.blender is BlenderMode.REQUIRE
        clock = time.perf_counter()
        try:
            found = _stage(deps, "find_blender")(request.blender_path)
            if found is None:
                where = f" at '{request.blender_path}'" if request.blender_path is not None else " on this computer"
                if required:
                    raise BlenderNotFoundError(f"Blender is required for this build but was not found{where}.")
                warnings.append(
                    f"blender: Blender was not found{where}, so no .blend file and no render were made. "
                    "Everything else is complete."
                )
            else:
                if not isinstance(found, (str, os.PathLike)):
                    raise PipelineError(
                        f"The blender step returned a {type(found).__name__} instead of the program's location."
                    )
                try:
                    blender_options = BlenderOptions(blender_path=found, basename=request.name)
                except ValidationError as exc:
                    raise PipelineError(f"The Blender run could not be set up: {explain_validation(exc)}.") from exc
                finished = _expect(
                    _stage(deps, "finish_in_blender")(shaped.mesh, out_dir, blender_options),
                    BlenderResult,
                    "blender",
                )
                blender_used = True
                blender_version = finished.version
                blender_files = {key: _absolute(path) for key, path in finished.files.items()}
        except PipelineInputError:
            raise  # the Deps themselves are unusable - not a Blender problem
        except (BlenderError, PipelineError) as exc:
            if required:
                blender_failure = exc
                warnings.append(f"blender: {exc}")
            else:
                warnings.append(f"blender: Blender could not finish the piece; the other files are complete. {exc}")
        timings["blender"] = _since(clock)

    # 7. the report - written before any Blender failure is passed on
    files: dict[str, Path] = {key: _absolute(path) for key, path in exported.files.items()}
    files["recipe"] = recipe_path
    if "regions" in prompt_files:
        files["regions"] = prompt_files["regions"]
    files["prompt"] = prompt_files["prompt"]
    files["schema"] = prompt_files["schema"]
    report_path = out_dir / REPORT_FILE
    files["report"] = report_path
    if response_path is not None:
        files["response"] = response_path
    files.update(blender_files)
    files.update(item_files)

    timings["total"] = _since(started)
    report = BuildReport(
        out_dir=out_dir,
        files=files,
        recipe=recipe,
        outfit=request.outfit,
        recipe_origin=origin,
        stats=shaped.stats,
        # With items the piece is read twice (on its own, then with its items)
        # and both readings report the piece's own notes: say each once.
        warnings=_without_repeats(warnings),
        timings_s=timings,
        blender_used=blender_used,
        blender_version=blender_version,
    )
    _write(report_path, _model_json(report))

    if blender_failure is not None:
        raise blender_failure
    return report
