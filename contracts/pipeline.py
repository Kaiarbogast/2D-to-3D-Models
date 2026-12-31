"""Contract for the ``pipeline`` module: one call, or one command, that runs
the whole tool.

WHAT THE MODULE DOES (plain language)
    It is the conductor.  It does no image work, no AI work and no geometry
    itself; it calls the other modules in order, saves what each produced into
    one folder per piece, and reports what happened in plain words:

        1. sketch     read the drawing              (contracts/sketch.py)
        2. interpret  get the recipe                (contracts/interpret.py)
                      - or load an edited recipe.json and skip the AI
        3. shape      build the 3D model            (contracts/shape.py)
        4. export     write files, preview, viewer  (contracts/export.py)
        5. blender    optional .blend + render      (contracts/blender.py)

    A piece can also WEAR ITEMS - armour, a weapon, a hat - each of them one
    more drawing (contracts/items.py).  The request then names the outfit and
    the item drawings, and two more steps run between 2 and 3: the item
    drawings are stacked on the piece's drawing (sketch) and the recipe is
    extended to build them (items).  Adding, removing or changing an item is
    simply building again with a different outfit; the piece's own recipe
    (base_recipe.json) is reused, so no AI is asked twice.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.pipeline`` must export three functions with exactly
    the signatures of the :class:`Pipeline` methods::

        from sketch2piece.pipeline import build_piece, write_prompt, main

    ``python -m sketch2piece ...`` calls ``main``.

WHAT ENDS UP IN THE PIECE'S FOLDER
    <name>.glb / .stl / .ply / .obj   the model            (from export)
    <name>.mtl, <name>_texture.png    the .obj's colours   (from export)
    <name>_sprites.png / .json        the piece pictured from all round, for
                                      games that draw flat pictures (export)
    preview.png, viewer.html          look at it           (from export)
    recipe.json        the recipe that was used - edit it and rebuild with
                       ``--recipe`` to change the piece without any AI
    base_recipe.json   only for a piece with items: the piece's OWN recipe,
                       without the items.  This is the file to edit and to
                       pass to ``--recipe`` when the piece wears items.
    outfit.json        only for a piece with items: what it wears
    regions.png        the drawing as numbered colour regions (which number
                       is which blob - needed when editing the recipe)
    prompt.txt         exactly what a model was / would be asked
    reply_schema.json  the answer format a model server can enforce
    response.txt       exactly what the model answered (only if one answered)
    report.json        warnings, sizes, timings, where each file is
    <name>.blend, <name>_render.png   only when Blender was found and used

THE COMMAND LINE (``main``)
    sketch2piece build  --sketch FILE [--desc TEXT | --desc-file FILE]
                        [--out DIR] [--name NAME]
                        [--model none|file|ollama|openai] [--model-name NAME]
                        [--model-url URL] [--response FILE] [--no-image]
                        [--api-key-env NAME] [--strict-model] [--think]
                        [--questions full|basic] [--item SPEC]...
                        [--recipe FILE] [--height MM] [--work-size N]
                        [--mesh-step N] [--sprites N]
                        [--formats glb,stl,ply,obj]
                        [--blender auto|off|require] [--blender-path FILE]
    sketch2piece prompt --sketch FILE [--desc TEXT | --desc-file FILE]
                        [--out DIR] [--name NAME] [--work-size N]
                        [--questions full|basic]
    sketch2piece check  [--blender-path FILE]

    * ``--name`` defaults to the sketch's file name without extension, with
      every character that is not a letter, digit, '-' or '_' replaced by '_'
      (and "piece" if nothing usable is left).
    * ``--out`` defaults to ``out/<name>`` under the current folder.
    * ``--model`` defaults to ``none`` (built-in rules, no AI).
    * ``--strict-model`` stops with an error when the model cannot be reached,
      instead of quietly falling back to the built-in rules.
    * ``--think`` lets a "thinking" model reason before answering (slower).
    * ``--questions basic`` asks the model only three multiple-choice
      questions (style, thickness, base) - fast, and reliable with a very
      small model.  ``full`` (the default) asks about every part as well.
      The ``prompt`` command takes it too, so that the short question can be
      written out and put to a model by hand.
    * ``--item SPEC`` puts an item on the piece; it can be given several
      times, a later item lying on top of an earlier one.  SPEC is the item's
      picture file, optionally followed by settings separated by commas::

          --item sword.png,placement=beside,x=0.85,y=0.45,scale=0.5,rotate=30

      Settings: ``id`` (default: the file name without ending, with every
      character that is not a letter, digit, '-' or '_' replaced by '_', any
      '_' and '-' at the start dropped, and cut to 40 characters; "item" if
      nothing usable is left - the same rule as the client's),
      ``placement`` (front | beside | behind | painted | erase),
      ``x``, ``y``, ``scale``, ``rotate``, ``flip`` (true | false),
      ``thickness`` (flat | thin | normal | round), ``hidden`` (true | false)
      - see contracts/items.py.  A picture whose file name contains a comma
      cannot be given this way.  With items, ``--recipe`` names the piece's
      OWN recipe (base_recipe.json).
    * ``--mesh-step N`` (1-8) sets how fine the 3D surface is: 1 = finest and
      biggest files, larger = coarser and smaller files.  The colours stay
      sharp either way because they live in the texture picture.
    * ``--sprites N`` (0-64, default 16) sets how many directions the sprite
      sheet shows the piece from; 0 writes no sprite sheet.
    * ``prompt`` asks no model: it writes prompt.txt, regions.png and
      reply_schema.json so the question can be put to any model by hand; save
      the answer in a text file and pass it to
      ``build --model file --response FILE``.
    * ``check`` prints what is available on this computer (Python, the
      libraries, Blender) and returns 0.
    * A fourth command, ``serve``, runs the tool as a service on the local
      network.  It belongs to the server module (contracts/server.py) and is
      handed over to it before ``main`` is called, so ``main`` never sees it;
      ``main``'s help text mentions it in one line.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence, Union, runtime_checkable

from pydantic import Field, field_validator, model_validator

from .blender import BlenderOptions, BlenderResult
from .common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError, is_safe_name
from .export import ExportFormat, ExportOptions, ExportResult
from .interpret import InterpretResult, ModelConfig, ModelSpec, PromptBundle
from .items import DressResult, Outfit
from .mesh import Mesh
from .recipe import Recipe
from .shape import ShapeResult, ShapeStats
from .sketch import SketchAnalysis, SketchLayer, SketchOptions, SketchSource

__all__ = [
    "RECIPE_FILE",
    "REGIONS_FILE",
    "PROMPT_FILE",
    "SCHEMA_FILE",
    "RESPONSE_FILE",
    "REPORT_FILE",
    "BASE_RECIPE_FILE",
    "BlenderMode",
    "RecipeOrigin",
    "BuildRequest",
    "BuildReport",
    "PromptReport",
    "Deps",
    "Pipeline",
    "PipelineError",
    "PipelineInputError",
]

RECIPE_FILE = "recipe.json"
REGIONS_FILE = "regions.png"
PROMPT_FILE = "prompt.txt"
SCHEMA_FILE = "reply_schema.json"
RESPONSE_FILE = "response.txt"
REPORT_FILE = "report.json"
BASE_RECIPE_FILE = "base_recipe.json"


class PipelineError(Sketch2PieceError):
    """Base class for everything the pipeline module raises on purpose."""


class PipelineInputError(PipelineError):
    """The request itself is unusable: wrong type, a recipe file that is
    missing or does not hold a valid recipe, an output folder that is a file."""


class BlenderMode(str, Enum):
    AUTO = "auto"
    """Use Blender if it is found; carry on without it otherwise."""
    OFF = "off"
    """Never look for or start Blender."""
    REQUIRE = "require"
    """Blender must be found and must succeed, otherwise the build fails
    (the other files are still written first)."""


class RecipeOrigin(str, Enum):
    MODEL = "model"
    BASELINE = "baseline"
    FILE = "file"
    """Loaded from ``recipe_file``; no interpretation was run."""


class BuildRequest(ContractModel):
    sketch: Path
    """The drawing: a PNG / JPEG / BMP / GIF / WebP file."""
    out_dir: Path
    """Folder for this piece's files.  Created if missing."""
    description: str = ""
    name: str = Field("piece", pattern=SAFE_NAME_PATTERN)
    """Base name of the model files."""
    model: ModelConfig = ModelConfig()
    recipe_file: Path | None = None
    """Rebuild from this recipe instead of interpreting."""
    height_mm: float | None = Field(None, ge=5.0, le=500.0)
    """Overrides ``recipe.tuning.height_mm`` whatever the recipe says."""
    mesh_step: int | None = Field(None, ge=1, le=8)
    """Overrides ``recipe.tuning.mesh_step`` whatever the recipe says."""
    sprite_frames: int = Field(16, ge=0, le=64)
    """Directions in the sprite sheet; 0 = no sprite sheet."""
    sketch_options: SketchOptions = SketchOptions()
    formats: tuple[ExportFormat, ...] = (
        ExportFormat.GLB,
        ExportFormat.STL,
        ExportFormat.PLY,
        ExportFormat.OBJ,
    )
    blender: BlenderMode = BlenderMode.AUTO
    blender_path: Path | None = None
    outfit: Outfit = Outfit()
    """What the piece wears (contracts/items.py).  Empty = the plain piece."""
    item_pictures: dict[str, Path] = {}
    """Item id -> that item's drawing (a picture file).  There must be exactly
    one entry for every item of ``outfit``, hidden ones included, and no
    others."""

    @field_validator("name")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("name may only contain letters, digits, '-' and '_'")
        return value

    @model_validator(mode="after")
    def _pictures_match_outfit(self) -> "BuildRequest":
        wanted = {item.id for item in self.outfit.items}
        given = set(self.item_pictures)
        if wanted != given:
            missing = sorted(wanted - given)
            extra = sorted(given - wanted)
            raise ValueError(
                "item_pictures must name exactly the items of the outfit"
                + (f"; no picture for {missing}" if missing else "")
                + (f"; no such item {extra}" if extra else "")
            )
        return self


class BuildReport(ContractModel):
    out_dir: Path
    files: dict[str, Path]
    """Every file written, by key: whatever export reported ('glb', 'stl',
    'ply', 'obj', 'mtl', 'texture', 'preview', 'viewer', 'sprites',
    'sprites_meta' - each only if it was written), plus 'recipe', 'regions',
    'prompt', 'schema', 'report', plus 'response' when a model answered, plus
    'blend' / 'render' when Blender ran, plus 'base_recipe' and 'outfit' when
    the piece wears items.  All absolute, all existing."""
    recipe: Recipe
    """The recipe the piece was actually built from (with items: the dressed
    recipe - the piece's own recipe is in base_recipe.json)."""
    outfit: Outfit = Outfit()
    """The outfit the piece was built with."""
    recipe_origin: RecipeOrigin
    stats: ShapeStats
    warnings: tuple[str, ...] = ()
    """Everything any stage warned about, each prefixed with its stage name
    and a colon: 'sketch: ...', 'interpret: ...', 'items: ...', 'shape: ...',
    'export: ...', 'blender: ...'."""
    timings_s: dict[str, float]
    """Seconds spent per stage that ran ('sketch', 'interpret', 'shape',
    'export', 'blender') and 'total'."""
    blender_used: bool
    blender_version: str | None = None


class PromptReport(ContractModel):
    out_dir: Path
    files: dict[str, Path]
    """'prompt', 'regions', 'schema' -> absolute paths."""
    prompt: PromptBundle


@dataclass(frozen=True)
class Deps:
    """The other modules, as plain functions.  ``build_piece`` and
    ``write_prompt`` use the real ones when given ``deps=None``; tests pass
    stand-ins.  Each function has the signature its own contract defines."""

    analyze: Callable[[SketchSource, "SketchOptions | None"], SketchAnalysis]
    build_prompt: Callable[..., PromptBundle]
    """Called as ``build_prompt(description, analysis, True)`` - and with the
    model's ``questions`` as a fourth argument when that is not FULL (L1)."""
    interpret: Callable[[str, SketchAnalysis, ModelSpec], InterpretResult]
    build_shape: Callable[[SketchAnalysis, "Recipe | None"], ShapeResult]
    export: Callable[[Mesh, Union[str, os.PathLike], "ExportOptions | None"], ExportResult]
    find_blender: Callable[[Union[str, os.PathLike, None]], "Path | None"]
    finish_in_blender: Callable[[Mesh, Union[str, os.PathLike], "BlenderOptions | None"], BlenderResult]
    # --- only used when the piece wears items (L9); None = the real function
    analyze_layers: Callable[
        [SketchSource, Sequence[SketchLayer], "SketchOptions | None"], SketchAnalysis
    ] | None = None
    item_layers: Callable[[Outfit, Mapping[str, object]], "tuple[SketchLayer, ...]"] | None = None
    dress: Callable[[Recipe, Outfit, SketchAnalysis], DressResult] | None = None


@runtime_checkable
class Pipeline(Protocol):
    """The pipeline module's one public interface (three functions)."""

    def build_piece(self, request: BuildRequest, deps: Deps | None = None) -> BuildReport:
        """Run the whole tool for one piece.

            L1  ORDER.  analyze(request.sketch, request.sketch_options), then
                build_prompt(description, analysis, True), then the recipe
                (L2), then build_shape(analysis, recipe), then
                export(mesh, out_dir, options), then Blender (L5).  Each is
                called exactly once (interpret not at all when a recipe file
                is used; the Blender functions as L5 says).  When
                ``request.model.questions`` is not FULL, ``build_prompt`` is
                called with it as a fourth argument, so that prompt.txt shows
                the question that is really asked.  A piece that wears items
                takes two more steps - see L9.
            L2  THE RECIPE.  With ``recipe_file``: the file is read as UTF-8
                JSON and validated as a Recipe; ``interpret`` is NOT called;
                origin FILE.  Otherwise ``interpret(description, analysis,
                request.model)``; origin MODEL or BASELINE as the result says.
            L3  OVERRIDES.  If ``height_mm`` is given it replaces
                ``recipe.tuning.height_mm`` before building, and if
                ``mesh_step`` is given it replaces
                ``recipe.tuning.mesh_step`` (keeping every other setting).
                The recipe saved and reported is the one actually used.
            L4  EXPORT is called with ``basename = request.name``, ``formats =
                request.formats``, ``sprite_frames = request.sprite_frames``,
                preview and viewer on, and ``title`` = the recipe's subject
                (or the name if the subject is empty).  Every key export
                reports is passed on in ``BuildReport.files``.
            L5  BLENDER.  OFF: neither Blender function is called.  AUTO:
                ``find_blender(request.blender_path)``; nothing found -> a
                'blender:' warning, build succeeds; found ->
                ``finish_in_blender`` with ``blender_path`` = what was found
                and ``basename = request.name``; if that raises any
                BlenderError -> a 'blender:' warning, build still succeeds.
                REQUIRE: as AUTO, but nothing found raises
                BlenderNotFoundError and a failed run re-raises its error -
                in both cases AFTER recipe.json, the export files and
                report.json have been written.
            L6  FILES.  Besides what export and Blender write, out_dir gets
                recipe.json (``Recipe.model_validate_json`` reads it back to
                an equal recipe), regions.png (the prompt's picture),
                prompt.txt (containing the prompt's system and user text word
                for word), reply_schema.json (the prompt's JSON schema),
                response.txt (the raw reply, only when there is one) and
                report.json (this BuildReport as JSON).  Nothing is written
                outside out_dir.
            L7  WARNINGS from every stage are collected, prefixed as
                described on BuildReport, in stage order.  NO SENTENCE TWICE:
                a warning whose whole text (prefix included) has already been
                collected is not added again.  (With items the piece is read
                twice - on its own and with its items, L9 - and would
                otherwise say the same thing twice.)
            L8  ``timings_s`` has a non-negative number for every stage that
                ran, and 'total'.
            L9  ITEMS.  When ``request.outfit`` has no items, everything is
                as above and the three item functions are not called.  When
                it has items:
                  1. THE PIECE ON ITS OWN.  ``analyze(request.sketch,
                     request.sketch_options)``, ``build_prompt`` on that
                     analysis, and the recipe as L2 says (from
                     ``recipe_file``, or ``interpret`` on that analysis),
                     then the overrides (L3).  This is the BASE recipe; its
                     region numbers are those of the piece's own drawing.
                  2. THE PIECE WITH ITS ITEMS.  ``extras =
                     item_layers(request.outfit, request.item_pictures)``,
                     then ``analyze_layers(request.sketch, extras,
                     request.sketch_options)``, then ``dress(base_recipe,
                     request.outfit, that analysis)``.
                  3. ``build_shape(the stacked analysis, the dressed
                     recipe)``, then export and Blender as usual.
                Each function is called exactly once.  ``BuildReport.recipe``
                and recipe.json hold the dressed recipe; base_recipe.json
                (key 'base_recipe') holds the base recipe - pass that file as
                ``recipe_file`` to build the same piece again with other
                items, without asking a model; outfit.json (key 'outfit')
                holds the outfit and reads back to an equal Outfit.  The
                warnings of ``analyze_layers`` are reported as 'sketch:' and
                those of ``dress`` as 'items:', in the order the steps ran.
                The time of step 2 is reported as ``timings_s['items']``.
                ``BuildReport.outfit`` is the request's outfit.

        Errors
            PipelineInputError  request is not a BuildRequest; deps is neither
                                None nor a Deps; ``recipe_file`` is missing,
                                unreadable or not a valid recipe (the message
                                says which field is wrong); out_dir exists as
                                a file; an override makes the recipe invalid.
            Everything the stages raise on purpose passes through unchanged
            (SketchInputError, SketchEmptyError, ModelUnavailableError,
            ItemsInputError, ShapeEmptyError, ExportIOError, and Blender
            errors under REQUIRE).  All of them are Sketch2PieceError.
        """
        ...

    def write_prompt(self, request: BuildRequest, deps: Deps | None = None) -> PromptReport:
        """Analyse the sketch and write the question for a model - and stop.

        Calls ``analyze`` and ``build_prompt(description, analysis, True)``
        (with the model's ``questions`` as a fourth argument when that is not
        FULL) once each and nothing else; an outfit in the request is
        ignored.  Writes prompt.txt, regions.png and
        reply_schema.json into out_dir (created if missing) exactly as
        ``build_piece`` would.  No model is contacted, no model is built.

        Errors
            PipelineInputError  request is not a BuildRequest; deps is neither
                                None nor a Deps; out_dir exists as a file.
            Stage errors pass through unchanged.
        """
        ...

    def main(self, argv: Sequence[str] | None = None) -> int:
        """The command line (see the top of this file).

        ``argv`` is the argument list without the program name; None means
        ``sys.argv[1:]``.

        Returns - never raises and never exits the interpreter itself:
            0  the command did what was asked (``check`` always returns 0)
            2  the command line or an input was unusable: unknown option,
               missing ``--sketch``, a sketch that is not a readable picture,
               a bad recipe file, an invalid value, an ``--item`` that cannot
               be understood, names a missing file or repeats an id.
               ``--help`` returns 0.
            1  the inputs were fine but the build failed (nothing drawn,
               nothing buildable, model unreachable under ``--strict-model``,
               files not writable, Blender failed under ``--blender require``)
               or something unexpected happened.

        Normal progress and the final summary (folder, files, warnings) go to
        standard output in plain language; problems go to standard error as a
        one-line explanation, never a Python traceback.
        """
        ...
