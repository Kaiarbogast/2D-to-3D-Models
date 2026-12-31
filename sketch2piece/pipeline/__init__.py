"""sketch2piece.pipeline - the conductor and the command line.

It does no image work, no AI work and no geometry itself.  It calls the
other modules in order (sketch, interpret, shape, export, optional blender),
saves what each produced into one folder per piece and reports what happened
in plain words.  Contract: ``contracts/pipeline.py``.

Public interface - exactly three functions::

    from sketch2piece.pipeline import build_piece, write_prompt, main

Importing this package is cheap: the real work (and with it numpy, pydantic
and the other modules) is loaded only when one of the functions is called.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._cli import main

if TYPE_CHECKING:  # names used only in the signatures below
    from contracts.pipeline import BuildReport, BuildRequest, Deps, PromptReport

__all__ = ["build_piece", "write_prompt", "main"]


def build_piece(request: "BuildRequest", deps: "Deps | None" = None) -> "BuildReport":
    """Run the whole tool for one piece and save everything in one folder.

    Inputs
        request  a ``contracts.pipeline.BuildRequest``: the sketch, the output
                 folder, the description, the name, the model settings, an
                 optional recipe file, the optional overrides (height, mesh
                 step), the number of sprite directions, the file formats and
                 the Blender mode.
        deps     None to use the real modules, or a ``contracts.pipeline.Deps``
                 holding stand-in functions (used by tests).

    What happens, in this order, each step exactly once
        0. The request is checked first.  A recipe file, if given, is read
           and validated (with the overrides) before any step runs, so an
           unusable request does no work and writes nothing.
        1. ``analyze(request.sketch, request.sketch_options)``
        2. ``build_prompt(description, analysis, True)`` - the question for a
           model is saved for every build, model or not
        3. the recipe: the one from ``request.recipe_file`` if given (then
           ``interpret`` is not called and the origin is FILE), otherwise
           ``interpret(description, analysis, request.model)``.  Overrides:
           ``request.height_mm``, if given, replaces the recipe's height, and
           ``request.mesh_step``, if given, replaces its mesh step; every
           other setting is kept and the recipe is checked again as a whole.
        4. ``build_shape(analysis, recipe)``
        5. ``export(mesh, out_dir, options)`` with the request's name, formats
           and number of sprite directions, preview and viewer on, titled
           with the recipe's subject (or the name when the subject is empty)
        6. Blender, by mode: OFF - nothing is called.  AUTO -
           ``find_blender(request.blender_path)``; if found,
           ``finish_in_blender``; not found or a failed run becomes a
           'blender:' warning.  REQUIRE - the same, but not found or a failed
           run is an error, raised only after everything else, report.json
           included, has been written.

    Output
        A ``BuildReport``: the absolute output folder; every written file by
        key (every key export reported, whatever it is - 'glb', 'stl', 'ply',
        'obj', 'mtl', 'texture', 'preview', 'viewer', 'sprites',
        'sprites_meta' - plus 'recipe', 'regions', 'prompt', 'schema',
        'report', 'response' only when a model answered, 'blend' / 'render'
        only when Blender ran); the recipe that
        was used and where it came from; the model's statistics; all warnings
        prefixed with their stage ('sketch: ', 'interpret: ', 'shape: ',
        'export: ', 'blender: ') in stage order; and the seconds spent per
        stage that ran plus 'total'.  The same report is saved as
        report.json.  Nothing is written outside the output folder.

    Errors
        PipelineInputError  ``request`` is not a BuildRequest (None, a dict,
                            anything else); ``deps`` is neither None nor a
                            Deps; the recipe file is missing, unreadable,
                            empty or not a valid recipe (the message names the
                            field that is wrong); the output folder exists as
                            a file; an override makes the recipe invalid.
        PipelineError       one of the pipeline's own files could not be
                            written, or a step returned something its
                            contract does not allow.
        Everything the steps raise on purpose passes through unchanged
        (SketchInputError, SketchEmptyError, ModelUnavailableError,
        ShapeEmptyError, ExportIOError, and Blender errors under REQUIRE).
        All of these are ``Sketch2PieceError``.
    """
    from ._run import build_piece as _build_piece

    return _build_piece(request, deps)


def write_prompt(request: "BuildRequest", deps: "Deps | None" = None) -> "PromptReport":
    """Analyse the sketch and write the question for a model - and stop.

    Inputs
        request  a ``contracts.pipeline.BuildRequest``; only the sketch, the
                 sketch options, the description and the output folder are
                 used.
        deps     None to use the real modules, or a ``contracts.pipeline.Deps``
                 holding stand-in functions.

    What happens
        ``analyze`` and ``build_prompt(description, analysis, True)`` are
        called once each and nothing else is.  No model is contacted and no
        3D model is built.

    Output
        A ``PromptReport``: the absolute output folder (created if missing),
        the prompt itself, and the files written there exactly as
        ``build_piece`` writes them - 'prompt' (prompt.txt, holding the
        system and user text word for word), 'regions' (regions.png, the
        numbered region picture) and 'schema' (reply_schema.json).

    Errors
        PipelineInputError  ``request`` is not a BuildRequest (None, a dict,
                            anything else); ``deps`` is neither None nor a
                            Deps; the output folder exists as a file.
        PipelineError       a file could not be written, or a step returned
                            something its contract does not allow.
        Errors the two steps raise on purpose (SketchInputError,
        SketchEmptyError, ...) pass through unchanged.
    """
    from ._run import write_prompt as _write_prompt

    return _write_prompt(request, deps)
