"""Contract tests for the ``pipeline`` module (contracts/pipeline.py).

Black box: only ``build_piece``, ``write_prompt`` and ``main`` are used.

* ``build_piece`` / ``write_prompt`` are driven with the stand-in ``Deps`` from
  conftest.py (``world``), so each numbered rule L1-L9 can be checked on its
  own.  Test names carry the rule.
* ``main`` has no way to inject stand-ins: those tests are real, small runs
  of the whole tool (a tiny sketch, ``--work-size 32``, ``--blender off`` and,
  where the sprite sheet is not the subject, ``--sprites 0``).
"""

from __future__ import annotations

import json
import math
import os
import string
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from contracts.blender import (
    STALE_TEMP_HOURS,
    TEMP_PREFIX,
    BlenderError,
    BlenderInputError,
    BlenderNotFoundError,
    BlenderOptions,
    BlenderRunError,
)
from contracts.common import RESERVED_NAMES, Sketch2PieceError, is_safe_name
from contracts.export import ExportFormat, ExportInputError, ExportIOError, ExportOptions
from contracts.interpret import (
    MODEL_UNAVAILABLE_PREFIX,
    BackendKind,
    InterpretInputError,
    InterpretResult,
    ModelConfig,
    ModelUnavailableError,
    Questions,
    RecipeSource,
)
from contracts.items import OUTFIT_FILE, DressResult, Item, ItemsInputError, Outfit, Placement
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
    PipelineError,
    PipelineInputError,
    PromptReport,
    RecipeOrigin,
)
from contracts.recipe import BaseShape, Build, Layer, Part, Recipe, Style, Thickness, Tuning
from contracts.shape import ShapeEmptyError, ShapeInputError
from contracts.sketch import SketchAnalysis, SketchEmptyError, SketchInputError, SketchOptions
from sketch2piece.pipeline import build_piece, main, write_prompt

TRACEBACK = "Traceback (most recent call last)"
MODEL_EXTENSIONS = (".glb", ".stl", ".ply", ".obj")


def write_recipe(path: Path, recipe: Recipe) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(recipe.model_dump_json(indent=2), encoding="utf-8")
    return path


# ==========================================================================
# BuildRequest (the boundary's own validation)
# ==========================================================================
class TestBuildRequest:
    def test_request_defaults(self, tmp_path):
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out")
        assert request.description == ""
        assert request.name == "piece"
        assert request.model == ModelConfig()
        assert request.model.kind is BackendKind.NONE
        assert request.recipe_file is None
        assert request.height_mm is None
        assert request.mesh_step is None
        assert request.sprite_frames == 16
        assert request.sketch_options == SketchOptions()
        assert request.formats == (ExportFormat.GLB, ExportFormat.STL, ExportFormat.PLY, ExportFormat.OBJ)
        assert request.blender is BlenderMode.AUTO
        assert request.blender_path is None

    def test_request_needs_sketch_and_out_dir(self, tmp_path):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png")
        with pytest.raises(ValidationError):
            BuildRequest(out_dir=tmp_path / "out")

    def test_request_accepts_paths_as_text(self, tmp_path):
        request = BuildRequest(sketch=str(tmp_path / "s.png"), out_dir=str(tmp_path / "out"))
        assert request.sketch == tmp_path / "s.png"
        assert request.out_dir == tmp_path / "out"

    @pytest.mark.parametrize("name", ["piece", "a", "dragon-2", "my_piece", "0", "x" * 64])
    def test_request_name_accepts_safe_names(self, tmp_path, name):
        assert BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, name=name).name == name

    @pytest.mark.parametrize("name", ["", "-lead", "_lead", "has space", "dot.glb", "a/b", "a\\b", "..", "x" * 65, "caf\u00e9"])
    def test_request_name_rejects_unsafe_names(self, tmp_path, name):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, name=name)

    @pytest.mark.parametrize("name", ["piece\n", "a\n", "dragon-2\r\n", "x" * 64 + "\n"])
    def test_request_name_rejects_a_line_break_at_the_very_end(self, tmp_path, name):
        assert not is_safe_name(name)
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, name=name)

    @pytest.mark.parametrize("name", sorted(RESERVED_NAMES))
    def test_request_name_rejects_windows_device_names_in_any_letter_case(self, tmp_path, name):
        for spelling in (name, name.lower(), name.capitalize()):
            assert not is_safe_name(spelling)
            with pytest.raises(ValidationError):
                BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, name=spelling)

    @pytest.mark.parametrize("name", ["CON1", "console", "nul_", "NULL", "COM0", "COM10", "lpt10", "aux-2"])
    def test_request_name_accepts_names_that_only_resemble_device_names(self, tmp_path, name):
        assert BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, name=name).name == name

    @pytest.mark.parametrize("step", [1, 2, 5, 8])
    def test_request_mesh_step_accepts_1_to_8(self, tmp_path, step):
        assert BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, mesh_step=step).mesh_step == step

    @pytest.mark.parametrize("step", [0, -1, 9, 100, 2.5, "fine"])
    def test_request_mesh_step_rejects_out_of_range(self, tmp_path, step):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, mesh_step=step)

    @pytest.mark.parametrize("frames", [0, 1, 16, 64])
    def test_request_sprite_frames_accepts_0_to_64(self, tmp_path, frames):
        assert BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, sprite_frames=frames).sprite_frames == frames

    @pytest.mark.parametrize("frames", [-1, 65, 1000, 7.5, "many", None])
    def test_request_sprite_frames_rejects_out_of_range(self, tmp_path, frames):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, sprite_frames=frames)

    @pytest.mark.parametrize("height", [5.0, 40, 499.5, 500.0])
    def test_request_height_accepts_5_to_500(self, tmp_path, height):
        assert BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, height_mm=height).height_mm == height

    @pytest.mark.parametrize("height", [0, -1, 4.99, 500.01, float("inf"), float("nan")])
    def test_request_height_rejects_out_of_range(self, tmp_path, height):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, height_mm=height)

    def test_request_rejects_unknown_fields(self, tmp_path):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, hieght_mm=40)

    def test_request_formats_and_blender_accept_their_words(self, tmp_path):
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, formats=("stl", "glb"), blender="require")
        assert request.formats == (ExportFormat.STL, ExportFormat.GLB)
        assert request.blender is BlenderMode.REQUIRE
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, formats=("fbx",))
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path, blender="maybe")

    def test_request_is_frozen(self, tmp_path):
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path)
        with pytest.raises(ValidationError):
            request.name = "other"

    def test_error_types_share_the_documented_roots(self):
        assert issubclass(PipelineInputError, PipelineError)
        assert issubclass(PipelineError, Sketch2PieceError)


# ==========================================================================
# build_piece - L1 order and arguments
# ==========================================================================
class TestOrder:
    def test_L1_order_of_all_stages(self, world, make_request, tmp_path):
        world.blender_found = tmp_path / "blender-program"
        report = build_piece(make_request(blender=BlenderMode.AUTO), world.deps())
        assert isinstance(report, BuildReport)
        assert world.names() == [
            "analyze",
            "build_prompt",
            "interpret",
            "build_shape",
            "export",
            "find_blender",
            "finish_in_blender",
        ]

    def test_L1_order_without_blender(self, world, make_request):
        build_piece(make_request(blender=BlenderMode.OFF), world.deps())
        assert world.names() == ["analyze", "build_prompt", "interpret", "build_shape", "export"]

    def test_L1_order_with_a_recipe_file_skips_interpret_only(self, world, make_request, tmp_path, kit):
        recipe_file = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
        build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert world.names() == ["analyze", "build_prompt", "build_shape", "export"]

    def test_L1_analyze_gets_the_sketch_and_the_sketch_options(self, world, make_request):
        options = SketchOptions(work_size=48, max_colors=5, close_gaps_px=1)
        request = make_request(sketch_options=options)
        build_piece(request, world.deps())
        call = world.call("analyze")
        assert Path(os.fspath(call.args["source"])) == request.sketch
        assert call.args["options"] == options

    def test_L1_analyze_gets_the_default_sketch_options(self, world, make_request):
        request = make_request()
        build_piece(request, world.deps())
        assert world.call("analyze").args["options"] == request.sketch_options == SketchOptions()

    def test_L1_build_prompt_gets_description_analysis_and_true(self, world, make_request, kit):
        request = make_request(description="a tiny blue robot, no base")
        build_piece(request, world.deps())
        call = world.call("build_prompt")
        assert call.args["description"] == "a tiny blue robot, no base"
        assert kit.same_analysis(call.args["analysis"], world.analysis)
        assert call.args["include_image"] is True

    def test_L1_build_shape_gets_the_analysis_and_the_recipe(self, world, make_request, kit):
        report = build_piece(make_request(), world.deps())
        call = world.call("build_shape")
        assert kit.same_analysis(call.args["analysis"], world.analysis)
        assert call.args["recipe"] == world.recipe == report.recipe

    def test_L1_export_gets_the_built_mesh_and_the_out_dir(self, world, make_request, kit):
        request = make_request()
        build_piece(request, world.deps())
        call = world.call("export")
        assert kit.same_mesh(call.args["mesh"], world.mesh)
        assert kit.same_path(call.args["out_dir"], request.out_dir)
        assert isinstance(call.args["options"], ExportOptions)

    def test_L1_empty_description_is_passed_on_as_it_is(self, world, make_request):
        build_piece(make_request(description=""), world.deps())
        assert world.call("build_prompt").args["description"] == ""
        assert world.call("interpret").args["description"] == ""


# ==========================================================================
# build_piece - L2 the recipe
# ==========================================================================
class TestRecipe:
    def test_L2_interpret_gets_description_analysis_and_the_model(self, world, make_request, tmp_path, kit):
        model = ModelConfig(kind=BackendKind.FILE, response_file=tmp_path / "reply.txt", temperature=0.5)
        request = make_request(description="a red pawn", model=model)
        build_piece(request, world.deps())
        call = world.call("interpret")
        assert call.args["description"] == "a red pawn"
        assert kit.same_analysis(call.args["analysis"], world.analysis)
        assert call.args["model"] == model

    def test_L2_origin_model_when_the_result_says_model(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        assert report.recipe_origin is RecipeOrigin.MODEL
        assert report.recipe == world.recipe
        kit.check_report(report, request, world)

    def test_L2_origin_baseline_when_the_result_says_baseline(self, world, make_request, kit):
        world.interpret_result = InterpretResult(
            recipe=Recipe(subject="plain blob"), source=RecipeSource.BASELINE, warnings=(), raw_response=None
        )
        request = make_request()
        report = build_piece(request, world.deps())
        assert report.recipe_origin is RecipeOrigin.BASELINE
        assert report.recipe == Recipe(subject="plain blob")
        kit.check_report(report, request, world)

    def test_L2_recipe_file_is_used_and_interpret_is_not_called(self, world, make_request, tmp_path, kit):
        saved = Recipe(subject="from the file", style=Style.TOKEN, tuning=Tuning(height_mm=33.0, smooth=7))
        request = make_request(recipe_file=write_recipe(tmp_path / "edited" / "recipe.json", saved))
        report = build_piece(request, world.deps())
        assert not world.ran("interpret")
        assert report.recipe_origin is RecipeOrigin.FILE
        assert report.recipe == saved
        assert world.call("build_shape").args["recipe"] == saved
        kit.check_report(report, request, world)

    def test_L2_recipe_file_is_read_as_utf8(self, world, make_request, tmp_path):
        saved = Recipe(subject="gr\u00fcner Drache \u30c9\u30e9\u30b4\u30f3 \u043a\u043e\u043d\u044c")
        recipe_file = tmp_path / "unicode.json"
        recipe_file.write_bytes(saved.model_dump_json().encode("utf-8"))
        report = build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert report.recipe == saved
        assert report.recipe.subject == "gr\u00fcner Drache \u30c9\u30e9\u30b4\u30f3 \u043a\u043e\u043d\u044c"

    def test_L2_recipe_file_with_an_empty_object_is_the_default_recipe(self, world, make_request, tmp_path):
        recipe_file = tmp_path / "empty.json"
        recipe_file.write_text("{}", encoding="utf-8")
        report = build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert report.recipe == Recipe()
        assert report.recipe_origin is RecipeOrigin.FILE

    def test_L2_recipe_file_written_by_hand_with_only_some_fields(self, world, make_request, tmp_path):
        recipe_file = tmp_path / "by hand.json"
        recipe_file.write_text(
            '{\n  "style": "pawn",\n  "parts": [{"regions": [2], "build": "skip"}],\n  "tuning": {"height_mm": 55}\n}\n',
            encoding="utf-8",
        )
        report = build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert report.recipe == Recipe.model_validate_json(recipe_file.read_text(encoding="utf-8"))
        assert report.recipe.style is Style.PAWN
        assert report.recipe.tuning.height_mm == 55.0

    def test_L2_no_response_file_when_a_recipe_file_is_used(self, world, make_request, tmp_path, kit):
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()))
        report = build_piece(request, world.deps())
        assert "response" not in report.files
        assert not (request.out_dir / RESPONSE_FILE).exists()


# ==========================================================================
# build_piece - L3 the height override
# ==========================================================================
class TestHeight:
    def test_L3_height_replaces_the_recipes_height_and_keeps_the_rest(self, world, make_request, kit):
        request = make_request(height_mm=77.5)
        report = build_piece(request, world.deps())
        expected = world.recipe.model_copy(
            update={"tuning": world.recipe.tuning.model_copy(update={"height_mm": 77.5})}
        )
        assert world.call("build_shape").args["recipe"] == expected
        assert report.recipe == expected
        assert report.recipe.tuning.base_height_mm == 3.0
        assert report.recipe.tuning.base_scale == 1.3
        assert report.recipe.tuning.thickness_scale == 1.2
        assert report.recipe.tuning.smooth == 4
        assert report.recipe.tuning.paint_outlines is False
        assert report.recipe.tuning.mesh_step == 3
        assert report.recipe.tuning.texture_size == 1024
        saved = Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes())
        assert saved == expected
        assert json.loads(kit.read_text(request.out_dir / REPORT_FILE))["recipe"]["tuning"]["height_mm"] == 77.5
        kit.check_report(report, request, world)

    def test_L3_height_overrides_a_recipe_file_whatever_it_says(self, world, make_request, tmp_path, kit):
        saved = kit.standin_recipe().model_copy(update={"tuning": Tuning(height_mm=120.0, smooth=6)})
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", saved), height_mm=25.0)
        report = build_piece(request, world.deps())
        expected = saved.model_copy(update={"tuning": Tuning(height_mm=25.0, smooth=6)})
        assert world.call("build_shape").args["recipe"] == expected
        assert report.recipe == expected
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == expected
        kit.check_report(report, request, world)

    def test_L3_without_height_the_recipe_is_used_as_it_came(self, world, make_request):
        report = build_piece(make_request(height_mm=None), world.deps())
        assert report.recipe == world.recipe
        assert report.recipe.tuning.height_mm == 40.0

    @pytest.mark.parametrize("height", [6.0, 500.0])
    def test_L3_height_limits(self, world, make_request, height):
        report = build_piece(make_request(height_mm=height), world.deps())
        assert report.recipe.tuning.height_mm == height

    def test_L3_the_interpret_result_itself_is_not_changed(self, world, make_request, kit):
        build_piece(make_request(height_mm=90.0), world.deps())
        assert world.interpret_result.recipe == kit.standin_recipe()


# ==========================================================================
# build_piece - L3 the mesh_step override
# ==========================================================================
def with_tuning(recipe: Recipe, **changes) -> Recipe:
    return recipe.model_copy(update={"tuning": recipe.tuning.model_copy(update=changes)})


class TestMeshStep:
    def test_L3_mesh_step_replaces_the_recipes_mesh_step_and_keeps_the_rest(self, world, make_request, kit):
        assert world.recipe.tuning.mesh_step == 3
        request = make_request(mesh_step=6)
        report = build_piece(request, world.deps())
        expected = with_tuning(world.recipe, mesh_step=6)
        assert world.call("build_shape").args["recipe"] == expected, "the shape builder must get the overridden recipe"
        assert report.recipe == expected
        tuning = report.recipe.tuning
        assert tuning.mesh_step == 6
        assert (tuning.height_mm, tuning.base_height_mm, tuning.base_scale, tuning.thickness_scale) == (40.0, 3.0, 1.3, 1.2)
        assert (tuning.smooth, tuning.paint_outlines, tuning.texture_size) == (4, False, 1024)
        assert report.recipe.model_copy(update={"tuning": world.recipe.tuning}) == world.recipe, "only tuning may differ"
        kit.check_report(report, request, world)

    def test_L3_the_saved_and_the_reported_recipe_carry_the_mesh_step_that_was_used(self, world, make_request, kit):
        request = make_request(mesh_step=7)
        report = build_piece(request, world.deps())
        expected = with_tuning(world.recipe, mesh_step=7)
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == expected
        data = json.loads(kit.read_text(request.out_dir / REPORT_FILE))
        assert data["recipe"]["tuning"]["mesh_step"] == 7
        assert Recipe.model_validate(data["recipe"]) == expected == report.recipe

    def test_L3_mesh_step_overrides_a_recipe_file_whatever_it_says(self, world, make_request, tmp_path, kit):
        saved = kit.standin_recipe().model_copy(update={"tuning": Tuning(height_mm=120.0, smooth=6, mesh_step=8)})
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", saved), mesh_step=1)
        report = build_piece(request, world.deps())
        expected = saved.model_copy(update={"tuning": Tuning(height_mm=120.0, smooth=6, mesh_step=1)})
        assert world.call("build_shape").args["recipe"] == expected
        assert report.recipe == expected
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == expected
        kit.check_report(report, request, world)

    def test_L3_height_and_mesh_step_can_be_overridden_together(self, world, make_request, kit):
        request = make_request(height_mm=66.0, mesh_step=5)
        report = build_piece(request, world.deps())
        expected = with_tuning(world.recipe, height_mm=66.0, mesh_step=5)
        assert world.call("build_shape").args["recipe"] == expected
        assert report.recipe == expected
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == expected
        kit.check_report(report, request, world)

    def test_L3_without_mesh_step_the_recipe_is_used_as_it_came(self, world, make_request, tmp_path):
        report = build_piece(make_request(mesh_step=None), world.deps())
        assert report.recipe == world.recipe
        assert report.recipe.tuning.mesh_step == 3
        other = type(world)()
        saved = Recipe(tuning=Tuning(mesh_step=7))
        from_file = build_piece(make_request(recipe_file=write_recipe(tmp_path / "saved.json", saved)), other.deps())
        assert from_file.recipe.tuning.mesh_step == 7
        assert other.call("build_shape").args["recipe"] == saved

    @pytest.mark.parametrize("step", [1, 3, 8])
    def test_L3_mesh_step_limits(self, world, make_request, step):
        report = build_piece(make_request(mesh_step=step), world.deps())
        assert report.recipe.tuning.mesh_step == step
        assert world.call("build_shape").args["recipe"].tuning.mesh_step == step

    def test_L3_mesh_step_does_not_change_the_interpret_result(self, world, make_request, kit):
        build_piece(make_request(mesh_step=8), world.deps())
        assert world.interpret_result.recipe == kit.standin_recipe()

    def test_L3_mesh_step_does_not_touch_the_recipe_file(self, world, make_request, tmp_path, kit):
        recipe_file = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
        original = recipe_file.read_bytes()
        build_piece(make_request(recipe_file=recipe_file, mesh_step=8, height_mm=50.0), world.deps())
        assert recipe_file.read_bytes() == original


# ==========================================================================
# build_piece - L4 export options
# ==========================================================================
ALL_EXPORT_KEYS = {"glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta"}
OWN_KEYS = {"recipe", "regions", "prompt", "schema", "report"}


class TestExportOptions:
    def test_L4_export_options_name_formats_preview_viewer_title(self, world, make_request):
        request = make_request(name="green-dragon_01")
        build_piece(request, world.deps())
        options = world.call("export").args["options"]
        assert isinstance(options, ExportOptions)
        assert options.basename == "green-dragon_01"
        assert tuple(options.formats) == tuple(request.formats)
        assert options.preview is True
        assert options.viewer is True
        assert options.title == "stand-in dragon"
        assert options.sprite_frames == 16

    @pytest.mark.parametrize("frames", [0, 1, 7, 16, 64])
    def test_L4_sprite_frames_are_passed_on_to_export(self, world, make_request, kit, frames):
        request = make_request(sprite_frames=frames)
        report = build_piece(request, world.deps())
        assert world.call("export").args["options"].sprite_frames == frames
        assert ("sprites" in report.files) is (frames > 0)
        assert ("sprites_meta" in report.files) is (frames > 0)
        assert (request.out_dir / "dragon_7_sprites.png").exists() is (frames > 0)
        kit.check_report(report, request, world)

    def test_L4_sprite_frames_also_reach_export_on_the_recipe_file_route(self, world, make_request, tmp_path, kit):
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()), sprite_frames=3)
        report = build_piece(request, world.deps())
        assert world.call("export").args["options"].sprite_frames == 3
        kit.check_report(report, request, world)

    def test_L4_every_key_export_reports_is_passed_on(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        assert set(world.exported) == ALL_EXPORT_KEYS, "the stand-in export reports all ten kinds of file here"
        for key, path in world.exported.items():
            assert key in report.files, f"export reported {key!r} but BuildReport.files does not have it"
            assert kit.same_path(report.files[key], path)
            assert Path(report.files[key]).is_absolute() and Path(report.files[key]).is_file()

    @pytest.mark.parametrize(
        "formats, textured, frames, reported",
        [
            (("glb", "stl", "ply", "obj"), True, 16, ALL_EXPORT_KEYS),
            (("glb", "stl", "ply", "obj"), False, 16, ALL_EXPORT_KEYS - {"mtl", "texture"}),
            (("glb", "stl", "ply", "obj"), True, 0, ALL_EXPORT_KEYS - {"sprites", "sprites_meta"}),
            (("glb", "stl"), True, 4, {"glb", "stl", "preview", "viewer", "sprites", "sprites_meta"}),
            (("obj",), True, 0, {"obj", "mtl", "texture", "preview", "viewer"}),
            (("obj",), False, 0, {"obj", "preview", "viewer"}),
            ((), True, 1, {"preview", "viewer", "sprites", "sprites_meta"}),
            ((), False, 0, {"preview", "viewer"}),
        ],
        ids=["everything", "no-texture", "no-sprites", "glb-stl", "obj-only", "obj-plain", "sprites-only", "bare"],
    )
    def test_L4_files_are_what_export_reports_and_only_that(self, world, make_request, kit, formats, textured, frames, reported):
        """BuildReport.files must follow what export actually wrote - not what
        the pipeline expects export to write."""
        if not textured:
            world.use_mesh(kit.plain_mesh())
        world.interpret_result = InterpretResult(recipe=Recipe(subject="no reply"), source=RecipeSource.BASELINE)
        request = make_request(formats=formats, sprite_frames=frames)
        report = build_piece(request, world.deps())
        assert set(world.exported) == reported
        assert set(report.files) == reported | OWN_KEYS
        kit.check_report(report, request, world)

    def test_L4_blender_files_are_added_to_what_export_reports(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        request = make_request(blender=BlenderMode.AUTO, formats=("glb",), sprite_frames=2)
        report = build_piece(request, world.deps())
        assert set(report.files) == {"glb", "preview", "viewer", "sprites", "sprites_meta", "blend", "render", "response"} | OWN_KEYS
        kit.check_report(report, request, world, blender_ran=True)

    def test_L4_title_is_the_name_when_the_subject_is_empty(self, world, make_request):
        world.interpret_result = InterpretResult(recipe=Recipe(subject=""), source=RecipeSource.BASELINE)
        build_piece(make_request(name="nameless-7"), world.deps())
        assert world.call("export").args["options"].title == "nameless-7"

    def test_L4_title_is_the_subject_of_a_recipe_file(self, world, make_request, tmp_path):
        recipe_file = write_recipe(tmp_path / "saved.json", Recipe(subject="knight on a horse"))
        build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert world.call("export").args["options"].title == "knight on a horse"

    @pytest.mark.parametrize(
        "formats",
        [
            (ExportFormat.GLB,),
            (ExportFormat.STL, ExportFormat.GLB),
            (ExportFormat.OBJ, ExportFormat.PLY, ExportFormat.STL),
            (),
        ],
        ids=["glb", "stl-glb", "obj-ply-stl", "none"],
    )
    def test_L4_formats_are_passed_on_exactly(self, world, make_request, kit, formats):
        request = make_request(formats=formats)
        report = build_piece(request, world.deps())
        assert tuple(world.call("export").args["options"].formats) == formats
        kit.check_report(report, request, world)
        for fmt in ExportFormat:
            assert (fmt.value in report.files) is (fmt in formats)

    def test_L4_long_subject_still_becomes_the_title(self, world, make_request):
        subject = "s" * 80
        world.interpret_result = InterpretResult(recipe=Recipe(subject=subject), source=RecipeSource.BASELINE)
        build_piece(make_request(), world.deps())
        assert world.call("export").args["options"].title == subject


# ==========================================================================
# build_piece - L5 Blender
# ==========================================================================
class TestBlender:
    def test_L5_off_calls_neither_blender_function(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        request = make_request(blender=BlenderMode.OFF, blender_path=tmp_path / "blender-program")
        report = build_piece(request, world.deps())
        assert not world.ran("find_blender")
        assert not world.ran("finish_in_blender")
        assert report.blender_used is False
        assert report.blender_version is None
        assert "blend" not in report.files and "render" not in report.files
        kit.check_report(report, request, world)

    def test_L5_auto_nothing_found_is_a_warning_not_a_failure(self, world, make_request, kit):
        world.blender_found = None
        request = make_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        assert world.call("find_blender").args["explicit"] is None
        assert not world.ran("finish_in_blender")
        assert any(w.startswith("blender:") for w in report.warnings), report.warnings
        assert report.blender_used is False
        assert "blend" not in report.files and "render" not in report.files
        kit.check_report(report, request, world)

    def test_L5_auto_passes_the_requests_blender_path_to_find_blender(self, world, make_request, tmp_path):
        wanted = tmp_path / "my tools" / "blender.exe"
        build_piece(make_request(blender=BlenderMode.AUTO, blender_path=wanted), world.deps())
        explicit = world.call("find_blender").args["explicit"]
        assert explicit is not None
        assert Path(os.fspath(explicit)) == wanted

    def test_L5_auto_found_runs_blender_with_the_found_path_and_the_name(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "found here" / "blender-program"
        request = make_request(blender=BlenderMode.AUTO, name="rook-3")
        report = build_piece(request, world.deps())
        call = world.call("finish_in_blender")
        assert kit.same_mesh(call.args["mesh"], world.mesh)
        assert kit.same_path(call.args["out_dir"], request.out_dir)
        options = call.args["options"]
        assert isinstance(options, BlenderOptions)
        assert options.blender_path == world.blender_found
        assert options.basename == "rook-3"
        assert report.blender_used is True
        assert report.blender_version == "4.5.3"
        assert kit.same_path(report.files["blend"], request.out_dir / "rook-3.blend")
        assert kit.same_path(report.files["render"], request.out_dir / "rook-3_render.png")
        kit.check_report(report, request, world, blender_ran=True)

    def test_L5_blender_version_unknown_is_reported_as_none(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        world.blender_version = None
        request = make_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        assert report.blender_used is True
        assert report.blender_version is None
        kit.check_report(report, request, world, blender_ran=True)

    @pytest.mark.parametrize("error_type", [BlenderRunError, BlenderNotFoundError, BlenderInputError, BlenderError])
    def test_L5_auto_a_failing_blender_is_a_warning_not_a_failure(self, world, make_request, tmp_path, kit, error_type):
        world.blender_found = tmp_path / "blender-program"
        world.raise_in["finish_in_blender"] = error_type("STANDIN-BLENDER-TROUBLE exit code 3")
        request = make_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        world.call("finish_in_blender")
        assert any(w.startswith("blender:") for w in report.warnings), report.warnings
        assert "blend" not in report.files and "render" not in report.files
        kit.check_report(report, request, world, blender_failed=True)

    def test_L5_require_nothing_found_raises_after_the_files_are_written(self, world, make_request, kit):
        world.blender_found = None
        request = make_request(blender=BlenderMode.REQUIRE, name="queen")
        with pytest.raises(BlenderNotFoundError):
            build_piece(request, world.deps())
        assert world.names() == ["analyze", "build_prompt", "interpret", "build_shape", "export", "find_blender"]
        out_dir = request.out_dir
        assert Recipe.model_validate_json((out_dir / RECIPE_FILE).read_bytes()) == world.recipe
        for extension in MODEL_EXTENSIONS:
            assert (out_dir / f"queen{extension}").is_file()
        assert (out_dir / "preview.png").is_file() and (out_dir / "viewer.html").is_file()
        data = json.loads(kit.read_text(out_dir / REPORT_FILE))
        assert Recipe.model_validate(data["recipe"]) == world.recipe
        assert {"glb", "stl", "ply", "obj", "recipe", "report"} <= set(data["files"])

    def test_L5_require_a_failing_run_reraises_its_error_after_the_files_are_written(
        self, world, make_request, tmp_path, kit
    ):
        trouble = BlenderRunError("STANDIN-BLENDER-TROUBLE exit code 3")
        world.blender_found = tmp_path / "blender-program"
        world.raise_in["finish_in_blender"] = trouble
        request = make_request(blender=BlenderMode.REQUIRE, name="queen")
        with pytest.raises(BlenderRunError) as caught:
            build_piece(request, world.deps())
        assert caught.value is trouble
        world.call("finish_in_blender")
        out_dir = request.out_dir
        assert Recipe.model_validate_json((out_dir / RECIPE_FILE).read_bytes()) == world.recipe
        for extension in MODEL_EXTENSIONS:
            assert (out_dir / f"queen{extension}").is_file()
        data = json.loads(kit.read_text(out_dir / REPORT_FILE))
        assert Recipe.model_validate(data["recipe"]) == world.recipe
        assert {"glb", "stl", "ply", "obj", "recipe", "report"} <= set(data["files"])

    @pytest.mark.parametrize("error_type", [BlenderInputError, BlenderNotFoundError])
    def test_L5_require_any_blender_error_from_the_run_passes_through(self, world, make_request, tmp_path, error_type):
        trouble = error_type("STANDIN-BLENDER-TROUBLE")
        world.blender_found = tmp_path / "blender-program"
        world.raise_in["finish_in_blender"] = trouble
        with pytest.raises(error_type) as caught:
            build_piece(make_request(blender=BlenderMode.REQUIRE), world.deps())
        assert caught.value is trouble

    def test_L5_require_found_and_working_is_like_auto(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        request = make_request(blender=BlenderMode.REQUIRE, blender_path=tmp_path / "blender-program")
        report = build_piece(request, world.deps())
        assert Path(os.fspath(world.call("find_blender").args["explicit"])) == tmp_path / "blender-program"
        assert world.call("finish_in_blender").args["options"].blender_path == world.blender_found
        kit.check_report(report, request, world, blender_ran=True)


# ==========================================================================
# build_piece - L6 files
# ==========================================================================
class TestFiles:
    def test_L6_files_keys_and_contents(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        kit.check_report(report, request, world)
        assert set(report.files) == {
            "glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta",
            "recipe", "regions", "prompt", "schema", "report", "response",
        }

    def test_L6_all_listed_files_are_absolute_existing_and_inside_out_dir(self, world, make_request, kit, tmp_path):
        world.blender_found = tmp_path / "blender-program"
        request = make_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        assert report.files
        for key, path in report.files.items():
            assert Path(path).is_absolute(), key
            assert Path(path).is_file(), key
            assert kit.inside(path, request.out_dir), key

    def test_L6_recipe_json_reads_back_to_an_equal_recipe(self, world, make_request):
        request = make_request()
        report = build_piece(request, world.deps())
        text = (request.out_dir / RECIPE_FILE).read_text(encoding="utf-8")
        assert Recipe.model_validate_json(text) == report.recipe == world.recipe

    def test_L6_regions_png_is_the_prompts_picture(self, world, make_request):
        request = make_request()
        build_piece(request, world.deps())
        assert (request.out_dir / REGIONS_FILE).read_bytes() == world.png

    def test_L6_prompt_txt_contains_system_and_user_text_word_for_word(self, world, make_request, kit):
        request = make_request(description="a green dragon; two red wings (thin)")
        build_piece(request, world.deps())
        prompt = world.prompts[-1]
        assert "a green dragon; two red wings (thin)" in prompt.user
        assert kit.contains_text(request.out_dir / PROMPT_FILE, prompt.system)
        assert kit.contains_text(request.out_dir / PROMPT_FILE, prompt.user)

    def test_L6_reply_schema_json_is_the_prompts_schema(self, world, make_request, kit):
        request = make_request()
        build_piece(request, world.deps())
        assert json.loads(kit.read_text(request.out_dir / SCHEMA_FILE)) == world.schema

    def test_L6_response_txt_holds_the_raw_reply_when_there_is_one(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        assert kit.same_path(report.files["response"], request.out_dir / RESPONSE_FILE)
        assert kit.same_text(kit.read_text(request.out_dir / RESPONSE_FILE), world.interpret_result.raw_response)

    def test_L6_no_response_txt_when_no_model_answered(self, world, make_request):
        world.interpret_result = InterpretResult(recipe=Recipe(), source=RecipeSource.BASELINE, raw_response=None)
        request = make_request()
        report = build_piece(request, world.deps())
        assert "response" not in report.files
        assert not (request.out_dir / RESPONSE_FILE).exists()

    def test_L6_report_json_is_the_report(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        data = json.loads(kit.read_text(request.out_dir / REPORT_FILE))
        assert data["recipe_origin"] == "model"
        assert Recipe.model_validate(data["recipe"]) == report.recipe
        assert set(data["files"]) == set(report.files)
        assert list(data["warnings"]) == list(report.warnings)
        assert data["stats"]["face_count"] == 4
        assert data["blender_used"] is False
        assert set(report.timings_s) == set(data["timings_s"])

    def test_L6_nothing_is_written_outside_out_dir(self, world, make_request, tmp_path, kit, monkeypatch):
        (tmp_path / "current").mkdir()
        monkeypatch.chdir(tmp_path / "current")
        world.blender_found = tmp_path / "blender-program"
        request = make_request(blender=BlenderMode.AUTO, height_mm=60.0)
        before = kit.tree(tmp_path, skip=request.out_dir)
        report = build_piece(request, world.deps())
        assert kit.tree(tmp_path, skip=request.out_dir) == before
        kit.check_report(report, request, world, blender_ran=True)

    def test_L6_nothing_is_written_outside_out_dir_with_a_recipe_file(self, world, make_request, tmp_path, kit, monkeypatch):
        (tmp_path / "current").mkdir()
        monkeypatch.chdir(tmp_path / "current")
        recipe_file = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
        original = recipe_file.read_bytes()
        request = make_request(recipe_file=recipe_file)
        before = kit.tree(tmp_path, skip=request.out_dir)
        build_piece(request, world.deps())
        assert kit.tree(tmp_path, skip=request.out_dir) == before
        assert recipe_file.read_bytes() == original

    def test_L6_out_dir_is_created_when_missing(self, world, make_request):
        request = make_request()
        assert not request.out_dir.exists()
        build_piece(request, world.deps())
        assert request.out_dir.is_dir()

    def test_L6_an_existing_out_dir_keeps_its_other_files(self, world, make_request, kit):
        request = make_request()
        request.out_dir.mkdir(parents=True)
        (request.out_dir / "notes.txt").write_text("my own notes", encoding="utf-8")
        report = build_piece(request, world.deps())
        assert (request.out_dir / "notes.txt").read_text(encoding="utf-8") == "my own notes"
        kit.check_report(report, request, world)

    def test_L6_the_sketch_file_is_left_alone(self, world, make_request):
        request = make_request()
        original = request.sketch.read_bytes()
        build_piece(request, world.deps())
        assert request.sketch.read_bytes() == original


# ==========================================================================
# build_piece - L7 warnings, L8 timings
# ==========================================================================
class TestWarningsAndTimings:
    def test_L7_warnings_are_prefixed_and_in_stage_order(self, world, make_request, kit):
        world.blender_found = None
        request = make_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        kit.check_warnings(report, world)
        stages = [w.split(":", 1)[0] for w in report.warnings]
        assert stages == sorted(stages, key=kit.stages.index)
        assert {"sketch", "interpret", "shape", "export", "blender"} == set(stages)
        assert sum(1 for s in stages if s == "sketch") >= 2

    def test_L7_each_stage_warning_keeps_its_text(self, world, make_request):
        report = build_piece(make_request(), world.deps())
        for stage, text in [
            ("sketch", "SKETCH-WARN-1 the paper is grey"),
            ("sketch", "SKETCH-WARN-2 very small picture"),
            ("interpret", "INTERPRET-WARN-1 the field 'base' was not usable"),
            ("shape", "SHAPE-WARN-1 a part was too thin"),
            ("export", "EXPORT-WARN-1 the preview is small"),
        ]:
            assert any(w.startswith(stage + ":") and text in w for w in report.warnings), (stage, report.warnings)

    def test_L7_no_interpret_warnings_from_a_stage_that_did_not_run(self, world, make_request, tmp_path, kit):
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()))
        report = build_piece(request, world.deps())
        assert not any("INTERPRET-WARN-1" in w for w in report.warnings)
        kit.check_warnings(report, world)

    def test_L7_blender_failure_warning_comes_last(self, world, make_request, tmp_path):
        world.blender_found = tmp_path / "blender-program"
        world.raise_in["finish_in_blender"] = BlenderRunError("STANDIN-BLENDER-TROUBLE")
        report = build_piece(make_request(blender=BlenderMode.AUTO), world.deps())
        assert report.warnings[-1].startswith("blender:")

    def test_L8_timings_for_every_stage_that_ran_and_total(self, world, make_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        report = build_piece(make_request(blender=BlenderMode.AUTO), world.deps())
        assert {"sketch", "interpret", "shape", "export", "blender", "total"} <= set(report.timings_s)
        kit.check_timings(report, world, blender_ran=True)

    def test_L8_timings_without_interpret_and_blender(self, world, make_request, tmp_path, kit):
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()))
        report = build_piece(request, world.deps())
        assert {"sketch", "shape", "export", "total"} <= set(report.timings_s)
        kit.check_timings(report, world, blender_ran=False)

    def test_L8_timings_are_seconds_actually_spent(self, world, make_request):
        world.delay_in["build_shape"] = 0.6
        report = build_piece(make_request(), world.deps())
        assert report.timings_s["shape"] >= 0.5
        assert report.timings_s["total"] >= 0.5
        assert report.timings_s["sketch"] < 0.5, "the pause in the shape stage was booked on the sketch stage"
        assert report.timings_s["total"] < 30.0


# ==========================================================================
# build_piece - errors
# ==========================================================================
class TestBuildErrors:
    @pytest.mark.parametrize(
        "not_a_request",
        [None, {}, {"sketch": "s.png", "out_dir": "out"}, "s.png", 42, ["s.png", "out"], object()],
        ids=["none", "empty-dict", "dict", "str", "int", "list", "object"],
    )
    def test_error_request_is_not_a_build_request(self, world, not_a_request):
        with pytest.raises(PipelineInputError):
            build_piece(not_a_request, world.deps())
        assert world.calls == []

    def test_error_request_of_another_contract_type(self, world, make_request, tmp_path):
        with pytest.raises(PipelineInputError):
            build_piece(SketchOptions(), world.deps())
        with pytest.raises(PipelineInputError):
            build_piece(tmp_path, world.deps())

    @pytest.mark.parametrize("kind", ["dict", "str", "int", "list", "function", "namespace", "object"])
    def test_error_deps_is_neither_none_nor_deps(self, world, make_request, kind):
        real = world.deps()
        not_deps = {
            "dict": {"analyze": real.analyze},
            "str": "deps",
            "int": 7,
            "list": [real.analyze, real.build_prompt],
            "function": real.analyze,
            "namespace": SimpleNamespace(
                analyze=real.analyze, build_prompt=real.build_prompt, interpret=real.interpret,
                build_shape=real.build_shape, export=real.export, find_blender=real.find_blender,
                finish_in_blender=real.finish_in_blender,
            ),
            "object": object(),
        }[kind]
        with pytest.raises(PipelineInputError):
            build_piece(make_request(), not_deps)
        assert world.calls == []

    def test_error_recipe_file_is_missing(self, world, make_request, tmp_path):
        with pytest.raises(PipelineInputError):
            build_piece(make_request(recipe_file=tmp_path / "no such recipe.json"), world.deps())
        assert not world.ran("build_shape")

    def test_error_recipe_file_is_a_folder(self, world, make_request, tmp_path):
        (tmp_path / "a folder.json").mkdir()
        with pytest.raises(PipelineInputError):
            build_piece(make_request(recipe_file=tmp_path / "a folder.json"), world.deps())

    @pytest.mark.parametrize(
        "content",
        [b"", b"this is not json", b"{", b"[1, 2, 3]", b'"pawn"', b"null", b"42",
         b"\xff\xfe\x00\x01 not text at all \x80\x81"],
        ids=["empty", "prose", "half-object", "list", "string", "null", "number", "bytes"],
    )
    def test_error_recipe_file_is_not_a_recipe(self, world, make_request, tmp_path, content):
        recipe_file = tmp_path / "broken.json"
        recipe_file.write_bytes(content)
        with pytest.raises(PipelineInputError):
            build_piece(make_request(recipe_file=recipe_file), world.deps())
        assert not world.ran("build_shape")

    @pytest.mark.parametrize(
        "content, names",
        [
            ('{"stile": "pawn"}', ("stile",)),
            ('{"style": "banana"}', ("style",)),
            ('{"thickness": 7}', ("thickness",)),
            ('{"tuning": {"height_mm": 9999}}', ("height_mm", "tuning")),
            ('{"tuning": {"hieght_mm": 40}}', ("hieght_mm", "tuning")),
            ('{"parts": [{"regions": [1], "build": "weld"}]}', ("build", "parts")),
            ('{"base_color": [300, 0, 0]}', ("base_color",)),
            ('{"version": 2}', ("version",)),
        ],
        ids=["misspelled", "bad-style", "bad-thickness", "height-too-big", "misspelled-tuning", "bad-build", "bad-colour", "bad-version"],
    )
    def test_error_recipe_file_message_says_which_field_is_wrong(self, world, make_request, tmp_path, content, names):
        # For a field inside "tuning" or "parts", naming the field itself or
        # the group it sits in both count as "saying which field is wrong".
        recipe_file = tmp_path / "typo.json"
        recipe_file.write_text(content, encoding="utf-8")
        with pytest.raises(PipelineInputError) as caught:
            build_piece(make_request(recipe_file=recipe_file), world.deps())
        message = str(caught.value)
        assert any(name in message for name in names), f"the message names none of {names}: {message}"
        assert not world.ran("build_shape")

    def test_error_out_dir_exists_as_a_file(self, world, make_request, tmp_path):
        taken = tmp_path / "taken"
        taken.write_text("I am a file", encoding="utf-8")
        with pytest.raises(PipelineInputError):
            build_piece(make_request(out_dir=taken), world.deps())
        assert taken.read_text(encoding="utf-8") == "I am a file"
        assert not world.ran("export")

    def test_error_height_makes_the_interpreted_recipe_invalid(self, world, make_request):
        # the stand-in recipe has a 3 mm stand: allowed for 40 mm, too tall for a 5 mm piece
        with pytest.raises(PipelineInputError):
            build_piece(make_request(height_mm=5.0), world.deps())
        assert not world.ran("build_shape")

    def test_error_height_makes_the_recipe_file_invalid(self, world, make_request, tmp_path):
        saved = Recipe(tuning=Tuning(height_mm=40.0, base_height_mm=15.0))
        recipe_file = write_recipe(tmp_path / "saved.json", saved)
        with pytest.raises(PipelineInputError):
            build_piece(make_request(recipe_file=recipe_file, height_mm=20.0), world.deps())
        assert not world.ran("build_shape")

    def test_error_pipeline_input_error_is_a_sketch2piece_error(self, world):
        with pytest.raises(Sketch2PieceError) as caught:
            build_piece(None, world.deps())
        assert isinstance(caught.value, PipelineError)

    @pytest.mark.parametrize(
        "stage, error_type",
        [
            ("analyze", SketchInputError),
            ("analyze", SketchEmptyError),
            ("build_prompt", InterpretInputError),
            ("interpret", ModelUnavailableError),
            ("interpret", InterpretInputError),
            ("build_shape", ShapeEmptyError),
            ("build_shape", ShapeInputError),
            ("export", ExportIOError),
            ("export", ExportInputError),
        ],
        ids=lambda value: value if isinstance(value, str) else value.__name__,
    )
    def test_error_stage_errors_pass_through_unchanged(self, world, make_request, stage, error_type):
        trouble = error_type(f"STANDIN-TROUBLE in {stage}")
        world.raise_in[stage] = trouble
        with pytest.raises(error_type) as caught:
            build_piece(make_request(), world.deps())
        assert caught.value is trouble
        assert type(caught.value) is error_type
        assert world.names()[-1] == stage, "no later stage may run after a stage failed"


# ==========================================================================
# write_prompt
# ==========================================================================
class TestWritePrompt:
    def test_write_prompt_calls_analyze_and_build_prompt_once_each_and_nothing_else(self, world, make_request):
        write_prompt(make_request(blender=BlenderMode.AUTO), world.deps())
        assert world.names() == ["analyze", "build_prompt"]

    def test_write_prompt_arguments(self, world, make_request, kit):
        options = SketchOptions(work_size=64)
        request = make_request(description="a yellow duck", sketch_options=options)
        write_prompt(request, world.deps())
        analyze = world.call("analyze")
        assert Path(os.fspath(analyze.args["source"])) == request.sketch
        assert analyze.args["options"] == options
        prompt = world.call("build_prompt")
        assert prompt.args["description"] == "a yellow duck"
        assert kit.same_analysis(prompt.args["analysis"], world.analysis)
        assert prompt.args["include_image"] is True

    def test_write_prompt_report_and_the_three_files(self, world, make_request, kit):
        request = make_request(description="a yellow duck")
        report = write_prompt(request, world.deps())
        assert isinstance(report, PromptReport)
        kit.check_prompt_report(report, request, world)
        assert "a yellow duck" in report.prompt.user

    def test_write_prompt_files_are_exactly_as_build_piece_writes_them(self, world, make_request, kit):
        prompt_request = make_request(description="the same words")
        build_request = make_request(description="the same words")
        write_prompt(prompt_request, world.deps())
        other = kit.World()
        build_piece(build_request, other.deps())
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (prompt_request.out_dir / name).read_bytes() == (build_request.out_dir / name).read_bytes(), name

    def test_write_prompt_builds_no_model_and_asks_no_model(self, world, make_request):
        request = make_request()
        write_prompt(request, world.deps())
        names = [p.name for p in request.out_dir.iterdir()]
        assert not any(name.endswith(MODEL_EXTENSIONS + (".blend",)) for name in names), names
        assert RESPONSE_FILE not in names
        assert not world.ran("interpret") and not world.ran("build_shape") and not world.ran("export")
        assert not world.ran("find_blender") and not world.ran("finish_in_blender")

    def test_write_prompt_creates_out_dir(self, world, make_request):
        request = make_request()
        assert not request.out_dir.exists()
        write_prompt(request, world.deps())
        assert request.out_dir.is_dir()

    def test_write_prompt_writes_nothing_outside_out_dir(self, world, make_request, tmp_path, kit, monkeypatch):
        (tmp_path / "current").mkdir()
        monkeypatch.chdir(tmp_path / "current")
        request = make_request()
        before = kit.tree(tmp_path, skip=request.out_dir)
        write_prompt(request, world.deps())
        assert kit.tree(tmp_path, skip=request.out_dir) == before

    @pytest.mark.parametrize("not_a_request", [None, {}, "s.png", 42], ids=["none", "dict", "str", "int"])
    def test_write_prompt_error_request_is_not_a_build_request(self, world, not_a_request):
        with pytest.raises(PipelineInputError):
            write_prompt(not_a_request, world.deps())
        assert world.calls == []

    @pytest.mark.parametrize("not_deps", [{}, "deps", 7, object()], ids=["dict", "str", "int", "object"])
    def test_write_prompt_error_deps_is_neither_none_nor_deps(self, world, make_request, not_deps):
        with pytest.raises(PipelineInputError):
            write_prompt(make_request(), not_deps)

    def test_write_prompt_error_out_dir_exists_as_a_file(self, world, make_request, tmp_path):
        taken = tmp_path / "taken"
        taken.write_text("I am a file", encoding="utf-8")
        with pytest.raises(PipelineInputError):
            write_prompt(make_request(out_dir=taken), world.deps())
        assert taken.read_text(encoding="utf-8") == "I am a file"

    @pytest.mark.parametrize(
        "stage, error_type",
        [("analyze", SketchInputError), ("analyze", SketchEmptyError), ("build_prompt", InterpretInputError)],
        ids=lambda value: value if isinstance(value, str) else value.__name__,
    )
    def test_write_prompt_stage_errors_pass_through_unchanged(self, world, make_request, stage, error_type):
        trouble = error_type(f"STANDIN-TROUBLE in {stage}")
        world.raise_in[stage] = trouble
        with pytest.raises(error_type) as caught:
            write_prompt(make_request(), world.deps())
        assert caught.value is trouble


# ==========================================================================
# BuildRequest - what the piece wears (revision 3)
# ==========================================================================
def pictures_for(folder: Path, *ids: str) -> dict[str, Path]:
    return {item_id: folder / f"{item_id}.png" for item_id in ids}


class TestBuildRequestOutfit:
    def test_request_wears_nothing_by_default(self, tmp_path):
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out")
        assert request.outfit == Outfit()
        assert request.outfit.items == ()
        assert request.item_pictures == {}

    def test_request_accepts_an_outfit_with_one_picture_per_item(self, tmp_path, kit):
        outfit = kit.standin_outfit()
        pictures = pictures_for(tmp_path, "sword", "old-hat", "cape_2")
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=pictures)
        assert request.outfit == outfit
        assert request.item_pictures == pictures
        assert all(isinstance(path, Path) for path in request.item_pictures.values())

    def test_request_accepts_the_outfit_as_plain_data_and_the_pictures_as_text(self, tmp_path, kit):
        outfit = kit.standin_outfit()
        pictures = pictures_for(tmp_path, "sword", "old-hat", "cape_2")
        request = BuildRequest(
            sketch=tmp_path / "s.png",
            out_dir=tmp_path / "out",
            outfit=json.loads(outfit.model_dump_json()),
            item_pictures={item_id: str(path) for item_id, path in pictures.items()},
        )
        assert request.outfit == outfit
        assert request.item_pictures == pictures

    @pytest.mark.parametrize("left_out", ["sword", "old-hat", "cape_2"])
    def test_request_needs_a_picture_for_every_item_hidden_ones_included(self, tmp_path, kit, left_out):
        outfit = kit.standin_outfit()  # "old-hat" is put away (hidden)
        pictures = pictures_for(tmp_path, *(item.id for item in outfit.items if item.id != left_out))
        with pytest.raises(ValidationError) as caught:
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=pictures)
        assert left_out in str(caught.value), "the message must say which item has no picture"

    def test_request_refuses_a_picture_for_an_item_the_outfit_does_not_have(self, tmp_path, kit):
        outfit = kit.standin_outfit()
        pictures = pictures_for(tmp_path, "sword", "old-hat", "cape_2", "shield")
        with pytest.raises(ValidationError) as caught:
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=outfit, item_pictures=pictures)
        assert "shield" in str(caught.value)

    def test_request_refuses_pictures_without_an_outfit(self, tmp_path):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", item_pictures=pictures_for(tmp_path, "sword"))

    def test_request_refuses_an_outfit_without_pictures(self, tmp_path, kit):
        with pytest.raises(ValidationError):
            BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=kit.make_outfit("sword"))

    def test_request_matches_item_ids_letter_for_letter(self, tmp_path, kit):
        with pytest.raises(ValidationError):
            BuildRequest(
                sketch=tmp_path / "s.png", out_dir=tmp_path / "out",
                outfit=kit.make_outfit("sword"), item_pictures=pictures_for(tmp_path, "Sword"),
            )

    def test_request_an_emptied_outfit_needs_no_pictures(self, tmp_path):
        request = BuildRequest(sketch=tmp_path / "s.png", out_dir=tmp_path / "out", outfit=Outfit(revision=6))
        assert request.outfit.items == () and request.item_pictures == {}

    @pytest.mark.parametrize(
        "not_an_outfit",
        [None, "sword", 7, ["sword"], {"items": [{"id": "sword"}, {"id": "sword"}]}, {"items": [{"id": "has space"}]},
         {"items": [{"id": f"item{k}"} for k in range(13)]}, {"itmes": []}],
        ids=["none", "text", "number", "list", "same-id-twice", "unusable-id", "13-items", "misspelt-field"],
    )
    def test_request_refuses_what_is_not_an_outfit(self, tmp_path, not_an_outfit):
        ids = []
        if isinstance(not_an_outfit, dict):
            ids = list(dict.fromkeys(item["id"] for item in not_an_outfit.get("items", [])))
        with pytest.raises(ValidationError):
            BuildRequest(
                sketch=tmp_path / "s.png", out_dir=tmp_path / "out",
                outfit=not_an_outfit, item_pictures=pictures_for(tmp_path, *ids),
            )

    @pytest.mark.parametrize("not_pictures", [None, "sword.png", ["sword.png"], 7], ids=["none", "text", "list", "number"])
    def test_request_refuses_item_pictures_that_are_not_a_table(self, tmp_path, kit, not_pictures):
        with pytest.raises(ValidationError):
            BuildRequest(
                sketch=tmp_path / "s.png", out_dir=tmp_path / "out",
                outfit=kit.make_outfit("sword"), item_pictures=not_pictures,
            )


# ==========================================================================
# build_piece - L9 a piece that wears items
# ==========================================================================
ITEM_STEPS = ["item_layers", "analyze_layers", "dress"]
ITEM_ROUTE = ["analyze", "build_prompt", "interpret", *ITEM_STEPS, "build_shape", "export"]


class TestItemsOrder:
    def test_L9_order_of_all_ten_functions_each_called_once(self, world, make_dressed_request, tmp_path):
        world.blender_found = tmp_path / "blender-program"
        report = build_piece(make_dressed_request(blender=BlenderMode.AUTO), world.deps())
        assert isinstance(report, BuildReport)
        assert world.names() == [*ITEM_ROUTE, "find_blender", "finish_in_blender"]

    def test_L9_order_without_blender(self, world, make_dressed_request):
        build_piece(make_dressed_request(blender=BlenderMode.OFF), world.deps())
        assert world.names() == ITEM_ROUTE

    def test_L9_order_with_a_recipe_file_skips_interpret_only(self, world, make_dressed_request, tmp_path, kit):
        recipe_file = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
        build_piece(make_dressed_request(recipe_file=recipe_file), world.deps())
        assert world.names() == [name for name in ITEM_ROUTE if name != "interpret"]

    def test_L9_the_piece_is_read_and_interpreted_on_its_own_first(self, world, make_dressed_request, kit):
        options = SketchOptions(work_size=48, max_colors=5, close_gaps_px=1)
        request = make_dressed_request(description="a knight in a hurry", sketch_options=options)
        build_piece(request, world.deps())
        call = world.call("analyze")
        assert Path(os.fspath(call.args["source"])) == request.sketch
        assert call.args["options"] == options
        # the question and the recipe are about the piece's OWN drawing, not the stacked one
        for name in ("build_prompt", "interpret"):
            assert kit.same_analysis(world.call(name).args["analysis"], world.analysis), name
            assert world.call(name).args["description"] == "a knight in a hurry"
        assert world.call("build_prompt").args["include_image"] is True
        assert world.call("interpret").args["model"] == request.model

    def test_L9_item_layers_gets_the_outfit_and_the_pictures(self, world, make_dressed_request):
        request = make_dressed_request()
        build_piece(request, world.deps())
        call = world.call("item_layers")
        assert call.args["outfit"] == request.outfit
        pictures = call.args["pictures"]
        assert isinstance(pictures, Mapping)
        assert {item_id: Path(os.fspath(path)) for item_id, path in pictures.items()} == request.item_pictures

    def test_L9_analyze_layers_gets_the_sketch_what_item_layers_answered_and_the_options(self, world, make_dressed_request):
        options = SketchOptions(work_size=48, max_colors=5, close_gaps_px=1)
        request = make_dressed_request(sketch_options=options)
        build_piece(request, world.deps())
        call = world.call("analyze_layers")
        assert Path(os.fspath(call.args["base"])) == request.sketch
        assert isinstance(call.args["extras"], (list, tuple))
        assert tuple(call.args["extras"]) == world.extras, "analyze_layers must get exactly what item_layers answered"
        assert call.args["options"] == options

    def test_L9_analyze_layers_gets_the_default_sketch_options(self, world, make_dressed_request):
        request = make_dressed_request()
        build_piece(request, world.deps())
        assert world.call("analyze_layers").args["options"] == request.sketch_options == SketchOptions()

    def test_L9_dress_gets_the_base_recipe_the_outfit_and_the_stacked_drawing(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        build_piece(request, world.deps())
        call = world.call("dress")
        assert call.args["recipe"] == world.recipe, "dress must get the piece's own recipe"
        assert call.args["outfit"] == request.outfit
        assert kit.same_analysis(call.args["analysis"], world.stacked_analysis)
        assert not kit.same_analysis(call.args["analysis"], world.analysis)

    def test_L9_build_shape_gets_the_stacked_drawing_and_the_dressed_recipe(self, world, make_dressed_request, kit):
        report = build_piece(make_dressed_request(), world.deps())
        call = world.call("build_shape")
        assert kit.same_analysis(call.args["analysis"], world.stacked_analysis)
        assert not kit.same_analysis(call.args["analysis"], world.analysis)
        assert call.args["recipe"] == world.dressed.recipe == kit.standin_dressed(world.recipe)
        assert call.args["recipe"] != world.recipe
        assert report.recipe == call.args["recipe"]

    def test_L9_the_overrides_go_into_the_base_recipe_before_it_is_dressed(self, world, make_dressed_request, kit):
        request = make_dressed_request(height_mm=64.0, mesh_step=5)
        report = build_piece(request, world.deps())
        base = world.call("dress").args["recipe"]
        assert base == with_tuning(world.recipe, height_mm=64.0, mesh_step=5)
        # ... and what dress makes of it is used as it is (the stand-in makes the piece
        # half as tall again, as the real one does for a piece that carries something tall)
        assert report.recipe == kit.standin_dressed(base)
        assert report.recipe.tuning.height_mm == 96.0
        assert report.recipe.tuning.mesh_step == 5
        kit.check_report(report, request, world)

    def test_L9_a_recipe_file_is_the_pieces_own_recipe(self, world, make_dressed_request, tmp_path, kit):
        saved = with_tuning(kit.standin_recipe().model_copy(update={"subject": "saved by hand"}), height_mm=77.0)
        request = make_dressed_request(recipe_file=write_recipe(tmp_path / "base_recipe.json", saved))
        report = build_piece(request, world.deps())
        assert not world.ran("interpret")
        assert world.call("dress").args["recipe"] == saved
        assert report.recipe_origin is RecipeOrigin.FILE
        assert report.recipe == kit.standin_dressed(saved)
        kit.check_report(report, request, world)

    def test_L9_export_and_blender_get_the_dressed_piece(self, world, make_dressed_request, tmp_path, kit):
        world.blender_found = tmp_path / "blender-program"
        request = make_dressed_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        assert kit.same_mesh(world.call("export").args["mesh"], world.mesh)
        assert kit.same_mesh(world.call("finish_in_blender").args["mesh"], world.mesh)
        assert world.call("export").args["options"].title == "stand-in dragon"
        kit.check_report(report, request, world, blender_ran=True)

    def test_L9_an_outfit_whose_items_are_all_put_away_still_takes_the_item_steps(self, world, make_request, tmp_path, kit):
        outfit = Outfit(revision=3, items=(Item(id="sword", hidden=True), Item(id="hat", hidden=True)))
        request = make_request(outfit=outfit, item_pictures=pictures_for(tmp_path, "sword", "hat"))
        report = build_piece(request, world.deps())
        assert world.names() == ITEM_ROUTE
        kit.check_report(report, request, world)
        assert Outfit.model_validate_json((request.out_dir / OUTFIT_FILE).read_bytes()) == outfit


class TestItemsFiles:
    def test_L9_the_two_file_names(self):
        assert BASE_RECIPE_FILE == "base_recipe.json"
        assert OUTFIT_FILE == "outfit.json"

    def test_L9_recipe_json_holds_the_dressed_recipe_and_base_recipe_json_the_pieces_own(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        dressed = Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes())
        base = Recipe.model_validate_json((request.out_dir / BASE_RECIPE_FILE).read_bytes())
        assert dressed == report.recipe == kit.standin_dressed(world.recipe)
        assert base == world.recipe
        assert base != dressed

    def test_L9_outfit_json_reads_back_to_an_equal_outfit(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        build_piece(request, world.deps())
        read_back = Outfit.model_validate_json(kit.read_text(request.out_dir / OUTFIT_FILE))
        assert read_back == request.outfit == kit.standin_outfit()
        assert [item.id for item in read_back.items] == ["sword", "old-hat", "cape_2"]
        assert read_back.item("old-hat").hidden is True, "an item that is put away stays in the outfit"
        assert read_back.revision == 7

    def test_L9_files_lists_base_recipe_and_outfit(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        assert kit.same_path(report.files["base_recipe"], request.out_dir / BASE_RECIPE_FILE)
        assert kit.same_path(report.files["outfit"], request.out_dir / OUTFIT_FILE)
        for key in ("base_recipe", "outfit", "recipe"):
            assert Path(report.files[key]).is_absolute() and Path(report.files[key]).is_file(), key
        assert set(report.files) == set(world.exported) | OWN_KEYS | {"response", "base_recipe", "outfit"}

    def test_L9_the_report_carries_the_requests_outfit(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        assert report.outfit == request.outfit
        data = json.loads(kit.read_text(request.out_dir / REPORT_FILE))
        assert Outfit.model_validate(data["outfit"]) == request.outfit
        assert Recipe.model_validate(data["recipe"]) == report.recipe
        assert {"base_recipe", "outfit"} <= set(data["files"])

    @pytest.mark.parametrize("route", ["interpreted", "recipe-file", "overrides", "blender", "blender-missing", "plain-mesh"])
    def test_L9_everything_the_report_promises_for_a_dressed_piece(self, world, make_dressed_request, tmp_path, kit, route):
        settings = {}
        blender_ran = False
        if route == "recipe-file":
            settings["recipe_file"] = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
        elif route == "overrides":
            settings.update(height_mm=120.0, mesh_step=1, sprite_frames=0, formats=("stl",))
        elif route == "blender":
            world.blender_found = tmp_path / "blender-program"
            settings["blender"] = BlenderMode.REQUIRE
            blender_ran = True
        elif route == "blender-missing":
            settings["blender"] = BlenderMode.AUTO
        elif route == "plain-mesh":
            world.use_mesh(kit.plain_mesh())
        request = make_dressed_request(**settings)
        report = build_piece(request, world.deps())
        kit.check_report(report, request, world, blender_ran=blender_ran)

    def test_L9_whatever_dress_answers_is_what_is_built_saved_and_reported(self, world, make_dressed_request, kit):
        other = Recipe(
            subject="dressed by the stand-in", style=Style.TOKEN, thickness=Thickness.ROUND, base=BaseShape.NONE,
            parts=(Part(name="cape_2", regions=(4,), build=Build.INFLATE, thickness=Thickness.FLAT, layer=Layer.BACK),),
            tuning=Tuning(height_mm=123.5, mesh_step=7),
        )
        world.dress_result = DressResult(recipe=other, warnings=("ITEMS-WARN-9 the hat covers the head",))
        request = make_dressed_request(height_mm=64.0)
        report = build_piece(request, world.deps())
        assert world.call("build_shape").args["recipe"] == other
        assert report.recipe == other
        assert Recipe.model_validate_json((request.out_dir / RECIPE_FILE).read_bytes()) == other
        base = Recipe.model_validate_json((request.out_dir / BASE_RECIPE_FILE).read_bytes())
        assert base == with_tuning(world.recipe, height_mm=64.0)
        assert any(w.startswith("items:") and "ITEMS-WARN-9 the hat covers the head" in w for w in report.warnings)

    def test_L9_nothing_is_written_outside_out_dir_and_the_pictures_are_left_alone(
        self, world, make_dressed_request, item_files, tmp_path, kit, monkeypatch
    ):
        (tmp_path / "current").mkdir()
        monkeypatch.chdir(tmp_path / "current")
        request = make_dressed_request()
        originals = {item_id: path.read_bytes() for item_id, path in item_files.items()}
        before = kit.tree(tmp_path, skip=request.out_dir)
        build_piece(request, world.deps())
        assert kit.tree(tmp_path, skip=request.out_dir) == before
        assert {item_id: path.read_bytes() for item_id, path in item_files.items()} == originals

    def test_L9_base_recipe_json_builds_the_same_piece_again_with_other_items_without_a_model(
        self, world, make_request, make_dressed_request, item_files, kit
    ):
        first = make_dressed_request(height_mm=64.0)
        build_piece(first, world.deps())
        base = world.call("dress").args["recipe"]
        saved = first.out_dir / BASE_RECIPE_FILE

        # the same piece with something else on ...
        second_world = kit.World()
        second = make_request(
            recipe_file=saved, outfit=kit.make_outfit("shield"), item_pictures={"shield": item_files["sword"]}
        )
        report = build_piece(second, second_world.deps())
        assert not second_world.ran("interpret"), "no model may be asked when the piece's own recipe is given"
        assert second_world.call("dress").args["recipe"] == base
        assert report.recipe_origin is RecipeOrigin.FILE
        assert Recipe.model_validate_json((second.out_dir / BASE_RECIPE_FILE).read_bytes()) == base
        kit.check_report(report, second, second_world)

        # ... and with nothing on: the plain piece
        third_world = kit.World()
        third = make_request(recipe_file=saved)
        plain = build_piece(third, third_world.deps())
        assert plain.recipe == base
        assert third_world.names() == ["analyze", "build_prompt", "build_shape", "export"]
        kit.check_report(plain, third, third_world)


class TestItemsWarningsAndTimings:
    def test_L9_the_stacked_drawings_warnings_are_sketch_warnings_and_those_of_dress_items_warnings(
        self, world, make_dressed_request
    ):
        report = build_piece(make_dressed_request(), world.deps())
        for stage, text in [
            ("sketch", "SKETCH-WARN-1 the paper is grey"),
            ("sketch", "SKETCH-WARN-2 very small picture"),
            ("interpret", "INTERPRET-WARN-1 the field 'base' was not usable"),
            ("sketch", "STACK-WARN-1 item 2 has nothing to show"),
            ("sketch", "STACK-WARN-2 the sword is very small"),
            ("items", "ITEMS-WARN-1 nothing of 'cape_2' is visible"),
            ("shape", "SHAPE-WARN-1 a part was too thin"),
            ("export", "EXPORT-WARN-1 the preview is small"),
        ]:
            assert any(w.startswith(stage + ":") and text in w for w in report.warnings), (stage, text, report.warnings)
        assert all(w.startswith("items:") for w in report.warnings if "ITEMS-WARN" in w)
        assert all(w.startswith("sketch:") for w in report.warnings if "STACK-WARN" in w)

    def test_L9_warnings_come_in_the_order_the_steps_ran(self, world, make_dressed_request, kit):
        world.blender_found = None
        request = make_dressed_request(blender=BlenderMode.AUTO)
        report = build_piece(request, world.deps())
        kit.check_warnings(report, world)

        def place(text: str) -> int:
            found = [index for index, warning in enumerate(report.warnings) if text in warning]
            assert len(found) == 1, f"{text!r} is reported {len(found)} times"
            return found[0]

        steps = [place(text) for text in ("SKETCH-WARN-2", "STACK-WARN-1", "ITEMS-WARN-1", "SHAPE-WARN-1", "EXPORT-WARN-1")]
        assert steps == sorted(steps), report.warnings
        assert place("INTERPRET-WARN-1") < place("ITEMS-WARN-1")
        assert place("SKETCH-WARN-1") < place("INTERPRET-WARN-1")
        assert report.warnings[-1].startswith("blender:")

    def test_L9_every_warning_of_dress_is_passed_on(self, world, make_dressed_request):
        world.dress_warnings = ("ITEMS-WARN-A the sword is hidden behind the shield", "ITEMS-WARN-B", "ITEMS-WARN-C a part was dropped")
        report = build_piece(make_dressed_request(), world.deps())
        for text in world.dress_warnings:
            assert any(w.startswith("items:") and text in w for w in report.warnings), text

    def test_L9_timings_has_items(self, world, make_dressed_request, kit):
        report = build_piece(make_dressed_request(), world.deps())
        assert {"sketch", "interpret", "items", "shape", "export", "total"} <= set(report.timings_s)
        kit.check_timings(report, world, blender_ran=False)

    def test_L9_the_time_of_the_item_steps_is_booked_as_items(self, world, make_dressed_request):
        world.delay_in["analyze_layers"] = 0.35
        world.delay_in["dress"] = 0.35
        report = build_piece(make_dressed_request(), world.deps())
        assert report.timings_s["items"] >= 0.6
        assert report.timings_s["total"] >= 0.6
        assert report.timings_s["shape"] < 0.5, "the pause in the item steps was booked on the shape stage"
        assert report.timings_s["interpret"] < 0.5, "the pause in the item steps was booked on the interpret stage"
        assert report.timings_s["total"] < 30.0


# ==========================================================================
# build_piece - L7 NO SENTENCE TWICE (revision 3.1)
# ==========================================================================
SAME = "SAME-WARN the outline does not quite join up"
OTHER = "OTHER-WARN something else altogether"

ONE_CHARACTER_APART = [
    ("a capital", "the outline does not quite join up", "The outline does not quite join up"),
    ("a full stop", "the outline does not quite join up", "the outline does not quite join up."),
    ("a number", "item 2 has nothing to show", "item 3 has nothing to show"),
    ("an accent", "the cafe is too small", "the caf\u00e9 is too small"),
    ("one letter more", "a very small picture", "a very small pictures"),
    ("a blank inside", "the outline is open", "the out line is open"),
    ("quoting a stage", "the outline is open", "sketch: the outline is open"),
]
"""Pairs of warnings that are NOT the same sentence, however alike they look."""


class TestNoSentenceTwice:
    """L7: "a warning whose whole text (prefix included) has already been
    collected is not added again."  A piece that wears items is read twice -
    on its own, then with its items - and both readings report what the
    piece's own drawing has to say."""

    @staticmethod
    def in_the_file(request, kit) -> list[tuple[str, str]]:
        """The warnings report.json lists, as (stage, sentence)."""
        return kit.said(kit.load_report(request.out_dir)["warnings"])

    def test_L7_the_pieces_own_warning_is_not_repeated_for_the_piece_with_its_items(self, world, make_dressed_request, kit):
        world.say("analyze", (SAME, "SKETCH-WARN-2 very small picture"))
        world.say("analyze_layers", (SAME, "STACK-WARN-2 the sword is very small"))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        assert len([w for w in report.warnings if SAME in w]) == 1, f"the same sentence is listed twice: {report.warnings!r}"
        got = kit.said(report.warnings)
        # ... at the place of its first occurrence: where the piece's own reading said it
        assert got[0] == ("sketch", SAME)
        places = [got.index(("sketch", text)) for text in (SAME, "SKETCH-WARN-2 very small picture", "STACK-WARN-2 the sword is very small")]
        assert places == sorted(places), report.warnings
        assert got in kit.warnings_by_the_book(world, worn=True)
        assert self.in_the_file(request, kit) == got, "report.json must list what the report lists"
        kit.check_report(report, request, world)

    def test_L7_a_stacked_drawing_with_nothing_new_to_say_adds_nothing(self, world, make_dressed_request, kit):
        both = ("SAME-1 the paper is grey", "SAME-2 the outline does not quite join up")
        world.say("analyze", both)
        world.say("analyze_layers", tuple(reversed(both)))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        got = kit.said(report.warnings)
        assert [sentence for stage, sentence in got if stage == "sketch"] == list(both), report.warnings
        assert self.in_the_file(request, kit) == got
        kit.check_report(report, request, world)

    @pytest.mark.parametrize("turned_round", [False, True], ids=["as listed", "the other way round"])
    @pytest.mark.parametrize("label, first, second", ONE_CHARACTER_APART, ids=[pair[0] for pair in ONE_CHARACTER_APART])
    def test_L7_warnings_that_differ_in_one_character_both_stay(
        self, world, make_dressed_request, kit, label, first, second, turned_round
    ):
        if turned_round:
            first, second = second, first
        world.say("analyze", (first,))
        world.say("analyze_layers", (second, first))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        got = kit.said(report.warnings)
        assert [sentence for stage, sentence in got if stage == "sketch"] == [first, second], report.warnings
        assert self.in_the_file(request, kit) == got

    def test_L7_the_same_words_from_different_stages_stay_once_for_each_stage(self, world, make_dressed_request, kit):
        for step in ("analyze", "interpret", "analyze_layers", "dress", "build_shape", "export"):
            world.say(step, (SAME,))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        # (the two readings of the drawing are both 'sketch:' - that one is said once)
        assert kit.said(report.warnings) == [(stage, SAME) for stage in ("sketch", "interpret", "items", "shape", "export")]
        assert self.in_the_file(request, kit) == kit.said(report.warnings)
        kit.check_report(report, request, world)

    def test_L7_a_long_mixed_list_keeps_each_sentence_where_it_first_stood(self, world, make_dressed_request, kit):
        a, b, c, d, e, f = (f"WARN-{letter} sentence {letter}" for letter in "ABCDEF")
        world.say("analyze", (a, b, a))
        world.say("interpret", (a, e, e))
        world.say("analyze_layers", (b, c, a, c))
        world.say("dress", (a, d, d, a))
        world.say("build_shape", (a, a))
        world.say("export", (f, a, f))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        own, late = [("sketch", a), ("sketch", b)], [("sketch", c)]
        reply = [("interpret", a), ("interpret", e)]
        rest = [("items", a), ("items", d), ("shape", a), ("export", f), ("export", a)]
        # the stacked drawing's new sentence stands where that step ran - or with the other
        # 'sketch:' warnings: the contract can be read both ways
        allowed = [own + reply + late + rest, own + late + reply + rest]
        assert kit.warnings_by_the_book(world, worn=True) == allowed, "(the helper spells the rule out the same way)"
        assert kit.said(report.warnings) in allowed, report.warnings
        assert self.in_the_file(request, kit) == kit.said(report.warnings)

    def test_L7_without_items_nothing_changes(self, world, make_request, kit):
        # the stand-ins of the item steps would say the same thing - but nobody asks them
        world.say("analyze", (SAME, "SKETCH-WARN-2 very small picture"))
        world.say("analyze_layers", (SAME,))
        world.say("dress", (SAME,))
        request = make_request()
        report = build_piece(request, world.deps())
        assert kit.said(report.warnings) == [
            ("sketch", SAME),
            ("sketch", "SKETCH-WARN-2 very small picture"),
            ("interpret", "INTERPRET-WARN-1 the field 'base' was not usable"),
            ("shape", "SHAPE-WARN-1 a part was too thin"),
            ("export", "EXPORT-WARN-1 the preview is small"),
        ]
        assert self.in_the_file(request, kit) == kit.said(report.warnings)
        kit.check_report(report, request, world)

    @pytest.mark.parametrize(
        "step, stage", [("analyze", "sketch"), ("interpret", "interpret"), ("build_shape", "shape"), ("export", "export")]
    )
    def test_L7_a_stage_that_says_the_same_thing_twice_is_listed_once(self, world, make_request, kit, step, stage):
        world.say(step, (SAME, OTHER, SAME, SAME, OTHER))
        request = make_request()
        report = build_piece(request, world.deps())
        got = kit.said(report.warnings)
        assert [sentence for said_by, sentence in got if said_by == stage] == [SAME, OTHER], report.warnings
        assert got in kit.warnings_by_the_book(world, worn=False)
        assert self.in_the_file(request, kit) == got
        kit.check_report(report, request, world)

    @pytest.mark.parametrize("step, stage", [("analyze_layers", "sketch"), ("dress", "items")])
    def test_L7_an_item_step_that_says_the_same_thing_twice_is_listed_once(
        self, world, make_dressed_request, kit, step, stage
    ):
        world.say(step, (SAME, OTHER, SAME, SAME, OTHER))
        request = make_dressed_request()
        report = build_piece(request, world.deps())
        got = kit.said(report.warnings)
        told = [sentence for said_by, sentence in got if said_by == stage and sentence in (SAME, OTHER)]
        assert told == [SAME, OTHER], report.warnings
        assert got in kit.warnings_by_the_book(world, worn=True)
        assert self.in_the_file(request, kit) == got
        kit.check_report(report, request, world)

    def test_L7_a_recipe_file_changes_nothing_about_it(self, world, make_dressed_request, tmp_path, kit):
        world.say("analyze", (SAME, OTHER))
        world.say("analyze_layers", (OTHER, SAME, "STACK-WARN-2 the sword is very small"))
        request = make_dressed_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()))
        report = build_piece(request, world.deps())
        got = kit.said(report.warnings)
        assert [sentence for stage, sentence in got if stage == "sketch"] == [SAME, OTHER, "STACK-WARN-2 the sword is very small"]
        assert got in kit.warnings_by_the_book(world, worn=True, interpreted=False)
        kit.check_report(report, request, world)

    def test_L7_blenders_own_warning_still_comes_last_and_once(self, world, make_dressed_request, kit):
        world.blender_found = None
        world.say("analyze", (SAME,))
        world.say("analyze_layers", (SAME,))
        report = build_piece(make_dressed_request(blender=BlenderMode.AUTO), world.deps())
        got = kit.said(report.warnings)
        assert [stage for stage, _ in got].count("blender") == 1 and got[-1][0] == "blender", report.warnings
        assert got[:-1] in kit.warnings_by_the_book(world, worn=True)


class TestItemsErrors:
    @pytest.mark.parametrize(
        "stage, error_type",
        [
            ("item_layers", ItemsInputError),
            ("analyze_layers", SketchInputError),
            ("analyze_layers", SketchEmptyError),
            ("dress", ItemsInputError),
            ("build_shape", ShapeEmptyError),
        ],
        ids=lambda value: value if isinstance(value, str) else value.__name__,
    )
    def test_L9_errors_of_the_item_steps_pass_through_unchanged(self, world, make_dressed_request, stage, error_type):
        trouble = error_type(f"STANDIN-TROUBLE in {stage}")
        world.raise_in[stage] = trouble
        with pytest.raises(error_type) as caught:
            build_piece(make_dressed_request(), world.deps())
        assert caught.value is trouble
        assert type(caught.value) is error_type
        assert isinstance(caught.value, Sketch2PieceError)
        assert world.names() == ITEM_ROUTE[: ITEM_ROUTE.index(stage) + 1], "no later step may run after a step failed"

    def test_L9_an_override_that_does_not_fit_the_recipe_is_refused(self, world, make_dressed_request):
        # the stand-in recipe has a 3 mm stand: a 5 mm piece cannot carry it
        with pytest.raises(PipelineInputError):
            build_piece(make_dressed_request(height_mm=5.0), world.deps())
        assert not world.ran("build_shape")

    def test_L9_a_bad_recipe_file_is_refused(self, world, make_dressed_request, tmp_path):
        recipe_file = tmp_path / "broken.json"
        recipe_file.write_text('{"style": "balloon"}', encoding="utf-8")
        with pytest.raises(PipelineInputError) as caught:
            build_piece(make_dressed_request(recipe_file=recipe_file), world.deps())
        assert "style" in str(caught.value)
        assert not world.ran("dress") and not world.ran("build_shape")


class TestNoItems:
    @pytest.mark.parametrize("route", ["interpreted", "recipe-file", "blender"])
    def test_L9_without_items_the_three_item_functions_are_never_called(self, world, make_request, tmp_path, kit, route):
        settings = {}
        expected = ["analyze", "build_prompt", "interpret", "build_shape", "export"]
        if route == "recipe-file":
            settings["recipe_file"] = write_recipe(tmp_path / "saved.json", kit.standin_recipe())
            expected.remove("interpret")
        elif route == "blender":
            world.blender_found = tmp_path / "blender-program"
            settings["blender"] = BlenderMode.AUTO
            expected += ["find_blender", "finish_in_blender"]
        request = make_request(**settings)
        report = build_piece(request, world.deps())
        assert world.names() == expected
        for name in ITEM_STEPS:
            assert not world.ran(name), name
        kit.check_report(report, request, world, blender_ran=route == "blender")

    def test_L9_without_items_nothing_differs_from_before(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps())
        assert set(report.files) == set(world.exported) | OWN_KEYS | {"response"}
        assert "base_recipe" not in report.files and "outfit" not in report.files
        assert not (request.out_dir / BASE_RECIPE_FILE).exists(), "base_recipe.json is only for a piece with items"
        assert not (request.out_dir / OUTFIT_FILE).exists(), "outfit.json is only for a piece with items"
        assert report.outfit.items == ()
        assert not any(w.startswith("items:") for w in report.warnings)
        assert report.recipe == world.recipe
        assert kit.same_analysis(world.call("build_shape").args["analysis"], world.analysis)

    def test_L9_an_outfit_that_was_emptied_again_is_a_plain_piece(self, world, make_request, kit):
        request = make_request(outfit=Outfit(revision=4))
        report = build_piece(request, world.deps())
        assert world.names() == ["analyze", "build_prompt", "interpret", "build_shape", "export"]
        assert report.outfit.items == ()
        kit.check_report(report, request, world)

    def test_deps_the_three_item_functions_default_to_none(self, world):
        seven = world.deps(item_functions=False)
        assert seven.analyze_layers is None and seven.item_layers is None and seven.dress is None
        ten = world.deps()
        assert callable(ten.analyze_layers) and callable(ten.item_layers) and callable(ten.dress)

    def test_L9_without_items_seven_functions_are_enough(self, world, make_request, kit):
        request = make_request()
        report = build_piece(request, world.deps(item_functions=False))
        assert world.names() == ["analyze", "build_prompt", "interpret", "build_shape", "export"]
        kit.check_report(report, request, world)

    def test_L9_item_functions_left_at_none_are_the_real_ones(self, world, make_request, item_files):
        """Deps: "None = the real function".  The seven other functions are
        stand-ins; the item drawings are read by the real sketch module and
        the recipe is dressed by the real items module."""
        outfit = Outfit(items=(Item(id="sword", placement=Placement.BESIDE), Item(id="old-hat", hidden=True)))
        request = make_request(
            outfit=outfit,
            item_pictures={"sword": item_files["sword"], "old-hat": item_files["old-hat"]},
            sketch_options=SketchOptions(work_size=64),
        )
        report = build_piece(request, world.deps(item_functions=False))
        assert world.names() == ["analyze", "build_prompt", "interpret", "build_shape", "export"]
        call = world.call("build_shape")
        stacked = call.args["analysis"]
        assert isinstance(stacked, SketchAnalysis)
        assert len(stacked.layer_boxes) == 2, "the stacked drawing is the piece and the one item that is shown"
        of_the_sword = {region.id for region in stacked.regions if region.layer == 1}
        assert of_the_sword, "nothing of the sword is in the stacked drawing"
        sword = [part for part in call.args["recipe"].parts if part.name == "sword"]
        assert len(sword) == 1, "the real dress adds one part for the sword"
        assert sword[0].layer is Layer.MIDDLE and set(sword[0].regions) == of_the_sword
        assert report.recipe == call.args["recipe"]
        assert Recipe.model_validate_json((request.out_dir / BASE_RECIPE_FILE).read_bytes()) == world.recipe
        assert Outfit.model_validate_json((request.out_dir / OUTFIT_FILE).read_bytes()) == outfit
        assert report.outfit == outfit


# ==========================================================================
# build_piece / write_prompt - L1 how much the model is asked
# ==========================================================================
def asking(questions) -> ModelConfig:
    return ModelConfig(questions=questions)


class TestQuestions:
    @pytest.mark.parametrize("function", [build_piece, write_prompt], ids=["build_piece", "write_prompt"])
    @pytest.mark.parametrize("model", [None, "full", Questions.FULL], ids=["default", "text", "member"])
    def test_L1_with_full_questions_build_prompt_gets_exactly_three_arguments(self, world, make_request, function, model):
        settings = {} if model is None else {"model": asking(model)}
        function(make_request(description="a tiny blue robot", **settings), world.deps())
        call = world.call("build_prompt")
        assert call.args["questions_given"] is False, "no fourth argument when the questions are FULL"
        assert call.args["description"] == "a tiny blue robot"
        assert call.args["include_image"] is True

    @pytest.mark.parametrize("function", [build_piece, write_prompt], ids=["build_piece", "write_prompt"])
    @pytest.mark.parametrize("model", ["basic", Questions.BASIC], ids=["text", "member"])
    def test_L1_basic_questions_are_handed_to_build_prompt_as_a_fourth_argument(
        self, world, make_request, kit, function, model
    ):
        function(make_request(description="a tiny blue robot", model=asking(model)), world.deps())
        call = world.call("build_prompt")
        assert call.args["questions_given"] is True, "the model's questions must be handed to build_prompt"
        assert call.args["questions"] == Questions.BASIC
        assert call.args["surplus"] is False, "build_prompt takes four arguments at most"
        assert call.args["description"] == "a tiny blue robot"
        assert kit.same_analysis(call.args["analysis"], world.analysis)
        assert call.args["include_image"] is True

    def test_L1_prompt_txt_shows_the_question_that_is_really_asked(self, world, make_request, kit):
        request = make_request(description="a tiny blue robot", model=asking("basic"))
        report = build_piece(request, world.deps())
        assert kit.contains_text(request.out_dir / PROMPT_FILE, "SYSTEM-TEXT-BASIC Answer three questions with JSON only.")
        assert kit.contains_text(request.out_dir / PROMPT_FILE, "USER-TEXT-BASIC The user typed: [a tiny blue robot]")
        assert not kit.contains_text(request.out_dir / PROMPT_FILE, "1: red, in the middle, large, fill")
        assert json.loads(kit.read_text(request.out_dir / SCHEMA_FILE)).get("x-basic") is True
        kit.check_report(report, request, world)

    def test_L1_write_prompt_writes_the_short_question(self, world, make_request, kit):
        request = make_request(description="a tiny blue robot", model=asking("basic"))
        report = write_prompt(request, world.deps())
        assert world.names() == ["analyze", "build_prompt"]
        kit.check_prompt_report(report, request, world)
        assert report.prompt.user.startswith("USER-TEXT-BASIC")

    def test_L1_interpret_gets_the_whole_model_setting_questions_included(self, world, make_request, tmp_path):
        reply = tmp_path / "reply.txt"
        reply.write_text('{"style": "token"}', encoding="utf-8")
        model = ModelConfig(kind="file", response_file=reply, questions="basic")
        build_piece(make_request(model=model), world.deps())
        assert world.call("interpret").args["model"] == model
        assert world.call("interpret").args["model"].questions is Questions.BASIC
        assert world.call("build_prompt").args["questions"] == Questions.BASIC

    def test_L1_basic_questions_for_a_piece_with_items(self, world, make_dressed_request, kit):
        request = make_dressed_request(model=asking("basic"))
        report = build_piece(request, world.deps())
        call = world.call("build_prompt")
        assert call.args["questions_given"] is True and call.args["questions"] == Questions.BASIC
        assert kit.same_analysis(call.args["analysis"], world.analysis)
        kit.check_report(report, request, world)

    def test_L1_no_fourth_argument_when_a_recipe_file_is_used_with_full_questions(self, world, make_request, tmp_path, kit):
        request = make_request(recipe_file=write_recipe(tmp_path / "saved.json", kit.standin_recipe()))
        build_piece(request, world.deps())
        assert world.call("build_prompt").args["questions_given"] is False


class TestWritePromptWithItems:
    def test_write_prompt_ignores_an_outfit(self, world, make_dressed_request, kit):
        request = make_dressed_request(description="a knight in a hurry")
        report = write_prompt(request, world.deps())
        assert world.names() == ["analyze", "build_prompt"]
        for name in ITEM_STEPS:
            assert not world.ran(name), name
        assert kit.same_analysis(world.call("build_prompt").args["analysis"], world.analysis)
        kit.check_prompt_report(report, request, world)
        names = [path.name for path in request.out_dir.iterdir()]
        assert OUTFIT_FILE not in names and BASE_RECIPE_FILE not in names and RECIPE_FILE not in names, names

    def test_write_prompt_with_an_outfit_writes_what_it_writes_without_one(self, world, make_request, make_dressed_request, kit):
        dressed = make_dressed_request(description="the same words")
        plain = make_request(description="the same words")
        write_prompt(dressed, world.deps())
        write_prompt(plain, kit.World().deps())
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (dressed.out_dir / name).read_bytes() == (plain.out_dir / name).read_bytes(), name

    def test_write_prompt_needs_no_item_functions(self, world, make_dressed_request, kit):
        request = make_dressed_request()
        report = write_prompt(request, world.deps(item_functions=False))
        assert world.names() == ["analyze", "build_prompt"]
        kit.check_prompt_report(report, request, world)


# ==========================================================================
# main - the command line (real runs, kept small)
# ==========================================================================
def finished(run, code: int) -> None:
    """``main`` returned ``code`` - and returned at all."""
    assert run.error is None, f"main must never raise or exit; it raised {run.error!r}"
    assert type(run.code) is int, f"main must return an int, got {run.code!r}"
    assert run.code == code, f"expected {code}, got {run.code}\nstdout: {run.out[-600:]}\nstderr: {run.err[-600:]}"
    assert TRACEBACK not in run.out and TRACEBACK not in run.err, "a Python traceback was printed"


def failed_cleanly(run, code: int) -> None:
    finished(run, code)
    assert run.err.strip(), "a failure must be explained on standard error"


def build(sketch, out, *extra, sprites: str | None = "0", work_size: str = "32") -> list[str]:
    """The argument list of a small, quick build.  The sprite sheet is
    switched off (``--sprites 0``) unless the test passes its own ``--sprites``
    or asks for the tool's default with ``sprites=None``."""
    argv = ["build", "--sketch", str(sketch), "--out", str(out), "--work-size", work_size]
    if sprites is not None and "--sprites" not in extra:
        argv += ["--sprites", sprites]
    return [*argv, *extra]


EXPECTED_BUILD_FILES = ("preview.png", "viewer.html", RECIPE_FILE, REGIONS_FILE, PROMPT_FILE, SCHEMA_FILE, REPORT_FILE)
FULL_BUILD_KEYS = {
    "glb", "stl", "ply", "obj", "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta",
    "recipe", "regions", "prompt", "schema", "report",
}


def assert_piece_folder(folder: Path, name: str, extensions=MODEL_EXTENSIONS, sprites: bool = False) -> None:
    """The files of one built piece.  A built piece always carries a texture
    (contracts/shape.py, G14), so the .obj comes with its two companion files
    - and they are not written without the .obj; the sprite sheet and its
    description come as a pair, or not at all with ``--sprites 0``."""
    for extension in MODEL_EXTENSIONS:
        assert (folder / f"{name}{extension}").is_file() is (extension in extensions), extension
    for companion in (f"{name}.mtl", f"{name}_texture.png"):
        assert (folder / companion).is_file() is (".obj" in extensions), companion
    for sheet in (f"{name}_sprites.png", f"{name}_sprites.json"):
        assert (folder / sheet).is_file() is sprites, sheet
    for filename in EXPECTED_BUILD_FILES:
        assert (folder / filename).is_file(), filename
        assert (folder / filename).stat().st_size > 0, filename


def device_sketch(kit, path: Path) -> Path:
    """A drawing whose file is called like a Windows device (con.png ...).
    Older Windows versions cannot hold such a file at all; the test is
    skipped there."""
    try:
        kit.draw_sketch(path)
        with Image.open(path) as picture:
            usable = path.is_file() and picture.size == (96, 96)
    except (OSError, ValueError):
        usable = False
    if not usable:
        pytest.skip(f"this Windows version cannot store a file called {path.name}")
    return path


class TestMainUsage:
    @pytest.mark.parametrize("argv", [["--help"], ["build", "--help"], ["prompt", "--help"], ["check", "--help"]],
                             ids=["top", "build", "prompt", "check"])
    def test_main_help_returns_0(self, kit, argv):
        run = kit.run_cli(argv)
        finished(run, 0)
        assert (run.out + run.err).strip(), "--help printed nothing"

    def test_main_help_mentions_the_serve_command(self, kit):
        run = kit.run_cli(["--help"])
        finished(run, 0)
        text = run.out + run.err
        assert "serve" in text, "the help text must mention the 'serve' command (it belongs to the server module)"
        for command in ("build", "prompt", "check"):
            assert command in text, command

    def test_main_build_help_names_the_new_options(self, kit):
        run = kit.run_cli(["build", "--help"])
        finished(run, 0)
        text = run.out + run.err
        for option in ("--think", "--mesh-step", "--sprites", "--sketch", "--height", "--formats"):
            assert option in text, f"{option} is missing from the help of 'build'"

    def test_main_no_arguments_returns_2(self, kit):
        failed_cleanly(kit.run_cli([]), 2)

    def test_main_unknown_sub_command_returns_2(self, kit):
        failed_cleanly(kit.run_cli(["frobnicate"]), 2)
        failed_cleanly(kit.run_cli(["frobnicate", "--sketch", "x.png"]), 2)

    def test_main_unknown_option_returns_2(self, kit, sketch_file, tmp_path):
        failed_cleanly(kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", "--no-such-option")), 2)
        failed_cleanly(kit.run_cli(["check", "--bogus"]), 2)
        failed_cleanly(kit.run_cli(["prompt", "--sketch", str(sketch_file), "--out", str(tmp_path / "p"), "--frobnicate", "1"]), 2)

    def test_main_missing_sketch_option_returns_2(self, kit, tmp_path):
        failed_cleanly(kit.run_cli(["build", "--out", str(tmp_path / "o"), "--blender", "off"]), 2)
        failed_cleanly(kit.run_cli(["prompt", "--out", str(tmp_path / "p")]), 2)
        failed_cleanly(kit.run_cli(["build"]), 2)

    def test_main_option_without_its_value_returns_2(self, kit, sketch_file):
        failed_cleanly(kit.run_cli(["build", "--sketch"]), 2)
        failed_cleanly(kit.run_cli(["build", "--sketch", str(sketch_file), "--height"]), 2)

    def test_main_argv_none_means_sys_argv(self, kit, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["sketch2piece", "--help"])
        finished(kit.run_cli(None), 0)
        monkeypatch.setattr(sys, "argv", ["sketch2piece", "frobnicate"])
        failed_cleanly(kit.run_cli(None), 2)

    def test_main_accepts_any_sequence_of_strings(self, kit):
        finished(kit.run_cli(("--help",)), 0)
        failed_cleanly(kit.run_cli(("frobnicate",)), 2)


class TestMainBadInputs:
    def test_main_sketch_file_does_not_exist_returns_2(self, kit, tmp_path):
        out = tmp_path / "o"
        failed_cleanly(kit.run_cli(build(tmp_path / "no such sketch.png", out, "--blender", "off")), 2)
        failed_cleanly(kit.run_cli(["prompt", "--sketch", str(tmp_path / "no such sketch.png"), "--out", str(out)]), 2)

    def test_main_sketch_is_not_a_picture_returns_2(self, kit, tmp_path):
        not_a_picture = tmp_path / "words.png"
        not_a_picture.write_text("these are words, not a picture\n" * 20, encoding="utf-8")
        failed_cleanly(kit.run_cli(build(not_a_picture, tmp_path / "o", "--blender", "off")), 2)

    def test_main_sketch_is_a_folder_returns_2(self, kit, tmp_path):
        (tmp_path / "folder.png").mkdir()
        failed_cleanly(kit.run_cli(build(tmp_path / "folder.png", tmp_path / "o", "--blender", "off")), 2)

    def test_main_blank_sketch_returns_1(self, kit, tmp_path):
        blank = kit.draw_sketch(tmp_path / "blank.png", kind="blank")
        failed_cleanly(kit.run_cli(build(blank, tmp_path / "o", "--blender", "off")), 1)

    @pytest.mark.parametrize(
        "content",
        [None, "this is not json", '{"stile": "pawn"}', '{"style": "banana"}', "[1, 2]"],
        ids=["missing", "prose", "misspelled-field", "bad-value", "list"],
    )
    def test_main_bad_recipe_file_returns_2(self, kit, sketch_file, tmp_path, content):
        recipe_file = tmp_path / "recipe to use.json"
        if content is not None:
            recipe_file.write_text(content, encoding="utf-8")
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", "--recipe", str(recipe_file)))
        failed_cleanly(run, 2)

    @pytest.mark.parametrize(
        "extra",
        [
            ["--formats", "glb,xyz"],
            ["--formats", "fbx"],
            ["--height", "2"],
            ["--height", "9000"],
            ["--height", "tall"],
            ["--work-size", "5"],
            ["--work-size", "100000"],
            ["--work-size", "big"],
            ["--name", "bad name!"],
            ["--name", "../escape"],
            ["--name", "CON"],
            ["--name", "nul"],
            ["--name", "Com1"],
            ["--name", "lpt9"],
            ["--name", "piece\n"],
            ["--mesh-step", "0"],
            ["--mesh-step", "9"],
            ["--mesh-step", "-2"],
            ["--mesh-step", "1.5"],
            ["--mesh-step", "fine"],
            ["--mesh-step", ""],
            ["--sprites", "-1"],
            ["--sprites", "65"],
            ["--sprites", "1000000"],
            ["--sprites", "2.5"],
            ["--sprites", "many"],
            ["--sprites", ""],
            ["--blender", "maybe"],
            ["--model", "banana"],
            ["--model", "file"],
            ["--model", "ollama"],
            ["--model", "openai"],
            ["--model", "ollama", "--model-name", "tiny", "--model-url", "not a url"],
            ["--model", "openai", "--model-name", "tiny", "--model-url", "ftp://example.invalid/x"],
            ["--model", "openai", "--model-name", "tiny", "--api-key-env", "not a name!"],
        ],
        ids=lambda extra: " ".join(extra).replace("\n", "<line break>"),
    )
    def test_main_invalid_value_returns_2(self, kit, sketch_file, tmp_path, extra):
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", *extra))
        failed_cleanly(run, 2)

    @pytest.mark.parametrize("option", ["--mesh-step", "--sprites"])
    def test_main_new_option_without_its_value_returns_2(self, kit, sketch_file, tmp_path, option):
        failed_cleanly(kit.run_cli(["build", "--sketch", str(sketch_file), "--out", str(tmp_path / "o"), option]), 2)

    def test_main_desc_file_that_does_not_exist_returns_2(self, kit, sketch_file, tmp_path):
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", "--desc-file", str(tmp_path / "nope.txt")))
        failed_cleanly(run, 2)

    def test_main_out_that_is_a_file_fails_without_a_traceback(self, kit, sketch_file, tmp_path):
        taken = tmp_path / "taken"
        taken.write_text("I am a file", encoding="utf-8")
        run = kit.run_cli(build(sketch_file, taken, "--blender", "off"))
        assert run.error is None
        assert run.code in (1, 2), run.code
        assert TRACEBACK not in run.out + run.err
        assert run.err.strip()
        assert taken.read_text(encoding="utf-8") == "I am a file"


class TestMainCheck:
    def test_main_check_returns_0_and_prints_what_it_sees(self, kit):
        run = kit.run_cli(["check"])
        finished(run, 0)
        assert run.out.strip()

    def test_main_check_always_returns_0_even_with_a_missing_blender_path(self, kit, tmp_path):
        run = kit.run_cli(["check", "--blender-path", str(tmp_path / "no" / "blender.exe")])
        finished(run, 0)
        assert run.out.strip()

    def test_main_check_with_a_blender_path_that_exists(self, kit, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home")
        run = kit.run_cli(["check", "--blender-path", str(blender.path)])
        finished(run, 0)
        assert run.out.strip()


class TestMainBuild:
    def test_main_build_defaults_out_folder_and_name_from_the_sketch_file_name(self, kit, tmp_path, monkeypatch):
        sketch = kit.draw_sketch(tmp_path / "drawings" / "My Dragon (v2).png")
        here = tmp_path / "working folder"
        here.mkdir()
        monkeypatch.chdir(here)
        run = kit.run_cli(["build", "--sketch", str(sketch), "--work-size", "32", "--blender", "off"])
        finished(run, 0)
        folder = here / "out" / "My_Dragon__v2_"
        assert folder.is_dir(), sorted(p.name for p in here.rglob("*"))
        assert_piece_folder(folder, "My_Dragon__v2_", sprites=True)
        assert set(kit.load_report(folder)["files"]) == FULL_BUILD_KEYS
        assert not (folder / RESPONSE_FILE).exists(), "no model was asked, so there is no response.txt"
        assert not list(folder.glob("*.blend"))
        assert sorted(p.name for p in here.iterdir()) == ["out"], "only out/ may appear in the current folder"
        assert sorted(p.name for p in (here / "out").iterdir()) == ["My_Dragon__v2_"]
        assert run.out.strip(), "progress and the summary go to standard output"
        assert "My_Dragon__v2_" in run.out, "the summary names the folder"

    def test_main_build_default_model_is_none_the_built_in_rules(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc", "a small blob")), 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "baseline"
        assert "response" not in report["files"]

    def test_main_build_name_is_piece_when_nothing_usable_is_left(self, kit, tmp_path, monkeypatch):
        sketch = kit.draw_sketch(tmp_path / "drawings" / "!!!.png")
        here = tmp_path / "working folder"
        here.mkdir()
        monkeypatch.chdir(here)
        finished(kit.run_cli(["build", "--sketch", str(sketch), "--work-size", "32", "--sprites", "0", "--blender", "off"]), 0)
        assert_piece_folder(here / "out" / "piece", "piece")

    @pytest.mark.parametrize("file_name", ["con.png", "NUL.png", "Com1.png", "lpt9.jpg", "aux.png", "PRN.bmp"])
    def test_main_name_from_a_sketch_called_like_a_windows_device_is_still_a_safe_name(
        self, kit, tmp_path, monkeypatch, file_name
    ):
        sketch = device_sketch(kit, tmp_path / "drawings" / file_name)
        here = tmp_path / "working folder"
        here.mkdir()
        monkeypatch.chdir(here)
        run = kit.run_cli(["prompt", "--sketch", str(sketch), "--work-size", "32"])
        finished(run, 0)
        folders = sorted(p.name for p in (here / "out").iterdir())
        assert len(folders) == 1, folders
        assert is_safe_name(folders[0]), f"the name made from {file_name} is {folders[0]!r}, which is not a safe name"
        assert folders[0].upper() not in RESERVED_NAMES
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (here / "out" / folders[0] / name).is_file(), name

    def test_main_build_from_a_sketch_called_like_a_windows_device_names_the_files_safely(self, kit, tmp_path, monkeypatch):
        sketch = device_sketch(kit, tmp_path / "drawings" / "nul.png")
        here = tmp_path / "working folder"
        here.mkdir()
        monkeypatch.chdir(here)
        run = kit.run_cli(["build", "--sketch", str(sketch), "--work-size", "32", "--sprites", "0", "--blender", "off"])
        finished(run, 0)
        folders = sorted(p.name for p in (here / "out").iterdir())
        assert len(folders) == 1, folders
        name = folders[0]
        assert is_safe_name(name), f"the name made from nul.png is {name!r}, which is not a safe name"
        assert_piece_folder(here / "out" / name, name)
        report = kit.load_report(here / "out" / name)
        assert Path(report["files"]["glb"]).name == f"{name}.glb"

    def test_main_explicit_name_wins_over_a_device_like_sketch_name(self, kit, tmp_path):
        sketch = device_sketch(kit, tmp_path / "drawings" / "con.png")
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch, out, "--blender", "off", "--name", "console-table")), 0)
        assert_piece_folder(out, "console-table")

    def test_main_build_out_and_name_options(self, kit, sketch_file, tmp_path):
        out = tmp_path / "chosen folder" / "deeper"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--name", "rook-2_b", sprites=None))
        finished(run, 0)
        assert_piece_folder(out, "rook-2_b", sprites=True)
        report = kit.load_report(out)
        assert set(report["files"]) == FULL_BUILD_KEYS
        for key, file_name in (("mtl", "rook-2_b.mtl"), ("texture", "rook-2_b_texture.png"),
                               ("sprites", "rook-2_b_sprites.png"), ("sprites_meta", "rook-2_b_sprites.json")):
            assert kit.same_path(report["files"][key], out / file_name), key
        for key, path in report["files"].items():
            assert Path(path).is_absolute() and Path(path).is_file(), key
            assert kit.inside(path, out), key
        assert report["blender_used"] is False
        assert "deeper" in run.out, "the summary names the folder"

    def test_main_build_name_default_goes_with_an_explicit_out(self, kit, tmp_path):
        sketch = kit.draw_sketch(tmp_path / "drawings" / "robot.png")
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch, out, "--blender", "off")), 0)
        assert_piece_folder(out, "robot")

    def test_main_build_desc_reaches_the_rules_and_the_prompt(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc", "a red chess pawn")), 0)
        recipe = Recipe.model_validate_json((out / RECIPE_FILE).read_bytes())
        assert recipe.style is Style.PAWN
        assert recipe.subject == "a red chess pawn"
        assert kit.contains_text(out / PROMPT_FILE, "a red chess pawn")
        assert kit.load_report(out)["recipe"]["style"] == "pawn"

    def test_main_build_desc_file(self, kit, sketch_file, tmp_path):
        words = tmp_path / "words.txt"
        words.write_text("a blue coin token\n", encoding="utf-8")
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc-file", str(words))), 0)
        recipe = Recipe.model_validate_json((out / RECIPE_FILE).read_bytes())
        assert recipe.style is Style.TOKEN
        assert recipe.subject == "a blue coin token"
        assert kit.contains_text(out / PROMPT_FILE, "a blue coin token")

    def test_main_build_formats_option(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb,stl")), 0)
        assert_piece_folder(out, "little_figure", extensions=(".glb", ".stl"))
        files = kit.load_report(out)["files"]
        assert "glb" in files and "stl" in files
        assert "ply" not in files and "obj" not in files
        assert "mtl" not in files and "texture" not in files, "the .obj's companion files come only with the .obj"

    def test_main_build_obj_alone_brings_its_two_companion_files(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "obj")), 0)
        assert_piece_folder(out, "little_figure", extensions=(".obj",))
        files = kit.load_report(out)["files"]
        assert {"obj", "mtl", "texture"} <= set(files)
        assert kit.same_path(files["mtl"], out / "little_figure.mtl")
        assert kit.same_path(files["texture"], out / "little_figure_texture.png")
        assert "little_figure_texture.png" in kit.read_text(out / "little_figure.mtl")

    def test_main_build_height_option(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--height", "62.5")), 0)
        report = kit.load_report(out)
        assert report["recipe"]["tuning"]["height_mm"] == 62.5
        assert report["stats"]["size_mm"][1] == pytest.approx(62.5, rel=0.01)
        assert Recipe.model_validate_json((out / RECIPE_FILE).read_bytes()).tuning.height_mm == 62.5

    def test_main_build_recipe_round_trip(self, kit, sketch_file, tmp_path):
        first = tmp_path / "first"
        finished(kit.run_cli(build(sketch_file, first, "--blender", "off", "--desc", "a friendly blob")), 0)
        saved = json.loads(kit.read_text(first / RECIPE_FILE))
        assert saved["style"] == "figure"

        saved["style"] = "token"
        saved["subject"] = "edited by hand"
        saved["tuning"]["height_mm"] = 25
        edited = tmp_path / "edited recipe.json"
        edited.write_text(json.dumps(saved, indent=2), encoding="utf-8")

        second = tmp_path / "second"
        finished(kit.run_cli(build(sketch_file, second, "--blender", "off", "--recipe", str(edited))), 0)
        report = kit.load_report(second)
        assert report["recipe_origin"] == "file"
        assert report["recipe"]["style"] == "token"
        assert report["recipe"]["subject"] == "edited by hand"
        assert report["recipe"]["tuning"]["height_mm"] == 25
        assert report["stats"]["size_mm"][1] == pytest.approx(25.0, rel=0.01)
        assert "response" not in report["files"]
        assert Recipe.model_validate_json((second / RECIPE_FILE).read_bytes()) == Recipe.model_validate(saved)

        third = tmp_path / "third"
        finished(kit.run_cli(build(sketch_file, third, "--blender", "off", "--recipe", str(edited), "--height", "70")), 0)
        report = kit.load_report(third)
        assert report["recipe"]["tuning"]["height_mm"] == 70
        assert report["recipe"]["style"] == "token"
        assert report["stats"]["size_mm"][1] == pytest.approx(70.0, rel=0.01)

    def test_main_build_model_file_with_a_fenced_json_reply(self, kit, sketch_file, tmp_path):
        reply = tmp_path / "reply from the model.txt"
        reply_text = (
            "Sure! Here is the recipe you asked for.\n\n"
            "```json\n"
            '{"subject": "tiny test pawn", "style": "pawn", "thickness": "round", "base": "none", "back": "mirror", "parts": []}\n'
            "```\n"
            "Let me know if you need anything else.\n"
        )
        reply.write_text(reply_text, encoding="utf-8")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc", "something",
                                "--model", "file", "--response", str(reply)))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model"
        assert report["recipe"]["style"] == "pawn"
        assert report["recipe"]["subject"] == "tiny test pawn"
        assert report["recipe"]["base"] == "none"
        assert "response" in report["files"]
        assert kit.same_text(kit.read_text(out / RESPONSE_FILE), reply_text)

    def test_main_build_model_file_reply_missing_falls_back_or_is_refused(self, kit, sketch_file, tmp_path):
        # The interpret contract treats a missing reply file as "model
        # unavailable" (fall back, or fail under --strict-model); the command
        # line may also refuse the missing file up front as an unusable input.
        # Both readings are accepted; a crash or a silent success is not.
        missing = tmp_path / "no reply here.txt"
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--model", "file", "--response", str(missing)))
        assert run.error is None and TRACEBACK not in run.out + run.err
        assert run.code in (0, 2), run.code
        if run.code == 0:
            report = kit.load_report(out)
            assert report["recipe_origin"] == "baseline"
            assert any(w.startswith("interpret:") and MODEL_UNAVAILABLE_PREFIX in w for w in report["warnings"])
        else:
            assert run.err.strip()

        strict = kit.run_cli(build(sketch_file, tmp_path / "strict", "--blender", "off", "--model", "file",
                                   "--response", str(missing), "--strict-model"))
        assert strict.error is None and TRACEBACK not in strict.out + strict.err
        assert strict.code in (1, 2), strict.code
        assert strict.err.strip()

    def test_main_build_unreachable_model_falls_back_with_a_warning(self, kit, sketch_file, tmp_path):
        url = f"http://127.0.0.1:{kit.closed_port()}"
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc", "a chess pawn",
                                "--model", "ollama", "--model-name", "tiny-test-model", "--model-url", url))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "baseline"
        assert report["recipe"]["style"] == "pawn", "the built-in rules take over"
        assert any(w.startswith("interpret:") and MODEL_UNAVAILABLE_PREFIX in w for w in report["warnings"])
        assert "response" not in report["files"]
        assert_piece_folder(out, "little_figure")

    def test_main_build_unreachable_model_with_strict_model_returns_1(self, kit, sketch_file, tmp_path):
        url = f"http://127.0.0.1:{kit.closed_port()}"
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", "--model", "openai",
                                "--model-name", "tiny-test-model", "--model-url", url, "--strict-model"))
        failed_cleanly(run, 1)

    def test_main_build_accepts_no_image_and_api_key_env(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--no-image", "--api-key-env", "MY_TOKEN_NAME"))
        finished(run, 0)
        assert_piece_folder(out, "little_figure")

    def test_main_build_rebuilding_into_the_same_folder_works(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off")), 0)
        (out / "my notes.txt").write_text("keep me", encoding="utf-8")
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--height", "30")), 0)
        assert (out / "my notes.txt").read_text(encoding="utf-8") == "keep me"
        assert kit.load_report(out)["recipe"]["tuning"]["height_mm"] == 30


class TestMainSprites:
    def test_main_sprites_default_is_16_directions(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", sprites=None)), 0)
        check_sprite_files(kit, out, "little_figure", 16)

    @pytest.mark.parametrize("frames", [1, 5])
    def test_main_sprites_option_sets_the_number_of_directions(self, kit, sketch_file, tmp_path, frames):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--sprites", str(frames))), 0)
        check_sprite_files(kit, out, "little_figure", frames)

    def test_main_sprites_0_writes_no_sprite_sheet(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--sprites", "0")), 0)
        files = kit.load_report(out)["files"]
        assert "sprites" not in files and "sprites_meta" not in files
        assert not list(out.glob("*_sprites.*")), "--sprites 0 must write no sprite files"
        assert_piece_folder(out, "little_figure", sprites=False)

    def test_main_sprites_64_the_most_allowed_is_accepted(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--sprites", "64")), 0)
        check_sprite_files(kit, out, "little_figure", 64)

    def test_main_sprites_follow_the_name_option(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "stl", "--sprites", "2",
                                   "--name", "bishop_4")), 0)
        check_sprite_files(kit, out, "bishop_4", 2)


def check_sprite_files(kit, out: Path, name: str, frames: int) -> None:
    """The sprite sheet and its description, as far as the number of
    directions shows in them (contracts/export.py, E10)."""
    files = kit.load_report(out)["files"]
    assert kit.same_path(files["sprites"], out / f"{name}_sprites.png")
    assert kit.same_path(files["sprites_meta"], out / f"{name}_sprites.json")
    meta = json.loads(kit.read_text(out / f"{name}_sprites.json"))
    assert meta["frames"] == frames
    assert meta["image"] == f"{name}_sprites.png"
    columns = math.ceil(math.sqrt(frames))
    assert meta["columns"] == columns and meta["rows"] == math.ceil(frames / columns)
    assert meta["step_deg"] == pytest.approx(360.0 / frames)
    with Image.open(out / f"{name}_sprites.png") as sheet:
        assert sheet.format == "PNG"
        assert sheet.size == (meta["columns"] * meta["frame_width"], meta["rows"] * meta["frame_height"])


class TestMainMeshStep:
    """Real builds of one big filled circle, 64 working pixels across: round
    and large enough that the shape builder promises a result at every
    ``mesh_step`` from 1 to 8 (contracts/shape.py, G12)."""

    @pytest.mark.parametrize("step", [1, 4, 8])
    def test_main_mesh_step_option_reaches_the_recipe_that_is_used_and_saved(self, kit, disc_file, tmp_path, step):
        out = tmp_path / "o"
        finished(kit.run_cli(build(disc_file, out, "--blender", "off", "--formats", "glb", "--mesh-step", str(step),
                                   work_size="64")), 0)
        report = kit.load_report(out)
        assert report["recipe"]["tuning"]["mesh_step"] == step
        assert Recipe.model_validate_json((out / RECIPE_FILE).read_bytes()).tuning.mesh_step == step
        assert report["stats"]["face_count"] >= 4 and report["stats"]["watertight"] is True

    def test_main_mesh_step_is_the_recipes_default_when_not_given(self, kit, disc_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(disc_file, out, "--blender", "off", "--formats", "glb", work_size="64")), 0)
        assert kit.load_report(out)["recipe"]["tuning"]["mesh_step"] == Tuning().mesh_step == 2

    def test_main_mesh_step_overrides_a_recipe_file(self, kit, disc_file, tmp_path):
        saved = tmp_path / "coarse recipe.json"
        write_recipe(saved, Recipe(subject="coarse", tuning=Tuning(mesh_step=6, height_mm=33.0)))
        kept = tmp_path / "kept"
        finished(kit.run_cli(build(disc_file, kept, "--blender", "off", "--formats", "glb", "--recipe", str(saved),
                                   work_size="64")), 0)
        assert kit.load_report(kept)["recipe"]["tuning"]["mesh_step"] == 6
        changed = tmp_path / "changed"
        finished(kit.run_cli(build(disc_file, changed, "--blender", "off", "--formats", "glb", "--recipe", str(saved),
                                   "--mesh-step", "3", work_size="64")), 0)
        report = kit.load_report(changed)
        assert report["recipe"]["tuning"]["mesh_step"] == 3
        assert report["recipe"]["tuning"]["height_mm"] == 33.0, "the other settings of the recipe are kept"
        assert report["recipe"]["subject"] == "coarse"
        assert json.loads(kit.read_text(saved))["tuning"]["mesh_step"] == 6, "the recipe file itself is left alone"

    def test_main_mesh_step_and_height_and_sprites_together(self, kit, disc_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(disc_file, out, "--blender", "off", "--formats", "glb", "--mesh-step", "5",
                                   "--height", "48", "--sprites", "3", work_size="64")), 0)
        report = kit.load_report(out)
        assert report["recipe"]["tuning"]["mesh_step"] == 5
        assert report["recipe"]["tuning"]["height_mm"] == 48
        assert report["stats"]["size_mm"][1] == pytest.approx(48.0, rel=0.01)
        check_sprite_files(kit, out, "green_disc", 3)


class TestMainThink:
    REPLY = '{"subject": "answered after thinking", "style": "token", "thickness": "thin"}'

    def test_main_think_is_accepted_with_any_kind_of_model(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--think")), 0)
        assert kit.load_report(out)["recipe_origin"] == "baseline"
        reply = tmp_path / "reply.txt"
        reply.write_text(self.REPLY, encoding="utf-8")
        other = tmp_path / "from a file"
        finished(kit.run_cli(build(sketch_file, other, "--blender", "off", "--formats", "glb", "--think",
                                   "--model", "file", "--response", str(reply))), 0)
        assert kit.load_report(other)["recipe"]["subject"] == "answered after thinking"

    def test_main_think_takes_no_value_of_its_own(self, kit, sketch_file, tmp_path):
        # "--think --height 31": the next word is the next option, not a value for --think
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--think", "--height", "31")), 0)
        assert kit.load_report(out)["recipe"]["tuning"]["height_mm"] == 31

    @pytest.mark.parametrize("think", [True, False], ids=["with --think", "without"])
    def test_main_think_reaches_the_model_server(self, kit, sketch_file, tmp_path, model_server, think):
        """``--think`` is passed to an Ollama server as "think": true, and
        without the option as "think": false (contracts/interpret.py, I3)."""
        server = model_server(self.REPLY)
        out = tmp_path / "o"
        extra = ["--think"] if think else []
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                "--model", "ollama", "--model-name", "tiny-thinker", "--model-url", server.url, *extra))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model", report["warnings"]
        assert report["recipe"]["subject"] == "answered after thinking"
        assert report["recipe"]["style"] == "token"
        chats = server.chats()
        assert len(chats) == 1, f"the model server was asked {len(chats)} times: {[r.path for r in server.received]}"
        body = chats[0].body
        assert isinstance(body, dict), "the request to the model server was not a JSON object"
        assert body.get("think") is think, f'"think" in the request was {body.get("think")!r}'
        assert body.get("model") == "tiny-thinker"
        assert kit.same_text(kit.read_text(out / RESPONSE_FILE), self.REPLY)


class TestMainPrompt:
    def test_main_prompt_writes_the_three_files_and_asks_no_model(self, kit, sketch_file, tmp_path):
        out = tmp_path / "question"
        run = kit.run_cli(["prompt", "--sketch", str(sketch_file), "--out", str(out), "--work-size", "32",
                           "--desc", "a purple wizard with a hat"])
        finished(run, 0)
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (out / name).is_file() and (out / name).stat().st_size > 0, name
        assert kit.contains_text(out / PROMPT_FILE, "a purple wizard with a hat")
        assert (out / REGIONS_FILE).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        schema = json.loads(kit.read_text(out / SCHEMA_FILE))
        assert schema["type"] == "object"
        names = [p.name for p in out.iterdir()]
        assert not any(name.endswith(MODEL_EXTENSIONS) for name in names), names
        assert RESPONSE_FILE not in names
        assert run.out.strip()

    def test_main_prompt_default_out_and_name(self, kit, tmp_path, monkeypatch):
        sketch = kit.draw_sketch(tmp_path / "drawings" / "wizard hat.png")
        here = tmp_path / "working folder"
        here.mkdir()
        monkeypatch.chdir(here)
        run = kit.run_cli(["prompt", "--sketch", str(sketch), "--work-size", "32"])
        finished(run, 0)
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (here / "out" / "wizard_hat" / name).is_file(), name

    def test_main_prompt_then_build_with_the_answer(self, kit, sketch_file, tmp_path):
        question = tmp_path / "question"
        finished(kit.run_cli(["prompt", "--sketch", str(sketch_file), "--out", str(question), "--work-size", "32",
                              "--desc", "a round thing"]), 0)
        answer = tmp_path / "answer.txt"
        answer.write_text('{"subject": "answered by hand", "style": "token", "thickness": "thin"}', encoding="utf-8")
        out = tmp_path / "built"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--desc", "a round thing",
                                   "--model", "file", "--response", str(answer))), 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model"
        assert report["recipe"]["style"] == "token"
        assert report["recipe"]["thickness"] == "thin"
        # the question written by "prompt" is the question "build" would ask
        assert (question / PROMPT_FILE).read_bytes() == (out / PROMPT_FILE).read_bytes()
        assert (question / SCHEMA_FILE).read_bytes() == (out / SCHEMA_FILE).read_bytes()
        assert (question / REGIONS_FILE).read_bytes() == (out / REGIONS_FILE).read_bytes()

    # ---- --questions (revision 3.1: the "prompt" command takes it too) ----
    @staticmethod
    def ask(sketch, out, *extra) -> list[str]:
        return ["prompt", "--sketch", str(sketch), "--out", str(out), "--work-size", "32", "--desc", "a round thing",
                *extra]

    def test_main_prompt_help_names_questions(self, kit):
        run = kit.run_cli(["prompt", "--help"])
        finished(run, 0)
        assert "--questions" in run.out + run.err, "--questions is missing from the help of 'prompt'"

    def test_main_prompt_questions_basic_writes_the_short_question(self, kit, sketch_file, tmp_path):
        out = tmp_path / "question"
        run = kit.run_cli(self.ask(sketch_file, out, "--questions", "basic"))
        finished(run, 0)
        for name in (PROMPT_FILE, REGIONS_FILE, SCHEMA_FILE):
            assert (out / name).is_file() and (out / name).stat().st_size > 0, name
        # the answer format has exactly the three entries of the short question
        assert asked(out) == SHORT_QUESTION
        schema = json.loads(kit.read_text(out / SCHEMA_FILE))
        assert sorted(schema["required"]) == ["base", "style", "thickness"]
        assert kit.contains_text(out / PROMPT_FILE, "a round thing")
        assert (out / REGIONS_FILE).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        names = [p.name for p in out.iterdir()]
        assert not any(name.endswith(MODEL_EXTENSIONS) for name in names), names
        assert RESPONSE_FILE not in names

    def test_main_prompt_questions_full_is_the_default_and_changes_nothing(self, kit, sketch_file, tmp_path):
        plain, full = tmp_path / "plain", tmp_path / "full"
        finished(kit.run_cli(self.ask(sketch_file, plain)), 0)
        finished(kit.run_cli(self.ask(sketch_file, full, "--questions", "full")), 0)
        assert asked(plain) == asked(full) == FULL_QUESTION
        for name in (PROMPT_FILE, SCHEMA_FILE, REGIONS_FILE):
            assert (plain / name).read_bytes() == (full / name).read_bytes(), name

    def test_main_prompt_questions_basic_is_another_question_about_the_same_picture(self, kit, sketch_file, tmp_path):
        full, basic = tmp_path / "full", tmp_path / "basic"
        finished(kit.run_cli(self.ask(sketch_file, full)), 0)
        finished(kit.run_cli(self.ask(sketch_file, basic, "--questions", "basic")), 0)
        assert asked(full) == FULL_QUESTION and asked(basic) == SHORT_QUESTION
        assert (full / SCHEMA_FILE).read_bytes() != (basic / SCHEMA_FILE).read_bytes()
        assert (full / REGIONS_FILE).read_bytes() == (basic / REGIONS_FILE).read_bytes()

    def test_main_prompt_questions_basic_then_build_with_the_answer(self, kit, sketch_file, tmp_path):
        """The use the option is there for: write the short question out, put
        it to a model by hand, build with what it answered."""
        question = tmp_path / "question"
        finished(kit.run_cli(self.ask(sketch_file, question, "--questions", "basic")), 0)
        answer = tmp_path / "answer.txt"
        answer.write_text('{"style": "token", "thickness": "thin", "base": "square"}', encoding="utf-8")
        out = tmp_path / "built"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                   "--model", "file", "--response", str(answer), "--questions", "basic")), 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model"
        assert (report["recipe"]["style"], report["recipe"]["thickness"], report["recipe"]["base"]) == ("token", "thin", "square")
        # the short question written by "prompt" is the question "build --questions basic" asks
        for name in (PROMPT_FILE, SCHEMA_FILE, REGIONS_FILE):
            assert (question / name).read_bytes() == (out / name).read_bytes(), name

    @pytest.mark.parametrize("value", ["maybe", "", "both", "full,basic", "3"])
    def test_main_prompt_questions_invalid_value_returns_2(self, kit, sketch_file, tmp_path, value):
        failed_cleanly(kit.run_cli(self.ask(sketch_file, tmp_path / "o", "--questions", value)), 2)

    def test_main_prompt_questions_without_its_value_returns_2(self, kit, sketch_file, tmp_path):
        failed_cleanly(kit.run_cli(["prompt", "--sketch", str(sketch_file), "--out", str(tmp_path / "o"), "--questions"]), 2)


class TestMainBlender:
    def test_main_blender_off_never_starts_blender(self, kit, sketch_file, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--blender-path", str(blender.path)))
        finished(run, 0)
        assert blender.calls() == []
        assert not list(out.glob("*.blend"))

    def test_main_blender_require_with_a_missing_program_returns_1_after_writing_the_model(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "require",
                                "--blender-path", str(tmp_path / "no" / "blender.exe")))
        failed_cleanly(run, 1)
        assert_piece_folder(out, "little_figure")
        assert not list(out.glob("*.blend"))

    def test_main_blender_auto_with_a_missing_program_returns_0_with_a_warning(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "auto",
                                "--blender-path", str(tmp_path / "no" / "blender.exe")))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["blender_used"] is False
        assert any(w.startswith("blender:") for w in report["warnings"]), report["warnings"]
        assert_piece_folder(out, "little_figure")

    def test_main_blender_require_with_a_working_program_returns_0_with_blend_and_render(self, kit, sketch_file, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "require", "--blender-path", str(blender.path),
                                "--name", "knight"))
        finished(run, 0)
        assert_piece_folder(out, "knight")
        assert (out / "knight.blend").stat().st_size > 0
        assert (out / "knight_render.png").stat().st_size > 0
        report = kit.load_report(out)
        assert report["blender_used"] is True
        assert report["blender_version"] == "4.5.3"
        assert kit.same_path(report["files"]["blend"], out / "knight.blend")
        assert kit.same_path(report["files"]["render"], out / "knight_render.png")
        calls = blender.calls()
        assert calls[0] == ["--version"]
        job_runs = [argv for argv in calls if "--version" not in argv]
        assert len(job_runs) == 1
        assert job_runs[0][:5] == ["--background", "--factory-startup", "--python-exit-code", "1", "--python"]
        assert job_runs[0][6] == "--"

    def test_every_test_has_a_temporary_directory_of_its_own(self, blender_free_env, tmp_path):
        # (guards the next test, and every test that lets the tool start a pretend
        # Blender: nothing they do may reach the user's real temporary folder)
        temp = blender_free_env.temp
        assert Path(tempfile.gettempdir()).resolve() == temp.resolve()
        for variable in ("TMPDIR", "TEMP", "TMP"):
            assert Path(os.environ[variable]).resolve() == temp.resolve()
        assert temp.resolve().is_relative_to(tmp_path.parent.resolve()), "it lies inside pytest's own folder"
        assert list(temp.iterdir()) == []

    def test_main_blender_run_clears_old_leftovers_of_killed_jobs(self, kit, sketch_file, tmp_path, blender_free_env):
        """contracts/blender.py F6, seen from the command line: a build that
        starts Blender first removes the old folders killed jobs left in the
        temporary directory - and nothing else; a build without Blender
        removes nothing."""
        temp = blender_free_env.temp

        def planted(name: str, age_hours: float) -> Path:
            folder = temp / name
            folder.mkdir()
            (folder / "job.json").write_text("{}", encoding="utf-8")
            stamp = time.time() - age_hours * 3600.0
            os.utime(folder / "job.json", (stamp, stamp))
            os.utime(folder, (stamp, stamp))
            return folder

        old = planted(TEMP_PREFIX + "killed_job", STALE_TEMP_HOURS + 1.0)
        young = planted(TEMP_PREFIX + "still_running", 0.25)
        other = planted("somebody elses old folder", 50.0)

        finished(kit.run_cli(build(sketch_file, tmp_path / "without", "--blender", "off")), 0)
        assert old.is_dir() and young.is_dir() and other.is_dir(), "a build without Blender must remove nothing"

        blender = kit.write_cli_blender(tmp_path / "blender home")
        run = kit.run_cli(build(sketch_file, tmp_path / "with", "--blender", "require", "--blender-path", str(blender.path)))
        finished(run, 0)
        assert kit.load_report(tmp_path / "with")["blender_used"] is True
        assert not old.exists(), "the old leftover of a killed job was not cleared away"
        for kept in (young, other):
            assert (kept / "job.json").read_text(encoding="utf-8") == "{}", f"{kept.name!r} was touched"
        mine = [p.name for p in temp.iterdir() if p.name.startswith(TEMP_PREFIX)]
        assert mine == [young.name], f"the run left something of its own in the temporary directory: {mine}"

    def test_main_blender_auto_with_a_working_program_uses_it(self, kit, sketch_file, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "auto", "--blender-path", str(blender.path)))
        finished(run, 0)
        assert (out / "little_figure.blend").is_file()
        assert (out / "little_figure_render.png").is_file()
        assert kit.load_report(out)["blender_used"] is True

    def test_main_blender_require_with_a_failing_program_returns_1_after_writing_the_model(self, kit, sketch_file, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home", mode="fail")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "require", "--blender-path", str(blender.path)))
        failed_cleanly(run, 1)
        assert_piece_folder(out, "little_figure")
        assert len([argv for argv in blender.calls() if "--version" not in argv]) == 1

    def test_main_blender_auto_with_a_failing_program_returns_0_with_a_warning(self, kit, sketch_file, tmp_path):
        blender = kit.write_cli_blender(tmp_path / "blender home", mode="fail")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "auto", "--blender-path", str(blender.path)))
        finished(run, 0)
        report = kit.load_report(out)
        assert any(w.startswith("blender:") for w in report["warnings"]), report["warnings"]
        assert "blend" not in report["files"]
        assert_piece_folder(out, "little_figure")

    @pytest.mark.skipif(os.name != "nt", reason="hiding the install folders needs the Windows program-folder variables")
    def test_main_blender_default_is_auto_and_nothing_is_found_here(self, kit, sketch_file, tmp_path):
        # the environment of every test has no Blender anywhere (see conftest.py)
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["blender_used"] is False
        assert any(w.startswith("blender:") for w in report["warnings"]), report["warnings"]


# ==========================================================================
# main - items on the command line (revision 3; real runs, kept small)
# ==========================================================================
def item_spec(picture, **settings) -> str:
    """``sword.png,placement=beside,x=0.85`` - one value for ``--item``."""
    return ",".join([str(picture), *(f"{key}={value}" for key, value in settings.items())])


def item_build(sketch, out, *specs, extra=()) -> list[str]:
    """The argument list of a small, quick build of a piece with items."""
    argv = build(sketch, out, "--blender", "off", "--formats", "glb", *extra, work_size="48")
    for spec in specs:
        argv += ["--item", spec]
    return argv


def load_outfit(out) -> Outfit:
    return Outfit.model_validate_json((Path(out) / OUTFIT_FILE).read_bytes())


def load_recipe(path) -> Recipe:
    return Recipe.model_validate_json(Path(path).read_bytes())


ITEM_BUILD_KEYS = {"glb", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report", "base_recipe", "outfit"}

_ID_CHARACTERS = frozenset(string.ascii_letters + string.digits + "-_")


def default_id_by_the_book(file_name: str) -> str:
    """The id an ``--item`` gets when none is given - the rule as
    contracts/pipeline.py words it, spelled out step by step and independently
    of the tool."""
    stem = Path(file_name).stem  # "the file name without ending"
    cleaned = "".join(ch if ch in _ID_CHARACTERS else "_" for ch in stem)  # all but letter, digit, '-', '_' -> '_'
    cleaned = cleaned.lstrip("_-")  # "any '_' and '-' at the start dropped"
    return cleaned[:40] or "item"  # "cut to 40 characters; "item" if nothing usable is left"


SIXTY = ("greatsword_of_the_northern_king_" * 2)[:60]
"""A file name (without ending) of exactly 60 characters."""
LETTERS_58 = ("abcdefghijklmnopqrstuvwxyz" * 3)[:58]

# Awkward file names and the id each gets.  Every list is one piece wearing
# all of its items (so the ids in a list differ from each other).
AWKWARD_NAMES = {
    "the start is dropped": [
        ("-_-blade.png", "blade"),
        (" spaced.png", "spaced"),
        ("(1) sword.png", "1__sword"),
        (".hidden.png", "hidden"),
        ("~axe.png", "axe"),
        ("#1 bow.png", "1_bow"),
        ("__--__.png", "item"),
    ],
    "inside and at the end": [
        ("sword-_-.png", "sword-_-"),
        ("a-b_c.png", "a-b_c"),
        ("Big Sword.PNG", "Big_Sword"),
        ("two  blanks.png", "two__blanks"),
        ("a+b&c.png", "a_b_c"),
        ("100%.png", "100_"),
        ("sword's.png", "sword_s"),
        ("shield (copy).png", "shield__copy_"),
        ("v1.2.3.png", "v1_2_3"),
        ("my.best.sword.png", "my_best_sword"),
        ("!!!.png", "item"),
    ],
    "other alphabets": [
        ("\u00e9p\u00e9e.png", "p_e"),
        ("Schwert f\u00fcr J\u00fcrgen.png", "Schwert_f_r_J_rgen"),
        ("\u30c9\u30e9\u30b4\u30f3\u306e\u5263 2.png", "2"),
        ("\u043c\u0435\u0447-7.png", "7"),
        ("\u5263.png", "item"),
    ],
    "long names": [
        ("a" * 40 + ".png", "a" * 40),
        ("b" * 41 + ".png", "b" * 40),
        (SIXTY + ".png", SIXTY[:40]),
        # first the start is dropped, then the name is cut: 40 characters are left
        ("__" + LETTERS_58 + ".png", LETTERS_58[:40]),
        ("-" * 45 + "dagger.png", "dagger"),
        ("   " + "c" * 50 + ".png", "c" * 40),
        ("d" * 39 + "\u00e9 tail.png", "d" * 39 + "_"),
    ],
}


class TestMainItems:
    def test_main_build_help_names_item_and_questions(self, kit):
        run = kit.run_cli(["build", "--help"])
        finished(run, 0)
        text = run.out + run.err
        for option in ("--item", "--questions"):
            assert option in text, f"{option} is missing from the help of 'build'"

    def test_main_item_puts_the_item_on_the_piece(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(sketch_file, out, str(item_files["sword"])))
        finished(run, 0)
        report = kit.load_report(out)
        assert set(report["files"]) == ITEM_BUILD_KEYS
        for key, name in (("base_recipe", BASE_RECIPE_FILE), ("outfit", OUTFIT_FILE)):
            assert kit.same_path(report["files"][key], out / name)
            assert (out / name).stat().st_size > 0, name
        # what it wears: one item, named after its file, every setting at its default
        outfit = load_outfit(out)
        assert outfit.items == (Item(id="sword"),)
        assert Outfit.model_validate(report["outfit"]) == outfit
        # recipe.json builds the piece with the sword, base_recipe.json the piece on its own
        dressed, base = load_recipe(out / RECIPE_FILE), load_recipe(out / BASE_RECIPE_FILE)
        assert Recipe.model_validate(report["recipe"]) == dressed
        assert [part.name for part in dressed.parts].count("sword") == 1, "the sword must be built as a part of its own"
        assert all(part.name != "sword" for part in base.parts)
        assert "items" in report["timings_s"]
        assert report["stats"]["watertight"] is True
        assert (out / "little_figure.glb").stat().st_size > 0

    def test_main_item_settings_reach_the_outfit(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        spec = item_spec(item_files["sword"], placement="beside", x="0.85", y="0.45", scale="0.5", rotate="30")
        finished(kit.run_cli(item_build(sketch_file, out, spec)), 0)
        assert load_outfit(out).items == (
            Item(id="sword", placement=Placement.BESIDE, x=0.85, y=0.45, scale=0.5, rotate_deg=30.0),
        )

    @pytest.mark.parametrize(
        "settings, expected",
        [
            ({"id": "blade"}, Item(id="blade")),
            ({"id": "Blade-2_b"}, Item(id="Blade-2_b")),
            ({"placement": "front"}, Item(id="sword", placement=Placement.FRONT)),
            ({"placement": "behind"}, Item(id="sword", placement=Placement.BEHIND)),
            ({"placement": "painted"}, Item(id="sword", placement=Placement.PAINTED)),
            ({"placement": "erase"}, Item(id="sword", placement=Placement.ERASE)),
            ({"flip": "true"}, Item(id="sword", flip=True)),
            ({"flip": "false"}, Item(id="sword", flip=False)),
            ({"hidden": "true"}, Item(id="sword", hidden=True)),
            ({"hidden": "false"}, Item(id="sword", hidden=False)),
            ({"thickness": "round"}, Item(id="sword", thickness=Thickness.ROUND)),
            ({"thickness": "flat"}, Item(id="sword", thickness=Thickness.FLAT)),
            ({"rotate": "-90"}, Item(id="sword", rotate_deg=-90.0)),
            ({"x": "0.25", "y": "0.75", "scale": "0.3"}, Item(id="sword", x=0.25, y=0.75, scale=0.3)),
            (
                {"id": "all-of-it", "placement": "beside", "x": "0.6", "y": "0.4", "scale": "0.8", "rotate": "12.5",
                 "flip": "true", "thickness": "normal", "hidden": "false"},
                Item(id="all-of-it", placement=Placement.BESIDE, x=0.6, y=0.4, scale=0.8, rotate_deg=12.5, flip=True,
                     thickness=Thickness.NORMAL, hidden=False),
            ),
        ],
        ids=lambda value: ",".join(f"{k}={v}" for k, v in value.items()) if isinstance(value, dict) else "item",
    )
    def test_main_item_each_setting(self, kit, sketch_file, item_files, tmp_path, settings, expected):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(sketch_file, out, item_spec(item_files["sword"], **settings)))
        finished(run, 0)
        assert load_outfit(out).items == (expected,)

    @pytest.mark.parametrize(
        "settings, expected",
        [
            ({"x": "2", "y": "-1", "scale": "0.05", "rotate": "360"}, dict(x=2.0, y=-1.0, scale=0.05, rotate_deg=360.0)),
            ({"x": "-1", "y": "2", "scale": "4", "rotate": "-360"}, dict(x=-1.0, y=2.0, scale=4.0, rotate_deg=-360.0)),
        ],
        ids=["one-end", "other-end"],
    )
    def test_main_item_settings_at_their_limits_are_accepted(self, kit, sketch_file, item_files, tmp_path, settings, expected):
        # (the item is put away, so that only the reading of the numbers is judged
        # here and not what a drawing that far off the canvas does to the piece)
        out = tmp_path / "o"
        spec = item_spec(item_files["sword"], hidden="true", **settings)
        finished(kit.run_cli(item_build(sketch_file, out, spec)), 0)
        assert load_outfit(out).items == (Item(id="sword", hidden=True, **expected),)

    def test_main_several_items_are_worn_in_the_order_given(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(
            sketch_file, out,
            item_spec(item_files["cape_2"], placement="behind"),
            str(item_files["sword"]),
            item_spec(item_files["old-hat"], placement="beside"),
        ))
        finished(run, 0)
        outfit = load_outfit(out)
        # the default ids are the file names "cape (2)", "sword" and "old hat", cleaned like --name
        assert [item.id for item in outfit.items] == ["cape__2_", "sword", "old_hat"]
        assert [item.placement for item in outfit.items] == [Placement.BEHIND, Placement.FRONT, Placement.BESIDE]
        dressed = load_recipe(out / RECIPE_FILE)
        names = [part.name for part in dressed.parts]
        for item_id, layer in (("cape__2_", Layer.BACK), ("sword", Layer.FRONT), ("old_hat", Layer.MIDDLE)):
            assert names.count(item_id) == 1, f"{item_id}: {names}"
            assert dressed.parts[names.index(item_id)].layer is layer, item_id
        assert names.index("cape__2_") < names.index("sword") < names.index("old_hat")
        assert set(kit.load_report(out)["files"]) == ITEM_BUILD_KEYS

    # ---- the default id, spelled out in revision 3.1 ----
    @staticmethod
    def named(item_files, tmp_path, file_name: str, folder: str = "awkward") -> Path:
        """The sword drawing under another file name."""
        picture = tmp_path / "inputs" / folder / file_name
        picture.parent.mkdir(parents=True, exist_ok=True)
        picture.write_bytes(item_files["sword"].read_bytes())
        return picture

    def test_the_awkward_names_follow_the_rule_as_the_contract_words_it(self):
        # (guards the table above: what it expects is what the rule says, step by step)
        assert len(SIXTY) == 60 and len(LETTERS_58) == 58
        for names in AWKWARD_NAMES.values():
            for file_name, expected in names:
                assert default_id_by_the_book(file_name) == expected, file_name
                assert Item(id=expected).id == expected, f"{expected!r} must be an id an item can have"
            ids = [expected for _, expected in names]
            assert len(set(ids)) == len(ids) <= 12

    @pytest.mark.parametrize(
        "file_name, expected",
        [
            ("_sword.png", "sword"),
            ("---.png", "item"),
            ("my sword.png", "my_sword"),
            ("my.sword.v2.png", "my_sword_v2"),
            (SIXTY + ".png", SIXTY[:40]),
        ],
        ids=["underscore-first", "only-dashes", "space", "dots", "sixty-characters"],
    )
    def test_main_item_default_id_of_an_awkward_file_name(self, kit, sketch_file, item_files, tmp_path, file_name, expected):
        picture = self.named(item_files, tmp_path, file_name)
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, item_spec(picture, hidden="true"))), 0)
        ids = [item.id for item in load_outfit(out).items]
        assert ids == [expected], f"the item {file_name!r} got the id {ids}, the rule gives {expected!r}"
        assert len(ids[0]) <= 40

    @pytest.mark.parametrize("group", list(AWKWARD_NAMES))
    def test_main_item_default_ids_of_many_awkward_file_names(self, kit, sketch_file, item_files, tmp_path, group):
        names = AWKWARD_NAMES[group]
        specs = [item_spec(self.named(item_files, tmp_path, file_name), hidden="true") for file_name, _ in names]
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, *specs)), 0)
        got = [item.id for item in load_outfit(out).items]
        wanted = [expected for _, expected in names]
        wrong = [f"{file_name!r}: got {g!r}, the rule gives {w!r}" for (file_name, _), g, w in zip(names, got, wanted) if g != w]
        assert got == wanted, "; ".join(wrong)

    def test_main_item_an_item_that_is_built_carries_its_default_id(self, kit, sketch_file, item_files, tmp_path):
        """Not only the outfit: the part built for the item is named with the id."""
        picture = self.named(item_files, tmp_path, "_my best.sword (2).png")
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, item_spec(picture, placement="beside"))), 0)
        assert [item.id for item in load_outfit(out).items] == ["my_best_sword__2_"]
        names = [part.name for part in load_recipe(out / RECIPE_FILE).parts]
        assert names.count("my_best_sword__2_") == 1, names

    def test_main_item_an_id_given_wins_over_the_file_name(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(
            sketch_file, out,
            item_spec(self.named(item_files, tmp_path, "_sword.png"), id="blade", hidden="true"),
            item_spec(self.named(item_files, tmp_path, "---.png"), id="x", hidden="true"),
            item_spec(self.named(item_files, tmp_path, "my sword.png"), id="My-Sword_2", hidden="true"),
            item_spec(self.named(item_files, tmp_path, SIXTY + ".png"), id="s" * 40, hidden="true"),
            # ... also when the id given is what another file's name would have made
            item_spec(self.named(item_files, tmp_path, "shield.png"), id="item", hidden="true"),
        ))
        finished(run, 0)
        assert [item.id for item in load_outfit(out).items] == ["blade", "x", "My-Sword_2", "s" * 40, "item"]

    def test_main_item_file_names_that_clean_to_the_same_id_return_2(self, kit, sketch_file, item_files, tmp_path):
        def pair(first: str, second: str) -> list[str]:
            return [item_spec(self.named(item_files, tmp_path, first, "one"), hidden="true"),
                    item_spec(self.named(item_files, tmp_path, second, "two"), hidden="true")]

        collisions = [("my sword.png", "my_sword.png"), ("_sword.png", "sword.png"), ("---.png", "!!!.png"),
                      (SIXTY + " a.png", SIXTY + " b.png")]
        for index, (first, second) in enumerate(collisions):
            assert default_id_by_the_book(first) == default_id_by_the_book(second)
            out = tmp_path / f"twice {index}"
            failed_cleanly(kit.run_cli(item_build(sketch_file, out, *pair(first, second))), 2)
            assert not (out / "little_figure.glb").exists(), f"{first!r} and {second!r}: a piece was built"
        # ... and an id of its own for one of the two is the way out
        first, second = pair(SIXTY + " a.png", SIXTY + " b.png")
        out = tmp_path / "apart"
        finished(kit.run_cli(item_build(sketch_file, out, first, second + ",id=second")), 0)
        assert [item.id for item in load_outfit(out).items] == [SIXTY[:40], "second"]

    def test_main_item_default_id_is_the_cleaned_file_name_cut_to_40_characters(self, kit, sketch_file, item_files, tmp_path):
        stem = "longsword of the northern king (a very long name) no 7"
        picture = tmp_path / "inputs" / f"{stem}.png"
        picture.write_bytes(item_files["sword"].read_bytes())
        cleaned = "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in stem)
        assert len(cleaned) > 40
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, str(picture))), 0)
        ids = [item.id for item in load_outfit(out).items]
        assert ids == [cleaned[:40]]
        assert len(ids[0]) == 40

    def test_main_item_an_id_of_its_own_lets_one_picture_be_worn_twice(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(
            sketch_file, out,
            item_spec(item_files["sword"], id="left"),
            item_spec(item_files["sword"], id="right", flip="true", placement="beside"),
        ))
        finished(run, 0)
        assert load_outfit(out).items == (Item(id="left"), Item(id="right", flip=True, placement=Placement.BESIDE))

    def test_main_item_hidden_is_kept_in_the_outfit_but_not_built(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, item_spec(item_files["sword"], hidden="true"))), 0)
        assert load_outfit(out).items == (Item(id="sword", hidden=True),)
        dressed = load_recipe(out / RECIPE_FILE)
        assert all(part.name != "sword" for part in dressed.parts), "an item that is put away is not built"
        assert {"base_recipe", "outfit"} <= set(kit.load_report(out)["files"])

    def test_main_item_with_nothing_drawn_is_not_an_error(self, kit, sketch_file, tmp_path):
        nothing = kit.draw_item(tmp_path / "inputs" / "nothing.png", "blank")
        out = tmp_path / "o"
        finished(kit.run_cli(item_build(sketch_file, out, str(nothing))), 0)
        report = kit.load_report(out)
        assert [item.id for item in load_outfit(out).items] == ["nothing"]
        assert all(part["name"] != "nothing" for part in report["recipe"]["parts"])
        assert any(w.startswith("items:") for w in report["warnings"]), (
            f"a warning must say that nothing of the item is visible: {report['warnings']}"
        )

    def test_main_item_with_recipe_uses_the_pieces_own_recipe(self, kit, sketch_file, item_files, tmp_path):
        first = tmp_path / "first"
        finished(kit.run_cli(item_build(sketch_file, first, str(item_files["sword"]), extra=("--desc", "a friendly blob"))), 0)
        saved = json.loads(kit.read_text(first / BASE_RECIPE_FILE))
        saved["subject"] = "edited by hand"
        saved["tuning"]["height_mm"] = 30
        edited = tmp_path / "edited base recipe.json"
        edited.write_text(json.dumps(saved, indent=2), encoding="utf-8")

        # the same piece with other things on - no model is asked
        second = tmp_path / "second"
        run = kit.run_cli(item_build(
            sketch_file, second, item_spec(item_files["old-hat"], placement="beside"), extra=("--recipe", str(edited))
        ))
        finished(run, 0)
        report = kit.load_report(second)
        assert report["recipe_origin"] == "file"
        assert "response" not in report["files"]
        assert load_recipe(second / BASE_RECIPE_FILE) == Recipe.model_validate(saved)
        dressed = load_recipe(second / RECIPE_FILE)
        assert dressed.subject == "edited by hand"
        assert [part.name for part in dressed.parts].count("old_hat") == 1
        assert all(part.name != "sword" for part in dressed.parts)
        assert [item.id for item in load_outfit(second).items] == ["old_hat"]

        # ... and with nothing on: the plain piece, with no outfit and no base recipe file
        third = tmp_path / "third"
        finished(kit.run_cli(build(sketch_file, third, "--blender", "off", "--formats", "glb", "--recipe", str(edited),
                                   work_size="48")), 0)
        report = kit.load_report(third)
        assert set(report["files"]) == ITEM_BUILD_KEYS - {"base_recipe", "outfit"}
        assert load_recipe(third / RECIPE_FILE) == Recipe.model_validate(saved)
        assert not (third / OUTFIT_FILE).exists() and not (third / BASE_RECIPE_FILE).exists()
        assert report["stats"]["size_mm"][1] == pytest.approx(30.0, rel=0.01)

    def test_main_without_item_there_is_no_outfit_and_no_base_recipe(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        finished(kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb")), 0)
        report = kit.load_report(out)
        assert "outfit" not in report["files"] and "base_recipe" not in report["files"]
        assert not (out / OUTFIT_FILE).exists() and not (out / BASE_RECIPE_FILE).exists()
        assert not any(w.startswith("items:") for w in report["warnings"])


class TestMainItemsRefused:
    @pytest.mark.parametrize(
        "settings",
        [
            "placement=above",
            "placement=",
            "x=far",
            "x=5",
            "x=nan",
            "y=-3",
            "scale=0",
            "scale=9",
            "scale=big",
            "rotate=400",
            "rotate=left",
            "flip=maybe",
            "hidden=perhaps",
            "thickness=huge",
            "colour=red",
            "beside",
            "id=has space",
            "id=",
            "id=" + "x" * 41,
            "id=../up",
            # an id GIVEN is taken as it is - it is not cleaned up like a file name
            "id=_sword",
            "id=-sword",
            "id=my.sword",
            "x=0.5,frobnicate=1",
        ],
    )
    def test_main_item_that_cannot_be_understood_returns_2(self, kit, sketch_file, item_files, tmp_path, settings):
        out = tmp_path / "o"
        run = kit.run_cli(item_build(sketch_file, out, f"{item_files['sword']},{settings}"))
        failed_cleanly(run, 2)
        assert not (out / "little_figure.glb").exists(), "nothing may be built from an item that cannot be understood"

    @pytest.mark.parametrize("spec", ["", ",placement=beside", ","], ids=["empty", "no-picture", "comma-only"])
    def test_main_item_without_a_picture_returns_2(self, kit, sketch_file, tmp_path, spec):
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "o", spec)), 2)

    def test_main_item_option_without_its_value_returns_2(self, kit, sketch_file, tmp_path):
        failed_cleanly(kit.run_cli(["build", "--sketch", str(sketch_file), "--out", str(tmp_path / "o"), "--item"]), 2)

    def test_main_item_naming_a_missing_file_returns_2(self, kit, sketch_file, item_files, tmp_path):
        missing = tmp_path / "inputs" / "no such item.png"
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "a", str(missing))), 2)
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "b", item_spec(missing, placement="beside"))), 2)
        # also when another item is fine
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "c", str(item_files["sword"]), str(missing))), 2)
        for folder in "abc":
            assert not (tmp_path / folder / "little_figure.glb").exists(), "nothing may be built without the item's picture"

    def test_main_item_repeating_an_id_returns_2(self, kit, sketch_file, item_files, tmp_path):
        sword, hat = str(item_files["sword"]), str(item_files["old-hat"])
        # the same picture twice: twice the same default id
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "a", sword, sword)), 2)
        # the same id given twice
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "b", f"{sword},id=thing", f"{hat},id=thing")), 2)
        # an id of its own that is another item's default id
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "c", sword, f"{hat},id=sword")), 2)

    def test_main_more_items_than_a_piece_can_wear_returns_2(self, kit, sketch_file, item_files, tmp_path):
        specs = [item_spec(item_files["sword"], id=f"sword{k}", hidden="true") for k in range(13)]
        failed_cleanly(kit.run_cli(item_build(sketch_file, tmp_path / "o", *specs)), 2)

    def test_main_twelve_items_are_accepted(self, kit, sketch_file, item_files, tmp_path):
        out = tmp_path / "o"
        specs = [item_spec(item_files["sword"], id=f"sword{k}", hidden="true") for k in range(11)]
        specs.append(str(item_files["old-hat"]))
        finished(kit.run_cli(item_build(sketch_file, out, *specs)), 0)
        assert len(load_outfit(out).items) == 12

    @pytest.mark.parametrize("kind", ["words", "folder", "empty-file"])
    def test_main_item_picture_that_is_not_a_picture_is_refused(self, kit, sketch_file, tmp_path, kind):
        # The item's "picture" exists but is no picture.  An unusable input (2)
        # by the rule for the sketch itself; the contract does not list this
        # case for --item, so a plain failure (1) is accepted too - a success
        # or a crash is not.
        inputs = tmp_path / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        if kind == "words":
            picture = inputs / "words.png"
            picture.write_text("only words here\n" * 20, encoding="utf-8")
        elif kind == "empty-file":
            picture = inputs / "empty.png"
            picture.write_bytes(b"")
        else:
            picture = inputs / "a folder.png"
            picture.mkdir()
        out = tmp_path / "o"
        run = kit.run_cli(item_build(sketch_file, out, str(picture)))
        assert run.error is None and TRACEBACK not in run.out + run.err
        assert run.code in (1, 2), run.code
        assert run.err.strip()


# ==========================================================================
# main - --questions (revision 3)
# ==========================================================================
FULL_QUESTION = {"subject", "style", "thickness", "base", "back", "parts"}
SHORT_QUESTION = {"style", "thickness", "base"}


class TestMainNoSentenceTwice:
    """L7 through the real tool: a drawing whose OWN reading has something to
    say (a ring that does not quite join up - its opening is treated as
    closed, and a warning says so), built without and with an item.  With an
    item the piece is read twice; the report and the printed summary still
    say it once."""

    @staticmethod
    def times_printed(run, warning: str) -> int:
        """How often the printed text holds the warning's sentence (its first
        forty characters, line breaks and runs of blanks aside)."""
        sentence = " ".join(warning.partition(":")[2].split())[:40]
        return " ".join(run.out.split()).count(sentence)

    def test_main_the_pieces_own_warning_is_listed_once_when_it_wears_an_item(self, kit, item_files, tmp_path):
        ring = kit.draw_sketch(tmp_path / "inputs" / "open ring.png", kind="ring", size=192)
        plain_out, worn_out = tmp_path / "plain", tmp_path / "worn"
        plain = kit.run_cli(item_build(ring, plain_out))
        finished(plain, 0)
        own = [w for w in kit.load_report(plain_out)["warnings"] if w.startswith("sketch:")]
        assert own, "(reading the open ring gives a warning: its opening is treated as closed - contracts/sketch.py G13)"
        assert all(self.times_printed(plain, warning) >= 1 for warning in own), "(the summary lists the warnings)"

        worn = kit.run_cli(item_build(ring, worn_out, item_spec(item_files["old-hat"])))
        finished(worn, 0)
        warnings = kit.load_report(worn_out)["warnings"]
        assert len(set(warnings)) == len(warnings), f"report.json lists a warning twice: {warnings}"
        for warning in own:
            assert warnings.count(warning) == 1, f"report.json lists {warning!r} {warnings.count(warning)} times"
            assert self.times_printed(worn, warning) == self.times_printed(plain, warning), (
                f"the printed summary says it {self.times_printed(worn, warning)} time(s) for the piece with an item "
                f"and {self.times_printed(plain, warning)} time(s) for the piece on its own:\n{worn.out[-1200:]}"
            )

    def test_main_several_items_do_not_repeat_it_either(self, kit, item_files, tmp_path):
        ring = kit.draw_sketch(tmp_path / "inputs" / "open ring.png", kind="ring", size=192)
        plain_out, worn_out = tmp_path / "plain", tmp_path / "worn"
        finished(kit.run_cli(item_build(ring, plain_out)), 0)
        own = [w for w in kit.load_report(plain_out)["warnings"] if w.startswith("sketch:")]
        assert own, "(reading the open ring gives a warning)"
        worn = kit.run_cli(item_build(
            ring, worn_out, item_spec(item_files["sword"], placement="beside"), item_spec(item_files["old-hat"]),
            item_spec(item_files["cape_2"], placement="behind"),
        ))
        finished(worn, 0)
        warnings = kit.load_report(worn_out)["warnings"]
        assert len(set(warnings)) == len(warnings), f"report.json lists a warning twice: {warnings}"
        assert all(warnings.count(warning) == 1 for warning in own), warnings


def asked(out) -> set[str]:
    """The fields the saved answer format (reply_schema.json) asks for."""
    schema = json.loads(Path(out, SCHEMA_FILE).read_bytes().decode("utf-8-sig"))
    assert schema["type"] == "object"
    return set(schema["properties"])


class TestMainQuestions:
    SHORT_REPLY = '{"style": "token", "thickness": "thin", "base": "square"}'

    def test_main_questions_full_is_the_default(self, kit, sketch_file, tmp_path):
        default, full = tmp_path / "default", tmp_path / "full"
        finished(kit.run_cli(build(sketch_file, default, "--blender", "off", "--formats", "glb", "--desc", "a round thing")), 0)
        finished(kit.run_cli(build(sketch_file, full, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                   "--questions", "full")), 0)
        assert asked(default) == asked(full) == FULL_QUESTION
        assert (default / PROMPT_FILE).read_bytes() == (full / PROMPT_FILE).read_bytes()
        assert (default / SCHEMA_FILE).read_bytes() == (full / SCHEMA_FILE).read_bytes()

    def test_main_questions_basic_writes_the_short_question(self, kit, sketch_file, tmp_path):
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                "--questions", "basic"))
        finished(run, 0)
        assert asked(out) == SHORT_QUESTION, "prompt files must show the question that is really asked"
        schema = json.loads(kit.read_text(out / SCHEMA_FILE))
        assert sorted(schema["required"]) == ["base", "style", "thickness"]
        assert kit.contains_text(out / PROMPT_FILE, "a round thing")
        # no model was configured: the built-in rules made the recipe, as always
        assert kit.load_report(out)["recipe_origin"] == "baseline"

    def test_main_questions_basic_with_a_reply_file(self, kit, sketch_file, tmp_path):
        reply = tmp_path / "short reply.txt"
        reply.write_text(self.SHORT_REPLY, encoding="utf-8")
        out = tmp_path / "o"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                "--model", "file", "--response", str(reply), "--questions", "basic"))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model"
        assert (report["recipe"]["style"], report["recipe"]["thickness"], report["recipe"]["base"]) == ("token", "thin", "square")
        assert asked(out) == SHORT_QUESTION
        assert kit.same_text(kit.read_text(out / RESPONSE_FILE), self.SHORT_REPLY)

    @pytest.mark.parametrize("questions", ["basic", "full", None])
    def test_main_questions_reach_the_model_server(self, kit, sketch_file, tmp_path, model_server, questions):
        """The model server is sent the answer format of the question that was
        chosen (contracts/interpret.py, I3 and I10)."""
        server = model_server(self.SHORT_REPLY)
        out = tmp_path / "o"
        extra = [] if questions is None else ["--questions", questions]
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--formats", "glb", "--desc", "a round thing",
                                "--model", "ollama", "--model-name", "tiny", "--model-url", server.url, *extra))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model", report["warnings"]
        assert (report["recipe"]["style"], report["recipe"]["base"]) == ("token", "square")
        chats = server.chats()
        assert len(chats) == 1, f"the model server was asked {len(chats)} times"
        answer_format = chats[0].body.get("format")
        assert isinstance(answer_format, dict), f'"format" in the request was {answer_format!r}'
        wanted = SHORT_QUESTION if questions == "basic" else FULL_QUESTION
        assert set(answer_format["properties"]) == wanted
        assert asked(out) == wanted, "reply_schema.json must be the answer format that was sent"

    def test_main_questions_basic_for_a_piece_with_an_item(self, kit, sketch_file, item_files, tmp_path):
        reply = tmp_path / "short reply.txt"
        reply.write_text(self.SHORT_REPLY, encoding="utf-8")
        out = tmp_path / "o"
        run = kit.run_cli(item_build(
            sketch_file, out, item_spec(item_files["sword"], placement="beside"),
            extra=("--model", "file", "--response", str(reply), "--questions", "basic"),
        ))
        finished(run, 0)
        report = kit.load_report(out)
        assert report["recipe_origin"] == "model"
        assert asked(out) == SHORT_QUESTION
        base = load_recipe(out / BASE_RECIPE_FILE)
        assert (base.style.value, base.thickness.value, base.base.value) == ("token", "thin", "square")
        assert [part.name for part in load_recipe(out / RECIPE_FILE).parts].count("sword") == 1

    @pytest.mark.parametrize("value", ["maybe", "", "both", "full,basic", "3"])
    def test_main_questions_invalid_value_returns_2(self, kit, sketch_file, tmp_path, value):
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", "--questions", value))
        failed_cleanly(run, 2)

    def test_main_questions_without_its_value_returns_2(self, kit, sketch_file, tmp_path):
        failed_cleanly(kit.run_cli(["build", "--sketch", str(sketch_file), "--out", str(tmp_path / "o"), "--questions"]), 2)
