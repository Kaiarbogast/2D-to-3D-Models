"""Contract tests for the ``pipeline`` module (contracts/pipeline.py).

Black box: only ``build_piece``, ``write_prompt`` and ``main`` are used.

* ``build_piece`` / ``write_prompt`` are driven with the stand-in ``Deps`` from
  conftest.py (``world``), so each numbered rule L1-L8 can be checked on its
  own.  Test names carry the rule.
* ``main`` has no way to inject stand-ins: those tests are real, small runs
  of the whole tool (a tiny sketch, ``--work-size 32``, ``--blender off``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from contracts.blender import (
    BlenderError,
    BlenderInputError,
    BlenderNotFoundError,
    BlenderOptions,
    BlenderRunError,
)
from contracts.common import Sketch2PieceError
from contracts.export import ExportFormat, ExportInputError, ExportIOError, ExportOptions
from contracts.interpret import (
    MODEL_UNAVAILABLE_PREFIX,
    BackendKind,
    InterpretInputError,
    InterpretResult,
    ModelConfig,
    ModelUnavailableError,
    RecipeSource,
)
from contracts.pipeline import (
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
from contracts.recipe import Recipe, Style, Tuning
from contracts.shape import ShapeEmptyError, ShapeInputError
from contracts.sketch import SketchEmptyError, SketchInputError, SketchOptions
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
# build_piece - L4 export options
# ==========================================================================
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
            "glb", "stl", "ply", "obj", "preview", "viewer",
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


def build(sketch, out, *extra) -> list[str]:
    return ["build", "--sketch", str(sketch), "--out", str(out), "--work-size", "32", *extra]


EXPECTED_BUILD_FILES = ("preview.png", "viewer.html", RECIPE_FILE, REGIONS_FILE, PROMPT_FILE, SCHEMA_FILE, REPORT_FILE)


def assert_piece_folder(folder: Path, name: str, extensions=MODEL_EXTENSIONS) -> None:
    for extension in MODEL_EXTENSIONS:
        assert (folder / f"{name}{extension}").is_file() is (extension in extensions), extension
    for filename in EXPECTED_BUILD_FILES:
        assert (folder / filename).is_file(), filename
        assert (folder / filename).stat().st_size > 0, filename


class TestMainUsage:
    @pytest.mark.parametrize("argv", [["--help"], ["build", "--help"], ["prompt", "--help"], ["check", "--help"]],
                             ids=["top", "build", "prompt", "check"])
    def test_main_help_returns_0(self, kit, argv):
        run = kit.run_cli(argv)
        finished(run, 0)
        assert (run.out + run.err).strip(), "--help printed nothing"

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
            ["--blender", "maybe"],
            ["--model", "banana"],
            ["--model", "file"],
            ["--model", "ollama"],
            ["--model", "openai"],
            ["--model", "ollama", "--model-name", "tiny", "--model-url", "not a url"],
            ["--model", "openai", "--model-name", "tiny", "--model-url", "ftp://example.invalid/x"],
            ["--model", "openai", "--model-name", "tiny", "--api-key-env", "not a name!"],
        ],
        ids=lambda extra: " ".join(extra),
    )
    def test_main_invalid_value_returns_2(self, kit, sketch_file, tmp_path, extra):
        run = kit.run_cli(build(sketch_file, tmp_path / "o", "--blender", "off", *extra))
        failed_cleanly(run, 2)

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
        assert_piece_folder(folder, "My_Dragon__v2_")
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
        finished(kit.run_cli(["build", "--sketch", str(sketch), "--work-size", "32", "--blender", "off"]), 0)
        assert_piece_folder(here / "out" / "piece", "piece")

    def test_main_build_out_and_name_options(self, kit, sketch_file, tmp_path):
        out = tmp_path / "chosen folder" / "deeper"
        run = kit.run_cli(build(sketch_file, out, "--blender", "off", "--name", "rook-2_b"))
        finished(run, 0)
        assert_piece_folder(out, "rook-2_b")
        report = kit.load_report(out)
        assert {"glb", "stl", "ply", "obj", "preview", "viewer", "recipe", "regions", "prompt", "schema", "report"} == set(report["files"])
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
