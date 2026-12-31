"""Contract tests for the ``blender`` module (contracts/blender.py).

Black box: only ``find_blender`` and ``finish`` are used, and Blender itself
is replaced by the stand-in program from conftest.py.  Test names carry the
rule they check (F1-F4, the search order of ``find_blender``, the "HOW
BLENDER IS RUN" protocol - including how a texture travels - and the three
error types).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from contracts.blender import (
    BLEND_KEY,
    BLENDER_ENV_VAR,
    RENDER_KEY,
    BlenderError,
    BlenderInputError,
    BlenderNotFoundError,
    BlenderOptions,
    BlenderResult,
    BlenderRunError,
)
from contracts.common import RESERVED_NAMES, Sketch2PieceError, is_safe_name
from contracts.mesh import MAX_TEXTURE, MIN_TEXTURE, Mesh
from sketch2piece.blender import find_blender, finish

WINDOWS = os.name == "nt"

# "No Blender on this computer" can only be arranged where the usual install
# folders are found through environment variables, i.e. on Windows.
needs_empty_computer = pytest.mark.skipif(
    not WINDOWS, reason="hiding the install folders needs the Windows program-folder variables"
)


class FsPath:
    """A minimal path-like object (``os.PathLike``) that is not a pathlib path."""

    def __init__(self, path):
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


def opts(standin, **kwargs) -> BlenderOptions:
    kwargs.setdefault("timeout_s", 60.0)
    return BlenderOptions(blender_path=standin.path, **kwargs)


# ==========================================================================
# The stand-in itself (guards against a broken test double)
# ==========================================================================
class TestStandIn:
    def test_standin_speaks_the_documented_protocol(self, standins, tmp_path):
        standin = standins("ok")
        version = subprocess.run([str(standin.path), "--version"], capture_output=True, text=True)
        assert version.returncode == 0
        assert version.stdout.splitlines()[0] == "Blender 4.5.3"

        blend = tmp_path / "x.blend"
        script = tmp_path / "s.py"
        script.write_text("import bpy\n", encoding="utf-8")
        mesh = tmp_path / "m.npz"
        np.savez(mesh, vertices=np.zeros((3, 3), np.float32))
        texture = tmp_path / "t.png"
        Image.new("RGB", (16, 16), (1, 2, 3)).save(texture)
        job = tmp_path / "job.json"
        job.write_text(
            json.dumps({"mesh": str(mesh), "texture": str(texture), "blend": str(blend), "render": None,
                        "render_size": 64, "name": "x"}),
            encoding="utf-8",
        )
        run = subprocess.run(
            [str(standin.path), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(script), "--", str(job)],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0
        assert run.stdout.strip().splitlines()[-1] == standin.marker
        assert blend.stat().st_size > 0
        kinds = [c["kind"] for c in standin.calls()]
        assert kinds == ["version", "job"]
        call = standin.jobs()[0]
        assert call["job"]["name"] == "x"
        assert call["mesh_is_file"] is True and call["texture_is_file"] is True
        assert Path(call["texture_copy"]).read_bytes() == texture.read_bytes()
        assert Path(call["script_copy"]).read_text(encoding="utf-8") == "import bpy\n"

    def test_standin_failure_modes(self, standins, tmp_path):
        assert subprocess.run([str(standins("version_fail").path), "--version"], capture_output=True).returncode == 1
        failing = standins("exit3")
        job = tmp_path / "job.json"
        job.write_text('{"mesh": null, "blend": null, "render": null, "render_size": 64, "name": "x"}')
        run = subprocess.run(
            [str(failing.path), "--python", str(job), "--", str(job)], capture_output=True, text=True
        )
        assert run.returncode == 3
        assert failing.marker in run.stdout


# ==========================================================================
# BlenderOptions
# ==========================================================================
class TestBlenderOptions:
    def test_options_defaults(self):
        options = BlenderOptions()
        assert options.blender_path is None
        assert options.basename == "piece"
        assert options.save_blend is True
        assert options.render is True
        assert options.render_size == 800
        assert options.timeout_s == 300.0

    @pytest.mark.parametrize("name", ["piece", "a", "A1", "dragon-2", "my_piece", "0", "x" * 64, "Z9_-_"])
    def test_options_basename_accepts_safe_names(self, name):
        assert BlenderOptions(basename=name).basename == name

    @pytest.mark.parametrize(
        "name",
        ["", "-lead", "_lead", "has space", "dot.blend", "a/b", "a\\b", "..", "x" * 65, "caf\u00e9", "a:b"],
    )
    def test_options_basename_rejects_unsafe_names(self, name):
        with pytest.raises(ValidationError):
            BlenderOptions(basename=name)

    @pytest.mark.parametrize("name", ["piece\n", "a\n", "dragon-2\r\n", "x" * 64 + "\n", "\npiece", "pie\nce"])
    def test_options_basename_rejects_a_line_break_even_at_the_very_end(self, name):
        assert not is_safe_name(name)
        with pytest.raises(ValidationError):
            BlenderOptions(basename=name)

    @pytest.mark.parametrize("name", sorted(RESERVED_NAMES))
    def test_options_basename_rejects_windows_device_names_in_any_letter_case(self, name):
        for spelling in (name, name.lower(), name.capitalize(), name[0].lower() + name[1:]):
            assert not is_safe_name(spelling)
            with pytest.raises(ValidationError):
                BlenderOptions(basename=spelling)

    def test_the_documented_device_names(self):
        assert RESERVED_NAMES == {"CON", "PRN", "AUX", "NUL"} | {
            f"{port}{number}" for port in ("COM", "LPT") for number in range(1, 10)
        }

    @pytest.mark.parametrize(
        "name", ["CON1", "console", "nul_", "NULL", "x-con", "COM0", "COM10", "LPT0", "lpt10", "aux2", "PRN-1", "com"]
    )
    def test_options_basename_accepts_names_that_only_resemble_device_names(self, name):
        assert is_safe_name(name)
        assert BlenderOptions(basename=name).basename == name

    @pytest.mark.parametrize("size", [64, 65, 800, 4096])
    def test_options_render_size_accepts_64_to_4096(self, size):
        assert BlenderOptions(render_size=size).render_size == size

    @pytest.mark.parametrize("size", [0, -1, 63, 4097, 10**9])
    def test_options_render_size_rejects_out_of_range(self, size):
        with pytest.raises(ValidationError):
            BlenderOptions(render_size=size)

    @pytest.mark.parametrize("timeout", [0.001, 1.0, 300.0, 3600.0])
    def test_options_timeout_accepts_positive_up_to_an_hour(self, timeout):
        assert BlenderOptions(timeout_s=timeout).timeout_s == timeout

    @pytest.mark.parametrize("timeout", [0.0, -1.0, 3600.5, float("inf"), float("nan")])
    def test_options_timeout_rejects_out_of_range(self, timeout):
        with pytest.raises(ValidationError):
            BlenderOptions(timeout_s=timeout)

    def test_options_reject_unknown_fields(self):
        with pytest.raises(ValidationError):
            BlenderOptions(blender="C:/blender.exe")

    def test_options_are_frozen(self):
        options = BlenderOptions()
        with pytest.raises(ValidationError):
            options.basename = "other"

    def test_error_types_share_the_documented_roots(self):
        for error in (BlenderInputError, BlenderNotFoundError, BlenderRunError):
            assert issubclass(error, BlenderError)
        assert issubclass(BlenderError, Sketch2PieceError)


# ==========================================================================
# find_blender
# ==========================================================================
class TestFindBlender:
    def test_find_step1_explicit_existing_file_as_str(self, kit, tmp_path):
        program = kit.dummy_program(tmp_path / "somewhere")
        found = find_blender(str(program))
        assert isinstance(found, Path)
        assert kit.same_path(found, program)

    def test_find_step1_explicit_existing_file_as_path(self, kit, tmp_path):
        program = kit.dummy_program(tmp_path / "some where else")
        found = find_blender(program)
        assert isinstance(found, Path)
        assert kit.same_path(found, program)

    def test_find_step1_explicit_existing_file_as_pathlike(self, kit, tmp_path):
        program = kit.dummy_program(tmp_path / "third place")
        found = find_blender(FsPath(program))
        assert isinstance(found, Path)
        assert kit.same_path(found, program)

    def test_find_step1_explicit_wins_over_environment_and_path(self, kit, tmp_path, monkeypatch, blender_free_env):
        explicit = kit.dummy_program(tmp_path / "explicit")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(kit.dummy_program(tmp_path / "from_env")))
        kit.dummy_program(blender_free_env.path_dir)
        assert kit.same_path(find_blender(explicit), explicit)

    def test_find_step1_explicit_missing_is_none_and_nothing_else_is_tried(
        self, kit, tmp_path, monkeypatch, blender_free_env
    ):
        monkeypatch.setenv(BLENDER_ENV_VAR, str(kit.dummy_program(tmp_path / "from_env")))
        kit.dummy_program(blender_free_env.path_dir)
        assert find_blender(tmp_path / "no" / "such" / "blender.exe") is None
        assert find_blender(str(tmp_path / "also-missing")) is None

    def test_find_step1_explicit_folder_is_not_a_file(self, kit, tmp_path, monkeypatch):
        monkeypatch.setenv(BLENDER_ENV_VAR, str(kit.dummy_program(tmp_path / "from_env")))
        folder = tmp_path / "a_folder"
        folder.mkdir()
        assert find_blender(folder) is None

    def test_find_step2_environment_variable(self, kit, tmp_path, monkeypatch):
        program = kit.dummy_program(tmp_path / "from env with space")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(program))
        found = find_blender()
        assert isinstance(found, Path)
        assert kit.same_path(found, program)
        assert kit.same_path(find_blender(None), program)

    def test_find_step2_environment_variable_naming_a_missing_file_is_skipped(
        self, kit, tmp_path, monkeypatch, blender_free_env
    ):
        monkeypatch.setenv(BLENDER_ENV_VAR, str(tmp_path / "gone" / "blender.exe"))
        on_path = kit.dummy_program(blender_free_env.path_dir)
        assert kit.same_path(find_blender(), on_path)

    @needs_empty_computer
    def test_find_step2_environment_variable_naming_a_missing_file_alone_is_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv(BLENDER_ENV_VAR, str(tmp_path / "gone" / "blender.exe"))
        assert find_blender() is None

    def test_find_step3_blender_on_the_system_path(self, kit, blender_free_env):
        on_path = kit.dummy_program(blender_free_env.path_dir)
        found = find_blender()
        assert isinstance(found, Path)
        assert kit.same_path(found, on_path)

    def test_find_order_environment_variable_before_path(self, kit, tmp_path, monkeypatch, blender_free_env):
        from_env = kit.dummy_program(tmp_path / "from_env")
        kit.dummy_program(blender_free_env.path_dir)
        monkeypatch.setenv(BLENDER_ENV_VAR, str(from_env))
        assert kit.same_path(find_blender(), from_env)

    @pytest.mark.skipif(not WINDOWS, reason="the Program Files layout is a Windows mechanism")
    def test_find_step4_windows_program_files(self, kit, blender_free_env):
        home = blender_free_env.program_files / "Blender Foundation" / "Blender 4.5"
        home.mkdir(parents=True)
        program = home / "blender.exe"
        program.write_bytes(b"not really a program\n")
        found = find_blender()
        assert found is not None, "Blender Foundation\\Blender 4.5\\blender.exe under Program Files was not found"
        assert kit.same_path(found, program)

    @pytest.mark.skipif(not WINDOWS, reason="the Program Files layout is a Windows mechanism")
    @pytest.mark.parametrize(
        "versions, newest",
        [
            (["3.6", "4.2", "4.5"], "4.5"),
            (["4.5", "3.6", "4.2"], "4.5"),
            (["4.9", "4.10"], "4.10"),
            (["9.0", "10.0"], "10.0"),
        ],
    )
    def test_find_step4_windows_newest_version_first(self, kit, blender_free_env, versions, newest):
        for version in versions:
            home = blender_free_env.program_files / "Blender Foundation" / f"Blender {version}"
            home.mkdir(parents=True)
            (home / "blender.exe").write_bytes(b"not really a program\n")
        found = find_blender()
        assert found is not None
        wanted = blender_free_env.program_files / "Blender Foundation" / f"Blender {newest}" / "blender.exe"
        assert kit.same_path(found, wanted)

    @pytest.mark.skipif(not WINDOWS, reason="the Program Files layout is a Windows mechanism")
    def test_find_order_path_before_install_folders(self, kit, blender_free_env):
        home = blender_free_env.program_files / "Blender Foundation" / "Blender 4.5"
        home.mkdir(parents=True)
        (home / "blender.exe").write_bytes(b"not really a program\n")
        on_path = kit.dummy_program(blender_free_env.path_dir)
        assert kit.same_path(find_blender(), on_path)

    @needs_empty_computer
    def test_find_nothing_anywhere_is_none(self):
        assert find_blender() is None
        assert find_blender(None) is None

    @pytest.mark.parametrize(
        "wrong",
        [123, 0, 1.5, True, [], ["blender"], {}, {"path": "blender"}, ("blender",), object(), {"blender"}],
        ids=lambda value: type(value).__name__,
    )
    def test_find_wrong_type_raises_input_error(self, wrong):
        with pytest.raises(BlenderInputError):
            find_blender(wrong)

    def test_find_never_raises_for_odd_strings(self, tmp_path):
        for text in ["", " ", "*", "blender", "a\x00b", "x" * 5000, "C:\\", "/", "..", "\u65e5\u672c\u8a9e.exe"]:
            found = find_blender(text)
            assert found is None or (isinstance(found, Path) and found.is_file())

    def test_find_starts_no_program(self, standins, kit, monkeypatch, blender_free_env):
        explicit = standins("ok")
        from_env = standins("ok")
        on_path = standins("ok", home=blender_free_env.path_dir)
        monkeypatch.setenv(BLENDER_ENV_VAR, str(from_env.path))
        find_blender(explicit.path)
        find_blender(str(explicit.path))
        find_blender()
        monkeypatch.delenv(BLENDER_ENV_VAR)
        find_blender()
        find_blender(None)
        assert explicit.calls() == []
        assert from_env.calls() == []
        assert on_path.calls() == []


# ==========================================================================
# finish - results and the way Blender is run
# ==========================================================================
class TestFinishOutput:
    def test_F1_blend_and_render_are_written_and_listed(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin, basename="dragon-1")
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert set(result.files) == {BLEND_KEY, RENDER_KEY}
        assert (out_dir / "dragon-1.blend").is_file()
        assert (out_dir / "dragon-1_render.png").is_file()

    def test_F1_only_blend_when_render_is_off(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin, render=False)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert set(result.files) == {BLEND_KEY}
        kit.check_job(standin.jobs()[0], out_dir, options)
        assert standin.jobs()[0]["job"]["render"] is None

    def test_F1_only_render_when_save_blend_is_off(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin, save_blend=False)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert set(result.files) == {RENDER_KEY}
        kit.check_job(standin.jobs()[0], out_dir, options)
        assert standin.jobs()[0]["job"]["blend"] is None

    def test_F1_a_program_that_writes_only_what_was_asked_succeeds(self, standins, kit, tmp_path):
        standin = standins("only_blend")
        out_dir = tmp_path / "out"
        options = opts(standin, render=False)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)

    def test_F2_protocol_two_invocations_with_the_documented_arguments(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        starts = standin.starts()
        assert [c["kind"] for c in starts] == ["version", "job"], (
            "Blender must be started exactly twice: the version check, then the job"
        )
        assert starts[0]["argv"] == ["--version"]
        assert starts[1]["argv"] == kit.expected_job_arguments(starts[1])
        assert len(starts[1]["argv"]) == 8

    def test_F2_protocol_script_and_job_are_real_files_with_absolute_paths(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        assert call["script_is_file"] is True
        assert call["job_is_file"] is True
        assert os.path.isabs(call["job"]["mesh"])

    def test_F2_protocol_job_file_keys_and_values(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin, basename="knight_7", render_size=256)
        finish(kit.tetra_mesh(), out_dir, options)
        call = standin.jobs()[0]
        kit.check_job(call, out_dir, options)
        assert call["job"]["render_size"] == 256
        assert call["job"]["name"] == "knight_7"
        assert Path(call["job"]["blend"]).name == "knight_7.blend"
        assert Path(call["job"]["render"]).name == "knight_7_render.png"

    def test_F2_protocol_job_defaults_render_size_800_name_piece(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        finish(kit.tetra_mesh(), out_dir, opts(standin))
        job = standin.jobs()[0]["job"]
        assert job["render_size"] == 800
        assert job["name"] == "piece"

    def test_F2_protocol_mesh_file_arrays_and_axis_change(self, standins, kit, tmp_path):
        standin = standins("ok")
        mesh = kit.tetra_mesh()
        finish(mesh, tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        kit.check_mesh_file(call, mesh)
        with np.load(call["mesh_copy"], allow_pickle=False) as data:
            first = data["vertices"][0].tolist()
        # mesh vertex 0 is (1.5, 2.25, 3.75): Blender gets (x, -z, y)
        assert first == [1.5, -3.75, 2.25]

    def test_F2_protocol_job_always_has_a_texture_key_null_without_a_texture(self, standins, kit, tmp_path):
        standin = standins("ok")
        mesh = kit.tetra_mesh()
        assert not mesh.has_texture
        finish(mesh, tmp_path / "out", opts(standin))
        job = standin.jobs()[0]["job"]
        assert "texture" in job, 'the job must have a "texture" key even when the mesh has no texture'
        assert job["texture"] is None
        assert set(job) == {"mesh", "texture", "blend", "render", "render_size", "name"}

    def test_F2_protocol_mesh_file_has_no_corner_uvs_without_a_texture(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        with np.load(standin.jobs()[0]["mesh_copy"], allow_pickle=False) as data:
            assert "corner_uvs" not in data.files

    def test_F2_protocol_textured_mesh_job_names_a_png_in_the_temporary_folder(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin)
        mesh = kit.textured_mesh()
        finish(mesh, out_dir, options)
        call = standin.jobs()[0]
        kit.check_job(call, out_dir, options)
        texture = call["job"]["texture"]
        assert isinstance(texture, str) and os.path.isabs(texture) and texture.lower().endswith(".png")
        assert call["texture_is_file"] is True, "the texture file must exist while Blender runs"
        # (the folder is compared inside check_texture_file: the same temporary
        # folder as the mesh file, the job file or the script)
        kit.check_texture_file(call, mesh)

    def test_F2_protocol_textured_mesh_png_decodes_to_exactly_the_texture(self, standins, kit, tmp_path):
        standin = standins("ok")
        mesh = kit.textured_mesh()
        finish(mesh, tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        kit.check_texture_file(call, mesh)
        with Image.open(call["texture_copy"]) as picture:
            assert picture.size == (36, 20), "36 pixels wide, 20 high - not turned on its side"
            pixels = picture.convert("RGB")
            # row 0 is the top of the picture: (column 0, row 0) and (column 35, row 19)
            assert pixels.getpixel((0, 0)) == tuple(int(c) for c in mesh.texture[0, 0])
            assert pixels.getpixel((35, 19)) == tuple(int(c) for c in mesh.texture[19, 35])
            assert pixels.getpixel((35, 0)) == tuple(int(c) for c in mesh.texture[0, 35])

    def test_F2_protocol_textured_mesh_file_has_corner_uvs_with_v_flipped(self, standins, kit, tmp_path):
        standin = standins("ok")
        mesh = kit.textured_mesh()
        finish(mesh, tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        kit.check_mesh_file(call, mesh)
        with np.load(call["mesh_copy"], allow_pickle=False) as data:
            uvs = data["corner_uvs"]
        assert uvs.dtype == np.float32 and uvs.shape == (4, 3, 2)
        # mesh triangle 0: (0, 0), (1, 0.125), (0.25, 1)  ->  u unchanged, v counted from the bottom
        assert uvs[0].tolist() == [[0.0, 1.0], [1.0, 0.875], [0.25, 0.0]]
        assert np.allclose(uvs[..., 0], mesh.corner_uvs[..., 0], rtol=0.0, atol=1e-6), "u must not change"
        assert np.allclose(uvs[..., 1], 1.0 - mesh.corner_uvs[..., 1], rtol=0.0, atol=1e-6), "v must become 1 - v"

    def test_F2_protocol_textured_mesh_still_has_vertices_faces_and_colors(self, standins, kit, tmp_path):
        standin = standins("ok")
        mesh = kit.textured_mesh()
        finish(mesh, tmp_path / "out", opts(standin))
        with np.load(standin.jobs()[0]["mesh_copy"], allow_pickle=False) as data:
            assert {"vertices", "faces", "colors", "corner_uvs"} <= set(data.files)
            assert np.array_equal(data["vertices"], kit.to_blender_axes(mesh.vertices))
            assert np.array_equal(data["faces"], mesh.faces)
            assert np.array_equal(data["colors"], mesh.colors)

    @pytest.mark.parametrize(
        "height, width",
        [(MIN_TEXTURE, MIN_TEXTURE), (130, MIN_TEXTURE), (300, 517)],
        ids=["smallest", "tall", "odd-sized"],
    )
    def test_F2_protocol_texture_of_any_allowed_size_travels_exactly(self, standins, kit, tmp_path, height, width):
        standin = standins("ok")
        mesh = kit.textured_mesh(height=height, width=width)
        out_dir = tmp_path / "out"
        options = opts(standin)
        result = finish(mesh, out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        call = standin.jobs()[0]
        kit.check_job(call, out_dir, options)
        kit.check_mesh_file(call, mesh)
        kit.check_temp_files_gone(call)

    def test_F2_protocol_texture_of_the_tools_default_size_travels_exactly(self, standins, kit, tmp_path):
        """2048 x 2048 is what the shape builder makes unless told otherwise."""
        standin = standins("ok")
        rng = np.random.default_rng(7)
        base = kit.tetra_mesh()
        # big flat patches (as a real texture has) with a sprinkle of noise
        texture = np.repeat(np.repeat(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8), 64, axis=0), 64, axis=1)
        texture[::97, ::89] = rng.integers(0, 256, size=texture[::97, ::89].shape, dtype=np.uint8)
        assert texture.shape == (2048, 2048, 3) and 2048 <= MAX_TEXTURE
        mesh = Mesh(vertices=base.vertices, faces=base.faces, colors=base.colors,
                    corner_uvs=rng.random((4, 3, 2), dtype=np.float32), texture=texture)
        finish(mesh, tmp_path / "out", opts(standin, timeout_s=120.0))
        call = standin.jobs()[0]
        kit.check_mesh_file(call, mesh)
        kit.check_temp_files_gone(call)

    def test_F2_protocol_uvs_on_the_edges_of_the_picture(self, standins, kit, tmp_path):
        standin = standins("ok")
        base = kit.textured_mesh()
        corner_uvs = np.zeros((4, 3, 2), dtype=np.float32)
        corner_uvs[1] = 1.0
        corner_uvs[2, :, 0] = 1.0
        corner_uvs[3, :, 1] = 1.0
        mesh = Mesh(vertices=base.vertices, faces=base.faces, colors=base.colors, corner_uvs=corner_uvs, texture=base.texture)
        finish(mesh, tmp_path / "out", opts(standin))
        with np.load(standin.jobs()[0]["mesh_copy"], allow_pickle=False) as data:
            uvs = data["corner_uvs"]
        assert uvs[0].tolist() == [[0.0, 1.0]] * 3
        assert uvs[1].tolist() == [[1.0, 0.0]] * 3
        assert uvs[2].tolist() == [[1.0, 1.0]] * 3
        assert uvs[3].tolist() == [[0.0, 0.0]] * 3

    def test_F2_temporary_files_are_removed_after_success(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        kit.check_temp_files_gone(standin.jobs()[0])

    def test_F2_temporary_texture_is_removed_after_success(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.textured_mesh(), tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        assert call["texture_is_file"] is True
        assert not os.path.exists(call["job"]["texture"]), "the temporary texture PNG was left behind"
        kit.check_temp_files_gone(call)

    @pytest.mark.parametrize("mode", ["exit3", "no_output", "empty_output"])
    def test_F2_temporary_files_are_removed_after_failure(self, standins, kit, tmp_path, mode):
        standin = standins(mode)
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        kit.check_temp_files_gone(standin.jobs()[0])

    @pytest.mark.parametrize("mode", ["exit3", "no_output"])
    def test_F2_temporary_texture_is_removed_after_failure(self, standins, kit, tmp_path, mode):
        standin = standins(mode)
        with pytest.raises(BlenderRunError):
            finish(kit.textured_mesh(), tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        assert call["texture_is_file"] is True
        assert not os.path.exists(call["job"]["texture"]), "the temporary texture PNG was left behind"
        kit.check_temp_files_gone(call)

    def test_F1_textured_mesh_gives_the_same_two_files_and_nothing_else_is_listed(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "out"
        options = opts(standin, basename="painted")
        result = finish(kit.textured_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert set(result.files) == {BLEND_KEY, RENDER_KEY}, "the temporary texture is not one of the results"

    def test_F3_nothing_asked_with_a_textured_mesh_still_starts_no_job(self, standins, kit, tmp_path):
        standin = standins("ok")
        result = finish(kit.textured_mesh(), tmp_path / "out", opts(standin, save_blend=False, render=False))
        assert result.files == {}
        assert standin.jobs() == []
        assert [c["kind"] for c in standin.starts()] == ["version"]

    def test_F3_nothing_asked_means_no_job_run_and_no_files(self, standins, kit, tmp_path):
        standin = standins("ok")
        options = opts(standin, save_blend=False, render=False)
        result = finish(kit.tetra_mesh(), tmp_path / "out", options)
        assert isinstance(result, BlenderResult)
        assert result.files == {}
        assert standin.jobs() == [], "Blender must not be started for the job when nothing is asked for"
        assert [c["kind"] for c in standin.starts()] == ["version"], "the version check still happens"
        assert standin.versions()[0]["argv"] == ["--version"]
        assert result.version == "4.5.3"
        assert kit.same_path(result.blender_path, standin.path)
        assert isinstance(result.log_tail, str) and len(result.log_tail) <= 4000

    def test_F3_nothing_asked_and_no_readable_version_is_still_not_an_error(self, standins, kit, tmp_path):
        standin = standins("version_fail")
        result = finish(kit.tetra_mesh(), tmp_path / "out", opts(standin, save_blend=False, render=False))
        assert result.files == {}
        assert result.version is None
        assert standin.jobs() == []

    def test_F3_nothing_asked_and_a_program_that_cannot_start_is_still_not_an_error(self, kit, tmp_path):
        # The version check "failing" only makes the version unknown, and with
        # nothing asked for there is no job run that could fail.
        plain = tmp_path / "not_a_program"
        plain.write_text("this is a text file, not a program\n", encoding="utf-8")
        options = BlenderOptions(blender_path=plain, save_blend=False, render=False, timeout_s=30.0)
        result = finish(kit.tetra_mesh(), tmp_path / "out", options)
        assert result.files == {}
        assert result.version is None

    def test_F4_script_handed_to_blender_is_python_that_uses_bpy(self, standins, kit, tmp_path):
        standin = standins("ok")
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        source = Path(call["script_copy"]).read_text(encoding="utf-8")
        ast.parse(source)  # a script Blender could not even read would be a SyntaxError here
        assert "bpy" in source, "a script that sets up a Blender scene has to use Blender's bpy module"

    def test_version_first_line_that_looks_like_a_version(self, standins, kit, tmp_path):
        standin = standins("ok")
        result = finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert result.version == "4.5.3"

    def test_version_line_after_other_output(self, standins, kit, tmp_path):
        text = "Read prefs: userpref.blend\nsome start-up chatter\nBlender 4.2.1\n\tbuild date: 2024-08-19"
        standin = standins("ok", version_text=text)
        result = finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert result.version == "4.2.1"

    @pytest.mark.parametrize("text", ["Wibble 9.9.9", "hello world", "", "version unknown\nreally"])
    def test_version_unknown_when_output_is_something_else(self, standins, kit, tmp_path, text):
        standin = standins("ok", version_text=text)
        out_dir = tmp_path / "out"
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        assert result.version is None
        kit.check_result(result, standin.path, out_dir, options)

    def test_version_check_failing_is_not_an_error(self, standins, kit, tmp_path):
        standin = standins("version_fail")
        out_dir = tmp_path / "out"
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        assert result.version is None
        kit.check_result(result, standin.path, out_dir, options)
        assert len(standin.jobs()) == 1

    def test_log_tail_holds_the_end_of_the_output(self, standins, kit, tmp_path):
        standin = standins("ok")
        result = finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert standin.marker in result.log_tail
        assert len(result.log_tail) <= 4000

    def test_log_tail_is_at_most_4000_characters_of_a_long_output(self, standins, kit, tmp_path):
        standin = standins("chatty")
        out_dir = tmp_path / "out"
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert len(result.log_tail) <= 4000
        assert standin.marker in result.log_tail, "log_tail must be the LAST part of the output"
        assert standin.head_marker not in result.log_tail

    def test_out_dir_is_created_with_parents(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "a" / "b with space" / "c"
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        assert out_dir.is_dir()
        kit.check_result(result, standin.path, out_dir, options)

    def test_out_dir_may_already_exist(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "there"
        out_dir.mkdir()
        (out_dir / "keep.txt").write_text("mine")
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert (out_dir / "keep.txt").read_text() == "mine"

    @pytest.mark.parametrize("kind", ["str", "path", "pathlike"])
    def test_out_dir_accepts_str_path_and_pathlike(self, standins, kit, tmp_path, kind):
        standin = standins("ok")
        out_dir = tmp_path / f"out {kind}"
        given = {"str": str(out_dir), "path": out_dir, "pathlike": FsPath(out_dir)}[kind]
        options = opts(standin)
        result = finish(kit.tetra_mesh(), given, options)
        kit.check_result(result, standin.path, out_dir, options)

    def test_out_dir_with_unicode_and_spaces(self, standins, kit, tmp_path):
        standin = standins("ok")
        out_dir = tmp_path / "pi\u00e8ces de jeu" / "\u30c9\u30e9\u30b4\u30f3 \u043a\u043e\u043d\u044c"
        options = opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        kit.check_job(standin.jobs()[0], out_dir, options)

    def test_options_none_means_defaults_and_search(self, standins, kit, tmp_path, monkeypatch):
        standin = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
        out_dir = tmp_path / "out"
        result = finish(kit.tetra_mesh(), out_dir)
        kit.check_result(result, standin.path, out_dir, BlenderOptions())
        kit.check_job(standin.jobs()[0], out_dir, BlenderOptions())
        assert (out_dir / "piece.blend").is_file()
        assert (out_dir / "piece_render.png").is_file()

    def test_blender_path_none_uses_find_blender(self, standins, kit, tmp_path, monkeypatch):
        standin = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
        out_dir = tmp_path / "out"
        options = BlenderOptions(basename="found", timeout_s=60.0)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)

    def test_explicit_blender_path_wins_over_the_environment(self, standins, kit, tmp_path, monkeypatch):
        wanted = standins("ok")
        other = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(other.path))
        out_dir = tmp_path / "out"
        options = opts(wanted)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, wanted.path, out_dir, options)
        assert other.calls() == []

    def test_mesh_is_never_modified(self, standins, kit, tmp_path):
        mesh = kit.tetra_mesh()
        before = (mesh.vertices.copy(), mesh.faces.copy(), mesh.colors.copy())
        finish(mesh, tmp_path / "out", opts(standins("ok")))
        with pytest.raises(BlenderRunError):
            finish(mesh, tmp_path / "out2", opts(standins("exit3")))
        assert np.array_equal(mesh.vertices, before[0])
        assert np.array_equal(mesh.faces, before[1])
        assert np.array_equal(mesh.colors, before[2])

    def test_textured_mesh_is_never_modified(self, standins, kit, tmp_path):
        mesh = kit.textured_mesh()
        before = (mesh.vertices.copy(), mesh.faces.copy(), mesh.colors.copy(), mesh.corner_uvs.copy(), mesh.texture.copy())
        finish(mesh, tmp_path / "out", opts(standins("ok")))
        with pytest.raises(BlenderRunError):
            finish(mesh, tmp_path / "out2", opts(standins("no_output")))
        after = (mesh.vertices, mesh.faces, mesh.colors, mesh.corner_uvs, mesh.texture)
        for was, now in zip(before, after):
            assert np.array_equal(was, now)

    def test_textured_mesh_built_from_plain_lists_is_accepted(self, standins, kit, tmp_path):
        source = kit.textured_mesh()
        mesh = Mesh(
            vertices=source.vertices.tolist(), faces=source.faces.tolist(), colors=source.colors.tolist(),
            corner_uvs=source.corner_uvs.tolist(), texture=source.texture.tolist(),
        )
        standin = standins("ok")
        finish(mesh, tmp_path / "out", opts(standin))
        kit.check_mesh_file(standin.jobs()[0], mesh)

    def test_mesh_built_from_plain_lists_is_accepted(self, standins, kit, tmp_path):
        mesh = Mesh(
            vertices=[[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]],
            faces=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
            colors=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
        )
        standin = standins("ok")
        finish(mesh, tmp_path / "out", opts(standin))
        kit.check_mesh_file(standin.jobs()[0], mesh)


# ==========================================================================
# finish - errors
# ==========================================================================
class TestFinishInputErrors:
    @pytest.mark.parametrize(
        "bad_mesh",
        [None, {}, {"vertices": [[0, 0, 0]]}, "mesh", 42, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], object()],
        ids=["none", "empty-dict", "dict", "str", "int", "list", "object"],
    )
    def test_error_input_mesh_is_not_a_mesh(self, standins, tmp_path, bad_mesh):
        standin = standins("ok")
        with pytest.raises(BlenderInputError):
            finish(bad_mesh, tmp_path / "out", opts(standin))
        assert standin.jobs() == []

    @pytest.mark.parametrize("bad_dir", [None, 123, 4.5, ["out"], {"dir": "out"}, object()],
                             ids=["none", "int", "float", "list", "dict", "object"])
    def test_error_input_out_dir_is_not_a_str_or_path(self, standins, kit, bad_dir):
        standin = standins("ok")
        with pytest.raises(BlenderInputError):
            finish(kit.tetra_mesh(), bad_dir, opts(standin))
        assert standin.jobs() == []

    def test_error_input_out_dir_is_empty(self, standins, kit):
        standin = standins("ok")
        with pytest.raises(BlenderInputError):
            finish(kit.tetra_mesh(), "", opts(standin))
        assert standin.jobs() == []

    def test_error_input_out_dir_exists_as_a_file(self, standins, kit, tmp_path):
        standin = standins("ok")
        taken = tmp_path / "taken"
        taken.write_text("I am a file")
        for given in (taken, str(taken)):
            with pytest.raises(BlenderInputError):
                finish(kit.tetra_mesh(), given, opts(standin))
        assert taken.read_text() == "I am a file"
        assert standin.jobs() == []

    @pytest.mark.parametrize(
        "bad_options",
        [{}, {"basename": "piece"}, "fast", 5, ["render"], object()],
        ids=["empty-dict", "dict", "str", "int", "list", "object"],
    )
    def test_error_input_options_is_not_blender_options(self, standins, kit, tmp_path, monkeypatch, bad_options):
        standin = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
        with pytest.raises(BlenderInputError):
            finish(kit.tetra_mesh(), tmp_path / "out", bad_options)
        assert standin.jobs() == []

    def test_error_input_is_a_blender_error_and_a_sketch2piece_error(self, standins, tmp_path):
        with pytest.raises(Sketch2PieceError) as caught:
            finish(None, tmp_path / "out", opts(standins("ok")))
        assert isinstance(caught.value, BlenderError)


class TestFinishNotFound:
    def test_error_not_found_blender_path_does_not_exist(self, kit, tmp_path):
        options = BlenderOptions(blender_path=tmp_path / "nowhere" / "blender.exe")
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out", options)

    def test_error_not_found_blender_path_is_a_folder(self, kit, tmp_path):
        folder = tmp_path / "a_folder"
        folder.mkdir()
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out", BlenderOptions(blender_path=folder))

    def test_error_not_found_explicit_missing_even_when_another_blender_exists(
        self, standins, kit, tmp_path, monkeypatch
    ):
        other = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(other.path))
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out", BlenderOptions(blender_path=tmp_path / "missing.exe"))
        assert other.calls() == []

    @needs_empty_computer
    def test_error_not_found_nothing_on_this_computer(self, kit, tmp_path):
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out")
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out", BlenderOptions())

    def test_error_not_found_even_when_nothing_is_asked_for(self, kit, tmp_path):
        options = BlenderOptions(blender_path=tmp_path / "missing.exe", save_blend=False, render=False)
        with pytest.raises(BlenderNotFoundError):
            finish(kit.tetra_mesh(), tmp_path / "out", options)

    @needs_empty_computer
    def test_error_not_found_is_a_blender_error(self, kit, tmp_path):
        with pytest.raises(BlenderError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out")
        assert isinstance(caught.value, Sketch2PieceError)


@pytest.fixture(scope="module")
def timed_out(kit, tmp_path_factory):
    """One run against a stand-in that hangs, with a one-second time limit.
    Shared by the timeout tests so the waiting happens only once."""
    home = tmp_path_factory.mktemp("timeout_case")
    standin = kit.write_standin(home / "standin", "sleep", sleep_s=20.0, tag="timeout")
    options = BlenderOptions(blender_path=standin.path, timeout_s=1.0)
    error = result = None
    started = time.perf_counter()
    try:
        # (a textured mesh, so that the temporary texture's clean-up is covered too)
        result = finish(kit.textured_mesh(), home / "out", options)
    except BaseException as exc:  # noqa: BLE001 - the tests look at whatever came out
        error = exc
    elapsed = time.perf_counter() - started
    return SimpleNamespace(standin=standin, error=error, result=result, elapsed=elapsed)


class TestFinishRunErrors:
    def test_error_run_non_zero_exit_code(self, standins, kit, tmp_path):
        standin = standins("exit3")
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert len(standin.jobs()) == 1

    def test_error_run_message_includes_the_end_of_the_output(self, standins, kit, tmp_path):
        standin = standins("exit3")
        with pytest.raises(BlenderRunError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert standin.marker in str(caught.value)

    def test_error_run_non_zero_exit_code_even_if_the_files_were_written(self, standins, kit, tmp_path):
        standin = standins("exit3_with_outputs")
        with pytest.raises(BlenderRunError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert standin.marker in str(caught.value)

    def test_error_run_exit_zero_without_the_requested_files(self, standins, kit, tmp_path):
        standin = standins("no_output")
        with pytest.raises(BlenderRunError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert standin.marker in str(caught.value)

    def test_error_run_empty_output_file_does_not_count(self, standins, kit, tmp_path):
        standin = standins("empty_output")
        with pytest.raises(BlenderRunError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert standin.marker in str(caught.value)

    def test_error_run_one_of_two_requested_files_missing(self, standins, kit, tmp_path):
        standin = standins("only_blend")
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))

    def test_error_run_program_cannot_be_started(self, kit, tmp_path):
        plain = tmp_path / "not_a_program"
        plain.write_text("this is a text file, not a program\n", encoding="utf-8")
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", BlenderOptions(blender_path=plain, timeout_s=30.0))

    def test_error_run_timeout_raises_run_error(self, timed_out):
        assert isinstance(timed_out.error, BlenderRunError), (
            f"expected BlenderRunError, got result={timed_out.result!r} error={timed_out.error!r}"
        )

    def test_error_run_timeout_returns_soon_after_the_limit(self, timed_out):
        assert timed_out.elapsed < 8.0, (
            f"a 1 s time limit took {timed_out.elapsed:.1f} s - the call must not wait for the program to finish"
        )
        assert not timed_out.standin.overslept()

    def test_error_run_timeout_stops_the_program(self, timed_out, kit):
        jobs = timed_out.standin.jobs()
        assert len(jobs) == 1
        pid = jobs[0]["pid"]
        deadline = time.time() + 5.0
        while kit.pid_alive(pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not kit.pid_alive(pid), "the program was still running after the time limit"

    def test_error_run_timeout_message_includes_the_end_of_the_output(self, timed_out):
        assert isinstance(timed_out.error, BlenderRunError)
        assert timed_out.standin.marker in str(timed_out.error)

    def test_F2_temporary_files_are_removed_after_a_timeout(self, timed_out, kit):
        call = timed_out.standin.jobs()[0]
        kit.check_temp_files_gone(call)
        assert isinstance(call["job"].get("texture"), str), "the textured mesh's job named no texture file"
        assert not os.path.exists(call["job"]["texture"])

    def test_error_run_is_a_blender_error_and_a_sketch2piece_error(self, standins, kit, tmp_path):
        with pytest.raises(Sketch2PieceError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standins("exit3")))
        assert isinstance(caught.value, BlenderError)
