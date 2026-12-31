"""Contract tests for the ``blender`` module (contracts/blender.py).

Black box: only ``find_blender`` and ``finish`` are used, and Blender itself
is replaced by the stand-in program from conftest.py.  Test names carry the
rule they check (F1-F4 and F6, the search order of ``find_blender``, the "HOW
BLENDER IS RUN" protocol - including how a texture travels - and the three
error types).

Every test runs with "the system's temporary directory" pointed at an empty
folder of its own (see conftest.py), so rule F6 - clearing away old leftovers
- can be tried out without ever touching the user's real temporary folder.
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
    STALE_TEMP_HOURS,
    TEMP_PREFIX,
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


TIME_LIMITS_S = (2.0, 5.0, 12.0, 30.0)
"""The time limits tried in turn (see ``timed_out``)."""
RETURN_ALLOWANCE_S = 7.0
"""How long after its time limit a call may take to come back."""


@pytest.fixture(scope="module")
def timed_out(kit, tmp_path_factory):
    """A run against a pretend Blender that hangs, with a short time limit.
    Shared by the time-limit tests so the waiting happens only once.

    What the tests check needs the pretend program to be up and hanging when
    the limit strikes - and on a busy computer merely starting a program can
    take seconds.  So the program gives a START SIGNAL (it notes the time at
    which it has printed everything and begins to hang), and the run is
    repeated with a longer limit until that signal lies safely before the
    moment the limit could first have struck.  Every run is kept
    (``attempts``): each of them must end in the documented error, in time.
    ``judged`` is the run whose start signal came in time (None if the
    computer was too busy even for the longest limit)."""
    home = tmp_path_factory.mktemp("timeout_case")
    attempts = []
    with kit.private_temp(home / "temp") as temp:
        for number, limit in enumerate(TIME_LIMITS_S):
            # (the program would hang far longer than any limit plus allowance)
            standin = kit.write_standin(home / f"standin_{number}", "sleep", sleep_s=90.0, tag=f"timeout{number}")
            options = BlenderOptions(blender_path=standin.path, timeout_s=limit)
            error = result = None
            called_at = time.time()
            started = time.perf_counter()
            try:
                # (a textured mesh, so that the temporary texture's clean-up is covered too)
                result = finish(kit.textured_mesh(), home / f"out_{number}", options)
            except BaseException as exc:  # noqa: BLE001 - the tests look at whatever came out
                error = exc
            elapsed = time.perf_counter() - started
            signals = standin.sleeping()
            # The limit cannot strike earlier than ``limit`` seconds after the call began.
            up_in_time = bool(signals) and signals[0]["at"] < called_at + limit - 0.25
            attempts.append(SimpleNamespace(
                standin=standin, limit=limit, error=error, result=result, elapsed=elapsed, up_in_time=up_in_time,
            ))
            if up_in_time or not isinstance(error, BlenderRunError):
                break
        left_in_temp = kit.temp_listing(temp)
    judged = attempts[-1] if attempts[-1].up_in_time else None
    yield SimpleNamespace(attempts=attempts, judged=judged, left_in_temp=left_in_temp)
    # leave no program running, whatever the module did: a pretend Blender
    # that is still hanging is asked to leave
    for attempt in attempts:
        attempt.standin.stop()


def the_judged_run(timed_out) -> SimpleNamespace:
    """The time-limit run in which the pretend Blender was up and hanging
    before the limit struck."""
    if timed_out.judged is None:
        last = timed_out.attempts[-1]
        if not isinstance(last.error, BlenderRunError):
            pytest.fail(f"a run past its time limit must end in BlenderRunError, got result={last.result!r} "
                        f"error={last.error!r}")
        pytest.fail(
            f"the pretend Blender did not get going within {TIME_LIMITS_S[-1]:.0f} seconds, in "
            f"{len(timed_out.attempts)} tries - this computer is too busy to judge what happens at the time limit"
        )
    return timed_out.judged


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
        for attempt in timed_out.attempts:
            assert isinstance(attempt.error, BlenderRunError), (
                f"time limit {attempt.limit} s: expected BlenderRunError, got result={attempt.result!r} "
                f"error={attempt.error!r}"
            )

    def test_error_run_timeout_returns_soon_after_the_limit(self, timed_out):
        for attempt in timed_out.attempts:
            assert attempt.elapsed < attempt.limit + RETURN_ALLOWANCE_S, (
                f"a {attempt.limit:.0f} s time limit took {attempt.elapsed:.1f} s - the call must not wait for "
                "the program to finish"
            )
            assert not attempt.standin.overslept(), "the program was left to run to its end"

    def test_error_run_timeout_stops_the_program(self, timed_out, kit):
        judged = the_judged_run(timed_out)
        jobs = judged.standin.jobs()
        assert len(jobs) == 1
        assert judged.standin.sleeping(), "(the program was up and hanging when the limit struck)"
        # ... and in every run: whatever was started is stopped
        for attempt in timed_out.attempts:
            for call in attempt.standin.jobs():
                assert kit.wait_until(lambda: not kit.pid_alive(call["pid"]), seconds=5.0), (
                    f"time limit {attempt.limit} s: the program was still running after the time limit"
                )

    def test_error_run_timeout_message_includes_the_end_of_the_output(self, timed_out):
        judged = the_judged_run(timed_out)
        assert isinstance(judged.error, BlenderRunError)
        assert judged.standin.marker in str(judged.error), (
            "the last line the program printed before it was stopped is not in the error message"
        )

    def test_F2_temporary_files_are_removed_after_a_timeout(self, timed_out, kit):
        judged = the_judged_run(timed_out)
        call = judged.standin.jobs()[0]
        kit.check_temp_files_gone(call)
        assert isinstance(call["job"].get("texture"), str), "the textured mesh's job named no texture file"
        assert not os.path.exists(call["job"]["texture"])
        # ... and in every run, whether or not the program got going in time
        for attempt in timed_out.attempts:
            for started in attempt.standin.jobs():
                named = [started["script_path"], started["job_path"]]
                if isinstance(started.get("job"), dict):
                    named += [started["job"].get(key) for key in ("mesh", "texture")]
                left = [path for path in named if isinstance(path, str) and os.path.exists(path)]
                assert left == [], f"time limit {attempt.limit} s: temporary files were left behind: {left}"

    def test_F2_no_temporary_folder_is_left_after_a_timeout(self, timed_out):
        assert all(isinstance(attempt.error, BlenderRunError) for attempt in timed_out.attempts)
        assert timed_out.left_in_temp == [], (
            f"after the time-limit runs the temporary directory still holds {timed_out.left_in_temp}"
        )

    def test_error_run_is_a_blender_error_and_a_sketch2piece_error(self, standins, kit, tmp_path):
        with pytest.raises(Sketch2PieceError) as caught:
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standins("exit3")))
        assert isinstance(caught.value, BlenderError)


# ==========================================================================
# finish - F6: no leftovers pile up
# ==========================================================================
STALE = float(STALE_TEMP_HOURS)
FIVE_MINUTES = 5.0 / 60.0

OLD_AGES = {
    "five minutes over the limit": STALE + FIVE_MINUTES,
    "an hour over the limit": STALE + 1.0,
    "a day": 26.0,
    "over a year": 24.0 * 400,
}
YOUNG_AGES = {
    "made just now": None,
    "five minutes": FIVE_MINUTES,
    "an hour": 1.0,
    "five minutes under the limit": STALE - FIVE_MINUTES,
    "dated an hour into the future": -1.0,
    "dated a week into the future": -24.0 * 7,
}


def unstartable(tmp_path: Path) -> Path:
    """A file that exists (so it is "found") but cannot be started."""
    plain = tmp_path / "not_a_program"
    plain.write_text("this is a text file, not a program\n", encoding="utf-8")
    return plain


class TestNoLeftoversPileUp:
    """Rule F6.  Every test here works in ``blender_free_env.temp`` - the
    test's own, empty stand-in for the system's temporary directory."""

    def test_F6_the_documented_constants(self):
        assert TEMP_PREFIX == "sketch2piece_blender_"
        assert STALE_TEMP_HOURS == 2

    def test_F6_the_test_really_has_a_temporary_directory_of_its_own(self, blender_free_env, tmp_path):
        # (guards the tests below: nothing they do may reach the user's real temporary folder)
        import tempfile

        temp = blender_free_env.temp
        assert Path(tempfile.gettempdir()).resolve() == temp.resolve()
        for variable in ("TMPDIR", "TEMP", "TMP"):
            assert Path(os.environ[variable]).resolve() == temp.resolve()
        assert temp.resolve().is_relative_to(tmp_path.parent.resolve()), "it lies inside pytest's own folder"
        assert list(temp.iterdir()) == []

    def test_F6_a_jobs_own_folder_is_named_with_the_prefix_and_lies_in_the_temporary_directory(
        self, standins, kit, tmp_path, blender_free_env
    ):
        """What F6 builds on: a job's private folder (F2) is one that a later
        call can find - directly in the temporary directory, named with
        TEMP_PREFIX."""
        temp = blender_free_env.temp
        standin = standins("ok", watch=temp)
        finish(kit.textured_mesh(), tmp_path / "out", opts(standin))
        call = standin.jobs()[0]
        for what, path in (("script", call["script_path"]), ("job file", call["job_path"]),
                           ("mesh file", call["job"]["mesh"]), ("texture picture", call["job"]["texture"])):
            top = kit.top_folder_in_temp(path, temp)
            assert top is not None, f"the temporary {what} {path!r} does not lie in a folder of the temporary directory"
            assert top.startswith(TEMP_PREFIX), (
                f"the temporary {what} lies in {top!r}: the folder's name must start with {TEMP_PREFIX!r}"
            )
        for name in call["watched_folders"]:
            assert name.startswith(TEMP_PREFIX), f"a folder {name!r} was made in the temporary directory"
        assert kit.temp_listing(temp) == [], "something was left in the temporary directory after the run"

    @pytest.mark.parametrize("mode", ["ok", "chatty", "version_fail", "exit3", "exit3_with_outputs", "no_output",
                                      "empty_output", "only_blend"])
    def test_F6_a_run_leaves_nothing_of_its_own_in_the_temporary_directory(
        self, standins, kit, tmp_path, blender_free_env, mode
    ):
        standin = standins(mode)
        try:
            finish(kit.textured_mesh(), tmp_path / "out", opts(standin))
        except BlenderRunError:
            pass
        assert len(standin.jobs()) == 1
        assert kit.temp_listing(blender_free_env.temp) == []

    def test_F6_a_program_that_cannot_be_started_leaves_nothing_in_the_temporary_directory(
        self, kit, tmp_path, blender_free_env
    ):
        with pytest.raises(BlenderRunError):
            finish(kit.textured_mesh(), tmp_path / "out", BlenderOptions(blender_path=unstartable(tmp_path), timeout_s=30.0))
        assert kit.temp_listing(blender_free_env.temp) == []

    @pytest.mark.parametrize("age", list(OLD_AGES.values()), ids=list(OLD_AGES))
    def test_F6_an_old_leftover_is_removed_before_blender_is_started(
        self, standins, kit, tmp_path, blender_free_env, age
    ):
        temp = blender_free_env.temp
        leftovers = kit.Leftovers(temp)
        gone = leftovers.old("killed_job_1", age)
        standin = standins("ok", watch=temp)
        out_dir, options = tmp_path / "out", opts(standin)
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert not gone.exists()
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()

    @pytest.mark.parametrize("age", list(YOUNG_AGES.values()), ids=list(YOUNG_AGES))
    def test_F6_a_younger_folder_is_not_touched(self, standins, kit, tmp_path, blender_free_env, age):
        temp = blender_free_env.temp
        leftovers = kit.Leftovers(temp)
        kept = leftovers.young("maybe_still_running", age)
        standin = standins("ok", watch=temp)
        finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        assert kit.intact(kept), "a folder younger than the limit may belong to a job that is still running"
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()

    def test_F6_only_old_folders_named_with_the_prefix_directly_in_the_temporary_directory_are_removed(
        self, standins, kit, tmp_path, blender_free_env
    ):
        temp = blender_free_env.temp
        leftovers = kit.Leftovers(temp)
        # old leftovers of the module, under every kind of name that starts with the prefix
        for tag in ("a1b2c3d4", "", "x", "with space [x] (1)", "dots.in.the.name", "übrig_剣", "UPPER", "z" * 60):
            leftovers.old(tag, 30.0)
        # young folders of the module
        leftovers.young("still_running")
        leftovers.young("an_hour_old", 1.0)
        # old folders with other names - the prefix cut short, changed, or not at the START
        for name in (TEMP_PREFIX[:-1], TEMP_PREFIX[:-1] + "-tail", "sketch2piece", "sketch2piece_other_tool_7",
                     "x" + TEMP_PREFIX + "1", "old_" + TEMP_PREFIX, "blender_", "pytest-of-somebody", "Photos 2019"):
            leftovers.add(name, 30.0)
        # old FILES, one of them named with the prefix
        leftovers.add(TEMP_PREFIX + "a_file", 30.0, kind="file")
        leftovers.add(TEMP_PREFIX + "notes.txt", 30.0, kind="file")
        leftovers.add("report.txt", 30.0, kind="file")
        # an old folder named with the prefix that is NOT directly in the temporary directory
        leftovers.add("someone_elses/" + TEMP_PREFIX + "deeper", 30.0)
        kit.set_age(temp / "someone_elses", 30.0, deep=False)
        # ... and one inside a young folder of the module's own
        leftovers.add(TEMP_PREFIX + "running_job/" + TEMP_PREFIX + "inner", 30.0)

        standin = standins("ok", watch=temp)
        out_dir, options = tmp_path / "out", opts(standin)
        result = finish(kit.textured_mesh(), out_dir, options)

        kit.check_result(result, standin.path, out_dir, options)
        assert len(leftovers.names(goes=True)) == 8
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()

    @pytest.mark.parametrize("mode", ["exit3", "no_output", "empty_output"])
    def test_F6_leftovers_are_removed_even_when_the_run_then_fails(
        self, standins, kit, tmp_path, blender_free_env, mode
    ):
        temp = blender_free_env.temp
        leftovers = kit.Leftovers(temp)
        leftovers.old("killed_job_1")
        leftovers.old("killed_job_2", 300.0)
        leftovers.young("still_running")
        leftovers.add("unrelated", 30.0)
        standin = standins(mode, watch=temp)
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", opts(standin))
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()

    def test_F6_leftovers_are_removed_even_when_the_program_then_cannot_be_started(
        self, kit, tmp_path, blender_free_env
    ):
        """The call was about to start Blender - that the start then fails
        changes nothing about what was cleared away first."""
        leftovers = kit.Leftovers(blender_free_env.temp)
        leftovers.old("killed_job_1")
        leftovers.young("still_running")
        leftovers.add("unrelated", 30.0)
        with pytest.raises(BlenderRunError):
            finish(kit.tetra_mesh(), tmp_path / "out", BlenderOptions(blender_path=unstartable(tmp_path), timeout_s=30.0))
        leftovers.check_after_a_job()

    @pytest.mark.parametrize("program", ["ok", "version_fail", "cannot be started"])
    def test_F6_a_call_that_starts_no_job_removes_nothing(self, standins, kit, tmp_path, blender_free_env, program):
        """F3: nothing is asked for, so Blender is not started for a job -
        and such a call removes nothing, however old."""
        leftovers = kit.Leftovers(blender_free_env.temp)
        leftovers.old("killed_job_1")
        leftovers.old("killed_job_2", 24.0 * 400)
        leftovers.young("still_running")
        leftovers.add("unrelated", 30.0)
        leftovers.add(TEMP_PREFIX + "a_file", 30.0, kind="file")
        path = unstartable(tmp_path) if program == "cannot be started" else standins(program).path
        options = BlenderOptions(blender_path=path, save_blend=False, render=False, timeout_s=30.0)
        result = finish(kit.textured_mesh(), tmp_path / "out", options)
        assert result.files == {}
        leftovers.check_nothing_removed()

    @pytest.mark.parametrize("refused", ["not a mesh", "out_dir is a file", "out_dir is empty", "not options",
                                         "blender not found"])
    def test_F6_a_refused_call_removes_nothing(self, standins, kit, tmp_path, blender_free_env, monkeypatch, refused):
        """A call that is refused - wrong input, or no Blender to be found -
        does not start Blender, and "a call that does not start Blender
        removes nothing"."""
        leftovers = kit.Leftovers(blender_free_env.temp)
        leftovers.old("killed_job_1")
        leftovers.old("killed_job_2", 24.0 * 400)
        leftovers.young("still_running")
        leftovers.add("unrelated", 30.0)
        standin = standins("ok")
        monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
        mesh, out_dir, options, expected = kit.tetra_mesh(), tmp_path / "out", opts(standin), BlenderInputError
        if refused == "not a mesh":
            mesh = {"vertices": [[0, 0, 0]]}
        elif refused == "out_dir is a file":
            out_dir = tmp_path / "taken"
            out_dir.write_text("I am a file")
        elif refused == "out_dir is empty":
            out_dir = ""
        elif refused == "not options":
            options = {"basename": "piece"}
        else:
            options, expected = BlenderOptions(blender_path=tmp_path / "missing" / "blender.exe"), BlenderNotFoundError
        with pytest.raises(expected):
            finish(mesh, out_dir, options)
        assert standin.jobs() == []
        leftovers.check_nothing_removed()

    def test_F6_looking_for_blender_removes_nothing(self, standins, kit, blender_free_env, monkeypatch):
        leftovers = kit.Leftovers(blender_free_env.temp)
        leftovers.old("killed_job_1")
        leftovers.young("still_running")
        standin = standins("ok")
        assert kit.same_path(find_blender(standin.path), standin.path)
        monkeypatch.setenv(BLENDER_ENV_VAR, str(standin.path))
        assert kit.same_path(find_blender(), standin.path)
        assert find_blender(blender_free_env.temp / "nothing") is None
        leftovers.check_nothing_removed()

    def test_F6_a_folder_is_cleared_once_it_has_become_old(self, standins, kit, tmp_path, blender_free_env):
        temp = blender_free_env.temp
        standin = standins("ok", watch=temp)
        folder = kit.plant(temp, TEMP_PREFIX + "killed_a_moment_ago")
        finish(kit.tetra_mesh(), tmp_path / "out 1", opts(standin))
        assert kit.intact(folder), "a folder made a moment ago must be left alone"
        kit.set_age(folder, STALE - FIVE_MINUTES)
        finish(kit.tetra_mesh(), tmp_path / "out 2", opts(standin))
        assert kit.intact(folder), "a folder not yet over the limit must be left alone"
        kit.set_age(folder, STALE + FIVE_MINUTES)
        finish(kit.tetra_mesh(), tmp_path / "out 3", opts(standin))
        assert not folder.exists(), "a folder over the limit is a leftover and must be removed"
        assert kit.temp_listing(temp) == []
        assert [folder.name in call["watched"] for call in standin.jobs()] == [True, True, False]

    def test_F6_a_leftover_that_cannot_be_removed_is_no_error_and_no_word_in_the_result(
        self, standins, kit, tmp_path, blender_free_env
    ):
        """One old leftover is held fast (on Windows: a file in it is kept
        open by somebody).  The call still succeeds, says nothing about it,
        leaves it where it is - and still clears the other leftovers."""
        if not WINDOWS and os.geteuid() == 0:
            pytest.skip("the administrator can remove anything")
        temp = blender_free_env.temp
        standin = standins("ok", watch=temp)
        options = opts(standin)
        control = finish(kit.tetra_mesh(), tmp_path / "control", options)
        standin.clear()

        leftovers = kit.Leftovers(temp)
        for tag in ("a_first", "b_second", "y_last_but_one", "z_last"):
            leftovers.old(tag)
        leftovers.young("still_running")
        leftovers.add("unrelated", 30.0)
        stuck = kit.plant(temp, TEMP_PREFIX + "m_stuck", STALE + 1.0)
        held_file = stuck / "more" / "texture.png"
        out_dir = tmp_path / "out"
        if WINDOWS:
            holder = open(held_file, "rb")  # an open file cannot be deleted on Windows
        else:
            os.chmod(stuck / "more", 0o500)  # nothing can be deleted out of a read-only folder
        try:
            result = finish(kit.tetra_mesh(), out_dir, options)  # must not raise
            call = standin.jobs()[0]
            if WINDOWS:
                assert stuck.is_dir() and held_file.is_file(), "what cannot be removed is left where it is"
                assert held_file.read_bytes() == holder.read()
        finally:
            if WINDOWS:
                holder.close()
            else:
                os.chmod(stuck / "more", 0o700)

        # no error, and a result like any other
        kit.check_result(result, standin.path, out_dir, options)
        assert result.version == control.version
        assert sorted(result.log_tail.splitlines()) == sorted(control.log_tail.splitlines()), (
            "the leftover that could not be removed must not add a word to the result"
        )
        assert stuck.name not in result.log_tail and "m_stuck" not in repr(result)
        # the other leftovers were cleared all the same, before Blender was started
        for name in leftovers.names(goes=True):
            assert name not in call["watched"], f"{name!r} was not removed (one leftover could not be - the others can)"
            assert not (temp / name).exists()
        for item in leftovers.items:
            if not item.goes:
                assert kit.intact(item.path, item.kind)
        expected = set(leftovers.names(goes=False)) | ({stuck.name} if WINDOWS or stuck.exists() else set())
        assert set(kit.temp_listing(temp)) == expected

    def test_F6_full_circle_a_job_killed_outright_leaves_a_folder_that_a_later_call_clears(
        self, standins, kit, tmp_path, blender_free_env
    ):
        """The story the rule is there for.  A job runs in another Python
        process; that process is killed outright, so it cannot tidy up.  What
        it leaves in the temporary directory must be something a later call
        recognises - a folder named with TEMP_PREFIX, directly in the
        temporary directory -, a later call leaves it alone while it is young
        and removes it once it is old."""
        temp = blender_free_env.temp
        hanging = standins("sleep", sleep_s=180.0, watch=temp)
        log = tmp_path / "other_process.txt"
        other = kit.start_finish_elsewhere(hanging.path, tmp_path / "out killed", log, timeout_s=900.0)
        try:
            kit.wait_until(lambda: hanging.sleeping() or other.poll() is not None, seconds=150.0)
            assert hanging.sleeping() and other.poll() is None, (
                "the job in the other process did not get going:\n" + log.read_text(encoding="utf-8", errors="replace")[-3000:]
            )
            call = hanging.jobs()[0]
            own = kit.top_folder_in_temp(call["script_path"], temp)
            during = kit.temp_listing(temp)
            other.kill()  # outright: no chance to tidy up
            other.wait(timeout=30)
        finally:
            if other.poll() is None:
                other.kill()
                other.wait(timeout=30)
            hanging.stop()  # the pretend Blender is asked to leave ...
            assert hanging.gone(30.0), "the pretend Blender is still running"  # ... and has left

        assert own is not None and own.startswith(TEMP_PREFIX), (
            f"the running job kept its files in {call['script_path']!r} - not in a folder of the temporary "
            f"directory named with {TEMP_PREFIX!r}, so nothing could ever find it again"
        )
        assert own in during
        left = kit.temp_listing(temp)
        for name in left:
            assert (temp / name).is_dir() and name.startswith(TEMP_PREFIX), (
                f"the killed job left {name!r} in the temporary directory - something rule F6 never clears"
            )
        if not left:
            return  # (a module that manages to leave nothing even then has nothing to clear)

        standin = standins("ok", watch=temp)
        files_before = sorted(str(p.relative_to(temp)) for p in temp.rglob("*"))
        finish(kit.tetra_mesh(), tmp_path / "out later 1", opts(standin))
        assert sorted(str(p.relative_to(temp)) for p in temp.rglob("*")) == files_before, (
            "a leftover only moments old was touched - it could be a job that is still running"
        )
        for name in left:
            kit.set_age(temp / name, STALE + 0.25)
        finish(kit.tetra_mesh(), tmp_path / "out later 2", opts(standin))
        assert kit.temp_listing(temp) == [], "the killed job's leftover was not removed once it was old"
        assert all(name not in standin.jobs()[1]["watched"] for name in left)
