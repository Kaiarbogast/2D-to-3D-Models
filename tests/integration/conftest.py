"""Fixtures for the end-to-end tests: the whole tool, driven through its
public command line only.

Nothing here knows how any module works inside.  The one precaution: every
test runs on a computer "without Blender" (the environment variable unset,
the search path and the usual install folders pointing at empty temporary
folders) and in an empty current folder, so no test can find or start a real
Blender, and nothing can be written into the project by accident.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contracts.blender import BLENDER_ENV_VAR


@pytest.fixture(autouse=True)
def blender_free_env(monkeypatch, tmp_path_factory):
    root = tmp_path_factory.mktemp("no_blender_here")
    folders = SimpleNamespace(
        path_dir=root / "on_path",
        program_files=root / "Program Files",
        program_files_x86=root / "Program Files (x86)",
        local_app_data=root / "LocalAppData",
        home=root / "home",
        cwd=root / "current_folder",
    )
    for folder in vars(folders).values():
        folder.mkdir()
    monkeypatch.chdir(folders.cwd)
    monkeypatch.delenv(BLENDER_ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(folders.path_dir))
    monkeypatch.setenv("ProgramFiles", str(folders.program_files))
    monkeypatch.setenv("ProgramW6432", str(folders.program_files))
    monkeypatch.setenv("ProgramFiles(x86)", str(folders.program_files_x86))
    monkeypatch.setenv("LOCALAPPDATA", str(folders.local_app_data))
    monkeypatch.setenv("USERPROFILE", str(folders.home))
    monkeypatch.setenv("HOME", str(folders.home))
    return folders
