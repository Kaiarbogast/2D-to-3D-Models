"""Shared fixtures for the black-box tests of the ``blender`` module.

Blender is not needed (and never touched) by these tests.  The contract fixes
the way Blender is started precisely so that a *stand-in program* can take its
place; the ``standins`` fixture below writes such a program into pytest's
temporary folder:

* a small Python script that speaks the documented protocol
  (``--version``; ``--background ... --python <script> -- <job.json>``), and
* a launcher the operating system can start directly - a ``.cmd`` file on
  Windows, a ``#!`` script with the executable bit elsewhere.

Every time the stand-in is started it appends one line of JSON to a log file
(its arguments, the job it was given, where it found the temporary files) and
copies the temporary script, mesh file and texture picture into a "capture"
folder, so the tests can look at them after the module has cleaned up.

Its behaviour is switchable per generated stand-in (``mode``):

    ok                  write the requested outputs, exit 0
    exit3               print a marker, exit 3, write nothing
    exit3_with_outputs  write the outputs, print a marker, exit 3
    sleep               print a marker, then hang (far longer than any timeout)
    no_output           exit 0 without writing anything
    empty_output        create the outputs as EMPTY files, exit 0
    only_blend          write the .blend but not the render, exit 0
    chatty              print 10 000 lines, then behave like ``ok``
    version_fail        ``--version`` exits 1 with no version; jobs work

THE TEMPORARY DIRECTORY IS PRIVATE.  The module keeps its working files in
"the system's temporary directory" and (rule F6) clears old leftovers of its
own out of it.  No test may count or delete anything in the user's real
temporary folder, and tests running side by side must not disturb each other:
so every test of this folder runs with the temporary directory pointed at an
empty folder of its own (``blender_free_env.temp``; the variables TMPDIR, TEMP
and TMP and Python's ``tempfile.tempdir``), and so does everything the test
starts - the pretend Blender included.

Test files cannot import each other (pytest runs with
``--import-mode=importlib``), so everything shared is handed out as fixtures.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import contracts
from contracts.blender import BLEND_KEY, BLENDER_ENV_VAR, RENDER_KEY, STALE_TEMP_HOURS, TEMP_PREFIX, BlenderResult
from contracts.mesh import Mesh

DEFAULT_VERSION_TEXT = (
    "Blender 4.5.3\n"
    "\tbuild date: 2025-09-09\n"
    "\tbuild time: 01:36:42\n"
    "\tbuild commit date: 2025-09-08\n"
    "\tbuild hash: 67807e1800cc\n"
    "\tbuild branch: blender-v4.5-release\n"
    "\tbuild platform: Windows\n"
    "\tbuild type: release"
)

_STANDIN_SOURCE = r'''# Stand-in for the Blender program, written by the test-suite.
import json
import os
import shutil
import sys
import time

MODE = @MODE@
LOG = @LOG@
CAPTURE = @CAPTURE@
VERSION_TEXT = @VERSION_TEXT@
MARKER = @MARKER@
HEAD_MARKER = @HEAD_MARKER@
SLEEP_S = @SLEEP_S@
PNG = @PNG@
WATCH = @WATCH@
STOP = LOG + ".stop"


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def record(entry):
    entry["pid"] = os.getpid()
    entry["ppid"] = os.getppid()
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def wait(seconds):
    """Hang for ``seconds``.  Returns False - "leave at once" - when
    * the tests ask for it (a file ``STOP`` appears), or
    * on Windows, the launcher went away.  The launcher is a separate cmd.exe
      process: when that one is stopped, all of the stand-in stops, exactly as
      stopping blender.exe would."""
    end = time.time() + seconds
    handle = None
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        handle = kernel.OpenProcess(0x00100000, 0, os.getppid())
        if not handle:
            return False
    while True:
        left = end - time.time()
        if left <= 0:
            return True
        if os.path.exists(STOP):
            return False
        step = min(0.1, left)
        if handle is None:
            time.sleep(step)
        elif kernel.WaitForSingleObject(handle, int(step * 1000) + 1) == 0:
            return False


def write_outputs(job, empty=False, only=None):
    for key, payload in (("blend", b"BLENDER-v405 written by the stand-in\n"), ("render", PNG)):
        target = job.get(key)
        if target is None or (only is not None and key != only):
            continue
        with open(target, "wb") as handle:
            if not empty:
                handle.write(payload)


def main(argv):
    if "--version" in argv:
        record({"kind": "version", "argv": argv})
        if MODE == "version_fail":
            say("stand-in: no version today")
            return 1
        say(VERSION_TEXT)
        return 0

    entry = {"kind": "job", "argv": argv}
    try:
        job_path = argv[argv.index("--") + 1]
        script_path = argv[argv.index("--python") + 1]
    except (ValueError, IndexError):
        entry["kind"] = "other"
        record(entry)
        say("stand-in: unexpected arguments")
        return 9

    entry["job_path"] = job_path
    entry["script_path"] = script_path
    if WATCH is not None:
        # what lies in the watched folder at the moment Blender is started
        try:
            entry["watched"] = sorted(os.listdir(WATCH))
            entry["watched_folders"] = [n for n in entry["watched"] if os.path.isdir(os.path.join(WATCH, n))]
        except OSError as exc:
            entry["watch_error"] = repr(exc)
    entry["job_is_file"] = os.path.isfile(job_path)
    entry["script_is_file"] = os.path.isfile(script_path)
    stem = os.path.join(CAPTURE, "run_%d_%d" % (os.getpid(), time.time_ns() % 10**9))
    job = None
    try:
        with open(job_path, "rb") as handle:
            job = json.loads(handle.read().decode("utf-8"))
        entry["job"] = job
    except Exception as exc:
        entry["job_error"] = repr(exc)
    try:
        shutil.copyfile(script_path, stem + "_script.py")
        entry["script_copy"] = stem + "_script.py"
    except Exception as exc:
        entry["script_error"] = repr(exc)
    mesh_path = job.get("mesh") if isinstance(job, dict) else None
    if isinstance(mesh_path, str):
        entry["mesh_is_file"] = os.path.isfile(mesh_path)
        try:
            shutil.copyfile(mesh_path, stem + "_mesh.npz")
            entry["mesh_copy"] = stem + "_mesh.npz"
        except Exception as exc:
            entry["mesh_error"] = repr(exc)
    texture_path = job.get("texture") if isinstance(job, dict) else None
    if isinstance(texture_path, str):
        entry["texture_is_file"] = os.path.isfile(texture_path)
        try:
            shutil.copyfile(texture_path, stem + "_texture.png")
            entry["texture_copy"] = stem + "_texture.png"
        except Exception as exc:
            entry["texture_error"] = repr(exc)
    record(entry)

    if not isinstance(job, dict):
        say("stand-in: the job file is not a JSON object")
        return 8

    say(HEAD_MARKER)
    sys.stderr.write("stand-in: a note on the error stream\n")
    sys.stderr.flush()
    if MODE == "chatty":
        for start in range(0, 10000, 500):
            sys.stdout.write(
                "".join("chatter line %05d of ten thousand, nothing to see here\n" % i
                        for i in range(start, start + 500))
            )
        sys.stdout.flush()
    if MODE == "exit3":
        say(MARKER)
        return 3
    if MODE == "exit3_with_outputs":
        write_outputs(job)
        say(MARKER)
        return 3
    if MODE == "sleep":
        say(MARKER)
        # the start signal: everything is printed, from here on the program just hangs
        record({"kind": "sleeping", "at": time.time()})
        if not wait(SLEEP_S):
            os._exit(1)
        record({"kind": "overslept"})
        write_outputs(job)
        return 0
    if MODE == "no_output":
        say(MARKER)
        return 0
    if MODE == "empty_output":
        write_outputs(job, empty=True)
        say(MARKER)
        return 0
    if MODE == "only_blend":
        write_outputs(job, only="blend")
        say(MARKER)
        return 0
    write_outputs(job)
    say(MARKER)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''

MODES = (
    "ok",
    "exit3",
    "exit3_with_outputs",
    "sleep",
    "no_output",
    "empty_output",
    "only_blend",
    "chatty",
    "version_fail",
)


def _tiny_png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 60, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


class StandIn:
    """One generated stand-in program and the record of what it was asked."""

    def __init__(self, path: Path, log_path: Path, capture_dir: Path, marker: str, head_marker: str, mode: str):
        self.path = path
        """The file to hand to the module as "the Blender program"."""
        self.log_path = log_path
        self.capture_dir = capture_dir
        self.marker = marker
        """Printed as the LAST line of a job run's output."""
        self.head_marker = head_marker
        """Printed as the FIRST line of a job run's output."""
        self.mode = mode

    def calls(self) -> list[dict]:
        """Every start of the stand-in so far, oldest first."""
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def starts(self) -> list[dict]:
        """Like ``calls`` but without the stand-in's own book-keeping lines."""
        return [c for c in self.calls() if c["kind"] in ("version", "job", "other")]

    def jobs(self) -> list[dict]:
        return [c for c in self.calls() if c["kind"] == "job"]

    def versions(self) -> list[dict]:
        return [c for c in self.calls() if c["kind"] == "version"]

    def overslept(self) -> bool:
        return any(c["kind"] == "overslept" for c in self.calls())

    def sleeping(self) -> list[dict]:
        """The start signals of a hanging stand-in (mode ``sleep``): one entry,
        with the time ``at`` it was written, once the program has printed all
        it prints and has begun to hang."""
        return [c for c in self.calls() if c["kind"] == "sleeping"]

    def clear(self) -> None:
        if self.log_path.exists():
            self.log_path.unlink()

    def stop(self) -> None:
        """Ask every hanging run of this stand-in to leave at once (they look
        for this file ten times a second)."""
        Path(str(self.log_path) + ".stop").write_text("stop\n", encoding="utf-8")

    def gone(self, seconds: float = 15.0) -> bool:
        """Wait until no run of this stand-in (and no launcher of one) is
        running any more; True when that is so."""
        def nothing_runs() -> bool:
            return not any(pid_alive(c[key]) for c in self.jobs() for key in ("pid", "ppid") if key in c)

        return bool(wait_until(nothing_runs, seconds))


def write_standin(
    home: Path,
    mode: str = "ok",
    *,
    version_text: str = DEFAULT_VERSION_TEXT,
    sleep_s: float = 20.0,
    name: str = "blender",
    tag: str = "0",
    watch: Path | None = None,
) -> StandIn:
    if mode not in MODES:
        raise ValueError(f"unknown stand-in mode {mode!r}")
    home.mkdir(parents=True, exist_ok=True)
    capture = home / "capture"
    capture.mkdir(exist_ok=True)
    log_path = home / "calls.jsonl"
    marker = f"STANDIN-LAST-LINE-{tag}-7f3a9c"
    head_marker = f"STANDIN-FIRST-LINE-{tag}-b81e02"
    source = _STANDIN_SOURCE
    for key, value in (
        ("MODE", mode),
        ("LOG", str(log_path)),
        ("CAPTURE", str(capture)),
        ("VERSION_TEXT", version_text),
        ("MARKER", marker),
        ("HEAD_MARKER", head_marker),
        ("SLEEP_S", float(sleep_s)),
        ("PNG", _tiny_png()),
        ("WATCH", None if watch is None else str(watch)),
    ):
        source = source.replace(f"@{key}@", repr(value))
    if os.name == "nt":
        script = home / "standin_program.py"
        script.write_text(source, encoding="utf-8")
        # The real interpreter (not the virtual environment's redirector), so
        # that the stand-in is exactly: cmd.exe -> python.exe.
        python = getattr(sys, "_base_executable", None) or sys.executable
        launcher = home / f"{name}.cmd"
        launcher.write_text(f'@"{python}" -I -S "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = home / name
        launcher.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
        launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return StandIn(launcher, log_path, capture, marker, head_marker, mode)


def same_path(a, b) -> bool:
    """True when two paths name the same place (case and 8.3 names ignored)."""
    return os.path.normcase(os.path.realpath(os.fspath(a))) == os.path.normcase(os.path.realpath(os.fspath(b)))


def pid_alive(pid: int) -> bool:
    """True while a process with this id is still running."""
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, 0, int(pid))
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # still running
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_until(condition, seconds: float, step: float = 0.05):
    """Call ``condition`` until it returns something true or the time is up;
    returns its last answer."""
    deadline = time.time() + seconds
    answer = condition()
    while not answer and time.time() < deadline:
        time.sleep(step)
        answer = condition()
    return answer


# --------------------------------------------------------------------------
# the temporary directory (rules F2 and F6)
# --------------------------------------------------------------------------
TEMP_VARIABLES = ("TMPDIR", "TEMP", "TMP")


def _point_temp_at(patch, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in TEMP_VARIABLES:
        patch.setenv(name, str(folder))
    # Python remembers the temporary directory after first use; this is its
    # documented switch for "use this one from now on".
    patch.setattr(tempfile, "tempdir", str(folder))


@contextlib.contextmanager
def private_temp(folder: Path):
    """Inside the ``with``: "the system's temporary directory" is ``folder``,
    for this process and for every program it starts.  (For fixtures that
    outlive one test; an ordinary test already has ``blender_free_env.temp``.)"""
    with pytest.MonkeyPatch.context() as patch:
        _point_temp_at(patch, Path(folder))
        yield Path(folder)


def set_age(path: Path, hours: float, deep: bool = True) -> None:
    """Make a file or folder - and, unless ``deep`` is False, everything in
    it - look last changed ``hours`` hours ago (negative = in the future)."""
    stamp = time.time() - hours * 3600.0
    path = Path(path)
    if deep and path.is_dir():
        for root, folders, files in os.walk(path, topdown=False):
            for name in files + folders:
                os.utime(os.path.join(root, name), (stamp, stamp))
    os.utime(path, (stamp, stamp))


LEFTOVER_FILES = {
    "script.py": b"import bpy  # left behind by a job that was killed\n",
    "job.json": b'{"mesh": "mesh.npz", "texture": "texture.png", "name": "piece"}',
    "mesh.npz": b"PK\x03\x04 not really a mesh, only something to delete",
    os.path.join("more", "texture.png"): b"\x89PNG\r\n\x1a\n not really a picture",
}


def plant(temp: Path, name: str, age_hours: float | None = None, *, kind: str = "folder") -> Path:
    """Put something into the temporary directory: a ``folder`` that looks like
    what a killed job leaves behind (script, job, mesh, a sub-folder with a
    picture), or a plain ``file``.  ``age_hours`` says how long ago it was
    last changed; None = just now."""
    path = Path(temp) / name
    if kind == "file":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"a file, not a folder\n")
    else:
        for relative, content in LEFTOVER_FILES.items():
            target = path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    if age_hours is not None:
        set_age(path, age_hours)
    return path


def intact(path: Path, kind: str = "folder") -> bool:
    """True when something planted with ``plant`` is still there, whole."""
    path = Path(path)
    if kind == "file":
        return path.is_file() and path.read_bytes() == b"a file, not a folder\n"
    return path.is_dir() and all(
        (path / relative).is_file() and (path / relative).read_bytes() == content
        for relative, content in LEFTOVER_FILES.items()
    )


def temp_listing(temp: Path) -> list[str]:
    """The names lying directly in the temporary directory."""
    return sorted(entry.name for entry in Path(temp).iterdir())


def stamp_of(path: Path) -> int:
    """When something was last changed (to compare before and after)."""
    return os.stat(path).st_mtime_ns


def top_folder_in_temp(path, temp: Path) -> str | None:
    """The name of the folder directly inside ``temp`` under which ``path``
    lies; None when ``path`` is not inside a folder of ``temp``."""
    inside = os.path.normcase(os.path.realpath(os.fspath(path)))
    root = os.path.normcase(os.path.realpath(os.fspath(temp)))
    try:
        relative = os.path.relpath(inside, root)
    except ValueError:  # another drive
        return None
    parts = Path(relative).parts
    if len(parts) < 2 or parts[0] == os.pardir:
        return None
    return parts[0]


class Leftovers:
    """What a test puts into the temporary directory before a call, together
    with what rule F6 says must become of each thing: an old leftover of the
    module GOES, everything else stays exactly as it was."""

    def __init__(self, temp: Path):
        self.temp = Path(temp)
        self.items: list[SimpleNamespace] = []

    def add(self, name: str, age_hours: float | None = None, *, kind: str = "folder", goes: bool = False) -> Path:
        """Plant ``name`` (may be ``folder/name`` for something one level
        down).  ``goes`` = the rule says the next job run removes it."""
        path = plant(self.temp, name, age_hours, kind=kind)
        self.items.append(SimpleNamespace(
            name=name, top=Path(name).parts[0], path=path, kind=kind, goes=goes, stamp=stamp_of(path),
        ))
        return path

    def old(self, tag: str, age_hours: float = STALE_TEMP_HOURS + 1.0) -> Path:
        """An old leftover of the module: a folder named with the prefix,
        directly in the temporary directory, last changed long enough ago."""
        return self.add(TEMP_PREFIX + tag, age_hours, goes=True)

    def young(self, tag: str, age_hours: float | None = None) -> Path:
        """A folder of the module's that may belong to a job still running."""
        return self.add(TEMP_PREFIX + tag, age_hours)

    def by_the_rule(self, name: str, age_hours: float | None, kind: str = "folder") -> Path:
        """Plant something and let the rule's own wording say whether it goes:
        a FOLDER, DIRECTLY in the temporary directory, whose name STARTS WITH
        the prefix, last changed MORE THAN the limit ago."""
        goes = (
            kind == "folder"
            and len(Path(name).parts) == 1
            and name.startswith(TEMP_PREFIX)
            and age_hours is not None
            and age_hours > STALE_TEMP_HOURS
        )
        return self.add(name, age_hours, kind=kind, goes=goes)

    def names(self, *, goes: bool) -> list[str]:
        return sorted({item.top for item in self.items if item.goes is goes})

    def forget_the_removed(self) -> None:
        """After a job run was checked: the old leftovers are gone for good."""
        self.items = [item for item in self.items if not item.goes]

    def check_after_a_job(self) -> None:
        """After a call that started Blender for a job: the old leftovers are
        gone, everything else is untouched, and the call left nothing of its
        own behind."""
        self._check(removed=True)

    def check_nothing_removed(self) -> None:
        """After a call that did not start Blender for a job: everything is
        still there, untouched."""
        self._check(removed=False)

    def _check(self, removed: bool) -> None:
        for item in self.items:
            if item.goes and removed:
                assert not os.path.lexists(item.path), f"the old leftover {item.name!r} was not removed"
                continue
            assert intact(item.path, item.kind), f"{item.name!r} was removed or changed - it must not be touched"
            assert stamp_of(item.path) == item.stamp, (
                f"{item.name!r} was touched: its time of last change is different now"
            )
        expected = sorted({item.top for item in self.items if not (item.goes and removed)})
        found = temp_listing(self.temp)
        assert found == expected, (
            f"the temporary directory should now hold {expected}, it holds {found}"
        )

    def check_at_job_start(self, call: dict) -> None:
        """What the pretend Blender found in the temporary directory at the
        moment it was started for the job (it must have been told to look:
        ``write_standin(..., watch=temp)``): the old leftovers are ALREADY
        gone - they are removed first -, everything else is there, and any
        other folder is one of the module's own, named with the prefix."""
        assert "watch_error" not in call, call.get("watch_error")
        assert "watched" in call, "this stand-in was not told to watch the temporary directory"
        seen = set(call["watched"])
        planted = {item.top for item in self.items}
        for name in self.names(goes=True):
            assert name not in seen, (
                f"the old leftover {name!r} was still there when Blender was started - leftovers are removed FIRST"
            )
        for name in self.names(goes=False):
            assert name in seen, f"{name!r} was missing when Blender was started"
        for name in set(call["watched_folders"]) - planted:
            assert name.startswith(TEMP_PREFIX), (
                f"during the run the temporary directory held a folder {name!r} whose name does not start "
                f"with {TEMP_PREFIX!r}"
            )
        own = top_folder_in_temp(call["script_path"], self.temp)
        assert own is not None, (
            f"the job's script {call['script_path']!r} does not lie in a folder of the temporary directory"
        )
        assert own.startswith(TEMP_PREFIX) and own not in planted, (
            f"the job's own temporary folder is {own!r}: its name must start with {TEMP_PREFIX!r} "
            "(and it must be a new folder)"
        )


_FINISH_ELSEWHERE = """
import sys
from contracts.blender import BlenderOptions
from contracts.mesh import Mesh
from sketch2piece.blender import finish

mesh = Mesh(
    vertices=[[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]],
    faces=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    colors=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
)
finish(mesh, sys.argv[2], BlenderOptions(blender_path=sys.argv[1], timeout_s=float(sys.argv[3])))
"""


def start_finish_elsewhere(program: Path, out_dir: Path, log: Path, timeout_s: float = 600.0) -> subprocess.Popen:
    """Start ``finish`` in ANOTHER Python process (so that it can be killed
    outright).  The process is the real interpreter, not the virtual
    environment's redirector - killing the redirector would leave the
    interpreter running.  It inherits this process's environment, so it uses
    the same private temporary directory.  Its output goes to ``log``."""
    python = getattr(sys, "_base_executable", None) or sys.executable
    env = dict(os.environ)
    # everything this process can import, the other one can import too
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(contracts.__file__).resolve().parent.parent)] + [entry for entry in sys.path if entry]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with open(log, "wb") as handle:
        return subprocess.Popen(
            [python, "-B", "-c", _FINISH_ELSEWHERE, str(program), str(out_dir), str(timeout_s)],
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, env=env,
        )


def tetra_mesh() -> Mesh:
    """A four-cornered solid whose coordinates are all different, so a wrong
    axis change cannot go unnoticed."""
    return Mesh(
        vertices=[
            [1.5, 2.25, 3.75],
            [-4.0, 5.5, 6.25],
            [7.0, -8.5, 9.0],
            [10.25, 11.0, -12.5],
        ],
        faces=[[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]],
        colors=[[255, 0, 0], [0, 200, 10], [20, 30, 240], [250, 240, 7]],
    )


def textured_mesh(height: int = 20, width: int = 36) -> Mesh:
    """The same solid carrying a texture.  The picture is not square and no
    two rows or columns of it are alike, and the UV numbers are lopsided, so a
    picture that arrives turned, mirrored or re-coloured, or a ``v`` that was
    not flipped, cannot go unnoticed."""
    base = tetra_mesh()
    rows, cols = np.mgrid[0:height, 0:width]
    texture = np.stack(
        [(rows * 12 + 3) % 256, (cols * 7 + 5) % 256, (rows * 5 + cols * 3 + 11) % 256], axis=2
    ).astype(np.uint8)
    corner_uvs = [
        [[0.0, 0.0], [1.0, 0.125], [0.25, 1.0]],
        [[0.5, 0.75], [0.875, 0.0625], [0.125, 0.375]],
        [[0.3, 0.9], [0.7, 0.2], [0.05, 0.6]],
        [[1.0, 1.0], [0.0, 0.8], [0.6, 0.1]],
    ]
    return Mesh(vertices=base.vertices, faces=base.faces, colors=base.colors, corner_uvs=corner_uvs, texture=texture)


def flip_v(corner_uvs: np.ndarray) -> np.ndarray:
    """The documented UV change: file (u, v) = mesh (u, 1 - v)."""
    out = np.array(corner_uvs, dtype=np.float32)
    out[..., 1] = np.float32(1.0) - out[..., 1]
    return out


def _folder_of(path) -> str:
    return os.path.normcase(os.path.realpath(os.path.dirname(os.fspath(path))))


def to_blender_axes(vertices: np.ndarray) -> np.ndarray:
    """The documented axis change: file (x, y, z) = mesh (x, -z, y)."""
    v = np.asarray(vertices, dtype=np.float32)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)


def dummy_program(folder: Path) -> Path:
    """A file called like the Blender program (``blender.exe`` on Windows,
    an executable ``blender`` elsewhere).  It cannot really run - it is only
    there to be *found*."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ("blender.exe" if os.name == "nt" else "blender")
    target.write_bytes(b"not really a program\n")
    if os.name != "nt":
        target.chmod(0o755)
    return target


def expected_job_arguments(call: dict) -> list[str]:
    """The documented argument list of a job run (after the program path)."""
    return [
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        call["script_path"],
        "--",
        call["job_path"],
    ]


def check_result(result, program, out_dir, options) -> None:
    """F1 and the BlenderResult field promises, for a run that succeeded."""
    assert isinstance(result, BlenderResult)
    assert same_path(result.blender_path, program), "blender_path must be the program that was run"
    expected = {}
    if options.save_blend:
        expected[BLEND_KEY] = Path(out_dir) / f"{options.basename}.blend"
    if options.render:
        expected[RENDER_KEY] = Path(out_dir) / f"{options.basename}_render.png"
    assert set(result.files) == set(expected), "files must list exactly what was asked for"
    for key, want in expected.items():
        got = Path(result.files[key])
        assert got.is_absolute(), f"files[{key!r}] must be an absolute path"
        assert got.is_file() and got.stat().st_size > 0, f"files[{key!r}] must exist and not be empty"
        assert same_path(got, want), f"files[{key!r}] must be {want.name} inside out_dir"
    assert isinstance(result.log_tail, str)
    assert len(result.log_tail) <= 4000
    assert result.version is None or isinstance(result.version, str)


def check_job(call: dict, out_dir, options) -> None:
    """The documented content of ``<job.json>`` as the stand-in received it."""
    assert "job_error" not in call, f"the job file was not readable UTF-8 JSON: {call.get('job_error')}"
    job = call["job"]
    assert isinstance(job, dict)
    assert set(job) == {"mesh", "texture", "blend", "render", "render_size", "name"}
    assert isinstance(job["mesh"], str) and os.path.isabs(job["mesh"])
    assert job["mesh"].lower().endswith(".npz")
    # (whether "texture" must be a path or null depends on the mesh: see check_mesh_file)
    assert job["texture"] is None or (
        isinstance(job["texture"], str) and os.path.isabs(job["texture"]) and job["texture"].lower().endswith(".png")
    )
    if options.save_blend:
        assert isinstance(job["blend"], str) and os.path.isabs(job["blend"])
        assert same_path(job["blend"], Path(out_dir) / f"{options.basename}.blend")
    else:
        assert job["blend"] is None
    if options.render:
        assert isinstance(job["render"], str) and os.path.isabs(job["render"])
        assert same_path(job["render"], Path(out_dir) / f"{options.basename}_render.png")
    else:
        assert job["render"] is None
    assert isinstance(job["render_size"], int) and not isinstance(job["render_size"], bool)
    assert job["render_size"] == options.render_size
    assert job["name"] == options.basename


def check_mesh_file(call: dict, mesh: Mesh) -> None:
    """The documented content of the ``.npz`` file the stand-in was given."""
    assert call.get("mesh_is_file") is True, "the mesh file named in the job did not exist during the run"
    with np.load(call["mesh_copy"], allow_pickle=False) as data:
        assert {"vertices", "faces", "colors"} <= set(data.files)
        vertices, faces, colors = data["vertices"], data["faces"], data["colors"]
        uvs = data["corner_uvs"] if "corner_uvs" in data.files else None
    n, m = mesh.vertex_count, mesh.face_count
    assert vertices.dtype == np.float32 and vertices.shape == (n, 3)
    assert faces.dtype == np.int32 and faces.shape == (m, 3)
    assert colors.dtype == np.uint8 and colors.shape == (n, 3)
    assert np.array_equal(vertices, to_blender_axes(mesh.vertices)), "file (x, y, z) must be mesh (x, -z, y)"
    assert np.array_equal(faces, mesh.faces)
    assert np.array_equal(colors, mesh.colors)
    assert "texture" in call["job"], 'the job must always have a "texture" key'
    if mesh.has_texture:
        assert uvs is not None, "a textured mesh must travel with its corner_uvs"
        assert uvs.dtype == np.float32 and uvs.shape == (m, 3, 2)
        # (a whisker of tolerance: 1 - v may have been worked out in double precision)
        assert np.allclose(uvs, flip_v(mesh.corner_uvs), rtol=0.0, atol=1e-6), "file (u, v) must be mesh (u, 1 - v)"
        check_texture_file(call, mesh)
    else:
        assert uvs is None, "without a texture the mesh file must have no corner_uvs entry"
        assert call["job"]["texture"] is None, 'without a texture "texture" in the job must be null'


def check_texture_file(call: dict, mesh: Mesh) -> None:
    """The documented texture hand-over: a PNG in the temporary folder that
    decodes to exactly ``mesh.texture``."""
    job = call["job"]
    path = job["texture"]
    assert isinstance(path, str), 'for a textured mesh "texture" in the job must be the path of a PNG file'
    assert os.path.isabs(path) and path.lower().endswith(".png")
    assert call.get("texture_is_file") is True, "the texture file named in the job did not exist during the run"
    temporary_folders = {_folder_of(job["mesh"])}
    temporary_folders |= {_folder_of(call[key]) for key in ("script_path", "job_path") if os.path.isabs(call[key])}
    assert _folder_of(path) in temporary_folders, (
        "the texture PNG must be written into the same temporary folder as the other temporary files"
    )
    raw = Path(call["texture_copy"]).read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n"), "the texture file is not a PNG"
    with Image.open(io.BytesIO(raw)) as picture:
        assert picture.format == "PNG"
        decoded = np.asarray(picture.convert("RGB"))
    assert decoded.shape == mesh.texture.shape, (
        f"the texture arrived as {decoded.shape[1]} x {decoded.shape[0]}, "
        f"the mesh has {mesh.texture.shape[1]} x {mesh.texture.shape[0]}"
    )
    assert np.array_equal(decoded, mesh.texture), "the PNG must decode to exactly mesh.texture"


def check_temp_files_gone(call: dict) -> None:
    """F2: script, job, mesh (and texture picture) existed during the run and
    are gone after it."""
    assert call["script_is_file"] is True and call["job_is_file"] is True
    leftovers = [p for p in (call["script_path"], call["job_path"]) if os.path.exists(p)]
    job = call.get("job") if isinstance(call.get("job"), dict) else {}
    for key in ("mesh", "texture"):
        path = job.get(key)
        if isinstance(path, str) and os.path.exists(path):
            leftovers.append(path)
    assert leftovers == [], f"temporary files were left behind: {leftovers}"


@pytest.fixture(autouse=True)
def blender_free_env(monkeypatch, tmp_path_factory):
    """Every test starts on a computer "without Blender": the environment
    variable is unset and the search path and the usual install folders point
    at empty temporary folders.  Tests that want something to be found put it
    into the folders returned here.

    ``temp`` is the test's own, empty "system temporary directory" (see the
    top of this file): whatever the module keeps or clears away there, it
    never touches the user's real temporary folder."""
    root = tmp_path_factory.mktemp("no_blender_here")
    folders = SimpleNamespace(
        path_dir=root / "on_path",
        program_files=root / "Program Files",
        program_files_x86=root / "Program Files (x86)",
        local_app_data=root / "LocalAppData",
        home=root / "home",
        cwd=root / "current_folder",
        temp=root / "temp",
    )
    for folder in vars(folders).values():
        folder.mkdir()
    _point_temp_at(monkeypatch, folders.temp)
    # Anything a faulty module writes "here" lands in a temporary folder.
    monkeypatch.chdir(folders.cwd)
    monkeypatch.delenv(BLENDER_ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(folders.path_dir))
    monkeypatch.setenv("ProgramFiles", str(folders.program_files))
    monkeypatch.setenv("ProgramW6432", str(folders.program_files))
    monkeypatch.setenv("ProgramFiles(x86)", str(folders.program_files_x86))
    monkeypatch.setenv("LOCALAPPDATA", str(folders.local_app_data))
    monkeypatch.setenv("USERPROFILE", str(folders.home))
    monkeypatch.setenv("HOME", str(folders.home))
    if os.name == "nt":
        monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    return folders


@pytest.fixture
def standins(tmp_path):
    """Factory for stand-in Blender programs: ``standins("exit3")``."""
    counter = itertools.count(1)

    def make(mode: str = "ok", **kwargs) -> StandIn:
        n = next(counter)
        home = kwargs.pop("home", None) or tmp_path / f"standin_{n}_{mode}"
        return write_standin(Path(home), mode, tag=str(n), **kwargs)

    return make


@pytest.fixture(scope="session")
def kit():
    """Small helpers shared by the test files of this folder."""
    return SimpleNamespace(
        same_path=same_path,
        pid_alive=pid_alive,
        tetra_mesh=tetra_mesh,
        textured_mesh=textured_mesh,
        flip_v=flip_v,
        to_blender_axes=to_blender_axes,
        write_standin=write_standin,
        dummy_program=dummy_program,
        expected_job_arguments=expected_job_arguments,
        check_result=check_result,
        check_job=check_job,
        check_mesh_file=check_mesh_file,
        check_texture_file=check_texture_file,
        check_temp_files_gone=check_temp_files_gone,
        default_version_text=DEFAULT_VERSION_TEXT,
        modes=MODES,
        wait_until=wait_until,
        private_temp=private_temp,
        set_age=set_age,
        plant=plant,
        intact=intact,
        temp_listing=temp_listing,
        Leftovers=Leftovers,
        stamp_of=stamp_of,
        top_folder_in_temp=top_folder_in_temp,
        start_finish_elsewhere=start_finish_elsewhere,
        temp_prefix=TEMP_PREFIX,
        stale_hours=float(STALE_TEMP_HOURS),
    )
