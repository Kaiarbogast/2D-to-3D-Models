"""Handing a finished model to Blender and checking what came back.

This is "our side" of the hand-off.  It checks the inputs, finds Blender,
writes the job into a private temporary folder, runs Blender in the
background with a time limit, makes sure the files that were asked for really
appeared, and always cleans the temporary folder up again.

What Blender is told to do lives in ``_blender_job.py``, which Blender runs
itself.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
import time
import zlib
from pathlib import Path
from typing import Union

import numpy as np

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
from contracts.mesh import Mesh

from ._locate import find_blender
from ._runner import RunOutcome, run_program
from ._tidy import remove_leftovers

__all__ = ["finish"]

_LOG_TAIL_CHARS = 4000
_VERSION_TIMEOUT_S = 30.0
_VERSION_LINE = re.compile(r"^\s*Blender\s+(\d+(?:\.\d+)+)")

_SCRIPT_SOURCE = "_blender_job.py"
_SCRIPT_NAME = "sketch2piece_blender_job.py"
_MESH_NAME = "mesh.npz"
_TEXTURE_NAME = "texture.png"
_JOB_NAME = "job.json"
_PNG_CHUNK = 64 * 1024
"""The PNG's picture data is written in pieces of this many bytes."""


def finish(
    mesh: Mesh,
    out_dir: Union[str, os.PathLike],
    options: BlenderOptions | None = None,
) -> BlenderResult:
    """Run Blender in the background on the model: a ``.blend`` and a render.

    Inputs
        mesh     the model (a ``contracts.mesh.Mesh``); it is never modified
        out_dir  folder to write into, as a str or path-like; created (with
                 parents) if missing
        options  a ``BlenderOptions``, or None for the defaults

    Output
        A ``BlenderResult``: the program that was run (absolute path), its
        version ('4.5.3', or None if ``blender --version`` did not say), the
        files that were asked for (``'blend'`` -> ``<basename>.blend``,
        ``'render'`` -> ``<basename>_render.png``, absolute paths, each
        existing and not empty) and the last part (at most 4000 characters)
        of what Blender printed.

        * Blender is started as ``[blender, "--background",
          "--factory-startup", "--python-exit-code", "1", "--python",
          <script.py>, "--", <job.json>]`` - a list, never through a command
          shell, with a time limit of ``options.timeout_s`` seconds.
        * The script, the job file and the model file live in a private
          temporary folder that is removed afterwards, whether or not the run
          succeeded.
        * When the mesh carries a texture (``mesh.has_texture``) the same
          folder also gets the picture as a PNG that decodes to exactly
          ``mesh.texture``; the job's ``"texture"`` entry is its path and the
          model file also holds ``corner_uvs`` (with ``v`` counted up from
          the bottom, as Blender wants it).  Blender packs the picture into
          the ``.blend`` and is then told to remember it under the bare name
          ``//<basename>_texture.png``, so that the ``.blend`` does not carry
          the temporary folder's path.  Without a texture ``"texture"`` is
          null and the colours per point are used instead.
        * Before Blender is started, leftovers of killed jobs are cleared
          away: folders directly inside the system's temporary directory
          whose names start with ``TEMP_PREFIX`` and that were last changed
          more than ``STALE_TEMP_HOURS`` hours ago (no job may run that
          long).  Nothing else there is touched - no younger folder, no other
          name, no file, no link - and a leftover that cannot be removed is
          left without an error and without a word in the result.  A call
          that fails on its inputs, finds no Blender, or asks for nothing
          removes nothing.
        * Files from an earlier run with the same names are removed before
          Blender starts, so an old file is never mistaken for a new one.
          Nothing else in the folder is touched.
        * With both ``save_blend`` and ``render`` False, Blender is not
          started for a job at all: ``files`` is empty, only the version is
          read, and ``log_tail`` is what the version check printed.

    Errors
        BlenderInputError     mesh is not a (valid) Mesh; out_dir is not a str
                              or path-like, is empty, exists but is not a
                              folder, or cannot be created; options is neither
                              None nor a (valid) BlenderOptions.
        BlenderNotFoundError  ``options.blender_path`` is given but is not an
                              existing file, or it is None and
                              ``find_blender()`` finds nothing.
        BlenderRunError       Blender exits with a non-zero code, runs longer
                              than ``timeout_s`` (it is then stopped, together
                              with anything it started), cannot be started, or
                              finishes without producing a requested file.
                              The message ends with the last part of Blender's
                              own output; the exception also carries it as
                              ``log_tail``.
        Nothing else escapes: an unforeseen problem is reported as a
        BlenderRunError too.

    Empty / None / malformed input
        ``options=None`` means the defaults.  None, numbers, text and other
        wrong types for ``mesh``, None / bytes / numbers / '' for ``out_dir``
        and any non-options object for ``options`` raise BlenderInputError
        before anything is written or started.  Inputs are checked first,
        then Blender is looked for, and only then is the folder created.
    """
    try:
        return _finish(mesh, out_dir, options)
    except BlenderError:
        raise
    except Exception as error:  # the contract: nothing else may escape
        raise BlenderRunError(
            f"Something unexpected went wrong while handing the model to Blender "
            f"({type(error).__name__}: {error})."
        ) from error


# --------------------------------------------------------------------------
# the steps
# --------------------------------------------------------------------------


def _finish(mesh: object, out_dir: object, options: object) -> BlenderResult:
    model = _checked_mesh(mesh)
    folder = _checked_folder(out_dir)
    opts = _checked_options(options)

    program = _locate_blender(opts)
    _make_folder(folder)

    targets: dict[str, str] = {}
    if opts.save_blend:
        targets[BLEND_KEY] = os.path.join(folder, opts.basename + ".blend")
    if opts.render:
        targets[RENDER_KEY] = os.path.join(folder, opts.basename + "_render.png")

    if targets:
        # Blender is about to be started for a job: first clear away what
        # killed jobs left behind (rule F6).  Not done when nothing was asked
        # for, nor when the call fails before this point.
        _remove_old_leftovers()

    version, version_output = _read_version(program, min(_VERSION_TIMEOUT_S, opts.timeout_s))

    if not targets:
        return BlenderResult(
            blender_path=Path(program),
            version=version,
            files={},
            log_tail=version_output[-_LOG_TAIL_CHARS:],
        )

    leftovers = _remove_stale(targets)
    outcome = _run_job(program, model, targets, opts)
    tail = outcome.output[-_LOG_TAIL_CHARS:]

    if outcome.timed_out:
        raise _run_error(
            f"Blender took longer than the allowed {opts.timeout_s:g} seconds and was stopped.", tail
        )
    if outcome.returncode != 0:
        raise _run_error(f"Blender stopped with an error (exit code {outcome.returncode}).", tail)

    missing = [path for path in targets.values() if not _is_fresh_file(path, leftovers)]
    if missing:
        names = ", ".join(os.path.basename(path) for path in missing)
        raise _run_error(f"Blender finished without an error but did not produce: {names}.", tail)

    return BlenderResult(
        blender_path=Path(program),
        version=version,
        files={key: Path(path) for key, path in targets.items()},
        log_tail=tail,
    )


def _checked_mesh(mesh: object) -> Mesh:
    """The mesh, re-checked against the contract's own rules."""
    if not isinstance(mesh, Mesh):
        raise BlenderInputError(f"The model must be a Mesh, not {type(mesh).__name__}.")
    try:
        # Re-validating costs a copy and catches a Mesh whose arrays were
        # tampered with after it was built.
        return Mesh(
            vertices=mesh.vertices,
            faces=mesh.faces,
            colors=mesh.colors,
            corner_uvs=mesh.corner_uvs,
            texture=mesh.texture,
        )
    except Exception as error:
        raise BlenderInputError(f"The model is not a valid Mesh: {error}") from None


def _checked_folder(out_dir: object) -> str:
    """The output folder as an absolute path (not created yet)."""
    if not isinstance(out_dir, (str, os.PathLike)):
        raise BlenderInputError(
            f"The output folder must be text or a path, not {type(out_dir).__name__}."
        )
    try:
        text = os.fspath(out_dir)
        if isinstance(text, bytes):
            text = os.fsdecode(text)
    except Exception as error:
        raise BlenderInputError(f"The output folder cannot be read as a path ({error}).") from None
    if not isinstance(text, str) or not text.strip():
        raise BlenderInputError("The output folder is empty - give the name of a folder.")
    if "\x00" in text:
        raise BlenderInputError("The output folder name contains a character that file names cannot have.")
    try:
        folder = os.path.abspath(text)
    except (OSError, ValueError) as error:
        raise BlenderInputError(f"The output folder is not a usable path ({error}).") from None
    if not os.path.isdir(folder) and os.path.lexists(folder):
        raise BlenderInputError(f"The output folder '{folder}' already exists but is a file, not a folder.")
    return folder


def _checked_options(options: object) -> BlenderOptions:
    if options is None:
        return BlenderOptions()
    if not isinstance(options, BlenderOptions):
        raise BlenderInputError(
            f"The options must be a BlenderOptions (or None for the defaults), not {type(options).__name__}."
        )
    try:
        # Re-validated field by field, so a basename that slipped past the
        # checks can never point outside the output folder.
        return BlenderOptions(**{name: getattr(options, name) for name in BlenderOptions.model_fields})
    except Exception as error:
        raise BlenderInputError(f"The Blender options are not valid: {error}") from None


def _locate_blender(opts: BlenderOptions) -> str:
    """The Blender program to run, as an absolute path."""
    if opts.blender_path is not None:
        found = find_blender(opts.blender_path)
        if found is None:
            raise BlenderNotFoundError(
                f"There is no Blender program at '{opts.blender_path}' (it must be the full path of the program file)."
            )
        return str(found)
    found = find_blender()
    if found is None:
        raise BlenderNotFoundError(
            "Blender was not found on this computer. It is free from blender.org (no account needed). "
            f"If it is installed in an unusual place, give its full path, or put it in the "
            f"environment variable {BLENDER_ENV_VAR}."
        )
    return str(found)


def _make_folder(folder: str) -> None:
    try:
        os.makedirs(folder, exist_ok=True)
    except (OSError, ValueError) as error:
        raise BlenderInputError(f"The output folder '{folder}' could not be created ({error}).") from None
    if not os.path.isdir(folder):
        raise BlenderInputError(f"The output folder '{folder}' could not be created.")


def _remove_old_leftovers() -> None:
    """Rule F6: remove this module's private folders that a killed job left in
    the system's temporary directory more than STALE_TEMP_HOURS hours ago.

    No job may run that long, so such a folder belongs to nobody.  Never
    raises and never says anything: a leftover that cannot be removed simply
    stays for a later call to try again.
    """
    try:
        remove_leftovers(tempfile.gettempdir(), TEMP_PREFIX, float(STALE_TEMP_HOURS) * 3600.0)
    except Exception:
        pass


def _read_version(program: str, timeout_s: float) -> tuple[str | None, str]:
    """(version or None, what the program printed).  Never raises: a version
    that cannot be read is simply unknown."""
    try:
        outcome = run_program([program, "--version"], timeout_s, keep_head=True)
    except Exception:
        return None, ""
    if outcome.timed_out or outcome.returncode != 0:
        return None, outcome.output
    for line in outcome.output.splitlines():
        match = _VERSION_LINE.match(line)
        if match:
            return match.group(1), outcome.output
    return None, outcome.output


def _signature(path: str) -> tuple[int, int] | None:
    """Something that changes whenever the file is rewritten; None if absent."""
    try:
        status = os.stat(path)
    except (OSError, ValueError):
        return None
    return (status.st_mtime_ns, status.st_size)


def _remove_stale(targets: dict[str, str]) -> dict[str, tuple[int, int]]:
    """Delete output files left by an earlier run.

    Returns the signature of every old file that could NOT be deleted (for
    example because another program has it open), so that it is not mistaken
    for a new result later.
    """
    leftovers: dict[str, tuple[int, int]] = {}
    for path in targets.values():
        try:
            if os.path.isfile(path) or os.path.islink(path):
                os.remove(path)
        except OSError:
            pass
        old = _signature(path)
        if old is not None:
            leftovers[path] = old
    return leftovers


def _is_fresh_file(path: str, leftovers: dict[str, tuple[int, int]]) -> bool:
    """True when ``path`` is a non-empty file written by this run."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
    except OSError:
        return False
    return path not in leftovers or _signature(path) != leftovers[path]


def _script_bytes() -> bytes:
    """The script Blender runs, exactly as shipped in this package."""
    try:
        from importlib import resources

        return resources.files(__package__).joinpath(_SCRIPT_SOURCE).read_bytes()
    except Exception:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), _SCRIPT_SOURCE), "rb") as handle:
            return handle.read()


def _write_png(path: str, picture: np.ndarray) -> None:
    """Write a uint8 (H, W, 3) sRGB picture, row 0 at the top, as a PNG file.

    A plain 8-bit RGB PNG with nothing optional in it: every program that
    reads PNG reads it back to exactly the same numbers (PNG is lossless).
    Written with the standard library only (zlib), so no picture library is
    needed here.
    """
    height, width = int(picture.shape[0]), int(picture.shape[1])
    rows = np.empty((height, 1 + width * 3), dtype=np.uint8)
    rows[:, 0] = 0  # every row starts with its "filter" byte; 0 = stored as it is
    rows[:, 1:] = np.asarray(picture, dtype=np.uint8).reshape(height, width * 3)
    packed = zlib.compress(memoryview(rows.reshape(-1)), 6)

    def chunk(kind: bytes, data: bytes) -> bytes:
        """One PNG building block: length, four-letter kind, data, checksum."""
        checksum = zlib.crc32(data, zlib.crc32(kind)) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        # width, height, 8 bits per channel, colour type 2 (RGB), then the
        # three fixed zeros: compression, filter method, no interlacing
        handle.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        for start in range(0, len(packed), _PNG_CHUNK):
            handle.write(chunk(b"IDAT", packed[start : start + _PNG_CHUNK]))
        handle.write(chunk(b"IEND", b""))


def _write_job(workdir: str, mesh: Mesh, targets: dict[str, str], opts: BlenderOptions) -> tuple[str, str]:
    """Write script, model, texture picture (if the mesh has one) and job
    file into ``workdir``.  Returns the paths of the script and of the job
    file."""
    script = os.path.join(workdir, _SCRIPT_NAME)
    with open(script, "wb") as handle:
        handle.write(_script_bytes())

    # Blender is Z-up: file (x, y, z) = mesh (x, -z, y).  This is a rotation,
    # so the triangles keep their winding.
    source = mesh.vertices
    vertices = np.empty((source.shape[0], 3), dtype=np.float32)
    vertices[:, 0] = source[:, 0]
    vertices[:, 1] = -source[:, 2]
    vertices[:, 2] = source[:, 1]
    arrays = {
        "vertices": vertices,
        "faces": np.ascontiguousarray(mesh.faces, dtype=np.int32),
        "colors": np.ascontiguousarray(mesh.colors, dtype=np.uint8),
    }

    texture_file = None
    if mesh.texture is not None and mesh.corner_uvs is not None:
        # Blender counts v upward from the bottom of the picture:
        # file (u, v) = mesh (u, 1 - v).
        uvs = np.empty(mesh.corner_uvs.shape, dtype=np.float32)
        uvs[..., 0] = mesh.corner_uvs[..., 0]
        uvs[..., 1] = np.float32(1.0) - mesh.corner_uvs[..., 1]
        arrays["corner_uvs"] = uvs
        texture_file = os.path.join(workdir, _TEXTURE_NAME)
        _write_png(texture_file, mesh.texture)

    mesh_file = os.path.join(workdir, _MESH_NAME)
    with open(mesh_file, "wb") as handle:
        np.savez(handle, **arrays)  # plain arrays: nothing pickled

    job = {
        "mesh": mesh_file,
        "texture": texture_file,
        "blend": targets.get(BLEND_KEY),
        "render": targets.get(RENDER_KEY),
        "render_size": int(opts.render_size),
        "name": opts.basename,
    }
    job_file = os.path.join(workdir, _JOB_NAME)
    with open(job_file, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(job, handle, indent=2)
        handle.write("\n")
    return script, job_file


def _run_job(program: str, mesh: Mesh, targets: dict[str, str], opts: BlenderOptions) -> RunOutcome:
    """Prepare the private folder, run Blender, remove the folder."""
    try:
        workdir = os.path.abspath(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    except (OSError, ValueError) as error:
        raise BlenderRunError(f"Blender could not be started: no temporary folder could be made ({error}).") from None
    try:
        try:
            script, job_file = _write_job(workdir, mesh, targets, opts)
        except (OSError, ValueError, MemoryError) as error:
            raise BlenderRunError(
                f"Blender could not be started: the job files could not be written ({error})."
            ) from None
        command = [
            program,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            script,
            "--",
            job_file,
        ]
        try:
            return run_program(command, opts.timeout_s)
        except (OSError, ValueError) as error:
            raise BlenderRunError(
                f"Blender could not be started: '{program}' is not a program this computer can run ({error})."
            ) from None
    finally:
        _remove_tree(workdir)


def _remove_tree(folder: str) -> None:
    """Delete the temporary folder.  Tries for a short while, because Windows
    can keep a file locked for a moment after a program was stopped."""
    for attempt in range(20):
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.lexists(folder):
            return
        time.sleep(0.05 * (attempt + 1))


def _run_error(reason: str, tail: str) -> BlenderRunError:
    """A BlenderRunError whose message ends with the tail of Blender's output."""
    if tail.strip():
        message = f"{reason}\nThe end of Blender's own output:\n{tail}"
    else:
        message = f"{reason}\nBlender printed nothing."
    error = BlenderRunError(message)
    error.log_tail = tail  # type: ignore[attr-defined]
    return error
