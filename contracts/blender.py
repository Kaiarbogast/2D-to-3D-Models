"""Contract for the ``blender`` module: the optional hand-off to Blender.

WHAT THE MODULE DOES (plain language)
    If Blender (free, open source, blender.org - no account needed) is
    installed, this module starts it invisibly in the background, hands it the
    finished model, and gets back a ready-to-edit ``.blend`` file with the
    colours set up (the texture picture is packed INSIDE the .blend, so that
    one file carries everything) and a properly lit render.  If Blender is not installed the
    rest of the tool works exactly the same; only these two extra files are
    missing.

    The module never downloads or installs anything and never opens a window.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.blender`` must export two functions with exactly
    the signatures of the :class:`BlenderBridge` methods::

        from sketch2piece.blender import find_blender, finish

HOW BLENDER IS RUN (fixed, so that it can be tested with a stand-in program)
    1. ``[blender, "--version"]`` - the first output line that looks like
       ``Blender 4.5.3`` gives the version ("4.5.3").  If this fails or prints
       something else the version is simply unknown (None); it is not an error.
    2. ``[blender, "--background", "--factory-startup", "--python-exit-code",
       "1", "--python", <script.py>, "--", <job.json>]``
       Arguments are passed as a list, never through a command shell.

    ``<job.json>`` is a JSON object written by this module::

        {
          "mesh":        "<absolute path to an .npz file>",
          "texture":     "<absolute path to a .png file>"          or null,
          "blend":       "<absolute path to write the .blend to>"  or null,
          "render":      "<absolute path to write the .png to>"    or null,
          "render_size": 800,
          "name":        "piece"
        }

    The ``.npz`` file (numpy ``savez``, no pickled objects) holds
    ``vertices`` float32 (N, 3), ``faces`` int32 (M, 3), ``colors`` uint8
    (N, 3) - already converted to Blender's Z-up axes:
    file (x, y, z) = mesh (x, -z, y), in millimetres.

    When the mesh has a texture (``mesh.has_texture``) the ``.npz`` also
    holds ``corner_uvs`` float32 (M, 3, 2), already converted to Blender's
    convention where ``v`` counts UP from the bottom of the picture:
    file (u, v) = mesh (u, 1 - v); and ``"texture"`` in the job is the path
    of a PNG file, written by this module into the same temporary folder,
    that decodes to exactly ``mesh.texture``.  Without a texture the ``.npz``
    has no ``corner_uvs`` entry and ``"texture"`` is null.

    The run counts as successful when the program exits with code 0 AND every
    non-null output path in the job exists as a non-empty file afterwards.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, Union, runtime_checkable

from pydantic import Field, field_validator

from .common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError, is_safe_name
from .mesh import Mesh

__all__ = [
    "BLENDER_ENV_VAR",
    "TEMP_PREFIX",
    "STALE_TEMP_HOURS",
    "BLEND_KEY",
    "RENDER_KEY",
    "BlenderOptions",
    "BlenderResult",
    "BlenderBridge",
    "BlenderError",
    "BlenderInputError",
    "BlenderNotFoundError",
    "BlenderRunError",
]

BLENDER_ENV_VAR = "SKETCH2PIECE_BLENDER"
"""Environment variable that may hold the full path of the Blender program."""

TEMP_PREFIX = "sketch2piece_blender_"
"""Every temporary folder this module makes has a name starting with this."""

STALE_TEMP_HOURS = 2
"""A temporary folder of this module older than this many hours cannot belong
to a running job (no job may run that long) and is a leftover (rule F6)."""

BLEND_KEY = "blend"
RENDER_KEY = "render"
"""Keys used in ``BlenderResult.files``."""


class BlenderError(Sketch2PieceError):
    """Base class for everything the blender module raises on purpose."""


class BlenderInputError(BlenderError):
    """Wrong kind of thing passed in (mesh, folder or options)."""


class BlenderNotFoundError(BlenderError):
    """No Blender program could be found on this computer."""


class BlenderRunError(BlenderError):
    """Blender was started but failed, timed out, or did not produce the
    files it was asked for.  The message includes the end of Blender's own
    output to help with troubleshooting."""


class BlenderOptions(ContractModel):
    blender_path: Path | None = None
    """Full path of the Blender program.  None = look for it (see
    ``find_blender``)."""
    basename: str = Field("piece", pattern=SAFE_NAME_PATTERN)
    """Output files are ``<basename>.blend`` and ``<basename>_render.png``."""
    save_blend: bool = True
    render: bool = True
    render_size: int = Field(800, ge=64, le=4096)
    """Width and height of the render in pixels."""
    timeout_s: float = Field(300.0, gt=0.0, le=3600.0)

    @field_validator("basename")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("basename may only contain letters, digits, '-' and '_'")
        return value


class BlenderResult(ContractModel):
    blender_path: Path
    """The program that was actually run."""
    version: str | None
    """E.g. '4.5.3', or None if it could not be read."""
    files: dict[str, Path]
    """'blend' and/or 'render' -> absolute path, for what was asked for."""
    log_tail: str
    """The last part (at most 4000 characters) of Blender's own output."""


@runtime_checkable
class BlenderBridge(Protocol):
    """The blender module's one public interface (two functions)."""

    def find_blender(self, explicit: Union[str, os.PathLike, None] = None) -> Path | None:
        """Locate the Blender program.  Looks, in this order, and returns the
        first that exists as a file:

            1. ``explicit`` if given.  When ``explicit`` is given nothing else
               is tried: the answer is that path or None.
            2. the path in the environment variable BLENDER_ENV_VAR
            3. ``blender`` on the system PATH
            4. the usual install folders for the operating system (on
               Windows: ``Blender Foundation\\Blender *`` under Program
               Files, newest version first; also Steam and the per-user
               Programs folder)

        Returns None when nothing is found.  Never raises for a str, a path or
        None; raises BlenderInputError for any other type.  Starts no program.
        """
        ...

    def finish(
        self,
        mesh: Mesh,
        out_dir: Union[str, os.PathLike],
        options: BlenderOptions | None = None,
    ) -> BlenderResult:
        """Run Blender on the model.

        Inputs
            mesh     the model
            out_dir  folder to write into; created (with parents) if missing
            options  a BlenderOptions, or None for the defaults

        Output - a BlenderResult.
            F1  With ``save_blend`` the file ``<basename>.blend`` exists in
                out_dir; with ``render`` the file ``<basename>_render.png``
                does.  ``files`` lists exactly those that were asked for.
            F2  Blender is run exactly as described at the top of this file.
                Temporary files (script, job, mesh) are created in a private
                temporary folder and removed afterwards, whether or not the
                run succeeded.
            F3  With both ``save_blend`` and ``render`` False, Blender is not
                started for the job at all and ``files`` is empty (the
                version check still happens).
            F4  Inside Blender (what a real Blender run produces): one object
                named ``basename`` holding the mesh, smooth-shaded, with the
                sketch colours stored as a colour attribute; the scene
                measured in millimetres; a camera and lights framing the
                piece; the render is a square PNG.  The material's Base Color
                comes from the texture when there is one - the mesh then has
                a UV map and the picture is PACKED into the .blend, so the
                .blend needs no other file - and from the colour attribute
                otherwise.
            F5  NO TRACE OF THE TEMPORARY FOLDER.  After the picture has been
                packed, the path stored with it in the .blend is replaced by
                the bare relative name ``//<name>_texture.png`` (``name`` as
                in the job), so the file does not carry the temporary
                folder's path, which holds the computer's account name.  Like
                F4 this can only be confirmed in a real Blender.
            F6  NO LEFTOVERS PILE UP.  A job whose process is killed outright
                cannot remove its temporary folder, and on a server that runs
                for weeks such folders would add up.  So every call that is
                about to start Blender first removes the leftovers: folders
                directly inside the system's temporary directory whose names
                start with TEMP_PREFIX and that were last changed more than
                STALE_TEMP_HOURS hours ago.  A leftover that cannot be
                removed is left where it is, without an error and without a
                word in the result.  Nothing else in the temporary directory
                is touched - no younger folder, no folder with another name,
                no file - and a call that does not start Blender (F3)
                removes nothing.

        Errors
            BlenderInputError     mesh is not a Mesh; out_dir is not a str or
                                  path-like, or is empty, or exists as a file;
                                  options is neither None nor a BlenderOptions.
            BlenderNotFoundError  ``options.blender_path`` is given but is not
                                  an existing file, or it is None and
                                  ``find_blender()`` finds nothing.
            BlenderRunError       the job run exits with a non-zero code,
                                  takes longer than ``timeout_s`` (it is then
                                  stopped), cannot be started, or finishes
                                  without producing a requested file.

        Nothing else may escape.  The mesh is never modified.
        """
        ...
