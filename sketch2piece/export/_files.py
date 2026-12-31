"""Folder and file handling for the export package (private).

Files are written under a temporary name in the destination folder and then
renamed into place, so a run that fails half-way never leaves a broken file
under the final name.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Iterable

__all__ = ["prepare_folder", "write_file"]

_REPLACE_TRIES = 6


def prepare_folder(path: str) -> str:
    """Create ``path`` (and missing parents) and return it as an absolute path.

    Raises OSError (or a subclass) if the path exists but is not a folder or
    cannot be created; the caller turns that into the module's typed error.
    """
    folder = os.path.abspath(path)
    if os.path.exists(folder) and not os.path.isdir(folder):
        raise NotADirectoryError(f"'{folder}' exists but is a file, not a folder")
    os.makedirs(folder, exist_ok=True)
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"'{folder}' is not a folder")
    return folder


def _replace(temporary: str, final: str) -> None:
    """Rename the finished temporary file over the final name.

    On Windows a virus scanner or indexer may hold a brand-new file open for
    a moment, which makes the rename fail with "access denied"; that is
    retried a few times over about a third of a second before giving up.
    """
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(temporary, final)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.02 * (attempt + 1))


def write_file(folder: str, name: str, chunks: Iterable[bytes]) -> str:
    """Write ``chunks`` to ``folder/name`` and return the full path.

    The data goes to a uniquely named temporary file in the same folder
    first; only a complete file replaces an existing one.  On any failure the
    temporary file is removed and the error is passed on unchanged.
    """
    final = os.path.join(folder, name)
    handle = None
    temporary = ""
    for _attempt in range(8):
        temporary = os.path.join(folder, f".{name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
        try:
            handle = open(temporary, "xb")
            break
        except FileExistsError:
            continue
    if handle is None:
        raise FileExistsError(f"could not create a temporary file next to '{final}'")
    try:
        with handle:
            for chunk in chunks:
                handle.write(chunk)
        _replace(temporary, final)
    except BaseException:
        try:
            handle.close()
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return final
