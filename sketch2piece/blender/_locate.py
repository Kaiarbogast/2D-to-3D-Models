"""Looking for the Blender program on this computer.

Nothing in this file ever starts a program: it only asks the file system
whether a file exists.  The search order is the one fixed by
``contracts/blender.py``:

    1. the path the caller gave (and then nothing else)
    2. the environment variable SKETCH2PIECE_BLENDER
    3. ``blender`` on the system PATH
    4. the usual install folders of the operating system
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Iterable, Iterator, Union

from contracts.blender import BLENDER_ENV_VAR, BlenderInputError

__all__ = ["find_blender"]

_VERSION_IN_NAME = re.compile(r"\d+(?:\.\d+)*")
_STEAM_LIBRARY_PATH = re.compile(r'"path"\s+"([^"\r\n]+)"', re.IGNORECASE)
_STEAM_FILE_LIMIT = 1_000_000  # bytes; the real file is a few hundred bytes


def find_blender(explicit: Union[str, os.PathLike, None] = None) -> Path | None:
    """Locate the Blender program without starting anything.

    Inputs
        explicit  the full path of the Blender program as a str or path-like,
                  or None to search for it.

    Output
        The absolute path of the first candidate that exists as a file, or
        None when there is none.  Candidates, in order:

            1. ``explicit`` if given - and then nothing else is tried: the
               answer is that path or None.
            2. the path in the environment variable SKETCH2PIECE_BLENDER
               (quotes around the value are tolerated)
            3. ``blender`` on the system PATH
            4. the usual install folders:
               Windows  ``Blender Foundation\\Blender *`` under %ProgramFiles%
                        and %ProgramFiles(x86)% (newest version number first),
                        the same under %LOCALAPPDATA%\\Programs, then Steam
                        (``steamapps\\common\\Blender``)
               macOS    /Applications/Blender.app (system and per-user), Steam
               Linux    /usr/bin, /usr/local/bin, ~/.local/bin, /snap/bin,
                        /opt/blender* (newest first), the flatpak exports,
                        Steam

    Errors
        BlenderInputError  ``explicit`` is neither None, a str nor a path-like
                           (for example a number, bytes or a list).

    Empty / None / malformed input
        None searches.  An empty string, a string that is not the name of an
        existing file, a folder, text with control characters or a path-like
        object that cannot produce a usable path all simply give None - a str
        or path never raises.  Environment variables are read on every call.
    """
    if explicit is not None:
        if not isinstance(explicit, (str, os.PathLike)):
            raise BlenderInputError(
                "The Blender location must be text or a path (or None to search for it), "
                f"not {type(explicit).__name__}."
            )
        return _existing_file(explicit)

    try:
        for candidate in _candidates():
            found = _existing_file(candidate)
            if found is not None:
                return found
    except Exception:  # a search must never fail, whatever the machine looks like
        return None
    return None


# --------------------------------------------------------------------------
# helpers (private)
# --------------------------------------------------------------------------


def _existing_file(value: object) -> Path | None:
    """``value`` as an absolute Path if it names an existing file, else None.

    Never raises: anything unusable (empty text, embedded NUL, a path-like
    whose ``__fspath__`` fails, a folder, a missing file) gives None.
    """
    try:
        text = os.fspath(value)  # type: ignore[arg-type]
        if isinstance(text, bytes):
            text = os.fsdecode(text)
        if not isinstance(text, str) or not text or "\x00" in text:
            return None
        if not os.path.isfile(text):
            return None
        return Path(os.path.abspath(text))
    except Exception:
        return None


def _candidates() -> Iterator[str]:
    """Every place worth looking, most preferred first (steps 2-4)."""
    value = os.environ.get(BLENDER_ENV_VAR)
    if value:
        yield value
        unquoted = value.strip().strip('"').strip("'").strip()
        if unquoted and unquoted != value:
            yield unquoted

    try:
        on_path = shutil.which("blender")
    except Exception:
        on_path = None
    if on_path:
        yield on_path

    if sys.platform == "win32":
        yield from _windows_candidates()
    elif sys.platform == "darwin":
        yield from _mac_candidates()
    else:
        yield from _linux_candidates()


def _version_key(name: str) -> tuple[int, ...]:
    """The version number inside a folder name, as numbers.

    'Blender 4.10' -> (4, 10), 'blender-3.6.5-linux-x64' -> (3, 6, 5),
    'Blender' -> ().  Numbers are compared as numbers, so 4.10 is newer
    than 4.9.
    """
    match = _VERSION_IN_NAME.search(name)
    if match is None:
        return ()
    try:
        return tuple(int(part) for part in match.group(0).split("."))
    except ValueError:
        return ()


def _versioned(parents: Iterable[str], program: str) -> Iterator[str]:
    """``<parent>/<blender...>/<program>`` for every sub-folder whose name
    starts with 'blender' (any capitalisation), newest version first.  Folders
    of the same version keep the order of ``parents``."""
    found: list[tuple[tuple[int, ...], str]] = []
    for parent in parents:
        try:
            with os.scandir(parent) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError:
            continue
        for name in names:
            if name.lower().startswith("blender"):
                found.append((_version_key(name), os.path.join(parent, name, program)))
    found.sort(key=lambda item: item[0], reverse=True)  # stable: ties keep their order
    for _, path in found:
        yield path


def _steam_libraries(steam_root: str) -> Iterator[str]:
    """Extra Steam library folders listed in Steam's own ``libraryfolders.vdf``."""
    for parts in (("steamapps", "libraryfolders.vdf"), ("config", "libraryfolders.vdf")):
        listing = os.path.join(steam_root, *parts)
        try:
            with open(listing, "r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(_STEAM_FILE_LIMIT)
        except OSError:
            continue
        for raw in _STEAM_LIBRARY_PATH.findall(text):
            library = raw.replace("\\\\", "\\").strip()
            if library:
                yield library


def _steam_candidates(steam_root: str, *program: str) -> Iterator[str]:
    yield os.path.join(steam_root, "steamapps", "common", "Blender", *program)
    for library in _steam_libraries(steam_root):
        yield os.path.join(library, "steamapps", "common", "Blender", *program)


def _windows_candidates() -> Iterator[str]:
    roots: list[str] = []
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(variable)
        if root and root not in roots:
            roots.append(root)

    # the official installer
    yield from _versioned((os.path.join(root, "Blender Foundation") for root in roots), "blender.exe")

    # "install just for me"
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield from _versioned([os.path.join(local, "Programs", "Blender Foundation")], "blender.exe")

    # Steam
    for root in roots:
        yield from _steam_candidates(os.path.join(root, "Steam"), "blender.exe")


def _mac_candidates() -> Iterator[str]:
    inside_app = ("Blender.app", "Contents", "MacOS", "Blender")
    home = os.path.expanduser("~")
    yield os.path.join("/Applications", *inside_app)
    yield os.path.join(home, "Applications", *inside_app)
    steam = os.path.join(home, "Library", "Application Support", "Steam")
    yield from _steam_candidates(steam, *inside_app)


def _linux_candidates() -> Iterator[str]:
    home = os.path.expanduser("~")
    yield "/usr/bin/blender"
    yield "/usr/local/bin/blender"
    yield os.path.join(home, ".local", "bin", "blender")
    yield "/snap/bin/blender"
    yield from _versioned(["/opt"], "blender")
    yield "/var/lib/flatpak/exports/bin/org.blender.Blender"
    yield os.path.join(home, ".local", "share", "flatpak", "exports", "bin", "org.blender.Blender")
    for steam in (os.path.join(home, ".steam", "steam"), os.path.join(home, ".local", "share", "Steam")):
        yield from _steam_candidates(steam, "blender")
