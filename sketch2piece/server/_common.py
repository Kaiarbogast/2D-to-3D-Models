"""Small helpers shared inside the server package (private).

Nothing here talks to the network or keeps state about pieces.  It holds the
fixed limits (how long a caller may take, how much is buffered), the rule for
file names the server is willing to hand out, the names of what is kept in a
piece's folder and the rule for item ids, the "hide the server's folders"
text filter (rule S12), the time stamps, the password check (S10) and the
request log (S18).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import quote

from contracts.common import is_safe_name
from contracts.items import MAX_ITEM_ID_CHARS
from contracts.pipeline import BASE_RECIPE_FILE, REPORT_FILE
from contracts.server import BUILD_SETTINGS_FILE, MARKER_FILE, PIECE_DOCUMENT_FILE, PIECE_ID_PATTERN

# --------------------------------------------------------------------------
# Limits (seconds / bytes).  None of them is a setting of the contract; they
# only decide how patient the server is with a slow or stalled caller.
# --------------------------------------------------------------------------
HEADER_SECONDS = 10.0
"""A caller has this long to send the request line and all headers."""
BODY_IDLE_SECONDS = 10.0
"""Longest pause tolerated in the middle of a request body."""
BODY_BASE_SECONDS = 60.0
BODY_BYTES_PER_SECOND = 256 * 1024
"""A body must arrive within BODY_BASE_SECONDS plus one second per this many
announced bytes (about two minutes for the default 16 MB limit)."""
WRITE_IDLE_SECONDS = 20.0
"""Longest a caller may leave the server unable to send the next block."""
WRITE_BASE_SECONDS = 60.0
WRITE_BYTES_PER_SECOND = 64 * 1024
"""An answer must be taken within WRITE_BASE_SECONDS plus one second per this
many bytes."""
DRAIN_SECONDS = 10.0
DRAIN_IDLE_SECONDS = 2.0
DRAIN_MAX_BYTES = 256 * 1024 * 1024
"""After refusing a request whose body was not read, the server throws away
(never stores) what the caller is still sending, at most this long and this
much, so that the caller's computer shows the answer instead of a broken
connection."""
LINGER_SECONDS = 1.0
LINGER_BYTES = 256 * 1024
"""After any other answer the server waits at most this long (and takes in
at most this much, unseen) for the caller to hang up, for the same reason."""
STOP_GRACE_SECONDS = 3.0
"""How long ``stop`` lets a running build finish before abandoning it."""
MAX_REQUEST_LINE = 65536
MAX_LONG_LINE = 1024 * 1024
"""A request line longer than MAX_REQUEST_LINE can only be an unknown address;
up to MAX_LONG_LINE of it is skipped so that it can be answered properly."""
SPOOL_BYTES = 8 * 1024 * 1024
"""Files and zips up to this size are sent from memory, bigger ones from a
temporary file."""
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
"""A ``piece.json`` bigger than this is not read back on start."""
CHUNK = 64 * 1024

PIECE_ID_RE = re.compile(PIECE_ID_PATTERN)

FILE_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,199}")
"""File names the server is willing to put into an address: letters, digits,
'.', '-' and '_', not starting with a dot.  Every file the pipeline writes
fits.  No slash, backslash, colon, blank or control character can appear, so
such a name is always one plain address segment."""

SETTINGS_FILE = BUILD_SETTINGS_FILE
"""``build_settings.json``, kept privately in each piece's folder: the
settings of the request that made the piece (description, name, height, mesh
step, formats, sprites, work size), so that the piece can be rebuilt the same
way when its items change.  Never handed out, never part of an answer."""

MARKER = MARKER_FILE
"""``.sketch2piece``: the empty file the server puts into a piece's folder
the moment it creates the folder, before anything else is written there, and
which stays for the folder's life.  It says "this folder was made by the
server": on start, a folder that carries it but holds no finished piece is
what a piece that was still being made left behind, and is removed (S14).  A
folder without it is never removed on start."""

NEVER_SERVED_NAMES = frozenset(
    {PIECE_DOCUMENT_FILE.lower(), REPORT_FILE.lower(), SETTINGS_FILE.lower(), MARKER.lower()}
)
"""``report.json`` holds the server's own folder names, ``piece.json`` is the
server's own record, ``build_settings.json`` its private note of how the
piece was asked for and ``.sketch2piece`` its marker; none of them is ever
listed or handed out as a file."""

# --------------------------------------------------------------------------
# What is kept where inside a piece's folder (see the top of the contract)
# --------------------------------------------------------------------------
BASE_DRAWING = "base"
"""``drawings/base``: the drawing the piece was made from."""
ITEM_DRAWING_PREFIX = "item-"
"""``drawings/item-<item id>``: one drawing per item."""
BASE_RECIPE = BASE_RECIPE_FILE
"""``base_recipe.json`` directly in the piece's folder: the piece's own
recipe, reused whenever its items change."""

REVISION_DIR_RE = re.compile(r"r(0|[1-9][0-9]{0,17})")
"""``r<revision>``: the folder holding the files of one revision."""
_ITEM_ID = r"[A-Za-z0-9][A-Za-z0-9_-]{0,%d}" % (MAX_ITEM_ID_CHARS - 1)
ITEM_FILE_RE = re.compile(r"item-(%s)" % _ITEM_ID)
"""The file name of an item's drawing; group 1 is the item id."""
ITEM_BACKUP_RE = re.compile(r"item-(%s)\.r(0|[1-9][0-9]{0,17})" % _ITEM_ID)
"""An item's PREVIOUS drawing, put aside while a change that replaces it is
being rebuilt: ``item-<item id>.r<revision before the change>``.  The dot
keeps it apart from every real item file (an item id has no dot)."""


def is_item_id(value: object) -> bool:
    """True when ``value`` is a str the server accepts as an item id: a safe
    name (letters, digits, '-' and '_', not starting with punctuation, not a
    Windows device name) of at most MAX_ITEM_ID_CHARS characters.  Anything
    else - None, bytes, an empty or over-long text, a text with a dot, a
    slash, a blank or a line break in it - gives False.  Never raises.

    Only a value that passes is ever used to make a file name."""
    return isinstance(value, str) and len(value) <= MAX_ITEM_ID_CHARS and is_safe_name(value)


def revision_dir_name(revision: int) -> str:
    """``r<revision>`` - the name of the folder for one revision's files.
    Input: a whole number >= 0 (anything else raises ValueError)."""
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("a revision is a whole number, 0 or more")
    return "r%d" % revision


def item_drawing_name(item_id: str) -> str:
    """``item-<item id>`` - the file name of an item's drawing.  Input: a
    valid item id (anything else raises ValueError, so that no other text can
    ever become part of a file name)."""
    if not is_item_id(item_id):
        raise ValueError("not an item id")
    return ITEM_DRAWING_PREFIX + item_id

REPLACEMENT = "<server>"
_MIN_SPELLING = 6

_CONTENT_TYPES = {
    ".glb": "model/gltf-binary",
    ".stl": "model/stl",
    ".ply": "application/octet-stream",
    ".obj": "text/plain",
    ".mtl": "text/plain",
    ".txt": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".html": "text/html",
    ".json": "application/json",
    ".blend": "application/octet-stream",
    ".zip": "application/zip",
}


def content_type_for(name: str) -> str:
    """The Content-Type for a file name, chosen by its ending.

    Input: a file name (any text).  Output: one of the types listed in
    ``contracts/server.yaml``; ``application/octet-stream`` for every ending
    that is not known, for a name without an ending and for an empty name.
    Never raises.
    """
    ending = os.path.splitext(str(name))[1].lower()
    return _CONTENT_TYPES.get(ending, "application/octet-stream")


def is_servable_name(name: object) -> bool:
    """True when ``name`` is a str the server may offer as a file: it matches
    FILE_NAME_RE from first to last character and is not one of
    NEVER_SERVED_NAMES (any letter case).  Anything else - None, bytes, an
    empty or over-long name, a name with a path in it - gives False.  Never
    raises."""
    return (
        isinstance(name, str)
        and FILE_NAME_RE.fullmatch(name) is not None
        and name.lower() not in NEVER_SERVED_NAMES
    )


# --------------------------------------------------------------------------
# S12 - keeping the server's folders out of every answer
# --------------------------------------------------------------------------
def _windows_variants(path: str) -> set[str]:
    """The long and the short (8.3, ``KARBOG~1``) spelling of an existing
    Windows path.  Empty set on other systems or when Windows will not say."""
    found: set[str] = set()
    if os.name != "nt":
        return found
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        for function in (kernel32.GetLongPathNameW, kernel32.GetShortPathNameW):
            function.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
            function.restype = wintypes.DWORD
            buffer = ctypes.create_unicode_buffer(32768)
            written = function(path, buffer, len(buffer))
            if 0 < written < len(buffer):
                found.add(buffer.value)
    except Exception:
        pass
    return found


def path_spellings(folder: object) -> set[str]:
    """Every way the absolute path of ``folder`` is likely to be written in a
    message: as given, made absolute, with links resolved, Windows long and
    short form, with forward slashes, with doubled backslashes (as ``repr``
    and JSON show them) and percent-encoded (as in a ``file:`` address).

    Input: a str or path-like.  Output: a set of str, possibly empty (for
    None, an empty value, something that is not a path, or a path so short -
    a bare drive or ``/`` - that hiding it would hide ordinary text).  Never
    raises.
    """
    try:
        raw = os.fspath(folder)  # type: ignore[arg-type]
    except TypeError:
        return set()
    if isinstance(raw, bytes):
        raw = raw.decode(sys.getfilesystemencoding(), "replace")
    if not raw:
        return set()
    bases = {raw}
    try:
        bases.add(os.path.abspath(raw))
        bases.add(os.path.realpath(raw))
    except (OSError, ValueError):
        pass
    for base in list(bases):
        bases |= _windows_variants(base)
    spellings: set[str] = set()
    for base in bases:
        if base.startswith("\\\\?\\"):
            base = base[4:]
        base = base.rstrip("\\/")
        if len(base) < _MIN_SPELLING:
            continue
        forward = base.replace("\\", "/")
        spellings.update((base, forward, quote(forward, safe="/:")))
        if os.name == "nt":
            backward = forward.replace("/", "\\")
            spellings.update((backward, backward.replace("\\", "\\\\")))
        elif "\\" in base:
            spellings.add(base.replace("\\", "\\\\"))
    return spellings


class Scrubber:
    """Replaces the server's own folder paths in a text by ``<server>``.

    Built once from the folders to hide (the data folder, the temporary
    folder, and the other places that would give away how the server machine
    is laid out).  Matching ignores letter case on Windows, where paths do.
    """

    def __init__(self, folders: Iterable[object]) -> None:
        spellings: set[str] = set()
        for folder in folders:
            if folder is not None:
                spellings |= path_spellings(folder)
        ordered = sorted(spellings, key=lambda text: (-len(text), text))
        flags = re.IGNORECASE if os.name == "nt" else 0
        self._regex = re.compile("|".join(re.escape(text) for text in ordered), flags) if ordered else None

    def clean(self, text: object) -> str:
        """``text`` with every known folder path replaced by ``<server>``.

        Input: any value; it is turned into a str first (None gives "").
        Output: a str.  Text without such a path comes back unchanged.
        Never raises.
        """
        if text is None:
            return ""
        if not isinstance(text, str):
            try:
                text = str(text)
            except Exception:
                return ""
        if self._regex is None or not text:
            return text
        return self._regex.sub(lambda match: REPLACEMENT, text)


# --------------------------------------------------------------------------
# Time stamps
# --------------------------------------------------------------------------
def now_micros() -> int:
    """The current time as whole microseconds since 1970 (UTC)."""
    return time.time_ns() // 1000


def micros_to_text(micros: int) -> str:
    """Microseconds since 1970 as ``2026-12-31T12:34:56.789012Z`` (UTC, ISO
    8601, ending in Z).  Always the same length, so the texts sort like the
    times."""
    seconds, fraction = divmod(int(micros), 1_000_000)
    moment = datetime.fromtimestamp(seconds, timezone.utc).replace(microsecond=fraction)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def text_to_micros(text: object) -> int | None:
    """Read an ISO 8601 time back into microseconds since 1970.

    Input: a str such as the ``created`` of a saved document.  Output: an
    int, or None when ``text`` is not a str or cannot be read as a time
    (empty, garbage, out of range).  A time without a zone counts as UTC.
    Never raises.
    """
    if not isinstance(text, str) or not text or len(text) > 64:
        return None
    try:
        moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00").replace("z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        delta = moment - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds
    except (ValueError, OverflowError, TypeError):
        return None


# --------------------------------------------------------------------------
# S10 - the shared password
# --------------------------------------------------------------------------
class PasswordCheck:
    """Decides whether a request carries the shared password.

    The password itself is not kept: only keyed fingerprints of it, made with
    a key that exists for this run alone.  Every check does the same amount
    of work whatever was sent - a fingerprint of what arrived is compared, in
    constant time, with the stored ones.
    """

    def __init__(self, password: str | None) -> None:
        self._key = secrets.token_bytes(32)
        self._expected: list[bytes] = []
        self.required = bool(password)
        if password:
            # Blanks and line ends round the value (a classic slip when it is
            # set from a command prompt) cannot travel in a header anyway.
            trimmed = password.strip(" \t\r\n")
            candidates = []
            for encoding in ("utf-8", "latin-1"):
                try:
                    candidates.append(trimmed.encode(encoding))
                except UnicodeError:
                    pass
            for candidate in candidates:
                digest = self._digest(candidate)
                if candidate and digest not in self._expected:
                    self._expected.append(digest)
        # Always compare against the same number of fingerprints.
        while len(self._expected) < 2:
            self._expected.append(self._digest(secrets.token_bytes(32)))

    def _digest(self, data: bytes) -> bytes:
        return hmac.new(self._key, data, hashlib.sha256).digest()

    def accepts(self, header: object) -> bool:
        """True when ``header`` - the text of an ``Authorization`` header - is
        ``Bearer <password>`` with the right password.

        Input: the header text, or None when the request has none.  Output:
        a bool.  False for None, an empty value, another scheme than Bearer,
        an empty password and a wrong password.  When no password is required
        the answer is True for everything.  Never raises.
        """
        if not self.required:
            return True
        token = b""
        if isinstance(header, str):
            scheme, _, rest = header.strip(" \t").partition(" ")
            if scheme.lower() == "bearer":
                token = rest.strip(" \t").encode("latin-1", "replace")
        digest = self._digest(token)
        matched = False
        for expected in self._expected:
            matched |= hmac.compare_digest(digest, expected)
        return matched and bool(token)


# --------------------------------------------------------------------------
# S18 - the request log, and notes for the person running the server
# --------------------------------------------------------------------------
def printable(text: object, limit: int = 200) -> str:
    """``text`` made safe for one line of a console: every character that is
    not a visible ASCII character becomes ``?``, and anything beyond
    ``limit`` characters is cut and marked with ``...``.  None and values
    that cannot be turned into text give ``-``.  Never raises."""
    try:
        raw = "" if text is None else str(text)
    except Exception:
        raw = ""
    cleaned = "".join(ch if 33 <= ord(ch) <= 126 else "?" for ch in raw[: limit + 1])
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] + "..."
    return cleaned or "-"


class RequestLog:
    """Writes one line per request to standard output (S18): time, caller's
    address, method, address path, status code.  It is never given a request
    body or a header, so neither can end up in the log."""

    def __init__(self, scrubber: Scrubber) -> None:
        self._lock = threading.Lock()
        self._scrubber = scrubber

    def request(self, client: object, method: object, path: object, status: int) -> None:
        """Write the line for one request.  Problems with standard output
        (closed, missing, full) are ignored: the log never breaks a request."""
        line = "%s %s %s %s %d" % (
            time.strftime("%Y-%m-%d %H:%M:%S"),
            printable(client, 64),
            printable(method, 16),
            printable(self._scrubber.clean(path), 200),
            int(status),
        )
        with self._lock:
            try:
                stream = sys.stdout
                if stream is not None:
                    stream.write(line + "\n")
                    stream.flush()
            except Exception:
                pass


def operator_note(text: str) -> None:
    """One line on standard error for the person running the server (for
    example: a build failed unexpectedly).  Never a traceback, never raises."""
    try:
        stream = sys.stderr
        if stream is not None:
            stream.write("sketch2piece server: " + " ".join(str(text).split())[:400] + "\n")
            stream.flush()
    except Exception:
        pass


def tool_version() -> str:
    """The tool's version text for the health document: the package's own
    ``__version__`` when it has one, else the installed distribution's
    version, else ``"unknown"``.  Never raises."""
    try:
        package = sys.modules.get("sketch2piece")
        version = getattr(package, "__version__", None)
        if isinstance(version, str) and version:
            return version[:64]
    except Exception:
        pass
    try:
        from importlib.metadata import version as installed_version

        return str(installed_version("sketch2piece"))[:64]
    except Exception:
        return "unknown"
