"""sketch2piece client - use a sketch2piece server from your own program.

A sketch2piece server turns a rough colour sketch and a few words into a 3D
board-game piece.  It runs on one computer (``python -m sketch2piece serve
--host 0.0.0.0``); this module is what a program on ANOTHER computer of the
same network imports to use it::

    from sketch2piece.client import Client

    s2p = Client("http://192.168.1.50:8765")      # the address the server printed
    print(s2p.health())                           # is it there?
    piece = s2p.build("dragon.png", "a green dragon with red wings")
    files = s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])
    print(files["glb"])                           # assets/dragon/dragon.glb

    # later in the game: the dragon picks up a sword, then loses it again
    piece = s2p.add_item(piece["id"], "sword.png", "sword", placement="beside", x=0.85, y=0.45, scale=0.5)
    s2p.download(piece["id"], "assets/dragon")    # same file names, new content
    piece = s2p.change_item(piece["id"], "sword", rotate_deg=30)
    piece = s2p.remove_item(piece["id"], "sword")

This is ONE file that needs nothing but Python itself (3.8 or newer).  You may
copy it on its own into your application, for example as
``sketch2piece_client.py``, and ``from sketch2piece_client import Client``.

Things worth knowing
    * Password.  If the server was started with a shared password, pass it as
      ``Client(url, token="...")`` or put it in the environment variable
      ``SKETCH2PIECE_TOKEN``.  It is never shown in ``repr`` or in an error.
    * Errors.  Everything raised on purpose is a ``ClientError``:
      ``ClientInputError`` (you passed something unusable),
      ``ServerUnreachableError`` (no usable answer: not running, wrong
      address, timed out, not a sketch2piece server),
      ``ServerRefusedError`` (the server said no; see ``.status``, ``.kind``,
      ``.message``) and its special case ``PieceFailedError`` (the server
      tried and could not build the piece; see ``.piece``).
    * Proxies.  The client always connects straight to the address it was
      given.  It never uses a proxy: the variables HTTP_PROXY / HTTPS_PROXY /
      ALL_PROXY and the system's proxy settings are ignored, so a request to
      a machine on your own network is never handed to a company proxy.
    * Redirects are never followed, and nothing is ever requested from any
      address other than the one the client was created with.
    * The server is not trusted blindly: its answers are checked, answers
      larger than ``MAX_DOWNLOAD_BYTES`` are refused, and a downloaded file
      can only ever be written directly inside the folder you named.
    * ``http://`` is not encrypted: the password and the pictures travel
      readable inside your network.  Meant for a home or office network.

Trying a server from another machine without writing any code (run the file
itself; the password, if any, is read from SKETCH2PIECE_TOKEN)::

    python sketch2piece_client.py http://192.168.1.50:8765 dragon.png "a green dragon" out_dir
"""

from __future__ import annotations

import base64
import collections.abc
import http.client
import io
import ipaddress
import json
import math
import os
import re
import selectors
import socket
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "Client",
    "DEFAULT_URL",
    "TOKEN_ENV_VAR",
    "MAX_DOWNLOAD_BYTES",
    "ClientError",
    "ClientInputError",
    "ServerUnreachableError",
    "ServerRefusedError",
    "PieceFailedError",
]

DEFAULT_URL = "http://127.0.0.1:8765"
"""The server on this same computer, on its default port."""

TOKEN_ENV_VAR = "SKETCH2PIECE_TOKEN"
"""Environment variable the client reads the shared password from when none
is passed in."""

MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
"""The client refuses to read an answer larger than this."""

SketchInput = Union[str, os.PathLike, bytes, bytearray]
"""A picture: the path of a PNG / JPEG / BMP / GIF / WebP file, or the bytes
of such a file."""


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class ClientError(Exception):
    """Base class for everything the client raises on purpose."""


class ClientInputError(ClientError):
    """The caller passed something unusable (wrong type, a sketch file that
    does not exist, a bad address, an unknown file key)."""


class ServerUnreachableError(ClientError):
    """No usable answer: the server is not running or not reachable, the
    request timed out, or whatever answered is not a sketch2piece server."""


class ServerRefusedError(ClientError):
    """The server answered with an error.

    Attributes
        status   the HTTP status code (e.g. 401, 404, 413, 503)
        kind     the server's short error name (e.g. 'Unauthorized')
        message  the server's plain-language message
    """

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(f"{kind} ({status}): {message}")
        self.status = status
        self.kind = kind
        self.message = message

    def __reduce__(self) -> Any:  # so the error survives copying and passing between processes
        return (type(self), (self.status, self.kind, self.message))


class PieceFailedError(ServerRefusedError):
    """The server tried to build the piece and could not (for example nothing
    was drawn in the picture).  ``piece`` is the failed piece's document."""

    def __init__(self, status: int, kind: str, message: str, piece: Mapping[str, Any]) -> None:
        super().__init__(status, kind, message)
        self.piece = dict(piece)

    def __reduce__(self) -> Any:
        return (type(self), (self.status, self.kind, self.message, self.piece))


# --------------------------------------------------------------------------
# Small private helpers
# --------------------------------------------------------------------------
_USER_AGENT = "sketch2piece-client/1"
_CHUNK = 64 * 1024
_POLL_S = 1.0
"""How often ``build`` asks again after a "not finished yet" answer."""
_LONGEST_SOCKET_WAIT_S = 1_000_000.0
"""Sockets and ``time.sleep`` cannot take arbitrarily large numbers; longer
waits are cut into pieces of this length (the deadline itself still applies)."""
_EARLY_ANSWER_WAIT_S = 0.1
"""Before a picture is uploaded, the server gets this long to refuse the
request on its head alone (see ``Client._talk``)."""

_PIECE_ID_RE = re.compile(r"p[0-9a-f]{16}")
_ITEM_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
"""An item's name within a piece: 1-40 letters, digits, '-' or '_', the first
a letter or digit."""
_URL_RE = re.compile(
    r"(?P<scheme>[Hh][Tt][Tt][Pp][Ss]?)://"
    r"(?P<host>\[[^\[\]]*\]|[^/?#@:\[\]\\]+)"
    r"(?::(?P<port>[0-9]{1,5}))?/?"
)
"""http(s)://host[:port][/] - the host either an IPv6 number in brackets or
any text without the characters that would start another part of an address."""
_FILE_ADDRESS_RE = re.compile(r"/api/pieces/p[0-9a-f]{16}/files/(.*)", re.DOTALL)
_PIECE_STATUSES = ("queued", "running", "done", "failed")
_HEALTH_FIELDS = ("status", "name", "api_version", "version", "auth_required", "model", "queued", "running", "pieces")
_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + ["COM%d" % number for number in range(10)]
    + ["LPT%d" % number for number in range(10)]
)
"""Names Windows keeps for devices; a file cannot be saved under them."""


def _kind(value: Any) -> str:
    """The type of ``value`` in words, for messages (never the value itself)."""
    return "None" if value is None else "a %s" % type(value).__name__


def _short(value: Any, limit: int = 120) -> str:
    """``repr(value)`` cut to a sensible length, for messages."""
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _one_line(text: str, limit: int = 300) -> str:
    """Text made safe for one line of an error message."""
    cleaned = "".join(ch if ch.isprintable() else " " for ch in text).strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def _mask(text: str, secret: Optional[str]) -> str:
    """``text`` with every occurrence of the password blotted out.

    After this the password is guaranteed not to be part of the result: the
    filler is a character the password does not contain, so no new occurrence
    can form where pieces meet."""
    if not secret or secret not in text:
        return text
    for filler in "*#?~+=@!%&":
        if filler not in secret:
            return text.replace(secret, filler * 3)
    return "(text withheld)"


def _is_control(ch: str) -> bool:
    code = ord(ch)
    return code < 32 or 127 <= code < 160


def _positive_seconds(value: Any, what: str) -> float:
    """``value`` as a float if it is a positive, finite number - else ClientInputError."""
    number = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            number = None
    if number is None or not math.isfinite(number) or number <= 0:
        raise ClientInputError("%s must be a positive number of seconds, not %s" % (what, _short(value, 40)))
    return number


def _parse_url(url: Any) -> Tuple[bool, str, int, str]:
    """Check the server address (K1).  Returns (https?, host, port, the address
    as shown in messages).  Whether the host exists is not checked here -
    nothing is contacted; a wrong one shows as ServerUnreachableError later."""
    rule = "url must look like http://host:port (for example http://192.168.1.50:8765)"
    if not isinstance(url, str):
        raise ClientInputError("%s, not %s" % (rule, _kind(url)))
    if not url:
        raise ClientInputError("%s; it is empty" % rule)
    if any(ch.isspace() or _is_control(ch) for ch in url):
        raise ClientInputError("%s; it must not contain blanks or control characters" % rule)
    match = _URL_RE.fullmatch(url)
    if match is None:
        if "@" in url:
            raise ClientInputError("%s; it must not carry a user name or password" % rule)
        raise ClientInputError(
            "%s: http:// or https://, a computer name or number, optionally :port, and nothing after it" % rule
        )
    host = match.group("host")
    host_ok = True
    if host.startswith("["):
        host = host[1:-1]
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            host_ok = False
    else:
        host_ok = len(host) <= 253
    if not host_ok:
        raise ClientInputError("%s; the computer name or number in it is not usable" % rule)
    scheme = match.group("scheme").lower()
    shown = "%s://%s" % (scheme, match.group("host"))
    port = 443 if scheme == "https" else 80  # the scheme's usual port when none is given
    if match.group("port") is not None:
        port = int(match.group("port"))
        if port > 65535:
            raise ClientInputError("%s; the port must be between 0 and 65535" % rule)
        shown += ":%d" % port
    return scheme == "https", host, port, shown


def _checked_id(piece_id: Any) -> str:
    """``piece_id`` if it is a piece id - else ClientInputError (nothing is sent).

    What is returned is the checked text itself, as a plain ``str``: it
    becomes part of an address, so nothing unchecked may ride along."""
    match = _PIECE_ID_RE.fullmatch(piece_id) if isinstance(piece_id, str) else None
    if match is None:
        raise ClientInputError(
            "piece_id must be a piece id as given by the server (the letter p and 16 hexadecimal "
            "digits, like p0123456789abcdef), not %s" % _short(piece_id, 40)
        )
    return match.group(0)


def _checked_item_id(item_id: Any) -> str:
    """``item_id`` if it is an item id - else ClientInputError (nothing is sent).

    An item id is 1 to 40 characters, each an ASCII letter, a digit, '-' or
    '_', the first one a letter or digit.  None, an empty text and any other
    type are refused.  Like a piece id it becomes part of an address, so the
    checked text itself is returned, as a plain ``str``."""
    match = _ITEM_ID_RE.fullmatch(item_id) if isinstance(item_id, str) else None
    if match is None:
        raise ClientInputError(
            "item_id must be 1 to 40 letters, digits, '-' or '_', starting with a letter or digit "
            "(like sword or shield-2), not %s" % _short(item_id, 60)
        )
    return match.group(0)


def _checked_text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ClientInputError("%s must be text (str), not %s" % (what, _kind(value)))
    return value


def _checked_flag(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ClientInputError("%s must be True or False, not %s" % (what, _kind(value)))
    return value


def _checked_whole(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClientInputError("%s must be a whole number (int), not %s" % (what, _kind(value)))
    return int(value)


def _checked_number(value: Any, what: str) -> Union[int, float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClientInputError("%s must be a number, not %s" % (what, _kind(value)))
    if isinstance(value, float) and not math.isfinite(value):
        raise ClientInputError("%s must be an ordinary number, not %r" % (what, value))
    return value


def _checked_texts(value: Any, what: str) -> List[str]:
    """A list / tuple of str as a list - else ClientInputError.  A single str
    is refused: it is almost certainly a mistake for a one-item list."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, collections.abc.Sequence):
        raise ClientInputError("%s must be a list of text items, not %s" % (what, _kind(value)))
    items = list(value)
    for item in items:
        if not isinstance(item, str):
            raise ClientInputError("%s must hold only text items; found %s" % (what, _kind(item)))
    return items


_ITEM_SETTINGS = (
    ("placement", _checked_text),
    ("x", _checked_number),
    ("y", _checked_number),
    ("scale", _checked_number),
    ("rotate_deg", _checked_number),
    ("flip", _checked_flag),
    ("thickness", _checked_text),
    ("hidden", _checked_flag),
)
"""How an item is worn: each setting's name and the check of its type, in the
order they are written into a request."""


def _default_name(path: str) -> str:
    """The base name for the model files when none was given: the sketch's
    file name without its ending, every character that is not an ASCII
    letter, digit, '-' or '_' replaced by '_'.  So that the result is always
    a name the server accepts, leading '_' / '-' are dropped, it is cut to 64
    characters, and "piece" is used when nothing usable is left."""
    stem = os.path.splitext(os.path.basename(path))[0]
    name = re.sub(r"[^A-Za-z0-9_-]", "_", stem).lstrip("_-")[:64]
    if not name or name.upper() in _DEVICE_NAMES:
        return "piece"
    return name


def _default_item_id(path: str) -> str:
    """The id for an item when none was given: the drawing's file name without
    its ending, every character that is not an ASCII letter, digit, '-' or
    '_' replaced by '_'.  So that the result is always an id the server
    accepts, leading '_' / '-' are dropped, it is cut to 40 characters, and
    "item" is used when nothing usable is left."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem).lstrip("_-")[:40] or "item"


def _read_picture(picture: Any, what: str) -> Tuple[bytes, Optional[str]]:
    """The bytes of a picture given as a file's path or as bytes, and the path
    as text (None when bytes were given) - else ClientInputError.  ``what`` is
    the argument's name for the message ("sketch" or "drawing")."""
    if isinstance(picture, (bytes, bytearray)):
        if not picture:
            raise ClientInputError("%s is empty: it must be the bytes of a picture file" % what)
        return bytes(picture), None
    if not isinstance(picture, (str, os.PathLike)):
        raise ClientInputError(
            "%s must be the path of a picture file or the bytes of one, not %s" % (what, _kind(picture))
        )
    path = None
    try:
        path = os.fspath(picture)
    except Exception:
        path = None
    if not isinstance(path, str):
        raise ClientInputError("%s must be the path of a picture file as text, or the bytes of one" % what)
    if not path:
        raise ClientInputError("%s is an empty text: it must be the path of a picture file" % what)
    data = None
    problem = None
    try:
        if os.path.isdir(path):
            problem = "is a folder, not a picture file"
        else:
            with open(path, "rb") as handle:
                data = handle.read()
    except FileNotFoundError:
        problem = "does not exist"
    except Exception as exc:
        problem = "cannot be read (%s)" % type(exc).__name__
    if problem is not None:
        raise ClientInputError("%s file %s %s" % (what, _short(path), problem))
    if not data:
        raise ClientInputError("%s file %s is empty" % (what, _short(path)))
    return data, path


def _read_sketch(sketch: Any) -> Tuple[bytes, str]:
    """The sketch's bytes and the default piece name - else ClientInputError."""
    data, path = _read_picture(sketch, "sketch")
    return data, "piece" if path is None else _default_name(path)


def _item_settings(settings: Mapping[str, Any]) -> dict:
    """Those of an item's settings that were given (are not None), each
    checked for its TYPE - else ClientInputError.  Whether a value is one the
    server accepts (a known placement, a number in range) is the server's
    decision."""
    given = {}
    for name, check in _ITEM_SETTINGS:
        if settings[name] is not None:
            given[name] = check(settings[name], name)
    return given


def _item_body(request: dict) -> bytes:
    """An item request as the JSON text to send - else ClientInputError."""
    body = None
    try:
        body = json.dumps(request, allow_nan=False).encode("ascii")
    except Exception:  # e.g. a whole number with thousands of digits
        body = None
    if body is None:
        raise ClientInputError("the item's settings cannot be written as JSON: a number in them is not an ordinary one")
    return body


def _plain_json(value: Any) -> Any:
    """Lets a recipe hold dict-like objects that are not exactly ``dict``."""
    if isinstance(value, collections.abc.Mapping):
        return dict(value)
    raise TypeError("not JSON data")


def _parse_json(data: bytes) -> Tuple[bool, Any]:
    """(True, value) if ``data`` is JSON text, else (False, None).  Never raises."""

    def _refuse_constant(name: str) -> Any:
        raise ValueError(name)  # NaN / Infinity are not JSON

    try:
        return True, json.loads(data.decode("utf-8-sig"), parse_constant=_refuse_constant)
    except Exception:  # not UTF-8, not JSON, nested too deeply, numbers too long ...
        return False, None


def _count_problem(doc: dict, field: str) -> Optional[str]:
    value = doc[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return "'%s' is not a count" % field
    return None


def _health_problem(doc: Any) -> Optional[str]:
    """None if ``doc`` is a HealthDocument (contracts/server.yaml), else what is wrong."""
    if not isinstance(doc, dict):
        return "the answer is not a JSON object"
    for field in _HEALTH_FIELDS:
        if field not in doc:
            return "the answer has no '%s'" % field
    if doc["name"] != "sketch2piece" or doc["status"] != "ok":
        return "the answer does not say it is a sketch2piece server"
    version = doc["api_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        return "'api_version' is not a number"
    if version != 1:
        return "the server speaks version %d of the interface, this client version 1" % version
    if not isinstance(doc["version"], str):
        return "'version' is not text"
    if not isinstance(doc["auth_required"], bool):
        return "'auth_required' is not true or false"
    if not isinstance(doc["model"], str):
        return "'model' is not text"
    if doc.get("model_name") is not None and not isinstance(doc["model_name"], str):
        return "'model_name' is not text"
    for field in ("queued", "running", "pieces"):
        problem = _count_problem(doc, field)
        if problem is not None:
            return problem
    return None


def _error_problem(error: Any) -> Optional[str]:
    """None if ``error`` is a PieceError ({"kind": text, "message": text})."""
    if not isinstance(error, dict):
        return "'error' is not a JSON object"
    if not isinstance(error.get("kind"), str) or not isinstance(error.get("message"), str):
        return "'error' lacks a text 'kind' or 'message'"
    return None


def _items_problem(items: Any) -> Optional[str]:
    """None if ``items`` is a list of Items (contracts/server.yaml), else what
    is wrong: every item must be a JSON object with a text 'id', and those of
    its settings that are there must have the right type."""
    if not isinstance(items, list):
        return "'items' is not a list"
    for item in items:
        if not isinstance(item, dict):
            return "'items' holds something that is not a JSON object"
        if not isinstance(item.get("id"), str):
            return "'items' holds an item without a text 'id'"
        for field in ("placement", "thickness"):
            if item.get(field) is not None and not isinstance(item[field], str):
                return "an item's '%s' is not text" % field
        for field in ("x", "y", "scale", "rotate_deg"):
            value = item.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                return "an item's '%s' is not a number" % field
        for field in ("flip", "hidden"):
            if item.get(field) is not None and not isinstance(item[field], bool):
                return "an item's '%s' is not true or false" % field
    return None


def _piece_problem(doc: Any) -> Optional[str]:
    """None if ``doc`` is a PieceDocument (contracts/server.yaml), else what is
    wrong.  Fields this client does not know are left alone."""
    if not isinstance(doc, dict):
        return "a piece's document is not a JSON object"
    for field in ("id", "name", "status", "created"):
        if field not in doc:
            return "a piece's document has no '%s'" % field
    if not isinstance(doc["id"], str) or _PIECE_ID_RE.fullmatch(doc["id"]) is None:
        return "a piece's 'id' is not a piece id"
    if not isinstance(doc["name"], str):
        return "a piece's 'name' is not text"
    if not isinstance(doc["status"], str) or doc["status"] not in _PIECE_STATUSES:
        return "a piece's 'status' is not one of %s" % ", ".join(_PIECE_STATUSES)
    if not isinstance(doc["created"], str):
        return "a piece's 'created' is not text"
    for field in ("finished", "recipe_origin", "bundle"):
        if doc.get(field) is not None and not isinstance(doc[field], str):
            return "a piece's '%s' is not text" % field
    for field in ("recipe", "stats", "timings_s"):
        if doc.get(field) is not None and not isinstance(doc[field], dict):
            return "a piece's '%s' is not a JSON object" % field
    if doc.get("warnings") is not None and not isinstance(doc["warnings"], list):
        return "a piece's 'warnings' is not a list"
    if doc.get("error") is not None:
        problem = _error_problem(doc["error"])
        if problem is not None:
            return "a piece's " + problem
    files = doc.get("files")
    if files is not None:
        if not isinstance(files, dict):
            return "a piece's 'files' is not a JSON object"
        for address in files.values():
            if not isinstance(address, str):
                return "a piece's 'files' holds something that is not an address"
    if doc.get("revision") is not None and _count_problem(doc, "revision") is not None:
        return "a piece's 'revision' is not a count"
    if doc.get("items") is not None:
        problem = _items_problem(doc["items"])
        if problem is not None:
            return "a piece's " + problem
    return None


def _file_name_problem(name: str) -> Optional[str]:
    """None if ``name`` is a plain file name (K10), else what is wrong with it.

    Refused: empty, '.', '..', anything with a slash, a backslash, a colon or
    a control character.  Also refused, because such a file could not be
    saved under exactly that name on every system: the characters < > " | ? *,
    a name ending in a dot or a blank, the names Windows keeps for devices
    (CON, NUL, COM1 ...), names longer than 255 characters and text that is
    not valid Unicode."""
    if name == "":
        return "it is empty"
    if name in (".", ".."):
        return "it is '%s'" % name
    if any(ch in "/\\:" for ch in name):
        return "it contains a slash, a backslash or a colon"
    if any(_is_control(ch) for ch in name):
        return "it contains control characters"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "it is not valid text"
    if any(ch in '<>"|?*' for ch in name):
        return "it contains a character that file names cannot hold"
    if name[-1] in " .":
        return "it ends in a dot or a blank"
    if name.split(".")[0].rstrip(" ").upper() in _DEVICE_NAMES:
        return "it is a name the system keeps for a device"
    if len(name) > 255:
        return "it is too long"
    return None


def _checked_folder(dest_dir: Any) -> Path:
    """``dest_dir`` as a Path, checked as far as possible without creating it."""
    if not isinstance(dest_dir, (str, os.PathLike)):
        raise ClientInputError("dest_dir must be the path of a folder, not %s" % _kind(dest_dir))
    text = None
    try:
        text = os.fspath(dest_dir)
    except Exception:
        text = None
    if not isinstance(text, str) or not text or "\0" in text:
        raise ClientInputError("dest_dir must be the path of a folder as non-empty text")
    folder = Path(text)
    is_file = False
    try:
        is_file = folder.exists() and not folder.is_dir()
    except Exception:
        is_file = False  # an unusable path shows when the folder is created
    if is_file:
        raise ClientInputError("dest_dir %s exists and is not a folder" % _short(text))
    return folder


def _make_folder(folder: Path) -> None:
    problem = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        problem = type(exc).__name__
    if problem is not None:
        raise ClientInputError("dest_dir %s cannot be created (%s)" % (_short(str(folder)), problem))


def _save(folder: Path, name: str, data: bytes) -> Path:
    """Write ``data`` as ``folder/name``: first under a temporary name, then
    renamed, so a failure never leaves half a file.  Replaces an existing file."""
    target = folder / name
    if target.name != name or target.parent != folder:  # cannot happen for a plain name; checked anyway
        raise ServerUnreachableError("refused to save a file named %s: it would not land in the folder" % _short(name))
    part = folder / (".s2p-%s.part" % os.urandom(8).hex())
    problem = None
    try:
        with open(part, "xb") as handle:
            handle.write(data)
        os.replace(part, target)
    except Exception as exc:
        problem = type(exc).__name__
    if problem is not None:
        try:
            os.unlink(part)
        except OSError:
            pass
        raise ClientInputError("could not save %s into %s (%s)" % (_short(name), _short(str(folder)), problem))
    return target


# --------------------------------------------------------------------------
# One deadline for a whole request
# --------------------------------------------------------------------------
class _DeadlineReader(io.RawIOBase):
    """Reads the answer from the socket, never waiting past the deadline."""

    def __init__(self, guard: "_DeadlineSocket") -> None:
        super().__init__()
        self._guard = guard
        self._raw = guard._sock.makefile("rb", buffering=0)  # keeps the socket open while we read
        self._tail = b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> Optional[int]:
        self._guard.arm()
        count = self._raw.readinto(buffer)
        if count and not self._guard.head_complete:
            # Note when the blank line that ends the answer's head has arrived, so that an
            # answer cut off inside its head is not mistaken for a complete, empty one.
            seen = self._tail + bytes(memoryview(buffer)[:count])
            if b"\n\r\n" in seen or b"\n\n" in seen:
                self._guard.head_complete = True
                self._tail = b""
            else:
                self._tail = seen[-2:]
        return count

    def close(self) -> None:
        if not self.closed:
            try:
                self._raw.close()
            finally:
                super().close()


class _DeadlineSocket:
    """Stands in for a connection's socket so that sending the request and
    reading the answer TOGETHER keep to one deadline.  (A plain socket timeout
    only limits each single wait, so a server that sends one byte now and
    then could hold a caller for ever.)"""

    def __init__(self, sock: Any, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self.head_complete = False  # set once the blank line after the answer's header lines was read

    def arm(self) -> None:
        remaining = self._deadline - time.perf_counter()
        if remaining <= 0:
            raise socket.timeout("timed out")
        self._sock.settimeout(min(max(remaining, 0.001), _LONGEST_SOCKET_WAIT_S))

    def sendall(self, data: Any, *args: Any) -> Any:
        self.arm()
        return self._sock.sendall(data, *args)

    def answered_within(self, wait_s: float) -> bool:
        """True if, within ``wait_s`` seconds, the other side has already sent
        something or hung up.  False when that cannot be told."""
        wait_s = min(wait_s, self._deadline - time.perf_counter())
        if wait_s <= 0:
            return False
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self._sock, selectors.EVENT_READ)
                return bool(selector.select(wait_s))
        except Exception:
            return False

    def makefile(self, *args: Any, **kwargs: Any) -> Any:
        return io.BufferedReader(_DeadlineReader(self), _CHUNK)

    def close(self) -> None:
        self._sock.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


def _read_all(response: Any, limit: int) -> bytes:
    """The whole body of ``response``, read in pieces with a running size
    limit.  ServerUnreachableError if it is larger than ``limit`` or cut off."""
    declared = response.length  # None when the server did not say how long the body is
    announced = response.getheader("Content-Length")
    if announced is not None and not response.chunked and re.fullmatch(r"[0-9]+", announced.strip()) is None:
        raise ServerUnreachableError("the answer announces a length that is not a number")
    packing = (response.getheader("Content-Encoding") or "").strip().lower()
    if packing not in ("", "identity"):
        raise ServerUnreachableError(
            "the answer arrived packed (%s) although it was asked for plain" % _short(packing, 40)
        )
    if declared is not None and declared > limit:
        raise ServerUnreachableError(
            "the answer is larger than this client accepts (%d bytes announced, limit %d)" % (declared, limit)
        )
    chunks = []
    total = 0
    while True:
        chunk = response.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ServerUnreachableError("the answer is larger than this client accepts (limit %d bytes)" % limit)
        chunks.append(chunk)
    if declared is not None and total != declared:
        raise ServerUnreachableError(
            "the answer was cut off (%d of %d bytes arrived)" % (total, declared)
        )
    return b"".join(chunks)


# --------------------------------------------------------------------------
# The client
# --------------------------------------------------------------------------
class Client:
    """A sketch2piece server, as an object your program can call.

    ``Client(url=DEFAULT_URL, token=None, timeout_s=600.0)``

    Inputs
        url        the server's address: ``http://host:port`` or
                   ``https://host:port`` (the port may be left out for the
                   scheme's usual one).  No blanks or control characters, no
                   user name, nothing after the port; one trailing slash is
                   ignored.
        token      the server's shared password, or None.  When None, the
                   environment variable named by ``TOKEN_ENV_VAR`` is read
                   (once, now) and used if it is set and not empty.  An empty
                   text means "no password" and the variable is not consulted.
                   When there is a password it is sent with every request as
                   ``Authorization: Bearer <password>``; it never appears in
                   ``repr(client)`` or in an error message.
        timeout_s  how long one request may take in all, in seconds (a
                   positive number).  A building request may run that long.

    Nothing is contacted when the client is created.

    Errors
        ClientInputError  ``url`` is not such an address (also None or empty),
                          ``token`` is neither text nor None, ``timeout_s`` is
                          not a positive, finite number.

    Rules every method keeps
        * Requests go only to ``url``, directly (no proxy), and redirects are
          never followed.
        * Wrong arguments raise ClientInputError before anything is sent.
        * An error answer raises ServerRefusedError (``status``, ``kind``,
          ``message``): 401 = password missing or wrong, 404 = unknown piece
          or item, 409 = not possible now (piece not finished, item id taken
          ...; see ``kind``), 503 = server busy.  ``kind`` and ``message``
          are the server's own words, unchanged - except that the password,
          should it occur in them, is blotted out.
        * No connection, a timeout, an answer that is not what a sketch2piece
          server sends, or an answer larger than MAX_DOWNLOAD_BYTES raises
          ServerUnreachableError.
        * Nothing but a ClientError is raised on purpose.  A password that
          holds line breaks or other control characters cannot be sent; every
          request then raises ClientInputError.

    A client keeps no connection open and may be used from several threads.
    """

    def __init__(self, url: str = DEFAULT_URL, token: str | None = None, timeout_s: float = 600.0) -> None:
        self._secure, self._host, self._port, self._url = _parse_url(url)
        if token is None:
            token = os.environ.get(TOKEN_ENV_VAR) or None
        elif not isinstance(token, str):
            raise ClientInputError("token must be the password as text (str) or None, not %s" % _kind(token))
        self._token: Optional[str] = token or None
        self._timeout_s = _positive_seconds(timeout_s, "timeout_s")
        # The Authorization header, prepared once.  None = the password cannot travel in a header
        # (line breaks and the like; letting them through would also let a password forge headers).
        self._authorization: Optional[bytes] = None
        unsendable = [ch for ch in self._token or "" if (ord(ch) < 32 and ch != "\t") or ord(ch) == 127]
        if self._token is not None and not unsendable:
            text = "Bearer " + self._token
            try:
                self._authorization = text.encode("latin-1")
            except UnicodeEncodeError:
                try:
                    self._authorization = text.encode("utf-8")
                except UnicodeEncodeError:
                    self._authorization = None

    # -- plain facts ---------------------------------------------------------
    @property
    def url(self) -> str:
        """The server's address as this client uses it (no trailing slash)."""
        return self._url

    @property
    def timeout_s(self) -> float:
        """How long one request may take, in seconds."""
        return self._timeout_s

    def __repr__(self) -> str:
        shown = "Client(url=%r, token=%s, timeout_s=%r)" % (
            self._url,
            "None" if self._token is None else "'***'",
            self._timeout_s,
        )
        return _mask(shown, self._token)

    # -- the public interface ---------------------------------------------
    def health(self) -> dict:
        """Ask the server whether it is there and how it is set up.

        Inputs - none.

        Output - the server's health document, a dict: ``status`` ("ok"),
        ``name`` ("sketch2piece"), ``api_version``, ``version``,
        ``auth_required`` (does it want a password?), ``model``,
        ``model_name``, ``queued``, ``running``, ``pieces``.  A quick way to
        test the address from another computer.  The server answers this
        without checking the password.

        Errors
            ServerUnreachableError  nothing answers at the address, it took
                                    longer than ``timeout_s``, or what
                                    answered is not a sketch2piece server
                                    (the answer is not such a document).
            ServerRefusedError      the server answered with an error.
        """
        return self._guarded(self._health)

    def build(
        self,
        sketch: SketchInput,
        description: str = "",
        *,
        name: str | None = None,
        use_model: bool = True,
        recipe: Mapping[str, Any] | None = None,
        height_mm: float | None = None,
        mesh_step: int | None = None,
        sprites: int | None = None,
        work_size: int | None = None,
        formats: Sequence[str] | None = None,
        wait: bool = True,
    ) -> dict:
        """Send a sketch and get a piece made.

        Inputs
            sketch       the path of a picture file (str or path object), or
                         the bytes of one (bytes / bytearray)
            description  what it shows, as text; "" is allowed
            name         base name for the model files (text).  None = the
                         sketch's file name without its ending, with every
                         character that is not an ASCII letter, digit, '-' or
                         '_' replaced by '_' - leading '_' / '-' dropped and
                         cut to 64 characters so the server accepts it - and
                         "piece" for bytes or when nothing usable is left
            use_model    False = the server's built-in rules for this piece
                         even if the server has a model
            recipe       a recipe (dict) to build from instead of interpreting
            height_mm    the piece's height, a number
            mesh_step    surface coarseness, a whole number
            sprites      directions in the sprite sheet, a whole number; 0 = none
            work_size    working detail in pixels, a whole number
            formats      model formats, a list of "glb" / "stl" / "ply" / "obj"
            wait         True = return when the piece is finished;
                         False = return as soon as the server has accepted it

        The client checks only the TYPES of these; whether a value is in
        range is the server's decision (it answers 400 and names the field).
        Exactly one ``POST /api/pieces`` is sent per call.  Its body is JSON
        with the picture as base64, ``description``, ``name``, ``use_model``
        and ``wait``, plus those of ``recipe`` ... ``formats`` that are not
        None.

        Output - the piece's document, a dict: ``id``, ``name``, ``status``,
        ``files`` (key -> address) and more (PieceDocument in
        contracts/server.yaml).  With ``wait`` True its status is "done": if
        the server answers "not finished yet", the client asks again once a
        second until the piece is done or ``timeout_s``, counted from the
        start of this call, is used up.  With ``wait`` False the document is
        returned as the server gave it, whatever its status.

        Errors
            ClientInputError        sketch is neither a path nor bytes (also
                                    None), the file does not exist, is a
                                    folder or cannot be read, the file or the
                                    bytes are empty; another argument has the
                                    wrong type (a single str for ``formats``
                                    counts as wrong); the recipe cannot be
                                    written as JSON.  Nothing is sent.
            PieceFailedError        the server could not build the piece;
                                    ``.piece`` is its document (status
                                    "failed"), ``.kind`` / ``.message`` say why.
            ServerRefusedError      any other error answer (400 bad value, 401
                                    password, 413 picture too large, 503 busy).
            ServerUnreachableError  no usable answer; also when ``timeout_s``
                                    runs out while waiting - the piece may
                                    still get finished, ask with ``wait``.
        """
        return self._guarded(
            self._build, sketch, description, name, use_model, recipe, height_mm, mesh_step, sprites, work_size,
            formats, wait,
        )

    def get(self, piece_id: str) -> dict:
        """The current document of one piece (any status).

        Inputs
            piece_id  a piece id as the server gave it: the letter p and 16
                      hexadecimal digits

        Output - the piece's document, a dict (see ``build``).

        Errors
            ClientInputError        ``piece_id`` is not a piece id (also None,
                                    empty, wrong type); nothing is sent.
            ServerRefusedError      404 if the server does not know the piece.
            ServerUnreachableError  no usable answer.
        """
        return self._guarded(self._get, piece_id)

    def wait(self, piece_id: str, timeout_s: float = 600.0, poll_s: float = 1.0) -> dict:
        """Keep asking until the piece is finished; return its document.

        Inputs
            piece_id   a piece id
            timeout_s  how long to keep asking in all, seconds (positive number)
            poll_s     pause between two questions, seconds (positive number)

        Asks at once, then every ``poll_s`` seconds, until the status is
        "done" or "failed" or ``timeout_s`` has passed.

        Output - the piece's document with status "done".

        Errors
            ClientInputError        ``piece_id`` is not a piece id, or
                                    ``timeout_s`` / ``poll_s`` is not a
                                    positive, finite number; nothing is sent.
            PieceFailedError        the piece's status is "failed".
            ServerRefusedError      e.g. 404 unknown piece.
            ServerUnreachableError  no usable answer, or ``timeout_s`` passed
                                    before the piece was finished.
        """
        return self._guarded(self._wait, piece_id, timeout_s, poll_s)

    def pieces(self) -> list:
        """Every piece the server knows, newest first.

        Inputs - none.

        Output - a list of piece documents (dicts); empty when the server
        has none.

        Errors: ServerRefusedError (401 ...), ServerUnreachableError.
        """
        return self._guarded(self._pieces)

    def fetch(self, piece_id: str, key: str) -> bytes:
        """The bytes of one file of a finished piece.

        Inputs
            piece_id  a piece id
            key       a key of the document's ``files``: "glb", "stl", "obj",
                      "mtl", "texture", "preview", "viewer", "sprites",
                      "sprites_meta", "recipe" ...

        Output - the file's bytes.

        The client first reads the piece's document, then requests the
        address listed there under ``key`` - but only if that address has
        the form ``/api/pieces/<a piece id>/files/<plain file name>``.

        Errors
            ClientInputError        ``piece_id`` is not a piece id or ``key``
                                    is not text (nothing is sent); the
                                    finished piece has no file under ``key``
                                    (also for "").
            ServerRefusedError      404 unknown piece; 409 if the piece is
                                    not finished - the client raises this
                                    itself when the document says so, since
                                    an unfinished piece lists no files.
            ServerUnreachableError  no usable answer, or the server listed an
                                    address that is not one of its own files.
        """
        return self._guarded(self._fetch, piece_id, key)

    def download(
        self,
        piece_id: str,
        dest_dir: Union[str, os.PathLike],
        keys: Sequence[str] | None = None,
    ) -> dict:
        """Save files of a finished piece into a folder.

        Inputs
            piece_id  a piece id
            dest_dir  folder to write into (text or path object); created,
                      with parents, if missing
            keys      which files: a list of keys of the document's
                      ``files``; None = all of them; an empty list = none

        Output - a dict ``key -> pathlib.Path`` of the files written (each
        path is ``dest_dir`` joined with the file's name).

        Each file is saved under the plain file name the server gave it (the
        part of its address after ``/files/``).  A name that is not a plain
        file name - empty, ``.`` or ``..``, containing a slash, a backslash,
        a colon or control characters (also when spelled with %-codes), or
        one that cannot be a file name on every system (``< > " | ? *``, a
        trailing dot or blank, a device name such as NUL) - is refused with
        ServerUnreachableError.  All wanted names are checked BEFORE the
        first file is fetched, so in that case nothing is written at all, and
        the client can never be made to write outside ``dest_dir``.  Each
        file is written under a temporary name and then renamed, so a failed
        download leaves no half file; files already saved by this call stay.
        Existing files of the same name are replaced.

        Errors
            ClientInputError        ``piece_id`` is not a piece id; ``dest_dir``
                                    is not a path (also None or ""), exists
                                    as a file, cannot be created or written;
                                    ``keys`` is not a list of text (a single
                                    str counts as wrong); the piece has no
                                    file under one of the keys.
            ServerRefusedError      404 unknown piece; 409 piece not finished
                                    (raised by the client from the document,
                                    as in ``fetch``).
            ServerUnreachableError  no usable answer, or a file address / name
                                    the client refuses (see above).
        """
        return self._guarded(self._download, piece_id, dest_dir, keys)

    def bundle(self, piece_id: str) -> bytes:
        """Every file of a finished piece as the bytes of one zip archive.

        Inputs
            piece_id  a piece id

        Output - the bytes of the zip (each file under its plain name).  The
        client hands them on unopened; treat the names inside the archive
        with the same care as any downloaded archive when unpacking.

        Errors
            ClientInputError        ``piece_id`` is not a piece id (also None).
            ServerRefusedError      404 unknown piece, 409 not finished.
            ServerUnreachableError  no usable answer.
        """
        return self._guarded(self._bundle, piece_id)

    def delete(self, piece_id: str) -> None:
        """Remove a finished piece and its files from the server.

        Inputs
            piece_id  a piece id

        Output - None.

        Errors
            ClientInputError        ``piece_id`` is not a piece id (also None).
            ServerRefusedError      404 unknown piece, 409 still being built.
            ServerUnreachableError  no usable answer.
        """
        return self._guarded(self._delete, piece_id)

    # -- items: what a piece wears ------------------------------------------
    def add_item(
        self,
        piece_id: str,
        drawing: SketchInput,
        item_id: str | None = None,
        *,
        placement: str | None = None,
        x: float | None = None,
        y: float | None = None,
        scale: float | None = None,
        rotate_deg: float | None = None,
        flip: bool | None = None,
        thickness: str | None = None,
        hidden: bool | None = None,
    ) -> dict:
        """Put an item (armour, a weapon, a hat ...) on a finished piece.

        Inputs
            piece_id   a piece id as the server gave it
            drawing    the item's picture: the path of a picture file (str or
                       path object), or the bytes of one (bytes / bytearray)
            item_id    the item's name within the piece: 1 to 40 ASCII
                       letters, digits, '-' or '_', the first a letter or
                       digit.  None = the drawing's file name without its
                       ending, with every character that is not an ASCII
                       letter, digit, '-' or '_' replaced by '_' - leading
                       '_' / '-' dropped and cut to 40 characters so the
                       server accepts it - and "item" for bytes or when
                       nothing usable is left
            placement  how it is worn (text): "front" (the server's default),
                       "beside", "behind", "painted" or "erase"
            x, y       where the centre of the drawing goes on the piece's
                       canvas (numbers): 0-1 from left to right and from top
                       to bottom
            scale      height of the drawing as a share of the canvas height
                       (a number)
            rotate_deg clockwise turn in degrees (a number)
            flip       True = mirror the drawing left-to-right
            thickness  "flat", "thin", "normal" or "round" (text)
            hidden     True = keep it with the piece but build without it
            Settings left at None are not sent; the server then uses its
            defaults (drawn where it was drawn, worn in front).

        The client checks only the TYPES of the settings; whether a value is
        one the server knows or is in range is the server's decision (it
        answers 400 and names the field).  Exactly one
        ``POST /api/pieces/<piece id>/items`` is sent per call.  Its body is
        JSON with ``id``, the picture as base64 in ``drawing``, and those of
        the settings that are not None.

        Output - the piece's new document, a dict, once the server has
        rebuilt the piece: status "done", ``revision`` one higher, ``items``
        with the new item at the end.  The addresses in ``files`` are the
        same as before but their content is new - fetch or download them
        again.

        Errors - after any of them the piece on the server is as it was.
            ClientInputError        ``piece_id`` is not a piece id; ``item_id``
                                    is not such a name (also ""); the drawing
                                    is neither a path nor bytes (also None),
                                    the file does not exist, is a folder or
                                    cannot be read, the file or the bytes are
                                    empty; a setting has the wrong type (True
                                    is not a number, 1 is not a flag).
                                    Nothing is sent.
            ServerRefusedError      404 no such piece; 409 with ``.kind``
                                    'ItemExists' (the id is taken),
                                    'TooManyItems', 'Busy' (another change of
                                    this piece is still running - try again),
                                    'NotReady' (the piece is not finished) or
                                    'NotChangeable' (the server no longer has
                                    its drawings); 422 the piece could not be
                                    rebuilt with this item, e.g. the picture
                                    is not a readable picture; 400 a value
                                    the server does not accept; 401 password;
                                    413 picture too large; 503 server busy.
            ServerUnreachableError  no usable answer - also an answer that is
                                    not the document of a finished piece.  If
                                    the request timed out the change may
                                    still have been made: look with ``get``.
        """
        settings = {
            "placement": placement, "x": x, "y": y, "scale": scale, "rotate_deg": rotate_deg, "flip": flip,
            "thickness": thickness, "hidden": hidden,
        }
        return self._guarded(self._add_item, piece_id, drawing, item_id, settings)

    def change_item(
        self,
        piece_id: str,
        item_id: str,
        *,
        drawing: SketchInput | None = None,
        placement: str | None = None,
        x: float | None = None,
        y: float | None = None,
        scale: float | None = None,
        rotate_deg: float | None = None,
        flip: bool | None = None,
        thickness: str | None = None,
        hidden: bool | None = None,
    ) -> dict:
        """Change how an item is worn, or its drawing.

        Inputs
            piece_id   a piece id
            item_id    the item's id as given when it was put on
            drawing    a new picture for the item (path or bytes, as in
                       ``add_item``); None = keep the picture
            placement ... hidden
                       as in ``add_item``; None = leave as it is
        Only what is given changes; everything else stays.  At least one of
        ``drawing`` and the settings must be given.

        Exactly one ``PATCH /api/pieces/<piece id>/items/<item id>`` is sent
        per call; its body is JSON with only what was given (a new drawing as
        base64 in ``drawing``).  Types are checked here, values by the server
        (see ``add_item``).

        Output - the piece's new document, a dict: status "done",
        ``revision`` one higher, the item in ``items`` changed.  Fetch or
        download the files again.

        Errors - after any of them the piece on the server is as it was.
            ClientInputError        nothing to change was given (everything
                                    None); ``piece_id`` is not a piece id;
                                    ``item_id`` is not an item id (also None
                                    or ""); a drawing that is not a readable,
                                    non-empty picture file or bytes; a
                                    setting of the wrong type.  Nothing is
                                    sent.
            ServerRefusedError      404 no such piece, or no such item on it;
                                    409 'Busy', 'NotReady' or 'NotChangeable';
                                    422 the piece could not be rebuilt with
                                    this change; 400, 401, 413, 503 as in
                                    ``add_item``.
            ServerUnreachableError  as in ``add_item``.
        """
        settings = {
            "placement": placement, "x": x, "y": y, "scale": scale, "rotate_deg": rotate_deg, "flip": flip,
            "thickness": thickness, "hidden": hidden,
        }
        return self._guarded(self._change_item, piece_id, item_id, drawing, settings)

    def remove_item(self, piece_id: str, item_id: str) -> dict:
        """Take an item off a piece.

        Inputs
            piece_id  a piece id
            item_id   the item's id as given when it was put on

        Exactly one ``DELETE /api/pieces/<piece id>/items/<item id>`` is
        sent per call (no body).

        Output - the piece's new document, a dict: status "done",
        ``revision`` one higher, the item gone from ``items``.  Fetch or
        download the files again.

        Errors - after any of them the piece on the server is as it was.
            ClientInputError        ``piece_id`` is not a piece id or
                                    ``item_id`` is not an item id (also None
                                    or ""); nothing is sent.
            ServerRefusedError      404 no such piece, or no such item on it;
                                    409 'Busy', 'NotReady' or 'NotChangeable';
                                    422 the piece could not be rebuilt
                                    without the item; 401 password; 503
                                    server busy.
            ServerUnreachableError  as in ``add_item``.
        """
        return self._guarded(self._remove_item, piece_id, item_id)

    # -- behind the public interface -----------------------------------------
    def _guarded(self, work: Any, *args: Any) -> Any:
        """Run one public call so that only ClientErrors come out of it and
        none of them shows the password."""
        problem = None
        try:
            return work(*args)
        except ClientError as exc:
            self._conceal(exc)
            raise
        except Exception as exc:
            problem = "something unexpected went wrong in the sketch2piece client (%s: %s)" % (
                type(exc).__name__,
                _one_line(str(exc), 200),
            )
        raise ServerUnreachableError(_mask(problem, self._token))

    def _conceal(self, exc: ClientError) -> None:
        secret = self._token
        if not secret:
            return
        exc.args = tuple(_mask(arg, secret) if isinstance(arg, str) else arg for arg in exc.args)
        if isinstance(exc, ServerRefusedError):
            exc.kind = _mask(exc.kind, secret)
            exc.message = _mask(exc.message, secret)

    def _not_ours(self, what: str) -> ServerUnreachableError:
        return ServerUnreachableError(
            "%s answered, but not the way a sketch2piece server does (%s) - is the address right?" % (self._url, what)
        )

    def _health(self) -> dict:
        doc = self._ask("GET", "/api/health")
        problem = _health_problem(doc)
        if problem is not None:
            raise self._not_ours(problem)
        return doc

    def _build(
        self, sketch: Any, description: Any, name: Any, use_model: Any, recipe: Any, height_mm: Any, mesh_step: Any,
        sprites: Any, work_size: Any, formats: Any, wait: Any,
    ) -> dict:
        started = time.monotonic()
        request: dict = {
            "sketch": "",
            "description": _checked_text(description, "description"),
            "name": "piece" if name is None else _checked_text(name, "name"),
            "use_model": _checked_flag(use_model, "use_model"),
            "wait": _checked_flag(wait, "wait"),
        }
        if recipe is not None:
            if not isinstance(recipe, collections.abc.Mapping):
                raise ClientInputError("recipe must be a dict, not %s" % _kind(recipe))
            request["recipe"] = dict(recipe)
        if height_mm is not None:
            request["height_mm"] = _checked_number(height_mm, "height_mm")
        if mesh_step is not None:
            request["mesh_step"] = _checked_whole(mesh_step, "mesh_step")
        if sprites is not None:
            request["sprites"] = _checked_whole(sprites, "sprites")
        if work_size is not None:
            request["work_size"] = _checked_whole(work_size, "work_size")
        if formats is not None:
            request["formats"] = _checked_texts(formats, "formats")
        picture, default_name = _read_sketch(sketch)
        if name is None:
            request["name"] = default_name
        request["sketch"] = base64.b64encode(picture).decode("ascii")
        body = None
        try:
            body = json.dumps(request, allow_nan=False, default=_plain_json).encode("ascii")
        except Exception:  # only the recipe can hold something that is not JSON data
            body = None
        if body is None:
            raise ClientInputError(
                "recipe cannot be written as JSON: it may hold only dicts, lists, text, ordinary numbers, "
                "True / False and None"
            )
        deadline = started + self._timeout_s
        doc = self._piece(self._ask("POST", "/api/pieces", body=body, expect=(200, 201, 202), deadline=deadline))
        if not wait:
            return doc
        return self._until_finished(doc["id"], deadline, _POLL_S, self._timeout_s, first=doc)

    def _get(self, piece_id: Any, deadline: Optional[float] = None) -> dict:
        return self._piece(self._ask("GET", "/api/pieces/" + _checked_id(piece_id), deadline=deadline))

    def _wait(self, piece_id: Any, timeout_s: Any, poll_s: Any) -> dict:
        started = time.monotonic()
        piece_id = _checked_id(piece_id)
        patience = _positive_seconds(timeout_s, "timeout_s")
        pause = _positive_seconds(poll_s, "poll_s")
        return self._until_finished(piece_id, started + patience, pause, patience)

    def _until_finished(
        self, piece_id: str, deadline: float, poll_s: float, patience_s: float, first: Optional[dict] = None
    ) -> dict:
        """Ask for the piece's document until it is "done" (returned) or
        "failed" (PieceFailedError) or ``deadline`` has come."""
        doc = first
        while True:
            if doc is None:
                doc = self._get(piece_id, deadline)
            status = doc["status"]
            if status == "done":
                return doc
            if status == "failed":
                raise self._failed(doc)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_s, remaining, _LONGEST_SOCKET_WAIT_S))
            if time.monotonic() >= deadline:
                break
            doc = None
        raise ServerUnreachableError(
            "piece %s was not finished after %g seconds (last seen: %s); it may still be building on %s - "
            "ask again later with wait() or get()" % (piece_id, patience_s, status, self._url)
        )

    def _pieces(self) -> list:
        doc = self._ask("GET", "/api/pieces")
        if not isinstance(doc, dict) or not isinstance(doc.get("pieces"), list):
            raise self._not_ours("the list of pieces has no 'pieces' list")
        for piece in doc["pieces"]:
            self._piece(piece)
        return doc["pieces"]

    def _fetch(self, piece_id: Any, key: Any) -> bytes:
        _checked_id(piece_id)
        _checked_text(key, "key")
        files = self._files_of(self._get(piece_id))
        self._require_keys(files, [key])
        wire, _name = self._file_address(key, files[key])
        return self._bytes(wire)

    def _download(self, piece_id: Any, dest_dir: Any, keys: Any) -> dict:
        _checked_id(piece_id)
        folder = _checked_folder(dest_dir)
        wanted = None if keys is None else _checked_texts(keys, "keys")
        files = self._files_of(self._get(piece_id))
        if wanted is None:
            wanted = list(files)
        wanted = list(dict.fromkeys(wanted))  # each key once, in the order asked
        self._require_keys(files, wanted)
        # Every address and name is checked before anything is fetched or written.
        plan = [(key,) + self._file_address(key, files[key]) for key in wanted]
        _make_folder(folder)
        saved = {}
        for key, wire, name in plan:
            saved[key] = _save(folder, name, self._bytes(wire))
        return saved

    def _bundle(self, piece_id: Any) -> bytes:
        data = self._bytes("/api/pieces/%s/bundle.zip" % _checked_id(piece_id))
        if not data:
            raise self._not_ours("an empty answer where a zip archive was due")
        return data

    def _delete(self, piece_id: Any) -> None:
        status, data = self._exchange("DELETE", "/api/pieces/" + _checked_id(piece_id), None, "application/json", None)
        self._check_status(status, data, (204, 200))
        return None

    def _add_item(self, piece_id: Any, drawing: Any, item_id: Any, settings: Mapping[str, Any]) -> dict:
        piece = _checked_id(piece_id)
        request: dict = {"id": "", "drawing": ""}
        if item_id is not None:
            request["id"] = _checked_item_id(item_id)
        request.update(_item_settings(settings))
        picture, path = _read_picture(drawing, "drawing")
        if item_id is None:
            request["id"] = "item" if path is None else _default_item_id(path)
        request["drawing"] = base64.b64encode(picture).decode("ascii")
        return self._changed(
            self._ask("POST", "/api/pieces/%s/items" % piece, body=_item_body(request), expect=(200, 201))
        )

    def _change_item(self, piece_id: Any, item_id: Any, drawing: Any, settings: Mapping[str, Any]) -> dict:
        piece = _checked_id(piece_id)
        item = _checked_item_id(item_id)
        given = _item_settings(settings)
        request: dict = {}
        if drawing is not None:
            picture, _path = _read_picture(drawing, "drawing")
            request["drawing"] = base64.b64encode(picture).decode("ascii")
        request.update(given)
        if not request:
            raise ClientInputError(
                "change_item was given nothing to change: pass a new drawing or at least one of placement, x, y, "
                "scale, rotate_deg, flip, thickness, hidden"
            )
        return self._changed(
            self._ask("PATCH", "/api/pieces/%s/items/%s" % (piece, item), body=_item_body(request))
        )

    def _remove_item(self, piece_id: Any, item_id: Any) -> dict:
        piece = _checked_id(piece_id)
        item = _checked_item_id(item_id)
        return self._changed(self._ask("DELETE", "/api/pieces/%s/items/%s" % (piece, item)))

    # -- what the server's answers mean ------------------------------------
    def _piece(self, doc: Any) -> dict:
        """``doc`` if it is a piece's document - else ServerUnreachableError."""
        problem = _piece_problem(doc)
        if problem is not None:
            raise self._not_ours(problem)
        return doc

    def _changed(self, doc: Any) -> dict:
        """The answer to a change of a piece's items: the document of the
        rebuilt piece.  The server answers a change only when the rebuild has
        ended, and a change that did not work leaves the piece finished as it
        was - so anything but the document of a finished piece is not what a
        sketch2piece server sends.  (A document that says "failed" raises
        PieceFailedError, as it does everywhere else.)"""
        doc = self._piece(doc)
        if doc["status"] == "failed":
            raise self._failed(doc)
        if doc["status"] != "done":
            raise self._not_ours(
                "the answer to a change must be the finished piece, but its status is '%s'" % doc["status"]
            )
        return doc

    def _failed(self, doc: dict, status: Optional[int] = None) -> PieceFailedError:
        """The error for a piece whose document says "failed".  ``status`` is
        the HTTP status the document came with; when it came in an ordinary
        answer to a later question, the status the server gives a failed
        build is used: 500 for 'InternalError', else 422.

        ``kind`` and ``message`` are the server's own, passed on exactly as
        given - also when they are empty or odd.  Only a "failed" document
        with no error entry at all gets the client's own wording."""
        error = doc.get("error")
        if _error_problem(error) is None:
            kind, message = error["kind"], error["message"]
        else:
            kind, message = "PieceFailed", "The server could not build the piece and gave no reason."
        if status is None:
            status = 500 if kind == "InternalError" else 422
        return PieceFailedError(status, kind, message, doc)

    def _files_of(self, doc: dict) -> dict:
        """The ``files`` of a finished piece.  For a piece that is not "done"
        the client raises the server's own refusal (409) itself: such a piece
        lists no files, so there is no address to ask."""
        if doc["status"] != "done":
            raise ServerRefusedError(
                409, "NotReady", "The piece is not finished (its status is '%s'), so it has no files." % doc["status"]
            )
        return doc.get("files") or {}

    def _require_keys(self, files: dict, keys: Sequence[str]) -> None:
        for key in keys:
            if key not in files:
                raise ClientInputError(
                    "the piece has no file under %s; it has: %s" % (_short(key, 60), ", ".join(sorted(files)) or "none")
                )

    def _file_address(self, key: str, address: Any) -> Tuple[str, str]:
        """Check one entry of a document's ``files`` (K4, K10).  Returns the
        address path to request and the plain file name to save under."""
        if not isinstance(address, str) or not address.startswith("/api/pieces/"):
            raise ServerUnreachableError(
                "%s listed an address for %s that is not one of its own pieces (%s) - refused"
                % (self._url, _short(key, 60), _short(address, 80))
            )
        match = _FILE_ADDRESS_RE.fullmatch(address)
        if match is None:
            raise ServerUnreachableError(
                "%s listed an address for %s that is not a piece's file (%s) - refused"
                % (self._url, _short(key, 60), _short(address, 80))
            )
        name = None
        try:
            name = urllib.parse.unquote(match.group(1), errors="strict")
        except Exception:
            name = None
        problem = "it is not valid text" if name is None else _file_name_problem(name)
        wire = None
        if problem is None:
            try:
                wire = address[: match.start(1)] + urllib.parse.quote(name, safe="")
            except Exception:
                problem = "it is not valid text"
        if problem is not None or wire is None:
            raise ServerUnreachableError(
                "%s named the file for %s in a way that is not a plain file name (%s: %s) - refused, "
                "nothing was written" % (self._url, _short(key, 60), _short(match.group(1), 80), problem)
            )
        return wire, name

    # -- talking to the server ----------------------------------------------
    def _ask(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        expect: Tuple[int, ...] = (200,),
        deadline: Optional[float] = None,
    ) -> Any:
        """One request whose answer is due as JSON.  Returns the parsed value."""
        status, data = self._exchange(method, path, body, "application/json", deadline)
        self._check_status(status, data, expect)
        is_json, value = _parse_json(data)
        if not is_json:
            raise self._not_ours("the answer is not JSON")
        return value

    def _bytes(self, path: str) -> bytes:
        """One GET whose answer is a file.  Returns its bytes."""
        status, data = self._exchange("GET", path, None, "*/*", None)
        self._check_status(status, data, (200,))
        return data

    def _check_status(self, status: int, data: bytes, expect: Tuple[int, ...]) -> None:
        """Nothing if ``status`` is one of ``expect``; otherwise the fitting error."""
        if status in expect:
            return
        if 300 <= status < 400:
            raise ServerUnreachableError(
                "%s sent the request on to another address (status %d); this client does not follow "
                "redirects - use the server's own address" % (self._url, status)
            )
        if status < 400:
            raise self._not_ours("unexpected status %d" % status)
        is_json, doc = _parse_json(data)
        if is_json and isinstance(doc, dict):
            # 422 / 500 after a build: the body is the failed piece's document.
            if doc.get("status") == "failed" and _piece_problem(doc) is None:
                raise self._failed(doc, status)
            error = doc.get("error")
            if _error_problem(error) is None:
                raise ServerRefusedError(status, error["kind"], error["message"])
        raise self._not_ours("status %d without a sketch2piece error document" % status)

    def _exchange(
        self, method: str, path: str, body: Optional[bytes], accept: str, deadline: Optional[float]
    ) -> Tuple[int, bytes]:
        """Send one request to the server and read its whole answer.

        Returns (status code, body).  ``deadline`` (a ``time.monotonic``
        value, as the waiting loops use) can shorten the time allowed below
        ``timeout_s``.  Every failure to get an answer becomes a
        ServerUnreachableError whose text is written here - the underlying
        exception is not chained, so nothing a misbehaving server sent can
        ride along unseen."""
        if self._token is not None and self._authorization is None:
            raise ClientInputError(
                "the password holds line breaks or other control characters and cannot be sent in a request"
            )
        limit = MAX_DOWNLOAD_BYTES  # read now, so a changed module value takes effect
        allowed = self._timeout_s
        if deadline is not None:
            allowed = min(allowed, deadline - time.monotonic())
        # The request itself is timed with the finest clock there is: on some systems
        # time.monotonic only moves every 16 ms, too coarse for a short time limit.
        ends = time.perf_counter() + allowed
        problem = None
        try:
            return self._talk(method, path, body, accept, ends, limit)
        except ClientError:
            raise
        except Exception as exc:
            problem = self._explain(exc, max(allowed, 0.0), body)
        raise ServerUnreachableError(problem)

    def _talk(
        self, method: str, path: str, body: Optional[bytes], accept: str, ends: float, limit: int
    ) -> Tuple[int, bytes]:
        """The network part of ``_exchange``; may raise anything.  ``ends`` is
        the request's deadline as a ``time.perf_counter`` value."""
        headers: dict = {"Accept": accept, "User-Agent": _USER_AGENT, "Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        if self._authorization is not None:
            headers["Authorization"] = self._authorization
        remaining = ends - time.perf_counter()
        if remaining <= 0:
            raise socket.timeout("timed out")
        connect_wait = min(remaining, _LONGEST_SOCKET_WAIT_S)
        # http.client talks straight to the host: no proxy, no redirect following.
        if self._secure:
            import ssl  # only needed for https addresses

            connection = http.client.HTTPSConnection(
                self._host, self._port, timeout=connect_wait, context=ssl.create_default_context()
            )
        else:
            connection = http.client.HTTPConnection(self._host, self._port, timeout=connect_wait)
        response = None
        try:
            connection.connect()
            guard = _DeadlineSocket(connection.sock, ends)
            connection.sock = guard
            broke_while_sending = None
            try:
                connection.putrequest(method, path)  # adds Host and "Accept-Encoding: identity"
                for header, value in headers.items():
                    connection.putheader(header, value)
                connection.endheaders()
                if body is not None:
                    # A server may refuse on the head of the request alone (wrong password,
                    # picture too large) and hang up.  If the body is sent regardless, the
                    # system can throw that answer away before it is read - so give the
                    # server a moment to speak first.  (Not for https: there the socket can
                    # hold housekeeping data that is not an answer.)
                    if self._secure or not guard.answered_within(_EARLY_ANSWER_WAIT_S):
                        connection.send(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
                # The server stopped reading; it may still have answered - try to read that.
                broke_while_sending = exc
            try:
                response = connection.getresponse()
            except Exception:
                if broke_while_sending is not None:
                    raise broke_while_sending
                raise
            if not guard.head_complete:
                raise http.client.IncompleteRead(b"")  # the connection ended inside the answer's head
            answer = response.status, _read_all(response, limit)
            if time.perf_counter() > ends:
                raise socket.timeout("timed out")  # complete, but later than allowed
            return answer
        finally:
            for closable in (response, connection):
                if closable is not None:
                    try:
                        closable.close()
                    except Exception:
                        pass

    def _explain(self, exc: Exception, allowed_s: float, body: Optional[bytes]) -> str:
        """A plain sentence for a failed request."""
        where = self._url
        detail = _one_line("%s: %s" % (type(exc).__name__, exc))
        if isinstance(exc, (socket.timeout, TimeoutError)):
            return (
                "no answer from %s within %.3g seconds - is the server running and reachable, or still busy?"
                % (where, allowed_s)
            )
        if isinstance(exc, ConnectionRefusedError):
            return (
                "nothing is listening at %s (connection refused) - is the server running, was it started with "
                "--host 0.0.0.0 if it is on another computer, and is the port right (8765 unless changed)?" % where
            )
        if isinstance(exc, socket.gaierror):
            return "the computer named in %s could not be found on this network (%s)" % (where, detail)
        if isinstance(exc, http.client.RemoteDisconnected):
            return "%s closed the connection without answering - is that a sketch2piece server?" % where
        if isinstance(exc, ConnectionError):
            hint = ""
            if body is not None and len(body) > 1024 * 1024:
                hint = " - the picture may be larger than the server accepts"
            return "the connection to %s broke off (%s)%s" % (where, detail, hint)
        ssl_module = sys.modules.get("ssl")
        if ssl_module is not None and isinstance(exc, ssl_module.SSLError):
            return (
                "no secure (https) connection to %s could be set up (%s) - a sketch2piece server itself speaks "
                "http://" % (where, detail)
            )
        if isinstance(exc, http.client.IncompleteRead):
            return "the answer from %s was cut off" % where
        if isinstance(exc, http.client.HTTPException):
            return "%s answered, but not the way a web server does (%s) - is the address right?" % (where, detail)
        if isinstance(exc, OSError):
            return "could not reach %s (%s) - is the address right and the server running?" % (where, detail)
        return "could not talk to %s (%s)" % (where, detail)


# --------------------------------------------------------------------------
# Run as a program: build one piece and save its files
# --------------------------------------------------------------------------
def _main(argv: Optional[Sequence[str]] = None) -> int:
    """``URL SKETCH [DESCRIPTION] [OUT_DIR]``: build one piece on the server
    at URL and save all its files into OUT_DIR (default: the current folder).
    The password, if the server wants one, is read from SKETCH2PIECE_TOKEN.
    Returns 0 when it worked and 1 (with one line on standard error) when not."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="sketch2piece-client",
        description="Build one piece on a sketch2piece server and save its files - a quick test from another machine.",
    )
    parser.add_argument("url", help="the server's address, e.g. http://192.168.1.50:8765")
    parser.add_argument("sketch", help="the picture file to send")
    parser.add_argument("description", nargs="?", default="", help="what the sketch shows")
    parser.add_argument("out_dir", nargs="?", default=".", help="folder for the files (default: here)")
    options = parser.parse_args(argv)
    try:
        client = Client(options.url)
        health = client.health()
        password = "required" if health["auth_required"] else "not required"
        print("server %s: version %s, model %s, password %s" % (client.url, health["version"], health["model"], password))
        piece = client.build(options.sketch, options.description)
        print("piece %s (%s) is %s" % (piece["id"], piece["name"], piece["status"]))
        saved = client.download(piece["id"], options.out_dir)
    except ClientError as exc:
        print("sketch2piece client: %s" % exc, file=sys.stderr)
        return 1
    for key in sorted(saved):
        print("  %-14s %s" % (key, saved[key]))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
