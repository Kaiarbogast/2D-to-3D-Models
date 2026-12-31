"""The pieces the server knows, and the queue that builds them (private).

This is everything that is not web traffic: the table of pieces, the folder
each one lives in, the workers that call the pipeline, changing what a piece
wears, tidying up old pieces, reading pieces back after a restart, and
handing out a piece's files.

What is kept where (one folder per piece, ``<data folder>/<piece id>``)
    piece.json            the piece's document - what callers are told
    r<revision>/          the files of the piece as it is now: the ONLY
                          place a file is ever handed out from
    drawings/base         the drawing the piece was made from
    drawings/item-<id>    one drawing per item the piece wears
    base_recipe.json      the piece's own recipe, reused when items change
    build_settings.json   how the piece was asked for (description, size ...)
    .sketch2piece         an empty marker: "the server made this folder"

Rules of the house
    * A piece's folder is always ``<data folder>/<piece id>`` - an id the
      server made up itself.  No other folder is ever created or removed.
    * A file is only ever opened by looking its name up in the piece's own
      table of files (built from what the build reported, or from the saved
      ``piece.json`` after a restart), and only if it then really sits
      directly in ``<piece folder>/r<revision>``.  A name from a caller is
      never joined onto a folder.
    * THE DRAWINGS ARE PRIVATE.  Nothing under ``drawings/`` is in any table
      of files, so no address and no zip can reach it; the check above would
      refuse it even if it were.  They are removed with the piece, and an
      item's drawing is removed when the item is taken off or its drawing is
      replaced.
    * An item id becomes part of a file name (``item-<id>``) only after it
      has passed the contract's rule for item ids.
    * A recipe sent with a request lives in a temporary folder outside the
      data folder and is removed as soon as the build ends.
    * NO DRAWING OUTLIVES ITS PIECE (S14).  The marker goes into a piece's
      folder the moment the folder is created, before the drawing, and is
      the last thing to leave it.  On start, a folder named like a piece id
      that carries the marker but holds no record that says the piece is
      finished - what a piece that was still being made leaves behind when
      the server is stopped or killed - is removed with everything in it.  A
      folder WITHOUT the marker is never removed on start, whatever is in it.
    * A FINISHED PIECE IS NEVER REMOVED ON A GUESS (S14).  A ``piece.json``
      that reads as a JSON object whose ``"status"`` is ``"done"`` or
      ``"failed"`` says the piece is finished, whether or not the rest of it
      is a document this version can use.  A marked folder with such a
      record that cannot be taken in, or with a record that cannot be read
      at that moment, is left exactly as it is and is not listed.
    * A folder is always taken apart in the same order: the piece's record
      first, then the drawings and the settings (the player's own picture
      and words), then the rest, the marker last.  Whatever
      interrupts that - a file some other program holds open, the power
      going - leaves a folder that still carries the marker and holds no
      finished piece, so the next try or the next start finishes the job.
      A link inside a folder is removed as a link; what it points at is
      never touched.

A file held for a moment is not a failure (S21)
    On Windows an antivirus program or the search index often opens a file
    the instant it has been written; for that instant the file cannot be
    replaced, renamed or removed.  Wherever the server saves one of its own
    small files - a piece's record, its settings, its base recipe, an item's
    drawing - and wherever a held file would otherwise make a request fail
    (putting a drawing back after a change that did not happen, clearing the
    folder a change is about to build into, reading the settings, reading
    the records on start), it tries again with short pauses for up to
    ``SAVE_RETRY_SECONDS`` before giving up (``_patiently``, ``_try_file``).
    * What counts as "held": the errors Windows gives for it - "access
      denied" and "in use by another process" (``PermissionError``) - and a
      few "busy" error numbers (``_is_held``).  Not waited for: a folder
      that is missing, a folder sitting where the file should be, a file
      marked read-only, a full disk - none of them goes away by waiting.
    * The first pause is a hundredth of a second and the pauses grow to a
      tenth, so a file that is let go at once costs next to nothing.
    * The waiting is done without holding the lock of the table of pieces,
      so other pieces are answered meanwhile; the one lock that belongs to a
      single piece's files is only ever held for one try.
    * When a save is given up, its temporary file is removed again.
    * DONE MEANS SAVED.  A piece is never called DONE unless its record is
      on disk.  When the record of a NEW piece cannot be saved, the piece
      FAILS ('InternalError') although its build succeeded; it then has no
      record at all, so its folder goes with the piece, or on the next start
      like an unfinished piece's.  When the record of a CHANGE cannot be
      saved, the change has not happened: the piece is exactly as it was.

One place per piece
    Everything about a piece hangs on its ``_Piece`` record: the document,
    the folder, the table of files and the lock for its files.  A build is a
    ``_Job`` that goes into the one queue and is run by a worker.  There are
    two kinds: the FIRST build of a new piece (``submit`` -> ``_run`` ->
    ``_finish``) and the REBUILD after a change of its items
    (``add_item`` / ``modify_item`` / ``remove_item`` -> ``_run_change`` ->
    ``_finish_change``).  Two things can never happen to the same piece at
    once: its status says whether its first build is waiting or running, and
    its ``changing`` mark - set and cleared under the store's lock - is held
    from the moment a change is accepted until it has ended.  A second
    change, removing the piece and tidying it away are all refused or put
    off while the mark is set.

How a change stays safe
    While a change is rebuilt the piece answers exactly as before (S22): the
    new files go into a new folder ``r<N>`` and the old document and table
    stay in place.  Only when the new revision is complete - built, described
    and saved as ``piece.json`` - are document and table switched, together,
    under the lock.  After that (or after a failure) ``_settle`` makes the
    folder agree with the document again: revision folders other than the
    current one go, a drawing that belongs to no item goes, and a drawing
    that was put aside for a change that did not happen comes back.  The same
    routine runs when a piece is read back after a restart, so a change cut
    short by a crash leaves the piece as it was before it (S14).

A rebuild that outlives its server
    A build cannot be interrupted.  ``stop`` waits a few seconds for running
    builds, and then for whatever has ended to be written down; a build that
    is still running after that is abandoned and its result thrown away when
    it returns.  If another server is started on the same data folder in the
    same program meanwhile, the abandoned rebuild must not disturb it: the
    piece it is rebuilding cannot be changed, removed or tidied away by any
    server until it has returned (``_REBUILDING``), and what it leaves behind
    is cleared by the server that looks after the folder now, not by the one
    that was stopped (``_KEEPERS``).
"""

from __future__ import annotations

import collections
import errno
import json
import math
import os
import secrets
import shutil
import stat
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import IO, Any, Callable, Literal, Mapping

from pydantic import Field

from contracts.common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError
from contracts.export import ExportFormat
from contracts.interpret import ModelConfig
from contracts.items import (
    MAX_ITEMS,
    Item,
    ItemExistsError,
    ItemNotFoundError,
    ItemsInputError,
    Outfit,
    TooManyItemsError,
)
from contracts.pipeline import BuildReport, BuildRequest, RecipeOrigin
from contracts.recipe import Recipe
from contracts.server import (
    DRAWINGS_DIR,
    HIDDEN_FILE_KEYS,
    PIECE_DOCUMENT_FILE,
    SAVE_RETRY_SECONDS,
    ItemChange,
    ItemRequest,
    PieceDocument,
    PieceError,
    PieceRequest,
    PieceStatus,
    ServerConfig,
    ServerStartError,
)
from contracts.sketch import SketchOptions

from ._common import (
    BASE_DRAWING,
    BASE_RECIPE,
    CHUNK,
    ITEM_BACKUP_RE,
    ITEM_FILE_RE,
    MARKER,
    MAX_DOCUMENT_BYTES,
    NEVER_SERVED_NAMES,
    PIECE_ID_RE,
    REVISION_DIR_RE,
    SETTINGS_FILE,
    SPOOL_BYTES,
    Scrubber,
    is_item_id,
    is_servable_name,
    item_drawing_name,
    micros_to_text,
    now_micros,
    printable,
    revision_dir_name,
    text_to_micros,
)

_INTERNAL_MESSAGE = (
    "Something unexpected went wrong on the server while building this piece. "
    "The person running the server can see a note about it in the server's window."
)
_INTERNAL_CHANGE = (
    "Something unexpected went wrong on the server while changing this piece; it is as it was before. "
    "The person running the server can see a note about it in the server's window."
)
_NO_PIECE = "There is no piece with this id on this server."
_NO_ITEM = "This piece has no item of that name."
_NOT_CHANGEABLE = (
    "The server no longer has the drawings this piece was made from, so it cannot be changed. "
    "Make the piece again."
)
_FINISHED = (PieceStatus.DONE, PieceStatus.FAILED)
_FINISHED_WORDS = frozenset(status.value for status in _FINISHED)
"""What the ``"status"`` of a ``piece.json`` reads when the piece is finished."""
# What a folder named like a piece id, found in the data folder, turns out to
# be when it is not a piece this server can take in (S14):
_UNFINISHED = "unfinished"
"""Carries the marker and has no record that says the piece is finished: what
a piece still being made left behind.  The only kind that is ever removed."""
_SAYS_FINISHED = "says finished"
"""Carries the marker and its record says the piece is finished: left alone."""
_UNREADABLE = "unreadable"
"""Carries the marker but what its record says could not be found out just
now: left alone."""
_NOT_OURS = "not ours"
"""No marker, or not a real folder: ignored."""
_SWEEP_SECONDS = 1.0
"""How often an idle worker tries again to remove an old revision's folder
that could not be removed when it was replaced (a file in it was in use)."""
_RECORDING_PATIENCE_S = 2 * SAVE_RETRY_SECONDS + 4.0
"""How long ``stop`` waits, beyond its patience with running builds, for a
build that HAS ended to be written down - a moment of disk work, or, when
another program holds the files, at most two rounds of ``SAVE_RETRY_SECONDS``
(the record, and the recipe or the folder's tidying)."""
_QUICK_PATIENCE_S = 0.3
"""How long a small file operation is tried again when nothing asks for more
(tidying on start, sweeping): as long as it always was."""
_PAUSE_FIRST_S = 0.01
_PAUSE_MOST_S = 0.1
"""The pauses between tries at a file another program holds: they start at
the first value and double up to the second, so that a file let go at once
costs next to nothing and a file held for seconds is not hammered."""
_HELD_WINERRORS = frozenset({5, 32, 33})
"""Windows' own numbers for "access denied", "in use by another process" and
"another process has locked a part of the file"."""
_HELD_ERRNOS = frozenset(
    number
    for number in (
        errno.EACCES,
        errno.EPERM,
        errno.EBUSY,
        getattr(errno, "ETXTBSY", None),
        errno.EAGAIN,
    )
    if number is not None
)
"""Error numbers that say "busy" or "not allowed just now"."""
_isjunction = getattr(os.path, "isjunction", lambda path: False)

# A rebuild cannot be interrupted.  When a server is stopped in the middle of
# one, the rebuild goes on for a while in the background, and another server
# may be started on the same data folder in the same program before it has
# ended.  These two tables make sure such a late rebuild never disturbs the
# pieces of the server that came after it:
#   * the server that read a data folder last is the one that looks after it;
#     a late rebuild of an earlier server tidies nothing there any more;
#   * while a rebuild of a piece is still running - whichever server started
#     it - that piece is not changed, removed or tidied away by any server.
_REGISTRY_LOCK = threading.Lock()
_KEEPERS: dict[str, object] = {}
_REBUILDING: dict[tuple[str, str], int] = {}


def _folder_key(path: object) -> str:
    """One spelling for a data folder, whatever way it was written."""
    text = os.fspath(path)  # type: ignore[arg-type]
    try:
        return os.path.normcase(os.path.realpath(text))
    except (OSError, ValueError):
        return os.path.normcase(os.path.abspath(text))

Wardrobe = Callable[[], tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]]
"""Gives the three public functions of the items module, in this order:
``add_item``, ``modify_item``, ``remove_item`` (contracts/items.py)."""


class StoreBusy(Exception):
    """Too many requests are already waiting (S11).  ``retry_after`` is the
    number of seconds a caller is advised to wait."""

    def __init__(self, retry_after: int) -> None:
        super().__init__("busy")
        self.retry_after = retry_after


class StoreStopping(Exception):
    """The server is shutting down and takes no new work."""


class StoreFailure(Exception):
    """The server could not set a piece or a change up (a folder or a file
    could not be written).  Nothing of the request is left behind."""


class ChangeRefused(Exception):
    """A change of a piece's items is refused (S23).  ``status`` is the web
    status code, ``kind`` the short error name and ``message`` one or two
    plain sentences.  Nothing has been changed."""

    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(kind)
        self.status = status
        self.kind = kind
        self.message = message


class _Settings(ContractModel):
    """The private ``build_settings.json``: what the request that made a
    piece asked for, so that a rebuild asks for the same (S20)."""

    version: Literal[1] = 1
    name: str = Field("piece", pattern=SAFE_NAME_PATTERN)
    description: str = Field("", max_length=10_000)
    height_mm: float | None = Field(None, ge=5.0, le=500.0)
    mesh_step: int | None = Field(None, ge=1, le=8)
    sprites: int | None = Field(None, ge=0, le=64)
    work_size: int | None = Field(None, ge=16, le=512)
    formats: tuple[ExportFormat, ...] | None = None


class _Piece:
    """What the server remembers about one piece."""

    __slots__ = (
        "id", "name", "folder", "status", "doc", "files", "created_key", "finish_key",
        "http_status", "announced", "finalising", "dropped", "removed", "changing", "io_lock",
    )

    def __init__(self, piece_id: str, name: str, folder: Path, doc: PieceDocument, created_key: tuple) -> None:
        self.id = piece_id
        self.name = name
        self.folder = folder
        self.status = doc.status
        self.doc = doc
        self.files: dict[str, str] = {}
        """plain file name -> path on disk, always inside the folder of the
        document's revision; filled when the piece is DONE and replaced,
        together with ``doc``, when a change has been rebuilt."""
        self.created_key = created_key
        self.finish_key: tuple = ()
        self.http_status = 201
        """What a waiting ``POST`` answers once the piece has ended."""
        self.announced = False
        """True once the piece has ended AND everything that goes with it
        (saving, tidying up) is finished, so waiting callers may be told."""
        self.finalising = False
        self.dropped = False
        """True when the piece will never be finished (the server stopped)."""
        self.removed = False
        self.changing = False
        """True from the moment a change of the piece's items is accepted
        until it has ended.  While it is set the piece is not changed a
        second time, not removed and not tidied away."""
        self.io_lock = threading.Lock()
        """Held while one of the piece's files is being copied for a caller
        or one of its folders is being removed, so that the two never overlap
        (Windows cannot delete a file that is open)."""


class _Change:
    """One accepted change of a piece's items, from acceptance to its end.
    The request that asked for it waits on this."""

    __slots__ = ("piece", "outfit", "done", "finalising", "dropped", "status", "document", "error")

    def __init__(self, piece: _Piece, outfit: Outfit) -> None:
        self.piece = piece
        self.outfit = outfit
        """What the piece wears if the change succeeds."""
        self.done = False
        self.finalising = False
        self.dropped = False
        """True when the change will never be finished (the server stopped)."""
        self.status = 0
        self.document: PieceDocument | None = None
        self.error: PieceError | None = None


class _Plan:
    """What a change request asks for, already checked by the contract's
    models: ``kind`` is 'add', 'modify' or 'remove'."""

    __slots__ = ("kind", "item_id", "item", "fields", "drawing")

    def __init__(
        self,
        kind: str,
        item_id: str,
        item: Item | None = None,
        fields: Mapping[str, Any] | None = None,
        drawing: bytes | None = None,
    ) -> None:
        self.kind = kind
        self.item_id = item_id
        self.item = item
        self.fields = dict(fields or {})
        self.drawing = drawing


class _Job:
    """One waiting build.  For the first build of a piece: where a sent
    recipe was parked and the request's settings.  For a rebuild: the ready
    BuildRequest and the change it belongs to."""

    __slots__ = (
        "piece", "tmp_dir", "sketch", "recipe_file", "settings", "use_model", "clean", "change", "request", "notes",
        "marked",
    )

    def __init__(self, piece: _Piece, clean: Callable[[object], str]) -> None:
        self.piece = piece
        self.clean = clean
        """Takes the server's folders out of a text (S12): the whole path of
        this job's drawings and temporary files becomes ``<server>``, and so
        does the path of the data folder wherever it starts a longer path."""
        self.tmp_dir: str | None = None
        self.sketch: Path | None = None
        self.recipe_file: str | None = None
        self.settings: _Settings | None = None
        self.use_model = True
        self.change: _Change | None = None
        self.request: BuildRequest | None = None
        self.notes: tuple[str, ...] = ()
        self.marked = False
        """True while this job's rebuild is entered in ``_REBUILDING``."""


def _remove_quietly(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)


def _force_remove(function, path, problem) -> None:
    """Second try for a file that is marked read-only.  Never for a link:
    changing a link's permissions would change what it points at."""
    if _is_link(os.fspath(path)):
        raise problem if isinstance(problem, BaseException) else problem[1]
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    function(path)


def _rmtree(path: str) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_force_remove)
    else:  # pragma: no cover - older Pythons
        shutil.rmtree(path, onerror=_force_remove)


def _is_link(path: str) -> bool:
    return os.path.islink(path) or bool(_isjunction(path))


def _is_plain_dir(path: object) -> bool:
    """True when ``path`` is a real folder - not a link or a junction to one."""
    text = os.fspath(path)  # type: ignore[arg-type]
    try:
        return not _is_link(text) and stat.S_ISDIR(os.lstat(text).st_mode)
    except (OSError, ValueError):
        return False


def _is_plain_file(path: object) -> bool:
    """True when ``path`` is a real file - not a link, not a folder."""
    text = os.fspath(path)  # type: ignore[arg-type]
    try:
        return not _is_link(text) and stat.S_ISREG(os.lstat(text).st_mode)
    except (OSError, ValueError):
        return False


def _says_finished(raw: object) -> bool | None:
    """Does this content of a ``piece.json`` say that the piece is finished
    (S14: "a finished piece is never removed on a guess")?

    Input: the bytes (or text) of the file.

    True   it reads as a JSON object whose ``"status"`` is ``"done"`` or
           ``"failed"`` - whatever else is or is not in it, and whether or
           not it is a piece document this version of the program can use
    False  it is empty, is not JSON, is JSON but not an object (a list, a
           text, a number ...), or is an object whose ``"status"`` is
           missing, is not a text, or is any other text (``"queued"``,
           ``"running"``, another spelling)
    None   it could not be found out (not bytes or text at all, or something
           this program cannot take apart, such as a value nested thousands
           deep): the caller must leave the folder alone

    When a name is given twice in the object, the last one counts, as
    everywhere else a ``piece.json`` is read.  Never raises.
    """
    if not isinstance(raw, (bytes, bytearray, str)):
        return None
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    except Exception:
        return None
    if not isinstance(value, dict):
        return False
    status = value.get("status")
    return isinstance(status, str) and status in _FINISHED_WORDS


def _remove_entry(path: str) -> None:
    """Remove one file, folder or link - whatever ``path`` is.  A link (or a
    Windows junction) is removed as a link: what it points at is never
    looked into and never touched.  Nothing there is not an error.

    Errors: OSError when it cannot be removed (for example a file in it is
    held open by another program).
    """
    if _is_link(path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            return
        except OSError:
            os.rmdir(path)  # a link to a folder, or a junction, on Windows
        return
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISDIR(mode):
        _rmtree(path)
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        return
    except PermissionError:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)  # a file marked read-only
        os.remove(path)


def _put_marker(folder: object) -> None:
    """Put the server's empty marker file into ``folder`` (S14).  Does
    nothing when it is already there.  Errors: OSError."""
    path = os.path.join(os.fspath(folder), MARKER)  # type: ignore[arg-type]
    try:
        with open(path, "xb"):
            pass
    except FileExistsError:
        pass


def _wipe_folder(path: object, *, mark: bool) -> bool:
    """Remove a piece's folder with everything in it.  True when it is gone
    afterwards; False when something in it could not be removed yet (the
    caller tries again later).  Never raises on account of the disk.

    The order is what makes an interruption harmless: the piece's record
    first, then what is the player's own - the drawings and the settings
    with the player's description - then everything else, and the marker
    last, only once nothing else is left.  So a folder that could only be
    removed in part still carries the marker and holds no finished piece,
    and is removed by the next try or the next start (S14).

    ``mark`` True puts the marker in first when the folder has none - for a
    folder the server has itself decided to remove (a piece that is deleted
    or tidied away).  With ``mark`` False a missing marker is never added.

    ``path`` must be a real folder: a link or junction is never followed and
    never removed (False).
    """
    folder = os.fspath(path)  # type: ignore[arg-type]
    if not os.path.lexists(folder):
        return True
    if not _is_plain_dir(folder):
        return False
    marker = os.path.join(folder, MARKER)
    if mark and not os.path.lexists(marker):
        try:
            _put_marker(folder)
        except OSError:
            pass  # removing still goes ahead; only the safety net is missing
    own = os.path.normcase(MARKER)
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    first = [PIECE_DOCUMENT_FILE, PIECE_DOCUMENT_FILE + ".tmp", DRAWINGS_DIR, SETTINGS_FILE, SETTINGS_FILE + ".tmp"]
    wanted = {os.path.normcase(name): position for position, name in enumerate(first)}
    rest = [name for name in names if os.path.normcase(name) != own]
    rest.sort(key=lambda name: (wanted.get(os.path.normcase(name), len(first)), name))
    complete = True
    for name in rest:
        try:
            _remove_entry(os.path.join(folder, name))
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            complete = False
    if not complete:
        return False
    try:
        if any(os.path.normcase(name) != own for name in os.listdir(folder)):
            return False  # something was written into it meanwhile: next time
        _remove_entry(marker)
        os.rmdir(folder)
        return True
    except FileNotFoundError:
        return not os.path.lexists(folder)
    except (OSError, ValueError):
        if os.path.lexists(folder) and not os.path.lexists(marker):
            try:
                _put_marker(folder)  # still the server's folder: keep it recognisable
            except OSError:
                pass
        return not os.path.lexists(folder)


def _is_held(problem: object) -> bool:
    """Does this error say "another program has the file open just now" -
    the kind of trouble that goes away by itself (S21)?

    True for the errors Windows gives when a file that is open elsewhere is
    replaced, renamed, removed, written or read: "access denied" and "in use
    by another process" (both arrive as ``PermissionError``), a locked part
    of a file, and the "busy" error numbers of other systems.  False for
    everything that waiting cannot cure - nothing there, something already
    there, not a folder, a full disk, a name that cannot be used - and for
    anything that is not an ``OSError`` at all.  Never raises.
    """
    if not isinstance(problem, OSError):
        return False
    if isinstance(problem, (FileNotFoundError, FileExistsError, NotADirectoryError, IsADirectoryError)):
        return False
    if isinstance(problem, PermissionError):
        return True
    return getattr(problem, "winerror", None) in _HELD_WINERRORS or problem.errno in _HELD_ERRNOS


def _stuck_for_good(path: object) -> bool:
    """After an error that looks like "held": is what sits at ``path`` in
    fact something no waiting will move - a folder where the file should be,
    or a file marked read-only?  (Windows answers "access denied" for both,
    exactly as for a file another program holds.)  False when nothing is
    there or it cannot be looked at.  Never raises."""
    try:
        info = os.lstat(os.fspath(path))  # type: ignore[arg-type]
    except (OSError, ValueError, TypeError):
        return False
    return stat.S_ISDIR(info.st_mode) or not info.st_mode & stat.S_IWRITE


def _patiently(action: Callable[[], Any], deadline: float, *in_the_way: object) -> Any:
    """Do one small file operation and give back what it returns; when it
    fails because another program holds the file (``_is_held``), try again
    with short, growing pauses until ``deadline`` (a ``time.monotonic()``
    value) has passed - one last try is made at the deadline (S21).

    ``in_the_way`` names the paths the operation writes over: when one of
    them turns out to be a folder or a read-only file the error is passed on
    at once, because that never goes away.

    Errors: whatever ``action`` raised last - at once when it is not a
    "held" error, otherwise when the deadline has passed.  With a deadline
    that has already passed ``action`` is tried exactly once.
    """
    pause = _PAUSE_FIRST_S
    while True:
        try:
            return action()
        except OSError as problem:
            left = deadline - time.monotonic()
            if left <= 0 or not _is_held(problem) or any(_stuck_for_good(path) for path in in_the_way):
                raise
        time.sleep(min(pause, left))
        pause = min(pause * 2, _PAUSE_MOST_S)


def _read_small(path: object, limit: int) -> bytes:
    """The first ``limit`` bytes of a file.  Errors: OSError."""
    with open(os.fspath(path), "rb") as handle:  # type: ignore[arg-type]
        return handle.read(limit)


def _write_whole(path: object, text: str, patience: float = SAVE_RETRY_SECONDS) -> None:
    """Write a small text file, complete or not at all: the text is written
    under a temporary name beside the target (``<name>.tmp``) and then moved
    over it in one step.

    A FILE HELD FOR A MOMENT IS NOT A FAILURE (S21): when writing the
    temporary file or moving it over the target fails because another
    program holds one of them, it is tried again with short pauses for up to
    ``patience`` seconds in all (``_patiently``).  The caller must not hold
    a lock others wait for.

    Errors: OSError (also ValueError for a path that cannot be used) - at
    once when the trouble is not of the passing kind (the folder is missing,
    a folder or a read-only file sits where the target should be, the disk
    is full), otherwise when ``patience`` has run out.  The target is then
    exactly as it was and the temporary file is removed again.  Only if the
    temporary file is itself still held does it stay for now: removing it
    is tried for a moment and then left to whatever comes first - the next
    save (which writes over it), the next tidying of the piece's folder
    (``_settle``: before every change and on start) or the removal of the
    piece.  It is never handed out and never counts as a record.
    """
    target = os.fspath(path)  # type: ignore[arg-type]
    partial = target + ".tmp"
    deadline = time.monotonic() + max(0.0, patience)

    def write() -> None:
        with open(partial, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            if not text.endswith("\n"):
                handle.write("\n")

    try:
        _patiently(write, deadline, partial)
        _patiently(lambda: os.replace(partial, target), deadline, target)
    except BaseException:
        if not _stuck_for_good(partial):  # (a folder of that name is not the server's to remove)
            _try_file(lambda: os.remove(partial))
        raise


def _try_file(action: Callable[[], None], patience: float = _QUICK_PATIENCE_S, *in_the_way: object) -> bool:
    """Do one small file operation, with more tries when it does not work at
    once.  True when it worked (or there was nothing to do: the file is not
    there); False when it was given up.  Never raises on account of the
    disk.

    Any trouble is tried again for ``_QUICK_PATIENCE_S``; trouble that says
    another program holds the file (``_is_held``) is tried again for
    ``patience`` seconds in all, with short, growing pauses (S21) - unless
    one of the paths ``in_the_way`` (what the operation removes or writes
    over) is a folder or a read-only file, which no waiting moves.
    """
    started = time.monotonic()
    pause = _PAUSE_FIRST_S
    while True:
        try:
            action()
            return True
        except FileNotFoundError:
            return True
        except OSError as problem:
            spent = time.monotonic() - started
            waited_for = _is_held(problem) and not any(_stuck_for_good(path) for path in in_the_way)
            if spent >= (patience if waited_for else min(patience, _QUICK_PATIENCE_S)):
                return False
        time.sleep(pause)
        pause = min(pause * 2, _PAUSE_MOST_S)


class PieceStore:
    """The table of pieces, their folders, and the workers that build them.

    Every method may be called from any thread.  Methods never raise on
    account of what a caller of the web interface sent, except for the
    exceptions defined above, which ``submit`` and the three item methods
    raise to say that a request is turned away.
    """

    def __init__(
        self,
        config: ServerConfig,
        build: Callable[[BuildRequest], BuildReport],
        data_dir: Path,
        tmp_root: str,
        scrubber: Scrubber,
        note: Callable[[str], None],
        wardrobe: Wardrobe,
    ) -> None:
        self.config = config
        self.data_dir = data_dir
        self._build = build
        self._wardrobe = wardrobe
        self._tmp_root = tmp_root
        self._scrub = scrubber
        self._note = note
        self._cond = threading.Condition(threading.Lock())
        self._pieces: dict[str, _Piece] = {}
        self._queue: collections.deque[_Job] = collections.deque()
        self._queued = 0
        self._running = 0
        self._stopping = False
        self._abandoned = False
        self._threads: list[threading.Thread] = []
        self._last_stamp = 0
        self._sequence = 0
        self._average_build_s: float | None = None
        self._leftovers: set[_Piece] = set()
        """Pieces with an old revision's folder that could not be removed
        yet; idle workers try again every little while."""
        self._recording = 0
        """How many builds have ended and are being written down right now."""
        self._doomed: dict[str, bool] = {}
        """Folders (by piece id) that are to be removed but could not be yet
        because something in them was in use; idle workers try again every
        little while.  The value says where the decision came from: True =
        found on start as what an unfinished piece left behind - such a
        folder is only ever touched while it still carries the marker and
        holds no finished piece; False = a piece this server itself removed
        (deleted, tidied away or given up)."""
        self._key = _folder_key(data_dir)
        self._token = object()

    # ------------------------------------------------------------------
    # small helpers (call with the lock held where the name says so)
    # ------------------------------------------------------------------
    def _next_stamp_locked(self) -> int:
        """A time stamp (microseconds) that is later than every earlier one,
        so that "newest first" has one answer even for pieces made in the
        same instant, and still has it after a restart."""
        stamp = max(now_micros(), self._last_stamp + 1)
        self._last_stamp = stamp
        return stamp

    def _next_sequence_locked(self) -> int:
        self._sequence += 1
        return self._sequence

    def _retry_after_locked(self) -> int:
        average = self._average_build_s
        if average is None:
            return 5
        return int(min(120, max(1, math.ceil(average))))

    def _took_locked(self, seconds: float) -> None:
        if self._average_build_s is None:
            self._average_build_s = seconds
        else:
            self._average_build_s = 0.7 * self._average_build_s + 0.3 * seconds

    def _full_locked(self) -> bool:
        return self._running + self._queued >= self.config.workers + self.config.max_queue

    # where things are inside a piece's folder --------------------------
    @staticmethod
    def _base_drawing(piece: _Piece) -> Path:
        return piece.folder / DRAWINGS_DIR / BASE_DRAWING

    @staticmethod
    def _item_drawing(piece: _Piece, item_id: str) -> Path:
        # item_drawing_name refuses everything that is not a valid item id
        return piece.folder / DRAWINGS_DIR / item_drawing_name(item_id)

    @staticmethod
    def _revision_dir(piece: _Piece, revision: int) -> Path:
        return piece.folder / revision_dir_name(revision)

    def _own_folder(self, piece: _Piece) -> bool:
        """True when the piece's folder is what it must be: a folder named
        like a piece id directly inside the data folder."""
        folder = piece.folder
        return folder.parent == self.data_dir and PIECE_ID_RE.fullmatch(folder.name) is not None

    # a rebuild that outlives its server ----------------------------------
    def _rebuilding(self, piece: _Piece) -> bool:
        """True while a rebuild of this piece is running anywhere in this
        program - also one that a server which was stopped since had started
        on the same data folder and that has not ended yet."""
        return bool(_REBUILDING.get((self._key, piece.id)))

    def _settle_late(self, piece: _Piece) -> None:
        """``_settle`` for a rebuild the server gave up waiting for: only if
        no other server has taken over the data folder meanwhile (that one
        tidied the piece's folder itself when it started, and may have
        changed the piece since).  Never raises."""
        with _REGISTRY_LOCK:
            if _KEEPERS.get(self._key) is not self._token:
                return
            try:
                self._settle(piece)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # S14 - reading finished pieces back on start
    # ------------------------------------------------------------------
    def adopt(self) -> None:
        """Make every finished piece found in the data folder known again,
        with its items and its revision.

        A folder counts when it sits directly in the data folder, is a real
        folder (not a link), is named like a piece id and holds a
        ``piece.json`` that is a valid document for that same id with status
        DONE or FAILED and file addresses of the shape the contract describes
        (``/api/pieces/<id>/files/<plain name>``).  Its files are looked for
        in ``r<revision>`` and nowhere else.  Everything else in the data
        folder is left alone and ignored - with the one exception described
        below.

        Afterwards the oldest pieces beyond ``max_pieces`` are removed (S13),
        and each remaining piece's folder is made to agree with its document:
        what a change left behind that was cut short by the server stopping
        is cleared away, so the piece is as it was before that change.

        NO DRAWING OUTLIVES ITS PIECE (S14): a folder that sits directly in
        the data folder, is a real folder, is named like a piece id, carries
        the server's marker and holds no ``piece.json`` that says the piece
        is finished is what a piece that was still being made left behind
        when the server was stopped or killed.  It is removed with everything
        in it, its drawing included.  If something in it cannot be removed
        yet, the server starts all the same and tries again later.  A folder
        without the marker is never removed here.

        A FINISHED PIECE IS NEVER REMOVED ON A GUESS (S14): a ``piece.json``
        says the piece is finished when it reads as a JSON object whose
        ``"status"`` is ``"done"`` or ``"failed"`` - whether or not the rest
        is a document this version can use (see ``_says_finished``).  A
        marked folder with such a record that cannot be taken in (written by
        another version, naming another piece id ...) is left exactly as it
        is and is not listed; so is a marked folder whose ``piece.json`` is
        there but cannot be read just now.

        The person running the server is told on standard error, in one line
        each and without any folder path, how many unfinished pieces were
        removed and how many pieces were left alone.  Nothing is said about a
        count of zero.

        A record another program holds at that moment is waited for (S21):
        reading the records is given ``SAVE_RETRY_SECONDS`` in all - for all
        of them together, however many are held - before such a piece is
        left alone.

        From here on this store is the one that looks after the data folder
        (see ``_KEEPERS``).

        Errors: ServerStartError when the data folder cannot be listed.
        """
        self._key = _folder_key(self.data_dir)
        with _REGISTRY_LOCK:  # waits for a late tidy-up of an earlier server to end
            _KEEPERS[self._key] = self._token
        try:
            with os.scandir(self.data_dir) as listing:
                entries = list(listing)
        except OSError as exc:
            raise ServerStartError(
                "The folder for the pieces cannot be read (%s)." % type(exc).__name__
            ) from None
        found: list[tuple[int, int, _Piece]] = []
        unfinished: list[str] = []
        left_alone = 0
        patient_until = time.monotonic() + SAVE_RETRY_SECONDS  # for all the records together
        for entry in entries:
            piece = self._adopt_one(entry, patient_until)
            if piece is not None:
                found.append((piece.created_key[0], piece.finish_key[0], piece))
            elif PIECE_ID_RE.fullmatch(entry.name) is not None:
                try:
                    verdict = self._what_is_left(entry.path, patient_until)
                except Exception:
                    verdict = _UNREADABLE  # cannot tell: never removed
                if verdict == _UNFINISHED:
                    unfinished.append(entry.name)
                elif verdict in (_SAYS_FINISHED, _UNREADABLE):
                    left_alone += 1
        self._clear_unfinished(unfinished, left_alone)
        found.sort(key=lambda item: (item[0], item[2].id))
        with self._cond:
            for created, finished, piece in found:
                piece.created_key = (created, self._next_sequence_locked())
                self._last_stamp = max(self._last_stamp, created, finished)
            for created, finished, piece in sorted(found, key=lambda item: (item[1], item[0], item[2].id)):
                piece.finish_key = (finished, self._next_sequence_locked())
                self._pieces[piece.id] = piece
            victims = self._take_victims_locked()
        for victim in victims:
            if not self._remove_folder(victim):
                self._keep_trying(victim)
        for _, _, piece in found:
            if not piece.removed:
                try:
                    self._settle(piece)
                except Exception as exc:  # never keep the server from starting
                    self._note(
                        "the folder of piece %s could not be tidied (%s)"
                        % (piece.id, printable(type(exc).__name__, 60))
                    )

    def _what_is_left(self, path: object, patient_until: float | None = None) -> str:
        """What is the folder at ``path``, which the caller found directly in
        the data folder, named like a piece id (S14)?  It is only asked about
        folders that are not a piece this server has taken in.

        A ``piece.json`` another program holds at that moment is tried again
        until ``patient_until`` (a ``time.monotonic()`` value; None: for a
        moment only) before it counts as unreadable (S21).

        ``_UNFINISHED``     a real folder (not a link) that carries the marker
                            (a real file of that name, empty or not, not a
                            link) and has no ``piece.json`` that says the
                            piece is finished: there is none, what has that
                            name is a folder or a link, or it can be read and
                            is not a JSON object whose ``"status"`` is
                            ``"done"`` or ``"failed"``.  Only this is removed.
        ``_SAYS_FINISHED``  it carries the marker and its ``piece.json`` says
                            the piece is finished (``_says_finished``) -
                            whatever else is wrong with it: left alone
        ``_UNREADABLE``     it carries the marker but its ``piece.json``
                            could not be read just now (another program holds
                            it), is far too large to be one, or could not be
                            taken apart: left alone - nothing is ever removed
                            on a guess
        ``_NOT_OURS``       it has no marker or is not a real folder: ignored

        Never raises on account of the disk.
        """
        folder = os.fspath(path)  # type: ignore[arg-type]
        if not _is_plain_dir(folder) or not _is_plain_file(os.path.join(folder, MARKER)):
            return _NOT_OURS
        doc_path = os.path.join(folder, PIECE_DOCUMENT_FILE)
        if patient_until is None:
            patient_until = time.monotonic() + _QUICK_PATIENCE_S
        # Only "it is not there" counts as not there: any other trouble with
        # looking at the record means "cannot tell".
        try:
            info = os.lstat(doc_path)
            if _is_link(doc_path) or not stat.S_ISREG(info.st_mode):
                return _UNFINISHED  # a folder or a link of that name is no record
            if info.st_size > MAX_DOCUMENT_BYTES:
                return _UNREADABLE
            raw = _patiently(lambda: _read_small(doc_path, MAX_DOCUMENT_BYTES + 1), patient_until)
        except FileNotFoundError:
            return _UNFINISHED
        except (OSError, ValueError):
            return _UNREADABLE
        said = _says_finished(raw)
        if said is None:
            return _UNREADABLE
        return _SAYS_FINISHED if said else _UNFINISHED

    def _clear_unfinished(self, names: list[str], left_alone: int) -> None:
        """Remove the folders unfinished pieces left behind (S14) and tell
        the person running the server: one line for how many were removed,
        one for how many pieces were left alone (``left_alone``: marked
        folders whose record says finished but could not be taken in, or
        could not be read) - neither with a folder path, neither when its
        count is zero.  A folder that cannot be removed yet is remembered and
        tried again by idle workers; it is not counted as removed, and a
        third line (again without a path) says how many are waiting.  The
        three lines share no key word, so each can be told from the others.
        Never raises."""
        removed = 0
        waiting = 0
        for name in names:
            try:
                gone = _wipe_folder(self.data_dir / name, mark=False)
                if not gone:
                    time.sleep(0.05)
                    gone = _wipe_folder(self.data_dir / name, mark=False)
            except Exception:
                gone = False
            if gone:
                removed += 1
            else:
                waiting += 1
                with self._cond:
                    self._doomed[name] = True
        if removed:
            self._note(
                "removed %d unfinished piece%s from an earlier run (drawing included)"
                % (removed, "" if removed == 1 else "s")
            )
        if waiting:
            self._note(
                "%d piece%s still being made when an earlier run ended cannot be cleared away yet "
                "(a file is in use); the server keeps trying" % (waiting, "" if waiting == 1 else "s")
            )
        if left_alone:
            self._note(
                "left %d piece%s alone: the record says finished but cannot be used by this version, "
                "or cannot be read just now (not listed, nothing deleted)"
                % (left_alone, "" if left_alone == 1 else "s")
            )

    def _adopt_one(self, entry: os.DirEntry, patient_until: float = 0.0) -> _Piece | None:
        """The finished piece in the folder ``entry``, or None when there is
        none that can be taken in (see ``adopt``).  A record another program
        holds at that moment is tried again until ``patient_until`` (a
        ``time.monotonic()`` value) before it is given up (S21)."""
        name = entry.name
        if PIECE_ID_RE.fullmatch(name) is None:
            return None
        try:
            if entry.is_symlink() or _isjunction(entry.path) or not entry.is_dir(follow_symlinks=False):
                return None
            doc_path = os.path.join(entry.path, PIECE_DOCUMENT_FILE)
            info = os.lstat(doc_path)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DOCUMENT_BYTES:
                return None
            raw = _patiently(lambda: _read_small(doc_path, MAX_DOCUMENT_BYTES + 1), patient_until)
            doc = PieceDocument.model_validate_json(raw)
        except (OSError, ValueError):
            return None
        if doc.id != name or doc.status not in _FINISHED:
            return None
        # The addresses in it must have the shape the contract describes -
        # they decide which files of the revision's folder may be handed out.
        if doc.bundle not in (None, "/api/pieces/%s/bundle.zip" % name):
            return None
        files: dict[str, str] = {}
        prefix = "/api/pieces/%s/files/" % name
        try:
            home = os.path.join(entry.path, revision_dir_name(doc.revision))
        except ValueError:
            return None
        for address in doc.files.values():
            if not address.startswith(prefix):
                return None
            file_name = address[len(prefix):]
            if not is_servable_name(file_name):
                return None
            files[file_name] = os.path.join(home, file_name)
        if doc.status is not PieceStatus.DONE:
            files = {}
        created = text_to_micros(doc.created)
        if created is None:
            created = int(info.st_mtime * 1_000_000)
        finished = text_to_micros(doc.finished)
        if finished is None:
            finished = created
        piece = _Piece(name, doc.name, self.data_dir / name, doc, (created, 0))
        piece.files = files
        piece.finish_key = (finished, 0)
        piece.http_status = 201 if doc.status is PieceStatus.DONE else 422
        piece.announced = True
        return piece

    # ------------------------------------------------------------------
    # workers
    # ------------------------------------------------------------------
    def start_workers(self) -> None:
        """Start the ``workers`` background threads that build pieces.  Doing
        it twice, or after the store was stopped, does nothing."""
        with self._cond:
            if self._threads or self._stopping:
                return
            for number in range(self.config.workers):
                thread = threading.Thread(
                    target=self._work, name="sketch2piece-build-%d" % (number + 1), daemon=True
                )
                self._threads.append(thread)
        for thread in self._threads:
            thread.start()

    def _work(self) -> None:
        while True:
            job: _Job | None = None
            sweep: list[_Piece] = []
            with self._cond:
                while True:
                    if self._stopping:
                        return
                    if self._queue:
                        job = self._queue.popleft()
                        piece = job.piece
                        self._queued -= 1
                        self._running += 1
                        if job.change is None:
                            piece.status = PieceStatus.RUNNING
                            piece.doc = PieceDocument(
                                id=piece.id, name=piece.name, status=PieceStatus.RUNNING, created=piece.doc.created
                            )
                        break
                    if not self._leftovers and not self._doomed:
                        self._cond.wait()
                    elif not self._cond.wait(_SWEEP_SECONDS):
                        sweep = list(self._leftovers)  # nothing to build for a while: tidy
                        break
            if job is None:
                self._sweep(sweep)
                self._sweep_doomed()
            elif job.change is None:
                self._run(job)
            else:
                self._run_change(job)

    def _sweep(self, pieces: list[_Piece]) -> None:
        """Try again to remove revision folders that are older than what
        their piece serves now.  Only ever touches ``r<M>`` with M below the
        piece's current revision, so it cannot get in the way of a change
        that is being rebuilt (that one writes a HIGHER revision)."""
        for piece in pieces:
            try:
                with self._cond:
                    if piece.removed or piece.status is not PieceStatus.DONE:
                        self._leftovers.discard(piece)
                        continue
                    current = piece.doc.revision
                left = False
                for number in self._revision_numbers(piece):
                    if number < current and not self._remove_revision(piece, number, tries=1):
                        left = True
                if not left:
                    with self._cond:
                        self._leftovers.discard(piece)
            except Exception:
                pass

    def _sweep_doomed(self) -> None:
        """Try again to remove the folders in ``_doomed``.  One that was found
        on start is only touched while it still carries the marker and holds
        no record that says the piece is finished; if that is no longer so it
        is left alone for good.  Never raises."""
        with self._cond:
            waiting = dict(self._doomed)
        for name, found_on_start in waiting.items():
            try:
                if PIECE_ID_RE.fullmatch(name) is None:
                    gone = True
                else:
                    path = self.data_dir / name
                    verdict = self._what_is_left(path) if found_on_start else _UNFINISHED
                    if verdict == _UNREADABLE:
                        continue  # cannot tell right now: later
                    if verdict != _UNFINISHED:
                        gone = True  # not (or no longer) the server's to remove
                    else:
                        gone = _wipe_folder(path, mark=not found_on_start)
            except Exception:
                gone = False
            if gone:
                with self._cond:
                    self._doomed.pop(name, None)

    def _optional_fields(self, settings: _Settings) -> dict:
        """The BuildRequest fields that are only given when the request that
        made the piece gave them (otherwise the pipeline's defaults apply)."""
        fields: dict = {}
        if settings.sprites is not None:
            fields["sprite_frames"] = settings.sprites
        if settings.work_size is not None:
            fields["sketch_options"] = SketchOptions(work_size=settings.work_size)
        if settings.formats is not None:
            fields["formats"] = settings.formats
        return fields

    def _build_request(self, job: _Job) -> BuildRequest:
        """The BuildRequest of rule S2 (the first build of a piece)."""
        config = self.config
        settings = job.settings
        assert settings is not None and job.sketch is not None
        fields: dict = {
            "sketch": job.sketch,
            "out_dir": self._revision_dir(job.piece, 0),
            "description": settings.description,
            "name": settings.name,
            "model": config.model if job.use_model else ModelConfig(),
            "recipe_file": Path(job.recipe_file) if job.recipe_file else None,
            "height_mm": settings.height_mm,
            "mesh_step": settings.mesh_step,
            "blender": config.blender,
            "blender_path": config.blender_path,
        }
        fields.update(self._optional_fields(settings))
        return BuildRequest(**fields)

    def _run(self, job: _Job) -> None:
        piece = job.piece
        started = time.monotonic()
        report: BuildReport | None = None
        failure: tuple[int, PieceError] | None = None
        try:
            try:
                outcome = self._build(self._build_request(job))
                if isinstance(outcome, BuildReport):
                    report = outcome
                else:
                    self._note(
                        "the build of piece %s gave back %s instead of a build report"
                        % (piece.id, printable(type(outcome).__name__, 60))
                    )
            except Sketch2PieceError as exc:
                failure = (422, self._expected_error(exc, job.clean))
            except BaseException as exc:  # a build must never take the worker down
                self._note(
                    "the build of piece %s failed unexpectedly: %s: %s"
                    % (piece.id, printable(type(exc).__name__, 60), self._safe_text(exc, job.clean)[:240])
                )
            finally:
                _remove_quietly(job.tmp_dir)  # S12: a sent recipe goes as soon as the build ends
            self._finish(piece, report, failure, time.monotonic() - started, job.clean)
        except BaseException as exc:  # last resort: never leave a piece RUNNING for ever
            self._note("piece %s could not be recorded: %s" % (piece.id, printable(type(exc).__name__, 60)))
            self._finish_bare(piece)

    @staticmethod
    def _safe_text(value: object, clean: Callable[[object], str]) -> str:
        """``value`` as text that can always be put into a document: the
        server's folders taken out, and characters that cannot be written as
        JSON (broken halves of a character pair) replaced.  Never raises."""
        try:
            return clean(str(value)).encode("utf-8", "replace").decode("utf-8")
        except Exception:
            return ""

    def _expected_error(self, exc: Sketch2PieceError, clean: Callable[[object], str]) -> PieceError:
        """The ``error`` for a build that failed in an expected way (S3,
        S21): the class name and the message of the exception.  Never
        raises."""
        message = self._safe_text(exc, clean)[:2000]
        try:
            kind = type(exc).__name__.encode("utf-8", "replace").decode("utf-8")[:80]
            return PieceError(kind=kind or "Sketch2PieceError", message=message)
        except Exception:
            return PieceError(kind="Sketch2PieceError", message=printable(message, 2000) if message else "")

    def _internal_error(self) -> PieceError:
        return PieceError(kind="InternalError", message=_INTERNAL_MESSAGE)

    def _finish(
        self,
        piece: _Piece,
        report: BuildReport | None,
        failure: tuple[int, PieceError] | None,
        seconds: float,
        clean: Callable[[object], str],
    ) -> None:
        """Record how a piece's first build ended: save the document (and,
        for a finished piece, its own recipe for later changes), make the
        piece DONE or FAILED, tidy up old pieces, and only then let waiting
        callers know."""
        with self._cond:
            if self._abandoned:
                # The server gave up waiting for this build (S14: it is not
                # brought back), so nothing of it is kept - drawing included.
                self._running -= 1
                piece.dropped = True
                self._cond.notify_all()
                discard = True
            else:
                piece.finalising = True
                finished = self._next_stamp_locked()
                discard = False
                self._recording += 1
        if discard:
            self._remove_folder(piece)
            return
        try:
            self._record(piece, report, failure, seconds, clean, finished)
        finally:
            with self._cond:
                self._recording -= 1
                self._cond.notify_all()

    def _record(
        self,
        piece: _Piece,
        report: BuildReport | None,
        failure: tuple[int, PieceError] | None,
        seconds: float,
        clean: Callable[[object], str],
        finished: int,
    ) -> None:
        """The second half of ``_finish``: everything that is written down
        about a first build that has ended.

        DONE MEANS SAVED (S21): a piece is only ever called DONE once its
        record is on disk.  When the record of a piece whose build succeeded
        cannot be saved - another program still holds the file after
        ``SAVE_RETRY_SECONDS``, or it cannot be written at all - the piece
        FAILS instead: status FAILED, kind 'InternalError', the general
        message, answer 500, no files.  No record is written for it then
        (the file could not be written a moment ago), so its folder - the
        drawing included - goes the way an unfinished piece's does: with the
        piece when it is removed or tidied away, and otherwise on the next
        start (S14).  ``_save_document`` has told the person running the
        server, in one line without a path."""
        doc: PieceDocument | None = None
        files: dict[str, str] = {}
        http_status = 201
        if report is not None:
            try:
                doc, files = self._done_document(
                    piece,
                    report,
                    clean,
                    finished=micros_to_text(finished),
                    revision=0,
                    items=(),
                    recipe_origin=report.recipe_origin,
                )
            except Exception as exc:
                self._note(
                    "the result of piece %s could not be described: %s"
                    % (piece.id, printable(type(exc).__name__, 60))
                )
        if doc is None:
            http_status, error = failure if failure is not None else (500, self._internal_error())
            files = {}
            doc = PieceDocument(
                id=piece.id,
                name=piece.name,
                status=PieceStatus.FAILED,
                created=piece.doc.created,
                finished=micros_to_text(finished),
                error=error,
            )
        elif report is not None:
            self._save_base_recipe(piece, report.recipe)
        saved = self._save_document(piece, doc)
        if not saved and doc.status is PieceStatus.DONE:
            # S21, DONE MEANS SAVED: a piece that would not be there after a
            # restart is never reported as done.
            http_status, files = 500, {}
            doc = PieceDocument(
                id=piece.id,
                name=piece.name,
                status=PieceStatus.FAILED,
                created=piece.doc.created,
                finished=micros_to_text(finished),
                error=self._internal_error(),
            )
        with self._cond:
            piece.doc = doc
            piece.status = doc.status
            piece.files = files
            piece.http_status = http_status
            piece.finish_key = (finished, self._next_sequence_locked())
            self._running -= 1
            self._took_locked(seconds)
            victims = self._take_victims_locked()
            self._cond.notify_all()
        self._remove_victims(victims)
        with self._cond:
            piece.announced = True
            self._cond.notify_all()

    def _finish_bare(self, piece: _Piece) -> None:
        """The last resort when recording a build's end itself went wrong:
        the piece becomes FAILED (InternalError) in memory, so that it never
        stays RUNNING and nobody waits for it for ever.  Never raises."""
        with self._cond:
            if piece.status is PieceStatus.RUNNING and not piece.dropped:
                self._running -= 1
                try:
                    piece.doc = PieceDocument(
                        id=piece.id,
                        name=piece.name,
                        status=PieceStatus.FAILED,
                        created=piece.doc.created,
                        finished=micros_to_text(self._next_stamp_locked()),
                        error=self._internal_error(),
                    )
                    piece.status = PieceStatus.FAILED
                except Exception:
                    piece.dropped = True
                piece.files = {}
                piece.http_status = 500
                piece.finish_key = (self._last_stamp, self._next_sequence_locked())
            piece.announced = True
            self._cond.notify_all()

    def _remove_victims(self, victims: list[_Piece]) -> None:
        for victim in victims:
            if not self._remove_folder(victim):
                self._note(
                    "the folder of the old piece %s could not be removed yet; the server keeps trying" % victim.id
                )
                self._keep_trying(victim)

    def _done_document(
        self,
        piece: _Piece,
        report: BuildReport,
        clean: Callable[[object], str],
        *,
        finished: str,
        revision: int,
        items: tuple[Item, ...],
        recipe_origin: RecipeOrigin | None,
        notes: tuple[str, ...] = (),
    ) -> tuple[PieceDocument, dict[str, str]]:
        """The document of a finished build (S4, S21) and its table of files.

        A reported file is offered only when it really is a file sitting
        directly in ``<piece folder>/r<revision>`` and has a plain name;
        anything else - the drawings folder included - is left out and
        mentioned in the warnings.
        """
        home = os.path.normcase(os.path.join(os.path.realpath(piece.folder), revision_dir_name(revision)))
        addresses: dict[str, str] = {}
        files: dict[str, str] = {}
        extra: list[str] = [text for text in notes if text]
        for key, path in report.files.items():
            if key in HIDDEN_FILE_KEYS:
                continue
            file_name = os.path.basename(os.fspath(path))
            problem = None
            try:
                real = os.path.realpath(path, strict=True)
            except (OSError, ValueError):
                problem = "it was not found"
            else:
                if os.path.normcase(os.path.dirname(real)) != home:
                    problem = "it is not in the folder of the piece's files"
                elif not os.path.isfile(real):
                    problem = "it is not a file"
                elif file_name.lower() in NEVER_SERVED_NAMES:
                    problem = "that file is for the server's own use"
                elif not is_servable_name(file_name):
                    problem = "its name cannot be used in an address"
                elif file_name in files:
                    problem = "another file of the piece has the same name"
            if problem is not None:
                extra.append("server: the file reported as '%s' is not offered: %s." % (printable(key, 40), problem))
                continue
            addresses[key] = "/api/pieces/%s/files/%s" % (piece.id, file_name)
            files[file_name] = real
        recipe = report.recipe
        subject = clean(recipe.subject)[:80]
        parts = tuple(
            part if clean(part.name) == part.name else part.model_copy(update={"name": clean(part.name)[:40]})
            for part in recipe.parts
        )
        if subject != recipe.subject or any(new is not old for new, old in zip(parts, recipe.parts)):
            recipe = recipe.model_copy(update={"subject": subject, "parts": parts})
        stats = report.stats
        built = tuple(clean(text) for text in stats.parts_built)
        if built != tuple(stats.parts_built):
            stats = stats.model_copy(update={"parts_built": built})
        doc = PieceDocument(
            id=piece.id,
            name=piece.name,
            status=PieceStatus.DONE,
            created=piece.doc.created,
            finished=finished,
            warnings=tuple(self._safe_text(text, clean) for text in report.warnings) + tuple(extra),
            recipe=recipe,
            recipe_origin=recipe_origin,
            stats=stats,
            timings_s=dict(report.timings_s),
            files=addresses,
            bundle="/api/pieces/%s/bundle.zip" % piece.id,
            revision=revision,
            items=tuple(items),
        )
        doc.model_dump_json()  # make sure it can be sent before calling the piece done
        return doc, files

    def _save_document(self, piece: _Piece, doc: PieceDocument) -> bool:
        """Write ``piece.json`` (S4, S21), complete or not at all.  True when
        it was written.

        When another program holds the file it is tried again for up to
        ``SAVE_RETRY_SECONDS`` (S21, see ``_write_whole``); callers do not
        hold the lock of the table of pieces meanwhile.  False - with a note
        for the person running the server - when it could not be written;
        the record on disk, if there was one, is then exactly as it was and
        no temporary file is left.  Never raises."""
        try:
            os.makedirs(piece.folder, exist_ok=True)
            _write_whole(os.path.join(piece.folder, PIECE_DOCUMENT_FILE), doc.model_dump_json(indent=2))
            return True
        except Exception as exc:
            self._note(
                "the record of piece %s could not be saved (%s)"
                % (piece.id, printable(type(exc).__name__, 60))
            )
            return False

    def _save_base_recipe(self, piece: _Piece, recipe: Recipe) -> None:
        """Keep the piece's own recipe as ``base_recipe.json`` in its folder
        (S4), exactly as the build reported it, for later changes (S20).  A
        file held for a moment is waited for as in ``_save_document``."""
        try:
            _write_whole(piece.folder / BASE_RECIPE, recipe.model_dump_json(indent=2))
        except Exception as exc:
            self._note(
                "the recipe of piece %s could not be kept (%s); its items cannot be changed"
                % (piece.id, printable(type(exc).__name__, 60))
            )

    # ------------------------------------------------------------------
    # S13 - tidying up, and S7 - removing
    # ------------------------------------------------------------------
    def _take_victims_locked(self) -> list[_Piece]:
        """Forget the pieces that finished longest ago, beyond ``max_pieces``.
        A piece whose items are being changed is left out of the count like a
        piece that is still being built; it takes its place again when the
        change has ended.  Returns the forgotten pieces so that their folders
        can be removed without the lock."""
        finished = [
            piece
            for piece in self._pieces.values()
            if piece.status in _FINISHED and not piece.changing and not self._rebuilding(piece)
        ]
        excess = len(finished) - self.config.max_pieces
        if excess <= 0:
            return []
        finished.sort(key=lambda piece: (piece.finish_key, piece.created_key))
        victims = finished[:excess]
        for victim in victims:
            del self._pieces[victim.id]
            victim.removed = True
            self._leftovers.discard(victim)
        return victims

    def _remove_folder(self, piece: _Piece) -> bool:
        """Remove the folder the server made for ``piece`` - files, drawings
        and all - in the order ``_wipe_folder`` describes (record first,
        drawings next, marker last).  True when it is gone afterwards.  Only
        ever touches ``<data folder>/<piece id>``, and never follows a link."""
        if not self._own_folder(piece):
            return False
        path = os.fspath(piece.folder)
        for attempt in range(4):
            # The lock is held for one try only, so that waiting for a file
            # some other program has open never holds up anything else.
            with piece.io_lock:
                if _is_link(path):
                    return False
                if _wipe_folder(path, mark=True):
                    return True
            time.sleep(0.05 * (attempt + 1))
        return not os.path.lexists(path)

    def _keep_trying(self, piece: _Piece) -> None:
        """Remember the folder of a piece this server has removed from its
        table but could not remove from the disk yet; idle workers try
        again.  (If the server ends first, the next start finishes the job:
        the folder carries the marker and its record went first.)"""
        if self._own_folder(piece):
            with self._cond:
                if not self._stopping:
                    self._doomed[piece.id] = False

    def _revision_numbers(self, piece: _Piece) -> list[int]:
        """The numbers N of the ``r<N>`` entries in the piece's folder."""
        numbers: list[int] = []
        try:
            with os.scandir(piece.folder) as listing:
                for entry in listing:
                    match = REVISION_DIR_RE.fullmatch(entry.name)
                    if match is not None:
                        numbers.append(int(match.group(1)))
        except OSError:
            pass
        return sorted(numbers)

    def _remove_revision(self, piece: _Piece, revision: int, *, tries: int = 4, patience: float = 0.0) -> bool:
        """Remove ``<piece folder>/r<revision>``.  True when it is gone
        afterwards.  Never touches anything else and never follows a link (a
        link of that name is left where it is and counts as not removed).

        A file in it that another program has open cannot be deleted on
        Windows: the removal is tried ``tries`` times with short pauses - and
        with ``patience`` above zero for at least that many seconds (S21) -
        and then given up for now (S22: whoever calls tries again later)."""
        if not self._own_folder(piece):
            return False
        path = os.fspath(self._revision_dir(piece, revision))
        patient_until = time.monotonic() + max(0.0, patience)
        attempt = 0
        while True:
            # The lock is held for one try only: handing out the piece's
            # current files never waits for the pauses between the tries.
            with piece.io_lock:
                if not os.path.lexists(path):
                    return True
                if not _is_plain_dir(path):
                    return False
                try:
                    _rmtree(path)
                    return True
                except FileNotFoundError:
                    return True
                except OSError:
                    pass
            attempt += 1
            if attempt >= tries and time.monotonic() >= patient_until:
                break
            time.sleep(min(0.05 * attempt, 0.15))
        return not os.path.lexists(path)

    def _settle(self, piece: _Piece, patience: float = 0.0, needed: int | None = None) -> tuple[bool, list[int]]:
        """Make a piece's folder agree with its document.

        * Every ``r<M>`` other than the document's revision is removed: the
          previous revision after a change (S22), or what a change that
          failed or was cut short had started to build (S21, S14).
        * In ``drawings/``: a drawing that was put aside for a change
          (``item-<id>.r<R>``) is put back if that change did not happen (the
          document is still at revision R and still has the item), and
          removed otherwise; then every ``item-<id>`` whose item the piece
          does not wear is removed - the drawing of an item that was taken
          off, or one sent with a change that did not happen (S12).
        * A temporary file left by a save that could not be completed
          (``piece.json.tmp`` and its like) is removed.

        Must only be called while nothing else is changing the piece: when it
        is read back on start, or by whoever holds its ``changing`` mark.

        A FILE HELD FOR A MOMENT (S21): with ``patience`` above zero - given
        wherever a request's answer depends on the outcome - a drawing that
        another program holds is waited for, for up to that many seconds for
        all of them together; so is the one revision folder ``needed`` (the
        folder a change is about to build into, or the one a change that
        did not happen has left).  Other old revision folders are never
        waited for: an idle worker removes them later.  Without ``patience``
        everything gets a few quick tries only.

        Returns ``(drawings_ok, left)``: whether the drawings are now as they
        should be, and the numbers of the revision folders that could not be
        removed.  Never raises on account of the disk.
        """
        with self._cond:
            doc = piece.doc
        if not self._own_folder(piece) or not _is_plain_dir(piece.folder):
            return True, []
        patient_until = time.monotonic() + max(0.0, patience)

        def remaining() -> float:
            return max(_QUICK_PATIENCE_S, patient_until - time.monotonic())

        current = doc.revision
        wearing = {item.id for item in doc.items}
        left = [
            number
            for number in self._revision_numbers(piece)
            if number != current
            and not self._remove_revision(
                piece, number, patience=patient_until - time.monotonic() if number == needed else 0.0
            )
        ]
        # The temporary file of a save that was given up, or that was cut
        # short by the server being killed: it goes now if it is still there.
        for name in (PIECE_DOCUMENT_FILE, BASE_RECIPE, SETTINGS_FILE):
            partial = os.path.join(piece.folder, name + ".tmp")
            if _is_plain_file(partial):
                _try_file(lambda: os.remove(partial), _QUICK_PATIENCE_S, partial)
        drawings = os.path.join(piece.folder, DRAWINGS_DIR)
        if not _is_plain_dir(drawings):
            return True, left
        ok = True
        try:
            names = sorted(os.listdir(drawings))
        except OSError:
            return False, left
        for name in names:
            match = ITEM_BACKUP_RE.fullmatch(name)
            if match is None:
                continue
            aside = os.path.join(drawings, name)
            if not _is_plain_file(aside):
                continue
            item_id, number = match.group(1), int(match.group(2))
            if number == current and item_id in wearing:
                target = os.path.join(drawings, item_drawing_name(item_id))
                ok &= _try_file(lambda: os.replace(aside, target), remaining(), target)
            else:
                ok &= _try_file(lambda: os.remove(aside), remaining(), aside)
        for name in names:
            match = ITEM_FILE_RE.fullmatch(name)
            if match is None or match.group(1) in wearing:
                continue
            stray = os.path.join(drawings, name)
            if _is_plain_file(stray):
                ok &= _try_file(lambda: os.remove(stray), remaining(), stray)
        return ok, left

    def delete(self, piece_id: str) -> str:
        """Remove a finished piece, drawings included (S7).

        Returns ``"removed"``; ``"unknown"`` when there is no such piece;
        ``"busy"`` while it is queued or being built and ``"changing"`` while
        one of its items is being changed (nothing is removed in either
        case); or ``"failed"`` when its folder could not be removed (the
        piece is then kept, so that it can be tried again).
        """
        with self._cond:
            piece = self._pieces.get(piece_id)
            if piece is None:
                return "unknown"
            if piece.status not in _FINISHED:
                return "busy"
            if piece.changing or self._rebuilding(piece):
                return "changing"
            del self._pieces[piece_id]
            piece.removed = True
            self._leftovers.discard(piece)
        if self._remove_folder(piece):
            return "removed"
        with self._cond:
            if piece_id not in self._pieces and not self._stopping:
                piece.removed = False
                self._pieces[piece_id] = piece
        return "failed"

    # ------------------------------------------------------------------
    # what the web side asks
    # ------------------------------------------------------------------
    def counts(self) -> tuple[int, int, int]:
        """(builds waiting, builds running, known pieces) for the health
        document.  Rebuilds after a change count as builds."""
        with self._cond:
            return self._queued, self._running, len(self._pieces)

    def documents(self) -> tuple[PieceDocument, ...]:
        """Every known piece's document, newest first (S5)."""
        with self._cond:
            pieces = sorted(self._pieces.values(), key=lambda piece: piece.created_key, reverse=True)
            return tuple(piece.doc for piece in pieces)

    def look_up(self, piece_id: object) -> tuple[_Piece, PieceDocument, frozenset[str]] | None:
        """The piece with this id, its document and the names of its files as
        they are right now (document and names always belong together); None
        when ``piece_id`` is not the id of a known piece (including anything
        that is not a str)."""
        if not isinstance(piece_id, str) or PIECE_ID_RE.fullmatch(piece_id) is None:
            return None
        with self._cond:
            piece = self._pieces.get(piece_id)
            if piece is None:
                return None
            return piece, piece.doc, frozenset(piece.files)

    def submit(self, request: PieceRequest) -> _Piece:
        """Take a new piece in (S2, S11): make up its id, create its folder,
        keep the drawing as ``drawings/base`` in it, note the request's
        settings, park a sent recipe in a temporary file and put the build in
        the queue.

        Errors
            StoreBusy      ``max_queue`` requests are already waiting; no
                           folder was created
            StoreStopping  the server is shutting down
            StoreFailure   the folder or a file could not be written; nothing
                           is left behind
        """
        with self._cond:
            if self._stopping:
                raise StoreStopping()
            if self._full_locked():
                raise StoreBusy(self._retry_after_locked())
            piece = self._new_piece_locked(request.name)
            self._pieces[piece.id] = piece
            self._queued += 1
        tmp_dir: str | None = None
        try:
            settings = _Settings(
                name=request.name,
                description=request.description,
                height_mm=request.height_mm,
                mesh_step=request.mesh_step,
                sprites=request.sprites,
                work_size=request.work_size,
                formats=request.formats,
            )
            os.mkdir(piece.folder / DRAWINGS_DIR)
            sketch = self._base_drawing(piece)
            with open(sketch, "wb") as handle:
                handle.write(request.sketch)
            _write_whole(piece.folder / SETTINGS_FILE, settings.model_dump_json(indent=2))
            recipe_file = None
            if request.recipe is not None:
                tmp_dir = tempfile.mkdtemp(prefix="s2p-recipe-", dir=self._tmp_root)
                recipe_file = os.path.join(tmp_dir, "recipe.json")
                with open(recipe_file, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(request.recipe.model_dump_json(indent=2))
            # The names of this job's own files, in every spelling (S12).
            own = Scrubber([sketch, recipe_file, tmp_dir])
        except Exception:
            self._undo_admission(piece, tmp_dir)
            raise StoreFailure() from None
        general = self._scrub
        job = _Job(piece, lambda text: general.clean(own.clean(text)))
        job.tmp_dir = tmp_dir
        job.sketch = sketch
        job.recipe_file = recipe_file
        job.settings = settings
        job.use_model = request.use_model
        with self._cond:
            stopping = self._stopping
            if not stopping:
                self._queue.append(job)
                self._cond.notify_all()
        if stopping:
            self._undo_admission(piece, tmp_dir)
            raise StoreStopping()
        return piece

    def _new_piece_locked(self, name: str) -> _Piece:
        for _ in range(16):
            piece_id = "p" + secrets.token_hex(8)
            if piece_id in self._pieces:
                continue
            folder = self.data_dir / piece_id
            try:
                try:
                    os.mkdir(folder)
                except FileNotFoundError:
                    os.makedirs(self.data_dir, exist_ok=True)  # the data folder was taken away meanwhile
                    os.mkdir(folder)
            except FileExistsError:
                continue
            except OSError:
                raise StoreFailure() from None
            try:
                # S14: the marker goes in the moment the folder exists, before
                # the drawing or anything else is written there.
                _put_marker(folder)
            except OSError:
                try:
                    os.rmdir(folder)
                except OSError:
                    pass
                raise StoreFailure() from None
            stamp = self._next_stamp_locked()
            doc = PieceDocument(id=piece_id, name=name, status=PieceStatus.QUEUED, created=micros_to_text(stamp))
            return _Piece(piece_id, name, folder, doc, (stamp, self._next_sequence_locked()))
        raise StoreFailure()

    def _undo_admission(self, piece: _Piece, tmp_dir: str | None) -> None:
        _remove_quietly(tmp_dir)
        if not self._remove_folder(piece):  # only ever the folder made a moment ago - the drawing goes with it
            self._keep_trying(piece)
        with self._cond:
            if self._pieces.get(piece.id) is piece:
                del self._pieces[piece.id]
            if not piece.dropped:
                self._queued -= 1
            piece.dropped = True
            piece.removed = True
            self._cond.notify_all()

    def wait(self, piece: _Piece, seconds: float) -> tuple[str, PieceDocument, int]:
        """Wait until ``piece`` has ended, at most ``seconds`` (S3).

        Returns ``(outcome, document, status code)`` where outcome is
        ``"ended"`` (the code is 201, 422 or 500), ``"pending"`` (still
        queued or running after ``seconds``; 202) or ``"stopped"`` (the
        server is shutting down and the piece will not be finished; 503).
        """
        deadline = time.monotonic() + max(0.0, seconds)
        with self._cond:
            while True:
                if piece.announced:
                    return "ended", piece.doc, piece.http_status
                if piece.dropped or (self._abandoned and not piece.finalising):
                    return "stopped", piece.doc, 503
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "pending", piece.doc, 202
                self._cond.wait(remaining)

    def document_of(self, piece: _Piece) -> PieceDocument:
        """The piece's document as it stands."""
        with self._cond:
            return piece.doc

    # ------------------------------------------------------------------
    # S19 - S23: changing what a piece wears
    # ------------------------------------------------------------------
    def add_item(self, piece_id: str, request: ItemRequest) -> _Change:
        """Put an item on a piece and queue the rebuild (S19, S20).

        Inputs: the piece's id and a checked ItemRequest.  Output: the
        accepted change; ``wait_change`` waits for its end.

        Errors (nothing has changed when one is raised)
            ChangeRefused  404 no such piece; 409 'NotReady' the piece is not
                           DONE; 409 'Busy' another change of it is still
                           being rebuilt; 409 'ItemExists' it already has an
                           item of that name (also one that differs only in
                           capital letters); 409 'TooManyItems'; 409
                           'NotChangeable' its drawings or base recipe are
                           gone; 500 'InternalError'
            StoreBusy      the queue is full
            StoreStopping  the server is shutting down
            StoreFailure   the drawing could not be stored
        """
        item = Item(
            id=request.id,
            placement=request.placement,
            x=request.x,
            y=request.y,
            scale=request.scale,
            rotate_deg=request.rotate_deg,
            flip=request.flip,
            thickness=request.thickness,
            hidden=request.hidden,
        )
        return self._begin_change(piece_id, _Plan("add", item.id, item=item, drawing=request.drawing))

    def modify_item(self, piece_id: str, item_id: str, request: ItemChange) -> _Change:
        """Change how an item is worn, or its drawing, and queue the rebuild
        (S19, S20).  Only the fields that are given (not None) change; with
        only a new drawing the outfit's revision still goes up by one.

        Errors: as ``add_item``, but 404 also when the piece has no item
        called ``item_id`` (or ``item_id`` is not a valid item id), and never
        'ItemExists' or 'TooManyItems'.
        """
        fields = {
            name: getattr(request, name)
            for name in ("placement", "x", "y", "scale", "rotate_deg", "flip", "thickness", "hidden")
            if getattr(request, name) is not None
        }
        return self._begin_change(piece_id, _Plan("modify", item_id, fields=fields, drawing=request.drawing))

    def remove_item(self, piece_id: str, item_id: str) -> _Change:
        """Take an item off and queue the rebuild (S19, S20).  Its drawing is
        removed when the rebuild has succeeded.

        Errors: as ``modify_item``.
        """
        return self._begin_change(piece_id, _Plan("remove", item_id))

    def _begin_change(self, piece_id: object, plan: _Plan) -> _Change:
        """The one way a change of a piece's items is accepted.

        In this order (S23): the piece must be known, DONE and not being
        changed already - it is then marked as changing; the new outfit is
        worked out with the items module; the drawings and the base recipe
        must still be there; the queue must have room; the request's drawing
        is stored and the rebuild is queued.  If any step refuses, the mark
        is taken off again and the piece is exactly as it was.
        """
        if not isinstance(piece_id, str) or not is_item_id(plan.item_id):
            raise ChangeRefused(404, "NotFound", _NO_PIECE if not isinstance(piece_id, str) else _NO_ITEM)
        with self._cond:
            if self._stopping:
                raise StoreStopping()
            piece = self._pieces.get(piece_id)
            if piece is None:
                raise ChangeRefused(404, "NotFound", _NO_PIECE)
            if piece.status is not PieceStatus.DONE:
                if piece.status is PieceStatus.FAILED:
                    text = "This piece could not be made, so it cannot be changed. Its document says why."
                else:
                    text = "This piece is not finished yet. Ask again in a moment."
                raise ChangeRefused(409, "NotReady", text)
            if piece.changing or self._rebuilding(piece):
                raise ChangeRefused(
                    409, "Busy", "Another change of this piece is still being rebuilt. Try again when it has finished."
                )
            piece.changing = True
            doc = piece.doc
        slot = False
        touched = False
        queued = False
        try:
            outfit = self._new_outfit(piece, doc, plan)
            # S21: a file another program holds for a moment - a drawing that
            # is to go, something in the folder this change builds into - is
            # waited for before the change is turned away.
            drawings_ok, left = self._settle(piece, SAVE_RETRY_SECONDS, outfit.revision)
            if not drawings_ok or outfit.revision in left:
                self._note("the folder of piece %s could not be made ready for a change" % piece.id)
                raise StoreFailure()
            self._check_changeable(piece, outfit, new_drawing_for=plan.item_id if plan.kind == "add" else None)
            with self._cond:
                if self._stopping:
                    raise StoreStopping()
                if self._full_locked():
                    raise StoreBusy(self._retry_after_locked())
                self._queued += 1
                slot = True
            touched = True
            job = self._prepare_change(piece, doc, outfit, plan)
            with self._cond:
                if self._stopping:
                    raise StoreStopping()
                self._queue.append(job)
                queued = True
                self._cond.notify_all()
            assert job.change is not None
            return job.change
        except (ChangeRefused, StoreBusy, StoreStopping, StoreFailure):
            raise
        except BaseException as exc:
            self._note(
                "a change of piece %s could not be set up (%s)" % (piece.id, printable(type(exc).__name__, 60))
            )
            raise StoreFailure() from None
        finally:
            if not queued:
                if touched:
                    # the request's drawing goes, the previous one comes back
                    self._settle(piece, SAVE_RETRY_SECONDS)
                with self._cond:
                    if slot:
                        self._queued -= 1
                    piece.changing = False
                    self._cond.notify_all()

    def _new_outfit(self, piece: _Piece, doc: PieceDocument, plan: _Plan) -> Outfit:
        """What the piece wears after the change, worked out with the public
        functions of the items module (S19).  Raises ChangeRefused."""
        try:
            outfit = Outfit(revision=doc.revision, items=doc.items)
        except ValueError:
            raise ChangeRefused(409, "NotChangeable", _NOT_CHANGEABLE) from None
        ids = [item.id for item in outfit.items]
        if plan.kind == "add":
            assert plan.item is not None
            for known in ids:
                if known == plan.item_id:
                    raise ChangeRefused(
                        409,
                        "ItemExists",
                        "This piece already has an item called '%s'. Choose another name, or change or "
                        "remove that item." % known,
                    )
                if known.lower() == plan.item_id.lower():
                    raise ChangeRefused(
                        409,
                        "ItemExists",
                        "This piece already has an item called '%s'. A name that differs only in capital "
                        "letters cannot be kept next to it; choose another name." % known,
                    )
        elif plan.item_id not in ids:
            raise ChangeRefused(404, "NotFound", _NO_ITEM)
        try:
            add_item, modify_item, remove_item = self._wardrobe()
            if plan.kind == "add":
                new = add_item(outfit, plan.item)
            elif plan.kind == "remove":
                new = remove_item(outfit, plan.item_id)
            elif plan.fields:
                new = modify_item(outfit, plan.item_id, dict(plan.fields))
            else:
                # Only a new drawing: nothing about how the item is worn
                # changes, but the outfit's revision still goes up by one.
                new = Outfit(revision=outfit.revision + 1, items=outfit.items)
        except ItemExistsError:
            raise ChangeRefused(
                409, "ItemExists", "This piece already has an item called '%s'." % plan.item_id
            ) from None
        except TooManyItemsError:
            raise ChangeRefused(
                409,
                "TooManyItems",
                "This piece already wears the most items allowed (%d). Take one off first." % MAX_ITEMS,
            ) from None
        except ItemNotFoundError:
            raise ChangeRefused(404, "NotFound", _NO_ITEM) from None
        except ItemsInputError as exc:
            text = self._safe_text(exc, self._scrub.clean)[:1500] or "The change cannot be used."
            raise ChangeRefused(400, "BadRequest", text) from None
        except Sketch2PieceError as exc:
            error = self._expected_error(exc, self._scrub.clean)
            raise ChangeRefused(422, error.kind, error.message) from None
        except BaseException as exc:
            self._note(
                "the new outfit of piece %s could not be worked out: %s: %s"
                % (piece.id, printable(type(exc).__name__, 60), self._safe_text(exc, self._scrub.clean)[:240])
            )
            raise ChangeRefused(500, "InternalError", _INTERNAL_CHANGE) from None
        expected = {item.id for item in outfit.items}
        if plan.kind == "add":
            expected.add(plan.item_id)
        elif plan.kind == "remove":
            expected.discard(plan.item_id)
        if (
            not isinstance(new, Outfit)
            or new.revision <= doc.revision
            or {item.id for item in new.items} != expected
            or not all(is_item_id(item.id) for item in new.items)
        ):
            # Building into the folder that is being served, or with drawings
            # the server does not have, must never happen.
            self._note("the items module gave back an outfit that does not fit the change of piece %s" % piece.id)
            raise ChangeRefused(500, "InternalError", _INTERNAL_CHANGE)
        return new

    def _check_changeable(self, piece: _Piece, outfit: Outfit, new_drawing_for: str | None) -> None:
        """Raise ChangeRefused ('NotChangeable', S23) unless the piece's
        folder still holds what a rebuild needs: the piece's drawing, its
        base recipe, and the drawing of every item of ``outfit`` - except the
        one that arrives with this very request."""
        ok = (
            self._own_folder(piece)
            and _is_plain_dir(piece.folder)
            and _is_plain_dir(piece.folder / DRAWINGS_DIR)
            and _is_plain_file(self._base_drawing(piece))
            and _is_plain_file(piece.folder / BASE_RECIPE)
        )
        if ok:
            for item in outfit.items:
                if item.id != new_drawing_for and not _is_plain_file(self._item_drawing(piece, item.id)):
                    ok = False
                    break
        if not ok:
            raise ChangeRefused(409, "NotChangeable", _NOT_CHANGEABLE)

    def _settings_of(self, piece: _Piece, doc: PieceDocument) -> tuple[_Settings, str]:
        """The settings of the request that made the piece, read from its
        private ``build_settings.json``.  When that file is missing or
        unusable (a piece from before it existed, or one put there by hand)
        the settings are made up from the piece's document instead and a note
        for the new document's warnings says so.  The name is always the
        document's."""
        path = os.path.join(piece.folder, SETTINGS_FILE)
        try:
            if not _is_plain_file(path) or os.path.getsize(path) > MAX_DOCUMENT_BYTES:
                raise ValueError("no usable settings file")
            # S21: a settings file another program holds for a moment is
            # waited for, so that the piece is not rebuilt with other settings
            # than its own.
            raw = _patiently(
                lambda: _read_small(path, MAX_DOCUMENT_BYTES + 1), time.monotonic() + SAVE_RETRY_SECONDS
            )
            settings = _Settings.model_validate_json(raw)
            if settings.name != doc.name:
                settings = settings.model_copy(update={"name": doc.name})
            return settings, ""
        except (OSError, ValueError):
            pass
        keys = set(doc.files)
        formats = tuple(kind for kind in ExportFormat if kind.value in keys)
        settings = _Settings(
            name=doc.name,
            formats=formats or None,
            sprites=None if "sprites" in keys else 0,
        )
        return settings, (
            "server: the settings this piece was first made with were not found on the server; "
            "the usual ones were used for rebuilding it."
        )

    def _prepare_change(self, piece: _Piece, doc: PieceDocument, outfit: Outfit, plan: _Plan) -> _Job:
        """Store the request's drawing and make the BuildRequest of rule S20.
        The caller holds the piece's ``changing`` mark and undoes everything
        with ``_settle`` if this (or anything after it) fails."""
        config = self.config
        if plan.drawing is not None:
            target = os.fspath(self._item_drawing(piece, plan.item_id))
            drawing = plan.drawing
            # S21: the item's present drawing may have been written a moment
            # ago and still be held by another program - that is waited for.
            patient_until = time.monotonic() + SAVE_RETRY_SECONDS

            def write() -> None:
                with open(target, "wb") as handle:
                    handle.write(drawing)

            if plan.kind == "modify":
                # The item's present drawing is put aside under a name that
                # says which revision it belongs to; it comes back if the
                # change does not happen and goes if it does.
                aside = "%s.r%d" % (target, doc.revision)
                _patiently(lambda: os.replace(target, aside), patient_until, aside)
            _patiently(write, patient_until, target)
        settings, note = self._settings_of(piece, doc)
        sketch = self._base_drawing(piece)
        pictures = {item.id: self._item_drawing(piece, item.id) for item in outfit.items}
        fields: dict = {
            "sketch": sketch,
            "out_dir": self._revision_dir(piece, outfit.revision),
            "description": settings.description,
            "name": settings.name,
            "model": ModelConfig(),  # changing an item never asks a model
            "recipe_file": piece.folder / BASE_RECIPE,
            "height_mm": settings.height_mm,
            "mesh_step": settings.mesh_step,
            "blender": config.blender,
            "blender_path": config.blender_path,
            "outfit": outfit,
            "item_pictures": pictures,
        }
        fields.update(self._optional_fields(settings))
        request = BuildRequest(**fields)
        own = Scrubber([sketch, *pictures.values()])
        general = self._scrub
        job = _Job(piece, lambda text: general.clean(own.clean(text)))
        job.request = request
        job.change = _Change(piece, outfit)
        job.notes = (note,) if note else ()
        return job

    def _run_change(self, job: _Job) -> None:
        """One accepted change, run by a worker: the piece is entered in
        ``_REBUILDING`` for as long as its rebuild runs - also when the
        server has been stopped meanwhile - then rebuilt and recorded.  Never
        raises."""
        piece, change = job.piece, job.change
        assert change is not None and job.request is not None
        mark = (self._key, piece.id)
        with _REGISTRY_LOCK:
            _REBUILDING[mark] = _REBUILDING.get(mark, 0) + 1
            job.marked = True
        try:
            self._rebuild(job)
        finally:
            self._unmark(job)

    def _unmark(self, job: _Job) -> None:
        """Take the job's rebuild out of ``_REBUILDING`` (once; calling it
        again does nothing).  Done BEFORE the piece is free for the next
        change, so that a caller who sends one the moment the answer arrives
        is not turned away.  Never call it with the store's lock held."""
        mark = (self._key, job.piece.id)
        with _REGISTRY_LOCK:
            if not job.marked:
                return
            job.marked = False
            count = _REBUILDING.get(mark, 0) - 1
            if count > 0:
                _REBUILDING[mark] = count
            else:
                _REBUILDING.pop(mark, None)

    def _rebuild(self, job: _Job) -> None:
        """Run the build of a change and record how it ended.  Never raises."""
        piece, change = job.piece, job.change
        assert change is not None and job.request is not None
        started = time.monotonic()
        report: BuildReport | None = None
        failure: tuple[int, PieceError] | None = None
        try:
            try:
                outcome = self._build(job.request)
                if isinstance(outcome, BuildReport):
                    report = outcome
                else:
                    self._note(
                        "the rebuild of piece %s gave back %s instead of a build report"
                        % (piece.id, printable(type(outcome).__name__, 60))
                    )
            except Sketch2PieceError as exc:
                failure = (422, self._expected_error(exc, job.clean))
            except BaseException as exc:  # a build must never take the worker down
                self._note(
                    "the rebuild of piece %s failed unexpectedly: %s: %s"
                    % (piece.id, printable(type(exc).__name__, 60), self._safe_text(exc, job.clean)[:240])
                )
            self._finish_change(job, report, failure, time.monotonic() - started)
        except BaseException as exc:  # last resort: never leave a change hanging
            self._note(
                "the change of piece %s could not be recorded: %s" % (piece.id, printable(type(exc).__name__, 60))
            )
            self._finish_change_bare(job)

    def _finish_change(
        self,
        job: _Job,
        report: BuildReport | None,
        failure: tuple[int, PieceError] | None,
        seconds: float,
    ) -> None:
        """Record how a rebuild ended (S21, S22).

        Success: the new document is made and saved as ``piece.json``; then
        document and table of files are switched together; then the previous
        revision's folder and the drawings no longer needed are removed.
        Failure - of the build, or of describing or saving its result: the
        piece keeps its document and files, and what the change had put into
        its folder is taken out again.  Only then is the waiting caller told.
        """
        piece, change = job.piece, job.change
        assert change is not None
        with self._cond:
            if self._abandoned:
                # The server gave up waiting for this rebuild: the change is
                # forgotten and the piece is as it was before it (S14).
                self._running -= 1
                change.dropped = True
                self._cond.notify_all()
                discard = True
            else:
                change.finalising = True
                old = piece.doc
                discard = False
                self._recording += 1
        if discard:
            self._settle_late(piece)
            return
        try:
            self._record_change(job, report, failure, seconds, old)
        finally:
            with self._cond:
                self._recording -= 1
                self._cond.notify_all()

    def _record_change(
        self,
        job: _Job,
        report: BuildReport | None,
        failure: tuple[int, PieceError] | None,
        seconds: float,
        old: PieceDocument,
    ) -> None:
        """The second half of ``_finish_change``: everything that is written
        down about a rebuild that has ended."""
        piece, change = job.piece, job.change
        assert change is not None
        doc: PieceDocument | None = None
        files: dict[str, str] = {}
        if report is not None:
            try:
                doc, files = self._done_document(
                    piece,
                    report,
                    job.clean,
                    finished=old.finished or micros_to_text(now_micros()),
                    revision=change.outfit.revision,
                    items=change.outfit.items,
                    recipe_origin=old.recipe_origin or report.recipe_origin,
                    notes=job.notes,
                )
            except Exception as exc:
                doc = None
                self._note(
                    "the result of the change of piece %s could not be described: %s"
                    % (piece.id, printable(type(exc).__name__, 60))
                )
            # The saved record is what a restart goes by: without it the
            # change has not happened.
            if doc is not None and not self._save_document(piece, doc):
                doc = None
        if doc is None:
            status, error = failure if failure is not None else (
                500, PieceError(kind="InternalError", message=_INTERNAL_CHANGE)
            )
            # The document is unchanged: the folder goes back to it - the new
            # revision's folder goes, an item's previous drawing comes back
            # (S21; a file held for a moment is waited for).
            self._settle(piece, SAVE_RETRY_SECONDS, change.outfit.revision)
            with self._cond:
                change.status, change.error = status, error
        else:
            with self._cond:
                piece.doc = doc  # S22: the document and the files switch together
                piece.files = files
            # The previous revision goes (an idle worker tries again if a file
            # in it is in use), and so does the drawing of an item taken off.
            _, left = self._settle(piece, SAVE_RETRY_SECONDS)
            with self._cond:
                change.status, change.document = 200, doc
                if left:
                    self._leftovers.add(piece)
        self._unmark(job)
        with self._cond:
            self._running -= 1
            self._took_locked(seconds)
            piece.changing = False
            victims = self._take_victims_locked()
            self._cond.notify_all()
        self._remove_victims(victims)
        with self._cond:
            change.done = True
            self._cond.notify_all()

    def _finish_change_bare(self, job: _Job) -> None:
        """The last resort when recording a rebuild's end itself went wrong:
        the caller is told 'InternalError' and the piece is free again.
        Never raises."""
        piece, change = job.piece, job.change
        self._settle_late(piece)
        self._unmark(job)
        with self._cond:
            if change is not None and not change.done and not change.dropped:
                if piece.changing:
                    self._running -= 1
                    piece.changing = False
                if change.status != 200:
                    change.status = 500
                    change.error = PieceError(kind="InternalError", message=_INTERNAL_CHANGE)
                change.done = True
            self._cond.notify_all()

    def wait_change(self, change: _Change) -> tuple[str, int, PieceDocument | PieceError | None]:
        """Wait until an accepted change has ended (S21: these requests
        always wait).

        Returns ``("done", 200, document)`` when the piece was rebuilt,
        ``("failed", 422 or 500, error)`` when it could not be - the piece is
        then exactly as it was - or ``("stopped", 503, None)`` when the
        server is shutting down and the change is forgotten.
        """
        with self._cond:
            while True:
                if change.done:
                    if change.status == 200 and change.document is not None:
                        return "done", 200, change.document
                    error = change.error or PieceError(kind="InternalError", message=_INTERNAL_CHANGE)
                    return "failed", change.status if change.status in (422, 500) else 500, error
                if change.dropped or (self._abandoned and not change.finalising):
                    return "stopped", 503, None
                self._cond.wait()

    # ------------------------------------------------------------------
    # S6 - handing out files
    # ------------------------------------------------------------------
    def _checked_path(self, piece: _Piece, revision: int, path: str) -> str | None:
        """``path`` if it is a file sitting directly in the piece's own
        ``r<revision>`` folder, else None.  Links are resolved first, so a
        file or folder that has been swapped for a link to somewhere else -
        the drawings folder, for instance - is refused."""
        try:
            if _is_link(os.fspath(piece.folder)):
                return None
            real = os.path.realpath(path, strict=True)
            folder = os.path.realpath(piece.folder, strict=True)
        except (OSError, ValueError):
            return None
        home = os.path.normcase(os.path.join(folder, revision_dir_name(revision)))
        if os.path.normcase(os.path.dirname(real)) != home or not os.path.isfile(real):
            return None
        return real

    def open_file(self, piece: _Piece, name: object) -> tuple[IO[bytes], int] | None:
        """A copy of one of the piece's files as it is NOW, ready to be sent:
        ``(stream, size)``.

        ``name`` is looked up in the piece's own table of files - it is never
        used to build a path - at the moment the copy is made, so a caller
        who asks while a change is being switched in gets either the old file
        or the new one, never nothing (S22).  None when the name is not
        listed, the piece is not DONE or was removed meanwhile, or the file
        is no longer there.  The caller closes the stream.

        Errors: OSError when the copy could not be made (for example the
        temporary folder is full).
        """
        if not isinstance(name, str):
            return None
        with piece.io_lock:
            with self._cond:
                if piece.removed or piece.status is not PieceStatus.DONE:
                    return None
                path = piece.files.get(name)
                revision = piece.doc.revision
            if path is None:
                return None
            real = self._checked_path(piece, revision, path)
            if real is None:
                return None
            spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES, dir=self._tmp_root)
            try:
                with open(real, "rb") as handle:
                    shutil.copyfileobj(handle, spool, CHUNK * 4)
            except FileNotFoundError:
                spool.close()
                return None
            except BaseException:
                spool.close()
                raise
        size = spool.tell()
        spool.seek(0)
        return spool, size

    def open_bundle(self, piece: _Piece) -> tuple[IO[bytes], int] | None:
        """A zip of every file the piece lists NOW, each under its plain
        name, ready to be sent: ``(stream, size)``.  All of them come from
        the same revision.  The drawings are never in it: they are in no
        table of files.  None when the piece is not DONE or was removed
        meanwhile.  A listed file that has vanished from disk is left out.
        The caller closes the stream.

        Errors: OSError when the zip could not be written.
        """
        with piece.io_lock:
            with self._cond:
                if piece.removed or piece.status is not PieceStatus.DONE:
                    return None
                files = dict(piece.files)
                revision = piece.doc.revision
            spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES, dir=self._tmp_root)
            try:
                with zipfile.ZipFile(spool, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for name in sorted(files):
                        real = self._checked_path(piece, revision, files[name])
                        if real is not None:
                            archive.write(real, arcname=name)
            except BaseException:
                spool.close()
                raise
        size = spool.tell()
        spool.seek(0)
        return spool, size

    # ------------------------------------------------------------------
    # stopping
    # ------------------------------------------------------------------
    def begin_stop(self) -> None:
        """Take no new work and give up what is still waiting.  A waiting new
        piece goes entirely - folder and drawing; a waiting change is
        forgotten and its piece is as it was before it."""
        with self._cond:
            if self._stopping:
                return
            self._stopping = True
            dropped = list(self._queue)
            self._queue.clear()
            for job in dropped:
                self._queued -= 1
                if job.change is not None:
                    job.change.dropped = True
                else:
                    job.piece.dropped = True
            self._cond.notify_all()
        for job in dropped:
            _remove_quietly(job.tmp_dir)
            try:
                if job.change is not None:
                    self._settle(job.piece)
                else:
                    self._remove_folder(job.piece)
            except Exception:
                pass

    def finish_stop(self, grace: float) -> None:
        """Let running builds finish for at most ``grace`` seconds, then
        abandon the rest: whatever such a build still produces is thrown away
        when it returns."""
        deadline = time.monotonic() + max(0.0, grace)
        with self._cond:
            while self._running > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            self._abandoned = True
            self._cond.notify_all()
            # A build that had ended in time may still be being written down:
            # wait for that, so that nothing changes on disk once stop() has
            # returned (builds that end later are thrown away).
            limit = time.monotonic() + _RECORDING_PATIENCE_S
            while self._recording > 0:
                remaining = limit - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            threads = list(self._threads)
            leftovers = list(self._leftovers)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=0.5)
        self._sweep(leftovers)
        self._sweep_doomed()
