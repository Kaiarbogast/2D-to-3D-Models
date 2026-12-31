"""The pieces the server knows, and the queue that builds them (private).

This is everything that is not web traffic: the table of pieces, the folder
each one lives in, the workers that call the pipeline, tidying up old pieces,
reading pieces back after a restart, and handing out a piece's files.

Rules of the house
    * A piece's folder is always ``<data folder>/<piece id>`` - an id the
      server made up itself.  No other folder is ever created or removed.
    * A file is only ever opened by looking its name up in the piece's own
      table of files (built from what the build reported, or from the saved
      ``piece.json`` after a restart).  A name from a caller is never joined
      onto a folder.
    * The uploaded picture and a sent recipe live in a temporary folder
      outside the data folder and are removed as soon as the build ends.

One place per piece
    Everything about a piece hangs on its ``_Piece`` record: the document,
    the folder, the table of files and the lock for its files.  A build is a
    ``_Job`` that goes ``submit`` -> queue -> ``_run`` -> ``_finish``; that
    path is the only one that changes a piece's status or files.  Two things
    can never happen to the same piece at once: its status (kept under the
    store's lock) says whether it is waiting or being built, and everything
    else that would touch it - removing it now, building it again later -
    is refused or has to wait while it is.  An operation that rebuilds an
    existing piece would enter at the queue with a ``_Job`` for the same
    record and leave through ``_finish`` like a first build.
"""

from __future__ import annotations

import collections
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
from typing import IO, Callable

from contracts.common import Sketch2PieceError
from contracts.interpret import ModelConfig
from contracts.pipeline import BuildReport, BuildRequest
from contracts.server import (
    HIDDEN_FILE_KEYS,
    PIECE_DOCUMENT_FILE,
    PieceDocument,
    PieceError,
    PieceRequest,
    PieceStatus,
    ServerConfig,
    ServerStartError,
)
from contracts.sketch import SketchOptions

from ._common import (
    CHUNK,
    MAX_DOCUMENT_BYTES,
    NEVER_SERVED_NAMES,
    PIECE_ID_RE,
    SPOOL_BYTES,
    Scrubber,
    is_servable_name,
    micros_to_text,
    now_micros,
    printable,
    text_to_micros,
)

_INTERNAL_MESSAGE = (
    "Something unexpected went wrong on the server while building this piece. "
    "The person running the server can see a note about it in the server's window."
)
_FINISHED = (PieceStatus.DONE, PieceStatus.FAILED)
_isjunction = getattr(os.path, "isjunction", lambda path: False)


class StoreBusy(Exception):
    """Too many requests are already waiting (S11).  ``retry_after`` is the
    number of seconds a caller is advised to wait."""

    def __init__(self, retry_after: int) -> None:
        super().__init__("busy")
        self.retry_after = retry_after


class StoreStopping(Exception):
    """The server is shutting down and takes no new pieces."""


class StoreFailure(Exception):
    """The server could not set a new piece up (folder or temporary file
    could not be written)."""


class _Piece:
    """What the server remembers about one piece."""

    __slots__ = (
        "id", "name", "folder", "status", "doc", "files", "created_key", "finish_key",
        "http_status", "announced", "finalising", "dropped", "removed", "io_lock",
    )

    def __init__(self, piece_id: str, name: str, folder: Path, doc: PieceDocument, created_key: tuple) -> None:
        self.id = piece_id
        self.name = name
        self.folder = folder
        self.status = doc.status
        self.doc = doc
        self.files: dict[str, str] = {}
        """plain file name -> path on disk; filled when the piece is DONE."""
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
        self.io_lock = threading.Lock()
        """Held while one of the piece's files is open or its folder is being
        removed, so that the two never overlap (Windows cannot delete a file
        that is open)."""


class _Job:
    """One waiting build: the piece, where its upload was parked, and the
    request's settings."""

    __slots__ = ("piece", "tmp_dir", "sketch", "recipe_file", "settings", "clean")

    def __init__(
        self,
        piece: _Piece,
        tmp_dir: str,
        sketch: str,
        recipe_file: str | None,
        settings: dict,
        clean: Callable[[object], str],
    ) -> None:
        self.piece = piece
        self.tmp_dir = tmp_dir
        self.sketch = sketch
        self.recipe_file = recipe_file
        self.settings = settings
        self.clean = clean
        """Takes the server's folders out of a text (S12): the whole path of
        this job's temporary files becomes ``<server>``, and so does the path
        of the data folder wherever it starts a longer path."""


def _sketch_ending(data: bytes) -> str:
    """A fitting file ending for the uploaded picture, judged by its first
    bytes; ``.img`` when it is none of the known picture types (the pipeline
    then says so in its own words)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data.startswith(b"BM"):
        return ".bmp"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".img"


def _remove_quietly(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)


def _force_remove(function, path, _exc) -> None:
    """Second try for a file that is marked read-only."""
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    function(path)


def _rmtree(path: str) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_force_remove)
    else:  # pragma: no cover - older Pythons
        shutil.rmtree(path, onerror=_force_remove)


class PieceStore:
    """The table of pieces, their folders, and the workers that build them.

    Every method may be called from any thread.  Methods never raise on
    account of what a caller of the web interface sent; the three exceptions
    above are the only ones ``submit`` raises.
    """

    def __init__(
        self,
        config: ServerConfig,
        build: Callable[[BuildRequest], BuildReport],
        data_dir: Path,
        tmp_root: str,
        scrubber: Scrubber,
        note: Callable[[str], None],
    ) -> None:
        self.config = config
        self.data_dir = data_dir
        self._build = build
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

    # ------------------------------------------------------------------
    # S14 - reading finished pieces back on start
    # ------------------------------------------------------------------
    def adopt(self) -> None:
        """Make every finished piece found in the data folder known again.

        A folder counts when it sits directly in the data folder, is a real
        folder (not a link), is named like a piece id and holds a
        ``piece.json`` that is a valid document for that same id with status
        DONE or FAILED and file addresses of the shape the contract describes
        (``/api/pieces/<id>/files/<plain name>``).  Everything else is left
        alone and ignored.  Afterwards the oldest pieces beyond
        ``max_pieces`` are removed (S13).

        Errors: ServerStartError when the data folder cannot be listed.
        """
        try:
            with os.scandir(self.data_dir) as listing:
                entries = list(listing)
        except OSError as exc:
            raise ServerStartError(
                "The folder for the pieces cannot be read (%s)." % type(exc).__name__
            ) from None
        found: list[tuple[int, int, _Piece]] = []
        for entry in entries:
            piece = self._adopt_one(entry)
            if piece is not None:
                found.append((piece.created_key[0], piece.finish_key[0], piece))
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
            self._remove_folder(victim)

    def _adopt_one(self, entry: os.DirEntry) -> _Piece | None:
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
            with open(doc_path, "rb") as handle:
                raw = handle.read(MAX_DOCUMENT_BYTES + 1)
            doc = PieceDocument.model_validate_json(raw)
        except (OSError, ValueError):
            return None
        if doc.id != name or doc.status not in _FINISHED:
            return None
        # The addresses in it must have the shape the contract describes -
        # they decide which files of the folder may be handed out.
        if doc.bundle not in (None, "/api/pieces/%s/bundle.zip" % name):
            return None
        files: dict[str, str] = {}
        prefix = "/api/pieces/%s/files/" % name
        for address in doc.files.values():
            if not address.startswith(prefix):
                return None
            file_name = address[len(prefix):]
            if not is_servable_name(file_name):
                return None
            files[file_name] = os.path.join(entry.path, file_name)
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
            with self._cond:
                while not self._queue and not self._stopping:
                    self._cond.wait()
                if self._stopping:
                    return
                job = self._queue.popleft()
                piece = job.piece
                self._queued -= 1
                self._running += 1
                piece.status = PieceStatus.RUNNING
                piece.doc = PieceDocument(
                    id=piece.id, name=piece.name, status=PieceStatus.RUNNING, created=piece.doc.created
                )
            self._run(job)

    def _build_request(self, job: _Job) -> BuildRequest:
        """The BuildRequest of rule S2."""
        config = self.config
        settings = job.settings
        fields: dict = {
            "sketch": Path(job.sketch),
            "out_dir": job.piece.folder,
            "description": settings["description"],
            "name": settings["name"],
            "model": config.model if settings["use_model"] else ModelConfig(),
            "recipe_file": Path(job.recipe_file) if job.recipe_file else None,
            "height_mm": settings["height_mm"],
            "mesh_step": settings["mesh_step"],
            "blender": config.blender,
            "blender_path": config.blender_path,
        }
        if settings["sprites"] is not None:
            fields["sprite_frames"] = settings["sprites"]
        if settings["work_size"] is not None:
            fields["sketch_options"] = SketchOptions(work_size=settings["work_size"])
        if settings["formats"] is not None:
            fields["formats"] = settings["formats"]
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
                _remove_quietly(job.tmp_dir)  # S12: the upload goes as soon as the build ends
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
        """The ``error`` of a piece whose build failed in an expected way
        (S3): the class name and the message of the exception.  Never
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
        """Record how a build ended: save the document, make the piece DONE
        or FAILED, tidy up old pieces, and only then let waiting callers
        know.  This is the one place where a piece's status and files
        change."""
        with self._cond:
            if self._abandoned:
                # The server gave up waiting for this build (S14: it is not
                # brought back), so nothing of it is kept.
                self._running -= 1
                piece.dropped = True
                self._cond.notify_all()
                discard = True
            else:
                piece.finalising = True
                finished = self._next_stamp_locked()
                discard = False
        if discard:
            self._remove_folder(piece)
            return
        doc: PieceDocument | None = None
        files: dict[str, str] = {}
        http_status = 201
        if report is not None:
            try:
                doc, files = self._done_document(piece, report, finished, clean)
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
        self._save_document(piece, doc)
        with self._cond:
            piece.doc = doc
            piece.status = doc.status
            piece.files = files
            piece.http_status = http_status
            piece.finish_key = (finished, self._next_sequence_locked())
            self._running -= 1
            if self._average_build_s is None:
                self._average_build_s = seconds
            else:
                self._average_build_s = 0.7 * self._average_build_s + 0.3 * seconds
            victims = self._take_victims_locked()
            self._cond.notify_all()
        for victim in victims:
            if not self._remove_folder(victim):
                self._note("the folder of the old piece %s could not be removed" % victim.id)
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

    def _done_document(
        self, piece: _Piece, report: BuildReport, finished: int, clean: Callable[[object], str]
    ) -> tuple[PieceDocument, dict[str, str]]:
        """The document of a finished piece (S4) and its table of files.

        A reported file is offered only when it really is a file sitting
        directly in the piece's own folder and has a plain name; anything
        else is left out and mentioned in the warnings.
        """
        folder_real = os.path.normcase(os.path.realpath(piece.folder))
        addresses: dict[str, str] = {}
        files: dict[str, str] = {}
        notes: list[str] = []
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
                if os.path.normcase(os.path.dirname(real)) != folder_real:
                    problem = "it is not in the piece's own folder"
                elif not os.path.isfile(real):
                    problem = "it is not a file"
                elif file_name.lower() in NEVER_SERVED_NAMES:
                    problem = "that file is for the server's own use"
                elif not is_servable_name(file_name):
                    problem = "its name cannot be used in an address"
            if problem is not None:
                notes.append("server: the file reported as '%s' is not offered: %s." % (printable(key, 40), problem))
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
            finished=micros_to_text(finished),
            warnings=tuple(self._safe_text(text, clean) for text in report.warnings) + tuple(notes),
            recipe=recipe,
            recipe_origin=report.recipe_origin,
            stats=stats,
            timings_s=dict(report.timings_s),
            files=addresses,
            bundle="/api/pieces/%s/bundle.zip" % piece.id,
        )
        doc.model_dump_json()  # make sure it can be sent before calling the piece done
        return doc, files

    def _save_document(self, piece: _Piece, doc: PieceDocument) -> None:
        """Write ``piece.json`` (S4), complete or not at all."""
        target = os.path.join(piece.folder, PIECE_DOCUMENT_FILE)
        partial = target + ".tmp"
        try:
            os.makedirs(piece.folder, exist_ok=True)
            with open(partial, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(doc.model_dump_json(indent=2))
                handle.write("\n")
            os.replace(partial, target)
        except Exception as exc:
            self._note(
                "the record of piece %s could not be saved (%s); it will not be known after a restart"
                % (piece.id, printable(type(exc).__name__, 60))
            )
            try:
                os.remove(partial)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # S13 - tidying up, and S7 - removing
    # ------------------------------------------------------------------
    def _take_victims_locked(self) -> list[_Piece]:
        """Forget the pieces that finished longest ago, beyond ``max_pieces``.
        Returns them so that their folders can be removed without the lock."""
        finished = [piece for piece in self._pieces.values() if piece.status in _FINISHED]
        excess = len(finished) - self.config.max_pieces
        if excess <= 0:
            return []
        finished.sort(key=lambda piece: (piece.finish_key, piece.created_key))
        victims = finished[:excess]
        for victim in victims:
            del self._pieces[victim.id]
            victim.removed = True
        return victims

    def _remove_folder(self, piece: _Piece) -> bool:
        """Remove the folder the server made for ``piece``.  True when it is
        gone afterwards.  Only ever touches ``<data folder>/<piece id>``, and
        never follows a link."""
        folder = piece.folder
        if folder.parent != self.data_dir or PIECE_ID_RE.fullmatch(folder.name) is None:
            return False
        with piece.io_lock:
            path = os.fspath(folder)
            if os.path.islink(path) or _isjunction(path):
                return False
            for attempt in range(4):
                try:
                    _rmtree(path)
                    return True
                except FileNotFoundError:
                    return True
                except OSError:
                    time.sleep(0.05 * (attempt + 1))
            return not os.path.lexists(path)

    def delete(self, piece_id: str) -> str:
        """Remove a finished piece (S7).

        Returns ``"removed"``; ``"unknown"`` when there is no such piece;
        ``"busy"`` while it is queued or being built (nothing is removed); or
        ``"failed"`` when its folder could not be removed (the piece is then
        kept, so that it can be tried again).
        """
        with self._cond:
            piece = self._pieces.get(piece_id)
            if piece is None:
                return "unknown"
            if piece.status not in _FINISHED:
                return "busy"
            del self._pieces[piece_id]
            piece.removed = True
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
        """(waiting, being built, known pieces) for the health document."""
        with self._cond:
            return self._queued, self._running, len(self._pieces)

    def documents(self) -> tuple[PieceDocument, ...]:
        """Every known piece's document, newest first (S5)."""
        with self._cond:
            pieces = sorted(self._pieces.values(), key=lambda piece: piece.created_key, reverse=True)
            return tuple(piece.doc for piece in pieces)

    def look_up(self, piece_id: object) -> tuple[_Piece, PieceDocument, dict[str, str]] | None:
        """The piece with this id, its document and its table of files as
        they are right now; None when ``piece_id`` is not the id of a known
        piece (including anything that is not a str)."""
        if not isinstance(piece_id, str) or PIECE_ID_RE.fullmatch(piece_id) is None:
            return None
        with self._cond:
            piece = self._pieces.get(piece_id)
            if piece is None:
                return None
            return piece, piece.doc, piece.files

    def submit(self, request: PieceRequest) -> _Piece:
        """Take a new piece in (S2, S11): make up its id, create its folder,
        park the upload in a temporary file and put the build in the queue.

        Errors
            StoreBusy      ``max_queue`` requests are already waiting; no
                           folder was created
            StoreStopping  the server is shutting down
            StoreFailure   the folder or the temporary file could not be
                           written; nothing is left behind
        """
        config = self.config
        with self._cond:
            if self._stopping:
                raise StoreStopping()
            if self._running + self._queued >= config.workers + config.max_queue:
                raise StoreBusy(self._retry_after_locked())
            piece = self._new_piece_locked(request.name)
            self._pieces[piece.id] = piece
            self._queued += 1
        tmp_dir: str | None = None
        try:
            tmp_dir = tempfile.mkdtemp(prefix="s2p-upload-", dir=self._tmp_root)
            sketch = os.path.join(tmp_dir, "sketch" + _sketch_ending(request.sketch))
            with open(sketch, "wb") as handle:
                handle.write(request.sketch)
            recipe_file = None
            if request.recipe is not None:
                recipe_file = os.path.join(tmp_dir, "recipe.json")
                with open(recipe_file, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(request.recipe.model_dump_json(indent=2))
        except Exception:
            self._undo_admission(piece, tmp_dir)
            raise StoreFailure() from None
        settings = {
            "description": request.description,
            "name": request.name,
            "use_model": request.use_model,
            "height_mm": request.height_mm,
            "mesh_step": request.mesh_step,
            "sprites": request.sprites,
            "work_size": request.work_size,
            "formats": request.formats,
        }
        # The names of this job's temporary files, in every spelling, while
        # they still exist (S12).
        own = Scrubber([sketch, recipe_file, tmp_dir])
        general = self._scrub
        job = _Job(piece, tmp_dir, sketch, recipe_file, settings, lambda text: general.clean(own.clean(text)))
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
            stamp = self._next_stamp_locked()
            doc = PieceDocument(id=piece_id, name=name, status=PieceStatus.QUEUED, created=micros_to_text(stamp))
            return _Piece(piece_id, name, folder, doc, (stamp, self._next_sequence_locked()))
        raise StoreFailure()

    def _undo_admission(self, piece: _Piece, tmp_dir: str | None) -> None:
        _remove_quietly(tmp_dir)
        try:
            os.rmdir(piece.folder)  # only ever the empty folder made a moment ago
        except OSError:
            pass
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
    # S6 - handing out files
    # ------------------------------------------------------------------
    def _checked_path(self, piece: _Piece, path: str) -> str | None:
        """``path`` if it still is a file directly inside the piece's own
        folder, else None."""
        try:
            real = os.path.realpath(path, strict=True)
            folder = os.path.realpath(piece.folder, strict=True)
        except (OSError, ValueError):
            return None
        if os.path.normcase(os.path.dirname(real)) != os.path.normcase(folder) or not os.path.isfile(real):
            return None
        return real

    def open_file(self, piece: _Piece, files: dict[str, str], name: str) -> tuple[IO[bytes], int] | None:
        """A copy of one listed file, ready to be sent: ``(stream, size)``.

        ``name`` is looked up in ``files`` (the piece's own table) - it is
        never used to build a path.  None when the name is not listed, the
        piece was removed meanwhile, or the file is no longer there.  The
        caller closes the stream.

        Errors: OSError when the copy could not be made (for example the
        temporary folder is full).
        """
        path = files.get(name) if isinstance(name, str) else None
        if path is None:
            return None
        with piece.io_lock:
            if piece.removed:
                return None
            real = self._checked_path(piece, path)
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

    def open_bundle(self, piece: _Piece, files: dict[str, str]) -> tuple[IO[bytes], int] | None:
        """A zip of every listed file, each under its plain name, ready to be
        sent: ``(stream, size)``.  None when the piece was removed meanwhile.
        A listed file that has vanished from disk is left out.  The caller
        closes the stream.

        Errors: OSError when the zip could not be written.
        """
        with piece.io_lock:
            if piece.removed:
                return None
            spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES, dir=self._tmp_root)
            try:
                with zipfile.ZipFile(spool, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for name in sorted(files):
                        real = self._checked_path(piece, files[name])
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
        """Take no new pieces and give up the ones still waiting.  Their
        uploads are removed and so are their (still empty) folders."""
        with self._cond:
            if self._stopping:
                return
            self._stopping = True
            dropped = list(self._queue)
            self._queue.clear()
            for job in dropped:
                job.piece.dropped = True
                self._queued -= 1
            self._cond.notify_all()
        for job in dropped:
            _remove_quietly(job.tmp_dir)
            try:
                os.rmdir(job.piece.folder)
            except OSError:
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
            threads = list(self._threads)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=0.5)
