"""``make_server`` and the server it returns (private).

A server is three things put together: the listening socket and its request
handlers (``_http``), the table of pieces with its build workers
(``_store``), and the switch that starts and stops both (here).
"""

from __future__ import annotations

import errno
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

from contracts.pipeline import BuildReport, BuildRequest
from contracts.server import (
    BuildFunction,
    RunningServer,
    ServerConfig,
    ServerInputError,
    ServerStartError,
)

from ._common import (
    STOP_GRACE_SECONDS,
    PasswordCheck,
    RequestLog,
    Scrubber,
    operator_note,
    printable,
    tool_version,
)
from ._http import PieceHTTPServer, ServerContext
from ._store import PieceStore

_POLL_SECONDS = 0.1
"""How often the listening loop looks whether it has been asked to stop."""


def _pipeline_build(request: BuildRequest) -> BuildReport:
    """The real pipeline.  It is loaded here, on first use, so that a server
    given a stand-in ``build`` never loads it at all."""
    from sketch2piece.pipeline import build_piece

    return build_piece(request)


def _wardrobe():
    """The three public functions of the items module that work out what a
    piece wears after a change (contracts/items.py), loaded on first use:
    ``(add_item, modify_item, remove_item)``."""
    from sketch2piece.items import add_item, modify_item, remove_item

    return add_item, modify_item, remove_item


def _bind_problem(error: OSError, host: str, port: int) -> str:
    code = error.errno
    windows_code = getattr(error, "winerror", None)
    if code == errno.EADDRINUSE or windows_code == 10048:
        return (
            "Port %d is already in use on this computer - perhaps the server is already running. "
            "Stop the other program, or choose another port with --port (for example --port %d)."
            % (port, port + 1 if port < 65535 else 8765)
        )
    if code in (errno.EACCES, errno.EPERM) or windows_code == 10013:
        return (
            "This computer does not allow port %d to be used (it is reserved or held by another program). "
            "Choose another port with --port, for example --port 8765." % port
        )
    if code == errno.EADDRNOTAVAIL or windows_code == 10049:
        return (
            "The address '%s' does not belong to this computer. Use 127.0.0.1 for this computer only "
            "or 0.0.0.0 for every network it is on." % printable(host, 80)
        )
    return "The server could not claim port %d at '%s' (%s)." % (port, printable(host, 80), type(error).__name__)


def _claim_port(config: ServerConfig, holder: list) -> tuple[PieceHTTPServer, int]:
    """Create the listening socket: the port is claimed, nothing is answered
    yet.  Raises ServerStartError in plain words when that is not possible."""
    host, port = config.host, config.port
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except (OSError, UnicodeError):
        raise ServerStartError(
            "The address '%s' is not known on this computer. Use 127.0.0.1 for this computer only "
            "or 0.0.0.0 for every network it is on." % printable(host, 80)
        ) from None
    found = [item for item in found if item[0] in (socket.AF_INET, socket.AF_INET6)]
    found.sort(key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    if not found:
        raise ServerStartError("The address '%s' cannot be listened on." % printable(host, 80))
    family, address = found[0][0], found[0][4]
    try:
        return PieceHTTPServer(address, family, holder), family
    except OSError as error:
        raise ServerStartError(_bind_problem(error, host, port)) from None
    except (OverflowError, ValueError):
        raise ServerStartError("Port %d cannot be used." % port) from None


def _prepare_data_folder(given: Path) -> Path:
    """Create the folder for the pieces if needed and make sure it can be
    written.  Returns its absolute path.  Raises ServerStartError."""
    shown = printable(os.fspath(given), 120)
    try:
        folder = Path(os.path.abspath(given))
        folder.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        raise ServerStartError("The folder for the pieces ('%s') cannot be created: a file is in the way." % shown) from None
    except (OSError, ValueError) as error:
        raise ServerStartError(
            "The folder for the pieces ('%s') could not be created (%s)." % (shown, type(error).__name__)
        ) from None
    if not folder.is_dir():
        raise ServerStartError("The place for the pieces ('%s') is not a folder." % shown)
    try:
        handle, probe = tempfile.mkstemp(prefix=".s2p-check-", dir=folder)
        os.close(handle)
        os.remove(probe)
    except (OSError, ValueError) as error:
        raise ServerStartError(
            "The folder for the pieces ('%s') cannot be written to (%s)." % (shown, type(error).__name__)
        ) from None
    return folder


def _url_host(host: str, bound: str, family: int) -> str:
    if family == socket.AF_INET6:
        plain = bound.split("%", 1)[0]
        return "[::1]" if plain in ("::", "0:0:0:0:0:0:0:0") else "[%s]" % plain
    if bound == "0.0.0.0":
        return "127.0.0.1"
    return host


class _PieceServer:
    """A server that has claimed its port (the contract's RunningServer).

    Attributes
        host  the address it listens on, as it was configured
        port  the real port (also when 0 was asked for)
        url   ``http://<host>:<port>``, with 127.0.0.1 in place of 0.0.0.0,
              so it can be used as it is from the same computer
    """

    def __init__(self, config: ServerConfig, build: BuildFunction) -> None:
        password = os.environ.get(config.token_env) if config.token_env else None
        holder: list[ServerContext] = []
        httpd, family = _claim_port(config, holder)
        try:
            data_folder = _prepare_data_folder(config.data_dir)
            tmp_root = tempfile.gettempdir()
            hidden: list[object] = [data_folder, config.data_dir, tmp_root, os.getcwd(), sys.prefix, sys.base_prefix]
            hidden.append(config.blender_path)
            try:
                hidden.append(Path.home())
            except (RuntimeError, OSError):
                pass
            scrubber = Scrubber(hidden)
            store = PieceStore(config, build, data_folder, tmp_root, scrubber, operator_note, _wardrobe)
            store.adopt()
        except BaseException:
            httpd.server_close()
            raise
        holder.append(
            ServerContext(
                config=config,
                store=store,
                password=PasswordCheck(password or None),
                scrubber=scrubber,
                log=RequestLog(scrubber),
                version=tool_version(),
                note=operator_note,
            )
        )
        self._httpd = httpd
        self._store = store
        self._state_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._loop_started = False
        self._stopped = False
        self._thread: threading.Thread | None = None
        self._done = threading.Event()
        self.host: str = config.host
        self.port: int = int(httpd.server_address[1])
        self.url: str = "http://%s:%d" % (_url_host(config.host, str(httpd.server_address[0]), family), self.port)

    def __repr__(self) -> str:
        return "<sketch2piece server at %s>" % self.url

    def _loop(self) -> None:
        try:
            self._httpd.serve_forever(poll_interval=_POLL_SECONDS)
        except Exception:
            pass  # the socket was closed under it: the server is stopping

    def start(self) -> None:
        """Begin answering requests in the background and return at once.

        Calling it again does nothing, and neither does calling it after
        ``stop``.  Errors: ServerStartError if the computer refuses to start
        a background thread.
        """
        with self._state_lock:
            if self._stopped or self._loop_started:
                return
            self._loop_started = True
            thread = threading.Thread(target=self._loop, name="sketch2piece-server", daemon=True)
            try:
                thread.start()
            except RuntimeError:
                self._loop_started = False
                raise ServerStartError("This computer would not start a background thread for the server.") from None
            self._thread = thread
        self._store.start_workers()

    def serve_forever(self) -> None:
        """Answer requests until ``stop`` is called from another thread or
        the program is interrupted (Ctrl+C), then shut down cleanly and
        return.

        If the server was already started with ``start`` this simply waits
        for it to be stopped.  After ``stop`` it returns at once.
        """
        with self._state_lock:
            if self._stopped:
                mode = "stopped"
            elif self._loop_started:
                mode = "background"
            else:
                self._loop_started = True
                mode = "here"
        if mode == "stopped":
            with self._stop_lock:  # let a stop that is under way finish
                return
        try:
            if mode == "here":
                self._store.start_workers()
                self._httpd.serve_forever(poll_interval=_POLL_SECONDS)
            else:
                while not self._done.wait(0.2):
                    pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop accepting requests and free the port.

        Pieces still waiting are given up (their folders, drawing included,
        are removed) and so are changes of items still waiting.  A build that
        is running gets a few seconds to finish; after that it is abandoned
        and whatever it still produces is thrown away - a piece whose items
        were being changed is as it was before the change.  Callers still
        connected are answered if that is quick and hung up on otherwise.
        Safe to call more than once, from any thread, and before ``start``.
        """
        with self._stop_lock:
            with self._state_lock:
                if self._stopped:
                    return
                self._stopped = True
                loop_started = self._loop_started
            self._store.begin_stop()
            if loop_started:
                self._httpd.shutdown()
            try:
                self._httpd.server_close()
            except OSError:
                pass
            self._store.finish_stop(STOP_GRACE_SECONDS)
            self._httpd.wait_until_answered(2.0)
            self._httpd.drop_connections()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
            self._done.set()


def make_server(config: ServerConfig | None = None, build: BuildFunction | None = None) -> RunningServer:
    """Create a server and claim its port.  It does not answer yet: call
    ``start()`` (background) or ``serve_forever()`` (blocking) on the result,
    and ``stop()`` when done.

    Inputs
        config  a ServerConfig, or None for the defaults (this computer only,
                port 8765, pieces kept in ``served`` under the current
                folder).
        build   the function that makes a piece - it is given a BuildRequest
                and returns a BuildReport - or None for the real pipeline
                (``sketch2piece.pipeline.build_piece``, loaded only when the
                first piece is built).

    Output
        A running-server object with ``host``, ``port`` (the real one, also
        when 0 was asked for), ``url`` and the methods ``start``,
        ``serve_forever`` and ``stop``.  It keeps rules S1 - S23 of
        ``contracts/server.py``; addresses, fields and status codes are those
        of ``contracts/server.yaml``.

    What the server keeps on disk
        One folder per piece inside the data folder: the piece's files, its
        document, and - privately, never handed out by any address - the
        drawings it was sent for the piece and for each of its items, which
        it needs to rebuild the piece when its items change.  All of it is
        removed with the piece.  Each folder also holds an empty marker file
        (``.sketch2piece``), put there before anything else, by which the
        server knows the folder as its own.

    A file held for a moment is not a failure (S21)
        When another program (an antivirus program, the search index) holds
        one of the server's own small files at the moment the server wants
        to save, replace or read it - a piece's record, its settings, its
        base recipe, an item's drawing - the server tries again with short
        pauses for up to ``SAVE_RETRY_SECONDS`` (3 s) before it gives up; a
        file let go within a second never makes a request fail.  Other
        pieces are answered meanwhile.  When a save is given up, the record
        on disk is as it was: a change is then answered 500 with the piece
        exactly as before, a new piece whose settings could not be kept is
        answered 500 with nothing left behind.  The same patience is used
        once, for all records together, when the records are read on start.

    Done means saved (S21)
        A piece is never reported as DONE unless its record is on disk.  A
        new piece whose build succeeded but whose record could not be saved
        FAILS: its document says FAILED with kind 'InternalError' (a waiting
        ``POST /api/pieces`` answers 500 with that document, ``GET`` shows
        it), and one line on standard error says so without a folder path.
        Such a piece has no record, so after a restart it is not there: its
        folder, drawing included, is removed with the piece (DELETE, tidying
        up) or, at the latest, on the next start like an unfinished one.

    What happens here, before anything is answered
        * The shared password is read from the environment variable named by
          ``config.token_env``.  Unset, empty, or ``token_env`` None: no
          password is required.
        * The port is claimed.
        * The data folder is created if missing and checked to be writable.
        * Finished pieces found in it are made known again, with their
          items (S14); if there are more than ``config.max_pieces`` the
          oldest are removed (S13).  What a change of items left behind that
          was cut short when the server last stopped is cleared out of those
          pieces' folders.
        * NO DRAWING OUTLIVES ITS PIECE (S14): a folder named like a piece id
          that carries the server's marker but holds no ``piece.json`` that
          says the piece is finished - what a piece that was still being
          made left behind when the server was stopped or killed - is
          removed with everything in it, its drawing included.  If a file in
          it is in use the server starts all the same and tries again later.
          A line on standard error says how many were removed.
        * A FINISHED PIECE IS NEVER REMOVED ON A GUESS (S14): a ``piece.json``
          says the piece is finished when it reads as a JSON object whose
          ``"status"`` is ``"done"`` or ``"failed"``, whatever else is in
          it.  A marked folder with such a record that this version cannot
          take in (another version's record, another piece id), or whose
          record cannot be read at that moment, is left untouched and is not
          listed.  A line on standard error says how many were left alone.
          Neither line holds a folder path; neither appears for a count of
          zero.
        * Everything else in the data folder - a folder without the marker,
          a folder whose name is not a piece id, a link, a file - is left
          alone.

    Errors
        ServerInputError  ``config`` is neither None nor a ServerConfig, or
                          ``build`` is neither None nor callable.  Nothing
                          has been touched.
        ServerStartError  the port cannot be claimed (in use, not allowed,
                          address not on this computer), or the data folder
                          cannot be created, read or written.  The port is
                          free again when this is raised.
    """
    if config is None:
        config = ServerConfig()
    elif not isinstance(config, ServerConfig):
        raise ServerInputError(
            "config must be a ServerConfig or None, not %s." % printable(type(config).__name__, 60)
        )
    if build is None:
        build = _pipeline_build
    elif not callable(build):
        raise ServerInputError(
            "build must be a function that makes a piece, or None, not %s." % printable(type(build).__name__, 60)
        )
    return _PieceServer(config, build)
