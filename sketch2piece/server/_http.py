"""The web side of the server (private): one request in, one answer out.

HOW A REQUEST IS HANDLED - the order matters and is deliberate
    1. The request line and headers are read (at most HEADER_SECONDS).  If
       they are not a well-formed web request the answer is 400.
    2. Cross-origin "may I?" questions (``OPTIONS``) are answered when
       ``allow_browser`` is on (S16).
    3. PASSWORD (S10).  When one is required, everything except
       ``GET /api/health`` and ``GET /`` must carry it; otherwise 401.  This
       comes before anything else is looked at, so an unauthorised caller
       learns nothing - not even whether an address exists - and nothing of
       the body is taken in.
    4. ADDRESS and METHOD (S8).  Unknown address, unknown piece, unlisted
       file, or an item the piece does not wear (also: an item id that is not
       a valid one) -> 404; known address, wrong method -> 405.
    5. For the requests that change something and wait for a build - a
       piece that is not DONE cannot have its items changed -> 409
       'NotReady' (S23); then, for the ones that carry a body
       (``POST /api/pieces``, ``POST .../items``, ``PATCH .../items/<id>``),
       in this order:
       no usable Content-Length -> 411 (400 if it is not a number);
       Content-Length above ``max_body_bytes`` -> 413;
       Content-Type not ``application/json`` -> 415;
       then, and only then, the body is read (exactly Content-Length bytes)
       and checked with the contract's model for it -> 400 when it does not
       fit; then the store is asked -> for a change the refusals of S23
       (409 'Busy', 'ItemExists', 'TooManyItems', 'NotChangeable'), and 503
       when the queue is full.
    So a request that is unauthorised, misaddressed, too large or of the
    wrong type is answered WITHOUT its body being taken in.  After such an
    answer has been sent, what the caller is still sending is thrown away
    unseen for a short while (never stored, bounded in time and amount) -
    only so that the caller's computer delivers the answer instead of
    reporting a broken connection.

    Every connection carries exactly one request and is then closed.  Every
    answer goes through ``_respond``, which also writes the one log line
    (S18).  Whatever goes wrong inside ends as a JSON error (S17), never as a
    traceback.
"""

from __future__ import annotations

import http
import io
import os
import re
import socket
import socketserver
import threading
import time
from dataclasses import dataclass
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import IO, Callable, Iterable
from urllib.parse import unquote

from pydantic import ValidationError

from contracts.server import (
    ErrorDocument,
    HealthDocument,
    ItemChange,
    ItemRequest,
    PieceError,
    PieceList,
    PieceRequest,
    PieceStatus,
    ServerConfig,
)

from ._common import (
    BODY_BASE_SECONDS,
    BODY_BYTES_PER_SECOND,
    BODY_IDLE_SECONDS,
    CHUNK,
    DRAIN_IDLE_SECONDS,
    DRAIN_MAX_BYTES,
    DRAIN_SECONDS,
    HEADER_SECONDS,
    LINGER_BYTES,
    LINGER_SECONDS,
    MAX_LONG_LINE,
    MAX_REQUEST_LINE,
    WRITE_BASE_SECONDS,
    WRITE_BYTES_PER_SECOND,
    WRITE_IDLE_SECONDS,
    PasswordCheck,
    RequestLog,
    Scrubber,
    content_type_for,
    is_item_id,
    printable,
)
from ._page import PAGE_BYTES, PAGE_POLICY
from ._store import ChangeRefused, PieceStore, StoreBusy, StoreFailure, StoreStopping

_JSON = "application/json"
_METHOD_RE = re.compile(rb"[A-Z]{1,24}")
_ALL_METHODS = "GET, POST, PATCH, DELETE"
_CORS_PREFLIGHT = (
    ("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS"),
    ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
    ("Access-Control-Max-Age", "600"),
)
_BROKEN = "The request could not be understood: it is not a well-formed web request."


@dataclass
class ServerContext:
    """Everything a request handler needs, handed to it by the server."""

    config: ServerConfig
    store: PieceStore
    password: PasswordCheck
    scrubber: Scrubber
    log: RequestLog
    version: str
    note: Callable[[str], None]


class _DeadlineReader(io.RawIOBase):
    """Reads from the caller's connection, but never waits longer than the
    time allowed for the current step - neither for one pause (``idle``) nor
    in total (``seconds``) - so a stalled or dripping caller cannot hold a
    thread for ever."""

    def __init__(self, sock: socket.socket, seconds: float, idle: float) -> None:
        super().__init__()
        self._sock = sock
        self.received = 0
        self._deadline = 0.0
        self._idle = idle
        self.restart(seconds, idle)

    def restart(self, seconds: float, idle: float) -> None:
        self._deadline = time.monotonic() + seconds
        self._idle = idle

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the caller took too long")
        self._sock.settimeout(max(0.001, min(self._idle, remaining)))
        count = self._sock.recv_into(buffer)
        self.received += count
        return count


class PieceHTTPServer(ThreadingHTTPServer):
    """The listening socket.  One thread per connection; the threads never
    keep the program alive on their own."""

    daemon_threads = True
    block_on_close = False
    request_queue_size = 128
    # On Windows "reuse address" would let a second program listen on the
    # very same port without any error; elsewhere it only lets the server be
    # restarted at once.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple, family: int, context_holder: list) -> None:
        self.address_family = family
        self._context_holder = context_holder
        self._connections_lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._unanswered = 0
        super().__init__(address, PieceRequestHandler)

    @property
    def context(self) -> ServerContext:
        return self._context_holder[0]

    def server_bind(self) -> None:
        # Not HTTPServer.server_bind: that one looks the computer's full
        # network name up, which can take seconds and contacts a name server.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = port

    def process_request(self, request, client_address) -> None:
        with self._connections_lock:
            self._connections.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request) -> None:
        with self._connections_lock:
            self._connections.discard(request)
        super().shutdown_request(request)

    def handle_error(self, request, client_address) -> None:
        # The standard version prints a traceback.  Nothing a caller does is
        # worth one; the handler has already answered if it could.
        pass

    def request_begun(self) -> None:
        """A complete request has arrived and is owed an answer."""
        with self._connections_lock:
            self._unanswered += 1

    def request_answered(self) -> None:
        with self._connections_lock:
            self._unanswered -= 1

    def wait_until_answered(self, seconds: float) -> None:
        """Give answers that are owed a moment to be sent (used when
        stopping).  Callers that are merely connected - idle, stalled, or
        slow to hang up - are not waited for."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with self._connections_lock:
                if self._unanswered <= 0:
                    return
            time.sleep(0.02)

    def drop_connections(self) -> None:
        """Hang up on whoever is still connected (used when stopping)."""
        with self._connections_lock:
            remaining = list(self._connections)
        for connection in remaining:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _split_address(target: str) -> list[str] | None:
    """The address path as a list of decoded segments, or None when the
    request target is not a path at all.

    The query (``?...``) is ignored.  Each segment is percent-decoded once
    AFTER splitting at ``/``, so an encoded slash or ``..`` stays inside its
    segment as ordinary text and can only fail to match a known name.
    """
    if not target.startswith("/"):
        return None
    path = target.split("#", 1)[0].split("?", 1)[0]
    return [unquote(segment, encoding="utf-8", errors="replace") for segment in path.split("/")[1:]]


def _describe_validation(error: ValidationError, example: str) -> str:
    """A short plain message for a body that does not fit the contract's
    model for it.  It names the field and the rule that was broken, and never
    repeats the value that was sent.  ``example`` shows what a body of the
    right kind looks like."""
    try:
        problems = error.errors(include_url=False, include_input=False, include_context=False)
    except Exception:
        return "The request body is not valid."
    sentences: list[str] = []
    for problem in problems[:5]:
        kind = str(problem.get("type", ""))
        where = problem.get("loc") or ()
        text = str(problem.get("msg", "is not valid"))
        if kind == "json_invalid":
            sentences.append("The request body is not valid JSON.")
            continue
        if kind == "model_type" and not where:
            sentences.append("The request body must be a JSON object, like %s." % example)
            continue
        if not where:
            # a rule about the body as a whole ("give at least one field")
            if text.startswith("Value error, "):
                text = text[len("Value error, "):]
            sentences.append("The request body is not usable: %s." % printable_sentence(text).rstrip("."))
            continue
        field = ".".join(printable(part, 60) for part in where) or "request"
        if kind == "missing":
            text = "is required"
        elif kind == "extra_forbidden":
            text = "is not a field this server knows"
        elif kind == "bytes_invalid_encoding":
            text = "must be the picture file as base64 text"
        elif kind == "bytes_too_short":
            text = "must not be empty"
        else:
            if text.startswith("Value error, "):
                text = text[len("Value error, "):]
            text = printable_sentence(text)
        sentences.append("Field '%s': %s." % (field, text.rstrip(".")))
    if len(problems) > 5:
        sentences.append("(and %d more problems)" % (len(problems) - 5))
    return " ".join(sentences)[:1500] or "The request body is not valid."


def printable_sentence(text: str) -> str:
    """``text`` on one line, without control characters, at most 300
    characters."""
    return "".join(ch if ch.isprintable() else " " for ch in text)[:300].strip()


class PieceRequestHandler(BaseHTTPRequestHandler):
    """Answers exactly one request per connection."""

    protocol_version = "HTTP/1.1"
    timeout = HEADER_SECONDS
    disable_nagle_algorithm = True

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def setup(self) -> None:
        super().setup()
        standard = self.rfile
        self._reader = _DeadlineReader(self.connection, HEADER_SECONDS, HEADER_SECONDS)
        self.rfile = io.BufferedReader(self._reader, CHUNK)
        try:
            standard.close()
        except OSError:
            pass
        try:
            # A caller may wait many minutes for a build without a byte
            # moving; this keeps network equipment from dropping the line.
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass
        self._owed = False
        self._responded = False
        self._unread = 0
        self._awaits_continue = False
        self._too_long = False
        self._log_path = "-"
        self.command = None
        self.requestline = ""
        self.request_version = "HTTP/1.1"
        self.close_connection = True

    def log_message(self, format, *args) -> None:  # noqa: A002 - name fixed by the base class
        pass  # the only log is the one line written by _respond (S18)

    def version_string(self) -> str:
        return "sketch2piece"

    def handle_expect_100(self) -> bool:
        # Do not invite the body yet: the password, the address and the size
        # are checked first (see _read_body).
        return True

    def send_error(self, code, message=None, explain=None) -> None:
        # Called by the standard request parser for anything malformed.  Its
        # own answer would be an HTML page repeating the caller's text.
        self._error(400, "BadRequest", _BROKEN)

    def handle(self) -> None:
        context = self.server.context
        try:
            self._one_request()
        except TimeoutError:
            # A caller that sent part of a request and then stalled is told
            # so; one that sent nothing at all is simply let go.
            if self._reader.received and not self._responded:
                self._unread = 0
                self._quietly(lambda: self._error(400, "BadRequest", "The request was not completed in time."))
        except OSError:
            pass  # the caller went away
        except Exception as exc:
            context.note("a request ended with an unexpected problem (%s)" % printable(type(exc).__name__, 60))
            self._quietly(lambda: self._error(500, "InternalError", "Something unexpected went wrong on the server."))
        finally:
            self._settled()

    def _settled(self) -> None:
        """This request is no longer owed an answer (see ``request_begun``)."""
        if self._owed:
            self._owed = False
            self.server.request_answered()

    def _quietly(self, action: Callable[[], None]) -> None:
        try:
            action()
        except Exception:
            pass

    def _one_request(self) -> None:
        line = self.rfile.readline(MAX_REQUEST_LINE + 1)
        if not line:
            return
        if len(line) > MAX_REQUEST_LINE and not line.endswith(b"\n"):
            line = self._skip_long_line(line)
            if line is None:
                return
        self.raw_requestline = line
        if not self.parse_request():
            return  # send_error has answered
        self._owed = True
        self.server.request_begun()
        self._serve()

    def _skip_long_line(self, head: bytes) -> bytes | None:
        """A request line too long to be a known address.  The rest of it is
        skipped (never kept) so that the headers can still be read and the
        request answered like any other unknown address.  Returns a stand-in
        request line, or None when an answer has already been sent."""
        method = head.split(b" ", 1)[0]
        skipped = len(head)
        tail = head[-16:]
        while True:
            more = self.rfile.readline(MAX_REQUEST_LINE + 1)
            if not more:
                return None
            skipped += len(more)
            tail = (tail + more)[-16:]
            if more.endswith(b"\n"):
                break
            if skipped > MAX_LONG_LINE:
                self._unread = DRAIN_MAX_BYTES
                self._log_path = "(address-too-long)"
                self.command = method.decode("ascii", "replace") if _METHOD_RE.fullmatch(method) else None
                if self.server.context.password.required:
                    self._unauthorised()
                else:
                    self._error(404, "NotFound", "There is no such address on this server.")
                return None
        if _METHOD_RE.fullmatch(method) is None:
            self._error(400, "BadRequest", _BROKEN)
            return None
        version = b"HTTP/1.1" if tail.rstrip(b"\r\n").endswith(b" HTTP/1.1") else b"HTTP/1.0"
        self._too_long = True
        return method + b" /- " + version + b"\r\n"

    # ------------------------------------------------------------------
    # answering
    # ------------------------------------------------------------------
    def _respond(
        self,
        status: int,
        body: bytes = b"",
        content_type: str | None = None,
        headers: Iterable[tuple[str, str]] = (),
        stream: IO[bytes] | None = None,
        size: int = 0,
    ) -> None:
        """Send the one answer of this connection and write its log line.

        ``body`` is sent as it is, or ``stream`` (``size`` bytes) when given;
        the stream is closed afterwards.  A caller that has gone away is not
        an error.  A second call does nothing.
        """
        if self._responded:
            if stream is not None:
                stream.close()
            return
        self._responded = True
        context = self.server.context
        try:
            has_body = status != 204
            length = size if stream is not None else len(body)
            lines = [
                "HTTP/1.1 %d %s" % (status, http.HTTPStatus(status).phrase),
                "Server: sketch2piece",
                "Date: " + formatdate(usegmt=True),
                "Connection: close",
                "Cache-Control: no-store",
                "X-Content-Type-Options: nosniff",
            ]
            if context.config.allow_browser:
                lines.append("Access-Control-Allow-Origin: *")
                lines.append("Access-Control-Expose-Headers: Location, Retry-After")
            lines.extend("%s: %s" % pair for pair in headers)
            if has_body:
                lines.append("Content-Type: %s" % (content_type or "application/octet-stream"))
                lines.append("Content-Length: %d" % length)
            head = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii", "replace")
            deadline = time.monotonic() + WRITE_BASE_SECONDS + length / WRITE_BYTES_PER_SECOND
            try:
                if not has_body or self.command == "HEAD":
                    self._send(head, deadline)
                elif stream is None:
                    self._send(head + body, deadline)
                else:
                    self._send(head, deadline)
                    while True:
                        block = stream.read(CHUNK)
                        if not block:
                            break
                        self._send(block, deadline)
            except (OSError, ValueError):
                self._unread = 0  # the caller went away; nothing more to do
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            client = self.client_address[0] if self.client_address else "-"
            context.log.request(client, self.command or "-", self._log_path, status)
            self._settled()
        self._let_caller_finish()

    def _send(self, data: bytes, deadline: float) -> None:
        view = memoryview(data)
        for start in range(0, len(view), CHUNK):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("the caller did not take the answer in time")
            self.connection.settimeout(max(0.001, min(WRITE_IDLE_SECONDS, remaining)))
            self.connection.sendall(view[start:start + CHUNK])

    def _let_caller_finish(self) -> None:
        """Close the connection politely once the answer is out.

        The server says "that was all" and then waits briefly for the caller
        to hang up.  If the request announced a body that was not read, what
        the caller is still sending is thrown away meanwhile - for a bounded
        time and amount (see the top of this file); nothing of it is kept or
        looked at.  Without this a caller still busy sending would be shown
        a broken connection instead of the answer.
        """
        announced = 0 if self._awaits_continue else self._unread
        self._unread = 0
        if announced > 0:
            left, seconds, idle = min(announced, DRAIN_MAX_BYTES), DRAIN_SECONDS, DRAIN_IDLE_SECONDS
        else:
            left, seconds, idle = LINGER_BYTES, LINGER_SECONDS, LINGER_SECONDS
        try:
            try:
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                return  # the caller has gone already
            self._reader.restart(seconds, idle)
            while left > 0:
                block = self.rfile.read1(min(CHUNK, left))
                if not block:
                    break
                left -= len(block)
        except (OSError, ValueError):
            pass

    def _json(self, status: int, model, headers: Iterable[tuple[str, str]] = ()) -> None:
        self._respond(status, model.model_dump_json().encode("utf-8"), _JSON, headers)

    def _error(self, status: int, kind: str, message: str, headers: Iterable[tuple[str, str]] = ()) -> None:
        document = ErrorDocument(error=PieceError(kind=kind, message=message[:2000]))
        self._json(status, document, headers)

    def _unauthorised(self) -> None:
        self._error(
            401,
            "Unauthorized",
            "This server asks for its password. Send it with every request in the header "
            "'Authorization: Bearer <password>'.",
            (("WWW-Authenticate", "Bearer"),),
        )

    def _not_found(self, what: str = "There is no such address on this server.") -> None:
        self._error(404, "NotFound", what)

    def _wrong_method(self, allowed: str) -> None:
        self._error(
            405,
            "MethodNotAllowed",
            "This address does not take %s requests (it takes: %s)." % (printable(self.command, 24), allowed),
            (("Allow", allowed),),
        )

    def _not_ready(self, status: PieceStatus) -> None:
        if status is PieceStatus.FAILED:
            message = "This piece could not be made, so it has no files. Its document says why."
        else:
            message = "This piece is not finished yet. Ask again in a moment."
        self._error(409, "NotReady", message)

    # ------------------------------------------------------------------
    # the request
    # ------------------------------------------------------------------
    def _announced_body(self) -> tuple[str, int]:
        """What the headers say about a body: ``("none", 0)``,
        ``("length", n)``, ``("chunked", 0)`` or ``("bad", 0)``."""
        lengths = self.headers.get_all("Content-Length") or []
        chunked = self.headers.get("Transfer-Encoding") is not None
        if chunked:
            return ("bad", 0) if lengths else ("chunked", 0)
        if not lengths:
            return "none", 0
        values = {value.strip() for value in lengths}
        if len(values) != 1:
            return "bad", 0
        value = values.pop()
        if not (value.isascii() and value.isdigit()) or len(value) > 18:
            return "bad", 0
        return "length", int(value)

    def _serve(self) -> None:
        context = self.server.context
        method = self.command or ""
        words = self.requestline.split()
        target = words[1] if len(words) >= 2 else (self.path or "")
        segments = None if self._too_long else _split_address(target)
        self._log_path = "(address-too-long)" if self._too_long else target.split("?", 1)[0].split("#", 1)[0]

        body_kind, body_length = self._announced_body()
        self._unread = body_length if body_kind == "length" else (0 if body_kind == "none" else DRAIN_MAX_BYTES)
        self._awaits_continue = self.headers.get("Expect", "").strip().lower() == "100-continue"

        # 2. cross-origin question (S16); it never carries a password
        if method == "OPTIONS" and context.config.allow_browser:
            self._respond(204, headers=_CORS_PREFLIGHT)
            return

        # 3. password (S10)
        is_open = method == "GET" and segments in ([""], ["api", "health"])
        if not is_open and not context.password.accepts(self.headers.get("Authorization")):
            self._unauthorised()
            return

        if method == "OPTIONS":  # allow_browser is off (S16)
            self._wrong_method(_ALL_METHODS)
            return

        # 4. address and method (S8)
        if segments is None:
            self._not_found()
        elif segments == [""]:
            if method != "GET":
                self._wrong_method("GET")
            else:
                self._respond(
                    200, PAGE_BYTES, "text/html", (("Content-Security-Policy", PAGE_POLICY),)
                )
        elif segments == ["api", "health"]:
            if method != "GET":
                self._wrong_method("GET")
            else:
                self._health()
        elif segments == ["api", "pieces"]:
            if method == "GET":
                self._json(200, PieceList(pieces=context.store.documents()))
            elif method == "POST":
                self._create(body_kind, body_length)
            else:
                self._wrong_method("GET, POST")
        elif len(segments) in (3, 4, 5) and segments[:2] == ["api", "pieces"]:
            self._piece(method, segments, body_kind, body_length)
        else:
            self._not_found()

    def _health(self) -> None:
        context = self.server.context
        queued, running, pieces = context.store.counts()
        model = context.config.model
        kind = model.kind.value
        self._json(
            200,
            HealthDocument(
                version=context.version,
                auth_required=context.password.required,
                model=kind,
                model_name=model.model if kind != "none" else None,
                queued=max(0, queued),
                running=max(0, running),
                pieces=pieces,
            ),
        )

    def _piece(self, method: str, segments: list[str], body_kind: str, body_length: int) -> None:
        """``/api/pieces/<id>``, ``.../bundle.zip``, ``.../files/<name>``,
        ``.../items`` and ``.../items/<item id>``."""
        store = self.server.context.store
        count = len(segments)
        if count == 3:
            what = "piece"
        elif count == 4 and segments[3] == "bundle.zip":
            what = "bundle"
        elif count == 4 and segments[3] == "items":
            what = "items"
        elif count == 5 and segments[3] == "files":
            what = "file"
        elif count == 5 and segments[3] == "items" and is_item_id(segments[4]):
            # Only a text that passes the contract's rule for item ids gets
            # any further; every trick spelling ends here as "no such address".
            what = "item"
        else:
            self._not_found()
            return
        found = store.look_up(segments[2])
        if found is None:
            self._not_found("There is no piece with this id on this server.")
            return
        piece, document, files = found

        if what in ("items", "item"):
            done = document.status is PieceStatus.DONE
            if what == "item" and done and all(item.id != segments[4] for item in document.items):
                self._not_found("This piece has no item of that name.")
            elif what == "items" and method != "POST":
                self._wrong_method("POST")
            elif what == "item" and method not in ("PATCH", "DELETE"):
                self._wrong_method("PATCH, DELETE")
            elif not done:
                if document.status is PieceStatus.FAILED:
                    message = "This piece could not be made, so it cannot be changed. Its document says why."
                else:
                    message = "This piece is not finished yet. Ask again in a moment."
                self._error(409, "NotReady", message)
            else:
                self._change(method, piece.id, segments[4] if what == "item" else None, body_kind, body_length)
            return

        if what == "piece":
            if method == "GET":
                self._json(200, document)
            elif method == "DELETE":
                outcome = store.delete(piece.id)
                if outcome == "removed":
                    self._respond(204)
                elif outcome == "busy":
                    self._error(
                        409, "NotReady", "This piece is still waiting or being built; it can be removed once it has ended."
                    )
                elif outcome == "changing":
                    self._error(
                        409,
                        "NotReady",
                        "One of this piece's items is being changed; it can be removed once that has ended.",
                    )
                elif outcome == "unknown":
                    self._not_found("There is no piece with this id on this server.")
                else:
                    self._error(
                        500, "InternalError", "The piece's files could not be removed just now. Try again in a moment."
                    )
            else:
                self._wrong_method("GET, DELETE")
            return

        done = document.status is PieceStatus.DONE
        if what == "file" and done and segments[4] not in files:
            self._not_found("This piece has no file of that name.")
            return
        if method != "GET":
            self._wrong_method("GET")
            return
        if not done:
            self._not_ready(document.status)
            return
        try:
            if what == "bundle":
                opened = store.open_bundle(piece)
                kind = "application/zip"
            else:
                opened = store.open_file(piece, segments[4])
                kind = content_type_for(segments[4])
        except OSError:
            self._error(500, "InternalError", "The file could not be prepared just now. Try again in a moment.")
            return
        if opened is None:
            self._not_found("This file is no longer on the server.")
            return
        stream, size = opened
        self._respond(200, content_type=kind, stream=stream, size=size)

    # ------------------------------------------------------------------
    # POST /api/pieces
    # ------------------------------------------------------------------
    def _read_body(self, length: int) -> bytearray | None:
        """Exactly ``length`` bytes of body, or None when the caller stopped
        sending (or stalled) before they had all arrived."""
        self._unread = 0
        data = bytearray()
        if length == 0:
            return data
        if self._awaits_continue and self.request_version >= "HTTP/1.1":
            self._send(b"HTTP/1.1 100 Continue\r\n\r\n", time.monotonic() + WRITE_IDLE_SECONDS)
        self._awaits_continue = False
        self._reader.restart(BODY_BASE_SECONDS + length / BODY_BYTES_PER_SECOND, BODY_IDLE_SECONDS)
        try:
            while len(data) < length:
                block = self.rfile.read(min(4 * CHUNK, length - len(data)))
                if not block:
                    return None
                data += block
        except TimeoutError:
            return None
        return data

    def _json_body(self, body_kind: str, body_length: int) -> bytearray | None:
        """The body of a request that must carry JSON (S9), or None when the
        request was turned away - it has then been answered: 411 without a
        usable length, 413 when it is too long (nothing of it is read), 415
        when it is not JSON, 400 when it stopped half way."""
        config = self.server.context.config
        if body_kind in ("none", "chunked"):
            self._error(
                411,
                "LengthRequired",
                "The request must say how long its body is (a Content-Length header); "
                "a body sent in chunks is not accepted.",
            )
            return None
        if body_kind == "bad":
            self._error(400, "BadRequest", "The Content-Length header of the request is not a usable number.")
            return None
        if body_length > config.max_body_bytes:
            self._error(
                413,
                "TooLarge",
                "The request is larger than this server accepts (%d bytes at most). "
                "A smaller picture file will do: the sketch is scaled down anyway." % config.max_body_bytes,
            )
            return None
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != _JSON:
            self._error(
                415,
                "UnsupportedMediaType",
                "The request body must be JSON, sent with the header 'Content-Type: application/json'.",
            )
            return None
        body = self._read_body(body_length)
        if body is None:
            self._error(
                400, "BadRequest", "The request body stopped before the announced number of bytes had arrived."
            )
        return body

    def _checked(self, model, body: bytearray, example: str):
        """``body`` read with one of the contract's request models, or None
        when it does not fit - the request has then been answered 400 with a
        message that names the field (S9)."""
        try:
            return model.model_validate_json(body)
        except ValidationError as error:
            scrubber = self.server.context.scrubber
            self._error(400, "BadRequest", scrubber.clean(_describe_validation(error, example)))
        except Exception:
            self._error(400, "BadRequest", "The request body is not valid.")
        return None

    def _turned_away(self, problem: Exception) -> None:
        """The answer when the store does not take a request in."""
        if isinstance(problem, ChangeRefused):
            self._error(problem.status, problem.kind, problem.message)
        elif isinstance(problem, StoreBusy):
            self._error(
                503,
                "Busy",
                "Too many pieces are already waiting to be built. Try again in a little while.",
                (("Retry-After", str(problem.retry_after)),),
            )
        elif isinstance(problem, StoreStopping):
            self._error(503, "Unavailable", "The server is shutting down.", (("Retry-After", "30"),))
        else:
            self._error(500, "InternalError", "The server could not store what was sent just now.")

    def _change(
        self, method: str, piece_id: str, item_id: str | None, body_kind: str, body_length: int
    ) -> None:
        """``POST .../items``, ``PATCH .../items/<item id>`` and
        ``DELETE .../items/<item id>`` (S19 - S23): hand the change to the
        store and answer when the piece has been rebuilt."""
        store = self.server.context.store
        try:
            if method == "DELETE":
                # No body belongs to this request; one that is sent anyway is
                # not read.
                change = store.remove_item(piece_id, item_id or "")
            else:
                body = self._json_body(body_kind, body_length)
                if body is None:
                    return
                if method == "POST":
                    request = self._checked(ItemRequest, body, '{"id": "sword", "drawing": "..."}')
                else:
                    request = self._checked(ItemChange, body, '{"x": 0.5}')
                del body
                if request is None:
                    return
                if method == "POST":
                    change = store.add_item(piece_id, request)
                else:
                    change = store.modify_item(piece_id, item_id or "", request)
                del request
        except (ChangeRefused, StoreBusy, StoreStopping, StoreFailure) as problem:
            self._turned_away(problem)
            return
        outcome, status, result = store.wait_change(change)
        if outcome == "done":
            self._json(200, result)
        elif outcome == "failed":
            self._json(status, ErrorDocument(error=result))
        else:
            self._error(
                503,
                "Unavailable",
                "The server was shut down before this change was finished; the piece is as it was.",
                (("Retry-After", "30"),),
            )

    def _create(self, body_kind: str, body_length: int) -> None:
        context = self.server.context
        config = context.config
        body = self._json_body(body_kind, body_length)
        if body is None:
            return
        request = self._checked(PieceRequest, body, '{"sketch": "..."}')
        del body
        if request is None:
            return

        wait = request.wait
        try:
            piece = context.store.submit(request)
        except (StoreBusy, StoreStopping, StoreFailure) as problem:
            self._turned_away(problem)
            return
        finally:
            del request

        location = (("Location", "/api/pieces/%s" % piece.id),)
        if not wait:
            self._json(202, context.store.document_of(piece), location)
            return
        outcome, document, status = context.store.wait(piece, config.max_wait_s)
        if outcome == "stopped":
            self._error(
                503,
                "Unavailable",
                "The server was shut down before this piece was finished.",
                (("Retry-After", "30"),),
            )
        else:
            self._json(status, document, location)
