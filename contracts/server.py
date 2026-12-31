"""Contract for the ``server`` module: sketch2piece as a service on your own
network.

WHAT THE MODULE DOES (plain language)
    It lets the tool run on one computer and be used from another - the same
    idea as a local model server.  You start it once::

        python -m sketch2piece serve --host 0.0.0.0 --port 8765

    and from then on any program on the same network can send it a sketch and
    a description and get the finished piece back, by ordinary web requests.
    It also serves a small web page, so a person can try it from any browser
    on the network.

    The server does no drawing, AI or geometry work itself.  For each request
    it calls the pipeline (contracts/pipeline.py), keeps the result in a
    folder of its own, and hands the files out again.

    A finished piece can be CHANGED while a game runs: an item (armour, a
    weapon, a hat - one more drawing) can be put on, changed or taken off
    (contracts/items.py).  Each change rebuilds the piece from its drawings,
    which takes a few seconds and never asks an AI model again.  For that the
    server keeps the drawings it was sent, privately, for as long as it keeps
    the piece.

    The web interface itself - addresses, fields, status codes - is written
    down in ``contracts/server.yaml`` (an OpenAPI description).  This file
    holds the Python side: the settings, the data that travels, how to start
    and stop the server, and the rules the server keeps.

WHERE THE IMPLEMENTATION LIVES
    Package ``sketch2piece.server`` must export two functions with exactly
    the signatures of the :class:`PieceServerModule` methods::

        from sketch2piece.server import make_server, main

    ``python -m sketch2piece serve ...`` calls ``main``.

THE COMMAND LINE (``main``)
    sketch2piece serve [--host ADDRESS] [--port N] [--data DIR]
                       [--token-env NAME] [--allow-browser]
                       [--model none|ollama|openai] [--model-name NAME]
                       [--model-url URL] [--no-image] [--think]
                       [--questions full|basic] [--api-key-env NAME]
                       [--blender auto|off|require] [--blender-path FILE]
                       [--max-upload-mb N] [--workers N] [--keep N]

    * ``--host`` defaults to 127.0.0.1: only programs on the same computer can
      reach it.  ``--host 0.0.0.0`` opens it to the network the computer is
      on.  Nothing is ever opened to the internet by this tool.
    * ``--port`` defaults to DEFAULT_PORT.
    * ``--data`` (default ``served`` under the current folder) is where the
      pieces are kept.
    * ``--token-env`` names the environment variable that holds the shared
      password (default DEFAULT_TOKEN_ENV).  If that variable is set and not
      empty when the server starts, every request must carry the password.
    * The ``--model...`` options say which model THE SERVER uses for every
      request; a caller cannot change them.  ``--questions basic`` asks the
      model only three multiple-choice questions - quick, and reliable with a
      very small model (contracts/interpret.py).
    * ``--keep`` is how many finished pieces are kept before the oldest are
      removed.
    * At start-up the server prints, in plain words: the address to use on
      this computer, the address to use from other computers when it is open
      to the network, whether a password is required, and which model it
      uses.  If it is open to the network WITHOUT a password it prints a
      clear warning saying so and how to set one.

SECURITY RULES (kept by every request - see also the S-rules below)
    * A caller can never name a file, a folder, a program or a network
      address on the server.  The request has no such fields.
    * Piece ids are made up by the server.  Only files the server itself
      wrote for a piece are ever handed out.
    * The password, the server's folders and the callers' uploaded pictures
      never appear in an answer or in the log.

WHAT IS KEPT WHERE (one folder per piece)
    <data_dir>/<id>/piece.json              the piece's document
    <data_dir>/<id>/r<revision>/            the files of the piece as it is now
                                            - the only files ever handed out
    <data_dir>/<id>/drawings/base           the drawing the piece was made from
    <data_dir>/<id>/drawings/item-<item id> one drawing per item
    <data_dir>/<id>/base_recipe.json        the piece's own recipe, reused
                                            whenever its items change
    <data_dir>/<id>/build_settings.json     what the piece was first asked for
                                            (description, name, formats ...),
                                            so it can be rebuilt after a
                                            restart
    <data_dir>/<id>/.sketch2piece           an empty marker: "this folder was
                                            made by the server" (rule S14)
    The drawings are the players' own pictures and the settings hold the
    player's own words.  They are kept only so that a piece can be rebuilt,
    no address hands them out, and they are deleted together with the piece.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

from pydantic import Field, field_validator, model_validator

from .common import SAFE_NAME_PATTERN, ContractModel, Sketch2PieceError, is_safe_name
from .export import ExportFormat
from .interpret import ModelConfig
from .items import MAX_ITEM_ID_CHARS, Item, Placement
from .pipeline import BlenderMode, BuildReport, BuildRequest, RecipeOrigin
from .recipe import Recipe, Thickness
from .shape import ShapeStats

__all__ = [
    "API_VERSION",
    "DEFAULT_PORT",
    "DEFAULT_TOKEN_ENV",
    "PIECE_ID_PATTERN",
    "PIECE_DOCUMENT_FILE",
    "HIDDEN_FILE_KEYS",
    "DRAWINGS_DIR",
    "MARKER_FILE",
    "SAVE_RETRY_SECONDS",
    "BUILD_SETTINGS_FILE",
    "ServerConfig",
    "PieceRequest",
    "ItemRequest",
    "ItemChange",
    "PieceStatus",
    "PieceError",
    "PieceDocument",
    "PieceList",
    "HealthDocument",
    "ErrorDocument",
    "RunningServer",
    "PieceServerModule",
    "ServerError",
    "ServerInputError",
    "ServerStartError",
]

API_VERSION = 1
DEFAULT_PORT = 8765
DEFAULT_TOKEN_ENV = "SKETCH2PIECE_TOKEN"
"""Environment variable that holds the shared password, if one is wanted."""

PIECE_ID_PATTERN = r"^p[0-9a-f]{16}$"
"""What a piece id looks like: the letter p and 16 hexadecimal digits, made
up by the server.  Nothing else is ever accepted as an id."""

PIECE_DOCUMENT_FILE = "piece.json"
"""Saved in each piece's folder: its PieceDocument, so the list of pieces
survives a restart."""

HIDDEN_FILE_KEYS = ("report",)
"""Files of a build that are NOT handed out: ``report.json`` holds the
server's own folder names.  Everything in it that a caller needs is in the
PieceDocument instead."""

MARKER_FILE = ".sketch2piece"
"""An empty file the server puts into a piece's folder the moment it creates
the folder - before any drawing is saved there.  It is how the server
recognises its own unfinished folders after a crash (rule S14)."""

SAVE_RETRY_SECONDS = 3.0
"""How long the server keeps trying to save one of its own small files (a
piece's record, its settings) when another program is holding that file for
a moment - see rule S21."""

BUILD_SETTINGS_FILE = "build_settings.json"
"""Private to the server: what the piece was first asked for.  Never handed
out."""

DRAWINGS_DIR = "drawings"
"""Folder inside a piece's folder where the uploaded drawings are kept.
Nothing in it is ever handed out."""

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PIECE_ID_RE = re.compile(PIECE_ID_PATTERN)


# --------------------------------------------------------------------------
# Errors (Python side; what a web caller sees is in server.yaml)
# --------------------------------------------------------------------------
class ServerError(Sketch2PieceError):
    """Base class for everything the server module raises on purpose."""


class ServerInputError(ServerError):
    """``make_server`` was given something of the wrong type."""


class ServerStartError(ServerError):
    """The server could not start: the port is in use or not allowed, the
    address does not belong to this computer, or the data folder cannot be
    created or written."""


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
class ServerConfig(ContractModel):
    """How the server is set up.  Plain settings only - no secrets."""

    host: str = Field("127.0.0.1", min_length=1, max_length=255)
    """Address to listen on.  "127.0.0.1" = this computer only (the default);
    "0.0.0.0" = every network this computer is on."""
    port: int = Field(DEFAULT_PORT, ge=0, le=65535)
    """0 = let the system pick a free port (used by tests)."""
    data_dir: Path = Path("served")
    """Where pieces are kept: one folder per piece, named by its id."""
    token_env: str | None = DEFAULT_TOKEN_ENV
    """NAME of the environment variable holding the shared password.  None, or
    a variable that is unset or empty, means no password is required."""
    allow_browser: bool = False
    """Let web pages served from OTHER addresses call this server (adds the
    cross-origin headers browsers ask for).  The built-in page works without
    it.  Needed for a browser game that is not served by this server."""
    model: ModelConfig = ModelConfig()
    """The model the server uses.  ``kind`` FILE is not allowed here."""
    blender: BlenderMode = BlenderMode.AUTO
    blender_path: Path | None = None
    max_body_bytes: int = Field(16 * 1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    """Largest request the server reads.  The sketch travels as base64 text,
    which is a third bigger than the picture file."""
    workers: int = Field(1, ge=1, le=8)
    """How many pieces are built at the same time."""
    max_queue: int = Field(16, ge=0, le=1000)
    """How many requests may wait for a free worker before new ones are
    turned away."""
    max_pieces: int = Field(200, ge=1, le=100_000)
    """Finished pieces kept; beyond this the oldest finished ones are removed."""
    max_wait_s: float = Field(600.0, gt=0.0, le=3600.0)
    """Longest a ``wait`` request is kept open before the caller is told to
    come back and ask."""

    @field_validator("host")
    @classmethod
    def _host_ok(cls, value: str) -> str:
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in "/\\@?#" for ch in value):
            raise ValueError("host must be a plain address or computer name, e.g. 127.0.0.1 or 0.0.0.0")
        return value

    @field_validator("token_env")
    @classmethod
    def _env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_NAME_RE.fullmatch(value):
            raise ValueError("token_env must be the NAME of an environment variable")
        return value

    @field_validator("model")
    @classmethod
    def _no_file_model(cls, value: ModelConfig) -> ModelConfig:
        if value.kind.value == "file":
            raise ValueError("a server cannot use model kind 'file'")
        return value


# --------------------------------------------------------------------------
# What travels (the JSON bodies described in server.yaml)
# --------------------------------------------------------------------------
class PieceRequest(ContractModel):
    """The body of ``POST /api/pieces``.  Unknown fields are refused."""

    sketch: bytes = Field(min_length=1)
    """The picture file itself (PNG, JPEG, BMP, GIF or WebP), sent as base64
    text in JSON."""
    description: str = Field("", max_length=10_000)
    name: str = Field("piece", pattern=SAFE_NAME_PATTERN)
    """Base name of the model files (``<name>.glb`` ...)."""
    use_model: bool = True
    """False = use the built-in rules for this piece even if the server has a
    model."""
    recipe: Recipe | None = None
    """Build from this recipe instead of interpreting (no model is asked)."""
    height_mm: float | None = Field(None, ge=5.0, le=500.0)
    mesh_step: int | None = Field(None, ge=1, le=8)
    sprites: int | None = Field(None, ge=0, le=64)
    """Directions in the sprite sheet; None = the pipeline's default."""
    work_size: int | None = Field(None, ge=16, le=512)
    formats: tuple[ExportFormat, ...] | None = None
    wait: bool = True
    """True = answer when the piece is finished.  False = answer at once with
    the piece's id; ask again later."""

    @field_validator("name")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("name may only contain letters, digits, '-' and '_'")
        return value


class ItemRequest(ContractModel):
    """The body of ``POST /api/pieces/{id}/items``: put an item on a piece.
    Unknown fields are refused.  The fields mean what they mean in
    contracts/items.py."""

    id: str = Field(pattern=SAFE_NAME_PATTERN, max_length=MAX_ITEM_ID_CHARS)
    """The item's name within the piece ('sword'); chosen by the caller."""
    drawing: bytes = Field(min_length=1)
    """The item's picture file, sent as base64 text in JSON."""
    placement: Placement = Placement.FRONT
    x: float = Field(0.5, ge=-1.0, le=2.0)
    y: float = Field(0.5, ge=-1.0, le=2.0)
    scale: float = Field(1.0, ge=0.05, le=4.0)
    rotate_deg: float = Field(0.0, ge=-360.0, le=360.0)
    flip: bool = False
    thickness: Thickness | None = None
    hidden: bool = False

    @field_validator("id")
    @classmethod
    def _safe(cls, value: str) -> str:
        if not is_safe_name(value):
            raise ValueError("an item id may only contain letters, digits, '-' and '_'")
        return value


class ItemChange(ContractModel):
    """The body of ``PATCH /api/pieces/{id}/items/{item_id}``: only what is
    to change.  A field that is left out (or null) stays as it is; at least
    one must be given.  Unknown fields are refused."""

    drawing: bytes | None = Field(None, min_length=1)
    """A new picture for the item (base64 text in JSON)."""
    placement: Placement | None = None
    x: float | None = Field(None, ge=-1.0, le=2.0)
    y: float | None = Field(None, ge=-1.0, le=2.0)
    scale: float | None = Field(None, ge=0.05, le=4.0)
    rotate_deg: float | None = Field(None, ge=-360.0, le=360.0)
    flip: bool | None = None
    thickness: Thickness | None = None
    hidden: bool | None = None

    @model_validator(mode="after")
    def _something_given(self) -> "ItemChange":
        if all(getattr(self, name) is None for name in type(self).model_fields):
            raise ValueError("nothing to change: give at least one field")
        return self


class PieceStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class PieceError(ContractModel):
    kind: str = Field(min_length=1, max_length=80)
    """A short machine-readable name, e.g. 'SketchEmptyError', 'BadRequest',
    'Unauthorized', 'NotFound', 'TooLarge', 'Busy', 'InternalError'."""
    message: str = Field(max_length=2000)
    """One or two plain sentences for a person."""


class PieceDocument(ContractModel):
    """Everything a caller is told about one piece."""

    id: str = Field(pattern=PIECE_ID_PATTERN)
    name: str = Field(pattern=SAFE_NAME_PATTERN)
    status: PieceStatus
    created: str
    """When the request arrived: UTC, ISO 8601, ending in 'Z'."""
    finished: str | None = None
    """When it was done or failed; None before that."""
    error: PieceError | None = None
    """Set exactly when ``status`` is FAILED."""
    warnings: tuple[str, ...] = ()
    recipe: Recipe | None = None
    recipe_origin: RecipeOrigin | None = None
    stats: ShapeStats | None = None
    timings_s: dict[str, float] | None = None
    files: dict[str, str] = {}
    """key -> address path, e.g. ``"glb": "/api/pieces/<id>/files/dragon.glb"``.
    Keys are the pipeline's file keys minus HIDDEN_FILE_KEYS.  Empty until the
    piece is DONE.  Every value starts with ``/api/pieces/<id>/files/`` and
    ends with a plain file name."""
    bundle: str | None = None
    """``/api/pieces/<id>/bundle.zip`` once DONE: all of ``files`` in one zip."""
    revision: int = Field(0, ge=0)
    """How many times the piece's items have been changed.  The addresses in
    ``files`` stay the same from one revision to the next; their content does
    not - fetch them again when this number has gone up."""
    items: tuple[Item, ...] = ()
    """What the piece wears right now (contracts/items.py), in the order it
    was put on."""

    @field_validator("id")
    @classmethod
    def _id_ok(cls, value: str) -> str:
        if not _PIECE_ID_RE.fullmatch(value):
            raise ValueError("not a piece id")
        return value


class PieceList(ContractModel):
    pieces: tuple[PieceDocument, ...]
    """Newest first."""


class HealthDocument(ContractModel):
    status: str = "ok"
    name: str = "sketch2piece"
    api_version: int = API_VERSION
    version: str
    """The tool's version text."""
    auth_required: bool
    model: str
    """The server's model kind: 'none', 'ollama' or 'openai'."""
    model_name: str | None = None
    queued: int = Field(ge=0)
    running: int = Field(ge=0)
    pieces: int = Field(ge=0)
    """Pieces currently known (any status)."""


class ErrorDocument(ContractModel):
    error: PieceError


# --------------------------------------------------------------------------
# The Python interface
# --------------------------------------------------------------------------
BuildFunction = Callable[[BuildRequest], BuildReport]
"""What the server calls to make a piece: ``build_piece`` of the pipeline
module, or a stand-in when testing."""


@runtime_checkable
class RunningServer(Protocol):
    """A server that has claimed its port.  ``make_server`` returns one."""

    host: str
    """The address it listens on."""
    port: int
    """The real port (also when 0 was asked for)."""
    url: str
    """``http://<host>:<port>`` - with 127.0.0.1 in place of 0.0.0.0, so it can
    be used as it is from the same computer."""

    def start(self) -> None:
        """Begin answering requests in the background and return at once.
        Calling it twice does nothing the second time."""
        ...

    def serve_forever(self) -> None:
        """Answer requests until ``stop`` is called (from another thread) or
        the program is interrupted.  Returns after a clean shutdown."""
        ...

    def stop(self) -> None:
        """Stop accepting requests, let a running build finish or be
        abandoned within a few seconds, free the port.  Safe to call more
        than once, and before ``start``."""
        ...


@runtime_checkable
class PieceServerModule(Protocol):
    """The server module's one public interface (two functions)."""

    def make_server(self, config: ServerConfig | None = None, build: BuildFunction | None = None) -> RunningServer:
        """Create a server and claim its port (it does not answer yet).

        Inputs
            config  a ServerConfig, or None for the defaults
            build   the function that makes a piece, or None for the real
                    pipeline (``sketch2piece.pipeline.build_piece``)

        The server it returns keeps ALL of these rules.  Addresses, fields
        and status codes are those of ``contracts/server.yaml``.

            S1  HEALTH.  ``GET /api/health`` answers 200 with a HealthDocument
                and never needs the password.
            S2  MAKING A PIECE.  ``POST /api/pieces`` takes a PieceRequest.
                The server makes up an id, creates the folder
                ``<data_dir>/<id>``, and calls ``build`` exactly once with a
                BuildRequest whose
                  * ``sketch`` is the file ``<data_dir>/<id>/drawings/base``,
                    holding exactly the bytes that were sent (kept with the
                    piece - S12);
                  * ``out_dir`` is ``<data_dir>/<id>/r0``;
                  * ``description``, ``name``, ``height_mm``, ``mesh_step``
                    and ``formats`` are the request's (formats: the
                    pipeline's default when None);
                  * ``sprite_frames`` is the request's ``sprites`` (the
                    pipeline's default when None);
                  * ``sketch_options.work_size`` is the request's
                    ``work_size`` when given;
                  * ``model`` is the server's ``config.model`` - or the
                    no-model default when ``use_model`` is False;
                  * ``recipe_file`` is a temporary file holding the request's
                    ``recipe`` as JSON when one was sent (outside the piece's
                    folder, removed as soon as ``build`` returns or raises),
                    else None;
                  * ``outfit`` is empty and there are no ``item_pictures``;
                  * ``blender`` and ``blender_path`` are the server's.
            S3  THE ANSWER.  With ``wait`` True the answer comes when the
                build ends: 201 and the PieceDocument (status DONE) with a
                ``Location: /api/pieces/<id>`` header; or, if the build
                failed, the PieceDocument (status FAILED, ``error`` set) with
                status 422 when ``build`` raised a Sketch2PieceError (its
                class name is ``error.kind``, its message ``error.message``)
                and 500 for anything else (``error.kind`` 'InternalError',
                a general message, no details).  If the build has not ended
                after ``max_wait_s`` the answer is 202 and the document as it
                stands.  With ``wait`` False the answer is 202 at once, with
                the document (QUEUED or RUNNING) and the same Location header.
            S4  THE DOCUMENT of a DONE piece carries the build's recipe,
                recipe_origin, stats, warnings and timings, and in ``files``
                one entry per file of the BuildReport except HIDDEN_FILE_KEYS,
                plus ``bundle``; ``revision`` is 0 and ``items`` is empty.  It
                is also saved as ``piece.json`` in the piece's folder, and the
                build's recipe is saved as ``base_recipe.json`` there, for
                later changes (S20).
            S5  ASKING AGAIN.  ``GET /api/pieces/<id>`` -> 200 and the
                document; ``GET /api/pieces`` -> 200 and a PieceList, newest
                first.
            S6  GETTING FILES.  ``GET /api/pieces/<id>/files/<file name>``
                answers 200 with exactly the bytes of that file and a fitting
                Content-Type, for the file names listed in the document's
                ``files`` and no others.  ``GET /api/pieces/<id>/bundle.zip``
                answers 200 with a zip holding exactly those files, each
                under its plain file name.  Both answer 409 while the piece
                is not DONE.
            S7  REMOVING.  ``DELETE /api/pieces/<id>`` removes the piece's
                folder - drawings included - and forgets the piece: 204.
                While it is QUEUED or RUNNING, or one of its items is being
                changed: 409, nothing removed.
            S8  NOT FOUND.  An id that does not match PIECE_ID_PATTERN or is
                not a known piece, a file name not listed for the piece, and
                any other address: 404.  A known address with the wrong
                method: 405.  This holds for every trick spelling (``..``,
                ``%2e%2e``, backslashes, absolute paths, very long names):
                nothing outside the piece's own listed files is ever read.
            S9  BAD REQUESTS.  A body that is not JSON, is not a JSON object,
                has an unknown field, a missing ``sketch``, a wrong type or
                an out-of-range value: 400, and ``error.message`` names the
                field.  A ``sketch`` that is not valid base64: 400.  No
                ``Content-Length``: 411.  A body longer than
                ``max_body_bytes``: 413, without reading it.  A Content-Type
                other than ``application/json``: 415.  In none of these cases
                is ``build`` called or a folder created.
            S10 PASSWORD.  If the variable named by ``token_env`` is set and
                not empty when ``make_server`` is called, every request except
                ``GET /api/health`` and ``GET /`` must carry the header
                ``Authorization: Bearer <password>``; otherwise 401 with a
                ``WWW-Authenticate: Bearer`` header, and nothing is done.  The
                comparison takes the same time whatever is sent.  The password
                is never written to an answer, a file or the log.
            S11 BUSY.  At most ``workers`` builds run at once; others wait in
                order.  When ``max_queue`` requests are already waiting, a new
                one is turned away: 503 with a ``Retry-After`` header; no
                folder is created.
            S12 NOTHING LEAKS.  No answer (body or header) contains the
                absolute path of ``data_dir`` or of a temporary file; such
                paths inside error messages are replaced by ``<server>``.
                The uploaded drawings - the piece's and its items' - are kept
                in the piece's own folder under ``drawings/`` so that the
                piece can be rebuilt when its items change.  No address hands
                them out, they are not in the zip, and they are removed with
                the piece (S7, S13) or, for an item, when the item is taken
                off or its drawing replaced.  A sent recipe is stored only in
                a temporary file that is removed when the build ends.
                (Files are handed out as the build wrote them.  One of them
                is outside the tool's control: a ``.blend`` written by
                Blender records the folder it was saved in.  A server whose
                folder names should stay private is started with
                ``--blender off``.)
            S13 TIDYING UP.  When more than ``max_pieces`` pieces are DONE or
                FAILED, the oldest of those are removed (folder and record)
                until ``max_pieces`` remain.  QUEUED and RUNNING pieces, and
                a piece whose items are being changed, are never removed.
                The server only ever deletes folders it created itself for a
                piece.
            S14 RESTART.  On start, every folder directly inside ``data_dir``
                whose name is a piece id and that holds a valid ``piece.json``
                with status DONE or FAILED is known again, with its items and
                revision; its items can be changed again as long as its
                folder still holds its drawings and base recipe (otherwise
                S23).  A piece that was QUEUED or RUNNING when the server
                stopped is not brought back, and a change that was being
                rebuilt is forgotten (the piece is as it was before it).
                NO DRAWING OUTLIVES ITS PIECE: the server puts the empty
                marker file MARKER_FILE into every piece folder the moment it
                creates it - before the drawing is saved there - and the
                marker stays for the folder's life.  A folder directly inside
                ``data_dir`` whose name is a piece id, that holds the marker
                MARKER_FILE (a plain file of that name, empty or not) and has
                no ``piece.json`` that says the piece is finished - a piece
                that was still being made when the server was stopped or
                killed - is REMOVED on start with everything in it, its
                drawing included.  Anything else in ``data_dir`` (a folder
                without the marker, a folder whose name is not a piece id, a
                link, a file) is ignored and left untouched; links inside a
                folder being removed are removed as links, never followed.
                A FINISHED PIECE IS NEVER REMOVED ON A GUESS.  A
                ``piece.json`` says the piece is finished when it can be read
                as a JSON object whose ``"status"`` is ``"done"`` or
                ``"failed"`` - whether or not the rest of it is a valid
                PieceDocument for this version of the program.  A folder with
                such a record that cannot be taken in (written by another
                version, or naming another piece id) is left untouched and is
                not listed; so is a folder whose ``piece.json`` exists but
                cannot be read at that moment.  One line on standard error
                tells the operator how many pieces were left alone for this
                reason, and one how many unfinished pieces were removed;
                neither line contains a folder path.
                A removal that cannot be completed at once (a file held open
                by another program) never stops the start or an answer: the
                record and the drawings go first and the marker goes last, so
                that what is left still counts as unfinished, and the removal
                is finished later - at the latest by the next start.
                ONE SERVER PER DATA FOLDER: a second server started on a
                ``data_dir`` that another running server is using would take
                that server's pieces in the making for leftovers.  This is
                not supported and not guarded against.
            S15 THE PAGE.  ``GET /`` answers 200 with one self-contained HTML
                page (``text/html``) from which a person can pick a sketch,
                type a description, send it and see and download the result
                - and, for a finished piece, put an item on it (pick a
                picture, say how it is worn and where) and take items off
                again.  It loads nothing from any other address (no ``http://`` or
                ``https://`` appears in it), and it shows text that came from
                the server or the user as text, never as HTML.
            S16 OTHER PAGES' ACCESS.  With ``allow_browser`` True every answer
                carries ``Access-Control-Allow-Origin: *`` and ``OPTIONS`` on
                any address answers 204 with ``Access-Control-Allow-Methods``
                and ``Access-Control-Allow-Headers`` (naming at least
                ``Authorization`` and ``Content-Type``).  With False no such
                header is ever sent and ``OPTIONS`` answers 405.
            S17 ALWAYS JSON, NEVER A CRASH.  Every answer except files, the
                zip, the page and 204 is JSON (``application/json``); every
                error is an ErrorDocument (or a FAILED PieceDocument, S3).  No
                request, however malformed, stops the server or shows a
                Python traceback.
            S18 THE LOG.  One line per request on standard output: time,
                caller's address, method, address path, status code.  Never
                request bodies, never the password.
            S19 CHANGING A PIECE'S ITEMS.  Three requests, each of which
                works out the piece's new outfit with the functions of
                contracts/items.py and then rebuilds the piece (S20):
                  * ``POST /api/pieces/<id>/items`` with an ItemRequest puts
                    an item on (``add_item``);
                  * ``PATCH /api/pieces/<id>/items/<item id>`` with an
                    ItemChange changes one (``modify_item`` with the fields
                    given; a new ``drawing`` replaces the item's picture; when
                    only a drawing is given the outfit's revision still goes
                    up by one);
                  * ``DELETE /api/pieces/<id>/items/<item id>`` (no body)
                    takes one off (``remove_item``).
            S20 THE REBUILD.  ``build`` is called exactly once per change,
                with a BuildRequest whose
                  * ``sketch`` is the kept ``<data_dir>/<id>/drawings/base``;
                  * ``out_dir`` is ``<data_dir>/<id>/r<N>``, N being the new
                    outfit's revision - a folder that did not exist before;
                  * ``description``, ``name``, ``height_mm``, ``mesh_step``,
                    ``formats``, ``sprite_frames`` and ``sketch_options`` are
                    those of the request that made the piece;
                  * ``model`` is the no-model default: changing an item never
                    asks a model;
                  * ``recipe_file`` is ``<data_dir>/<id>/base_recipe.json``
                    (S4);
                  * ``outfit`` is the new outfit, and ``item_pictures`` names,
                    for every item, the kept file
                    ``<data_dir>/<id>/drawings/item-<item id>`` holding
                    exactly the bytes that were sent for that item;
                  * ``blender`` and ``blender_path`` are the server's.
                The rebuild takes its turn in the same queue as new pieces
                (S11).
            S21 THE ANSWER TO A CHANGE comes when the rebuild has ended (these
                requests always wait).  Success: 200 and the PieceDocument -
                status DONE, ``revision`` = the new outfit's revision,
                ``items`` = its items, and the files, recipe, stats, warnings
                and timings of the new build; ``piece.json`` is rewritten.
                If ``build`` raised a Sketch2PieceError: 422 and an
                ErrorDocument (``kind`` = the error's class name, its message
                as ``message``); anything else: 500 with kind
                'InternalError' and no details.  After a failure THE PIECE IS
                EXACTLY AS IT WAS: same revision, items and files; the new
                folder and a drawing sent with the failed request are
                removed, and an item's previous drawing is still the one
                kept.
                A FILE HELD FOR A MOMENT IS NOT A FAILURE.  On Windows an
                antivirus program or the search index often opens a file the
                instant it has been written, and for that instant it cannot
                be replaced.  When the server cannot save a piece's record or
                another small file of its own because another program holds
                it, it tries again for up to SAVE_RETRY_SECONDS before giving
                up: a file that is released within one second never fails a
                request.  This holds wherever the server saves a record - a
                new piece, an item change, a build that finished.
                DONE MEANS SAVED.  The server never reports a piece as DONE
                that would not be there after a restart: when the record of a
                NEW piece still cannot be saved after SAVE_RETRY_SECONDS, the
                piece FAILS (status FAILED, ``error.kind`` 'InternalError'),
                although its build succeeded.  (For an item change the same
                case is S21's failure: the piece stays exactly as it was.)
            S22 NO GAP.  While a change is being rebuilt the piece answers
                exactly as before it: status DONE, the old revision, the old
                files.  When the rebuild succeeds, the document and the files
                switch together; the previous revision's folder is then
                removed.
            S23 CHANGES THAT ARE REFUSED - ``build`` is not called and nothing
                changes:
                  * unknown piece; for PATCH and DELETE also an item id the
                    piece does not have (or one that is not a valid item
                    id): 404;
                  * the piece is not DONE (QUEUED, RUNNING or FAILED): 409,
                    kind 'NotReady';
                  * another change of the same piece is still being rebuilt:
                    409, kind 'Busy';
                  * POST with an id the piece already has: 409, kind
                    'ItemExists'; the piece already wears the most items
                    allowed: 409, kind 'TooManyItems';
                  * the server no longer has the piece's drawings or base
                    recipe: 409, kind 'NotChangeable';
                  * a malformed body: as S9 (PATCH with no field to change:
                    400);
                  * the queue is full: 503 as S11.

        Errors
            ServerInputError  config is neither None nor a ServerConfig; build
                              is neither None nor callable.
            ServerStartError  the port cannot be claimed, or ``data_dir``
                              cannot be created or written.
        """
        ...

    def main(self, argv: Sequence[str] | None = None) -> int:
        """The ``serve`` command (see the top of this file).

        ``argv`` is the argument list after the word ``serve``; None means
        ``sys.argv[1:]``.  Runs until interrupted (Ctrl+C), then shuts down
        cleanly.

        Returns - never raises and never exits the interpreter itself:
            0  stopped cleanly (``--help`` also returns 0)
            2  the command line was unusable (unknown option, bad value)
            1  the server could not start; a one-line explanation goes to
               standard error (for a port in use it says so and suggests
               ``--port``), never a Python traceback
        """
        ...
