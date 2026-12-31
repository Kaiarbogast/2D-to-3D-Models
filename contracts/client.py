"""Contract for the ``client`` module: using a sketch2piece server from
another program.

WHAT THE MODULE DOES (plain language)
    Your own application imports this small module and calls it like any
    other function; the module does the talking to the sketch2piece server
    running on another computer (contracts/server.py, contracts/server.yaml)::

        from sketch2piece.client import Client

        s2p = Client("http://192.168.1.50:8765")
        piece = s2p.build("dragon.png", "a green dragon with red wings")
        s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])

        # later in the game: the dragon picks up a sword, then loses it again
        piece = s2p.add_item(piece["id"], "sword.png", "sword",
                             placement="beside", x=0.85, y=0.45, scale=0.5)
        s2p.download(piece["id"], "assets/dragon", keys=["glb", "sprites", "sprites_meta"])
        piece = s2p.change_item(piece["id"], "sword", rotate_deg=30)
        piece = s2p.remove_item(piece["id"], "sword")

    It is ONE file that needs nothing but Python itself - no NumPy, no Pillow,
    no pydantic, and nothing else from this project.  It can therefore also be
    copied on its own into another application (for example as
    ``sketch2piece_client.py``) and imported from there.

WHERE THE IMPLEMENTATION LIVES
    ``sketch2piece/client/__init__.py`` - the whole implementation in that one
    file, importing only the Python standard library.  It must export, under
    exactly these names:

        Client                  a class satisfying :class:`PieceClient`, built
                                as ``Client(url=DEFAULT_URL, token=None,
                                timeout_s=600.0)``
        DEFAULT_URL             the same text as below
        TOKEN_ENV_VAR           the same text as below
        ClientError             base of everything below (subclass of Exception)
        ClientInputError        subclass of ClientError
        ServerUnreachableError  subclass of ClientError
        ServerRefusedError      subclass of ClientError; attributes
                                ``status`` (int), ``kind`` (str), ``message`` (str)
        PieceFailedError        subclass of ServerRefusedError; extra attribute
                                ``piece`` (dict: the failed piece's document)

    Because the file must stand on its own, it DEFINES these error classes
    itself (it does not import them from here).  The classes in this contract
    file show the required names, family tree and attributes.

    Every answer from the server is handed back as plain Python data (dict,
    list, str, bytes) exactly as the server's JSON describes it - see the
    schemas in contracts/server.yaml.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Protocol, Sequence, Union, runtime_checkable

__all__ = [
    "DEFAULT_URL",
    "TOKEN_ENV_VAR",
    "MAX_DOWNLOAD_BYTES",
    "PieceClient",
    "ClientError",
    "ClientInputError",
    "ServerUnreachableError",
    "ServerRefusedError",
    "PieceFailedError",
]

DEFAULT_URL = "http://127.0.0.1:8765"
TOKEN_ENV_VAR = "SKETCH2PIECE_TOKEN"
"""Environment variable the client reads the shared password from when none
is passed in."""
MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
"""The client refuses to read an answer larger than this."""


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


class PieceFailedError(ServerRefusedError):
    """The server tried to build the piece and could not (for example nothing
    was drawn in the picture).  ``piece`` is the failed piece's document."""

    def __init__(self, status: int, kind: str, message: str, piece: Mapping[str, Any]) -> None:
        super().__init__(status, kind, message)
        self.piece = dict(piece)


SketchInput = Union[str, os.PathLike, bytes, bytearray]
"""A picture: the path of a PNG / JPEG / BMP / GIF / WebP file, or the bytes
of such a file."""


@runtime_checkable
class PieceClient(Protocol):
    """The client module's one public interface: the methods of ``Client``.

    CREATING ONE - ``Client(url=DEFAULT_URL, token=None, timeout_s=600.0)``
        K1  ``url`` must look like ``http://host:port`` or ``https://host:port``
            (no blanks or control characters); a trailing slash is ignored.
            Nothing is contacted when the client is created.
        K2  ``token`` is the server's shared password.  When None, the
            environment variable TOKEN_ENV_VAR is used if it is set and not
            empty.  When there is a password it is sent with every request as
            ``Authorization: Bearer <password>``.  It never appears in an
            error message or in ``repr(client)``.
        K3  ``timeout_s`` (a positive number) is how long a single request may
            take.  Building requests may run that long.
        Errors: ClientInputError for a bad ``url``, a ``token`` that is not a
        str or None, or a ``timeout_s`` that is not a positive number.

    RULES FOR EVERY METHOD
        K4  Requests go only to the address the client was created with.  An
            address path taken from a server answer is used only if it starts
            with ``/api/pieces/``; anything else is refused with
            ServerUnreachableError.  Redirects to another host are not
            followed.
        K5  An error answer from the server (status 400 or above, with the
            server's error document) raises ServerRefusedError carrying the
            status, kind and message.  Kind and message are passed on exactly
            as the server gave them - also when they are odd or empty; the
            client never swaps in wording of its own.  The one exception is
            K2, which comes first: if the password's text occurs in them it
            is blotted out.  The same holds for PieceFailedError.  Status 401
            means the password is missing or wrong; 503 that the server is
            busy.
        K6  No connection, a timeout, an answer that is not what the server
            contract describes (not JSON where JSON is due, a missing field),
            or an answer larger than MAX_DOWNLOAD_BYTES raises
            ServerUnreachableError.  No other kind of exception escapes, and
            wrong argument types raise ClientInputError before anything is
            sent.
    """

    def health(self) -> dict:
        """Ask the server whether it is there and how it is set up.

        Output - the server's health document (``status``, ``version``,
        ``auth_required``, ``model``, ``queued`` ...).  A quick way to test
        the address from another computer.
        """
        ...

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
            sketch       a picture file's path, or its bytes
            description  what it shows; "" is allowed
            name         base name for the model files; None = the sketch's
                         file name without ending, with every character that
                         is not a letter, digit, '-' or '_' replaced by '_'
                         (and "piece" for bytes or when nothing usable is left)
            the rest     passed to the server as they are when not None; see
                         PieceRequest in contracts/server.yaml
            wait         True = return when the piece is finished

        Output - the piece's document (a dict).
            K7  With ``wait`` True the returned document has status "done".
                If the server answers "not finished yet" (202) the client
                keeps asking (as :meth:`wait` does) until the piece is done
                or ``timeout_s`` (counted from the start of the call) is used
                up.  With ``wait`` False the document is returned as soon as
                the server has accepted the request, whatever its status.
            K8  Exactly one ``POST /api/pieces`` is sent per call; the body is
                JSON with the picture as base64 and only the fields that were
                given.

        Errors
            ClientInputError        sketch is neither a path nor bytes, the
                                    file does not exist or cannot be read, it
                                    is empty; another argument has the wrong
                                    type.
            PieceFailedError        the server could not build the piece
                                    (its document has status "failed").
            ServerRefusedError      any other error answer.
            ServerUnreachableError  see K6; also when ``timeout_s`` runs out
                                    while waiting.
        """
        ...

    def get(self, piece_id: str) -> dict:
        """The current document of one piece (any status).

        Errors: ClientInputError if ``piece_id`` is not a piece id (the letter
        p and 16 hexadecimal digits); ServerRefusedError (404) if the server
        does not know it.
        """
        ...

    def wait(self, piece_id: str, timeout_s: float = 600.0, poll_s: float = 1.0) -> dict:
        """Keep asking until the piece is finished; return its document.

            K9  Asks with :meth:`get` every ``poll_s`` seconds (a positive
                number) until the status is "done" (returned) or "failed"
                (PieceFailedError), or until ``timeout_s`` has passed
                (ServerUnreachableError).
        """
        ...

    def pieces(self) -> list:
        """Every piece the server knows, newest first: a list of documents."""
        ...

    def fetch(self, piece_id: str, key: str) -> bytes:
        """The bytes of one file of a finished piece.

        ``key`` is a key of the document's ``files``: "glb", "stl", "obj",
        "mtl", "texture", "preview", "viewer", "sprites", "sprites_meta",
        "recipe" ...

        Errors: ClientInputError if the piece has no file under that key;
        ServerRefusedError (409) if the piece is not finished.
        """
        ...

    def download(
        self,
        piece_id: str,
        dest_dir: Union[str, os.PathLike],
        keys: Sequence[str] | None = None,
    ) -> dict:
        """Save files of a finished piece into a folder.

        Inputs
            dest_dir  folder to write into; created (with parents) if missing
            keys      which files (keys of the document's ``files``); None =
                      all of them

        Output - a dict ``key -> pathlib.Path`` of the files written.
            K10 Each file is saved under the plain file name the server gave
                it (the last part of its address).  A name that is not a plain
                file name - empty, containing a slash, a backslash, a colon or
                control characters, or being ``.`` / ``..`` - is refused with
                ServerUnreachableError and nothing is written for it, so a
                misbehaving server cannot make the client write outside
                ``dest_dir``.  Existing files of the same name are replaced.

        Errors: ClientInputError for a wrong ``dest_dir`` / ``keys`` type, a
        ``dest_dir`` that exists as a file or cannot be created, or a key the
        piece does not have.
        """
        ...

    def bundle(self, piece_id: str) -> bytes:
        """Every file of a finished piece as the bytes of one zip archive."""
        ...

    def delete(self, piece_id: str) -> None:
        """Remove a finished piece from the server.  Returns None.

        Errors: ServerRefusedError (404 unknown, 409 still being built).
        """
        ...

    # ------------------------------------------------------------------
    # Items: what a piece wears (contracts/items.py, server rules S19-S23)
    #
    #   K11 Each of the three methods below sends exactly ONE request, with
    #       only the fields that were given, and returns the piece's new
    #       document when the server has rebuilt the piece: status "done",
    #       ``revision`` one higher, ``items`` updated.  The addresses in
    #       ``files`` are the same as before but their content is new, so
    #       fetch or download them again.
    #   K12 When a change is refused or fails, the piece on the server is
    #       exactly as it was, and ServerRefusedError says why:
    #         404  no such piece, or no such item on it
    #         409  kind 'ItemExists' (the id is taken), 'TooManyItems',
    #              'Busy' (another change of this piece is still running -
    #              try again), 'NotReady' (the piece is not finished),
    #              'NotChangeable' (the server no longer has its drawings)
    #         422  the piece could not be rebuilt with this change, for
    #              example because the picture is not a readable picture
    #              (``kind`` is the server's error name)
    #         503  the server is busy
    #       Wrong arguments raise ClientInputError before anything is sent:
    #       a ``piece_id`` that is not a piece id; an ``item_id`` that is
    #       not 1-40 letters, digits, '-' or '_' starting with a letter or
    #       digit; a drawing that is neither a path nor bytes, does not
    #       exist, cannot be read or is empty; a setting of the wrong type.
    # ------------------------------------------------------------------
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
        """Put an item on a finished piece (``POST /api/pieces/<id>/items``).

        Inputs
            drawing    the item's picture: a file's path, or its bytes
            item_id    the item's name within the piece; None = the drawing's
                       file name without ending, with every character that is
                       not a letter, digit, '-' or '_' replaced by '_', any
                       '_' and '-' at the start dropped, and cut to 40
                       characters ("item" for bytes or when nothing usable is
                       left)
            placement  how it is worn: "front" (the server's default),
                       "beside", "behind", "painted" or "erase"
            x, y       where the centre of the drawing goes on the piece's
                       canvas: 0-1 from left to right and from top to bottom
            scale      height of the drawing as a share of the canvas height
            rotate_deg clockwise turn in degrees
            flip       mirror the drawing left-to-right
            thickness  "flat", "thin", "normal" or "round"
            hidden     True = keep it with the piece but build without it
            Settings left at None are not sent; the server then uses its
            defaults (drawn where it was drawn, worn in front).

        Output - the piece's new document (K11).  Errors - K12.
        """
        ...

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
        """Change how an item is worn, or its drawing
        (``PATCH /api/pieces/<id>/items/<item id>``).

        Only what is given changes; everything else stays.  Giving nothing
        at all raises ClientInputError.

        Output - the piece's new document (K11).  Errors - K12.
        """
        ...

    def remove_item(self, piece_id: str, item_id: str) -> dict:
        """Take an item off (``DELETE /api/pieces/<id>/items/<item id>``).

        Output - the piece's new document (K11).  Errors - K12.
        """
        ...

