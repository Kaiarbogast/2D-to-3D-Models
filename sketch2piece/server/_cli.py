"""The ``serve`` command (private): ``python -m sketch2piece serve ...``."""

from __future__ import annotations

import argparse
import ipaddress
import math
import os
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

from pydantic import ValidationError

from contracts.interpret import DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL, ModelConfig
from contracts.server import DEFAULT_PORT, DEFAULT_TOKEN_ENV, ServerConfig, ServerError

from ._common import printable, tool_version
from ._service import make_server

_PROGRAM = "sketch2piece serve"

_SERVER_OPTIONS = {
    "host": "--host",
    "port": "--port",
    "data_dir": "--data",
    "token_env": "--token-env",
    "max_body_bytes": "--max-upload-mb",
    "workers": "--workers",
    "max_pieces": "--keep",
    "blender": "--blender",
    "blender_path": "--blender-path",
}
_MODEL_OPTIONS = {
    "kind": "--model",
    "model": "--model-name",
    "url": "--model-url",
    "questions": "--questions",
    "api_key_env": "--api-key-env",
}


class _Usage(Exception):
    """The command line cannot be used; the text says why."""


class _Leave(Exception):
    """argparse wants to end the program (after ``--help``)."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


class _Parser(argparse.ArgumentParser):
    """argparse, but it never ends the interpreter by itself."""

    def error(self, message: str):  # type: ignore[override]
        raise _Usage(message)

    def exit(self, status: int = 0, message: str | None = None):  # type: ignore[override]
        if message:
            _say(message.rstrip(), error=bool(status))
        raise _Leave(status)


def _say(text: str = "", error: bool = False) -> None:
    """Print one piece of text; a missing or closed console is not an error."""
    try:
        stream = sys.stderr if error else sys.stdout
        if stream is not None:
            stream.write(text + "\n")
            stream.flush()
    except Exception:
        pass


def _build_parser() -> _Parser:
    parser = _Parser(
        prog=_PROGRAM,
        description=(
            "Run sketch2piece as a service: other programs - on this computer or, with "
            "--host 0.0.0.0, on your network - send a sketch and a description and get the "
            "finished piece back. A small page for trying it is served at the same address."
        ),
        epilog=(
            "The shared password, if you want one, is never typed on the command line: put it in "
            "the environment variable %s (or the one named with --token-env) before starting. "
            "The server is meant for a home or office network, never for the internet."
            % DEFAULT_TOKEN_ENV
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", metavar="ADDRESS",
                        help="address to listen on: 127.0.0.1 = this computer only (default), "
                             "0.0.0.0 = every network this computer is on")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, metavar="N",
                        help="port to listen on (default %d)" % DEFAULT_PORT)
    parser.add_argument("--data", default="served", metavar="DIR",
                        help="folder where the pieces are kept (default: 'served' in the current folder)")
    parser.add_argument("--token-env", default=DEFAULT_TOKEN_ENV, metavar="NAME",
                        help="name of the environment variable holding the shared password "
                             "(default %s); if it is set and not empty, every caller must send the password"
                             % DEFAULT_TOKEN_ENV)
    parser.add_argument("--allow-browser", action="store_true",
                        help="let web pages served from other addresses call this server "
                             "(needed for a browser game that is not served from here)")
    parser.add_argument("--model", choices=("none", "ollama", "openai"), default="none",
                        help="the model the server uses for every request: none = built-in rules (default), "
                             "ollama = an Ollama server, openai = any OpenAI-compatible local server")
    parser.add_argument("--model-name", default=None, metavar="NAME",
                        help="the model's name as its server knows it (needed for ollama and openai)")
    parser.add_argument("--model-url", default=None, metavar="URL",
                        help="address of the model server (default: the usual one on this computer)")
    parser.add_argument("--no-image", action="store_true",
                        help="do not send the region picture to the model (for models that cannot see)")
    parser.add_argument("--think", action="store_true",
                        help="let a 'thinking' model reason before it answers (slower)")
    parser.add_argument("--questions", choices=("full", "basic"), default="full",
                        help="how much the model is asked: full = everything, part by part (default); "
                             "basic = three multiple-choice questions - quick, and reliable with a very small model")
    parser.add_argument("--api-key-env", default=None, metavar="NAME",
                        help="name of the environment variable holding the model server's access token, "
                             "if it wants one")
    parser.add_argument("--blender", choices=("auto", "off", "require"), default="auto",
                        help="auto = use Blender if it is found (default), off = never, require = it must work")
    parser.add_argument("--blender-path", default=None, metavar="FILE",
                        help="where the Blender program is, if it is not found by itself")
    parser.add_argument("--max-upload-mb", type=float, default=16.0, metavar="N",
                        help="largest request accepted, in megabytes (default 16, at most 64); the picture "
                             "travels as text and takes a third more room than its file")
    parser.add_argument("--workers", type=int, default=1, metavar="N",
                        help="how many pieces are built at the same time (default 1, at most 8)")
    parser.add_argument("--keep", type=int, default=200, metavar="N",
                        help="how many finished pieces are kept before the oldest are removed (default 200)")
    return parser


def _first_problem(error: ValidationError, options: dict[str, str], fallback: str) -> str:
    try:
        problem = error.errors(include_url=False, include_input=False, include_context=False)[0]
        where = problem.get("loc") or ()
        option = options.get(str(where[0]), fallback) if where else fallback
        text = str(problem.get("msg", "is not usable"))
        if text.startswith("Value error, "):
            text = text[len("Value error, "):]
        return "%s: %s" % (option, " ".join(text.split())[:300])
    except Exception:
        return "%s: the value is not usable" % fallback


def _config_from(options: argparse.Namespace) -> ServerConfig:
    """Turn the parsed command line into a ServerConfig.  Raises _Usage with
    a one-line explanation when a value does not fit."""
    megabytes = options.max_upload_mb
    if not math.isfinite(megabytes) or megabytes * 1024 * 1024 < 1024 or megabytes > 64:
        raise _Usage("--max-upload-mb must be a number between 0.001 and 64")
    try:
        model = ModelConfig(
            kind=options.model,
            model=options.model_name,
            url=options.model_url,
            send_image=not options.no_image,
            think=options.think,
            questions=options.questions,
            api_key_env=options.api_key_env,
        )
    except ValidationError as error:
        raise _Usage(_first_problem(error, _MODEL_OPTIONS, "--model")) from None
    try:
        return ServerConfig(
            host=options.host,
            port=options.port,
            data_dir=Path(options.data),
            token_env=options.token_env,
            allow_browser=options.allow_browser,
            model=model,
            blender=options.blender,
            blender_path=Path(options.blender_path) if options.blender_path else None,
            max_body_bytes=int(round(megabytes * 1024 * 1024)),
            workers=options.workers,
            max_pieces=options.keep,
        )
    except ValidationError as error:
        raise _Usage(_first_problem(error, _SERVER_OPTIONS, "the settings")) from None
    except (ValueError, TypeError):
        raise _Usage("a value on the command line is not usable") from None


def _is_loopback(address: str) -> bool:
    if address.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _is_everywhere(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_unspecified
    except ValueError:
        return False


def _lan_addresses() -> list[str]:
    """This computer's addresses on its own network(s), likeliest first.

    Nothing is sent anywhere to find them.  A UDP socket is pointed at an
    address inside the private ranges - "connecting" such a socket sends no
    packet, it only makes the system say which of its own addresses it would
    use - and, on Windows, the system is asked for the addresses registered
    under this computer's own name.  Returns an empty list when nothing can
    be found.  Never raises.
    """
    found: list[str] = []

    def add(candidate: object) -> None:
        try:
            address = ipaddress.ip_address(str(candidate))
        except ValueError:
            return
        if address.version != 4 or address.is_loopback or address.is_link_local or address.is_unspecified:
            return
        if str(address) not in found:
            found.append(str(address))

    for target in ("10.255.255.255", "192.168.255.255", "172.31.255.255"):
        probe = None
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.connect((target, 9))
            add(probe.getsockname()[0])
        except OSError:
            pass
        finally:
            if probe is not None:
                probe.close()
    if os.name == "nt":
        try:
            for candidate in socket.gethostbyname_ex(socket.gethostname())[2]:
                add(candidate)
        except (OSError, UnicodeError):
            pass
    return found


def _model_text(model: ModelConfig) -> str:
    kind = model.kind.value
    if kind == "none":
        return "none - the built-in rules are used (no AI model)"
    address = model.url or (DEFAULT_OLLAMA_URL if kind == "ollama" else DEFAULT_OPENAI_URL)
    try:
        parts = urlsplit(address)
        where = parts.hostname or "?"
        if parts.port:
            where = "%s:%d" % (where, parts.port)
    except ValueError:
        where = "?"
    server_kind = "Ollama server" if kind == "ollama" else "OpenAI-compatible server"
    text = "'%s' on the %s at %s" % (printable(model.model, 80), server_kind, printable(where, 80))
    if model.questions.value == "basic":
        text += " (asked the short question)"
    return text


def _announce(server, config: ServerConfig, password_set: bool) -> None:
    """The start-up lines: where the server is, whether it wants a password,
    which model it uses - and a warning when it is open without a password."""
    port = server.port
    open_to_network = not _is_loopback(config.host)
    lines = ["sketch2piece server (version %s) is running." % tool_version(), ""]
    lines.append("  On this computer:      %s" % server.url)
    if not open_to_network:
        lines.append("  From other computers:  not reachable - it listens on this computer only.")
        lines.append("                         Start it with --host 0.0.0.0 to open it to your network.")
    elif _is_everywhere(config.host):
        addresses = _lan_addresses()
        if addresses:
            lines.append("  From other computers:  http://%s:%d" % (addresses[0], port))
            for other in addresses[1:5]:
                lines.append("                     or  http://%s:%d" % (other, port))
            if len(addresses) > 1:
                lines.append("                         (this computer has several network addresses; the first is")
                lines.append("                         the likeliest, the right one is the one on your own network)")
        else:
            lines.append("  From other computers:  http://<this computer's network address>:%d" % port)
            lines.append("                         (the address could not be worked out; the network settings show it)")
    else:
        host = "[%s]" % config.host if ":" in config.host else config.host
        lines.append("  From other computers:  http://%s:%d" % (host, port))
    if password_set:
        lines.append("  Password:              required - callers must send the one stored in the")
        lines.append("                         environment variable %s." % config.token_env)
    else:
        lines.append("  Password:              not required.")
    lines.append("  Model:                 %s" % _model_text(config.model))
    lines.append("  Pieces kept:           the newest %d; older ones are removed." % config.max_pieces)
    lines.append("                         Each piece is kept with the drawings it was made from (they are")
    lines.append("                         needed to change its items) - never handed out, removed with it.")
    lines.append("")
    lines.append("  To try it, open the address in a web browser. Press Ctrl+C here to stop the server.")
    if open_to_network:
        lines.append("  If other computers cannot connect, allow port %d for this program in this" % port)
        lines.append("  computer's firewall.")
    if open_to_network and not password_set:
        name = config.token_env or DEFAULT_TOKEN_ENV
        lines.extend(
            [
                "",
                "WARNING: the server is open to your network WITHOUT a password.",
                "  Anyone on the same network can send it sketches and fetch the results.",
                "  To ask for a password: stop the server, put a password of your choice into the",
                "  environment variable %s, and start the server again:" % name,
                "      PowerShell:      $env:%s = \"your-password\"" % name,
                "      Command Prompt:  set %s=your-password" % name,
                "      Linux / macOS:   export %s=your-password" % name,
                "  Callers then send it with every request (the client module does this for you).",
            ]
        )
    _say("\n".join(lines))


def _watch_signals() -> dict:
    """Make "please end" signals (the console being closed, a service being
    stopped) act like Ctrl+C.  Only possible in the main thread; returns what
    has to be put back afterwards."""
    previous: dict = {}
    if threading.current_thread() is not threading.main_thread():
        return previous

    def interrupt(_number, _frame) -> None:
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            previous[number] = signal.signal(number, interrupt)
        except (ValueError, OSError):
            pass
    return previous


def _unwatch_signals(previous: dict) -> None:
    for number, handler in previous.items():
        try:
            signal.signal(number, handler)
        except (ValueError, OSError, TypeError):
            pass


def _run(argv: Sequence[str] | None) -> int:
    if argv is None:
        arguments = list(sys.argv[1:])
        if arguments[:1] == ["serve"]:  # started as "sketch2piece serve ..." without the word being cut off
            arguments = arguments[1:]
    else:
        try:
            if isinstance(argv, (str, bytes)):
                raise TypeError
            arguments = [str(item) for item in argv]
        except TypeError:
            _say("%s: the arguments must be a list of words." % _PROGRAM, error=True)
            return 2

    parser = _build_parser()
    try:
        options = parser.parse_args(arguments)
        config = _config_from(options)
    except _Leave as leave:
        return 0 if leave.status == 0 else 2
    except _Usage as problem:
        _say(parser.format_usage().rstrip(), error=True)
        _say("%s: %s" % (_PROGRAM, problem), error=True)
        return 2

    try:
        server = make_server(config)
    except ServerError as problem:
        _say("%s: could not start. %s" % (_PROGRAM, " ".join(str(problem).split())), error=True)
        return 1

    previous = _watch_signals()
    try:
        try:
            # Load the piece-building parts now, so that a broken installation
            # shows at start-up and the first request does not pay for it.
            from sketch2piece.items import add_item, modify_item, remove_item  # noqa: F401
            from sketch2piece.pipeline import build_piece  # noqa: F401
        except KeyboardInterrupt:
            raise
        except BaseException as problem:
            _say(
                "%s: could not start. The part of the tool that builds pieces could not be loaded (%s)."
                % (_PROGRAM, printable(type(problem).__name__, 60)),
                error=True,
            )
            return 1
        password_set = bool(config.token_env and os.environ.get(config.token_env))
        _announce(server, config, password_set)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.stop()
        except KeyboardInterrupt:
            pass
        finally:
            _unwatch_signals(previous)
    _say("")
    _say("sketch2piece server stopped.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """The ``serve`` command: run the server until it is interrupted.

    Inputs
        argv  the words after ``serve`` - for example
              ``["--host", "0.0.0.0", "--port", "8765"]``.  None means
              ``sys.argv[1:]`` (a leading word ``serve`` is skipped).  An
              empty list starts the server with every default: this computer
              only, port 8765, pieces kept in ``served``, no model.
              Options: --host, --port, --data, --token-env, --allow-browser,
              --model, --model-name, --model-url, --no-image, --think,
              --questions, --api-key-env, --blender, --blender-path,
              --max-upload-mb, --workers, --keep (``--help`` lists them).

    What it does
        Prints, in plain words, the address to use on this computer, the
        address to use from other computers when the server is open to the
        network, whether a password is required and which model is used -
        plus a clear warning when it is open to the network without a
        password.  Then it answers requests (one log line each on standard
        output) until Ctrl+C, and shuts down cleanly.

    Output - an exit code; it never raises and never ends the interpreter
        0  stopped cleanly (also after ``--help``)
        2  the command line was unusable: unknown option, bad or
           out-of-range value, a model without its name, arguments that are
           not a list of words.  The usage line and a one-line explanation
           go to standard error.
        1  the server could not start (port in use or not allowed, address
           not on this computer, data folder not usable, the piece-building
           part not loadable).  A one-line explanation goes to standard
           error - for a port in use it says so and suggests ``--port`` -
           never a Python traceback.
    """
    try:
        return _run(argv)
    except KeyboardInterrupt:
        return 0
    except BaseException as problem:  # the promise is: never raise, never a traceback
        _say(
            "%s: stopped by an unexpected problem (%s)." % (_PROGRAM, printable(type(problem).__name__, 60)),
            error=True,
        )
        return 1
