"""Getting a reply from a model (private).

Four ways, all ending in "here is the reply text" or a ModelFailure:
a text file, an Ollama server, an OpenAI-compatible server, or any Python
object with a ``complete`` method.

Network rules
    * only http:// and https:// addresses are ever opened
    * the request goes straight to the configured address: system or
      corporate proxy settings are not used, and redirects to another address
      are not followed
    * at most a few megabytes of reply are read
    * an access token never appears in any message produced here
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from contracts.interpret import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_URL,
    MAX_RESPONSE_CHARS,
    ModelConfig,
    PromptBundle,
)

from ._text import clean_text

try:  # Python can be built without https support
    from ssl import SSLError
except ImportError:  # pragma: no cover

    class SSLError(Exception):  # type: ignore[no-redef]
        """Stand-in that never matches a real error."""


__all__ = ["ModelFailure", "read_reply_file", "ask_ollama", "ask_openai", "ask_custom"]

MAX_REPLY_BYTES = 4 * 1024 * 1024
"""Most bytes read from a model server's reply."""

_REDACTED = "***"
_MIN_TOKEN_CHARS_TO_SCRUB_REPLY = 8


class ModelFailure(Exception):
    """The model could not be used.  ``detail`` says why in plain words (no
    full stop at the end); ``token`` is an access token that must be blanked
    out of anything shown."""

    def __init__(self, detail: str, token: str | None = None) -> None:
        if token:
            detail = detail.replace(token, _REDACTED)
        super().__init__(detail)
        self.detail = detail


# --------------------------------------------------------------------------
# A reply saved in a file
# --------------------------------------------------------------------------
def read_reply_file(path: Any) -> str:
    """The content of a reply file as UTF-8 text, bad bytes replaced.

    Read the way Python reads any text file, so Windows line ends come out
    as plain line breaks.  Reads one character more than MAX_RESPONSE_CHARS
    at most - enough for the caller to see that a longer reply was cut.
    Raises ModelFailure when the file is missing or cannot be read.
    """
    try:
        with open(os.fspath(path), "r", encoding="utf-8", errors="replace") as handle:
            return handle.read(MAX_RESPONSE_CHARS + 1)
    except OSError as problem:
        reason = problem.strerror or type(problem).__name__
        raise ModelFailure(f'the reply file "{_one_line(str(path))}" could not be read ({reason})') from None
    except Exception as problem:
        raise ModelFailure(f"the reply file could not be read ({type(problem).__name__})") from None


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class _HttpStatus(Exception):
    """The server answered, but not with a 2xx status."""

    def __init__(self, code: int, said: str) -> None:
        super().__init__(code)
        self.code = code
        self.said = said  # what the server said about it, cleaned and short


def _one_line(text: str, limit: int = 200) -> str:
    cleaned, cut = clean_text(text, limit)
    return cleaned + ("..." if cut else "")


def _shown_url(url: str) -> str:
    """The address for use in messages: no user name, password or query."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or "?"
        if ":" in host:
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"
    except Exception:
        return "the configured address"


def _opener() -> urllib.request.OpenerDirector:
    """An opener that speaks http/https only, goes direct (no proxy handler)
    and does not follow redirects (no redirect handler)."""
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.UnknownHandler())
    opener.add_handler(urllib.request.HTTPHandler())
    if hasattr(urllib.request, "HTTPSHandler"):
        opener.add_handler(urllib.request.HTTPSHandler())
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    return opener


def _error_text(raw: bytes) -> str:
    """What an error reply says, as one short line."""
    text = raw.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            error = error.get("message")
        if isinstance(error, str):
            text = error
    except Exception:
        pass
    return _one_line(text)


def _read_limited(response: Any, deadline: float) -> bytes:
    read = getattr(response, "read1", None) or response.read
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = read(65536)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > MAX_REPLY_BYTES:
            raise OverflowError("reply too large")
        chunks.append(chunk)
        if time.monotonic() > deadline:
            raise TimeoutError("timed out")


def _post(url: str, body: dict[str, Any], token: str | None, timeout: float) -> Any:
    """POST ``body`` as JSON and return the decoded JSON reply.

    Raises _HttpStatus for a non-2xx answer and ModelFailure for everything
    else that can go wrong.
    """
    shown = _shown_url(url)
    try:
        parts = urlsplit(url)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname)
    except Exception:
        usable = False
    if not usable:
        raise ModelFailure("the model server address must start with http:// or https://")

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    deadline = time.monotonic() + timeout
    try:
        request = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        with _opener().open(request, timeout=timeout) as response:
            raw = _read_limited(response, deadline)
    except urllib.error.HTTPError as problem:
        try:
            said = _error_text(problem.read(2000))
        except Exception:
            said = ""
        try:
            problem.close()
        except Exception:
            pass
        raise _HttpStatus(int(problem.code), said) from None
    except OverflowError:
        raise ModelFailure(
            f"the server at {shown} sent more than {MAX_REPLY_BYTES // (1024 * 1024)} MB, which cannot be a recipe"
        ) from None
    except Exception as problem:
        raise ModelFailure(_explain(problem, shown, timeout), token) from None

    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        raise ModelFailure(f"the server at {shown} did not answer in the expected JSON form") from None


def _explain(problem: BaseException, shown: str, timeout: float) -> str:
    """Why a request failed, in plain words.  Only uses text that cannot hold
    request headers."""
    reason: Any = problem.reason if isinstance(problem, urllib.error.URLError) else problem
    timed_out = isinstance(reason, (TimeoutError, socket.timeout)) or (
        isinstance(reason, str) and "timed out" in reason.lower()
    )
    if timed_out:
        return f"no answer from {shown} within {timeout:g} seconds"
    if isinstance(reason, ConnectionRefusedError):
        return f"nothing is answering at {shown} (connection refused - is the model server running?)"
    if isinstance(reason, socket.gaierror):
        return f"the computer named in {shown} could not be found"
    if isinstance(reason, SSLError):
        return f"a secure (https) connection to {shown} could not be set up"
    if isinstance(reason, OSError):
        why = reason.strerror or type(reason).__name__
        return f"could not connect to {shown} ({_one_line(str(why), 120)})"
    return f"could not talk to {shown} ({type(reason).__name__})"


def _status_detail(shown: str, status: _HttpStatus) -> str:
    if 300 <= status.code < 400:
        return (
            f"the server at {shown} pointed to a different address (HTTP {status.code}); "
            "such redirects are not followed - put the final address in the settings"
        )
    said = f': "{status.said}"' if status.said else ""
    return f"the server at {shown} answered with an error (HTTP {status.code}){said}"


def _post_with_retry(
    url: str, full: dict[str, Any], simpler: dict[str, Any], token: str | None, timeout: float
) -> Any:
    """Send ``full``; if the server rejects it with an HTTP 4xx status, send
    ``simpler`` exactly once.  Returns the decoded JSON reply."""
    shown = _shown_url(url)
    try:
        return _post(url, full, token, timeout)
    except _HttpStatus as first:
        if not 400 <= first.code < 500:
            raise ModelFailure(_status_detail(shown, first), token) from None
    try:
        return _post(url, simpler, token, timeout)
    except _HttpStatus as second:
        raise ModelFailure(_status_detail(shown, second) + ", also to a simpler request", token) from None


def _settings(config: ModelConfig, default_url: str) -> tuple[str, str, float, float]:
    """(base address without trailing slash, model name, temperature, timeout)."""
    url = default_url if config.url is None else config.url
    model = config.model
    if not isinstance(url, str) or not isinstance(model, str) or not model:
        raise ModelFailure("the model settings are incomplete (address or model name)")
    try:
        temperature = float(config.temperature)
        timeout = float(config.timeout_s)
    except Exception:
        raise ModelFailure("the model settings are incomplete (temperature or timeout)") from None
    if not timeout > 0:
        raise ModelFailure("the model settings are incomplete (timeout)")
    return url.rstrip("/"), model, temperature, timeout


def _scrub_reply(text: str, token: str | None) -> str:
    """Blank an access token out of a reply, should a server ever echo it."""
    if token and len(token) >= _MIN_TOKEN_CHARS_TO_SCRUB_REPLY and token in text:
        return text.replace(token, _REDACTED)
    return text


def ask_ollama(config: ModelConfig, prompt: PromptBundle) -> str:
    """Ask an Ollama server (POST {url}/api/chat).  Returns the reply text;
    raises ModelFailure when none could be had."""
    base, model, temperature, timeout = _settings(config, DEFAULT_OLLAMA_URL)
    url = base + "/api/chat"
    system = {"role": "system", "content": prompt.system}
    user = {"role": "user", "content": prompt.user}
    user_full = dict(user)
    if config.send_image and prompt.image_png:
        user_full["images"] = [base64.b64encode(prompt.image_png).decode("ascii")]
    full = {
        "model": model,
        "stream": False,
        # exactly the setting: true lets a "thinking" model reason first (its
        # thoughts come back in a separate field that is never read)
        "think": bool(config.think),
        "format": prompt.json_schema,
        "options": {"temperature": temperature},
        "messages": [system, user_full],
    }
    # the retry after an HTTP 4xx: no picture, no "think", plain JSON mode
    simpler = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
        "messages": [system, user],
    }
    answer = _post_with_retry(url, full, simpler, None, timeout)
    try:
        content = answer["message"]["content"]
    except Exception:
        content = None
    if not isinstance(content, str):
        raise ModelFailure(_no_text_detail(url, answer))
    return content


def _token_from_env(name: Any) -> str | None:
    """The access token held by the named environment variable, if any."""
    if not isinstance(name, str) or not name:
        return None
    token = os.environ.get(name)
    if not token:
        return None
    try:
        token.encode("latin-1")
        sendable = re.search(r"[\x00-\x1f\x7f]", token) is None
    except UnicodeError:
        sendable = False
    if not sendable:
        raise ModelFailure(
            f"the access token in the environment variable {name} contains characters that cannot be sent"
        )
    return token


def ask_openai(config: ModelConfig, prompt: PromptBundle) -> str:
    """Ask an OpenAI-compatible server (POST {url}/v1/chat/completions).
    Returns the reply text; raises ModelFailure when none could be had."""
    base, model, temperature, timeout = _settings(config, DEFAULT_OPENAI_URL)
    url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    token = _token_from_env(config.api_key_env)
    system = {"role": "system", "content": prompt.system}
    user = {"role": "user", "content": prompt.user}
    user_full: dict[str, Any] = dict(user)
    if config.send_image and prompt.image_png:
        picture = "data:image/png;base64," + base64.b64encode(prompt.image_png).decode("ascii")
        user_full["content"] = [
            {"type": "text", "text": prompt.user},
            {"type": "image_url", "image_url": {"url": picture}},
        ]
    full = {
        "model": model,
        "temperature": temperature,
        "messages": [system, user_full],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "recipe", "schema": prompt.json_schema},
        },
    }
    simpler = {"model": model, "temperature": temperature, "messages": [system, user]}
    answer = _post_with_retry(url, full, simpler, token, timeout)
    try:
        content = answer["choices"][0]["message"]["content"]
    except Exception:
        content = None
    if not isinstance(content, str):
        raise ModelFailure(_no_text_detail(url, answer), token)
    return _scrub_reply(content, token)


def _no_text_detail(url: str, answer: Any) -> str:
    detail = f"the server at {_shown_url(url)} answered, but without the reply text"
    error = answer.get("error") if isinstance(answer, dict) else None
    if isinstance(error, dict):
        error = error.get("message")
    if isinstance(error, str) and error.strip():
        detail += f' (it said: "{_one_line(error)}")'
    return detail


# --------------------------------------------------------------------------
# Any object with a complete() method
# --------------------------------------------------------------------------
def ask_custom(backend: Any, prompt: PromptBundle) -> str:
    """Call ``backend.complete(prompt)`` once.  Raises ModelFailure when it
    raises or returns something that is not text."""
    try:
        reply = backend.complete(prompt)
    except Exception as problem:
        try:
            said = _one_line(str(problem), 120)
        except Exception:
            said = ""
        why = type(problem).__name__ + (f": {said}" if said else "")
        raise ModelFailure(f"the custom model backend failed ({why})") from None
    if not isinstance(reply, str):
        raise ModelFailure(f"the custom model backend returned {type(reply).__name__} instead of text")
    return str.__getitem__(reply, slice(None))  # a plain str, whatever subclass came back
