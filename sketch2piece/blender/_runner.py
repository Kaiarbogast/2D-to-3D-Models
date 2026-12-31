"""Starting one program, waiting for it with a time limit, keeping what it printed.

How the program is started (the same for the version check and for the job)
    * the arguments are a list and no command shell is involved
    * its keyboard input is closed, so it can never sit waiting for typing
    * everything it prints (normal output and error output together) is
      collected by a helper thread, so a program that prints a great deal can
      neither block nor fill the memory: only a bounded piece is kept
    * no window is opened

How it is stopped when it takes too long
    Windows  the program is created inside a job object (see ``_winjob.py``),
             so it and everything it started end together; if Windows refuses
             a job object, ``taskkill /T /F`` does the same by walking the
             family tree
    others   the program gets its own process group, and the whole group is
             killed

After the program has gone the helper thread is given a few seconds to finish
reading.  If some left-over process still holds the output open, the thread
is abandoned rather than waited for - a run never hangs on output.
"""

from __future__ import annotations

import locale
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Sequence

__all__ = ["RunOutcome", "run_program"]

_IS_WINDOWS = os.name == "nt"

_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000

_KEEP_BYTES = 64 * 1024
"""How much output is kept: far more than the 4000 characters ever shown."""
_CHUNK = 32 * 1024
_READER_GRACE_S = 5.0
"""How long to wait for the last output after the program has gone."""
_KILL_WAIT_S = 10.0
"""How long to wait for a stopped program to really disappear."""
_POLL_S = 0.2
"""How often the wait wakes up to see whether the user pressed Ctrl+C."""

_USE_JOB_OBJECT = True
"""Windows: set to False to force the ``taskkill`` route (used when checking
that the fallback works)."""


@dataclass(frozen=True)
class RunOutcome:
    """What happened when a program was run."""

    returncode: int | None
    """The program's exit code; None when it had to be stopped."""
    timed_out: bool
    """True when it ran longer than allowed and was stopped."""
    output: str
    """The kept part of what it printed, as text with ``\\n`` line ends."""


class _Collector:
    """Keeps either the first or the last ``limit`` bytes of a stream."""

    def __init__(self, limit: int, keep_head: bool) -> None:
        self._limit = limit
        self._keep_head = keep_head
        self._data = bytearray()
        self._lock = threading.Lock()

    def feed(self, chunk: bytes) -> None:
        with self._lock:
            if self._keep_head:
                room = self._limit - len(self._data)
                if room > 0:
                    self._data += chunk[:room]
            else:
                self._data += chunk
                if len(self._data) > 2 * self._limit:
                    del self._data[: -self._limit]

    def text(self) -> str:
        with self._lock:
            data = bytes(self._data) if self._keep_head else bytes(self._data[-self._limit :])
        return _decode(data)


def _decode(data: bytes) -> str:
    """Bytes a program printed -> text.  Never fails.

    Blender prints UTF-8.  Other programs on Windows may use the system's own
    character set; that is tried when the bytes are not valid UTF-8.  Bytes
    that fit neither are shown as the replacement character.
    """
    start = 0
    while start < min(3, len(data)) and (data[start] & 0xC0) == 0x80:
        start += 1  # a character cut in half where the kept part begins
    data = data[start:]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode(_system_encoding(), errors="replace")
        except (LookupError, ValueError):
            text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _system_encoding() -> str:
    """The character set programs on this computer use when they do not
    print UTF-8 (on Windows the system code page, whatever mode Python
    itself runs in)."""
    if _IS_WINDOWS:
        return "mbcs"
    try:
        getter = getattr(locale, "getencoding", None)
        return (getter() if getter else locale.getpreferredencoding(False)) or "utf-8"
    except Exception:
        return "utf-8"


def _pump(stream, collector: _Collector) -> None:
    """Body of the helper thread: read until the stream ends."""
    try:
        while True:
            chunk = stream.read(_CHUNK)
            if not chunk:
                break
            collector.feed(chunk)
    except (OSError, ValueError):
        pass  # the stream was closed under us; what was read so far is kept


def run_program(
    args: Sequence[str],
    timeout_s: float,
    *,
    keep_head: bool = False,
) -> RunOutcome:
    """Run a program to its end, or stop it when it takes too long.

    Inputs
        args       the program followed by its arguments, as a list of str
        timeout_s  seconds the program may run (a positive number)
        keep_head  True keeps the FIRST 64 KiB of output (wanted when looking
                   for a line near the top), False the LAST 64 KiB

    Output
        A RunOutcome.  When the program was stopped for taking too long,
        ``timed_out`` is True and ``returncode`` is None; nothing of its
        family is left running.

    Errors
        OSError     the program could not be started at all (not a program,
                    no permission, missing)
        ValueError  an argument cannot be passed to a program (for example it
                    contains a NUL character)
        Anything raised while waiting (for example Ctrl+C) stops the program
        and is passed on unchanged.

    Empty / malformed input
        An empty list or non-text arguments are refused by Python's own
        ``subprocess`` with OSError, ValueError or TypeError; callers in this
        package always pass a list of str.
    """
    proc, job = _start(list(args))
    collector = _Collector(_KEEP_BYTES, keep_head)
    reader = threading.Thread(
        target=_pump,
        args=(proc.stdout, collector),
        name="sketch2piece-blender-output",
        daemon=True,
    )
    timed_out = False
    try:
        reader.start()
        deadline = time.monotonic() + timeout_s
        # Waiting in short slices keeps Ctrl+C working on Windows, where one
        # long wait would not notice it until the program had finished.
        while True:
            remaining = deadline - time.monotonic()
            try:
                proc.wait(timeout=max(0.0, min(remaining, _POLL_S)))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    timed_out = True
                    _stop_family(proc, job)
                    break
    except BaseException:
        _stop_family(proc, job)
        raise
    finally:
        if job is not None:
            job.close()  # also ends anything the program left behind
        if reader.ident is not None:  # it was started
            reader.join(_READER_GRACE_S)
        if not reader.is_alive():
            try:
                proc.stdout.close()
            except OSError:
                pass

    return RunOutcome(
        returncode=None if timed_out else proc.returncode,
        timed_out=timed_out,
        output=collector.text(),
    )


# --------------------------------------------------------------------------
# starting
# --------------------------------------------------------------------------


def _start(args: list[str]):
    """Start the program.  Returns (process, job-or-None)."""
    if _IS_WINDOWS:
        return _start_windows(args)
    proc = subprocess.Popen(
        args,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=True,  # its own process group, so the group can be killed
    )
    return proc, None


def _start_windows(args: list[str]):
    from . import _winjob

    job = None
    flags = _CREATE_NO_WINDOW
    if _USE_JOB_OBJECT:
        try:
            job = _winjob.KillJob()
        except OSError:
            job = None
    if job is not None:
        # Created asleep, put in the job, then woken: nothing it starts can
        # be outside the job.
        flags |= _CREATE_SUSPENDED

    try:
        proc = subprocess.Popen(
            args,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=flags,
        )
    except BaseException:
        if job is not None:
            job.close()
        raise

    if job is not None:
        try:
            in_job = job.assign(proc.pid)
            woken = _winjob.resume_process(proc.pid)
        except BaseException:
            _abandon(proc, job)
            raise
        if not woken:
            # It exists but cannot be woken: do not leave it lying around.
            _abandon(proc, job)
            raise OSError("the program was created but Windows would not let it start running")
        if not in_job:
            job.close()
            job = None
    return proc, job


def _abandon(proc: subprocess.Popen, job) -> None:
    """Give up on a program that was created but never got going."""
    _kill_quietly(proc)
    job.close()
    try:
        proc.stdout.close()
    except OSError:
        pass


# --------------------------------------------------------------------------
# stopping
# --------------------------------------------------------------------------


def _stop_family(proc: subprocess.Popen, job) -> None:
    """Stop the program and everything it started.  Never raises."""
    if proc.returncode is None:  # still ours to stop (its id cannot have been reused)
        if _IS_WINDOWS:
            if job is None or not job.terminate():
                _taskkill_tree(proc.pid)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
    _kill_quietly(proc)


def _kill_quietly(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=_KILL_WAIT_S)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _taskkill_tree(pid: int) -> None:
    """Windows fallback: ask ``taskkill`` to end a process and its children."""
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    taskkill = os.path.join(system_root, "System32", "taskkill.exe")
    if not os.path.isfile(taskkill):
        return
    try:
        subprocess.run(
            [taskkill, "/PID", str(int(pid)), "/T", "/F"],
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_KILL_WAIT_S,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        pass
