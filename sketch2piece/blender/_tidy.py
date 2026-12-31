"""Removing what killed jobs left behind (rule F6 of ``contracts/blender.py``).

Every job gets a private folder in the system's temporary directory and
removes it when it ends.  A job whose process is killed outright cannot do
that, so its folder stays - and on a server that runs for weeks such folders
would pile up.  ``remove_leftovers`` is called before each new job and removes
them once they are too old to belong to a job that is still running.

It is deliberately timid.  It looks only at entries DIRECTLY inside the given
directory, only at names that start with the given prefix, only at real
folders - never at a file, and never at a link or a Windows junction, which
could point somewhere else - and only at folders that were last changed longer
ago than the given age.  What it cannot remove it leaves alone, silently.

Standard library only; nothing in here knows about Blender.
"""

from __future__ import annotations

import os
import shutil
import stat
import time

__all__ = ["remove_leftovers"]

# Windows marks links, junctions and similar "this is really somewhere else"
# entries with this bit.
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def remove_leftovers(root: object, prefix: object, max_age_s: object, now: object = None) -> int:
    """Remove stale private folders from ``root``.

    Inputs
        root       the directory to tidy, as text (the system's temporary
                   directory)
        prefix     only entries whose names start with this text are
                   looked at (compared exactly, capital letters included)
        max_age_s  only folders last changed MORE than this many seconds ago
                   are removed
        now        the current time in seconds, as ``time.time()`` gives it;
                   None = ask the clock

    Output
        The number of stale folders that are gone afterwards (callers may
        ignore it; when another job tidies at the same moment, both may
        count the same folder).  A folder is removed together with
        everything in it.  A link or junction found INSIDE such a folder is
        removed as a link; what it points to is never touched.

    What is never touched
        files; links and junctions directly inside ``root``, whatever they
        point to; folders with another name; folders changed more recently
        (or with a date in the future); anything deeper than directly inside
        ``root``; ``root`` itself.

    Errors
        None.  A folder that cannot be removed (in use, no permission) or
        that disappears while this runs (another job tidying at the same
        moment) is simply skipped; a ``root`` that cannot be listed means
        nothing is done.  Of a folder that cannot be removed completely,
        the files that could be removed are gone; the folder itself stays
        under its name and keeps the age it had, so the next call tries
        again.

    Empty / None / malformed input
        ``root`` or ``prefix`` that is not text or is empty, or a
        ``max_age_s`` / ``now`` that is not a number (or a negative or
        not-a-number age): nothing is removed and 0 is returned.  An empty
        prefix is refused on purpose - it would match every folder.
    """
    try:
        if not isinstance(root, str) or not root or not isinstance(prefix, str) or not prefix:
            return 0
        limit = float(max_age_s)  # type: ignore[arg-type]
        if not limit >= 0.0:  # refuses negative ages and "not a number"
            return 0
        moment = time.time() if now is None else float(now)  # type: ignore[arg-type]
        if moment != moment:  # "not a number"
            return 0
        # Names first, the listing closed again before anything is deleted.
        with os.scandir(root) as listing:
            names = [entry.name for entry in listing if entry.name.startswith(prefix)]
    except Exception:
        return 0

    removed = 0
    for name in names:
        try:
            path = os.path.join(root, name)
            status = os.lstat(path)  # "l": a link is seen as a link, not as what it points to
            if not _is_real_folder(status):
                continue
            if not moment - status.st_mtime > limit:
                continue
            # rmtree never follows a link out of the folder: links inside are
            # removed as links, and it refuses a top folder that has turned
            # into a link since the check above.
            shutil.rmtree(path, ignore_errors=True)
            if not os.path.lexists(path):
                removed += 1
            else:
                _keep_age(path, status)
        except Exception:
            continue
    return removed


def _keep_age(path: str, status: os.stat_result) -> None:
    """Give a folder that could not be removed its old "last changed" time
    back.  Taking some of its files out has just marked it as freshly changed;
    without this it would look like a young folder and be left alone for
    hours instead of being tried again by the next call.  Never raises; a
    path that is no longer a real folder is not touched."""
    try:
        if _is_real_folder(os.lstat(path)):
            os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
    except Exception:
        pass


def _is_real_folder(status: os.stat_result) -> bool:
    """True for a folder that is really there - not a file, and not a link or
    a Windows junction that merely points at a folder."""
    if not stat.S_ISDIR(status.st_mode):
        return False
    return not (getattr(status, "st_file_attributes", 0) & _REPARSE_POINT)
