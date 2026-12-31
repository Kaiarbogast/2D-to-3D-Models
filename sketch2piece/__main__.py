"""Lets the tool be started with ``python -m sketch2piece ...``.

The word ``serve`` goes to the server module (contracts/server.py); every
other command goes to the pipeline module (contracts/pipeline.py).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence


def run(argv: Sequence[str] | None = None) -> int:
    """Hand the command line to the module that owns the command.

    Inputs
        argv  the argument list without the program name; None means
              ``sys.argv[1:]``.  An empty list is passed to the pipeline,
              which explains how to use the tool.

    Output
        The return code of the module's own ``main`` (0 fine, 2 unusable
        command line, 1 failed).  Never raises for a list of strings.
    """
    args = [str(a) for a in (sys.argv[1:] if argv is None else argv)]
    if args[:1] == ["serve"]:
        from sketch2piece.server import main as serve_main

        return serve_main(args[1:])
    from sketch2piece.pipeline import main

    return main(args)


if __name__ == "__main__":
    sys.exit(run())
