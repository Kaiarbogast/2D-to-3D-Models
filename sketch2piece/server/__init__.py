"""sketch2piece as a service on your own network (contract: ``contracts/server.py``
and ``contracts/server.yaml``).

Two functions are the whole public interface::

    from sketch2piece.server import make_server, main

    server = make_server(ServerConfig(host="0.0.0.0"))   # claims the port
    server.start()                                        # answers in the background
    ...
    server.stop()

    main(["--host", "0.0.0.0", "--port", "8765"])         # the "serve" command

How the package is organised (everything else is private)
    _service.py  ``make_server`` and the start/stop switch of a server
    _http.py     the web side: reads one request, checks it, answers it
    _store.py    the pieces: queue, build workers, folders, files, changing a
                 piece's items, tidying up
    _page.py     the small built-in web page
    _cli.py      ``main``: the command line and the start-up messages
    _common.py   limits, names of the kept files, time stamps, the password
                 check, the request log and the filter that keeps the
                 server's folder names out of answers

The server does no drawing, AI or geometry work itself: for each request it
calls the pipeline's ``build_piece`` (or the stand-in given to
``make_server``), keeps the result in a folder of its own and hands the files
out again.  When an item is put on a piece, changed or taken off, it works
out the new outfit with the items module's public functions and has the
pipeline build the piece again from its drawings - which it keeps for that
purpose, privately, for as long as it keeps the piece.
"""

from ._cli import main
from ._service import make_server

__all__ = ["make_server", "main"]
