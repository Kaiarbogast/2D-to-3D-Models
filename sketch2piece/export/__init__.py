"""export - getting the finished model out of memory and onto disk.

One public function, :func:`export`, implementing ``contracts/export.py``::

    from sketch2piece.export import export
    result = export(mesh, "out/dragon")

It writes the model as .glb, .stl, .ply and .obj, draws ``preview.png``
(front / right side / back / three-quarter views) and writes ``viewer.html``,
a single web page that shows the model in 3D without any network access.

Everything is our own code on top of numpy (arrays) and Pillow (PNG
encoding): the file writers, the picture renderer and the web viewer.

    _api.py       checks the inputs, decides what to write   (the boundary)
    _files.py     folder creation, write-then-rename
    _geometry.py  normals, colour conversion, axis change
    _glb.py / _stl.py / _ply.py / _obj.py    one file format each
    _preview.py   the software renderer behind preview.png
    _viewer.py    the WebGL page
"""

from ._api import export

__all__ = ["export"]
