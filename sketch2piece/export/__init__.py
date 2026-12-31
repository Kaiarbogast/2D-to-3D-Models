"""export - getting the finished model out of memory and onto disk.

One public function, :func:`export`, implementing ``contracts/export.py``::

    from sketch2piece.export import export
    result = export(mesh, "out/dragon")

It writes the model as .glb, .stl, .ply and .obj (with the .mtl and texture
picture a textured .obj needs), draws ``preview.png`` (front / right side /
back / three-quarter views), writes ``viewer.html``, a single web page that
shows the model in 3D without any network access, and renders a sprite
sheet - the piece pictured from all round on a transparent background - with
a small JSON file describing it.

Everything is our own code on top of numpy (arrays) and Pillow (PNG
encoding): the file writers, the picture renderer and the web viewer.

    _api.py       checks the inputs, decides what to write   (the boundary)
    _files.py     folder creation, write-then-rename
    _geometry.py  normals, colour conversion, axis change, texture seams
    _images.py    PNG encoding
    _glb.py / _stl.py / _ply.py / _obj.py    one file format each
    _render.py    the software renderer (triangles to pixels)
    _preview.py   the four views of preview.png
    _sprites.py   the sprite sheet and its description
    _viewer.py    the WebGL page
"""

from ._api import export

__all__ = ["export"]
