"""What a piece is wearing: the bookkeeping for its items.

During a game a piece picks things up and loses them again - armour, a
weapon, a hat, a scar.  Each such thing is an ITEM (one more small drawing
plus a few words saying where it goes and how it is worn); the list of items
a piece has is its OUTFIT.  This package is the five functions of
``contracts/items.py``:

    add_item      put a new item on
    remove_item   take one off again
    modify_item   move it, turn it, resize it, change how it is worn, hide
                  it or show it again
    item_layers   how the item drawings are stacked on the piece's drawing
    dress         how the piece's recipe is extended so that every item is
                  built in the right place, and the piece keeps its size

Nothing here opens a picture, writes a file or uses the network.  Nothing
that is handed in is ever changed: every function returns something new, and
the same inputs always give the same result.  Anything unusable is refused
with one of the errors of ``contracts/items.py`` (all of them
``Sketch2PieceError``) and a message in plain words.

    from sketch2piece.items import (
        add_item, remove_item, modify_item, item_layers, dress)
"""

from ._dress import dress
from ._outfit import add_item, item_layers, modify_item, remove_item

__all__ = ["add_item", "remove_item", "modify_item", "item_layers", "dress"]
