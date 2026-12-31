"""Lets the tool be started with ``python -m sketch2piece ...``."""

import sys

from sketch2piece.pipeline import main

if __name__ == "__main__":
    sys.exit(main())
