"""Draws a set of phone-style finger doodles for testing sketch2piece.

These imitate what people draw with a fingertip on a phone in a party
drawing game: a thick round brush, a wobbly hand, two or three colours,
outlines that do not quite close, fills that are scribbled rather than
poured, bits that float apart, lines that overshoot.  They are deliberately
harder than the tidy sketches made by ``make_examples.py``.

    python examples/make_doodles.py [output folder] [seed]

writes ``<name>.png`` and ``<name>.txt`` (a few words, as a player would
type them) for every doodle.  The same seed always gives the same pictures.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 400          # canvas side in pixels, about what a phone game sends
SS = 3              # drawn larger and shrunk, for soft edges like a real canvas
PAPER = (252, 250, 244)

BLACK = (25, 25, 30)
RED = (222, 52, 44)
BLUE = (48, 104, 222)
GREEN = (52, 168, 76)
ORANGE = (240, 140, 34)
YELLOW = (246, 206, 48)
PURPLE = (140, 72, 196)
BROWN = (136, 88, 52)
GREY = (128, 132, 140)
PINK = (238, 120, 170)


class Doodle:
    """A canvas with a shaky fingertip."""

    def __init__(self, seed: int, shake: float = 1.0) -> None:
        self.rng = random.Random(seed)
        self.shake = shake
        self.img = Image.new("RGB", (SIZE * SS, SIZE * SS), PAPER)
        self.draw = ImageDraw.Draw(self.img)

    # -- low level ---------------------------------------------------------
    def _path(self, pts, wobble):
        """Resample a polyline finely and add a slow hand wobble."""
        rng = self.rng
        out = []
        waves = [(rng.uniform(0.012, 0.05), rng.uniform(0, 6.28), rng.uniform(0.4, 1.0)) for _ in range(3)]
        travelled = 0.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, int(seg / 1.5))
            nx, ny = (-(y1 - y0) / seg, (x1 - x0) / seg) if seg else (0.0, 0.0)
            for i in range(steps):
                t = i / steps
                s = travelled + seg * t
                off = sum(a * math.sin(f * s + p) for f, p, a in waves) * wobble * self.shake
                out.append((x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off))
            travelled += seg
        out.append(pts[-1])
        return out

    def stroke(self, pts, color, width=11.0, wobble=2.2, pressure=0.25):
        """One finger stroke through ``pts`` (canvas coordinates 0..SIZE)."""
        path = self._path(list(pts), wobble)
        rng = self.rng
        phase = rng.uniform(0, 6.28)
        for i, (x, y) in enumerate(path):
            w = width * (1.0 + pressure * math.sin(phase + i * 0.03))
            r = max(1.0, w * SS / 2)
            self.draw.ellipse((x * SS - r, y * SS - r, x * SS + r, y * SS + r), fill=color)
        return path

    def loop(self, cx, cy, rx, ry, color, width=11.0, wobble=2.5, gap=0.0, start=None, squash=0.0):
        """A hand-drawn closed-ish curve.  ``gap`` (0..1) leaves that share of
        the way round undrawn; a negative gap overshoots past the start."""
        rng = self.rng
        a0 = rng.uniform(0, 6.28) if start is None else start
        sweep = 6.2832 * (1.0 - gap)
        n = 48
        pts = []
        for i in range(n + 1):
            a = a0 + sweep * i / n
            k = 1.0 + squash * math.sin(2 * a + 1.0)
            pts.append((cx + rx * k * math.cos(a), cy + ry * math.sin(a)))
        return self.stroke(pts, color, width, wobble)

    def poly(self, pts, color, width=11.0, wobble=2.0, close=True, gap=0.0):
        """Straight-ish strokes from corner to corner."""
        pts = list(pts)
        if close:
            pts = pts + [pts[0]]
        if gap > 0 and len(pts) > 2:
            # stop short of the last corner
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            pts[-1] = (x0 + (x1 - x0) * (1 - gap), y0 + (y1 - y0) * (1 - gap))
        return self.stroke(pts, color, width, wobble)

    def scribble(self, pts, color, width=12.0, spacing=None, wobble=2.0, slant=0.0):
        """Colour in the polygon ``pts`` the way a finger does: one long
        zig-zag, leaving slivers of paper and going a little over the edge."""
        rng = self.rng
        spacing = spacing or width * rng.uniform(0.95, 1.25)
        ys = [p[1] for p in pts]
        y = min(ys) + width * 0.4
        path = []
        left_to_right = True
        while y < max(ys) - width * 0.2:
            xs = []
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                if (y0 <= y < y1) or (y1 <= y < y0):
                    xs.append(x0 + (x1 - x0) * (y - y0) / (y1 - y0))
            if len(xs) >= 2:
                a, b = min(xs) + width * 0.3, max(xs) - width * 0.3
                if b > a:
                    a += rng.uniform(-3, 4)
                    b += rng.uniform(-4, 3)
                    row = [(a, y), (b, y + slant * spacing)]
                    path.extend(row if left_to_right else row[::-1])
                    left_to_right = not left_to_right
            y += spacing
        if len(path) >= 2:
            self.stroke(path, color, width, wobble)

    def dot(self, x, y, color, r=9.0):
        self.stroke([(x - 0.5, y), (x + 0.5, y + 0.5)], color, width=2 * r, wobble=0.0, pressure=0.0)

    def save(self, path: Path) -> None:
        self.img.resize((SIZE, SIZE), Image.LANCZOS).save(path)


def ellipse_pts(cx, cy, rx, ry, n=28):
    return [(cx + rx * math.cos(6.2832 * i / n), cy + ry * math.sin(6.2832 * i / n)) for i in range(n)]


# ---------------------------------------------------------------------------
# The doodles.  Each returns the words a player might type.
# ---------------------------------------------------------------------------
def cat(d: Doodle) -> str:
    j = d.rng.uniform
    d.loop(200, 215, 105 + j(-8, 8), 92 + j(-6, 6), BLACK, gap=0.05, start=1.9)      # head, not quite closed
    d.poly([(120, 150), (112, 70), (168, 122)], BLACK, close=False)                    # ears
    d.poly([(232, 122), (290, 72), (282, 152)], BLACK, close=False)
    d.dot(165, 200, BLACK, 10)
    d.dot(238, 198, BLACK, 10)
    d.poly([(190, 232), (212, 232), (201, 246)], PINK, width=9)                        # nose
    d.stroke([(201, 248), (186, 268), (170, 262)], BLACK, width=8)
    d.stroke([(201, 248), (216, 268), (234, 262)], BLACK, width=8)
    for dy in (-10, 12):                                                               # whiskers overshoot
        d.stroke([(150, 240 + dy), (62, 228 + 2 * dy)], BLACK, width=6)
        d.stroke([(252, 240 + dy), (342, 226 + 2 * dy)], BLACK, width=6)
    return "a cat"


def pizza(d: Doodle) -> str:
    tri = [(110, 92), (300, 110), (196, 338)]
    d.scribble(tri, YELLOW, width=15)
    d.poly(tri, ORANGE, width=13, gap=0.04)
    d.stroke([(104, 84), (200, 66), (306, 100)], BROWN, width=18)                      # crust
    for x, y in ((170, 150), (238, 162), (200, 220), (190, 280)):
        d.dot(x + d.rng.uniform(-6, 6), y + d.rng.uniform(-6, 6), RED, 15)
    return "a slice of pizza"


def ghost(d: Doodle) -> str:
    pts = [(120, 330), (116, 200), (140, 120), (200, 84), (262, 120), (286, 200), (284, 330),
           (256, 300), (228, 332), (200, 300), (172, 332), (146, 300)]
    d.poly(pts, BLUE, width=12, wobble=3.0)
    d.loop(170, 180, 14, 20, BLACK, width=10)
    d.loop(232, 180, 14, 20, BLACK, width=10)
    d.loop(202, 236, 16, 12, BLACK, width=8, gap=0.08)
    return "a spooky ghost"


def robot(d: Doodle) -> str:
    d.poly([(140, 70), (262, 74), (258, 158), (138, 154)], GREY, width=12)             # head
    d.poly([(118, 176), (284, 178), (280, 318), (120, 316)], GREY, width=12, gap=0.05) # body
    d.stroke([(200, 68), (204, 34)], BLACK, width=7)                                   # aerial
    d.dot(205, 30, RED, 10)
    d.dot(172, 112, RED, 12)
    d.dot(230, 114, RED, 12)
    d.stroke([(168, 138), (236, 140)], BLACK, width=7)
    d.stroke([(116, 200), (62, 250), (66, 286)], GREY, width=11)                       # arms: bare lines
    d.stroke([(286, 200), (338, 246), (336, 284)], GREY, width=11)
    d.stroke([(160, 318), (158, 366)], GREY, width=12)                                 # legs
    d.stroke([(242, 318), (244, 366)], GREY, width=12)
    d.scribble([(170, 215), (236, 215), (236, 262), (170, 262)], BLUE, width=11)       # chest panel
    return "a robot"


def tree(d: Doodle) -> str:
    d.scribble([(180, 220), (224, 220), (232, 352), (172, 352)], BROWN, width=15)      # trunk, no outline
    d.scribble(ellipse_pts(200, 140, 112, 96), GREEN, width=20, wobble=4.0)            # crown, no outline
    for x, y in ((150, 120), (236, 104), (206, 176)):
        d.dot(x, y, RED, 9)                                                            # apples
    return "an apple tree"


def stickman(d: Doodle) -> str:
    d.loop(200, 92, 38, 40, BLACK, width=10)
    d.stroke([(200, 132), (204, 250)], BLACK, width=10)
    d.stroke([(202, 168), (140, 214)], BLACK, width=10)
    d.stroke([(202, 168), (268, 120), (286, 84)], BLACK, width=10)                     # waving
    d.stroke([(204, 250), (156, 344)], BLACK, width=10)
    d.stroke([(204, 250), (250, 346)], BLACK, width=10)
    d.stroke([(186, 100), (200, 108), (216, 98)], BLACK, width=6)                      # smile
    return "a stick man waving"


def sword(d: Doodle) -> str:
    d.poly([(186, 250), (190, 70), (204, 34), (220, 72), (216, 250)], GREY, width=10)  # blade outline
    d.stroke([(204, 60), (203, 240)], GREY, width=5)
    d.stroke([(136, 256), (268, 254)], YELLOW, width=18)                               # guard
    d.scribble([(188, 268), (216, 268), (216, 338), (188, 338)], BROWN, width=13)      # grip
    d.dot(202, 352, YELLOW, 13)
    return "a sword"


def mushroom(d: Doodle) -> str:
    cap = [(84, 196), (104, 124), (160, 80), (240, 80), (298, 126), (316, 196)]
    d.scribble(cap, RED, width=18, wobble=3.0)
    d.poly(cap, RED, width=13)
    d.poly([(168, 200), (160, 330), (244, 332), (234, 200)], BROWN, width=11, close=False)
    d.stroke([(160, 330), (244, 332)], BROWN, width=11)
    for x, y in ((150, 140), (212, 116), (258, 158)):
        d.dot(x, y, PAPER, 13)                                                         # spots: rubbed out to paper
    return "a red mushroom"


def snake(d: Doodle) -> str:
    pts = [(96, 320), (150, 290), (120, 240), (190, 214), (262, 232), (300, 180), (250, 136), (200, 120)]
    d.stroke(pts, GREEN, width=30, wobble=4.0, pressure=0.15)                          # one fat squiggle
    d.dot(196, 118, GREEN, 24)                                                         # head
    d.dot(188, 110, BLACK, 5)
    d.stroke([(176, 126), (150, 132), (138, 122)], RED, width=5)                       # tongue
    d.stroke([(150, 132), (140, 142)], RED, width=5)
    return "a green snake"


def house(d: Doodle) -> str:
    d.poly([(112, 190), (290, 192), (288, 338), (114, 336)], BLACK, width=11, gap=0.06)
    roof = [(92, 196), (202, 84), (312, 198)]
    d.scribble(roof, RED, width=15)
    d.poly(roof, BLACK, width=11, close=False)
    d.poly([(180, 336), (182, 262), (224, 262), (224, 336)], BROWN, width=10, close=False)
    d.poly([(136, 222), (170, 222), (170, 254), (136, 254)], BLUE, width=8)
    d.stroke([(254, 120), (256, 78), (276, 80), (276, 140)], BLACK, width=9)           # chimney
    return "a little house"


def fish(d: Doodle) -> str:
    d.loop(188, 220, 104, 62, ORANGE, width=12, gap=0.03, start=0.3)
    d.poly([(288, 220), (348, 172), (344, 268)], ORANGE, width=12)                     # tail
    d.dot(132, 204, BLACK, 8)
    d.stroke([(168, 190), (176, 222), (168, 252)], ORANGE, width=7)                    # gill
    for x, y, r in ((84, 150, 13), (64, 112, 9), (92, 84, 6)):
        d.loop(x, y, r, r, BLUE, width=6, wobble=0.8)                                  # bubbles floating free
    return "a fish blowing bubbles"


def crown(d: Doodle) -> str:
    pts = [(96, 300), (84, 150), (146, 216), (200, 120), (254, 216), (318, 150), (304, 300)]
    d.scribble(pts, YELLOW, width=17)
    d.poly(pts, ORANGE, width=11)
    for x, y, c in ((84, 142, RED), (200, 112, BLUE), (318, 142, RED)):
        d.dot(x, y, c, 13)
    d.stroke([(110, 270), (292, 270)], ORANGE, width=8)
    return "a king's crown"


DOODLES = [cat, pizza, ghost, robot, tree, stickman, sword, mushroom, snake, house, fish, crown]


def make_all(out_dir: Path, seed: int = 7) -> list[Path]:
    """Draw every doodle into ``out_dir``; returns the picture paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, fn in enumerate(DOODLES):
        d = Doodle(seed * 1000 + i, shake=1.0)
        words = fn(d)
        png = out_dir / f"{fn.__name__}.png"
        d.save(png)
        (out_dir / f"{fn.__name__}.txt").write_text(words + "\n", encoding="utf-8")
        written.append(png)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "doodles"
    chosen_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    for p in make_all(target, chosen_seed):
        print("wrote", p)
