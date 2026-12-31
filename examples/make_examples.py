"""Draws a handful of deliberately rough colour sketches to try the tool with.

Run from the project folder:

    .venv\\Scripts\\python.exe examples\\make_examples.py

It writes small PNG files next to this script.  The shapes are wobbly on
purpose - they stand in for quick hand drawings made in Paint.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PAPER = (255, 255, 255)
INK = (20, 20, 20)


def wobble(points, rng, amount):
    """Nudge every point a little, the way a hand does."""
    return [(x + rng.uniform(-amount, amount), y + rng.uniform(-amount, amount)) for x, y in points]


def blob(cx, cy, rx, ry, rng, wobble_amount=0.08, steps=48):
    """A lumpy ellipse: a few random slow waves on the radius."""
    waves = [(rng.uniform(0, math.tau), rng.randint(2, 5), rng.uniform(0.3, 1.0)) for _ in range(3)]
    pts = []
    for i in range(steps):
        a = math.tau * i / steps
        bump = sum(math.sin(a * k + ph) * w for ph, k, w in waves) / 3.0
        r = 1.0 + wobble_amount * bump
        pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
    return pts


def shape(draw, pts, fill, outline=INK, width=3):
    draw.polygon(pts, fill=fill)
    if outline is not None and width > 0:
        draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def dragon(rng):
    img = Image.new("RGB", (240, 280), PAPER)
    d = ImageDraw.Draw(img)
    red, green, yellow = (214, 48, 40), (58, 160, 72), (245, 208, 60)
    # wings first, so the body overlaps them
    shape(d, wobble([(98, 120), (22, 60), (30, 150), (70, 170)], rng, 3), red)
    shape(d, wobble([(142, 120), (218, 60), (210, 150), (170, 170)], rng, 3), red)
    # tail
    shape(d, wobble([(150, 215), (205, 240), (226, 222), (212, 250), (150, 245)], rng, 2), green)
    # legs, body, head
    shape(d, blob(95, 250, 20, 16, rng), green)
    shape(d, blob(145, 250, 20, 16, rng), green)
    shape(d, blob(120, 180, 52, 70, rng), green)
    shape(d, blob(120, 80, 40, 36, rng), green)
    # belly, eyes, nostrils
    shape(d, blob(120, 195, 28, 44, rng), yellow, width=2)
    shape(d, blob(105, 72, 8, 9, rng, 0.03), (255, 255, 255), width=2)
    shape(d, blob(135, 72, 8, 9, rng, 0.03), (255, 255, 255), width=2)
    d.ellipse((103, 71, 108, 77), fill=INK)
    d.ellipse((133, 71, 138, 77), fill=INK)
    return img


def pawn(rng):
    img = Image.new("RGB", (180, 280), PAPER)
    d = ImageDraw.Draw(img)
    blue, gold = (52, 96, 200), (232, 186, 52)
    left = [(90, 30), (62, 40), (52, 66), (62, 92), (76, 104), (60, 112), (60, 124), (74, 130),
            (66, 190), (44, 232), (36, 252), (36, 262)]
    right = [(180 - x, y) for x, y in reversed(left)]
    outline = wobble(left + right, rng, 2.5)
    shape(d, outline, blue)
    # a gold collar band
    shape(d, wobble([(60, 112), (120, 112), (120, 124), (60, 124)], rng, 1.5), gold, width=2)
    return img


def wizard(rng):
    img = Image.new("RGB", (240, 300), PAPER)
    d = ImageDraw.Draw(img)
    purple, blue, skin, white, brown, yellow = (
        (126, 62, 168), (44, 84, 190), (240, 196, 160), (245, 245, 245), (130, 86, 46), (246, 214, 64))
    # staff (held to the side)
    shape(d, wobble([(196, 70), (206, 70), (208, 286), (198, 286)], rng, 1.5), brown, width=2)
    shape(d, blob(201, 62, 12, 12, rng, 0.04), yellow, width=2)
    # robe
    shape(d, wobble([(112, 120), (60, 284), (170, 284), (128, 120)], rng, 3), purple)
    # arm reaching to the staff
    shape(d, wobble([(128, 150), (196, 168), (196, 188), (128, 180)], rng, 2), purple)
    # head, beard, hat
    shape(d, blob(120, 108, 26, 26, rng, 0.05), skin)
    shape(d, wobble([(98, 118), (142, 118), (120, 178)], rng, 2.5), white, width=2)
    shape(d, wobble([(120, 14), (84, 92), (156, 92)], rng, 3), blue)
    d.ellipse((109, 100, 114, 106), fill=INK)
    d.ellipse((126, 100, 131, 106), fill=INK)
    return img


def shield(rng):
    img = Image.new("RGB", (220, 260), PAPER)
    d = ImageDraw.Draw(img)
    red, yellow = (196, 40, 44), (244, 206, 66)
    shape(d, wobble([(30, 30), (190, 30), (190, 130), (110, 236), (30, 130)], rng, 3), red, width=4)
    shape(d, wobble([(98, 56), (122, 56), (122, 100), (160, 100), (160, 124), (122, 124),
                     (122, 190), (98, 190), (98, 124), (60, 124), (60, 100), (98, 100)], rng, 2),
          yellow, width=2)
    return img


def house(rng):
    img = Image.new("RGB", (240, 240), PAPER)
    d = ImageDraw.Draw(img)
    wall, roof, door, window = (222, 184, 120), (184, 52, 44), (110, 70, 40), (120, 196, 240)
    shape(d, wobble([(50, 110), (190, 110), (190, 220), (50, 220)], rng, 3), wall)
    shape(d, wobble([(30, 116), (120, 26), (210, 116)], rng, 3), roof)
    shape(d, wobble([(104, 160), (136, 160), (136, 220), (104, 220)], rng, 2), door, width=2)
    shape(d, wobble([(64, 134), (92, 134), (92, 160), (64, 160)], rng, 2), window, width=2)
    shape(d, wobble([(148, 134), (176, 134), (176, 160), (148, 160)], rng, 2), window, width=2)
    return img


SKETCHES = {
    "dragon": (dragon, "a green dragon with red wings and a yellow belly"),
    "pawn": (pawn, "a blue chess pawn with a gold band"),
    "wizard": (wizard, "a wizard in a purple robe with a blue hat, white beard and a brown staff"),
    "shield": (shield, "a flat red shield token with a yellow cross"),
    "house": (house, "a small house with a red roof"),
}


def main() -> None:
    for i, (name, (draw_fn, description)) in enumerate(sorted(SKETCHES.items())):
        rng = random.Random(1000 + i)
        img = draw_fn(rng)
        img.save(HERE / f"{name}.png")
        (HERE / f"{name}.txt").write_text(description + "\n", encoding="utf-8")
        print(f"wrote examples/{name}.png  -  {description}")


if __name__ == "__main__":
    main()
