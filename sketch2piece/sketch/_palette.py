"""Reducing the drawing to a handful of flat colours (private).

A small k-means written for this project groups the drawing's colours.  It
starts from fixed, repeatable seeds (no random numbers), so the same picture
always gives the same palette.  Afterwards the soft in-between colours that
anti-aliasing and JPEG compression leave along every edge are handed back to
the two colours they were blended from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._grid import dilate_box

__all__ = ["NONE", "Palette", "build_palette"]

NONE = 255
"""Label of a pixel that is not part of the drawing."""

_SEEDS = 16
"""Colours looked for before similar ones are merged."""
_MERGE_DISTANCE = 48.0
"""Two colours closer than this (plain RGB distance) count as one."""
_SLIVER_REACH = 0.35
_SLIVER_CORE = 0.05
"""See :func:`_absorb_slivers`."""
_BLEND_MIN_CONTRAST = 48.0
"""An in-between colour is only searched for between colours this far apart."""
_BLEND_MIN_PARENT = 0.25
"""A soft-edge colour is only handed to a colour group at least this many
times its own size."""
_DEFRINGE_BUDGET = 200_000
"""More soft-edge candidates than this and only one clean-up sweep is made."""
_ROUNDS = 16


@dataclass(frozen=True)
class Palette:
    labels: np.ndarray
    """uint8 map, same shape as the picture: colour number 0..K-1, NONE
    outside the drawing."""
    colors: tuple[tuple[int, int, int], ...]
    """Representative colour of each colour number."""
    merged: bool
    """True when distinct colours had to be merged because of max_colors."""


def _seed(points: np.ndarray, weight: np.ndarray, count: int) -> np.ndarray:
    """Pick starting colours: the commonest first, then repeatedly the one
    that is both common and far from everything picked so far."""
    first = int(np.argmax(weight))
    chosen = [points[first]]
    gap = ((points - points[first]) ** 2).sum(axis=1)
    while len(chosen) < count:
        score = weight * gap
        nxt = int(np.argmax(score))
        if gap[nxt] < 1.0:
            break
        chosen.append(points[nxt])
        gap = np.minimum(gap, ((points - points[nxt]) ** 2).sum(axis=1))
    return np.array(chosen, dtype=np.float64)


def _nearest(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    d = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def _lloyd(points: np.ndarray, weight: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plain k-means refinement.  Returns (centres, owner of each point)."""
    owner = _nearest(points, centres)
    for _ in range(_ROUNDS):
        mass = np.bincount(owner, weights=weight, minlength=centres.shape[0])
        alive = mass > 0
        sums = np.stack(
            [np.bincount(owner, weights=weight * points[:, c], minlength=centres.shape[0]) for c in range(3)],
            axis=1,
        )
        centres = sums[alive] / mass[alive][:, None]
        new_owner = _nearest(points, centres)
        if alive.all() and np.array_equal(new_owner, owner):
            break
        owner = new_owner
    return centres, owner


def _merge_pair(centres: np.ndarray, mass: np.ndarray, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge colour j into colour i.  Returns (centres, mass, old->new map)."""
    k = centres.shape[0]
    total = mass[i] + mass[j]
    merged = (centres[i] * mass[i] + centres[j] * mass[j]) / total if total > 0 else centres[i]
    centres = centres.copy()
    mass = mass.copy()
    centres[i] = merged
    mass[i] = total
    keep = np.arange(k) != j
    remap = np.empty(k, dtype=np.int64)
    remap[keep] = np.arange(k - 1)
    remap[j] = remap[i]
    return centres[keep], mass[keep], remap


def _closest_pair(centres: np.ndarray, mass: np.ndarray | None) -> tuple[int, int, float]:
    """The pair of colours cheapest to merge.  With ``mass`` the cost is the
    loss of detail the merge causes (small, similar groups first); without
    it, the plain distance."""
    d = ((centres[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    if mass is not None:
        d = d * (mass[:, None] * mass[None, :]) / np.maximum(mass[:, None] + mass[None, :], 1e-9)
    k = centres.shape[0]
    d[np.tril_indices(k)] = np.inf
    flat = int(np.argmin(d))
    i, j = divmod(flat, k)
    return i, j, float(d[i, j])


def _blend_geometry(
    centres: np.ndarray, background: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every (colour a, colour b, colour c): does c lie in between a and
    b in colour space?  Index K (one past the last colour) stands for the
    paper.

    Returns (between, t, length2): ``between[a, b, c]`` is the yes/no answer,
    ``t`` says how far along the way from a (0) to b (1) colour c sits, and
    ``length2`` is the squared a-b distance.
    """
    k = centres.shape[0]
    pts = np.vstack([centres, np.asarray(background, dtype=np.float64)[None, :]])
    a = pts[:, None, None, :]
    b = pts[None, :, None, :]
    c = centres[None, None, :, :]
    edge = b - a
    length2 = (edge**2).sum(axis=3)
    rel = c - a
    along = (rel * edge).sum(axis=3)
    t = along / np.maximum(length2, 1e-9)
    off2 = np.maximum((rel**2).sum(axis=3) - t * along, 0.0)
    length = np.sqrt(length2)
    between = (
        (length >= _BLEND_MIN_CONTRAST)
        & (t > 0.1)
        & (t < 0.9)
        & (off2 <= (0.15 * length + 8.0) ** 2)
    )
    idx = np.arange(k)
    between[idx, :, idx] = False
    between[:, idx, idx] = False
    between[k, k, :] = False
    return between, t, np.broadcast_to(length2, between.shape)


def _blend_tables(
    centres: np.ndarray, mass: np.ndarray, background: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Look-up tables for :func:`_defringe`.

    Returns (target, score, any_c): ``target[a, b, c]`` is the colour number
    a pixel of colour c should take when it sits between colours a and b
    (NONE = leave it), ``score`` the a/b contrast, ``any_c`` whether colour c
    can be a soft edge at all.  A blend with paper always resolves to the
    other colour.
    """
    k = centres.shape[0]
    is_blend, t, length2 = _blend_geometry(centres, background)
    is_blend = is_blend.copy()
    a_idx = np.broadcast_to(np.arange(k + 1)[:, None, None], is_blend.shape)
    b_idx = np.broadcast_to(np.arange(k + 1)[None, :, None], is_blend.shape)
    target = np.where(t < 0.5, a_idx, b_idx)
    target = np.where(a_idx == k, b_idx, target)
    target = np.where(b_idx == k, a_idx, target)
    # a soft edge is a sliver next to the colour it fades into, never the
    # other way round: do not hand a big group over to a much smaller one
    safe_target = np.minimum(target, k - 1)
    is_blend &= mass[safe_target] >= _BLEND_MIN_PARENT * mass[None, None, :]
    target = np.where(is_blend, target, NONE).astype(np.uint8)
    score = np.where(is_blend, length2, 0.0)
    return target, score, is_blend.any(axis=(0, 1))


_AXES = ((0, 1), (1, 0), (1, 1), (1, -1))
_REACH = ((1, 1), (1, 2), (2, 1))
_AROUND = tuple((dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if (dy, dx) != (0, 0))


def _defringe(
    labels: np.ndarray, centres: np.ndarray, mass: np.ndarray, background: tuple[int, int, int]
) -> np.ndarray:
    """Hand soft edge pixels back to the colours they were blended from.

    A pixel is changed when its colour group lies in between
      * the groups found on two opposite sides of it (within two pixels) -
        what an anti-aliased edge between two colours looks like, or
      * the paper colour and a group found within two pixels of it, with
        background also within two pixels - the pale rim of a shape or of a
        pen line on paper.
    A real thin line - say black between red and white - is not an
    in-between colour and is left alone.
    """
    k = centres.shape[0]
    target, score, candidate = _blend_tables(centres, mass, background)
    if not candidate.any():
        return labels
    h, w = labels.shape
    padded = np.full((h + 4, w + 4), k, dtype=np.int64)
    inner = labels.astype(np.int64)
    inner[labels == NONE] = k
    padded[2:-2, 2:-2] = inner
    by_paper = dilate_box(padded == k, 2)
    lookup = np.zeros(k + 1, dtype=bool)
    lookup[:k] = candidate
    flat_target = target.reshape(-1).astype(np.int64)
    flat_score = score.reshape(-1)
    for sweep in range(2):
        # only pixels with a different colour within two pixels can change
        edge = np.zeros(padded.shape, dtype=bool)
        edge[:, 1:] |= padded[:, 1:] != padded[:, :-1]
        edge[1:, :] |= padded[1:, :] != padded[:-1, :]
        edge = dilate_box(edge, 2)
        edge[:2, :] = edge[-2:, :] = False
        edge[:, :2] = edge[:, -2:] = False
        ys, xs = np.nonzero(lookup[padded] & edge)
        if ys.size == 0:
            break
        own = padded[ys, xs]
        best = np.zeros(ys.size, dtype=np.float64)
        new = own.copy()

        def consider(a: np.ndarray, b: np.ndarray, allowed: np.ndarray | None) -> None:
            key = (a * (k + 1) + b) * k + own
            sc = flat_score[key]
            better = sc > best
            if allowed is not None:
                better &= allowed
            if better.any():
                new[better] = flat_target[key[better]]
                best[better] = sc[better]

        for dy, dx in _AXES:
            for back, ahead in _REACH:
                consider(
                    padded[ys - back * dy, xs - back * dx],
                    padded[ys + ahead * dy, xs + ahead * dx],
                    None,
                )
        rim = by_paper[ys, xs]
        if rim.any():
            paper = np.full(ys.size, k, dtype=np.int64)
            for dy, dx in _AROUND:
                consider(paper, padded[ys + dy, xs + dx], rim)
        if np.array_equal(new, own):
            break
        padded[ys, xs] = new
        if ys.size > _DEFRINGE_BUDGET:
            break  # texture or noise rather than soft edges: one sweep is plenty
    out = padded[2:-2, 2:-2]
    result = out.astype(np.uint8)
    result[labels == NONE] = NONE
    return result


def _absorb_slivers(labels: np.ndarray, centres: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    """Fold colour groups that exist only as slivers into the colour they
    are a smudged version of.

    A group qualifies when it has (almost) no pixel surrounded by its own
    colour - it is nowhere more than two pixels wide - and its colour sits
    at most a third of the way from a bigger group towards some other
    colour.  Typical case: the dark-brown fuzz that JPEG compression makes
    of a thin black line on red.
    """
    k = centres.shape[0]
    if k < 2:
        return labels
    between, t, _ = _blend_geometry(centres, background)
    parent_of = (between & (t <= _SLIVER_REACH))[:k].any(axis=1)  # [a, c]
    if not parent_of.any():
        return labels
    inside = labels != NONE
    mass = np.bincount(labels[inside], minlength=k)[:k].astype(np.float64)
    core = np.zeros(labels.shape, dtype=bool)
    mid = labels[1:-1, 1:-1]
    core[1:-1, 1:-1] = (
        (mid == labels[:-2, 1:-1])
        & (mid == labels[2:, 1:-1])
        & (mid == labels[1:-1, :-2])
        & (mid == labels[1:-1, 2:])
    )
    core &= inside
    core_mass = np.bincount(labels[core], minlength=k)[:k]
    remap = np.arange(k)
    changed = False
    for c in np.argsort(mass, kind="stable").tolist():
        if mass[c] <= 0 or core_mass[c] > _SLIVER_CORE * mass[c]:
            continue
        options = [
            a for a in range(k)
            if a != c and parent_of[a, c] and remap[a] == a and mass[a] >= mass[c]
        ]
        if not options:
            continue
        a = min(options, key=lambda q: (float(((centres[q] - centres[c]) ** 2).sum()), q))
        remap[remap == c] = a
        mass[a] += mass[c]
        mass[c] = 0.0
        changed = True
    if not changed:
        return labels
    table = np.full(256, NONE, dtype=np.uint8)
    table[:k] = remap
    return table[labels]


def _median_colors(rgb: np.ndarray, labels: np.ndarray, count: int) -> tuple[tuple[int, int, int], ...]:
    """Middle value, per channel, of the pixels of each colour group."""
    out = []
    for c in range(count):
        members = rgb[labels == c]
        if members.shape[0] == 0:
            out.append((0, 0, 0))
            continue
        channel = []
        for ch in range(3):
            hist = np.bincount(members[:, ch], minlength=256)
            running = np.cumsum(hist)
            channel.append(int(np.searchsorted(running, (members.shape[0] + 1) // 2)))
        out.append((channel[0], channel[1], channel[2]))
    return tuple(out)


def build_palette(
    rgb: np.ndarray,
    drawing: np.ndarray,
    background: tuple[int, int, int],
    max_colors: int,
    min_mass: float,
) -> Palette:
    """Give every pixel of the drawing one of at most ``max_colors`` colours.

    Inputs
        rgb         (h, w, 3) uint8 picture
        drawing     (h, w) bool, True where the drawing is (at least one pixel)
        background  the paper colour
        max_colors  most colours allowed (1..16)
        min_mass    colour groups with fewer pixels than this are dissolved
                    into the nearest other colour

    Output
        A Palette.  ``merged`` is True when the drawing had more clearly
        different colours than ``max_colors`` and some had to be combined.
    """
    pixels = rgb[drawing]
    red = pixels[:, 0].astype(np.int64)
    green = pixels[:, 1].astype(np.int64)
    blue = pixels[:, 2].astype(np.int64)
    key = ((red >> 3) << 10) | ((green >> 3) << 5) | (blue >> 3)
    counts = np.bincount(key, minlength=32768)
    used = np.flatnonzero(counts)
    slot = np.full(32768, -1, dtype=np.int64)
    slot[used] = np.arange(used.size)
    bin_of = slot[key]
    weight = counts[used].astype(np.float64)
    points = np.stack(
        [np.bincount(key, weights=ch, minlength=32768)[used] for ch in (red, green, blue)], axis=1
    ) / weight[:, None]

    centres, owner = _lloyd(points, weight, _seed(points, weight, _SEEDS))
    mass = np.bincount(owner, weights=weight, minlength=centres.shape[0])
    while centres.shape[0] > 1:
        i, j, d2 = _closest_pair(centres, None)
        if d2 >= _MERGE_DISTANCE**2:
            break
        centres, mass, remap = _merge_pair(centres, mass, i, j)
        owner = remap[owner]

    labels = np.full(drawing.shape, NONE, dtype=np.uint8)
    labels[drawing] = owner[bin_of].astype(np.uint8)
    # the colour shown for a group is the middle colour of the pixels that
    # had it to begin with, before any soft edge pixels were handed to it
    shades = list(_median_colors(rgb, labels, centres.shape[0]))
    labels = _defringe(labels, centres, mass, background)
    labels = _absorb_slivers(labels, centres, background)

    # dissolve colour groups too small to ever make a region of their own
    own = labels[drawing].astype(np.int64)
    k = centres.shape[0]
    mass = np.bincount(own, minlength=k).astype(np.float64)
    tiny = mass < float(min_mass)
    if tiny.all():
        tiny[int(np.argmax(mass))] = False
    if tiny.any():
        stay = np.flatnonzero(~tiny)
        nearest = stay[_nearest(points, centres[stay])]
        moving = tiny[own]
        own[moving] = nearest[bin_of[moving]]
        remap = np.full(k, -1, dtype=np.int64)
        remap[stay] = np.arange(stay.size)
        own = remap[own]
        centres = centres[stay]
        shades = [shades[int(i)] for i in stay]
        mass = np.bincount(own, minlength=stay.size).astype(np.float64)

    merged = False
    while centres.shape[0] > max_colors:
        i, j, _ = _closest_pair(centres, mass)
        if mass[j] > mass[i]:
            shades[i] = shades[j]  # the merged group shows its bigger half's colour
        del shades[j]
        centres, mass, remap = _merge_pair(centres, mass, i, j)
        own = remap[own]
        merged = True

    labels[drawing] = own.astype(np.uint8)
    return Palette(labels, tuple(shades), merged)
