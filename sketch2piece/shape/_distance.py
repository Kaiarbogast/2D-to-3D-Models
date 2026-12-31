"""Pixel-grid helpers written from scratch on numpy.

Everything in here is 2-D and knows nothing about recipes or meshes:

* exact Euclidean distance to the nearest "seed" pixel, and the matching
  "which seed was nearest" lookup (used to spread colours / owners outward)
* a signed distance for a mask (positive inside, negative outside)
* a small separable Gaussian blur
* growing a mask a few pixels while staying inside an allowed area
* connected components of a graph (used for pixels and for mesh pieces)

All functions are deterministic: ties are always broken the same way.
"""

from __future__ import annotations

import numpy as np

_BIG_I = 1 << 20
_NO_SEED_SQ = np.float32(1.0e12)


def _column_pass(seed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel: squared distance to the nearest seed in its own column
    and the row of that seed.  Columns without a seed get a huge distance."""
    h = seed.shape[0]
    rows = np.arange(h, dtype=np.int32)[:, None]
    up = np.maximum.accumulate(np.where(seed, rows, -_BIG_I), axis=0)
    down = np.minimum.accumulate(np.where(seed, rows, _BIG_I)[::-1], axis=0)[::-1]
    d_up = rows - up
    d_down = down - rows
    use_up = d_up <= d_down
    src_row = np.where(use_up, up, down).astype(np.int32)
    g = np.minimum(d_up, d_down).astype(np.float32)
    g2 = np.minimum(g * g, _NO_SEED_SQ)
    return g2, src_row


def nearest_seed(
    seed: np.ndarray, cap: float | None = None, want_index: bool = True
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact squared Euclidean distance (pixel centre to pixel centre) from
    every pixel to the nearest True pixel of ``seed``.

    Inputs
        seed        2-D bool array
        cap         optional: distances larger than this need not be exact
                    (they are only guaranteed to be reported as >= cap)
        want_index  also return which seed pixel was the nearest

    Output
        (dist_sq, src_row, src_col).  ``dist_sq`` is float32.  The two index
        arrays (int32) are None when ``want_index`` is False.  With no seed
        at all, ``dist_sq`` is huge everywhere and the indices point at the
        pixel itself.
    """
    h, w = seed.shape
    g2, src_row_col = _column_pass(seed)
    if h == 0 or w == 0 or not seed.any():
        if want_index:
            rows = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w)).copy()
            return g2, rows, np.broadcast_to(np.arange(w, dtype=np.int32), (h, w)).copy()
        return g2, None, None
    dist, src_c = _row_pass(g2, cap, want_index)
    if not want_index:
        return dist, None, None
    cols = np.arange(w, dtype=np.int32)
    src_r = np.take_along_axis(src_row_col, src_c, axis=1)
    # pixels that never found a seed (only possible with a cap) point at themselves
    lost = dist >= _NO_SEED_SQ
    if lost.any():
        rows = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
        src_r = np.where(lost, rows, src_r)
        src_c = np.where(lost, np.broadcast_to(cols, (h, w)), src_c)
    return dist, src_r, src_c


def _row_pass(g2: np.ndarray, cap: float | None, want_index: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Second half of the distance transform: combine the per-column squared
    distances ``g2`` along every row.  Returns (dist_sq, source column)."""
    h, w = g2.shape
    dist = g2.copy()
    cols = np.arange(w, dtype=np.int32)
    src_c = np.broadcast_to(cols, (h, w)).copy() if want_index else None
    limit = w - 1
    if cap is not None:
        limit = min(limit, int(np.ceil(cap)) + 1)
    d = 1
    while d <= limit:
        dd = np.float32(d * d)
        if dd >= dist.max():
            break
        # candidates coming from the column d to the left
        cand = g2[:, :-d] + dd
        tgt = dist[:, d:]
        better = cand < tgt
        np.copyto(tgt, cand, where=better)
        if want_index:
            np.copyto(src_c[:, d:], np.broadcast_to(cols[:-d], cand.shape), where=better)
        # candidates coming from the column d to the right
        cand = g2[:, d:] + dd
        tgt = dist[:, :-d]
        better = cand < tgt
        np.copyto(tgt, cand, where=better)
        if want_index:
            np.copyto(src_c[:, :-d], np.broadcast_to(cols[d:], cand.shape), where=better)
        d += 1
    return dist, src_c


def _crossing_distance_sq(a: np.ndarray) -> np.ndarray:
    """Squared distance from every pixel centre to the nearest point where
    the zero level of ``a`` crosses a vertical pixel-to-pixel link (found by
    straight-line interpolation between the two pixels)."""
    h, w = a.shape
    top = a[:-1]
    bot = a[1:]
    has = (top > 0) != (bot > 0)
    denom = np.where(has, top - bot, 1.0)
    rows = np.arange(h, dtype=np.float32)[:, None]
    pos = rows[:-1] + np.where(has, top / denom, 0.0).astype(np.float32)
    big = np.float32(_BIG_I)
    up = np.full((h, w), -big, dtype=np.float32)
    up[1:] = np.maximum.accumulate(np.where(has, pos, -big), axis=0)
    down = np.full((h, w), big, dtype=np.float32)
    down[:-1] = np.minimum.accumulate(np.where(has, pos, big)[::-1], axis=0)[::-1]
    g = np.minimum(rows - up, down - rows)
    g2 = np.minimum(g * g, _NO_SEED_SQ)
    if not has.any():
        return g2
    return _row_pass(g2, None, False)[0]


def contour_distance(a: np.ndarray, cap: float) -> np.ndarray:
    """Signed distance, exact to a fraction of a pixel, from every pixel
    centre to the zero level of the smooth picture ``a``: positive where
    ``a`` is positive.  Negative values are clipped at ``-cap``.  Where there
    is no zero level at all the result is ``-cap`` everywhere."""
    if a.shape[0] < 2 or a.shape[1] < 2 or not (a > 0).any() or (a > 0).all():
        return np.full(a.shape, -float(cap), dtype=np.float32)
    d2 = np.minimum(_crossing_distance_sq(a), _crossing_distance_sq(a.T).T)
    d = np.sqrt(d2)
    return np.where(a > 0, d, np.maximum(-d, -np.float32(cap))).astype(np.float32)


def spread_nearest(values: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Copy ``values`` outward from the True pixels of ``seed``: every pixel
    receives the value of its nearest seed pixel.  With no seed the input is
    returned unchanged (as a copy)."""
    if not seed.any():
        return values.copy()
    _, src_r, src_c = nearest_seed(seed, want_index=True)
    return values[src_r, src_c]


def signed_distance(mask: np.ndarray, cap: float) -> np.ndarray:
    """Signed distance to the outline of ``mask`` in pixels, measured at pixel
    centres: positive inside (0.5 for a pixel on the edge), negative outside.
    Outside values are clipped at ``-cap`` (they are never needed further
    away).  Pixels beyond the array count as outside."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = mask
    if not mask.any():
        return np.full((h, w), -float(cap), dtype=np.float32)
    d_in, _, _ = nearest_seed(~padded, want_index=False)
    d_out, _, _ = nearest_seed(padded, cap=cap, want_index=False)
    d_in = np.sqrt(d_in[1:-1, 1:-1])
    d_out = np.minimum(np.sqrt(d_out[1:-1, 1:-1]), np.float32(cap))
    return np.where(mask, d_in - np.float32(0.5), np.float32(0.5) - d_out).astype(np.float32)


def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (edges repeat the border value)."""
    if sigma <= 0.0:
        return a.astype(np.float32, copy=True)
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    wgt = np.exp(-(x * x) / (2.0 * sigma * sigma))
    wgt = (wgt / wgt.sum()).astype(np.float32)
    out = a.astype(np.float32, copy=False)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        ap = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.zeros_like(out, dtype=np.float32)
        for t in range(2 * r + 1):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(t, t + n)
            acc += wgt[t] * ap[tuple(sl)]
        out = acc
    return out


def blur_1d(a: np.ndarray, sigma: float, weight: np.ndarray) -> np.ndarray:
    """Blur a 1-D profile using only the entries where ``weight`` is True
    (normalised, so gaps do not drag the profile down).  Entries without
    weight are returned as 0."""
    a = a.astype(np.float64)
    wt = weight.astype(np.float64)
    if sigma <= 0.0 or a.size == 0:
        return np.where(weight, a, 0.0)
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    num = np.convolve(a * wt, k, mode="same") if a.size >= k.size else _conv_same(a * wt, k)
    den = np.convolve(wt, k, mode="same") if a.size >= k.size else _conv_same(wt, k)
    out = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return np.where(weight, out, 0.0)


def _conv_same(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """'same'-size convolution that also works when the kernel is longer than
    the signal (numpy's 'same' would return the kernel's length)."""
    full = np.convolve(a, k, mode="full")
    start = (k.size - 1) // 2
    return full[start : start + a.size]


def _dilate(mask: np.ndarray, eight: bool) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    if eight:
        out[1:, 1:] |= mask[:-1, :-1]
        out[1:, :-1] |= mask[:-1, 1:]
        out[:-1, 1:] |= mask[1:, :-1]
        out[:-1, :-1] |= mask[1:, 1:]
    return out


def grow_within(seed: np.ndarray, allowed: np.ndarray, steps: int) -> np.ndarray:
    """Grow ``seed`` by about ``steps`` pixels, one ring at a time, only ever
    stepping onto pixels of ``allowed`` (so growth cannot jump a gap)."""
    cur = seed.copy()
    for n in range(max(0, int(steps))):
        new = cur | (_dilate(cur, eight=(n % 2 == 1)) & allowed)
        if np.array_equal(new, cur):
            break
        cur = new
    return cur


def graph_components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected components of an undirected graph with nodes 0..n-1 and
    edges (a[i], b[i]).  Returns, for every node, the smallest node index of
    its component (so labels are stable and repeatable)."""
    label = np.arange(n, dtype=np.int64)
    if n == 0 or a.size == 0:
        return label
    a = a.astype(np.int64, copy=False)
    b = b.astype(np.int64, copy=False)
    while True:
        la = label[a]
        lb = label[b]
        differ = la != lb
        if not differ.any():
            break
        lo = np.minimum(la[differ], lb[differ])
        hi = np.maximum(la[differ], lb[differ])
        np.minimum.at(label, hi, lo)
        while True:
            nxt = label[label]
            if np.array_equal(nxt, label):
                break
            label = nxt
    return label


def pixel_components(mask: np.ndarray, corners: bool = True) -> np.ndarray:
    """Label the connected blobs of ``mask``.  Pixels are joined through
    their 8 neighbours, or - with ``corners`` False - only through the 4
    neighbours they share a side with.  Returns an int64 array: -1 off the
    mask, otherwise the flat index of the blob's first pixel."""
    h, w = mask.shape
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    pairs_a = []
    pairs_b = []
    links = [
        ((slice(None), slice(0, w - 1)), (slice(None), slice(1, w))),
        ((slice(0, h - 1), slice(None)), (slice(1, h), slice(None))),
    ]
    if corners:
        links += [
            ((slice(0, h - 1), slice(0, w - 1)), (slice(1, h), slice(1, w))),
            ((slice(0, h - 1), slice(1, w)), (slice(1, h), slice(0, w - 1))),
        ]
    for sa, sb in links:
        both = mask[sa] & mask[sb]
        pairs_a.append(idx[sa][both])
        pairs_b.append(idx[sb][both])
    label = graph_components(h * w, np.concatenate(pairs_a), np.concatenate(pairs_b)).reshape(h, w)
    return np.where(mask, label, -1)
