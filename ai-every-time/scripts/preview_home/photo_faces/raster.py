"""A small software rasteriser (numpy): triangles in screen space to a triangle-id buffer with barycentrics.

Used both for the frontal view of a head (screen = projected bind-pose positions, with depth) and for UV space
(screen = texture coordinates, no depth): for every pixel, which triangle covers it and where in that triangle.
"""
import numpy as np


def rasterize(xy, tris, w, h, depth=None, tri_ids=None):
    """xy: (V,2) pixel coords; tris: (T,3) vertex indices; depth: (V,) larger = nearer (or None).
    Returns tri (h,w) int (-1 empty) and bary (h,w,3)."""
    tri_buf = np.full((h, w), -1, np.int64)
    bary = np.zeros((h, w, 3), np.float64)
    zbuf = np.full((h, w), -np.inf)
    ids = np.arange(len(tris)) if tri_ids is None else tri_ids
    for t, (a, b, c) in zip(ids, tris):
        p0, p1, p2 = xy[a], xy[b], xy[c]
        x0 = int(max(0, np.floor(min(p0[0], p1[0], p2[0]))))
        x1 = int(min(w - 1, np.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = int(max(0, np.floor(min(p0[1], p1[1], p2[1]))))
        y1 = int(min(h - 1, np.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            continue
        den = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(den) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / den
        l1 = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            continue
        sub = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        if depth is not None:
            z = l0 * depth[a] + l1 * depth[b] + l2 * depth[c]
            inside &= z > zbuf[sub]
            zbuf[sub] = np.where(inside, z, zbuf[sub])
        tri_buf[sub] = np.where(inside, t, tri_buf[sub])
        for k, l in enumerate((l0, l1, l2)):
            bary[sub + (k,)] = np.where(inside, l, bary[sub + (k,)])
    return tri_buf, bary


def interp(attr, tris, tri_buf, bary):
    """Per-pixel value of a per-vertex attribute (V,k) from a rasterisation."""
    ok = tri_buf >= 0
    out = np.zeros(tri_buf.shape + (attr.shape[1],))
    t = tris[tri_buf[ok]]
    b = bary[ok]
    out[ok] = (attr[t[:, 0]] * b[:, :1] + attr[t[:, 1]] * b[:, 1:2] + attr[t[:, 2]] * b[:, 2:3])
    return out
