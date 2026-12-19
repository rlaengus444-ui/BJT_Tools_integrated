"""Independent checks on SEM views. These methods are not truth labels.

1. Estimate gray-level cuts at two smoothing scales without using the grid.
2. Check Si occupancy within horizontal strips instead of a global threshold.
3. Inspect line scans centered on steep, supported raw transitions.

The last two compare two supplied masks, not necessarily two app releases.
"""

from __future__ import annotations

import cv2
import numpy as np


def hist(a):
    return cv2.calcHist([np.rint(a).astype(np.uint8)], [0], None, [256], [0, 256]).ravel()


def centers(a):
    h = hist(a)
    h = cv2.GaussianBlur(h[None, :], (0, 0), 0.95, borderType=cv2.BORDER_REPLICATE)[0]
    c = np.cumsum(h) / h.sum()
    # Determine dominant populations by trimmed robust 2-median on low-gradient interiors.
    x, y = [np.searchsorted(c, p) for p in (0.26, 0.94)]
    for _ in range(14):
        if y - x < 3:
            break
        t = int((x + y) / 2)
        c0 = c[max(0, round(x - 0.57 * (y - x)))]
        c1 = c[min(255, round(y + 0.57 * (y - x)))]
        x1, y1 = [np.searchsorted(c, p) for p in ((c0 + c[t]) / 2, (c1 + c[t]) / 2)]
        if x1 == x and y1 == y:
            break
        x, y = x1, y1
    pks = [k for k in range(1, 255) if h[k] >= h[k - 1] and h[k] > h[k + 1]]
    for which, v in enumerate([x, y]):
        near = [k for k in pks if abs(k - v) <= max(2, 0.30 * (y - x))]
        if near:
            k = max(near, key=lambda k: h[k])
            if which:
                y = k
            else:
                x = k
    # Independently estimate centres for thin bright channels where smoothing weakens the second mode.
    xa = np.searchsorted(c, 0.11)
    xb = np.searchsorted(c, 0.982)
    prange = max(xb - xa, 8)
    left = [k for k in pks if xa - 0.25 * prange <= k <= xa + 0.37 * prange]
    right = [k for k in pks if xb - 0.33 * prange <= k <= xb + 0.16 * prange]
    if left:
        x = max(left, key=lambda k: h[k])
    if right:
        y = max(right, key=lambda k: h[k])
    elif y < xb - 0.27 * prange:
        y = round(xb - 0.10 * prange)
    dist = max(3, y - x)
    dark = [k for k in pks if k < x - max(10, dist * 0.43) and c[k] < 0.18 and h[k] > 0.00011 * a.size]
    # find the first substantial rise before the middle peak
    j = x
    while j > 1 and h[j] > 0.045 * h[x]:
        j -= 1
    if dark:
        d = max(dark, key=lambda k: h[k])
        lo = min(j, (d + x) / 2)
    else:
        lo = max(1.5, min(j - 1, x - max(0.3 * x, min(0.34 * dist, 0.64 * x), min(0.7 * x, 11))))
    return float(x), float(y), float(lo)


def independent(raw):
    stats = []
    for sd in [1.15, 1.85]:
        g = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sd)
        x, y, lo = centers(g)
        b = (x + y) / 2
        stats.append([x, y, lo, b, 100 * (g < lo).mean(), 100 * (g >= b).mean()])
        if sd == 1.15:
            light = g
    _, _, l, h = np.mean(stats, axis=0)[:4]
    frac = [100 * (light < l).mean(), 100 * ((light >= l) & (light < h)).mean(), 100 * (light >= h).mean()]
    pred = (light >= l).astype(np.uint8) + (light >= h)
    return pred, frac


def stripe_eval(raw, old, new):
    b = cv2.GaussianBlur(raw.astype("f"), (0, 0), 1.08)
    result = []
    for v, m, n in zip(np.array_split(b, 12), np.array_split(old, 12), np.array_split(new, 12)):
        sample = v[::2, ::2].ravel()
        low, hi = np.percentile(sample, [32, 93])
        for _ in range(8):
            mid = (low + hi) * 0.5
            low, hi = np.median(sample[sample < mid]), np.median(sample[sample >= mid])
        mid = (low + hi) * 0.5
        ref = v >= mid
        interior = (v > hi + 0.01 * (hi - low)) | (v < low - 0.01 * (hi - low))
        row = [low, hi, mid, np.mean(ref) * 100, 100 * np.mean(m == 2), 100 * np.mean(n == 2)]
        for mask in [m, n]:
            err = ref != (mask == 2)
            row.extend([np.mean(err) * 100, np.mean(err[interior]) * 100])
        result.append(row)
    return np.array(result)


def edge_eval(raw, old, new):
    b = cv2.GaussianBlur(raw.astype("f"), (0, 0), 1.05)
    # Steep reproducible contrasts with supported sides at least 4 px apart.
    samples = []
    for v, m, n in ((b, old, new), (b.T, old.T, new.T)):
        v = v[::3].copy()
        grad = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=1)
        g = abs(grad)
        sel = (g == cv2.dilate(g, np.ones((1, 11), "B"))) & (g > np.percentile(g, 94))
        sel[:, :6] = False
        sel[:, -6:] = False
        y, x = np.nonzero(sel)
        step = np.sign(grad[y, x]).astype("i")
        ids = x[:, None] + step[:, None] * np.arange(-6, 7)
        data = v[y[:, None], ids]
        l = data[:, :3].mean(1)
        hi = data[:, -3:].mean(1)
        dx = hi - l
        ok = (
            (data[:, :3].std(1) < 0.12 * dx)
            & (data[:, -3:].std(1) < 0.12 * dx)
            & (dx > np.median(dx) * 0.80)
        )
        # Subpixel center of observed steep transition.
        u = (data[ok, 6] - l[ok]) / dx[ok]
        ok2 = ok.copy()
        ok2[ok] = (u >= 0.25) & (u <= 0.75)
        if ok2.sum() < 2:
            continue
        pts = []
        for f in (m, n):
            q = f[y[ok2, None] * 3, ids[ok2]]
            # Only use bright/mid boundary tests if 50% across raw falls between observed plateaus
            pos = (q[:, 3:10] != 2).sum(1) - 3.5
            pts.append(
                np.column_stack([np.abs(pos), np.abs(pos) > 1.5, np.abs(pos) > 2.5, np.abs(pos) > 3])
            )
        both = np.column_stack(pts)
        samples.append(both)
    return np.concatenate(samples) if samples else np.zeros((0, 8))
