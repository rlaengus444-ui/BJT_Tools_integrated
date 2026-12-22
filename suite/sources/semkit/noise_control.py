"""Check for scattered SiC/Si label reversals in a noisy low-contrast field.

Only compares candidates that passed the full-resolution grid. No changed
label is written into an image and no extra filter is added.
"""

from __future__ import annotations

import cv2
import numpy as np

from semkit.boundary_support import tile_parity


def isolated_upper(image, pair):
    """Count an isolated upper-band flip, never at a dark pixel or its neighbors."""
    lo, hi = pair
    lut = np.zeros(256, dtype=np.uint8)
    lut[:lo] = 16
    lut[hi:] = 1
    flag = cv2.LUT(image, lut)
    # 9 * 16 fits in a byte. A single dark pixel excludes both patterns.
    total = cv2.boxFilter(flag, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
    isolated = ((flag == 0) & (total == 8)) | ((flag == 1) & (total == 1))
    y, x = np.nonzero(isolated)
    r, c = map(tile_parity, image.shape)
    return np.bincount(r[y] ^ c[x], minlength=2)


def check_primary(image, meta):
    """Avoid re-ranking normal images, small fields and isolated debris."""
    if min(image.shape) < 128 or min(meta["agreement"][1:]) >= 0.9975:
        return None
    counts = isolated_upper(image, meta["bounds"])
    # More than one speck per 400 pixels, with support in both spatial halves.
    if counts.sum() * 400 < image.size or min(counts) < max(32, 0.2 * counts.sum()):
        return None
    return counts


def eligible(base, trial):
    """Protect independently located dark cores, islands and narrow channels."""
    if trial["reason"]:
        return False
    original = min(base["agreement"][1:])
    # If more than five percent of either interior is already wrong,
    # require at least an eightfold error reduction and still cap at 2%.
    allowed = min(0.02, (1 - original) / 8) if original < 0.95 else min(0.005, (1 - original) / 2)
    if min(trial["agreement"][1:]) < 1 - allowed:
        return False
    if trial["parts"][1] <= base["parts"][1] or trial["drift"] > 0.25:
        return False
    # Do not trade a marked loss of rare regions for a smoother image.
    for key in ("agreement", "retained", "small"):
        for previous, current in zip(base[key], trial[key], strict=True):
            if previous is not None and (current is None or previous - current > 0.02):
                return False
    return True


def neighbor_votes(raw, before, pair, after, other, refs, check):
    """Ask the surrounding raw pixels which side of the Si boundary they support.

    Excluding the disputed pixel limits self-confirmation by shot noise.
    Cropped tiles use a halo, and only change sites enter the vote.
    """
    _, mid, bright = refs
    threshold = (mid + bright) / 2
    radius = 2
    kernel = cv2.getGaussianKernel(5, 1.2, cv2.CV_32F)
    kernel = kernel @ kernel.T
    kernel[radius, radius] = 0
    kernel /= kernel.sum()
    total = np.zeros(2, np.int64)
    support = np.zeros_like(total)
    row, col = map(tile_parity, raw.shape)
    block = 512
    for y in range(0, len(row), block):
        for x in range(0, len(col), block):
            check()
            box = np.s_[y : y + block, x : x + block]
            a, b = before[box], after[box]
            sites = ((a >= pair[1]) != (b >= other[1])) & (a >= pair[0]) & (b >= other[0])
            i, j = np.nonzero(sites)
            if not len(i):
                continue
            group = row[y + i] ^ col[x + j]
            y0, x0 = max(y - radius, 0), max(x - radius, 0)
            field = raw[y0 : y + block + radius, x0 : x + block + radius]
            local = cv2.filter2D(field, cv2.CV_32F, kernel)[i + y - y0, j + x - x0]
            agree = (local >= threshold) == (b[i, j] >= other[1])
            total += np.bincount(group, minlength=2)
            support += np.bincount(group[agree], minlength=2)
    return total, support
