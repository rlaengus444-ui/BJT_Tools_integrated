"""A review-only alternative when nearly all pixels occupy one band.

A three-way histogram split can cut a single large population in two. Seek
spatially repeated *interiors* on either side of it. One image alone cannot
resolve the material identity of two isolated peaks. Never auto-accept here.
"""

from __future__ import annotations

import cv2
import numpy as np

from semkit.evidence import stable_floats


def _interiors(pilot, smooth, cutoff, positive, check):
    """Each occupied cell votes once. A single large grain is insufficient."""
    support = smooth > cutoff if positive else smooth < cutoff
    mask = cv2.erode(
        support.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if cv2.countNonZero(mask) < max(48, 0.0004 * pilot.size):
        return
    check()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    good = stats[:, cv2.CC_STAT_AREA] >= 8
    good[0] = False
    if n < 4 or good.sum() < 3:
        return
    y, x = np.nonzero(good[labels])
    grid = (4 * y // pilot.shape[0]) * 4 + 4 * x // pilot.shape[1]
    bins = np.flatnonzero(np.bincount(grid, minlength=16) >= 8)
    if bins.size < 3 or np.unique(bins // 4).size < 2 or np.unique(bins % 4).size < 2:
        return
    samples = pilot[y, x]
    local = np.array([np.median(samples[grid == k]) for k in bins])
    return samples, local


def _dominant_peak(pilot, sigma):
    hist = cv2.calcHist([pilot], [0], None, [256], [-0.5, 255.5]).ravel().astype(float)
    h = cv2.GaussianBlur(
        hist[None, :], (0, 0), max(0.80, 0.08 * sigma), borderType=cv2.BORDER_REPLICATE
    )[0]
    k = h.argmax()
    if not 0 < k < 255:
        return
    den = h[k - 1] + h[k + 1] - 2 * h[k]
    if den >= 0:
        return
    center = float(k + 0.5 * (h[k - 1] - h[k + 1]) / den)
    if hist[abs(np.arange(256) - center) < 0.50 * sigma].sum() < 0.60 * pilot.size:
        return
    return center


def _lower_band(pilot, smooth, center, sigma, check):
    # When the brightest mode dominates, look for a lower plateau. Suppress
    # broad ramps, a single inclusion, and tiny unresolved tails.
    low = _interiors(pilot, smooth, center - 1.12 * sigma, False, check)
    if low is None:
        return
    samples, _ = low
    if not 0.022 * pilot.size <= samples.size < 0.3 * pilot.size:
        return
    hist = cv2.calcHist([samples], [0], None, [256], [-0.5, 255.5]).ravel().astype(float)
    h = cv2.GaussianBlur(hist[None, :], (0, 0), 0.19 * sigma)[0]
    peaks = np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:])) + 1
    candidates = [
        k
        for k in peaks
        if 1.6 * sigma < center - k < 6 * sigma and h[k] > 0.27 * h.max() and k > 0.4 * center
    ]
    if not candidates:
        return
    middle = float(max(candidates, key=lambda k: h[k]))
    # At a diffuse interface there can be more samples on the ramp than
    # in a minority interior. Seek the plateau with low local variation.
    quiet = (
        cv2.dilate(smooth, np.ones((5, 5), np.uint8)) - cv2.erode(smooth, np.ones((5, 5), np.uint8))
    ) < 0.80 * sigma
    flat = pilot[quiet & (smooth < center - 1.48 * sigma)]
    if flat.size >= 0.002 * pilot.size:
        fh = cv2.calcHist([flat], [0], None, [256], [-0.5, 255.5]).ravel()
        fh = cv2.GaussianBlur(fh[None, :], (0, 0), 0.26 * sigma)[0]
        near = [
            k
            for k in range(1, 255)
            if 1.36 * sigma < center - k < 7 * sigma
            and k > 0.4 * center
            and fh[k] >= fh[k - 1]
            and fh[k] > fh[k + 1]
            and fh[k] > 0.07 * fh.max()
        ]
        if near:
            middle = float(max(near, key=lambda k: fh[k]))
    level = pilot[(np.abs(pilot - middle) < 0.35 * sigma) & (smooth < center - 1.35 * sigma)]
    if level.size < 0.008 * pilot.size:
        return
    return float(np.median(level))


def _shadow(pilot, smooth, mid, sigma, gap, check):
    far = max(1.08 * sigma, 0.48 * gap)
    low = _interiors(pilot, smooth, mid - far, False, check)
    if low is not None:
        samples, votes = low
        dark = float(np.median(samples))
        if mid - dark > 1.18 * far and np.median(np.abs(votes - dark)) < 0.35 * (mid - dark):
            return 0.5 * (mid + dark), dark
    return max(1.0, mid - max(1.25 * sigma, 0.48 * gap)), None


def minority_estimate(raw, sigma, check, previous=None):
    if sigma < 2 or raw.size < 16384 or min(raw.shape) < 96:
        return
    if previous and (
        previous.get("dark") is not None
        or previous.get("spatial_fit")
        or previous["ratio"] > 0.64
        or previous.get("sparse_peak")
    ):
        return
    check()
    pilot = cv2.GaussianBlur(raw.astype("f"), (0, 0), 1.35)
    mode = _dominant_peak(pilot, sigma)
    if mode is None:
        return
    smooth = cv2.GaussianBlur(pilot, (0, 0), 1.65)
    right = _interiors(pilot, smooth, mode + 0.47 * sigma, True, check)
    # Small ripples above the main mode are common on textured surfaces.
    # Prefer a well-separated lower plateau only when that population dwarfs
    # the apparent upper tail and the latter has few persistent interiors.
    weak_tail = np.count_nonzero(smooth > mode + 0.85 * sigma) < 0.003 * pilot.size
    if weak_tail and np.count_nonzero(smooth < mode - 1.30 * sigma) > 0.045 * pilot.size:
        right = None
    if right is not None:
        if previous:
            return
        samples, votes = right
        high = float(np.median(samples))
        gap = high - mode
        if not 0.57 * sigma < gap < 3.5 * sigma or samples.size > 0.19 * pilot.size:
            return
        if abs(np.median(votes) - high) > 0.24 * gap or np.mean(abs(votes - high) < 0.30 * gap) < 0.66:
            return
        mid = mode
    else:
        # Low-occupancy bright support does not justify inverting the two
        # major assignments. A lower level alone can also be an inclusion.
        if not weak_tail:
            return
        mid = _lower_band(pilot, smooth, mode, sigma, check)
        if mid is None:
            return
        high = mode
        gap = high - mid
        if previous and (
            previous["mid"] - mid < 0.28 * gap or abs(high - previous["high"]) > 0.12 * gap
        ):
            return
    check()
    low, dark = _shadow(pilot, smooth, mid, sigma, gap, check)
    target = 0.5 * (mid + high)
    hi = int(np.floor(target)) + 1
    shift = hi - 0.5 - target
    lo = max(1, round(low + shift + 0.5))
    if not lo < mid + shift < hi <= 255:
        return
    ratio = sigma / gap
    v = stable_floats(raw, sigma, ratio)
    z = np.clip(np.rint(v + shift), 0, 255).astype(np.uint8)
    empty = bool(dark is None and lo <= z.min())
    if empty:
        lo = int(z.min())
    return (
        z,
        (lo, hi),
        dict(
            mid=mid,
            high=high,
            dark=dark,
            peak=False,
            faint=False,
            empty_dark=empty,
            sigma=float(sigma),
            shift=shift,
            ratio=ratio,
            minority="upper" if right is not None else "lower",
        ),
    )


def supported_shadow(raw, z, pair, info, check):
    """Refine the lower *fallback* cut only for recurring dark interiors.

    This is separate from restoring faint points. With no dark maximum,
    a gap-based floor can admit a very long tail of the middle phase.
    Require substantial separation and preserve the original image.
    """
    if info["dark"] is not None or info.get("minority") or info.get("empty_dark"):
        return pair
    lo, hi = pair
    mid, gap = info["mid"], info["high"] - info["mid"]
    sigma, shift = info["sigma"], info["shift"]
    limit = mid - max(0.85 * gap, 2.2 * sigma, 1.35 * (mid + shift - lo + 0.5))
    if limit < 1 or np.count_nonzero(z < lo) < 0.001 * z.size:
        return pair
    check()
    pilot = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 0.85)
    sample = _interiors(pilot, pilot, limit, False, check)
    if sample is None:
        return pair
    values, votes = sample
    dark = float(np.median(values))
    spread = float(np.median(abs(votes - dark)))
    proposed = int(round(0.5 * (mid + dark) + shift + 0.5))
    if (
        0 < proposed < lo
        and lo - proposed >= max(0.65 * sigma, 0.15 * gap)
        and spread < 0.24 * (mid - dark)
        and np.count_nonzero(z < proposed) >= 0.0005 * z.size
    ):
        info.update(dark=dark, core_cut=lo)
        return proposed, hi
    return pair
