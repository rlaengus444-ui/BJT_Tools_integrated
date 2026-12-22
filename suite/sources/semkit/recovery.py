from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from semkit.boundary_support import (
    confirm_bright_cut,
    dark_cut,
    supported_bright_cut,
    tile_parity,
)
from semkit.evidence import provisional, spatial_sites
from semkit.filters import (
    FALLBACK,
    weak_bright_gap,
)
from semkit.images import (
    ImageData,
)
from semkit.kernel import (
    _grid_histogram,
)
from semkit.thresholds import (
    refine_dark_threshold_to_rise_onset,
    refine_thresholds_by_isolated_pixel_minimization,
    refine_thresholds_by_masked_second_boundary,
)


@dataclass(frozen=True)
class BoundaryOptions:
    """Snapshot on the Tk thread. All threshold calculations use the pre-restoration image."""

    dark_rise: bool = False
    isolated: bool = False
    bright_radius: int = 5
    second: bool = False
    white: bool = False
    gray: bool = False
    gray_radius: int = 3
    gray_pairs: bool = False
    highlights: bool = False
    restore_details: bool = True


# Width in the sigma=1 observation, not a physical dimension or a focus calibration.
BLUR_WIDTH_PX = 2.7
MIN_EDGE_SAMPLES = 100


def _profile_width(profiles, t):
    profile = np.median(profiles, axis=0)
    if profile[0] >= 0.2 or profile[-1] <= 0.8 or np.any(np.diff(profile) < -0.04):
        return None
    left, right = np.interp([0.2, 0.8], np.maximum.accumulate(profile), t)
    return float(right - left)


def _edge_width(raw, selected, pair, refs, check, *, record=None):
    """Median normal profile at SiC/Si boundaries in the balanced, unsharpened ROI."""
    h, w = raw.shape
    if min(h, w) < 15:
        return None, 0
    lo, hi = pair
    mask = cv2.inRange(selected, hi, 255)
    near = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    near[(mask != 0) | (selected < lo)] = 0
    near[:7] = near[-7:] = 0
    near[:, :7] = near[:, -7:] = 0
    # About 6000 profile locations, keeping symmetry-related points together.
    indices = np.flatnonzero(near)
    y, x = np.divmod(indices[spatial_sites(indices, raw.shape, 6000)], w)
    if len(x) < MIN_EDGE_SAMPLES:
        return None, len(x)
    del indices, mask, near
    check()
    g = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.0)
    dx = cv2.Sobel(g, -1, 1, 0)[y, x]
    dy = cv2.Sobel(g, -1, 0, 1)[y, x]
    magnitude = np.maximum(np.hypot(dx, dy), 1e-4)
    t = np.arange(-5.0, 6.01, 0.25, dtype=np.float32)
    xx = x[:, None].astype(np.float32) + (dx / magnitude)[:, None] * t
    yy = y[:, None].astype(np.float32) + (dy / magnitude)[:, None] * t
    # Local sampling also works on narrow scans beyond remap's 32767-pixel limit.
    x0, y0 = xx.astype(np.int32), yy.astype(np.int32)
    fx, fy = xx - x0, yy - y0
    signal = (1 - fy) * ((1 - fx) * g[y0, x0] + fx * g[y0, x0 + 1]) + fy * (
        (1 - fx) * g[y0 + 1, x0] + fx * g[y0 + 1, x0 + 1]
    )
    low = signal[:, :5].mean(axis=1)
    high = signal[:, -5:].mean(axis=1)
    _, mid, bright = refs
    gap = bright - mid
    use = (
        (abs(low - mid) < 0.28 * gap)
        & (abs(high - bright) < 0.28 * gap)
        & (high - low > 0.65 * gap)
        & (signal.min(axis=1) > mid - 0.45 * gap)
        & (signal.max(axis=1) < bright + 0.45 * gap)
    )
    n = int(use.sum())
    if n < MIN_EDGE_SAMPLES:
        return None, n
    profiles = (signal[use] - low[use, None]) / (high[use] - low[use])[:, None]
    width = _profile_width(profiles, t)
    # Within one profile sample of the trigger, a small ROI change can
    # toggle the entire restoration. Require four disjoint spatial subsets
    # to agree. Keep the measured width for diagnostics, never round it up.
    if record is not None and width is not None and (
        BLUR_WIDTH_PX <= width < BLUR_WIDTH_PX + float(t[1] - t[0])
    ):
        check()
        sites = 2 * tile_parity(h)[y[use]] + tile_parity(w)[x[use]]
        region_widths = []
        for k in range(4):
            region = profiles[sites == k]
            value = _profile_width(region, t) if len(region) >= MIN_EDGE_SAMPLES // 4 else None
            region_widths.append(value)
        record["region_widths"] = region_widths
        if any(v is None or v < BLUR_WIDTH_PX for v in region_widths):
            record.update(uncertain_blur=True, measured_width=width)
            return None, n
    return width, n


def _filament_evidence(axis, tx, ty, radius, mid, gap, sigma):
    """Check a narrow, locally brighter line on two sides and along its length.

    Only continuous tones are proposed here. The original cuts are still
    used to classify the finished image.
    """
    h, w = axis.shape
    pad = cv2.copyMakeBorder(axis, 6, 6, 6, 6, cv2.BORDER_REFLECT_101)

    def sample(along, across):
        i = 6 + ty * along + tx * across
        j = 6 + tx * along - ty * across
        return pad[i : i + h, j : j + w]

    left = sample(0, -radius)
    right = sample(0, radius)
    upper = np.maximum(left, right)
    contrast = axis - upper
    ok = (
        (np.minimum(left, right) > mid - 0.23 * gap)
        & (upper < mid + 0.23 * gap)
        & (axis < mid + 0.61 * gap)
        & (np.maximum(sample(0, -1), sample(0, 1)) < axis + 0.04 * gap)
        & (np.maximum(sample(0, -2), sample(0, 2)) < axis - 0.025 * gap)
    )
    for shift in (-radius, radius):
        middle = sample(shift, 0)
        side = np.maximum(sample(shift, radius), sample(shift, -radius))
        ok &= (
            (middle > mid + 0.16 * gap)
            & (middle < mid + 0.60 * gap)
            & (side < mid + 0.24 * gap)
            & (middle - side > 0.11 * gap)
        )
    signal = np.minimum(axis - mid - 0.04 * gap, contrast)
    ramp = np.clip((signal - max(0.135 * gap, 0.65 * sigma)) / (0.085 * gap), 0, 1)
    tip = np.minimum(axis + 1.6 * contrast, mid + 0.75 * gap)
    return ok, ramp, tip


def _curved_ridges(raw, selected, refs, sigma, offset, pair, check, *, extended=False):
    """Estimate lift on an isolated, oblique light channel in a blurred ROI.

    All photometric limits below are fractions of the observed SiC–Si gap.
    On a held field the dark anchor is unreliable. Require both sides to
    return to the mid band and an extended group of supported bright pixels. In both
    modes the actual pixel is checked with a narrower kernel.
    """
    _, mid, bright = refs
    gap = bright - mid
    if gap <= 0 or sigma > 0.45 * gap:
        return None
    lo, hi = pair
    noise = sigma / gap
    a = (raw.astype(np.float32) - mid) / gap
    signal = cv2.GaussianBlur(a, (0, 0), 1.37 if extended else 1.12)
    coarse = cv2.GaussianBlur(a, (0, 0), 2.90 if extended else 1.75)
    xx = cv2.Sobel(coarse, -1, 2, 0, scale=0.25)
    yy = cv2.Sobel(coarse, -1, 0, 2, scale=0.25)
    xy = cv2.Sobel(coarse, -1, 1, 1, scale=0.25)
    separation = cv2.magnitude(xx - yy, 2 * xy)
    curvature = separation - (xx + yy)
    # The smaller Hessian eigenvalue should be negative and distinct.
    if extended:
        edges = cv2.dilate(np.uint8(selected < lo), np.ones((3, 3), "B"))
        edges[selected >= hi] = 1
    else:
        edges = cv2.dilate(np.uint8((selected >= hi) | (selected < lo)), np.ones((5, 5), "B"))
    minimum, maximum, broad, curvature_min = (
        (0.055, 0.70, 0.61, max(0.012, 0.036 * noise))
        if extended
        else (0.09, 0.58, 0.52, max(0.019, 0.055 * noise))
    )
    area = (
        (edges == 0)
        & (signal > minimum)
        & (signal < maximum)
        & (coarse < broad)
        & (curvature > curvature_min)
        & (separation > 0.33 * curvature)
    )
    y, x = np.nonzero(area)
    if not x.size:
        return None
    angle = 0.5 * np.arctan2(2 * xy[y, x], (xx - yy)[y, x])
    del separation, curvature, xx, xy, yy, area, edges, coarse
    lift = np.zeros_like(a)
    fine = cv2.GaussianBlur(a, (0, 0), 0.78)
    dx, dy = np.cos(angle), np.sin(angle)
    steps = np.arange(-6, 7, 2, dtype=np.float32)[None, :]
    # Bound temporary memory and cv2.remap dimensions. Raw tiles already
    # include context on each side of the interior.
    for i in range(0, x.size, 16384):
        check()
        ids = slice(i, i + 16384)
        tx, ty = dx[ids, None], dy[ids, None]
        ax = x[ids, None].astype(np.float32) + tx * steps
        ay = y[ids, None].astype(np.float32) + ty * steps

        def profile(d):
            return cv2.remap(
                signal, ax - ty * d, ay + tx * d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )

        line = profile(0)
        side, radius = (6.5, 2.5) if extended else (5.5, 2.25)
        left, right = profile(-side), profile(side)
        outer_low = np.minimum(left.mean(1), right.mean(1))
        outer_high = np.maximum(left.mean(1), right.mean(1))
        inner_l, inner_r = profile(-radius).mean(1), profile(radius).mean(1)
        high = line.mean(1)
        support = line - np.maximum(left, right)
        rise = high - outer_high
        bend = 2 * high - inner_l - inner_r
        places = y[ids], x[ids]
        local = fine[places]
        base = (selected[places].astype(np.float32) + offset - mid) / gap
        if extended:
            left_end = support[:, :3].mean(1)
            right_end = support[:, 4:].mean(1)
            flanks = np.maximum.reduce(
                [s[:, k].mean(1) for s in (left, right) for k in (slice(3), slice(4, None))]
            )
            ok = (outer_low > -0.12) & (outer_high < 0.155) & (flanks < 0.225)
            ok &= (line.min(1) > -0.015) & (line.max(1) < 0.78) & (high > 0.185) & (high < 0.63)
            ok &= (bend > 0.056) & (1.25 * abs(inner_l - inner_r) < 0.9 * bend)
            ok &= (np.minimum(inner_l, inner_r) > -0.035) & (np.maximum(inner_l, inner_r) < high + 0.017)
            ok &= (np.minimum(left_end, right_end) > 0.085) & (np.sum(support > 0.09, axis=1) >= 5)
            ok &= (support[:, 3] > 0.055) & (line[:, 3] > 0.147) & (rise > max(0.17, 0.52 * noise))
            ok &= (local > 0.095) & (base > 0.045) & (local > high - 0.20)
            gain = np.clip((np.minimum(rise, high) - max(0.10, 0.33 * noise)) / 0.09, 0, 1)
            aim = np.minimum(0.77, high + 2.25 * rise)
            candidate = np.clip(aim - base, 0, 0.54) * gain
        else:
            # A local parabola estimates the center at subpixel precision.
            # Bound its displacement to 0.82 px, avoiding adjacent shoulders.
            centered = (bend > 0.065) & (1.125 * abs(inner_r - inner_l) < bend * 0.82)
            centered &= (np.maximum(inner_l, inner_r) - high < 0.015) & (
                np.minimum(inner_l, inner_r) > -0.025
            )
            continuous = (
                (np.sum(support > 0.105, axis=1) >= 6) & (line.min(1) > 0.060) & (line.max(1) < 0.54)
            )
            continuous &= np.minimum(support[:, :3].mean(1), support[:, -3:].mean(1)) > 0.125
            ok = centered & continuous & (high > 0.178) & (outer_low > -0.10) & (outer_high < 0.125)
            ok &= (support[:, 3] > 0.115) & (line[:, 3] > 0.19) & (local > 0.215)
            ok &= (local > high - 0.055) & (base > 0.12)
            confidence = np.minimum(rise, high - 0.025)
            gain = np.clip((confidence - max(0.125, 0.53 * noise)) / 0.082, 0, 1)
            aim = np.minimum(high + 2.0 * rise, 0.79)
            candidate = np.clip(aim - base, 0, 0.57) * gain
        candidate[~ok] = 0
        lift[places] = candidate
    width, required = (7, 7) if extended else (5, 5)
    count = cv2.boxFilter(
        np.uint8(lift > 0), -1, (width, width), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    lift[count < required] = 0
    if extended:
        # Shorter probes can resolve the ends of a thin line. Require a
        # larger neighborhood to support the actual unchanged Si cut, so
        # an isolated cluster of marginal responses cannot create a line.
        check()
        crossing = (lift > 0) & (np.rint(lift * gap + selected) >= hi)
        votes = cv2.boxFilter(
            np.uint8(crossing), cv2.CV_16U, (15, 15), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        lift[votes < 12] = 0
    return lift * gap


def _support_bright_tips(raw, selected, post, refs, sigma, offset, pair, check):
    """Test unresolved bright tips against the image predicted by a blurred Si mask.

    Use the pre-recovery labels to model a broad boundary, and the source to
    check the signal the model misses. Exclude resolved steps, dark pixels and
    unsupported specks. Never recompute the cuts from an enhanced image.
    """
    _, mid, bright = refs
    gap = bright - mid
    if gap <= 0 or gap < 3 * sigma:
        return post
    check()
    lo, hi = pair
    original = np.uint8(selected >= hi)
    signal = (raw.astype(np.float32) - mid) / gap
    local = cv2.GaussianBlur(signal, (13, 13), 1.18)
    # Approximate blur on the 2–4 px scale. Spatial voting below rejects
    # isolated noise and lines that are already explained by broad steps.
    projection = cv2.GaussianBlur(original.astype(np.float32), (13, 13), 1.9)
    residual = cv2.GaussianBlur(signal - projection, (13, 13), 1.615)
    bend = cv2.Laplacian(local, -1, ksize=3, scale=-0.25)
    check()
    strength = local + np.minimum(residual, 2.4 * bend)
    noise = sigma / gap

    def votes(points):
        return cv2.boxFilter(np.uint8(points), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)

    allowed = (
        (post >= lo)
        & (post < hi)
        & (selected >= lo)
        & (selected < hi)
        & (local > 0.30)
        & (selected.astype(np.float32) + offset > mid + 0.22 * gap)
        & (signal > 0.10)
        & (votes(signal > 0.29) >= 5)
        & (strength >= (hi + offset - 0.5 - mid) / gap)
        & (bend > max(0.018, 0.085 * noise))
        & (projection < 0.40)
        & (residual > 0.20 + 0.21 * noise)
    )
    supported = allowed & (votes(allowed) >= 5) & (cv2.dilate(original, np.ones((3, 3), "B")) == 0)
    inside = supported & (votes(supported) >= 4)
    if inside.any():
        level = np.rint(mid + gap * np.minimum(strength[inside], 1.0)) - offset
        post[inside] = np.maximum(post[inside], np.uint8(np.clip(level, 0, 255 - offset)))
    return post


def _recover_tile(raw, selected, refs, sigma, offset, pair, floor, check):
    """Two independent continuous-tone corrections. Neither uses the other's output."""
    c, mid, bright = refs
    gap = bright - mid
    src = raw.astype(np.float32)
    base = selected.astype(np.float32) + offset
    fine = cv2.GaussianBlur(src, (0, 0), 1.0)
    broad = cv2.GaussianBlur(src, (0, 0), 2.5)
    gate = np.clip(
        (mid - fine - max(0.60 * sigma, 0.13 * (mid - c))) / max(1.0, 0.24 * (mid - c)), 0.0, 1.0
    )
    depth = np.maximum(broad - fine - 0.22 * sigma, 0.0)
    dark = np.maximum(fine - 1.25 * depth, floor)
    dark = np.minimum(base, base * (1.0 - gate) + gate * dark)
    # Reject an isolated raw speck even if the smoothed valley crosses the boundary.
    support = cv2.boxFilter(
        np.uint8(src < mid - max(0.6 * sigma, 0.13 * (mid - c))), -1, (3, 3), normalize=False
    )
    unsupported = (support < 3) | (selected >= pair[1])
    dark[unsupported] = base[unsupported]
    # A narrow dark inclusion loses its outer pixels to averaging. Only
    # strengthen an observed depression with a nearby core, sufficient
    # source support and a resolved dark-to-middle contrast. Broad fields,
    # single specks, the bright phase and already-dark pixels are protected.
    span = mid - c
    if span > 0 and sigma <= 0.33 * span:
        depression = (mid - fine) / span
        local = cv2.dilate(depression, np.ones((5, 5), "B"))
        scale_delta = (broad - fine) / span
        votes = cv2.boxFilter(
            np.uint8(src < mid - max(0.18 * span, 0.7 * sigma)), -1, (3, 3), normalize=False
        )
        supported = (
            (selected >= pair[0])
            & (selected < pair[1])
            & (local >= 0.37)
            & (depression >= max(0.25, 0.8 * sigma / span))
            & (votes >= 4)
            & (scale_delta > 0.045)
        )
        extra_depth = np.minimum(0.24 * span, 2.2 * depth)
        np.minimum(dark, np.maximum(floor, fine - extra_depth), out=dark, where=supported)
        del local, depression, scale_delta, votes, supported, extra_depth
    del fine, broad, gate, depth, support

    smooth = cv2.GaussianBlur(src, (0, 0), 0.68)
    best = np.zeros_like(base)
    extra = np.zeros_like(base) if gap >= 3.5 * sigma else None
    h, w = raw.shape
    for tx, ty in ((1, 0), (0, 1), (1, 1), (1, -1)):
        check()
        radius = 4 if tx * ty == 0 else 3
        kernel = np.zeros((2 * radius + 1,) * 2, np.float32)
        for j in range(-radius, radius + 1):
            kernel[radius + ty * j, radius + tx * j] = 1.0 / (2 * radius + 1)
        axis = cv2.filter2D(smooth, -1, kernel)
        padded = cv2.copyMakeBorder(axis, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)

        def flank(distance):
            i, j = 4 + tx * distance, 4 - ty * distance
            return padded[i : i + h, j : j + w]

        # Both sides must be dimmer. A single bright step is not a thin filament.
        ridge = axis - np.maximum(flank(radius), flank(-radius))
        slope = axis - np.maximum(flank(2), flank(-2))
        weight = np.clip((ridge - max(0.21 * gap, 0.72 * sigma)) / (0.16 * gap), 0.0, 1.0)
        weight *= np.clip((axis - mid - 0.19 * gap) / (0.2 * gap), 0.0, 1.0)
        weight *= np.clip((slope - 0.04 * gap) / (0.12 * gap), 0.0, 1.0)
        lift = np.clip(axis + 0.7 * ridge - base, 0.0, 0.50 * gap)
        np.maximum(best, lift * weight, out=best)
        if extra is not None:
            ok, ramp, tip = _filament_evidence(axis, tx, ty, radius, mid, gap, sigma)
            candidate = np.clip(tip - base, 0, 0.5 * gap) * ramp
            candidate[~ok] = 0
            np.maximum(extra, candidate, out=extra)
    light = base + best * np.clip((smooth - mid - 0.07 * gap) / (0.18 * gap), 0.0, 1.0)
    target = np.where((light > base) & (selected >= pair[0]), light, dark)
    if extra is not None:
        # Leave known broad edges, dark cores and single-pixel responses alone.
        near = cv2.dilate(np.uint8(selected >= pair[1]), np.ones((5, 5), "B"))
        extra *= np.clip((smooth - mid - 0.06 * gap) / (0.16 * gap), 0, 1)
        extra[(near != 0) | (selected < pair[0]) | (smooth < mid + 0.09 * gap)] = 0
        count = cv2.boxFilter(
            np.uint8(extra > 0), cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        np.maximum(target, base + extra, out=target, where=(extra > 0) & (count >= 3))
    del smooth, best, extra
    oblique = _curved_ridges(raw, selected, refs, sigma, offset, pair, check)
    if oblique is not None:
        np.maximum(target, base + oblique, out=target, where=oblique > 0)
    post = np.clip(np.rint(target) - offset, 0, 255 - offset).astype(np.uint8)
    return _support_bright_tips(raw, selected, post, refs, sigma, offset, pair, check)


def _restore_blurred(raw, selected, refs, sigma, offset, pair, check, *, ridge_only=False):
    # Bound temporary float arrays. The halo covers Gaussian and directional supports.
    # Oblique probes reach 9 px plus smoothing. In a held view
    # the coarse Hessian and two spatial votes require up to 24 px.
    # Keep spare context at seams.
    side, halo = 768, 32 if ridge_only else 20
    h, w = raw.shape
    result = np.empty_like(selected)
    floor = int(selected.min()) + offset
    for y in range(0, h, side):
        for x in range(0, w, side):
            check()
            y0, x0 = max(y - halo, 0), max(x - halo, 0)
            tile = np.s_[y0 : y + side + halo, x0 : x + side + halo]
            if ridge_only:
                lift = _curved_ridges(
                    raw[tile], selected[tile], refs, sigma, offset, pair, check, extended=True
                )
                recovered = selected[tile]
                if lift is not None:
                    recovered = np.uint8(np.rint(np.clip(recovered + lift, 0, 255)))
                else:
                    recovered = recovered.copy()
                recovered = _support_bright_tips(
                    raw[tile], selected[tile], recovered, refs, sigma, offset, pair, check
                )
            else:
                recovered = _recover_tile(
                    raw[tile], selected[tile], refs, sigma, offset, pair, floor, check
                )
            result[y : y + side, x : x + side] = recovered[y - y0 : y - y0 + side, x - x0 : x - x0 + side]
    return result


def _auto_fractions(image, pair):
    """C candidate, SiC and Si before manual edits and masks, on the fixed ROI."""
    lo, hi = pair
    dark = np.count_nonzero(image < lo)
    light = np.count_nonzero(image >= hi)
    return [100.0 * count / image.size for count in (dark, image.size - dark - light, light)]


def restore_review_ridges(raw, z, pair, info, options, check):
    """For a held image require peaks, a blurred edge and a supported ridge or tip.

    No dark anchor is assumed. Keep the pre-recovery pair unchanged and never
    promote a review-only result. Optional boundary refinements in the UI still
    run on the unmodified denoised image if enabled.
    """
    if (
        not options.restore_details
        or options.dark_rise
        or options.isolated
        or options.second
        or not info["peak"]
        or info["ratio"] > 0.45
        or not pair[0] < info["mid"] < pair[1] <= info["high"]
    ):
        return z
    refs = (0, info["mid"], info["high"])
    width, count = _edge_width(raw, z, pair, refs, check, record=info)
    info.update(width=width, width_samples=count)
    if width is None or width < BLUR_WIDTH_PX:
        return z
    restored = _restore_blurred(raw, z, refs, info["sigma"], 0, pair, check, ridge_only=True)
    added = int(np.count_nonzero((restored >= pair[1]) & (z < pair[1])))
    if not added:
        return z
    info["ridge_pixels"] = added
    info["recovery"] = dict(
        applied=True,
        reason="미세 Si 복원 · 선택 보류",
        ridge_only=True,
        base=pair,
        bounds=pair,
        width=width,
        samples=count,
        limit=BLUR_WIDTH_PX,
        changed=added,
        notes="선택 보류 · 참고용",
        before=_auto_fractions(z, pair),
        after=_auto_fractions(restored, pair),
    )
    return restored


def _guard_wide_middle(pair, refs, offset, width, options):
    """Limit bilateral loss of thin phases before restoration. Never supersede manual corrections."""
    if (
        width <= 3.1
        or not options.restore_details
        or options.dark_rise
        or options.isolated
        or options.second
    ):
        return pair
    c, mid, bright = refs
    lo, hi = pair
    if not c < lo + offset <= mid < hi + offset <= bright:
        return pair
    # Require simultaneous displacement on both sides. Stay on the original side of each midpoint.
    if (lo + offset - c) >= 0.38 * (mid - c) or (hi + offset - mid) <= 0.62 * (bright - mid):
        return pair
    left = round(c + 0.45 * (mid - c)) - offset
    right = round(mid + 0.55 * (bright - mid)) - offset
    if lo <= left < right <= hi and left + offset <= mid < right + offset:
        return int(left), int(right)
    return pair


def _check_intermediate_spread(raw, selected, pair, refs, offset, width, options, proof, sigma):
    """Cross-check two outward cuts when medium-width transitions have ample contrast."""
    if (
        not proof
        or width is None
        or not 2.25 <= width < BLUR_WIDTH_PX
        or not options.restore_details
        or options.dark_rise
        or options.isolated
        or options.second
    ):
        return pair
    lo, hi = pair
    c, mid, bright = refs
    gap = bright - mid
    if (
        proof["gain"] < 0.025
        or proof["support"] < 500
        or proof["bias"] < 0.14
        or gap < 1.5 * (mid - c)
        or gap < 5 * sigma
        or lo + offset - c >= 0.36 * (mid - c)
        or hi + offset - mid <= 0.55 * gap
    ):
        return pair
    # Validate each displaced band against raw, lightly smoothed intensities.
    # A band without supporting pixels keeps its old cut.
    pilot = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 0.9)

    def supported(a, b, bound, rising):
        if b <= a or a < 0 or b > 255:
            return False
        band = cv2.inRange(selected, int(a), int(b - 1))
        n = cv2.countNonZero(band)
        if n < max(80, 0.001 * selected.size):
            return False
        vote = cv2.compare(pilot, float(bound), cv2.CMP_GE if rising else cv2.CMP_LE)
        return 0.60 * n <= cv2.countNonZero(cv2.bitwise_and(band, vote))

    left = int(round(c + 0.43 * (mid - c))) - offset
    right = max(int(round(mid + 0.50 * gap)) - offset, proof["target"])
    low = left if supported(lo, left, 0.5 * (c + mid), False) else lo
    high = right if supported(right, hi, 0.5 * (mid + bright), True) else hi
    if c < low + offset <= mid < high + offset <= bright:
        return int(low), int(high)
    return pair


def _limit_blur_spread(pair, refs, offset, sigma, options):
    """Limit outward drift of the two automatic cuts on optically blurred fields.

    The guard band grows with noise variance relative to the SiC–Si gap.
    Keep 1–5% of each interval as a margin outside the midpoint.
    The cuts may remain unchanged. No target area fraction enters this rule.
    """
    if not options.restore_details or options.dark_rise or options.isolated or options.second:
        return pair
    lo, hi = pair
    c, mid, bright = refs
    if not c < lo + offset <= mid < hi + offset <= bright:
        return pair
    noise_ratio = sigma / (bright - mid)
    margin = min(0.05, max(0.01, 0.5 * noise_ratio**2))
    left = max(lo, round(c + (0.5 - margin) * (mid - c)) - offset)
    right = min(hi, round(mid + (0.5 + margin) * (bright - mid)) - offset)
    if left + offset <= mid < right + offset:
        return int(left), int(right)
    return pair


def _supported_shift(raw, selected, split, current, target):
    """Check the direction of displacement at two independent smoothing radii."""
    base = cv2.countNonZero(cv2.compare(selected, current, cv2.CMP_GE))
    move = cv2.countNonZero(cv2.compare(selected, target, cv2.CMP_GE)) - base
    if abs(move) < 0.015 * selected.size:
        return False
    data = raw.astype("f")
    # A proposed two-thirds step must be supported by the finer profile.
    # The broader profile may lose thin bright paths, but must support at least half that step.
    for radius, fraction in ((0.9, 2 / 3), (1.35, 1 / 3)):
        n = cv2.countNonZero(cv2.compare(cv2.GaussianBlur(data, (0, 0), radius), float(split), cv2.CMP_GE))
        if (n - base) / move < fraction:
            return False
    return True


def _profile_cut(raw, selected, current, target, levels):
    """Estimate a cut from unfiltered values in the disputed band on two spatial halves."""
    # Fit raw brightness against the filtered level for disputed pixels only.
    # Two checkerboard halves must locate the same transition. No area target.
    mid, bright = levels
    left, right = sorted((int(current), int(target)))
    if right - left < 5:
        return None
    y, x = np.nonzero(cv2.inRange(selected, left, right - 1))
    if len(y) < max(512, 0.008 * selected.size):
        return None
    half = ((x // 48 + y // 48) & 1).astype(bool)
    zs = selected[y, x].astype(np.float64)
    gray = raw[y, x].astype(np.float64)
    center = 0.5 * (mid + bright)
    roots = []
    for keep in (half, ~half):
        if np.count_nonzero(keep) < 0.25 * len(x):
            return None
        a = zs[keep]
        m = a.mean()
        v = gray[keep]
        b = v.mean()
        a -= m
        variance = np.mean(a * a)
        if variance < 0.03 * (right - left) ** 2:
            return None
        slope = np.mean(a * v) / variance
        if not (0.2 < slope < 2.0):
            return None
        roots.append(float(m + (center - b) / slope))
    if abs(roots[0] - roots[1]) > max(1.0, 0.2 * (right - left)):
        return None
    mean = 0.5 * (roots[0] + roots[1])
    if not left - 0.35 * (right - left) <= mean <= right + 0.35 * (right - left):
        return None
    return max(left, min(right, int(np.floor(mean)) + 1))


def _align_bright_cut(pair, refs, offset, width, options, proof, selected, raw, check=None):
    """Only adjust the automatic cut, before any recovery, and keep both raw edge tests."""
    if (
        not proof
        or not options.restore_details
        or width is None
        or options.dark_rise
        or options.isolated
        or options.second
    ):
        return pair
    lo, hi = pair
    mid, high = (v - offset for v in refs[1:])
    gap = high - mid
    target = proof["target"]
    position = (hi - 0.5 - mid) / gap
    if not lo < target or not mid < target <= high:
        return pair
    if min(position, 1 - position) < 0.20 and proof["gain"] > 0.18:
        return lo, target
    if width >= BLUR_WIDTH_PX and abs(target - hi) >= max(2, 0.05 * gap):
        return lo, target
    if proof["gain"] > 0.10:
        # On a sharp field the default is a partial correction.
        left, right = sorted((target, hi))
        fraction = cv2.countNonZero(cv2.inRange(selected, left, right - 1)) / selected.size
        # On a sharp image a half-step can retain the bias of the chosen
        # filter. Trust the two-axis estimate only when a separately fitted
        # profile and pixels actually changing class support the same cut.
        if (
            proof["support"] >= 500
            and proof["bias"] >= 0.2
            and fraction >= 0.02
            and abs(target - 0.5 - (mid + high) / 2) <= 0.05 * gap
        ):
            verified = _profile_cut(raw, selected, hi, target, refs[1:])
            if verified is not None and abs(verified - target) <= 1:
                if confirm_bright_cut(raw, selected, hi, target, refs, check or (lambda: None)) == target:
                    return lo, target
        # Many sharp transitions with a consistent large shift can indicate
        # a very asymmetric separation even before the blur threshold.
        if proof["support"] >= 500 and abs(target - hi) > 0.06 * gap and gap >= 1.5 * (refs[1] - refs[0]):
            verified = _profile_cut(raw, selected, hi, target, refs[1:])
            if verified is not None:
                return lo, verified
            if fraction > 0.025:
                return lo, target
        if fraction > 0.035 or (fraction > 0.02 and abs(position - 0.5) > 0.16 and proof["gain"] > 0.15):
            return lo, round((target + hi) / 2)
    if (
        proof["gain"] >= 0.035
        and proof["support"] >= 500
        and proof["bias"] >= 0.20
        and abs(target - hi) > 0.07 * gap
        and _supported_shift(raw, selected, (refs[1] + refs[2]) / 2, hi, target)
    ):
        return lo, round((hi + 2 * target) / 3)
    return pair


def _check_weak_cut(raw, selected, refs, offset, pair, sigma, options, check):
    """A weak Si/SiC boundary needs matching raw edges and peak evidence.

    Two estimates use unshifted source levels. Only consider movement in
    their common direction. Limit it to a quarter gap, and require that
    raw structure independently supports the resulting change.
    """
    if not options.restore_details or options.dark_rise or options.isolated or options.second:
        return pair
    lo, hi = pair
    _, mid, bright = refs
    gap = bright - mid
    if gap <= 0 or not weak_bright_gap(refs, sigma):
        return pair
    midpoint = int(np.floor((mid + bright) * 0.5)) + 1 - offset
    if midpoint == hi or not max(lo, mid - offset) < midpoint <= bright - offset:
        return pair
    estimate = provisional(raw, sigma, check)
    if not estimate:
        return pair
    pilot, bounds, info = estimate
    guide = bounds[1] - offset
    if (
        not info["peak"]
        or info["edges"] < 128
        or abs(guide - midpoint) > 1
        or (guide - hi) * (midpoint - hi) <= 0
    ):
        return pair

    step = min(abs(midpoint - hi), abs(guide - hi), max(1, int(gap / 4)))
    direction = 1 if guide > hi else -1
    before = cv2.countNonZero(cv2.compare(selected, hi, cv2.CMP_GE))
    supported = cv2.countNonZero(cv2.compare(pilot, int(bounds[1]), cv2.CMP_GE))
    # Check one shorter move when a quantized step would overshoot the independent estimate.
    for move in (step, step - 1):
        if move == 0:
            break
        target = hi + direction * move
        if not max(lo, mid - offset) < target <= bright - offset:
            continue
        after = cv2.countNonZero(cv2.compare(selected, target, cv2.CMP_GE))
        if abs(after - before) > 0.005 * raw.size and 2 * abs(supported - after) < abs(supported - before):
            if gap > 2.5 * sigma:
                # For moderate noise, also require the pixels actually moving
                # between classes to be supported in two parts of the field.
                if confirm_bright_cut(raw, selected, hi, target, refs, check) == hi:
                    continue
            return lo, target
    return pair


def _cross_check_cuts(raw, selected, pair, refs, offset, width, meta, options, check):
    """Use only un-restored pixels. Never move a cut twice in the same pass."""
    sigma = meta["noise_sigma"]
    proof = meta.get("upper_check")
    base = meta["bounds"]
    lo, hi = _check_intermediate_spread(raw, selected, pair, refs, offset, width, options, proof, sigma)
    # A doubtful blur estimate rules out restoration, but the dark interiors
    # can still be tested against raw pixels independently of the Si edges.
    if lo == base[0]:
        lo = dark_cut(raw, selected, lo, refs, offset, sigma, check)
    if hi == base[1] and width is not None and width < BLUR_WIDTH_PX and not weak_bright_gap(refs, sigma):
        hi = supported_bright_cut(raw, selected, hi, refs, offset, proof, sigma, check)
    return lo, hi


def _finish_precision(raw, result, options, check):
    selected, refs, offset, winner, reports = result
    if winner == FALLBACK:
        return result
    check()
    meta = reports[winner]
    base = tuple(int(t) for t in meta["bounds"])
    pair, notes = base, ""
    if options.dark_rise or options.isolated or options.second:
        data = ImageData(selected, 8, 1, 255, selected, "")
        pair, notes = _correct_boundaries(data, None, _grid_histogram(selected), base, options, check)
        check()
        del data
    pair = tuple(int(t) for t in pair)
    info = meta["recovery"] = dict(
        applied=False,
        base=base,
        bounds=pair,
        notes=notes,
        width=None,
        samples=0,
        limit=BLUR_WIDTH_PX,
        changed=0,
    )
    lo, hi = pair
    c, mid, bright = refs
    if not c < lo + offset <= mid < hi + offset <= bright:
        info["reason"] = "경계와 상 기준 불일치"
        return result
    check()
    automatic = options.restore_details and not (options.dark_rise or options.isolated or options.second)
    width, n = _edge_width(raw, selected, pair, refs, check, record=info if automatic else None)
    check()
    info.update(width=width, samples=n)
    guard = _guard_wide_middle(pair, refs, offset, width, options) if width is not None else pair
    if guard != pair:
        pair = guard
        info.update(bounds=pair, notes="강한 흐림 · 중간 상 과대 분류 방지")
    else:
        aligned = _align_bright_cut(
            pair, refs, offset, width, options, meta.get("upper_check"), selected, raw, check
        )
        if aligned == pair and width is not None:
            aligned = _check_weak_cut(
                raw, selected, refs, offset, pair, meta["noise_sigma"], options, check
            )
        if aligned != pair:
            pair = aligned
            info.update(bounds=pair, notes="원본 경계 대조 · Si 경계 보정", aligned=True)
    sigma = meta["noise_sigma"]
    if width is not None and width >= BLUR_WIDTH_PX and options.restore_details:
        limited = _limit_blur_spread(pair, refs, offset, sigma, options)
        if limited != pair:
            pair = limited
            info.update(bounds=pair, notes="흐림 · 명암 차이와 잡음을 반영한 경계 보정")
    if automatic and (width is not None or info.get("uncertain_blur")):
        proposal = _cross_check_cuts(raw, selected, pair, refs, offset, width, meta, options, check)
        if proposal != pair:
            pair = proposal
            name = "C 후보" if pair[0] != base[0] else "Si"
            if pair[0] != base[0] and pair[1] != base[1]:
                name = "두 상"
            info.update(bounds=pair, notes=f"원본 대조 · {name} 경계 보정", aligned=True, adjusted=name)
    if info.get("uncertain_blur"):
        info["reason"] = "위치별 흐림 판정 불일치"
        return result
    if width is None or width < BLUR_WIDTH_PX:
        info["reason"] = "경계 근거 부족" if width is None else "흐림 기준 미만"
        return result
    if not options.restore_details:
        info["reason"] = "흐림 감지 · 미세 복원 꺼짐"
        return result
    lo, hi = pair
    out = _restore_blurred(raw, selected, refs, meta["noise_sigma"], offset, pair, check)
    check()

    changed = int(np.count_nonzero(((selected < lo) != (out < lo)) | ((selected >= hi) != (out >= hi))))
    info.update(
        applied=True,
        reason="미세 C·Si 복원",
        before=_auto_fractions(selected, pair),
        after=_auto_fractions(out, pair),
        changed=changed,
    )
    return out, refs, offset, winner, reports


def _correct_boundaries(data, roi, counts, base_valley_values, options, check=None):
    valley_values = base_valley_values
    correction_notes: list[str] = []
    if base_valley_values is not None:
        working_values = base_valley_values

        if options.dark_rise:
            corrected_dark = refine_dark_threshold_to_rise_onset(
                counts,
                data.max_value,
                working_values,
            )
            if corrected_dark is not None:
                previous_dark = working_values[0]
                working_values = (corrected_dark, working_values[1])
                if corrected_dark != previous_dark:
                    correction_notes.append(f"다크 기울기 보정 {previous_dark}→{corrected_dark}")
                else:
                    correction_notes.append("다크 기울기 보정 이동 없음")

        if options.isolated:
            bright_radius_8bit = options.bright_radius
            corrected = refine_thresholds_by_isolated_pixel_minimization(
                data,
                working_values,
                bright_radius_8bit=bright_radius_8bit,
                roi_rect=roi,
                check=check,
            )
            if corrected is not None:
                previous_bright = working_values[1]
                working_values = corrected
                if corrected[1] != previous_bright:
                    correction_notes.append(f"밝은 고립픽셀 보정 {previous_bright}→{corrected[1]}")
                else:
                    correction_notes.append("밝은 고립픽셀 보정 이동 없음")

        if options.second:
            corrected = refine_thresholds_by_masked_second_boundary(
                data,
                working_values,
                roi_rect=roi,
                use_white_mask=bool(options.white),
                use_gray_mask=bool(options.gray),
                gray_mask_radius=options.gray_radius,
                search_radius_8bit=8,
                check=check,
                gray_pairs=options.gray_pairs,
            )
            if corrected is not None:
                previous_dark, previous_bright = working_values
                working_values = corrected
                moves = []
                if corrected[0] != previous_dark:
                    moves.append(f"어두운 {previous_dark}→{corrected[0]}")
                if corrected[1] != previous_bright:
                    moves.append(f"밝은 {previous_bright}→{corrected[1]}")
                if moves:
                    correction_notes.append("mask 2차경계 " + ", ".join(moves))
                else:
                    correction_notes.append("mask 2차경계 이동 없음")

        valley_values = working_values
    correction_note = (" / " + " / ".join(correction_notes)) if correction_notes else ""

    return valley_values, correction_note
