"""Check the finished automatic classification without changing any pixel.

The two-scale read was used for the R9 photo comparison. The version frozen
in tests/comparison.py stays independent of this implementation. This module
only generates review status. It is not an independent chemical calibration.
"""

from __future__ import annotations

import cv2
import numpy as np

# Comparisons are on integer counts before rounding for display.
SI_LIMIT_PER_MILLE = 11
C_RELATIVE_PERCENT = 25
C_OVERLAP_PERCENT = 75
LARGE_SI_PER_MILLE = 15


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


def read_source(raw, check):
    source = raw.astype(np.float32)
    check()
    fine = cv2.GaussianBlur(source, (0, 0), 1.15)
    m1, b1, c1 = centers(fine)
    check()
    broad = cv2.GaussianBlur(source, (0, 0), 1.85)
    m2, b2, c2 = centers(broad)
    check()
    lower = 0.5 * (c1 + c2)
    upper = 0.25 * (m1 + m2 + b1 + b2)
    if not (0 <= lower < upper <= 255 and m1 < b1 and m2 < b2):
        return
    return fine < lower, int(np.count_nonzero(fine >= upper))


def compare_counts(size, measured, reference, intersection):
    """C disagreement is asymmetric with a separate no-denominator state."""
    measured = tuple(map(int, measured))
    reference = tuple(map(int, reference))
    c, _, _ = measured
    alt, _, _ = reference
    intersection = int(intersection)
    if (
        size <= 0
        or sum(measured) != size
        or sum(reference) != size
        or min(*measured, *reference) < 0
        or not max(0, c + alt - size) <= intersection <= min(c, alt)
    ):
        raise ValueError("C 대조 픽셀 수와 전체 영역을 확인하세요.")
    rel = 100.0 * abs(c - alt) / alt if alt else None
    dice = 2.0 * intersection / (c + alt) if c + alt else None
    delta = max(abs(x - y) for x, y in zip(measured[1:], reference[1:]))
    close = 1000 * delta < SI_LIMIT_PER_MILLE * size
    warning = ""
    if not c and not alt:
        warning = "양쪽 C 미검출 · 부재 확인 불가"
    elif not c:
        warning = "분석기만 C 미검출"
    elif not alt:
        warning = "원본 대조에서만 C 미검출"
    elif 100 * abs(c - alt) >= C_RELATIVE_PERCENT * alt:
        warning = f"C 상대 차이 {rel:,.2f}%"
    elif 200 * intersection < C_OVERLAP_PERCENT * (c + alt):
        warning = f"C 위치 일치 {100*dice:.2f}%"
    elif 1000 * abs(c - alt) >= SI_LIMIT_PER_MILLE * size:
        warning = f"C 절대 차이 {100*abs(c-alt)/size:.3f}%p"
    elif 1000 * delta >= LARGE_SI_PER_MILLE * size:
        warning = f"Si·SiC 최대 차이 {100*delta/size:.3f}%p"
    return dict(
        reference=reference,
        measured=measured,
        size=size,
        intersection=intersection,
        relative=rel,
        dice=dice,
        si_delta=100.0 * delta / size,
        close=close,
        warning=warning,
    )


def unresolved_spots(raw, z, pair, measured, check):
    """Look for a population of unclassified dark centers inside SiC.

    Compare a 3x3 center with its 7x7 surround. Positive extrema of the same
    statistic serve as a local noise control. This is a warning only. It
    neither assigns a size to each spot nor changes any class or threshold.
    """
    if not measured or min(raw.shape) < 96 or pair[0] >= pair[1]:
        return
    check()
    lo, hi = pair
    interior = cv2.inRange(z, int(lo), int(hi) - 1)
    interior = cv2.erode(
        interior, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    area = cv2.countNonZero(interior)
    if area < 4096:
        return
    # The weighted integer sums are 360 times (surround mean - center mean).
    inner = cv2.boxFilter(raw, cv2.CV_16S, (3, 3), normalize=False)
    outer = cv2.boxFilter(raw, cv2.CV_16S, (7, 7), normalize=False)
    contrast = cv2.addWeighted(outer, 9.0, inner, -49.0, 0.0, dtype=cv2.CV_32F)
    del inner, outer
    live = interior != 0
    sample = contrast[live]
    np.abs(sample, out=sample)
    sigma = max(float(np.median(sample, overwrite_input=True)) / 0.67449, 360.0)
    del sample
    check()
    radius = np.ones((5, 5), np.uint8)

    def peaks(sign):
        local = cv2.dilate(contrast, radius) if sign == 1 else cv2.erode(contrast, radius)
        select = (contrast >= 3.5 * sigma) if sign == 1 else (contrast <= -3.5 * sigma)
        select &= live & (local == contrast)
        del local
        # Reject tied clusters and impulses with no neighboring evidence.
        select[1:, :] &= ~select[:-1, :]
        select[:, 1:] &= ~select[:, :-1]
        y, x = np.nonzero(select)
        inside = np.zeros(y.size, np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                inside += raw[y + dy, x + dx]
        # 40 times the surrounding mean, recovered from the contrast.
        outer = (40.0 * inside + contrast[y, x]) / 9.0
        support = np.zeros(y.size, np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                support += sign * (outer - 40.0 * raw[y + dy, x + dx]) >= sigma / 9.0
        return y[support >= 4], x[support >= 4]

    y, x = peaks(1)
    n = len(y)
    if n < 36 or 20 * n < measured:
        return
    check()
    opp = len(peaks(-1)[0])
    excess = n - opp
    # Need both a marked dark excess and spatial replication. The ratio
    # tests the risk relative to the detected C, not to total frame area.
    if n < 3 * opp or excess < 6 * np.sqrt(n + opp) or 20 * excess < measured:
        return
    counts = np.bincount(2 * (y >= raw.shape[0] // 2) + (x >= raw.shape[1] // 2), minlength=4)
    if np.count_nonzero(counts >= 0.1 * n) < 2:
        return
    return (n, opp)


def assess(raw, z, pair, check):
    """Only a read-only observer. Filters and thresholds cannot see the outcome."""
    if pair is None or min(raw.shape) < 96:
        return
    observations = read_source(raw, check)
    if observations is None:
        return
    dark, bright = observations
    lo, hi = pair
    source = int(np.count_nonzero(dark))
    selected = z < lo
    overlap = int(np.count_nonzero(selected & dark))
    measured = int(np.count_nonzero(selected))
    si = int(np.count_nonzero(z >= hi))
    result = compare_counts(
        z.size,
        (measured, z.size - measured - si, si),
        (source, z.size - source - bright, bright),
        overlap,
    )
    result["bounds"] = tuple(map(int, pair))
    if not result["warning"]:
        counts = unresolved_spots(raw, z, pair, measured, check)
        if counts is not None:
            result["unresolved"] = counts
            result["warning"] = "SiC 내부 미세 암부 누락 가능성"
    return result


def describe(record):
    if not record:
        return ""
    rel, score = record["relative"], record["dice"]
    count = record["measured"][0]
    source = record["reference"][0]
    value = 100.0 * count / record["size"]
    reference = 100.0 * source / record["size"]
    carbon = (
        f"자동 경계 C {value:.4f}% ({count:,}픽셀) · 대조 {reference:.4f}% ({source:,}픽셀)"
        f" · 절대 차이 {abs(value-reference):.4f}%p · "
    )
    carbon += f"C 상대 차이 {rel:,.2f}%" if rel is not None else "대조 C 미검출 · 상대 차이 계산 불가"
    if score is not None:
        carbon += f" · 위치 일치 {100*score:.1f}%"
    if counts := record.get("unresolved"):
        carbon += f" · SiC 내부 미세 암부 {counts[0]:,}곳 / 밝은 점 {counts[1]:,}곳 (누락 가능성)"
    return f"원본 대조 · {carbon} · Si·SiC 최대 차이 {record['si_delta']:.4f}%p"


def local_status(meta):
    """Reviewable is distinct from both auto-complete and non-approvable."""
    signal = meta.get("provisional")
    audit = meta.get("audit")
    if not signal or not audit or not audit["close"] or signal.get("minority"):
        return "hold"
    if audit["measured"][0] == 0 and audit["reference"][0] > 0:
        return "hold"
    if (
        audit["warning"]
        or meta.get("edge_contact")
        or meta.get("peak_warning")
        or meta.get("balance", {}).get("applied")
        or signal.get("uncertain_blur")
        or signal.get("ridge_pixels")
        or not signal["peak"]
        or signal["dark"] is None
        or signal.get("sparse_peak")
        or signal.get("faint")
        or signal.get("edges", 0) < 128
    ):
        return "review"
    return "ok"
