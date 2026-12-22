"""Cross-check small boundary adjustments. Never override a separate warning."""

from __future__ import annotations

import cv2
import numpy as np

from semkit.audit import SI_LIMIT_PER_MILLE, C_RELATIVE_PERCENT


def _supported_interiors(raw, z, refs, offset, bounds):
    """Test both halves of a disjoint 4x4 grid against unsmoothed source data.

    Reject a class if it has no interior, if its median has moved substantially
    from the reference, or if either half of its source samples crosses the cut.
    The two halves are a spatial consistency check, not independent labels.
    """
    h, w = (n // 4 for n in raw.shape)
    a = cv2.resize(raw[: 4 * h, : 4 * w], (w, h), interpolation=cv2.INTER_AREA)
    lo, hi = bounds
    slab = z[: 4 * h, : 4 * w]
    low = cv2.erode(slab, np.ones((4, 4), np.uint8), anchor=(0, 0))[::4, ::4]
    high = cv2.dilate(slab, np.ones((4, 4), np.uint8), anchor=(0, 0))[::4, ::4]
    odd = ((np.arange(h)[:, None] ^ np.arange(w)) & 1).astype(bool)
    c, m, b = refs
    dl, dh = m - c, b - m
    for core, center, gap, left, right in (
        (high < lo, c, dl, -1, lo + offset),
        ((low >= lo) & (high < hi), m, min(dl, dh), lo + offset, hi + offset),
        (low >= hi, b, dh, hi + offset, 256),
    ):
        for selected in (odd, ~odd):
            values = a[core & selected]
            if values.size < 8 or abs(np.median(values) - center) > 0.24 * gap:
                return False
            if np.count_nonzero((values < left) | (values >= right)) > 0.035 * values.size:
                return False
    return True


def corroborated(raw, z, item, refs, offset, histogram):
    """Only soften alignment / low-contrast notices after positive evidence."""
    rec = item["recovery"]
    decision = item.get("decision", {})
    reason = decision.get("reason", "")
    reference = item.get("reference_source", "")
    if not (rec.get("aligned") or reason.startswith("저대비") or reference.startswith("저대비")):
        return False
    if (
        min(raw.shape) < 192
        or rec["applied"]
        or rec.get("uncertain_blur")
        or rec.get("width") is None
        or rec["width"] >= rec["limit"]
        or rec["samples"] < 256
        or reference.startswith("고명도")
        or item.get("peak_warning")
        or item.get("edge_contact")
        or item["balance"].get("applied")
        or item["balance"].get("reason") == "보정 시 명암 범위 초과"
        or (reason and decision.get("moves"))
        or min(item.get("agreement") or (0,)) < 0.975
        or item.get("drift", 1) > 0.09
    ):
        return False
    c, mid, b = refs
    lo, hi = rec["bounds"]
    noise = max(1.0, item["noise_sigma"])
    if min(mid - c, b - mid) < 1.90 * noise:
        return False
    if not (
        0.20 <= (lo + offset - 0.5 - c) / (mid - c) <= 0.76
        and 0.30 <= (hi + offset - 0.5 - mid) / (b - mid) <= 0.67
    ):
        return False
    if not 0 < lo < hi < 256:
        return False
    h = histogram(z).ravel().astype(np.int64)
    counts = np.r_[np.int64(0), np.cumsum(h)]
    # All tests are on integer counts. A single gray-level move tests the
    # local stability of each threshold before relaxing a review notice.
    if (
        100 * max(h[lo - 1 : lo + 1]) >= C_RELATIVE_PERCENT * counts[lo]
        or 1000 * max(h[hi - 1 : hi + 1]) >= SI_LIMIT_PER_MILLE * z.size
    ):
        return False
    old_dark = counts[rec["base"][0]]
    d1, d2 = counts[[lo, hi]] - counts[list(rec["base"])]
    if 1000 * max(abs(d1), abs(d2), abs(d2 - d1)) >= SI_LIMIT_PER_MILLE * z.size:
        return False
    # With a proportionally large dark correction, also require agreement
    # for both one-level perturbations of the bright cut.
    if 100 * abs(d1) >= C_RELATIVE_PERCENT * old_dark:
        audit = item["audit"]
        _, sic, si = np.subtract(audit["measured"], audit["reference"], dtype=np.int64)
        worst = max(abs(si + h[hi - 1]), abs(si - h[hi]), abs(sic - h[hi - 1]), abs(sic + h[hi]))
        if 1000 * worst >= SI_LIMIT_PER_MILLE * z.size:
            return False
    return _supported_interiors(raw, z, refs, offset, (lo, hi))
