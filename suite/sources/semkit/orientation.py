"""Directional denoising of resolved but noisy SiC/Si bands in provisional results.

The lower band remains untouched. The noise estimate, peak locations and
cut are measured before rendering. This operation never confirms a phase
or promotes a held result into the default statistics.
"""

from __future__ import annotations

import cv2
import numpy as np

# At float32 precision the kernel radii are 6, 1, 10 and 6 respectively.
# A full halo keeps internal block edges away from all returned pixels.
_HALO = 24
_BLOCK = 512
_SCALE = 1.55


def _directional_level(raw, gap, check):
    """Smooth along a contour and sharpen across it, in proportion to coherence."""
    a = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), _SCALE)
    dx = cv2.Sobel(a, -1, 1, 0, scale=0.125)
    dy = cv2.Sobel(a, -1, 0, 1, scale=0.125)
    # Structure tensor. The trace regularizer suppresses flat-region noise.
    xx = cv2.GaussianBlur(dx * dx, (0, 0), 2.5)
    xy = cv2.GaussianBlur(dx * dy, (0, 0), 2.5)
    yy = cv2.GaussianBlur(dy * dy, (0, 0), 2.5)
    del dx, dy
    check()
    dxx = cv2.Sobel(a, -1, 2, 0, scale=0.25)
    dxy = cv2.Sobel(a, -1, 1, 1, scale=0.25)
    dyy = cv2.Sobel(a, -1, 0, 2, scale=0.25)
    normal = (xx * dxx + 2 * xy * dxy + yy * dyy) / (xx + yy + 0.005 * gap**2)
    tangent = dxx + dyy - normal
    return a + 1.8 * (tangent - normal)


def _blend(raw, base, mid, high, center, sigma, check):
    gap = high - mid
    local = _directional_level(raw, gap, check)
    # The variance floor accounts for variation within each phase.
    variance = (sigma / (2 * np.sqrt(np.pi) * _SCALE)) ** 2 + (0.15 * gap) ** 2
    odds = (local - center) * (gap / (4 * variance))
    nearby = cv2.GaussianBlur(np.tanh(odds), (0, 0), 1.4)
    estimate = 0.5 * (high + mid) + 0.5 * gap * np.tanh(odds + 0.85 * nearby)
    # Cross-fade only in the supported range, leaving both tails intact.
    half = 0.5 * gap
    lower, upper = mid - half, high + half
    weight = np.clip((base - lower) / half, 0, 1) * np.clip((upper - base) / half, 0, 1)
    proposal = np.clip(0.4 * local + 0.6 * estimate, lower, upper)
    return base + weight * (proposal - base)


def refine_upper(raw, base, fit, sigma, check):
    """Refine a private float buffer in place. Only raw pixels contribute to neighborhood terms."""
    h, w = raw.shape
    for y in range(0, h, _BLOCK):
        for x in range(0, w, _BLOCK):
            check()
            y0, x0 = max(y - _HALO, 0), max(x - _HALO, 0)
            area = np.s_[y0 : y + _BLOCK + _HALO, x0 : x + _BLOCK + _HALO]
            result = _blend(raw[area], base[area], *fit, sigma, check)
            i, j = y - y0, x - x0
            base[y : y + _BLOCK, x : x + _BLOCK] = result[i : i + _BLOCK, j : j + _BLOCK]
