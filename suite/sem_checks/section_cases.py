"""Analytic regions for quantitative checks, independent of SEM analysis code.

Classes 0,1,2 mean dark region, SiC and bright Si in these geometric tests.
No real SEM phase labels or target fractions are required. Keep seeds and
rendering fixed for repeatability. seal is excluded from development tuning.
"""

from __future__ import annotations

import cv2
import numpy as np


def stats(labels):
    return np.bincount(labels.ravel(), minlength=3) * 100.0 / labels.size


def diff(measured, truth):
    return [
        100.0 * np.mean(measured != truth),
        *list(stats(measured) - stats(truth)),
        *(100.0 * np.mean((measured == k) != (truth == k)) for k in (0, 2)),
    ]


params = [
    # nominal C, SiC, Si, noise, blur, slope X,Y (gain), additive slope Y
    (18, 96, 175, 10, 0.6, 0, 0, 0),
    (22, 82, 155, 14, 0.65, 0, 0, 0),
    (7, 40, 90, 10, 2.0, 0, 0, 0),
    (19, 122, 175, 12, 2.3, 0, 0, 0),
    (111, 140, 149, 8, 0.65, 0, 0, 0),
    (108, 140, 148, 7, 0.82, 0.11, -0.22, 0),
    (94, 130, 146, 11, 1.15, -0.11, 0.24, 0),
    (0, 8, 36, 4, 0.7, 0, 0, 0),
    (40, 48, 76, 4, 0.7, 0, 0, 0),
    (0, 20, 74, 8, 0.7, 0, -0.7, -4),
    (32, 120, 190, 9, 0.7, 0.31, 0.09, 0),
    (28, 103, 182, 10, 0.9, 0, 0, 65),
    (34, 114, 252, 7, 0.9, 0, 0, 0),
    (37, 182, 242, 10, 0.9, -0.11, 0.09, 0),
    (14, 60, 157, 14, 0.85, 0, 0, 0),
    (0, 70, 123, 15, 1.4, 0.25, 0.17, 0),
    (100, 136, 142, 8, 0.55, 0, 0, 0),
    (15, 104, 163, 13, 1.4, 0, 0.21, -12),
]


def sample(case, site, seed=2253, shape=(384, 512), novel=False):
    # Aspect ratio and feature widths defined on the output grid. No target fraction values in analyzer.
    low, mid, high, sd, blur, sx, sy, dy = params[case]
    rng = np.random.default_rng(seed + site * 7)
    h, w = shape
    if novel:
        offset = rng.uniform(-min(2, low), min(3, 254 - high))
        low, mid, high = low + offset, mid + offset, high + offset
        sd *= rng.uniform(0.8, 1.16)
        blur *= rng.uniform(0.85, 1.14)
        sy *= rng.uniform(0.75, 1.15)
        sx *= rng.uniform(0.80, 1.10)
        if site % 2:
            sy, sx = sx, sy
    b = rng.normal(size=shape).astype("f")
    fine = site % 4 in (1, 2)
    sigma = (3.1 if fine else 9.5) * rng.uniform(0.75, 1.25)
    c = cv2.GaussianBlur(b, (0, 0), sigma)
    level = np.percentile(c, rng.uniform(48, 84))
    if site % 4 in (2, 3):
        # Discrete polygon grains in a matrix and narrow, curved channels.
        gt = np.full(shape, 2, np.uint8)
        r = 18 if fine else 25
        for _ in range(round(h * w / (r * r) * 0.45)):
            y, x = rng.integers(0, (h, w))
            ang = rng.uniform(0, np.pi) + np.arange(7) * np.pi * 2 / 7
            radii = r * rng.uniform(0.50, 1.38, 7)
            cv2.fillConvexPoly(
                gt, np.int32(np.column_stack((x + np.cos(ang) * radii, y + np.sin(ang) * radii))), 1
            )
        gt[(c < level) & (gt == 2) & (c < np.percentile(c, 17))] = 1
    else:
        gt = (c > level).astype("B") + 1
    channel = np.zeros(shape, "B")
    if site % 4 == 2:
        for _ in range(max(5, h * w // 7500)):
            y, x = rng.integers(0, (h, w))
            cv2.line(
                channel,
                (x, y),
                (x + rng.integers(-40, 40), y + rng.integers(-40, 40)),
                1,
                int(rng.choice([1, 2, 3])),
            )
        channel[(gt != 1) | (cv2.dilate(gt, np.ones((5, 5), "B")) != 1)] = 0
        gt[channel > 0] = 2
    # Each morphology occurs with different C coverages across seed blocks.
    category = (site + site // 4 + seed) % 4
    if category:
        for _ in range(max(1, round(h * w * [0, 0.000026, 0.00014, 0.00017][category]))):
            y, x = rng.integers(0, (h, w))
            rad = rng.integers(2, (0, 6, 10, 19)[category])
            cv2.ellipse(
                gt,
                (int(x), int(y)),
                (int(rad), max(1, int(rad * rng.uniform(0.45, 1.4)))),
                int(rng.integers(0, 180)),
                0,
                360,
                0,
                -1,
            )
    channel[gt != 2] = 0
    x = (np.arange(w, dtype="f")[None, :] + 0.5) / w - 0.5
    y = (np.arange(h, dtype="f")[:, None] + 0.5) / h - 0.5
    clean = np.array([low, mid, high], "f")[gt]
    if novel:
        v = cv2.GaussianBlur(rng.normal(0, 1, shape).astype("f"), (0, 0), 10)
        clean += v * (min(2, 0.05 * (high - mid)) / v.std())
    z = cv2.GaussianBlur(clean, (0, 0), blur)
    z = z * (1 + x * sx + y * sy) + y * dy
    z += rng.normal(0, sd, shape).astype("f")
    im = np.clip(np.rint(z), 0, 255).astype("B")
    if novel and site % 2 == 0:
        ok, enc = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        im = cv2.imdecode(enc, 0)
    return gt, im, channel > 0


def score(gt, m, thin):
    areas = list(map(float, diff(m, gt)))
    return dict(
        err=areas[0],
        bias=areas[1:4],
        dark=areas[4],
        si=areas[5],
        dev=max(map(abs, areas[1:4])),
        truth=stats(gt).tolist(),
        recall=[float(np.mean(m[gt == k] == k)) if np.any(gt == k) else None for k in range(3)],
        thin=float(np.mean(m[thin] == 2)) if thin.any() else None,
        thin_n=int(np.sum(thin)),
    )


def suite(label):
    if label.startswith("learn"):
        return 2253, (384, 512), False, range(6)
    if label.startswith("blind"):
        return 7631, (480, 640), True, range(10)
    if label.startswith("edge"):
        return 919, (960, 1280), True, range(4)
    if label.startswith("audit"):
        return 58035, (480, 640), True, range(6)
    if label.startswith("seal"):
        return 529391, (544, 736), True, range(12)
    raise ValueError(label)


def generate(i, seed, shape=(384, 512)):
    h, w = shape
    y, x = np.indices(shape, dtype="f")
    y = y / h - 0.5
    x = x / w - 0.5
    rng = np.random.default_rng(96501 + seed)
    s = rng.normal(size=shape).astype("f")
    texture = cv2.GaussianBlur(s, (0, 0), 6)
    texture /= texture.std()
    noise = rng.normal(0, 5 + 3 * seed, size=shape)
    if i in ("flat", "noise", "ramp", "bands", "vignette", "clipped", "ring", "black", "white", "coil"):
        gray = {
            "flat": 113,
            "noise": 122,
            "ramp": 135 + 60 * y - 24 * x,
            "bands": 85 + 68 * (x > 0) + 34 * (y < 0),
            "vignette": 144 - 95 * (x * x + y * y),
            "clipped": 241 + 48 * y,
            "ring": 104 + 18 * np.cos(24 * (x * x + y * y)),
            "black": 0,
            "white": 255,
            "coil": 109 + 16 * np.cos(x * 42),
        }[i]
        gray = gray + (np.zeros(shape) if i in ("flat", "black", "white") else noise)
        return np.clip(np.rint(gray), 0, 255).astype("B"), None
    gt = 1 + (texture > 0.70).astype("B")
    color = (25, 100, 176)
    blur = 0.90
    bg = 1
    if i.startswith("low"):
        color = (106, 140, 150)
        noise *= 0.85
    if "radial" in i:
        bg = 1.08 - 0.36 * (x * x + y * y)
    if "edge" in i:
        bg = 1.05 - 0.35 * np.maximum(0, (y - 0.1) * 2.5)
    if "tilt" in i:
        bg = 1.06 + x * 0.35 - y * 0.12
    if "bright" in i:
        color = (66, 165, 249)
        bg = 1.0 - 0.09 * y
    if "sat" in i:
        color = (66, 165, 265)
    if "change" in i:
        # Real change in composition, no shading whatsoever.
        gt = 1 + (texture > 0.7 + 1.5 * y - 0.55 * x).astype("B")
    if "rare" in i:
        gt = 1 + (texture > 2.22).astype("B")
    if "rich" in i:
        gt = 1 + (texture < 1.10).astype("B")
    if "trace" in i or "dark" in i:
        n = 2 if "trace" in i else 45
        for _ in range(n):
            yy, xx = rng.integers(0, (h, w))
            cv2.circle(gt, (int(xx), int(yy)), int(rng.integers(3, 11)), 0, -1)
    if "thin" in i:
        blur = 1.8
    a = cv2.GaussianBlur(np.array(color, "f")[gt], (0, 0), blur) * bg + noise
    return np.clip(np.rint(a), 0, 255).astype("B"), gt


SCENES = (
    "flat noise ramp bands vignette clipped ring black white coil standard change change_dark low_change low_change_dark "
    "radial radial_dark low_radial low_radial_trace edge edge_dark low_edge low_edge_dark tilt tilt_dark low_tilt low_tilt_trace "
    "bright bright_dark sat sat_dark rare rare_dark rich rich_dark trace thin_trace thin_dark low_thin_dark"
).split()


def dual(i, case, shape=(480, 640), seed=61554):
    # Identical material under fixed high and two low exposures; strength varies, fraction not specified.
    gt, _, thin = sample(8, i, seed, shape, True)
    rng = np.random.default_rng(seed + 31 * i + 797 * case)
    if case % 2:
        gt[gt == 0] = 1
    if case % 3 == 0:
        p = cv2.GaussianBlur(rng.normal(size=shape).astype("f"), (0, 0), 4)
        gt[gt != 0] = 1 + (p[gt != 0] > np.median(p)).astype("B")
        thin[:] = False
    y, x = np.indices(shape, dtype="f")
    y /= shape[0]
    x /= shape[1]
    gt0 = np.array([0.025, 0.245, 1.0], dtype="f")[gt]
    blur = rng.uniform(0.65, 1.45)
    soft = cv2.GaussianBlur(gt0, (0, 0), blur)
    images = []
    for j in (0, 1):
        dx = rng.uniform(-0.12, 0.12)
        dy = rng.uniform(-0.25, 0.25)
        if case in (0, 4):
            dy = dx = 0
        gain = 1 + dx * (x - 0.5) + dy * (y - 0.5)
        high = rng.uniform(18, 44)
        sd = rng.uniform(0.08, 0.15) * high
        gray = soft * gain * high + rng.normal(0, sd, shape)
        z = np.clip(np.rint(gray), 0, 255).astype("B")
        if j or i % 3 == 2:
            z = cv2.imdecode(cv2.imencode(".jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
        images.append(z)
    return gt, thin, images


def island(k):
    # Independent imaging model: bright liquid pockets and bridges of unequal widths.
    # No raw photos and no ground truth from the estimator.
    rng = np.random.default_rng(221204306 + k)
    shape = (368, 494) if k % 5 else (326, 447)
    y, x = np.indices(shape)
    gt = np.ones(shape, np.uint8)
    morph = (k // 4) % 4
    noise = rng.normal(0, 1, shape).astype("f")
    grain = cv2.GaussianBlur(noise, (0, 0), rng.uniform(3.7, 9))
    if morph in (1, 3):
        mask = np.zeros(shape, "B")
        for _ in range(rng.integers(21, 48)):
            h, w = shape
            start = rng.integers(0, (w, h))
            length = rng.uniform(40, 153)
            angle = rng.uniform(0, 2 * np.pi)
            u = np.linspace(0, length, 38)
            v = np.sin(u / 17) * rng.uniform(7, 21)
            rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            points = np.column_stack((u, v)) @ rot + start
            cv2.polylines(mask, [np.int32(points)], False, 1, int(rng.choice([1, 2, 3, 5, 6])))
        gt[mask != 0] = 2
    if morph in (0, 2):
        p = rng.uniform(54, 78) if morph == 0 else rng.uniform(80, 91)
    else:
        p = rng.uniform(78, 94) if morph == 1 else rng.uniform(89, 96)
    gt[grain > np.percentile(grain, p)] = 2
    c = (k // 16 + k % 4) % 5
    if c:
        for _ in range((0, 5, 20, 28, 62)[c]):
            oy, ox = rng.integers(0, shape)
            r = rng.uniform(1.8, 13) if c >= 2 else rng.uniform(1.5, 6)
            phi = rng.uniform(0, np.pi) + np.arange(6) * (np.pi / 3)
            rr = r * rng.uniform(0.43, 1.57, 6)
            cv2.fillPoly(gt, [np.int32(np.column_stack((ox + rr * np.cos(phi), oy + rr * np.sin(phi))))], 0)
    mode = k % 4
    base = rng.uniform(4, 29)
    if mode == 0:
        levels = (base, base + rng.uniform(42, 72), rng.uniform(186, 250))
        blur = rng.uniform(0.65, 1.37)
        sig = rng.uniform(7, 16)
    elif mode == 1:
        levels = (base, base + rng.uniform(52, 86), rng.uniform(158, 207))
        blur = rng.uniform(0.8, 1.85)
        sig = rng.uniform(7, 14)
    elif mode == 2:
        mid = rng.uniform(120, 143)
        levels = (base + 36, mid, mid + rng.uniform(14, 32))
        blur = rng.uniform(0.6, 1.18)
        sig = rng.uniform(5, 10)
    else:
        levels = (base, base + rng.uniform(52, 62), rng.uniform(174, 248))
        blur = rng.uniform(0.5, 1.28)
        sig = rng.uniform(5, 17)
    z = cv2.GaussianBlur(np.array(levels, "f")[gt], (0, 0), blur)
    coarse = cv2.GaussianBlur(rng.normal(0, 1, shape).astype("f"), (0, 0), 6.5)
    z += coarse * (rng.uniform(0.1, 1.7) / coarse.std())
    if (k // 8) % 2 == 1:
        z *= np.float32(
            1
            + (x / shape[1] - 0.5) * rng.uniform(-0.18, 0.16)
            + (y / shape[0] - 0.5) * rng.uniform(-0.11, 0.13)
        )
    z += rng.normal(0, sig, shape).astype("f")
    a = np.uint8(np.clip(np.rint(z), 0, 255))
    if k % 3 == 0:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    if k % 7 == 0:
        a, gt = a.T.copy(), gt.T.copy()
    return gt, a, (*levels, blur, sig)


def regular_cases(label):
    seed, shape, novel, sites = suite(label)
    return [(label, i, j) for i in range(len(params)) for j in sites]
