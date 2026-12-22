"""Check for reproducible position-dependent displacement of two intensities."""

import cv2
import numpy as np

from semkit.orientation import refine_upper
from semkit.shading import encode_field, refine_profile, shading_model


def _paired_indices(n, count, step):
    """Symmetric subsampling avoids choosing the opposite lattice after a flip."""
    first = (n - count * step + step) // 2
    left = first + step * np.arange(count // 2)
    center = [n // 2] if count % 2 else []
    return np.concatenate((left, np.asarray(center, dtype=int), n - 1 - left[::-1]))


def dark_edge_note(image, dark):
    """Flag an elongated dark component touching a side, without deleting any pixels.

    A short contact is expected for internal particles. Check only a shallow
    strip; the component must track the frame for a substantial length.
    """
    if not dark or min(image.shape) < 64:
        return ""
    sides = []
    for name, side in (("위", image), ("아래", image[::-1]), ("왼쪽", image.T), ("오른쪽", image.T[::-1])):
        # About one twelfth of the edge, supported by several rows of pixels.
        minimum = max(64, (side.shape[1] + 11) // 12)
        band = side[:16] < dark
        if np.count_nonzero(band[:2].any(axis=0)) * 2 < minimum:
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
        for k, (x, y, width, _, area) in enumerate(stats[1:], 1):
            if y != 0 or width < minimum or area < 3 * width:
                continue
            contact = (labels[:2, x : x + width] == k).any(axis=0)
            if np.count_nonzero(contact) * 2 >= width:
                sides.append(name)
                break
    if not sides:
        return ""
    return "·".join(sides) + " 가장자리에 긴 암부가 있습니다. 시편 외곽을 확인하세요."


def spatial_sites(flat, shape, limit, scan=None):
    """Thin a large set of pixels or scan crossings without favoring the scan order.

    Crossing indices point to the left/top endpoint. Fold each coordinate
    toward its nearest side, then use the same ordering under all four
    rotations and reflections. Keep a full symmetry group at the cutoff.
    """
    if len(flat) <= limit:
        return slice(None)
    h, w = shape
    row, col = np.divmod(flat.astype(np.uint32, copy=False), np.uint32(w))
    if scan == 0:
        w -= 1
    elif scan == 1:
        h -= 1
    y = np.minimum(row, h - 1 - row)
    x = np.minimum(col, w - 1 - col)
    if h > w:
        y, x, w = x, y, h
    elif h == w:
        y, x = np.minimum(y, x), np.maximum(y, x)
    # Distinct folded locations map to distinct 32-bit ranks. Multiplicative
    # hashing spreads the sample over the ROI without storing an RNG state.
    order = (y * np.uint32((w + 1) // 2) + x) * np.uint32(2654435769)
    return order <= np.partition(order, limit - 1)[limit - 1]


def field_samples(raw, cell=48, *, modal=False):
    h, w = raw.shape
    ny, nx = min(10, h // cell), min(10, w // cell)
    if min(nx, ny) < 5:
        return
    smooth = cv2.GaussianBlur(raw.astype("f"), (0, 0), 1.4)
    step = max(2, min(h, w) // 500)
    by, bx = h // (ny * step), w // (nx * step)
    rows = _paired_indices(h, by * ny, step)
    cols = _paired_indices(w, bx * nx, step)
    sample = smooth[np.ix_(rows, cols)]
    blocks = sample.reshape(ny, by, nx, bx).transpose(0, 2, 1, 3).reshape(ny * nx, -1)
    if modal:
        # Midpoint of the narrowest 30% interval. Fixed lower quantiles
        # drift into the dark tail when an inclusion fills part of a tile.
        fractions = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.915, 0.985)
    else:
        fractions = (0.23, 0.915, 0.985)
    idx = np.rint(np.array(fractions) * (blocks.shape[1] - 1)).astype("i")
    blocks.partition(idx, axis=1)
    values = blocks[:, idx]
    if modal:
        span = values[:, 3:8] - values[:, :5]
        start = np.argmin(span, axis=1)
        mid = np.take_along_axis(values, start[:, None] + [1, 2], axis=1).mean(1)
        values = np.column_stack((mid, values[:, -2:]))
    y, x = np.indices((ny, nx)).reshape(2, -1)
    X = np.column_stack(
        (
            np.ones(y.size),
            (cols.reshape(nx, bx).mean(axis=1)[x] + 0.5) / w - 0.5,
            (rows.reshape(ny, by).mean(axis=1)[y] + 0.5) / h - 0.5,
        )
    )
    return values, X, (x + y) % 2


def estimate_field(raw, check):
    """Use held-out position errors of both bands, never a target area fraction."""
    check()
    s = field_samples(raw)
    if s is None:
        return
    vals, X, phase = s
    # The upper band can be sparse in regions of finer material. A second
    # estimate must meet the same spatial and holdout tests.
    field = (
        _fit_bands(vals[:, [0, 1]], X, phase, check)
        or _fit_bands(vals[:, [0, 2]], X, phase, check, sparse=True)
        or shading_model(s, check)
        or _dim_field(raw, vals, check)
    )
    if field and field["model"] == "surface" and field["params"][0]:
        refine_profile(raw, field, check)
    # A small ROI may contain only two tiles across an attenuated margin.
    # Try a denser layout only for a large common change, then require
    # separate strip confirmation. No relaxed acceptance on small regions.
    if field is None and min(raw.shape) < 480:
        levels = vals[:, [0, 2]]
        low, high = np.quantile(levels, [0.10, 0.90], axis=0)
        if np.all(high - low > np.maximum(4.0, 0.10 * high)):
            check()
            alternate = shading_model(field_samples(raw, cell=40), check)
            if alternate and alternate["params"][0]:
                refine_profile(raw, alternate, check)
                if alternate.get("refined"):
                    return alternate
    if field is None:
        return _coarse_bands(raw, s, check) or _coarse_bands(raw, s, check, modal=True)
    return field


def _common_drift(samples):
    """Cross-fit one multiplicative slope; independently check the sparse upper band."""
    levels, x, phase = samples
    pair = levels[:, [0, 2]]
    fit = np.linalg.lstsq(x, pair, rcond=None)[0]
    mid, high = fit[0]
    gap = high - mid
    if gap < 5 or mid <= 5 or np.min(np.sum(abs(fit[1:]), axis=0)) < 0.55 * gap:
        return
    slopes = fit[1:] / fit[0]
    main = slopes[:, 0]
    scale = np.linalg.norm(main)
    # A composition change can move just the upper quantile. Require both
    # populations to change at similar relative rates in the same direction.
    if scale < 0.03 or abs(main).sum() > 0.80 or np.linalg.norm(main - slopes[:, 1]) > 0.30 * scale:
        return
    estimated = np.empty_like(pair)
    for k in (0, 1):
        train = phase == k
        coefs = np.linalg.lstsq(x[train], pair[train, 0], rcond=None)[0]
        if coefs[0] <= 0 or np.linalg.norm(coefs[1:] / coefs[0] - main) > 0.16 * scale:
            return
        estimated[~train] = ((x[~train] @ coefs) / coefs[0])[:, None] * fit[0]
    delta, initial = abs(estimated - pair), abs(fit[0] - pair)
    ratio = delta.mean(0) / np.maximum(initial.mean(0), 0.01)
    improved = (delta < initial).mean(0)
    if ratio[0] > 0.30 or ratio[1] > 0.85 or improved[0] < 0.80 or improved[1] < 0.55:
        return
    return main, fit[0], ratio, delta, initial


def _supported_drift(samples):
    """A tile without bright grains may measure the same band twice."""
    direct = _common_drift(samples)
    if direct is not None:
        return direct
    values, x, parity = samples
    # Use within-tile contrast only. Keep broad coverage of both holdout folds.
    relative = (values[:, 2] - values[:, 0]) / np.maximum(values[:, 0], 5.0)
    typical = np.median(relative)
    keep = (relative >= 0.8 * typical) & (relative <= 1.35 * typical)
    if keep.all() or keep.mean() < 0.60:
        return
    for k in (0, 1):
        part = keep & (parity == k)
        if part.sum() < max(6, 0.50 * (parity == k).sum()) or np.ptp(x[part, 1:], axis=0).min() < 0.55:
            return
    fit = _common_drift((values[keep], x[keep], parity[keep]))
    if fit is None or fit[2][1] > 0.55:
        return
    # Excluded areas must support the same drift of the main band.
    main = np.linalg.lstsq(x, values[:, 0], rcond=None)[0]
    if main[0] <= 5 or np.linalg.norm(main[1:] / main[0] - fit[0]) > 0.10 * np.linalg.norm(fit[0]):
        return
    estimate = (x @ main)[~keep]
    if abs(estimate - values[~keep, 0]).mean() >= abs(main[0] - values[~keep, 0]).mean():
        return
    return fit


def _intermediate_drift(raw, samples, check):
    """Check if sparse grains in small tiles have biased a strong common gradient.

    Fitting extra models to unstructured tiles can create spurious corrections.
    First require substantial parallel slopes in the *unfiltered* small tiles.
    On a denser layout than the coarse reference, keep the same independent
    spatial tests as the primary estimate, with an extra upper-band check.
    """
    scale = min(raw.shape)
    if scale < 10 * 48:
        return
    values, x, _ = samples
    levels = np.linalg.lstsq(x, values[:, [0, 2]], rcond=None)[0]
    gap = levels[0, 1] - levels[0, 0]
    if levels[0, 0] <= 5 or gap < 5 or min(np.linalg.norm(levels[1:], axis=0)) < 0.55 * gap:
        return
    slopes = levels[1:] / levels[0]
    magnitude = np.linalg.norm(slopes[:, 0])
    if np.linalg.norm(slopes[:, 1] - slopes[:, 0]) > 0.30 * magnitude:
        return
    check()
    # Geometric midpoint between the ten- and five-row/column tests.
    result = _supported_drift(field_samples(raw, cell=scale // 7, modal=True))
    if not result or result[2][1] > 0.55:
        return
    disagreement = np.linalg.norm(slopes - result[0][:, None], axis=0)
    if disagreement[0] > 0.20 * magnitude or disagreement[1] > 0.30 * magnitude:
        return
    return result


def _coarse_bands(raw, samples, check, *, modal=False):
    """For sparse Si, confirm drift on a second layout, then use only the common gain."""
    scale = min(raw.shape)
    if scale < 6 * 48:
        return
    if modal:
        # Retry only if the lower quantile failed and there is a clear
        # spatial trend in the upper band. Either fit must pass both grids.
        values, x, _ = samples
        bright = np.linalg.lstsq(x, values[:, 2], rcond=None)[0]
        if bright[0] < 10 or np.linalg.norm(bright[1:]) < 0.035 * bright[0]:
            return
        check()
        samples = field_samples(raw, modal=True)
    first = _supported_drift(samples)
    intermediate = first is None and modal
    if intermediate:
        first = _intermediate_drift(raw, samples, check)
    if not first:
        return
    check()
    other = _supported_drift(field_samples(raw, cell=scale // 5, modal=modal))
    if not other or other[2][1] > (0.55 if intermediate else 0.68):
        return
    slope, levels, _, delta, initial = first
    if np.linalg.norm(slope - other[0]) > 0.18 * np.linalg.norm(slope):
        return
    params = np.outer([1.0, *((slope + other[0]) * 0.5)], levels)
    return dict(
        applied=True,
        model="planes",
        params=tuple(params.ravel().tolist()),
        inliers=int(np.sum((delta < initial).all(axis=1))),
        total=len(delta),
        before=float(initial.mean()),
        after=float(delta.mean()),
        coarse=True,
        modal=modal,
        reason="세 구역 크기에서 공통 밝기 변화 확인" if intermediate else "두 구역 크기에서 공통 밝기 변화 확인",
    )


def _dim_field(raw, values, check):
    """Small gain drift on underexposed, visibly bimodal tiles.

    At the black end absolute differences can be less than one code.
    Test *relative* movement, including agreement between both populations.
    """
    middle, high = np.median(values[:, :2], axis=0)
    # A black-level offset only counts when the image really has a pile-up
    # at its lowest code and a following tail. Never recenter on one outlier.
    base = int(raw.min())
    if base > 0:
        if middle - base >= 15 or np.count_nonzero(raw == base) < raw.size * 0.005:
            return
        lower = np.count_nonzero(raw == base + 1)
        if lower == 0 or np.count_nonzero(raw == base) < 1.10 * lower:
            return
        middle -= base
        high -= base
    if not (2 <= middle < 15 and high - middle > 10 and high > 2 * middle):
        return
    check()
    h, w = raw.shape
    ny, nx = min(10, h // 48), min(10, w // 48)
    by, bx = h // (2 * ny), w // (2 * nx)
    g = cv2.GaussianBlur(raw.astype("f") - base, (0, 0), 1.35)
    rows, cols = _paired_indices(h, ny * by, 2), _paired_indices(w, nx * bx, 2)
    tile = g[np.ix_(rows, cols)].reshape(ny, by, nx, bx).transpose(0, 2, 1, 3).reshape(ny * nx, -1)
    lo, hi = np.quantile(tile, [0.15, 0.85])
    if lo < 2 or hi - lo < 10:
        return
    good = ((tile < (2 * lo + hi) / 3).mean(1) > 0.16) & ((tile > (lo + 2 * hi) / 3).mean(1) > 0.16)
    if np.mean(good) < 0.68:
        return
    y, x = np.indices((ny, nx)).reshape(2, -1)
    xy = np.column_stack(
        (
            np.ones(len(y)),
            (cols.reshape(nx, bx).mean(axis=1)[x] + 0.5) / w - 0.5,
            (rows.reshape(ny, by).mean(axis=1)[y] + 0.5) / h - 0.5,
        )
    )[good]
    parity = ((x + y) % 2)[good]
    bands = np.quantile(tile[good], [0.10, 0.90], axis=1).T
    fits = [np.linalg.lstsq(xy[parity == k], bands[parity == k], rcond=None)[0] for k in (0, 1)]
    avg = np.mean(fits, axis=0)
    if np.min(avg[0]) < 1:
        return
    rel = avg[1:] / avg[0]
    strength = np.linalg.norm(rel, axis=0)
    if min(strength) < 0.065 or max(strength) > 0.6 or min(strength) < 0.55 * max(strength):
        return
    error = np.linalg.norm((fits[0] - fits[1])[1:] / avg[0], axis=0)
    cosine = (rel[:, 0] @ rel[:, 1]) / np.prod(strength)
    if max(error / strength) > 0.45 or cosine < 0.88:
        return
    pred = np.where(parity[:, None], xy @ fits[0], xy @ fits[1])
    before = np.var(bands, axis=0)
    after = np.mean((bands - pred) ** 2, axis=0)
    if np.any(after >= 0.85 * before):
        return
    # The brighter band's relative noise is lower.
    slope = rel[:, 0] * 0.35 + rel[:, 1] * 0.65
    params = (*(avg[0] + base), *(slope[:, None] * avg[0]).ravel())
    return dict(
        applied=True,
        model="planes",
        params=tuple(map(float, params)),
        reason="저노출 두 구간의 밝기 변화",
        inliers=int(good.sum()),
        total=int(good.size),
        before=float(np.sqrt(before).mean()),
        after=float(np.sqrt(after).mean()),
    )


def _fit_bands(levels, X, phase, check, sparse=False):
    centers = np.median(levels, axis=0)
    gap0 = centers[1] - centers[0]
    if gap0 < 4.5:
        return
    # Very low computational cost on flat fields
    fit = np.linalg.lstsq(X, levels, rcond=None)[0]
    prop = np.linalg.norm(fit[1:], axis=0) / gap0
    if min(prop) < 0.078 or max(prop) < 0.17:
        return

    def fit2(choose):
        cur = choose.copy()
        for _ in range(4):
            fit = np.linalg.lstsq(X[cur], levels[cur], rcond=None)[0]
            err = np.abs(X @ fit - levels)
            s = np.maximum([0.90, 1.25], 2.85 * np.median(err[cur], axis=0))
            new = choose & (err <= s).all(axis=1)
            if new.sum() < 0.6 * choose.sum():
                break
            if np.array_equal(new, cur):
                break
            cur = new
        return fit

    fits = [fit2(phase == k) for k in (0, 1)]
    fit = np.mean(fits, axis=0)
    mid, hi = fit[0]
    gap = hi - mid
    if gap < 4:
        return
    slope = fit[1:]
    power = np.linalg.norm(slope, axis=0)
    length = power / gap
    angle = slope[:, 0] @ slope[:, 1] / max(0.01, np.prod(power))
    error = np.linalg.norm(fits[0][1:] - fits[1][1:], axis=0) / np.maximum(power, 0.1)
    field = np.empty_like(levels)
    for k in (0, 1):
        test = phase != k
        field[test] = X[test] @ fits[k]
    delta = abs(levels - field)
    mad = np.median(delta, axis=0)
    ratio = mad / np.maximum(0.01, np.median(abs(levels - fit[0]), axis=0))
    if angle < 0.93 or np.max(error) > 0.42:
        return
    if max(ratio) > 0.62 or np.mean(ratio) > 0.45:
        return
    if sparse:
        if (
            angle < 0.96
            or min(length) < 0.15
            or max(length) < 0.37
            or max(error) > 0.35
            or max(ratio) > 0.53
        ):
            return
    elif min(length) < 0.30 or max(length) < 0.38:
        return
    if max(mad) > max(0.16 * gap, 1.9) and min(length) < 1.4:
        return
    check()
    corners = np.array([[1, i, j] for i in (-0.5, 0.5) for j in (-0.5, 0.5)]) @ fit
    gaps = corners[:, 1] - corners[:, 0]
    if corners[:, 0].min() < 2 or gaps.min() < max(4, 0.45 * gap) or gaps.max() > 1.75 * gap:
        return
    return dict(
        applied=True,
        model="planes",
        params=tuple(fit.ravel().tolist()),
        inliers=int((delta < np.maximum([1.8, 2.5], 3 * mad)).all(axis=1).sum()),
        total=int(len(phase)),
        before=float(np.median(abs(levels - fit[0]), axis=0).mean()),
        after=float(mad.mean()),
        reason="두 밝기 구간의 위치별 변화 교차 검증",
    )


def map_planes(raw, params, check, *, record=None):
    check()
    mid, hi, dx0, dx1, dy0, dy1 = params
    h, w = raw.shape
    x = (np.arange(w, dtype="f") + 0.5) / w - 0.5
    y = ((np.arange(h, dtype="f") + 0.5) / h - 0.5)[:, None]
    lo = mid + dx0 * x + dy0 * y
    delta = (hi - mid) + (dx1 - dx0) * x + (dy1 - dy0) * y
    f = raw.astype("f")
    z = (f - lo) * ((hi - mid) / delta) + mid
    # Outside the main fitted range preserve nonnegative cores and endpoints.
    z = np.where(f < lo, f * (mid / lo), z)
    check()
    return encode_field(z, record)


def measure_peaks(a, sigma):
    pilot = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.35)
    h = cv2.calcHist([pilot], [0], None, [256], [-0.5, 255.5]).ravel().astype(float)
    cum = h.cumsum()
    q20, q94, q98 = np.searchsorted(cum, np.array([0.2, 0.94, 0.98]) * cum[-1])
    span = q94 - q20
    if span < max(3.8, 0.48 * sigma):
        return
    band = max(0.70, 0.027 * span)
    hist = cv2.GaussianBlur(h[None, :], (0, 0), band, borderType=cv2.BORDER_REPLICATE)[0]
    # 0 and 255 are opposite ends of the scale, not neighbours.
    pk = np.flatnonzero((hist >= np.r_[-1.0, hist[:-1]]) & (hist > np.r_[hist[1:], -1.0]))

    def mode(low, high, default):
        k = pk[(pk >= low) & (pk <= high)]
        if not len(k):
            return float(default), False
        j = k[np.argmax(hist[k])]
        if 1 <= j <= 254:
            diff = hist[j - 1] + hist[j + 1] - 2 * hist[j]
            return j + 0.5 * (hist[j - 1] - hist[j + 1]) / diff, True
        return j * 1.0, True

    mid, hasmid = mode(q20 - 0.33 * span, q20 + 0.33 * span, q20)
    high, hashigh = mode(q94 - 0.25 * span, q94 + 0.29 * span, q94)
    if not hashigh:
        high = max(high, q98 - 0.14 * span)
    # In a sparse bright population q94 may fall on a ripple between
    # the true bands. Require a stronger separate mode farther up the
    # histogram. It still has to pass the spatial and raw edge checks.
    tail = q98 - mid
    if tail > max(1.19 * (high - mid), 1.75 * sigma, 12):
        tip, exists = mode(q98 - 0.16 * tail, q98 + 0.32 * tail, q98)
        if exists and tip - mid > 1.25 * (high - mid):
            top, near = int(round(tip)), int(round(high))
            stronger = hist[top] > max(0.012 * hist.max(), 1.25 * hist[near])
            if stronger and hist[int(mid) : top].min() < 0.78 * hist[top]:
                high, hashigh = tip, True
    gap = high - mid
    if gap < max(3.35, 0.40 * sigma) or not hasmid:
        return
    return pilot, hist, pk, mid, high, hashigh


def edge_estimate(a, z, mid, hi, sigma):
    # Contrast across a supported edge, measured on original data.
    gap = hi - mid
    ref = cv2.GaussianBlur(a.astype(np.float32), (0, 0), min(1.65, max(0.80, 1.85 * sigma / gap)))
    samples = []
    for g, v in ((ref, z), (ref.T, z.T)):
        keep = _paired_indices(len(g), 2 * (len(g) // 8), 4)
        g, v = g[keep], v[keep]
        delta = np.diff(g, axis=1)
        mag = abs(delta)
        ok = (mag > max(0.062 * gap, 0.117 * sigma)) & (mag == cv2.dilate(mag, np.ones((1, 7), "B")))
        ok[:, :4] = False
        ok[:, -4:] = False
        y, x = np.where(ok)
        step = np.sign(delta[y, x]).astype("i")
        k = x + (step < 0)
        f = g[y, k - 3 * step]
        b = g[y, k + 4 * step]
        good = (np.abs(f - mid) < 0.28 * gap) & (np.abs(b - hi) < 0.28 * gap) & (b - f > 0.68 * gap)
        y, k, step = y[good], k[good], step[good]
        if len(k):
            lo = v[y, k].astype("f")
            up = v[y, k + step].astype("f")
            samples.append(((lo + up) / 2)[(up > lo)])
    if not samples:
        return None, 0
    samples = np.concatenate(samples)
    if samples.size < max(20, a.size * 0.000075):
        return None, len(samples)
    return float(np.median(samples)), len(samples)


def stable_floats(a, sigma, ratio):
    v = a.astype(np.float32)
    # Broader support only when the noise competes with the observed distance.
    s = float(np.clip(0.75 + 1.38 * ratio, 0.93, 1.93))
    fine = cv2.GaussianBlur(v, (0, 0), 0.79)
    coarse = cv2.GaussianBlur(v, (0, 0), s)
    var = cv2.GaussianBlur(v * v, (0, 0), s)
    var -= coarse * coarse
    np.maximum(var - sigma**2, 0, out=var)
    var /= var + max(0.01, 1.14 * sigma * sigma)
    return coarse + var * (fine - coarse)


def _faint_dark_core(pilot, h, middle, gap, noise):
    """Test whether a weak dark shoulder has independent spatial support.

    Estimate the width on the bright side of the central peak. A candidate
    has to survive erosion, occur at multiple sites and have nearby edges.
    Used only for provisional output. Never qualifies a sample for statistics.
    """
    if gap < max(4 * noise, 16) or middle < 3 * noise:
        return
    c = round(middle)
    if c < 1 or c >= 255:
        return
    lower = np.flatnonzero(h[c + 1 :] <= 0.5 * h[c])
    if not lower.size:
        return
    j = c + int(lower[0]) + 1
    half = j - 1 + (0.5 * h[c] - h[j - 1]) / (h[j] - h[j - 1])
    width = (half - middle) / np.sqrt(2 * np.log(2))
    smoothing = max(0.7, 0.027 * gap)
    spread = max(0.90, noise * 0.21, np.sqrt(max(0.0, width**2 - smoothing**2)))
    tail = (pilot < middle - 2.8 * spread).astype("B")
    keep = cv2.erode(tail, np.ones((5, 5), "B"))
    if cv2.countNonZero(keep) < max(32, 0.001 * pilot.size, 0.18 * cv2.countNonZero(tail)):
        return
    y, x = np.nonzero(keep)
    center = float(np.median(pilot[y, x]))
    if not 3.8 * spread < middle - center < 0.65 * gap:
        return
    _, _, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 5) < 3:
        return
    outer = cv2.dilate(pilot, np.ones((17, 17), "B"))
    if np.mean(outer[y, x] > middle - 0.5 * spread) >= 0.6:
        return center


def _dim_core(pilot, middle, bright, sigma):
    """Look for actual dark patches on an underexposed, review-only image.

    Noise and clipping at zero can merge two dark modes. Require multiple
    independent interiors with a transition to a middle or brighter region.
    """
    gap = bright - middle
    if not (0.7 * sigma < middle < 3.1 * sigma and gap >= 3.7 * sigma and middle <= 0.70 * gap):
        return None
    tail = np.uint8(pilot < middle - max(0.38 * middle, 0.79 * sigma))
    cores = cv2.erode(tail, np.ones((5, 5), "B"))
    n = cv2.countNonZero(cores)
    if n < max(32, 0.0008 * pilot.size, 0.20 * cv2.countNonZero(tail)):
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    del labels
    if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 8) < 3:
        return None
    dark = float(np.median(pilot[cores != 0]))
    if middle - dark < 0.89 * sigma or dark > 0.54 * middle:
        return None
    nearby = cv2.dilate(pilot, np.ones((23, 23), "B"))
    if np.mean(nearby[cores != 0] > middle - 0.14 * sigma) < 0.45:
        return None
    return dark


def low_cut(h, pk, m, gap, sigma, n, pilot):
    delta = max(3.1, 1.14 * sigma, 0.16 * gap)
    peaks = pk[(pk < m - delta) & (h[pk] >= n * 0.00007)]
    v = None
    for j in sorted(peaks, key=lambda k: -h[k]):
        ratio = 0.88 if h[j] > 0.005 * n else 0.80
        if h[j : int(m) + 1].min() > ratio * h[j]:
            continue
        v = float(j)
        if j > 0 and h[j - 1] + h[j + 1] < 2 * h[j]:
            v += 0.5 * (h[j - 1] - h[j + 1]) / (h[j - 1] + h[j + 1] - 2 * h[j])
        break
    if v is None or m - v < 2.6 * sigma:
        local = _faint_dark_core(pilot, h, m, gap, sigma)
        if local is not None:
            return (m + local) * 0.5, local, True
    if v is not None:
        return (m + v) * 0.5, v, False
    return m - max(0.48 * gap, 1.25 * sigma, 3.5), None, False


def _review_upper_adjustment(a, pilot, v, mid, high, sigma, target, n, check):
    """Test a weak shoulder against a second raw-edge sample and intensity fit.

    A broad peak in a blurred field can end well below the Si interior.
    A high percentile is only a probe, never a replacement threshold.
    """
    gap = high - mid
    if sigma > 0.40 * gap:
        return 0
    h = cv2.calcHist([pilot], [0], None, [256], [-0.5, 255.5]).ravel()
    q98 = float(np.interp(0.98 * a.size, h.cumsum(), np.arange(256) + 0.5))
    if q98 - high < 0.16 * gap:
        return 0
    check()
    if sigma < 0.20 * gap:
        # A few thin bright channels may produce a low shoulder in place of
        # a separate mode. Probe a higher core only for these review images.
        # A much larger edge population and two independent estimates must
        # support movement away from the low shoulder.
        if q98 - high < max(0.25 * gap, 2 * sigma):
            return 0
        q99 = float(np.interp(0.99 * a.size, h.cumsum(), np.arange(256) + 0.5))
        probe = 0.5 * (q98 + q99)
        fit = _shoulder_cut(v, mid, probe)
        if fit is None or fit - target < 0.06 * gap:
            return 0
        edge, count = edge_estimate(a, v, mid, probe, sigma)
        if edge is None or count < max(128, 1.25 * n) or edge - target < 0.07 * gap:
            return 0
        if abs(edge - fit) > 0.18 * (probe - mid):
            return 0
        return round(min(0.30 * gap, edge - target, 0.5 * (fit + edge) - target))
    fit = _shoulder_cut(v, mid, high)
    if fit is None or fit - target < 0.03 * gap:
        return 0
    candidate = q98 - 0.40 * sigma
    edge, count = edge_estimate(a, v, mid, candidate, sigma)
    if edge is None or count < 0.70 * n or edge - target < 0.03 * gap:
        return 0
    return round(0.90 * min(0.09 * gap, fit - target, edge - target))


def _sparse_upper_peak(pilot, smooth, hist, peaks, mid, upper, sigma):
    """Recover a small bright population that the 90th percentile can miss.

    A histogram bump alone is insufficient. It must predict the brightness
    in several disconnected interiors after a second round of smoothing.
    The normal spatial and edge checks still run, and the photo stays held.
    """
    gap = upper - mid
    if gap < max(8.0, 1.6 * sigma):
        return None
    candidates = peaks[(peaks > mid + 0.8 * gap) & (peaks <= mid + 1.35 * gap)]
    if not candidates.size:
        return None
    peak = int(candidates[np.argmax(hist[candidates])])
    if hist[peak] < 0.012 * hist.max() or hist[round(mid) : peak].min() > 0.78 * hist[peak]:
        return None
    delta = peak - mid
    cores = cv2.erode(np.uint8(smooth > mid + 0.70 * delta), np.ones((5, 5), "B"))
    if cv2.countNonZero(cores) < 36:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(cores)
    if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 12) < 3:
        return None
    center = float(np.median(pilot[cores != 0]))
    if abs(center - peak) <= 0.18 * delta:
        return center
    return None


def _interior_level(smooth, mask):
    """Require several independent interiors, not an extreme pixel or a single border."""
    core = cv2.erode(mask.astype("B"), np.ones((9, 9), "B"), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    keep = stats[:, cv2.CC_STAT_AREA] >= 9
    keep[0] = False
    if np.count_nonzero(keep) < 3:
        return None
    return float(np.median(smooth[keep[labels]]))


def _spatial_render(a, sigma, shift, fit, check):
    """Continuous posterior means around the measured edges. Do not assign labels here."""
    dark, mid, bright, cut = fit
    radius = 1.9
    local = cv2.GaussianBlur(a.astype("f"), (0, 0), radius)
    # Gaussian averaging reduces the variance of independent noise by ~4*pi*r².
    # Use this as a scale for soft evidence, not a confidence interval.
    variance = max(1.0, sigma * sigma / (4 * np.pi * radius**2))

    def support(center, difference):
        likelihood = (local - center) * (difference / (2 * variance))
        vote = np.tanh(likelihood)
        for _ in range(2):
            check()
            vote = np.tanh(likelihood + 1.5 * cv2.GaussianBlur(vote, (0, 0), 2.4))
        return (vote + 1) * 0.5

    estimate = mid + (bright - mid) * support(cut, bright - mid)
    estimate = dark + (estimate - dark) * support((mid + dark) / 2, mid - dark)
    # Retain within-phase variation and keep the original brightness scale.
    out = 0.25 * local + 0.75 * estimate
    check()
    return np.clip(np.rint(out + shift), 0, 255).astype("B")


def _noisy_review(a, proposal, check):
    """Only for held, noise-dominated frames lacking both outer peaks."""
    _, (_, hi), info = proposal
    sigma, mid, edge = info["sigma"], info["mid"], info["edge"]
    check()
    radius = 2.3
    pilot = cv2.GaussianBlur(a.astype("f"), (0, 0), radius)
    residual = sigma / (2 * np.sqrt(np.pi) * radius)
    gap = info["high"] - mid
    dark = _interior_level(pilot, pilot < mid - max(4 * residual, 0.8 * gap))
    if dark is None:
        return proposal
    check()
    middle = _interior_level(pilot, (pilot > mid - 3 * residual) & (pilot < edge))
    bright = _interior_level(pilot, pilot > edge)
    if middle is None or bright is None:
        return proposal
    shift = info["shift"]
    cut = hi - 0.5 - shift
    if not (middle - dark >= 4 * residual and bright - middle >= 2.5 * residual):
        return proposal
    if not (middle + residual < cut < bright - residual):
        return proposal
    fit = (dark, middle, bright, cut)
    trial = _spatial_render(a, sigma, shift, fit, check)
    new_lo = int(np.floor((middle + dark) * 0.5 + shift)) + 1
    if not int(trial.min()) < new_lo < hi <= int(trial.max()):
        return proposal
    return trial, (new_lo, hi), dict(info, dark=dark, faint=True, spatial_fit=fit, empty_dark=False)


def provisional(a, sigma, check, *, review=False):
    """Propose a review-only pair. Require repeatable texture and matching raw edges."""
    if a.size < 16384 or min(a.shape) < 96:
        return
    check()
    ps = measure_peaks(a, sigma)
    if not ps:
        return
    proposal = _estimate_bands(a, sigma, check, ps, review=review)
    if not review:
        return proposal

    # At low occupancy the first apparent bright mode can be a small
    # ripple with no valley. Do not displace an independently supported
    # peak. A percentile locates a search window, never a final cut.
    g, h, pk, m, b, has_high = ps
    if proposal is not None:
        if not has_high and proposal[2]["dark"] is None and proposal[2]["ratio"] >= 1.0:
            return _noisy_review(a, proposal, check)
        top = int(round(b))
        if not (
            has_high
            and sigma > 0.45 * (b - m)
            and h[top] < 0.09 * h.max()
            and h[round(m) : top].min() > 0.86 * h[top]
        ):
            return proposal
    check()
    tail = float(np.quantile(g, 0.98))
    if proposal is not None and tail - m < 1.35 * (b - m):
        return proposal
    smooth = cv2.GaussianBlur(g, (0, 0), 1.85)
    upper = _sparse_upper_peak(g, smooth, h, pk, m, tail, sigma)
    if upper is None:
        return proposal
    check()
    revised = _estimate_bands(a, sigma, check, (g, h, pk, m, upper, True), review=True, sparse_peak=True)
    return revised if revised is not None else proposal


def _estimate_bands(a, sigma, check, ps, *, review, sparse_peak=False, core_cells=None):
    g, h, pk, m, b, has_high = ps
    gap = b - m
    if not has_high:
        # Reject flat or noisy scenes without measurable long-range spatial signal.
        u = cv2.GaussianBlur(g, (0, 0), 1.85)
        p20, p90 = np.quantile(u[::4, ::4], [0.20, 0.90])
        if p90 - p20 < max(0.34 * sigma, 0.4 * gap, 2.1):
            return None
    # Verify that both bands exist in multiple neighborhoods (a simple
    # brightness ramp or two single-color slabs do not qualify).
    d = g[:: max(1, g.shape[0] // 160), :: max(1, g.shape[1] // 160)]
    h4, w4 = d.shape[0] // 4, d.shape[1] // 4
    d = d[: h4 * 4, : w4 * 4].reshape(4, h4, 4, w4)
    hit = np.minimum(*[(abs(d - k) < 0.27 * gap).mean(axis=(1, 3)) for k in (m, b)])
    if core_cells is None:
        if np.count_nonzero(hit > 0.027) < 6:
            return
    else:
        # A small population cannot reliably occupy a fixed fraction of six
        # tiles. Require distinct, supported interiors in three cells with
        # transitions to the middle level and span both axes of the field.
        present = core_cells & (hit > 0)
        if (
            present.sum() < 3
            or np.count_nonzero(present.any(axis=0)) < 2
            or np.count_nonzero(present.any(axis=1)) < 2
        ):
            return
    check()
    v = stable_floats(a, sigma, sigma / gap)
    check()
    edge, n = edge_estimate(a, v, m, b, sigma)
    midcut = (m + b) / 2
    if edge is None or abs(edge - midcut) > 0.206 * gap:
        return
    target = midcut + 0.44 * (edge - midcut)
    if sigma > 0.4 * gap:
        fitted = _shoulder_cut(v, m, b)
        if fitted is not None and abs(fitted - edge) < (0.15 if has_high else 0.35) * gap:
            target = fitted
    # Account for integer threshold semantics: bright if intensity >= high.
    hi = int(np.floor(target)) + 1
    shift = (hi - 0.5) - target
    lo, dark, faint = low_cut(h, pk, m, gap, sigma, a.size, g)
    lo = max(1, round(max(0.40 * m, lo) + shift + 0.5))
    if review and dark is None:
        core = _dim_core(g, m, b, sigma)
        if core is not None:
            # Stay closer to a verified interior than to the noisy middle mode.
            proposal = round(core + 0.36 * (m - core) + shift + 0.5)
            if lo < proposal < m + shift:
                lo, dark, faint = proposal, core, True
    # Adjust the bright cut by whole gray levels. Its rounding must not
    # move the already established dark cut or alter the replayable image.
    adjustment = (
        _review_upper_adjustment(a, g, v, m, b, sigma, target, n, check) if review and has_high else 0
    )
    if hi + adjustment <= b:
        hi += adjustment
    else:
        adjustment = 0
    if not lo < hi < 256 or m < 2:
        return
    upper_fit = None
    if (
        review
        and has_high
        and not sparse_peak
        and not adjustment
        and dark is not None
        and n >= 128
        and 0.55 <= sigma / gap <= 1.2
        and abs(target - midcut) <= 0.10 * gap
        and m - 0.5 * gap + shift >= lo
    ):
        # Only for independently supported, noise-limited upper levels. Keep
        # the entire dark region outside the cross-fade, including rounding.
        upper_fit = (float(m), float(b), float(target))
        refine_upper(a, v, upper_fit, sigma, check)
    z = np.clip(np.rint(v + shift), 0, 255).astype("B")
    # With no independent dark mode, a cut below the observed minimum
    # cannot classify any C. Display the floor and flag the ambiguity.
    # The dark comparison is strict (<), so this creates no dark pixels.
    floor = int(z.min()) if review and dark is None else None
    empty_dark = floor is not None and lo <= floor < hi
    if empty_dark:
        lo = floor
    check()
    return (
        z,
        (lo, hi),
        dict(
            mid=float(m),
            high=float(b),
            edge=float(edge),
            edges=int(n),
            dark=None if dark is None else float(dark),
            peak=bool(has_high),
            sparse_peak=sparse_peak,
            empty_dark=empty_dark,
            faint=faint,
            upper_step=adjustment,
            upper_fit=upper_fit,
            shift=float(shift),
            sigma=float(sigma),
            ratio=float(sigma / gap),
        ),
    )


def _shoulder_cut(v, mid, high):
    """Fit local, common-variance bands only where spatial transitions were already confirmed.
    An uncertain pair never becomes evidence of three phases or changes the review lock.
    """
    gap = high - mid
    lo, hi = mid - 0.75 * gap, high + 0.75 * gap
    hist = cv2.calcHist([v], [0], None, [128], [lo, hi]).ravel().astype(np.float64)
    if hist.sum() < 128:
        return None
    x = lo + (np.arange(128) + 0.5) * (hi - lo) / 128
    p = hist / hist.sum()
    a, b = mid, high
    prior, variance = 0.5, (gap * 0.28) ** 2
    for _ in range(18):
        logit = (b - a) * (0.5 * (a + b) - x) / variance
        weights = 1 / (1 + (1 - prior) / prior * np.exp(np.clip(logit, -80, 80)))
        prior = float(weights @ p)
        if min(prior, 1 - prior) < 0.035:
            return None
        b = float((weights * p) @ x / prior)
        a = float(((1 - weights) * p) @ x / (1 - prior))
        variance = max(
            (0.14 * gap) ** 2, float(((1 - weights) * (x - a) ** 2 + weights * (x - b) ** 2) @ p)
        )
    if b - a < max(0.38 * gap, 1.75 * np.sqrt(variance)):
        return None
    # A fully prior-weighted split overcorrects thin channels. Regularize
    # the local mode weights toward equality, and cap their influence.
    correction = variance * np.log((1 - prior) / prior) / (3 * (b - a))
    return float(0.5 * (a + b) + np.clip(correction, -0.05 * gap, 0.05 * gap))


def sparse_review(a, base, sigma, check, *, residual=0.0):
    """Recover a faint upper band only after both ordinary estimates have failed.

    A dominant SiC-like population can span both cuts while sparse bright
    interiors have no separate histogram maximum. Require the same minor
    population in disjoint areas, then reuse the usual raw transition tests.
    """
    if base is None or sigma < 2 or a.size < 16384 or min(a.shape) < 96:
        return
    check()
    pilot = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.35)
    hist = cv2.calcHist([pilot], [0], None, [256], [-0.5, 255.5]).ravel().astype(float)
    h = cv2.GaussianBlur(hist[None, :], (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)[0]
    peak = int(h.argmax())
    if peak < 2 or peak >= 254:
        return
    # A fixed denoising strength may leave most of the shot noise in the
    # fallback image. Then even well-spaced cuts may split the same mode.
    # Only waive the early return. Spatial coverage, multiple agreeing cores
    # and transition checks below remain mandatory.
    if base[0] < peak - 0.4 * sigma and base[1] > peak + 0.25 * sigma:
        if residual < max(2, 0.5 * sigma):
            return
    denom = h[peak - 1] + h[peak + 1] - 2 * h[peak]
    if denom >= 0:
        return
    mid = peak + 0.5 * (h[peak - 1] - h[peak + 1]) / denom
    # Only when there is one narrow dominant level. Broad gradients,
    # conventional two-phase scenes and isolated specular points fail here.
    low, high = np.searchsorted(hist.cumsum(), [0.25 * a.size, 0.75 * a.size])
    if max(high - mid, mid - low) > 0.35 * sigma:
        return
    check()
    smooth = cv2.GaussianBlur(pilot, (0, 0), 1.7)
    cores = cv2.erode(
        np.uint8(smooth > mid + max(3.0, 0.55 * sigma)),
        np.ones((5, 5), "B"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    del smooth
    minimum = max(64, 0.001 * a.size)
    if cv2.countNonZero(cores) < minimum:
        return
    check()
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    valid = stats[:, cv2.CC_STAT_AREA] >= 10
    valid[0] = False
    if np.count_nonzero(valid) < 3:
        return
    y, x = np.nonzero(valid[labels])
    del labels
    if len(y) < minimum:
        return
    # Bright grains may be distributed unevenly. Give each occupied cell
    # one vote, then compare with the pixel-weighted center. A single large
    # grain must not determine the level of the smaller, independent ones.
    cell = 4 * (4 * y // a.shape[0]) + (4 * x // a.shape[1])
    core_cells = np.bincount(cell, minlength=16).reshape(4, 4) >= 10
    if np.count_nonzero(core_cells) < 3:
        return
    check()
    levels = pilot[y, x]
    centers = [np.median(levels[cell == i]) for i in np.flatnonzero(core_cells)]
    center = float(np.median(centers))
    gap = center - mid
    if not max(4.0, 0.72 * sigma) <= gap <= 2.0 * sigma:
        return
    agree = np.abs(np.asarray(centers) - center) <= 0.15 * gap
    if 3 * np.count_nonzero(agree) < 2 * len(centers) or abs(np.median(levels) - center) > 0.15 * gap:
        return
    check()
    peaks = np.flatnonzero((h >= np.r_[-1.0, h[:-1]]) & (h > np.r_[h[1:], -1.0]))
    candidate = _estimate_bands(
        a,
        sigma,
        check,
        (pilot, h, peaks, mid, mid + gap, True),
        review=True,
        sparse_peak=True,
        core_cells=core_cells,
    )
    if candidate is not None:
        info = candidate[2]
        if info["edges"] >= 64 and abs(info["edge"] - mid - 0.5 * gap) <= 0.12 * gap:
            return candidate


def protect_sparse_bright(a, base, sigma, check):
    """Prevent a minor Si population from making a dominant narrow peak appear to be C."""
    if base is None or a.size < 16384 or min(a.shape) < 96:
        return None
    check()
    pilot = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.35)
    hist = cv2.calcHist([pilot], [0], None, [256], [-0.5, 255.5]).ravel().cumsum()
    low, mid, upper, tip = np.searchsorted(hist, hist[-1] * np.array([0.08, 0.5, 0.95, 0.999])).astype(int)
    gap = int(tip - mid)
    if base[0] < mid - 1 or gap < max(14, 3 * sigma) or max(mid - low, upper - mid) > 0.2 * gap:
        return None
    # Require multiple spatially separate bright cores above a supported high tail.
    cores = cv2.erode((pilot >= mid + 0.7 * gap).astype("B"), np.ones((3, 3), "B"))
    _, _, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 5) < 3:
        return None
    hi = int(base[1]) if mid + 0.32 * gap < base[1] < mid + 0.68 * gap else round(mid + 0.5 * gap)
    lo = max(1, round(mid - min(0.60 * mid, max(0.48 * gap, 1.3 * sigma))))
    if lo < mid < hi:
        return int(lo), int(hi)
    return None


def unsupported_shadows(raw, z, cut, refs, sigma):
    """Reject a noisy, near-black tail lacking corresponding local dark structure."""
    c, mid, _ = refs
    if mid - c > 3.5 * sigma:
        return False
    dark = (z < cut).astype("B")
    n = cv2.countNonZero(dark)
    if n < 32:
        return False
    near = cv2.boxFilter(dark, cv2.CV_16U, (3, 3), normalize=False)
    if np.count_nonzero((near < 3) & (dark != 0)) < 0.3 * n:
        return False
    local = cv2.GaussianBlur(raw.astype("f"), (0, 0), 1.25)
    return bool(np.count_nonzero((local >= 0.40 * c + 0.60 * mid) & (dark != 0)) > 0.35 * n)


def replay_provisional(a, params, check):
    check()
    sigma, ratio, shift, *fit = params
    # The older three-level fit stores dark, mid, high and cut. The
    # directional upper fit stores only mid, high and cut.
    if len(fit) == 4:
        return _spatial_render(a, sigma, shift, fit, check)
    if len(fit) not in (0, 3):
        raise ValueError("보류 영상 재현 조건이 올바르지 않습니다.")
    result = stable_floats(a, sigma, ratio)
    if fit:
        refine_upper(a, result, fit, sigma, check)
    check()
    return np.clip(np.rint(result + shift), 0, 255).astype("B")
