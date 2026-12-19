"""Cross-validated attenuation profiles. Only fit common motion of the two interior bands."""

import cv2
import numpy as np


def source_coefficients(field):
    """Report the fitted parameters along the unrotated ROI axes without changing replay."""
    rotated = field.get("rotate_cw", False)
    model, params = field.get("model"), field.get("params", ())

    def axes(x, y):
        return (y, -x) if rotated else (x, y)

    if model in ("planes", "strips") and len(params) == (6 if model == "planes" else 5):
        if model == "planes":
            mid, high, mx, hx, my, hy = params
        else:
            axis, mid, high, dm, dh = params
            mx, hx, my, hy = (dm, dh, 0, 0) if axis == 1 else (0, 0, dm, dh)
        m, h = axes(mx, my), axes(hx, hy)
        x, y = (f"중간 {u:g} / 명부 {v:g}" for u, v in zip(m, h))
        return x, y, f"중심 밝기 {mid:g} / {high:g} · 원본 영역 폭·높이당 밝기 변화"
    if model == "surface" and len(params) in (3, 5):
        axis, knee, *values = params
        if axis == 0 and len(values) == 3:
            dx, dy, curvature = values
            x, y = axes(dx, dy)
            return x, y, f"이득의 1차 계수 · 가로·세로 공통 2차 계수 {curvature:g}"
        if axis in (-2, -1, 1, 2) and len(values) == 1:
            dx, dy = axes(int(axis == 1) - int(axis == -1), int(axis == 2) - int(axis == -2))
            direction = ("오른쪽" if dx > 0 else "왼쪽") if dx else ("아래" if dy > 0 else "위")
            return dx * values[0], dy * values[0], f"이득 변화 · {direction} 방향 · 시작점 {knee:g}"
    x, y = field.get("x"), field.get("y")
    if x is not None and y is not None:
        x, y = axes(x, y)
    return x, y, ""


def batch_coefficients(field):
    if not field.get("applied"):
        return ""
    x, y, note = source_coefficients(field)
    if x is None or y is None:
        return ""
    return f"가로 {x} · 세로 {y}" + (f" · {note}" if note else "")


def _profile_matrix(X, axis, knee):
    u, v = X[:, 1], X[:, 2]
    if axis == 0:
        # Decentering allowed. Both directions must have the same curvature.
        return np.column_stack((X, u * u + v * v))
    pos = (u if abs(axis) == 1 else v) * np.sign(axis)
    return np.column_stack((X[:, 0], np.maximum(pos - knee, 0)))


def _robust_fit(x, y):
    coeff = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(3):
        e = np.abs(x @ coeff - y)
        scale = np.maximum(1.0, np.median(e, axis=0))
        good = (e < 3.1 * scale).all(1)
        if good.sum() < 0.6 * len(e) or good.all():
            break
        coeff = np.linalg.lstsq(x[good], y[good], rcond=None)[0]
    return coeff


def shading_model(s, check):
    vals, X, parity = s
    if len(parity) < 36:
        return
    levels = vals[:, [0, 2]].astype(float)
    mid, hi = np.median(levels, axis=0)
    if hi - mid < 5.0 or mid < 15:
        return
    # Cheap veto including uneven phase concentration with unchanged interiors.
    q10, q90 = np.quantile(levels, [0.10, 0.90], axis=0)
    span = q90 - q10
    if min(span) < max(0.13 * (hi - mid), 4.0) or np.max(span) < 0.20 * (hi - mid):
        return
    bands = levels / np.array([mid, hi])
    # Estimate a common falloff from tile intensities before measuring masks.
    models = [(0, 0)]
    for axis in (1, -1, 2, -2):
        coord = X[:, abs(axis)] * np.sign(axis)
        v = np.unique(coord)
        low = levels[:, 0]
        m = np.array([np.median(low[coord == k]) for k in v])
        if np.mean(m[:2]) - np.mean(m[-2:]) > max(3, 0.2 * (hi - mid)):
            models.extend((axis, float(j)) for j in np.linspace(-0.15, 0.30, 19))
    best = None
    for axis, knee in models:
        check()
        mat = _profile_matrix(X, axis, knee)
        fits = [_robust_fit(mat[parity == k], bands[parity == k]) for k in (0, 1)]
        avg = np.mean(fits, axis=0)
        if axis == 0 and np.max(avg[-1]) > -0.08:
            continue
        pred = np.where((parity == 1)[:, None], mat @ fits[0], mat @ fits[1])
        amp = np.ptp(pred, axis=0)
        if min(amp) < 0.080 or max(amp) > 0.77 or min(amp) < 0.66 * max(amp):
            continue
        # Both bands and both folds must support the same exposure pattern.
        disagreement = np.max(abs(mat @ (fits[0] - fits[1])), axis=0)
        if np.max(disagreement / amp) > 0.28:
            continue
        gain = pred / avg[0]
        if np.max(abs(gain[:, 0] - gain[:, 1])) > max(0.035, 0.20 * np.mean(amp)):
            continue
        resid = abs(bands - pred)
        before = np.mean(abs(bands - 1).clip(0, 0.42), axis=0)
        after = np.mean(resid.clip(0, 0.42), axis=0)
        ratio = after / np.maximum(0.01, before)
        if max(ratio) > 0.51 or ratio.mean() > 0.37:
            continue
        if np.percentile(resid, 80) > 0.06:
            continue
        if pred.min() < 0.46 or pred.max() > 1.55:
            continue
        params = (int(axis), float(knee), *(avg[1:] / avg[0]).mean(axis=1).tolist())
        loss = after.sum()
        values = dict(
            applied=True,
            model="surface",
            params=params,
            reason="두 밝기 구간의 비선형 조명 변화",
            total=len(bands),
            inliers=int((resid < 0.06).all(1).sum()),
            before=float(np.mean(before * [mid, hi])),
            after=float(np.mean(after * [mid, hi])),
        )
        if not best or loss < best[0]:
            best = loss, values
    if best:
        return best[1]


def refine_profile(raw, field, check):
    """Refine an already confirmed one-sided falloff using disjoint strips."""
    axis, knee, slope = field["params"]
    frame = raw.T if abs(axis) == 1 else raw
    if axis < 0:
        frame = frame[::-1]
    n, w = frame.shape
    nrow = min(48, n // 10)
    if nrow < 18 or w < 256:
        return
    check()
    src = cv2.GaussianBlur(frame.astype("f"), (0, 0), 1.35)
    # Two spatially interlaced 32 px blocks across each strip.
    step = n // nrow
    ncol = w // 64
    start = (n - step * nrow) // 2
    stack = src[start : start + step * nrow, : 64 * ncol : 2].reshape(nrow, step, ncol, 2, 16)
    stack = stack.transpose(3, 0, 1, 2, 4).reshape(2, nrow, -1)
    bands = np.quantile(stack, [0.25, 0.97], axis=2).transpose(1, 2, 0)
    u = (start + step * (np.arange(nrow) + 0.5)) / n - 0.5
    if bands.min() < 2:
        return
    best = None
    for k in np.linspace(knee - 0.10, knee + 0.10, 41):
        if k < -0.28 or k > 0.37:
            continue
        X = np.column_stack((np.ones(nrow), np.maximum(u - k, 0)))
        # proportional loss normalized by band brightness
        models = np.array([np.linalg.lstsq(X, lev, rcond=None)[0] for lev in bands])
        if np.min(models[:, 0, :]) <= 0:
            continue
        scales = models[:, 1, :] / models[:, 0, :]
        if np.max(abs(scales - slope)) > 0.4 * abs(slope):
            continue
        fitted = scales.mean()
        if abs(fitted - slope) > 0.32 * abs(slope):
            continue
        estimate = X @ models[::-1]
        errors = np.abs(estimate / bands - 1.0)
        loss = np.mean(np.minimum(errors, 0.09) ** 2)
        if best is None or loss < best[0]:
            best = loss, k, fitted, np.mean(errors, axis=(0, 1)), np.max(abs(scales - fitted))
    if best is None:
        return
    _, k, coef, error, spread = best
    if max(error) > 0.025 or spread > 0.10 * abs(coef) or 1 + coef * (0.5 - k) < 0.4:
        return
    field["params"] = (axis, float(k), float(coef))
    field["refined"] = True
    field["reason"] = "주변부 조명 변화 · 교차 구간 조정"
    # Error of the final model measured on the corresponding raw bands.
    gain = 1 + coef * np.maximum(u - k, 0)
    center = np.median(bands[:, u <= k, :], axis=1)
    field["before"] = float(np.mean(np.abs(bands - center[::-1, None, :])))
    field["after"] = float(np.mean(np.abs(bands - center[::-1, None, :] * gain[None, :, None])))
    field["inliers"] = field["total"] = 2 * nrow


def encode_field(z, record=None):
    """Compress a small overshoot uniformly, avoiding a false highlight plateau."""
    scale = 1.0
    clipped = int(np.count_nonzero(z > 255.5))
    if clipped > 0.001 * z.size:
        scale = 255.0 / float(z.max())
        if scale < 0.90:
            return None
        z *= scale
    if record is not None:
        record.update(scale=scale, clipped=0 if scale < 1 else clipped)
    np.rint(z, out=z)
    np.clip(z, 0, 255, out=z)
    return z.astype("B")


def map_shading(a, p, check, *, record=None):
    axis, knee, *b = p
    h, w = a.shape
    x = (np.arange(w, dtype="f") + 0.5) / w - 0.5
    y = ((np.arange(h, dtype="f") + 0.5) / h - 0.5)[:, None]
    if axis == 0:
        dx, dy, k = b
        gain = 1 + (dx * x + k * x * x) + (dy * y + k * y * y)
    else:
        pos = x if abs(axis) == 1 else y
        gain = 1 + b[0] * np.maximum(pos * int(np.sign(axis)) - knee, 0)
    if gain.min() < 0.40 or gain.max() > 1.60:
        return None
    check()
    return encode_field(a.astype("f") / gain, record)
