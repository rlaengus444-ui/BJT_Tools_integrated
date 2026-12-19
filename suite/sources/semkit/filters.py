from __future__ import annotations

import cv2
import numpy as np

from semkit.kernel import _aligned_workspace, _grid_histogram, prepare_core


def boost(a, amount=0.8, radius=2.2):
    return _render_planes(_boost_planes(a, radius), amount)


def _render_planes(planes, amount):
    base, delta, low, high = planes
    return np.rint(np.clip(base + amount * delta, low, high)).astype(np.uint8)


def _boost_planes(a, radius=2.2):
    f = a.astype(np.float32)
    fine = cv2.GaussianBlur(f, (0, 0), 0.8)
    broad = cv2.GaussianBlur(f, (0, 0), radius)
    mask = np.ones((3, 3), np.uint8)
    low = cv2.erode(f, mask)
    high = cv2.dilate(f, mask)
    fine -= broad
    return f, fine, low, high


PHASE_NAME = "C·SiC·Si 소재 특화 (NLM)"


def _dark_core_limit(middle, bright):
    """Minimum separation already required for a supported dark core."""
    return middle - min(0.75 * middle, max(0.48 * (bright - middle), 18.0))


def phase_anchors(smooth, upper=248):
    """Find interior intensity references for a polished C/SiC/Si BED-C section.
    No target area fractions. A scarce dark constituent can remain unresolved.
    """
    if min(smooth.shape) < 32 or smooth.size < 4096:
        return None
    if smooth.dtype == np.uint8 and smooth.ndim == 2 and smooth.size <= 12_000_000:
        z = _grid_histogram(smooth).astype(np.float64)
    else:
        z = np.bincount(smooth.ravel(), minlength=256).astype(np.float64)
    h = cv2.GaussianBlur(z[None, :], (0, 0), 2.6, borderType=cv2.BORDER_REFLECT)[0]
    local = np.flatnonzero((h[1:-1] >= h[:-2]) & (h[1:-1] > h[2:])) + 1
    if upper == 255 and h[255] > h[254]:
        local = np.append(local, 255)
    candidates = []
    for k in sorted(local, key=lambda j: -h[j]):
        if h[k] < 0.055 * h.max() or k < 12 or k > upper:
            continue
        if all(abs(j - k) >= 18 for j in candidates):
            candidates.append(int(k))
        if len(candidates) == 2:
            break
    if len(candidates) != 2:
        return None
    m, b = sorted(candidates)
    if h[m : b + 1].min() > 0.86 * min(h[m], h[b]) or m < 20:
        return None
    span = b - m
    # Dark cores must have spatial support. Use local means, not the darkest pixel.
    low = cv2.blur(smooth.astype(np.float32), (3, 3))
    # Limit the required gap if the shadow end is clipped near zero.
    # For large bright/middle gaps the black floor of an exported ROI
    # need not be zero. Measure the same available shadow range after an
    # exposure offset. Keep a minimum separation from the noise floor.
    black = int(smooth.min()) if span >= 40 else 0
    if black and np.count_nonzero(low < black + 2.0) < max(16, 0.0001 * smooth.size):
        black = 0
    room = min(m, max(22, m - black))
    limit = m - min(0.75 * room, max(0.48 * span, 18.0))
    mask = (low < limit).astype(np.uint8)
    num, cid, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 8
    keep[0] = False
    supported = low[keep[cid]]
    c = float(np.percentile(supported, 5)) if supported.size >= 32 else None
    if c is not None and (c < 0 or m - c < min(0.85 * room, max(0.55 * span, 22.0))):
        c = None
    return c, m, b


def phase_filter(raw, den, refs, amount):
    if refs is None:
        return den.copy()
    return _render_planes(_phase_planes(raw, den, refs), amount)


def _phase_planes(raw, den, refs, fine=None):
    """Softly restrict local averaging to the same constituent.
    The returned image stays continuous-tone. No pixel is replaced by a class label.
    """
    c, m, b = refs
    # Preserve coherent dark cores with gentle filtering; don't promote isolated specks.
    k3 = np.ones((3, 3), np.uint8)
    guide = den.astype(np.float32)
    # The smoothing weights depend only on the 8-bit input intensity.
    levels = np.arange(256, dtype=np.float32)
    s = np.clip((levels - m) / (b - m), 0.0, 1.0)
    d = np.zeros_like(s) if c is None else np.clip((m - levels) / (m - c), 0.0, 1.0)

    def soft(v):
        return v * v * (3.0 - 2.0 * v)

    light, dark = soft(s), soft(d)
    ws = cv2.LUT(den, light)
    wc = cv2.LUT(den, dark)
    wm = cv2.LUT(den, 1.0 - light - dark)
    if c is not None:
        if fine is None:
            fine = cv2.bilateralFilter(raw, 3, 10, 1).astype(np.float32)
        protected = cv2.blur(wc, (3, 3))
        protected *= wc
        protected *= 0.55
        protected *= fine - guide
        guide += protected
        del protected

    def blur(x, r):
        return cv2.GaussianBlur(x, (0, 0), r)

    # SiC interiors and the brighter Si channels use different supports.
    # Avoid extra smoothing of carbon and narrow mixed areas.
    base = guide.copy()
    for weight, sigma in ((wm, 1.05), (ws, 0.75)):
        # Each weight plane is private and is consumed once. Reuse it after
        # the normalized convolution, keeping each float32 rounding unchanged.
        local = blur(weight * guide, sigma)
        total = blur(weight, sigma)
        np.maximum(total, 1e-6, out=total)
        local /= total
        local -= guide
        weight *= weight
        weight *= 0.25
        local *= weight
        base += local
        del total, local
    del wm, ws, weight
    dark_nearby = cv2.dilate(wc, k3)
    delta = blur(base, 0.8)
    delta -= blur(base, 2.2)
    cap = 0.245 * (b - m) + 0.10 * dark_nearby * (m - (m if c is None else c))
    np.clip(delta, -cap, cap, out=delta)
    delta *= 1.0 - 0.15 * dark_nearby
    return base, delta, cv2.erode(guide, k3), cv2.dilate(guide, k3)


def auto_prepare(raw, strength=8, amount=0.8):
    """Automatically estimate all intensity references from this ROI alone."""
    clean = cv2.fastNlMeansDenoising(raw, None, strength, 7, 15)
    refs = _phase_reference(clean, allow_two=True)
    if refs is None:
        return clean, refs, 0
    result = phase_filter(raw, clean, refs, amount)
    # Drop unused black levels only. Translation never clips or changes a pairwise
    # difference, and needs no boundary feedback or fixed brightness targets.
    offset = int(result.min())
    if offset:
        result = result - offset
    return result, refs, offset


BEST = "정밀 최적 분석"
NLM = "유사 패턴 평균 (NLM)"
BILATERAL = "양방향 필터"
GUIDED = "가이드 필터"
SHORT = {PHASE_NAME: "소재 특화", NLM: "유사 패턴 평균", BILATERAL: "양방향 필터", GUIDED: "가이드 필터"}
GUIDE_LEVELS = (0.15, 0.25, 0.35, 0.45)
GUIDE_PASSES = (1, 2, 3)


def _noise_sigma(raw):
    """Robust high-frequency noise estimate, in 8-bit intensity units."""
    stencil = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    detail = cv2.filter2D(raw, cv2.CV_32F, stencil, borderType=cv2.BORDER_REFLECT_101)
    np.abs(detail, out=detail)
    return float(np.median(detail, overwrite_input=True)) / (6.0 * 0.67449)


def _guided_epsilon(sigma, strength):
    return max(1.0, (sigma * strength) ** 2)


def _guide_box(x):
    return cv2.boxFilter(x, -1, (7, 7), borderType=cv2.BORDER_REFLECT_101)


def _guide_start(raw, initial):
    p = raw.astype(np.float32)
    guide = cv2.GaussianBlur(p, (0, 0), initial, borderType=cv2.BORDER_REFLECT_101)
    mean = _guide_box(p)
    return p, guide, mean, *_guide_terms(p, guide, mean)


def _guide_terms(p, guide, mean):
    mu = _guide_box(guide)
    numerator = _guide_box(guide * p)
    numerator -= mu * mean
    variance = _guide_box(guide * guide)
    variance -= mu * mu
    np.maximum(variance, 0.0, out=variance)
    return mu, numerator, variance


def _guided_steps(raw, sigma, strength, passes, initial=2.0, check=None, *, start=None):
    """All strengths share the first guide and its moments. Subsequent fits are independent."""
    if start is None:
        p = raw.astype(np.float32)
        guide = cv2.GaussianBlur(p, (0, 0), initial, borderType=cv2.BORDER_REFLECT_101)
        mean = _guide_box(p)
    else:
        p, guide, mean = start[:3]
    epsilon = _guided_epsilon(sigma, strength)
    for step in range(passes):
        if check is not None:
            check()
        mu, num, var = start[3:] if not step and start is not None else _guide_terms(p, guide, mean)
        slope = num / (var + epsilon)
        del num, var
        new = _guide_box(slope)
        new *= guide
        slope *= mu
        del mu
        np.subtract(mean, slope, out=slope)
        new += _guide_box(slope)
        guide = new
        del slope
        yield np.uint8(np.clip(np.rint(guide), 0, 255))


def guided_filter(raw, strength=0.25, passes=2, amount=0.0, *, sigma=None):
    if passes not in GUIDE_PASSES or strength not in GUIDE_LEVELS:
        raise ValueError("가이드 강도 또는 반복 횟수를 확인하세요.")
    if sigma is None:
        sigma = _noise_sigma(raw)
    for clean in _guided_steps(raw, sigma, strength, passes):
        pass
    return boost(clean, amount)


def _raw_support(raw, refs, sigma):
    # Use non-overlapping source patches to check that the pilot did not
    # manufacture a third peak. No desired area fractions or absolute grey levels.
    c, m, b = refs
    if c is None or b - m < max(10.0, 0.55 * sigma) or m - c < max(14.0, 1.1 * sigma):
        return False
    blocks = cv2.blur(raw.astype(np.float32), (7, 7))[3:-3:7, 3:-3:7]
    # A smooth brightness ramp can have noisy histogram peaks. Demand
    # dark patches that actually transition to a nearby brighter region.
    dark = blocks < c + 0.30 * (m - c)
    nearby = cv2.dilate(blocks, np.ones((5, 5), np.uint8))
    transition = np.count_nonzero(dark & (nearby > m - 0.23 * (m - c)))
    return (
        transition >= max(3, 0.04 * np.count_nonzero(dark))
        and np.count_nonzero(abs(blocks - m) < 0.18 * (b - m)) >= 6
        and np.count_nonzero(abs(blocks - b) < 0.18 * (b - m)) >= 6
    )


FALLBACK = "선택 보류"


def _coherent(mask, minimum=5, maximum=None):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sizes = stats[:, cv2.CC_STAT_AREA]
    ok = sizes >= minimum
    if maximum is not None:
        ok &= sizes <= maximum
    ok[0] = False
    return ok[labels]


def _edge_strength(f, blurred=False):
    if not blurred:
        f = cv2.GaussianBlur(f, (5, 5), 0.85)
    # Use the same lane alignment as the score workspaces. Unaligned OpenCV
    # allocations can otherwise vary the last bit of the sharpness reference.
    dx, dy = _aligned_workspace(f.shape), _aligned_workspace(f.shape)
    cv2.Sobel(f, cv2.CV_32F, 1, 0, dst=dx, scale=0.125)
    cv2.Sobel(f, cv2.CV_32F, 0, 1, dst=dy, scale=0.125)
    return cv2.magnitude(dx, dy, dx)


def _spatial_reference(raw, *, pilot=None, sigma=0.0, stretch=False, upper=248):
    # One fixed support per ROI. Never use a candidate's own labels to score it.
    guide = cv2.GaussianBlur(raw if pilot is None else pilot, (7, 7), 0.85)
    if stretch:
        low, high = int(guide.min()), int(guide.max())
        scale = min(2.0, 255.0 / max(1, high - low))
        center = (low + high) * 0.5
        scaled = np.uint8(np.clip(np.rint((guide.astype(np.float32) - center) * scale + 127.5), 0, 255))
        anchors = phase_anchors(scaled)
        if anchors is None or anchors[0] is None:
            return None
        # Only the peak finder uses expanded contrast. Scores and output stay in native units.
        refs = tuple((v - 127.5) / scale + center for v in anchors)
    else:
        refs = phase_anchors(guide, upper)
    if refs is None or refs[0] is None:
        return None
    if pilot is not None and not _raw_support(raw, refs, sigma):
        return None
    c, m, b = refs
    cores = [
        _coherent(guide <= c + 0.12 * (m - c), 3),
        _coherent(abs(guide.astype(np.float32) - m) <= 0.14 * min(m - c, b - m)),
        _coherent(guide >= b - 0.13 * (b - m)),
    ]
    if any(np.count_nonzero(region) < 24 for region in cores):
        return None
    f = raw.astype(np.float32)
    if pilot is not None:
        # Use the raw spatial signal, independent of the regression, as the edge reference.
        f = cv2.GaussianBlur(f, (0, 0), 1.35)
    grad = _edge_strength(f)
    strong = grad > max(0.12 * (b - m), np.percentile(grad, 90))
    if np.count_nonzero(strong) < 32:
        return None
    # Retain small supported islands even if their class is dominated by larger grains.
    islands = [_coherent(cores[i], 3, 100) for i in (0, 2)]
    smooth = cv2.GaussianBlur(f, (5, 5), 0.85)
    return (
        refs,
        [prepare_core(mask) for mask in cores],
        [np.flatnonzero(mask) for mask in islands],
        np.flatnonzero(strong),
        grad[strong],
        smooth[strong],
    )


def _comparison_reference(raw, sigma, check, highlights=False):
    reference = _spatial_reference(raw)
    if reference is not None:
        return reference, "원본"
    if min(raw.shape) >= 32 and raw.size >= 4096 and sigma >= 1.0:
        check()
        pilot = next(_guided_steps(raw, sigma, 0.35, 1, initial=1.6))
        for stretch in (False, True):
            check()
            reference = _spatial_reference(raw, pilot=pilot, sigma=sigma, stretch=stretch)
            if reference is not None:
                # Reuse raw edges when both pilot and raw pixels resolve
                # the same modes. Stretch affects references, not the filters.
                refs = reference[0]
                gap = refs[2] - refs[1]
                if stretch and gap >= 1.8 * sigma:
                    clean = _spatial_reference(raw, sigma=sigma, stretch=True)
                    if (
                        clean is not None
                        and max(abs(x - y) for x, y in zip(clean[0], refs)) <= 0.15 * gap
                        and _raw_support(raw, clean[0], sigma)
                    ):
                        return clean, "저대비 보조 · 원본 경계 대조"
                return reference, "저대비 보조 · 기준 명암 확대" if stretch else "저대비 보조"
    if highlights:
        check()
        # Only after all established references fail. A bright tail alone is insufficient.
        ref = _spatial_reference(raw, upper=255)
        if ref is not None and 249 <= ref[0][2] <= 255 and _raw_support(raw, ref[0], sigma):
            _, mid, bright = ref[0]
            bright_pixels = np.count_nonzero(raw >= (mid + bright) / 2)
            clipped = np.count_nonzero(raw == 255)
            if bright_pixels and clipped < 0.5 * bright_pixels:
                return ref, f"고명도 보조 · 피크 {bright} · 전체 포화 {100 * clipped / raw.size:.2f}%"
    return None, "근거 부족"


def fallback_evidence(raw, clean, sigma, highlights, check):
    """Return a review note and only spatially corroborated intensity references."""
    check()
    if not highlights and raw.max() >= 249:
        extended = _spatial_reference(raw, upper=255)
        if extended is not None:
            refs = extended[0]
            _, mid, high = refs
            if high >= 249 and _raw_support(raw, refs, sigma):
                bright_count = np.count_nonzero(raw >= 0.5 * (mid + high))
                clipped = np.count_nonzero(raw == 255)
                if bright_count and clipped < min(0.35 * bright_count, 0.08 * raw.size):
                    return f"밝은 피크 {high} · 고명도 보조를 켜고 비교하세요.", None
                return "밝은 영역 포화 · Si 경계를 원본과 비교하세요.", None
    check()
    refs = _phase_reference(clean, allow_two=True)
    if refs is not None:
        _, mid, high = refs
        gap = high - mid
        if gap >= max(18, 1.2 * sigma):
            blocks = cv2.blur(raw.astype(np.float32), (7, 7))[3:-3:7, 3:-3:7]
            middle = np.abs(blocks - mid) < 0.18 * gap
            bright = (np.abs(blocks - high) < 0.18 * gap).astype(np.uint8)
            near = cv2.dilate(bright, np.ones((5, 5), np.uint8)) > 0
            if middle.sum() >= 12 and bright.sum() >= 8 and (middle & near).sum() >= 4:
                note = (
                    f"두 밝기 피크({mid}, {high})만 뚜렷합니다. C 분율과 어두운 경계를 확인하세요."
                    if refs[0] is None
                    else ""
                )
                return note, refs
    return "", None


def guard_deferred_dark_cut(base, refs):
    """Only rescue an automatic split that puts the middle mode in the dark class.
    Keep the second cut and all measured pixels. Never presume a zero C fraction.
    """
    if not base or not refs:
        return base
    dark, mid, high = refs
    lo, hi = base
    if not (mid < lo < hi <= high):
        return base
    # With a dark core, use the midpoint. Without one, retain only values
    # far enough below the middle mode to qualify as potential dark cores.
    cutoff = _dark_core_limit(mid, high) if dark is None else (dark + mid) / 2
    return max(1, min(mid - 1, round(cutoff))), hi


def _deferred_field(raw, check):
    """Fit two interior modes independently on alternate strips of an unresolved field."""
    if min(raw.shape) < 320:
        return None
    pilot = cv2.GaussianBlur(raw, (0, 0), 1.5)
    for axis in (0, 1):
        check()
        pairs = [_dominant_pair(band) for band in np.array_split(pilot, 10, axis=axis)]
        valid = np.asarray([p is not None for p in pairs])
        if valid.sum() < 9:
            continue
        v = np.asarray([p[:2] for p in pairs if p is not None], dtype=float)
        gaps = v[:, 1] - v[:, 0]
        if gaps.min() < 14 or v[:, 0].min() < 4 or gaps.max() > 2.25 * gaps.min():
            continue
        coord = np.column_stack((np.ones(10), (np.arange(10) - 4.5) / 10))[valid]
        folds = np.flatnonzero(valid) % 2
        fits, errors = [], []
        for j in (0, 1):
            train, test = folds == j, folds != j
            fit = np.linalg.lstsq(coord[train], v[train], rcond=None)[0]
            shift = fit[1]
            if (
                shift[0] * shift[1] <= 0
                or abs(shift[0]) < 0.13 * gaps.mean()
                or abs(shift.mean()) < 0.29 * gaps.mean()
            ):
                break
            error = np.abs(coord[test] @ fit - v[test])
            if np.any(error > np.maximum(2.0, 0.095 * gaps[test, None])):
                break
            if np.mean(error) > 0.25 * np.mean(abs(v[test] - fit[0])):
                break
            fits.append(fit)
            errors.append((float(np.mean(abs(v[test] - fit[0]))), float(error.mean())))
        if len(fits) == 2:
            params = (axis, *np.mean(fits, axis=0).ravel().tolist())
            before, after = np.mean(errors, axis=0)
            return dict(
                applied=True,
                model="strips",
                params=params,
                inliers=int(valid.sum()),
                total=10,
                before=float(before),
                after=float(after),
                reason="교차 검증한 두 밝기 피크 보정",
            )
    return None


def _map_deferred_field(raw, params, check):
    axis, mid, high, dm, dh = params
    coord = (np.arange(raw.shape[axis]) + 0.5) / raw.shape[axis] - 0.5
    if axis == 0:
        coord = coord[:, None]
    check()
    gap = high - mid
    local_mid = mid + dm * coord
    local_gap = gap + (dh - dm) * coord
    if local_mid.min() < 2 or local_gap.min() < 10:
        return None
    # Scale from black below the middle mode to avoid clipping genuine dark cores.
    mapped = np.where(raw < local_mid, raw * (mid / local_mid), (raw - local_mid) * (gap / local_gap) + mid)
    np.rint(mapped, out=mapped)
    if np.count_nonzero((mapped < 0) | (mapped > 255)) > 0.001 * raw.size:
        return None
    return np.clip(mapped, 0, 255).astype(np.uint8)


def _dominant_pair(image):
    """Two supported modes in a mildly smoothed 8-bit intensity histogram."""
    h = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    h = cv2.GaussianBlur(h[None, :], (0, 0), 0.95, borderType=cv2.BORDER_REPLICATE)[0]
    peaks = np.flatnonzero((h[1:-1] >= h[:-2]) & (h[1:-1] > h[2:])) + 1
    peaks = [int(k) for k in peaks if h[k] >= 0.075 * h.max()]
    peaks.sort(key=lambda k: -h[k])
    if not peaks:
        return None
    second = next((k for k in peaks if abs(k - peaks[0]) >= 7), None)
    if second is None:
        return None
    mid, high = sorted((peaks[0], second))
    if h[mid : high + 1].min() > 0.96 * min(h[mid], h[high]):
        return None
    return mid, high, h


def guard_unresolved_modes(raw, clean, base, check, field=None):
    """Protect only failed searches, without promoting them to automatic acceptance."""
    if not base or raw.size < 16384 or min(raw.shape) < 96:
        return base, ""
    pair = _dominant_pair(clean)
    if pair is None:
        return base, ""
    mid, high, h = pair
    gap = high - mid
    dark_scene = 3 <= mid < 20 and gap >= 12 and high < 80
    narrow = 7 <= gap < 18 and mid >= 24
    drift = (
        field is not None
        and gap >= 14
        and (base[0] > mid - 0.28 * gap or abs(base[1] - 0.5 * (mid + high)) > 0.24 * gap)
    )
    if not dark_scene and not narrow and not drift:
        return base, ""
    check()
    pilot = cv2.GaussianBlur(raw, (0, 0), 1.65)
    ref = _dominant_pair(pilot)
    if ref is None or max(abs(ref[0] - mid), abs(ref[1] - high)) > max(2, 0.18 * gap):
        return base, ""
    # Both populations must occur within the same neighborhoods across the field.
    blocks = cv2.blur(raw.astype(np.float32), (5, 5))[2::5, 2::5]
    y, x = blocks.shape
    blocks = blocks[: y // 4 * 4, : x // 4 * 4].reshape(4, y // 4, 4, x // 4)
    hit = np.ones((4, 4), dtype=bool)
    for peak in (mid, high):
        hit &= (np.abs(blocks - peak) < gap * 0.23).mean(axis=(1, 3)) > 0.035
    if np.count_nonzero(hit) < 10:
        return base, ""
    lo, hi = base
    new_hi = (mid + high + 1) // 2
    if dark_scene or drift:
        # At very low exposure there may be no distinguishable third population.
        new_lo = max(1, min(lo, int(round(mid * 0.50))))
        if drift:
            return (new_lo, new_hi), f"위치별 밝기 보정 · 두 피크 {mid}, {high} · C 구분 한계"
        return (new_lo, new_hi), f"저노출 · 두 피크 {mid}, {high} · C 구분 한계"
    valley = mid - max(6, gap)
    if valley < 4:
        return base, ""
    dark = int(np.argmax(h[:valley]))
    supported = (
        2 <= dark < valley - 1
        and h[dark] >= 0.0003 * raw.size
        and np.count_nonzero(blocks < valley - 1) >= 8
    )
    if not mid - 2 * gap <= lo < mid - 0.35 * gap:
        lo = round((dark + mid) / 2) if supported else max(1, mid - max(12, gap))
    if abs(hi - (mid + high) / 2) > 0.21 * gap:
        hi = (mid + high) // 2
    if (lo, hi) == tuple(base) or lo >= mid or hi <= mid:
        return base, ""
    return (lo, hi), f"저대비 · 두 피크 {mid}, {high} 기준 보정 · C 후보 확인"


def refine_deferred(raw, clean, base, balance, check):
    """Keep the unresolved status. Only reconstruct a supported brightness boundary."""
    if base and balance:
        model = _deferred_field(raw, check)
        if model:
            mapped = _map_deferred_field(raw, model["params"], check)
            if mapped is not None:
                check()
                trial = cv2.fastNlMeansDenoising(mapped, None, 8, 7, 15)
                check()
                cuts, note = guard_unresolved_modes(mapped, trial, base, check, model)
                if note:
                    return trial, cuts, note, model
    cuts, note = guard_unresolved_modes(raw, clean, base, check)
    return clean, cuts, note, None


def _phase_reference(clean, upper=248, *, allow_two=False):
    refs = phase_anchors(clean, upper)
    if refs is not None and refs[0] is not None:
        return refs
    blurred = phase_anchors(cv2.GaussianBlur(clean, (5, 5), 0.9), upper)
    if blurred is not None and blurred[0] is not None:
        return blurred
    # The manual filter can enhance two known peaks. The grid still needs three.
    return (refs or blurred) if allow_two else None


def _paired_modes(tile, *, highlights=False):
    """Find two prevalent, separated interior brightness peaks, independent of area ratio."""
    counts = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
    hist = cv2.GaussianBlur(counts[None, :], (0, 0), 1.4, borderType=cv2.BORDER_REFLECT)[0]
    peaks = np.flatnonzero((hist[1:-1] > hist[:-2]) & (hist[1:-1] >= hist[2:])) + 1
    if highlights and hist[255] > hist[254]:
        peaks = np.append(peaks, 255)
    upper = 255 if highlights else 243
    peaks = [i for i in peaks if 12 <= i <= upper and hist[i] >= 0.09 * hist.max()]
    if len(peaks) < 2:
        return None
    peaks.sort(key=lambda i: -hist[i])
    for j in peaks[1:]:
        lo, hi = sorted((peaks[0], j))
        if hi - lo < 14 or hist[lo : hi + 1].min() > 0.73 * min(hist[lo], hist[hi]):
            continue
        if hi > 243 and counts[255] >= 0.5 * counts[(lo + hi + 1) // 2 :].sum():
            # Do not substitute the dark and middle phases for this saturated pair.
            return None
        k = np.array([lo, hi])
        # The curvature at a maximum is negative. Never replace it with a positive epsilon.
        # At 255 the peak is censored, so no right-hand sample or extrapolation exists.
        safe = np.minimum(k, 254)
        curvature = hist[safe - 1] + hist[safe + 1] - 2 * hist[safe]
        delta = np.divide(
            0.5 * (hist[safe - 1] - hist[safe + 1]),
            curvature,
            out=np.zeros(2),
            where=(k < 255) & (curvature < 0),
        )
        return k + np.clip(delta, -0.5, 0.5)
    return None


def _drift_tiles(raw, check, *, highlights=False):
    h, w = raw.shape
    ny, nx = min(10, h // 64), min(10, w // 64)
    trend = dict(applied=False, reason="분석 영역이 작음", tiles=0, total=nx * ny)
    if min(ny, nx) < 4:
        return trend
    guide = cv2.GaussianBlur(raw, (0, 0), 1.3)
    ys = np.linspace(0, h, ny + 1, dtype=int)
    xs = np.linspace(0, w, nx + 1, dtype=int)
    rows = []
    for iy, (y0, y1) in enumerate(zip(ys, ys[1:])):
        check()
        for ix, (x0, x1) in enumerate(zip(xs, xs[1:])):
            pair = _paired_modes(guide[y0:y1, x0:x1], highlights=highlights)
            if highlights and pair is not None and pair[1] > 243:
                tile = raw[y0:y1, x0:x1]
                if np.count_nonzero(tile == 255) >= 0.5 * np.count_nonzero(tile >= pair.mean()):
                    continue
            if pair is not None:
                rows.append(((x0 + x1) / (2 * w) - 0.5, (y0 + y1) / (2 * h) - 0.5, *pair, (ix + iy) % 2))
    trend.update(tiles=len(rows), reason="두 밝기 피크의 공간 근거 부족")
    if len(rows) < max(14, 0.50 * nx * ny):
        return trend
    data = np.asarray(rows)
    xy, values = data[:, :2], data[:, 2:4]

    def covers(mask):
        x, y = xy[mask].T
        return all(np.any((i * x > 0.17) & (j * y > 0.17)) for i in (-1, 1) for j in (-1, 1))

    def fit(mask):
        # Fit the middle and bright modes separately, removing inconsistent peak pairs together.
        design = np.column_stack((np.ones(len(xy)), xy))
        keep = mask.copy()
        for _ in range(3):
            if np.sum(keep) < 0.70 * np.sum(mask) or not covers(keep):
                return None
            beta = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
            err = np.max(abs(values - design @ beta), axis=1)
            keep = mask & (err <= max(2.0, 3.0 * np.median(err[keep])))
        if not covers(keep) or np.sum(keep) < 0.70 * np.sum(mask):
            return None
        return np.linalg.lstsq(design[keep], values[keep], rcond=None)[0], keep

    result = fit(np.ones(len(rows), bool))
    if result is None:
        return trend
    beta, keep = result
    center = beta[0]
    gap = center[1] - center[0]
    slopes = beta[1:]
    # Do not follow a change in abundance of one constituent or noise along the weaker axis.
    active = (np.min(abs(slopes), axis=1) >= max(5.0, 0.20 * gap)) & (np.prod(slopes, axis=1) > 0)
    trend.update(inliers=int(keep.sum()), reason="공통 밝기 편차가 작거나 불일치")
    if gap < 14 or min(center) < 12 or not active.any():
        return trend
    if np.min(np.sum(abs(slopes[active]), axis=0)) < max(9.0, 0.36 * gap):
        return trend

    def coefficients(params, gain):
        intercept = params[0]
        unit = intercept if gain else np.ones(2)
        slope = np.mean(params[1:] / unit, axis=1) * active
        return slope, unit

    # Predict alternating held-out tiles in both directions, in native 8-bit units.
    errors = [[], [], []]
    partial = {f: [[], []] for f in (0.75, 0.5, 0.25)}
    for fold in (0, 1):
        test = data[:, 4] == fold
        if not test.any() or not covers(test):
            return trend
        training = fit(~test)
        if training is None:
            return trend
        params = training[0]
        if np.min(params[0]) < 12:
            return trend
        target = values[test] - params[0]
        errors[0].extend(np.max(abs(target), axis=1))
        for index, gain in enumerate((False, True), 1):
            slope, unit = coefficients(params, gain)
            predicted = (xy[test] @ slope)[:, None] * unit
            errors[index].extend(np.max(abs(target - predicted), axis=1))
            for f, pair in partial.items():
                pair[index - 1].extend(np.max(abs(target - f * predicted), axis=1))
    # A clipped loss limits the influence of unmatched local peaks, not the final pixel values.
    loss = [float(np.mean(np.minimum(e, 0.55 * gap))) for e in errors]
    gain = loss[2] < loss[1]
    residual = min(loss[1:])
    slope, unit = coefficients(beta, gain)
    trend.update(
        reason="검증 영역의 개선 부족",
        model="gain" if gain else "offset",
        x=float(slope[0]),
        y=float(slope[1]),
        before=loss[0],
        after=residual,
    )
    if residual > 0.30 * loss[0] or residual > 0.14 * gap or loss[0] - residual < 1.8:
        return trend
    if np.max(abs(slopes[active] - slope[active, None] * unit)) > 0.15 * gap:
        return trend
    # An abrupt scan step can mimic a global slope. Require the common
    # brightness trend to continue within both halves of each fitted axis.
    observed = np.mean((values - center) / unit, axis=1)
    for axis in np.flatnonzero(active):
        coord = xy[:, axis]
        other = 1 - axis
        local = observed - xy[:, other] * slope[other]
        for half in (coord < 0, coord >= 0):
            use = half & keep
            positions = np.unique(coord[use])
            if len(positions) < 2 or np.ptp(positions) < 0.14:
                trend["reason"] = "부분 영역의 밝기 변화 근거 부족"
                return trend
            medians = [np.median(local[use & (coord == p)]) for p in positions]
            centered = positions - positions.mean()
            fraction = (centered @ medians) / (centered @ centered) / slope[axis]
            if not 0.30 <= fraction <= 1.75:
                trend["reason"] = "부분 영역의 밝기 변화 불일치"
                return trend
    if np.sum(abs(slope)) * 0.5 > (0.32 if gain else 38.0):
        trend["reason"] = "추정 보정 폭 과다"
        return trend
    trend["partial_errors"] = {
        str(f): float(np.mean(np.minimum(pair[int(gain)], 0.55 * gap))) for f, pair in partial.items()
    }
    trend["reason"] = ""
    return trend


def _balance_roi(raw, check, *, highlights=False):
    trend = _drift_tiles(raw, check)
    # Retry only if normal peak coverage was insufficient. Do not override a good fit.
    if highlights and trend["total"] >= 16 and trend["tiles"] < max(14, 0.5 * trend["total"]):
        extended = _drift_tiles(raw, check, highlights=True)
        if not extended["reason"] and extended["tiles"] > trend["tiles"]:
            trend = extended
            trend["highlights"] = True
    if trend["reason"]:
        return raw, trend
    balanced, clipped = _apply_field(raw, trend, check)
    trend["clipped"] = clipped
    if clipped > 0.0005 * raw.size:
        trend["reason"] = "보정 시 명암 범위 초과"
        return raw, trend
    return balanced, trend


def _apply_field(raw, trend, check):
    # Coordinates are pixel centers in the selected ROI, normalized to [-.5, .5].
    h, w = raw.shape
    x = ((np.arange(w, dtype=np.float32) + 0.5) / w - 0.5) * trend["x"]
    y = ((np.arange(h, dtype=np.float32) + 0.5) / h - 0.5) * trend["y"]
    balanced = np.empty_like(raw)
    clipped = 0
    for j in range(0, h, 128):
        check()
        block = raw[j : j + 128]
        delta = x[None, :] + y[j : j + 128, None]
        mapped = block / (1.0 + delta) if trend["model"] == "gain" else block - delta
        np.rint(mapped, out=mapped)
        clipped += int(np.count_nonzero((mapped < 0) | (mapped > 255)))
        balanced[j : j + 128] = np.clip(mapped, 0, 255)
    return balanced, clipped


def _rebalance(raw, trend, strength, check):
    """Re-map a fitted field from raw, never from a previous trial."""
    h, w = raw.shape
    x = ((np.arange(w) + 0.5) / w - 0.5) * trend["x"] * strength
    y = ((np.arange(h) + 0.5) / h - 0.5) * trend["y"] * strength

    def block(j):
        check()
        f = raw[j : j + 128]
        delta = y[j : j + 128, None] + x[None, :]
        return f / (1.0 + delta) if trend["model"] == "gain" else f - delta

    lo, hi = np.inf, -np.inf
    for j in range(0, h, 128):
        z = block(j)
        lo, hi = min(lo, float(z.min())), max(hi, float(z.max()))
    scale = min(1.0, 255.0 / max(1.0, hi - lo))
    if scale < 0.9:
        return None
    intercept = max(-lo * scale, min(0.0, 255.0 - hi * scale))
    result = np.empty_like(raw)
    for j in range(0, h, 128):
        result[j : j + 128] = np.clip(np.rint(block(j) * scale + intercept), 0, 255)
    return result, scale, intercept


def reference_warning(refs, bounds, offset=0):
    """Compare thresholds and anchors in the same (unshifted) coordinate system."""
    if refs is None:
        return "검토 필요 · 두 주된 상의 분리가 불확실합니다. 노이즈만 줄였습니다."
    c, m, b = refs
    if c is None:
        return "검토 필요 · 두 상만 보정했습니다. 어두운 상의 근거가 부족해 C 분율을 확인하세요."
    lo, hi = (t + offset for t in bounds)
    if not c < lo <= m < hi <= b:
        return "검토 필요 · 자동 추정한 상과 현재 경계가 맞지 않습니다."
    if min((lo - c) / (m - c), (m - lo) / (m - c), (hi - m) / (b - m), (b - hi) / (b - m)) < 0.18:
        return "경계 근접 · 일부 대표 밝기가 분류 경계에 가깝습니다."
    return ""


def _manual_filter(cropped, kind, strength, passes, amount):
    refs, offset, sigma = None, 0, None
    if kind == GUIDED:
        sigma = _noise_sigma(cropped)
        result = guided_filter(cropped, strength, passes, amount, sigma=sigma)
    elif kind == PHASE_NAME:
        result, refs, offset = auto_prepare(cropped, strength, amount)
    else:
        if kind == BILATERAL:
            clean = cv2.bilateralFilter(cropped, 5, strength, 2)
        elif kind == NLM:
            clean = cv2.fastNlMeansDenoising(cropped, None, strength, 7, 15)
        else:
            raise ValueError("알 수 없는 전처리 방법")
        result = boost(clean, amount)
    return result, refs, offset, sigma
