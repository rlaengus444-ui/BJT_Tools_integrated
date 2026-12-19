from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np

from semkit.evidence import (
    _paired_indices,
    dark_edge_note,
    estimate_field,
    map_planes,
    protect_sparse_bright,
    provisional,
    replay_provisional,
    spatial_sites,
    unsupported_shadows,
)
from semkit.filters import (
    BILATERAL,
    FALLBACK,
    GUIDE_LEVELS,
    GUIDE_PASSES,
    GUIDED,
    NLM,
    PHASE_NAME,
    SHORT,
    _apply_field,
    _balance_roi,
    _boost_planes,
    _comparison_reference,
    _edge_strength,
    _guide_start,
    _guided_epsilon,
    _guided_steps,
    _map_deferred_field,
    _noise_sigma,
    _phase_planes,
    _phase_reference,
    _raw_support,
    _rebalance,
    fallback_evidence,
    guard_deferred_dark_cut,
    refine_deferred,
)
from semkit.kernel import (
    NLM_LEVELS,
    _grid_histogram,
    _GridSearch,
    crossing_counts,
    fused_nlm,
    gather_core,
    gradient_at_edges,
    render_candidate,
    render_pack,
    smooth_scores,
)
from semkit.recovery import (
    BoundaryOptions,
    _finish_precision,
    _restore_blurred,
    restore_review_ridges,
)
from semkit.shading import map_shading
from semkit.thresholds import (
    calculate_histogram_valley_thresholds,
)


def _nested_histograms(z):
    """Count each pixel once, adding disjoint border strips to the inner crop."""
    h, w = z.shape
    p = max(1, min(h, w) // 32)
    hist = _grid_histogram(z[p:-p, p:-p])
    inside = [hist]
    for pad in (max(1, p // 2), 0):
        if pad < p:
            hist = (
                hist
                + _grid_histogram(z[pad:p, pad : w - pad])
                + _grid_histogram(z[h - p : h - pad, pad : w - pad])
                + _grid_histogram(z[p : h - p, pad:p])
                + _grid_histogram(z[p : h - p, w - p : w - pad])
            )
        inside.append(hist)
        p = pad
    return inside[::-1]


def _nested_check(z, shift, refs, accelerator=None, retry=None):
    # Recompute original automatic thresholds on nested crops of the SAME candidate.
    histograms = _nested_histograms(z)
    hist = histograms[-1]
    thresholds = []
    c, m, s = refs
    # A high black floor can cause a virtual zero peak to replace a real one.
    # Retry only a dark cut overlapping the independently measured SiC core.
    for counts in histograms:
        cut = calculate_histogram_valley_thresholds(counts, 255, accelerator=accelerator)
        if retry is not None and cut is not None and cut[0] >= m - 0.14 * min(m - c, s - m):
            revised = calculate_histogram_valley_thresholds(
                counts, 255, accelerator=accelerator, supported=refs
            )
            if revised is not None and revised != cut:
                retry["floor_check"] = True
                cut = revised
        if cut is None:
            return None, 1.0, "경계 없음"
        thresholds.append(cut)
    a, b = thresholds[0]
    # All valid cut pairs straddle the middle reference, so their middle
    # intervals intersect. Counts of unions and differences need only a CDF.
    cumulative = hist.cumsum()
    total = int(cumulative[-1])
    a0, b0 = int(cumulative[a - 1]), int(cumulative[b - 1])
    c, m, s = refs
    drift = 0.0
    for j, pair in enumerate(thresholds):
        lo, hi = pair
        if not c < lo + shift <= m < hi + shift <= s:
            return (a, b), 1.0, ("부분 영역 " if j else "") + "상 기준 불일치"
        left, right = int(cumulative[lo - 1]), int(cumulative[hi - 1])
        union_dark = max(a0, left)
        union_middle = max(b0, right) - min(a0, left)
        union_light = total - min(b0, right)
        if not union_dark or not union_middle or not union_light:
            return (a, b), 1.0, "공통 영역에 상이 없음"
        dl, dr = abs(left - a0), abs(right - b0)
        drift = max(drift, dl / union_dark, (dl + dr) / union_middle, dr / union_light)
    return (a, b), drift, "" if drift <= 0.35 else "영역에 따라 분류 급변"


def _score_candidate(z, shift, reference, accelerator=None, batch=False, retry=None):
    refs, cores, islands, edge, original_gradient, guide = reference
    pair, drift, reason = _nested_check(z, shift, refs, accelerator, retry)
    if pair is None or (batch and reason):
        return dict(score=None, reason=reason)
    a, b = pair
    buffers = accelerator.buffers if accelerator is not None else None
    f = buffers[0] if buffers is not None else np.empty_like(z, dtype=np.float32)
    c, m, s = refs
    lo, hi = a + shift, b + shift
    mu, sd = np.empty(3, np.float32), np.empty(3, np.float32)
    agree = [0.0] * 3
    retained = [0.0] * 2
    # Each core has integer intensities. A strict 'greater' comparison for
    # the bright phase becomes the complement of a 'below' count.
    c_floor = int(np.ceil(np.float32((c + m) * 0.5)))
    s_floor = int(np.floor(np.float32((m + s) * 0.5))) + 1
    for i, mask in enumerate(cores):
        first, second = ((lo, c_floor), (lo, hi), (hi, s_floor))[i]
        values, x, y = gather_core(z, mask, f, shift, first, second)
        n = values.size
        if i == 0:
            agree[i] = x / n
            retained[0] = y / n
        elif i == 1:
            agree[i] = (y - x) / n
        else:
            agree[i] = (n - x) / n
            retained[1] = (n - y) / n
        mu[i] = values.mean()
        values -= mu[i]
        np.square(values, out=values)
        sd[i] = np.sqrt(values.mean())
        del values
    gap = np.maximum(0, np.diff(mu))
    sep = np.mean(gap / (gap + sd[:-1] + sd[1:] + 1.0))
    tiny = [
        np.count_nonzero(z.ravel()[islands[0]] < a) / islands[0].size if islands[0].size else None,
        np.count_nonzero(z.ravel()[islands[1]] >= b) / islands[1].size if islands[1].size else None,
    ]
    if not reason and (
        min(agree) < 0.85 or min(retained) < 0.90 or any(v is not None and v < 0.75 for v in tiny)
    ):
        reason = "작은 구조 또는 상 내부 손실"
    if batch and reason:
        return dict(score=None, reason=reason)
    if buffers is None:
        np.copyto(f, z)
        if shift:
            f += shift
        smooth = cv2.GaussianBlur(f, (5, 5), 0.85)
        gradient = _edge_strength(smooth, blurred=True).ravel()[edge]
    else:
        _, smooth, dy = buffers
        smooth_scores(z, shift, f, smooth)
        # f is no longer needed after smoothing. Reuse it for dx and magnitude.
        gradient = gradient_at_edges(smooth, edge, f, dy, accelerator)
    ratio = gradient / np.maximum(original_gradient, 1.0)
    sharp = float(np.mean(np.minimum(ratio / 1.3, 1.0)))
    deviation = abs(smooth.ravel()[edge] - guide) / (s - m)
    fidelity = np.mean(np.clip(1.0 - 2 * deviation, 0.0, 1.0))
    if not reason and (fidelity < 0.65 or np.mean(ratio > 2.0) > 0.10):
        reason = "경계 변형 과다"
    uniform = np.mean(1.0 / (1.0 + sd / (0.15 * min(m - c, s - m))))
    shape = 0.4 * fidelity + 0.4 * np.mean(agree) + 0.2 * min([1.0] + [v for v in tiny if v is not None])
    parts = [float(v) for v in (sep, uniform, sharp, shape, 1.0 - drift)]
    score = float(np.dot(parts, _PRIMARY_WEIGHTS))
    if not np.isfinite(score):
        return dict(score=None, reason="계산 불가")
    return dict(
        score=round(score, 2),
        parts=parts,
        reason=reason,
        bounds=pair,
        agreement=agree,
        small=tiny,
        retained=retained,
        drift=drift,
    )


BILATERAL_LEVELS = (10, 15, 20, 25, 30)
SHARP_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
GRID_SIZE = (2 * len(NLM_LEVELS) + len(BILATERAL_LEVELS) + len(GUIDE_LEVELS) * len(GUIDE_PASSES)) * len(
    SHARP_LEVELS
)


def _strength_name(kind):
    if kind == GUIDED:
        return "k"
    return "sigmaColor" if kind == BILATERAL else "h"


_PRIMARY_WEIGHTS = (30, 20, 20, 20, 10)
_EDGE_WEIGHTS = (25, 15, 10, 20, 10, 15, 5)


def _merit(report):
    # Scores in the exported report are for display. In close calls tiny
    # changes across the rounding boundary must not turn a win into a tie.
    values = report["parts"]
    if "original_score" in report and report.get("boundary"):
        return float(np.dot(values + report["boundary"], _EDGE_WEIGHTS))
    return float(np.dot(values, _PRIMARY_WEIGHTS))


def _rank(report):
    # Keep tie resolution independent of loop ordering.
    return (
        -_merit(report),
        report["change"],
        report["sharpen"],
        report.get("iterations") or 0,
        report["strength"],
    )


def _edge_probes(raw, refs, noise):
    """Sample phase transitions once, independently of all candidate masks."""
    if min(raw.shape) < 16:
        return None, None
    c, mid, bright = refs
    probes = []
    smooth = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 0.92)
    for low, high in ((c, mid), (mid, bright)):
        hits = []
        gap = high - low
        for axis in (0, 1):
            a = smooth.T if axis else smooth
            count = (a.shape[0] // 3) & ~1
            rows = _paired_indices(a.shape[0], count, 3)
            a = a[rows]
            diff = np.diff(a, axis=1)
            mag = np.abs(diff)
            y, x = np.where(
                (mag >= max(0.09 * gap, 0.32 * noise, 2.0))
                & (mag == cv2.dilate(mag, np.ones((1, 7), np.uint8)))
            )
            valid = (x >= 3) & (x + 4 < a.shape[1])
            x, y = x[valid], y[valid]
            sign = np.sign(diff[y, x]).astype(np.int32)
            start = x + (sign < 0)
            # Both sides need local support. Isolated noise and a bright step
            # between different phases cannot become carbon reference points.
            left = a[y, start - 2 * sign]
            right = a[y, start + 3 * sign]
            ok = (
                (right - left > max(0.45 * gap, 1.5 * noise))
                & (abs(left - low) < 0.35 * gap)
                & (abs(right - high) < 0.35 * gap)
                & (abs(left - a[y, start - sign]) < 0.28 * gap)
                & (abs(right - a[y, start + 2 * sign]) < 0.28 * gap)
                & (left > 0)
                & (right < 255)
            )
            u, v = rows[y[ok]], start[ok]
            pos = v * raw.shape[1] + u if axis else u * raw.shape[1] + v
            step = sign[ok] * (raw.shape[1] if axis else 1)
            hits.append(pos[:, None] + step[:, None] * np.arange(-2, 4))
        # Use every supported crossing on normal BED fields. On much larger
        # ROIs cap each direction independently using geometric coordinates.
        complete = []
        for axis, loc in enumerate(hits):
            if len(loc) > 32768:
                start = np.minimum(loc[:, 2], loc[:, 3])
                loc = loc[spatial_sites(start, raw.shape, 32768, axis)]
            complete.append(loc)
        probes.append(np.vstack(complete) if sum(map(len, complete)) >= 32 else None)
    # Keep both directions for the separate check of the bright threshold.
    return probes, complete


def _boundary_scores(z, pair, probes):
    scores = []
    for k, (indices, threshold) in enumerate(zip(probes, pair)):
        counts = crossing_counts(z, indices, pair, k)
        if counts is not None:
            full, middle, supported = counts
            n = len(indices)
            scores.append(0.5 * (full / (6 * n)) + 0.3 * (middle / (2 * n)) + 0.2 * (supported / (3 * n)))
            continue
        sample = z.ravel()[indices]
        side = sample >= threshold
        # Agreement on both sides, with greater weight on the two closest pixels.
        correct = side == np.array([False, False, False, True, True, True])
        support = (sample[:, :3] < pair[1]) if k else (sample[:, 3:] >= pair[0])
        if k:
            support &= sample[:, :3] >= pair[0]
        else:
            support &= sample[:, 3:] < pair[1]
        score = 0.5 * correct.mean() + 0.3 * correct[:, 2:4].mean() + 0.2 * support.mean()
        scores.append(float(score))
    return scores


def _upper_evidence(z, indices, pair, refs, shift):
    """Cross-check the bright cut along two independent scan directions."""
    if indices is None or min(map(len, indices)) < 64:
        return None
    mid, high = np.array(refs[1:]) - shift
    gap = high - mid
    if gap < 12:
        return None
    before = pair[1]
    transitions = [z.ravel()[idx] for idx in indices]
    halves = [data[:, 2:4].astype(np.float32) for data in transitions]

    # Separation must improve on both halves. Never infer a new threshold
    # from the area of any class or the expected amount of silicon.
    def separation(block, cut):
        return float(np.mean(block[:, 1] >= cut) - np.mean(block[:, 0] >= cut))

    centers = [float(np.median(block.mean(axis=1))) for block in halves]
    if abs(centers[0] - centers[1]) > max(1.5, 0.07 * gap):
        return None
    center = float(np.median(np.concatenate([block.mean(axis=1) for block in halves])))
    if not mid + 0.32 * gap <= center <= high - 0.32 * gap:
        return None
    target = int(np.floor(center)) + 1
    if target == before:
        return None
    improvements = [separation(b, target) - separation(b, before) for b in halves]
    if min(improvements) < 0.008:
        return None
    # A perfect 6-sample transition contains three pixels on either side.
    # Only a bias in the same direction on both halves can move a sharp cut.
    bias = min(
        float(np.mean(((data >= before).sum(1) - 3) * np.sign(target - before))) for data in transitions
    )
    return dict(
        target=target,
        support=sum(map(len, halves)),
        gain=min(improvements),
        spread=abs(centers[0] - centers[1]),
        bias=bias,
    )


def _replay_candidate(raw, key, record, sigma, check, upper=248, *, previous=None):
    check()
    h = record["strength"]
    if key == GUIDED:
        steps = _guided_steps(raw, sigma, h, record["iterations"], check=check)
        for clean in steps:
            pass
    elif key == BILATERAL:
        clean = cv2.bilateralFilter(raw, 5, h, 2)
    elif previous is not None and h in NLM_LEVELS:
        clean = previous[NLM_LEVELS.index(h)]
    else:
        clean = cv2.fastNlMeansDenoising(raw, None, h, 7, 15)
    planes = (
        _phase_planes(raw, clean, _phase_reference(clean, upper))
        if key == PHASE_NAME
        else _boost_planes(clean)
    )
    check()
    return _subtract_offset(render_candidate(planes, record["sharpen"]), record["offset"])


@dataclass(frozen=True)
class FilterRecipe:
    """Reproduce the exact winning filter without retaining the grid or any image buffers."""

    method: str
    bounds: tuple
    strength: float | None = None
    iterations: int | None = None
    sharpen: float = 0.0
    offset: int = 0
    sigma: float = 0.0
    peak_limit: int = 248
    field: tuple | None = None
    recovery_refs: tuple | None = None
    provisional_params: tuple | None = None
    rotate_cw: bool = False

    @classmethod
    def capture(cls, winner, item, refs, offset, bounds):
        record = item.get("balance", {})
        correction = None
        if record.get("applied"):
            model = record["model"]
            correction = (
                (model, *record["params"])
                if "params" in record
                else (model, record["x"], record["y"], record.get("strength"))
            )
        if winner == FALLBACK:
            evidence = item.get("provisional")
            params = tuple(evidence[k] for k in ("sigma", "ratio", "shift")) if evidence else None
            if params and evidence.get("spatial_fit"):
                params += tuple(evidence["spatial_fit"])
            return cls(
                winner,
                tuple(bounds),
                field=correction,
                rotate_cw=bool(record.get("rotate_cw")),
                provisional_params=params,
                sigma=evidence["sigma"] if params else 0.0,
                recovery_refs=(0, evidence["mid"], evidence["high"])
                if evidence and evidence.get("ridge_pixels")
                else None,
            )
        return cls(
            method=winner,
            bounds=tuple(bounds),
            strength=item["strength"],
            iterations=item.get("iterations"),
            sharpen=item["sharpen"],
            offset=offset,
            sigma=item["noise_sigma"],
            peak_limit=item["peak_limit"],
            field=correction,
            rotate_cw=bool(record.get("rotate_cw")),
            recovery_refs=tuple(refs) if item["recovery"]["applied"] else None,
        )

    def apply(self, raw, check):
        check()
        if self.rotate_cw:
            out = self._process(np.ascontiguousarray(np.rot90(raw, -1)), check)
            return np.ascontiguousarray(np.rot90(out))
        return self._process(raw, check)

    def _process(self, raw, check):
        if self.field:
            model, *values = self.field
            if model == "planes":
                raw = map_planes(raw, values, check)
            elif model == "surface":
                raw = map_shading(raw, values, check)
            elif model == "strips":
                raw = _map_deferred_field(raw, values, check)
            elif model in ("gain", "offset"):
                x, y, factor = values
                field = dict(model=model, x=x, y=y)
                if factor is None:
                    raw, _ = _apply_field(raw, field, check)
                else:
                    mapped = _rebalance(raw, field, factor, check)
                    raw = mapped[0] if mapped is not None else None
            else:
                raise ValueError("지원하지 않는 위치별 보정 방식입니다.")
            if raw is None:
                raise ValueError("처음 측정한 밝기 보정을 재현할 수 없습니다.")
        if self.method == FALLBACK:
            if self.provisional_params is not None:
                z = replay_provisional(raw, self.provisional_params, check)
                if self.recovery_refs:
                    return _restore_blurred(
                        raw, z, self.recovery_refs, self.sigma, 0, self.bounds, check, ridge_only=True
                    )
                return z
            return cv2.fastNlMeansDenoising(raw, None, 8, 7, 15)
        params = dict(
            strength=self.strength, iterations=self.iterations, sharpen=self.sharpen, offset=self.offset
        )
        z = _replay_candidate(raw, self.method, params, self.sigma, check, self.peak_limit)
        if self.recovery_refs:
            z = _restore_blurred(raw, z, self.recovery_refs, self.sigma, self.offset, self.bounds, check)
        return z


def _subtract_offset(rendered, offset):
    """Saturate if a replay rounds an intensity below the original minimum."""
    if not 0 <= offset <= 255:
        raise ValueError("밝기 이동량 범위 오류")
    if offset:
        np.maximum(rendered, offset, out=rendered)
        rendered -= offset
    return rendered


def report_metadata(reports, winner):
    """Use the selected candidate where available. A fallback shares the run-level metadata."""
    if winner in reports:
        return reports[winner]
    return next((reports[key] for key in SHORT if key in reports), {})


def recovery_record(reports, winner):
    item = report_metadata(reports, winner)
    if winner == FALLBACK:
        return item.get("provisional", {}).get("recovery")
    return item.get("recovery")


def _score_contributions(item):
    if not item.get("parts"):
        return [None] * 7
    edge = item.get("boundary")
    if edge:
        return [round(v * w, 3) for v, w in zip(item["parts"] + edge, _EDGE_WEIGHTS)]
    return [round(v * w, 3) for v, w in zip(item["parts"], _PRIMARY_WEIGHTS)] + [None, None]


def _weak_bright_gap(refs, sigma):
    return refs[2] - refs[1] <= 3.0 * sigma


def _phase_shift(image, bounds, other, other_bounds):
    # Thresholds are expressed in each rendered image's own intensity units.
    def counts(z, pair):
        a, b = pair
        dark = np.count_nonzero(z < a)
        light = np.count_nonzero(z >= b)
        return np.array([dark, z.size - dark - light, light])

    return ((counts(other, other_bounds) - counts(image, bounds)) * 100.0 / image.size).tolist()


def _guard_scores(history):
    valid = [r for attempts in history.values() for r in attempts if not r["reason"]]
    if not valid:
        return
    primary = [_merit(r) for r in valid]
    floor = max(primary) - 0.35
    for r, merit in zip(valid, primary):
        r["original_score"] = r["score"]
        if not r.get("boundary"):
            continue
        if merit < floor - 1e-8:
            r["reason"] = "기존 최고점과 0.35점 초과 차이"
        r["score"] = round(_merit(r), 2)


def select_preprocessing(
    raw, cancel=None, progress=None, balance=True, options=BoundaryOptions(), *, batch=False
):
    """Run the full grid, determine thresholds once and recover only supported blurred ROIs."""

    def check():
        if cancel is not None and cancel.is_set():
            raise CancelledError()

    if raw.size > 12_000_000:
        raise ValueError("자동 비교는 1,200만 픽셀 이하의 영역을 선택하세요.")
    check()
    # Use one scan direction for portrait and landscape views of the same field.
    # A quarter-turn is a pixel permutation. No resizing or resampling.
    portrait = raw.shape[0] > raw.shape[1]
    if portrait:
        raw = np.ascontiguousarray(np.rot90(raw, -1))
    source = raw
    trend = dict(applied=False, reason="꺼짐")
    result = None
    if balance:
        corrected, trend = _balance_roi(raw, check, highlights=options.highlights)
        if corrected is raw and trend.get("reason") == "보정 시 명암 범위 초과":
            for strength in (1.0, 0.75, 0.5, 0.25):
                residual = trend.get("partial_errors", {}).get(str(strength), trend["after"])
                if residual >= trend["before"]:
                    continue
                trial = _rebalance(raw, trend, strength, check)
                if trial is None:
                    continue
                mapped, scale, intercept = trial
                if progress is not None:
                    progress(0)
                attempt = _select_grid(
                    mapped,
                    cancel,
                    progress,
                    require_support=True,
                    batch=batch,
                    highlights=options.highlights,
                )
                if attempt[3] == FALLBACK:
                    continue
                trend.update(
                    applied=True,
                    reason="",
                    strength=strength,
                    scale=scale,
                    intercept=intercept,
                    full_after=trend["after"],
                    after=residual,
                )
                source, result = mapped, attempt
                break
        elif corrected is not raw:
            result = _select_grid(
                corrected,
                cancel,
                progress,
                require_support=True,
                batch=batch,
                highlights=options.highlights,
            )
            check()
            if result[3] == FALLBACK:
                trend["reason"] = "보정 후 세 상 근거 또는 유효 후보 부족"
                result = None
                if progress is not None:
                    progress(0)
            else:
                trend["applied"] = True
                source = corrected
        del corrected
        # The existing two-mode fit needs distinct peaks on each tile. With
        # stronger drift or a narrow gap use a separate, cross-validated fit.
        if result is None:
            field = estimate_field(raw, check)
            if field:
                mapper = map_shading if field["model"] == "surface" else map_planes
                mapped = mapper(raw, field["params"], check, record=field)
                if mapped is None:
                    trend = dict(applied=False, reason="보정 시 명암 범위 초과")
                else:
                    estimate = provisional(mapped, _noise_sigma(mapped), check)
                    if estimate is not None:
                        del estimate
                        source, trend = mapped, field
                        result = _select_grid(
                            source,
                            cancel,
                            progress,
                            require_support=True,
                            batch=batch,
                            highlights=options.highlights,
                        )
    if result is None:
        check()
        result = _select_grid(raw, cancel, progress, batch=batch, highlights=options.highlights)
    guidance = ""
    deferred = {}
    if result[3] == FALLBACK:
        sigma = report_metadata(result[4], FALLBACK)["noise_sigma"]
        guidance, evidence = fallback_evidence(source, result[0], sigma, options.highlights, check)
        check()
        base = calculate_histogram_valley_thresholds(_grid_histogram(result[0]), 255)
        guarded = guard_deferred_dark_cut(base, evidence)
        if guarded != base:
            guidance = f"중간 피크({evidence[1]}) 보호 · 자동 암부 경계 {base[0]}→{guarded[0]}. C 후보를 확인하세요."
        prepared, guarded, note, model = refine_deferred(
            source, result[0], guarded, balance and not trend.get("applied"), check
        )
        if note:
            guidance = note
        if model:
            trend = model
            source = _map_deferred_field(source, model["params"], check)
            result = (prepared, *result[1:])
        estimate = provisional(source, _noise_sigma(source) if model else sigma, check, review=True)
        if estimate is not None:
            z, guarded, info = estimate
            z = restore_review_ridges(source, z, guarded, info, options, check)
            result = (z, *result[1:])
            deferred["provisional"] = info
            alert = "암부 피크 불명확" if info["dark"] is None else "C 후보 확인"
            if info["faint"]:
                alert = "약한 암부 · 주변 조직 대조"
            if info.get("spatial_fit"):
                alert = "반복 암부와 주변 밝기 반영 · C 후보 확인"
            elif info.get("empty_dark"):
                alert = "암부 근거 부족 · C 0%는 부재를 뜻하지 않음"
            if info.get("sparse_peak"):
                alert += " · 소량의 밝은 조직 확인"
            if not info["peak"]:
                alert += " · Si 피크 불명확"
            if "포화" in guidance or "고명도" in guidance:
                alert += " · " + guidance
            if info.get("upper_step"):
                alert += " · 밝은 쪽 분포와 경계 재확인"
            if info.get("ridge_pixels"):
                alert += f" · 흐림 확인 후 미세 Si {info['ridge_pixels']:,}픽셀 복원"
            guidance = f"선택 보류 · 국소 잡음 보정 · {alert}"
        else:
            rare = protect_sparse_bright(source, guarded, sigma, check)
            if rare:
                guarded = rare
                guidance = "선택 보류 · 소량의 밝은 조직 확인 · C 후보와 Si 경계를 검토하세요."
        deferred.update(fallback_base=guarded, unguarded_base=base)
    for item in result[4].values():
        item.update(deferred)
        if guidance:
            item["guidance"] = guidance
            item["reference_source"] += " · " + guidance
        item["balance"] = trend.copy()
        if trend.get("applied") and trend.get("highlights"):
            item["reference_source"] = "고명도 보조 · 위치별 보정 / " + item["reference_source"]
    finished = _finish_precision(source, result, options, check)
    if portrait:
        check()
        for item in finished[4].values():
            item["balance"]["rotate_cw"] = True
        finished = (np.ascontiguousarray(np.rot90(finished[0])), *finished[1:])
    # Name the side as displayed, including when the working view was rotated.
    item = report_metadata(finished[4], finished[3])
    limits = (
        item.get("fallback_base") if finished[3] == FALLBACK else item.get("recovery", {}).get("bounds")
    )
    if limits and (message := dark_edge_note(finished[0], limits[0])):
        item["edge_contact"] = message
        if finished[3] == FALLBACK:
            item["guidance"] = (item.get("guidance") or "선택 보류") + " · " + message
    return finished


def _select_grid(raw, cancel=None, progress=None, require_support=False, batch=False, highlights=False):
    """Evaluate a finite full-resolution grid. Only the winning output is retained."""

    def check():
        if cancel is not None and cancel.is_set():
            raise CancelledError()

    if raw.size > 12_000_000:
        raise ValueError("자동 비교는 1,200만 픽셀 이하의 영역을 선택하세요.")
    check()
    sigma = _noise_sigma(raw)
    check()
    reference, source = _comparison_reference(raw, sigma, check, highlights)
    check()
    if require_support and reference is not None and not _raw_support(raw, reference[0], sigma):
        reference = None
        source = "세 상 공간 근거 부족"
    if reference is None:
        clean = cv2.fastNlMeansDenoising(raw, None, 8, 7, 15)
        check()
        return (
            clean,
            None,
            0,
            FALLBACK,
            {
                k: dict(
                    score=None,
                    reason="세 상 근거 부족",
                    trials=[],
                    reference_source=source,
                    noise_sigma=sigma,
                )
                for k in SHORT
            },
        )
    upper = 255 if source.startswith("고명도") else 248
    # Keep memory bounded on large ROIs and respect serial OpenCV configurations.
    workers = min(3, max(1, cv2.getNumThreads())) if not batch and 500_000 <= raw.size <= 2_000_000 else 1
    searches = [_GridSearch(raw.shape) for _ in range(workers)]
    history = {key: [] for key in SHORT}
    weak = _weak_bright_gap(reference[0], sigma)
    decision = dict(
        gap=float(reference[0][2] - reference[0][1]), reason="저대비 · 1차 평가 유지" if weak else ""
    )
    sampled, upper_sample = (None, None) if weak else _edge_probes(raw, reference[0], sigma)
    # Reranking needs BOTH pairs. A missing trace-dark boundary must not
    # discard independent SiC/Si evidence needed to check the bright cut.
    probes = sampled if sampled and all(p is not None for p in sampled) else None
    if probes is None and not weak:
        decision["reason"] = "경계 표본 부족 · 1차 평가 유지"
    best_rank = original = reserved = None
    best, image, shift = FALLBACK, None, 0
    completed = 0

    def score(kind, planes, amount, search, z=None):
        if planes is None:
            return None, dict(score=None, reason="소재 기준 부족", offset=None)
        if z is None:
            z = search.render(planes, amount)
        offset = int(z.min()) if kind == PHASE_NAME else 0
        # Exact integer sum on uint8, before shifting the phase image.
        change = cv2.norm(raw, z, cv2.NORM_L1) / z.size
        if offset:
            z -= offset
        # Only the material-specific method translates its own minimum to zero.
        # If a low-contrast scene has a raised black floor, keep a separate
        # contender for the unshifted methods. Never change manual thresholds.
        retry = {} if weak and kind != PHASE_NAME and reference[0][0] > 0.20 * 255 else None
        record = _score_candidate(z, offset, reference, search, batch, retry)
        if retry:
            record.update(retry)
        record.update(change=change, offset=offset)
        return z, record

    def candidates(kind, planes):
        # Each simultaneous task owns a separate workspace and Otsu counters.
        # Consume in grid order so ties, progress and cancellation stay deterministic.
        check()
        pack = render_pack(planes, SHARP_LEVELS)
        for start in range(0, len(SHARP_LEVELS), workers):
            check()
            levels = SHARP_LEVELS[start : start + workers]
            pending = [
                pool.submit(score, kind, planes, amount, search, pack[i] if pack is not None else None)
                for i, (amount, search) in enumerate(zip(levels[1:], searches[1:]), start + 1)
            ]
            yield (
                levels[0],
                score(kind, planes, levels[0], searches[0], pack[start] if pack is not None else None),
            )
            for amount, future in zip(levels[1:], pending):
                check()
                yield amount, future.result()

    def evaluate(kind, strength, planes, iterations=None):
        nonlocal best_rank, best, image, shift, completed, original, reserved
        for amount, (z, record) in candidates(kind, planes):
            record.update(strength=strength, sharpen=amount, iterations=iterations)
            if kind == GUIDED:
                record["epsilon"] = _guided_epsilon(sigma, strength)
            history[kind].append(record)
            if not record["reason"]:
                # Filter parameters are only commensurable within a method.
                if probes is not None:
                    record["boundary"] = _boundary_scores(z, record["bounds"], probes)
                parts = _rank(record)
                rank = parts[:3] + (list(SHORT).index(kind),) + parts[3:]
                if record.get("floor_check"):
                    if reserved is None or rank < reserved[0]:
                        reserved = rank, kind, record, z.copy()
                elif best_rank is None or rank < best_rank:
                    best_rank = rank
                    original = record
                    best, image, shift = kind, z.copy() if z.base is not None else z, record["offset"]
            completed += 1
            if progress is not None:
                progress(completed)

    with ThreadPoolExecutor(workers - 1) if workers > 1 else nullcontext() as pool:
        fallback = fine = None
        bank = fused_nlm(raw, check)
        for index, strength in enumerate(NLM_LEVELS):
            check()
            clean = (
                bank[index] if bank is not None else cv2.fastNlMeansDenoising(raw, None, strength, 7, 15)
            )
            if strength == 8:
                fallback = clean
            check()
            refs = _phase_reference(clean, upper)
            if refs and fine is None:
                fine = cv2.bilateralFilter(raw, 3, 10, 1).astype(np.float32)
            evaluate(PHASE_NAME, strength, _phase_planes(raw, clean, refs, fine) if refs else None)
            check()
            evaluate(NLM, strength, _boost_planes(clean))
        # Keep at most five byte planes until reranking. Avoid a second NLM run.
        if bank is not None and probes is None:
            fallback = fallback.copy()
            bank = None
        del fine, clean
        for strength in BILATERAL_LEVELS:
            check()
            clean = cv2.bilateralFilter(raw, 5, strength, 2)
            evaluate(BILATERAL, strength, _boost_planes(clean))
        guide_start = _guide_start(raw, 2.0) if raw.size <= 2_000_000 else None
        # Identical epsilons produce identical passes. Keep all trial records for
        # the report. The lower strength wins exact ties in _rank.
        previous_epsilon = previous_strength = None
        previous_trials = ()
        for strength in GUIDE_LEVELS:
            check()
            epsilon = _guided_epsilon(sigma, strength)
            if epsilon == previous_epsilon and strength > previous_strength:
                for trial in previous_trials:
                    check()
                    history[GUIDED].append(dict(deepcopy(trial), strength=strength))
                    completed += 1
                    if progress is not None:
                        progress(completed)
                continue
            first_trial = len(history[GUIDED])
            steps = _guided_steps(raw, sigma, strength, max(GUIDE_PASSES), check=check, start=guide_start)
            for iterations, clean in enumerate(steps, 1):
                evaluate(GUIDED, strength, _boost_planes(clean), iterations)
            previous_trials = history[GUIDED][first_trial:]
            previous_epsilon, previous_strength = epsilon, strength
    del guide_start
    if reserved is not None:
        # The extra candidate exists only to resolve a mismatch caused by a
        # shifted minimum. A supported contender may also outrank another
        # unshifted method. A hold remains a hold if every normal trial failed.
        if best_rank is not None and reserved[0] < best_rank:
            best_rank, best, original, image = reserved
            shift = original["offset"]
            decision["reason"] = "저대비 · 암부 피크 대조"
        else:
            for rows in history.values():
                for row in rows:
                    if not row["reason"] and row.get("floor_check"):
                        row["reason"] = "암부 피크 재검토 · 기존 후보 유지"
        del reserved
    native = sum(s.native for s in searches)
    python_calls = sum(s.fallback for s in searches)
    searches.clear()
    check()
    if probes is not None and original is not None:
        primary = best
        baseline = [(r, r["score"], r["reason"]) for rows in history.values() for r in rows]
        _guard_scores(history)

        def priority(kv):
            k, r = kv
            rank = _rank(r)
            return rank[:3] + (list(SHORT).index(k),) + rank[3:]

        candidates = ((k, r) for k, rs in history.items() for r in rs if not r["reason"])
        best, selected = min(candidates, key=priority)
        if selected is not original:
            alternate = _replay_candidate(raw, best, selected, sigma, check, upper, previous=bank)
            moves = _phase_shift(image, original["bounds"], alternate, selected["bounds"])
            decision.update(
                alternate=SHORT[best],
                moves=moves,
                primary=SHORT[primary],
                strength=selected["strength"],
                sharpen=selected["sharpen"],
                iterations=selected.get("iterations"),
            )
            if max(map(abs, moves)) > 1.0:
                decision["reason"] = "상 분율 변화 1%p 초과 · 1차 평가 유지"
                best = primary
                for r, score, reason in baseline:
                    r.update(score=score, reason=reason)
                    r.pop("boundary", None)
                    r.pop("original_score", None)
            else:
                image, shift = alternate, selected["offset"]
    if bank is not None:
        fallback = fallback.copy()
    del bank
    reports = {}
    for key, attempts in history.items():
        valid = [r for r in attempts if not r["reason"]]
        item = min(valid, key=_rank).copy() if valid else dict(score=None, reason="모든 조합 제외")
        item.update(
            trials=attempts,
            peak_limit=upper,
            parameter=_strength_name(key),
            reference_source=source,
            noise_sigma=sigma,
            decision=decision,
            rust_calls=native,
            python_calls=python_calls,
        )
        reports[key] = item
    if image is not None and unsupported_shadows(
        raw, image, reports[best]["bounds"][0], reference[0], sigma
    ):
        for item in reports.values():
            item.update(score=None, reason="원본에서 암부 지지 부족", reference_source="암부 지지 부족")
        image, shift, best = None, 0, FALLBACK
    if image is not None and sampled is not None:
        reports[best]["upper_check"] = _upper_evidence(
            image, upper_sample, reports[best]["bounds"], reference[0], shift
        )
    return (fallback if image is None else image), reference[0], shift, best, reports
