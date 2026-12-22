from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from semkit.images import (
    ImageData,
    normalize_roi_rect,
    raw_to_gray_native,
)
from semkit.measurement import (
    apply_gray_mask_to_labels,
    apply_white_mask_to_labels,
)


def gaussian_smooth_1d(values: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """1차원 배열을 간단한 Gaussian 커널로 평활화한다."""
    data = np.asarray(values, dtype=np.float64)
    if data.size < 3 or sigma <= 0:
        return data.copy()

    radius = max(1, int(round(sigma * 3)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= max(float(kernel.sum()), 1e-12)
    padded = np.pad(data, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _bin_to_native_value(index: int, bin_count: int, max_value: int) -> int:
    if bin_count <= 1:
        return 0
    return int(round(index / (bin_count - 1) * max_value))


def _weighted_quantile_bin(counts: np.ndarray, fraction: float) -> int:
    """히스토그램 누적비 기준 bin index를 반환한다."""
    total = float(np.sum(counts))
    if total <= 0:
        return 0
    fraction = min(max(float(fraction), 0.0), 1.0)
    return int(np.searchsorted(np.cumsum(counts), total * fraction))


def _find_local_maxima(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 3:
        return np.array([], dtype=np.int64)
    return np.where((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:]))[0] + 1


_PEAK_TOLERANCE = 0.20
_ZERO_GUARD_FRACTION = 0.20


def elevated_dark_mode(dark, middle):
    """Can a measured 8-bit core fall above the virtual dark-mode guard?"""
    return dark + _PEAK_TOLERANCE * (middle - dark) > round(256 * _ZERO_GUARD_FRACTION)


def _valley_thresholds_log_peak(
    histogram: np.ndarray | None,
    max_value: int,
    *,
    supported=None,
    use_dark_core=False,
) -> tuple[int, int] | None:
    """
    픽셀 밝기 히스토그램에서 어두운/중간/밝은 피크 3개를 잡고,
    인접 피크 사이 valley point를 경계값으로 추정한다.

    v47 변경점:
    - carbon_peak 변수가 오른쪽 중간피크를 임시 carbon으로 잡은 경우에도,
      왼쪽 피크 위치가 충분히 낮지 않으면 0 근처 가상 dark peak를 넣는다.

    v46 변경점:
    - 보완 피크/shoulder 때문에 chosen이 3개가 되어도, 왼쪽 저밝기 피크가
      실제로 없다고 판단되면 0 근처 가상 dark peak를 강제로 포함한다.

    v45 변경점:
    - 피크가 2개만 검출되고 왼쪽 dark peak가 누락된 것으로 판단되면,
      0 근처/저밝기 샘플 구간을 가상 dark peak로 추가한다.
      카본 면적비가 너무 작아 실제 local peak로 잡히지 않는 SEM 이미지 보정용이다.

    v44 변경점:
    - 실제 화면에 표시하지는 않지만, 내부적으로 "분포도 plot 곡선"에 가까운
      log1p(histogram) 평활 곡선을 만든다.
    - 피크 검출은 linear count만 보지 않고 log-plot 곡선의 local peak/prominence를
      함께 본다. 그래서 카본/어두운 상의 면적비가 낮아 linear histogram에서
      묻히는 경우를 더 잘 잡는다.
    - threshold valley는 원본 count 기반 곡선과 log-plot 곡선을 함께 고려해,
      작은 노이즈 피크에 과민해지는 것을 줄인다.
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    bin_count = int(counts.size)
    total = float(counts.sum())
    cdf = np.cumsum(counts)

    low_bin = int(np.searchsorted(cdf, total * 0.001))
    high_bin = int(np.searchsorted(cdf, total * 0.995))
    low_bin = max(0, min(low_bin, bin_count - 3))
    high_bin = max(low_bin + 3, min(high_bin, bin_count - 2))

    fallback_dark_bin = _weighted_quantile_bin(counts, 0.3333)
    fallback_bright_bin = _weighted_quantile_bin(counts, 0.6667)

    # threshold valley용 linear 곡선. 기존 방식과의 결과 연속성을 위해 유지한다.
    linear_smooth = gaussian_smooth_1d(counts, sigma=2.5)
    linear_smooth = np.maximum(linear_smooth, 0.0)

    # 내부 분포도 plot 곡선. 어두운 상처럼 면적비가 낮은 피크를 살리기 위해
    # log1p(count)를 쓴다. 이 곡선은 표시하지 않고 peak picking에만 사용한다.
    plot_curve = gaussian_smooth_1d(np.log1p(counts), sigma=1.35)
    plot_curve = np.maximum(plot_curve, 0.0)

    search_linear = linear_smooth.copy()
    search_plot = plot_curve.copy()
    search_linear[:low_bin] = 0.0
    search_linear[high_bin + 1 :] = 0.0
    search_plot[:low_bin] = 0.0
    search_plot[high_bin + 1 :] = 0.0

    def local_maxima_with_edges(values: np.ndarray) -> np.ndarray:
        peaks = _find_local_maxima(values).astype(np.int64)
        extras: list[int] = []
        if values.size >= 2:
            if values[0] > 0 and values[0] >= values[1]:
                extras.append(0)
            if values[-1] > 0 and values[-1] >= values[-2]:
                extras.append(values.size - 1)
        if extras:
            peaks = np.unique(np.concatenate([peaks, np.asarray(extras, dtype=np.int64)]))
        return peaks

    plot_peaks = local_maxima_with_edges(search_plot)
    linear_peaks = local_maxima_with_edges(search_linear)
    peaks = np.unique(np.concatenate([plot_peaks, linear_peaks])).astype(np.int64)
    peaks = peaks[(peaks >= low_bin) & (peaks <= high_bin)]

    if peaks.size == 0:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))
        return (
            _bin_to_native_value(dark_bin, bin_count, max_value),
            _bin_to_native_value(bright_bin, bin_count, max_value),
        )

    active_span = max(1, high_bin - low_bin)
    min_peak_distance = max(4, bin_count // 24)
    support_radius = max(2, min_peak_distance // 3)

    plot_active = search_plot[low_bin : high_bin + 1]
    linear_active = search_linear[low_bin : high_bin + 1]
    plot_range = max(float(plot_active.max() - plot_active.min()), 1e-12)
    linear_max = max(float(linear_active.max()), 1.0)

    def peak_support(index: int) -> float:
        left = max(0, int(index) - support_radius)
        right = min(bin_count, int(index) + support_radius + 1)
        return float(counts[left:right].sum())

    def peak_prominence(curve: np.ndarray, index: int) -> float:
        index = int(index)
        left = max(low_bin, index - max(min_peak_distance, support_radius * 3))
        right = min(high_bin, index + max(min_peak_distance, support_radius * 3))
        left_min = float(np.min(curve[left : index + 1])) if index >= left else float(curve[index])
        right_min = float(np.min(curve[index : right + 1])) if right >= index else float(curve[index])
        return max(0.0, float(curve[index]) - max(left_min, right_min))

    def peak_score(index: int) -> float:
        # log-plot prominence가 핵심이고, linear count 높이와 support는 노이즈 억제용이다.
        support_fraction = min(1.0, peak_support(index) / max(total * 0.01, 1.0))
        prominence_fraction = peak_prominence(search_plot, index) / plot_range
        linear_fraction = float(search_linear[index]) / linear_max
        return 0.58 * prominence_fraction + 0.24 * linear_fraction + 0.18 * support_fraction

    # 카본/어두운색은 "가장 어두운 의미 있는 피크"로 본다.
    # 기존보다 왼쪽 탐색 범위를 약간 넓히고, log-plot prominence를 기준에 포함해
    # 낮은 dark peak가 중간상 shoulder에 묻히는 경우를 줄인다.
    carbon_search_end = int(round(low_bin + active_span * 0.52))
    carbon_search_end = max(low_bin + min_peak_distance, carbon_search_end)
    carbon_search_end = min(carbon_search_end, high_bin - min_peak_distance)
    if carbon_search_end <= low_bin:
        carbon_search_end = min(high_bin, low_bin + max(min_peak_distance, bin_count // 6))

    min_carbon_support = max(2.0, total * 0.00004)
    min_carbon_prominence = max(0.015, plot_range * 0.035)

    carbon_candidates: list[int] = []
    for peak in sorted(int(p) for p in peaks if low_bin <= int(p) <= carbon_search_end):
        support = peak_support(peak)
        prominence = peak_prominence(search_plot, peak)
        # 어두운 상은 실제 면적이 작을 수 있으므로 support 기준은 낮게 잡되,
        # prominence 또는 support 둘 중 하나는 충분해야 노이즈 bin을 피한다.
        if support >= min_carbon_support and (
            prominence >= min_carbon_prominence
            or support >= min_carbon_support * 4.0
            or search_linear[peak] >= linear_max * 0.004
        ):
            carbon_candidates.append(peak)

    if carbon_candidates:
        # 카본/어두운 상은 높은 peak가 아니라 "가장 어두운 의미 있는 peak"가 우선이다.
        # 오른쪽 shoulder가 더 높아도, 왼쪽에 support/prominence 기준을 통과한
        # 피크가 있으면 그 피크를 dark peak로 채택한다.
        carbon_peak = int(sorted(carbon_candidates)[0])
    else:
        # local maximum 형태가 약한 넓은 dark 분포도 고려한다.
        low_zone = np.arange(low_bin, carbon_search_end + 1, dtype=np.int64)
        if low_zone.size:
            candidate = int(low_zone[int(np.argmax(search_plot[low_zone]))])
            if peak_support(candidate) >= min_carbon_support:
                carbon_peak = candidate
            else:
                carbon_peak = None
        else:
            carbon_peak = None

    # 중간/밝은 피크는 carbon보다 오른쪽에서 score가 높은 분리 피크를 고른다.
    chosen: list[int] = []
    if carbon_peak is not None:
        chosen.append(int(carbon_peak))

    min_main_support = max(3.0, total * 0.00008)
    right_peaks = [
        int(p)
        for p in peaks
        if (carbon_peak is None or int(p) >= int(carbon_peak) + min_peak_distance)
        and peak_support(int(p)) >= min_main_support
        and (
            peak_prominence(search_plot, int(p)) >= max(0.012, plot_range * 0.025)
            or search_linear[int(p)] >= linear_max * 0.01
        )
    ]
    right_peaks = sorted(right_peaks, key=peak_score, reverse=True)

    for peak in right_peaks:
        if all(abs(peak - item) >= min_peak_distance for item in chosen):
            chosen.append(peak)
        if len(chosen) >= 3:
            break

    # 그래도 부족하면 linear/log 통합 score 기준으로 보완한다.
    if len(chosen) < 3:
        remaining = sorted(
            [int(p) for p in peaks if peak_support(int(p)) >= max(2.0, total * 0.00003)],
            key=lambda idx: peak_score(idx) - 0.04 * (idx / max(bin_count - 1, 1)),
            reverse=True,
        )
        for peak in remaining:
            if all(abs(peak - item) >= min_peak_distance for item in chosen):
                chosen.append(peak)
            if len(chosen) >= 3:
                break

    def artificial_near_zero_dark_peak(first_real_peak: int) -> int | None:
        """
        dark/carbon 상의 면적비가 너무 작으면 local peak로 검출되지 않고,
        중간/밝은 피크 2개만 남을 수 있다. 이때 0 근처의 실제 저밝기
        샘플 구간이 있으면 그 위치를, 없으면 0에 가까운 bin을 가상 dark peak로 둔다.

        이 가상 peak는 화면에 표시하지 않고 자동 임계값 계산에만 사용한다.
        """
        first_real_peak = int(first_real_peak)
        max_allowed = min(first_real_peak - min_peak_distance, bin_count - 1)
        if max_allowed < 0:
            return None

        # 256-bin 히스토그램 기준 앞쪽 12% 또는 첫 실제 피크의 절반 중
        # 더 넓은 쪽까지만 본다. 즉, 진짜 중간상 피크를 dark로 착각하지 않게
        # 가상 peak는 항상 0 근처/저밝기 구간에 제한한다.
        near_zero_limit = max(min_peak_distance, int(round(bin_count * 0.12)), first_real_peak // 2)
        near_zero_limit = min(max_allowed, near_zero_limit)
        if near_zero_limit < 0:
            return None

        low_zone = np.arange(0, near_zero_limit + 1, dtype=np.int64)
        if low_zone.size == 0:
            return None

        nonzero_zone = low_zone[counts[low_zone] > 0]
        if nonzero_zone.size > 0:
            # 실제 저밝기 픽셀이 조금이라도 있으면 그 구간에서 가장 뚜렷한
            # bin을 dark sample peak로 간주한다. log 곡선과 원 count를 함께 봐서
            # 단일 노이즈 bin에만 끌려가지 않게 한다.
            local_score = search_plot[nonzero_zone] + 0.08 * np.log1p(counts[nonzero_zone])
            candidate = int(nonzero_zone[int(np.argmax(local_score))])
        else:
            # 정말로 0 근처 count가 없으면 0 bin을 가상 peak로 둔다.
            # 이 경우 dark 영역은 거의 생기지 않고, 첫 valley만 안정적으로 만든다.
            candidate = 0

        candidate = max(0, min(candidate, max_allowed))
        if all(abs(candidate - item) >= min_peak_distance for item in chosen):
            return int(candidate)
        return None

    # Only a real peak for each of the three independently observed cores
    # may override a virtual zero peak. Quantile or fallback peaks cannot.
    confirmed = False
    if supported is not None and len(chosen) == 3 and bin_count == 256 and max_value == 255:
        dark, mid, bright = supported
        left, center, right = sorted(chosen)
        confirmed = (
            abs(left - dark) <= _PEAK_TOLERANCE * (mid - dark)
            and abs(center - mid) <= _PEAK_TOLERANCE * min(mid - dark, bright - mid)
            and abs(right - bright) <= _PEAK_TOLERANCE * (bright - mid)
            and left in carbon_candidates
        )

    # A well-resolved source core can broaden into a shoulder under weak
    # contrast. Use its observed location only if the dark side is occupied
    # and both main peaks independently agree in this crop. This deliberately
    # avoids treating the origin of the intensity scale as a measured peak.
    if (
        use_dark_core
        and supported is not None
        and len(chosen) in (2, 3)
        and bin_count == 256
        and max_value == 255
    ):
        dark, mid, bright = supported
        center, right = sorted(chosen)[-2:]
        core = int(np.rint(dark))
        if (
            min_peak_distance <= core <= center - min_peak_distance
            and abs(center - mid) <= _PEAK_TOLERANCE * min(mid - dark, bright - mid)
            and abs(right - bright) <= _PEAK_TOLERANCE * (bright - mid)
            and peak_support(core) >= min_carbon_support
            and np.any(np.abs(peaks - center) <= 2)
            and right in peaks
        ):
            lowest = min(chosen)
            if len(chosen) == 2 or abs(lowest - dark) <= 0.25 * (mid - dark):
                chosen = [core if len(chosen) == 2 else lowest, center, right]
                confirmed = True

    # v45 fallback:
    # 의미 있는 피크가 2개만 남고, 왼쪽 피크가 충분히 어두운 위치가 아니라면
    # dark/carbon peak가 면적비 부족으로 누락된 상황으로 보고 0 근처 가상 피크를 넣는다.
    if len(chosen) == 2:
        chosen = sorted(int(v) for v in chosen)
        first_real_peak = int(chosen[0])
        near_zero_guard = max(min_peak_distance, int(round(bin_count * _ZERO_GUARD_FRACTION)))
        dark_peak_already_present = first_real_peak <= near_zero_guard
        if not dark_peak_already_present:
            artificial_peak = artificial_near_zero_dark_peak(first_real_peak)
            if artificial_peak is not None:
                chosen.append(artificial_peak)

    if len(chosen) < 3:
        for fallback in (fallback_dark_bin, fallback_bright_bin):
            fallback = int(fallback)
            if all(abs(fallback - item) >= min_peak_distance for item in chosen):
                chosen.append(fallback)
            if len(chosen) >= 3:
                break

    # v46 strong fallback:
    # shoulder/보완 피크 때문에 개수는 3개가 되었더라도, 왼쪽 저밝기 피크가
    # 없으면 실제로는 중간/밝은 피크만 잡힌 것으로 보고 0 근처 가상 dark peak를 넣는다.
    # 이렇게 해야 어두운 상 면적비가 극히 작을 때 dark threshold가 중간 피크 내부로
    # 밀려 들어가는 문제를 막을 수 있다.
    if chosen:
        sorted_chosen_for_dark = sorted(int(v) for v in chosen)
        first_real_peak = int(sorted_chosen_for_dark[0])
        near_zero_guard = max(min_peak_distance, int(round(bin_count * _ZERO_GUARD_FRACTION)))
        dark_peak_already_present = first_real_peak <= near_zero_guard or confirmed
        if not dark_peak_already_present:
            artificial_peak = artificial_near_zero_dark_peak(first_real_peak)
            if artificial_peak is not None:
                right_candidates = [
                    int(v) for v in sorted_chosen_for_dark if int(v) >= artificial_peak + min_peak_distance
                ]
                # 오른쪽은 중간/밝은 피크 2개가 필요하다. 보완 과정에서 생긴
                # shoulder 피크가 끼어 있으면 위치상 가장 왼쪽과 가장 오른쪽을 우선 사용한다.
                if len(right_candidates) >= 2:
                    chosen = [int(artificial_peak), int(right_candidates[0]), int(right_candidates[-1])]
                elif len(right_candidates) == 1:
                    chosen = [int(artificial_peak), int(right_candidates[0])]
                else:
                    chosen = [int(artificial_peak)] + sorted_chosen_for_dark[:2]

    if len(chosen) < 3:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))
        return (
            _bin_to_native_value(dark_bin, bin_count, max_value),
            _bin_to_native_value(bright_bin, bin_count, max_value),
        )

    chosen = sorted(chosen[:3])
    left_peak, middle_peak, right_peak = chosen

    def valley_between(a: int, b: int) -> int:
        a, b = sorted((int(a), int(b)))
        if b <= a + 1:
            return int(round((a + b) / 2))
        zone = np.arange(a + 1, b, dtype=np.int64)
        if zone.size == 0:
            return int(round((a + b) / 2))

        margin = max(1, min((b - a) // 8, min_peak_distance // 2))
        core = zone[(zone >= a + margin) & (zone <= b - margin)]
        if core.size == 0:
            core = zone

        # linear valley만 쓰면 작은 dark peak가 무시될 수 있고,
        # log valley만 쓰면 노이즈에 흔들릴 수 있어 두 곡선을 정규화해 함께 본다.
        linear_zone = linear_smooth[core]
        plot_zone = plot_curve[core]
        linear_norm = linear_zone / max(float(np.max(linear_smooth[a : b + 1])), 1e-12)
        plot_norm = plot_zone / max(float(np.max(plot_curve[a : b + 1])), 1e-12)
        valley_score_curve = linear_norm + 0.35 * plot_norm

        min_value = float(valley_score_curve.min())
        candidates = core[valley_score_curve <= min_value * 1.000001 + 1e-12]
        center = (a + b) / 2.0
        return int(candidates[int(np.argmin(np.abs(candidates - center)))])

    dark_bin = valley_between(left_peak, middle_peak)
    bright_bin = valley_between(middle_peak, right_peak)

    if dark_bin >= bright_bin:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))

    dark_value = _bin_to_native_value(dark_bin, bin_count, max_value)
    bright_value = _bin_to_native_value(bright_bin, bin_count, max_value)

    if dark_value >= bright_value:
        gap = max(1, max_value // 100)
        dark_value = max(0, min(dark_value, max_value - gap))
        bright_value = min(max_value, max(dark_value + gap, bright_value))

    return dark_value, bright_value


def _native_value_to_bin(value: int, bin_count: int, max_value: int) -> int:
    if bin_count <= 1 or max_value <= 0:
        return 0
    return int(min(max(round(float(value) / float(max_value) * (bin_count - 1)), 0), bin_count - 1))


def refine_dark_threshold_to_rise_onset(
    histogram: np.ndarray | None,
    max_value: int,
    base_thresholds: tuple[int, int],
) -> int | None:
    """
    어두운 경계 보정.

    기본 valley(minimum) 값을 출발점으로 두고, 그 오른쪽에서 두 번째 피크로
    향하는 구간의 기울기를 본다. valley 주변의 완만한 기울기를 기준선으로
    삼은 뒤, 그 기준선보다 유의미하게 커지는 첫 지점을 보수적으로 어두운
    경계로 선택한다.

    의도:
    - minimum 부근의 완만한 저분포/tail 구간은 카본 쪽으로 포함
    - 이미 SiC 피크가 크게 상승한 뒤의 지점은 피함
    - dark threshold는 base valley보다 작은 쪽으로 이동하지 않음
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    dark_base, bright_base = int(base_thresholds[0]), int(base_thresholds[1])
    if not (0 <= dark_base < bright_base <= max_value):
        return None

    bin_count = int(counts.size)
    dark_bin = _native_value_to_bin(dark_base, bin_count, max_value)
    bright_bin = _native_value_to_bin(bright_base, bin_count, max_value)
    if bright_bin <= dark_bin + 3:
        return dark_base

    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.5)
    smooth = np.maximum(smooth, 0.0)

    # valley 오른쪽에서 두 번째 피크(중간상/SiC 피크)를 추정한다.
    right_start = min(dark_bin + 1, bin_count - 1)
    right_end = max(right_start + 1, min(bright_bin, bin_count - 1))
    peaks = _find_local_maxima(smooth)
    right_peaks = [int(p) for p in peaks if right_start <= int(p) <= right_end]
    if right_peaks:
        middle_peak = max(right_peaks, key=lambda idx: smooth[idx])
    else:
        zone = np.arange(right_start, right_end + 1, dtype=np.int64)
        if zone.size == 0:
            return dark_base
        middle_peak = int(zone[int(np.argmax(smooth[zone]))])

    search_start = dark_bin
    search_end = min(middle_peak - 1, bright_bin - 1, bin_count - 2)
    if search_end <= search_start + 1:
        return dark_base

    raw_slope = np.diff(smooth)
    slope = gaussian_smooth_1d(raw_slope, sigma=0.9)
    zone_bins = np.arange(search_start, search_end + 1, dtype=np.int64)
    local_slope = slope[zone_bins]
    positive = local_slope[local_slope > 0]
    if positive.size == 0:
        return dark_base

    valley_level = float(smooth[dark_bin])
    peak_level = float(smooth[middle_peak])
    amplitude = max(0.0, peak_level - valley_level)
    if amplitude <= max(1.0, float(counts.sum()) * 1e-9):
        return dark_base

    # minimum 주변의 완만한 기울기를 기준선으로 잡는다.
    # 기존 v28처럼 count가 충분히 오른 지점까지 기다리지 않고, slope 변화만
    # 먼저 감지해 보수적으로 경계를 잡는다.
    baseline_radius = max(3, min(8, max(3, (search_end - search_start) // 10)))
    baseline_start = max(0, dark_bin - baseline_radius)
    baseline_end = min(len(slope) - 1, dark_bin + baseline_radius)
    baseline_zone = slope[baseline_start : baseline_end + 1]
    if baseline_zone.size == 0:
        baseline_zone = local_slope[: max(2, min(6, len(local_slope)))]

    slope_baseline = float(np.median(baseline_zone))
    slope_mad = float(np.median(np.abs(baseline_zone - slope_baseline)))
    robust_sigma = 1.4826 * slope_mad

    # baseline noise가 너무 작게 잡히는 경우를 대비해 전체 상승기울기의 작은 비율을
    # 하한으로 둔다. 다크 경계가 SiC 상승부 안쪽까지 밀려 카본이 과대평가되는
    # 것을 줄이기 위해, v30보다 더 낮은 감지 기준을 사용해 변화 초입을 더 일찍 잡는다.
    max_slope = float(positive.max())
    slope_threshold = max(
        slope_baseline + 2.0 * robust_sigma,
        max_slope * 0.025,
        amplitude * 0.00055,
        0.0,
    )

    # 2 bin 연속으로 기준을 넘으면 유의미한 변화로 본다.
    # 두 번째 bin은 약간 낮아도 허용해, 시작점을 너무 늦게 잡지 않는다.
    onset_bin: int | None = None
    for offset in range(0, len(local_slope)):
        current = float(local_slope[offset])
        next_value = float(local_slope[offset + 1]) if offset + 1 < len(local_slope) else current
        sustained = current >= slope_threshold and next_value >= slope_threshold * 0.55
        clearly_above_baseline = current >= slope_baseline + 1.25 * robust_sigma
        positive_rise = current > 0 and next_value > 0
        if sustained and clearly_above_baseline and positive_rise:
            onset_bin = int(zone_bins[offset])
            break

    if onset_bin is None:
        return dark_base

    # 기울기 index i는 i→i+1 증가를 의미한다.
    # v32보다 1 bin 더 보수적으로 카본을 잡기 위해 감지 지점의 4 bin 앞을
    # 최종 경계 후보로 사용한다. 단, 기본 minimum보다 작게 이동하지는 않는다.
    onset_bin = max(dark_bin, min(onset_bin - 4, search_end))
    corrected = _bin_to_native_value(onset_bin, bin_count, max_value)
    corrected = max(dark_base, min(corrected, bright_base - 1))
    return int(corrected)


def _threshold_candidate_values(
    center: int,
    radius_native: int,
    max_value: int,
    direction: str = "both",
) -> list[int]:
    """
    중심값 주변의 후보 임계값을 만든다.
    16-bit에서는 8-bit 1 step에 해당하는 간격으로 검사한다.

    direction:
    - "both": center 기준 -/+ 양방향 탐색
    - "plus": center 이상, 즉 +방향만 탐색
    - "minus": center 이하, 즉 -방향만 탐색
    """
    center = int(round(center))
    radius_native = max(0, int(round(radius_native)))
    max_value = max(1, int(max_value))
    step = max(1, int(round(max_value / 255)))

    if direction == "plus":
        start = center
        end = min(max_value, center + radius_native)
    elif direction == "minus":
        start = max(0, center - radius_native)
        end = center
    else:
        start = max(0, center - radius_native)
        end = min(max_value, center + radius_native)

    values = list(range(start, end + 1, step))
    values.append(center)
    values.append(start)
    values.append(end)
    return sorted(set(int(min(max(value, 0), max_value)) for value in values))


def _box_sum(mask: np.ndarray) -> np.ndarray:
    return cv2.boxFilter(
        mask.astype(np.uint8), cv2.CV_16S, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
    )


def _isolated_count(mask: np.ndarray, valid_sum=None) -> int:
    """At least six other valid pixels of a different class, center cancels."""
    if not np.any(mask):
        return 0
    same = _box_sum(mask)
    if valid_sum is None:
        # All pixels in the rectangle are valid. Its perimeter has at most five neighbors.
        return int(np.count_nonzero(mask[1:-1, 1:-1] & (same[1:-1, 1:-1] <= 3)))
    return int(np.count_nonzero(mask & (valid_sum - same >= 6)))


def _isolated_pixel_count_from_labels(labels: np.ndarray) -> int:
    labels = np.asarray(labels, dtype=np.uint8)
    if not labels.size:
        return 0
    valid = labels > 0
    valid_sum = None if valid.all() else _box_sum(valid)
    return sum(_isolated_count(labels == i, valid_sum) for i in (1, 2, 3))


def _labels_for_thresholds(
    gray: np.ndarray,
    dark_threshold: int,
    bright_threshold: int,
    roi_mask: np.ndarray,
) -> np.ndarray:
    labels = np.zeros(gray.shape, dtype=np.uint8)
    labels[(gray < dark_threshold) & roi_mask] = 1
    labels[(gray >= dark_threshold) & (gray < bright_threshold) & roi_mask] = 2
    labels[(gray >= bright_threshold) & roi_mask] = 3
    return labels


def refine_thresholds_by_isolated_pixel_minimization(
    image_data: ImageData,
    base_thresholds: tuple[int, int],
    bright_radius_8bit: int = 5,
    roi_rect: tuple[int, int, int, int] | None = None,
    *,
    check: Callable[[], None] | None = None,
) -> tuple[int, int] | None:
    """
    히스토그램 valley로 얻은 밝은 경계 주변에서 고립 픽셀이 가장 적은 값을 고른다.
    어두운 경계는 이 보정에서 움직이지 않는다.
    bright_radius_8bit는 8-bit 밝기값 기준 보정 범위이며,
    16-bit 이미지는 원시값 범위로 환산한다.
    """
    dark_base, bright_base = (int(base_thresholds[0]), int(base_thresholds[1]))
    if not (0 <= dark_base < bright_base <= image_data.max_value):
        return None

    gray_full = raw_to_gray_native(image_data)
    normalized_roi = normalize_roi_rect(roi_rect, image_data.width, image_data.height)

    gray = gray_full
    if normalized_roi is not None:
        x0, y0, x1, y1 = normalized_roi
        gray = gray_full[y0:y1, x0:x1]
    roi_pixels = gray.size
    if roi_pixels <= 0:
        return None

    bright_radius_8bit = max(0, int(bright_radius_8bit))

    if image_data.max_value > 255:
        bright_radius_native = int(round(bright_radius_8bit / 255 * image_data.max_value))
    else:
        bright_radius_native = bright_radius_8bit

    bright_radius_native = max(0, bright_radius_native)

    # 어두운 경계는 고립 픽셀 보정에서 고정한다.
    # 밝은 경계만 base minimum 기준 -/+ 양방향 후보를 검사한다.
    non_dark = gray >= dark_base
    dark_isolated = _isolated_count(~non_dark)
    bright_candidates = _threshold_candidate_values(
        bright_base,
        bright_radius_native,
        image_data.max_value,
        direction="both",
    )
    step_native = max(1, int(round(image_data.max_value / 255)))

    # minimum point에서 너무 멀리 이동하지 않도록 약한 패널티를 둔다.
    # ROI가 클수록 1 step 이동에도 약간 더 큰 근거가 필요하게 만든다.
    penalty_per_step = max(0.25, roi_pixels * 0.000003)

    best_score: tuple[float, int, float, int, int] | None = None
    best_thresholds: tuple[int, int] | None = None

    for bright in bright_candidates:
        if check is not None:
            check()
        if dark_base >= bright:
            continue
        is_bright = gray >= bright
        isolated_count = dark_isolated + _isolated_count(is_bright) + _isolated_count(non_dark & ~is_bright)
        distance_steps = abs(bright - bright_base) / step_native
        score_value = float(isolated_count) + penalty_per_step * float(distance_steps)
        score = (score_value, isolated_count, float(distance_steps), dark_base, int(bright))
        if best_score is None or score < best_score:
            best_score = score
            best_thresholds = (dark_base, int(bright))

    return best_thresholds


def refine_thresholds_by_masked_second_boundary(
    image_data: ImageData,
    base_thresholds: tuple[int, int],
    roi_rect: tuple[int, int, int, int] | None = None,
    use_white_mask: bool = False,
    use_gray_mask: bool = False,
    gray_mask_radius: int = 3,
    search_radius_8bit: int = 8,
    *,
    check: Callable[[], None] | None = None,
    gray_pairs=False,
) -> tuple[int, int] | None:
    """
    mask 적용 2차 경계설정.

    1차 자동경계(base_thresholds)로 label mask를 만든 뒤 white/gray mask를 적용한다.
    그 보정 label을 기준으로 class별 내부 밝기 분포를 만들고, 기존 경계 주변의
    작은 범위에서 분포 골짜기/공간적 고립 픽셀 수가 가장 안정적인 경계를 고른다.

    표시용 히스토그램은 바꾸지 않고, 자동 경계 후보값 계산에만 사용한다.
    과보정을 막기 위해 8-bit 기준 ±search_radius_8bit 안에서만 움직인다.
    """
    dark_base, bright_base = int(base_thresholds[0]), int(base_thresholds[1])
    max_value = int(image_data.max_value)
    if not (0 <= dark_base < bright_base <= max_value):
        return None

    gray_full = raw_to_gray_native(image_data)
    normalized_roi = normalize_roi_rect(roi_rect, image_data.width, image_data.height)
    if normalized_roi is None:
        gray = gray_full
        roi_mask = np.ones(gray.shape, dtype=bool)
    else:
        x0, y0, x1, y1 = normalized_roi
        gray = gray_full[y0:y1, x0:x1]
        roi_mask = np.ones(gray.shape, dtype=bool)

    roi_pixels = int(roi_mask.sum())
    if roi_pixels <= 0:
        return None

    if max_value > 255:
        search_radius_native = int(round(search_radius_8bit / 255 * max_value))
    else:
        search_radius_native = int(search_radius_8bit)
    search_radius_native = max(1, int(search_radius_native))
    step_native = max(1, int(round(max_value / 255)))

    if check is not None:
        check()
    base_labels = _labels_for_thresholds(gray, dark_base, bright_base, roi_mask).astype(np.uint16)
    if use_white_mask:
        base_labels = apply_white_mask_to_labels(base_labels)
    if use_gray_mask:
        base_labels = apply_gray_mask_to_labels(base_labels, radius=gray_mask_radius, pairs=gray_pairs)

    # 각 class가 너무 적으면 후처리 label 분포를 신뢰하기 어렵다.
    min_class_pixels = max(30, int(round(roi_pixels * 0.00015)))
    label_counts = [int(np.count_nonzero(base_labels == label_id)) for label_id in (1, 2, 3)]

    def local_distribution_density(
        labels: np.ndarray, boundary: int, left_label: int, right_label: int
    ) -> float:
        """경계 주변 ±2 bin 상당의 label별 밝기 분포 밀도. 낮을수록 valley에 가깝다."""
        half_width = max(step_native * 2, 1)
        lo = max(0, int(boundary) - half_width)
        hi = min(max_value, int(boundary) + half_width)
        adjacent = (labels == left_label) | (labels == right_label)
        total = np.count_nonzero(adjacent)
        if not total:
            return float(roi_pixels)
        near = np.count_nonzero((gray >= lo) & (gray <= hi) & adjacent)
        return float(near) / total

    def area_drift_penalty(counts):
        return sum(abs(a - b) / float(roi_pixels) for a, b in zip(counts, label_counts))

    def evaluate(dark: int, bright: int, which: str) -> tuple[float, int, float, int, int]:
        if check is not None:
            check()
        labels = _labels_for_thresholds(gray, dark, bright, roi_mask).astype(np.uint16)
        if use_white_mask:
            labels = apply_white_mask_to_labels(labels)
        if use_gray_mask:
            labels = apply_gray_mask_to_labels(labels, radius=gray_mask_radius, pairs=gray_pairs)

        counts = [int(np.count_nonzero(labels == label_id)) for label_id in (1, 2, 3)]
        missing_penalty = 0.0
        for count in counts:
            if count < min_class_pixels:
                missing_penalty += (min_class_pixels - count) / max(float(min_class_pixels), 1.0)

        isolated = _isolated_count(labels == 1) if which == "dark" else fixed_dark
        isolated += _isolated_count(labels == 2) + _isolated_count(labels == 3)
        drift = area_drift_penalty(counts)
        if which == "dark":
            density = local_distribution_density(labels, dark, 1, 2)
            distance = abs(dark - dark_base) / max(float(step_native), 1.0)
        else:
            density = local_distribution_density(labels, bright, 2, 3)
            distance = abs(bright - bright_base) / max(float(step_native), 1.0)

        # isolated는 큰 이미지에서 과도하게 지배하지 않도록 ROI 비율로 정규화.
        isolated_rate = isolated / max(float(roi_pixels), 1.0)
        score = (
            density * 100.0
            + isolated_rate * 120.0
            + drift * 18.0
            + missing_penalty * 250.0
            + distance * 0.035
        )
        return (float(score), int(isolated), float(density), int(dark), int(bright))

    dark_result = dark_base
    bright_result = bright_base

    # Dark boundary는 dark/middle label이 충분히 있을 때만 보정.
    if label_counts[0] >= min_class_pixels and label_counts[1] >= min_class_pixels:
        dark_candidates = _threshold_candidate_values(
            dark_base,
            search_radius_native,
            max_value,
            direction="both",
        )
        scored_dark = []
        for candidate in dark_candidates:
            candidate = int(candidate)
            if 0 <= candidate < bright_result:
                scored_dark.append(evaluate(candidate, bright_result, "dark"))
        if scored_dark:
            best = min(scored_dark)
            dark_result = int(best[3])

    # Bright boundary는 보정된 dark를 고정하고 middle/bright label 기준으로 보정.
    if label_counts[1] >= min_class_pixels and label_counts[2] >= min_class_pixels:
        bright_candidates = _threshold_candidate_values(
            bright_base,
            search_radius_native,
            max_value,
            direction="both",
        )
        # White and gray masks change only labels 2 and 3.
        fixed_dark = _isolated_count(gray < dark_result)
        scored_bright = []
        for candidate in bright_candidates:
            candidate = int(candidate)
            if dark_result < candidate <= max_value:
                scored_bright.append(evaluate(dark_result, candidate, "bright"))
        if scored_bright:
            best = min(scored_bright)
            bright_result = int(best[4])

    if not (0 <= dark_result < bright_result <= max_value):
        return None

    return int(dark_result), int(bright_result)


def _multi_otsu_3class_bins(histogram: np.ndarray | None, *, accelerator=None) -> tuple[int, int] | None:
    """256-bin 밝기 히스토그램을 3 class로 나누는 1D multi-Otsu threshold bin 2개를 반환한다."""
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    # 원본 픽셀수 기반이 핵심이다. 단, 단일 bin 노이즈에 끌리지 않도록 약하게만 평활화한다.
    smooth = gaussian_smooth_1d(counts, sigma=1.0)
    smooth = np.maximum(smooth, 0.0)
    total = float(smooth.sum())
    if total <= 0:
        return None

    p = smooth / total
    x = np.arange(counts.size, dtype=np.float64)
    omega = np.cumsum(p)
    mu = np.cumsum(p * x)
    mu_t = float(mu[-1])
    if accelerator is not None:
        pair = accelerator.search(omega, mu)
        if pair is not None:
            return pair

    if counts.size == 256:
        # Only valid, non-overlapping classes can win. Row-major argmax preserves first ties.
        w0 = omega[1:-2, None]
        w2 = 1.0 - omega[None, 2:-1]
        w1 = omega[None, 2:-1] - w0
        m0, m1 = mu[1:-2, None], mu[None, 2:-1]
        valid = (w0 > 1e-5) & (w1 > 1e-5) & (w2 > 1e-5)
        if not np.any(valid):
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = (
                w0 * (m0 / w0 - mu_t) ** 2
                + w1 * ((m1 - m0) / w1 - mu_t) ** 2
                + w2 * ((mu_t - m1) / w2 - mu_t) ** 2
            )
        scores[~valid] = -1
        i, j = divmod(int(scores.argmax()), scores.shape[1])
        return i + 1, j + 2
    best_score = -1.0
    best: tuple[int, int] | None = None
    n = counts.size
    min_weight = 1e-5

    # n=256이라 O(n^2)도 충분히 빠르다.
    for t1 in range(1, n - 2):
        w0 = float(omega[t1])
        if w0 <= min_weight:
            continue
        m0 = float(mu[t1] / w0)
        for t2 in range(t1 + 1, n - 1):
            w1 = float(omega[t2] - omega[t1])
            w2 = float(1.0 - omega[t2])
            if w1 <= min_weight or w2 <= min_weight:
                continue
            m1 = float((mu[t2] - mu[t1]) / w1)
            m2 = float((mu[-1] - mu[t2]) / w2)
            score = w0 * (m0 - mu_t) ** 2 + w1 * (m1 - mu_t) ** 2 + w2 * (m2 - mu_t) ** 2
            if score > best_score:
                best_score = float(score)
                best = (int(t1), int(t2))

    return best


def _native_pair_to_bins(pair: tuple[int, int], bin_count: int, max_value: int) -> tuple[int, int]:
    return (
        _native_value_to_bin(int(pair[0]), bin_count, max_value),
        _native_value_to_bin(int(pair[1]), bin_count, max_value),
    )


def _bins_to_native_pair(pair: tuple[int, int], bin_count: int, max_value: int) -> tuple[int, int]:
    a, b = int(pair[0]), int(pair[1])
    if a >= b:
        a, b = sorted((a, b))
        if a == b:
            b = min(bin_count - 1, a + 1)
    return (
        _bin_to_native_value(a, bin_count, max_value),
        _bin_to_native_value(b, bin_count, max_value),
    )


def _dominant_peak_bin_between(counts: np.ndarray, start: int, end: int) -> int | None:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if counts.size == 0:
        return None
    n = counts.size
    start = max(0, min(int(start), n - 1))
    end = max(start, min(int(end), n - 1))
    if end <= start:
        return None
    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.0)
    zone = np.arange(start, end + 1, dtype=np.int64)
    if zone.size == 0:
        return None
    return int(zone[int(np.argmax(smooth[zone]))])


def _right_tail_mass_fraction(counts: np.ndarray, bin_index: int) -> float:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    total = float(np.maximum(counts, 0.0).sum())
    if total <= 0:
        return 0.0
    idx = max(0, min(int(bin_index), counts.size - 1))
    return float(np.maximum(counts[idx:], 0.0).sum() / total)


def _refine_bright_near_otsu(
    counts: np.ndarray,
    dark_bin: int,
    otsu_bright_bin: int,
    max_value: int,
) -> int:
    """
    Otsu bright 값을 중심으로 너무 왼쪽/오른쪽으로 튀지 않게 선형 분포의 약한 valley를 찾는다.
    shoulder/tail 케이스에서 208 같은 tail 끝점으로 밀리지 않게 검색 폭을 제한한다.
    """
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    n = counts.size
    if n < 8:
        return int(otsu_bright_bin)

    otsu_bright_bin = max(0, min(int(otsu_bright_bin), n - 1))
    dark_bin = max(0, min(int(dark_bin), n - 2))

    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.0)
    log_smooth = gaussian_smooth_1d(np.log1p(np.maximum(counts, 0.0)), sigma=1.4)

    # Otsu 주변만 본다. 밝은 경계가 tail 끝쪽으로 가는 것을 구조적으로 막는다.
    # Otsu 값은 이미 middle tail / bright shoulder를 나누는 전역 최적점이다.
    # 여기서는 화면상 얕은 valley를 약간만 따라가며, tail 끝으로 밀리지 않도록 +방향 폭을 작게 둔다.
    left = max(dark_bin + 4, otsu_bright_bin - max(5, n // 32))
    right = min(n - 2, otsu_bright_bin + max(6, n // 30))
    if right <= left:
        return int(otsu_bright_bin)

    zone = np.arange(left, right + 1, dtype=np.int64)
    if zone.size == 0:
        return int(otsu_bright_bin)

    # 경계 근처 픽셀수가 낮고, 오른쪽 밝은 class가 너무 적지 않은 후보를 선호한다.
    local_linear = smooth[zone]
    local_log = log_smooth[zone]
    linear_norm = local_linear / max(float(np.max(local_linear)), 1e-12)
    log_norm = local_log / max(float(np.max(local_log)), 1e-12)
    distance = np.abs(zone - otsu_bright_bin) / max(float(n), 1.0)
    tail_fraction = np.array([_right_tail_mass_fraction(counts, int(z)) for z in zone], dtype=np.float64)

    # bright class가 지나치게 작아지는 tail 끝쪽은 벌점. 너무 큰 벌점은 피하고 하한만 둔다.
    min_tail = 0.01
    tail_penalty = np.where(tail_fraction < min_tail, (min_tail - tail_fraction) * 8.0, 0.0)
    score = 0.56 * linear_norm + 0.18 * log_norm + 0.26 * distance + tail_penalty
    best = int(zone[int(np.argmin(score))])
    return max(dark_bin + 1, min(best, n - 1))


def calculate_histogram_valley_thresholds(
    histogram: np.ndarray | None,
    max_value: int,
    *,
    accelerator=None,
    supported=None,
    check_midpoints=False,
    use_dark_core=False,
) -> tuple[int, int] | None:
    """
    v64 자동경계.

    기본값은 업로드된 v44-logplot-peak의 peak/valley 결과를 유지한다.
    단, 지금까지 확인된 shoulder/tail 오판 케이스에서는 원본 pixel-count 기반
    3-class Otsu를 안전장치로 사용해 경계 재배정을 수행한다.
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    bin_count = int(counts.size)
    legacy_native = _valley_thresholds_log_peak(
        counts, max_value, supported=supported, use_dark_core=use_dark_core
    )
    otsu_bins = _multi_otsu_3class_bins(counts, accelerator=accelerator)

    if legacy_native is None and otsu_bins is None:
        return None
    if legacy_native is None:
        return _bins_to_native_pair(otsu_bins, bin_count, max_value) if otsu_bins is not None else None
    if otsu_bins is None:
        return legacy_native

    legacy_bins = _native_pair_to_bins(legacy_native, bin_count, max_value)
    legacy_dark, legacy_bright = legacy_bins
    otsu_dark, otsu_bright = otsu_bins

    # active 영역 및 중간 피크 추정.
    total = float(counts.sum())
    cdf = np.cumsum(counts)
    low_bin = int(np.searchsorted(cdf, total * 0.001))
    high_bin = int(np.searchsorted(cdf, total * 0.995))
    low_bin = max(0, min(low_bin, bin_count - 3))
    high_bin = max(low_bin + 3, min(high_bin, bin_count - 2))

    dominant_middle_peak = _dominant_peak_bin_between(counts, max(legacy_dark + 1, otsu_dark + 1), high_bin)
    if dominant_middle_peak is None:
        dominant_middle_peak = _dominant_peak_bin_between(counts, low_bin, high_bin)

    # 문제 1: v45~v47 가상 dark peak가 개입하면서 한 칸 밀린 경우.
    # 예: legacy=(29,103), otsu≈(106,167). 이때 legacy_bright가 실제 dark/middle 경계다.
    shifted_by_virtual_dark = (
        legacy_dark < max(otsu_dark - 12, int(round(bin_count * 0.22)))
        and abs(legacy_bright - otsu_dark) <= max(10, bin_count // 14)
        and otsu_bright >= legacy_bright + max(12, bin_count // 12)
    )

    # 문제 2: 밝은 shoulder/tail을 peak로 못 잡아 legacy bright가 main peak 왼쪽이거나 tail 끝쪽으로 간 경우.
    bright_before_middle_peak = (
        dominant_middle_peak is not None
        and legacy_bright <= int(dominant_middle_peak) - 2
        and otsu_bright > legacy_bright + max(8, bin_count // 18)
    )
    bright_too_far_right = legacy_bright >= otsu_bright + max(
        14, bin_count // 12
    ) and _right_tail_mass_fraction(counts, legacy_bright) < max(
        0.006, _right_tail_mass_fraction(counts, otsu_bright) * 0.55
    )

    use_otsu_family = shifted_by_virtual_dark or bright_before_middle_peak or bright_too_far_right

    if check_midpoints and supported is not None and bin_count == 256 and max_value == 255:
        # Two independently centered Otsu cuts can protect small dark
        # inclusions from a valley falling very close to the dark peak.
        dark, middle, high = supported
        left = middle - dark
        right = high - middle
        if (
            legacy_dark + 0.5 < dark + 0.40 * left
            and abs(otsu_dark + 0.5 - (middle + dark) / 2) <= 0.10 * left
            and abs(otsu_bright + 0.5 - (high + middle) / 2) <= 0.20 * right
        ):
            use_otsu_family = True
    if use_otsu_family:
        final_dark = int(otsu_dark)
        final_bright = _refine_bright_near_otsu(counts, final_dark, int(otsu_bright), max_value)
    else:
        # legacy와 Otsu가 크게 충돌하지 않으면 legacy valley 결과를 유지한다.
        final_dark, final_bright = int(legacy_dark), int(legacy_bright)

        # 단, bright만 tail 끝쪽으로 과도하게 밀린 경우에는 bright만 Otsu 쪽으로 되돌린다.
        if legacy_bright >= otsu_bright + max(18, bin_count // 10):
            final_bright = _refine_bright_near_otsu(counts, final_dark, int(otsu_bright), max_value)

    if final_dark >= final_bright:
        final_dark, final_bright = int(otsu_dark), int(otsu_bright)

    final_dark = max(0, min(int(final_dark), bin_count - 2))
    final_bright = max(final_dark + 1, min(int(final_bright), bin_count - 1))
    return _bins_to_native_pair((final_dark, final_bright), bin_count, max_value)
