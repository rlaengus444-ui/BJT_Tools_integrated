from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np

from semkit.filters import (
    BEST,
    FALLBACK,
    _manual_filter,
)
from semkit.images import (
    ImageData,
    raw_to_gray_native,
)
from semkit.kernel import intensity_histogram
from semkit.measurement import (
    analyze_threshold,
)
from semkit.optimizer import (
    recovery_record,
    report_metadata,
    select_preprocessing,
)
from semkit.recovery import (
    BoundaryOptions,
    _correct_boundaries,
)
from semkit.thresholds import (
    calculate_histogram_valley_thresholds,
)

"""Compute a preview, its histogram and the exact thresholds in one cancellable task."""


@dataclass(frozen=True)
class Request:
    rect: tuple | None
    kind: str
    strength: float | None
    amount: float | None
    passes: int | None
    balance: bool
    options: BoundaryOptions
    measure: bool


@dataclass
class Preview:
    processed: ImageData | None
    refs: tuple | None
    offset: int
    winner: str
    reports: dict
    sigma: float | None
    compare: tuple | None
    histogram: np.ndarray
    first: tuple | None
    thresholds: tuple | None
    note: str


def prepare_preview(source, req, stop, counter):
    def check():
        if stop.is_set():
            raise CancelledError()

    if stop.wait(0.07):
        raise CancelledError()
    x, y, r, b = req.rect or (0, 0, source.width, source.height)
    region = np.s_[y:b, x:r]
    raw = raw_to_gray_native(source)
    crop = raw[region]
    processed = refs = sigma = compare = None
    winner, reports, offset = "", {}, 0
    frozen = None
    if source.bit_depth == 8 and req.kind != "끔":
        if req.kind == BEST:
            result, refs, offset, winner, reports = select_preprocessing(
                crop, stop, lambda n: counter.__setitem__(0, n), req.balance, req.options
            )
            frozen = recovery_record(reports, winner)
        else:
            result, refs, offset, sigma = _manual_filter(
                crop, req.kind, req.strength, req.passes, req.amount
            )
        check()
        # Preserve full coordinates for the viewer without a second full RGB array.
        working = raw.copy()
        working[region] = result
        processed = ImageData(working, 8, 1, 255, raw, source.source_description, source.source_dpi)
        source_hist = intensity_histogram(crop, 255)
        processed_hist = intensity_histogram(result, 255)
        original_cut = calculate_histogram_valley_thresholds(source_hist, 255)
        if frozen:
            final_cut = frozen["base"]
        elif winner == FALLBACK:
            final_cut = report_metadata(reports, winner)["fallback_base"]
        else:
            final_cut = calculate_histogram_valley_thresholds(processed_hist, 255)
        compare = original_cut, final_cut
    check()
    using = processed is not None and req.measure
    data = processed if using else source
    if processed is not None:
        hist = processed_hist if using else source_hist
    else:
        hist = intensity_histogram(crop, data.max_value)
    check()
    if using and frozen:
        first, bounds, note = frozen["base"], frozen["bounds"], frozen["notes"]
        if frozen["applied"]:
            note += " / 복원 후 분포 · 복원 전 경계 유지"
    else:
        first = (
            compare[int(using)]
            if compare
            else calculate_histogram_valley_thresholds(hist, data.max_value)
        )
        bounds, note = _correct_boundaries(data, req.rect, hist, first, req.options, check)
    check()
    if using and report_metadata(reports, winner).get("carbon"):
        note = (note + " / " if note else "") + "C 원본 확인 후 분포 · 경계 유지"
    return Preview(processed, refs, offset, winner, reports, sigma, compare, hist, first, bounds, note)


def classify(frame, inputs, stop):
    def check():
        if stop.is_set():
            raise CancelledError()

    return analyze_threshold(
        frame,
        inputs["lo"],
        inputs["hi"],
        0,
        inputs["roi"],
        inputs["white"],
        inputs["gray"],
        inputs["radius"],
        inputs["names"],
        inputs["colors"],
        gray_pairs=inputs["pairs"],
        check=check,
    )
