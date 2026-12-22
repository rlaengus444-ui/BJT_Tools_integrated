"""Apply the carbon check and then assess the fixed automatic segmentation."""

from __future__ import annotations

from semkit import audit
from semkit.carbon import CarbonProbe, verify_carbon
from semkit.confidence import corroborated
from semkit.filters import FALLBACK
from semkit.kernel import _grid_histogram


def refine_carbon(raw, result, meta, options, check):
    """Only the automatic 8-bit workflow is eligible. Keep the upper mask fixed."""
    z, refs, offset, winner, reports = result
    if not options.restore_details or options.dark_rise or options.isolated or options.second:
        return result
    if winner == FALLBACK:
        signal = meta.get("provisional")
        if (
            not signal
            or signal.get("minority")
            or signal.get("core_cut") is not None
            or signal.get("empty_dark")
            or signal.get("faint")
            or signal.get("upper_fit")
            or signal.get("spatial_fit")
            or not signal["peak"]
        ):
            return result
        probe = CarbonProbe.create(
            (signal["dark"], signal["mid"]), signal["sigma"], -signal["shift"], meta["fallback_base"]
        )
        if signal["dark"] is None and not signal.get("sparse_peak") and not signal.get("uncertain_blur"):
            sigma = signal["sigma"]
            low, high = meta["fallback_base"]
            if sigma >= 4 and signal["mid"] >= 3 * sigma and signal["ratio"] <= 0.48 and 0 < low < high:
                probe = CarbonProbe(None, signal["mid"], sigma, -signal["shift"], low, high)
    else:
        rec = meta["recovery"]
        if rec["width"] is None or rec.get("uncertain_blur"):
            return result
        probe = CarbonProbe.create(refs, meta["noise_sigma"], offset, rec["bounds"])
    if probe is None:
        return result
    corrected, added, removed = verify_carbon(raw, z, probe, check)
    if added + removed:
        meta["carbon"] = dict(
            added=added,
            removed=removed,
            weak=probe.dark is None,
            probe=(probe.dark, probe.middle, probe.sigma, probe.offset, probe.low, probe.high),
        )
        meta["reference_source"] += f" · C 원본 확인 +{added:,} / −{removed:,}픽셀"
        return corrected, refs, offset, winner, reports
    return result


def assess_fixed(raw, result, meta, limits, options, check):
    if (
        not limits
        or options.dark_rise
        or options.isolated
        or options.second
        or options.white
        or options.gray
    ):
        return
    z, refs, offset, winner, _ = result
    report = audit.assess(raw, z, limits, check)
    if report is None:
        # No new auto-promotions when the source bands cannot be separated.
        if winner != FALLBACK:
            meta["cross_unavailable"] = True
            meta["reference_source"] += " · 원본 대조 불가"
        return
    meta["audit"] = report
    meta["reference_source"] += " · " + audit.describe(report)
    if winner == FALLBACK:
        state = meta["local_status"] = audit.local_status(meta)
        if state != "hold":
            prefix = "국소 교차 확인"
            meta["guidance"] = meta["guidance"].replace("선택 보류", prefix)
            meta["reference_source"] = meta["reference_source"].replace("선택 보류", prefix)
        return
    if not report["warning"] and report["close"] and not options.highlights:
        if corroborated(raw, z, meta, refs, offset, _grid_histogram):
            info = meta["recovery"]
            info["corroborated"] = True
            shift = " / ".join(f"{a}→{b}" for a, b in zip(info["base"], limits))
            meta["reference_source"] += f" · 두 영역 교차 확인 (C / Si 경계 {shift})"
