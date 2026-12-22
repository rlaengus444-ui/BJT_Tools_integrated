from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Condition
from typing import NamedTuple

import numpy as np
from PIL import Image

from semkit.filters import (
    BEST,
    FALLBACK,
    PHASE_NAME,
    SHORT,
    _manual_filter,
    reference_warning,
)
from semkit.images import (
    ImageData,
    _plan_roi,
    load_image_preserve_depth,
    raw_to_gray_native,
)
from semkit.kernel import intensity_histogram
from semkit.shading import batch_coefficients
from semkit.measurement import (
    analyze_threshold,
    indexed_attachment,
)
from semkit.optimizer import (
    FilterRecipe,
    report_metadata,
    select_preprocessing,
)
from semkit.recovery import (
    _correct_boundaries,
)
from semkit.thresholds import (
    calculate_histogram_valley_thresholds,
)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ullTotalPhys",
            "ullAvailPhys",
            "ullTotalPageFile",
            "ullAvailPageFile",
            "ullTotalVirtual",
            "ullAvailVirtual",
            "ullAvailExtendedVirtual",
        )
    ]


def _free_mb():
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPhys // 1048576
    return 0


def _batch_workers(n):
    cpus = os.cpu_count() or 1
    mb = _free_mb()
    return min(n, 3 if cpus >= 12 and mb >= 1350 else 2 if cpus >= 6 and mb >= 880 else 1)


class _ImageSlots:
    """Reserve an estimate before decoding. Never increase the budget while jobs are active."""

    def __init__(self, limit):
        self.limit = limit
        self.guard = Condition()
        self.taken = self.reserved = self.budget = 0

    def measure(self, path, rect, settings, cancelled, progress):
        if cancelled.is_set():
            raise CancelledError()
        if path.stat().st_size == 0:
            raise ValueError("빈 이미지 파일입니다.")
        try:
            with Image.open(path) as head:
                pixels = head.width * head.height
        except Image.UnidentifiedImageError as exc:
            raise ValueError("손상되었거나 지원하지 않는 이미지입니다.") from exc
        units = self.limit if pixels > 2_000_000 else 1
        estimate = 64 + (pixels * 170 + 1048575) // 1048576
        with self.guard:
            while True:
                if cancelled.is_set():
                    raise CancelledError()
                available = _free_mb()
                if not self.taken:
                    # Do not wait for ourselves. With a known critical shortage
                    # reject this file before decoding and keep the other rows.
                    if available and available < estimate + 128:
                        raise MemoryError(
                            f"메모리 부족 · 여유 {available} MB, 예상 사용량 {estimate} MB. "
                            "메모리를 확보한 후 이 사진을 다시 분석하세요."
                        )
                    self.budget = max(0, available - 560)
                    break
                if (
                    self.taken + units <= self.limit
                    and self.reserved + estimate <= self.budget
                    and available >= estimate + 560
                ):
                    break
                self.guard.wait(0.12)
            self.taken += units
            self.reserved += estimate
        try:
            return _measure_group_file(path, rect, settings, cancelled, progress)
        finally:
            with self.guard:
                self.taken -= units
                self.reserved -= estimate
                self.guard.notify_all()


def _review_best(item, refs, offset):
    info = item["recovery"]
    notes = []
    if item.get("edge_contact"):
        notes.append(item["edge_contact"])
    if item.get("peak_warning"):
        notes.append(item["peak_warning"])
    if item.get("reference_source", "").startswith("고명도"):
        notes.append(item["reference_source"])
    if item.get("cross_unavailable"):
        notes.append("원본 대조 불가")
    if item.get("audit", {}).get("warning"):
        notes.append(item["audit"]["warning"])
    if info.get("aligned") and not info.get("corroborated"):
        notes.append(f"원본 대조 · {info.get('adjusted', 'Si')} 경계 보정")
    if info["applied"]:
        notes.append("미세 조직 복원")
    elif info["width"] is None or info.get("reason") == "흐림 감지 · 미세 복원 꺼짐":
        notes.append(info["reason"])
    if item["balance"].get("applied"):
        notes.append("위치별 밝기 보정")
    elif item["balance"].get("reason") == "보정 시 명암 범위 초과":
        notes.append("명암 범위 초과")
    decision = item.get("decision", {})
    if not info.get("corroborated"):
        if decision.get("reason") and (decision.get("moves") or decision["reason"].startswith("저대비")):
            notes.append(decision["reason"])
        elif item["reference_source"].startswith("저대비"):
            notes.append("저대비")
    warning = reference_warning(refs, info["bounds"], offset)
    if warning:
        notes.append(warning.removeprefix("검토 필요 · "))
    return notes


@dataclass(frozen=True)
class DeferredAttachment:
    """Keep the digest, crop request and winning settings until the user requests a PNG."""

    requested: tuple | None
    digest: bytes
    source_digest: bytes
    recipe: FilterRecipe | None = None

    def materialize(self, path, settings, cache, stop):
        replay = dict(settings, cache=cache, cache_images=True, verify_picture=self)
        try:
            row = _ImageSlots(1).measure(path, self.requested, replay, stop, lambda n: None)
        except CancelledError:
            raise
        except Exception as exc:
            raise ValueError(
                f"{path.name} · 첨부용 영상 재생성 실패. 원본과 분석 조건을 확인하세요. {exc}"
            ) from exc
        return row[6]


def _pixel_digest(arr, region):
    h = hashlib.sha256()
    h.update(str((arr.dtype.str, arr.shape, tuple(region))).encode())
    h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return h.digest()


class GroupMeasurement(NamedTuple):
    label: str
    percentages: tuple
    bounds: tuple
    mode: str
    region: tuple
    balance: str
    picture: object
    crop: str
    reference: str
    reviewable: bool
    source_digest: bytes
    approved: bool = False
    calibration: str = ""
    source_audit: dict | None = None


def _measure_group_file(path, rect, settings, cancelled, progress):
    """No Tk access. Snapshot the attachment policy when the batch starts."""
    requested = rect
    expected = settings.get("verify_picture")
    recipe = expected.recipe if expected else None
    selection = None
    blocked = False
    render = settings.get("cache_images", True)

    def check():
        if cancelled.is_set():
            raise CancelledError()

    check()
    source = load_image_preserve_depth(path, tiff_limit=settings.get("tiff_limit"))
    rect, crop_note = _plan_roi(
        source, None if settings.get("whole") else rect, settings["footer"], settings.get("crop", False)
    )
    rect = rect or (0, 0, source.width, source.height)
    x, y, right, bottom = rect
    source_digest = _pixel_digest(source.array, rect)
    if expected is not None and source_digest != expected.source_digest:
        raise ValueError("처음 측정한 원본 또는 분석 영역과 일치하지 않습니다.")
    options = settings["options"]
    review = []
    measurement = source
    gray = None
    mode = source.source_description if source.bit_depth == 16 else "원본"
    manual_phase = False
    if source.bit_depth == 16 and "(추정)" in mode:
        review.append(f"분석 상한 {source.max_value} 추정")
    balance = "해당 없음"
    bounds = None
    deferred = None
    report_source = ""
    calibration = ""
    kind = settings.get("kind", BEST)
    check()
    if source.bit_depth == 8 and kind != "끔" and settings.get("measure", True):
        gray = raw_to_gray_native(source)
        cropped = gray[y:bottom, x:right].copy()
        if recipe is not None:
            prepared = recipe.apply(cropped, check)
            bounds = recipe.bounds
        elif kind == BEST:
            prepared, refs, offset, winner, reports = select_preprocessing(
                cropped, cancelled, progress, settings["balance"], options, batch=True
            )
            meta = report_metadata(reports, winner)
            selection = (winner, meta, refs, offset)
            blocked = winner == FALLBACK and meta.get("local_status", "hold") == "hold"
            record = meta.get("balance", {})
            calibration = batch_coefficients(record)
            report_source = meta.get("reference_source", "")
            balance = (
                "꺼짐"
                if not settings["balance"]
                else (
                    "적용"
                    if record.get("applied")
                    else "미적용 · " + record.get("reason", "보정 불필요")
                )
            )
            if winner == FALLBACK:
                deferred = meta
                mode = (
                    "위치별 보정 후 유사 패턴 평균"
                    if record.get("applied")
                    else "유사 패턴 평균 (노이즈만 감소)"
                )
                if meta.get("provisional"):
                    mode = "국소 잡음 보정 (보류)"
                    if meta["provisional"].get("ridge_pixels"):
                        mode += " · 미세 Si 복원"
                if not blocked:
                    mode = mode.replace("(보류)", "(교차 확인)")
                if meta.get("local_status") != "ok":
                    note = meta.get("guidance") or "통과 후보 없음 · 노이즈만 감소"
                    if warning := meta.get("audit", {}).get("warning"):
                        note += " · " + warning
                    review.append(note)
            else:
                item = reports[winner]
                bounds = item["recovery"]["bounds"]
                mode = SHORT[winner]
                review.extend(_review_best(item, refs, offset))
        else:
            prepared, refs, offset, _ = _manual_filter(
                cropped, kind, settings["strength"], settings["passes"], settings["amount"]
            )
            mode = SHORT[kind]
            manual_phase = kind == PHASE_NAME
            if manual_phase and refs is None:
                mode = "유사 패턴 평균 (노이즈만 감소)"
        check()
        measurement = ImageData(prepared, 8, 1, 255, prepared, "")
    if bounds is None:
        roi = raw_to_gray_native(source)[y:bottom, x:right] if measurement is source else prepared
        counts = intensity_histogram(roi, source.max_value)
        base = (
            deferred["fallback_base"]
            if deferred is not None
            else calculate_histogram_valley_thresholds(counts, source.max_value)
        )
        bounds, _ = _correct_boundaries(
            measurement, rect if measurement is source else None, counts, base, options, check
        )
        if bounds is None:
            if source.bit_depth == 16:
                raise ValueError("16비트 자동 경계 없음 · 단일 분석에서 경계를 직접 설정하세요.")
            bounds = tuple(round(t / 255 * source.max_value) for t in (110, 180))
            blocked = True
            review.append("자동 경계 없음 · 기본 경계 사용")
    if manual_phase:
        warning = reference_warning(refs, bounds, offset)
        if warning:
            review.append(warning.removeprefix("검토 필요 · "))
    check()
    segmented, labels, results = analyze_threshold(
        measurement,
        *bounds,
        0,
        rect if measurement is source else None,
        settings["white"],
        settings["gray"],
        settings["radius"],
        settings["names"],
        settings["colors"],
        gray_pairs=settings.get("gray_pairs", False),
        check=check,
        render=render and gray is None,
        intensity_stats=False,
    )
    check()
    if not render or expected is not None:
        digest = _pixel_digest(labels, rect)
        if expected is not None and digest != expected.digest:
            raise ValueError("처음 측정한 분류 결과와 일치하지 않습니다.")
    if render:
        image = (
            indexed_attachment(gray, rect, labels, results)
            if gray is not None
            else Image.fromarray(segmented)
        )
        check()
        if settings.get("compare_only"):
            return Image.fromarray(source.preview_rgb8), image.convert("RGB")
        cache = settings["cache"]
        png = cache.put(image)
        if cancelled.is_set():
            cache.discard(png)
            raise CancelledError()
    else:
        check()
        recipe = FilterRecipe.capture(*selection, bounds) if selection is not None else None
        png = DeferredAttachment(requested, digest, source_digest, recipe)
    label = "검토 필요 · " + " / ".join(review) if review else "완료"
    return GroupMeasurement(
        label,
        tuple(r.percent for r in results),
        tuple(bounds),
        mode,
        rect,
        balance,
        png,
        crop_note,
        report_source,
        bool(review) and not blocked,
        source_digest,
        calibration=calibration,
        source_audit=selection[1].get("audit") if selection is not None else None,
    )


def comparison_images(path, row, settings, stop):
    """Return only the selected pair. Do not create a cache file or rerun the grid."""
    if stop.is_set():
        raise CancelledError()
    if isinstance(row.picture, DeferredAttachment):
        replay = dict(settings, cache_images=True, compare_only=True, verify_picture=row.picture)
        return _ImageSlots(1).measure(path, row.picture.requested, replay, stop, lambda _: None)
    source = load_image_preserve_depth(path, tiff_limit=settings.get("tiff_limit"))
    if row.source_digest != _pixel_digest(source.array, row.region):
        raise ValueError("처음 측정한 원본과 일치하지 않습니다.")
    with Image.open(row.picture) as picture:
        return Image.fromarray(source.preview_rgb8), picture.convert("RGB")
