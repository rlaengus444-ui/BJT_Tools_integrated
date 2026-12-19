"""Verify previously measured SiSiC fields without shipping any microscopy images."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sources"))
from semkit.images import ImageData
from semkit.measurement import analyze_threshold
from semkit.optimizer import (
    FALLBACK,
    SHORT,
    FilterRecipe,
    report_metadata,
    select_preprocessing,
)

QUICK = (0, 10, 27, 55, 65, 92, 120, 144, 156, 180, 202, 240, 248, 267, 294, 313)


def digest(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def check(root, ref):
    index = ref["index"]
    path = (root / ref["filename"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("자료 폴더 밖의 경로")
    raw = np.load(path, allow_pickle=False)[:960].copy()
    if digest(raw) != ref["input_sha"]:
        raise ValueError(f"{index} 입력 사진 불일치")
    start = perf_counter()
    z, refs, shift, kind, report = select_preprocessing(raw, batch=True)
    selected = perf_counter()
    row = report.get(kind, {})
    if kind == FALLBACK:
        cuts = report_metadata(report, kind)["fallback_base"] or (110, 180)
    else:
        cuts = row["recovery"]["bounds"]
    recipe = FilterRecipe.capture(kind, report_metadata(report, kind), refs, shift, cuts)
    restored = recipe.apply(raw, lambda: None)
    elapsed = (selected - start, perf_counter() - selected)
    fr = ImageData(z, 8, 1, 255, z, "test")
    mask = (analyze_threshold(fr, *cuts, 0)[1] - 1).astype(np.uint8)
    result = dict(
        z_sha=digest(z),
        mask_sha=digest(mask),
        bounds=list(cuts),
        counts=np.bincount(mask.ravel(), minlength=3).tolist(),
        method=SHORT.get(kind, kind),
        fallback=kind == FALLBACK,
        off=shift,
        **{k: row.get(k) for k in ("strength", "sharpen", "iterations", "score")},
    )
    issues = [k for k in result if result[k] != ref[k]]
    if not np.array_equal(z, restored):
        issues.append("replay")
    return index, issues, elapsed


def main():
    parser = argparse.ArgumentParser(description="SEM 정밀 분석 회귀 검사")
    parser.add_argument("root", type=Path, help="기존 검증용 NPY 폴더의 상위 경로")
    parser.add_argument("--all", action="store_true", help="대표 16장 대신 314장 모두 검사")
    parser.add_argument(
        "--previous", action="store_true", help="수정 3 기준과 비교해 의도적으로 바꾼 경계도 차이로 보고"
    )
    args = parser.parse_args()
    refs = json.loads((HERE / "sem_reference.json").read_text(encoding="utf-8"))
    if not args.previous:
        changes = json.loads((HERE / "sem_changes.json").read_text(encoding="utf-8"))
        for index, delta in changes.items():
            ref = refs[int(index)]
            allowed = {"input_sha", "counts", "bounds", "mask_sha"}
            if not ref["fallback"]:
                allowed.add("z_sha")  # The strong-blur guard runs before detail restoration.
            if (
                ref["index"] != int(index)
                or ref["input_sha"] != delta["input_sha"]
                or set(delta) != allowed
            ):
                raise ValueError("변경된 회귀 기준을 확인하세요.")
            ref.update(delta)
        changes8 = json.loads((HERE / "sem_changes_r8.json").read_text(encoding="utf-8"))
        for index, delta in changes8.items():
            ref = refs[int(index)]
            mutable = set(ref) - {"index", "filename"}
            if (
                ref["index"] != int(index)
                or ref["input_sha"] != delta.get("input_sha")
                or not delta.keys() <= mutable
            ):
                raise ValueError("수정 8의 원본 해시와 변경 항목을 확인하세요.")
            ref.update(delta)
    sample = refs if args.all else [refs[i] for i in QUICK]
    root = args.root.resolve()
    if not all((root / r["filename"]).is_file() for r in sample):
        parser.error("검증용 NPY 파일을 찾지 못했습니다. 경로를 확인하세요.")
    cv2.setNumThreads(3)
    failures, times = [], []
    with ThreadPoolExecutor(3) as pool:
        for n, (i, issues, elapsed) in enumerate(pool.map(lambda ref: check(root, ref), sample), 1):
            times.append(elapsed)
            if n % 20 == 0:
                print(f"{n}/{len(sample)}", flush=True)
            if issues:
                failures.append((i, issues))
                print(i, issues)
    print(f"일치 {len(sample) - len(failures)} / {len(sample)}")
    print("필터 선택 및 재현 중앙값(초)", np.median(times, axis=0))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
