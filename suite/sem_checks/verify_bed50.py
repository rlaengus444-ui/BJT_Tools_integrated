"""Replay the BED ×50 check against the original 334 images in the shared folder."""

import argparse
import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np
from comparison import independent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sources"))
from semkit import filters, images, recovery, workers


def records():
    text = (ROOT / "검증_세부수치.txt").read_text(encoding="utf-8-sig")
    block = text.split("[BED50-334-r8]\n", 1)[1].split("[/BED50-334-r8]", 1)[0]
    rows = list(csv.DictReader(block.splitlines(), delimiter="\t"))
    if len(rows) != 334 or len({r["원본SHA256"] for r in rows}) != 334:
        raise ValueError("검증 기준 목록을 확인하세요.")
    prior = text.split("[BED50-334]\n", 1)[1].split("[/BED50-334]", 1)[0]
    before = list(csv.DictReader(prior.splitlines(), delimiter="\t"))
    for a, b in zip(before, rows, strict=True):
        if (a["파일명"], a["원본SHA256"], a["마스크후SHA256"]) != (
            b["파일명"],
            b["원본SHA256"],
            b["마스크전SHA256"],
        ):
            raise ValueError("이전 기준과 입력이 다릅니다.")
    return rows


def analysis_settings():
    return dict(
        kind=filters.BEST,
        whole=True,
        balance=True,
        measure=True,
        options=recovery.BoundaryOptions(),
        white=False,
        gray=False,
        radius=3,
        names=["C", "SiC", "Si"],
        colors=[(20, 20, 20), (100, 100, 100), (255, 255, 255)],
        cache_images=False,
        crop=True,
        footer=True,
    )


def measure(path):
    return workers._measure_group_file(path, None, analysis_settings(), Event(), lambda _: None)


def verify(path, row, result=None):
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["원본SHA256"]:
        raise ValueError(f"입력 불일치  {path.name}")
    if result is None:
        result = measure(path)
    recipe = result.picture.recipe
    state = "보류" if recipe.method == filters.FALLBACK else "완료" if result.label == "완료" else "검토"
    raw = images.raw_to_gray_native(images.load_image_preserve_depth(path))
    x, y, r, b = result.region
    z = recipe.apply(raw[y:b, x:r].copy(), lambda: None)
    lo, hi = result.bounds
    labels = (z >= lo).astype(np.uint8) + (z >= hi)
    reference, ratios = independent(raw[y:b, x:r].copy())
    disagreement = 100 * np.mean(labels != reference)
    checks = {
        "별도 대조": abs(disagreement - float(row["불일치후"])) < 1e-6
        and np.allclose(ratios, [float(row[k]) for k in ("비교C", "비교SiC", "비교Si")], rtol=0, atol=1e-6),
        "영역": tuple(result.region) == (0, 0, 1280, 960),
        "상태": state == row["상태"] and not result.approved and result.reviewable == (state == "검토"),
        "전처리": filters.SHORT.get(recipe.method, recipe.method) == row["전처리"],
        "입력픽셀": hashlib.sha256(raw[y:b, x:r].copy()).hexdigest() == row["원본영역SHA256"],
        "전처리픽셀": hashlib.sha256(z).hexdigest() == row["전처리후SHA256"],
        "경계": f"{lo},{hi}" == row["경계후"],
        "분율": np.allclose(
            result.percentages, [float(row[k]) for k in ("C후", "SiC후", "Si후")], rtol=0, atol=0.000001
        ),
        "분류": hashlib.sha256(labels).hexdigest() == row["마스크후SHA256"],
        "재현": workers._pixel_digest((labels + 1).astype(np.uint16), result.region)
        == result.picture.digest,
    }
    return [k for k, v in checks.items() if not v]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="050x_ 원본 사진 폴더")
    parser.add_argument("--all", action="store_true", help="변경된 사진과 대표 사진 외에 전체 검증")
    parser.add_argument("--timing", action="store_true", help="대표 12장의 일괄 분석 시간과 분류 결과 확인")
    args = parser.parse_args()
    if args.timing and args.all:
        parser.error("--timing과 --all 중 하나만 사용하세요.")
    files = {p.name: p for p in args.folder.iterdir() if p.is_file() and not p.is_symlink()}
    selected = [
        row
        for i, row in enumerate(records())
        if args.all
        or row["보완"] != "유지"
        or i in (0, 90, 164, 92, 93, 94, 214, 221, 252, 255, 256, 277, 278)
    ]
    if args.timing:
        ref = records()
        selected = [ref[i] for i in (0, 1, 15, 35, 90, 92, 102, 165, 241, 265, 315, 327)]
    if any(r["파일명"] not in files for r in selected):
        parser.error("필요한 사진이 누락되었습니다. 공유 폴더의 파일명을 유지하세요.")
    cv2.setNumThreads(3 if args.timing else 2)
    failed = 0
    jobs = [(files[r["파일명"]], r, None) for r in selected]
    if args.timing:
        paths = [job[0] for job in jobs]
        t0 = perf_counter()
        with ThreadPoolExecutor(3) as pool:
            measured = list(pool.map(measure, paths))
        print(f"12장 분석 {perf_counter() - t0:.3f}초 · 동시 3장 · 첨부 꺼짐", flush=True)
        jobs = list(zip(paths, selected, measured, strict=True))
    with ThreadPoolExecutor(3) as pool:
        for i, problems in enumerate(pool.map(lambda job: verify(*job), jobs)):
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
            if problems:
                print(selected[i]["파일명"], problems)
                failed += 1
    print(f"일치 {len(selected) - failed} / {len(selected)}")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
