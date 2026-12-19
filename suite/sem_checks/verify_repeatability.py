"""Test the same ×50 ROI in five exposure or orientation conditions.

The baseline is regenerated once per image, checked against the saved
pixel record in the accompanying text, and kept in memory. The transformations
are stability challenges. No changed mask is a ground-truth composition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from verify_bed50 import images, records
from verify_sections import measure

CHANGES = ("flip", "plus", "compressed", "drift", "rotate")
QUICK = (0, 35, 92, 93, 94, 163, 164, 186, 214, 225, 232, 272, 273, 274, 277, 278, 286, 301, 308, 312, 324)


def vary(a, kind):
    if kind == "rotate":
        return np.rot90(a).copy()
    if kind == "flip":
        return a[::-1, ::-1].copy()
    if kind == "plus":
        # Include clipped fields even if the input already has one saturated pixel.
        add = min(40, 255 - int(a.max())) or 12
        return cv2.add(a, add)
    if kind == "compressed":
        return np.clip(np.rint(a.astype("f") * 0.82 + 31), 0, 255).astype("B")
    if kind == "drift":
        h, w = a.shape
        slope = (2 * np.linspace(-0.5, 0.5, h)[:, None] - np.linspace(-0.5, 0.5, w)[None, :]) * 0.11
        return np.clip(np.rint(a * (1 + slope)), 0, 255).astype("B")
    raise ValueError(kind)


def compare(m, ref):
    def pct(a):
        return np.bincount(a.ravel(), minlength=3) * 100.0 / a.size

    return [float((m != ref).mean() * 100), *(pct(m) - pct(ref)).tolist()]


def evaluate(task):
    path, row, changes = task
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["원본SHA256"]:
        raise ValueError(f"원본 불일치 {path.name}")
    a = images.raw_to_gray_native(images.load_image_preserve_depth(path))[:960].copy()
    if a.shape != (960, 1280) or hashlib.sha256(a).hexdigest() != row["원본영역SHA256"]:
        raise ValueError(f"영역 불일치 {path.name}")
    ref, base = measure(a)
    if (
        base["mask"] != row["마스크후SHA256"]
        or base["z"] != row["전처리후SHA256"]
        or base["state"] != {"완료": "ok", "검토": "review", "보류": "hold"}[row["상태"]]
        or base["method"] != row["전처리"]
        or ",".join(map(str, base["bounds"])) != row["경계후"]
    ):
        raise AssertionError(f"기준과 다른 분류 {path.name}")
    results = []
    for kind in changes:
        x = vary(a, kind)
        value, r = measure(x)
        if kind == "rotate":
            m = np.rot90(value, -1)
            if r["bounds"] != base["bounds"] or r["state"] != base["state"] or np.any(m != ref):
                raise AssertionError(f"반시계 방향 90도 회전 후 불일치 {path.name}")
        else:
            m = value[::-1, ::-1] if kind == "flip" else value
        results.append(
            dict(
                file=path.name,
                change=kind,
                diff=compare(m, ref),
                same_cut=r["bounds"] == base["bounds"],
                same_state=r["state"] == base["state"],
                same_method=r["method"] == base["method"],
                **r,
            )
        )
    return results


def summarize(rows, changes):
    for kind in changes:
        d = np.array([r["diff"] for r in rows if r["change"] == kind], float)
        px = d[:, 0]
        pp = np.abs(d[:, 1:]).max(axis=1)
        print(
            f"{kind} {len(d)}장  픽셀 불일치 평균 {px.mean():.6f}% · 최대 {px.max():.6f}% · 5% 초과 {sum(px > 5)}장  "
            f"상별 최대 변화 평균 {pp.mean():.6f}%p · 최대 {pp.max():.6f}%p"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="원본 050x_ 사진 폴더")
    p.add_argument("--all", action="store_true", help="전체 334장으로 검사")
    p.add_argument("--change", choices=CHANGES, nargs="+", default=CHANGES)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--out", type=Path, help="상세 결과를 새 JSON으로 저장")
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("이미 같은 이름의 파일이 있습니다.")
    changes = tuple(dict.fromkeys(args.change))
    photos = {p.name: p for p in args.folder.iterdir() if p.is_file() and not p.is_symlink()}
    selected = [r for i, r in enumerate(records()) if args.all or i in QUICK]
    tasks = [(photos[row["파일명"]], row, changes) for row in selected if row["파일명"] in photos]
    if len(tasks) != len(selected):
        p.error("공유 사진 일부가 없습니다.")
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, res in enumerate(pool.map(evaluate, tasks), 1):
            results.extend(res)
            if i % 10 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    summarize(results, changes)
    if args.out:
        with args.out.open("x", encoding="utf8") as file:
            json.dump(results, file, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
