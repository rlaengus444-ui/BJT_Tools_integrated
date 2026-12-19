"""Re-render independently estimated shapes and test focus loss on real fields.

The masks define *synthetic* truth only for the re-rendered inputs. Source
photos have no phase annotation. A defocus comparison measures repeatability
against the original classification, never chemical ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from comparison import independent
from section_cases import score
from verify_bed50 import images, records
from verify_sections import measure

cv2.setNumThreads(1)


def render(gt, k, i):
    rng = np.random.default_rng(627261 + i)
    h, w = gt.shape
    y, x = (int(rng.integers(0, v // 2)) for v in (h, w))
    mask = gt[y : y + h // 2, x : x + w // 2].copy()
    mode = k % 3
    sd = rng.uniform(7.0, 12.0)
    levels = ([7.0, 44.0, 95.0], [24.0, 130.0, 182.0], [80.0, 145.0, 145.0 + rng.uniform(1.4, 2.5) * sd])[
        mode
    ]
    blur = rng.uniform(1.78, 2.53) if mode != 2 else rng.uniform(0.68, 1.36)
    base = cv2.GaussianBlur(np.array(levels, "f")[mask], (0, 0), blur)
    field = cv2.GaussianBlur(rng.normal(0, 1, base.shape).astype("f"), (0, 0), 6)
    base += field * (1.0 / field.std())
    base += rng.normal(0, sd, base.shape).astype("f")
    base = np.uint8(np.clip(np.rint(base), 0, 255))
    if k % 2:
        base = cv2.imdecode(cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    return mask, base


def defocus(raw, i):
    rng = np.random.default_rng(162171 + i)
    blur = rng.uniform(1.68, 2.22)
    gain = rng.uniform(0.71, 1.01)
    sigma = rng.uniform(7.0, 13.0)
    a = (
        cv2.GaussianBlur(raw.astype("f"), (0, 0), blur) * gain
        + rng.normal(0, sigma, raw.shape).astype("f")
        + rng.uniform(-1.0, 12.0)
    )
    a = np.uint8(np.clip(np.rint(a), 0, 255))
    if i % 2 == 0:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    return a[240:720, 320:960].copy()


def source_ids(n=334):
    first = list(map(int, np.random.default_rng(10173591).choice(n, 216, replace=False)))
    return first + [i for i in range(n) if i not in first]


def asymmetric(gt, k):
    rng = np.random.default_rng(7568333 + k)
    y = rng.integers(0, 560)
    x = rng.integers(0, 720)
    labels = gt[y : y + 384, x : x + 512].copy()
    # Wide Si contrast and high asymmetry. Only these artificial inputs have known labels.
    c = rng.uniform(0, 26)
    mid = c + rng.uniform(34, 79)
    top = min(255, mid + rng.uniform(105, 180))
    sig = rng.uniform(8.5, 16.5)
    blur = rng.uniform(0.48, 1.25)
    a = cv2.GaussianBlur(np.array([c, mid, top], "f")[labels], (0, 0), blur)
    field = cv2.GaussianBlur(rng.normal(0, 1, labels.shape).astype("f"), (0, 0), 3.6)
    a += field * (rng.uniform(0, 4) / field.std())
    a += rng.normal(0, sig, a.shape).astype("f")
    b = np.uint8(np.clip(np.rint(a), 0, 255))
    if k % 2:
        b = cv2.imdecode(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 91])[1], 0)
    return labels, b


def evaluate(task):
    k, i, p, row, focus, strong = task
    if hashlib.sha256(p.read_bytes()).hexdigest() != row["원본SHA256"]:
        raise ValueError(f"원본 불일치 {p.name}")
    a = images.raw_to_gray_native(images.load_image_preserve_depth(p))[:960].copy()
    if a.shape != (960, 1280) or hashlib.sha256(a).hexdigest() != row["원본영역SHA256"]:
        raise ValueError(f"분석 영역 불일치 {p.name}")
    if focus:
        original, info = measure(a)
        if info["mask"] != row["마스크후SHA256"]:
            raise ValueError(f"원본 분류 불일치 {p.name}")
        gt = original[240:720, 320:960]
        image = defocus(a, i)
    else:
        reference, _ = independent(a)
        gt, image = asymmetric(reference, k) if strong else render(reference, k, i)
    masks, result = measure(image)
    result.update(
        file=p.name,
        i=i,
        case="defocus" if focus else "asymmetric" if strong else ("dim", "blur", "weak")[k % 3],
        order=k,
        truth_sha=hashlib.sha256(gt.tobytes()).hexdigest(),
        score=score(gt, masks, np.zeros_like(gt, bool)),
    )
    return result


def test_list(rows, folder, all_fields, focus, strong=False):
    if strong:
        index = source_ids(len(rows))
    else:
        index = list(range(len(rows)))
        np.random.default_rng(932509).shuffle(index)
    photos = {p.name: p for p in folder.iterdir() if p.is_file() and not p.is_symlink()}
    jobs = []
    for k, i in enumerate(index):
        row = rows[i]
        if focus and row.get("초점시험") != "Y":
            continue
        if row["파일명"] not in photos:
            raise FileNotFoundError(row["파일명"])
        jobs.append((k, i, photos[row["파일명"]], row, focus, strong))
        if not all_fields and len(jobs) == 12:
            break
    if not jobs:
        raise ValueError("검증 파일 목록과 버전을 확인하세요.")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--all", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--asymmetric", action="store_true", help="SiC와 Si의 명암 차이가 큰 모의 단면 검사")
    mode.add_argument(
        "--defocus", action="store_true", help="원본과 인위적으로 흐려진 단면의 분류 재현성 대조"
    )
    parser.add_argument("--jobs", choices=(1, 2, 3), default=2, type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("다른 출력 파일명을 지정하세요.")
    jobs = test_list(records(), args.folder, args.all, args.defocus, args.asymmetric)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = []
        for n, r in enumerate(pool.map(evaluate, jobs), 1):
            results.append(r)
            if n % 20 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    for key in sorted({r["case"] for r in results}):
        sub = [r for r in results if r["case"] == key]
        dev = [x["score"]["dev"] for x in sub]
        err = [x["score"]["err"] for x in sub]
        print(
            key,
            len(sub),
            f"Max-phase delta mean {np.mean(dev):.4f} pp, max {max(dev):.4f} pp, pixel disagreement {np.mean(err):.4f}%.",
        )
    if args.out:
        data = json.dumps(results, ensure_ascii=False, default=lambda a: a.tolist(), allow_nan=False)
        with args.out.open("x", encoding="utf8") as dest:
            dest.write(data)


if __name__ == "__main__":
    main()
