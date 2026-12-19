"""Independent sparse Si pockets, with known geometry and variable brightness, grain size and focus."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from section_cases import score
from verify_sections import measure


def make_case(k):
    rng = np.random.default_rng(746292 + k)
    shape = (384, 512)
    y, x = np.indices(shape)
    gt = np.ones(shape, np.uint8)
    spacing = (58, 68, 78, 88)[k % 4]
    for oy in range(spacing // 2, shape[0], spacing):
        for ox in range(spacing // 2, shape[1], spacing):
            yn, xn = rng.uniform(-0.17, 0.17, 2) * spacing
            r = rng.uniform(10, 17)
            angles = rng.uniform(-1, 1) + np.arange(8) * np.pi * 0.25
            rx = rng.uniform(0.6, 1.3, 8) * r
            ry = rx * rng.uniform(0.65, 1.35)
            path = np.column_stack([ox + xn + rx * np.cos(angles), oy + yn + ry * np.sin(angles)])
            cv2.fillPoly(gt, [np.int32(path)], 2)
            if rng.random() < 0.42:
                angle = rng.uniform(0.0, np.pi * 2)
                vx, vy = int(ox + xn), int(oy + yn)
                cv2.line(
                    gt,
                    (vx, vy),
                    (vx + int(0.50 * spacing * np.cos(angle)), vy + int(0.50 * spacing * np.sin(angle))),
                    2,
                    int(rng.integers(1, 5)),
                )
    for _ in range((0, 6, 19, 45)[(k // 4) % 4]):
        u, v = rng.integers(0, shape)
        r = int(rng.integers(3, 10))
        cv2.ellipse(
            gt, (int(v), int(u)), (r, int(rng.integers(2, r + 1))), rng.uniform(0, 180), 0, 360, 0, -1
        )
    low = rng.uniform(5, 34)
    mid = rng.uniform(max(77, low + 54), 146)
    sig = rng.uniform(9, 17)
    high = mid + sig * rng.uniform(2.25, 3.4)
    blur = rng.uniform(1.5, 2.6)
    a = cv2.GaussianBlur(np.array([low, mid, high], "f")[gt], (0, 0), blur)
    field = cv2.GaussianBlur(rng.normal(0, 1, shape).astype("f"), (0, 0), 4.0, sigmaY=1.65)
    a += field * (rng.uniform(0.1, 2) / field.std())
    if k % 3 == 0:
        a += (
            (y / shape[0] - 0.5) * rng.uniform(-0.22, 0.22)
            + (x / shape[1] - 0.5) * rng.uniform(-0.22, 0.22)
        ) * (high - mid)
    a += rng.normal(0, sig, shape).astype("f")
    a = np.uint8(np.clip(np.rint(a), 0, 255))
    if k % 2 == 1:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    return gt, a, [low, mid, high, sig, blur]


def verify(k):
    gt, a, params = make_case(k)
    m, d = measure(a)
    d.update(trial=k, params=params, score=score(gt, m, np.zeros_like(gt, bool)))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", choices=("first", "second", "extra", "unseen"), default="first")
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    t = p.parse_args()
    if t.out and t.out.exists():
        p.error("기존 결과를 보호하기 위해 새 파일명을 선택하세요.")
    start = {"first": 0, "second": 160, "extra": 320, "unseen": 480}[t.set]
    with ProcessPoolExecutor(t.jobs) as pool:
        rows = []
        for i, row in enumerate(pool.map(verify, range(start, start + 160)), 1):
            rows.append(row)
            if i % 40 == 0:
                print(i, flush=True)
    d = np.array([v["score"]["dev"] for v in rows])
    print(
        t.set,
        len(d),
        "mean, p95, worst (pp)",
        d.mean(),
        np.percentile(d, 95),
        d.max(),
        ">3pp",
        int(sum(d > 3)),
        "worst case",
        rows[d.argmax()]["trial"],
    )
    if t.out:
        with t.out.open("x", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
