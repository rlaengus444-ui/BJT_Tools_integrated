"""Same structure and same shot noise, different readout gains. Synthetic labels only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from section_cases import sample, score
from verify_sections import measure


def contrast_pair(case, site, seed=86712):
    """Span the transition from raw to denoised edge evidence."""
    low, mid, gap, noise, blur = (
        (20, 65, 21, 8.9, 0.82),
        (86, 139, 20, 9.1, 0.79),
        (118, 175, 18, 8.4, 1.14),
        (25, 89, 23, 11.7, 0.96),
        (70, 130, 24, 8.7, 1.8),
        (65, 119, 15, 10.5, 1.02),
    )[case]
    gt, _, fine = sample(0, site, seed, (360, 480), True)
    rng = np.random.default_rng(seed + site * 7 + case * 41)
    im = cv2.GaussianBlur(np.array([low, mid, mid + gap], "f")[gt], (0, 0), blur)
    field = cv2.GaussianBlur(rng.normal(0, 1, gt.shape).astype("f"), (0, 0), 5)
    im += field * (0.065 * gap / field.std())
    im += rng.normal(0, noise, gt.shape).astype("f")
    base = np.uint8(np.rint(np.clip(im, 0, 255)))
    if site % 2:
        base = cv2.imdecode(cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    gain, offset = (0.82, 31) if site % 3 else (0.72, 43)
    other = np.uint8(np.clip(np.rint(base.astype("f") * gain + offset), 0, 255))
    return gt, fine, (base, other)


def evaluate(case, site, seed):
    gt, thin, images = contrast_pair(case, site, seed)
    previous = None
    records = []
    for side, a in enumerate(images):
        labels, record = measure(a)
        record.update(case=case, site=site, side=side, score=score(gt, labels, thin))
        if previous is not None:
            record["repeat"] = 100 * float(np.mean(previous != labels))
        previous = labels
        records.append(record)
    return records


def summary(results):
    dif = [r["repeat"] for r in results if r["side"]]
    delta = [r["score"]["dev"] for r in results]
    wrong = [r["score"]["err"] for r in results]
    print(
        len(dif),
        "pairs",
        "repeat pixel %",
        np.mean(dif),
        "wrong labels %",
        np.mean(wrong),
        "fraction pp mean / max",
        np.mean(delta),
        max(delta),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=86712)
    p.add_argument("--sites", type=int, default=12)
    args = p.parse_args()
    if args.out.exists():
        p.error("output file exists")
    if args.sites < 1:
        p.error("sites must be positive")
    cv2.setNumThreads(1)
    rows = []
    for case in range(6):
        for site in range(args.sites):
            rows.extend(evaluate(case, site, args.seed))
        print("condition", case + 1, len(rows), flush=True)
    summary(rows)
    args.out.write_text(
        json.dumps(rows, ensure_ascii=False, default=lambda x: x.tolist(), allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
