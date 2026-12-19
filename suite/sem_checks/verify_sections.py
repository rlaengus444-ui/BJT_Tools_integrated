"""Repeatable known-label challenge. Run from tests next to section_cases.py.

Examples (from project root)
python tests/verify_sections.py --set seal --out trial.json --jobs 2
python tests/verify_sections.py --set controls dim
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from section_cases import (
    SCENES,
    dual,
    generate,
    island,
    regular_cases,
    sample,
    score,
    suite,
)
from semkit import filters, optimizer, workers

cv2.setNumThreads(1)


def measure(a):
    z, refs, shift, win, reports = optimizer.select_preprocessing(a, batch=True)
    item = optimizer.report_metadata(reports, win)
    if win == filters.FALLBACK:
        state = "hold"
        cut = item.get("fallback_base") or (110, 180)
    else:
        state = "review" if workers._review_best(item, refs, shift) else "ok"
        cut = item["recovery"]["bounds"]
    replay = optimizer.FilterRecipe.capture(win, item, refs, shift, cut).apply(a, lambda: None)
    if not np.array_equal(z, replay):
        raise AssertionError("filter replay differs")
    labels = np.uint8(z >= cut[0]) + (z >= cut[1])
    return labels, dict(
        state=state,
        bounds=cut,
        method=filters.SHORT.get(win, win),
        mask=hashlib.sha256(labels).hexdigest(),
        z=hashlib.sha256(z).hexdigest(),
        input=hashlib.sha256(a).hexdigest(),
    )


POCKET_SETS = {
    name: i * 240 for i, name in enumerate(("pockets", "pockets2", "pockets3", "pockets4", "pockets5"))
}


def one(job):
    label, i, j = job
    if label == "controls":
        im, gt = generate(i, j)
        images = [im]
        thin = np.zeros_like(im, dtype=bool)
    elif label in POCKET_SETS:
        gt, im, _ = island(i)
        thin = np.zeros_like(gt, dtype=bool)
        images = [im]
    elif label == "dim":
        gt, thin, images = dual(i, j)
    else:
        gt, im, thin = sample(i, j, *suite(label)[:3])
        images = [im]
    rows = []
    previous = None
    for side, a in enumerate(images):
        labels, r = measure(a)
        r.update(group=label, case=i, site=j, side=side)
        if gt is not None:
            r.update(score=score(gt, labels, thin))
        if previous is not None:
            r["repeat"] = 100 * np.mean(labels != previous)
        previous = labels
        rows.append(r)
    return rows


def jobs(label):
    if label == "controls":
        return [(label, i, j) for i in SCENES for j in range(3)]
    if label == "dim":
        return [(label, i, c) for i in range(8) for c in range(6)]
    if label in POCKET_SETS:
        start = POCKET_SETS[label]
        return [(label, i, 0) for i in range(start, start + 240)]
    return regular_cases(label)


def summarize(rows):
    failures = []
    for group in sorted(set(r["group"] for r in rows)):
        subset = [r for r in rows if r["group"] == group]
        scores = [r["score"] for r in subset if "score" in r]
        invalid = [r for r in subset if "score" not in r]
        failures.extend((r["case"], r["site"]) for r in invalid if r["state"] == "ok")
        dev = np.asarray([s["dev"] for s in scores])
        err = np.asarray([s["err"] for s in scores])
        print(
            f"{group}  {len(scores)} labelled, {len(invalid)} unlabelled controls. "
            f"Max-phase error mean {dev.mean():.4f} pp, p95 {np.percentile(dev, 95):.4f} pp, "
            f"worst {dev.max():.4f} pp. Pixel errors mean {err.mean():.4f}%."
        )
        repeat = [r["repeat"] for r in subset if "repeat" in r]
        if repeat:
            print(f"Within-pair disagreement {np.mean(repeat):.3f}%")
    if failures:
        raise AssertionError(f"invalid fields admitted to summary {failures}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--set",
        dest="sets",
        choices=(
            "learn",
            "blind",
            "edge",
            "audit",
            "seal",
            "dim",
            "controls",
            *POCKET_SETS,
        ),
        nargs="+",
        default=["controls"],
    )
    ap.add_argument("--jobs", type=int, choices=range(1, 7), default=2)
    ap.add_argument("--out", type=Path, help="write all metrics to a new JSON file")
    opt = ap.parse_args()
    if opt.out and opt.out.exists():
        ap.error("output file exists")
    ts = [job for label in opt.sets for job in jobs(label)]
    out = []
    with ProcessPoolExecutor(opt.jobs) as pool:
        for i, items in enumerate(pool.map(one, ts), 1):
            out.extend(items)
            if i % 25 == 0:
                print(i, len(ts), flush=True)
    if opt.out:
        with opt.out.open("x", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, default=lambda x: x.tolist(), allow_nan=False)
    summarize(out)


if __name__ == "__main__":
    main()
