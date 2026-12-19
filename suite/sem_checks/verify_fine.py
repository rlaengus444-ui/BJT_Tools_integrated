"""Reference geometry for blurred fine Si channels and small dark inclusions.

The default test isolates recovery on fixed, known intensity pairs.
Use --full to evaluate the entire automatic pipeline on the same geometries.
The generator never supplies the ground truth to the analyzer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import recovery

CONDITIONS = ((8, 1.5, 72), (10, 1.9, 66), (12, 2.2, 55), (12, 2.2, 76), (12, 2.6, 54), (16, 2.5, 41))


def reference(seed=302):
    """Fifty channels of the same nominal thickness, ten different slopes."""
    rng = np.random.default_rng(seed)
    gt = np.ones((336, 512), "B")
    thin = np.zeros_like(gt)
    for j in range(10):
        for k in range(5):
            x, y = 22 + k * 95, 18 + j * 30
            cv2.rectangle(gt, (x + 55, y - 10), (x + 77, y + 10), 2, -1)
            cv2.circle(gt, (x - 10, y + 6), rng.integers(3, 6).item(), 0, -1)
            for q in range(2):
                y0 = y + q - 1
                cv2.line(thin, (x, y0), (x + 38, y0 + j - 5), 1, 1)
    gt[thin == 1] = 2
    return gt, thin != 0, rng


def rotated(seed, control):
    """Random orientations, widths, offsets, local texture, and negative controls."""
    rng = np.random.default_rng(seed)
    gt = np.ones((480, 640), "B")
    thin = np.zeros_like(gt, dtype=bool)
    y, x = np.indices(gt.shape)
    for j in range(6):
        for i in range(8):
            cx, cy = 40 + 80 * i, 40 + 80 * j
            phi = rng.uniform(-np.pi, np.pi)
            dx, dy = rng.uniform(-2.0, 2.0, 2)
            # Include large bright areas and dark spots in controls as well.
            cv2.circle(gt, (cx - 26, cy - 26), int(rng.integers(2, 9)), 0, -1)
            cv2.ellipse(gt, (cx + 23, cy + 22), (13, 10), float(rng.uniform(-90, 90)), 0, 360, 2, -1)
            box = np.s_[cy - 34 : cy + 35, cx - 34 : cx + 35]
            xx, yy = x[box] - cx - dx, y[box] - cy - dy
            along = xx * np.cos(phi) + yy * np.sin(phi)
            across = yy * np.cos(phi) - xx * np.sin(phi)
            width = rng.uniform(1.65, 2.35)
            line = (np.abs(along) < rng.uniform(12, 25)) & (
                np.abs(across + rng.uniform(0, 1.7) * np.sin(along / 7)) < width / 2
            )
            if not control:
                thin[box] |= line & (gt[box] == 1)
    gt[thin] = 2
    return gt, thin, rng


def scene(kind, condition, seed):
    sd, blur, gap = CONDITIONS[condition]
    gt, thin, rng = reference(seed) if kind == "straight" else rotated(seed, kind == "control")
    mid = 110 if kind == "straight" else int(rng.integers(75, 139))
    levels = (20, mid, mid + gap)
    image = np.array(levels, dtype="f")[gt]
    if kind != "straight":
        # Mild grain texture, including elongated variations that are not light channels.
        noise = cv2.GaussianBlur(rng.normal(0, 1, gt.shape).astype("f"), (0, 0), 3.4, sigmaY=1.35)
        image += (noise / noise.std()) * min(0.055 * gap, 2.8)
    image = cv2.GaussianBlur(image, (0, 0), blur)
    a = np.uint8(np.clip(np.rint(image + rng.normal(0, sd, gt.shape)), 0, 255))
    if kind != "straight" and seed % 2:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 94])[1], 0)
    return a, gt, thin, levels


def run_case(kind, condition, seed, full):
    a, gt, thin, levels = scene(kind, condition, seed)
    if full:
        from verify_sections import measure

        labels, r = measure(a)
        state = r["state"]
    else:
        sd, _, gap = CONDITIONS[condition]
        low, mid, bright = levels
        # This path deliberately isolates the reconstruction from threshold estimation.
        cut = (round(low + 0.47 * (mid - low)), mid + round(0.55 * gap))
        clean = cv2.GaussianBlur(a, (0, 0), 0.8)
        z = recovery._restore_blurred(a, clean, levels, sd, 0, cut, lambda: None)
        labels = np.uint8(z >= cut[0]) + np.uint8(z >= cut[1])
        state = "component"
    core = (gt == 1) & (cv2.dilate(np.uint8(gt == 2), np.ones((9, 9), "B")) == 0)
    dark = gt == 0
    # For specificity count the entire false-positive mask as well as
    # remote errors. A halo can pass the interior-only check.
    wrong_si = (labels == 2) & (gt != 2)
    ring = cv2.dilate(thin.astype("B"), np.ones((7, 7), "B")) != 0
    return dict(
        group=kind,
        condition=condition,
        seed=seed,
        state=state,
        si_hits=int(np.sum((labels == 2) & thin)),
        si_total=int(thin.sum()),
        si_false=int(wrong_si.sum()),
        near_line_false=int((wrong_si & ring).sum()),
        si_pixels=int((labels == 2).sum()),
        dark_hits=int(np.sum((labels == 0) & dark)),
        dark_total=int(dark.sum()),
        false_light=int(np.sum((labels == 2) & core)),
        interior=int(core.sum()),
        pixels=int(a.size),
        mismatch=int(np.sum(labels != gt)),
        bias=[float(100 * ((labels == k).mean() - (gt == k).mean())) for k in range(3)],
    )


def suite(count=4, base_seed=9436):
    for j in range(len(CONDITIONS)):
        yield "straight", j, 302
        for i in range(count):
            for group in ("rotated", "control"):
                yield group, j, base_seed + 101 * j + i


def summary(rows):
    for kind in ("straight", "rotated", "control"):
        entries = [x for x in rows if x["group"] == kind]
        if not entries:
            continue

        def ratio(n, d):
            a, b = sum(x[n] for x in entries), sum(x[d] for x in entries)
            return f"{100 * a / b:.4f}%" if b else "-"

        print(
            kind,
            len(entries),
            "Si recall",
            ratio("si_hits", "si_total"),
            "dark recall",
            ratio("dark_hits", "dark_total"),
            "bright FP in interior",
            ratio("false_light", "interior"),
            "wrong pixels",
            ratio("mismatch", "pixels"),
        )


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="run the real grid and automatic thresholds")
    groups = p.add_mutually_exclusive_group()
    groups.add_argument("--held-out", action="store_true", help="16 further pairs per condition")
    groups.add_argument(
        "--more", action="store_true", help="12 new orientations and control scenes per optical condition"
    )
    p.add_argument("--out", type=Path, help="new file for the detailed results")
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("output file exists")
    jobs = suite(16, 831651) if args.held_out else suite(12, 129564) if args.more else suite()
    rows = [
        run_case(*job, args.full)
        for job in jobs
        if not (args.more or args.held_out) or job[0] != "straight"
    ]
    summary(rows)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(rows, f, allow_nan=False, ensure_ascii=False)


if __name__ == "__main__":
    main()
