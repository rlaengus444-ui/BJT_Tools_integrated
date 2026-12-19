"""BED ×100 replay and separate controlled tests for pixel size vs focus.

The photographs test repeatability only. The synthetic tests double the
geometry *before* noise and blur. They never resample a measured SEM photograph.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from verify_fine import CONDITIONS, reference, rotated
from verify_bed50 import filters, images, measure, recovery, workers
from semkit import optimizer


def paired_cases():
    for case in (0, 2, 4, 5):
        sd, blur, gap = CONDITIONS[case]
        for kind in ("line", "rotated", "control"):
            seed = 6071 + 13 * case
            truth, slender, _ = reference(seed) if kind == "line" else rotated(seed, kind == "control")
            # Use a fixed field containing full features across all three conditions.
            truth = truth[:240, :320]
            slender = slender[:240, :320]
            for scale, spread in ((1, 1), (2, 1), (2, 2)):
                gt = truth.repeat(scale, 0).repeat(scale, 1)
                thin = slender.repeat(scale, 0).repeat(scale, 1)
                level = np.asarray([20, 110, 110 + gap], "f")[gt]
                signal = cv2.GaussianBlur(level, (0, 0), blur * spread)
                noise = np.random.default_rng(seed).normal(0, sd, gt.shape)
                raw = np.clip(np.rint(signal + noise), 0, 255).astype("B")
                for switch in (False, True):
                    result = optimizer.select_preprocessing(
                        raw, batch=True, options=recovery.BoundaryOptions(restore_details=switch)
                    )
                    z, _, _, win, reports = result
                    meta = optimizer.report_metadata(reports, win)
                    rec = optimizer.recovery_record(reports, win) or {}
                    held = win == filters.FALLBACK
                    bounds = (meta.get("fallback_base") or (110, 180)) if held else rec["bounds"]
                    mask = (z >= bounds[0]).astype("B") + (z >= bounds[1])
                    yield dict(
                        case=case,
                        kind=kind,
                        scale=scale,
                        blur_scale=spread,
                        enabled=switch,
                        held=held,
                        applied=bool(rec.get("applied")),
                        thin=int(thin.sum()),
                        hits=int(np.sum((mask == 2) & thin)),
                        false_si=int(np.sum((mask == 2) & (gt != 2))),
                        pixels=int(gt.size),
                        mismatch=int(np.sum(mask != gt)),
                        si_error=float(100 * ((mask == 2).mean() - (gt == 2).mean())),
                    )


def verify_real(folder):
    reference_path = Path(__file__).with_name("bed100.tsv")
    with reference_path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 425 or len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("100배 검증 기준표의 수량을 확인하세요.")
    for i, rec in enumerate(rows, 1):
        name = rec["id"]
        if name != Path(name).name or not name.startswith("100x_"):
            raise ValueError(name)
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha"]:
            raise ValueError(f"원본 불일치 · {name}")
        result = measure(path)
        x, y, r, b = result.region
        raw = images.raw_to_gray_native(images.load_image_preserve_depth(path))
        z = result.picture.recipe.apply(raw[y:b, x:r].copy(), lambda: None)
        lo, hi = result.bounds
        labels = 1 + (z >= lo).astype("uint16") + (z >= hi)
        if (
            tuple(map(int, rec["region"].split(","))) != result.region
            or tuple(map(int, rec["bounds"].split(","))) != result.bounds
            or rec["method"] != result.picture.recipe.method
            or rec["label"] != result.label
            or hashlib.sha256(labels).hexdigest() != rec["mask"]
            or workers._pixel_digest(labels, result.region) != result.picture.digest
            or not np.allclose(
                result.percentages, [float(s) for s in rec["values"].split(",")], rtol=0, atol=1e-6
            )
        ):
            raise AssertionError(name)
        if i % 25 == 0:
            print(f"{i} / {len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="100x_ 사진이 있는 폴더. 생략하면 모의 영상만 사용")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.folder:
        verify_real(args.folder)
    else:
        for row in paired_cases():
            print(json.dumps(row), flush=True)
