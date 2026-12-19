"""Numerical crop checks on 50x fields. Only the input folder is read.
Ground truth is the extent of the added exterior, not the composition of any micrograph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from verify_bed50 import images, records

cv2.setNumThreads(1)


def cases(a, i):
    rng = np.random.default_rng(673122 + i)
    # numerical probes, four connected black exteriors at different angles/widths
    for k in range(4):
        axis = (k + i) % 4
        b = a.copy()
        v = [b, b[::-1], b.T, b.T[::-1]][axis]
        row, cols = v.shape
        start, stop = [(27, 13), (36, 84), (63, 127), (202, 265)][k]
        z = np.linspace(start, stop, cols) + np.sin(np.arange(cols) / 32.0) * 2.6
        z = np.rint(z).astype("i")
        depth = int(z.max())
        outside = np.arange(depth)[:, None] < z
        v[:depth][outside] = rng.integers(0, 5, outside.sum(), dtype="B")
        yield ("narrow", "band", "slope", "wide")[k], b, axis, depth, z
    b = a.copy()
    b[:, :120] = int(0.88 * np.median(a[::3, ::3]))
    yield "gray", b, None, None, None
    b = cv2.multiply(a, 0.49)
    yield "dim", b, None, None, None
    b[:, :88] = 0
    yield "dim_black", b, 2, 88, np.full((b.shape[0],), 88)


def corner_probe(a, i, dim):
    """Reserve two connected borders with independent slopes, including the shared corner."""
    rng = np.random.default_rng(3579 + i)
    z = cv2.multiply(a, 0.56) if dim else a.copy()
    v = np.rot90(z, i % 4)
    h, w = v.shape
    left = np.linspace(*rng.uniform([33, 75], [69, 153]), h)[:, None]
    top = np.linspace(*rng.uniform([52, 21], [89, 40]), w)
    mask = (np.arange(w) < left) | (np.arange(h)[:, None] < top)
    v[mask] = rng.integers(0, 2 if dim else 5, mask.sum(), dtype="B")
    ext = np.rot90(mask, -(i % 4))
    p = images._material_rect(z)
    x, y, r, b = p or (0, 0, z.shape[1], z.shape[0])
    k = "corner_dim" if dim else "corner"
    return dict(k=k, i=i, rect=p, remain=int(np.count_nonzero(ext[y:b, x:r])), extra=0)


def check(a, i):
    result = []
    for k, b, side, depth, y in cases(a, i):
        h, w = b.shape
        val = images._material_rect(b)
        cuts = (val[1], h - val[3], val[0], w - val[2]) if val else (0, 0, 0, 0)
        if side is None:
            extra = sum(cuts)
            cut = remaining = 0
        else:
            cut = cuts[side]
            extra = sum(cuts) - cut
            remaining = int(np.maximum(y - cut, 0).sum())
        result.append(dict(i=i, k=k, side=side, depth=depth, cut=cut, remain=remaining, extra=extra))
    for dim in (False, True):
        result.append(corner_probe(a, i, dim))
    return result


def summary(rows):
    for key, n in Counter(s["k"] for s in rows).items():
        tests = [t for t in rows if t["k"] == key]
        extra = sum(t["extra"] > 0 for t in tests)
        uncut = sum(t["remain"] > 0 for t in tests)
        margin = [t["cut"] - t["depth"] for t in tests if t.get("depth") and not t["remain"]]
        print(
            key,
            n,
            "residual border",
            uncut,
            "extra sides",
            extra,
            "median/max margin",
            (np.median(margin), max(margin)) if margin else "-",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("output exists")
    known = records()
    inputs = {p.name: p for p in args.folder.iterdir() if p.is_file() and not p.is_symlink()}
    results = []
    for i in (
        range(len(known)) if args.all else (0, 3, 82, 92, 163, 207, 275, 304, 305, 308, 311, 312, 314, 333)
    ):
        row = known[i]
        path = inputs[row["파일명"]]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["원본SHA256"]:
            raise ValueError(path)
        frame = images.load_image_preserve_depth(path)
        rect, _ = images._plan_roi(frame, None, True, True)
        if (rect or (0, 0, frame.width, frame.height)) != (0, 0, 1280, 960):
            raise AssertionError(f"unexpected crop {path} {rect}")
        a = images.raw_to_gray_native(frame)[:960].copy()
        if hashlib.sha256(a).hexdigest() != row["원본영역SHA256"]:
            raise ValueError(path)
        results.extend(check(a, i))
        if i % 50 == 49:
            print(i + 1, flush=True)
    summary(results)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(results, f, allow_nan=False)


if __name__ == "__main__":
    main()
