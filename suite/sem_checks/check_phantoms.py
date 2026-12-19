"""Deterministic synthetic checks for deferred and trace-dark-phase measurements."""

import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sem import filters, make_cfg, storage, workers


def run():
    cache = storage.ImageCache()
    cfg = dict(make_cfg(cache), kind=filters.BEST)
    y, x = np.mgrid[:192, :256]
    main = (x // 25 + y // 22) % 3 == 0
    rng = np.random.default_rng(373)
    conditions = [
        (99, 188, 0, 0),
        (100, 180, 5, 0.8),
        (62, 98, 7, 1.2),
        (135, 156, 11, 1.6),
        (117, 192, 12, 2.2),
        (168, 247, 5, 1),
    ]
    errors = []
    try:
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "scene.png"
            for i, (mid, hi, sd, blur) in enumerate(conditions):
                noise = rng.normal(0, sd, x.shape)
                for radius in (0, 6, 26):
                    dark = ((x - 111) ** 2 + (y - 90) ** 2) < radius**2
                    img = np.where(dark, 22.0, np.where(main, hi, mid)).astype(np.float32)
                    if blur:
                        img = cv2.GaussianBlur(img, (0, 0), blur)
                    pic = np.clip(np.rint(img + noise), 0, 255).astype(np.uint8)
                    Image.fromarray(pic).save(p)
                    row = workers._measure_group_file(p, None, cfg, threading.Event(), lambda n: None)
                    actual = np.asarray(row[1])
                    truth = np.array([dark.mean(), (~dark & ~main).mean(), (~dark & main).mean()]) * 100
                    errors.append(np.abs(truth - actual))
                    print(i, radius, "truth", truth.round(4), "measured", actual.round(4), row[2], row[0])
                    if radius == 0:
                        assert actual[0] < 0.1 and row[0].startswith("검토 필요")
                    else:
                        assert actual[0] > 0 and abs(actual[0] - truth[0]) < 0.55
                    assert abs(sum(actual) - 100) < 1e-6
        print("max absolute error (pp)", np.max(errors, axis=0))
        print("mean absolute error (pp)", np.mean(errors, axis=0))
    finally:
        cache.close()


if __name__ == "__main__":
    run()
