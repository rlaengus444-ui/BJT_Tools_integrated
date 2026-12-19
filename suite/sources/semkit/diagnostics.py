from __future__ import annotations

import logging
import sys
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

from semkit.app import (
    ColorAreaAnalyzerApp,
)
from semkit.kernel import (
    _grid_histogram,
    _GridSearch,
)
from semkit.recovery import (
    BoundaryOptions,
)
from semkit.reports import (
    GroupReport,
    PercentReport,
)
from semkit.storage import _retry_locked
from semkit.thresholds import (
    _multi_otsu_3class_bins,
)
from semkit.workers import (
    _measure_group_file,
)


def self_test(root):
    import io
    import tempfile
    import time

    from openpyxl import load_workbook

    app = None
    try:
        root.withdraw()
        app = ColorAreaAnalyzerApp(root)
        root.update_idletasks()
        if not app.histogram_canvas.canvas.winfo_exists():
            return 3
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "test.png"
            pixels = np.tile(np.repeat(np.uint8([8, 120, 215]), 72), (144, 1))
            Image.fromarray(pixels).save(p)
            settings = dict(
                whole=True,
                crop=False,
                footer=False,
                kind="끔",
                measure=True,
                options=BoundaryOptions(),
                balance=False,
                cache=app._cache,
                strength=None,
                amount=None,
                passes=None,
                radius=3,
                white=False,
                gray=False,
                names=app._class_names(),
                colors=app._class_colors(),
            )
            row = _measure_group_file(p, None, settings, Event(), lambda n: None)
            row = row._replace(reference="자가 검사")
            path = Path(directory) / "result.xlsx"
            GroupReport([p], list("ABCDEFGHI"), settings, {0: row}).write(path, True)
            book = load_workbook(io.BytesIO(_retry_locked(path.read_bytes)))
            try:
                sheet = book.active
                valid = (
                    len(book.worksheets) == 2
                    and abs(sum(row[1]) - 100) < 1e-7
                    and sheet["M1"].value == "분석 결과 이미지"
                    and sheet["M2"].value is None
                    and sheet["N1"].value == "추정 근거"
                    and sheet["N2"].value == row[8]
                    and len(sheet._images) == 1
                    and sheet._images[0].anchor._from.col == 12
                )
            finally:
                book.close()
            _retry_locked(path.unlink)
            # Exercise the actual Tk -> background search -> measured snapshot -> workbook path.
            y, x = np.indices((384, 448))
            bands = np.choose((x // 28 + y // 26) % 9, [25, 110, 195, 110, 110, 195, 110, 110, 110])
            noise = np.random.default_rng(35).normal(0, 6, x.shape)
            synthetic = (bands + noise + x * 0.04).astype(np.uint8)
            specimen = Path(directory) / "정밀.png"
            Image.fromarray(synthetic).save(specimen)
            app._balance_var.set(True)
            app.load_image_from_path(specimen)
            deadline = time.monotonic() + 35
            while app.is_busy:
                if time.monotonic() > deadline:
                    raise TimeoutError("정밀 분석 시간 초과")
                root.update()
                time.sleep(0.01)
            winner = app._reports.get(app._winner, {})
            if (
                not winner.get("trials")
                or len(app._reports) != 4
                or not winner.get("balance", {}).get("tiles")
            ):
                raise RuntimeError("전처리 비교 또는 밝기 추정 실패")
            snapshot = app._current_result_row()
            single = Path(directory) / "single.xlsx"
            PercentReport(snapshot["__names"])._write_area_percent_xlsx(single, [snapshot])
            book = load_workbook(io.BytesIO(_retry_locked(single.read_bytes)))
            try:
                if (
                    book["분석 조건"].cell(2, 44).value != str(specimen.absolute())
                    or abs(sum(book.active.cell(2, c).value for c in (2, 3, 4)) - 100) > 1e-7
                ):
                    raise RuntimeError("정밀 분석 보고서 검증 실패")
            finally:
                book.close()
            _retry_locked(single.unlink)
            _retry_locked(specimen.unlink)
            _retry_locked(p.unlink)
            # Exercise the optional five-strength path against independent OpenCV calls.
            import cv2
            from semkit.kernel import NLM_LEVELS, fused_nlm

            probe = np.random.default_rng(71).integers(39, 102, (257, 265), dtype=np.uint8)
            bank = fused_nlm(probe, lambda: None)
            if bank is not None:
                for i, level in enumerate(NLM_LEVELS):
                    if not np.array_equal(bank[i], cv2.fastNlMeansDenoising(probe, None, level, 7, 15)):
                        raise RuntimeError("유사 패턴 평균 가속 결과 불일치")
            grid = _GridSearch()
            hist = _grid_histogram(pixels)
            if _multi_otsu_3class_bins(hist, accelerator=grid) != _multi_otsu_3class_bins(hist):
                return 4
            if sys.platform == "win32" and not grid.native:
                return 5
        return 0 if valid else 6
    except Exception:
        logging.exception("SEM installation check failed")
        import traceback

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="sem-self-test-", suffix=".log", delete=False
        ) as logfile:
            traceback.print_exc(file=logfile)
        if sys.stderr is not None:
            print("SEM self-test log", logfile.name, file=sys.stderr)
        return 7
    finally:
        if app is not None:
            app._executor.shutdown(wait=True)
            app._cache.close()
        root.destroy()
