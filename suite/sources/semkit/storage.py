from __future__ import annotations

import logging
import os
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

from PIL import Image

"""Protected exports and session-local image storage."""
import tempfile
import zipfile
from contextlib import contextmanager


def validate_path(path, sources, suffixes):
    path = Path(path)
    if path.suffix.lower() not in suffixes:
        raise ValueError("저장 형식을 확인하세요. " + ", ".join(suffixes))
    if path.is_symlink():
        raise ValueError("바로 가기가 아닌 다른 파일 이름을 선택하세요.")
    target = path.resolve()
    exists = path.exists()
    for source in sources:
        if not source:
            continue
        p = Path(source)
        if p.resolve() == target or (exists and p.exists() and path.samefile(p)):
            raise ValueError("원본 사진과 다른 저장 위치를 선택하세요.")
    return path


def _retry_locked(operation, *args, **kwargs):
    """Allow a brief Windows file lock to clear. Never retry a partial writer."""
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.0):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            time.sleep(delay)
    return operation(*args, **kwargs)


@contextmanager
def staged_file(path, *, exclusive=False, stream=False):
    # Keep the old result intact until all writes and validation finish on the same volume.
    fd, filename = tempfile.mkstemp(prefix=".sem-", suffix=path.suffix, dir=path.parent)
    tmp = Path(filename)
    try:
        if stream:
            # Keep the original writable handle through ZIP verification and flush.
            # Reopening a newly saved XLSX for writing can fail on Windows.
            with os.fdopen(fd, "w+b") as output:
                yield output
                output.flush()
                os.fsync(output.fileno())
        else:
            os.close(fd)
            yield tmp
            with _retry_locked(tmp.open, "rb+") as fh:
                os.fsync(fh.fileno())
        if not exclusive:
            _retry_locked(os.replace, tmp, path)
        elif os.name == "nt":
            _retry_locked(os.rename, tmp, path)
        else:
            os.link(tmp, path)
    finally:
        try:
            _retry_locked(tmp.unlink, missing_ok=True)
        except OSError:
            logging.warning("임시 파일 정리 실패 %s", tmp, exc_info=True)


def commit_book(book, path, sources):
    from xml.etree import ElementTree

    path = validate_path(path, sources, (".xlsx",))
    with staged_file(path, stream=True) as output:
        try:
            book.save(output)
        finally:
            book.close()
        output.seek(0)
        with zipfile.ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise OSError("엑셀 압축 데이터 검증 실패")
            for name in ("[Content_Types].xml", "xl/workbook.xml", "_rels/.rels"):
                ElementTree.fromstring(archive.read(name))
            for index in range(len(book.worksheets)):
                with archive.open(f"xl/worksheets/sheet{index + 1}.xml") as xml:
                    for _, element in ElementTree.iterparse(xml):
                        element.clear()


def commit_image(image, path, sources, **kwargs):
    path = validate_path(path, sources, (".png", ".tif", ".tiff"))
    with staged_file(path, stream=True) as output:
        image.save(output, format="PNG" if path.suffix.lower() == ".png" else "TIFF", **kwargs)
        output.seek(0)
        with Image.open(output) as check:
            check.verify()


class ImageCache:
    """Each open result list owns its files, including results retained after cancellation."""

    def __init__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sem-results-")
        self.directory = Path(self.temp.name)

    def put(self, pixels):
        fd, filename = tempfile.mkstemp(suffix=".png", dir=self.directory)
        path = Path(filename)
        try:
            with os.fdopen(fd, "wb") as stream:
                image = pixels if isinstance(pixels, Image.Image) else Image.fromarray(pixels)
                image.save(stream, format="PNG", compress_level=2)
            return path
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def discard(self, path):
        if path and Path(path).parent == self.directory:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                logging.warning("사용 중인 임시 이미지 %s", path)

    def clear(self):
        for path in self.directory.glob("*.png"):
            self.discard(path)

    def close(self):
        try:
            self.temp.cleanup()
        except OSError:
            logging.warning("임시 이미지 폴더 정리 실패", exc_info=True)


def run_export(widget, job, done):
    """Tk reads no workbook data, workers never read Tk state."""
    try:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sem-export")
        try:
            future = pool.submit(job)
        finally:
            pool.shutdown(wait=False, cancel_futures=False)
    except (RuntimeError, OSError, MemoryError) as error:
        # Restore the dialog's buttons/close state just as for a failed writer.
        done(error)
        return

    def poll():
        if future.done():
            done(CancelledError() if future.cancelled() else future.exception())
        else:
            widget.after(50, poll)

    widget.after(40, poll)


def _attach_analysis_png(sheet, column, row, png):
    """Scale only the drawing anchor. Keep the original pixels in xl/media."""
    from openpyxl.drawing.image import Image as XLImage

    image = XLImage(str(png))
    scale = min(1.0, 180 / image.width, 120 / image.height)
    image.width = max(1, round(image.width * scale))
    image.height = max(1, round(image.height * scale))
    sheet.add_image(image, f"{column}{row}")
    sheet.row_dimensions[row].height = 96
