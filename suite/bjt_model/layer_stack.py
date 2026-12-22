"""Capture and validate the numbered images consumed by model generation."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path
import shutil

from PIL import Image

from layer_numbers import ambiguous, number
from layer_pixels import MAX_LAYER_BYTES, estimate_decode, layer_memory, open_layer
from slice_file_safety import input_stamps, reserve_folders

from .common import IMAGE_FORMATS, check_cancel, find_images


@dataclass(frozen=True)
class LayerStack:
    paths: tuple[Path, ...]
    numbers: tuple[int, ...]
    size: tuple[int, int]
    stamps: dict

    def with_images(self, paths):
        return LayerStack(paths, self.numbers, self.size, input_stamps(paths))

    def verify_images(self):
        if input_stamps(self.paths) != self.stamps:
            raise RuntimeError("작업 중 복사한 레이어 파일이 바뀌었습니다.")


def _id(info):
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class FolderSnapshot:
    physical: Path
    identity: tuple[int, int]
    paths: tuple[Path, ...]
    stamps: dict
    unsupported: tuple[str, ...]

    @classmethod
    def capture(cls, folder: Path):
        physical = folder.resolve(strict=True)
        identity = _id(physical.stat())
        paths = tuple(find_images(folder))
        extensions = Image.registered_extensions()
        unsupported = tuple(sorted(
            p.name for p in folder.iterdir()
            if not p.name.startswith(".") and p.suffix.lower() not in IMAGE_FORMATS
            and (extensions.get(p.suffix.lower()) in Image.OPEN or p.suffix.lower() in {".heic", ".heif"})
            and (p.is_file() or p.is_symlink())
        ))
        return cls(physical, identity, paths, input_stamps(paths), unsupported)


def _numbered_paths(paths):
    if not paths:
        raise FileNotFoundError("이미지 폴더에서 PNG, BMP, TIFF, JPEG 또는 WebP 레이어를 찾지 못했습니다.")
    by_number = {}
    for path in paths:
        index = number(path)
        if index is None or ambiguous(path):
            raise ValueError(f"레이어 파일명에 층 번호를 하나만 지정하세요. {path.name}")
        if index in by_number:
            raise ValueError(f"레이어 번호 {index}가 중복됩니다. {by_number[index].name}, {path.name}")
        by_number[index] = path
    numbers = tuple(sorted(by_number))
    for left, right in zip(numbers, numbers[1:]):
        if right != left + 1:
            raise ValueError(
                f"레이어 번호가 연속되지 않습니다. {left}와 {right} 사이의 파일을 확인하세요. "
                "재료가 없는 층도 배경값으로 채운 이미지가 필요합니다."
            )
    return tuple(by_number[index] for index in numbers), numbers


def inspect_stack(paths, cancel_event, *, decode=False, expected_count=None):
    """Establish the source layer order and the shared canvas."""
    paths, numbers = _numbered_paths(paths)
    if expected_count is not None and (len(paths) != expected_count or numbers[0] != 1):
        raise RuntimeError(f"생성된 레이어 번호 또는 파일 수가 예상과 다릅니다. 예상 {expected_count}장")
    stamps = input_stamps(paths)
    size = None
    for path in paths:
        check_cancel(cancel_event)
        try:
            with open_layer(path) as image:
                if image.format != IMAGE_FORMATS[path.suffix.lower()]:
                    raise ValueError("이미지 형식이 파일 확장자와 일치하지 않습니다.")
                if size is None:
                    size = image.size
                if image.size != size:
                    raise ValueError(f"레이어 해상도가 서로 다릅니다. 예상 {size}, 실제 {image.size}")
                if decode:
                    with layer_memory(estimate_decode(image), lambda: check_cancel(cancel_event)):
                        image.load()
        except (OSError, ValueError) as exc:
            raise ValueError(f"레이어를 읽을 수 없습니다. {path.name} · {exc}") from exc
    stack = LayerStack(paths, numbers, size, stamps)
    stack.verify_images()
    return stack


def copy_input_stack(source: Path, target: Path, cancel_event=None, *, expected=None):
    """Pin the source while copying, then validate the independent raster files."""
    source, target = Path(source), Path(target)
    written = {}
    try:
        with reserve_folders("모델 레이어 복사", read=[source], write=[target]) as refresh:
            snapshot = FolderSnapshot.capture(source)
            if expected is not None and snapshot != expected:
                raise RuntimeError(f"작업 중 입력 레이어 목록 또는 파일이 바뀌었습니다. {source}")
            if snapshot.unsupported:
                raise ValueError(f"지원하지 않는 레이어 형식입니다. {snapshot.unsupported[0]}")
            paths, _ = _numbered_paths(snapshot.paths)
            target.mkdir(parents=True, exist_ok=True)
            refresh()
            target_folder = target.resolve(strict=True)
            if target_folder == snapshot.physical or next(target_folder.iterdir(), None) is not None:
                raise RuntimeError(f"비어 있는 레이어 작업 폴더가 필요합니다. {target}")
            for path in paths:
                check_cancel(cancel_event)
                identity, size, mtime, _ = snapshot.stamps[path]
                if size > MAX_LAYER_BYTES:
                    raise ValueError(f"개별 이미지가 256 MiB를 초과했습니다. {path.name}")
                destination = target_folder / path.name
                with path.open("rb") as src:
                    info = os.fstat(src.fileno())
                    if (_id(info), info.st_size, info.st_mtime_ns) != (identity, size, mtime):
                        raise RuntimeError(f"복사하기 전에 입력 레이어가 바뀌었습니다. {path}")
                    with destination.open("xb") as dst:
                        written[destination] = _id(os.fstat(dst.fileno()))
                        shutil.copyfileobj(src, dst)
                    if destination.stat().st_size != size:
                        raise RuntimeError(f"입력 레이어 복사본의 파일 크기가 다릅니다. {path}")
            refresh()
            if FolderSnapshot.capture(source) != snapshot:
                raise RuntimeError(f"복사 중 입력 레이어 목록 또는 파일이 바뀌었습니다. {source}")
        with reserve_folders("복사한 모델 레이어 확인", read=[target]):
            return inspect_stack(tuple(written), cancel_event, decode=True)
    except BaseException:
        for path, identity in written.items():
            with suppress(OSError):
                if _id(path.lstat()) == identity:
                    path.unlink()
        raise
