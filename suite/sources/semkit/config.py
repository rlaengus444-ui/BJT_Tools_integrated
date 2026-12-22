from __future__ import annotations

from pathlib import Path

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore
except (ImportError, OSError):
    DND_FILES = None
    TkinterDnD = None


APP_TITLE = "SEM 이미지 분석 · 정밀 최적 분석  |  2026.12.20 수정 10 · 미량 C 대조"
SUPPORTED_FILETYPES = [
    ("지원 이미지", "*.png *.jpg *.jpeg *.gif *.bmp *.tif *.tiff *.webp"),
    ("PNG", "*.png"),
    ("JPEG", "*.jpg *.jpeg"),
    ("GIF", "*.gif"),
    ("BMP", "*.bmp"),
    ("TIFF", "*.tif *.tiff"),
    ("WebP", "*.webp"),
    ("모든 파일", "*.*"),
]


class RegionPreferences:
    """Keep the two established switches independent and compatible with older installs."""

    def __init__(self, directory: Path | None):
        self.directory = directory

    def read(self, key, default=True):
        if self.directory is None:
            return default
        try:
            raw = (self.directory / f"sem-{key}.txt").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            return default
        return {"1": True, "0": False}.get(raw, default)

    def write(self, key, enabled):
        if self.directory is None:
            return
        from semkit.storage import staged_file

        self.directory.mkdir(parents=True, exist_ok=True)
        with staged_file(self.directory / f"sem-{key}.txt") as draft:
            draft.write_text("1" if enabled else "0", encoding="ascii")
