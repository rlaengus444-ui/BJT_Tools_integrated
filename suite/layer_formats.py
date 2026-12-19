"""Common inspection scope, independent of the editor's supported input formats."""
from pathlib import Path

FORMATS = {'.png': 'PNG', '.bmp': 'BMP', '.jpeg': 'JPEG', '.jpg': 'JPEG', '.jpe': 'JPEG'}
EXCLUDED = frozenset(('.tif', '.tiff'))
# Includes the largest standard 8-bit bed at 400 × 800 dpi. Callers still
# enforce channel, sample-depth, archive and file-size budgets independently.
MAX_LAYER_PIXELS = 8504 * 13228


def excluded(name):
    return Path(name).suffix.casefold() in EXCLUDED
