"""Shared layer identity. Order-based pairing requires explicit review of ambiguous names."""
from pathlib import Path
import re


def number(path):
    stem = Path(path).stem
    # A collision suffix in the duplicator is a copy number, never a Z index.
    copy = re.fullmatch(r"([0-9]+)_[0-9]+", stem)
    if copy:
        return int(copy[1])
    digits = re.findall(r"[0-9]+", stem)
    return int(digits[-1]) if digits else None


def ambiguous(path):
    stem = Path(path).stem
    return bool(re.match(r"^-[0-9]", stem)) or len(re.findall(r"[0-9]+", stem)) > 1
