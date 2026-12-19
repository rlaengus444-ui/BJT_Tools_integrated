"""Bounded file reads without allocating the entire safety limit up front."""
from io import BytesIO


def read_bounded(stream, limit, *, expected_size=None):
    """Read through EOF or one byte over the limit, whichever comes first."""
    result = BytesIO()
    remaining = limit + 1
    while remaining:
        size = min(64 * 1024, remaining)
        block = stream.read(size)
        if not block:
            break
        result.write(block)
        remaining -= len(block)
        # A short regular-file read reaching the observed size already saw EOF.
        # The CSV caller independently checks both reads and both file identities.
        if len(block) < size and expected_size is not None and result.tell() >= expected_size:
            break
    return result.getvalue()
