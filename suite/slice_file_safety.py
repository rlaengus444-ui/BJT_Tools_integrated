"""Preflight slice outputs and publish completed files without truncating inputs."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import tempfile


def _identity(info):
    return info.st_dev, info.st_ino


def _stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"출력 대상은 링크가 아닌 일반 파일이어야 합니다: {path}")
    return _identity(info), info.st_size, info.st_mtime_ns, info.st_nlink


def atomic_write(destination, writer, *, overwrite=True, before_publish=None):
    """Write a sibling with the real suffix, then publish in one filesystem operation."""
    destination = Path(destination)
    fd, name = tempfile.mkstemp(prefix=".bjt-", suffix=destination.suffix, dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    published = False
    try:
        writer(temporary)
        ready = _stamp(temporary)
        if ready is None or not ready[1] or ready[3] != 1:
            raise RuntimeError(f"독립된 임시 출력 파일이 필요합니다: {destination}")
        if before_publish is not None:
            before_publish()
        if overwrite:
            os.replace(temporary, destination)
        elif os.name == "nt":
            # Windows rename fails if a competing writer created the destination.
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
        published = True
        return ready
    finally:
        if not published or (not overwrite and os.name != "nt"):
            temporary.unlink(missing_ok=True)


class OutputPlan:
    """Check all input and output identities before starting any writers."""

    def __init__(self, inputs, outputs, *, overwrite=True, allow_same_directory=False):
        self._overwrite = overwrite
        self._targets = {}
        parents = {}
        input_dirs, names, identities = set(), set(), set()

        def directory(path):
            if path not in parents:
                resolved = path.resolve(strict=True)
                parents[path] = resolved, _identity(resolved.stat())
            return parents[path]

        for item in inputs:
            source = Path(item)
            parent, identity = directory(source.parent)
            input_dirs.add(identity)
            names.add((str(parent).casefold(), source.name.casefold()))
            identities.add(_identity(source.stat()))

        for item in outputs:
            target = Path(item)
            parent, identity = directory(target.parent)
            if not allow_same_directory and identity in input_dirs:
                raise RuntimeError(f"입력 폴더와 다른 출력 폴더를 지정하세요: {target.parent}")
            key = (str(parent).casefold(), target.name.casefold())
            previous = _stamp(target)
            if key in names or (previous is not None and previous[0] in identities):
                raise RuntimeError(f"입력 파일 또는 다른 출력 파일과 겹칩니다: {target}")
            if previous is not None:
                if not overwrite:
                    raise FileExistsError(f"출력 파일이 이미 존재합니다: {target}")
                identities.add(previous[0])
            names.add(key)
            self._targets[target] = parent, identity, previous

    def write(self, destination, writer):
        """Use the verified directory even if the caller supplied a junction."""
        target = Path(destination)
        parent, identity, previous = self._targets[target]

        def check_destination():
            if target.parent.resolve(strict=True) != parent or _identity(parent.stat()) != identity:
                raise RuntimeError(f"작업 중 출력 폴더가 바뀌었습니다: {target.parent}")
            current = _stamp(target)
            if current is not None and not self._overwrite:
                raise FileExistsError(f"출력 파일이 이미 존재합니다: {target}")
            if current != previous:
                raise RuntimeError(f"작업 중 출력 대상이 바뀌었습니다: {target}")

        check_destination()
        ready = atomic_write(parent / target.name, writer, overwrite=self._overwrite,
                             before_publish=check_destination)
        self._targets[target] = parent, identity, ready
