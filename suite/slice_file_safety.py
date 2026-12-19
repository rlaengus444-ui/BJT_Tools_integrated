"""Preflight slice outputs and publish completed files without truncating inputs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import stat
import tempfile
import threading


# One process, one registry for all lazy-loaded tools. The lock protects the
# registry only. Path resolution, I/O and Tk callbacks must never run inside it.
_registry_lock = threading.Lock()
_folder_users = {}


def _folder_keys(path):
    path = Path(path).resolve(strict=False)
    keys = {('path', os.path.normcase(str(path)))}
    try:
        info = path.stat()
    except FileNotFoundError:
        pass  # Reserve the resolved name until the output directory is made.
    else:
        if info.st_ino:
            keys.add(('id', info.st_dev, info.st_ino))
    return keys


def input_folders(paths):
    """Resolve every selection, including explicitly nested directories."""
    return {p if p.is_dir() else p.parent for p in map(Path, paths)}


def _inside(roots, writes):
    return next((folder for folder in writes if any(folder.is_relative_to(root) for root in roots)), None)


@contextmanager
def reserve_folders(activity, *, read=(), write=(), read_trees=()):
    """Claim a complete set or none. Refresh after making output directories.

    This complements OutputPlan's per-file checks. It is local to this process
    and never substitutes for checking external changes before publishing.
    """
    recursive = set(map(Path, read_trees))
    paths = dict.fromkeys((*map(Path, read), *recursive), False)
    paths.update(dict.fromkeys(map(Path, write), True))
    owner = object()
    initial = {}

    def refresh():
        keys = {}
        trees, writes = set(), set()
        for path, writing in paths.items():
            current = _folder_keys(path)
            if not initial.setdefault(path, current).issubset(current):
                raise RuntimeError(f'작업 중 폴더가 바뀌었습니다. {path}')
            initial[path] = current
            for key in current:
                if key[0] == 'path':
                    if path in recursive:
                        trees.add(Path(key[1]))
                    if writing:
                        writes.add(Path(key[1]))
                prior = keys.get(key)
                if not prior or writing:
                    keys[key] = path, writing
        with _registry_lock:
            for other, (name, held, claimed_trees, claimed_writes) in _folder_users.items():
                if other is owner:
                    continue
                child = _inside(trees, claimed_writes) or _inside(claimed_trees, writes)
                if child is not None:
                    raise RuntimeError(f'「{name}」 작업의 폴더 범위가 겹칩니다. {child}')
                for key in keys.keys() & held.keys():
                    path, writing = keys[key]
                    if writing or held[key][1]:
                        raise RuntimeError(f'「{name}」 작업에서 사용하는 폴더입니다. 작업을 마친 뒤 다시 시도하세요. {path}')
            _folder_users[owner] = activity, keys, trees, writes

    refresh()
    try:
        yield refresh
    finally:
        with _registry_lock:
            _folder_users.pop(owner, None)


def _identity(info):
    return info.st_dev, info.st_ino


def check_stack_destination(folder, names, layer_extensions):
    """Match editor layer names only. Never decode existing output to check for stale files."""
    from layer_formats import FORMATS
    # Include even JPEG aliases read by inspection but never emitted by this editor.
    protected = FORMATS.keys() | set(layer_extensions)
    planned = {os.path.normcase(name) for name in names}
    for path in Path(folder).iterdir():
        if (not path.name.startswith('.bjt-') and path.suffix.lower() in protected
                and os.path.normcase(path.name) not in planned):
            raise RuntimeError(f'이번 출력에 없는 이미지가 남아 있습니다. 새 폴더를 선택하세요. {path.name}')


@dataclass(frozen=True)
class CompletedStack:
    """A successful export, kept in memory only for the editor → inspection handoff."""
    folder: Path
    files: dict
    excluded: int = 0

    @classmethod
    def capture(cls, folder, paths):
        from layer_formats import FORMATS
        stamps = {}
        skipped = 0
        for path in paths:
            if path.suffix.lower() not in FORMATS or path.name.startswith('.'):
                skipped += 1
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f'일반 레이어 파일이 아닙니다. {path}')
            stamps[os.path.normcase(path.name)] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        return cls(Path(folder).resolve(), stamps, skipped)

    def verify(self, folder, observed):
        files = {os.path.normcase(path.name): stamp for path, stamp in observed.items()}
        if Path(folder).resolve() != self.folder or files != self.files:
            raise ValueError('출력 완료 후 레이어 목록이나 파일이 변경되었습니다. 결과 폴더를 확인하세요.')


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
            if source.is_symlink():
                raise RuntimeError(f'입력 파일이 링크입니다. {source}')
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
