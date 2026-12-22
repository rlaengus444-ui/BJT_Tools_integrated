"""Reserve slice folders and preflight file publication without truncating inputs."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import uuid


PENDING_STACK = '.bjt-stack-pending.json'
_CLAIM_NAME = re.compile(r'[0-9]{20}-[0-9a-f]{32}\.claim')


def _claims_directory():
    if os.name == 'nt':
        local = Path(os.environ.get('LOCALAPPDATA') or tempfile.gettempdir())
        return local / 'BJT Studio' / 'folder-claims-v1'
    return Path(tempfile.gettempdir()) / f'bjt-folder-claims-v1-{os.getuid()}'


def _lock_file(handle, *, wait):
    """Lock byte zero for the lifetime of a handle, including on process exit."""
    try:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            mode = msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK
            msvcrt.locking(handle.fileno(), mode, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(handle.fileno(), mode)
    except OSError as exc:
        if not wait and exc.errno in (errno.EACCES, errno.EAGAIN):
            return False
        raise
    return True


def _plain_file(info):
    return (stat.S_ISREG(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _claim_file(path, handle=None):
    info = path.lstat()
    if (not _plain_file(info) or info.st_nlink != 1
            or (os.name != 'nt' and info.st_uid != os.getuid())):
        raise RuntimeError(f'폴더 예약 기록을 안전하게 확인할 수 없습니다. {path}')
    identity = _identity(info)
    if handle is not None and _identity(os.fstat(handle.fileno())) != identity:
        raise RuntimeError(f'폴더 예약 기록이 바뀌었습니다. {path}')
    return identity


@contextmanager
def _claim_gate(directory):
    # Do filesystem path resolution and any callbacks outside the registry lock.
    path = directory / 'registry.lock'
    try:
        gate = path.open('x+b', buffering=0)
    except FileExistsError:
        _claim_file(path)
        gate = path.open('r+b', buffering=0)
    with gate:
        _claim_file(path, gate)
        _lock_file(gate, wait=True)
        _claim_file(path, gate)
        yield


def _other_claims(directory, own_path):
    for record in sorted(directory.glob('*.claim')):
        if record == own_path or not _CLAIM_NAME.fullmatch(record.name):
            continue
        try:
            _claim_file(record)
            handle = record.open('r+b', buffering=0)
        except (FileNotFoundError, RuntimeError):
            continue
        with handle:
            identity = _claim_file(record, handle)
            stale = _lock_file(handle, wait=False)
            # Claim records are written under the gate, with byte zero reserved for the lock.
            handle.seek(1)
            try:
                owner = json.loads(handle.read())
            except ValueError:
                if stale:
                    continue
                raise RuntimeError(f'활성 폴더 예약 기록을 읽을 수 없습니다. {record}')
        if not stale:
            yield record, owner
        elif isinstance(owner, dict) and owner.get('claim') == record.name:
            with suppress(FileNotFoundError):
                if _claim_file(record) == identity:
                    record.unlink()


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


def _check_pending_stacks(folders, trees):
    for folder in folders:
        marker = folder / PENDING_STACK
        if os.path.lexists(marker):
            _pending_stack_error(marker)
    for root in trees:
        marker = next(root.rglob(PENDING_STACK), None)
        if marker is not None:
            _pending_stack_error(marker)


def _pending_stack_error(marker):
    raise RuntimeError(f'이전 출력의 복구 기록이 남아 있습니다. 같은 폴더에 다시 저장해 복구하세요. {marker}')


@contextmanager
def reserve_folders(activity, *, read=(), write=(), read_trees=(), recover_stacks=False):
    """Claim a complete set or none. Refresh after making output directories.

    The registry is shared by this user's app processes on the same machine.
    Stack publishers may recover an interrupted transaction in a write folder.
    """
    readers = set(map(Path, read))
    recursive = set(map(Path, read_trees))
    paths = dict.fromkeys(readers | recursive, False)
    paths.update(dict.fromkeys(map(Path, write), True))
    if not paths:
        yield lambda: None
        return

    directory = _claims_directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or (os.name != 'nt' and (info.st_uid != os.getuid() or info.st_mode & 0o022))):
        raise RuntimeError(f'폴더 예약 디렉터리를 안전하게 확인할 수 없습니다. {directory}')
    claim_path = None
    claim = None
    claim_id = None
    initial = {}

    def refresh():
        nonlocal claim, claim_path, claim_id
        keys = {}
        trees, writes, inspect = set(), set(), set()
        for path, writing in paths.items():
            current = _folder_keys(path)
            if path in initial and not initial[path].issubset(current):
                raise RuntimeError(f'작업 중 폴더가 바뀌었습니다. {path}')
            initial[path] = current
            for key in current:
                if key[0] == 'path':
                    folder = Path(key[1])
                    if path in recursive:
                        trees.add(folder)
                    if writing:
                        writes.add(folder)
                    if not writing or path in readers or not recover_stacks:
                        inspect.add(folder)
                prior = keys.get(key)
                if not prior or writing:
                    keys[key] = path, writing
        owner = {
            'activity': activity,
            'keys': [(key, writing) for key, (_, writing) in keys.items()],
            'trees': list(map(str, trees)),
            'writes': list(map(str, writes)),
        }
        with _claim_gate(directory):
            last_order = 0
            for record, other in _other_claims(directory, claim_path):
                order = record.name.partition('-')[0]
                if order.isdecimal():
                    last_order = max(last_order, int(order))
                name = other['activity']
                other_trees = tuple(map(Path, other['trees']))
                child = _inside(trees, map(Path, other['writes'])) or _inside(other_trees, writes)
                if child is not None:
                    raise RuntimeError(f'「{name}」 작업의 폴더 범위가 겹칩니다. {child}')
                for key, held_writing in other['keys']:
                    selected = keys.get(tuple(key))
                    if selected is not None and (held_writing or selected[1]):
                        raise RuntimeError(f'「{name}」 작업에서 사용하는 폴더입니다. 작업을 마친 뒤 다시 시도하세요. {selected[0]}')
            if claim is None:
                claim_path = directory / f'{last_order + 1:020d}-{uuid.uuid4().hex}.claim'
                claim = claim_path.open('x+b', buffering=0)
                claim_id = _claim_file(claim_path, claim)
                _lock_file(claim, wait=True)
            owner['claim'] = claim_path.name
            encoded = json.dumps(owner).encode('ascii')
            claim.seek(1)
            try:
                if claim.write(encoded) != len(encoded):
                    raise OSError('폴더 예약을 기록하지 못했습니다.')
                claim.truncate()
            except OSError:
                claim.close()
                raise
        _check_pending_stacks(inspect, trees)

    try:
        refresh()
        yield refresh
    finally:
        if claim is not None:
            try:
                with suppress(OSError, RuntimeError), _claim_gate(directory):
                    claim.close()
                    if _claim_file(claim_path) == claim_id:
                        claim_path.unlink()
            finally:
                claim.close()


def _identity(info):
    return info.st_dev, info.st_ino


def input_stamps(paths):
    """Capture an input's identity and metadata without following layer links."""
    stamps = {}
    for path in dict.fromkeys(paths):
        try:
            info = path.lstat()
        except FileNotFoundError as exc:
            raise RuntimeError(f'입력 레이어 파일이 바뀌었습니다. {path}') from exc
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f'입력 레이어는 링크가 아닌 일반 파일이어야 합니다. {path}')
        stamps[path] = _identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return stamps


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
    if not _plain_file(info):
        raise RuntimeError(f"출력 대상은 링크가 아닌 일반 파일이어야 합니다: {path}")
    return _identity(info), info.st_size, info.st_mtime_ns, info.st_nlink


def atomic_write(destination, writer, *, overwrite=True, before_publish=None, suffix=None):
    """Write a sibling with the real suffix, then publish in one filesystem operation."""
    destination = Path(destination)
    fd, name = tempfile.mkstemp(prefix=".bjt-", suffix=destination.suffix if suffix is None else suffix,
                                dir=destination.parent)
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

    def check(self, destination):
        """Return the physical target and its original stamp after revalidation."""
        target = Path(destination)
        parent, identity, previous = self._targets[target]
        if target.parent.resolve(strict=True) != parent or _identity(parent.stat()) != identity:
            raise RuntimeError(f"작업 중 출력 폴더가 바뀌었습니다: {target.parent}")
        current = _stamp(target)
        if current is not None and not self._overwrite:
            raise FileExistsError(f"출력 파일이 이미 존재합니다: {target}")
        if current != previous:
            raise RuntimeError(f"작업 중 출력 대상이 바뀌었습니다: {target}")
        return parent / target.name, previous

    def write(self, destination, writer):
        """Use the verified directory even if the caller supplied a junction."""
        target = Path(destination)
        physical, _ = self.check(target)
        parent, identity, _ = self._targets[target]
        ready = atomic_write(physical, writer, overwrite=self._overwrite,
                             before_publish=lambda: self.check(target))
        self._targets[target] = parent, identity, ready
