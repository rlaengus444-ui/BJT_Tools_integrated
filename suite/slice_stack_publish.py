"""Stage a layer set and restore the previous set if publication is interrupted."""
from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import logging
import os
from pathlib import Path
import re
import stat
import tempfile

from slice_file_safety import (
    CompletedStack, OutputPlan, PENDING_STACK, _identity, _stamp, atomic_write,
    check_stack_destination,
)

MAPPING_NAME = 'BJT_layer_mapping.json'
MAPPING_SCHEMA = 'bjt.overlay-layer-mapping.v1'
_MAPPING_HEADER = ('{\n  "schema": "' + MAPPING_SCHEMA + '",').encode()
_WORK_PREFIX = '.bjt-stack-work-'


def _directory_id(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise RuntimeError(f'실제 작업 폴더가 필요합니다. {path}')
    return list(_identity(info))


def _same_file(current, recorded):
    # A link-based move can be interrupted before the old name is unlinked.
    if current is None or recorded is None:
        return current is None and recorded is None
    return list(current[0]) == recorded[0] and list(current[1:3]) == recorded[1:3]


def _record_stamp(stamp):
    return None if stamp is None else [list(stamp[0]), *stamp[1:]]


def _move_to_empty(source, target):
    if os.name == 'nt':
        os.rename(source, target)
    else:
        os.link(source, target)
        source.unlink()


def _write_record(marker, record, *, overwrite):
    def write(temp):
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(record, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())

    atomic_write(marker, write, overwrite=overwrite)


def _leaf_name(name):
    return (isinstance(name, str) and name and name not in ('.', '..')
            and not name.casefold().startswith('.bjt-')
            and not any(char in name for char in '/\\:\0'))


def _owned_mapping(path):
    try:
        stamp = _stamp(path)
        if stamp is None:
            return False
        with path.open('rb') as stream:
            return stream.read(len(_MAPPING_HEADER)) == _MAPPING_HEADER
    except (OSError, RuntimeError):
        return False


def _work_directory(folder, record):
    name = record['work']
    if not re.fullmatch(re.escape(_WORK_PREFIX) + r'[a-zA-Z0-9_]{8,32}', name):
        raise ValueError(f'복구 기록의 임시 폴더 이름이 잘못되었습니다. {name}')
    if _directory_id(folder) != record['folder_id']:
        raise RuntimeError(f'출력 폴더가 바뀌었습니다. {folder}')
    work = folder / name
    if os.path.lexists(work) and _directory_id(work) != record['work_id']:
        raise RuntimeError(f'임시 작업 폴더가 바뀌었습니다. {work}')
    return work


def _discard_work(work):
    if work.exists():
        # Work directories contain only this transaction's files.
        for path in work.iterdir():
            path.unlink()
        work.rmdir()


def _recover(folder, marker):
    """Restore logged prior targets. Repeating recovery after an interruption is safe."""
    try:
        if _stamp(marker) is None:
            return
        record = json.loads(marker.read_text(encoding='utf-8'))
        if record['version'] != 1:
            raise ValueError('인식할 수 없는 합성 복구 기록입니다.')
        work = _work_directory(folder, record)
        entries = record['entries']
        for entry in entries:
            if (not _leaf_name(entry['name']) or not _leaf_name(entry['original'])
                    or os.path.normcase(entry['name']) != os.path.normcase(entry['original'])):
                raise ValueError('복구 기록의 레이어 이름이 잘못되었습니다.')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise RuntimeError(f'합성 복구 기록을 읽을 수 없습니다. {marker} · {exc}') from exc

    failures = []
    for index in reversed(range(len(entries))):
        entry = entries[index]
        target = folder / entry['name']
        original = folder / entry['original']
        backup = work / f'{index}.old'
        before, after = entry['before'], entry['after']
        try:
            current = _stamp(target)
            saved = _stamp(backup)
            if saved is None and _same_file(current, before):
                continue
            if saved is not None:
                if before is None or not _same_file(saved, before):
                    raise RuntimeError('백업 파일이 바뀌었습니다.')
                if _same_file(current, before):
                    continue
                if current is None:
                    _move_to_empty(backup, original)
                    continue
                if _same_file(current, after):
                    # Restore the original spelling on case-insensitive drives.
                    target.unlink()
                    _move_to_empty(backup, original)
                    continue
            elif before is None and _same_file(current, after):
                target.unlink()
                continue
            raise RuntimeError('현재 출력 또는 백업 파일이 바뀌었습니다.')
        except (OSError, RuntimeError, TypeError, IndexError) as exc:
            failures.append(f'{target.name} · {exc}')
    if failures:
        raise RuntimeError(f'이전 레이어 세트를 자동 복구하지 못했습니다. 복구 기록 {marker}\n'
                           f'백업 {work}\n' + '\n'.join(failures))
    try:
        _discard_work(work)
        marker.unlink()
    except OSError as exc:
        raise RuntimeError(f'합성 복구 파일을 정리하지 못했습니다. {marker} · {exc}') from exc


class StagedStack:
    """Build each layer once. Keep the previous output available for rollback."""

    def __init__(self, destination, inputs, names, extensions, *, overwrite, write_mapping):
        self.destination = destination
        self.folder = destination.resolve(strict=True)
        self.marker = self.folder / PENDING_STACK
        self.committed = False
        self.names = tuple(names)
        if not self.names or not all(map(_leaf_name, self.names)):
            raise ValueError('유효한 출력 레이어 이름이 필요합니다.')
        self.extensions = extensions
        _recover(self.folder, self.marker)
        check_stack_destination(self.folder, self.names, extensions)

        existing_mapping = self.folder / MAPPING_NAME
        has_mapping = _owned_mapping(existing_mapping)
        if write_mapping and os.path.lexists(existing_mapping) and not has_mapping:
            raise FileExistsError(f'레이어 대응표 이름을 기존 파일에서 사용하고 있습니다. {existing_mapping}')
        self.write_mapping = write_mapping
        self.remove_mapping = overwrite and has_mapping and not write_mapping
        names_to_change = self.names + ((MAPPING_NAME,) if write_mapping or self.remove_mapping else ())
        self.index = {name: index for index, name in enumerate(names_to_change)}
        self.plan = OutputPlan(inputs, (destination / name for name in names_to_change), overwrite=overwrite)

        self._ready = [None] * len(self.index)
        self.work = Path(tempfile.mkdtemp(prefix=_WORK_PREFIX, dir=self.folder))
        try:
            self.record = {
                'version': 1,
                'folder_id': _directory_id(self.folder),
                'work': self.work.name,
                'work_id': _directory_id(self.work),
                'entries': [],
            }
            _write_record(self.marker, self.record, overwrite=False)
        except BaseException:
            self.work.rmdir()
            raise

    def _write(self, name, writer):
        index = self.index[name]
        _work_directory(self.folder, self.record)
        self._ready[index] = atomic_write(self.work / f'{index}.new', writer, overwrite=False,
                                          suffix=Path(name).suffix,
                                          before_publish=lambda: _work_directory(self.folder, self.record))

    def write_layer(self, name, writer):
        from PIL import Image

        def encode(temp):
            writer(temp)
            with Image.open(temp) as image:
                image.verify()

        self._write(name, encode)

    def save_mapping(self, data):
        if not self.write_mapping:
            raise RuntimeError('이번 합성에 레이어 대응표가 필요하지 않습니다.')

        def write(temp):
            payload = {'schema': MAPPING_SCHEMA, **data}
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
                            encoding='utf-8', newline='\n')

        self._write(MAPPING_NAME, write)

    def publish(self, *, refresh, validate_inputs, check_cancelled):
        check_cancelled()
        refresh()
        validate_inputs()
        check_stack_destination(self.folder, self.names, self.extensions)
        _work_directory(self.folder, self.record)
        existing_names = {os.path.normcase(path.name): path.name for path in self.folder.iterdir()}
        entries = []
        for name, index in self.index.items():
            _, before = self.plan.check(self.destination / name)
            after = self._ready[index]
            removing = name == MAPPING_NAME and self.remove_mapping
            if not removing and (after is None or _stamp(self.work / f'{index}.new') != after):
                raise RuntimeError(f'완성된 임시 레이어를 찾을 수 없습니다. {name}')
            spelling = existing_names.get(os.path.normcase(name), name)
            entries.append({'name': name, 'original': spelling,
                            'before': _record_stamp(before), 'after': _record_stamp(after)})

        check_cancelled()
        self.record['entries'] = entries
        _write_record(self.marker, self.record, overwrite=True)
        for index, entry in enumerate(entries):
            check_cancelled()
            target, before = self.plan.check(self.destination / entry['name'])
            if before is not None:
                _move_to_empty(target, self.work / f'{index}.old')
            if entry['after'] is not None:
                _move_to_empty(self.work / f'{index}.new', target)

        refresh()
        validate_inputs()
        check_stack_destination(self.folder, self.names, self.extensions)
        for entry in entries:
            target = self.folder / entry['name']
            if _stamp(target) != self._ready[self.index[entry['name']]]:
                raise RuntimeError(f'출력 파일이 바뀌었습니다. {target}')
        stack = CompletedStack.capture(self.folder, (self.folder / name for name in self.names))
        check_cancelled()
        self.marker.unlink()
        self.committed = True
        try:
            _discard_work(_work_directory(self.folder, self.record))
        except (OSError, RuntimeError) as exc:
            logging.getLogger(__name__).warning('합성 임시 폴더 정리 실패 · %s · %s', self.work, exc)
        return stack


@contextmanager
def staged_stack(destination, inputs, names, extensions, *, refresh, overwrite=True, write_mapping=False):
    """Open a staged writer while its caller holds the output folder reservation."""
    destination = Path(destination)
    created = None
    try:
        destination.mkdir(parents=True)
    except FileExistsError:
        if not destination.is_dir():
            raise
    else:
        folder = destination.resolve(strict=True)
        created = folder, _directory_id(folder)

    stage = None
    try:
        refresh()
        stage = StagedStack(destination, inputs, names, extensions,
                            overwrite=overwrite, write_mapping=write_mapping)
        try:
            yield stage
        finally:
            if not stage.committed:
                _recover(stage.folder, stage.marker)
    finally:
        if created is not None and (stage is None or not stage.committed):
            folder, identity = created
            with suppress(OSError, RuntimeError):
                if _directory_id(folder) == identity:
                    folder.rmdir()
