"""Recoverable publication of related files in a reserved output folder."""
from __future__ import annotations

from contextlib import contextmanager, suppress
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import stat
import uuid

from slice_file_safety import CompletedStack, OutputPlan, PENDING_STACK, _identity, _stamp, check_stack_destination


MAPPING_NAME = 'BJT_layer_mapping.json'
MAPPING_SCHEMA = 'bjt.overlay-layer-mapping.v1'
_MAPPING_HEADER = ('{\n  "schema": "' + MAPPING_SCHEMA + '",').encode()
_WORK_PREFIX = '.bjt-stack-work-'
_CLEANUP_PREFIX = '.bjt-stack-cleanup-'


def _directory_id(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise RuntimeError(f'실제 작업 폴더가 필요합니다. {path}')
    return list(_identity(info))


def _same_file(current, recorded):
    # POSIX can be interrupted between creating the new link and unlinking the old name.
    if current is None or recorded is None:
        return current is None and recorded is None
    return list(current[0]) == recorded[0] and list(current[1:3]) == recorded[1:3]


def _record_stamp(stamp):
    return None if stamp is None else [list(stamp[0]), *stamp[1:]]


def file_digest(path):
    """Hash one file at a time without retaining the payload in memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _matches(path, current, recorded, digest=None):
    return _same_file(current, recorded) and (
        digest is None or (file_digest(path) == digest and _stamp(path) == current))


def _move_to_empty(source, target):
    if os.name == 'nt':
        os.rename(source, target)
    else:
        os.link(source, target)
        source.unlink()


def _write_record(marker, record, *, overwrite):
    work = _work_directory(marker.parent, record)
    temporary = work / '.journal-write'
    created = False
    try:
        if not overwrite and os.path.lexists(marker):
            raise FileExistsError(f'출력 복구 기록이 이미 있습니다. {marker}')
        with temporary.open('x', encoding='utf-8') as stream:
            created = True
            json.dump(record, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, marker)
        created = False
    finally:
        # A killed writer leaves this name only in its verified working directory.
        if created:
            temporary.unlink(missing_ok=True)


def _leaf_name(name):
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or name.casefold().startswith('.bjt-') or any(char in name for char in '/\\:\0')):
        return False
    if os.name == 'nt':
        return name == name.rstrip(' .') and not Path(name).is_reserved()
    return True


def _owned_mapping(path):
    try:
        if _stamp(path) is None:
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


def _valid_stamp(stamp):
    return stamp is None or (
        isinstance(stamp, list) and len(stamp) == 4 and isinstance(stamp[0], list)
        and len(stamp[0]) == 2 and all(type(n) is int for n in stamp[0] + stamp[1:]))


def _valid_names(names):
    return (all(map(_leaf_name, names)) and
            len(set(map(os.path.normcase, names))) == len(names))


def _read_record(folder, marker):
    try:
        stamp = _stamp(marker)
        if stamp is None or stamp[3] != 1:
            raise RuntimeError('독립된 복구 기록을 찾을 수 없습니다.')
        record = json.loads(marker.read_text(encoding='utf-8'))
        if _stamp(marker) != stamp or record['version'] not in (1, 2):
            raise ValueError('인식할 수 없는 복구 기록입니다.')
        _work_directory(folder, record)
        entries = record['entries']
        names = [entry['name'] for entry in entries]
        if (record['version'] == 2 and
                (not isinstance(record['names'], list) or not _valid_names(record['names'])
                 or (names and names != record['names']))):
            raise ValueError('복구 기록의 출력 목록이 잘못되었습니다.')
        if not _valid_names(names):
            raise ValueError('복구 기록의 출력 파일 이름이 잘못되었습니다.')
        for entry in entries:
            if (not _leaf_name(entry['original']) or
                    os.path.normcase(entry['name']) != os.path.normcase(entry['original'])
                    or not _valid_stamp(entry['before']) or not _valid_stamp(entry['after'])):
                raise ValueError('복구 기록의 파일 식별 정보가 잘못되었습니다.')
            for key in ('before', 'after'):
                digest = entry.get(key + '_digest')
                if digest is not None and (entry[key] is None or not re.fullmatch(r'[0-9a-f]{64}', digest)):
                    raise ValueError('복구 기록의 파일 검증값이 잘못되었습니다.')
        return record
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise RuntimeError(f'출력 복구 기록을 읽을 수 없습니다. {marker} · {exc}') from exc


def _discard_work(work, record):
    if not os.path.lexists(work):
        return
    entries = record['entries']
    paths = {}
    if record['version'] == 2:
        for index, name in enumerate(record['names']):
            entry = entries[index] if entries else {}
            if entries:
                paths[f'{index}.old'] = (entry.get('before'), entry.get('before_digest'))
            paths[f'{index}.new'] = (entry.get('after'), entry.get('after_digest'))
            if not entries:
                paths[f'{index}.write{Path(name).suffix}'] = (None, None)
    else:
        for index, entry in enumerate(entries):
            paths[f'{index}.old'] = (entry['before'], None)
            paths[f'{index}.new'] = (entry['after'], None)

    # Validate all cleanup targets before deleting any. A file put in this directory
    # by another program, a link, or an altered backup requires manual review.
    owned = {}
    for path in work.iterdir():
        if path.name == '.journal-write' and record['version'] == 2:
            stamp = _stamp(path)
            if stamp is None or stamp[3] != 1:
                raise RuntimeError(f'정리 대상의 소유권을 확인할 수 없습니다. {path}')
            owned[path] = stamp
            continue
        expected = paths.get(path.name)
        if expected is None and record['version'] == 1 and not entries:
            # Older builds used random atomic-write temporaries during staging.
            if re.fullmatch(r'(?:[0-9]+\.new|\.bjt-[a-zA-Z0-9_]{8}\.[a-zA-Z0-9]+)', path.name):
                expected = None, None
        stamp = _stamp(path)
        if (expected is None or stamp is None or
                (expected[0] is None and (stamp[3] != 1 or entries)) or
                (expected[0] is not None and not _matches(path, stamp, *expected))):
            raise RuntimeError(f'정리 대상의 소유권을 확인할 수 없습니다. {path}')
        owned[path] = stamp
    for path, stamp in owned.items():
        if _work_directory(work.parent, record) != work or _stamp(path) != stamp:
            raise RuntimeError(f'정리 대상이 바뀌었습니다. {path}')
        path.unlink()
    work.rmdir()


def _cleanup_path(folder, record):
    return folder / f'{_CLEANUP_PREFIX}{record["work"][len(_WORK_PREFIX):]}.json'


def _cleanup(folder, marker, record=None):
    try:
        record = record if record is not None else _read_record(folder, marker)
        if marker != _cleanup_path(folder, record):
            raise RuntimeError('정리 기록과 작업 폴더 이름이 일치하지 않습니다.')
        work = _work_directory(folder, record)
        _discard_work(work, record)
        marker.unlink()
    except (OSError, RuntimeError) as exc:
        work = folder / record['work'] if record is not None else marker
        remaining = '확인 불가'
        with suppress(OSError, RuntimeError):
            if record is not None and _work_directory(folder, record).is_dir():
                remaining = f'{sum(stamp[1] for path in work.iterdir() if (stamp := _stamp(path)) is not None):,} B'
        logging.getLogger(__name__).warning('출력 임시 파일 정리 대기 · %s · %s · %s', work, remaining, exc)


def _retire(folder, marker, record):
    # The single rename is the commit point. A cleanup record is never an active
    # transaction, whether cleanup succeeds, fails, or is interrupted.
    cleanup = _cleanup_path(folder, record)
    if os.path.lexists(cleanup):
        raise RuntimeError(f'정리 기록 이름을 기존 파일에서 사용하고 있습니다. {cleanup}')
    os.rename(marker, cleanup)
    _cleanup(folder, cleanup, record)


def _restore_target(folder, work, index, entry):
    target = folder / entry['name']
    original = folder / entry['original']
    backup = work / f'{index}.old'
    before, after = entry['before'], entry['after']
    before_digest, after_digest = entry.get('before_digest'), entry.get('after_digest')
    current, saved = _stamp(target), _stamp(backup)
    if _matches(target, current, before, before_digest):
        if saved is not None:
            if before is None or not _matches(backup, saved, before, before_digest):
                raise RuntimeError('백업 파일이 바뀌었습니다.')
            # Recover an interrupted POSIX link/unlink that left both names.
            backup.unlink()
        return
    if current is not None and not _matches(target, current, after, after_digest):
        raise RuntimeError('현재 출력 파일이 바뀌었습니다.')
    if not _matches(backup, saved, before, before_digest):
        raise RuntimeError('백업 파일이 바뀌었습니다.')
    if current is not None:
        target.unlink()
    if saved is not None:
        _move_to_empty(backup, original)


def _recover(folder, marker):
    """Restore logged prior targets. Repeating recovery after interruption is safe."""
    if not os.path.lexists(marker):
        return
    record = _read_record(folder, marker)
    work = _work_directory(folder, record)
    failures = []
    for index, entry in reversed(list(enumerate(record['entries']))):
        try:
            _work_directory(folder, record)
            _restore_target(folder, work, index, entry)
        except (OSError, RuntimeError) as exc:
            failures.append(f'{entry["name"]} · {exc}')
    if failures:
        raise RuntimeError(f'이전 출력을 자동 복구하지 못했습니다. 복구 기록 {marker}\n'
                           f'백업 {work}\n' + '\n'.join(failures))
    _retire(folder, marker, record)


def comparison_metadata(folder, names):
    """Skip only Studio-owned mapping and verified retired transaction data."""
    folder = Path(folder)
    skip = set()
    if MAPPING_NAME in names:
        sidecar = folder / MAPPING_NAME
        # A text transfer may translate newlines. Ignore such metadata for
        # comparison only. Destructive cleanup still requires the exact header.
        with suppress(OSError, RuntimeError):
            if _stamp(sidecar) is not None and not sidecar.is_symlink():
                with sidecar.open("rb") as stream:
                    header = stream.read(len(_MAPPING_HEADER) + 2).replace(b"\r\n", b"\n")
                if header.startswith(_MAPPING_HEADER):
                    skip.add(MAPPING_NAME)
    for name in names:
        if not name.startswith(_CLEANUP_PREFIX) or not name.endswith('.json'):
            continue
        marker = folder / name
        with suppress(OSError, RuntimeError, ValueError):
            record = _read_record(folder, marker)
            if _cleanup_path(folder, record) == marker:
                skip.update((name, record['work']))
    return skip


def recover_output(destination):
    """Recover interrupted publication while the caller holds the writer reservation."""
    folder = Path(destination).resolve()
    if folder.is_dir():
        _recover(folder, folder / PENDING_STACK)
        for marker in folder.glob(f'{_CLEANUP_PREFIX}*.json'):
            _cleanup(folder, marker)


class StagedFiles:
    """Stage flat files and apply them together under a persistent recovery record."""

    def __init__(self, destination, names, *, plan=None, hash_files=True):
        self.destination = destination
        self.folder = destination.resolve(strict=True)
        self.marker = self.folder / PENDING_STACK
        self.committed = False
        self.names = tuple(names)
        if not self.names or not _valid_names(self.names):
            raise ValueError('유효한 출력 파일 이름이 필요합니다.')
        self.plan = plan if plan is not None else OutputPlan([], (destination / name for name in self.names))
        self.index = {name: index for index, name in enumerate(self.names)}
        self._ready = [None] * len(self.names)
        self._ready_digest = [None] * len(self.names)
        self._hash_files = hash_files
        self.run_id = uuid.uuid4().hex
        self.work = self.folder / f'{_WORK_PREFIX}{self.run_id}'
        self.work.mkdir(mode=0o700)
        try:
            self.record = {
                'version': 2,
                'folder_id': _directory_id(self.folder),
                'work': self.work.name,
                'work_id': _directory_id(self.work),
                'names': list(self.names),
                'entries': [],
            }
            _write_record(self.marker, self.record, overwrite=False)
        except BaseException:
            self.work.rmdir()
            raise

    def write_file(self, name, writer, *, expected_digest=None):
        index = self.index[name]
        _work_directory(self.folder, self.record)
        temp = self.work / f'{index}.write{Path(name).suffix}'
        with temp.open('xb'):
            pass
        writer(temp)
        stamp = _stamp(temp)
        if stamp is None or not stamp[1] or stamp[3] != 1:
            raise RuntimeError(f'독립된 임시 출력 파일이 필요합니다. {name}')
        digest = expected_digest
        if digest is None and self._hash_files:
            digest = file_digest(temp)
        _work_directory(self.folder, self.record)
        ready = self.work / f'{index}.new'
        _move_to_empty(temp, ready)
        self._ready[index] = stamp
        self._ready_digest[index] = digest
        return digest

    def _promote(self, source, target):
        if _stamp(target) is not None:
            raise FileExistsError(f'작업 중 출력 대상이 바뀌었습니다. {target}')
        _move_to_empty(source, target)

    def publish(self, *, refresh, validate_inputs=lambda: None, check_cancelled=lambda: None,
                finalize=lambda: None, remove=(), expected_digests=None):
        check_cancelled()
        refresh()
        validate_inputs()
        _work_directory(self.folder, self.record)
        existing_names = {os.path.normcase(path.name): path.name for path in self.folder.iterdir()}
        entries = []
        for name, index in self.index.items():
            check_cancelled()
            target, before = self.plan.check(self.destination / name)
            source = self.work / f'{index}.new'
            after = self._ready[index]
            if (name not in remove and after is None) or _stamp(source) != after:
                raise RuntimeError(f'완성된 임시 출력을 찾을 수 없습니다. {name}')
            entry = {'name': name, 'original': existing_names.get(os.path.normcase(name), name),
                     'before': _record_stamp(before), 'after': _record_stamp(after)}
            if expected_digests is not None and name in expected_digests:
                entry['before_digest'], entry['after_digest'] = expected_digests[name]
            elif self._hash_files:
                if before is not None:
                    entry['before_digest'] = file_digest(target)
                if after is not None:
                    entry['after_digest'] = self._ready_digest[index]
            entries.append(entry)

        check_cancelled()
        self.record['entries'] = entries
        _write_record(self.marker, self.record, overwrite=True)
        for index, entry in enumerate(entries):
            check_cancelled()
            _work_directory(self.folder, self.record)
            target, before = self.plan.check(self.destination / entry['name'])
            if before is not None:
                if not _matches(target, before, entry['before'], entry.get('before_digest')):
                    raise RuntimeError(f'작업 중 출력 파일 내용이 바뀌었습니다. {target}')
                backup = self.work / f'{index}.old'
                _move_to_empty(target, backup)
                if not _matches(backup, _stamp(backup), entry['before'], entry.get('before_digest')):
                    raise RuntimeError(f'교체 직전에 파일이 변경되었습니다. 원본 보존 위치: {backup}')
            if entry['after'] is not None:
                source = self.work / f'{index}.new'
                if _stamp(source) != self._ready[index]:
                    raise RuntimeError(f'임시 출력 파일이 바뀌었습니다. {source}')
                self._promote(source, target)

        refresh()
        validate_inputs()
        result = finalize()
        for entry in entries:
            check_cancelled()
            target = self.folder / entry['name']
            current = _stamp(target)
            if not _matches(target, current, entry['after'], entry.get('after_digest')):
                raise RuntimeError(f'출력 파일이 바뀌었습니다. {target}')
        check_cancelled()
        _retire(self.folder, self.marker, self.record)
        self.committed = True
        return result


class StagedStack(StagedFiles):
    """Stage and validate a set of encoded slice images and its optional layer map."""

    def __init__(self, destination, inputs, names, extensions, *, overwrite, write_mapping,
                 expected_size, expected_mode):
        folder = destination.resolve(strict=True)
        self.layer_names = tuple(names)
        if not self.layer_names:
            raise ValueError('유효한 출력 레이어 이름이 필요합니다.')
        self.extensions = extensions
        self.expected_size, self.expected_mode = expected_size, expected_mode
        check_stack_destination(folder, self.layer_names, extensions)

        existing_mapping = folder / MAPPING_NAME
        has_mapping = _owned_mapping(existing_mapping)
        if write_mapping and os.path.lexists(existing_mapping) and not has_mapping:
            raise FileExistsError(f'레이어 대응표 이름을 기존 파일에서 사용하고 있습니다. {existing_mapping}')
        self.write_mapping = write_mapping
        self.remove_mapping = overwrite and has_mapping and not write_mapping
        names_to_change = self.layer_names + ((MAPPING_NAME,) if write_mapping or self.remove_mapping else ())
        plan = OutputPlan(inputs, (destination / name for name in names_to_change), overwrite=overwrite)
        super().__init__(destination, names_to_change, plan=plan, hash_files=write_mapping)

    def write_layer(self, name, writer, *, expected_size=None):
        from layer_pixels import open_layer
        from PIL import Image

        size = self.expected_size if expected_size is None else expected_size

        def encode(temp):
            writer(temp)
            expected_format = Image.registered_extensions().get(Path(name).suffix.lower())
            with open_layer(temp) as image:
                image.verify()
            if expected_format == 'PNG':
                with temp.open('rb') as stream:
                    stream.seek(-12, os.SEEK_END)
                    if stream.read() != b'\0\0\0\0IEND\xaeB\x60\x82':
                        raise OSError(f'PNG 레이어의 마지막 청크가 손상되었습니다. {name}')
            with open_layer(temp) as image:
                if (image.format != expected_format or
                        (size is not None and image.size != size) or
                        (self.expected_mode is not None and image.mode != self.expected_mode)):
                    raise RuntimeError(f'저장한 레이어의 형식, 크기 또는 픽셀 모드가 다릅니다. {name}')
                image.load()

        self.write_file(name, encode)

    def save_mapping(self, data):
        if not self.write_mapping:
            raise RuntimeError('이번 합성에 레이어 대응표가 필요하지 않습니다.')

        def write(temp):
            hashes = {name: self._ready_digest[self.index[name]] for name in self.layer_names}
            if not all(hashes.values()):
                raise RuntimeError('레이어 대응표의 파일 검증값이 누락되었습니다.')
            payload = {'schema': MAPPING_SCHEMA, **data, 'output_sha256': hashes}
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
                            encoding='utf-8', newline='\n')

        self.write_file(MAPPING_NAME, write)

    def publish(self, *, refresh, validate_inputs, check_cancelled):
        def validate():
            validate_inputs()
            check_stack_destination(self.folder, self.layer_names, self.extensions)

        def capture():
            return CompletedStack.capture(self.folder, (self.folder / name for name in self.layer_names))

        return super().publish(refresh=refresh, validate_inputs=validate, check_cancelled=check_cancelled,
                               finalize=capture, remove=(MAPPING_NAME,) if self.remove_mapping else ())


@contextmanager
def _staging_folder(destination, refresh):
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
    try:
        refresh()
        recover_output(destination)
        yield destination
    finally:
        if created is not None:
            folder, identity = created
            with suppress(OSError, RuntimeError):
                if _directory_id(folder) == identity:
                    folder.rmdir()


@contextmanager
def staged_files(destination, names, *, refresh, plan=None):
    """Open a flat file writer while the caller holds the output folder reservation."""
    with _staging_folder(destination, refresh) as destination:
        stage = StagedFiles(destination, names, plan=plan)
        try:
            yield stage
        finally:
            if not stage.committed:
                _recover(stage.folder, stage.marker)


@contextmanager
def staged_stack(destination, inputs, names, extensions, *, refresh, overwrite=True, write_mapping=False,
                 expected_size=None, expected_mode=None):
    """Open a layer writer while the caller holds the output folder reservation."""
    with _staging_folder(destination, refresh) as destination:
        stage = StagedStack(destination, inputs, names, extensions, overwrite=overwrite,
                            write_mapping=write_mapping, expected_size=expected_size, expected_mode=expected_mode)
        try:
            yield stage
        finally:
            if not stage.committed:
                _recover(stage.folder, stage.marker)
