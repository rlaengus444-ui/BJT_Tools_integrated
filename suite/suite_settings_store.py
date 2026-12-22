"""The integrated app's process-safe, atomic settings file."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from suite_input_schema import supports_tool_state, upgrade_tool_state
from suite_settings_merge import MISSING, merge, same


SCHEMA_VERSION = 1
MAX_SETTINGS_BYTES = 64 * 1024 * 1024
LOCK_WAIT_SECONDS = .25


def settings_path() -> Path:
    """Use a writable user profile, never the EXE's installation directory."""
    if os.name == 'nt':
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    else:
        base = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    return base / 'BJT_Tools' / 'settings.json'


class SettingsConflict(ValueError):
    def __init__(self, conflicts):
        self.fields = tuple(sorted(conflicts))
        names = ', '.join('.'.join(path)[:90] for path in self.fields[:5])
        if len(self.fields) > 5:
            names += f' 외 {len(self.fields) - 5}개'
        super().__init__('다른 창에서 먼저 저장한 값을 유지했습니다. 충돌 항목 · ' + names)


class _DamagedSettings(ValueError):
    def __init__(self, contents):
        self.contents = contents
        super().__init__('설정 파일의 형식이 올바르지 않습니다.')


def _read_file(path):
    try:
        with path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_SETTINGS_BYTES:
                raise ValueError('설정 파일이 너무 큽니다.')
            contents = stream.read(size + 1)
    except FileNotFoundError:
        return None
    if len(contents) > MAX_SETTINGS_BYTES:
        raise ValueError('설정 파일이 너무 큽니다.')
    if len(contents) != size:
        raise ValueError('읽는 동안 설정 파일의 크기가 변경되었습니다.')
    try:
        data = json.loads(contents.decode('utf-8-sig'))
    except (ValueError, RecursionError) as exc:
        raise _DamagedSettings(contents) from exc
    if not isinstance(data, dict) or not isinstance(data.get('tools'), dict):
        raise _DamagedSettings(contents)
    version = data.get('schema_version')
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError('지원하지 않는 설정 파일입니다.')
    return data


def _upgrade(data):
    return dict(data, tools={key: upgrade_tool_state(key, state) for key, state in data['tools'].items()})


@contextmanager
def _lock_settings(path):
    # Keep the rendezvous file in place so every process locks the same file.
    # The OS releases the byte-range/file lock when a process exits.
    with path.with_name(path.name + '.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt

            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        deadline = time.monotonic() + LOCK_WAIT_SECONDS
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('다른 창이 설정을 저장 중입니다. 잠시 후 다시 시도하세요.') from exc
                time.sleep(min(.02, remaining))
        yield


def _write_file(path, data, backup):
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if len(encoded) > MAX_SETTINGS_BYTES:
        raise ValueError('입력 설정이 저장 가능한 크기를 초과했습니다.')
    if backup:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        shutil.copy2(path, path.with_name(path.name + '.corrupt-' + stamp))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.settings-', suffix='.tmp',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _empty():
    return {'schema_version': SCHEMA_VERSION, 'tools': {}}


class SettingsStore:
    def __init__(self, path: Path | str | None, *, legacy_path: Path | str | None = None):
        self.path = Path(path) if path is not None else None
        self.load_error = None
        self._damaged = None
        self._legacy = None
        self._tool_defaults = {}
        self._tool_views = {}
        data = None
        if self.path is not None:
            try:
                data = _read_file(self.path)
            except (OSError, ValueError) as exc:
                self.load_error = str(exc)
                if isinstance(exc, _DamagedSettings):
                    self._damaged = exc.contents
            if data is None and self.load_error is None and legacy_path is not None:
                try:
                    data = self._legacy = _read_file(Path(legacy_path))
                except (OSError, ValueError) as exc:
                    self.load_error = str(exc)
        self._view = self._disk = _upgrade(data) if data is not None else _empty()
        self.data = deepcopy(self._view)

    def tool_state(self, key):
        value = self.data['tools'].get(key, {})
        return value if isinstance(value, dict) else {}

    def mark_studio_view(self):
        """Startup defaults and display filtering do not represent edits."""
        self._view = dict(self._view, studio=deepcopy(self.data['studio']))

    def track_tool(self, key, state):
        """Capture the displayed baseline after restore, including default inputs."""
        self._tool_views[key] = deepcopy(state)
        if key not in self.data['tools']:
            defaults = self._tool_defaults[key] = deepcopy(state)
            self.data['tools'][key] = deepcopy(defaults)
            self._view = dict(self._view, tools=dict(self._view['tools'], **{key: defaults}))
            self._disk = dict(self._disk, tools=dict(self._disk['tools'], **{key: defaults}))

    def set_tool(self, key, state):
        stored = self.data['tools'].get(key, MISSING)
        if not supports_tool_state(key, stored):
            if same(self._tool_views.get(key, MISSING), state):
                return
            raise ValueError(f'{key}: 이 버전에서 저장할 수 없는 입력 설정입니다.')
        state = upgrade_tool_state(key, state)
        if key in self._tool_views:
            state, view, _ = merge(self._tool_views[key], state, stored, stored,
                                   path=('tools', key), conflicts=set())
            self._tool_views[key] = view
        if state is not MISSING:
            self.data['tools'][key] = state

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conflicts = set()
        with _lock_settings(self.path):
            backup = False
            try:
                raw = _read_file(self.path)
            except _DamagedSettings as exc:
                if exc.contents != self._damaged:
                    raise
                raw = None
                backup = True
            current = _upgrade(raw if raw is not None else self._legacy or _empty())
            for key, defaults in self._tool_defaults.items():
                current['tools'].setdefault(key, defaults)
            merged, view, disk = merge(self._view, self.data, self._disk, current, conflicts=conflicts)
            if not same(raw, merged):
                _write_file(self.path, merged, backup)
            self._view, self._disk = view, disk
            self._damaged = self._legacy = self.load_error = None
            self._tool_defaults.clear()
        if conflicts:
            raise SettingsConflict(conflicts)
