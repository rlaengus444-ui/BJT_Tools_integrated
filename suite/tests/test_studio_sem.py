"""Check the production SEM bridge, not the legacy embedded analyzer."""
from pathlib import Path
import sys
import threading

import pytest

SUITE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SUITE), str(SUITE/'배포_빌드')]
import studio_sem
from frozen_sem import verify, wait
from suite_ui import SuiteApp, create_root


def test_sem_completion_uses_operation_not_filename_or_previous_rows():
    from types import SimpleNamespace
    from sem_session import ResultStatus
    status = ResultStatus()
    app = SimpleNamespace(_snapshot=object())
    group = SimpleNamespace(running=False, rows=[object()])
    title = '저장 완료 · 오류_실패_중단.xlsx · 2장'
    # A short save may never have produced a busy heartbeat.
    assert status.read(app, group, False, title) == '완료'
    assert status.seq == 1
    assert status.read(app, group, False, title) == '완료' and status.seq == 1
    assert status.read(app, group, True, '대조 중') is None
    assert status.read(app, group, False, '사진 대조를 취소했습니다.') == '중단'
    assert status.read(app, group, False, '저장 실패 · 분석 결과는 유지됩니다.') == '오류'
    assert status.read(app, None, False, '첨부 생성 중단 · 분석 결과는 유지됩니다.') == '중단'
    assert status.seq == 4


def test_missing_explicit_runtime_no_silent_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv('BJT_SEM_PYTHON', str(tmp_path/'absent.exe'))
    with pytest.raises(RuntimeError):
        studio_sem.interpreter()
    monkeypatch.setenv('BJT_SEM_PYTHON', 'relative/python.exe')
    with pytest.raises(RuntimeError):
        studio_sem.interpreter()


def test_live_sem_bridge_and_excel(tmp_path):
    try:
        studio_sem.interpreter()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    errors = []
    root = create_root()
    root.withdraw()
    app = SuiteApp(root, test_mode=True, settings_path=tmp_path/'settings.json')
    root.report_callback_exception = lambda typ, exc, tb: errors.append(exc)
    try:
        checks = verify(root, app, tmp_path/'first')
        assert all(checks.values())
        tool = app.controllers['sem']
        assert not tool._resume and not tool.pending_load
        history = app.studio.tasks.history
        assert history and history[-1].status in ('완료', '확인 필요')
        assert not app.studio.tasks.active and not errors
        assert any(r['key'] == 'sem' and r['path'].endswith('{한글}.tif') for r in app.studio.recent.items)
        # A second idle analyzer must also close on a suite close request.
        tool.show()
        session = tool.session
        wait(root, lambda: tool.ready, tool)
        assert not tool.last_state.get('done')
        resumed = threading.Event()
        assert not tool.finish_group_before_close(resumed.set)
        wait(root, resumed.is_set, tool)
        assert session.process.returncode == 0 and tool.session is None
        assert tool.input_state()['names'][0] == '탄소' and not errors
    finally:
        app.request_close(confirm=False)


def test_dirty_or_failed_child_does_not_finish_host_close(tmp_path, monkeypatch):
    import queue
    from types import SimpleNamespace
    root = create_root()
    root.withdraw()
    app = SuiteApp(root, test_mode=True, settings_path=tmp_path/'settings.json')
    app.mount_tool('sem', app.loader.load('sem'))
    tool = app.controllers['sem']
    commands = []
    tool.session = SimpleNamespace(request=commands.append, inbox=queue.SimpleQueue())
    try:
        app.request_close(confirm=False)
        assert not app.closing and commands == ['close']
        tool.session.inbox.put(dict(kind='cancel_close'))
        tool.poll()
        assert not app.closing and tool._resume is None
        app.request_close(confirm=False)
        tool.session.inbox.put(dict(kind='exit', code=1, detail='sample failure'))
        tool.poll()
        assert not app.closing and tool._resume is None and tool.session is None
        assert app.studio.tasks.history[0].status == '오류'
    finally:
        tool.session = None
        app.request_close(confirm=False)
