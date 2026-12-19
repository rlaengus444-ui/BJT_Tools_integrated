"""SEM worker UI. Run with isolated CPython, never import the suite's OpenCV here."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import sys
import threading
import traceback

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'sources'


def setup():
    location = Path(sys.base_prefix) / 'Library' / 'bin'
    if location.is_dir() and os.name == 'nt':
        global dll_handle
        dll_handle = os.add_dll_directory(str(location))
        os.environ['PATH'] = str(location) + os.pathsep + os.environ['PATH']
    import cv2
    import numpy
    if cv2.__version__ != '4.13.0' or numpy.__version__ != '1.26.4':
        raise RuntimeError('전용 환경을 확인하세요. OpenCV 4.13.0 · NumPy 1.26.4 필요')
    import hashlib
    manifest = json.loads((BASE/'source_manifest.json').read_text('utf8'))
    for dep in manifest['dependencies']:
        if 'sem' in dep.get('tools', []):
            if hashlib.sha256((BASE / dep['path']).read_bytes()).hexdigest() != dep['sha256']:
                raise RuntimeError('SEM 모듈 무결성 확인 실패 · '+dep['path'])
    # The isolated child starts without a working-directory import path.
    # Only load the verified local modules after checking the runtime.
    sys.path[:0] = [str(BASE), str(SOURCE)]


def send(kind, **payload):
    global detached
    if detached:
        return
    try:
        data = json.dumps(dict(kind=kind, **payload), ensure_ascii=False, allow_nan=False)
        sys.stdout.buffer.write((data + '\n').encode('utf8'))
        sys.stdout.buffer.flush()
    except (BrokenPipeError, OSError):
        detached = True


def read_commands(events):
    # Do not block Tk, or hold a buffered Python stream lock on interpreter exit.
    buffer = b''
    try:
        while chunk := os.read(0, 65536):
            buffer += chunk
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                events.put(json.loads(line))
    except (OSError, ValueError):
        pass
    events.put({'cmd': 'detach'})


detached = False


class ResultStatus:
    # A single frame may finish between two progress ticks. Compare immutable
    # snapshots, not translated labels alone. A held row never counts as passed.
    def __init__(self):
        self.seq = 0
        self.single = self.group = None
        self.group_outcome = None
        self.terminal = None

    @staticmethod
    def _message_outcome(status):
        # Never classify a file name, path or row count as an error.
        label = status.partition(' · ')[0]
        if label == '저장 완료':
            return '완료'
        if label in ('중단', '분석 중단', '첨부 생성 중단', '사진 대조를 취소했습니다.'):
            return '중단'
        if label.endswith(('실패', '오류')):
            return '오류'
        return None

    def read(self, app, group, busy, status):
        if not group or group.running or not group.rows:
            self.group = None
        if not app._snapshot:
            self.single = None
        if busy:
            self.terminal = None
            return None
        outcome = self._message_outcome(status)
        if outcome:
            if self.terminal != status:
                self.seq += 1
                self.terminal = status
            return outcome
        self.terminal = None
        if group and group.rows:
            from semkit.reports import group_summary
            if group.rows is not self.group:
                self.seq += 1
                self.group = group.rows
                stats = group_summary(group.rows, len(group.paths))
                self.group_outcome = ('오류' if stats.measured < len(group.paths) else
                                      '확인 필요' if stats.count < stats.measured else '완료')
            return self.group_outcome
        if not group and app._snapshot:
            from semkit.reports import include_snapshot
            if app._snapshot is not self.single:
                self.seq += 1
                self.single = app._snapshot
            return '완료' if include_snapshot(app._snapshot) else '확인 필요'
        return None


def run():
    import tkinter as tk
    from tk_lifecycle import collect_closed_dialogs
    from semkit.app import ColorAreaAnalyzerApp
    from semkit.config import TkinterDnD
    from semkit.manual import _sem_help_menu
    from semkit.window import _sem_restore_hooks
    from semkit.kernel import engine_status

    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    root.withdraw()
    collect_closed_dialogs(root)
    app = ColorAreaAnalyzerApp(root, settings_dir=None)
    _sem_help_menu(root)
    _sem_restore_hooks(root, app)
    events = queue.SimpleQueue()
    reader = threading.Thread(target=read_commands, args=(events,), daemon=True)
    reader.start()
    previous = prev_paths = None
    results = ResultStatus()
    close_wait = False
    close_checks = 0
    engine = engine_status()
    initialized = False
    hidden = '--hidden' in sys.argv

    def bring():
        if hidden:
            return
        if root.state() in ('withdrawn', 'iconic'):
            root.deiconify()
        root.lift()
        if app._group_dialog:
            app._group_dialog.windows.show()
        else:
            root.focus_force()

    def report(typ, value, tb):
        nonlocal close_wait
        traceback.print_exception(typ, value, tb)
        send('problem', detail=str(value)[:500])
        if close_wait:
            close_wait = False
            send('cancel_close')

    root.report_callback_exception = report

    def snapshot():
        nonlocal previous, prev_paths
        group = app._group_dialog
        paths = group.paths if group else app.image_path
        if paths is not prev_paths:
            prev_paths = paths
            if paths:
                send('recent', paths=[str(p) for p in (paths[:12] if group else [paths])])
        busy = (app.is_busy or app._saving or bool(group and group.busy)
                or any(not j.done() for j in tuple(app._submitted)))
        status = (group.status if group else app.status_var).get()
        outcome = results.read(app, group, busy, status)
        packet = dict(busy=bool(busy), settings=app.input_state(), engine=engine,
                      status=status, result_id=results.seq, outcome=outcome,
                      summary=(group.summary if group else app.summary_var).get(),
                      total=len(group.paths) if group else int(app.image_path is not None),
                      done=len(group.rows) if group else int(bool(app.results)),
                      name='일괄 분석' if group else app.image_path.name if app.image_path else '',
                      dirty=bool((group and group.rows and not getattr(group, 'saved', False))
                                 or (app._batch_dirty and app.batch_results)),
                      saving=bool(app._saving or (group and group.saving)))
        if packet != previous:
            send('state', **packet)
            previous = packet

    def tick():
        nonlocal close_wait, close_checks, initialized
        global detached
        try:
            if app._closing:
                return
            while not events.empty():
                item = events.get()
                action = item['cmd']
                if action == 'detach':
                    detached = True
                    # Never dismiss an unsaved prompt or abandon results after a host crash.
                    if not initialized:
                        app.close()
                    else:
                        bring()
                    return
                if action == 'init' and not initialized:
                    app.restore_input_state(item['settings'])
                    initialized = True
                    if not hidden:
                        root.deiconify()
                        if sys.platform == 'win32':
                            root.state('zoomed')
                    send('ready')
                    continue
                if not initialized:
                    continue
                if action == 'show':
                    bring()
                elif action == 'load':
                    bring()
                    if app._group_dialog or app._saving or app.is_busy or close_wait:
                        send('problem', detail='현재 분석을 마치고 기존 일괄 창을 닫은 뒤 다시 여세요.')
                    else:
                        app.load_images([Path(p) for p in item['paths']])
                        if hidden and app._group_dialog:
                            app._group_dialog.window.withdraw()
                    send('accepted')
                elif action == 'stop':
                    if app._group_dialog:
                        app._group_dialog.stop()
                    else:
                        app.stop_analysis()
                elif action == 'close' and not close_wait:
                    close_wait = True
                    close_checks = 0
                    snapshot()
                    bring()
                    app.close()
                    if app._closing:
                        return
            if initialized:
                snapshot()
            if close_wait:
                g = app._group_dialog
                if not app._saving and not app._close_after_save and not (g and (g.closing or g.on_closed)):
                    # Group and parent can chain asynchronous callbacks via after_idle().
                    close_checks += 1
                    if close_checks >= 2:
                        close_wait = False
                        send('cancel_close')
                else:
                    close_checks = 0
        except Exception:
            report(*sys.exc_info())
        finally:
            if not app._closing and not detached:
                root.after(110, tick)

    def user_close():
        if not app._closing:
            snapshot()
            app.close()

    root.protocol('WM_DELETE_WINDOW', user_close)
    root.after(0, tick)
    root.mainloop()
    send('closed')


if __name__ == '__main__':
    try:
        setup()
        if '--standalone' in sys.argv:
            import runpy
            runpy.run_path(str(SOURCE / 'SEM_분석기_정밀최적_고속.pyw'), run_name='__main__')
        else:
            run()
    except Exception as exc:
        if '--standalone' not in sys.argv:
            send('fatal', detail=str(exc)[:500])
        traceback.print_exc()
        sys.exit(1)
