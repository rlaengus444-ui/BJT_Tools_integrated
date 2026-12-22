"""Host SEM's verified engine and its two windows in a separate numeric runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

BASE = Path(__file__).resolve().parent
FILETYPES = [('SEM 이미지', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.webp')]


def interpreter():
    explicit = os.getenv('BJT_SEM_PYTHON')
    if explicit:
        path = Path(explicit)
        if path.is_absolute() and path.is_file():
            return path
        raise RuntimeError('BJT_SEM_PYTHON의 python.exe 전체 경로를 확인하세요.')
    runtime_root = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else BASE
    for path in (runtime_root/'.sem-env'/'Scripts'/'python.exe',
                 BASE/'.sem-env'/'Scripts'/'python.exe',
                 Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'Programs' /
                 'SEM_Analyzer_R10' / 'Scripts' / 'python.exe',
                 BASE/'.sem-env'/'bin'/'python'):
        if path.is_file():
            return path
    raise RuntimeError('SEM 전용 환경이 필요합니다. 사용 안내에서 전용 환경 설치 방법을 확인하세요.')


def launch_args():
    return [str(interpreter()), '-I', '-B', '-u', '-X', 'utf8', str(BASE/'sem_session.py')]


def clean_env():
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'TCL_LIBRARY', 'TK_LIBRARY', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
        env.pop(key, None)
    return env


class Session:
    """Private, one-way JSON lines in each direction. No sockets or files."""
    def __init__(self, settings, hidden=False):
        self.inbox = queue.SimpleQueue()
        self.outbox = queue.SimpleQueue()
        self.process = subprocess.Popen(launch_args() + (['--hidden'] if hidden else []),
                                        cwd=BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, env=clean_env(),
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.outbox.put(dict(cmd='init', settings=settings))
        self.reader = threading.Thread(target=self._read, name='sem-status', daemon=True)
        self.writer = threading.Thread(target=self._write, name='sem-requests', daemon=True)
        try:
            self.reader.start()
            self.writer.start()
        except (OSError, RuntimeError):
            # No initialization command can have been written. Closing stdin
            # lets the uninitialized child exit without leaving a hidden window.
            self.process.stdin.close()
            if self.reader.ident is None:
                self.process.stdout.close()
            raise

    def _read(self):
        error = ''
        try:
            with self.process.stdout as pipe:
                for line in pipe:
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict) and 'kind' in item:
                            self.inbox.put(item)
                    except (ValueError, UnicodeError):
                        error = line.decode('utf-8', 'replace').strip()[:350]
        finally:
            self.outbox.put(None)
            self.inbox.put(dict(kind='exit', code=self.process.wait(), detail=error))

    def _write(self):
        try:
            with self.process.stdin as pipe:
                while (item := self.outbox.get()) is not None:
                    pipe.write((json.dumps(item, ensure_ascii=False)+'\n').encode('utf8'))
                    pipe.flush()
        except OSError:
            pass

    def request(self, cmd, **data):
        self.outbox.put(dict(cmd=cmd, **data))


class SemControl:
    def __init__(self, root):
        self.root = root
        self.suite = root.suite
        self.session = None
        self.settings = {}
        self.is_busy = self.ready = self.saving = self.dirty = False
        self.last_state = {}
        self._run_id = object()
        self.pending_load = False
        self._resume = None
        self._closed = False
        self._problem = ''
        self.progress_var = tk.DoubleVar(root)
        self.status_var = tk.StringVar(root, '사진 한 장은 바로 분석하고, 여러 장은 영역을 지정한 뒤 분석합니다.')
        outer = ttk.Frame(root, padding=(24, 18))
        outer.pack(fill='both', expand=True)
        top = tk.Frame(outer, bg='#142d46', padx=24, pady=19)
        top.pack(fill='x')
        tk.Label(top, text='SEM  /  SiSiC     •     ' + json.loads((BASE/'source_manifest.json').read_text('utf8'))['sem_label'], fg='#86d5ff', bg='#142d46',
                 font=('맑은 고딕', 10, 'bold')).pack(anchor='w')
        tk.Label(top, text='SEM 이미지 분석', fg='white', bg='#142d46',
                 font=('맑은 고딕', 19, 'bold')).pack(anchor='w', pady=3)
        tk.Label(top, text='정밀 최적 전처리    /    단면 외곽·정보 띠 제외    /    일괄 분율 측정    /    고화질 XLSX',
                 fg='#c3d9eb', bg='#142d46', font=('맑은 고딕', 10)).pack(anchor='w')
        controls = ttk.Frame(outer, padding=(0, 14))
        controls.pack(fill='x')
        ttk.Button(controls, text='사진 열기 · 여러 장 선택', style='Suite.Primary.TButton',
                   command=self.choose).pack(side='left')
        self.open_button = ttk.Button(controls, text='분석기 열기', command=self.show)
        self.open_button.pack(side='left', padx=8)
        self.cancel_button = ttk.Button(controls, text='분석 중단', state='disabled', command=self.stop_analysis)
        self.cancel_button.pack(side='right')
        self.close_button = ttk.Button(controls, text='분석기 닫기', state='disabled',
                                       command=self.close_window)
        self.close_button.pack(side='right', padx=8)
        self.info = ttk.Label(outer, text='사진을 이곳에 끌어 놓으세요.', font=('맑은 고딕', 13, 'bold'))
        self.info.pack(anchor='w', pady=(12, 6))
        self.status = ttk.Label(outer, textvariable=self.status_var, wraplength=750, justify='left')
        self.status.pack(anchor='w')
        ttk.Progressbar(outer, variable=self.progress_var, maximum=100).pack(fill='x', pady=12)
        self.summary = ttk.Label(outer, text='분석 창에서 원본과 분류 결과를 대조할 수 있습니다.',
                                 wraplength=800, justify='left')
        self.summary.pack(anchor='w', pady=6)
        self.engine = ttk.Label(outer, text='별도 분석 창에서 실행합니다. BJT에서 진행률과 저장 상태를 확인하세요.',
                                foreground='#4b6380')
        self.engine.pack(anchor='w', pady=6)
        if getattr(self.suite.root, '_suite_dnd_available', False) and hasattr(root, 'drop_target_register'):
            for w in (outer, top, self.info, self.summary, root):
                w.drop_target_register('DND_Files')
                w.dnd_bind('<<Drop>>', self.drop)

    def drop(self, event):
        return 'copy' if self.load_images(self.root.tk.splitlist(event.data)) else 'refuse_drop'

    def input_state(self):
        return self.settings.copy()

    def restore_input_state(self, data):
        if isinstance(data, dict):
            self.settings = data.copy()

    def choose(self):
        paths = filedialog.askopenfilenames(title='SEM 사진 선택', filetypes=FILETYPES, parent=self.root)
        if paths:
            self.load_images(paths)

    def _ensure_session(self):
        if self._resume or self.suite.closing:
            return False
        if not self.session:
            self._closed = self.ready = self.dirty = False
            self._problem = ''
            self.last_state = {}
            self._run_id = object()
            try:
                self.session = Session(self.settings, hidden=self.suite.test_mode)
            except (RuntimeError, OSError) as exc:
                self.status_var.set(str(exc))
                self.suite.studio.job('sem', '오류', str(exc))
                return False
            self.status_var.set('SEM 분석 환경을 확인하고 있습니다.')
            self.info.configure(text='분석기 준비 중')
            self.close_button.state(['!disabled'])
            self.root.after(75, self.poll)
        return True

    def show(self):
        if self._ensure_session():
            self.session.request('show')

    def load_images(self, paths):
        items = list(map(Path, paths))
        if not items or not all(p.is_file() and p.suffix.lower() in
                               ('.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp','.gif') for p in items):
            self.status_var.set('열 수 있는 이미지 파일을 선택하세요.')
            return False
        if self.is_busy or self.saving or self.pending_load:
            self.status_var.set('현재 작업을 마친 후 다시 여세요.')
            self.show()
            return False
        if self._ensure_session():
            self.pending_load = True
            self.session.request('load', paths=[str(p.absolute()) for p in items])
            return True
        return False

    def stop_analysis(self):
        if self.session:
            self.session.request('stop')

    def close_window(self):
        if self.session:
            self.session.request('close')

    def finish_group_before_close(self, resume):
        if not self.session:
            return True
        if not self._resume:
            self._resume = resume
            self.suite.status.set('SEM 창에서 미저장 결과를 확인해 주세요.')
            self.close_window()
        return False

    def _state(self, item):
        if item.get('result_id', 0) < self.last_state.get('result_id', 0):
            return
        self.settings = item['settings']
        was = self.is_busy
        self.is_busy, self.saving, self.dirty = item['busy'], item['saving'], item['dirty']
        done, total, text = item['done'], item['total'], item['status']
        self.progress_var.set(100 * done / max(total, 1))
        self.status_var.set(text)
        self.info.configure(text=(item['name'][:65] or '사진 선택 대기') + (f'    {done} / {total}장' if total else ''))
        self.summary.configure(text=item['summary'] or '영역과 설정을 확인한 후 분석 실행을 누르세요.')
        self.engine.configure(text=' · '.join([item['engine'], 'OpenCV 4.13.0', '미저장 결과 있음' if self.dirty else '연결됨']))
        self.cancel_button.state(['!disabled' if self.is_busy and not self.saving else 'disabled'])
        jobs = self.suite.studio.tasks
        result_id = item.get('result_id', 0)
        old = self.last_state.get('result_id', 0)
        action = item.get('activity')
        token = (self._run_id, item.get('analysis_id'))
        label = {'save': '엑셀 저장', 'compare': '원본 대조'}.get(action, '분석')
        if self.is_busy and not was:
            jobs.event('sem', '시작', f'{label} · {text}')
        elif not self.is_busy and result_id > old:
            state = item.get('outcome') or '종료'
            detail = f"{item['name']} · 기본 통계 {item.get('included', 0)}/{total}장 · {text}"
            if action == 'review':
                jobs.review_sem(token, item['revision'], state, detail)
            else:
                measured = (action == 'analysis' and item.get('analysis_id') == result_id and result_id > old)
                row = jobs.event('sem', state, detail if measured else f'{label} · {text}')
                if measured:
                    row.token = token
        self.last_state = item

    def poll(self):
        session = self.session
        while session and not session.inbox.empty():
            msg = session.inbox.get()
            kind = msg['kind']
            if kind in ('accepted', 'problem', 'fatal', 'exit'):
                self.pending_load = False
            if kind == 'ready':
                self.ready = True
                self.open_button.configure(text='분석 창으로 이동')
            elif kind == 'recent':
                self.suite.studio.remember('sem', msg['paths'])
            elif kind == 'state':
                self._state(msg)
            elif kind == 'accumulation':
                self.suite.studio.tasks.accumulation_sem(
                    self._run_id, msg['included'], msg['total'])
            elif kind in ('problem', 'fatal'):
                self._problem = msg['detail']
                self.status_var.set(self._problem)
            elif kind == 'cancel_close':
                self._resume = None
                self.suite.status.set('SEM 종료 취소 · 결과를 유지합니다.')
            elif kind == 'closed':
                self._closed = True
            elif kind == 'exit':
                resume, self._resume = self._resume, None
                self.session = None
                self.is_busy = self.ready = self.saving = self.dirty = False
                self.open_button.configure(text='분석기 열기')
                self.info.configure(text='분석 창 닫힘')
                self.engine.configure(text='전용 환경 · 연결 해제')
                self.close_button.state(['disabled'])
                self.cancel_button.state(['disabled'])
                if msg['code'] != 0 or not self._closed:
                    text = '분석기 실행 오류 · ' + (self._problem or msg.get('detail') or '비정상 종료')
                    self.status_var.set(text)
                    self.suite.studio.job('sem', '오류', text)
                    self.suite.status.set('SEM 종료 오류 · 통합 프로그램 종료를 보류했습니다.')
                else:
                    self.status_var.set('SEM 창을 닫았습니다.')
                    self.suite.studio.job('sem', '종료', 'SEM 창 닫힘', quiet=True)
                    if resume:
                        self.root.after_idle(resume)
                return
        if self.session:
            self.root.after(90, self.poll)


def main():
    raise SystemExit(subprocess.call(launch_args() + ['--standalone', *sys.argv[1:]], env=clean_env()))


if __name__ == '__main__':
    main()
