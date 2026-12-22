"""Small main-thread ledger shared by Studio tools. No polling of user files."""
from __future__ import annotations

import time
from dataclasses import dataclass
import tkinter as tk
from tkinter import ttk

from suite_theme import COLORS
from studio_activity import activity


@dataclass
class Job:
    number: int
    key: str
    start: float
    clock: str
    status: str
    text: str
    percent: float | None = None
    end: float | None = None
    idle_at: float | None = None
    token: object = None
    revision: int = 0
    worker: object = None

    def elapsed(self, now):
        seconds = max(0, int((self.end or now) - self.start))
        return f'{seconds//60:02}:{seconds%60:02}'


def progress_of(controller):
    for name in ('progress_bar', 'progress', 'progress_var'):
        item = getattr(controller, name, None)
        try:
            if isinstance(item, ttk.Progressbar):
                if str(item['mode']) != 'determinate':
                    continue
                value = float(item['value']) * 100 / max(1, float(item['maximum']))
            elif isinstance(item, tk.Variable):
                value = float(item.get())
            else:
                continue
            if 0 <= value <= 100:
                return value
        except (ValueError, TypeError, tk.TclError):
            pass


def message_of(controller):
    for name in ('progress_label_var', 'status_var', 'status', 'progress_text'):
        var = getattr(controller, name, None)
        if isinstance(var, tk.StringVar):
            try:
                if message := var.get().strip():
                    return message
            except tk.TclError:
                pass
    return ''


class Tasks:
    def __init__(self, studio):
        self.studio = studio
        self.app = studio.suite
        self.active = {}
        self.history = []
        self.window = None
        self.serial = 0
        self.ended = set()
        self.notice = None
        self.last_sound = -10.
        self.notify = tk.BooleanVar(self.app.root, value=studio.data.get('notify') is not False)
        self.sound = tk.BooleanVar(self.app.root, value=studio.data.get('sound') is True)

    def event(self, key, state, detail, quiet=False):
        now = time.monotonic()
        row = self.active.get(key)
        if row and state == '시작':
            worker = activity(key, self.app.controllers.get(key)).identity
            if row.idle_at is not None or (row.worker is not None and worker is not row.worker):
                self.event(key, '종료', row.text, quiet=True)
                row = None
        if not row:
            if quiet and state != '시작':
                return
            self.serial += 1
            row = Job(self.serial, key, now, time.strftime('%H:%M:%S'), '진행 중', '')
            self.active[key] = row
            self.history.insert(0, row)
        row.text = ' '.join(str(detail).split())[:600]
        if state == '시작':
            row.worker = activity(key, self.app.controllers.get(key)).identity
            self.ended.discard(key)
            row.idle_at = None
            row.status = '진행 중'
        else:
            self.active.pop(key, None)
            self.ended.add(key)
            row.end = now
            # A finished Future can own a full model and all numeric arrays.
            row.worker = None
            row.status = state
            if state in ('완료','확인 필요'):
                row.percent = 100.
            if not quiet and not self.app.closing:
                self.alert(row)
        self._update_header()
        if len(self.history) > 120:
            self.history[:] = [r for i, r in enumerate(self.history) if i < 100 or r.end is None]
        self.refresh()

        return row

    def review_sem(self, token, revision, outcome, detail):
        # Updating a completed run must not create another job or finish an
        # unrelated save. Ignore delayed updates for expired/replaced rows.
        row = next((r for r in self.history if r.key == 'sem' and r.token == token), None)
        if row is None or row.end is None or row.revision >= revision:
            return
        row.status, row.text, row.revision = outcome, detail, revision
        self.app.status.set('SEM · ' + outcome + ' · ' + detail[:110])
        self.refresh()

    def accumulation_sem(self, run, count, total):
        # A running analysis or export keeps its own row and timing.
        token = (run, 'accumulation')
        row = next((r for r in self.history if r.key == 'sem' and r.token == token), None)
        if not row:
            self.serial += 1
            now = time.monotonic()
            row = Job(self.serial, 'sem', now, time.strftime('%H:%M:%S'), '', '', end=now, token=token)
            self.history.insert(0, row)
        row.text = f'누적 결과 · 기본 통계 {count}/{total}장'
        row.status = ('완료' if count == total else '확인 필요') if total else '비움'
        row.revision += 1
        self.refresh()

    def _update_header(self):
        count = len(self.active)
        self.studio.jobs_button.configure(text='작업 관리자' + (f'  {count}' if count else ''))

    def tick(self):
        now = time.monotonic()
        for key, ctl in tuple(self.app.controllers.items()):
            current = activity(key, ctl)
            if current.busy:
                row = self.active.get(key)
                if row and (row.idle_at is not None or
                            (row.worker is not None and current.identity is not row.worker)):
                    self.event(key, '종료', row.text, quiet=True)
                    self.ended.discard(key)
                if key not in self.active and key not in self.ended:
                    self.event(key, '시작', current.phase)
                if key in self.active:
                    row = self.active[key]
                    row.idle_at = None
                    row.worker = current.identity
                    row.percent = progress_of(ctl)
                    text = message_of(ctl)
                    row.text = current.phase + (' · ' + text if text else '')
            else:
                self.ended.discard(key)
                if row := self.active.get(key):
                    if row.idle_at is None:
                        row.idle_at = now
                    elif now - row.idle_at > 1.5:
                        # A finished thread does not imply a successful job.
                        self.event(key, '종료', message_of(ctl) or '종료 상태는 도구에서 확인하세요.', quiet=True)
        self.refresh()

    def alert(self, row):
        name = self.app.specs[row.key]['label']
        self.app.status.set(f'{name}  ·  {row.status}    {row.text[:110]}')
        if not self.notify.get():
            return
        if self.notice is not None:
            self.app.root.after_cancel(self.notice)
        color = '#106454' if row.status == '완료' else '#9b4426'
        self.studio.banner.configure(text=f'  {name}  ·  {row.status}    ›  ', bg=color,
                                     activebackground=color, command=self.show)
        self.studio.banner.pack(side='right', before=self.studio.status_label)
        self.notice = self.app.root.after(6500, self.hide_notice)
        if self.sound.get() and not self.app.test_mode and time.monotonic()-self.last_sound > 1.5:
            self.last_sound = time.monotonic()
            self.app.root.bell()
        if self.app.root.state() == 'iconic' and not self.app.test_mode:
            try:
                import ctypes
                from ctypes import wintypes
                user = ctypes.windll.user32
                user.GetParent.argtypes = (wintypes.HWND,)
                user.GetParent.restype = wintypes.HWND
                user.FlashWindow.argtypes = (wintypes.HWND, wintypes.BOOL)
                user.FlashWindow(user.GetParent(self.app.root.winfo_id()), True)
            except (AttributeError, OSError, ValueError):
                pass

    def hide_notice(self):
        self.notice = None
        self.studio.banner.pack_forget()

    def _prefs(self):
        self.studio.data.update(notify=self.notify.get(), sound=self.sound.get())
        self.studio.persist()

    def _selected(self):
        sel = self.tree.selection()
        return next((r for r in self.history if sel and str(r.number) == sel[0]), None)

    def _detail(self, _=None):
        row = self._selected()
        self.detail.set((row.text or '작업 상태 대기') if row else '작업을 선택하면 상세 상태가 표시됩니다.')
        allowed = row and row.end is None and self.app.can_stop(row.key)
        if allowed and row.worker is not None:
            allowed = row.worker is activity(row.key, self.app.controllers.get(row.key)).identity
        self.stop_button.configure(state='normal' if allowed else 'disabled',
                                   text='연결 해제' if row and row.key == 'ir_feedback' else
                                   '재생 일시정지' if row and row.key == 'recoater' else '선택 작업 중단')
        self.open_button.configure(state='normal' if row else 'disabled')

    def _open(self, _=None):
        if row := self._selected():
            self.app.select_tool(row.key)
            self.window.withdraw()

    def _stop(self):
        row = self._selected()
        if row and self.active.get(row.key) is row and self.app.can_stop(row.key):
            current = activity(row.key, self.app.controllers.get(row.key))
            if row.worker is not None and row.worker is not current.identity:
                return
            if not self.app.stop_key(row.key):
                return
            if self.active.get(row.key) is row:
                if current.action == 'pause':
                    self.event(row.key, '일시정지', '그래프 재생 일시정지', quiet=True)
                else:
                    row.status = '중단 요청'
            self.refresh()

    def refresh(self):
        if self.window is None or not self.window.winfo_exists() or self.window.state() == 'withdrawn':
            return
        now = time.monotonic()
        prev = set(self.tree.get_children())
        for i, row in enumerate(self.history):
            iid = str(row.number)
            progress = '–' if row.percent is None else f'{row.percent:.0f}%'
            values = (row.clock, self.app.specs[row.key]['label'], row.status, progress, row.elapsed(now), row.text)
            if iid not in prev:
                self.tree.insert('', i, iid=iid, values=values)
            elif row.end is None or self.tree.set(iid, 'state') != row.status or row.revision:
                self.tree.item(iid, values=values)
            prev.discard(iid)
        if prev:
            self.tree.delete(*prev)
        if self.history and not self.tree.selection():
            self.tree.selection_set(str(self.history[0].number))
        self.count.set(f'진행 중  {len(self.active)}     이번 실행  {self.serial}')
        self._detail()

    def show(self):
        if self.app.closing:
            return
        if self.window is not None and self.window.winfo_exists():
            self.window.deiconify()
            self.window.lift()
            self.refresh()
            return
        win = self.window = tk.Toplevel(self.app.root)
        win.title('통합 작업 관리자')
        win.geometry(f'{min(1010, self.app.root.winfo_screenwidth()-60)}x495')
        win.minsize(660, 350)
        frame = ttk.Frame(win, padding=16)
        frame.pack(fill='both', expand=True)
        self.count = tk.StringVar(win)
        ttk.Label(frame, textvariable=self.count, style='Suite.Title.TLabel').pack(anchor='w', pady=(0, 12))
        box = ttk.Frame(frame)
        box.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(box, columns=('clock','name','state','pct','elapsed','detail'),
                                 show='headings', selectmode='browse')
        for col, title, width in zip(self.tree['columns'], ('시작', '도구', '상태', '진행', '경과', '내용'),
                                    (80, 172, 98, 60, 75, 320)):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, minwidth=45, stretch=col == 'detail', anchor='w')
        bar = ttk.Scrollbar(box, command=self.tree.yview, orient='vertical')
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', self._detail)
        self.tree.bind('<Double-1>', self._open)
        self.detail = tk.StringVar(win)
        ttk.Label(frame, textvariable=self.detail, wraplength=810).pack(anchor='w', pady=10)
        actions = ttk.Frame(frame)
        actions.pack(fill='x')
        for text, variable in (('완료 알림', self.notify), ('알림음', self.sound)):
            ttk.Checkbutton(actions, text=text, variable=variable, command=self._prefs).pack(side='left', padx=5)
        self.stop_button = ttk.Button(actions, style='Suite.Danger.TButton', command=self._stop)
        self.stop_button.pack(side='right')
        self.open_button = ttk.Button(actions, text='도구로 이동', command=self._open)
        self.open_button.pack(side='right', padx=6)
        win.bind('<Escape>', lambda _: win.withdraw())
        win.protocol('WM_DELETE_WINDOW', win.withdraw)
        self.refresh()
