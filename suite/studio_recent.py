"""Recent input shortcuts. Opening one never triggers a write/replace/export action."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk
import time

from layer_formats import excluded

LIMIT = 30


def sources(key, ctl):
    """Snapshot a bounded prefix of each chooser; never walk a network drive on a timer."""
    if key == 'chitu_checker':
        return {'source': ctl.input_paths[:LIMIT]}
    if key == 'compare':
        return {'source': ctl.left.paths[:LIMIT], 'compare': ctl.right.paths[:LIMIT]}
    if key == 'alignment':
        return {'source': [ctl.source] if isinstance(ctl.source, str) else (ctl.source or [])[:LIMIT]}
    if key == 'nesting':
        return {'source': [r['path'] for r in ctl.rows[-LIMIT:]][::-1]}
    if key == 'vld4':
        return {'source': [ctl.scan.source] if ctl.scan else []}
    if key == 'bjt':
        return {'source': [ctl.input_var.get()]}
    if key == 'number_tools':
        return {'source': [ctl.source_var.get()], 'folder': [ctl.folder_var.get()]}
    if key == 'exchanger':
        return {'source': [ctl.a_folder_var.get()], 'compare': [ctl.b_folder_var.get()]}
    return {}


class Recent:
    def __init__(self, studio):
        self.studio = studio
        self.app = studio.suite
        self.window = None
        self.snapshot = {}
        self.changed = {}
        loaded = studio.data.get('recents')
        self.items = studio.data['recents'] = [
            item for item in (loaded if isinstance(loaded, list) else [])
            if isinstance(item, dict) and isinstance(item.get('key'), str)
            and item['key'] in self.app.specs and isinstance(item.get('path'), str)
            and '\0' not in item['path'] and len(item['path']) < 32000
            and not (item['key'] in ('compare', 'alignment') and excluded(item['path']))
            and item.get('role') in ('source', 'compare', 'folder', 'output')
        ][:LIMIT]

    def observe(self, key, ctl, init=False):
        for role, paths in sources(key, ctl).items():
            marker = key, role
            current = tuple(str(p).strip() for p in paths if p)
            previous = self.snapshot.get(marker)
            if init:
                self.snapshot[marker] = current
            elif current != previous:
                self.snapshot[marker] = current
                self.changed[marker] = time.monotonic(), set(previous or ())
            elif marker in self.changed and time.monotonic() - self.changed[marker][0] > .55:
                _, before = self.changed.pop(marker)
                self.add(key, [p for p in current if p not in before], role)

    def add(self, key, paths, role='source'):
        if key not in self.app.specs:
            return
        if isinstance(paths, (str, Path)):
            paths = [paths]
        chosen = []
        for p in paths:
            if p and len(chosen) < LIMIT:
                s = os.path.normpath(str(p).strip())
                if key in ('compare', 'alignment') and excluded(s):
                    continue
                if os.path.isabs(s) and '\0' not in s:
                    chosen.append(s)
            if len(chosen) == LIMIT:
                break
        if not chosen:
            return
        for p in reversed(chosen):
            self.items[:] = [r for r in self.items if not (
                r['key'] == key and r['role'] == role and os.path.normcase(r['path']) == os.path.normcase(p))]
            self.items.insert(0, dict(key=key, path=p, role=role))
        del self.items[LIMIT:]
        self.update()

    def update(self):
        self.studio.paint_recent()
        self.studio.persist()
        self.refresh()

    def open(self, row, *, folder=False):
        if self.app.closing:
            return False
        path = Path(row['path'])
        key, role = row['key'], row['role']
        if not path.exists():
            self.app.status.set('경로를 찾지 못했습니다. 드라이브 연결을 확인하세요.  ' + str(path))
            if self.window and self.window.winfo_exists():
                self.hint.set('경로를 찾지 못했습니다. 드라이브 연결을 확인하세요.')
            return False
        if folder or role == 'output':
            directory = path if path.is_dir() else path.parent
            if sys.platform == 'win32' and not self.app.test_mode:
                try:
                    os.startfile(str(directory), 'open')
                except OSError as exc:
                    self.app.status.set('폴더 열기 실패  ' + str(exc))
                    return False
            self.app.status.set(str(directory))
            return True

        def deliver(ctl):
            s = str(path)
            if key == 'inspection':
                ctl.use_folder(path, ctl.other_var if role == 'compare' else ctl.source_var)
            elif key == 'arrange':
                ctl.add_input_paths([path], 0, 0)
            elif key == 'overlay':
                ctl.add_folder_paths([path])
            elif key == 'nesting':
                ctl.add_paths([s])
            elif key == 'chitu_checker':
                ctl.set_inputs([s])
            elif key == 'sem':
                if not ctl.load_images([s]):
                    return
            elif key == 'vld4':
                ctl.open_scan(path)
            elif key == 'bjt':
                ctl.input_var.set(s)
            elif key == 'number_tools':
                (ctl.folder_var if role == 'folder' else ctl.source_var).set(s)
            elif key == 'compare':
                (ctl.right if role == 'compare' else ctl.left).set_paths([s])
            elif key == 'exchanger':
                (ctl.b_folder_var if role == 'compare' else ctl.a_folder_var).set(s)
            elif key == 'alignment':
                zipfile = path.suffix.lower() == '.zip'
                ctl.source = s if zipfile else [s]
                ctl.input_summary.set(('ZIP  ' if zipfile else '이미지  ') + s)
            else:
                return
            self.add(key, [s], role)
        self.studio.open_with(key, deliver)
        if self.window and self.window.winfo_exists():
            self.window.withdraw()
        return True

    def _selection(self):
        sel = self.tree.selection()
        if sel and int(sel[0]) < len(self.items):
            return self.items[int(sel[0])]

    def action(self, mode):
        if mode == 'clear':
            self.items.clear()
            self.changed.clear()
            self.update()
        elif (row := self._selection()) is not None:
            if mode == 'remove':
                self.items.remove(row)
                self.update()
            else:
                self.open(row, folder=mode=='folder')

    def refresh(self):
        if not self.window or not self.window.winfo_exists() or self.window.state() == 'withdrawn':
            return
        sel = self._selection() if self.tree.get_children() else None
        self.tree.delete(*self.tree.get_children())
        roles = {'source':'입력', 'compare':'비교 B', 'folder':'검사', 'output':'출력'}
        for i, item in enumerate(self.items):
            p = Path(item['path'])
            self.tree.insert('', 'end', iid=str(i), values=(p.name or str(p), self.app.specs[item['key']]['label'],
                                                             roles[item['role']], str(p.parent)))
        if self.items:
            self.tree.selection_set(str(self.items.index(sel) if sel in self.items else 0))
        self.hint.set('선택한 항목을 원래 도구에서 엽니다. 출력은 폴더만 엽니다. 기록을 지워도 원본 파일은 유지됩니다.')

    def show(self):
        if self.app.closing:
            return
        if self.window and self.window.winfo_exists():
            self.window.deiconify()
            self.window.lift()
            self.refresh()
            return
        win = self.window = tk.Toplevel(self.app.root)
        win.title('최근 파일 · 폴더')
        win.geometry('930x490')
        win.minsize(660, 350)
        body = ttk.Frame(win, padding=15)
        body.pack(fill='both', expand=True)
        self.hint = tk.StringVar(win)
        ttk.Label(body, textvariable=self.hint, wraplength=830).pack(anchor='w', pady=(2, 10))
        box = ttk.Frame(body)
        box.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(box, columns=('file','tool','role','parent'), show='headings', selectmode='browse')
        for name, label, width in zip(self.tree['columns'], ('이름', '도구', '구분', '위치'), (245,180,75,380)):
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width, anchor='w', stretch=name in ('file','parent'))
        bar = ttk.Scrollbar(box, command=self.tree.yview)
        bar.pack(side='right', fill='y')
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<Double-1>', lambda _: self.action('open'))
        self.tree.bind('<Return>', lambda _: self.action('open'))
        self.tree.bind('<<TreeviewSelect>>', self._show_path)
        actions = ttk.Frame(body)
        actions.pack(fill='x', pady=(12,0))
        for label, mode in (('기록 모두 지우기','clear'), ('목록에서 제거','remove'), ('열기','open'), ('폴더 위치','folder')):
            ttk.Button(actions, text=label, command=lambda m=mode: self.action(m),
                       style='Suite.Primary.TButton' if mode == 'open' else 'Suite.Secondary.TButton').pack(
                       side='right' if mode in ('folder','open') else 'left', padx=3)
        win.protocol('WM_DELETE_WINDOW', win.withdraw)
        win.bind('<Escape>', lambda _:win.withdraw())
        self.refresh()

    def _show_path(self, _=None):
        if row := self._selection():
            self.hint.set(row['path'])
