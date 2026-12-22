"""Workspace navigation, tool routing, input-only handoffs and local preferences."""
from __future__ import annotations

import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk

import studio_profiles
import studio_workflow as workflow
from studio_activity import activity
from studio_jobs import Tasks
from studio_recent import Recent
from suite_theme import COLORS as C


EDITOR = (('arrange','배치·합성'), ('overlay','빠른 합성'), ('exchanger','교체·복구'))
AUDIT = (('inspection','통합검사'), ('alignment','위치 상세'), ('compare','A/B 상세'), ('number_tools','번호 복제·누락'))
GROUPS = (('설계', ('bjt', 'nesting')), ('슬라이싱', ('arrange', 'inspection', 'chitu_checker')),
          ('공정', ('sequence_z', 'thermal', 'recoater', 'ir_feedback')), ('측정·분석', ('vld4','sem')))
TITLES = {'arrange':'슬라이싱 편집기', 'inspection':'슬라이싱 통합검사', 'chitu_checker':'치투 검사',
          'thermal':'열확산 시뮬레이터', 'recoater':'리코터 시뮬레이터', 'sem':'SEM 분석기'}
PROMOTED = (
    ('arrange', '01', '레이어를 배치하고 여러 폴더를 합성합니다.', '#174cbd', '#e9f1ff'),
    ('inspection', '02', '번호·크기·위치·교체 경계와 A/B 차이를 확인합니다.', '#006854', '#dff5ed'),
    ('sem', '03', 'SEM 사진의 상 분율을 분석하고 결과를 Excel로 저장합니다.', '#6041ac', '#f0eaff'),
)


def peers(key):
    for group in (EDITOR, AUDIT):
        if key in dict(group):
            return group
    return ()


def family(key):
    group = peers(key)
    return group[0][0] if group else key


def button(parent, text, command, bg='#ffffff', fg='#213554', font=('맑은 고딕', 10), **kw):
    return tk.Button(parent, text=text, command=command, bg=bg, fg=fg, activebackground='#deeaff',
                     activeforeground='#184581', relief='flat', overrelief='flat', bd=0, highlightthickness=0,
                     font=font, cursor='hand2', **kw)


class Studio:
    def __init__(self, suite):
        self.suite = suite
        self.root = suite.root
        store = suite.settings_store.data
        self.data = store['studio'] = store.get('studio') if isinstance(store.get('studio'), dict) else {}
        if not isinstance(self.data.get('profiles'), dict):
            self.data['profiles'] = {}
        for name, value in tuple(self.data['profiles'].items()):
            try:
                if not isinstance(value, dict) or name in studio_profiles.FACTORY:
                    raise ValueError()
                self.data['profiles'][name] = studio_profiles.validate(value)
            except (ValueError, TypeError, AttributeError):
                del self.data['profiles'][name]
                suite.settings_warnings.append('손상된 장비 프리셋 건너뜀 · '+str(name)[:45])
        if not isinstance(self.data.get('preset'), str):
            self.data.pop('preset', None)
        raw = self.data.get('favorites', ['bjt','nesting','vld4'])
        self.favorites = self.data['favorites'] = list(dict.fromkeys(
            k for k in (raw if isinstance(raw, list) else []) if isinstance(k, str) and k in suite.specs))
        self.nav = {}
        self.stars = {}
        self.travel = {}
        self.pending = {}
        self.save_timer = None
        self.next_tick = 0
        self.tasks = Tasks(self)
        self.recent = Recent(self)
        self.manual_sidebar = None
        self.last_mode = {}
        self.opened = []
        self.in_tick = False

    def title(self, key):
        return TITLES.get(key, self.suite.specs[key]['label'])

    def build(self):
        app, root = self.suite, self.root
        bar = tk.Frame(root, bg=C['navy'], padx=10, pady=7)
        bar.pack(fill='x')
        self.menu_btn = button(bar, '☰', self.toggle_rail, C['navy_light'], '#eff5ff', ('Segoe UI',12),
                               width=3, pady=1)
        self.menu_btn.pack(side='left')
        button(bar, 'BJT   Studio', self.home, C['navy'], '#ffffff', ('Segoe UI',14,'bold'),
               padx=10, pady=2).pack(side='left')
        self.jobs_button = button(bar, '작업 관리자', self.tasks.show, C['primary'], '#ffffff',
                                  ('맑은 고딕',9,'bold'), padx=14, pady=6)
        self.jobs_button.pack(side='right', padx=(4,0))
        for label, command in (('최근 기록', self.recent.show), ('장비 프리셋', self.profiles),
                               ('사용 안내', app.show_help)):
            button(bar, label, command, C['navy_light'], '#eff5ff', ('맑은 고딕',9),
                   padx=11, pady=6).pack(side='right', padx=3)
        app.tool_selector = ttk.Combobox(bar, state='readonly', width=21, values=[
            '시작', *(s['label'] for s in app.specs.values())])
        app.tool_selector.current(0)
        app.tool_selector.pack(side='left', padx=12)
        app.tool_selector.bind('<<ComboboxSelected>>', app._select_from_menu)
        app.tool_selector.bind('<MouseWheel>', lambda _: 'break')
        foot = tk.Frame(root, bg='white', padx=10, pady=4)
        foot.pack(side='bottom', fill='x')
        app.stop_button = ttk.Button(foot, text='현재 작업 중단', command=app.stop_current,
                                     style='Suite.Danger.TButton', state='disabled')
        app.stop_button.pack(side='right', padx=(8,0))
        self.banner = button(foot, '', self.tasks.show, '#106454', '#fff', ('맑은 고딕',9,'bold'), pady=4)
        app.status = tk.StringVar(root, f'BJT 통합도구   ·   {app.version}     |     도구 찾기  Ctrl+K     작업 관리자  Ctrl+J')
        self.status_label = ttk.Label(foot, textvariable=app.status, width=1, style='Suite.Status.TLabel')
        self.status_label.pack(side='left', padx=(6,10), fill='x', expand=True)
        middle = tk.Frame(root, bg=C['background'])
        middle.pack(fill='both', expand=True)
        self.rail = tk.Frame(middle, bg='white', width=188)
        self.rail.pack(side='left', fill='y', padx=(0,6))
        self.rail.pack_propagate(False)
        self._rail()
        self.body = tk.Frame(middle, bg=C['background'])
        self.body.pack(fill='both', expand=True)
        app.notebook = ttk.Notebook(self.body, style='Suite.Nav.TNotebook')
        app.notebook.pack(fill='both', expand=True, padx=(3,7), pady=(4,0))
        app.home = ttk.Frame(app.notebook, style='Suite.Tool.TFrame')
        app.notebook.add(app.home, text='  시작  ')
        self._dashboard()
        for key, spec in app.specs.items():
            self._page(key, spec)
        app.notebook.bind('<<NotebookTabChanged>>', app._tab_changed)
        app.notebook.bind('<Button-2>', self._middle)
        root.bind('<Control-k>', self.search, add='+')
        root.bind('<Control-j>', lambda _: self.tasks.show(), add='+')
        root.bind('<Control-w>', lambda _: self.hide_tab(app.active_tool()), add='+')
        root.bind('<Configure>', self._resize, add='+')

    def _rail(self):
        canvas = tk.Canvas(self.rail, background='white', bd=0, highlightthickness=0)
        canvas.pack(fill='both', expand=True)
        body = tk.Frame(canvas, bg='white', padx=8, pady=8)
        ident = canvas.create_window((0,0), anchor='nw', window=body)
        body.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(ident, width=e.width))
        self.nav[None] = button(body, '  시작 화면', self.home, anchor='w', pady=6)
        self.nav[None].pack(fill='x')
        for label, keys in GROUPS:
            tk.Label(body, text=label, bg='white', fg='#617790', font=('맑은 고딕',9,'bold'),
                     anchor='w').pack(fill='x', padx=8, pady=(10,3))
            for key in keys:
                btn = self.nav[key] = button(body, '  '+self.title(key),
                    lambda k=key: self.suite.select_tool(self.last_mode.get(k,k)), anchor='w', pady=5)
                btn.pack(fill='x', pady=1)
        for w in [canvas, body, *body.winfo_children()]:
            w.bind('<MouseWheel>', lambda e: canvas.yview_scroll(-1 if e.delta>0 else 1, 'units'))

    def _dashboard(self):
        master = self.suite.home
        canvas = tk.Canvas(master, bg=C['background'], highlightthickness=0)
        scroll = ttk.Scrollbar(master, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        canvas.pack(fill='both', expand=True)
        panel = tk.Frame(canvas, bg=C['background'], padx=20, pady=14)
        win = canvas.create_window((0,0), window=panel, anchor='nw')
        panel.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(win, width=e.width))
        self.dash = canvas

        title = tk.Frame(panel, bg=C['background'])
        title.pack(fill='x', pady=(0,14))
        tk.Label(title, text='작업 시작', bg=C['background'], fg=C['ink'],
                 font=('맑은 고딕',19,'bold')).pack(side='left')
        tk.Label(title, text=f'{self.suite.version}   {self.suite.channel}', fg=C['muted'], bg=C['background'],
                 font=('Segoe UI',10)).pack(side='right', padx=4)
        tiles = tk.Frame(panel, bg=C['background'])
        tiles.pack(fill='x')
        self.card_descriptions = []
        for i, (key, number, hint, color, tint) in enumerate(PROMOTED):
            tiles.columnconfigure(i, weight=1, uniform='quick')
            tile = tk.Frame(tiles, bg='white', highlightthickness=1, highlightbackground='#dce4f0', cursor='hand2')
            tile.grid(row=0, column=i, padx=(0 if not i else 6, 0 if i==2 else 6), sticky='nsew')
            line = tk.Frame(tile, bg='white')
            line.pack(fill='x', padx=17, pady=(17,6))
            tk.Label(line, text=number, bg=tint, fg=color, font=('Segoe UI',10,'bold'), padx=9, pady=4).pack(side='left')
            tk.Label(line, text='↗', bg='white', fg=color, font=('Segoe UI',14)).pack(side='right')
            tk.Label(tile, text=self.title(key), bg='white', fg=C['ink'], font=('맑은 고딕',13,'bold'),
                     anchor='w').pack(fill='x', padx=16, pady=(3,4))
            desc = tk.Label(tile, text=hint, justify='left', anchor='nw', wraplength=210, bg='white',
                            fg=C['muted'], font=('맑은 고딕',10))
            self.card_descriptions.append(desc)
            desc.pack(fill='x', padx=16, pady=(0,18))
            tile.bind('<Configure>', lambda e, w=desc: w.configure(wraplength=max(140,e.width-36)))
            for control in (tile, line, *line.winfo_children(), *tile.winfo_children()):
                control.bind('<Button-1>', lambda _, k=key: self.suite.select_tool(k))
        self.favorite_box = self._section(panel, '즐겨찾기', '도구 찾기   Ctrl+K', self.search)
        self.recent_box = self._section(panel, '최근 파일 · 폴더', '전체 기록   ›', self.recent.show)
        self.paint_favorites()
        self.paint_recent()
        def wheel(e):
            widget = getattr(e, 'widget', None)
            while widget is not None and widget is not canvas:
                widget = getattr(widget, 'master', None)
            if widget is canvas and canvas.yview() != (0.,1.):
                canvas.yview_scroll(-1 if e.delta > 0 else 1, 'units')
        self.root.bind('<MouseWheel>', wheel, add='+')

    @staticmethod
    def _section(parent, name, action, command):
        line = tk.Frame(parent, bg=C['background'])
        line.pack(fill='x', pady=(19,7))
        tk.Label(line, text=name, bg=C['background'], fg=C['ink'], font=('맑은 고딕',12,'bold')).pack(side='left')
        button(line, action, command, C['background'], '#2454bb', ('맑은 고딕',9,'bold')).pack(side='right')
        frame = tk.Frame(parent, bg='white', highlightthickness=1, highlightbackground='#dce4f0', padx=10, pady=9)
        frame.pack(fill='x')
        return frame

    def paint_favorites(self):
        box = self.favorite_box
        for child in box.winfo_children():
            child.destroy()
        for key, star in self.stars.items():
            star.configure(text='★' if key in self.favorites else '☆', fg='#a86a06' if key in self.favorites else C['muted'])
        if not self.favorites:
            tk.Label(box, text='도구 위의 ☆ 버튼을 누르면 이곳에 추가됩니다.', bg='white', fg=C['muted']).pack(anchor='w')
        for i, k in enumerate(self.favorites):
            box.columnconfigure(i%3, weight=1, uniform='star')
            name = self.suite.specs[k]['label']
            button(box, '★   '+name, lambda key=k:self.suite.select_tool(key), '#f3f6fc', '#283f66',
                   anchor='w', padx=12, pady=9).grid(row=i//3, column=i%3, sticky='ew', padx=4, pady=3)

    def toggle_favorite(self, key):
        if key in self.favorites:
            self.favorites.remove(key)
        else:
            self.favorites.append(key)
        self.paint_favorites()
        self.persist()

    def paint_recent(self):
        box = self.recent_box
        for child in box.winfo_children():
            child.destroy()
        if not self.recent.items:
            tk.Label(box, text='도구에서 파일이나 폴더를 열면 여기에 표시됩니다.', bg='white', fg=C['muted'],
                     font=('맑은 고딕',10), padx=12, pady=21).pack(anchor='w')
        from pathlib import Path
        for item in self.recent.items[:6]:
            path = Path(item['path'])
            line = tk.Frame(box, bg='white')
            line.pack(fill='x')
            button(line, '폴더 열기' if item['role']=='output' else '다시 열기', lambda r=item:self.recent.open(r),
                   'white', '#2155ad', ('맑은 고딕',9,'bold'), padx=12, pady=7).pack(side='right')
            tk.Label(line, text=self.suite.specs[item['key']]['label'], bg='white', fg=C['muted'],
                     width=20, anchor='w', font=('맑은 고딕',9)).pack(side='right')
            button(line, (path.name or str(path))+'     ·     '+str(path.parent), lambda r=item:self.recent.open(r),
                   anchor='w', padx=8, pady=6, width=1).pack(side='left', fill='x', expand=True)

    def _page(self, key, spec):
        app = self.suite
        page = app.pages[key] = ttk.Frame(app.notebook, style='Suite.Tool.TFrame')
        app.notebook.add(page, text=' '+self.title(family(key))+' ')
        app.notebook.hide(page)
        row = tk.Frame(page, bg='white', padx=6, pady=4)
        row.pack(fill='x')
        common = (('×',lambda: self.hide_tab(key)), ('도움말',lambda:app.open_manual(key)),
                  ('☆',lambda:self.toggle_favorite(key)))
        for name, command in common:
            ctl = button(row, name, command, font=('맑은 고딕', 9 if name=='도움말' else 12), padx=7, pady=2)
            ctl.pack(side='right')
            if name == '도움말':
                app.manual_buttons[key] = ctl
            elif name == '☆':
                self.stars[key] = ctl
                if key in self.favorites:
                    ctl.configure(text='★', fg='#a86a06')
        if peers(key):
            for target, title in peers(key):
                button(row, title, lambda k=target:app.select_tool(k),
                       '#e2ebff' if key == target else 'white', '#184aba' if key == target else '#44536f',
                       ('맑은 고딕',9,'bold' if key == target else 'normal'), padx=9, pady=5).pack(side='left', padx=1)
        else:
            tk.Label(row, text=spec['label'], font=('맑은 고딕',11,'bold'), bg='white', fg=C['ink']).pack(side='left', padx=6)
        def action(title, command):
            btn = button(row, title, command, '#f1f5fa', '#254672', ('맑은 고딕',9), padx=7, pady=5)
            btn.pack(side='left', padx=2)
            return btn
        if key in ('arrange','overlay'):
            ttk.Separator(row, orient='vertical').pack(side='left', fill='y', padx=5)
            self.travel[key] = (action('↶ 실행 취소', lambda:self.travel_to(key, False)),
                                action('↷ 다시 실행', lambda:self.travel_to(key, True)))
            for item in self.travel[key]:
                item.configure(state='disabled')
        if key == 'overlay':
            action('미리보기', lambda:workflow.preview(self))
        for dest, label in {
            'arrange':(('overlay','원본 → 합성'),('inspection','출력 → 검사')),
            'overlay':(('arrange','원본 → 배치'),('inspection','출력 → 검사')),
            'exchanger':(('inspection','교체 → 검사'),)
        }.get(key, ()):
            action(label, lambda d=dest:workflow.transfer(self, key, d))
        content = app.tool_contents[key] = ttk.Frame(page, style='Suite.Tool.TFrame', padding=(3, 4))
        content.pack(fill='both', expand=True)
        ttk.Label(content, text=spec['description'], padding=24).pack(anchor='w')

    def travel_to(self, key, forward):
        ctl = self.suite.controllers.get(key)
        if ctl and not self.suite.busy(key, ctl):
            (ctl.redo_last_action if forward else ctl.undo_last_action)()
            self.update_buttons()

    def home(self):
        self.suite.notebook.select(self.suite.home)

    def _middle(self, e):
        try:
            page = self.suite.notebook.tabs()[self.suite.notebook.index(f'@{e.x},{e.y}')]
            self.hide_tab(next((k for k, p in self.suite.pages.items() if str(p)==page),None))
        except (tk.TclError, IndexError):
            pass

    def hide_tab(self, key):
        if key and key in self.suite.pages:
            if key == self.suite.active_tool():
                self.home()
            self.suite.notebook.hide(self.suite.pages[key])
            if key in self.opened:
                self.opened.remove(key)
            self.suite.status.set('탭을 숨겼습니다. 작업과 입력은 유지됩니다.')
        return 'break'

    def reveal(self, key):
        app = self.suite
        if app.closing:
            return
        if str(app.notebook.tab(app.pages[key], 'state')) == 'hidden':
            app.notebook.add(app.pages[key])
        app.notebook.select(app.pages[key])
        for old, _ in peers(key):
            if old != key:
                app.notebook.hide(app.pages[old])
                if old in self.opened:
                    self.opened.remove(old)
        if key in self.opened:
            self.opened.remove(key)
        self.opened.append(key)
        self.trim_tabs()

    def trim_tabs(self):
        width = self.suite.notebook.winfo_width()
        limit = 4 if width < 900 else 6 if width < 1250 else 8
        while len(self.opened) > limit:
            self.suite.notebook.hide(self.suite.pages[self.opened.pop(0)])

    def _resize(self, event):
        if event.widget is self.root:
            self.set_rail(event.width)

    def toggle_rail(self):
        self.manual_sidebar = not bool(self.rail.winfo_manager())
        self.set_rail(self.root.winfo_width())

    def set_rail(self, width):
        if width < 100:
            return
        show = self.manual_sidebar if self.manual_sidebar is not None else (
            self.suite.active_tool() is None or width >= 1490)
        if show and not self.rail.winfo_manager():
            self.rail.pack(side='left', fill='y', padx=(0,6), before=self.body)
        elif not show and self.rail.winfo_manager():
            self.rail.pack_forget()

    def selected(self, key):
        if key:
            self.last_mode[family(key)] = key
            if key in self.opened:
                self.opened.remove(key)
            self.opened.append(key)
        self.set_rail(self.root.winfo_width())
        for k, btn in self.nav.items():
            active = k == family(key)
            btn.configure(bg='#e6eeff' if active else '#ffffff',
                          fg='#1947b9' if active else '#33465f', font=('맑은 고딕',10,'bold' if active else 'normal'))
        self.update_buttons()

    def profiles(self):
        if self.suite.closing:
            return
        return studio_profiles.show(self)

    def search(self, _=None):
        app = self.suite
        if app.closing:
            return 'break'
        win = tk.Toplevel(self.root)
        win.title('도구 찾기')
        win.geometry('565x440')
        win.transient(self.root)
        text = tk.StringVar(win)
        box = ttk.Entry(win, textvariable=text)
        box.pack(fill='x', padx=16, pady=(16,9))
        matches = tk.Listbox(win, bd=0, highlightthickness=0, exportselection=False, activestyle='none',
                             font=('맑은 고딕',11), bg='white', fg=C['ink'], selectbackground=C['primary'])
        matches.pack(fill='both', expand=True, padx=16, pady=(0,16))
        keys = []
        def update(*_):
            matches.delete(0,'end')
            keys.clear()
            for key, spec in app.specs.items():
                desc = self.title(family(key))+'   ›   '+dict(peers(key))[key] if peers(key) else spec['label']
                if text.get().casefold() in ' '.join([key,desc,spec['label'],spec['description']]).casefold():
                    matches.insert('end', '   '+desc)
                    keys.append(key)
            if keys:
                matches.selection_set(0)
        def select(*_):
            if matches.curselection():
                key = keys[matches.curselection()[0]]
                win.destroy()
                app.select_tool(key)
        text.trace_add('write', update)
        box.bind('<Down>', lambda _:matches.focus_set())
        matches.bind('<Double-1>', select)
        win.bind('<Return>', select)
        win.bind('<Escape>', lambda _:win.destroy())
        update()
        box.focus_set()
        return 'break'

    def mount(self, key, controller):
        def emit(state, text):
            # Bind messages posted off-thread to the run that posted them.
            sender = None if threading.get_ident() == self.suite.ui_thread else threading.current_thread()
            def deliver(tool):
                if self.suite.controllers.get(tool) is not controller:
                    return
                if isinstance(sender, threading.Thread):
                    current = activity(tool, controller).identity
                    if isinstance(current, threading.Thread) and current is not sender:
                        return
                self.job(tool, state, text)
            self._notify(key, deliver)
        controller._task_event = emit
        controller._recent = lambda paths, role='source': self._notify(key, self.remember, paths, role)
        self.recent.observe(key, controller, init=True)
        if key in self.pending:
            self.root.after_idle(lambda:self._deliver(key))

    def _notify(self, key, callback, *args):
        """Tool status must neither enter Tcl from a worker nor interrupt an export."""
        if threading.get_ident() != self.suite.ui_thread:
            self.suite.events.put(('ui', key, lambda: self._notify(key, callback, *args)))
            return
        try:
            callback(key, *args)
        except (tk.TclError, ValueError, OSError, RuntimeError):
            self.suite._write_error(traceback.format_exc())

    def open_with(self, key, action):
        if self.suite.closing:
            return
        self.suite.select_tool(key)
        self.pending[key] = action
        if key in self.suite.controllers:
            self.root.after_idle(lambda:self._deliver(key))

    def _deliver(self, key):
        action = self.pending.pop(key, None)
        app = self.suite
        if action is None or app.closing:
            return
        ctl = app.controllers.get(key)
        if not ctl or key != app.active_tool() or app.busy(key, ctl):
            app.status.set('대상 도구가 준비되지 않아 전달을 취소했습니다. 도구가 열린 후 다시 시도하세요.')
            return
        try:
            action(ctl)
        except (OSError, ValueError, RuntimeError, tk.TclError) as exc:
            app.status.set(f'입력 전달 실패  ·  {exc}')

    def job(self, key, state, detail, quiet=False):
        self.tasks.event(key, state, detail, quiet)

    def remember(self, key, paths, role='source'):
        self.recent.add(key, paths, role)

    def persist(self):
        if self.suite.closing:
            return
        if self.save_timer is not None:
            self.root.after_cancel(self.save_timer)
        self.save_timer = self.root.after(600, self._save)

    def _save(self):
        self.save_timer = None
        if not self.suite.closing:
            try:
                self.suite.settings_store.save()
            except (OSError, TypeError, ValueError) as exc:
                self.suite.status.set(f'작업 환경 저장 실패  ·  {exc}')
                self.suite._write_error(traceback.format_exc())

    def update_buttons(self):
        app = self.suite
        key = app.active_tool()
        app.stop_button.configure(state='normal' if app.can_stop(key) else 'disabled',
                                  text='IR 연결 해제' if key == 'ir_feedback' else '현재 작업 중단')
        if key in self.travel:
            ctl = app.controllers.get(key)
            for btn, stack in zip(self.travel[key], ('undo_stack','redo_stack')):
                ok = ctl and getattr(ctl,stack,[]) and not app.busy(key,ctl)
                btn.configure(state='normal' if ok else 'disabled')

    def tick(self):
        if self.in_tick or self.suite.closing or time.monotonic() < self.next_tick:
            return
        self.in_tick = True
        self.next_tick = time.monotonic()+.22
        try:
            self.tasks.tick()
            for key, controller in tuple(self.suite.controllers.items()):
                self.recent.observe(key,controller)
            self.update_buttons()
        finally:
            self.in_tick = False
