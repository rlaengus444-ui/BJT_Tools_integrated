"""A single run over one layer set. Legacy specialist views remain separately accessible."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk
from studio_checks import STAGES, Plan, inspect, verify_preview
from slice_file_safety import atomic_write, reserve_folders


def csv_text(value):
    s = str(value)
    return "'" + s if s.lstrip().startswith(('=', '+', '-', '@')) else s


def export_report(target, plan, audit):
    """No writes inside either source, including through links."""
    target = Path(target)
    def validate():
        if target.suffix.lower() != '.csv' or target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError('일반 CSV 파일 경로를 지정하세요.')
        for p in (plan.source, plan.other):
            if p and target.resolve().is_relative_to(p.resolve()):
                raise ValueError('검사 대상 폴더 밖에 저장하세요.')

    def write(draft):
        with draft.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['대상 A', csv_text(plan.source), '비교 B', csv_text(plan.other or '')])
            dpi_text = str(plan.dpi) if {'motion', 'boundary'}.intersection(plan.checks) else '미사용'
            w.writerow(['상태', audit.state, '대상 파일 수', len(audit.files), 'DPI X/Y', dpi_text])
            for side, n in audit.excluded.items():
                w.writerow([side, '검사에서 제외된 파일 수', n])
            w.writerow(['범위', plan.first, plan.last, '교체 첫 층', plan.switch])
            w.writerow(['기준 가로·세로', str(plan.expected or ''), '대조 방식', '층 순서' if plan.by_layer else '파일명'])
            w.writerow(['검사', '대상', '상태', '내용', '파일 A', '파일 B'])
            for key in plan.checks:
                w.writerow([STAGES[key], '요약', '실행 결과' if key in audit.results else '미실행',
                            csv_text(audit.results.get(key, ''))])
            for item in audit.issues:
                w.writerow(list(map(csv_text, [STAGES[item.stage], item.subject, item.level,
                                              item.message, item.path or '', item.reference or ''])))
            for report in audit.reports:
                w.writerow(['위치 보고서', csv_text(report)])
    validate()
    with reserve_folders('검사 CSV 저장', write=[target.parent]):
        atomic_write(target, write, before_publish=validate)


class Inspection:
    def __init__(self, root):
        self.root = root
        self.suite = root.suite
        self.worker = None
        self.is_busy = False
        self.events = queue.SimpleQueue()
        self.cancel_event = threading.Event()
        self.plan = self.audit = None
        self.source_var = tk.StringVar(root)
        self._completed_stack = None
        self.source_var.trace_add('write', self._clear_handoff)
        self.other_var = tk.StringVar(root)
        self.report_var = tk.StringVar(root, value=str(Path.home() / 'Documents' / 'BJT_검사보고서'))
        self.by_layer_var = tk.BooleanVar(root, False)
        self.first_var = tk.StringVar(root)
        self.last_var = tk.StringVar(root)
        self.switch_var = tk.StringVar(root)
        self.dpi_x_var = tk.StringVar(root, '400')
        self.dpi_y_var = tk.StringVar(root, '400')
        self.width_var = tk.StringVar(root)
        self.height_var = tk.StringVar(root)
        self.checks = {k: tk.BooleanVar(root, k in ('numbers', 'format')) for k in STAGES}
        self.status_var = tk.StringVar(root, '폴더 바로 아래의 PNG · JPEG · BMP만 검사합니다. 하위 폴더는 제외됩니다.')
        self.progress_var = tk.DoubleVar(root)
        self.controls = []
        card = ttk.Frame(root, padding=(14, 8))
        card.pack(fill='x')
        card.columnconfigure(1, weight=1)
        for i, (name, var) in enumerate((('대상 폴더 A', self.source_var), ('비교 폴더 B', self.other_var),
                                          ('위치 보고서', self.report_var))):
            ttk.Label(card, text=name, width=14).grid(row=i, column=0, sticky='w')
            entry = ttk.Entry(card, textvariable=var)
            entry.grid(row=i, column=1, sticky='ew', pady=2)
            button = ttk.Button(card, text='폴더 선택', command=lambda v=var: self.choose(v))
            button.grid(row=i, column=2, padx=(6, 0))
            self.controls.extend([entry, button])
            if getattr(root.suite.root, '_suite_dnd_available', False) and hasattr(entry, 'drop_target_register'):
                entry.drop_target_register('DND_Files')
                entry.dnd_bind('<<Drop>>', lambda e, v=var: self.drop(e, v))
        line = ttk.Frame(root, padding=(12, 3))
        line.pack(fill='x')
        for key, name in STAGES.items():
            c = ttk.Checkbutton(line, text=name, variable=self.checks[key])
            c.pack(side='left', padx=(0, 14))
            self.controls.append(c)
        self.run_button = ttk.Button(line, text='선택 검사 실행', style='Suite.Primary.TButton', command=self.start)
        self.run_button.pack(side='right')
        self.controls.append(self.run_button)
        self.stop_button = ttk.Button(line, text='중단', state='disabled', command=self.stop)
        self.stop_button.pack(side='right', padx=6)
        grid = ttk.Frame(root, padding=(14, 4))
        grid.pack(fill='x')
        for text, fields in (('시작 · 끝 번호', (self.first_var, self.last_var)),
                             ('교체 첫 층', (self.switch_var,)), ('DPI X · Y', (self.dpi_x_var, self.dpi_y_var)),
                             ('기준 가로 · 세로(px)', (self.width_var, self.height_var))):
            ttk.Label(grid, text=text).pack(side='left', padx=(4, 5))
            for v in fields:
                box = ttk.Entry(grid, width=7, textvariable=v)
                box.pack(side='left', padx=(0, 5))
                self.controls.append(box)
        pairing = ttk.Checkbutton(grid, text='A/B 층 순서로 비교', variable=self.by_layer_var)
        pairing.pack(side='left', padx=4)
        self.controls.append(pairing)
        ttk.Label(root, text='25_1은 25번의 사본으로 표시합니다. 범위를 비우면 최솟값~최댓값을 사용합니다. '
                             '위치 검사는 0 또는 1부터 연속된 전체 파일이 필요하며 첫 파일을 1층으로 셉니다.',
                  foreground='#53677e').pack(anchor='w', padx=16)
        self.summary = ttk.Label(root, text='검사 결과', font=('맑은 고딕', 11, 'bold'), anchor='w')
        self.summary.pack(fill='x', padx=15, pady=(8, 2))
        pane = ttk.Frame(root, padding=(14, 3))
        pane.pack(fill='both', expand=True)
        self.table = ttk.Treeview(pane, columns=('check', 'subject', 'level', 'note'), show='headings', height=6)
        for key, title, width in zip(self.table['columns'], ('검사', '파일 / 층', '상태', '확인 내용'), (135, 195, 90, 450)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=70, stretch=key in ('subject', 'note'))
        for name, color in [('확인', '#975311'), ('오류', '#b22b43'), ('요약', '#285aba')]:
            self.table.tag_configure(name, foreground=color)
        bar = ttk.Scrollbar(pane, command=self.table.yview)
        bar.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=bar.set)
        self.table.pack(fill='both', expand=True)
        self.table.bind('<Double-1>', self.preview)
        self.table.bind('<Return>', self.preview)
        bottom = ttk.Frame(root, padding=(14, 4))
        bottom.pack(fill='x')
        self.save_btn = ttk.Button(bottom, text='CSV 저장', command=self.save, state='disabled')
        self.report_btn = ttk.Button(bottom, text='위치 보고서 보기', command=self.show_reports, state='disabled')
        self.save_btn.pack(side='right')
        self.report_btn.pack(side='right', padx=6)
        ttk.Button(bottom, text='선택 결과 보기', command=self.preview).pack(side='right')
        ttk.Label(bottom, textvariable=self.status_var, anchor='w', width=25).pack(side='left', fill='x', expand=True)
        ttk.Progressbar(root, variable=self.progress_var, maximum=100).pack(fill='x', padx=14, pady=(0, 6))

    def choose(self, var):
        folder = filedialog.askdirectory(parent=self.root, mustexist=True)
        if folder:
            self.use_folder(folder, var)

    def _clear_handoff(self, *_):
        self._completed_stack = None

    def use_folder(self, path, var=None, *, completed=None):
        if self.is_busy:
            return
        var = var or self.source_var
        var.set(str(path))
        if var is self.source_var:
            self._completed_stack = completed
        if var is self.other_var:
            self.checks['compare'].set(True)
        if var is not self.report_var:
            self.suite.studio.remember('inspection', [path], 'compare' if var is self.other_var else 'source')

    def drop(self, event, var):
        items = self.root.tk.splitlist(event.data)
        if self.is_busy or len(items) != 1 or not Path(items[0]).is_dir():
            return 'refuse_drop'
        self.use_folder(items[0], var)
        return 'copy'

    def read_plan(self):
        checks = tuple(k for k, v in self.checks.items() if v.get())
        if not checks or not self.source_var.get().strip():
            raise ValueError('대상 폴더와 검사 항목을 선택하세요.')
        def value(var, default=None, minimum=0):
            s = var.get().strip()
            if not s:
                return default
            if not s.isdecimal() or len(s) > 12 or int(s) < minimum:
                raise ValueError('번호와 해상도에 올바른 정수를 입력하세요.')
            return int(s)
        other = self.other_var.get().strip()
        expected = None
        if 'format' in checks and (self.width_var.get().strip() or self.height_var.get().strip()):
            expected = value(self.width_var, minimum=1), value(self.height_var, minimum=1)
            if None in expected:
                raise ValueError('기준 해상도는 가로·세로를 함께 입력하거나 모두 비우세요.')
        motion = 'boundary' in checks or 'motion' in checks
        dpi = (value(self.dpi_x_var, minimum=1), value(self.dpi_y_var, minimum=1)) if motion else (400, 400)
        if motion and (None in dpi or max(dpi) > 10000 or not self.report_var.get().strip()):
            raise ValueError('위치 검사의 X/Y DPI(1~10000)와 보고서 폴더를 입력하세요.')
        if 'compare' in checks and not other:
            raise ValueError('원본 일치성을 검사하려면 비교 폴더 B도 선택하세요.')
        if 'boundary' in checks and value(self.switch_var, minimum=2) is None:
            raise ValueError('교체 이후 첫 층을 입력하세요.')
        return Plan(Path(self.source_var.get().strip()), checks, Path(other) if other and 'compare' in checks else None,
                    value(self.first_var) if 'numbers' in checks else None,
                    value(self.last_var) if 'numbers' in checks else None,
                    value(self.switch_var) if 'boundary' in checks else None, dpi, expected,
                    Path(self.report_var.get().strip()) if motion else None,
                    by_layer='compare' in checks and self.by_layer_var.get(),
                    completed=self._completed_stack)

    def start(self):
        if self.is_busy:
            return
        try:
            plan = self.read_plan()
        except ValueError as exc:
            messagebox.showwarning('검사 설정', str(exc), parent=self.root)
            return
        self.cancel_event.clear()
        self.progress_var.set(0)
        self.status_var.set('대상 파일을 확인하고 있습니다.')
        self._progress = None
        def update(value, text):
            self._progress = (value, text)
        def work():
            try:
                audit = inspect(plan, align=lambda: self.suite.loader.load('alignment'),
                                event=self.cancel_event, progress=update)
                self.events.put((audit, None))
            except Exception as exc:
                self.events.put((None, str(exc) or type(exc).__name__))
        self.worker = threading.Thread(target=work, name='BJT-layer-inspection', daemon=True)
        try:
            self.worker.start()
        except (RuntimeError, OSError) as exc:
            self.status_var.set(f'검사 시작 실패 · {exc}')
            return
        self.plan, self.audit = plan, None
        self.table.delete(*self.table.get_children())
        self.summary.configure(text='검사 중  ·  ' + str(plan.source))
        self._lock(True)
        self.suite.studio.job('inspection', '시작', '통합검사')
        self.root.after(70, self.poll)

    def _lock(self, busy):
        self.is_busy = busy
        for widget in self.controls:
            widget.state(['disabled' if busy else '!disabled'])
        self.stop_button.state(['!disabled' if busy else 'disabled'])
        self.save_btn.state(['!disabled' if self.audit else 'disabled'])
        self.report_btn.state(['!disabled' if self.audit and self.audit.reports else 'disabled'])

    def stop(self):
        self.cancel_event.set()
        self.stop_button.state(['disabled'])

    def poll(self):
        if self._progress:
            value, text = self._progress
            self.status_var.set(text)
            self.progress_var.set(value)
        try:
            self.audit, error = self.events.get_nowait()
        except queue.Empty:
            self.root.after(70, self.poll)
            return
        self._lock(False)
        if error:
            self.summary.configure(text='검사 실패')
            self.status_var.set(error)
            self.suite.studio.job('inspection', '오류', error)
            return
        audit = self.audit
        for key in self.plan.checks:
            self.table.insert('', 'end', values=(STAGES[key], '', '요약', audit.results.get(key, '미실행')), tags=('요약',))
        for i, f in enumerate(audit.issues[:3000]):
            self.table.insert('', 'end', iid='f'+str(i), values=(STAGES[f.stage], f.subject, f.level, f.message),
                              tags=(f.level,))
        state = audit.state
        note = f'{state}   ·   {len(audit.files):,}장   ·   확인 항목 {len(audit.issues):,}건'
        if audit.excluded:
            note += '   ·   제외 ' + ', '.join(f'{side} {n}개' for side, n in audit.excluded.items())
        self.summary.configure(text=note + '    ' + self.plan.source.name)
        self.status_var.set('앞 3,000건 표시 · 전체 결과는 CSV로 저장' if len(audit.issues)>3000
                            else '검사 시점의 결과입니다. 입력 변경 시 다시 검사하세요.')
        if not audit.cancelled:
            self.progress_var.set(100)
        if audit.files:
            self.suite.studio.remember('inspection', [self.plan.source])
        self.suite.studio.job('inspection', '완료' if state == '검사 완료' else state, note)

    def preview(self, event=None):
        selected = self.table.selection()
        if not self.audit or not selected or not selected[0].startswith('f'):
            return
        item = self.audit.issues[int(selected[0][1:])]
        top = tk.Toplevel(self.root)
        top.title('검사 상세 · ' + item.subject)
        ttk.Label(top, text=item.message, wraplength=760, padding=12).pack(fill='x')
        paths = [p for p in (item.path, item.reference) if p]
        if len(paths) == 1 and item.path and item.stage != 'compare':
            i = self.audit.files.index(item.path)
            paths = self.audit.files[max(0, i-1):i+2]
        if not paths:
            return
        from layer_pixels import open_layer
        try:
            roots = {p.parent for side in self.audit.inputs.values() for p in side}
            with reserve_folders('검사 미리보기', read=roots):
                verify_preview(self.audit, paths)
                pictures = []
                for p in paths:
                    with open_layer(p) as image:
                        side = max(1, min(410, (top.winfo_screenwidth() - 120)//len(paths)))
                        image.thumbnail((side, side))
                        pictures.append(image.copy())
                verify_preview(self.audit, paths)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
            ttk.Label(top, text=str(exc), wraplength=640, padding=14).pack()
            return
        for p, image in zip(paths, pictures):
            panel = ttk.Frame(top, padding=8)
            panel.pack(side='left', fill='both', expand=True)
            ttk.Label(panel, text=p.name, wraplength=260).pack()
            panel.preview = ImageTk.PhotoImage(image, master=top)
            ttk.Label(panel, image=panel.preview).pack()
            ttk.Label(panel, text=str(p.parent), wraplength=260).pack()

    def show_reports(self):
        if self.audit:
            for path in self.audit.reports:
                if path.is_file() and path.name == 'report.html':
                    os.startfile(path)

    def save(self):
        if not self.audit:
            return
        filename = filedialog.asksaveasfilename(parent=self.root, defaultextension='.csv',
                                               filetypes=[('CSV', '*.csv')], initialfile='BJT_통합검사.csv')
        if filename:
            try:
                export_report(filename, self.plan, self.audit)
                self.status_var.set(f'저장 완료 · {filename}')
            except (RuntimeError, ValueError, OSError) as exc:
                messagebox.showerror('결과 저장 오류', str(exc), parent=self.root)
