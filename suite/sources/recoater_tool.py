"""Native interactive side-section simulator for the BJT recoater."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
import time
import tkinter as tk
from tkinter import ttk

from recoater_aor import AorParameters
from recoater_physics import Physics
from recoater_controls import AorPanel, RECIPE_SCHEMA, quantity, read_conditions
from recoater_charts import (
    DISTRIBUTIONS, draw_distribution, bind_chart_hover, discharge_readings, draw_comparison_chart, draw_discharge_chart, prepare_comparison,
)
from recoater_model import Parameters, build_curve, make_model
from recoater_views import (
    STAGE_BG, SPREAD, STAGE_AOR, STAGE_COMPACT, STAGE_SPREAD, STAGE_FORMED, STAGE_PASSED, STAGE_FEED,
    chart_x_bounds, draw_height_chart,
    draw_section, empty, format_number,
)
from suite_theme import COLORS, FONTS, ThemeManager

POWDER_FIELDS = (
    ('layer', '컴팩팅 간극 (mm)'), ('loose_density', '겉보기 밀도 (g/cm³)'),
    ('angle', '안식각 (°)'), ('bed_length', '베드 길이 (mm)'),
)
ROLLERS = (
    ('compact_diameter', '컴팩팅 지름 (mm)'), ('spread_diameter', '스프래딩 지름 (mm)'),
    ('spacing', '축 간 거리 (mm)'), ('clearance', '스프래딩 간극 (mm)'),
)
SPREAD_FIELDS = {'spread_diameter', 'spacing', 'clearance', 'spread_rpm'}
DERIVED = (
    ('feed', '주기 평균 공급 두께'), ('base', '통과층 평균 두께'), ('deposit', '현재 형성층 두께'),
    ('sweep', '스프래딩 주행거리'), ('diverted', '더미 접촉 후 유출 단면적'),
)
ROLLER_SPEEDS = (('compact_rpm', '컴팩팅 RPM'), ('spread_rpm', '스프래딩 RPM'))
PHYSICAL_FIELDS = (
    ('efficiency_pct', '피더 기준 효율 (%)'), ('rpm_power', '회전수 지수'),
    ('gap_power', '토출 간극 지수'), ('density_limit', '한계밀도 (g/cm³)'),
    ('half_pressure', '반포화 압력 (kPa)'), ('mobility', '유동계수 (mm²/s/kPa)'),
    ('rebound_pct', '밀도 회복률 (%)'), ('friction', '미끄럼 계수'),
    ('exchange_length', '교환 길이 (mm)'),
)
DIRECTIONS = {'rear_to_front': '뒤 → 앞', 'front_to_rear': '앞 → 뒤'}
FLOW_VIEWS = {'time': '시간별 유량', 'distance': '거리별 피딩층 두께'}
COMPARISONS = {'flow': '순간 토출 유량', 'feed': '피딩 직후 두께', 'spread': '스프래딩 앞 높이',
               'compact': '컴팩팅 앞 높이', 'formed': '컴팩팅 후 두께'}
COMPARE_VIEWS = {'percent': '편차율 (%)', 'difference': '실단위 편차', 'overlay': '두 곡선 겹쳐 보기'}


def _compute_model(parameters, direction):
    model = make_model(parameters, feed_direction=direction)
    return model, build_curve(model)


def _input_numbers(fields):
    values = {}
    for key, var in fields.items():
        try:
            values[key] = float(var.get())
        except ValueError:
            values[key] = math.nan
    return values



def _retire(controller, task):
    # A running Future cannot be cancelled. Discard its output, not its lifetime.
    retired = {old for old in getattr(controller, '_retired', ()) if not old.done()}
    if task is not None and not task.cancel() and not task.done():
        retired.add(task)
    controller._retired = retired


class RecoaterApp:
    def __init__(self, root):
        self.root = root
        self.fields = {key: tk.StringVar(root) for key, _ in (*POWDER_FIELDS, *ROLLERS)}
        self.spread_on = tk.BooleanVar(root, value=True)
        self.speed = tk.StringVar(root, value='16')
        self.direction = tk.StringVar(root, value='rear_to_front')
        self.flow_view = tk.StringVar(root, value='time')
        self.compare_metric = tk.StringVar(root, value='flow')
        self.compare_view = tk.StringVar(root, value='percent')
        self._chart_mode = 'profile'
        self.coefficients_open = tk.BooleanVar(root, value=False)
        self.migration = tk.StringVar(root)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='recoater')
        self._model_future = self._comparison_future = None
        self._comparison_key = None
        self._comparisons = {}
        self._reset_on_build = True
        self._poll = None
        self.camera = tk.StringVar(root, value='follow')
        self.distance_text = tk.StringVar(root, value='0')
        self._display_distance = '0'
        self.position = tk.DoubleVar(root)
        self.readout = tk.StringVar(root, value='—')
        self.status = tk.StringVar(root)
        self.metrics = [[tk.StringVar(root, value='—') for _ in range(3)] for _ in range(2)]
        self.derived = {key: tk.StringVar(root, value='—') for key, _ in DERIVED}
        self.model = None
        self.curve = ()
        self.distance = 0.
        self.problem = ''
        self.is_playing = False
        self._anim = self._edit = self._draw = None
        self._last_time = 0.
        self._loading = self._closed = False
        self._entries = {}
        self.physics_fields = {k: tk.StringVar(root, value=f'{v:g}') for k, v in asdict(Physics()).items()}
        self.distribution = tk.StringVar(root, value='density')
        self.prediction = tk.StringVar(root)
        self.profile_summary = tk.StringVar(root)
        self._styles()
        self._build()
        for var in (*self.fields.values(), *self.aor_panel.fields.values(), *self.physics_fields.values(), self.spread_on):
            var.trace_add('write', self._schedule_rebuild)
        self.speed.trace_add('write', self._speed_changed)
        self.direction.trace_add('write', self._direction_changed)
        for var in (self.flow_view, self.compare_metric, self.compare_view, self.distribution):
            var.trace_add('write', self._view_changed)
        root.bind('<Unmap>', self._hidden, add='+')
        root.bind('<Destroy>', self._destroyed, add='+')
        root.protocol('WM_DELETE_WINDOW', self.close)
        self._reset_example()

    def _styles(self):
        style = ttk.Style(self.root)
        style.configure('Recoater.Card.TFrame', background=COLORS['surface'],
                        bordercolor=COLORS['border'], borderwidth=1, relief='solid')
        style.configure('Recoater.Value.TLabel', background=COLORS['surface'],
                        foreground=COLORS['ink'], font=('Consolas', 10, 'bold'))
        style.configure('Recoater.Card.TCheckbutton', background=COLORS['surface'])
        style.configure('Recoater.View.TButton', background=COLORS['surface'], foreground=COLORS['muted'],
                        padding=(9, 3), borderwidth=0, font=FONTS['body'])
        style.configure('Recoater.ViewOn.TButton', background='#dfebf8', foreground='#20486c',
                        padding=(9, 3), borderwidth=0, font=FONTS['bold'])
        for name in ('Recoater.View.TButton', 'Recoater.ViewOn.TButton'):
            style.map(name, background=[('active', '#d9e8f8')])
        style.configure('Recoater.Graph.TNotebook', background=COLORS['surface'], borderwidth=0)
        style.configure('Recoater.Graph.TNotebook.Tab', padding=(11, 3), font=FONTS['body'])
        style.map('Recoater.Graph.TNotebook.Tab', background=[('selected', '#253e58'), ('active', '#e4edf8')],
                  foreground=[('selected', '#ffffff'), ('disabled', COLORS['disabled_ink'])])
        style.configure('Recoater.Progress.TLabel', background=COLORS['surface'],
                        foreground='#17395d', font=('Consolas', 12, 'bold'))

        style.configure('Recoater.Compact.TLabel', background=COLORS['surface'],
                        foreground='#855508', font=FONTS['bold'])
        style.configure('Recoater.Spread.TLabel', background=COLORS['surface'],
                        foreground=SPREAD, font=FONTS['bold'])

    @staticmethod
    def _card(parent, padding):
        return ttk.Frame(parent, style='Recoater.Card.TFrame', padding=padding)

    @staticmethod
    def _label(parent, text='', *, value=None, style='Suite.CardText.TLabel', **options):
        return ttk.Label(parent, text=text, textvariable=value, style=style, **options)

    def _build(self):
        body = ttk.Frame(self.root, style='Suite.Tool.TFrame', padding=(4, 6))
        body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=1, minsize=420)
        body.columnconfigure(1, minsize=310)
        body.rowconfigure(0, weight=1)

        work = ttk.Frame(body, style='Suite.Tool.TFrame')
        work.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        work.columnconfigure(0, weight=1)
        work.rowconfigure(0, weight=3, minsize=185)
        work.rowconfigure(2, weight=2, minsize=125)

        scene_card = self._card(work, (11, 9))
        scene_card.grid(row=0, column=0, sticky='nsew', pady=(0, 8))
        heading = ttk.Frame(scene_card, style='Suite.Surface.TFrame')
        heading.pack(fill='x', pady=(0, 7))
        self._label(heading, '리코터 단면', style='Suite.CardTitle.TLabel').pack(side='left')
        self._label(heading, '예측값 · 계수 확인 필요').pack(side='left', padx=(9, 0))
        self.view_buttons = {}
        for key, caption in (('full', '베드 전체'), ('follow', '롤러 확대')):
            button = ttk.Button(heading, text=caption, command=lambda mode=key: self._set_camera(mode))
            button.pack(side='right', padx=(5, 0))
            self.view_buttons[key] = button
        legend = ttk.Frame(scene_card, style='Suite.Surface.TFrame')
        legend.pack(side='bottom', fill='x', pady=(6, 0))
        self.spread_keys = []
        for column, (color, label, spread_only) in enumerate((
            (STAGE_AOR, 'AOR 토출', False), (STAGE_FEED, '피딩층', False),
            (STAGE_SPREAD, '스프래딩 앞', True), (STAGE_COMPACT, '컴팩팅 앞', False),
            (STAGE_PASSED, '통과층', True), (STAGE_FORMED, '형성층', False),
        )):
            item = ttk.Frame(legend, style='Suite.Surface.TFrame')
            item.grid(row=0, column=column, padx=(0, 11))
            tk.Canvas(item, width=9, height=9, highlightthickness=0, background=color).pack(
                side='left', padx=(0, 4))
            self._label(item, label).pack(side='left')
            if spread_only:
                self.spread_keys.append(item)
        self.scene = tk.Canvas(scene_card, width=1, height=1, background=STAGE_BG, highlightthickness=0)
        self.scene.pack(fill='both', expand=True)

        transport = self._card(work, (10, 6))
        transport.grid(row=1, column=0, sticky='ew', pady=(0, 8))
        self._build_transport(transport)

        plot_card = self._card(work, (8, 4))
        plot_card.grid(row=2, column=0, sticky='nsew')
        self.plots = ttk.Notebook(plot_card, style='Recoater.Graph.TNotebook')
        self.plots.pack(fill='both', expand=True)
        self.plot_pages, self.canvases = {}, {}
        for key, caption in (('profile', '위치별 예측'), ('flow', '토출 파형'),
                             ('height', '더미 높이'), ('compare', '연속피딩 대비')):
            page = ttk.Frame(self.plots, style='Suite.Surface.TFrame', padding=(4, 0))
            self.plots.add(page, text=caption)
            self.plot_pages[key] = page
            toolbar = ttk.Frame(page, style='Suite.Surface.TFrame')
            toolbar.pack(fill='x')
            if key == 'flow':
                self._choice(toolbar, self.flow_view, FLOW_VIEWS, 13).pack(side='left')
                self.flow_summary = tk.StringVar(self.root)
                self._label(toolbar, value=self.flow_summary).pack(side='right')
            elif key == 'profile':
                self.profile_selector = self._choice(toolbar, self.distribution, DISTRIBUTIONS, 13)
                self.profile_selector.pack(side='left')
                self._label(toolbar, value=self.profile_summary).pack(side='right')
            elif key == 'compare':
                self.compare_selector = self._choice(toolbar, self.compare_metric, COMPARISONS, 13)
                self.compare_selector.pack(side='left')
                self._choice(toolbar, self.compare_view, COMPARE_VIEWS, 14).pack(side='left', padx=(4, 0))
                self.compare_summary = tk.StringVar(self.root)
                self.compare_current = tk.StringVar(self.root)
                self._label(page, value=self.compare_current).pack(side='bottom', fill='x')
                self._label(toolbar, value=self.compare_summary).pack(side='right')
            else:
                self._label(toolbar, '컴팩팅 ●   스프래딩 ◆    ·    눌러서 위치 이동').pack(anchor='w')
            canvas = tk.Canvas(page, width=1, height=1, background=COLORS['surface'],
                               highlightthickness=0, cursor='crosshair')
            canvas.pack(fill='both', expand=True)
            self.canvases[key] = canvas
            bind_chart_hover(canvas)
            canvas.bind('<Configure>', self._schedule_paint, add='+')
        self.canvases['profile'].bind('<Button-1>', self._profile_seek, add='+')
        self.chart = self.canvases['height']
        self.chart.bind('<Button-1>', self._chart_seek, add='+')
        self.plots.bind('<<NotebookTabChanged>>', self._plot_selected)
        self.scene.bind('<Configure>', self._schedule_paint)

        panel = self._card(body, (10, 9))
        panel.grid(row=0, column=1, sticky='nsew')
        self._build_sidebar(panel)

    @staticmethod
    def _choice(parent, variable, labels, width):
        display = tk.StringVar(parent, value=labels[variable.get()])
        combo = ttk.Combobox(parent, values=tuple(labels.values()), textvariable=display,
                             state='readonly', width=width)
        keys = {label: key for key, label in labels.items()}
        combo.bind('<<ComboboxSelected>>', lambda _event: variable.set(keys[display.get()]))
        variable.trace_add('write', lambda *_: display.set(labels.get(variable.get(), '')))
        return combo

    def _plot_selected(self, _event=None):
        selected = self.plots.select()
        for key, page in self.plot_pages.items():
            if str(page) == selected:
                self._chart_mode = key
                break
        self._schedule_paint()

    def _view_changed(self, *_):
        if not self._loading:
            self._schedule_paint()

    def _direction_changed(self, *_):
        if self._loading:
            return
        self._reset_on_build = True
        self._schedule_rebuild()

    def _build_transport(self, panel):
        commands = ttk.Frame(panel, style='Suite.Surface.TFrame')
        commands.pack(fill='x')
        self.play_button = ttk.Button(commands, text='재생', width=9, style='Suite.Primary.TButton',
                                      command=self.toggle_play)
        self.play_button.pack(side='left')
        self.rewind_button = ttk.Button(commands, text='처음으로', command=lambda: self.seek(0.))
        self.rewind_button.pack(side='left', padx=5)
        self.contact_button = ttk.Button(commands, text='더미 접촉', command=self._jump_contact)
        self.contact_button.pack(side='left')
        self._label(commands, 'mm/s').pack(side='right')
        self.speed_entry = ttk.Entry(commands, textvariable=self.speed, width=6, justify='right')
        self.speed_entry.pack(side='right', padx=5)
        self._label(commands, '재생 속도').pack(side='right')

        seek_row = ttk.Frame(panel, style='Suite.Surface.TFrame')
        seek_row.pack(fill='x', pady=(5, 3))
        self._label(seek_row, value=self.readout, style='Recoater.Progress.TLabel', width=17).pack(side='left')
        self.distance_entry = ttk.Entry(seek_row, textvariable=self.distance_text, width=8, justify='right')
        self.distance_entry.pack(side='right', padx=(6, 0))
        self.distance_entry.bind('<Return>', self._commit_distance)
        self.distance_entry.bind('<FocusOut>', self._commit_distance)
        self.distance_entry.bind('<FocusIn>', lambda _event: self.pause())
        self.timeline = ttk.Scale(seek_row, from_=0., to=1., orient='horizontal', variable=self.position,
                                  command=self._slide)
        self.timeline.pack(side='left', fill='x', expand=True)
        self.status_label = self._label(panel, value=self.status, style='Suite.CardText.TLabel',
                                        wraplength=510, justify='left')
        self.status_label.pack(fill='x', anchor='w')

    def _build_sidebar(self, panel):
        title_row = ttk.Frame(panel, style='Suite.Surface.TFrame')
        title_row.pack(fill='x', pady=(0, 8))
        self._label(title_row, '공정 조건', style='Suite.CardTitle.TLabel').pack(side='left')
        self.reset_button = ttk.Button(title_row, text='예시값 복원', command=self._reset_example)
        self.reset_button.pack(side='right')
        recipe = ttk.Frame(panel, style='Suite.Surface.TFrame')
        recipe.pack(fill='x', pady=(0, 2))
        self._label(recipe, '피딩 방향').pack(side='left', padx=(0, 12))
        self._choice(recipe, self.direction, DIRECTIONS, 12).pack(side='left', fill='x', expand=True)
        self.sequence = tk.StringVar(self.root)
        self._label(panel, value=self.sequence, wraplength=280, justify='left').pack(fill='x', pady=(1, 6))
        ttk.Separator(panel).pack(fill='x', pady=(0, 4))
        summaries = ttk.Frame(panel, style='Suite.Surface.TFrame')
        summaries.pack(fill='x', pady=(0, 6))
        for column, caption in enumerate(('더미 위치', '높이 mm', '상승고 mm', '면적 mm²')):
            self._label(summaries, caption).grid(row=0, column=column, sticky='w' if column == 0 else 'e')
            summaries.columnconfigure(column, weight=1)
        self.spread_metrics = []
        for i, label in enumerate(('컴팩팅 앞', '스프래딩 앞')):
            style = 'Recoater.Spread.TLabel' if i else 'Recoater.Compact.TLabel'
            widgets = [self._label(summaries, label, style=style)]
            widgets.extend(self._label(summaries, value=var, style='Recoater.Value.TLabel')
                           for var in self.metrics[i])
            for column, widget in enumerate(widgets):
                widget.grid(row=i+1, column=column, sticky='w' if column == 0 else 'e', pady=3)
            if i:
                self.spread_metrics = widgets

        ttk.Separator(panel).pack(fill='x', pady=(0, 6))
        self.sidebar = tk.Canvas(panel, width=275, height=1, background=COLORS['surface'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(panel, command=self.sidebar.yview)
        self.sidebar.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.sidebar.pack(side='left', fill='both', expand=True)
        settings = ttk.Frame(self.sidebar, style='Suite.Surface.TFrame', padding=(0, 0, 5, 0))
        window = self.sidebar.create_window(0, 0, window=settings, anchor='nw')
        self.sidebar.bind('<Configure>', lambda event: self.sidebar.itemconfigure(window, width=event.width))
        settings.bind('<Configure>', lambda _event: self.sidebar.configure(scrollregion=self.sidebar.bbox(window)))

        self.notice_label = self._label(settings, value=self.migration, wraplength=253, justify='left')
        self.aor_panel = AorPanel(self, settings)
        self.aor_panel.frame.pack(fill='x')

        self._label(settings, '분말과 베드', style='Suite.CardTitle.TLabel').pack(anchor='w')
        self._field_grid(settings, POWDER_FIELDS)
        self._label(settings, '작업 롤러', style='Suite.CardTitle.TLabel').pack(anchor='w', pady=(6, 0))
        ttk.Checkbutton(settings, text='스프래딩롤러 사용', variable=self.spread_on,
                        style='Recoater.Card.TCheckbutton').pack(anchor='w', pady=(3, 0))
        self._field_grid(settings, ROLLERS)
        self._field_grid(settings, ROLLER_SPEEDS, self.physics_fields)
        self._label(settings, '+ 정회전 / − 역회전 / 0 고정').pack(anchor='w')
        ttk.Checkbutton(settings, text='분말 물성과 유량 보정계수', variable=self.coefficients_open,
                        command=self._show_coefficients, style='Recoater.Card.TCheckbutton').pack(anchor='w', pady=(6, 0))
        self.coefficients = ttk.Frame(settings, style='Suite.Surface.TFrame')
        self._label(self.coefficients, '피더 기준은 60 RPM · 간극 2 mm입니다. 기본 계수는 예시값입니다.',
                    wraplength=253, justify='left').pack(anchor='w', pady=(2, 4))
        self._field_grid(self.coefficients, PHYSICAL_FIELDS, self.physics_fields)
        self.result_separator = ttk.Separator(settings)
        self.result_separator.pack(fill='x', pady=7)
        self._label(settings, '베드 예측 결과', style='Suite.CardTitle.TLabel').pack(anchor='w')
        self._label(settings, value=self.prediction, wraplength=260, justify='left').pack(anchor='w', pady=(3, 4))
        self.load_button = ttk.Button(settings, text='컴팩팅 가압 시작점으로 이동', command=self._jump_pressure)
        self.load_button.pack(anchor='w', pady=(0, 4))
        self.aor_panel.build_results(settings)
        ttk.Separator(settings).pack(fill='x', pady=7)
        self._label(settings, '두께와 단면적', style='Suite.CardTitle.TLabel').pack(anchor='w')
        self._derived_rows = {}
        for key, label in DERIVED:
            row = ttk.Frame(settings, style='Suite.Surface.TFrame')
            row.pack(fill='x', pady=2)
            self._label(row, label, wraplength=166, justify='left').pack(side='left')
            self._label(row, value=self.derived[key], style='Recoater.Value.TLabel').pack(side='right')
            self._derived_rows[key] = row
        self._bind_scroll(self.sidebar)

    def _field_grid(self, parent, fields, variables=None):
        variables = self.fields if variables is None else variables
        grid = ttk.Frame(parent, style='Suite.Surface.TFrame')
        grid.pack(fill='x', pady=(2, 0))
        for column in range(2):
            grid.columnconfigure(column, weight=1, uniform='condition')
        for i, (key, label) in enumerate(fields):
            cell = ttk.Frame(grid, style='Suite.Surface.TFrame')
            cell.grid(row=i//2, column=i%2, sticky='ew', padx=(0, 5) if i%2 == 0 else 0, pady=(0, 5))
            self._label(cell, label, wraplength=125, justify='left').pack(anchor='w')
            entry = ttk.Entry(cell, textvariable=variables[key], width=10, justify='right')
            entry.pack(fill='x')
            entry.bind('<FocusIn>', self._reveal_field)
            self._entries[key] = entry

    def _bind_scroll(self, widget):
        widget.bind('<MouseWheel>', self._scroll, add='+')
        widget.bind('<Button-4>', self._scroll, add='+')
        widget.bind('<Button-5>', self._scroll, add='+')
        for child in widget.winfo_children():
            self._bind_scroll(child)

    def _scroll(self, event):
        if event.num in (4, 5):
            steps = -1 if event.num == 4 else 1
        else:
            if not event.delta:
                return
            steps = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        self.sidebar.yview_scroll(steps, 'units')
        return 'break'

    def _reveal_field(self, event):
        area = self.sidebar.bbox('all')
        if not area or area[3] <= 0:
            return
        top = event.widget.winfo_rooty() - self.sidebar.winfo_rooty()
        if top < 0:
            self.sidebar.yview_moveto((self.sidebar.canvasy(0) + top - 8) / area[3])
        elif top + event.widget.winfo_height() > self.sidebar.winfo_height():
            self.sidebar.yview_moveto(
                (self.sidebar.canvasy(0) + top + event.widget.winfo_height()
                 - self.sidebar.winfo_height() + 8) / area[3])

    def _cancel(self, attribute):
        token = getattr(self, attribute)
        if token is not None:
            try:
                self.root.after_cancel(token)
            except tk.TclError:
                pass
            setattr(self, attribute, None)

    def _halt(self):
        self.is_playing = False
        self._cancel('_anim')

    def pause(self):
        if self.is_playing:
            self._halt()
            if not self._closed:
                self._paint()

    def _hidden(self, event):
        if event.widget is self.root:
            self.pause()

    def _destroyed(self, event):
        if event.widget is self.root:
            self._closed = True
            self._halt()
            self._cancel('_poll')
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._cancel('_edit')
            self._cancel('_draw')

    def close(self):
        self._closed = True
        self._halt()
        self.root.destroy()

    def _speed_value(self):
        try:
            speed = float(self.speed.get())
        except ValueError:
            return None
        return speed if math.isfinite(speed) and speed > 0 else None

    def _speed_changed(self, *_):
        if self._loading:
            return
        if self._speed_value() is None:
            self._halt()
        self._last_time = time.monotonic()
        self._schedule_paint()

    def _show_coefficients(self):
        if self.coefficients_open.get():
            self.coefficients.pack(fill='x', before=self.result_separator)
        else:
            self.coefficients.pack_forget()

    def _reset_example(self):
        self.restore_input_state({'recoater_schema': RECIPE_SCHEMA})

    def _schedule_rebuild(self, *_):
        if self._loading or self._closed:
            return
        self._halt()
        self.play_button.state(['disabled'])
        # An earlier background result must not overwrite an in-progress edit.
        for task in (self._model_future, self._comparison_future):
            _retire(self, task)
        self._model_future = self._comparison_future = None
        self._cancel('_edit')
        self._edit = self.root.after(110, self._rebuild)

    def _rebuild(self):
        self._halt()
        self._cancel('_edit')
        self.problem = ''
        spread = self.spread_on.get()
        for name in SPREAD_FIELDS:
            self._entries[name].state(['!disabled'] if spread else ['disabled'])
        for widget in (*self.spread_metrics, *self.spread_keys):
            if spread:
                widget.grid()
            else:
                widget.grid_remove()
        for key in ('sweep', 'diverted'):
            row = self._derived_rows[key]
            if spread:
                row.pack(fill='x', pady=2)
            else:
                row.pack_forget()
        if not spread and self.distribution.get() == 'spread_pressure':
            self.distribution.set('pressure')
        self.profile_selector.configure(values=tuple(v for k, v in DISTRIBUTIONS.items()
                                                     if spread or k != 'spread_pressure'))
        self.sequence.set('피딩 후 앞 → 뒤로 복귀하며 스프래딩·컴팩팅' if
                          self.direction.get() == 'rear_to_front' else '같은 주행에서 피딩 → 스프래딩 → 컴팩팅')
        if not spread:
            self.sequence.set(self.sequence.get().replace('스프래딩·', '').replace('스프래딩 → ', ''))
            if self.compare_metric.get() == 'spread':
                self.compare_metric.set('compact')
        self.compare_selector.configure(values=tuple(v for k, v in COMPARISONS.items() if spread or k != 'spread'))
        for task in (self._comparison_future, self._model_future):
            _retire(self, task)
        self._comparisons.clear()
        self._comparison_future = self._comparison_key = None
        self.model = None
        self.curve = ()
        self.aor_panel.show_results(None)
        self.problem = '공정 조건 계산 중…'
        parameters = Parameters(**_input_numbers(self.fields), spread_on=spread,
                                physics=Physics(**_input_numbers(self.physics_fields)),
                                aor=AorParameters(**_input_numbers(self.aor_panel.fields)))
        self._model_future = self._executor.submit(_compute_model, parameters, self.direction.get())
        self._arm_poll()
        self._paint(reset_entry=True)

    def _arm_poll(self):
        if self._poll is None and not self._closed:
            self._poll = self.root.after(25, self._collect_calculations)

    def _collect_calculations(self):
        self._poll = None
        if self._closed:
            return
        ready = False
        if self._model_future is not None and self._model_future.done():
            task, self._model_future = self._model_future, None
            try:
                self.model, self.curve = task.result()
                self.distance = 0. if self._reset_on_build else min(self.distance, self.model.travel_end)
                self._reset_on_build = False
                self.problem = ''
            except (ValueError, ArithmeticError) as exc:
                self.problem = str(exc) if isinstance(exc, ValueError) else '입력값의 단위와 크기를 확인하세요.'
            if self.model:
                self.aor_panel.show_results(self.model.aor)
                h = self.model.history
                angles = f'컴팩팅 {h.compact.angle:.2f}°'
                if h.spread:
                    angles += f' · 스프래딩 {h.spread.angle:.2f}°'
                start = h.first_pressure()
                self.load_button.state(['disabled'] if start is None else ['!disabled'])
                first = '가압 없음' if start is None else f'첫 가압 x = {self.model.return_world(start):.4g} mm'
                ratio = h.ledger[-1].raw / self.model.parameters.bed_length / self.model.parameters.layer
                self.prediction.set(f'컴팩팅 {first}\n베드 공급 / 간극 {ratio:.4g}배\n'
                                    f'평균 베드밀도 {quantity(h.average_density, "g/cm³")}\n'
                                    f'평균 형성 두께 {1000*self.model.deposit:.3g} µm\n동적 안식각  {angles}')
            ready = True
        if self._comparison_future is not None and self._comparison_future.done():
            task, self._comparison_future = self._comparison_future, None
            try:
                self._comparisons[self._comparison_key] = task.result()
            except (ValueError, ArithmeticError) as exc:
                self._comparisons[self._comparison_key] = str(exc) or '비교 곡선을 계산할 수 없습니다.'
            ready = True
        if ready:
            self._paint(reset_entry=True)
        _retire(self, None)
        if self._model_future is not None or self._comparison_future is not None or self._retired:
            self._arm_poll()

    def _set_camera(self, value):
        self.camera.set(value)
        self._paint()

    def _slide(self, fraction):
        if self.model is not None:
            self.seek(float(fraction) * self.model.travel_end)

    def _commit_distance(self, _event):
        if self.model is not None:
            text = self.distance_text.get()
            if text == self._display_distance:
                return
            try:
                requested = float(text)
            except ValueError:
                requested = self.distance
            self.seek(requested if math.isfinite(requested) else self.distance)

    def _jump_contact(self):
        if self.model is not None:
            self.seek(self.model.contact_x)

    def _jump_pressure(self):
        if self.model:
            start = self.model.history.first_pressure()
            if start is not None:
                self.seek(math.nextafter(self.model.compact_start + start, math.inf))

    def _profile_seek(self, event):
        if self.model is None:
            return
        plot = getattr(self.canvases['profile'], '_recoater_hover_plot', None)
        if plot is None or not plot.bounds.contains(event.x, event.y):
            return
        start = self.model.spread_start if self.distribution.get() == 'spread_pressure' else self.model.compact_start
        if start is not None:
            self.seek(start + self.model.return_distance(plot.bounds.x_at(event.x)))

    def _chart_seek(self, event):
        if self.model is not None:
            left, right = chart_x_bounds(self.chart.winfo_width())
            if left <= event.x <= right:
                self.seek((event.x-left)/(right-left) * self.model.travel_end)

    def seek(self, distance):
        if self.model is None or self._edit is not None:
            return
        self._halt()
        self.distance = min(self.model.travel_end, max(0., distance))
        self._paint(reset_entry=True)

    def toggle_play(self):
        if self.is_playing:
            self.pause()
            return
        if self.model is None or self._edit is not None or self._speed_value() is None:
            return
        if self.distance >= self.model.travel_end:
            self.distance = 0.
        self.is_playing = True
        self._last_time = time.monotonic()
        self._paint()
        self._anim = self.root.after(33, self._tick)

    def _tick(self):
        self._anim = None
        speed = self._speed_value()
        if self._closed or not self.is_playing or self.model is None or speed is None or not self.root.winfo_viewable():
            self._halt()
            return
        now = time.monotonic()
        length = self.model.travel_end
        self.distance = min(length, self.distance + speed * max(0., now-self._last_time))
        self._last_time = now
        if self.distance >= length:
            self._halt()
        self._paint(reset_entry=True)
        if self.is_playing:
            self._anim = self.root.after(33, self._tick)

    def _schedule_paint(self, *_):
        if self._draw is None and not self._closed:
            self._draw = self.root.after_idle(self._paint)

    def _paint(self, *, reset_entry=False):
        self._cancel('_draw')
        if self._closed:
            return
        model = self.model
        speed_ok = self._speed_value() is not None
        ready = model is not None and self._edit is None
        at_end = model is not None and self.distance >= model.travel_end
        action = '일시정지' if self.is_playing else '다시 재생' if at_end else '재생'
        self.play_button.configure(text=action, state='normal' if ready and speed_ok else 'disabled')
        for widget in (self.rewind_button, self.timeline, self.distance_entry):
            widget.state(['!disabled'] if ready else ['disabled'])
        in_bed = model is not None and model.contact_x <= model.travel_end
        self.contact_button.state(['!disabled'] if ready and in_bed else ['disabled'])
        for key, button in self.view_buttons.items():
            button.configure(style='Recoater.ViewOn.TButton' if self.camera.get() == key else 'Recoater.View.TButton')
        if model is None:
            self.readout.set('—')
            self.status.set(self.problem)
            self.status_label.configure(style='Suite.CardText.TLabel' if self._model_future else 'Suite.Status.Error.TLabel')
            for var in (*self.metrics[0], *self.metrics[1], *self.derived.values()):
                var.set('—')
            empty(self.scene, '계산 중…' if self._model_future else '공정 조건을 확인하세요.')
            for canvas in self.canvases.values():
                empty(canvas, '')
            self.canvases['profile']._profile_cache = None
            self.profile_summary.set('')
            self.load_button.state(['disabled'])
            self.prediction.set('')
            self.flow_summary.set('')
            self.compare_summary.set('')
            self.compare_current.set('')
            return

        state = model.at(self.distance)
        length = model.travel_end
        self.position.set(self.distance/length)
        self.readout.set(f'{format_number(self.distance, 2)} / {length:.5g} mm')
        if reset_entry or self.root.focus_get() is not self.distance_entry:
            self._display_distance = f'{self.distance:.9g}'
            self.distance_text.set(self._display_distance)
        for profile, row in zip((state if state.compact_started else None, state.spreader), self.metrics):
            if profile is not None:
                for var, number in zip(row, (profile.height, profile.rise, profile.pile_area)):
                    var.set(format_number(number))
            else:
                for var in row:
                    var.set('—')
        formed = state.local.formed_height if state.compact_started else None
        amounts = (model.feed, model.passed_mean, formed, state.spread_distance, state.diverted_area)
        for (key, _), number in zip(DERIVED, amounts):
            self.derived[key].set('—' if number is None else format_number(number) + (' mm²' if key == 'diverted' else ' mm'))
        self._show_status(model, state, speed_ok)
        draw_section(self.scene, model, state, self.camera.get() == 'follow')
        if self._chart_mode == 'height':
            draw_height_chart(self.chart, model, state, self.curve)
        elif self._chart_mode == 'flow':
            view = self.flow_view.get()
            draw_discharge_chart(self.canvases['flow'], model, state, view)
            low, mean, high, contrast = discharge_readings(model, view)
            unit = 'g/s' if view == 'time' else 'mm'
            self.flow_summary.set(f'골 {low:.4g}   평균 {mean:.4g}   마루 {high:.4g} {unit}  ·  대비 {100*contrast:.3g}%')
        elif self._chart_mode == 'profile':
            self.profile_summary.set(draw_distribution(self.canvases['profile'], model, state, self.distribution.get()))
        elif self._chart_mode == 'compare':
            self._draw_comparison(state)

    def _draw_comparison(self, state):
        metric = self.compare_metric.get()
        canvas = self.canvases['compare']
        if metric not in self._comparisons:
            if self._comparison_key != metric or self._comparison_future is None:
                if self._comparison_future is not None:
                    _retire(self, self._comparison_future)
                self._comparison_key = metric
                self._comparison_future = self._executor.submit(prepare_comparison, self.model, metric)
                self._arm_poll()
            self.compare_summary.set('')
            self.compare_current.set('')
            empty(canvas, '비교 곡선 계산 중…')
            return
        data = self._comparisons[metric]
        if isinstance(data, str):
            self.compare_summary.set('')
            self.compare_current.set('')
            empty(canvas, data)
            return
        current = data.at_state(state)
        if current is None:
            self.compare_current.set('이 항목의 공정 구간 밖입니다.')
        else:
            self.compare_current.set(f'AOR {quantity(current.actual, data.unit)}   ·   연속 {quantity(current.reference, data.unit)}'
                                     f'   ·   편차 {quantity(current.difference, data.unit)} ({quantity(current.percent, "%")})')
        view = self.compare_view.get()
        summary = data.percent if view == 'percent' else data.difference
        unit = '%' if view == 'percent' else data.unit
        self.compare_summary.set('최소 ' + quantity(summary.minimum) + '  최대 ' + quantity(summary.maximum)
                                 + '  RMS ' + quantity(summary.rms, unit))
        draw_comparison_chart(canvas, data, current, view)

    def _show_status(self, model, state, speed_ok):
        style = 'Suite.CardText.TLabel'
        if not speed_ok:
            message, style = '재생 속도에 0보다 큰 수를 입력하세요.', 'Suite.Status.Error.TLabel'
        else:
            stage = {'feed': '뒤 → 앞 피딩', 'compact': '앞 → 뒤 스프래딩·컴팩팅',
                     'combined': '앞 → 뒤 피딩·스프래딩·컴팩팅'}[state.phase]
            if not model.parameters.spread_on:
                stage = stage.replace('스프래딩·', '')
            if state.phase == 'combined' and self.distance >= model.feed_end:
                stage = '토출 완료 · 앞 → 뒤 롤러 통과'
            if self.distance >= model.travel_end:
                stage = '완료'
            details = ['토출 ' + quantity(state.flux, 'g/s'), '경과 ' + quantity(state.elapsed, 's')]
            if state.compact_started:
                h = model.history
                load = h.sections[h.index(state.compact_distance)].formed.pressure
                details.append('컴팩팅 ' + (quantity(load, 'kPa') if load else '가압 없음'))
            if state.contacted:
                details.append('더미 접촉')
            message = '  ·  '.join((stage, *details))
        self.status_label.configure(style=style)
        self.status.set(message)

    def input_state(self):
        selected = self.plots.select()
        plot = next((k for k, page in self.plot_pages.items() if str(page) == selected), self._chart_mode)
        spread = self.spread_on.get()
        metric = self.compare_metric.get()
        distribution = self.distribution.get()
        return {'recoater_schema': RECIPE_SCHEMA,
                'parameters': {name: var.get() for name, var in self.fields.items()},
                'spread_on': spread, 'speed': self.speed.get(), 'camera': self.camera.get(),
                'direction': self.direction.get(),
                'physics': {name: var.get() for name, var in self.physics_fields.items()},
                'distribution': 'pressure' if not spread and distribution == 'spread_pressure' else distribution,
                'aor': {name: var.get() for name, var in self.aor_panel.fields.items()},
                'calibration_open': self.aor_panel.calibration_open.get(),
                'coefficients_open': self.coefficients_open.get(),
                'plot': plot, 'flow_view': self.flow_view.get(),
                'compare_metric': 'compact' if not spread and metric == 'spread' else metric,
                'compare_view': self.compare_view.get()}

    def restore_input_state(self, state):
        if not isinstance(state, dict) or not state:
            return
        fields, feed, physics, notice = read_conditions(state)
        self._loading = True
        try:
            for controls, values in ((self.fields, fields), (self.aor_panel.fields, feed),
                                     (self.physics_fields, physics)):
                for name, var in controls.items():
                    var.set(values[name])
            self.migration.set(notice)
            if notice:
                self.notice_label.pack(fill='x', pady=(0, 4), before=self.aor_panel.frame)
            else:
                self.notice_label.pack_forget()
            for key, var, choices, default in (
                ('direction', self.direction, DIRECTIONS, 'rear_to_front'),
                ('distribution', self.distribution, DISTRIBUTIONS, 'density'),
                ('flow_view', self.flow_view, FLOW_VIEWS, 'time'),
                ('compare_metric', self.compare_metric, COMPARISONS, 'flow'),
                ('compare_view', self.compare_view, COMPARE_VIEWS, 'percent')):
                value = state.get(key)
                var.set(value if isinstance(value, str) and value in choices else default)
            plot = state.get('plot')
            self._chart_mode = plot if isinstance(plot, str) and plot in self.plot_pages else 'profile'
            self.plots.select(self.plot_pages[self._chart_mode])
            self.spread_on.set(state.get('spread_on') is not False)
            speed = state.get('speed')
            self.speed.set(speed if isinstance(speed, str) and len(speed) <= 80 else '16')
            self.camera.set('full' if state.get('camera') == 'full' else 'follow')
            self.aor_panel.set_calibration_open(state.get('calibration_open') is True)
            self.coefficients_open.set(state.get('coefficients_open') is True)
            self._show_coefficients()
            self.sidebar.yview_moveto(0.)
        finally:
            self._loading = False
        self._reset_on_build = True
        self._rebuild()


def main():
    root = tk.Tk()
    root.title('리코터 시뮬레이터')
    root.geometry('1130x690')
    root.minsize(820, 540)
    ThemeManager(root).apply()
    RecoaterApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
