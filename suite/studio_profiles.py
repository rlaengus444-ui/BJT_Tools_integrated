"""Input-only machine recipes. Never write devices or infer missing machine settings."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk, messagebox

FACTORY = {
    'M1 · Z 시퀀스': dict(layer='0.1', initial_z='364', feeding_drop='0.6', recoating_rise='0.5'),
    'M2 · 싱글': dict(width='8504', height='6614', dpi_x='400', dpi_y='400'),
    'M2 · 멀티': dict(width='8504', height='13228', dpi_x='400', dpi_y='800'),
}
LABELS = {
    'width': '가로 (px)', 'height': '세로 (px)', 'dpi_x': 'X DPI', 'dpi_y': 'Y DPI',
    'layer': 'STL 층 두께 (mm)', 'size_x': '베드 X (mm)', 'size_y': '베드 Y (mm)',
    'size_z': '베드 Z (mm)', 'initial_z': '초기 Z (mm)', 'feeding_drop': '피딩 하강 (mm)',
    'recoating_rise': '리코팅 상승 (mm)',
}
TARGETS = {
    'arrange': {'width': 'canvas_width', 'height': 'canvas_height', 'dpi_x': 'dpi_x', 'dpi_y': 'dpi_y',
                'layer': 'stl_layer_height'},
    'bjt': {k: k for k in ('dpi_x', 'dpi_y', 'layer')},
    'inspection': {k: k for k in ('width', 'height', 'dpi_x', 'dpi_y')},
    'nesting': {k: k for k in ('size_x', 'size_y', 'size_z')},
    'sequence_z': {k: k for k in ('initial_z', 'feeding_drop', 'recoating_rise')},
}


def validate(values):
    recipe = {}
    for name, label in LABELS.items():
        value = str(values.get(name, '')).strip()
        if not value:
            continue
        if name in TARGETS['sequence_z']:
            # Keep the original decimal text, including precision and sign.
            from sources.sequence_z import SequenceZSettings
            SequenceZSettings(**{name: value})
            recipe[name] = value
            continue
        try:
            n = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f'{label} 숫자를 확인하세요.') from None
        if not math.isfinite(n) or len(value) > 20 or '_' in value:
            raise ValueError(f'{label}에 20자 이내의 유한한 수를 입력하세요.')
        if n <= 0:
            raise ValueError(f'{label}에 0보다 큰 유한한 수를 입력하세요.')
        if name in ('width', 'height', 'dpi_x', 'dpi_y'):
            limit = 10000 if name.startswith('dpi') else 100000
            if not value.isascii() or not value.isdigit() or n > limit:
                raise ValueError(f'{label} 범위는 1~{limit:,} 정수입니다.')
            value = str(int(value))
        recipe[name] = value
    for fields in [('width', 'height'), ('dpi_x', 'dpi_y'), ('size_x', 'size_y', 'size_z'),
                   ('initial_z', 'feeding_drop', 'recoating_rise')]:
        present = [f in recipe for f in fields]
        if any(present) and not all(present):
            raise ValueError('함께 입력하거나 모두 비우세요. ' + ' · '.join(LABELS[f] for f in fields))
    if not recipe:
        raise ValueError('값을 하나 이상 입력하세요.')
    return recipe


def proposed(key, controller, values):
    v = validate(values)
    mapped = [(name, attr + '_var') for name, attr in TARGETS.get(key, {}).items() if name in v]
    if not mapped:
        raise ValueError('현재 도구에 적용할 수 있는 값이 없습니다. 사용할 도구를 먼저 여세요.')
    if key == 'arrange':
        for source in controller.sources.values():
            if source.kind == 'stl' and any(
                k in v and not math.isclose(float(v[k]), float(getattr(source, field)))
                for k, field in (('dpi_x', 'dpi_x'), ('dpi_y', 'dpi_y'), ('layer', 'layer_height_mm'))
            ):
                raise ValueError('현재 배치한 STL의 DPI 또는 층 두께와 다릅니다. STL을 제거한 뒤 다시 적용하세요.')
    changes = []
    if key == 'bjt' and 'dpi_x' in v:
        changes.append(('X/Y DPI 동일', controller.same_dpi_var, v['dpi_x'] == v['dpi_y']))
    for name, attr in mapped:
        changes.append((LABELS[name], getattr(controller, attr), v[name]))
    return changes


def apply_changes(key, controller, changes):
    # Read every original value first.
    snapshot = [(var, var.get()) for _, var, new in changes]
    try:
        for _, var, new in changes:
            var.set(new)
        if key == 'arrange':
            controller.apply_canvas_size()
        elif key == 'nesting':
            controller._changed()
            controller.redraw()
    except Exception:
        for var, old in snapshot:
            var.set(old)
        raise


def show(studio):
    app = studio.suite
    win = tk.Toplevel(app.root)
    win.title('장비별 프리셋')
    win.transient(app.root)
    box = ttk.Frame(win, padding=(20, 16))
    box.pack(fill='both', expand=True)
    custom = studio.data['profiles']
    heading = ttk.Frame(box)
    heading.pack(fill='x')
    ttk.Label(heading, text='장비별 프리셋', font=('맑은 고딕', 15, 'bold')).pack(side='left')
    key = app.active_tool()
    label = app.specs[key]['label'] if key else '시작 화면'
    ttk.Label(heading, text='적용할 도구   ' + label, foreground='#2256c6').pack(side='right')
    ttk.Label(box, text='현재 도구의 입력값만 바꿉니다. Z 시퀀스 간격은 0.1 mm로 고정되며 STL 층 두께와 별개입니다.',
              padding=(0, 7)).pack(anchor='w')
    row = ttk.Frame(box)
    row.pack(fill='x', pady=(6, 14))
    select = ttk.Combobox(row, state='readonly', width=24)
    select.pack(side='left')
    ttk.Label(row, text='  저장 이름  ').pack(side='left')
    name = ttk.Entry(row, width=26)
    name.pack(side='left', expand=True, fill='x')
    grid = ttk.Frame(box)
    grid.pack(fill='x')
    fields = {}
    for i, (attr, title) in enumerate(LABELS.items()):
        line, offset = i//2, (i%2)*2
        ttk.Label(grid, text=title, width=18).grid(row=line, column=offset, sticky='w', pady=5)
        field = tk.StringVar(win)
        fields[attr] = field
        entry = ttk.Entry(grid, width=13, textvariable=field)
        entry.grid(row=line, column=offset+1, sticky='ew', padx=(0, 12))
        grid.columnconfigure(offset+1, weight=1)
    def load(event=None, preset=None):
        options = {**custom, **FACTORY}
        select['values'] = tuple(options)
        selected = preset or select.get()
        if selected not in options:
            selected = next(iter(FACTORY))
        select.set(selected)
        name.delete(0, 'end')
        name.insert(0, selected if selected in custom else selected+' 복사본')
        for k, var in fields.items():
            var.set(options[selected].get(k, ''))
    def current():
        return validate({k: v.get() for k, v in fields.items()})
    def save():
        try:
            key_name = name.get().strip()
            if not 1 <= len(key_name) <= 45 or key_name in FACTORY:
                raise ValueError('기본 프리셋과 다른 이름을 45자 이내로 지정하세요.')
            data = current()
            if key_name in custom and not messagebox.askyesno('저장', '기존 프리셋을 바꿀까요?', parent=win):
                return
            custom[key_name] = data
            studio.data['preset'] = key_name
            studio.persist()
            load(preset=key_name)
        except (ValueError, OSError) as exc:
            messagebox.showwarning('저장 확인', str(exc), parent=win)
    def delete():
        item = select.get()
        if item in custom and messagebox.askyesno('프리셋 삭제', f'{item} 프리셋을 지울까요?', parent=win):
            del custom[item]
            load()
            studio.persist()
    def capture():
        tool = app.controllers.get(key)
        if tool is None or key not in TARGETS:
            return
        for var in fields.values():
            var.set('')
        for attr, field in TARGETS[key].items():
            v = getattr(tool, field+'_var')
            fields[attr].set(v._tk.globalgetvar(v._name))
        name.delete(0, 'end')
        name.insert(0, label + ' 설정')
    def apply():
        tool = app.controllers.get(key)
        try:
            if key not in TARGETS or tool is None or key != app.active_tool() or app.busy(key, tool):
                raise ValueError('적용할 도구가 준비된 상태에서 프리셋 창을 열어 주세요.')
            changes = proposed(key, tool, current())
            lines = [label, '', *(f'{title}    {var.get()}  →  {new}' for title, var, new in changes)]
            if not messagebox.askokcancel('현재 도구에 적용', '\n'.join(lines), parent=win):
                return
            if app.busy(key, tool) or app.closing or key != app.active_tool():
                raise ValueError('작업 중에는 변경할 수 없습니다.')
            apply_changes(key, tool, changes)
            studio.data['preset'] = select.get()
            studio.persist()
            app.status.set(label + ' · 프리셋 입력값 적용 완료')
            win.destroy()
        except (ValueError, tk.TclError, OverflowError) as exc:
            messagebox.showwarning('프리셋 확인', str(exc), parent=win)
    select.bind('<<ComboboxSelected>>', load)
    load(preset=studio.data.get('preset', 'M1 · Z 시퀀스' if key=='sequence_z' else 'M2 · 싱글'))
    ttk.Label(box, text='적용 항목   ' + (' · '.join(LABELS[k] for k in TARGETS.get(key, {}))
              or '모델·격자, 배치, 통합검사, 자동 배치 또는 Z값 화면을 여세요.'),
              wraplength=570, foreground='#455e83', padding=(0, 12)).pack(anchor='w')
    bar = ttk.Frame(box)
    bar.pack(fill='x')
    ttk.Button(bar, text='삭제', command=delete).pack(side='left')
    ttk.Button(bar, text='프리셋 저장', command=save).pack(side='left', padx=5)
    ready = 'normal' if key in TARGETS and key in app.controllers else 'disabled'
    ttk.Button(bar, text='현재 도구 값 읽기', command=capture, state=ready).pack(side='left')
    ttk.Button(bar, text='현재 도구에 적용', command=apply, state=ready,
               style='Suite.Primary.TButton').pack(side='right')
    win.grab_set()
    return win
