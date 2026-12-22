"""Explicit handoffs between editor modes. Inputs only; never run a job on tab change."""
from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk


def selected_folders(editor):
    folders = []
    for pid in editor.placement_order:
        item = editor.placements[pid]
        src = editor.sources.get(item.source_id)
        if src and src.kind == 'folder' and src.folder not in folders:
            folders.append(src.folder)
    return folders


def output(ctl):
    stack = getattr(ctl, 'completed_stack', None)
    if stack is None or not stack.files:
        raise ValueError('이번 실행에서 완료된 PNG·BMP·JPEG 레이어가 없습니다. 기존 폴더는 통합검사에서 직접 여세요.')
    return stack


def transfer(studio, key, dest):
    app = studio.suite
    ctl = app.controllers.get(key)
    if ctl is None or app.closing or app.busy(key, ctl):
        app.status.set('진행 중인 작업이 끝난 후 다시 시도하세요.')
        return
    if dest == 'overlay':
        inputs = selected_folders(ctl)
        if not inputs:
            app.status.set('배치된 이미지 폴더가 없습니다. STL 배치는 먼저 내보내세요.')
            return
        def deliver(panel):
            panel.add_folder_paths(inputs)
            app.status.set('빠른 합성에 원본 폴더를 추가했습니다. 좌표·회전·STL은 포함되지 않습니다.')
    elif dest == 'arrange':
        inputs = [p for p in ctl.folders if p.is_dir()]
        if not inputs:
            app.status.set('먼저 빠른 합성에 폴더를 추가하세요.')
            return
        def deliver(panel):
            panel.add_folders(inputs, 0, 0, step=0)
            app.status.set('폴더를 배치 좌표 (0, 0)에 추가했습니다. 겹침 방식은 이 화면에서 확인하세요.')
    else:
        try:
            stack = output(ctl)
        except ValueError as exc:
            app.status.set(str(exc))
            return
        def deliver(panel):
            panel.use_folder(stack.folder, completed=stack)
            note = f'검사 대상 {len(stack.files)}장'
            if stack.excluded:
                note += f' · 검사 제외 {stack.excluded}장'
            hint = '교체 경계 레이어를 확인하세요.' if key == 'exchanger' else '설정 확인 후 실행하세요.'
            app.status.set(f'{note}  ·  {hint}  {stack.folder}')
    studio.open_with(dest, deliver)


def render_overlay(engine, params, index, jobs=None):
    from slice_file_safety import reserve_folders
    with reserve_folders('합성 미리보기', read=params.folders):
        return _render_overlay(engine, params, index, jobs)


def _render_overlay(engine, params, index, jobs):
    from PIL import Image
    from slice_file_safety import input_stamps
    # Only the settings are frozen. Rebuild correspondence at each request.
    files = [engine.find_images(p) for p in params.folders]
    if any(not stack for stack in files):
        raise ValueError('비어 있는 폴더가 있습니다.')
    jobs = engine.build_jobs(files, params.match_mode, params.output_name_mode)
    if not 0 <= index < len(jobs):
        raise ValueError('표시할 레이어가 없습니다.')
    paths, name = jobs[index]
    before = input_stamps(paths)
    pixels = engine.render_layer(paths, params)
    if before != input_stamps(paths) or files != [engine.find_images(p) for p in params.folders]:
        raise RuntimeError('미리보기 중 원본이 변경되었습니다. 다시 조회하세요.')
    image = pixels if isinstance(pixels, Image.Image) else Image.fromarray(pixels)
    size = image.size
    image.thumbnail((830, 500), Image.Resampling.LANCZOS)
    return jobs, name, size, image


def preview(studio):
    app = studio.suite
    controller = app.controllers.get('overlay')
    if not controller or app.busy('overlay', controller):
        return
    if getattr(studio, 'preview', None) and studio.preview.winfo_exists():
        studio.preview.lift()
        return
    try:
        params = controller.parse_params(preview=True)
    except (ValueError, OverflowError, tk.TclError) as exc:
        app.status.set(str(exc))
        return
    engine = sys.modules[type(controller).__module__]
    window = studio.preview = tk.Toplevel(app.root)
    window.title('빠른 합성 · 저장 전 미리보기')
    window.geometry('880x650')
    body = ttk.Frame(window, padding=14)
    body.pack(expand=True, fill='both')
    info = tk.StringVar(window, '첫 레이어를 불러옵니다.')
    ttk.Label(body, textvariable=info, wraplength=810).pack(anchor='w', pady=(0, 10))
    frame = ttk.Frame(body)
    frame.pack(side='bottom', fill='x', pady=(8, 0))
    label = ttk.Label(body, anchor='center')
    label.pack(expand=True, fill='both')
    entry = ttk.Spinbox(frame, from_=1, to=1, width=8)
    entry.insert(0, '1')
    entry.pack(side='left', padx=(0,8))
    messages = queue.SimpleQueue()
    jobs = None
    running = False
    def request(*_):
        nonlocal running
        if running:
            return
        try:
            index = int(entry.get())-1
        except ValueError:
            info.set('레이어 순서를 숫자로 입력하세요.')
            return
        running = True
        go.state(['disabled'])
        info.set('합성 중…')
        def render():
            try:
                messages.put((index, render_overlay(engine, params, index, jobs), None))
            except Exception as exc:
                messages.put((index, None, str(exc)))
        try:
            threading.Thread(target=render, name='overlay-preview', daemon=True).start()
        except (OSError, RuntimeError) as exc:
            messages.put((index, None, str(exc)))
        window.after(60, poll)
    def poll():
        nonlocal jobs, running
        if messages.empty():
            window.after(60, poll)
            return
        index, data, error = messages.get()
        running = False
        go.state(['!disabled'])
        if error is not None:
            info.set(error)
            label.configure(image='')
            return
        from PIL import ImageTk
        jobs, name, (w, h), image = data
        label.photo = ImageTk.PhotoImage(image, master=window)
        label.configure(image=label.photo)
        entry.configure(to=len(jobs))
        info.set(f'{index+1:,} / {len(jobs):,}   ·   {name}   ·   {w:,} × {h:,} px   ·   {params.overlay_mode}')
    go = ttk.Button(frame, text='레이어 보기', command=request)
    go.pack(side='left')
    entry.bind('<Return>', request)
    ttk.Label(frame, text='열 때의 설정으로 표시합니다. 원본과 출력 폴더는 변경되지 않습니다.').pack(side='right')
    request()
