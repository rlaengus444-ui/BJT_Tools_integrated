"""Windows desktop viewer and measurements for scanned and CAD specimens."""

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from tkinterdnd2 import DND_FILES

from bjt_vld4.inspection import (
    AXES, DIAMETER_AXES, SCAN_DIRECTIONS, CylinderSpecimen, Specimen, find_specimens, format_direction,
    load_scan, make_reference, merge_specimens, save_csv,
)
from bjt_vld4.scan_io import MODEL_SUFFIXES, STEP_SUFFIXES, OperationCancelled, save_stl
from bjt_vld4.viewer import MeshViewer


TOOL_TITLE = "시편 측정기"
OPEN_LABEL = "파일 열기"


class Inspector:
    def __init__(self, window):
        self.window = window
        self.scan = None
        self.selected = None
        self.measurements = {}
        self.busy = False
        self.close_after_task = False
        self.worker_thread = None
        self.cancel_event = threading.Event()
        self.reference = None
        self.auto_specimens = []
        self.reference_dialog = None
        self.standalone = isinstance(window, tk.Tk)
        if self.standalone:
            window.title(TOOL_TITLE)
            window.geometry("1280x760")
            window.minsize(960, 590)
        window.configure(background="#e8edf3")

        self.file_name = tk.StringVar(window, value="선택한 파일 없음")
        self.status = tk.StringVar(window, value="VLD4, STEP 또는 STL 파일을 열거나 뷰어에 놓으세요.")
        self.specimen_count = tk.StringVar(window, value="—")
        self.reference_name = tk.StringVar(window, value="시편 자동")
        self.only_specimens = tk.BooleanVar(window)
        self.axis_enabled = {axis: tk.BooleanVar(window, value=True) for axis in AXES}
        self.configure_style()
        self.build_layout()
        self.sync_actions()

        if DND_FILES is not None and getattr(window.winfo_toplevel(), "_suite_dnd_available", True):
            for target in (window, self.viewer):
                target.drop_target_register(DND_FILES)
                target.dnd_bind("<<Drop>>", self.on_drop)
        bind_open = window.bind if self.standalone else window.bind_all
        bind_open("<Control-o>", lambda _event: self.browse(), add="+")
        window.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        if self.busy:
            self.close_after_task = True
            self.cancel_event.set()
            self.status.set("작업 중단과 파일 정리가 끝나면 창을 닫습니다.")
        else:
            self.window.destroy()

    def input_state(self):
        return {
            "axes": {axis: enabled.get() for axis, enabled in self.axis_enabled.items()},
            "reference": None if self.reference is None else self.reference.tolist(),
        }

    def restore_input_state(self, state):
        if not isinstance(state, dict):
            return
        axes = state.get("axes")
        for axis, enabled in (axes.items() if isinstance(axes, dict) else ()):
            if axis in self.axis_enabled and isinstance(enabled, bool):
                self.axis_enabled[axis].set(enabled)
        reference = None
        try:
            saved = np.asarray(state.get("reference"), dtype=float)
            if saved.shape == (3, 3):
                reference = make_reference(saved[:, 0], saved[:, 2])
        except (ValueError, TypeError, OverflowError):
            pass
        self.apply_reference(reference)
        if self.scan is None:
            self.refresh_measurements()

    def configure_style(self):
        style = ttk.Style(self.window)
        if self.standalone:
            style.theme_use("clam")
        style.configure("Vld4.TButton", padding=(10, 5))
        style.configure(
            "Vld4.Primary.TButton", background="#126a70", foreground="white",
            bordercolor="#126a70", lightcolor="#126a70", darkcolor="#126a70",
        )
        style.map(
            "Vld4.Primary.TButton", background=[("disabled", "#e3e9ee"), ("active", "#0f565c")],
            foreground=[("disabled", "#64768a")],
        )
        style.configure("Vld4.Surface.TFrame", background="white")
        style.configure("Vld4.Surface.TLabel", background="white", foreground="#516479")
        style.configure(
            "Vld4.Title.TLabel", background="white", foreground="#172638",
            font=("Malgun Gothic", 16, "bold"),
        )
        style.configure(
            "Vld4.Section.TLabel", background="white", foreground="#1d3046",
            font=("Malgun Gothic", 12, "bold"),
        )
        style.configure("Vld4.Surface.TCheckbutton", background="white", padding=(0, 3))
        style.map("Vld4.Surface.TCheckbutton", background=[("active", "#eef3f7")])
        style.configure(
            "Vld4.Treeview", rowheight=27, background="white", fieldbackground="white",
            borderwidth=0, font=("Malgun Gothic", 10),
        )
        style.configure(
            "Vld4.Treeview.Heading", font=("Malgun Gothic", 9, "bold"),
            background="#e9eff5", relief="flat", padding=(4, 8),
        )
        style.map("Vld4.Treeview", background=[("selected", "#126a70")],
                  foreground=[("selected", "white")])

    def build_layout(self):
        toolbar = ttk.Frame(self.window, style="Vld4.Surface.TFrame", padding=(12, 7))
        toolbar.pack(fill="x")
        if self.standalone:
            ttk.Label(toolbar, text=TOOL_TITLE, style="Vld4.Title.TLabel").pack(side="left")
        name = ttk.Label(toolbar, textvariable=self.file_name, style="Vld4.Surface.TLabel",
                         width=32, anchor="w")
        name.pack(side="left", padx=(18, 8))
        self.stl_button = ttk.Button(toolbar, text="STL 저장", command=self.export_stl,
                                     style="Vld4.TButton")
        self.stl_button.pack(side="right", padx=(7, 0))
        self.open_button = ttk.Button(
            toolbar, text=OPEN_LABEL, style="Vld4.Primary.TButton", command=self.browse,
        )
        self.open_button.pack(side="right")

        panes = ttk.Panedwindow(self.window, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=12, pady=(12, 0))
        view_panel = ttk.Frame(panes, style="Vld4.Surface.TFrame", width=700)
        table_panel = ttk.Frame(panes, style="Vld4.Surface.TFrame", width=435, padding=(14, 12))
        panes.add(view_panel, weight=3)
        panes.add(table_panel, weight=1)

        controls = ttk.Frame(view_panel, padding=(10, 6), style="Vld4.Surface.TFrame")
        controls.pack(fill="x")
        ttk.Label(controls, text="3D 뷰어", style="Vld4.Section.TLabel").pack(side="left")
        self.home_button = ttk.Button(controls, text="맞춰 보기", command=lambda: self.viewer.reset_view())
        self.home_button.pack(side="right")
        self.top_button = ttk.Button(controls, text="위에서 보기", command=lambda: self.viewer.top_view())
        self.top_button.pack(side="right", padx=7)
        self.filter_button = ttk.Checkbutton(
            controls, text="시편만 보기", variable=self.only_specimens,
            command=lambda: self.viewer.filter_specimens(self.only_specimens.get()),
            style="Vld4.Surface.TCheckbutton",
        )
        self.filter_button.pack(side="right", padx=6)
        self.viewer = MeshViewer(view_panel, self.select_specimen)
        self.viewer.pack(fill="both", expand=True)
        ttk.Label(
            view_panel, text="왼쪽 드래그로 회전 · 오른쪽 드래그로 이동 · 휠로 확대",
            style="Vld4.Surface.TLabel", padding=(10, 5),
        ).pack(fill="x")

        title_row = ttk.Frame(table_panel, style="Vld4.Surface.TFrame")
        title_row.pack(fill="x", pady=(0, 12))
        ttk.Label(title_row, text="중앙 치수", style="Vld4.Section.TLabel").pack(side="left")
        ttk.Label(title_row, textvariable=self.specimen_count, style="Vld4.Surface.TLabel").pack(
            side="left", padx=(9, 0),
        )
        self.csv_button = ttk.Button(title_row, text="CSV 내보내기", command=self.export_csv)
        self.csv_button.pack(side="right")

        axes_row = ttk.Frame(table_panel, style="Vld4.Surface.TFrame")
        axes_row.pack(fill="x", pady=(0, 7))
        ttk.Label(axes_row, textvariable=self.reference_name, style="Vld4.Surface.TLabel").pack(side="left")
        self.reference_button = ttk.Button(axes_row, text="기준 방향 설정", command=self.open_reference)
        self.reference_button.pack(side="right")

        toggles = ttk.Frame(table_panel, style="Vld4.Surface.TFrame")
        toggles.pack(fill="x", pady=(0, 9))
        self.axis_buttons = []
        for axis in AXES:
            button = ttk.Checkbutton(
                toggles, text=f"{axis} 측정", variable=self.axis_enabled[axis],
                command=self.refresh_measurements, style="Vld4.Surface.TCheckbutton",
            )
            button.pack(side="left", padx=(0, 14))
            self.axis_buttons.append(button)

        table_frame = ttk.Frame(table_panel, style="Vld4.Surface.TFrame")
        table_frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(
            table_frame, columns=("number", *AXES, "diameter", "height", "note"),
            displaycolumns=("number", *AXES, "note"), show="headings",
            selectmode="browse", height=10, style="Vld4.Treeview",
        )
        self.table.heading("number", text="번호")
        self.table.column("number", width=45, minwidth=36, stretch=False, anchor="center")
        for axis in AXES:
            self.table.heading(axis, text=f"{axis} (mm)")
            self.table.column(axis, width=66, minwidth=53, anchor="e", stretch=True)
        for key, label, width in (("diameter", "평균 지름 (mm)", 116), ("height", "높이 (mm)", 91)):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=width, anchor="e", stretch=True)
        self.table.heading("note", text="측정 비고")
        self.table.column("note", width=105, minwidth=85, anchor="center")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self.table.tag_configure("alternate", background="#f3f6fa")
        self.table.bind("<<TreeviewSelect>>", self.on_table_selection)

        self.measurement_note = tk.StringVar(self.window, value="")
        self.measurement_help = ""
        self.note_label = ttk.Label(
            table_panel, textvariable=self.measurement_note, style="Vld4.Surface.TLabel",
            wraplength=360, justify="left",
        )
        self.note_label.pack(fill="x", pady=(10, 0))
        ttk.Label(
            self.window, textvariable=self.status, anchor="w", padding=(13, 7),
            background="#e8edf3", foreground="#41546d",
        ).pack(fill="x")

    def browse(self):
        if self.busy:
            return
        chosen = filedialog.askopenfilename(
            parent=self.window, title=OPEN_LABEL,
            filetypes=[("측정 파일", tuple(f"*{suffix}" for suffix in MODEL_SUFFIXES)),
                       ("KEYENCE VLD4", "*.vld4"), ("STEP", ("*.step", "*.stp")), ("STL", "*.stl")],
        )
        if chosen:
            self.open_scan(Path(chosen))

    def on_drop(self, event):
        names = self.window.tk.splitlist(event.data)
        if self.busy:
            return "refuse_drop"
        if len(names) != 1:
            self.status.set("한 번에 파일 하나를 놓으세요.")
            return "refuse_drop"
        source = Path(names[0])
        if source.suffix.lower() not in MODEL_SUFFIXES or not source.is_file():
            self.status.set(".vld4, .step, .stp 또는 .stl 파일을 놓으세요.")
            return "refuse_drop"
        self.open_scan(source)
        return "copy"

    def open_scan(self, source):
        if not self.busy:
            reference = self.reference

            def load():
                scan = load_scan(source, self.cancel_event)
                return scan, self.find_for_reference(scan, reference)

            self.run_task(f"{source.name} 파일을 읽는 중입니다", load, self.show_scan)

    def show_scan(self, result):
        scan, additional = result
        self.scan = scan
        self.auto_specimens = scan.specimens
        self.selected = None
        self.file_name.set(scan.source.name)
        if self.standalone:
            self.window.title(f"{scan.source.name} | {TOOL_TITLE}")
        self.only_specimens.set(False)
        self.viewer.only_specimens = False
        self.apply_reference(self.reference, additional, reset_camera=True)
        note = "  ·  STEP 치수는 메시 기준" if scan.source.suffix.lower() in STEP_SUFFIXES else ""
        self.status.set(f"{scan.source.name}  ·  삼각형 {len(scan.faces):,}개  ·  {self.specimen_summary()}{note}")

    def open_reference(self):
        if self.busy:
            return
        if self.reference_dialog is not None and self.reference_dialog.winfo_exists():
            self.reference_dialog.lift()
            return
        dialog = tk.Toplevel(self.window)
        self.reference_dialog = dialog
        dialog.title("측정 기준 방향")
        dialog.transient(self.window.winfo_toplevel())
        dialog.resizable(False, False)
        content = ttk.Frame(dialog, padding=16)
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="스캔 좌표의 X·Y·Z 성분으로 +X와 +Z를 지정하세요.").grid(
            row=0, column=0, columnspan=5, sticky="w", pady=(0, 4),
        )
        ttk.Label(content, text="X를 Z에 수직으로 맞추고 Y = Z × X로 계산합니다.").grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(0, 12),
        )
        for column, text in enumerate(("측정축", "빠른 지정", "스캔 X", "스캔 Y", "스캔 Z")):
            ttk.Label(content, text=text).grid(row=2, column=column, padx=4, sticky="w")

        frame = np.eye(3) if self.reference is None else self.reference
        entries = {}
        for row, axis, axis_index in ((3, "X", 0), (4, "Z", 2)):
            ttk.Label(content, text=f"+{axis}").grid(row=row, column=0, padx=4, sticky="w")
            components = [tk.StringVar(dialog, value=f"{n:.9g}") for n in frame[:, axis_index]]
            entries[axis] = components
            quick = ttk.Combobox(content, values=tuple(SCAN_DIRECTIONS), state="readonly", width=7)
            quick.grid(row=row, column=1, padx=4, pady=4, sticky="ew")

            def set_preset(_event, combo=quick, variables=components):
                for variable, value in zip(variables, SCAN_DIRECTIONS[combo.get()]):
                    variable.set(f"{value:g}")
                combo.set("")

            quick.bind("<<ComboboxSelected>>", set_preset)
            for column, variable in enumerate(components, 2):
                ttk.Entry(content, textvariable=variable, width=10).grid(
                    row=row, column=column, padx=4, pady=4, sticky="ew",
                )

        readout = tk.StringVar(dialog)
        ttk.Label(content, textvariable=readout, wraplength=420, justify="left").grid(
            row=5, column=0, columnspan=5, sticky="w", pady=(9, 10),
        )
        buttons = ttk.Frame(content)
        buttons.grid(row=6, column=0, columnspan=5, sticky="ew")

        def read():
            try:
                x, z = ([float(item.get()) for item in entries[axis]] for axis in ("X", "Z"))
            except ValueError as exc:
                raise ValueError("각 성분에 숫자를 입력하세요.") from exc
            return make_reference(x, z)

        def apply():
            chosen = read()
            dialog.destroy()
            self.change_reference(chosen)

        def reset():
            dialog.destroy()
            self.change_reference(None)

        ttk.Button(buttons, text="시편 자동 기준", command=reset).pack(side="left")
        apply_button = ttk.Button(buttons, text="적용", command=apply, style="Vld4.Primary.TButton")
        apply_button.pack(side="right")
        ttk.Button(buttons, text="닫기", command=dialog.destroy).pack(side="right", padx=6)

        def preview(*_args):
            try:
                current = read()
            except ValueError as exc:
                readout.set(str(exc))
                apply_button.state(["disabled"])
            else:
                readout.set("\n".join(
                    f"{axis}  {format_direction(current[:, index])}"
                    for index, axis in enumerate(AXES)
                ))
                apply_button.state(["!disabled"])

        for variables in entries.values():
            for variable in variables:
                variable.trace_add("write", preview)
        preview()
        dialog.grab_set()

    def find_for_reference(self, scan, reference):
        if reference is None or np.isclose(reference[2, 2], 1, atol=1e-9, rtol=0):
            return []
        return find_specimens(
            scan.vertices, scan.faces, reference=reference, cancel=self.cancel_event,
        )

    def change_reference(self, reference):
        if self.scan is None or reference is None or np.isclose(reference[2, 2], 1, atol=1e-9, rtol=0):
            self.apply_reference(reference)
            return
        scan = self.scan
        self.run_task(
            "지정한 방향으로 시편을 확인하는 중입니다",
            lambda: self.find_for_reference(scan, reference),
            lambda additional: self.apply_reference(reference, additional),
        )

    def apply_reference(self, reference, additional=(), *, reset_camera=False):
        self.reference = reference
        self.reference_name.set("시편 자동" if reference is None else "사용자 지정")
        self.viewer.set_reference(reference)
        if self.scan is None:
            return
        previous = self.scan.specimens
        selected_face = next(
            (part.face_ids[0] for part in previous if part.number == self.selected), None,
        )
        current = merge_specimens(self.auto_specimens, additional)
        changed = len(current) != len(previous) or any(
            part is not old for part, old in zip(current, previous)
        )
        self.scan.specimens = current
        self.selected = next(
            (part.number for part in current if part.face_ids[0] == selected_face), None,
        )
        if not current:
            self.only_specimens.set(False)
            self.viewer.only_specimens = False
        if reset_camera:
            self.viewer.set_scan(self.scan)
        elif changed:
            self.viewer.update_specimens()
            if self.viewer.only_specimens:
                self.viewer.fit_view()
        self.measurements = {item.number: {} for item in current}
        self.specimen_count.set(f"{len(current)}개")
        self.refresh_measurements()
        self.status.set(f"{self.reference_name.get()} 기준 · {self.specimen_summary()}")

    def enabled_axes(self):
        return tuple(axis for axis in AXES if self.axis_enabled[axis].get())

    def specimen_summary(self):
        cylinders = sum(isinstance(item, CylinderSpecimen) for item in self.scan.specimens)
        return f"사각 {len(self.scan.specimens) - cylinders}개 · 원기둥 {cylinders}개"

    def has_specimen_type(self, kind):
        return self.scan is not None and any(isinstance(item, kind) for item in self.scan.specimens)

    def refresh_measurements(self):
        axes = self.enabled_axes()
        has_cylinders = self.has_specimen_type(CylinderSpecimen)
        has_boxes = self.has_specimen_type(Specimen)
        box_columns = axes if has_boxes or not has_cylinders else ()
        cylinder_columns = ("diameter", "height") if has_cylinders else ()
        self.table.configure(displaycolumns=("number", *box_columns, *cylinder_columns, "note"))
        self.table.delete(*self.table.get_children())
        if not self.scan:
            return
        estimated = False
        for item in self.scan.specimens:
            if isinstance(item, CylinderSpecimen):
                height = item.fit.height
                diameter = item.diameter
                size = (f"{diameter:.3f}" if diameter is not None else "—",
                        f"{height.length:.3f}" if height is not None else "—")
                self.table.insert(
                    "", "end", iid=str(item.number),
                    values=(item.number, "", "", "", *size, " / ".join(item.measurement_notes())),
                    tags=("alternate",) if item.number % 2 == 0 else (),
                )
                continue
            records = self.measurements[item.number]
            for axis in axes:
                if axis not in records:
                    records[axis] = item.measure(axis, self.reference)
            values = []
            notes = []
            for axis in AXES:
                value = records.get(axis) if axis in axes else None
                values.append(f"{value.length:.3f}" if value else "—")
                if axis in axes and value is None:
                    notes.append(f"{axis} 불가")
                elif value and value.note:
                    notes.append(f"{axis} 추정")
                    estimated = True
            self.table.insert(
                "", "end", iid=str(item.number),
                values=(item.number, *values, "", "", " / ".join(notes)),
                tags=("alternate",) if item.number % 2 == 0 else (),
            )
        if self.selected is not None:
            self.table.selection_set(str(self.selected))
            self.table.see(str(self.selected))
        if not self.scan.specimens:
            self.measurement_help = "측정할 수 있는 사각 또는 원기둥 시편을 찾지 못했습니다."
        elif has_cylinders:
            self.measurement_help = "원기둥을 선택하면 지름 세 값과 측정 방향을 볼 수 있습니다."
        elif not axes:
            self.measurement_help = "측정할 축을 켜 주세요."
        elif estimated:
            self.measurement_help = "추정값은 스캔에 남은 시편의 하단 경계를 기준으로 계산합니다."
        else:
            self.measurement_help = ""
        self.update_selected_view()
        self.sync_actions()

    def select_specimen(self, number):
        self.selected = number
        iid = str(number)
        self.table.selection_set(iid)
        self.table.focus(iid)
        self.table.see(iid)
        self.update_selected_view()

    def on_table_selection(self, _event):
        selection = self.table.selection()
        if selection:
            number = int(selection[0])
            if number != self.selected:
                self.selected = number
                self.update_selected_view()

    def update_selected_view(self):
        specimens = self.scan.specimens if self.scan is not None else ()
        item = next((part for part in specimens if part.number == self.selected), None)
        if isinstance(item, CylinderSpecimen):
            self.viewer.select(item.number, item.measurement_lines())
            readings = []
            for label, value, angle in zip(DIAMETER_AXES, item.fit.diameters, item.fit.angles):
                length = f"{value.length:.3f} mm" if value is not None else "측정 불가"
                readings.append(f"{label}  {length} ({np.degrees(angle):.1f}°)")
            self.measurement_note.set("원통축에 수직인 투영 외곽에서 잰 지름\n" + "  /  ".join(readings))
            return
        self.measurement_note.set(self.measurement_help)
        records = self.measurements.get(self.selected, {})
        self.viewer.select(self.selected, {axis: records.get(axis) for axis in self.enabled_axes()})

    def save_path(self, suffix, suggested):
        file = filedialog.asksaveasfilename(
            parent=self.window, initialdir=self.scan.source.parent,
            initialfile=suggested, defaultextension=suffix,
            filetypes=[(suffix.upper()[1:], "*" + suffix)], confirmoverwrite=False,
        )
        if not file:
            return None
        destination = Path(file)
        if destination.suffix.lower() != suffix:
            messagebox.showerror("파일 형식", f"{suffix} 확장자를 사용하세요.", parent=self.window)
            return None
        overwrite = destination.exists()
        if overwrite and not messagebox.askyesno(
            "파일 바꾸기", f"기존 파일을 바꾸시겠습니까?\n{destination}", parent=self.window,
        ):
            return None
        return destination, overwrite

    def export_stl(self):
        if not self.scan or self.scan.buffers is None or self.busy:
            return
        target = self.save_path(".stl", self.scan.source.with_suffix(".stl").name)
        if target:
            destination, overwrite = target
            scan = self.scan
            self.run_task(
                "STL을 저장하는 중입니다",
                lambda: save_stl(destination, scan.buffers, overwrite, cancel=self.cancel_event),
                lambda count: self.status.set(f"{destination.name} 저장 완료 · 삼각형 {count:,}개"),
            )

    def export_csv(self):
        axes = self.enabled_axes()
        has_cylinders = self.has_specimen_type(CylinderSpecimen)
        has_boxes = self.has_specimen_type(Specimen)
        if self.busy or not (has_cylinders or (has_boxes and axes)):
            return
        target = self.save_path(".csv", f"{self.scan.source.stem}_측정.csv")
        if not target:
            return
        destination, overwrite = target
        try:
            save_csv(
                destination, self.scan.specimens, self.measurements, axes if has_boxes else (), overwrite,
                reference=self.reference,
            )
        except OSError as exc:
            messagebox.showerror("CSV 저장 오류", str(exc), parent=self.window)
        else:
            self.status.set(f"{destination.name} 저장 완료 · 시편 {len(self.scan.specimens)}개")

    def run_task(self, status, task, on_success):
        self.busy = True
        self.cancel_event.clear()
        self.sync_actions()
        self.status.set(status)
        result = SimpleQueue()

        def worker():
            try:
                value = task()
            except Exception as exc:
                result.put((False, exc))
            else:
                result.put((True, value))

        def poll():
            try:
                success, value = result.get_nowait()
            except Empty:
                self.window.after(40, poll)
                return
            self.busy = False
            if self.close_after_task:
                self.window.destroy()
                return
            self.sync_actions()
            if success:
                on_success(value)
                getattr(self, "_task_event", lambda *_: None)("완료", self.status.get())
            else:
                self.status.set(str(value))
                getattr(self, "_task_event", lambda *_: None)("중단" if isinstance(value, OperationCancelled) else "오류", str(value))
                if not isinstance(value, OperationCancelled):
                    messagebox.showerror("처리 오류", str(value), parent=self.window)

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        try:
            self.worker_thread.start()
        except (RuntimeError, OSError) as exc:
            result.put((False, exc))
        getattr(self, "_task_event", lambda *_: None)("시작", "시편 측정")
        self.window.after(40, poll)

    def sync_actions(self):
        has_scan = self.scan is not None
        has_specimens = has_scan and bool(self.scan.specimens)
        has_cylinders = self.has_specimen_type(CylinderSpecimen)
        has_boxes = self.has_specimen_type(Specimen)
        for widget, enabled in (
            (self.open_button, not self.busy),
            (self.reference_button, not self.busy),
            (self.stl_button, has_scan and self.scan.buffers is not None and not self.busy),
            (self.csv_button, not self.busy and (has_cylinders or (has_boxes and self.enabled_axes()))),
            (self.top_button, has_scan),
            (self.home_button, has_scan),
            (self.filter_button, has_specimens),
            *((widget, has_boxes) for widget in self.axis_buttons),
        ):
            widget.state(["!disabled"] if enabled else ["disabled"])


def main(argv=None):
    from suite_ui import create_root

    parser = argparse.ArgumentParser(description="시편 측정기 · KEYENCE VLD4, STEP, STL 파일 열기")
    parser.add_argument("scan", nargs="?", type=Path)
    args = parser.parse_args(argv)
    window = create_root()
    inspector = Inspector(window)
    if args.scan:
        window.after_idle(inspector.open_scan, args.scan)
    window.mainloop()


if __name__ == "__main__":
    main()
