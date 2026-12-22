from __future__ import annotations

import tkinter as tk
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from tkinter import filedialog, messagebox, ttk

from PIL import Image

from semkit.canvas import (
    ImageCanvas,
)
from semkit.design import BLUE, PAGE, marked
from semkit.filters import (
    BEST,
    GUIDED,
    SHORT,
)
from semkit.images import (
    _plan_roi,
    _roi_line,
    load_image_preserve_depth,
    normalize_roi_rect,
)
from semkit.manual import (
    _sem_help_menu,
)
from semkit.optimizer import (
    GRID_SIZE,
)
from semkit.reports import (
    GroupReport,
    group_approved,
    group_label,
    group_summary,
    group_values,
)
from semkit.results import confirm_review
from semkit.storage import (
    ImageCache,
    run_export,
)
from semkit.window import BatchWindows
from semkit.workers import (
    _batch_workers,
    _ImageSlots,
    comparison_images,
)


def _start_pool(parallel):
    """Start workers before discarding the previous batch or its image cache."""
    ready = Event()
    pool = ThreadPoolExecutor(parallel, thread_name_prefix="sem-group")
    try:
        for _ in range(parallel):
            pool.submit(ready.wait)
        return pool
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        ready.set()


class SEMGroupDialog:
    """Preview-only ROI editing. Only the explicit Run command submits work."""

    def __init__(self, owner, paths):
        self.owner = owner
        self.paths = paths
        self.rect = self.frame = self.future = None
        self.rows = {}
        self.cache = ImageCache()
        self.saving = False
        self.running = self.closing = False
        self.on_closed = None
        self.initial_footer = bool(owner.exclude_footer_var.get())
        self.initial_crop = bool(owner.crop_var.get())
        self.window = w = tk.Toplevel(owner.root)
        w.title(f"SEM 일괄 분석 · {len(paths)}장")
        _sem_help_menu(w)
        if hasattr(owner, "_watch_position"):
            owner._watch_position(w)
        width = min(1280, w.winfo_screenwidth() - 60)
        height = min(840, w.winfo_screenheight() - 100)
        w.geometry(f"{width}x{height}")
        w.minsize(min(width, max(900, round(w.winfo_fpixels("1i") * 7.2))), min(height, 550))
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", self.escape)
        w.configure(bg=PAGE)
        bar = ttk.Frame(w, padding=(12, 11))
        bar.pack(fill="x")
        marked(
            ttk.Label(bar, text=f"  일괄 분석   {len(paths):,}장", style="Heading.TLabel"),
            "layers",
            BLUE,
            22,
        ).pack(side="left", padx=(0, 14))
        self.run_button = ttk.Button(
            bar, text="분석 실행", style="SEM.Accent.TButton", command=self.run, state="disabled"
        )
        self.run_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(bar, text="중단", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        ttk.Button(bar, text="모두 최소화", command=lambda: self.windows.minimize()).pack(
            side="left", padx=6
        )
        self.save_button = ttk.Button(
            bar, text="결과 저장", command=self.save, state="disabled", style="Soft.TButton"
        )
        self.save_button.pack(side="right", padx=4)
        self.attach = ttk.Checkbutton(
            bar, text="분석사진 첨부 (XLSX)", variable=owner.attach_analysis_images_var
        )
        self.attach.pack(side="right", padx=4)
        self.status = tk.StringVar(master=w, value="분석 대기")
        ttk.Label(w, textvariable=self.status, style="Foot.TLabel", anchor="w", padding=(14, 6)).pack(
            side="bottom", fill="x"
        )
        self.progress = ttk.Progressbar(w, maximum=len(paths))
        self.progress.pack(fill="x")
        self.tabs = tabs = ttk.Notebook(w)
        tabs.pack(fill="both", expand=True, padx=10, pady=8)
        preview = ttk.Frame(tabs, padding=6)
        result = ttk.Frame(tabs, padding=6)
        tabs.add(preview, text="  1  공통 분석 영역  ")
        tabs.add(result, text="  2  사진별 분율  ")
        ttk.Label(
            preview,
            text="공통 영역을 드래그하거나 전체 영역을 선택하세요. ‘분석 실행’을 누르면 계산이 시작됩니다.",
        ).pack(anchor="w")
        tools = ttk.Frame(preview)
        tools.pack(fill="x", pady=5)
        self.choice = ttk.Combobox(
            tools, state="readonly", width=8, values=[f"{i + 1}. {p.name}" for i, p in enumerate(paths)]
        )
        self.choice.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.choice.bind("<<ComboboxSelected>>", lambda event: self.preview())
        self.auto = ttk.Checkbutton(
            tools,
            text="하단 SEM 정보 띠 제외",
            variable=owner.exclude_footer_var,
            command=self.footer_changed,
        )
        self.auto.pack(side="left", padx=4)
        self.crop = ttk.Checkbutton(
            tools, text="검은 외곽 자동 크롭", variable=owner.crop_var, command=self.crop_changed
        )
        self.crop.pack(side="left", padx=6)
        self.full = ttk.Button(tools, text="전체 영역", command=self.all_pixels)
        self.full.pack(side="left")
        self.coords = tk.StringVar(master=w, value="영역 미지정")
        ttk.Label(preview, textvariable=self.coords, foreground="#006e67").pack(anchor="w")
        method = owner._filter_var.get() if owner._for_measure.get() else "원본"
        balance = "자동" if method == BEST and owner._balance_var.get() else "꺼짐"
        ttk.Label(
            preview,
            text=f"8비트 {method} · 위치별 밝기 보정 {balance} · TIFF 상한 {owner.tiff_limit_var.get()} · 미세 복원·C 확인 {'자동' if owner.restore_details_var.get() else '꺼짐'} · 사진별 자동 경계",
            wraplength=920,
        ).pack(side="bottom", anchor="w")
        self.canvas = ImageCanvas(preview, "기준 사진", rect_callback=self.select)
        self.canvas.waiting_text = "기준 사진을 확인하세요"
        self.canvas.waiting_detail = "목록에서 다른 사진을 선택할 수 있습니다"
        self.canvas.pack(fill="both", expand=True)
        names = owner._class_names()
        self.headers = [
            "번호",
            "파일명",
            *[name + " (%)" for name in names],
            "상태",
            "전처리",
            "암부 경계",
            "명부 경계",
        ]
        self.tree = tree = ttk.Treeview(result, columns=list(range(9)), show="headings")
        for j, (label, width) in enumerate(zip(self.headers, [44, 210, 95, 95, 95, 230, 115, 78, 78])):
            tree.heading(j, text=label)
            tree.column(j, width=width, minwidth=width, anchor="w" if j in (1, 5, 6) else "center")
        vs = ttk.Scrollbar(result, orient="vertical", command=tree.yview)
        hs = ttk.Scrollbar(result, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        result.columnconfigure(0, weight=1)
        result.rowconfigure(0, weight=1)
        tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        self.summary = tk.StringVar(master=w, value="")
        self.compare_button = ttk.Button(
            result, text="원본 대조", command=self.compare_selected, state="disabled"
        )
        self.compare_button.grid(row=4, column=0, sticky="w", pady=(0, 4))
        self._compare_stop = self._compared = None
        self._build_comparison()
        ttk.Label(result, textvariable=self.summary, style="SEM.Summary.TLabel", wraplength=920).grid(
            row=2, column=0, sticky="w", pady=5
        )
        self.detail_line = tk.StringVar(master=w, value="")
        ttk.Label(result, textvariable=self.detail_line, style="Small.TLabel", wraplength=920).grid(
            row=3, column=0, sticky="w", pady=(0, 5)
        )
        tree.bind("<<TreeviewSelect>>", self.details)
        tree.tag_configure("approved", foreground="#046653", background="#E2F7F0")
        tree.tag_configure("attention", foreground="#934610", background="#FFF3E1")
        self.reset()
        self.choice.current(0)
        self.preview()
        self.windows = BatchWindows(self)

    def _build_comparison(self):
        frame = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(frame, text="  3  원본 대조  ", state="disabled")
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=(0, 5))
        ttk.Button(bar, text="분율 표로", command=lambda: self.tabs.select(1)).pack(side="left")
        self.review_button = ttk.Button(
            bar, text="검토 승인", command=self.review_selected, state="disabled"
        )
        self.review_button.pack(side="right")
        self.compare_info = tk.StringVar(master=self.window)
        ttk.Label(bar, textvariable=self.compare_info, width=1).pack(
            side="left", padx=10, fill="x", expand=True
        )
        panes = ttk.Panedwindow(frame, orient="horizontal")
        panes.pack(fill="both", expand=True)

        def sync(view):
            view.sync_peer.apply_view_state(view.get_view_state(), notify=False)

        self.original = ImageCanvas(panes, "원본", view_callback=sync)
        self.classified = ImageCanvas(panes, "분류 결과", view_callback=sync)
        self.original.sync_peer, self.classified.sync_peer = self.classified, self.original
        self.original.sync_flag = self.classified.sync_flag = tk.BooleanVar(master=self.window, value=True)
        panes.add(self.original, weight=1)
        panes.add(self.classified, weight=1)

    def _clear_comparison(self):
        if self._compared is None:
            return
        self._compared = None
        if self.tabs.index("current") == 2:
            self.tabs.select(1)
        self.tabs.tab(2, state="disabled")
        for view in (self.original, self.classified):
            view.set_roi_rect(None)
            view.set_image(None)

    def compare_selected(self):
        sel = self.tree.selection()
        if self.busy or len(sel) != 1:
            return
        i = int(sel[0])
        row = self.rows.get(i)
        if not row or row[1] is None:
            return
        self._clear_comparison()
        stop = self._compare_stop = Event()
        self.details()
        self._lock_region(True)
        self.save_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("원본과 분류 결과를 불러오는 중입니다.")
        images = []

        def load():
            images.extend(comparison_images(self.paths[i], row, self.settings, stop))

        def show(error):
            self._compare_stop = None
            self.stop_button.configure(state="disabled")
            self.save_button.configure(state="normal")
            self._lock_region(False)
            self.details()
            if self.closing:
                self.close()
                return
            if stop.is_set() or self.tree.selection() != sel:
                self.status.set("사진 대조를 취소했습니다.")
                return
            if error:
                self.status.set("원본 대조 실패 · " + str(error))
                return
            self._compared = i
            self.tabs.tab(2, state="normal")
            self.tabs.select(2)
            for view, image in zip((self.original, self.classified), images):
                view.set_image(image)
                view.set_roi_rect(row.region)
            self.details()
            self.status.set("두 화면의 확대와 이동이 연동됩니다.  " + row.label)

        run_export(self.window, load, show)

    def reset(self):
        self._clear_comparison()
        self.compare_button.configure(state="disabled")
        self.cache.clear()
        self.rows.clear()
        self.review_button.configure(state="disabled", text="검토 승인")
        self.tree.delete(*self.tree.get_children())
        for i, path in enumerate(self.paths):
            self.tree.insert("", "end", iid=str(i), values=(i + 1, path.name, "", "", "", "대기"))
        self.summary.set("")
        self.detail_line.set("")
        self.save_button.configure(state="disabled")

    @property
    def busy(self):
        return self.running or self.saving or self._compare_stop is not None

    def _lock_region(self, locked):
        """Freeze all ROI controls while an analysis, comparison or save owns the rows."""
        for control in (self.auto, self.crop, self.full):
            control.configure(state="disabled" if locked else "normal")
        self.run_button.configure(state="disabled" if locked or self.rect is None else "normal")
        self.choice.configure(state="disabled" if locked else "readonly")
        self.canvas.set_selection_mode(not locked)

    def preview(self):
        if self.busy:
            return
        self.rect = self.frame = None
        self.requested = None
        self.whole = False
        self.run_button.configure(state="disabled")
        self.coords.set("영역 미지정 · 마우스 왼쪽 버튼으로 드래그하거나 아래 정보 띠를 제외하세요.")
        self.canvas.set_roi_rect(None)
        self.canvas.set_selection_mode(True)
        try:
            self.frame = load_image_preserve_depth(
                self.paths[self.choice.current()], tiff_limit=self.owner.tiff_limit
            )
            self.canvas.set_image(Image.fromarray(self.frame.preview_rgb8))
            self.status.set(
                f"분석 대기 · {len(self.paths)}장 · 기준 사진 {self.frame.width}×{self.frame.height}px"
            )
            self.exclude()
        except Exception as exc:
            self.canvas.set_image(None)
            self.status.set("다른 기준 사진을 선택하세요.")
            self.coords.set(str(exc)[:110])

    def select(self, rect):
        if self.busy or self.frame is None:
            return
        normalized = normalize_roi_rect(rect, self.frame.width, self.frame.height)
        if normalized is not None:
            self.requested = normalized
            self.whole = False
            self.exclude()

    def footer_changed(self):
        self.owner.save_footer_option(parent=self.window)
        self.exclude()

    def crop_changed(self):
        self.owner.save_crop_option(parent=self.window)
        self.exclude()

    def all_pixels(self):
        if self.frame is not None and not self.busy:
            self.whole = True
            self.requested = None
            self.exclude()

    def exclude(self):
        if self.frame is None or self.busy:
            return
        self.run_button.configure(state="disabled")
        self.rect = None
        self.canvas.set_roi_rect(None)
        try:
            rect, note = _plan_roi(
                self.frame, self.requested, self.owner.exclude_footer_var.get(), self.owner.crop_var.get()
            )
        except ValueError as exc:
            self.coords.set(str(exc))
            self.status.set("영역 다시 지정")
            return
        if self.requested is None and (rect is not None or self.owner.crop_var.get()):
            self.whole = True
        if not self.whole and rect is None:
            self.coords.set("영역 미지정 · 직접 드래그하거나 전체 영역을 선택하세요.")
            return
        self.rect = rect or (0, 0, self.frame.width, self.frame.height)
        self.canvas.set_roi_rect(self.rect)
        x, y, r, b = self.rect
        kind = "사진별 전체 영역" if self.whole else "공통 영역"
        self.coords.set(kind + "    " + _roi_line(self.rect, note))
        self.run_button.configure(state="normal")
        self.status.set(f"{len(self.paths)}장 · 영역 지정 완료 · 분석 실행 대기")

    def details(self, event=None):
        sel = self.tree.selection()
        row = self.rows.get(int(sel[0])) if len(sel) == 1 else None
        ready = not self.busy
        if self._compared is not None and sel != (str(self._compared),):
            self._clear_comparison()
        if self._compared is not None:
            values = "   ".join(f"{n} {p:.3f}%" for n, p in zip(self.settings["names"], row[1]))
            self.compare_info.set(f"{self._compared + 1}. {self.paths[self._compared].name}    {values}")
        self.compare_button.configure(state="normal" if ready and row and row[1] else "disabled")
        eligible = ready and self._compared is not None and row.reviewable
        self.review_button.configure(
            text="승인 취소" if group_approved(row) else "검토 승인",
            state="normal" if eligible else "disabled",
        )
        if sel:
            i = int(sel[0])
            row = self.rows.get(i, ("대기",))
            details = f" · 밝기 보정 {row[5]} · 영역 {row[4]}" if len(row) > 4 else ""
            if len(row) > 7 and row[7] != "꺼짐":
                details += " · " + row[7]
            if len(row) > 8 and row[8]:
                details += " · 추정 근거 " + row[8]
            self.detail_line.set(str(self.paths[i]) + "    " + group_label(row) + details)

    def review_selected(self):
        sel = self.tree.selection()
        if len(sel) != 1 or self.busy:
            return
        i = int(sel[0])
        row = self.rows.get(i)
        if self._compared != i or not getattr(row, "reviewable", False):
            return
        if not confirm_review(
            self.window,
            self.paths[i].name,
            row.label,
            self.settings["names"],
            row.percentages,
            row.bounds,
            row.approved,
        ):
            return
        self.rows[i] = row._replace(approved=not row.approved)
        self.saved = False
        self.tree.item(str(i), values=self.values(i), tags=("attention" if row.approved else "approved",))
        self.details()
        self.update_summary()
        self.status.set(
            "승인 취소 · 기본 제외" if row.approved else "검토 승인 · 기본 포함 · 변경 사항 미저장"
        )

    def run(self):
        if self.busy or self.rect is None:
            return
        if self.rows and not messagebox.askyesno(
            "다시 분석", "이 창의 이전 결과를 새 분석으로 교체할까요?", parent=self.window
        ):
            return
        a = self.owner
        kind = a._filter_var.get()
        settings = dict(
            footer=bool(a.exclude_footer_var.get()),
            whole=self.whole,
            crop=bool(a.crop_var.get()),
            kind=kind,
            measure=bool(a._for_measure.get()),
            strength=a._strength_value(kind) if kind in SHORT else None,
            passes=int(a._pass_var.get()) if kind == GUIDED else None,
            amount=float(a._boost_var.get()) if kind in SHORT else None,
            balance=bool(a._balance_var.get()),
            options=a._boundary_options(batch=True),
            white=bool(a.white_mask_var.get()),
            gray=bool(a.gray_mask_var.get()),
            radius=max(1, min(20, a._safe_int_from_var(a.gray_mask_radius_var, 3))),
            names=a._class_names(),
            colors=a._class_colors(),
            cache=self.cache,
            cache_images=bool(a.attach_analysis_images_var.get()),
            tiff_limit=a.tiff_limit,
            gray_pairs=bool(a.gray_mask_var.get() and a.gray_pairs_var.get()),
        )
        parallel = _batch_workers(len(self.paths))
        try:
            pool = _start_pool(parallel)
        except (RuntimeError, OSError, MemoryError) as exc:
            self.status.set(f"일괄 분석 시작 실패 · 기존 결과 유지 · {exc}")
            return
        self.parallel, self.pool = parallel, pool
        self.slots = _ImageSlots(parallel)
        self._dispatch_error = None
        self.settings = settings
        self.reset()
        self.saved = False
        self.used_rect = self.requested or self.rect
        self.cancelled = Event()
        self.running = True
        self.index = 0
        self.progress["value"] = 0
        self.attach.state(["disabled"])
        self._lock_region(True)
        self.stop_button.configure(state="normal")
        self.tabs.select(1)
        self.pending = {}
        self.poll()

    def poll(self):
        # Only Tk updates the table. Jobs carry their original index even on error/cancel.
        for i, (future, _) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[i]
            try:
                row = future.result()
            except CancelledError:
                row = ("중단", None, None, "")
            except Exception as exc:
                row = ("건너뜀 · " + str(exc), None, None, "")
            self.rows[i] = row
            self.tree.item(str(i), values=self.values(i), tags=() if row[0] == "완료" else ("attention",))
        self.progress["value"] = len(self.rows)
        while (
            not self.cancelled.is_set()
            and self.index < len(self.paths)
            and len(self.pending) < self.parallel
        ):
            i = self.index
            count = [0]
            try:
                future = self.pool.submit(
                    self.slots.measure,
                    self.paths[i],
                    self.used_rect,
                    self.settings,
                    self.cancelled,
                    lambda n, c=count: c.__setitem__(0, n),
                )
            except (RuntimeError, OSError, MemoryError) as exc:
                self._dispatch_error = str(exc) or type(exc).__name__
                self.cancelled.set()
                break
            self.pending[i] = (future, count)
            self.index += 1
            self.tree.set(str(i), 5, "분석 중")
            self.tree.see(str(i))
        if not self.pending:
            self.pool.shutdown(wait=False)
            self.rows = dict(sorted(self.rows.items()))
            self.finish()
            return
        i = min(self.pending)
        n = self.pending[i][1][0]
        title = "중단 중" if self.cancelled.is_set() else f"{len(self.pending)}장 처리 중"
        self.status.set(
            f"{len(self.rows)} / {len(self.paths)} 완료  ·  {title}  ·  {self.paths[i].name[:26]}"
            + (f"  ·  후보 {n}/{GRID_SIZE}" if n else "")
        )
        self.window.after(30, self.poll)

    def values(self, i):
        return group_values(i, self.paths, self.rows)

    def finish(self):
        self.running = False
        self.attach.state(["!disabled"])
        self._lock_region(False)
        self.stop_button.configure(state="disabled")
        self.save_button.configure(state="normal")
        for i in range(self.index, len(self.paths)):
            self.tree.set(str(i), 5, "미실행")
        stats = self.update_summary()
        self.details()
        text = "중단" if self.cancelled.is_set() else "완료"
        if self._dispatch_error:
            text = "작업 시작 오류 · " + self._dispatch_error
        cut = sum(len(r) > 7 and r[7].startswith("자동 크롭") for r in self.rows.values())
        self.status.set(
            f"{text} · 분율 {stats.measured}장 / 전체 {len(self.paths)}장"
            + (f" · 외곽 크롭 {cut}장" if self.settings["crop"] else "")
        )
        if stats.measured > stats.count and not self.tree.selection():
            self.detail_line.set(
                "검토할 사진 한 장을 선택하세요. 보류 및 자동 경계 실패는 승인할 수 없습니다."
            )
        self.tabs.select(1)
        if self.closing:
            self.close()

    def update_summary(self):
        stats = group_summary(self.rows, len(self.paths))
        mean_text = (
            "기본 평균    "
            + "    ".join(f"{k} {p:.3f}%" for k, p in zip(self.settings["names"], stats.rows[0][1:]))
            if stats.count
            else "기본 평균 없음"
        )
        self.summary.set(mean_text + "    |    " + stats.scope)
        return stats

    def stop(self):
        if self._compare_stop:
            self._compare_stop.set()
            return
        if self.saving and self._replaying:
            if self._export_step[0] is not None:
                self._export_stop.set()
                self.stop_button.configure(state="disabled")
                self.status.set("첨부 생성 중단 요청 · 현재 연산이 끝날 때까지 기다립니다.")
            return
        if self.running:
            self.cancelled.set()
            self.status.set("중단 요청 · 진행 중인 계산을 마치는 중입니다.")
            self.stop_button.configure(state="disabled")

    def escape(self, event):
        if self.busy:
            self.stop()
        elif self.tabs.index("current") == 2:
            self.tabs.select(1)
        elif self.tabs.index("current") == 0:
            self.preview()
        return "break"

    def close(self):
        if self._compare_stop:
            self.closing = True
            self._compare_stop.set()
            return
        if self.saving:
            self.closing = True
            self.status.set("저장이 완료되면 닫습니다.")
            return
        if self.running:
            self.closing = True
            self.stop()
            return
        if self.rows and not getattr(self, "saved", False):
            answer = messagebox.askyesnocancel(
                "일괄 분석", "닫기 전에 사진별 분율을 저장할까요?", parent=self.window
            )
            if answer:
                self.closing = True
                if self.save():
                    return
            if answer is not False:
                self.closing = False
                self.on_closed = None
                return
        self.cache.close()
        self.windows.detach()
        self.owner._group_dialog = None
        self.window.destroy()
        changed = (
            self.initial_footer != self.owner.exclude_footer_var.get()
            or self.initial_crop != self.owner.crop_var.get()
        )
        # The pending parent close may still be cancelled by an unsaved-results prompt.
        if changed:
            self.owner.apply_roi_options()
        if self.on_closed is not None:
            self.owner.root.after_idle(self.on_closed)

    def save(self):
        if self.busy or not self.rows:
            return False
        file = filedialog.asksaveasfilename(
            parent=self.window,
            title="사진별 분율 저장",
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx")],
            initialfile="SEM_일괄분석",
        )
        if not file:
            return False
        path = Path(file)
        if self.busy:
            return False
        attach = bool(self.owner.attach_analysis_images_var.get())
        report = GroupReport(self.paths, self.headers, self.settings, self.rows)
        self.saving = True
        self.details()
        self.saved = False
        self._lock_region(True)
        self.save_button.configure(state="disabled")
        self.attach.state(["disabled"])
        self._export_stop = Event()
        self._export_step = [0]
        self._replaying = attach and not self.settings["cache_images"]
        self.status.set("엑셀 저장 및 검증 중…")
        if self._replaying:
            self.stop_button.configure(state="normal")
            total = sum(row[1] is not None for row in self.rows.values())
            self.progress.configure(maximum=max(1, total), value=0)

            def update_status():
                if not self.saving or self._export_stop.is_set():
                    return
                n = self._export_step[0]
                if n is None:
                    self.stop_button.configure(state="disabled")
                    self.progress.configure(value=total)
                    self.status.set("엑셀 저장 및 검증 중…")
                    return
                self.progress.configure(value=n)
                self.status.set(f"원본에서 첨부용 사진 다시 생성 중 · {n} / {total}장")
                self._export_poll = self.window.after(150, update_status)

            update_status()

        def complete(error):
            if self._replaying:
                self.window.after_cancel(self._export_poll)
                self.progress.configure(maximum=len(self.paths), value=len(self.rows))
            self.saving = False
            self.details()
            self.stop_button.configure(state="disabled")
            self.attach.state(["!disabled"])
            self.save_button.configure(state="normal")
            self._lock_region(False)
            if error is not None:
                self.closing = False
                self.on_closed = None
                if isinstance(error, CancelledError):
                    self.status.set("첨부 생성 중단 · 분석 결과는 유지됩니다.")
                    return
                self.status.set("저장 실패 · 분석 결과는 유지됩니다.")
                messagebox.showerror("결과 저장 오류", str(error), parent=self.window)
                return
            self.saved = True
            self.status.set("저장 완료 · " + path.name)
            if self.closing:
                self.close()

        run_export(
            self.window,
            lambda: report.write(
                path, attach, stop=self._export_stop, progress=lambda n: self._export_step.__setitem__(0, n)
            ),
            complete,
        )
        return True
