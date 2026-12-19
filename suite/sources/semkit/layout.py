from __future__ import annotations

import tkinter as tk
from tkinter import font, ttk

from semkit.canvas import HistogramCanvas, ImageCanvas
from semkit.design import (
    ACCENTS,
    BLUE,
    FONT,
    INK,
    LINE,
    MUTED,
    SEA,
    TINTS,
    WHITE,
    action,
    apply_styles,
    caption,
    divider,
    info,
    marked,
)
from semkit.images import TIFF_LIMITS
from semkit.kernel import engine_status
from semkit.reports import can_review, reviewed


class Layout:
    def _build_styles(self):
        apply_styles(self.root)

    def _build_ui(self):
        self._build_preprocessing()
        self._build_toolbar()
        foot = ttk.Frame(self.root, style="Page.TFrame", padding=(16, 4, 16, 8))
        foot.pack(side="bottom", fill="x")
        self._engine_label = ttk.Label(foot, text=engine_status(), style="Foot.TLabel")
        self._engine_label.pack(side="right", padx=(12, 0))
        ttk.Label(foot, textvariable=self.status_var, style="Foot.TLabel", anchor="w", width=1).pack(
            side="left", fill="x", expand=True
        )
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=14, pady=(12, 5))
        left = ttk.Frame(body, style="Page.TFrame", width=760)
        right = ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=0)
        self.main_pane = body
        self._make_viewers(left)
        self._make_results(left)
        self._make_settings(right)
        self._make_filter_widgets()
        self._filter_controls()
        self._setup_drag_and_drop()
        self._status_feedback()
        self.status_var.trace_add("write", self._status_feedback)
        self._selection_line.trace_add("write", self._status_feedback)

        def sidebar_width(event):
            if event.widget != body or event.width < 550:
                return
            desired = min(
                round(event.width * 0.40),
                max(334, min(416, round(event.width * 0.26)), right.winfo_reqwidth()),
            )
            body.sashpos(0, event.width - desired - 10)

        body.bind("<Configure>", sidebar_width, add="+")
        if not hasattr(self.root, "tool_key"):
            self.root.bind("<Control-o>", lambda e: self.open_image() if self._group_dialog is None else None)

    def _build_toolbar(self):
        bar = ttk.Frame(self.root, padding=(12, 10))
        bar.pack(fill="x")
        self._bar = bar
        inputs = ttk.Frame(bar)
        outputs = ttk.Frame(bar)
        inputs.grid(row=0, column=0, sticky="w")
        outputs.grid(row=0, column=1, sticky="e")
        bar.columnconfigure(1, weight=1)

        def fit_toolbar(event):
            compact = event.width < inputs.winfo_reqwidth() + outputs.winfo_reqwidth() + 28
            if int(outputs.grid_info()["row"]) != int(compact):
                if compact:
                    outputs.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
                else:
                    outputs.grid(row=0, column=1, columnspan=1, sticky="e", pady=0)

        bar.bind("<Configure>", fit_toolbar, add="+")
        brand = marked(ttk.Label(inputs, text="  SEM 분석기", style="Wordmark.TLabel"), "logo", BLUE, 34)
        brand.pack(side="left", padx=(0, 12))
        ttk.Separator(inputs, orient="vertical").pack(side="left", fill="y", padx=(0, 10), pady=4)
        action(inputs, "이미지 열기", self.open_image, "folder").pack(side="left", padx=(0, 8))
        action(inputs, "분석 실행", self.start_analysis, "play", "SEM.Accent.TButton").pack(side="left")
        self.stop_button = action(inputs, "중단", self.stop_analysis, "stop")
        self.stop_button.pack(side="left", padx=8)
        action(outputs, "XLSX 저장", self.save_xlsx, "download", "Soft.TButton").pack(side="right")
        action(outputs, "이미지 저장", self.save_segmented_preview, "photo").pack(side="right", padx=8)
        action(outputs, "결과 복사", self.copy_results, "copy").pack(side="right")
        self.attach_button = ttk.Checkbutton(
            outputs, text="분석사진 첨부", variable=self.attach_analysis_images_var
        )
        self.attach_button.pack(side="right", padx=8)
        tk.Frame(self.root, background=LINE, height=1).pack(fill="x")

    def _status_feedback(self, *_):
        # The source of truth is the active job, not text in the progress label.
        self.stop_button.state(["!disabled"] if self.is_busy else ["disabled"])
        canvas = self.segmented_canvas
        if canvas.image is not None:
            return
        if self._filter_job is not None:
            tag = "전처리 중"
            prompt = "상 경계를 계산하고 있습니다"
            detail = self._selection_line.get()
        elif self._analysis_future is not None or self._threshold_after_id is not None:
            tag = "분석 중"
            prompt = "상별 면적을 계산하고 있습니다"
            detail = "계산이 끝나면 분율이 표시됩니다"
        else:
            tag = "분석 대기"
            prompt = "분석 결과를 기다리고 있습니다"
            detail = "분류된 상을 이곳에서 확인합니다"
        if (canvas.waiting_text, canvas.waiting_detail) != (prompt, detail):
            self._status_tag.configure(text=tag, background="#EAF1FF", foreground=BLUE)
            canvas.waiting_text, canvas.waiting_detail = prompt, detail
            canvas.refresh()

    def _make_viewers(self, left):
        header = ttk.Frame(left, padding=(13, 7))
        header.pack(fill="x")
        self._file_label = ttk.Label(header, text="이미지 비교", style="SEM.Title.TLabel", width=1)
        self._file_label.pack(side="left", fill="x", expand=True)
        self._sync_button = ttk.Checkbutton(
            header, text="화면 동기화", variable=self.sync_view_var, command=self._on_sync_view_toggled
        )
        self._sync_button.pack(side="right")
        self._view_controls = header
        previews = ttk.Panedwindow(left, orient="horizontal")
        previews.pack(fill="both", expand=True, pady=(1, 0))
        self.original_canvas = ImageCanvas(
            previews,
            "입력 영상",
            click_callback=self.on_original_image_click,
            view_callback=self._on_canvas_view_changed,
            rect_callback=self.on_roi_selected,
        )
        self.segmented_canvas = ImageCanvas(previews, "분석 결과", view_callback=self._on_canvas_view_changed)
        self.original_canvas.on_open = self.open_image
        previews.add(self.original_canvas, weight=1)
        previews.add(self.segmented_canvas, weight=1)
        self.original_canvas.sync_peer = self.segmented_canvas
        self.segmented_canvas.sync_peer = self.original_canvas
        self.original_canvas.sync_flag = self.segmented_canvas.sync_flag = self.sync_view_var
        self._preview_pane = previews
        bottom = ttk.Frame(left, padding=(12, 6))
        bottom.pack(side="bottom", fill="x", before=previews)
        self._status_tag = ttk.Label(bottom, style="Small.TLabel", text="분석 대기", padding=(7, 3))
        self._status_tag.pack(side="left", padx=(0, 8))
        self._context_text = ttk.Label(
            bottom, textvariable=self.image_info_var, style="Small.TLabel", width=1
        )
        self._context_text.pack(side="left", fill="x", expand=True)
        self._selection_header = bottom

    def _make_settings(self, right):
        top = ttk.Frame(right, padding=(16, 12, 14, 9))
        top.pack(fill="x")
        marked(ttk.Label(top, text="  분석 설정", style="Heading.TLabel"), "settings", BLUE, 19).pack(
            side="left"
        )
        self._settings_header = top
        tabs = ttk.Notebook(right)
        self.settings_tabs = tabs
        tabs.pack(fill="both", expand=True, padx=4)
        self._panels = []
        for name in ["전처리", "경계값", "보정 · 표시"]:
            host = ttk.Frame(tabs)
            tabs.add(host, text=name)
            host.columnconfigure(0, weight=1)
            host.rowconfigure(0, weight=1)
            viewport = tk.Canvas(host, width=302, height=100, highlightthickness=0, bg=WHITE)
            vs = ttk.Scrollbar(host, orient="vertical", command=viewport.yview)
            hs = ttk.Scrollbar(host, orient="horizontal", command=viewport.xview)
            viewport.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
            viewport.grid(row=0, column=0, sticky="nsew")
            vs.grid(row=0, column=1, sticky="ns")
            hs.grid(row=1, column=0, sticky="ew")
            content = ttk.Frame(viewport, padding=(12, 13, 9, 12))
            win = viewport.create_window(0, 0, window=content, anchor="nw")

            def resize(e, c=viewport, frame=content, win=win, hs=hs, vs=vs):
                if c.winfo_width() < 2:
                    return
                wide = frame.winfo_reqwidth() > c.winfo_width()
                if wide:
                    hs.grid()
                else:
                    hs.grid_remove()
                c.itemconfigure(win, width=max(c.winfo_width(), frame.winfo_reqwidth()))
                c.configure(scrollregion=c.bbox("all"))
                # Keep a stable content width as descriptions wrap.
                vs.state(["disabled" if frame.winfo_reqheight() <= c.winfo_height() else "!disabled"])

            viewport.bind("<Configure>", resize)
            content.bind("<Configure>", resize)
            self._panels.append((content, viewport))
        self._pre_tab, self.threshold_frame, self._mask_tab = [p[0] for p in self._panels]
        self._threshold_controls()
        self._mask_controls()

    def _bind_panel_wheels(self):
        def bind_panel(widget, viewport):
            def wheel(event):
                viewport.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return "break"

            widget.bind("<MouseWheel>", wheel)
            for child in widget.winfo_children():
                bind_panel(child, viewport)

        for _, view in self._panels:
            bind_panel(view, view)

    def _threshold_controls(self):
        frame = self.threshold_frame
        head = caption(frame, "분류 경계")
        action(head, "자동 설정", self.apply_valley_thresholds, kind="Compact.TButton").pack(side="right")
        for side, label, variable, slider in (
            ("dark", "어두운 경계", self.dark_threshold_var, self.dark_slider_var),
            ("bright", "밝은 경계", self.bright_threshold_var, self.bright_slider_var),
        ):
            row = ttk.Frame(frame)
            row.pack(fill="x")
            ttk.Label(row, text=label).pack(side="left")
            action(
                row, "+1", lambda k=side: self.adjust_threshold(k, 1), kind="Compact.TButton", width=3
            ).pack(side="right")
            ttk.Entry(row, width=7, justify="center", textvariable=variable).pack(side="right", padx=4)
            action(
                row, "−1", lambda k=side: self.adjust_threshold(k, -1), kind="Compact.TButton", width=3
            ).pack(side="right")
            scale = ttk.Scale(
                frame,
                from_=0,
                to=255,
                orient="horizontal",
                variable=slider,
                command=lambda v, k=side: self._on_threshold_slider_changed(k, v),
            )
            scale.pack(fill="x", pady=(6, 13))
            setattr(self, side + "_scale", scale)
        info(frame, self.valley_value_var)
        self.threshold_picker_button = action(frame, "밝기 스포이드", self.toggle_threshold_picker)
        self.threshold_picker_button.pack(fill="x", pady=(10, 3))
        info(frame, self.pixel_probe_var)
        divider(frame)
        self.histogram_canvas = HistogramCanvas(frame)
        self.histogram_canvas.pack(fill="x")
        info(frame, self._ref_label)
        info(frame, self._pre_info)
        divider(frame)
        caption(frame, "16비트 TIFF 분석 상한")
        self.tiff_combo = ttk.Combobox(
            frame, textvariable=self.tiff_limit_var, values=tuple(TIFF_LIMITS), state="readonly", width=15
        )
        self.tiff_combo.pack(fill="x")
        self.tiff_combo.bind("<<ComboboxSelected>>", self.change_tiff_limit)
        ttk.Label(
            frame,
            text="원본 계조로 측정 · 자동 경계 256구간\n일괄 분석에도 같은 상한을 적용합니다.",
            style="Small.TLabel",
        ).pack(anchor="w", pady=5)

    def _mask_controls(self):
        frm = self._mask_tab
        head = caption(frm, "경계 보정")
        action(head, "모두 적용", self.apply_all_corrections_and_masks, kind="Compact.TButton").pack(
            side="right"
        )

        def option(text, var, field=None, low=0, high=30, label=""):
            row = ttk.Frame(frm)
            row.pack(fill="x", pady=2)
            ttk.Checkbutton(row, text=text, variable=var).pack(side="left")
            if field is not None:
                ttk.Spinbox(row, from_=low, to=high, width=4, textvariable=field).pack(side="right")
                ttk.Label(row, text=label, style="Small.TLabel").pack(side="right", padx=4)

        option("암부 기울기 보정", self.dark_rise_boundary_correction_var)
        option(
            "밝은 경계 고립 보정",
            self.isolated_boundary_correction_var,
            self.bright_isolated_correction_radius_var,
            label="범위 ±",
        )
        divider(frm)
        caption(frm, "마스크")
        option("흰색 마스크", self.white_mask_var)
        option("회색 마스크", self.gray_mask_var, self.gray_mask_radius_var, 1, 20, "반경 px")
        self._pair_check = ttk.Checkbutton(
            frm, text="회색 마스크 · 2픽셀까지", variable=self.gray_pairs_var, state="disabled"
        )
        self._pair_check.pack(anchor="w", padx=(22, 0))
        option("마스크 적용 후 2차 경계 설정", self.mask_second_boundary_var)
        ttk.Label(
            frm,
            text="모두 적용은 경계 보정과 기본 마스크를 함께 켭니다.",
            style="Small.TLabel",
            wraplength=264,
        ).pack(anchor="w", pady=(7, 0))
        divider(frm)
        caption(frm, "상 이름과 표시색")
        self.class_settings_frame = ttk.Frame(frm)
        self.class_settings_frame.pack(fill="x")
        for idx, var in enumerate(self.class_name_vars):
            row = ttk.Frame(self.class_settings_frame)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=str(idx + 1), style="Small.TLabel").pack(side="left", padx=(0, 8))
            visible = ttk.Checkbutton(
                row,
                text="표시",
                variable=self.class_visible_vars[idx],
                command=self._on_class_visibility_changed,
            )
            visible.pack(side="right")
            self.class_visibility_buttons.append(visible)
            color = tk.Button(
                row,
                width=8,
                relief="flat",
                font=("Consolas", 10),
                cursor="hand2",
                highlightthickness=1,
                highlightbackground=LINE,
                command=lambda i=idx: self.choose_class_color(i),
            )
            color.pack(side="right", padx=8)
            self.class_color_buttons.append(color)
            ttk.Entry(row, textvariable=var, width=7).pack(side="left", fill="x", expand=True)
        self._refresh_class_color_buttons()
        ttk.Label(
            frm,
            text="표시를 꺼도 분율과 저장 이미지에는 세 상이 모두 포함됩니다.",
            style="Small.TLabel",
            wraplength=264,
        ).pack(anchor="w", pady=(9, 0))

    def _make_filter_widgets(self):
        from semkit.filters import BEST, GUIDE_PASSES, SHORT
        from semkit.optimizer import NLM_LEVELS, SHARP_LEVELS

        self._compare_btn = ttk.Checkbutton(
            self._view_controls,
            text="왼쪽 원본 보기",
            variable=self._view_raw,
            command=self._refresh_view_only,
            state="disabled",
        )
        self._compare_btn.pack(side="right", padx=(0, 12))
        self._score_button = action(
            self._selection_header,
            "평가 상세",
            self._selection_detail,
            kind="Compact.TButton",
            state="disabled",
        )
        self._score_button.pack(side="right", padx=(8, 0))
        self._reset_btn = action(self._settings_header, "전처리 초기화", self._reset_pre, kind="Mini.TButton")
        self._reset_btn.pack(side="right")
        panel = self._pre_tab
        caption(panel, "분석 영역")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(0, 7))
        self.roi_button = action(row, "영역 지정", self.toggle_roi_selection, "crop", "Soft.TButton")
        self.roi_button.pack(side="left", fill="x", expand=True, padx=(0, 6))
        action(row, "영역 해제", self.clear_roi).pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(
            panel, text="하단 SEM 정보 띠 제외", variable=self.exclude_footer_var, command=self.exclude_footer
        ).pack(anchor="w", pady=1)
        self.crop_button = ttk.Checkbutton(
            panel, text="검은 외곽 자동 크롭", variable=self.crop_var, command=self.change_crop
        )
        self.crop_button.pack(anchor="w", pady=1)
        info(panel, self.roi_info_var)
        divider(panel)
        caption(panel, "전처리 방식")

        def choice(parent, var, values, width=5):
            c = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
            c.bind("<<ComboboxSelected>>", self._on_filter)
            return c

        self._kind_combo = choice(panel, self._filter_var, (BEST, *SHORT, "끔"), 17)
        self._kind_combo.pack(fill="x", pady=(0, 8))
        self._parameters = ttk.Frame(panel)
        self._parameters.pack(fill="x", pady=(0, 6))
        for idx, (label, var, values, attr) in enumerate(
            (
                ("강도", self._noise_var, NLM_LEVELS, "_h_combo"),
                ("반복", self._pass_var, GUIDE_PASSES, "_pass_combo"),
                ("선명화", self._boost_var, SHARP_LEVELS, "_boost_combo"),
            )
        ):
            self._parameters.columnconfigure(idx, weight=1, uniform="param")
            ttk.Label(self._parameters, text=label, style="Small.TLabel").grid(
                row=0, column=idx, sticky="w", pady=(0, 4)
            )
            control = choice(self._parameters, var, tuple(map(str, values)), 4)
            control.grid(row=1, column=idx, sticky="ew", padx=(0, 6 if idx != 2 else 0))
            setattr(self, attr, control)
        self._measure_check = ttk.Checkbutton(
            panel, text="전처리를 분석에도 적용", variable=self._for_measure, command=self._on_filter
        )
        self._balance_button = ttk.Checkbutton(
            panel, text="위치별 밝기 보정", variable=self._balance_var, command=self._on_filter
        )
        self._highlight_check = ttk.Checkbutton(panel, text="고명도 보조", variable=self.highlights_var)
        self._restore_check = ttk.Checkbutton(
            panel, text="흐린 영상 미세 복원", variable=self.restore_details_var, command=self._on_filter
        )
        for box in (self._measure_check, self._balance_button, self._highlight_check, self._restore_check):
            box.pack(anchor="w", pady=1)
        self._save_pre_btn = action(
            panel, "전처리 PNG 저장", self._save_prepared, kind="Compact.TButton", state="disabled"
        )
        self._save_pre_btn.pack(fill="x", pady=(8, 0))
        divider(panel)
        caption(panel, "자동 판정")
        self._phase_status = info(panel, self._phase_hint, style="TLabel", pad=0)
        info(panel, self._selection_line, pad=(7, 1))
        self._bind_panel_wheels()

    def _make_results(self, left):
        # A compact summary, detailed table and accumulated results share a single region.
        line_height = font.Font(root=self.root, font=(FONT, 10)).metrics("linespace")
        note = ttk.Notebook(left, height=max(137, 58 + 4 * line_height), width=260)
        self.results_notebook = note
        note.pack(side="bottom", fill="x", pady=(10, 0), before=self._preview_pane)
        overview = ttk.Frame(note, padding=(12, 6, 12, 10))
        batch = ttk.Frame(note, padding=(10, 5))
        detail = ttk.Frame(note, padding=(8, 4))
        note.add(overview, text="면적 분율")
        note.add(batch, text="누적 결과")
        note.add(detail, text="상세 수치")
        self._result_head = ttk.Frame(overview)
        self._result_head.pack(fill="x", pady=(0, 6))
        self._result_note = ttk.Label(
            self._result_head, style="Small.TLabel", text="각 상의 면적 비율을 표시합니다.", width=1
        )
        self._result_note.pack(side="left", fill="x", expand=True)
        action(
            self._result_head, "현재 결과 누적", self.add_current_result_to_batch, "plus", "Compact.TButton"
        ).pack(side="right")
        self.review_button = action(
            self._result_head, "검토 승인", self.review_result, kind="Compact.TButton", state="disabled"
        )
        self.review_button.pack(side="right", padx=(0, 5))
        grid = ttk.Frame(overview)
        grid.pack(fill="both", expand=True)
        grid.rowconfigure(0, weight=1)
        self._cards = []
        for i in range(3):
            grid.columnconfigure(i, weight=1, uniform="phase")
            card = tk.Frame(grid, bg=TINTS[i], padx=13, pady=7)
            card.grid(row=0, column=i, sticky="nsew", padx=(0, 8 if i != 2 else 0))
            card.grid_propagate(False)
            card.columnconfigure(0, weight=1)
            name = tk.Label(
                card,
                width=1,
                anchor="w",
                font=(FONT, 10, "bold"),
                textvariable=self.class_name_vars[i],
                fg=ACCENTS[i],
                bg=TINTS[i],
            )
            name.grid(row=0, column=0, sticky="ew")
            swatch = tk.Canvas(card, width=13, height=13, bg=TINTS[i], highlightthickness=0)
            swatch.grid(row=0, column=1, sticky="e")
            pct = tk.Label(card, text="—", anchor="w", bg=TINTS[i], fg=INK, font=("Segoe UI", 18, "bold"))
            pct.grid(row=1, column=0, columnspan=2, sticky="w")
            chart = tk.Canvas(card, width=1, height=5, highlightthickness=0, bg=TINTS[i])
            chart.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
            chart.bind("<Configure>", lambda e, idx=i: self._draw_fraction(idx))
            self._cards.append((swatch, pct, chart))
        self._draw_results([])
        self._make_table_widgets(detail, batch)

    def _draw_fraction(self, i):
        swatch, pct, chart = self._cards[i]
        color = self._rgb_to_hex(self.class_colors[i])
        swatch.delete("all")
        swatch.create_oval(
            1, 1, 12, 12, fill=color, outline="#B9CADB" if sum(self.class_colors[i]) > 630 else color
        )
        w = chart.winfo_width()
        chart.delete("all")
        chart.create_rectangle(0, 0, w, 5, fill="#DCE6F1", outline="")
        if i < len(self.results) and self.results[i].percent > 0:
            chart.create_rectangle(
                0, 0, max(1, w * self.results[i].percent / 100), 5, fill=ACCENTS[i], outline=""
            )

    def _draw_results(self, results):
        if not hasattr(self, "_cards"):
            return
        for i, (_, pct, _) in enumerate(self._cards):
            pct.configure(text=f"{results[i].percent:.3f}%" if results else "—")
            self._draw_fraction(i)
        quality = self._quality_label() if results else ""
        row = self._snapshot if results else None
        approved = bool(row and reviewed(row))
        self.review_button.configure(
            text="승인 취소" if approved else "검토 승인",
            state="normal" if row and can_review(row) else "disabled",
        )
        caution = quality in ("검토 필요", "경계 근접") and not approved
        label = quality if caution else "측정 완료" if results else "분석 대기"
        self._status_tag.configure(
            text="검토 승인" if approved else label,
            background="#FFF1D7" if caution else "#E2F7F0" if results else "#EFF3F9",
            foreground="#9D5600" if caution else SEA if results else MUTED,
        )
        if results:
            reason = self._phase_advice() if caution or approved else ""
            total = sum(item.pixels for item in results)
            note = (
                reason
                if reason
                else f"분석 면적  {total:,} px   ·   어두운 영역에는 기공이나 입자 탈락부가 포함될 수 있습니다."
            )
        else:
            note = "각 상의 면적 비율을 표시합니다."
        self._result_note.configure(text=note, foreground="#9D5600" if caution else MUTED)

    def _make_table_widgets(self, detail, batch):
        def table(parent, columns, titles, widths, multi=False):
            pane = ttk.Frame(parent)
            pane.pack(fill="both", expand=True)
            tree = ttk.Treeview(
                pane, columns=columns, show="headings", selectmode="extended" if multi else "browse", height=3
            )
            for key, title, width in zip(columns, titles, widths):
                tree.heading(key, text=title)
                tree.column(key, width=width, anchor="e" if key in ("percent", "pixels") else "w")
            y = ttk.Scrollbar(pane, orient="vertical", command=tree.yview)
            x = ttk.Scrollbar(pane, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=y.set, xscrollcommand=x.set)
            tree.grid(row=0, column=0, sticky="nsew")
            y.grid(row=0, column=1, sticky="ns")
            x.grid(row=1, column=0, sticky="ew")
            pane.rowconfigure(0, weight=1)
            pane.columnconfigure(0, weight=1)
            return tree

        self.result_tree = table(
            detail,
            ("name", "color", "pixels", "percent", "rule"),
            ("구분", "표시색", "픽셀 수", "면적비", "분류 기준"),
            (88, 75, 96, 84, 240),
        )
        row = ttk.Frame(batch)
        row.pack(fill="x", pady=(1, 7))
        for label, fn in (
            ("현재 결과 누적", self.add_current_result_to_batch),
            ("승인 / 취소", lambda: self.review_result(accumulated=True)),
            ("선택 삭제", self.delete_selected_batch_results),
            ("누적 초기화", self.clear_batch_results),
            ("누적 XLSX 저장", self.save_batch_xlsx),
        ):
            action(row, label, fn, kind="Compact.TButton").pack(side="left", padx=(0, 4))
        ttk.Label(row, textvariable=self.batch_summary_var, style="Small.TLabel", width=1, anchor="e").pack(
            side="right", fill="x", expand=True
        )
        self.batch_tree = table(batch, ("file", "a", "b", "c"), (), (), True)
        self.refresh_batch_tree()
