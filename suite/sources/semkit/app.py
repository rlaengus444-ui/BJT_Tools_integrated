from __future__ import annotations

import logging
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from weakref import WeakSet

import numpy as np
from PIL import Image

from semkit.analysis_ui import (
    AnalysisControls,
)
from semkit.canvas import (
    ImageCanvas,
)
from semkit.config import (
    APP_TITLE,
    DND_FILES,
    SUPPORTED_FILETYPES,
    RegionPreferences,
)
from semkit.group import (
    SEMGroupDialog,
)
from semkit.images import (
    TIFF_LIMITS,
    AnalysisResult,
    ImageData,
    _plan_roi,
    _roi_line,
    format_dpi,
    load_image_preserve_depth,
    normalize_roi_rect,
    raw_to_gray_native,
    sample_raw_median,
)
from semkit.layout import (
    Layout,
)
from semkit.preview import (
    PreviewControls,
)
from semkit.results import (
    ResultControls,
)
from semkit.storage import (
    ImageCache,
)


class ColorAreaAnalyzerApp(Layout, PreviewControls, AnalysisControls, ResultControls):
    def __init__(self, root: tk.Tk, *, settings_dir: Path | None = None):
        self.root = root
        self.root.title(APP_TITLE)
        if not hasattr(root, "tool_key"):
            width = min(1640, root.winfo_screenwidth() - 48)
            height = min(960, root.winfo_screenheight() - 110)
            self.root.geometry(f"{width}x{height}")
            # Leave space for both viewports when the toolbar wraps at higher DPI.
            scale = max(0.0, self.root.winfo_fpixels("1i") / 96 - 1)
            self.root.minsize(min(1080 + round(scale * 280), width), min(640 + round(scale * 224), height))

        self.image_path: Path | None = None
        self.image_data: ImageData | None = None
        self.segmented_rgb8: np.ndarray | None = None
        self.label_mask_uint16: np.ndarray | None = None
        self.results: list[AnalysisResult] = []
        self._group_dialog = None
        self._batch_dirty = False
        self.batch_results: list[dict[str, object]] = []

        self._cache = ImageCache()
        self._closing = self._saving = self._close_after_save = False
        self._suppress_options = False
        self._snapshot = self._analysis_stop = None
        self.highlights_var = tk.BooleanVar(value=False)
        self.restore_details_var = tk.BooleanVar(value=True)
        self.tiff_limit_var = tk.StringVar(value="자동")
        self._last_tiff_limit = "자동"
        self.gray_pairs_var = tk.BooleanVar(value=False)
        self.dark_threshold_var = tk.StringVar(value="110")
        self.bright_threshold_var = tk.StringVar(value="180")
        self.dark_slider_var = tk.DoubleVar(value=110)
        self.bright_slider_var = tk.DoubleVar(value=180)

        self.valley_value_var = tk.StringVar(value="경계 자동설정: 이미지 없음")
        self.dark_rise_boundary_correction_var = tk.BooleanVar(value=False)
        self.isolated_boundary_correction_var = tk.BooleanVar(value=False)
        self.bright_isolated_correction_radius_var = tk.IntVar(value=5)
        self.white_mask_var = tk.BooleanVar(value=False)
        self.gray_mask_var = tk.BooleanVar(value=False)
        self.gray_mask_radius_var = tk.IntVar(value=3)
        self.mask_second_boundary_var = tk.BooleanVar(value=False)
        self.class_name_vars = [
            tk.StringVar(value="C 후보"),
            tk.StringVar(value="SiC 후보"),
            tk.StringVar(value="Si 후보"),
        ]
        self.class_colors: list[tuple[int, int, int]] = [
            (0, 0, 0),
            (128, 128, 128),
            (255, 255, 255),
        ]
        self.class_color_buttons: list[tk.Button] = []
        # 상 표시 여부는 미리보기에만 적용한다. 분류/면적비/저장 데이터는 유지한다.
        self.class_visible_vars = [tk.BooleanVar(value=True) for _ in range(3)]
        self.class_visibility_buttons: list[ttk.Checkbutton] = []
        self.sync_view_var = tk.BooleanVar(value=False)
        self._syncing_canvas_view = False
        self._saved_segmented_view = None
        self.pixel_probe_var = tk.StringVar(value="밝기 스포이드: 대기")
        self.threshold_picker_active = False
        self.threshold_probe_marker: tuple[int, int, int] | None = None
        self._threshold_syncing = False
        self._threshold_after_id: str | None = None
        self._threshold_generation = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sem")
        self._submitted = WeakSet()
        self._analysis_future = None
        self._analysis_poll = None
        self._histogram_counts: np.ndarray | None = None
        self._histogram_base_valley_values: tuple[int, int] | None = None
        self._histogram_valley_values: tuple[int, int] | None = None
        self.roi_rect: tuple[int, int, int, int] | None = None
        self.roi_select_active = False
        self.roi_info_var = tk.StringVar(value="분석 영역: 전체 이미지")
        self.batch_summary_var = tk.StringVar(value="누적 결과: 0개")
        self.attach_analysis_images_var = tk.BooleanVar(value=False)
        self._region_options = RegionPreferences(settings_dir)
        self.exclude_footer_var = tk.BooleanVar(value=self._region_options.read("footer"))
        self.crop_var = tk.BooleanVar(value=self._region_options.read("crop"))
        self._crop_note = "꺼짐"
        self._requested_roi = None
        self._roi_blocked = False

        self.status_var = tk.StringVar(value="이미지 파일을 열어주세요.")
        self.image_info_var = tk.StringVar(value="단일 사진은 자동 분석 · 여러 장은 영역 지정 후 실행")
        self.summary_var = tk.StringVar(value="분석 결과가 여기에 표시됩니다.")

        self._build_styles()
        self._build_ui()
        self._register_threshold_traces()
        if hasattr(root, "tool_key"):
            root.bind_all("<Escape>", self._handle_escape)
        else:
            root.bind("<Escape>", self._handle_escape)
        root.protocol("WM_DELETE_WINDOW", self.close)

    _preferences = (
        "dark_rise_boundary_correction",
        "isolated_boundary_correction",
        "white_mask",
        "gray_mask",
        "mask_second_boundary",
        "sync_view",
        "attach_analysis_images",
        "exclude_footer",
        "crop",
        "highlights",
        "restore_details",
        "gray_pairs",
    )

    def input_state(self):
        settings = {key: bool(getattr(self, key + "_var").get()) for key in self._preferences}
        settings["balance"] = bool(self._balance_var.get())
        settings["measure"] = bool(self._for_measure.get())
        settings["names"] = self._class_names()
        settings["colors"] = [list(rgb) for rgb in self.class_colors]
        settings["gray_radius"] = self._safe_int_from_var(self.gray_mask_radius_var, 3)
        settings["bright_radius"] = self._safe_int_from_var(self.bright_isolated_correction_radius_var, 5)
        return settings

    def restore_input_state(self, settings):
        if not isinstance(settings, dict):
            return
        for key in self._preferences:
            if isinstance(settings.get(key), bool):
                getattr(self, key + "_var").set(settings[key])
        for key, field in (("balance", self._balance_var), ("measure", self._for_measure)):
            if isinstance(settings.get(key), bool):
                field.set(settings[key])
        names = settings.get("names")
        if isinstance(names, list) and len(names) == 3 and all(isinstance(v, str) for v in names):
            for field, value in zip(self.class_name_vars, names):
                field.set(value)
        colors = settings.get("colors")
        if (
            isinstance(colors, list)
            and len(colors) == 3
            and all(
                isinstance(rgb, list)
                and len(rgb) == 3
                and all(type(c) is int and 0 <= c <= 255 for c in rgb)
                for rgb in colors
            )
        ):
            self.class_colors = [tuple(rgb) for rgb in colors]
            self._refresh_class_color_buttons()
        for key, variable, low, high in (
            ("gray_radius", self.gray_mask_radius_var, 1, 20),
            ("bright_radius", self.bright_isolated_correction_radius_var, 0, 30),
        ):
            value = settings.get(key)
            if type(value) is int and low <= value <= high:
                variable.set(value)

    def _setup_drag_and_drop(self) -> None:
        if DND_FILES is None or not hasattr(self.root, "drop_target_register"):
            self.status_var.set(
                "이미지 파일을 열어주세요. 드래그앤드롭은 tkinterdnd2 설치 시 활성화됩니다."
            )
            return
        widgets = [self.root]
        for name in ("original_canvas", "segmented_canvas"):
            if hasattr(self, name):
                widgets.append(getattr(self, name).canvas)
        installed = False
        for widget in widgets:
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_file_dropped)
                installed = True
            except (tk.TclError, AttributeError, RuntimeError):
                logging.warning("드래그앤드롭 등록 실패", exc_info=True)
        if not installed:
            self.status_var.set("드래그앤드롭을 사용할 수 없습니다. 이미지 열기를 이용하세요.")

    def _on_file_dropped(self, event: tk.Event) -> str:
        try:
            paths = list(self.root.tk.splitlist(event.data))
        except Exception:
            paths = [str(getattr(event, "data", ""))]
        files = [Path(p) for p in paths if p and Path(p).is_file()]
        if files:
            self.load_images(files)
            return "copy"
        messagebox.showwarning("안내", "드롭한 항목에서 이미지 파일을 찾지 못했습니다.")
        return "refuse_drop"

    def adjust_threshold(self, which: str, delta: int) -> None:
        default = self._safe_int_from_var(
            self.dark_threshold_var if which == "dark" else self.bright_threshold_var,
            0,
        )
        self._on_threshold_slider_changed(which, default + int(delta))

    def toggle_roi_selection(self) -> None:
        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return
        self.stop_threshold_picker()
        self.roi_select_active = not self.roi_select_active
        self.original_canvas.set_selection_mode(self.roi_select_active)
        if self.roi_select_active:
            self.status_var.set(
                "왼쪽 화면에서 드래그하여 분석할 사각 영역을 지정하세요. 지정된 영역은 Esc로 해제할 수 있습니다."
            )
        else:
            self.status_var.set("분석 영역 지정 모드를 종료했습니다.")

    def on_roi_selected(self, rect: tuple[int, int, int, int]) -> None:
        if self.image_data is None:
            return
        normalized = normalize_roi_rect(rect, self.image_data.width, self.image_data.height)
        if normalized is None:
            return
        try:
            effective, self._crop_note = _plan_roi(
                self._source_frame, normalized, self.exclude_footer_var.get(), self.crop_var.get()
            )
        except ValueError as exc:
            self.original_canvas.set_roi_rect(self.roi_rect)
            self.status_var.set(str(exc))
            return
        self._roi_blocked = False
        self._requested_roi = normalized
        self.roi_rect = normalized = effective
        self.roi_select_active = False
        self.original_canvas.set_selection_mode(False)
        self.original_canvas.set_roi_rect(normalized)
        self.segmented_canvas.set_roi_rect(normalized)
        x0, y0, x1, y1 = normalized
        self.roi_info_var.set(_roi_line(normalized, self._crop_note))
        self._update_histogram_for_current_image()
        if not self.auto_apply_valley_thresholds("분석 영역 지정"):
            self.schedule_threshold_realtime_analysis()
            self.status_var.set(
                "분석 영역을 지정했습니다. 이후 면적비와 분포도는 해당 영역 기준으로 계산됩니다."
            )

    def clear_roi(self, status_message: str = "분석 영역을 전체 이미지로 되돌렸습니다.") -> None:
        self._roi_blocked = False
        self._requested_roi = None
        self.roi_rect, self._crop_note = (
            _plan_roi(self._source_frame, None, self.exclude_footer_var.get(), self.crop_var.get())
            if self._source_frame is not None
            else (None, "꺼짐")
        )
        if self.roi_rect:
            status_message = "분석 영역 초기화 · " + _roi_line(self.roi_rect, self._crop_note)
        self.roi_select_active = False
        if hasattr(self, "original_canvas"):
            self.original_canvas.set_selection_mode(False)
            self.original_canvas.set_roi_rect(self.roi_rect)
        if hasattr(self, "segmented_canvas"):
            self.segmented_canvas.set_roi_rect(self.roi_rect)
        self.roi_info_var.set(_roi_line(self.roi_rect, self._crop_note))
        self._update_histogram_for_current_image()
        if not self.auto_apply_valley_thresholds(status_message):
            self.schedule_threshold_realtime_analysis()
            self.status_var.set(status_message)

    def _on_canvas_view_changed(self, source: ImageCanvas) -> None:
        if self._syncing_canvas_view or not self.sync_view_var.get():
            return
        if not hasattr(self, "original_canvas") or not hasattr(self, "segmented_canvas"):
            return

        target = self.segmented_canvas if source is self.original_canvas else self.original_canvas
        if source.image is None or target.image is None:
            return

        state = source.get_view_state()
        self._syncing_canvas_view = True
        try:
            target.apply_view_state(state, notify=False)
        finally:
            self._syncing_canvas_view = False

    def _on_sync_view_toggled(self) -> None:
        if self.original_canvas.fit_mode:
            self.original_canvas.fit_to_window(notify=False)
        if self.sync_view_var.get():
            self._on_canvas_view_changed(self.original_canvas)
            self.status_var.set("원본/분석 결과창 확대·위치 동기화 모드가 켜졌습니다.")
        else:
            if self.segmented_canvas.fit_mode:
                self.segmented_canvas.fit_to_window(notify=False)
            self.status_var.set("원본/분석 결과창 확대·위치 동기화 모드가 꺼졌습니다.")

    def on_original_image_click(self, x: int, y: int) -> None:
        if self.image_data is None:
            return

        if self.threshold_picker_active:
            gray = raw_to_gray_native(self.image_data)
            brightness = int(gray[y, x])
            raw_value = sample_raw_median(self._source_frame or self.image_data, x, y, 0)
            self.threshold_probe_marker = (x, y, brightness)
            self.update_markers()
            self.pixel_probe_var.set(
                f"밝기 스포이드: ({x}, {y}) 분석 밝기 {brightness} / 원본 픽셀 {raw_value}"
            )
            self.status_var.set(f"스포이드 측정: ({x}, {y}) 분석 밝기 {brightness} / 원본 {raw_value}")
            return

    def update_markers(self) -> None:
        markers: list[tuple[int, int, str, tuple[int, int, int]]] = []

        if self.threshold_probe_marker is not None:
            x, y, brightness = self.threshold_probe_marker
            markers.append((x, y, f"밝기 {brightness}", (255, 255, 0)))

        self.original_canvas.set_markers(markers)

    def _handle_escape(self, event=None):
        if self._group_dialog is not None:
            return
        if event is not None:
            widget = event.widget
            # A help window may already have handled Escape and destroyed its widget.
            if (
                not isinstance(widget, tk.Misc)
                or not widget.winfo_exists()
                or widget.winfo_toplevel() != self.root
            ):
                return
        if self.is_busy:
            self.stop_analysis()
        elif self.threshold_picker_active:
            self.stop_threshold_picker()
            self.status_var.set("스포이드를 종료했습니다.")
        elif self.roi_select_active:
            self.roi_select_active = False
            self.original_canvas.set_selection_mode(False)
            self.status_var.set("영역 지정을 취소했습니다.")
        elif self._requested_roi is not None:
            focus = event.widget if event is not None else self.root.focus_get()
            if focus is not None and focus.winfo_class() in (
                "Entry",
                "TEntry",
                "Spinbox",
                "TSpinbox",
                "Text",
                "TCombobox",
            ):
                return
            self.clear_roi(status_message="분석 영역을 해제했습니다.")
        return "break"

    def open_image(self) -> None:
        paths = filedialog.askopenfilenames(
            title="분석할 이미지 선택 (여러 장 가능)", filetypes=SUPPORTED_FILETYPES
        )
        if paths:
            self.load_images([Path(p) for p in paths])

    def load_images(self, paths):
        if self._group_dialog is not None:
            self._group_dialog.windows.show()
            return
        if len(paths) == 1:
            self.load_image_from_path(paths[0])
        elif paths:
            if self.is_busy:
                self.stop_analysis()
            self._group_dialog = SEMGroupDialog(self, list(paths))

    def _save_region_option(self, key, enabled, parent):
        try:
            self._region_options.write(key, enabled)
        except OSError:
            messagebox.showwarning(
                "설정 저장",
                "현재 창에는 적용됐지만 다음 실행을 위해 설정을 저장하지 못했습니다.",
                parent=parent or self.root,
            )

    def save_crop_option(self, *, parent=None):
        self._save_region_option("crop", self.crop_var.get(), parent)

    def save_footer_option(self, *, parent=None):
        self._save_region_option("footer", self.exclude_footer_var.get(), parent)

    def change_crop(self):
        self.save_crop_option()
        self.apply_roi_options()

    def exclude_footer(self):
        self.save_footer_option()
        self.apply_roi_options()

    def apply_roi_options(self):
        if self._source_frame is None:
            return
        try:
            roi, self._crop_note = _plan_roi(
                self._source_frame, self._requested_roi, self.exclude_footer_var.get(), self.crop_var.get()
            )
            self.roi_info_var.set(_roi_line(roi, self._crop_note))
        except ValueError as exc:
            self._roi_blocked = True
            self._cancel_selection()
            self._invalidate_analysis()
            self.image_data = self._source_frame
            self._processed_frame = self._compare_base = self._refs = None
            self._winner, self._reports, self._offset = "", {}, 0
            self._processing_used = False
            self._selection_line.set("")
            self._refresh_view_only()
            self._phase_hint.set(str(exc))
            self._preview_key = None
            self._histogram_counts = self._histogram_base_valley_values = self._histogram_valley_values = (
                None
            )
            self.histogram_canvas.set_histogram(None, self._source_frame.max_value, None, None)
            self.valley_value_var.set("경계 자동설정 대기")
            self.roi_info_var.set(str(exc))
            self.status_var.set(str(exc))
            return
        if self._roi_blocked or roi != self.roi_rect:
            if self._requested_roi is not None:
                self.on_roi_selected(self._requested_roi)
            else:
                self.clear_roi()

    @property
    def tiff_limit(self):
        return TIFF_LIMITS[self.tiff_limit_var.get()]

    def change_tiff_limit(self, event=None):
        if (
            self.image_path
            and self._source_frame
            and self._source_frame.bit_depth == 16
            and self.image_path.suffix.lower() in (".tif", ".tiff")
        ):
            if not self.load_image_from_path(self.image_path):
                self.tiff_limit_var.set(self._last_tiff_limit)
                return
        self._last_tiff_limit = self.tiff_limit_var.get()

    def load_image_from_path(self, path: Path) -> bool:
        try:
            path = Path(path)
            image_data = load_image_preserve_depth(path, tiff_limit=self.tiff_limit)
            old = self._source_frame
            changed = (
                old is not None
                and self._requested_roi is not None
                and (old.width, old.height) != (image_data.width, image_data.height)
            )
            requested = (
                None
                if changed
                else normalize_roi_rect(self._requested_roi, image_data.width, image_data.height)
            )
            preserved_roi, self._crop_note = _plan_roi(
                image_data, requested, self.exclude_footer_var.get(), self.crop_var.get()
            )

            self._invalidate_analysis()
            self._saved_segmented_view = None
            self._cancel_selection()
            self._source_frame = image_data
            self._filter_controls()
            self._roi_blocked = False
            self._preview_key = None
            self._processed_frame = None
            self._compare_base = None
            self.image_path = path
            self.image_data = image_data
            self.segmented_rgb8 = None
            self.label_mask_uint16 = None
            self.results = []
            self._requested_roi = requested
            self.roi_rect = preserved_roi
            self.roi_select_active = False

            preview_image = Image.fromarray(image_data.preview_rgb8, mode="RGB")
            self.original_canvas.set_image(preview_image)
            self.original_canvas.set_selection_mode(False)
            self.original_canvas.set_roi_rect(preserved_roi)
            self.segmented_canvas.set_image(None)
            self.segmented_canvas.set_roi_rect(preserved_roi)
            note = "해상도 변경 · 수동 영역 해제 / " if changed else ""
            self.roi_info_var.set(note + _roi_line(preserved_roi, self._crop_note))
            self.clear_results()

            # 비트 깊이에 맞춰 임계값 초기화
            self._threshold_syncing = True
            try:
                if image_data.bit_depth == 16:
                    self.dark_threshold_var.set(str(round(110 / 255 * image_data.max_value)))
                    self.bright_threshold_var.set(str(round(180 / 255 * image_data.max_value)))
                else:
                    self.dark_threshold_var.set("110")
                    self.bright_threshold_var.set("180")
            finally:
                self._threshold_syncing = False
            self._configure_threshold_range(image_data.max_value)
            self._update_histogram_for_current_image()
            self.threshold_probe_marker = None
            self.pixel_probe_var.set("밝기 스포이드: 대기")
            self.update_markers()

            dnd_note = " / 드래그앤드롭 가능" if DND_FILES is not None else ""
            self._file_label.configure(text=path.name)
            self.image_info_var.set(
                f"{image_data.width}×{image_data.height} / "
                f"{image_data.source_description} / "
                f"{format_dpi(image_data.source_dpi)}"
            )
            self.status_var.set(
                f"불러옴: {path.name}. {image_data.bit_depth}-bit / {self._mode_label}. "
                f"마우스 휠로 확대하고 가운데/오른쪽 드래그로 이동할 수 있습니다. "
                + (
                    "16비트 원본 밝기로 분석합니다."
                    if image_data.bit_depth == 16
                    else f"상단에서 전처리를 비교하세요{dnd_note}."
                )
            )
            if not self.auto_apply_valley_thresholds("이미지 불러오기"):
                self.schedule_threshold_realtime_analysis()
        except Exception as exc:
            messagebox.showerror("이미지 열기 오류", str(exc))
            return False
        return True
