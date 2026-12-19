from __future__ import annotations

import tkinter as tk
from threading import Event
from tkinter import colorchooser, messagebox

import numpy as np
from PIL import Image

from semkit.preparation import (
    classify,
)


class AnalysisControls:
    def _submit_work(self, function, *args):
        # A superseded Future may still be inside OpenCV after the UI detaches it.
        # Track it without retaining its arrays after the last reader is gone.
        if self._closing:
            raise RuntimeError("종료 중에는 분석을 시작할 수 없습니다.")
        future = self._executor.submit(function, *args)
        self._submitted.add(future)
        return future

    def _register_threshold_traces(self) -> None:
        self.dark_threshold_var.trace_add(
            "write",
            lambda *_args: self._on_threshold_entry_changed(),
        )
        self.bright_threshold_var.trace_add(
            "write",
            lambda *_args: self._on_threshold_entry_changed(),
        )
        self.dark_rise_boundary_correction_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.isolated_boundary_correction_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.bright_isolated_correction_radius_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.white_mask_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.gray_mask_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.gray_mask_radius_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.mask_second_boundary_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        for name_var in self.class_name_vars:
            name_var.trace_add(
                "write",
                lambda *_args: self._on_class_settings_changed(),
            )

        self.highlights_var.trace_add("write", lambda *_: self._on_boundary_correction_changed())
        self.gray_pairs_var.trace_add("write", lambda *_: self._on_mask_setting_changed())

    def apply_all_corrections_and_masks(self):
        changed = False
        self._suppress_options = True
        try:
            for name in (
                "dark_rise_boundary_correction",
                "isolated_boundary_correction",
                "white_mask",
                "gray_mask",
                "mask_second_boundary",
            ):
                var = getattr(self, name + "_var")
                if not var.get():
                    changed = True
                    var.set(True)
        finally:
            self._suppress_options = False
        self._pair_check.configure(state="normal")
        if changed or (not self.results and not self.is_busy):
            self._on_boundary_correction_changed()

    def _rgb_to_hex(self, color: tuple[int, int, int]) -> str:
        return "#{:02X}{:02X}{:02X}".format(
            int(color[0]),
            int(color[1]),
            int(color[2]),
        )

    def _class_names(self) -> list[str]:
        defaults = ["어두운색", "중간색", "밝은색"]
        names: list[str] = []
        for index, variable in enumerate(self.class_name_vars):
            try:
                value = str(variable.get()).strip()
            except tk.TclError:
                value = ""
            names.append(value or defaults[index])
        return names

    def _class_colors(self) -> list[tuple[int, int, int]]:
        return [tuple(int(channel) for channel in color) for color in self.class_colors]

    def _refresh_segmented_display(self, preserve_view: bool = True) -> None:
        """원본 분석 결과를 보존하면서 선택한 상만 미리보기에 표시한다."""
        if self.segmented_rgb8 is None:
            self.segmented_canvas.set_image(None)
            return

        display_rgb8 = self.segmented_rgb8
        labels = self.label_mask_uint16
        if labels is not None:
            visible = [variable.get() for variable in self.class_visible_vars]
            if not all(visible):
                # 색상/이름 대신 라벨 인덱스로 선택하므로 사용자 설정 변경에도 유지된다.
                hidden = np.zeros(labels.shape, dtype=bool)
                for label_id, is_visible in enumerate(visible, start=1):
                    if not is_visible:
                        hidden |= labels == label_id
                display_rgb8 = self.segmented_rgb8.copy()
                # 숨긴 상은 캔버스 배경색으로 표시한다. ROI 밖의 기존 표시는 유지한다.
                display_rgb8[hidden] = (32, 33, 36)

        view = self.original_canvas.get_view_state() if self.sync_view_var.get() else None
        self.segmented_canvas.set_image(
            Image.fromarray(display_rgb8, mode="RGB"),
            preserve_view=preserve_view and view is None,
            initial_view=view,
        )

    def _on_class_visibility_changed(self) -> None:
        self._refresh_segmented_display(preserve_view=True)
        if self.segmented_rgb8 is None:
            return
        visible_names = [
            f"{index}: {name}"
            for index, (name, variable) in enumerate(
                zip(self._class_names(), self.class_visible_vars), start=1
            )
            if variable.get()
        ]
        selection = ", ".join(visible_names) if visible_names else "모든 상 숨김"
        self.status_var.set(f"화면 표시: {selection} / 면적비·저장은 전체 상 기준")

    def _refresh_class_color_buttons(self) -> None:
        if not hasattr(self, "class_color_buttons"):
            return
        for index, button in enumerate(self.class_color_buttons):
            if index >= len(self.class_colors):
                continue
            hex_color = self._rgb_to_hex(self.class_colors[index])
            luminance = (
                0.2126 * self.class_colors[index][0]
                + 0.7152 * self.class_colors[index][1]
                + 0.0722 * self.class_colors[index][2]
            )
            fg = "#FFFFFF" if luminance < 125 else "#000000"
            try:
                button.configure(text=hex_color, bg=hex_color, fg=fg, activebackground=hex_color)
            except tk.TclError:
                pass

    def choose_class_color(self, index: int) -> None:
        if not (0 <= index < len(self.class_colors)):
            return
        initial = self._rgb_to_hex(self.class_colors[index])
        selected = colorchooser.askcolor(
            color=initial,
            title=f"표시색 선택 - {self._class_names()[index]}",
            parent=self.root,
        )
        rgb = selected[0] if selected else None
        if rgb is None:
            return
        self.class_colors[index] = tuple(int(round(channel)) for channel in rgb)
        self._refresh_class_color_buttons()
        self._on_class_settings_changed()

    def _on_class_settings_changed(self) -> None:
        if hasattr(self, "batch_tree"):
            self.refresh_batch_tree()
        if hasattr(self, "root") and self.image_data is not None:
            self.schedule_threshold_realtime_analysis()

    def _on_boundary_correction_changed(self):
        if self._suppress_options or not self.image_data:
            return
        self._pending_manual = False
        if self._prepare_input():
            if self._histogram_valley_values:
                self.apply_valley_thresholds(silent=True)
            else:
                self.schedule_threshold_realtime_analysis()

    def _on_mask_setting_changed(self):
        if self._suppress_options:
            return
        self._pair_check.configure(state="normal" if self.gray_mask_var.get() else "disabled")
        if self.mask_second_boundary_var.get():
            self._on_boundary_correction_changed()
        elif self.image_data is not None:
            self.schedule_threshold_realtime_analysis()

    def _safe_int_from_var(self, variable: tk.Variable, default: int) -> int:
        try:
            return int(str(variable.get()).strip())
        except (ValueError, tk.TclError):
            return int(default)

    def _set_threshold_value(self, which: str, value: int) -> None:
        if self._filter_job is not None:
            self._pending_manual = True
        if self.image_data is not None:
            max_value = self.image_data.max_value
        else:
            max_value = 255
        value = min(max(int(round(value)), 0), max_value)

        self._threshold_syncing = True
        try:
            if which == "dark":
                self.dark_threshold_var.set(str(value))
                self.dark_slider_var.set(value)
            else:
                self.bright_threshold_var.set(str(value))
                self.bright_slider_var.set(value)
        finally:
            self._threshold_syncing = False

        self._update_histogram_threshold_lines()

    def _configure_threshold_range(self, max_value: int) -> None:
        max_value = int(max_value)
        self.dark_scale.configure(from_=0, to=max_value)
        self.bright_scale.configure(from_=0, to=max_value)
        self._set_threshold_value("dark", self._safe_int_from_var(self.dark_threshold_var, 0))
        self._set_threshold_value("bright", self._safe_int_from_var(self.bright_threshold_var, max_value))

    def _on_threshold_slider_changed(self, which: str, value: object) -> None:
        if self._threshold_syncing:
            return
        try:
            threshold = int(round(float(value)))
        except (TypeError, ValueError):
            return
        limit = self.image_data.max_value if self.image_data else 255
        if which == "dark":
            threshold = min(threshold, self._safe_int_from_var(self.bright_threshold_var, limit) - 1)
        else:
            threshold = max(threshold, self._safe_int_from_var(self.dark_threshold_var, 0) + 1)
        self._pending_manual = True
        self._set_threshold_value(which, threshold)
        self.schedule_threshold_realtime_analysis()

    def _on_threshold_entry_changed(self) -> None:
        if self._threshold_syncing:
            return
        self._pending_manual = True

        try:
            dark, bright = self._get_threshold_values()
        except ValueError as exc:
            self._invalidate_analysis(keep_preview=True)
            self.status_var.set(f"{exc} · 입력 중에는 이전 미리보기만 유지합니다.")
            self._update_histogram_threshold_lines()
            return

        self._threshold_syncing = True
        try:
            self.dark_slider_var.set(dark)
            self.bright_slider_var.set(bright)
        finally:
            self._threshold_syncing = False

        self.schedule_threshold_realtime_analysis(editing=True)

    def _get_threshold_values(self) -> tuple[int, int]:
        if self.image_data is None:
            max_value = 255
        else:
            max_value = self.image_data.max_value

        try:
            dark = int(str(self.dark_threshold_var.get()).strip())
            bright = int(str(self.bright_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            raise ValueError("임계값은 정수로 입력해야 합니다.")

        if not (0 <= dark < bright <= max_value):
            raise ValueError(f"임계값 조건: 0 ≤ 어두운 경계 < 밝은 경계 ≤ {max_value}")
        return dark, bright

    def _update_histogram_threshold_lines(self) -> None:
        if not hasattr(self, "histogram_canvas"):
            return
        dark: int | None
        bright: int | None
        try:
            dark = int(str(self.dark_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            dark = None
        try:
            bright = int(str(self.bright_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            bright = None
        self.histogram_canvas.set_thresholds(dark, bright)

    @property
    def is_busy(self):
        return (
            self._filter_job is not None
            or self._threshold_after_id is not None
            or self._analysis_future is not None
            or (self._group_dialog is not None and self._group_dialog.running)
        )

    def _invalidate_analysis(self, *, keep_preview=False):
        self._threshold_generation += 1
        if self._threshold_after_id is not None:
            self.root.after_cancel(self._threshold_after_id)
            self._threshold_after_id = None
        if self._analysis_future is not None:
            self._analysis_future.cancel()
        if self._analysis_stop is not None:
            self._analysis_stop.set()
        self._snapshot = None
        self.review_button.configure(state="disabled", text="검토 승인")
        self.root.config(cursor="")
        self.results = []
        self.segmented_rgb8 = self.label_mask_uint16 = None
        if self.segmented_canvas.image is not None:
            self._saved_segmented_view = self.segmented_canvas.get_view_state()
        if keep_preview and self.segmented_canvas.image is not None:
            self.summary_var.set("이전 결과 표시 중 · 경계 입력 후 다시 계산합니다.")
            self._status_tag.configure(text="입력 중", foreground="#965610", background="#FFF1D7")
            self._result_note.configure(text=self.summary_var.get())
        else:
            self.segmented_canvas.set_image(None)
            self.clear_results()

    def stop_analysis(self):
        if self._group_dialog is not None and self._group_dialog.running:
            self._group_dialog.stop()
            return
        if not self.is_busy:
            return
        jobs = [j for j in (self._filter_job, self._analysis_future) if j is not None]
        if self._filter_job is not None:
            self._cancel_selection()
            self._selection_line.set("전처리 중단 · 분석 실행을 누르면 다시 비교합니다.")
            self._phase_hint.set("")
        self._invalidate_analysis()
        generation = self._threshold_generation
        self.status_var.set("중단 요청 · 현재 연산 종료 대기 중…")

        def finish():
            if self._closing or generation != self._threshold_generation:
                return
            if any(not j.done() for j in jobs):
                self.root.after(60, finish)
                return
            self.status_var.set("분석 중단")

        finish()

    def finish_group_before_close(self, resume):
        dialog = self._group_dialog
        if dialog is None:
            return True
        dialog.windows.show()
        dialog.on_closed = resume
        dialog.close()
        return False

    def close(self):
        if self._closing:
            return
        if self._saving:
            self._close_after_save = True
            self.status_var.set("저장 완료 후 창을 닫습니다.")
            return
        if not self.finish_group_before_close(self.close):
            return
        if self._batch_dirty and self.batch_results:
            answer = messagebox.askyesnocancel(
                "미저장 누적 결과",
                f"누적 결과 {len(self.batch_results)}개를 엑셀로 저장하고 닫을까요?\n"
                "아니요를 누르면 저장하지 않은 변경 내용이 사라집니다.",
                parent=self.root,
                default="cancel",
            )
            if answer is None:
                return
            if answer:
                self.save_batch_xlsx(close_after=True)
                return
        self._closing = True
        self.stop_analysis()
        if self._analysis_poll is not None:
            self.root.after_cancel(self._analysis_poll)
            self._analysis_poll = None
        self.status_var.set("진행 중인 연산을 정리하고 닫는 중…")
        # Closing an idle window must never need to create a worker thread.
        self._executor.shutdown(wait=False, cancel_futures=True)
        pending = tuple(job for job in self._submitted if not job.done())

        def finalize():
            if any(not job.done() for job in pending):
                self.root.after(45, finalize)
                return
            self._cache.close()
            self.root.destroy()

        self.root.withdraw()
        finalize()

    def schedule_threshold_realtime_analysis(self, *, editing=False) -> None:
        if (
            self._closing
            or self._filter_job is not None
            or self._preview_key is None
            or self.image_data is None
        ):
            return
        if (
            self.image_data.bit_depth == 16
            and self._histogram_valley_values is None
            and not self._pending_manual
        ):
            self.status_var.set("16비트 자동 경계 없음 · 두 경계를 확인하고 분석 실행을 누르세요.")
            return
        # Retain the last display while typing. Stale measurements are not exportable.
        self._invalidate_analysis(keep_preview=editing)
        if editing:
            self.status_var.set("경계 입력 중 · 이전 미리보기 표시")
        self._update_histogram_threshold_lines()
        self._threshold_after_id = self.root.after(280 if editing else 140, self._submit_analysis)
        self._status_feedback()

    def _submit_analysis(self):
        self._threshold_after_id = None
        if self._closing or self._preview_key is None:
            return
        try:
            dark, bright = self._get_threshold_values()
        except ValueError as exc:
            self.status_var.set(str(exc))
            return
        self.status_var.set("분석 중…")
        self.root.config(cursor="watch")
        # Snapshot Tk inputs here. The worker only reads the image data.
        self._analysis_stop = Event()
        self._analysis_inputs = dict(
            lo=dark,
            hi=bright,
            roi=self.roi_rect,
            mode=self._mode_label,
            path=self.image_path,
            depth=self.image_data.bit_depth,
            names=tuple(self._class_names()),
            colors=tuple(self._class_colors()),
            white=bool(self.white_mask_var.get()),
            gray=bool(self.gray_mask_var.get()),
            radius=max(1, min(20, self._safe_int_from_var(self.gray_mask_radius_var, 3))),
            pairs=bool(self.gray_pairs_var.get() and self.gray_mask_var.get()),
            highlights=self._boundary_options().highlights,
        )
        if self._analysis_poll is not None:
            self.root.after_cancel(self._analysis_poll)
            self._analysis_poll = None
        try:
            self._analysis_future = self._submit_work(
                classify, self.image_data, self._analysis_inputs, self._analysis_stop
            )
        except (RuntimeError, OSError, MemoryError) as exc:
            self._analysis_stop.set()
            self._analysis_future = None
            self.root.config(cursor="")
            self.status_var.set(f"분석 시작 실패 · 다시 시도하세요. {exc}")
            return
        self._status_feedback()
        self._poll_analysis(self._threshold_generation)

    def _poll_analysis(self, generation):
        self._analysis_poll = None
        future = self._analysis_future
        if not future.done():
            self._analysis_poll = self.root.after(25, self._poll_analysis, generation)
            return
        self._analysis_future = None
        self._status_feedback()
        if generation != self._threshold_generation or future.cancelled():
            return
        self.root.config(cursor="")
        try:
            self.segmented_rgb8, self.label_mask_uint16, self.results = future.result()
        except Exception as exc:
            self.segmented_canvas.set_image(None)
            self.clear_results()
            self.status_var.set(f"분석 실패 · {exc}")
            return
        self._snapshot = self._make_snapshot(self._analysis_inputs)
        self._refresh_segmented_display(preserve_view=True)
        if not self.sync_view_var.get():
            self.segmented_canvas.apply_view_state(self._saved_segmented_view)
        self._saved_segmented_view = None
        self.show_results(self.results)
        self._update_phase_text()
        review = self._quality_label() == "검토 필요"
        self.status_var.set(("검토 필요 · " if review else "분석 완료 · ") + self._mode_label)

    def toggle_threshold_picker(self) -> None:
        if self.threshold_picker_active:
            self.stop_threshold_picker()
            return

        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return

        self.threshold_picker_active = True
        self.threshold_picker_button.configure(text="밝기 스포이드 종료")
        self.original_canvas.set_crosshair(True)
        self.pixel_probe_var.set("밝기 스포이드: 왼쪽 화면에서 확인할 픽셀을 클릭하세요.")
        self.status_var.set("왼쪽 화면에서 픽셀을 클릭하면 해당 위치의 밝기값이 표시됩니다.")

    def stop_threshold_picker(self) -> None:
        self.threshold_picker_active = False
        if hasattr(self, "threshold_picker_button"):
            self.threshold_picker_button.configure(text="밝기 스포이드 시작")
        self.original_canvas.set_crosshair(False)

    def apply_valley_thresholds(self, silent: bool = False) -> bool:
        if self.image_data is None:
            if not silent:
                messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return False

        if self._filter_job is not None:
            if not silent:
                self._pending_manual = False
            return True
        thresholds = self._histogram_valley_values
        if thresholds is None:
            self._update_histogram_for_current_image()
            thresholds = self._histogram_valley_values

        if thresholds is None:
            if not silent:
                messagebox.showwarning("안내", "경계 자동설정 후보를 계산하지 못했습니다.")
            return False

        dark, bright = thresholds
        if dark >= bright:
            if not silent:
                messagebox.showwarning("안내", "유효한 최소점 경계값을 찾지 못했습니다.")
            return False

        self._set_threshold_value("dark", dark)
        self._set_threshold_value("bright", bright)
        if not silent:
            self.status_var.set(f"자동 경계값을 적용했습니다: 어두운 경계 {dark}, 밝은 경계 {bright}.")
        self.schedule_threshold_realtime_analysis()
        return True

    def auto_apply_valley_thresholds(self, reason: str = "") -> bool:
        if self._filter_job is not None:
            self.status_var.set("전처리 및 경계 계산 중…")
            return True
        applied = self.apply_valley_thresholds(silent=True)
        if applied:
            try:
                dark = int(str(self.dark_threshold_var.get()).strip())
                bright = int(str(self.bright_threshold_var.get()).strip())
                prefix = f"{reason}: " if reason else ""
                self.status_var.set(f"{prefix}자동 경계값 적용 - 어두운 경계 {dark}, 밝은 경계 {bright}.")
            except (ValueError, tk.TclError):
                pass
        elif reason:
            self.status_var.set(f"{reason}: 자동 경계값을 계산하지 못했습니다.")
        return applied

    def start_analysis(self) -> None:
        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return
        if self._filter_job is not None:
            self.status_var.set("전처리 비교 후 자동으로 계산합니다.")
            return
        if self._preview_key is None:
            self._on_filter()
            return
        self._pending_manual = True
        self._invalidate_analysis()
        self._submit_analysis()
