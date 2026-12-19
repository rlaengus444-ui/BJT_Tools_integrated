from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image

from semkit.images import (
    AnalysisResult,
    format_dpi,
)
from semkit.optimizer import report_metadata
from semkit.shading import source_coefficients
from semkit.reports import (
    PercentReport,
    can_review,
    include_snapshot,
    phase_columns,
    reviewed,
)
from semkit.storage import (
    commit_image,
    run_export,
)


def confirm_review(parent, name, reason, names, values, bounds, approved):
    title = "승인 취소" if approved else "검토 승인"
    lines = "   ".join(f"{k} {p:.3f}%" for k, p in zip(names, values))
    question = (
        "승인을 취소하고 이 행을 기본 평균과 표준편차에서 제외할까요?"
        if approved
        else "원본과 분석 결과를 확인했으며 이 행을 기본 평균과 표준편차에 포함할까요?"
    )
    return messagebox.askyesno(
        title,
        f"{name}\n{reason}\n{lines}\n경계값  {bounds[0]} / {bounds[1]}\n\n{question}",
        parent=parent,
        default=messagebox.NO,
    )


def _source_slopes(balance):
    return source_coefficients(balance)[:2]


class ResultControls:
    def clear_results(self) -> None:
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.summary_var.set("분석 결과가 여기에 표시됩니다.")
        self._draw_results([])

    def show_results(self, results: list[AnalysisResult]) -> None:
        self.result_tree.delete(*self.result_tree.get_children())

        for index, result in enumerate(results):
            tag = f"result_{index}"
            background = self._rgb_to_hex(result.display_color)
            self.result_tree.tag_configure(
                tag, background="#F6F9FE" if index % 2 else "#FFFFFF", foreground="#223755"
            )
            self.result_tree.insert(
                "",
                "end",
                values=(
                    result.name,
                    background,
                    f"{result.pixels:,}",
                    f"{result.percent:.3f}%",
                    result.rule,
                ),
                tags=(tag,),
            )

        summary = " / ".join(f"{result.name} {result.percent:.3f}%" for result in results)
        self.summary_var.set(summary)
        self._draw_results(results)

    def _default_output_path(self, suffix_text: str, extension: str) -> Path:
        if self.image_path is None:
            return Path(f"result_{suffix_text}.{extension}")
        return self.image_path.with_name(f"{self.image_path.stem}_{suffix_text}.{extension}")

    def save_segmented_preview(self) -> None:
        if self.segmented_rgb8 is None:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        default_path = self._default_output_path("segmented_preview", "png")
        filename = filedialog.asksaveasfilename(
            title="분석 결과 미리보기 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff")],
        )
        if not filename:
            return

        try:
            path = Path(filename)
            output_image = Image.fromarray(self.segmented_rgb8, mode="RGB")
            save_kwargs: dict[str, object] = {}

            if self.image_data is not None and self.image_data.source_dpi is not None:
                save_kwargs["dpi"] = self.image_data.source_dpi

            if path.suffix.lower() in (".tif", ".tiff"):
                save_kwargs["compression"] = "tiff_deflate"

            commit_image(
                output_image,
                path,
                [self.image_path, *(r.get("__path") for r in self.batch_results)],
                **save_kwargs,
            )

            dpi_note = (
                format_dpi(self.image_data.source_dpi)
                if self.image_data is not None
                else "DPI 메타데이터 없음"
            )
            self.status_var.set(
                f"분석 결과 미리보기 저장: {path} / {output_image.width}×{output_image.height}px / {dpi_note}"
            )
        except Exception as exc:
            messagebox.showerror("저장 오류", str(exc))

    def _configure_batch_tree_columns(self, headers: list[str]) -> None:
        if not hasattr(self, "batch_tree"):
            return

        # A caption can be edited or repeated without changing class identity.
        columns = [f"data_{index}" for index in range(len(headers))]
        self.batch_tree.configure(columns=columns)
        for index, (column, header) in enumerate(zip(columns, headers)):
            self.batch_tree.heading(column, text=header)
            if index == 0:
                self.batch_tree.column(column, width=160, anchor="w", stretch=True)
            else:
                self.batch_tree.column(column, width=105, anchor="e", stretch=False)

    def _batch_display_headers(self) -> list[str]:
        """프로그램 화면의 누적 결과 탭에는 공간을 줄이기 위해 면적비만 표시한다.
        Mean/Std는 XLSX 저장 시 면적비(%) 요약 행으로만 포함한다.
        """
        names = phase_columns(self.batch_results, self._class_names())
        return ["파일 제목", *[f"{name}(%)" for name in names]]

    def refresh_batch_tree(self) -> None:
        if not hasattr(self, "batch_tree"):
            return

        headers = self._batch_display_headers()
        self._configure_batch_tree_columns(headers)

        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)

        self.batch_tree.tag_configure("approved", background="#E2F7F0", foreground="#046653")
        self.batch_tree.tag_configure("review", background="#FFE1D8", foreground="#8B2418")
        self.batch_tree.tag_configure("near", background="#FFF1C0", foreground="#68460D")
        for index, row in enumerate(self.batch_results):
            values = [self._row_value(row, i) for i in range(len(headers))]
            quality = row.get("__quality")
            tags = ()
            if reviewed(row):
                values[0] = f"[검토 승인] {values[0]}"
                tags = ("approved",)
            elif quality in ("검토 필요", "경계 근접"):
                values[0] = f"[{quality}] {values[0]}"
                tags = ("review" if quality == "검토 필요" else "near",)
            self.batch_tree.insert("", "end", iid=str(index), values=values, tags=tags)

        self.batch_summary_var.set(
            f"기본 {sum(map(include_snapshot, self.batch_results))} / 누적 {len(self.batch_results)}장"
            + (" · 미저장" if self._batch_dirty else "")
        )

    def delete_selected_batch_results(self) -> None:
        if self._save_busy():
            return
        if not self.batch_results:
            self.status_var.set("누적된 결과가 없습니다.")
            return

        selection = self.batch_tree.selection() if hasattr(self, "batch_tree") else ()
        if not selection:
            messagebox.showwarning("안내", "삭제할 누적 결과 행을 선택하세요.")
            return

        indices = sorted((int(item) for item in selection), reverse=True)
        for index in indices:
            if 0 <= index < len(self.batch_results):
                self._cache.discard(self.batch_results.pop(index).get("__png"))
                self._batch_dirty = bool(self.batch_results)

        self.refresh_batch_tree()
        self.status_var.set(f"선택한 누적 결과 {len(indices)}개를 삭제했습니다.")

    def _format_stat_value(self, value: float | None) -> str:
        if value is None or not np.isfinite(value):
            return ""
        return f"{value:.6f}"

    @staticmethod
    def _row_value(row, position):
        if position == 0:
            return str(row["파일 제목"])
        value = row[f"__percent_{position}"]
        return f"{value:.3f}"

    def _quality_label(self):
        if self._histogram_valley_values is None or (
            self.image_data.bit_depth == 16 and "(추정)" in self.image_data.source_description
        ):
            return "검토 필요"
        if self._selection_failed:
            return "검토 필요"
        if not self._phase_active() or not self._processing_used:
            return "자동 전처리 꺼짐"
        msg = self._phase_advice()
        for label in ("검토 필요", "경계 근접"):
            if msg.startswith(label):
                return label
        return "구간 일치"

    def _make_snapshot(self, inputs):
        if not self.results or self.image_data is None:
            raise ValueError("먼저 분석을 실행해주세요.")

        source_name = self.image_path.name if self.image_path is not None else ""
        row: dict[str, object] = {"파일 제목": source_name}
        row["__quality"] = self._quality_label()
        row["__failed"] = self._selection_failed
        row["__default_bounds"] = self._histogram_valley_values is None
        row["__crop"] = self._crop_note
        if self._reports:
            row["__selection"] = (self._winner, self._reports, self._processing_used)
        balance = self._balance_record()
        row["__field_note"] = source_coefficients(balance)[2]
        row["__fit"] = (
            [100 * balance.get("strength", 1.0), balance.get("scale", 1.0), balance.get("intercept", 0.0)]
            if balance.get("applied")
            else [None] * 3
        )
        row["__balance"] = [
            self._balance_state(),
            balance.get("reason"),
            {
                "gain": "비율",
                "offset": "차이",
                "strips": "구역별 두 피크",
                "planes": "두 밝기 구간의 기울기",
                "surface": "주변부 밝기 변화",
            }.get(balance.get("model")),
            *_source_slopes(balance),
            *(balance.get(k) for k in ("inliers", "total", "before", "after", "clipped")),
        ]
        recovery = self._recovery_record() or {}
        row["__recovery"] = [
            self._recovery_state(),
            recovery.get("reason"),
            recovery.get("width"),
            recovery.get("samples"),
            recovery.get("limit"),
            *recovery.get("bounds", (None, None)),
            recovery.get("changed"),
            *recovery.get("before", (None,) * 3),
            *recovery.get("after", (None,) * 3),
        ]
        row["__input"] = [
            inputs["mode"],
            str(inputs["roi"] or "전체"),
            inputs["lo"],
            inputs["hi"],
            inputs["depth"],
            inputs["white"],
            inputs["gray"],
            inputs["radius"],
            self._ref_info(),
            self._phase_advice() if self._phase_active() else "",
            -self._offset if self._processing_used else 0,
        ]
        row["__names"] = inputs["names"]
        row["__path"] = inputs["path"].absolute() if inputs["path"] else None
        row["__range"] = self.image_data.max_value
        row["__source"] = (self._source_frame or self.image_data).source_description
        row["__settings"] = [
            inputs["highlights"],
            report_metadata(self._reports, self._winner).get("reference_source", ""),
            inputs["pairs"],
            " / ".join(inputs["names"]),
        ]
        if self.image_data is not None and self.image_data.source_dpi is not None:
            row["__source_dpi"] = self.image_data.source_dpi
        for index, result in enumerate(self.results, start=1):
            row[f"__percent_{index}"] = float(result.percent)
        return row

    def _current_result_row(self, *, cache_image=False):
        if self._snapshot is None or self.segmented_rgb8 is None:
            raise ValueError("먼저 분석을 완료하세요.")
        row = self._snapshot.copy()
        if cache_image:
            row["__png"] = self._cache.put(self.segmented_rgb8)
        return row

    def _save_busy(self):
        if self._saving:
            self.status_var.set("파일 저장 중입니다. 완료 후 다시 시도하세요.")
        return self._saving

    def _start_save(self, path, rows, attach, *, temporary=False):
        if self._save_busy():
            return
        report = PercentReport(rows[0]["__names"])
        self._saving = True
        self.status_var.set("엑셀 저장 및 검증 중…")

        def complete(error):
            self._saving = False
            if temporary:
                self._cache.discard(rows[0].get("__png"))
            if error is not None:
                self._close_after_save = False
                self.status_var.set("저장 실패 · 분석 결과는 유지됩니다.")
                messagebox.showerror("결과 저장 오류", str(error), parent=self.root)
                return
            if not temporary:
                self._batch_dirty = False
                self.refresh_batch_tree()
            self.status_var.set(
                f"저장 완료 · {path.name} · {len(rows)}장" + (" · 원본 해상도 첨부" if attach else "")
            )
            if self._close_after_save:
                self._close_after_save = False
                self.close()

        run_export(self.root, lambda: report._write_area_percent_xlsx(path, rows, attach), complete)

    def review_result(self, *, accumulated=False):
        if self._save_busy():
            return
        if accumulated:
            selection = self.batch_tree.selection()
            if len(selection) != 1:
                self.status_var.set("검토할 누적 결과를 한 행만 선택하세요.")
                return
            index = int(selection[0])
            row = self.batch_results[index]
        else:
            row = self._snapshot
        if not row or not can_review(row):
            self.status_var.set(
                "검토 가능한 행을 선택하세요. 보류·자동 경계 실패·미측정은 승인할 수 없습니다."
            )
            return
        approved = reviewed(row)
        inputs = row["__input"]
        if not confirm_review(
            self.root,
            row["파일 제목"],
            inputs[9] or row["__quality"],
            row["__names"],
            [row[f"__percent_{i}"] for i in range(1, 4)],
            inputs[2:4],
            approved,
        ):
            return
        if self._saving or (not accumulated and self._snapshot is not row):
            return
        row["__approved"] = not approved
        if accumulated:
            self._batch_dirty = True
            self.refresh_batch_tree()
            self.batch_tree.selection_set(str(index))
            self.batch_tree.see(str(index))
        else:
            self._draw_results(self.results)
        self.status_var.set(
            "승인 취소 · 기본 제외" if approved else "검토 승인 · 기본 통계에 포함했습니다."
        )

    def add_current_result_to_batch(self) -> None:
        if self._save_busy():
            return
        try:
            row = self._current_result_row(cache_image=True)
        except Exception as exc:
            messagebox.showwarning("안내", str(exc))
            return

        self.batch_results.append(row)
        self._batch_dirty = True
        self.refresh_batch_tree()
        if hasattr(self, "results_notebook"):
            try:
                self.results_notebook.select(1)
            except tk.TclError:
                pass
        source_name = row.get("파일 제목", "")
        note = (
            " · 상 이름이 달라 밝기순으로 표시합니다."
            if len({tuple(r["__names"]) for r in self.batch_results}) > 1
            else ""
        )
        self.status_var.set(f"누적 추가  {source_name} / 현재 누적 {len(self.batch_results)}개{note}")

    def clear_batch_results(self) -> None:
        if self._save_busy():
            return
        if not self.batch_results:
            self.status_var.set("누적된 결과가 없습니다.")
            return

        if not messagebox.askyesno(
            "누적 결과 초기화",
            f"누적된 결과 {len(self.batch_results)}개를 모두 지울까요?",
        ):
            return

        self._cache.clear()
        self.batch_results.clear()
        self._batch_dirty = False
        self.refresh_batch_tree()
        self.status_var.set("누적 결과를 초기화했습니다.")

    def save_batch_xlsx(self, *, close_after=False) -> None:
        if self._save_busy():
            return
        if not self.batch_results:
            messagebox.showwarning("안내", "누적된 결과가 없습니다. 먼저 '현재 결과 누적'을 눌러주세요.")
            return

        default_path = self._default_output_path("area_results_batch", "xlsx")
        filename = filedialog.asksaveasfilename(
            title="누적 분석 결과 XLSX 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".xlsx",
            filetypes=[("Excel 통합 문서", "*.xlsx")],
        )
        if not filename:
            return

        self._close_after_save = close_after
        self._start_save(
            Path(filename), list(self.batch_results), bool(self.attach_analysis_images_var.get())
        )

    def save_xlsx(self) -> None:
        if not self.results or self.image_data is None:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        default_path = self._default_output_path("area_result", "xlsx")
        filename = filedialog.asksaveasfilename(
            title="분석 결과 XLSX 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".xlsx",
            filetypes=[("Excel 통합 문서", "*.xlsx")],
        )
        if not filename:
            return

        try:
            if self._save_busy():
                return
            attach = bool(self.attach_analysis_images_var.get())
            row = self._current_result_row(cache_image=attach)
            self._start_save(Path(filename), [row], attach, temporary=True)
        except Exception as exc:
            messagebox.showerror("XLSX 저장 오류", str(exc))

    def copy_results(self) -> None:
        if not self.results:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        lines = ["구분\t픽셀 수\t면적비(%)\t분류 기준"]
        for result in self.results:
            lines.append(f"{result.name}\t{result.pixels}\t{result.percent:.3f}\t{result.rule}")

        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.status_var.set("결과를 클립보드에 복사했습니다.")
