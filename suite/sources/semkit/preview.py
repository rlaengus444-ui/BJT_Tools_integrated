from __future__ import annotations

import tkinter as tk
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from tkinter import filedialog, messagebox, ttk

from PIL import Image

from semkit.filters import (
    BEST,
    BILATERAL,
    FALLBACK,
    GUIDE_LEVELS,
    GUIDED,
    NLM,
    PHASE_NAME,
    SHORT,
    _guided_epsilon,
    reference_warning,
)
from semkit.images import (
    raw_to_gray_native,
)
from semkit.optimizer import (
    BILATERAL_LEVELS,
    GRID_SIZE,
    NLM_LEVELS,
    _score_contributions,
    _strength_name,
    recovery_record,
    report_metadata,
)
from semkit.preparation import (
    Request,
    prepare_preview,
)
from semkit.recovery import (
    BoundaryOptions,
)
from semkit.storage import (
    staged_file,
    validate_path,
)


class PreviewControls:
    def _phase_active(self):
        return (
            self._filter_var.get() in (PHASE_NAME, BEST)
            and self._source_frame is not None
            and self._source_frame.bit_depth == 8
        )

    def _boundary_options(self, *, batch=False):
        second = bool(self.mask_second_boundary_var.get())
        isolated = bool(self.isolated_boundary_correction_var.get())
        gray = second and bool(self.gray_mask_var.get())
        return BoundaryOptions(
            dark_rise=bool(self.dark_rise_boundary_correction_var.get()),
            isolated=isolated,
            bright_radius=(
                max(0, min(30, self._safe_int_from_var(self.bright_isolated_correction_radius_var, 5)))
                if isolated
                else 5
            ),
            second=second,
            white=second and bool(self.white_mask_var.get()),
            gray=gray,
            gray_radius=(
                max(1, min(20, self._safe_int_from_var(self.gray_mask_radius_var, 3))) if gray else 3
            ),
            gray_pairs=bool(gray and self.gray_pairs_var.get()),
            restore_details=bool(self.restore_details_var.get()),
            highlights=bool(
                self.highlights_var.get()
                and self._filter_var.get() == BEST
                # Batch files may have different depths from the open single image.
                # The worker applies preprocessing only to its own 8-bit inputs.
                and (batch or self._source_frame is None or self._source_frame.bit_depth == 8)
            ),
        )

    def _recovery_record(self):
        return recovery_record(self._reports, self._winner)

    def _balance_record(self):
        return report_metadata(self._reports, self._winner).get("balance", {})

    def _recovery_state(self):
        record = self._recovery_record()
        carbon = report_metadata(self._reports, self._winner).get("carbon")
        if not record and not carbon:
            return "해당 없음"
        if not self._processing_used:
            return "미리보기만"
        if carbon:
            return "복원 및 C 확인" if record and record["applied"] else "C 원본 확인"
        return "복원 적용" if record["applied"] else "복원 생략"

    def _recovery_summary(self):
        record = self._recovery_record()
        carbon = report_metadata(self._reports, self._winner).get("carbon")
        change = f"C +{carbon['added']:,} / −{carbon['removed']:,}픽셀" if carbon else ""
        if not record:
            return change
        width = record["width"]
        desc = f"경계 폭 {width:.2f}px" if width is not None else record["reason"]
        if change:
            desc += " · " + change
        if record.get("ridge_only"):
            return desc + " · 미세 Si 복원"
        return desc + (" · C·Si 복원" if record["applied"] else " · 복원 생략")

    def _balance_state(self):
        record = self._balance_record()
        if not record:
            return "해당 없음"
        if not record["applied"]:
            return "꺼짐" if record["reason"] == "꺼짐" else "미적용"
        return "분석에 적용" if self._processing_used else "미리보기만"

    def _phase_advice(self):
        if (
            self.image_data is not None
            and self._preview_key is not None
            and self._histogram_valley_values is None
        ):
            return "검토 필요 · 자동 경계를 찾지 못했습니다. 경계값 탭에서 두 값을 확인하세요."
        if not self._phase_active():
            if self._source_frame is not None and self._source_frame.bit_depth == 16:
                info = self._source_frame.source_description
                return ("검토 필요 · " if "(추정)" in info else "") + info
            return "8비트 사진에서 C·SiC·Si 자동 전처리를 지원합니다."
        if self._selection_failed:
            return "검토 필요 · 전처리 없이 원본으로 분석합니다."
        if self._recovery_state() == "미리보기만":
            return "전처리는 미리보기에만 적용됩니다. 원본으로 측정합니다."
        if self._balance_state() == "미리보기만":
            return "보정은 미리보기에만 적용됩니다. 측정에는 원본 경계를 사용합니다."
        if self._processing_used:
            item = self._reports.get(self._winner, {})
            if note := item.get("edge_contact") or item.get("peak_warning"):
                return "검토 필요 · " + note
        reference = self._reports.get(self._winner, {}).get("reference_source", "")
        if reference.startswith("고명도"):
            return "검토 필요 · " + reference
        meta = report_metadata(self._reports, self._winner)
        audit = meta.get("audit", {})
        if self._processing_used and meta.get("cross_unavailable"):
            return "검토 필요 · 원본 대조 불가"
        if self._winner == FALLBACK:
            if meta.get("local_status") == "ok":
                try:
                    if self._get_threshold_values() == audit["bounds"]:
                        return "국소 교차 확인 · C 위치와 분율은 평가 상세에서 확인하세요."
                except (KeyError, ValueError, TypeError):
                    pass
                return "검토 필요 · 자동 경계 변경 후에는 교차 확인 결과를 사용할 수 없습니다."
            guidance = meta.get("guidance") or "통과한 후보가 없어 노이즈만 줄였습니다."
            if audit.get("warning"):
                guidance += " · " + audit["warning"]
            return "검토 필요 · " + guidance
        try:
            bounds = self._get_threshold_values()
        except (ValueError, TypeError):
            return "검토 필요 · 사용할 수 있는 경계가 없습니다."
        warning = reference_warning(self._refs, bounds, self._offset if self._processing_used else 0)
        if warning.startswith("검토 필요"):
            return warning
        record = self._recovery_record()
        checked = bool(record and record.get("corroborated") and bounds == record.get("bounds"))
        if self._processing_used and record:
            if (audit or meta.get("carbon")) and bounds != record["bounds"]:
                return "검토 필요 · 수동 경계로 측정합니다. 원본 대조 수치는 자동 경계 기준입니다."
            if audit.get("warning"):
                return "검토 필요 · " + audit["warning"] + " · 원본과 분석사진을 비교하세요."
            if record["applied"]:
                manual = bounds != record["bounds"]
                return (
                    "검토 필요 · 미세 C·Si 복원 후 수동 경계로 측정합니다."
                    if manual
                    else "검토 필요 · 평가 상세에서 C·Si 복원 전후 분율을 확인하세요."
                )
            if record.get("aligned") and not checked:
                name = record.get("adjusted", "Si")
                return f"검토 필요 · 원본 대조 후 {name} 경계를 조정했습니다. 두 화면을 비교하세요."
            if record.get("reason") == "흐림 감지 · 미세 복원 꺼짐":
                return "검토 필요 · " + record["reason"]
            if record["width"] is None:
                return "검토 필요 · " + record["reason"] + " · 복원 생략"
        if self._processing_used and not checked:
            decision = self._reports.get(self._winner, {}).get("decision", {})
            if decision.get("reason") and (
                decision.get("moves") or decision["reason"].startswith("저대비")
            ):
                return "검토 필요 · " + decision["reason"] + ". 평가 상세와 원본을 확인하세요."
        if (
            self._processing_used
            and not checked
            and self._reports.get(self._winner, {}).get("reference_source", "").startswith("저대비")
        ):
            return "검토 필요 · 저대비 보조 기준 사용. 미세 조직과 표면 자국을 확인하세요."
        if self._processing_used and self._balance_record().get("reason") == "보정 시 명암 범위 초과":
            return "검토 필요 · 명암 범위 초과 후 보정 실패. 원본 영역으로 비교했습니다."
        if self._processing_used and self._balance_record().get("applied"):
            return "검토 필요 · 위치별 밝기 보정 후 상 경계를 확인하세요."
        if warning:
            return warning
        if checked:
            return "원본을 두 영역으로 나눠 세 상의 밝기와 경계 안정성을 확인했습니다."
        return "세 후보의 대표 밝기가 각각의 분류 구간에 들어갑니다."

    def _update_phase_text(self):
        active = self._phase_active()
        if active:
            shift = f"    |    전처리 명암 이동  −{self._offset}" if self._offset else ""
            self._ref_label.set("자동 추정  " + self._ref_info() + shift)
        else:
            self._ref_label.set("상 자동 추정 꺼짐")
        msg = self._phase_advice()
        if (
            not active
            and self._source_frame is not None
            and self._source_frame.bit_depth == 8
            and not msg.startswith("검토 필요")
        ):
            msg = "정밀 최적 분석으로 전환하면 사진별 기준을 계산합니다."
        issue = msg.startswith(("검토 필요", "경계 근접"))
        color = "#526674" if self._balance_state() == "미리보기만" else "#A54517" if issue else "#25594D"
        self._phase_status.configure(foreground=color)
        self._phase_hint.set(msg)

    def _ref_info(self):
        if not self._phase_active():
            return ""
        prefix = "미리보기 · " if "미리보기만" in (self._balance_state(), self._recovery_state()) else ""
        return prefix + "  /  ".join(
            key + " " + (f"{v:.1f}" if v is not None else "미확인")
            for key, v in zip(("C", "SiC", "Si"), self._refs or (None,) * 3)
        )

    @staticmethod
    def _manual_defaults():
        return {
            PHASE_NAME: ("8", "0.8", "–"),
            NLM: ("8", "0.8", "–"),
            BILATERAL: ("20", "0.8", "–"),
            GUIDED: ("0.25", "0", "2"),
        }

    def _filter_controls(self):
        kind = self._filter_var.get()
        enabled = self._source_frame is None or self._source_frame.bit_depth == 8
        manual = enabled and kind in SHORT
        self._kind_combo.configure(state="readonly" if enabled else "disabled")
        self._measure_check.configure(state="normal" if enabled else "disabled")
        self._reset_btn.configure(state="normal" if enabled else "disabled")
        self._balance_button.configure(state="normal" if enabled and kind == BEST else "disabled")
        self._restore_check.configure(state="normal" if enabled and kind == BEST else "disabled")
        if hasattr(self, "_highlight_check"):
            self._highlight_check.configure(state="normal" if enabled and kind == BEST else "disabled")
        levels = (
            GUIDE_LEVELS if kind == GUIDED else BILATERAL_LEVELS if kind == BILATERAL else NLM_LEVELS
        )
        self._pass_combo.configure(state="readonly" if enabled and kind == GUIDED else "disabled")
        self._h_combo.configure(
            values=tuple(map(str, levels)), state="readonly" if manual else "disabled"
        )
        self._boost_combo.configure(state="readonly" if manual else "disabled")
        if kind != self._last_kind:
            if self._last_kind in SHORT:
                self._manual_values[self._last_kind] = (
                    self._noise_var.get(),
                    self._boost_var.get(),
                    self._pass_var.get(),
                )
            values = self._manual_values.get(kind)
            if values is None:
                values = ("자동",) * 3 if kind == BEST else ("–",) * 3
            self._noise_var.set(values[0])
            self._boost_var.set(values[1])
            self._pass_var.set(values[2])
            self._last_kind = kind

    def _build_preprocessing(self):
        self._source_frame = None
        self._preview_key = None
        self._processed_frame = None
        self._processing_used = False
        self._mode_label = "원본"
        self._compare_base = None
        self._winner, self._reports = "", {}
        self._filter_job = self._filter_poll = self._job_key = None
        self._cancel_grid = None
        self._grid_progress = [0]
        self._last_kind = None
        self._manual_values = self._manual_defaults()
        self._selection_failed = False
        self._filter_var = tk.StringVar(value=BEST)
        self._noise_var = tk.StringVar(value="8")
        self._boost_var = tk.StringVar(value="0.8")
        self._pass_var = tk.StringVar(value="2")
        self._for_measure = tk.BooleanVar(value=True)
        self._view_raw = tk.BooleanVar(value=False)
        self._pre_info = tk.StringVar(value="사진을 열면 처리 조건을 확인할 수 있습니다.")
        self._refs = None
        self._offset = 0
        self._ref_label = tk.StringVar(value="대표 밝기 대기 중")
        self._phase_hint = tk.StringVar(value="사진을 열면 영역별 밝기와 상 경계를 확인합니다.")
        self._balance_var = tk.BooleanVar(value=True)
        self._selection_line = tk.StringVar(value="네 가지 전처리의 강도와 선명화를 비교합니다.")

    def _save_prepared(self):
        if self._processed_frame is None or self.image_path is None:
            return
        import io

        src = self.image_path
        suffix = "_ROI" if self.roi_rect else ""
        filename = filedialog.asksaveasfilename(
            title="전처리한 분석 영역만 PNG로 저장",
            confirmoverwrite=True,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile=src.stem + suffix + "_filtered.png",
        )
        if not filename:
            return
        try:
            target = Path(filename)
            if target.suffix.lower() != ".png":
                raise ValueError("PNG 형식으로 저장하세요.")
            frame = self._processed_frame
            left, top, right, bottom = self.roi_rect or (0, 0, frame.width, frame.height)
            data = frame.array[top:bottom, left:right]
            from PIL.PngImagePlugin import PngInfo

            metadata = PngInfo()
            metadata.add_itxt("Filter", self._filter_var.get())
            if self._reports:
                import json

                metadata.add_itxt("Selection", self._winner)
                recovery = self._recovery_record()
                if recovery:
                    metadata.add_itxt(
                        "BlurRecovery",
                        json.dumps(
                            dict(
                                recovery,
                                usage=self._recovery_state(),
                                order=["C", "SiC", "Si"],
                                area_basis="ROI, automatic boundaries before masks and manual edits",
                            ),
                            ensure_ascii=False,
                        ),
                    )
                metadata.add_itxt(
                    "CandidateScores", json.dumps(self._reports, ensure_ascii=False), zip=True
                )
            kind, actual, sharpen = self._actual_parameters()
            if self._reports:
                info = report_metadata(self._reports, self._winner)
                metadata.add_itxt("ReferenceSource", info["reference_source"])
                metadata.add_itxt(
                    "SpatialBrightness",
                    json.dumps(
                        dict(
                            info["balance"],
                            usage=self._balance_state(),
                            coordinates="ROI pixel centers (x+.5)/width-.5, (y+.5)/height-.5",
                        ),
                        ensure_ascii=False,
                    ),
                )
                metadata.add_text("NoiseSigma", str(info["noise_sigma"]))
            if kind == GUIDED:
                if not self._reports:
                    metadata.add_text("NoiseSigma", str(self._manual_sigma))
                metadata.add_text("Guided_k", str(actual))
                metadata.add_text("GuidedIterations", str(self._actual_passes()))
                metadata.add_text(
                    "GuidedEpsilon",
                    str(
                        _guided_epsilon(
                            (
                                self._reports[GUIDED]["noise_sigma"]
                                if self._reports
                                else self._manual_sigma
                            ),
                            actual,
                        )
                    ),
                )
            elif kind == FALLBACK:
                metadata.add_itxt("Provisional", json.dumps(info["provisional"], ensure_ascii=False))
                metadata.add_text("LocalStatus", info.get("local_status", "hold"))
            else:
                metadata.add_text("Bilateral_sigmaColor" if kind == BILATERAL else "NLM_h", str(actual))
            metadata.add_itxt("PhaseReferences", self._ref_info())
            metadata.add_text("BrightnessShift", str(-self._offset))
            metadata.add_text("Sharpening", str(sharpen))
            metadata.add_text("ROI", str((left, top, right, bottom)))
            buf = io.BytesIO()
            Image.fromarray(data).save(
                buf,
                format="PNG",
                pnginfo=metadata,
                **({"dpi": frame.source_dpi} if frame.source_dpi else {}),
            )
            sources = [src, *(row.get("__path") for row in self.batch_results)]
            validate_path(target, sources, (".png",))
            with staged_file(target, exclusive=not target.exists(), stream=True) as output:
                output.write(buf.getbuffer())
                output.seek(0)
                with Image.open(output) as saved:
                    saved.verify()
            self.status_var.set(
                f"전처리 영역 저장 완료 · {data.shape[1]} × {data.shape[0]} · {target.name}"
            )
        except Exception as exc:
            messagebox.showerror("PNG 저장 오류", str(exc))

    def _reset_pre(self):
        self._filter_var.set(BEST)
        self._last_kind = None
        self._manual_values = self._manual_defaults()
        self._balance_var.set(True)
        self.restore_details_var.set(True)
        self._view_raw.set(False)
        self._for_measure.set(True)
        self._on_filter()

    def _on_filter(self, event=None):
        self._filter_controls()
        if self._source_frame is None:
            return
        preserve = (
            self._preview_key is not None
            and not self._for_measure.get()
            and self.image_data is self._source_frame
        )
        self._prepare_input()
        if self._filter_job is not None and preserve:
            self._pending_manual = True

    def _refresh_view_only(self):
        source = self._source_frame
        if source is None:
            return
        ready = self._processed_frame is not None
        viewing = ready and not self._view_raw.get()
        preview = self._processed_frame if viewing else source
        # Common display scale in both views. No per-view auto contrast.
        if viewing:
            shown = Image.fromarray(raw_to_gray_native(preview)).convert("RGB")
        else:
            shown = Image.fromarray(source.preview_rgb8)
        self.original_canvas.caption_var.set("전처리" if viewing else "원본")
        self.original_canvas.set_image(shown, preserve_view=True)
        self.original_canvas.set_roi_rect(self.roi_rect)
        self._update_phase_text()
        self._score_button.configure(state="normal" if self._reports else "disabled")
        self._compare_btn.configure(state="normal" if ready else "disabled")
        self._save_pre_btn.configure(state="normal" if ready else "disabled")
        self._balance_button.configure(
            state="normal" if source.bit_depth == 8 and self._filter_var.get() == BEST else "disabled"
        )
        if source.bit_depth != 8:
            self._pre_info.set("16비트 원본 밝기로 측정합니다. 전처리는 8비트 사진에만 적용됩니다.")
            return
        info = "왼쪽 화면 " + ("전처리" if viewing else "원본")
        info += "   |   분석·스포이드 " + ("전처리" if self._processing_used else "원본")
        if self._reports:
            if self._recovery_record():
                info += "   |   " + self._recovery_summary()
            info += "   |   위치별 밝기 보정 " + self._balance_state()
        if self._compare_base:
            a, b = self._compare_base
            fmt = lambda t: " / ".join(map(str, t)) if t is not None else "계산 불가"
            info += f"   |   기본 자동 경계   원본 {fmt(a)}   →   전처리 {fmt(b)}"
            if a and b and max(abs(p - (q + self._offset)) for p, q in zip(a, b)) >= 10:
                info += "   ·   경계 이동 큼, 분류 확인"
        if self.roi_rect is None:
            info += "    |    하단 정보 띠가 있으면 영역을 지정하세요."
        self._pre_info.set(info)

    def _cancel_selection(self):
        if self._cancel_grid is not None:
            self._cancel_grid.set()
            self._cancel_grid = None
        if self._filter_job is not None:
            self._filter_job.cancel()
            self._filter_job = None
        if self._filter_poll is not None:
            self.root.after_cancel(self._filter_poll)
            self._filter_poll = None
        self._job_key = None

    def _poll_selection(self, job, key):
        if job is not self._filter_job or self._job_key != key:
            return
        if not job.done():
            if key.kind == BEST and self._source_frame.bit_depth == 8:
                progress = f"강도·반복·선명화 비교 중    {self._grid_progress[0]} / {GRID_SIZE}"
                if self._selection_line.get() != progress:
                    self._selection_line.set(progress)
            self._filter_poll = self.root.after(40, self._poll_selection, job, key)
            return
        self._filter_poll = self._filter_job = self._job_key = self._cancel_grid = None
        try:
            state = job.result()
        except CancelledError:
            self.status_var.set("분석 중단")
            return
        except Exception as exc:
            self._selection_failed = True
            self._preview_key = None
            self._phase_hint.set("검토 필요 · 전처리 실패")
            self.status_var.set("전처리 실패 · " + str(exc))
            self._selection_line.set("설정을 확인한 후 분석 실행을 누르세요.")
            return
        self._preview_key = key
        self._processed_frame = state.processed
        self._refs, self._offset, self._manual_sigma = state.refs, state.offset, state.sigma
        self._winner, self._reports, self._compare_base = state.winner, state.reports, state.compare
        self._processing_used = key.measure and state.processed is not None
        self.image_data = state.processed if self._processing_used else self._source_frame
        self._mode_label = self._applied_name() if self._processing_used else "원본"
        if self._reports:
            self._selection_line.set(self._selection_summary())
        else:
            self._selection_line.set("직접 선택 · " + self._mode_label)
        self._refresh_view_only()
        self._histogram_counts = state.histogram
        self._histogram_base_valley_values, self._histogram_valley_values = state.first, state.thresholds
        self.histogram_canvas.set_histogram(
            state.histogram,
            self.image_data.max_value,
            state.first,
            state.thresholds,
            input_label=(
                (
                    "복원 후"
                    if (self._recovery_record() or {}).get("applied")
                    or report_metadata(self._reports, self._winner).get("carbon")
                    else "전처리 후"
                )
                if self._processing_used
                else "원본"
            ),
        )
        if state.thresholds is not None:
            lo, hi = state.thresholds
            self.valley_value_var.set(f"경계 자동설정 후보 · 어두운 {lo} / 밝은 {hi}   {state.note}")
        else:
            self.valley_value_var.set("경계 자동설정 후보 없음 · 입력 경계를 확인하세요.")
        self._update_histogram_threshold_lines()
        if state.thresholds is None and not self._pending_manual:
            if self.image_data.bit_depth == 16:
                self._update_phase_text()
                self.status_var.set("16비트 자동 경계 없음 · 두 경계를 확인하고 분석 실행을 누르세요.")
                return
            # Match the batch fallback. Never reuse the last ROI's numeric edits.
            self._set_threshold_value("dark", 110)
            self._set_threshold_value("bright", 180)
            self.valley_value_var.set("자동 경계 없음 · 기본 경계 110 / 180 확인 필요")
        if self._pending_manual or not self.auto_apply_valley_thresholds("계산 완료"):
            self.schedule_threshold_realtime_analysis()

    def _actual_parameters(self):
        kind = self._filter_var.get()
        if kind == BEST:
            if self._winner == FALLBACK:
                if report_metadata(self._reports, self._winner).get("provisional"):
                    return FALLBACK, None, 0.0
                return NLM, 8, 0.0
            meta = self._reports[self._winner]
            return self._winner, meta["strength"], meta["sharpen"]
        if kind == PHASE_NAME and self._refs is None:
            return NLM, int(self._noise_var.get()), 0.0
        return kind, self._strength_value(kind), float(self._boost_var.get())

    def _strength_value(self, kind):
        return (float if kind == GUIDED else int)(self._noise_var.get())

    def _actual_passes(self):
        return (
            self._reports[GUIDED]["iterations"] if self._winner == GUIDED else int(self._pass_var.get())
        )

    def _applied_name(self):
        kind, strength, amount = self._actual_parameters()
        if self._winner == FALLBACK:
            if kind == FALLBACK:
                evidence = report_metadata(self._reports, self._winner)["provisional"]
                prefix = (
                    "국소 교차 확인"
                    if report_metadata(self._reports, self._winner).get("local_status", "hold") != "hold"
                    else FALLBACK
                )
                return (
                    prefix
                    + " · 국소 잡음 보정"
                    + (" · 미세 Si 복원" if evidence.get("ridge_pixels") else "")
                )
            return FALLBACK + " · 유사 패턴 평균 (h=8, 선명화 0)"
        prefix = "정밀 · " if self._winner else ""
        repeats = f" · {self._actual_passes()}회" if kind == GUIDED else ""
        return f"{prefix}{SHORT[kind]} {_strength_name(kind)}={strength}{repeats} · 선명화 {amount:.1f}"

    def _selection_summary(self):
        pieces = []
        for name, r in self._reports.items():
            value = f"{r['score']:.2f}" if not r["reason"] else "제외"
            pieces.append(SHORT[name] + " " + value)
        engine = (
            "  ·  Rust"
            if any(v.get("rust_calls") for v in self._reports.values())
            else ("  ·  NumPy" if any(v.get("python_calls") for v in self._reports.values()) else "")
        )
        return self._applied_name() + "    |    " + "  ·  ".join(pieces) + engine

    def _selection_detail(self):
        if not self._reports:
            return
        edges = any(r.get("boundary") for r in self._reports.values())
        lines = [
            (
                "분리도 25 · 균일도 15 · 선명도 10 · 형상 20 · 안정성 10 · C–SiC 15 · SiC–Si 5"
                if edges
                else "분리도 30점 · 균일도 20점 · 선명도 20점 · 형상 20점 · 안정성 10점"
            ),
            "기존 자동 경계로 평가합니다. 점수는 성분 분석 정확도가 아닙니다.",
        ]
        if edges:
            lines.append("기존 최고점에서 0.35점 이내인 조합만 두 경계의 일치도를 반영해 비교합니다.")
        for key, item in self._reports.items():
            title = SHORT[key] + ("  ✓" if self._winner == key else "")
            if item["score"] is not None:
                title += f"   {item['score']:.2f}점"
            lines.append("\n" + title)
            if not item["reason"]:
                count = sum(not trial["reason"] for trial in item["trials"])
                repeat = f"   반복 {item['iterations']}회" if key == GUIDED else ""
                lines.append(
                    f"강도 {_strength_name(key)}={item['strength']}{repeat}   선명화 {item['sharpen']:.1f}   통과 {count}/{len(item['trials'])}"
                )
                if key == GUIDED:
                    lines.append(
                        f"잡음 추정값 {item['noise_sigma']:.2f}   정규화 계수 ε {item['epsilon']:.2f}"
                    )
            if item.get("parts"):
                lines.append(
                    "  /  ".join(f"{v:.2f}" for v in _score_contributions(item) if v is not None)
                )
            if item["reason"]:
                lines.append("제외 · " + item["reason"])
        lines.append("\n전체 조합은 엑셀의 ‘강도별 평가’ 시트에서 확인하세요.")
        counters = report_metadata(self._reports, self._winner)
        lines.append(
            "밝기 기준  "
            + counters["reference_source"].replace(
                " · 원본 대조 · 자동 경계 C", "\n원본 대조 · 자동 경계 C"
            )
        )
        if counters.get("audit"):
            lines.extend(
                [
                    "원본 대조 수치는 자동 경계 기준입니다. C 위치 일치는 두 영역이 겹치는 정도(Dice)입니다.",
                    "상대 차이는 대조 C를 기준으로 계산합니다. 대조 C가 없으면 상대 차이를 계산하지 않습니다.",
                ]
            )
        if counters.get("edge_contact"):
            lines.append(counters["edge_contact"])
        if provisional := counters.get("provisional"):
            signal = "두 밝기 피크" if provisional["peak"] else "밝은 피크 불명확 · 주변 경계 이용"
            if provisional.get("minority"):
                lines.append("참고용 분류 · 반복되는 조직 내부를 대조했습니다. 상 배정을 확인하세요.")
            else:
                lines.append(f"국소 분류 · {signal} · 경계 표본 {provisional['edges']:,}개")
            status = counters.get("local_status", "hold")
            if status == "ok":
                lines.append("원본 교차 확인 통과 · 자동 경계에서 기본 평균에 포함합니다.")
            elif status == "review":
                lines.append("원본을 확인하고 검토 승인 시 기본 평균에 포함할 수 있습니다.")
            else:
                lines.append("기본 평균과 표준편차에서 제외합니다.")
        if counters.get("recovery", {}).get("aligned"):
            info = counters["recovery"]
            for n, phase in enumerate(("C 후보", "Si")):
                if info["base"][n] != info["bounds"][n]:
                    lines.append(
                        f"원본 경계 대조 · {phase} 경계 {info['base'][n]} → {info['bounds'][n]}"
                    )
        if counters.get("peak_warning"):
            lines.append(counters["peak_warning"])
        decision = counters.get("decision", {})
        if decision.get("reason"):
            lines.append(decision["reason"])
        if decision.get("isolated"):
            before, after = decision["isolated"]
            support = min(decision["support"])
            lines.append(
                f"SiC·Si 고립점 {before:,} → {after:,}픽셀 · 변경 위치의 원본 이웃 지지율 {support:.1%} 이상"
            )
        if decision.get("moves"):
            lines.append(
                f"재평가 후보 {decision['alternate']} · 기본 자동 경계 기준(선택 보정·복원 전) C / SiC / Si 변화(%p) "
                + " / ".join(f"{x:+.3f}" for x in decision["moves"])
            )
        record = self._balance_record()
        state = self._balance_state()
        if record.get("applied"):
            model = {
                "gain": "비율",
                "offset": "차이",
                "strips": "구역별 두 피크",
                "planes": "두 밝기 구간의 기울기",
                "surface": "주변부 밝기 변화",
            }.get(record["model"], "위치별")
            lines.append(
                f"위치별 밝기 보정 {state} · {model} 보정 · 유효 구역 {record['inliers']}/{record['total']}"
            )
            if "strength" in record:
                lines.append(
                    f"보정 강도 {record['strength']:.0%} · 배율 {record['scale']:.5f} · 이동 {record['intercept']:.2f} · 최초 범위 초과 {record['clipped']}픽셀"
                )
            if "strength" not in record and record.get("scale", 1.0) < 1:
                lines.append(f"밝기 범위 조정 {record['scale']:.5f}배")
            lines.append(f"검증 구역 밝기 오차 {record['before']:.2f} → {record['after']:.2f}")
        else:
            lines.append("위치별 밝기 보정 " + (record.get("reason") or state))
        if "rust_calls" in counters:
            lines.append(
                f"경계 탐색  Rust {counters['rust_calls']}회 · Python {counters['python_calls']}회"
            )
        recovery = self._recovery_record()
        if recovery:
            lo, hi = recovery["bounds"]
            lines.extend(
                [
                    "",
                    self._recovery_summary() + " · " + self._recovery_state(),
                    f"경계 표본 {recovery['samples']}개 · 흐림 기준 {recovery['limit']}px · 자동 경계 {lo} / {hi}",
                ]
            )
            if recovery["applied"]:
                lines.append(
                    f"분류 변경 {recovery['changed']:,}픽셀 · 자동 경계 기준, 수동 조정 및 마스크 적용 전"
                )
                for name, before, after in zip(
                    ("C 후보", "SiC 후보", "Si 후보"), recovery["before"], recovery["after"]
                ):
                    lines.append(f"{name}   {before:.3f}% → {after:.3f}%   ({after - before:+.3f}%p)")
        content = "\n".join(lines)
        popup = tk.Toplevel(self.root)
        popup.title("평가 상세 · " + (self.image_path.name if self.image_path else "전처리 비교"))
        popup.transient(self.root)
        popup.geometry(
            f"{min(780, popup.winfo_screenwidth() - 60)}x{min(700, popup.winfo_screenheight() - 100)}"
        )
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(1, weight=1)
        bar = ttk.Frame(popup, padding=(12, 10))
        bar.grid(row=0, column=0, sticky="ew", columnspan=2)
        ttk.Label(bar, text="전처리 비교 결과", style="SEM.Title.TLabel").pack(side="left")
        ttk.Button(bar, text="닫기", command=popup.destroy).pack(side="right")

        def copy():
            popup.clipboard_clear()
            popup.clipboard_append(content)
            copy_button.configure(text="복사 완료")

        copy_button = ttk.Button(bar, text="전체 복사", command=copy)
        copy_button.pack(side="right", padx=6)
        text = tk.Text(
            popup, wrap="word", font=("맑은 고딕", 10), padx=16, pady=12, spacing3=5, relief="flat"
        )
        scroll = ttk.Scrollbar(popup, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.grid(row=1, column=0, sticky="nsew")
        scroll.grid(row=1, column=1, sticky="ns")
        text.tag_configure("section", foreground="#065f55", font=("맑은 고딕", 11, "bold"), spacing1=7)
        for line in lines:
            if line.startswith("\n"):
                text.insert("end", line.strip() + "\n", "section")
            else:
                text.insert("end", line + "\n")
        text.configure(state="disabled")
        popup.bind("<Escape>", lambda e: popup.destroy())
        text.focus_set()

    def _prepare_input(self):
        if self._closing or self._roi_blocked or self._source_frame is None:
            return False
        kind = self._filter_var.get()
        key = Request(
            self.roi_rect,
            kind,
            self._strength_value(kind) if kind in SHORT else None,
            float(self._boost_var.get()) if kind in SHORT else None,
            int(self._pass_var.get()) if kind == GUIDED else None,
            bool(kind == BEST and self._balance_var.get()),
            self._boundary_options(),
            bool(self._for_measure.get()),
        )
        if self._filter_job is not None and key == self._job_key:
            return False
        if self._preview_key == key:
            return True
        self._cancel_selection()
        self._invalidate_analysis()
        self._preview_key = self._processed_frame = self._compare_base = self._refs = None
        self._winner, self._reports, self._offset = "", {}, 0
        self._histogram_counts = self._histogram_base_valley_values = self._histogram_valley_values = (
            None
        )
        self._selection_failed = self._processing_used = self._pending_manual = False
        self.image_data = self._source_frame
        self._mode_label = "계산 중"
        self.threshold_probe_marker = None
        self.update_markers()
        self._refresh_view_only()
        self.histogram_canvas.set_histogram(None, self.image_data.max_value, None)
        self.valley_value_var.set("경계 자동설정 대기")
        self._phase_hint.set("분석 영역 안에서 상 경계를 찾고 있습니다.")
        self._phase_status.configure(foreground="#245BE0")
        self._selection_line.set("전처리 및 경계 계산 중…")
        self.status_var.set("전처리 및 경계 계산 중…")
        self._job_key = key
        self._cancel_grid = Event()
        self._grid_progress = [0]
        try:
            self._filter_job = self._submit_work(
                prepare_preview, self._source_frame, key, self._cancel_grid, self._grid_progress
            )
        except (RuntimeError, OSError, MemoryError) as exc:
            self._cancel_selection()
            self._selection_failed = True
            self._selection_line.set("전처리 시작 실패 · 분석 실행을 눌러 다시 시도하세요.")
            self._phase_hint.set("처리 대기")
            self.status_var.set(f"전처리 시작 실패 · {exc}")
            return False
        self._status_feedback()
        self._filter_poll = self.root.after(25, self._poll_selection, self._filter_job, key)
        return False

    def _update_histogram_for_current_image(self):
        self._prepare_input()
