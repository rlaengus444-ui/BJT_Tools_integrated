from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from semkit.filters import (
    FALLBACK,
    SHORT,
)
from semkit.optimizer import (
    _score_contributions,
    _strength_name,
    report_metadata,
)
from semkit.storage import (
    ImageCache,
    _attach_analysis_png,
    commit_book,
)
from semkit.workers import DeferredAttachment


def _dark_note(cell):
    from openpyxl.comments import Comment

    cell.comment = Comment(
        "이 값은 단면에서 가장 어둡게 분류된 영역의 면적비입니다. 기공이나 입자 탈락부가 포함될 수 있어 유리 탄소 함량을 뜻하지 않습니다.",
        "SEM 분석기",
    )
    cell.comment.width = 310
    cell.comment.height = 90


def _write_carbon_comparison(book, entries):
    """Export raw counts at the automatic cuts, separate from any later manual edits."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    entries = [(index, title, record, bounds) for index, title, record, bounds in entries if record]
    if not entries:
        return
    grid = book.create_sheet("C 원본 대조")
    grid.append(
        [
            "결과 행",
            "파일 제목",
            "C 자동 분율(%)",
            "C 원본 대조(%)",
            "절대 차이(%p)",
            "상대 차이(%)",
            "위치 일치 Dice(%)",
            "대조 시 주의 사항",
            "분석 픽셀",
            "C 자동 픽셀",
            "C 대조 픽셀",
            "C 공통 픽셀",
            "자동만 C",
            "대조만 C",
            "C 자동 경계",
            "Si 자동 경계",
            "Si·SiC 최대 차이(%p)",
            "비교 조건",
            "대조 C 중 자동 미검출(%)",
            "자동 C 중 대조 미검출(%)",
        ]
    )
    grid.freeze_panes = "C2"
    grid.sheet_view.showGridLines = False
    grid.row_dimensions[1].height = 32
    for cell, width in zip(
        grid[1],
        (11, 43, 19, 20, 18, 17, 22, 46, 16, 17, 17, 16, 14, 14, 16, 16, 25, 47, 30, 30),
        strict=True,
    ):
        cell.fill = PatternFill("solid", fgColor="155649")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(vertical="center", horizontal="center")
        grid.column_dimensions[get_column_letter(cell.column)].width = width
    _dark_note(grid["C1"])
    from openpyxl.comments import Comment

    for key, title, other in (("S1", "원본 대조", "자동 분석"), ("T1", "자동 분석", "원본 대조")):
        grid[key].comment = Comment(
            f"{title}에서 C로 분류한 위치 중 {other}에서 C로 분류하지 않은 비율입니다. "
            "분모가 0이면 비워 둡니다. 두 추정 방법 사이의 차이이며 실제 검출 오류율은 아닙니다.",
            "SEM 분석기",
        )
    column_count = grid.max_column
    for output_row, (i, name, audit, applied) in enumerate(entries, 2):
        n = audit["size"]
        c = audit["measured"][0]
        source = audit["reference"][0]
        hit = audit["intersection"]
        warning = audit["warning"]
        pair = audit["bounds"]
        note = "8비트 자동 경계 · 마스크 적용 전"
        if applied and tuple(pair) != tuple(applied):
            note = "경계 변경 전 대조값 · 저장된 분율과 다를 수 있음"
        grid.append(
            [
                i,
                name,
                100 * c / n,
                100 * source / n,
                100 * abs(c - source) / n,
                audit["relative"],
                None if audit["dice"] is None else 100 * audit["dice"],
                warning or None,
                n,
                c,
                source,
                hit,
                c - hit,
                source - hit,
                *pair,
                audit["si_delta"],
                note,
                100 * (source - hit) / source if source else None,
                100 * (c - hit) / c if c else None,
            ]
        )
        line = output_row
        for cell in next(grid.iter_rows(min_row=line, max_row=line, max_col=column_count)):
            if isinstance(cell.value, str):
                cell.data_type = "s"
            if cell.column in (3, 4, 5, 6, 7, 17, 19, 20):
                cell.number_format = "0.0000"
            if line % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="F0F7F5")
        if warning:
            grid.cell(line, 8).fill = PatternFill("solid", fgColor="FFEAC3")
    grid.auto_filter.ref = grid.dimensions


def _automatic_records(rows):
    for i, row in enumerate(rows, 2):
        selection = row.get("__selection")
        if selection and selection[2]:
            winner, reports, _ = selection
            meta = report_metadata(reports, winner)
            yield i, row["파일 제목"], meta.get("audit"), row.get("__input", ())[2:4]


def phase_columns(rows, default):
    """Rows are in brightness order, even when users rename the phases between images."""
    names = {tuple(row.get("__names", default)) for row in rows}
    if len(names) > 1:
        return ("어두운 상", "중간 상", "밝은 상")
    return next(iter(names), tuple(default))


@dataclass(frozen=True)
class FractionSummary:
    """One admission rule and one set of statistics for Tk and both workbook types."""

    count: int
    measured: int
    total: int
    rows: tuple

    @property
    def scope(self):
        return f"기본 {self.count}장 · 검토 {self.measured - self.count}장 · 미측정 {self.total - self.measured}장"

    def description(self, index):
        if index >= 2:
            return f"참고 · 검토 포함 {self.measured}장" + (
                " · 표본 부족" if index == 3 and self.measured < 2 else ""
            )
        if not self.count:
            return "기본 집계 대상 없음 · " + self.scope
        return self.scope + (" · 표본 부족" if index == 1 and self.count < 2 else "")


def _summary(values, labels):
    if not values:
        return tuple((label, None, None, None) for label in labels)
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (len(values), 3) or not np.isfinite(a).all():
        raise ValueError("저장할 분율을 확인하세요.")
    std = a.std(axis=0, ddof=1).tolist() if len(a) > 1 else [None] * 3
    return ((labels[0], *a.mean(axis=0).tolist()), (labels[1], *std))


def fraction_summary(records):
    measured = []
    accepted = []
    total = 0
    for values, include in records:
        total += 1
        if values is not None:
            measured.append(values)
            if include:
                accepted.append(values)
    rows = _summary(accepted, ("Mean", "Std"))
    if len(accepted) != len(measured):
        rows += _summary(measured, ("참고 평균", "참고 표준편차"))
    return FractionSummary(len(accepted), len(measured), total, rows)


def _blocked(row):
    selection = row.get("__selection")
    return bool(
        row.get("__default_bounds")
        or row.get("__failed")
        or (
            selection
            and selection[2]
            and selection[0] == FALLBACK
            and report_metadata(selection[1], selection[0]).get("local_status", "hold") == "hold"
        )
    )


def can_review(row):
    return not _blocked(row) and row.get("__quality") in ("검토 필요", "경계 근접")


def reviewed(row):
    return bool(row.get("__approved")) and can_review(row)


def include_snapshot(row):
    return reviewed(row) or (
        not _blocked(row) and row.get("__quality") in ("자동 전처리 꺼짐", "구간 일치", "완료")
    )


def group_approved(row):
    return bool(getattr(row, "reviewable", False) and row.approved and row[1] is not None)


def group_label(row):
    return ("검토 승인 · " if group_approved(row) else "") + row[0]


def snapshot_summary(rows):
    return fraction_summary(
        (tuple(r[f"__percent_{i}"] for i in range(1, 4)), include_snapshot(r)) for r in rows
    )


def group_summary(rows, total):
    def entries():
        for i in range(total):
            row = rows.get(i)
            yield (row[1], row[0] == "완료" or group_approved(row)) if row else (None, False)

    return fraction_summary(entries())


class PercentReport:
    def __init__(self, names):
        self.names = tuple(names)

    def _write_area_percent_xlsx(
        self, path: Path, rows: list[dict[str, object]], attach_images: bool = False
    ) -> None:
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
            from openpyxl.utils import get_column_letter
        except Exception as exc:
            raise RuntimeError(
                "XLSX 저장 구성 요소를 불러올 수 없습니다. openpyxl 설치 상태를 확인하세요."
            ) from exc

        names = phase_columns(rows, self.names)
        mixed = any(tuple(row.get("__names", names)) != names for row in rows)
        headers = ["파일 제목", *[f"{name}(%)" for name in names]]
        if attach_images:
            headers.append("분석 결과 이미지")
        headers.append("자동 기준 확인")
        summary = snapshot_summary(rows)
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "분석 결과"
        detail = workbook.create_sheet("분석 조건")
        detail.append(
            [
                "파일 제목",
                "분석 입력",
                "ROI (x0, y0, x1, y1)",
                "어두운 경계",
                "밝은 경계",
                "비트 수",
                "흰색 마스크",
                "회색 마스크",
                "회색 마스크 반경",
                "자동 추정 밝기 (이동 전)",
                "상 기준과 경계 비교",
                "분석 명암 이동",
                "위치별 밝기 보정",
                "미적용 이유",
                "추정 방식",
                "가로 계수",
                "세로 계수",
                "유효 구역",
                "전체 구역",
                "검증 오차 전",
                "검증 오차 후",
                "최초 범위 초과 픽셀",
                "미세 조직 복원",
                "복원 판정",
                "경계 폭(px)",
                "경계 표본 수",
                "흐림 기준(px)",
                "복원 전 자동 암부 경계",
                "복원 전 자동 밝은 경계",
                "분류 변경 픽셀",
                *(
                    f"{stage} {name} 후보(%, 자동 경계·마스크 전)"
                    for stage in ("복원 전", "복원 후")
                    for name in ("C", "SiC", "Si")
                ),
                "밝기 보정 강도(%)",
                "범위 조정 배율",
                "범위 조정 이동",
                "고명도 보조 사용",
                "추정 근거",
                "미세 밝은 점 보정",
                "상 이름",
                "원본 전체 경로",
                "분석 상한",
                "원본 형식 및 범위 근거",
            ]
        )
        detail.freeze_panes = "A2"
        for j, w in enumerate(
            [34, 42, 30, 15, 15, 12, 18, 18, 21, 48, 76, 18, 22, 43, 16, 16, 16, 14, 14, 18, 18, 20], 1
        ):
            detail.column_dimensions[get_column_letter(j)].width = w
        for j in range(23, detail.max_column + 1):
            detail.column_dimensions[get_column_letter(j)].width = 42 if j >= 31 else 25
        detail.column_dimensions[get_column_letter(44)].width = 72
        for row_number, r in enumerate(rows, 2):
            detail.append(
                [
                    r["파일 제목"],
                    *r.get("__input", []),
                    *r.get("__balance", []),
                    *r.get("__recovery", []),
                    *r.get("__fit", []),
                    *r["__settings"],
                    str(r.get("__path") or ""),
                    r.get("__range"),
                    r.get("__source"),
                ]
            )
            for cell in detail[row_number]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"

        if any(r.get("__field_note") for r in rows):
            col = detail.max_column + 1
            detail.cell(1, col, "보정 계수 해석 (원본 축)")
            detail.column_dimensions[get_column_letter(col)].width = 62
            for j in (16, 17):
                detail.column_dimensions[get_column_letter(j)].width = 38
            for idx, row in enumerate(rows, 2):
                detail.cell(idx, col, row.get("__field_note") or None)

        if any(map(reviewed, rows)):
            col = detail.max_column + 1
            detail.cell(1, col, "검토 승인 전 판정")
            detail.column_dimensions[get_column_letter(col)].width = 30
            for idx, row in enumerate(rows, 2):
                if reviewed(row):
                    detail.cell(idx, col, row["__quality"] + " → 검토 승인")

        if any(r.get("__crop", "꺼짐") != "꺼짐" for r in rows):
            col = detail.max_column + 1
            detail.cell(1, col, "검은 외곽 자동 크롭")
            detail.column_dimensions[get_column_letter(col)].width = 38
            for idx, row in enumerate(rows, 2):
                detail.cell(idx, col, row.get("__crop", "꺼짐"))
        if any(r.get("__selection") for r in rows):
            audit = workbook.create_sheet("재평가 판정")
            audit.append(
                [
                    "결과 행",
                    "파일 제목",
                    "판정",
                    "밝기 간격",
                    "잡음 추정",
                    "1차 방식",
                    "재평가 방식",
                    "재평가 강도",
                    "선명화",
                    "반복",
                    "기본 경계 C 차이(%p)",
                    "기본 경계 SiC 차이(%p)",
                    "기본 경계 Si 차이(%p)",
                    "비교 시점",
                ]
            )
            audit.freeze_panes = "C2"
            for j in range(1, 15):
                audit.column_dimensions[get_column_letter(j)].width = 40 if j in (2, 3, 14) else 25
            scores = workbook.create_sheet("전처리 비교")
            scores.append(
                [
                    "결과 행",
                    "파일 제목",
                    "사용 여부",
                    "후보",
                    "평가",
                    "총점",
                    "분리도",
                    "균일도",
                    "선명도",
                    "형상",
                    "안정성",
                    "제외 이유",
                    "강도 항목",
                    "강도",
                    "선명화",
                    "명암 이동",
                    "통과 조합 수",
                    "반복 횟수",
                    "잡음 추정값",
                    "정규화 계수 ε",
                    "밝기 기준",
                    "C–SiC(15)",
                    "SiC–Si(5)",
                    "기존 총점",
                ]
            )
            grid = workbook.create_sheet("강도별 평가")
            grid.append(
                [
                    "결과 행",
                    "파일 제목",
                    "사용 여부",
                    "후보",
                    "평가",
                    "강도 항목",
                    "강도",
                    "선명화",
                    "총점",
                    "분리도",
                    "균일도",
                    "선명도",
                    "형상",
                    "안정성",
                    "명암 이동",
                    "어두운 경계",
                    "밝은 경계",
                    "제외 이유",
                    "반복 횟수",
                    "잡음 추정값",
                    "정규화 계수 ε",
                    "밝기 기준",
                    "C–SiC(15)",
                    "SiC–Si(5)",
                    "기존 총점",
                ]
            )
            emphasis = {
                "선택": PatternFill("solid", fgColor="D3F1E2"),
                "방식별 최고": PatternFill("solid", fgColor="E5F1FE"),
            }
            grid_index = score_index = audit_index = 1
            columns = grid.max_column
            for num, row in enumerate(rows, 2):
                if not row.get("__selection"):
                    continue
                winner, reports, used = row["__selection"]
                first = report_metadata(reports, winner)
                dec = first.get("decision", {})
                status = dec.get("reason") or ("재평가 적용" if dec.get("moves") else "선택 유지")
                local = "보류" if first.get("local_status", "hold") == "hold" else "국소 교차 확인"
                audit.append(
                    [
                        num,
                        row["파일 제목"],
                        local if winner == FALLBACK else status,
                        dec.get("gap"),
                        first.get("noise_sigma"),
                        dec.get("primary", SHORT.get(winner)),
                        dec.get("alternate"),
                        dec.get("strength"),
                        dec.get("sharpen"),
                        dec.get("iterations"),
                        *dec.get("moves", [None] * 3),
                        "기본 자동 경계 기준(선택 보정·복원 전)",
                    ]
                )
                audit_index += 1
                audit.cell(audit_index, 2).data_type = "s"
                for k, meta in reports.items():
                    state = (
                        ("선택 보류" if local == "보류" else local)
                        if winner == FALLBACK
                        else "선택" if winner == k else "제외" if meta["reason"] else "후보"
                    )
                    status = (
                        "미리보기"
                        if not used
                        else (
                            ("선택 보류" if local == "보류" else local) if winner == FALLBACK else "분석"
                        )
                    )
                    parts = _score_contributions(meta)
                    scores.append(
                        [
                            num,
                            row["파일 제목"],
                            status,
                            SHORT[k],
                            state,
                            meta["score"],
                            *parts[:5],
                            meta["reason"],
                            _strength_name(k),
                            meta.get("strength"),
                            meta.get("sharpen"),
                            -meta["offset"] if meta.get("offset") is not None else None,
                            sum(not trial["reason"] for trial in meta["trials"]),
                            meta.get("iterations"),
                            meta.get("noise_sigma"),
                            meta.get("epsilon"),
                            meta.get("reference_source"),
                            *parts[5:],
                            meta.get("original_score", meta.get("score")),
                        ]
                    )
                    for trial in meta["trials"]:
                        preferred = all(
                            meta.get(attr) == trial.get(attr)
                            for attr in ("strength", "sharpen", "iterations")
                        )
                        tag = (
                            "제외"
                            if trial["reason"]
                            else (
                                "선택"
                                if preferred and winner == k
                                else "방식별 최고" if preferred else "후보"
                            )
                        )
                        metrics = _score_contributions(trial)
                        grid.append(
                            [
                                num,
                                row["파일 제목"],
                                status,
                                SHORT[k],
                                tag,
                                _strength_name(k),
                                trial["strength"],
                                trial["sharpen"],
                                trial["score"],
                                *metrics[:5],
                                -trial["offset"] if trial.get("offset") is not None else None,
                                *trial.get("bounds", (None, None)),
                                trial["reason"],
                                trial.get("iterations"),
                                meta.get("noise_sigma"),
                                trial.get("epsilon"),
                                meta.get("reference_source"),
                                *metrics[5:],
                                trial.get("original_score", trial.get("score")),
                            ]
                        )
                        grid_index += 1
                        grid.cell(grid_index, 2).data_type = "s"
                        if tag in emphasis:
                            for j in range(1, columns + 1):
                                grid.cell(grid_index, j).fill = emphasis[tag]
                    score_index += 1
                    scores.cell(score_index, 2).data_type = "s"
            for tab, widths in [
                (
                    scores,
                    (11, 34, 17, 20, 15, 11, 14, 14, 14, 14, 14, 36, 17, 10, 11, 12, 15, 12, 17, 19, 30),
                ),
                (
                    grid,
                    (
                        11,
                        34,
                        17,
                        20,
                        15,
                        17,
                        10,
                        11,
                        11,
                        14,
                        14,
                        14,
                        14,
                        14,
                        12,
                        15,
                        15,
                        36,
                        12,
                        17,
                        19,
                        30,
                    ),
                ),
            ]:
                tab.freeze_panes = "C2"
                tab.auto_filter.ref = tab.dimensions
                for j, w in enumerate(widths + (15, 15, 15), 1):
                    tab.column_dimensions[get_column_letter(j)].width = w
                    tab.cell(1, j).font = Font(bold=True)
                    tab.cell(1, j).fill = PatternFill("solid", fgColor="D9EAF7")
        header_fill = PatternFill("solid", fgColor="D9EAF7")
        summary_fill = PatternFill("solid", fgColor="E1F2ED")
        thin_side = Side(style="thin", color="D9D9D9")
        border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        center = Alignment(horizontal="center", vertical="center")
        right = Alignment(horizontal="right", vertical="center")
        left = Alignment(horizontal="left", vertical="center")

        for column_index, header in enumerate(headers, start=1):
            cell = sheet.cell(row=1, column=column_index, value=header)
            cell.data_type = "s"
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = center
            cell.border = border

        _dark_note(sheet.cell(1, 2))
        auto_fills = {
            "검토 필요": PatternFill("solid", fgColor="FFE1D8"),
            "경계 근접": PatternFill("solid", fgColor="FFF1C0"),
            "구간 일치": PatternFill("solid", fgColor="DAF2EA"),
        }
        for cell in detail[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
        detail.auto_filter.ref = detail.dimensions
        # Preserve individual measurements, even when excluded from primary statistics.
        for row_index, row in enumerate(rows, start=2):
            for column_index, header in enumerate(headers, start=1):
                if column_index == len(headers):
                    prefix = "검토 승인 · " if reviewed(row) else ""
                    value = (
                        prefix
                        + row.get("__quality", "미확인")
                        + (" · 기본 포함" if include_snapshot(row) else " · 기본 제외")
                    )
                elif attach_images and column_index == len(headers) - 1:
                    value = "첨부됨" if row.get("__png") is not None else ""
                elif column_index == 1:
                    value = str(row["파일 제목"])
                else:
                    value = float(row[f"__percent_{column_index - 1}"])
                cell = sheet.cell(row=row_index, column=column_index, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                cell.border = border
                if isinstance(value, float):
                    cell.number_format = "0.000"
                    cell.alignment = right
                else:
                    cell.alignment = left if column_index == 1 else center

            fill = auto_fills.get("구간 일치" if reviewed(row) else row.get("__quality"))
            if fill:
                sheet.cell(row_index, len(headers)).fill = fill
                detail.cell(row_index, 11).fill = fill
                if row.get("__quality") == "검토 필요":
                    sheet.cell(row_index, 1).fill = fill

        # Mean / Std 요약 행
        summary_start = len(rows) + 3
        for offset, summary_row in enumerate(summary.rows):
            fill = summary_fill if offset < 2 else PatternFill("solid", fgColor="FFF1D7")
            row_index = summary_start + offset
            for column_index, value in enumerate(summary_row, start=1):
                cell = sheet.cell(row=row_index, column=column_index, value=value)
                cell.border = border
                cell.fill = fill
                cell.font = Font(bold=(column_index == 1))
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"
                    cell.alignment = right
                else:
                    cell.alignment = left if column_index == 1 else center
            summary_note = summary.description(offset)
            if mixed:
                summary_note += " · 밝기순 집계, 상 이름은 분석 조건 참조"
            scope = sheet.cell(row_index, len(headers), summary_note)
            scope.fill, scope.border, scope.alignment = fill, border, center
            if attach_images:
                image_column = len(headers) - 1
                cell = sheet.cell(row=row_index, column=image_column, value="")
                cell.border = border
                cell.fill = fill

        # 시트 보기와 기본 레이아웃
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, len(rows) + 1)}"
        sheet.column_dimensions["A"].width = 28
        for column_index in range(2, len(headers) + 1):
            header = headers[column_index - 1]
            column_letter = get_column_letter(column_index)
            if header == "분석 결과 이미지":
                sheet.column_dimensions[column_letter].width = 26
            else:
                sheet.column_dimensions[column_letter].width = max(12, min(20, len(header) + 4))

        sheet.column_dimensions[get_column_letter(len(headers))].width = 82 if mixed else 60

        # 분석 결과 이미지 실제 삽입
        if attach_images:
            image_column_letter = get_column_letter(len(headers) - 1)
            for row_index, row in enumerate(rows, start=2):
                png = row.get("__png")
                if png is None:
                    raise ValueError("분석 결과 이미지가 없습니다.")
                _attach_analysis_png(sheet, image_column_letter, row_index, png)
        _write_carbon_comparison(workbook, _automatic_records(rows))
        commit_book(workbook, path, (r.get("__path") for r in rows))


def group_values(index, paths, rows):
    row = rows.get(index, ("미실행", None, None, ""))
    pcts, bounds, method = row[1:4]
    return [
        index + 1,
        paths[index].name,
        *([f"{p:.3f}" for p in pcts] if pcts else [""] * 3),
        group_label(row),
        method,
        *(bounds or ("", "")),
    ]


def _format_batch(sheet, rows, config):
    """Keep warnings visible at normal zoom, without changing the exported columns or data."""
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill

    center = Alignment(horizontal="center", vertical="center")
    normal = Alignment(vertical="center", wrap_text=True)
    number = Alignment(horizontal="right", vertical="center", indent=1)
    header = PatternFill("solid", fgColor="16443F")
    ink = Font(name="맑은 고딕", size=10, color="173E3A")
    title = Font(name="맑은 고딕", size=10, color="FFFFFF", bold=True)
    tint = PatternFill("solid", fgColor="F1F7F6")
    colors = {
        "accepted": ("DDF3EB", "095B45"),
        "review": ("FFF2D5", "804F09"),
        "hold": ("FCE5E1", "913728"),
        "empty": ("F0F2F4", "465768"),
    }
    styles = {
        k: (PatternFill("solid", fgColor=fill), Font(name="맑은 고딕", size=10, bold=True, color=fg))
        for k, (fill, fg) in colors.items()
    }
    for page in (sheet, config):
        for cell in page[1]:
            cell.fill, cell.font, cell.alignment = header, title, center
        page.row_dimensions[1].height = 28
    sheet["F1"].comment = Comment(
        "기본 평균과 표준편차에는 완료와 검토 승인만 포함됩니다. 선택 보류와 자동 경계 실패는 승인할 수 없습니다.",
        "SEM 분석기",
    )
    sheet["F1"].comment.width = 310
    for i, line in enumerate(sheet.iter_rows(min_row=2, max_row=len(rows) + 1)):
        row = rows[i]
        if not row or row[1] is None:
            tag = "empty"
        elif row[0] == "완료" or group_approved(row):
            tag = "accepted"
        else:
            tag = "review" if getattr(row, "reviewable", False) else "hold"
        idx = i + 2
        for cell in line:
            cell.font = ink
            cell.alignment = (
                normal
                if cell.column in (2, 6, 7) or cell.column >= 10
                else (number if 3 <= cell.column <= 5 else center)
            )
            if i % 2:
                cell.fill = tint
        status = sheet.cell(idx, 6)
        status.fill, status.font = styles[tag]
        # Warn even when no pictures are attached. Long paths can still be copied from the formula bar.
        nlines = max(2, 1 + len(str(status.value)) // 28)
        dim = sheet.row_dimensions[idx]
        dim.height = max(dim.height or 0, min(180, nlines * 18))
    for idx in range(len(rows) + 3, sheet.max_row + 1):
        sheet.row_dimensions[idx].height = 34
        for c in sheet[idx]:
            c.alignment = number if 3 <= c.column <= 5 else normal
    config.column_dimensions["B"].width = 108
    config.freeze_panes = "B2"
    for line in config.iter_rows(min_row=2):
        config.row_dimensions[line[0].row].height = 23
        for c in line:
            c.font, c.alignment = ink, normal
            if c.column == 1:
                c.fill = tint


class GroupReport:
    def __init__(self, paths, headers, settings, rows):
        self.paths = tuple(paths)
        self.headers = tuple(headers)
        self.settings = dict(settings)
        self.rows = dict(rows)

    def values(self, i):
        return group_values(i, self.paths, self.rows)

    def write(self, path, attach, *, stop=None, progress=None):
        stop = stop or Event()
        # Late attachment may require a slow replay. It runs in the existing export worker.
        # Never modify the measured rows or the destination if the source has changed.
        with ExitStack() as stack:
            pictures = {}
            cache = None
            if attach:
                for i, row in self.rows.items():
                    if row[1] is None:
                        continue
                    image = row[6]
                    if isinstance(image, DeferredAttachment):
                        if cache is None:
                            cache = stack.enter_context(closing(ImageCache()))
                        if stop.is_set():
                            raise CancelledError()
                        if progress is not None:
                            progress(len(pictures))
                        image = image.materialize(self.paths[i], self.settings, cache, stop)
                    pictures[i] = image
            if stop.is_set():
                raise CancelledError()
            if progress is not None:
                progress(None)
            self._write(path, attach, pictures)

    def _write(self, path, attach, pictures):
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter

        book = Workbook()
        sheet = book.active
        sheet.title = "사진별 분율"
        sheet.freeze_panes = "C2"
        headers = [*self.headers, "분석 영역 (x0,y0,x1,y1)", "파일 경로", "위치별 밝기 보정"]
        # Use one schema to keep optional columns, captions and drawing anchors in sync.
        optional = []
        if attach:
            optional.append(("분석 결과 이미지", 28, None))
        if self.settings["crop"]:
            optional.append(("검은 외곽 자동 크롭", 38, 7))
        optional.append(("추정 근거", 42, 8))
        if any(getattr(row, "calibration", "") for row in self.rows.values()):
            optional.append(("위치별 밝기 보정 계수 (원본 축)", 85, "calibration"))
        widths = [9, 43, 16, 16, 16, 62, 30, 14, 14, 32, 45, 36]
        image_column = get_column_letter(len(headers) + 1)
        sheet.append(headers + [title for title, _, _ in optional])
        _dark_note(sheet.cell(1, 3))
        for i, p in enumerate(self.paths):
            values = self.values(i)
            row = self.rows.get(i)
            valid = row is not None and row[1] is not None
            if valid:
                values[2:5] = list(row[1])
            export = [
                *values,
                str(row[4]) if valid else None,
                str(Path(p).absolute()),
                row[5] if valid else None,
            ]
            for _, _, index in optional:
                if not valid or index is None:
                    export.append(None)
                elif isinstance(index, str):
                    export.append(getattr(row, index, None))
                else:
                    export.append(row[index])
            sheet.append(export)
            if attach and valid:
                _attach_analysis_png(sheet, image_column, i + 2, pictures[i])
        for cells in sheet.iter_rows():
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                elif cell.column in (3, 4, 5):
                    cell.number_format = "0.000"
        widths.extend(width for _, width, _ in optional)
        for j, width in enumerate(widths, 1):
            sheet.column_dimensions[get_column_letter(j)].width = width
        sheet.auto_filter.ref = sheet.dimensions
        from openpyxl.styles import Font, PatternFill

        summary = group_summary(self.rows, len(self.paths))
        for offset, (name, *values) in enumerate(summary.rows):
            idx = len(self.paths) + 3 + offset
            for col, value in enumerate([name, *values, summary.description(offset)], 2):
                cell = sheet.cell(idx, col, value)
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="E1F2ED" if offset < 2 else "FFF1D7")
                if 3 <= col <= 5:
                    cell.number_format = "0.000"
        sheet.column_dimensions["F"].width = 63
        config = book.create_sheet("분석 설정")
        config.append(
            ["분율 통계", "기본 Mean·Std는 완료와 검토 승인 행 포함 · 참고값은 미승인 검토 행까지 포함"]
        )
        config.column_dimensions["A"].width = 32
        config.column_dimensions["B"].width = 72
        s = self.settings
        opts = s["options"]
        for name, value in (
            ("하단 SEM 정보 띠 제외", s["footer"]),
            ("전처리", s["kind"]),
            ("전처리를 분석에도 적용", s["measure"]),
            ("강도", s["strength"]),
            ("반복 횟수", s["passes"]),
            ("선명화", s["amount"]),
            ("정밀 분석 시 위치별 밝기 보정", s["balance"]),
            ("암부 상승 보정", opts.dark_rise),
            ("고립 영역 보정", opts.isolated),
            ("명부 보정 반경", opts.bright_radius),
            ("마스크 후 2차 경계", opts.second),
            ("흰색 마스크", s["white"]),
            ("회색 마스크", s["gray"]),
            ("회색 반경", s["radius"]),
        ):
            config.append([name, value])
        config.append(["검은 외곽 자동 크롭", bool(s["crop"])])

        config.append(["고명도 보조 사용", opts.highlights])
        config.append(["미세 밝은 점 보정", s.get("gray_pairs", False)])
        config.append(["16비트 TIFF 분석 상한", s.get("tiff_limit") or "자동"])
        config.append(["미세 복원 · C 원본 확인", opts.restore_details])
        config.append(["집계 대상", summary.scope])
        config.append(["표준편차", "표본 표준편차 · 2장 미만은 공란"])
        _format_batch(sheet, [self.rows.get(i) for i in range(len(self.paths))], config)
        _write_carbon_comparison(
            book,
            (
                (i + 2, Path(p).name, getattr(row, "source_audit", None), getattr(row, "bounds", None))
                for i, p in enumerate(self.paths)
                if (row := self.rows.get(i)) is not None
            ),
        )
        commit_book(book, path, self.paths)
