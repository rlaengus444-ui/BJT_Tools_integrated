"""Read-only, single-level inspection. Keep the original compare and registration engines."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
import os
import re
import tempfile

from slice_compare_engine import CompareOptions, SourceSpec, compare_sources, ComparisonCancelled, natural_key
from slice_replace_validation import get_image_signature
from layer_numbers import number, ambiguous
from layer_formats import FORMATS, excluded
from slice_file_safety import CompletedStack
STAGES = {'numbers': '누락 · 중복', 'format': '해상도 · 형식', 'motion': '전체 위치',
          'boundary': '교체 경계', 'compare': '원본 일치성'}


class Stopped(Exception):
    pass


@dataclass(frozen=True)
class Plan:
    source: Path
    checks: tuple[str, ...]
    other: Path | None = None
    first: int | None = None
    last: int | None = None
    switch: int | None = None
    dpi: tuple[int, int] = (400, 400)
    expected: tuple[int, int] | None = None
    reports: Path | None = None
    by_layer: bool = False
    completed: CompletedStack | None = None


@dataclass(frozen=True)
class Finding:
    stage: str
    subject: str
    message: str
    path: Path | None = None
    reference: Path | None = None
    level: str = '확인'


@dataclass
class Audit:
    files: list[Path]
    results: dict[str, str] = field(default_factory=dict)
    issues: list[Finding] = field(default_factory=list)
    reports: list[Path] = field(default_factory=list)
    cancelled: bool = False
    excluded: dict[str, int] = field(default_factory=dict)
    # Retain identities on successful runs so a preview cannot silently drift.
    inputs: dict[str, dict] = field(default_factory=dict, repr=False)
    preview_hashes: dict[Path, str] = field(default_factory=dict, repr=False)

    @property
    def state(self):
        if self.cancelled:
            return '중단'
        if not self.results or any(f.level == '오류' for f in self.issues):
            return '오류'
        if self.issues:
            return '확인 필요'
        return '검사 완료'


def _file_id(p):
    stat = p.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def scan(folder, check, audit=None, side='A'):
    if not folder.is_dir():
        raise ValueError(f'폴더를 확인하세요. {folder}')
    files = []
    skipped = 0
    for p in folder.iterdir():
        check()
        if p.suffix.lower() == '.webp' and not p.name.startswith('.') and p.is_file():
            if audit is not None:
                audit.issues.append(Finding('format', p.name, '검사 미지원 WebP 레이어가 있습니다. 변환 후 다시 검사하세요.'))
            continue
        if excluded(p) and not p.name.startswith('.') and p.is_file():
            skipped += 1
            continue
        if p.suffix.lower() in FORMATS and not p.name.startswith('.'):
            if p.is_symlink() or not p.is_file():
                raise ValueError(f'일반 파일이 아닌 항목이 있습니다. {p.name}')
            files.append(p)
    if skipped and audit is not None:
        audit.excluded[side] = skipped
    if not files:
        raise ValueError(f'검사할 PNG, BMP, JPEG 파일이 없습니다. {folder}')
    if audit is not None:
        audit.inputs[side] = {p: _file_id(p) for p in files}
    from layer_mapping import layer_sort_key
    return sorted(files, key=layer_sort_key)


def _mapping_notes(folder, audit, check):
    """Only consume our own sidecar. Never dereference an embedded input path."""
    from slice_stack_publish import MAPPING_NAME, MAPPING_SCHEMA
    path = folder / MAPPING_NAME
    if not path.exists():
        return
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024**2:
            raise ValueError
        with path.open('rb') as stream:
            data = json.loads(stream.read(32 * 1024**2 + 1))
        if not isinstance(data, dict) or data.get('schema') != MAPPING_SCHEMA:
            return
        outputs = [r['output'] for r in data['layers'] if Path(r['output']).suffix.lower() in FORMATS]
        if sorted(outputs) != sorted(p.name for p in audit.files):
            raise ValueError
        if 'output_sha256' in data:
            from slice_stack_publish import file_digest
            for layer in audit.files:
                check()
                if file_digest(layer) != data['output_sha256'][layer.name]:
                    raise ValueError
        for warning in data.get('warnings', [])[:24]:
            audit.issues.append(Finding('numbers', MAPPING_NAME, '원본 대응 · ' + str(warning)[:400]))
    except (OSError, KeyError, ValueError, IndexError, TypeError, RecursionError):
        audit.issues.append(Finding('numbers', MAPPING_NAME, '원본 대응표를 현재 파일 목록과 대조할 수 없습니다.'))


def _bind_previews(audit, check):
    """Only hash layers that can appear in a detail panel, including their neighbors."""
    from slice_stack_publish import file_digest
    positions = {p: i for i, p in enumerate(audit.files)}
    selected = set()
    for item in audit.issues:
        selected.update(p for p in (item.path, item.reference) if p)
        if not item.reference and item.path in positions and item.stage != 'compare':
            pos = positions[item.path]
            selected.update(audit.files[max(0, pos - 1):pos + 2])
    for path in selected:
        check()
        try:
            audit.preview_hashes[path] = file_digest(path)
        except OSError:
            # The issue still belongs in the report even if imagery cannot be bound.
            continue


def verify_preview(audit, paths):
    """Revalidate both sides of the selected result under a folder reservation."""
    if not audit.inputs:
        raise ValueError('검사 시점의 입력을 확인할 수 없습니다. 다시 검사하세요.')
    known = set()
    for original in audit.inputs.values():
        if not original:
            continue
        folder = next(iter(original)).parent
        try:
            current = {p: _file_id(p) for p in scan(folder, lambda: None)}
        except (ValueError, OSError) as exc:
            raise ValueError('검사 후 입력을 확인할 수 없습니다. 다시 검사하세요.') from exc
        if current != original:
            raise ValueError('검사 후 입력이 바뀌었습니다. 다시 검사하세요.')
        known.update(original)
    from slice_stack_publish import file_digest
    if not set(paths).issubset(known) or any(audit.preview_hashes.get(p) != file_digest(p) for p in paths):
        raise ValueError('검사 대상이 변경되었습니다. 다시 검사하세요.')


def _validate_inputs(plan, audit, check):
    # A write by another tool during a scan must invalidate a positive result.
    for side, original in audit.inputs.items():
        stage = 'compare' if side == 'B' else plan.checks[0]
        try:
            current = scan(plan.source if side == 'A' else plan.other, check)
            for path in current:
                check()
                if original.get(path) != _file_id(path):
                    raise ValueError(path.name)
            if len(current) == len(original):
                continue
        except (OSError, ValueError):
            pass
        audit.issues.append(Finding(stage, '입력 ' + side, '검사 중 파일이 변경되었거나 사라졌습니다. 다시 검사하세요.',
                                    level='오류'))


def gaps(indices, start, end):
    """Sparse ranges even for filenames with a very large numeric suffix."""
    cursor = start
    for n in sorted(indices):
        if n < cursor:
            continue
        if n > end:
            break
        if n > cursor:
            yield cursor, n - 1
        cursor = n + 1
    if cursor <= end:
        yield cursor, end


def check_numbers(plan, audit, check):
    groups = defaultdict(list)
    for p in audit.files:
        check()
        n = number(p)
        if ambiguous(p):
            audit.issues.append(Finding('numbers', p.name, '층 번호가 모호합니다. 사본 번호와 실제 층을 확인하세요.', p))
        if n is None:
            audit.issues.append(Finding('numbers', p.name, '파일명에 층 번호 없음', p))
        else:
            groups[n].append(p)
    if not groups:
        raise ValueError('확인 가능한 층 번호가 없습니다.')
    lo = min(groups) if plan.first is None else plan.first
    hi = max(groups) if plan.last is None else plan.last
    if lo < 0 or hi < lo:
        raise ValueError('시작·끝 번호의 범위를 확인하세요.')
    for n, files in groups.items():
        if len(files) > 1:
            for p in files:
                audit.issues.append(Finding('numbers', p.name, f'{n}번 중복 · {len(files)}장', p))
        if not lo <= n <= hi:
            audit.issues.append(Finding('numbers', str(n), '지정한 범위 밖의 번호', files[0]))
    for a, b in gaps(groups, lo, hi):
        subject = str(a) if a == b else f'{a}–{b}'
        left, right = groups.get(a - 1), groups.get(b + 1)
        audit.issues.append(Finding('numbers', subject, f'{b - a + 1}개 번호 누락',
                                     left[0] if left else None, right[0] if right else None))
    return f'{lo}–{hi}번 · 사본의 뒤 번호 제외'


def check_format(plan, audit, check, tell, event):
    signatures = {}
    options = CompareOptions()
    for i, p in enumerate(audit.files, 1):
        check()
        if i == 1 or i % 10 == 0 or i == len(audit.files):
            tell(i * 100 / len(audit.files), p.name)
        try:
            sig = get_image_signature(p, options=options, cancel_event=event, replacement=False)
            frames = tuple((f['width'], f['height'], f['bit_depth'], f['channels'],
                            f['mode'], f['dtype']) for f in sig['frame_signatures'])
            signatures[p] = sig['format'], frames
            if sig['format'] != FORMATS[p.suffix.lower()]:
                audit.issues.append(Finding('format', p.name, '확장자와 실제 형식이 다름', p))
            if plan.expected and any(f[:2] != plan.expected for f in frames):
                audit.issues.append(Finding('format', p.name, f'지정 해상도 {plan.expected}와 다름 · {sig["size"]}', p))
        except (RuntimeError, OSError, ValueError) as exc:
            audit.issues.append(Finding('format', p.name, str(exc), p, level='오류'))
    if not signatures:
        raise ValueError('해석 가능한 이미지가 없습니다.')
    stats = Counter(signatures.values()).most_common()
    reference, freq = stats[0]
    tie = len(stats) > 1 and stats[1][1] == freq

    def describe(sig):
        fmt, frames = sig
        x, y, bits, channels, mode, dtype = frames[0]
        return f'{fmt} {x}×{y} · {bits}bit × {channels} · {mode} · {len(frames)}면'

    for p, sig in signatures.items():
        if tie or sig != reference:
            reason = '최빈 형식 동률' if tie else '다수 형식과 다름'
            audit.issues.append(Finding('format', p.name, reason + ' · ' + describe(sig), p))
    return '대표 형식 없음 · 동률' if tie else f'{describe(reference)} · {freq}장'


def layer_origin(files):
    if not files:
        raise ValueError('대상 레이어가 없습니다.')
    if any(ambiguous(p) for p in files):
        raise ValueError('여러 숫자 또는 음수가 있는 파일은 층 번호를 확인한 뒤 비교하세요.')
    first = number(files[0])
    if first not in (0, 1) or any(number(p) != first + i for i,p in enumerate(files)):
        raise ValueError('마지막 숫자가 0 또는 1부터 중복·누락 없이 이어져야 합니다.')
    return first


def check_compare(plan, audit, check, tell, event):
    if not plan.other or plan.other.resolve() == plan.source.resolve() or os.path.samefile(plan.source, plan.other):
        raise ValueError('서로 다른 대상·비교 폴더가 필요합니다.')
    other = scan(plan.other, check, audit, 'B')
    basis = '파일명 기준'
    if plan.by_layer:
        starts = layer_origin(audit.files), layer_origin(other)
        if len(audit.files) != len(other):
            raise ValueError('두 폴더의 전체 층수가 다릅니다. 파일명 기준으로 비교하세요.')
        for files in (audit.files, other):
            if files != sorted(files, key=lambda p: (natural_key(p.name), p.name)):
                raise ValueError('파일명 정렬과 층 번호 순서가 다릅니다. 파일명 기준으로 비교하세요.')
        basis = f'층 순서 · A {starts[0]}번, B {starts[1]}번부터'
    options = CompareOptions(match_mode='sequence' if plan.by_layer else 'path')
    report = compare_sources(SourceSpec.from_paths(audit.files), SourceSpec.from_paths(other),
                             options=options, progress=tell, cancel_event=event)
    if report.cancelled:
        raise Stopped()
    check()
    if not report.rows:
        raise ValueError('비교 결과가 없습니다.')
    left = {p.name: p for p in audit.files}
    right = {p.name: p for p in other}
    names = {'different': '내용 차이', 'left_only': 'A에만 존재', 'right_only': 'B에만 존재',
             'error': '해석 오류', 'unsupported': '미지원 형식'}
    for i, row in enumerate(report.rows):
        check()
        if plan.by_layer and (i >= len(audit.files) or
                (row.left_name, row.right_name) != (audit.files[i].name, other[i].name)):
            raise ValueError('실제 레이어 순서를 보장할 수 없습니다. 파일명 기준으로 비교하세요.')
        if row.status != 'identical':
            status = names.get(row.status, row.status)
            detail = row.error or ', '.join(map(str, row.differences))
            if row.pixels_equal and row.differences == ['file_bytes']:
                status, detail = '픽셀 일치 · 파일 바이트가 다름', '압축·부가 정보 확인'
            elif row.status == 'different':
                status = '픽셀 일치 · 형식 차이' if row.pixels_equal else '픽셀 또는 색상 해석 차이'
            audit.issues.append(Finding('compare', row.name, (status + '  ' + detail).strip(),
                                        left.get(row.left_name), right.get(row.right_name),
                                        '오류' if row.status in ('error', 'unsupported') else '확인'))
    for warning in report.warnings:
        audit.issues.append(Finding('compare', '비교', warning))
    if plan.by_layer and len(report.rows) != len(audit.files):
        raise ValueError('층 순서 비교에서 제외된 레이어가 있습니다.')
    identical = report.summary['identical']
    equal_pixels = sum(bool(row.pixels_equal) for row in report.rows)
    return f'{basis} · 파일 일치 {identical} / {len(report.rows)} · 픽셀 일치 {equal_pixels} / {len(report.rows)}'


def check_motion(plan, audit, full, align, tell, event, refresh):
    dest = plan.reports
    if dest is None:
        raise ValueError('위치 검사 보고서 경로를 지정하세요.')
    dest = dest.resolve()
    for source in (plan.source, plan.other):
        if source and dest.is_relative_to(source.resolve()):
            raise ValueError('위치 보고서는 입력 폴더 밖에 저장하세요.')
    if not full and (plan.switch is None or not 2 <= plan.switch <= len(audit.files)):
        raise ValueError('교체 첫 층은 2부터 전체 층수까지 입력하세요. 0번 파일이 첫 층이면 1층으로 셉니다.')
    if len(audit.files) < 2:
        raise ValueError('위치 검사에는 두 층 이상 필요합니다.')
    layer_origin(audit.files)
    # Use the legacy engine's auto numbering, including its 0-based → 1-based offset.
    engine = align()
    dest.mkdir(exist_ok=True, parents=True)
    refresh()
    out = tempfile.mkdtemp(prefix='BJT-', dir=dest)
    stage = 'motion' if full else 'boundary'
    options = dict(mode='adjacent', old=[str(p) for p in audit.files], numbering='auto',
                   dpi_x=plan.dpi[0], dpi_y=plan.dpi[1], min_area=1, max_components=512,
                   switch_layer=2 if full else plan.switch, full_scan=full,
                   simple_boundary=not full, output=out)
    count = max(1, len(audit.files) - 1)

    def progress(msg):
        m = re.search(r'\[(\d+)/(\d+)\]', msg)
        tell(90 * int(m[1]) / max(1, int(m[2])) if m else 0, msg)

    try:
        result = engine.run_check(options, progress_callback=progress, cancel_event=event)
    except engine.CheckCancelled as exc:
        raise Stopped() from exc
    rows = result['results']
    if (full and len(rows) != count) or not rows:
        raise ValueError('위치 검사 결과가 일부 누락됐습니다.')
    audit.reports.append(Path(result['report_html']))
    items = rows if full else [r for r in rows if r['layer'] == plan.switch]
    if not items:
        raise ValueError('지정한 교체 경계의 결과가 없습니다.')
    for row in items:
        n = row['layer']
        flag = row.get('boundary_status')
        if flag != 'no_signal':
            audit.issues.append(Finding(stage, f'{n-1} → {n}층',
                                        '어긋남 의심' if flag == 'suspected' else '판단 보류 · 보고서 확인',
                                        audit.files[n-2], audit.files[n-1]))
    return f'{len(items)}쌍 · {result["label"]}'


def inspect(plan, *, align, event, progress):
    from slice_file_safety import reserve_folders
    inputs = [plan.source]
    if plan.other and 'compare' in plan.checks:
        inputs.append(plan.other)
    reports = [plan.reports] if plan.reports and {'motion','boundary'}.intersection(plan.checks) else []
    with reserve_folders('슬라이싱 통합검사', read=inputs, write=reports) as refresh:
        return _inspect(plan, align, event, progress, refresh)


def _inspect(plan, align, event, progress, refresh):
    if not plan.checks or any(k not in STAGES for k in plan.checks):
        raise ValueError('검사 항목을 선택하세요.')

    def check():
        if event.is_set():
            raise Stopped()

    audit = Audit([])
    try:
        audit.files = scan(plan.source, check, audit)
        _mapping_notes(plan.source, audit, check)
        if plan.completed is not None:
            plan.completed.verify(plan.source, audit.inputs['A'])
        for i, stage in enumerate(plan.checks):
            check()
            start = len(audit.issues)

            def tell(percent, message):
                check()
                progress((i * 100 + min(100, max(0, percent))) / len(plan.checks),
                         STAGES[stage] + ' · ' + str(message))

            tell(0, '검사 중')
            try:
                if stage == 'numbers':
                    detail = check_numbers(plan, audit, check)
                elif stage == 'format':
                    detail = check_format(plan, audit, check, tell, event)
                elif stage == 'compare':
                    detail = check_compare(plan, audit, check, tell, event)
                else:
                    detail = check_motion(plan, audit, stage == 'motion', align, tell, event, refresh)
                check()
                audit.results[stage] = detail
            except (Stopped, ComparisonCancelled):
                raise Stopped()
            except Exception as exc:
                audit.issues.append(Finding(stage, '검사 오류', str(exc), level='오류'))
                audit.results[stage] = '실패'
            tell(100, f'확인 항목 {len(audit.issues) - start}건')
        _bind_previews(audit, check)
        _validate_inputs(plan, audit, check)
        check()
    except Stopped:
        audit.cancelled = True
    finally:
        if audit.state in ("오류", "중단"):
            audit.inputs.clear()
    return audit
