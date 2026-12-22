"""Shared pairing and source provenance for the layer editors."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from layer_numbers import ambiguous, number


def layer_sort_key(path_or_name):
    path = Path(path_or_name)
    layer = None if ambiguous(path) else number(path)
    natural = [int(part) if part.isascii() and part.isdecimal() else part.casefold()
               for part in re.split(r'([0-9]+)', path.name)]
    return layer is None, layer if layer is not None else 0, natural, path.name


def _input_names(paths):
    return '  |  '.join(f'[{i}] {path.name if path else "원본 없음"}'
                       for i, path in enumerate(paths, 1))


@dataclass(frozen=True)
class LayerMapping:
    folders: tuple[Path, ...]
    jobs: tuple[tuple[tuple[Path | None, ...], str], ...]
    excluded: tuple[tuple[Path, ...], ...]
    origins: tuple[int | None, ...]
    warnings: tuple[str, ...]

    @property
    def needs_record(self):
        return (bool(self.warnings) or any(self.excluded) or
                any(path is None or path.name != output for paths, output in self.jobs for path in paths))

    def review_text(self):
        lines = [*self.warnings, '', '입력 폴더와 제외 파일']
        for i, (folder, omitted) in enumerate(zip(self.folders, self.excluded), 1):
            lines.append(f'[{i}] {folder} · 제외 {len(omitted):,}장')
            lines.extend(f'    {path.name}' for path in omitted)
        lines += ['', '출력 파일 → 각 입력 폴더의 원본 파일']
        lines.extend(f'{output}   →   {_input_names(paths)}' for paths, output in self.jobs)
        return '\n'.join(lines)

    def as_record(self, *, tool, method, match_mode, output_name_mode):
        return {
            'tool': tool, 'method': method, 'match_mode': match_mode,
            'output_name_mode': output_name_mode, 'warnings': list(self.warnings),
            'folders': [
                {'path': str(folder.resolve()), 'first_number': origin,
                 'excluded': [path.name for path in omitted]}
                for folder, origin, omitted in zip(self.folders, self.origins, self.excluded)
            ],
            'layers': [
                {'output': output, 'inputs': [path.name if path else None for path in paths]}
                for paths, output in self.jobs
            ],
        }


def ordinal_jobs(folder_files, output_names):
    return tuple((tuple(files[i] if i < len(files) else None for files in folder_files), name)
                 for i, name in enumerate(output_names))


def analyze(folders, folder_files, jobs, *, warn_exclusions=True):
    jobs = tuple((tuple(paths), name) for paths, name in jobs)
    used = [set() for _ in folders]
    for paths, _ in jobs:
        for selected, path in zip(used, paths):
            selected.add(path)
    excluded = tuple(tuple(path for path in files if path not in selected)
                     for files, selected in zip(folder_files, used))

    warnings, origins, numbers = [], [], {}
    for i, (files, omitted) in enumerate(zip(folder_files, excluded), 1):
        unnumbered, unclear, negative, values = [], [], [], []
        for path in files:
            layer = number(path)
            if ambiguous(path):
                (negative if path.stem.startswith('-') else unclear).append(path.name)
            elif layer is None:
                unnumbered.append(path.name)
            else:
                numbers[path] = layer
                values.append(layer)
        if unnumbered:
            warnings.append(f'[{i}] 번호 없음 {len(unnumbered):,}장 · {unnumbered[0]}')
        if unclear:
            warnings.append(f'[{i}] 파일명에 번호가 여러 개 있는 레이어 {len(unclear):,}장 · {unclear[0]}')
        if negative:
            warnings.append(f'[{i}] 파일명에서 층 번호를 확정할 수 없는 레이어 {len(negative):,}장 · {negative[0]}')
        counts = Counter(values)
        unique = sorted(counts)
        origin = numbers.get(files[0]) if files else None
        origins.append(origin)
        if origin not in (None, 0, 1):
            warnings.append(f'[{i}] 시작 번호 {origin} · 처음 번호는 0 또는 1인지 확인하세요.')
        duplicates = [layer for layer, count in counts.items() if count > 1]
        if duplicates:
            warnings.append(f'[{i}] 중복 번호 {len(duplicates):,}개 · 예 {duplicates[0]}')
        if any(left > right for left, right in zip(values, values[1:])):
            warnings.append(f'[{i}] 파일 정렬 순서와 레이어 번호 순서가 다릅니다.')
        gaps = [(left + 1, right - 1) for left, right in zip(unique, unique[1:]) if right > left + 1]
        if gaps:
            count = sum(end - start + 1 for start, end in gaps)
            first, last = gaps[0]
            example = str(first) if first == last else f'{first}~{last}'
            warnings.append(f'[{i}] 누락 번호 {count:,}개 · 예 {example}')
        if omitted and warn_exclusions:
            warnings.append(f'[{i}] 합성에서 제외되는 파일 {len(omitted):,}장')

    number_count = name_count = 0
    first_number = first_name = None
    for paths, output in jobs:
        if len({numbers[path] for path in paths if path in numbers}) > 1:
            number_count += 1
            if first_number is None:
                first_number = f'{output} ← {_input_names(paths)}'
        if len({path.name for path in paths if path is not None}) > 1:
            name_count += 1
            if first_name is None:
                first_name = f'{output} ← {_input_names(paths)}'
    differences = []
    if number_count:
        differences.append(f'서로 다른 번호가 대응된 출력 {number_count:,}장 · 첫 불일치 {first_number}')
    if name_count:
        differences.append(f'서로 다른 원본 파일명이 대응된 출력 {name_count:,}장 · 첫 불일치 {first_name}')
    return LayerMapping(tuple(folders), jobs, excluded, tuple(origins), (*differences, *warnings))
