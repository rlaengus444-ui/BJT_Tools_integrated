"""Dispatch the reconstruction mode on a common prepared layer stack."""

from __future__ import annotations

import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from .common import Logger, format_bytes, format_seconds
from .interpolation import last_compact_stats as last_compact_stats
from .interpolation import reconstruct_interpolated_surface as _reconstruct_interpolated, slab_reduction_logging
from .layer_stack import LayerStack
from .print_surface import _BJT_PRINT_MODE, reconstruct_print_surface
from .stl import BinarySTLWriter as BinarySTLWriter, CancelledError as CancelledError
from .stl import check_writer_cancel as check_cancel
from .volume import (
    LayerItem, Params, PreparedInput, build_layer_items, build_modeling_grid, dpi_to_mm_per_px,
    resolve_binary_settings, scan_bbox_cached, validate_params,
)
from .voxel_surface import _bjt57_original_surface as reconstruct_original_surface

__all__ = ['BinarySTLWriter', 'CancelledError', 'Params', 'check_cancel', 'last_compact_stats',
           'reconstruct_interpolated_surface', 'reconstruct_original_surface', 'reconstruct_streaming']


def reconstruct_interpolated_surface(params, items, bbox, grid, resolved, log, cancel_event, mask_store=None):
    engine = reconstruct_print_surface if params.surface_mode == _BJT_PRINT_MODE else _reconstruct_interpolated
    return engine(params, items, bbox, grid, resolved, log, cancel_event, mask_store)


def reconstruct_streaming(params: Params, log, cancel_event: threading.Event,
                          *, layer_stack: LayerStack | None = None) -> None:
    validate_params(params)
    with slab_reduction_logging(params, log):
        _reconstruct_streaming(params, log, cancel_event, layer_stack)


def _reconstruct_streaming(params: Params, log: Logger, cancel_event: threading.Event,
                           layer_stack: LayerStack | None = None) -> None:
    start_all = time.time()

    with ExitStack() as resources:
        if layer_stack is None:
            prepared = resources.enter_context(PreparedInput(params.input_path, params.recursive))
            items = build_layer_items(prepared.images, params.respect_number_gaps, log)
            image_count = len(prepared.images)
        else:
            items = [LayerItem(path, number) for path, number in zip(layer_stack.paths, layer_stack.numbers)]
            image_count = len(items)
        resolved = resolve_binary_settings(params, items, log)

        log.write("")
        log.write("================ 입력 조건 ================")
        log.write(f"입력: {params.input_path}")
        log.write(f"출력: {params.output_stl}")
        log.write(f"실제 이미지 수: {image_count:,}")
        log.write(f"적층 레이어 수: {len(items):,}")
        log.write(f"X DPI={params.dpi_x:g}, Y DPI={params.dpi_y:g}")
        log.write(f"픽셀 피치: X={dpi_to_mm_per_px(params.dpi_x):.6f} mm, Y={dpi_to_mm_per_px(params.dpi_y):.6f} mm")
        log.write(f"레이어 두께: {params.layer_thickness_mm:g} mm")
        log.write("XY 처리: 원본 픽셀 격자 직접 사용(업샘플링/리샘플링 없음)")
        log.write(f"임계값: {resolved.threshold} | 재료 영역: {'흰색' if resolved.print_is_white else '검정색'}")
        log.write(f"표면 생성 방식: {params.surface_mode}")
        if params.surface_mode == "원본 충실형":
            log.write(f"원본형 STL 경계: {params.mesh_mode}")
        log.write("===========================================")

        with tempfile.TemporaryDirectory(prefix="slice_mask_cache_") as cache_dir:
            cache_path = Path(cache_dir) / "input_masks.pack"
            mask_store = None
            try:
                bbox, mask_store = scan_bbox_cached(
                    items, params, resolved, log, cancel_event, cache_path,
                    expected_size=layer_stack.size if layer_stack is not None else None,
                )
                grid = build_modeling_grid(bbox, params)
                zsp = params.layer_thickness_mm

                log.write("")
                log.write("================ 복원 범위 ================")
                log.write(f"원본 캔버스: {bbox.full_w:,} × {bbox.full_h:,} px")
                log.write(f"입력 처리 범위: {bbox.width:,} × {bbox.height:,} px, {bbox.layers:,} layers")
                log.write(f"모델링 XY 격자: {grid.width:,} × {grid.height:,} cells (원본과 1:1)")
                log.write(f"원본 픽셀 피치 직접 적용: X={grid.x_pitch_mm:.9f} mm, Y={grid.y_pitch_mm:.9f} mm")
                log.write(f"기준 실제 크기: X={grid.physical_width_mm:.3f} mm, Y={grid.physical_height_mm:.3f} mm, Z={bbox.layers*zsp:.3f} mm")
                if params.surface_mode == "원본 충실형":
                    log.write("원본 보존 보증: 각 True 픽셀은 정확히 1개의 원본 크기 복셀로 처리되며 XY 좌표 이동이 없습니다.")
                else:
                    log.write("NOTICE: 보간/스무딩형은 원본 마스크를 입력으로 사용하지만 층 사이 표면은 파생 형상입니다.")
                log.write(f"크롭 좌표 보존 오프셋: X={grid.x_offset_mm:.6f}, Y={grid.y_offset_mm:.6f} mm")
                log.write("===========================================")

                if params.surface_mode == "원본 충실형":
                    triangle_count, material_voxels = reconstruct_original_surface(
                        params, items, bbox, grid, resolved, log, cancel_event, mask_store,
                    )
                else:
                    triangle_count, material_voxels = reconstruct_interpolated_surface(
                        params, items, bbox, grid, resolved, log, cancel_event, mask_store,
                    )
            finally:
                if mask_store is not None:
                    mask_store.flush()
                    mm = getattr(mask_store.array, '_mmap', None)
                    if mm is not None: mm.close()

    elapsed_all = time.time() - start_all
    out_size = params.output_stl.stat().st_size if params.output_stl.exists() else 0
    log.progress(100.0, "완료")
    log.write("")
    log.write("================ 최종 결과 ================")
    log.write(f"출력 STL: {params.output_stl}")
    log.write(f"표면 생성 방식: {params.surface_mode}")
    log.write(f"Triangle 수: {triangle_count:,}")
    log.write(f"STL 용량: {format_bytes(out_size)}")
    log.write(f"재료 voxel 누적: {material_voxels:,}")
    log.write(f"기준 크기: X={grid.physical_width_mm:.3f}, Y={grid.physical_height_mm:.3f}, Z={bbox.layers*zsp:.3f} mm")
    log.write(f"총 소요 시간: {format_seconds(elapsed_all)}")
    log.write("===========================================")
