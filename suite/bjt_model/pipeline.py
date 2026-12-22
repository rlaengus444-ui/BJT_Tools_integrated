"""Orchestrate model, lattice, and reconstruction stages and publish verified outputs."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

from . import lattice as lattice_core
from . import reconstruction as recon_core
from .common import (
    APP_NAME, APP_VERSION, Logger, PipelineParams, StageLogger, _BJT_STAGE_LOCAL, _bjt_memory_available,
    _bjt_timed, check_cancel, clear_generated_images, find_images, format_bytes, format_seconds,
)
from .slicing import slice_model_to_images
from .stl import _aio_v37_final_fast_verify, binary_stl_stats


def validate_pipeline(params: PipelineParams) -> None:
    if params.mode not in ("3D 모델 → 전체 처리", "기존 슬라이스 → 격자화+재구성", "격자 슬라이스 → 재구성"):
        raise ValueError("올바르지 않은 처리 모드입니다.")
    if not params.input_path.exists():
        raise FileNotFoundError(f"입력 경로가 없습니다: {params.input_path}")
    if params.dpi_x <= 0 or params.dpi_y <= 0:
        raise ValueError("X/Y DPI는 0보다 커야 합니다.")
    if params.layer_thickness_mm <= 0:
        raise ValueError("레이어 두께는 0보다 커야 합니다.")
    if params.shell_mm < 0:
        raise ValueError("쉘 두께는 0 이상이어야 합니다.")
    if params.lattice_width_mm <= 0 or params.spacing_mm <= 0:
        raise ValueError("격자 살 두께와 간격은 0보다 커야 합니다.")
    if params.lattice_width_mm >= params.spacing_mm:
        raise ValueError("격자 살 두께는 격자 간격보다 작아야 합니다.")
    if params.workers < 1:
        raise ValueError("Workers는 1 이상이어야 합니다.")
    if params.output_stl.suffix.lower() != ".stl":
        raise ValueError("최종 출력 확장자는 .stl이어야 합니다.")
    for name in ('dpi_x','dpi_y','layer_thickness_mm','shell_mm','lattice_width_mm','spacing_mm'):
        if not math.isfinite(float(getattr(params,name))):raise ValueError(f'{name}: 유한한 숫자를 입력하십시오.')
    if params.batch_layers<1:raise ValueError('Batch layers는 1 이상이어야 합니다.')
    if params.crop_margin_px<0 or params.slice_margin_px<0:raise ValueError('여백은 0 이상이어야 합니다.')
    if params.surface_mode != '원본 충실형':raise ValueError('재구성은 원본 충실형만 지원합니다.')
    if params.print_equivalent:raise ValueError('별도 프린팅 후보 모드는 제거되었습니다.')
    if params.max_triangles is not None and params.max_triangles<1:raise ValueError('max_triangles는 양수 또는 None이어야 합니다.')
    if params.input_path.resolve()==params.output_stl.resolve():raise ValueError('입력 모델과 출력 STL 경로는 달라야 합니다.')
    if params.verify_layer_xor:
        raise ValueError('전 레이어 XOR는 이 버전의 GUI 처리 경로에 구현되지 않았습니다. 설정을 끄십시오. 검증 스크립트의 회귀 비교는 별도입니다.')


def copy_or_link_images(source: Path, target: Path) -> None:
    """기존 슬라이스 입력을 파이프라인 작업 폴더로 복사."""
    files = find_images(source)
    if not files:
        raise FileNotFoundError(f"이미지 파일을 찾지 못했습니다: {source}")
    clear_generated_images(target)
    for p in files:
        shutil.copy2(p, target / p.name)


def _bjt_unprofiled_pipeline(
    params: PipelineParams,
    log: Logger,
    cancel_event: threading.Event,
    temp_root: Path,
    preview_callback,
    output_plan,
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    start_all = time.time()

    work_parent = params.output_stl.parent / (params.output_stl.stem + "_intermediate_" + temp_root.name)
    raw_dir = work_parent / "01_raw_slices" if params.save_raw_slices else temp_root / "01_raw_slices"
    lattice_dir = work_parent / "02_lattice_slices" if params.save_lattice_slices else temp_root / "02_lattice_slices"
    raw_dir = _bjt_new_slice_folder(raw_dir)
    lattice_dir = _bjt_new_slice_folder(lattice_dir)

    log.write(f"{APP_NAME} v{APP_VERSION}")
    log.write(f"처리 모드: {params.mode}")
    log.write(f"정밀 모델: {params.output_stl}")
    log.write("출력 기준: 지정 DPI와 레이어 두께 유지. 선택한 재구성 모드의 형상 보존 범위를 확인하십시오.")
    log.write("메시 최적화: 원본형 exact 경계 접합 / 보간형 Direct boundary + exact certificate")

    if params.mode == "3D 모델 → 전체 처리":
        _bjt_timed("slice", slice_model_to_images)(
            params.input_path, raw_dir, params, log, cancel_event, progress_start=0.0, progress_end=24.0
        )
        preview_callback(raw_dir, None)
    elif params.mode == "기존 슬라이스 → 격자화+재구성":
        if not params.input_path.is_dir():
            raise ValueError("기존 슬라이스 모드는 이미지 폴더를 입력해야 합니다.")
        copy_or_link_images(params.input_path, raw_dir)
        log.progress(24.0, "기존 슬라이스 입력 준비 완료")
        preview_callback(raw_dir, None)
    else:
        if not params.input_path.is_dir():
            raise ValueError("격자 슬라이스 모드는 이미지 폴더를 입력해야 합니다.")
        copy_or_link_images(params.input_path, lattice_dir)
        log.progress(72.0, "격자 슬라이스 입력 준비 완료")
        preview_callback(None, lattice_dir)

    check_cancel(cancel_event)

    if params.mode != "격자 슬라이스 → 재구성":
        lattice_params = lattice_core.Params(
            input_dir=raw_dir,
            output_dir=lattice_dir,
            dpi_x=params.dpi_x,
            dpi_y=params.dpi_y,
            shell_mm=params.shell_mm,
            lattice_width_mm=params.lattice_width_mm,
            spacing_mm=params.spacing_mm,
            layer_thickness_mm=params.layer_thickness_mm,
            threshold=128,
            print_is_white=True,
            output_mode="binary",
            background_value=0,
            material_value=255,
            lattice_type=params.lattice_type,
            pattern=params.pattern,
            axes=params.axes,
            preserve_filenames=True,
            overwrite=True,
            save_preview_every=0,
            shell_method=params.shell_method,
            workers=params.workers,
            internal_1bit_output=not bool(params.save_lattice_slices),
        )
        # v4.1: 임시 중간 이미지는 동일 0/255 mask를 1-bit로 저장해 디스크 I/O를 1/8로 줄인다.
        # 사용자가 중간 lattice 이미지를 보존하도록 선택한 경우에는 기존 8-bit 형식을 유지한다.
        stage_log = StageLogger(log, 24.0, 72.0, "2/3 쉘·격자화")
        fallback = lattice_core.acceleration_fallback_reason()
        if fallback:
            stage_log.write(
                "격자 래스터화: 기존 정밀 Python fallback (" +
                fallback + ")"
            )
        else:
            stage_log.write(
                "격자 래스터화: Numba exact JIT 활성화 "
                "(설정별 픽셀 전수검증 후 사용, 불일치 시 자동 fallback)"
            )
        _bjt_timed("lattice", lattice_core.run_conversion)(lattice_params, stage_log, cancel_event)
        preview_callback(raw_dir, lattice_dir)

    check_cancel(cancel_event)

    # Keep all auxiliary files inside this run's private directory.
    with tempfile.TemporaryDirectory(prefix=".bjt-stl-", dir=params.output_stl.parent) as folder:
        pending = Path(folder) / "mesh.stl"
        full_stats = _bjt_render_stl(params, lattice_dir, pending, log, cancel_event)
        output_plan.write(params.output_stl, lambda staged: os.replace(pending, staged))
        full_stats["path"] = str(params.output_stl)

    log.write("")
    log.write("=============== 정밀 모델 메시 통계 ===============")
    log.write(f"Triangles: {full_stats['triangles']:,}")
    log.write(f"파일 크기: {format_bytes(full_stats['bytes'])}")
    log.write(f"퇴화 triangle: {full_stats['degenerate_triangles']:,}")
    log.write(f"Bounds min: {full_stats['bounds_min']}")
    log.write(f"Bounds max: {full_stats['bounds_max']}")
    log.write(f"Extents mm: {full_stats['extents']}")
    log.write("검증 범위: 파일 무결성 + edge incidence/winding. 임의 자체 교차·점 접촉은 별도 확인 필요.")
    log.write("====================================================")

    elapsed = time.time() - start_all
    log.write("")
    log.write("================ 통합 처리 완료 ================")
    log.write(f"정밀 STL: {params.output_stl}")
    log.write(f"3D 재구성 모드: {params.surface_mode}")
    if params.surface_mode == "원본 충실형":
        log.write("메시 출력: 정밀 보존 구조 병합(좌표 변경·근사 단순화 없음)")
    log.write(f"전체 소요 시간: {format_seconds(elapsed)}")
    if params.save_raw_slices:
        log.write(f"원본 슬라이스 보존: {raw_dir}")
    if params.save_lattice_slices:
        log.write(f"격자 슬라이스 보존: {lattice_dir}")
    log.write("=================================================")
    log.progress(100.0, "완료")
    return params.output_stl, raw_dir, lattice_dir


def _bjt_render_stl(params, lattice_dir, pending_stl, log, cancel_event):
    # v3.7: 최종 산출물은 STL 하나만 생성한다.
    # 임시 STL에서 생성/경량화/빠른 구조 검증을 끝낸 뒤 PASS일 때만 최종 파일로 승격한다.
    # 전 레이어 XOR 재슬라이스는 대형 모델의 10분 목표를 방해하므로 production 경로에서 제거한다.
    mandatory_verify = params.surface_mode in ("원본 충실형", "표면 보간형", "레이어 출력 전용")
    recon_params = recon_core.Params(
        input_path=lattice_dir,
        output_stl=pending_stl,
        dpi_x=params.dpi_x,
        dpi_y=params.dpi_y,
        layer_thickness_mm=params.layer_thickness_mm,
        auto_threshold=False,
        threshold=128,
        polarity="흰색",
        recursive=False,
        respect_number_gaps=False,
        crop_xy=params.crop_xy,
        crop_empty_z=params.crop_z,
        crop_margin_px=params.crop_margin_px,
        center_xy=params.center_xy,
        surface_mode=params.surface_mode,
        mesh_mode="고속 병합",
        workers=params.workers,
        max_triangles=params.max_triangles,
    )
    stage_log = StageLogger(log, 72.0, 98.0 if mandatory_verify else 99.0, "3/3 정밀 STL 재구성")
    compact_stats = {}
    try:
        _bjt_timed("reconstruction", recon_core.reconstruct_streaming)(recon_params, stage_log, cancel_event)

        if params.surface_mode == "표면 보간형":
            # v3.9: 표면 생성 중 XOR-safe exact compact가 끝난다. 중간 STL을 다시 읽지 않는다.
            compact_stats = recon_core.last_compact_stats()

        if mandatory_verify:
            full_stats = _bjt_timed("verification", _aio_v37_final_fast_verify)(
                pending_stl, params, cancel_event, compact_stats=compact_stats
            )
            log.write("최종 검증: 파일 무결성·퇴화면·열린 경계·접합 방향 검사 통과 (자체 교차·점 접촉 별도)")
            if full_stats.get('voxel_contact_edges',0):
                log.write(f"복셀 선 접촉 {full_stats['voxel_contact_edges']:,}개: 네 반평면과 방향 확인. 원본 표면을 유지하여 저장했습니다. 엄격한 2-manifold 메시는 아닙니다.")
        else:
            full_stats = binary_stl_stats(pending_stl, cancel_event)
            log.write("최종 검증: 해당 없음")
    except Exception:
        log.write("최종 검증: 불합격 (FAIL)")
        raise

    check_cancel(cancel_event)
    return full_stats


def _bjt_environment_report():
    import platform,importlib.metadata
    versions={}
    for name in ('numpy','scipy','Pillow','scikit-image','trimesh','shapely','numba','vtk','opencv-python','rtree'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return {'os':platform.platform(),'python':sys.version,'python_bits':struct.calcsize('P')*8,
            'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'available_ram_bytes':_bjt_memory_available(),
            'temp_dir':tempfile.gettempdir(),'temp_free_bytes':shutil.disk_usage(tempfile.gettempdir()).free,
            'versions':versions,'app_version':APP_VERSION,'engine':recon_core.reconstruct_original_surface.__name__}


def _bjt_new_slice_folder(path):
    # clear_generated_images must never receive someone else's directory.
    try:
        path.mkdir(parents=True, exist_ok=False)
        return path
    except FileExistsError:
        return Path(tempfile.mkdtemp(prefix=path.name + "_", dir=path.parent))


def _bjt_output_plan(params):
    from slice_file_safety import OutputPlan

    validate_pipeline(params)
    params.output_stl.parent.mkdir(parents=True, exist_ok=True)
    inputs = find_images(params.input_path) if params.input_path.is_dir() else [params.input_path]
    return OutputPlan(inputs, [params.output_stl, params.output_stl.with_suffix(".run.json")],
                      allow_same_directory=True)


def run_pipeline(params,log,cancel_event,temp_root,preview_callback):
    # No failure report may touch the input if path validation fails.
    output_plan=_bjt_output_plan(params)
    start=time.perf_counter()
    _BJT_STAGE_LOCAL.timings={}
    _BJT_STAGE_LOCAL.verification=None
    _BJT_STAGE_LOCAL.layer_print_certificate=None
    _BJT_STAGE_LOCAL.exact_streaming=None
    environment=_bjt_environment_report()
    data={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(params).items()}
    report={'environment':environment,'parameters':data,'status':'running',
            'target_seconds':1800,'target_scope':'run_pipeline; excludes application startup, CHITUBOX and physical printing',
            'user_target_hardware':{'cpu':'Intel Core i5-13500','ram_gb':16,'gpu':'Intel UHD Graphics 770','source':'user screenshot; not measured by this process'}}
    log.write(f"실행 환경: {environment['python_bits']}bit Python · CPU threads={environment['logical_cpus']} · 가용 RAM={format_bytes(environment['available_ram_bytes'])}")
    try:
        result=_bjt_unprofiled_pipeline(params,log,cancel_event,temp_root,preview_callback,output_plan)
        report['status']='completed'
        if params.output_stl.exists():
            with open(params.output_stl,'rb') as f:f.seek(80);n=struct.unpack('<I',f.read(4))[0]
            report['triangles']=n;report['stl_bytes']=params.output_stl.stat().st_size
            report['verification']=getattr(_BJT_STAGE_LOCAL,'verification',None)
            report['import_ram_estimate_bytes_range']=[n*300,n*1000]
            log.write(f'슬라이서 RAM 계획용 추정: {format_bytes(n*300)} ~ {format_bytes(n*1000)} (CHITUBOX 실측 아님, 형상과 버전별 차이)')
        return result
    except BaseException as exc:
        report['status']='failed';report['error']=str(exc)
        raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-start
        report['target_met']=report['status']=='completed' and report['elapsed_seconds']<=1800
        log.write(f"30분 처리 목표: {'시간 기준 충족' if report['target_met'] else '미달성'} ({report['elapsed_seconds']/60:.2f}분; CHITUBOX/장비 출력 별도)")
        report['stages_seconds']=dict(getattr(_BJT_STAGE_LOCAL,'timings',{}))
        report['layer_print_certificate']=getattr(_BJT_STAGE_LOCAL,'layer_print_certificate',None)
        report['exact_streaming']=getattr(_BJT_STAGE_LOCAL,'exact_streaming',None)
        report_path=params.output_stl.with_suffix('.run.json')
        try:
            output_plan.write(report_path, lambda path: path.write_text(
                json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'))
            log.write(f'실행 기록: {report_path}')
        except (OSError, RuntimeError) as exc:log.write(f'실행 기록 저장 실패: {exc}')
