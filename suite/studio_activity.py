"""Shared source of activity, cancellation policy and operation identity for Studio."""
from dataclasses import dataclass
from threading import Event


@dataclass(frozen=True)
class Activity:
    phase: str = ''
    action: str = ''
    identity: object = None

    @property
    def busy(self):
        return bool(self.phase)

    def stop(self, controller):
        if not self.action:
            return False
        method = getattr(controller, self.action)
        if isinstance(method, Event):
            method.set()
        else:
            method()
        return True


# Progress can stop before the UI has consumed its last worker message.
# Check the explicit lifecycle flag as well as a live worker, never a widget.
POLICIES = {
    'bjt': ('worker_thread', 'cancel_event', '형상 계산'),
    'overlay': ('worker_thread', 'cancel_event', '레이어 합성'),
    'exchanger': ('worker_thread', '', '교체·복구'),
    'alignment': ('worker', 'cancel_event', '위치 검사'),
    'thermal': ('worker', 'stop_event', '열확산 계산'),
    'compare': ('worker', 'cancel_event', '레이어 비교'),
    'number_tools': ('worker', 'cancel_event', '번호 처리'),
    'sequence_z': ('worker', 'stop_event', 'Z값 저장'),
    'chitu_checker': ('worker', 'stop_event', '겹침 검사'),
    'nesting': ('worker', 'cancel_event', '자동 배치'),
    'vld4': ('worker_thread', 'cancel_event', '시편 측정'),
    'inspection': ('worker', 'stop', '통합검사'),
}
IDLE = Activity()


def _alive(worker):
    return worker is not None and getattr(worker, 'is_alive', lambda: False)()


def activity(key, ctl):
    if ctl is None:
        return IDLE
    if key == 'recoater':
        for attr, phase in (('_model_future', '공정 계산'), ('_comparison_future', '비교 계산')):
            task = getattr(ctl, attr, None)
            if task is not None and not task.done():
                return Activity(phase, '', task)
        for task in getattr(ctl, '_retired', ()):
            if not task.done():
                return Activity('이전 계산 종료 대기', '', task)
        if getattr(ctl, 'is_playing', False):
            return Activity('그래프 재생', 'pause')
        return IDLE
    if key == 'arrange':
        if getattr(ctl, 'stl_import_active', False):
            return Activity('STL 읽기')
        worker = getattr(ctl, '_suite_export_worker', None)
        if getattr(ctl, 'export_active', False) or _alive(worker):
            return Activity('레이어 저장', 'export_cancel', worker)
        return IDLE
    state = getattr(ctl, 'is_busy', False)
    active = state() if callable(state) else state
    if key == 'sem':
        if getattr(ctl, 'saving', False):
            return Activity('엑셀 저장')
        if active:
            comparing = getattr(ctl, 'last_state', {}).get('activity') == 'compare'
            return Activity('원본 대조' if comparing else 'SEM 분석', 'stop_analysis')
        return IDLE
    if key == 'ir_feedback':
        if getattr(getattr(ctl, 'controller', None), 'worker_alive', False):
            return Activity('IR 연결', 'disconnect')
        if getattr(getattr(ctl, 'archive', None), 'busy', False):
            return Activity('기록 저장')
        return Activity('슬라이스 준비') if active else IDLE
    name, action, phase = POLICIES[key]
    worker = getattr(ctl, name, None)
    running = any(getattr(ctl, attr, False) is True for attr in ('running', 'busy', '_overlay_busy', 'is_running'))
    if active or running or _alive(worker) or getattr(ctl, 'saving', False) is True:
        if getattr(ctl, 'task_kind', '') == 'export' or getattr(ctl, 'saving', False) is True:
            return Activity('파일 저장', '', worker)
        if action and not hasattr(ctl, action):
            action = ''
        return Activity(phase, action, worker)
    if key == 'compare':
        future = getattr(ctl, 'preview_future', None)
        if future is not None and not future.done():
            return Activity('미리보기', '', future)
    return IDLE
