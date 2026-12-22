"""Task identity and cancellation policies, including SEM decisions after an export."""
from concurrent.futures import Future
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_activity import activity
from studio_jobs import Tasks
from studio_sem import SemControl


def test_recoater_and_export_are_not_playback():
    ctl = NS(_model_future=Future(), pause=Mock(), is_playing=True)
    work = activity("recoater", ctl)
    assert work.busy and not work.stop(ctl)
    ctl.pause.assert_not_called()
    ctl._model_future.set_result(True)
    assert activity("recoater", ctl).stop(ctl)
    ctl.pause.assert_called_once()
    ctl._comparison_future = Future()
    assert not activity("recoater", ctl).action
    assert not activity("nesting", NS(task_kind="export", is_busy=True, cancel_event=Event())).action


def test_ir_disconnect_and_arrange():
    ir = NS(controller=NS(worker_alive=True), archive=NS(busy=False), disconnect=Mock())
    assert activity("ir_feedback", ir).stop(ir)
    ir.disconnect.assert_called_once()
    ir.controller.worker_alive = False
    ir.archive.busy = True
    assert not activity("ir_feedback", ir).action
    ctl = NS(export_active=True, export_cancel=Event())
    assert activity("arrange", ctl).stop(ctl) and ctl.export_cancel.is_set()
    ctl.stl_import_active = True
    assert not activity("arrange", ctl).action
    assert not activity("sem", NS(saving=True, is_busy=True)).action


def ledger():
    jobs = Tasks.__new__(Tasks)
    jobs.active, jobs.history, jobs.ended, jobs.serial = {}, [], set(), 0
    jobs.window = None
    jobs.app = NS(controllers={}, closing=True, status=Mock())
    jobs.studio = NS(jobs_button=Mock())
    return jobs


def test_review_updates_existing_job_after_save_and_rejects_late_event():
    jobs = ledger()
    ctl = SemControl.__new__(SemControl)
    ctl.is_busy = False
    ctl.last_state = {}
    ctl._run_id = object()
    ctl.suite = NS(studio=NS(tasks=jobs))
    jobs.app.controllers['sem'] = ctl
    ctl.status_var = ctl.progress_var = ctl.engine = ctl.summary = ctl.info = ctl.cancel_button = Mock()

    def send(kind, event, analysis, revision, state, included, busy=False):
        ctl._state(dict(settings={}, busy=busy, saving=kind=="save" and busy, dirty=False,
                        status=kind, done=2, total=2, name="일괄", summary="", engine="",
                        activity=kind, result_id=event, analysis_id=analysis, revision=revision,
                        outcome=state, included=included))

    send("analysis", 1, 1, 0, "확인 필요", 1)
    send("review", 2, 1, 1, "완료", 2)
    assert len(jobs.history) == 1 and jobs.history[0].status == "완료"
    send("save", 2, 1, 1, None, 2, True)
    send("save", 3, 1, 1, "완료", 2)
    send("review", 4, 1, 2, "확인 필요", 1)
    save, analysis = jobs.history
    assert save.status == "완료" and "엑셀" in save.text
    assert analysis.status == "확인 필요" and "1/2장" in analysis.text
    send("analysis", 5, 5, 0, "완료", 2)
    send("review", 2, 1, 1, "완료", 2)
    assert len(jobs.history) == 3 and jobs.history[0].status == "완료"
    assert analysis.status == "확인 필요" and not jobs.active


def test_accumulated_review_does_not_end_a_save():
    jobs = ledger()
    run = object()
    active = jobs.event('sem', '시작', '엑셀 저장')
    jobs.accumulation_sem(run, 1, 2)
    row = jobs.history[0]
    assert row.status == '확인 필요'
    jobs.accumulation_sem(run, 2, 2)
    assert len(jobs.history) == 2 and row.status == '완료' and '2/2장' in row.text
    assert jobs.active['sem'] is active and active.end is None
