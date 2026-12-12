"""Headless checks for IR display event delivery and archive shutdown."""

from pathlib import Path
import queue
import sys
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir_feedback import standalone_ir
from ir_feedback.adapter_contracts import MachineWindow, UiSnapshot
from ir_feedback.session import SessionController, WorkerEvent


class DisplayContinuityTests(unittest.TestCase):
    def setUp(self):
        view = self.view = standalone_ir.ThermalFeedbackWindow.__new__(standalone_ir.ThermalFeedbackWindow)
        view.controller = SessionController(runner=Mock())
        view.controller.state = 'connected'
        view.discovery_queue = queue.Queue()
        view.discovery_thread = None
        view.closing = view._closing_archive_started = view._closing_charts_finalized = False
        view.close_deadline = float('inf')
        view.target_map = {}
        for name in ('root', 'archive', 'host', 'charts', 'layer', 'temperature', 'process_state', 'outputs',
                     'decision', 'status', 'capability', 'slice_panel', '_append_log', '_capture_current_plot',
                     '_refresh_buttons'):
            setattr(view, name, Mock())
        view.archive.poll.return_value = []
        self.diagnostic = self.enterContext(patch.object(standalone_ir, 'write_error_log'))
        snapshot = UiSnapshot(MachineWindow('M2', 101, 202, 'fixture', 'Operator.exe'), run_key='run',
                              layer_index=3, t_recoating_c=68, control_available=True)
        self.payload = dict(snapshot=snapshot, effective_mode='control', display_target_c=65,
                            proposed={}, reasons={}, status='ready')

    def emit(self, kind, payload=None):
        self.view.controller.events.put(WorkerEvent(0, kind, payload))

    def pump(self):
        self.view.root.after.reset_mock()
        self.view._pump()
        self.view.root.after.assert_called_once_with(50, self.view._pump)

    def test_chart_failure_does_not_hide_current_measurements_or_stop_next_poll(self):
        view = self.view
        view.charts.set_target_temperature.side_effect = ValueError('bad chart target')
        view.charts.record.side_effect = [RuntimeError('bad chart'), True]
        self.emit('snapshot', self.payload)
        self.pump()
        view.temperature.set.assert_called_once_with('68.0 °C')
        view.decision.set.assert_called_once_with('ready')
        self.assertEqual('connected', view.controller.state)
        self.emit('snapshot', self.payload)
        self.pump()
        self.assertEqual(2, view.charts.record.call_count)
        self.assertEqual(('M2', 65), (view._history_machine, view._history_target_temperature))

    def test_failed_render_and_diagnostics_do_not_discard_error_or_finished(self):
        view = self.view
        self.diagnostic.side_effect = OSError('diagnostic unavailable')
        view._show_snapshot = Mock(side_effect=RuntimeError('bad display'))
        self.emit('snapshot', self.payload)
        self.emit('log', 'later message')
        self.emit('error', 'owned error')
        self.emit('finished')
        self.pump()
        view._show_snapshot.assert_called_once_with(self.payload)
        view._append_log.assert_has_calls([call('later message'), call('owned error')])
        view.capability.set.assert_called_once_with('owned error')
        self.assertIsNone(view.current_run_key)
        view._capture_current_plot.assert_called_once_with()
        view.archive.submit.assert_called_once_with()
        view.slice_panel.clear_session.assert_called_once_with()
        self.pump()
        view.archive.submit.assert_called_once_with()

    def test_archive_and_discovery_display_faults_leave_other_events_and_timer_live(self):
        view = self.view
        view.archive.poll.return_value = [{'kind': 'saved'}, {'kind': 'saved', 'row_count': 2, 'path': 'ok.csv'}]
        view._poll_discovery = Mock(side_effect=RuntimeError('bad discovery display'))
        view._refresh_buttons.side_effect = RuntimeError('bad button')
        self.emit('log', 'worker alive')
        self.pump()
        self.assertIn('ok.csv', view._append_log.call_args_list[0].args[0])
        view._append_log.assert_called_with('worker alive')
        self.assertTrue(self.diagnostic.called)

    def test_failed_final_chart_still_submits_prior_segments_and_finishes_session(self):
        view = self.view
        view._capture_current_plot.side_effect = RuntimeError('chart capture failed')
        self.emit('finished')
        self.pump()
        view.archive.submit.assert_called_once_with()
        view.slice_panel.clear_session.assert_called_once_with()
        view.status.set.assert_called_once_with('연결 해제됨')
        self.assertTrue(self.diagnostic.called)

    def test_close_drains_remaining_chart_events_and_retries_only_after_failed_export(self):
        view = self.view
        view.closing = True
        view.controller.close()
        view.archive.busy = True
        view._record_chart_payload = Mock(side_effect=[ValueError('chart'), None])
        for _ in range(2):
            self.emit('snapshot', self.payload)
        self.pump()
        self.assertEqual(2, view._record_chart_payload.call_count)
        view._capture_current_plot.assert_called_once_with()
        view.archive.submit.assert_called_once_with(retry_failed=True)
        self.pump()
        view.archive.submit.assert_called_once_with(retry_failed=True)
        view.archive.busy = False
        view.archive.failed = True
        with patch.object(standalone_ir.filedialog, 'askdirectory', return_value=''):
            self.pump()
        self.assertFalse(view.closing)
        self.pump()
        view.root.destroy.assert_not_called()
        view.closing = True
        view.archive.failed = False
        view.root.after.reset_mock()
        view._pump()
        self.assertEqual([call(retry_failed=True)] * 2, view.archive.submit.call_args_list)
        view.archive.close.assert_called_once_with()
        view.root.destroy.assert_called_once_with()
        view.root.after.assert_not_called()

    def test_close_does_not_mark_failed_capture_as_finalized(self):
        view = self.view
        view.closing = True
        view.controller.close()
        view._capture_current_plot.side_effect = [OSError('capture'), None]
        self.pump()
        self.assertFalse(view._closing_charts_finalized)
        view.archive.submit.assert_not_called()
        view.root.destroy.assert_not_called()
        self.pump()
        self.assertTrue(view._closing_charts_finalized)
        view.archive.submit.assert_called_once_with(retry_failed=True)


class DiagnosticTests(unittest.TestCase):
    def test_log_path_encoding_and_write_errors_cannot_interrupt_worker(self):
        with patch.object(standalone_ir, 'Path') as path:
            resolved = path.return_value.resolve
            resolved.side_effect = RuntimeError('invalid diagnostic path')
            standalone_ir.write_error_log('message')
            resolved.side_effect = None
            destination = resolved.return_value.with_name.return_value
            destination.exists.return_value = False
            destination.write_bytes.side_effect = PermissionError('read-only directory')
            standalone_ir.write_error_log('unpaired surrogate \udc80')
            self.assertIn(b'unpaired surrogate ?', destination.write_bytes.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
