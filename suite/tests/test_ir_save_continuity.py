"""Exercise the native Save protocol with synthetic files, UI and helper processes."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_m2_ir_control as fixtures
from ir_feedback.adapter_contracts import AmbiguousWriteError, ControlSuspended, SaveConfirmationPending
from ir_feedback.resilient_adapter import ResilientUiAdapter
from ir_feedback.windows_ui_adapter import WindowsUiAdapter


class SaveContinuityTests(unittest.TestCase):
    def prepare(self, machine='M2', *, retained=False, on_apply=None, on_recovery=None):
        fixture = fixtures.M2ControlTests()
        self.addCleanup(fixture.doCleanups)
        fixture.use_machine_fixture(machine)
        self.fixture = fixture
        self.stop = threading.Event()
        self.writes = []
        self.audits = []

        def respond(child, timeout):
            request = child.request
            if request['operation'] == 'apply':
                fixture.mark_save(request)
                self.writes.append(child)
                if on_apply:
                    return on_apply(request)
                if len(self.writes) > 1:
                    fixture.save_power(request['power'])
                elif retained:
                    raise subprocess.TimeoutExpired('owned synchronous Save', timeout)
                return fixture.save_response(request)
            reply = fixture.read_response(request)
            if request['operation'] == 'recover_control':
                self.audits.append(request)
                if on_recovery:
                    on_recovery(reply)
            return reply

        self.clock, self.helpers = fixture.transport(respond)
        self.adapter = ResilientUiAdapter(source_factory=fixture.source, clock=self.clock)
        fixture.ready_to_apply(self.adapter, self.clock, self.stop)
        self.ready = self.observe(2)
        self.assertTrue(self.ready.control_available)
        self.raw = self.adapter._raw

    def observe(self, layer=None, seconds=2):
        if layer is not None:
            self.fixture.write_layer(layer, 82)
        self.clock.return_value += seconds
        return self.adapter.read_snapshot(self.stop)

    def submit_pending(self):
        with self.assertRaises(SaveConfirmationPending):
            self.adapter.apply_ir_power(1, 45, self.ready.observation_key, self.stop)
        self.assertIsNotNone(self.raw._pending_save)
        self.assertIs(self.raw._pending_save, WindowsUiAdapter._save_barrier)
        return self.raw._pending_save

    def test_two_stable_original_audits_resume_only_on_new_work_without_success_credit(self):
        for machine in ('M1', 'M2', 'S3'):
            with self.subTest(machine=machine):
                retained = machine == 'M2'
                self.prepare(machine, retained=retained)
                transaction = self.submit_pending()
                child = self.writes[0]
                if retained:
                    reply = self.fixture.save_response(child.request)
                    self.assertFalse(self.observe(3).control_available)
                    child.complete(reply, drain_polls=1)
                    self.assertFalse(self.observe(4).control_available)
                    self.assertFalse(transaction['completed'])
                self.assertFalse(self.observe(5).control_available)
                self.assertTrue(transaction['completed'])
                self.assertFalse(self.observe(seconds=14400).control_available)
                self.assertIs(child, self.helpers[-1])
                self.assertFalse(self.observe(6).control_available)
                self.assertEqual(1, len(self.audits))
                self.assertIs(transaction, WindowsUiAdapter._save_barrier)
                self.assertFalse(self.observe(seconds=0.5).control_available)
                self.assertEqual(1, len(self.audits))
                same_layer = self.observe()
                self.assertEqual(2, len(self.audits))
                self.assertFalse(same_layer.control_available)
                self.assertIsNone(same_layer.save_reconciliation)
                self.assertIsNone(self.raw._pending_save)
                self.assertIsNone(WindowsUiAdapter._save_barrier)
                self.assertEqual(self.ready.observation_key, self.raw._last_applied_key)
                with self.assertRaises(ControlSuspended):
                    self.adapter.apply_ir_power(1, 45, self.ready.observation_key, self.stop)
                resumed = self.observe(7)
                self.assertTrue(resumed.control_available)
                self.assertEqual(50, resumed.heater1_setting_percent)
                self.assertIsNone(resumed.save_reconciliation)
                self.adapter.apply_ir_power(1, 46, resumed.observation_key, self.stop)
                self.assertEqual([2, 7], [c.request['observation']['row_index'] for c in self.writes])
                self.assertEqual([['go'], ['go']], [c.deliveries for c in self.writes])
                self.assertEqual(46, self.raw._persisted_baseline.power)

    def test_late_requested_value_needs_its_own_audits_without_a_new_delay(self):
        self.prepare()
        transaction = self.submit_pending()
        self.assertFalse(self.observe(3).control_available)
        self.assertFalse(self.observe(4).control_available)
        self.assertEqual(1, len(self.audits))
        self.fixture.save_power('45')
        self.assertFalse(self.observe(seconds=0.3).control_available)
        self.assertEqual(2, len(self.audits))
        with patch.object(transaction['directory'], 'cleanup', side_effect=PermissionError('scanner')):
            resumed = self.observe()
        transaction['directory'].cleanup()
        self.assertTrue(resumed.control_available)
        self.assertEqual((transaction['nonce'], self.ready.run_key, 2), resumed.save_reconciliation)
        self.assertEqual((45, 3, 1), (resumed.heater1_setting_percent, len(self.audits), len(self.writes)))

    def test_original_file_alone_or_a_different_ui_cannot_retire_a_save(self):
        def mismatch(reply):
            if change == 'input':
                reply['fields']['textBoxHeatingOutput'] = reply['setting'] = '45'
            elif change == 'handles':
                reply['handles']['state'] += 1
            elif change == 'mapping':
                reply['field_map'] = dict(reply['field_map'], textBoxHeatingOutput={'hwnd': 99, 'kind': 'text'})
            elif change == 'state':
                reply['state'] = 'PAUSED'
            elif change == 'transport':
                raise OSError('read helper could not start')

        self.prepare(on_recovery=mismatch)
        transaction = self.submit_pending()
        self.assertFalse(self.observe(3).control_available)
        for layer, change in enumerate(('input', 'handles', 'mapping', 'state', 'transport'), 4):
            with self.subTest(change=change):
                self.assertFalse(self.observe(layer).control_available)
                self.assertIsNone(self.raw._recovery_candidate)
                self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.assertEqual((5, 1), (len(self.audits), len(self.writes)))
        change = None
        self.fixture.save_power('45')
        self.assertFalse(self.observe().control_available)
        self.assertTrue(self.observe().control_available)

    def test_changed_file_bytes_and_invalid_or_different_work_do_not_count(self):
        self.prepare()
        transaction = self.submit_pending()
        original = self.fixture.config.read_bytes()
        self.fixture.config.write_bytes(original + b' ')
        for layer in (3, 4):
            self.assertFalse(self.observe(layer).control_available)
        self.fixture.config.write_bytes(original)
        self.assertFalse(self.observe(5).control_available)
        self.fixture.write_layer(6, 81)
        valid = self.raw._csv.read()
        self.assertTrue(valid.is_new)
        for source in (replace(valid, token=None),
                       replace(valid, context=replace(valid.context, run_key='other')),
                       replace(valid, context=replace(valid.context, current_layer=9)),
                       replace(valid, sample=replace(valid.sample, measurement_valid=False)),
                       replace(valid, sample=replace(valid.sample, source_generation='other'))):
            with patch.object(self.raw._csv, 'read', return_value=source):
                self.clock.return_value += 2
                self.assertFalse(self.raw.read_snapshot(self.stop).control_available)
        self.assertEqual([], self.audits)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)

    def test_third_value_during_original_audit_still_latches_ambiguity(self):
        self.prepare(on_recovery=lambda _: self.fixture.save_power('47'))
        transaction = self.submit_pending()
        self.assertFalse(self.observe(3).control_available)
        with self.assertRaises(AmbiguousWriteError):
            self.observe(4)
        self.assertIsNotNone(self.raw._control_fault)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.assertEqual(1, len(self.writes))

    def test_requested_value_seen_during_audit_prevents_later_original_fallback(self):
        def change_during_first_audit(_reply):
            if len(self.audits) == 1:
                self.fixture.save_power('45')

        self.prepare(on_recovery=change_during_first_audit)
        transaction = self.submit_pending()
        for layer in (3, 4):
            self.assertFalse(self.observe(layer).control_available)
        self.fixture.save_power('50')
        for layer in (5, 6, 7):
            self.assertFalse(self.observe(layer).control_available)
        self.assertEqual(1, len(self.audits))
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.fixture.save_power('45')
        self.assertFalse(self.observe().control_available)
        self.assertEqual((transaction['nonce'], self.ready.run_key, 2), self.observe().save_reconciliation)

    def assert_only_requested_can_resume(self, transaction):
        for layer in (4, 5, 6):
            self.assertFalse(self.observe(layer).control_available)
        self.assertEqual([], self.audits)
        self.assertIsNone(self.raw._control_fault)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.fixture.save_power('45')
        self.assertFalse(self.observe(seconds=0.3).control_available)
        self.assertEqual(1, len(self.audits))
        resumed = self.observe(seconds=1)
        self.assertTrue(resumed.control_available)
        self.assertEqual((transaction['nonce'], self.ready.run_key, 2), resumed.save_reconciliation)
        self.assertEqual((2, 1), (len(self.audits), len(self.writes)))

    def test_requested_file_seen_before_retained_reply_rules_out_original_recovery(self):
        self.prepare(retained=True)
        transaction = self.submit_pending()
        self.fixture.save_power('45')
        self.assertFalse(self.observe(3).control_available)
        self.assertFalse(transaction['completed'])
        self.fixture.save_power('50')
        child = self.writes[0]
        child.complete(self.fixture.save_response(child.request))
        self.assert_only_requested_can_resume(transaction)

    def test_conflict_only_in_display_refresh_blocks_original_but_not_requested_recovery(self):
        for change in ({'power': 47}, {'non_ir': {'other': True}}, {'path': 'other'}):
            with self.subTest(change=change):
                self.prepare()
                transaction = self.submit_pending()
                original = transaction['original']
                with patch('ir_feedback.windows_ui_adapter.sequence_persistence.capture',
                           side_effect=[original, replace(original, **change)]) as reads:
                    self.assertFalse(self.observe(3).control_available)
                self.assertEqual(2, reads.call_count)
                self.assertTrue(transaction['completed'])
                self.assert_only_requested_can_resume(transaction)

    def start_slow_original_read(self):
        def slow_first_read(_reply):
            if len(self.audits) == 1:
                raise subprocess.TimeoutExpired('original UI still reading', 0.05)

        self.prepare(on_recovery=slow_first_read)
        transaction = self.submit_pending()
        self.assertFalse(self.observe(3).control_available)
        self.assertFalse(self.observe(4).control_available)
        child = self.helpers[-1]
        self.assertIs(child, transaction['original_read'])
        self.assertIs(child, WindowsUiAdapter._unretired_helper)
        self.assertEqual(['go'], child.deliveries)
        self.assertEqual(1, child.polls)
        return transaction, child

    def test_slow_optional_read_keeps_csv_live_and_yields_to_normal_requested_audits(self):
        transaction, child = self.start_slow_original_read()
        observed = self.observe(5, seconds=14400)
        self.assertEqual((5, 82), (observed.layer_index, observed.t_recoating_c))
        self.assertFalse(observed.control_available)
        self.assertIs(child, self.helpers[-1])
        self.assertFalse(child.killed)
        self.fixture.save_power('45')
        self.assertFalse(self.observe(seconds=0.3).control_available)
        self.assertEqual(2, len(self.audits))
        self.assertTrue(child.killed)
        self.assertFalse(child.request_file.exists())
        self.assertIsNone(WindowsUiAdapter._unretired_helper)
        self.assertIsNone(self.raw._active_helper)
        resumed = self.observe(seconds=1)
        self.assertTrue(resumed.control_available)
        self.assertEqual(5, resumed.layer_index)
        self.assertEqual((transaction['nonce'], self.ready.run_key, 2), resumed.save_reconciliation)
        self.assertEqual((3, 1), (len(self.audits), len(self.writes)))

    def test_slow_original_read_drains_on_same_layer_and_still_needs_second_audit(self):
        transaction, child = self.start_slow_original_read()
        child.complete(self.fixture.read_response(child.request), drain_polls=1)
        self.assertFalse(self.observe(seconds=0.3).control_available)
        self.assertIsNone(self.raw._recovery_candidate)
        self.assertFalse(self.observe(seconds=0.3).control_available)
        self.assertIsNotNone(self.raw._recovery_candidate)
        self.assertNotIn('original_read', transaction)
        self.assertIsNone(WindowsUiAdapter._unretired_helper)
        self.assertFalse(child.killed)
        self.assertFalse(child.request_file.exists())
        self.assertEqual(1, len(self.audits))
        self.assertFalse(self.observe().control_available)
        self.assertEqual(2, len(self.audits))
        self.assertIsNone(WindowsUiAdapter._save_barrier)
        resumed = self.observe(5)
        self.assertTrue(resumed.control_available)
        self.assertIsNone(resumed.save_reconciliation)

    def test_invalid_optional_reply_does_not_prevent_later_requested_recovery(self):
        for output in ('{', '{"success":true}', '{"success":true,"machine":2}'):
            with self.subTest(output=output):
                transaction, child = self.start_slow_original_read()
                child.complete({})
                child.stdout = output
                self.assertFalse(self.observe().control_available)
                self.assertFalse(self.observe(5).control_available)
                self.assertEqual(1, len(self.audits))
                self.assertIs(transaction, WindowsUiAdapter._save_barrier)
                self.fixture.save_power('45')
                self.assertFalse(self.observe(seconds=0.3).control_available)
                self.assertTrue(self.observe(seconds=1).control_available)
                self.assertEqual((3, 1), (len(self.audits), len(self.writes)))

    def test_disconnect_retires_optional_read_and_keeps_save_evidence(self):
        transaction, child = self.start_slow_original_read()
        self.stop.set()
        self.adapter.disconnect()
        self.assertTrue(child.killed)
        self.assertFalse(child.request_file.exists())
        self.assertFalse(self.writes[0].killed)
        self.assertIsNone(WindowsUiAdapter._unretired_helper)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.assertTrue(transaction['receipt'].exists())

    def test_m2_native_roundoff_and_cleanup_error_do_not_mask_confirmed_save(self):
        def apply(request):
            reply = self.fixture.save_response(request)
            reply['setting'] = '75.1234567891235'
            self.fixture.save_power(reply['setting'])
            directory = self.raw._dispatch_transaction['directory']
            self.addCleanup(directory.cleanup)
            self.enterContext(patch.object(directory, 'cleanup', side_effect=PermissionError('scanner')))
            return reply

        self.prepare(on_apply=apply)
        self.adapter.apply_ir_power(1, 75.123456789123466, self.ready.observation_key, self.stop)
        self.assertIsNone(self.raw._pending_save)
        self.assertEqual(self.ready.observation_key, self.raw._last_applied_key)
        self.assertTrue(self.observe(3).control_available)

    def test_m2_roundoff_never_substitutes_for_ownership_or_a_matching_reply(self):
        def apply(request):
            self.fixture.save_power('45')
            reply = self.fixture.save_response(request, **overrides)
            reply['setting'] = setting
            return reply

        for setting, overrides in (('45.0000000001', {'power': '45.0000000001'}),
                                   ('45.0000000001', {'completed': 1}),
                                   ('45.0000000001', {'transaction_id': 'other'}),
                                   ('45.000000002', {})):
            with self.subTest(setting=setting, overrides=overrides):
                self.prepare(on_apply=apply)
                with self.assertRaises(AmbiguousWriteError):
                    self.raw.apply_ir_power(1, 45, self.ready.observation_key, self.stop)
                self.assertIsNone(self.raw._pending_save)
                self.assertEqual(1, len(self.writes))


if __name__ == '__main__':
    unittest.main()
