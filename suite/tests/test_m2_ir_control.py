"""Exercise M2 control with synthetic controller logs, CSV, and settings."""

from datetime import datetime, timedelta
from dataclasses import replace
from pathlib import Path
import csv
import json
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir_feedback.adapter_contracts import ControlSuspended, ControlUnavailable, MachineWindow, TargetIdentityError
from ir_feedback.csv_source import JobLog, MonitoringCsvReader
from ir_feedback.resilient_adapter import ResilientUiAdapter
from ir_feedback.sequence_field_audit import (
    SequenceFieldAuditError, _m2_owner_schema, assert_fields_match_persisted, field_bindings,
)
from ir_feedback.sequence_persistence import PersistenceUnavailable, capture
from ir_feedback.session import SessionOptions, run_ui_session
from ir_feedback.windows_ui_adapter import WindowsUiAdapter


class M2ControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.target = MachineWindow('M2', 101, 202, 'BinderJet Controller fixture',
                                    str(self.root / 'Operator.exe'))
        self.started = datetime.now().replace(microsecond=0) - timedelta(minutes=10)
        folder = self.root / self.started.strftime('%Y%m%d_%H%M%S_12-layer')
        folder.mkdir()
        self.csv = folder / self.started.strftime('LayerDatasheet_%Y%m%d_%H%M%S.csv')
        with self.csv.open('w', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow(MonitoringCsvReader.REQUIRED)
        self.log = self.root / 'Logs' / 'fixture_M2.log'
        self.log.parent.mkdir()
        self.log.write_text(f'{self.started:%Y-%m-%d %H%M%S}...[BJT - AUTO]: AutoPrint started!\n',
                            encoding='utf-8')
        self.config = self.root / 'Machines' / 'M2' / 'Configs' / 'BJT.parameters.json'
        self.config.parent.mkdir(parents=True)
        self.fields = {}
        self.field_map = {}
        self.printing = []
        motion = []
        for index, (control, (scope, name, kind)) in enumerate(field_bindings('M2').items(), start=10):
            is_ir = name == 'IRHeatingOutputPct'
            value = 'True' if kind == 'toggle' else '50' if is_ir else '1'
            owner_type = 'BoolParameter' if kind == 'toggle' else 'DoubleParameter' if is_ir else 'IntParameter'
            self.fields[control] = 'toggle:1' if kind == 'toggle' else value
            self.field_map[control] = {'hwnd': index, 'kind': kind}
            owner = motion if scope == 'PrintingMotion' else self.printing
            owner.append({'Scope': scope, 'Name': name, 'Type': owner_type, 'Value': value})
        self.config.with_name('MachineProfile.parameters.json').write_text(json.dumps(motion), encoding='utf-8')
        for owner in ('GainMPC', 'Meteor', 'Scale', 'SPR1', 'Thermometer', 'TK4S', 'WebCamera'):
            self.config.with_name(owner + '.parameters.json').write_text('[]', encoding='utf-8')
        self.scale = self.config.with_name('Scale.parameters.json')
        self.scale_entry = {'Scope': 'FixtureOnly', 'Name': 'Limit', 'Type': 'IntParameter', 'Value': '1'}
        self.scale.write_text(json.dumps([self.scale_entry]), encoding='utf-8')
        self.save_power('50')
        self.enterContext(patch('ir_feedback.sequence_field_audit.M2_OWNER_SCHEMA',
                                _m2_owner_schema(capture(self.target).non_ir)))

    def save_power(self, power):
        self.fields['textBoxHeatingOutput'] = power
        for entry in self.printing:
            if entry['Name'] == 'IRHeatingOutputPct':
                entry['Value'] = power
        self.config.write_text(json.dumps(self.printing), encoding='utf-8')

    def write_layer(self, layer, temperature):
        first = self.started + timedelta(seconds=30 * layer)
        with self.log.open('a', encoding='utf-8') as stream:
            stream.write(f'{first:%Y-%m-%d %H%M%S}...[BJT - AUTO]: Layer: {layer} -> Current Z = 371\n')
        with self.csv.open('a', encoding='utf-8', newline='') as stream:
            times = [first + timedelta(seconds=seconds) for seconds in (0, 8, 20)]
            csv.writer(stream).writerow([layer + 1, *(value.strftime('%m/%d/%Y %H:%M:%S') for value in times),
                                         temperature])

    def source(self, target):
        return MonitoringCsvReader(target, roots=[self.root])

    def test_new_completed_m2_layer_saves_only_ir_once_using_the_run_csv(self):
        self.write_layer(0, 80)
        other_log = self.log.with_name('fixture_S3.log')
        other_log.write_text(self.log.read_text(encoding='utf-8'), encoding='utf-8')
        log = JobLog(self.target)
        self.assertEqual('AUTO', log.read().state)
        self.assertEqual(self.log, log.path)

        writes = []

        def helper(request, _stop):
            operation = request['operation']
            self.assertEqual(self.target.machine, request['machine'])
            self.assertEqual(self.target.image_path, request['image_path'])
            response = {'success': True, 'machine': 'M2', 'state': 'AUTO',
                        'fields': dict(self.fields), 'field_map': self.field_map,
                        'setting': self.fields['textBoxHeatingOutput'], 'handles': {'state': 6}}
            if operation == 'enter_sequence':
                response['entered'] = True
            if operation in ('verify_control', 'apply'):
                token = request['csv_token']
                self.assertEqual(self.csv, Path(token['path']))
                self.assertEqual(self.log, Path(token['job']['path']))
                self.assertEqual(80, request['observation']['temperature'])
                self.assertGreater(request['observation']['row_index'], 0)
            if operation == 'apply':
                self.assertEqual(self.fields, dict(request['baseline'], textBoxHeatingOutput=request['expected_ir']))
                writes.append((request['observation']['row_index'], float(request['power'])))
                self.save_power(request['power'])
                response.update(save_invoked=True, setting=request['power'])
            return response

        def new_raw(*, source_factory):
            raw = WindowsUiAdapter(source_factory=source_factory)
            raw.MINIMUM_POLL_SECONDS = 0.01
            raw._request = Mock(side_effect=helper)
            return raw

        adapter = ResilientUiAdapter(raw_factory=new_raw, source_factory=self.source)
        stop = threading.Event()
        reports = []
        snapshot_count = 0
        before = capture(self.target)
        last_injected = 0
        invalid_layer = None

        def emit(kind, payload):
            nonlocal snapshot_count, last_injected, invalid_layer
            if kind != 'snapshot':
                return
            snapshot_count += 1
            if snapshot_count >= 40:
                stop.set()
            snapshot = payload['snapshot']
            if snapshot.layer_index != last_injected:
                return
            reports.append(payload)
            if invalid_layer == snapshot.layer_index:
                stop.set()
                return
            last_injected += 1
            if payload['applied']:
                invalid_layer = last_injected
            self.write_layer(last_injected, -1 if invalid_layer is not None else 80)

        run_ui_session(SessionOptions(self.target, mode='control'), stop, emit, lambda: adapter)
        self.assertEqual(1, len(writes), [payload['status'] for payload in reports])
        self.assertFalse(reports[0]['applied'])
        self.assertEqual(45, writes[0][1])
        self.assertFalse(reports[-1]['snapshot'].measurement_valid)
        self.assertFalse(reports[-1]['applied'])
        after = capture(self.target)
        self.assertEqual(45, after.power)
        self.assertEqual(before.non_ir, after.non_ir)

    def test_validates_identity_and_uses_only_machine_scoped_settings(self):
        fallback = self.root / 'Configs' / 'BJT.parameters.json'
        fallback.parent.mkdir()
        fallback.write_text(self.config.read_text(encoding='utf-8').replace('50', '10'), encoding='utf-8')
        self.assertEqual(50, capture(self.target).power)
        stop = threading.Event()
        adapter = WindowsUiAdapter(source_factory=self.source)
        adapter._request = Mock(return_value={'success': True, 'machine': 'unknown'})
        with self.assertRaises(TargetIdentityError):
            adapter.connect(self.target, stop)
        adapter._request.return_value['machine'] = 'M2'
        adapter.connect(self.target, stop)
        snapshot = adapter.read_snapshot(stop)
        self.assertEqual(50, snapshot.heater1_setting_percent)
        self.assertIsNone(snapshot.observation_key)
        self.assertTrue(all(call.args[0]['operation'] == 'validate' for call in adapter._request.call_args_list))
        self.config.write_text(self.config.read_text(encoding='utf-8').replace('DoubleParameter', 'StringParameter'),
                               encoding='utf-8')
        with self.assertRaises(PersistenceUnavailable):
            capture(self.target)
        self.config.unlink()
        self.assertIsNone(capture(self.target))
        adapter._last_read = adapter._settings_at = 0
        self.assertIsNone(adapter.read_snapshot(stop).heater1_setting_percent)

    def test_disabled_sensor_marker_is_invalid_for_m2(self):
        self.write_layer(0, -1)
        snapshot = self.source(self.target).read()
        self.assertFalse(snapshot.sample.measurement_valid)
        self.assertIsNone(snapshot.sample.temperature)
        self.assertFalse(snapshot.is_new)

    def test_preview_reports_idle_when_the_controller_has_stopped(self):
        self.write_layer(0, 80)

        def new_raw(*, source_factory):
            raw = WindowsUiAdapter(source_factory=source_factory)
            raw._request = Mock(return_value={'success': True, 'machine': 'M2', 'state': 'IDLE'})
            return raw

        adapter = ResilientUiAdapter(raw_factory=new_raw, source_factory=self.source)
        self.addCleanup(adapter.disconnect)
        stop = threading.Event()
        adapter.connect(self.target, stop)
        adapter.prepare_mode('preview', stop)
        snapshot = adapter.read_snapshot(stop)
        self.assertEqual('IDLE', snapshot.machine_state)
        self.assertEqual(80, snapshot.t_recoating_c)
        self.assertFalse(snapshot.control_available)

    def test_idle_preview_rebinds_only_to_same_executable_and_machine(self):
        rebound = replace(self.target, pid=303, hwnd=404)
        wrong_machine = replace(rebound, machine='M1')
        wrong_executable = replace(rebound, image_path=str(self.root / 'Other.exe'))
        discover = Mock(return_value=[wrong_machine, wrong_executable, rebound])
        clock = Mock(return_value=10)
        original_alive = True

        def helper(request, _stop):
            self.assertIn(request['operation'], ('validate', 'read_status'))
            self.assertEqual('M2', request['machine'])
            self.assertEqual(self.target.image_path, request['image_path'])
            if not original_alive and request['pid'] == self.target.pid:
                raise TargetIdentityError('fixture process exited')
            return {'success': True, 'machine': 'M2', 'state': 'IDLE'}

        def new_raw(*, source_factory):
            raw = WindowsUiAdapter(source_factory=source_factory)
            raw.STATUS_POLL_SECONDS = 0.0
            raw._request = Mock(side_effect=helper)
            return raw

        adapter = ResilientUiAdapter(raw_factory=new_raw, source_factory=self.source,
                                     discoverer=discover, clock=clock)
        self.addCleanup(adapter.disconnect)
        stop = threading.Event()
        adapter.connect(self.target, stop)
        adapter.prepare_mode('preview', stop)
        initial = adapter.read_snapshot(stop)
        self.assertIsNone(initial.run_key)
        self.assertEqual('IDLE', initial.machine_state)
        original_alive = False
        adapter.read_snapshot(stop)
        self.assertTrue(adapter.recovery_state.startswith('waiting:'))
        clock.return_value = 13
        self.assertEqual(rebound, adapter.read_snapshot(stop).actual_target)
        self.assertEqual('connected', adapter.recovery_state)
        discover.assert_called_once_with()

    def test_m2_audits_carrier_timing_and_foundation_toggles_before_save(self):
        bindings = field_bindings('M2')
        self.assertEqual(77, len(bindings))
        self.assertEqual(('Printing', 'CarrierVibratorDurationMs', 'text'), bindings['textBoxVibrationDuration'])
        self.assertEqual(('Printing', 'FoundationHeatingUseHeater2', 'toggle'), bindings['checkBoxFoundationHeater2'])
        self.assertNotIn('textBoxSpreadingRollerRpm', bindings)
        self.assertNotIn('textBoxFeederRetractionDegrees', bindings)
        saved = capture(self.target)
        assert_fields_match_persisted(self.fields, saved, 'M2')
        for control, changed in (('textBoxCarrierScrewDuration', '2'), ('checkBoxFoundationHeater2', 'toggle:0')):
            with self.subTest(control=control), self.assertRaisesRegex(SequenceFieldAuditError, control):
                assert_fields_match_persisted(dict(self.fields, **{control: changed}), saved, 'M2')

    def test_unrepresentable_m2_output_stops_before_any_edit_or_save(self):
        stop = threading.Event()
        raw = WindowsUiAdapter(source_factory=self.source)
        raw._request = Mock(return_value={'success': True, 'machine': 'M2', 'entered': True,
            'fields': self.fields, 'field_map': self.field_map, 'setting': '50'})
        raw.connect(self.target, stop)
        raw.prepare_mode('control', stop)
        for unsupported in (0, 0.2):
            with self.subTest(power=unsupported), self.assertRaisesRegex(ControlSuspended, '0.3%'):
                raw.apply_ir_power(1, unsupported, 'fixture', stop)
        self.assertEqual(['validate', 'enter_sequence', 'metadata', 'prepare_control'],
                         [call.args[0]['operation'] for call in raw._request.call_args_list])

    def test_unsupported_owner_inventory_stops_before_any_edit_or_save(self):
        obsolete = self.config.with_name('Paix.parameters.json')
        obsolete.write_text('[{"Scope":"Connection","Name":"PriorPort","Type":"StringParameter","Value":"fixture"}]',
                            encoding='utf-8')
        stop = threading.Event()
        raw = WindowsUiAdapter(source_factory=self.source)
        raw._request = Mock(return_value={'success': True, 'machine': 'M2', 'entered': True,
            'fields': self.fields, 'field_map': self.field_map, 'setting': '50'})
        raw.connect(self.target, stop)
        with self.assertRaisesRegex(ControlUnavailable, r'paix\.parameters\.json'):
            raw.prepare_mode('control', stop)
        self.assertEqual(['validate', 'enter_sequence', 'metadata', 'prepare_control'],
                         [call.args[0]['operation'] for call in raw._request.call_args_list])
        self.assertTrue(obsolete.is_file())

    def test_unsupported_entries_in_an_expected_owner_stop_before_any_edit_or_save(self):
        stop = threading.Event()
        stale = dict(self.scale_entry, Name='ObsoleteLimit')
        wrong_type = dict(self.scale_entry, Type='DoubleParameter')
        changed_value = dict(self.scale_entry, Value='2')
        self.scale.write_text(json.dumps([changed_value]), encoding='utf-8')
        assert_fields_match_persisted(self.fields, capture(self.target), 'M2')
        for entries in ([self.scale_entry, stale], [], [wrong_type]):
            with self.subTest(entries=entries):
                content = json.dumps(entries)
                self.scale.write_text(content, encoding='utf-8')
                raw = WindowsUiAdapter(source_factory=self.source)
                raw._request = Mock(return_value={'success': True, 'machine': 'M2', 'entered': True,
                    'fields': self.fields, 'field_map': self.field_map, 'setting': '50'})
                raw.connect(self.target, stop)
                with self.assertRaisesRegex(ControlUnavailable, r'scale\.parameters\.json'):
                    raw.prepare_mode('control', stop)
                self.assertEqual(['validate', 'enter_sequence', 'metadata', 'prepare_control'],
                                 [call.args[0]['operation'] for call in raw._request.call_args_list])
                self.assertEqual(content, self.scale.read_text(encoding='utf-8'))
