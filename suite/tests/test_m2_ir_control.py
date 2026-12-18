"""Exercise M2 control and shared UI transport with synthetic controller data."""

from datetime import datetime, timedelta
from dataclasses import replace
from pathlib import Path
import base64
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir_feedback.adapter_contracts import (
    AdapterError, AmbiguousWriteError, ControlSuspended, ControlUnavailable, MachineWindow,
    SaveConfirmationPending, TargetIdentityError, UiReadTimeout,
)
from ir_feedback.csv_source import JobLog, MonitoringCsvReader
from ir_feedback.resilient_adapter import ResilientUiAdapter
from ir_feedback.sequence_field_audit import (
    SequenceFieldAuditError, _m2_owner_schema, assert_fields_match_persisted, field_bindings,
)
from ir_feedback.sequence_persistence import PersistenceMismatch, PersistenceUnavailable, capture, verify_after
from ir_feedback.session import SessionOptions, run_ui_session
from ir_feedback.windows_ui_adapter import WindowsUiAdapter


class FakeNativeProcess:
    def __init__(self, argv, respond):
        loader = base64.b64decode(argv[-1]).decode('utf-16-le')
        request_file = re.search(r"-RequestJson \(\[IO\.File\]::ReadAllText\('((?:[^']|'')*request\.json)'\)\)", loader)
        self.request_file = Path(request_file[1].replace("''", "'")) if request_file else None
        self.request = None
        self.respond = respond
        self.deliveries = []
        self.polls = 0
        self.returncode = None
        self.stdout = ''
        self.drain_polls = 0
        self.killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def complete(self, response, *, drain_polls=0):
        self.returncode = 0
        self.stdout = json.dumps(response)
        self.drain_polls = drain_polls

    def communicate(self, payload=None, *, timeout):
        if payload is not None:
            if self.deliveries or self.returncode is not None:
                raise AssertionError('A request was delivered more than once or to a killed helper.')
            self.deliveries.append(payload)
            if self.request_file is not None:
                if payload != 'go':
                    raise AssertionError('The scoped helper requires a short admission token.')
                payload = self.request_file.read_text(encoding='utf-8')
            self.request = json.loads(payload)
        if self.returncode is None:
            if self.request is None:
                raise AssertionError('No request was admitted to the helper.')
            self.polls += 1
            response = self.respond(self, timeout)
            if self.returncode is None:
                self.complete(response)
        if self.drain_polls:
            self.drain_polls -= 1
            raise subprocess.TimeoutExpired('owned fixture response', timeout)
        return self.stdout, ''


class M2OwnerSchemaTests(unittest.TestCase):
    """Use the production digests with controller key names and synthetic values."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.target = MachineWindow('M2', 101, 202, 'fixture', str(root / 'Operator.exe'))
        folder = root / 'Machines' / 'M2' / 'Configs'
        folder.mkdir(parents=True)
        owners = {}

        def add(owner, scope, kind, names):
            for name in names.split():
                value = 'True' if kind == 'BoolParameter' else '1'
                owners.setdefault(owner, []).append(dict(Scope=scope, Name=name, Type=kind, Value=value))

        # aa50e5bb, before the optional pre-feed parameter was introduced.
        add('BJT', 'Printing', 'IntParameter',
            'AutoCleaningIntervalMins AutoSpittingDrops CarrierGateOpenDurationMs CarrierScrewDurationMs '
            'CarrierSettlingDurationMs CarrierToHopperDuration CarrierToHopperTrigger CarrierVibratorDurationMs '
            'CleaningIntervalLayers FoundationHeatingCount FoundationRecoatingCount HopperOpenDuration '
            'HopperVibratorDuration ImageDetectionHeight ImageDetectionWidth ImageMergeHorizontalOffset '
            'ImageMergeVerticalOverlap MinRandomizationPx MultiPassCount')
        add('BJT', 'Printing', 'DoubleParameter',
            'BiDirCompensationMm DelayAfterPrintingSeconds DelayAfterRecoatingSeconds ExpectedSliceHeight '
            'ExpectedSliceWidth F_CompactingSpeed F_FeedingSpeed F_PreheatingSpeed FoundationHeatingSpeed '
            'FoundationTemperature IRHeatingOutputPct IRPreheatDuration ImageDetectionMinimumDifference '
            'ImageDetectionRoiHeightMax ImageDetectionRoiHeightMin ImageDetectionRoiWidthMax '
            'ImageDetectionRoiWidthMin LayerThickness MaxRandomizationMm MinimumBinderWeightGrams '
            'PowderFeederRpm ProductDetectOffset RollerRpm SpreadingRollerRpm X_PrintingSpeed')
        add('BJT', 'Printing', 'BoolParameter',
            'CarrierToHopperAuto FoundationHeatingUseHeater1 FoundationHeatingUseHeater2 InvertImage '
            'PrintOneWayOperation PrintRandomizePixelShift RecoatPass1CompactAndSpread RecoatPass1FeedPowder '
            'RecoatPass1UseHeater1 RecoatPass1UseHeater2 RecoatPass2CompactAndSpread RecoatPass2FeedPowder '
            'RecoatPass2UseHeater1 RecoatPass2UseHeater2 UseAutoSpitting UseHopper')
        add('BJT', 'Printing', 'StringParameter', 'DefaultSliceDirectory')
        add('BJT', 'GeneralMotion', 'DoubleParameter',
            'BuildBoxSealAgingAcceleration BuildBoxSealAgingDeceleration BuildBoxSealAgingDownStroke '
            'BuildBoxSealAgingLayerThickness BuildBoxSealAgingVelocity Z_BuildBoxSealAgingEndPosition '
            'Z_BuildBoxSealAgingStartPosition')
        add('BJT', 'GeneralMotion', 'IntParameter',
            'BuildBoxSealAgingDownPositionDwellMs BuildBoxSealAgingLayerPositionDwellMs '
            'BuildBoxSealAgingMaximumCycles BuildBoxSealAgingMaximumDurationMinutes')
        add('BJT', 'GeneralMotion', 'StringParameter', 'ErrorDisplayLanguage')
        add('GainMPC', 'Connection', 'StringParameter', 'MPCConfigFile PortMPC')
        add('MachineProfile', 'PrintingMotion', 'DoubleParameter',
            'F_FeederPass1EndPosition F_FeederPass1StartPosition F_FeederPass2EndPosition '
            'F_FeederPass2StartPosition F_Heater1Pass1EndPosition F_Heater1Pass1StartPosition '
            'F_Heater1Pass2EndPosition F_Heater1Pass2StartPosition F_Heater2Pass1EndPosition '
            'F_Heater2Pass1StartPosition F_Heater2Pass2EndPosition F_Heater2Pass2StartPosition '
            'F_HopperPosition F_PowderCheckingPosition F_RecoatingPass1EndPosition '
            'F_RecoatingPass1StartPosition F_RecoatingPass2EndPosition F_RecoatingPass2StartPosition '
            'F_RollerPass1EndPosition F_RollerPass1StartPosition F_RollerPass2EndPosition '
            'F_RollerPass2StartPosition X_CleaningPosition X_PrintEffectiveMaxPosition '
            'X_PrintEffectiveMinPosition X_PrintWindowMaxPosition X_PrintWindowMinPosition '
            'Y_CleaningEndPosition Y_CleaningStartPosition Y_CleaningVelocity Y_PrintEndPosition '
            'Y_PrintPass1Position Y_PrintPass2Position')
        add('MachineProfile', 'GeneralMotion', 'DoubleParameter',
            'F_FastSpeed F_ReadyPosition F_SoftLimitMax F_SoftLimitMin XYF_JogSpeed X_FastSpeed '
            'X_IdlePosition X_ReadyPosition X_SoftLimitMax X_SoftLimitMin Y_FastSpeed Y_IdlePosition '
            'Y_ReadyPosition Y_SoftLimitMax Y_SoftLimitMin Z_BuildBoxDownReleasePosition Z_FastSpeed '
            'Z_JogSpeed Z_LowermostPosition Z_MinClampPosition Z_SlowSpeed Z_SoftLimitMax '
            'Z_SoftLimitMin Z_UpClampPosition Z_UppermostPosition')
        add('MachineProfile', 'GeneralMotion', 'IntParameter', 'Z_ClampActionDelayMs')
        add('Meteor', 'Printing', 'IntParameter', 'Printhead1Port Printhead2Port Printhead3Port')
        add('Meteor', 'Connection', 'StringParameter', 'MeteorConfigFile')
        add('Meteor', 'Connection', 'IntParameter', 'MeteorConnectTimeoutSeconds')
        add('Scale', 'Connection', 'StringParameter', 'PortCasScale')
        add('SPR1', 'Connection', 'StringParameter', 'PortHeater1 PortHeater2')
        add('Thermometer', 'Connection', 'StringParameter', 'PortThermometer')
        add('TK4S', 'Connection', 'IntParameter', 'Tk4sAddress1 Tk4sAddress2 Tk4sAddress3 Tk4sAddress4')
        add('WebCamera', 'Connection', 'StringParameter', 'WebCameraName WebCameraResolutionIndex WebCameraUseMaximumResolution')
        for owner, entries in owners.items():
            (folder / f'{owner}.parameters.json').write_text(json.dumps(entries), encoding='utf-8')
        self.bjt = owners['BJT']
        self.config = folder / 'BJT.parameters.json'
        self.prefeed = dict(Scope='Printing', Name='PreFeedDurationMs', Type='IntParameter', Value='250')
        self.fields = {control: 'toggle:1' if kind == 'toggle' else '1'
                       for control, (_, _, kind) in field_bindings('M2').items()}

    def test_both_layouts_check_every_bound_field_and_preserve_prefeed_across_save(self):
        self.assertEqual(77, len(self.fields))
        for duration in (None, '0', '250'):
            entries = self.bjt if duration is None else self.bjt + [dict(self.prefeed, Value=duration)]
            self.config.write_text(json.dumps(entries), encoding='utf-8')
            saved = capture(self.target)
            assert_fields_match_persisted(self.fields, saved, 'M2')
            for control, value in self.fields.items():
                changed = 'toggle:0' if value == 'toggle:1' else '2'
                with self.subTest(duration=duration, control=control), self.assertRaisesRegex(SequenceFieldAuditError, control):
                    assert_fields_match_persisted(dict(self.fields, **{control: changed}), saved, 'M2')
        next(entry for entry in entries if entry['Name'] == 'IRHeatingOutputPct')['Value'] = '2'
        self.config.write_text(json.dumps(entries), encoding='utf-8')
        self.assertEqual(saved.non_ir, verify_after(saved, 2, timeout=0).non_ir)
        entries[-1]['Value'] = '251'
        self.config.write_text(json.dumps(entries), encoding='utf-8')
        with self.assertRaises(PersistenceMismatch):
            verify_after(saved, 2, timeout=0)

    def test_prefeed_does_not_admit_unknown_keys_types_or_invalid_durations(self):
        for extra in ([dict(self.prefeed, Type='DoubleParameter')], [dict(self.prefeed, Scope='GeneralMotion')],
                      [self.prefeed, dict(self.prefeed, Name='Unknown')]):
            self.config.write_text(json.dumps(self.bjt + extra), encoding='utf-8')
            with self.subTest(extra=extra), self.assertRaisesRegex(SequenceFieldAuditError, r'bjt\.parameters\.json'):
                assert_fields_match_persisted(self.fields, capture(self.target), 'M2')
        for value in (None, True, 1, '-1', '1.5', '2147483648'):
            self.config.write_text(json.dumps(self.bjt + [dict(self.prefeed, Value=value)]), encoding='utf-8')
            with self.subTest(value=value), self.assertRaisesRegex(SequenceFieldAuditError, 'PreFeedDurationMs'):
                assert_fields_match_persisted(self.fields, capture(self.target), 'M2')


class M2ControlTests(unittest.TestCase):
    def setUp(self):
        self.use_machine_fixture('M2')

    def use_machine_fixture(self, machine):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.target = MachineWindow(machine, 101, 202, 'BinderJet Controller fixture',
                                    str(self.root / 'Operator.exe'))
        self.log = self.root / 'Logs' / f'fixture_{machine}.log'
        self.log.parent.mkdir()
        self.start_job(datetime.now().replace(microsecond=0) - timedelta(minutes=10))
        layout = self.root if machine == 'S3' else self.root / 'Machines' / machine
        self.config = layout / 'Configs' / 'BJT.parameters.json'
        self.config.parent.mkdir(parents=True)
        self.fields = {}
        self.field_map = {}
        self.printing = []
        motion = []
        for index, (control, (scope, name, kind)) in enumerate(field_bindings(machine).items(), start=10):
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
        if machine == 'M2':
            self.enterContext(patch('ir_feedback.sequence_field_audit.M2_OWNER_SCHEMA',
                                    _m2_owner_schema(capture(self.target).non_ir)))

    def start_job(self, started):
        self.started = started
        folder = self.root / self.started.strftime('%Y%m%d_%H%M%S_12-layer')
        folder.mkdir()
        self.csv = folder / self.started.strftime('LayerDatasheet_%Y%m%d_%H%M%S.csv')
        with self.csv.open('w', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow(MonitoringCsvReader.REQUIRED)
        with self.log.open('a', encoding='utf-8') as stream:
            stream.write(f'{self.started:%Y-%m-%d %H%M%S}...[BJT - AUTO]: AutoPrint started!\n')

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

    def transport(self, respond):
        helpers = []
        clock = Mock(return_value=10.0)
        timing = SimpleNamespace(monotonic=clock, time=time.time)
        self.enterContext(patch('ir_feedback.windows_ui_adapter.time', timing))
        self.enterContext(patch('ir_feedback.csv_source.time', timing))
        windows = SimpleNamespace(name='nt', environ=os.environ, scandir=os.scandir)
        self.enterContext(patch('ir_feedback.windows_ui_adapter.os', windows))
        for name in ('_save_barrier', '_unretired_helper', '_unretired_directory'):
            self.enterContext(patch.object(WindowsUiAdapter, name, None))

        def launch(argv, **_):
            helper = FakeNativeProcess(argv, respond)
            helpers.append(helper)
            return helper

        def clean_fixture_files():
            transaction = WindowsUiAdapter._save_barrier
            if transaction is not None:
                transaction['directory'].cleanup()
            directory = WindowsUiAdapter._unretired_directory
            if directory is not None:
                directory.cleanup()

        self.enterContext(patch('ir_feedback.windows_ui_adapter.subprocess.Popen', side_effect=launch))
        self.addCleanup(clean_fixture_files)
        return clock, helpers

    def read_response(self, request):
        self.assertEqual((self.target.machine, self.target.image_path), (request['machine'], request['image_path']))
        response = {'success': True, 'machine': self.target.machine, 'state': 'AUTO', 'entered': True,
                    'fields': dict(self.fields), 'field_map': self.field_map,
                    'setting': self.fields['textBoxHeatingOutput'], 'handles': {'machine': 5, 'state': 6}}
        if request['operation'] == 'metadata':
            response['records'] = [{'id': name, 'hwnd': value['hwnd'], 'label': '설정' * 40}
                                   for name, value in self.field_map.items()]
        return response

    @staticmethod
    def mark_save(request):
        Path(request['edit_marker']).write_text('edit-may-have-started', encoding='utf-8')
        Path(request['save_marker']).write_text('save-may-have-started', encoding='utf-8')

    @staticmethod
    def save_response(request, **receipt_overrides):
        receipt = {key: request[key] for key in ('transaction_id', 'pid', 'hwnd', 'power')}
        receipt['completed'] = True
        receipt.update(receipt_overrides)
        Path(request['dispatch_receipt']).write_text(json.dumps(receipt), encoding='utf-8')
        return dict(success=True, save_invoked=True, setting=request['power'])

    def ready_to_apply(self, adapter, clock, stop):
        self.addCleanup(adapter.disconnect)
        self.write_layer(0, 80)
        adapter.connect(self.target, stop)
        adapter.prepare_mode('control', stop)
        adapter.read_snapshot(stop)
        self.write_layer(1, 80)
        clock.return_value += 2
        return adapter.read_snapshot(stop)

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
                self.mark_save(request)
                self.save_power(request['power'])
                response.update(self.save_response(request))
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

    def test_selected_m2_helpers_complete_past_the_old_deadlines_with_one_delivery(self):
        self.assert_selected_helpers_complete_past_old_deadlines()

    def test_selected_m1_and_s3_helpers_complete_past_the_old_deadlines_with_one_delivery(self):
        for machine in ('M1', 'S3'):
            with self.subTest(machine=machine):
                self.use_machine_fixture(machine)
                self.assert_selected_helpers_complete_past_old_deadlines()

    def assert_selected_helpers_complete_past_old_deadlines(self):
        def respond(child, timeout):
            request = child.request
            self.assertEqual((self.target.pid, self.target.hwnd), (request['pid'], request['hwnd']))
            if child.polls == 1:
                clock.return_value += 20
                raise subprocess.TimeoutExpired('owned fixture startup', timeout)
            if request['operation'] == 'prepare_control':
                self.assertGreater(child.request_file.stat().st_size, 8192)
                self.assertEqual(len(self.field_map), len(request['metadata']))
                self.assertEqual('설정' * 40, request['metadata'][0]['label'])
            if request['operation'] == 'apply':
                self.mark_save(request)
                self.save_power(request['power'])
                response = self.save_response(request)
                if self.target.machine in ('M1', 'S3'):
                    response['setting'] = '45.0000000001'
                return response
            return self.read_response(request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        admit = Mock()
        adapter.set_apply_admission_gate(admit)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        admit.assert_called_once_with()
        adapter.suspend_control('owned fixture audit')
        self.assertFalse(adapter.read_snapshot(stop).control_available)
        clock.return_value += 2
        self.assertTrue(adapter.read_snapshot(stop).control_available)
        self.assertEqual({'validate', 'enter_sequence', 'metadata', 'prepare_control',
                          'read_status', 'verify_control', 'apply', 'recover_control'},
                         {child.request['operation'] for child in helpers})
        self.assertTrue(all(child.deliveries == ['go'] and child.polls == 2 and not child.killed
                            for child in helpers))
        self.assertEqual(45, capture(self.target).power)

    def test_unscoped_discovery_and_requests_keep_elapsed_limits(self):
        def respond(child, timeout):
            clock.return_value += 20
            raise subprocess.TimeoutExpired('owned fixture waits', timeout)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter()
        requests = ({'operation': 'discover'}, {'operation': 'discover', 'expected_machine': 'M2'},
                    {'operation': 'discover', 'expected_machine': 'R1', 'expected_image_path': 'fixture'},
                    {'operation': 'read_status', 'machine': 'M1', 'pid': 1, 'hwnd': 2},
                    {'operation': 'prepare_control', 'machine': 'S3', 'pid': 1, 'image_path': 'fixture'})
        for request in requests:
            with self.subTest(request=request), self.assertRaises(UiReadTimeout) as caught:
                adapter._request(request, threading.Event())
            self.assertEqual(request['operation'], caught.exception.operation)
            self.assertFalse(caught.exception.actuation_possible)
        self.assertEqual(len(requests), len(helpers))
        self.assertTrue(all(child.killed and child.request_file is None and len(child.deliveries) == 1
                            for child in helpers))

    def test_selected_m2_lock_wait_is_cancellable_before_helper_launch(self):
        clock, helpers = self.transport(lambda child, timeout: self.read_response(child.request))
        for outcome in ('finish', 'stop', 'disconnect'):
            with self.subTest(outcome=outcome):
                adapter = WindowsUiAdapter(source_factory=self.source)
                stop = threading.Event()
                fence = Mock()
                adapter._helper_lock = fence
                ready = False

                def acquire(*, timeout):
                    nonlocal ready
                    if ready:
                        return True
                    self.assertEqual(0.05, timeout)
                    clock.return_value += 30
                    ready = True
                    if outcome == 'stop':
                        stop.set()
                    elif outcome == 'disconnect':
                        adapter.disconnect()
                    return False

                fence.acquire.side_effect = acquire
                count = len(helpers)
                if outcome == 'finish':
                    adapter.connect(self.target, stop)
                    self.assertEqual(count + 1, len(helpers))
                    fence.release.assert_called_once_with()
                else:
                    with self.assertRaises(AdapterError):
                        adapter.connect(self.target, stop)
                    self.assertEqual(count, len(helpers))
                    fence.release.assert_not_called()
                adapter.disconnect()

    def test_selected_m2_discards_stopped_or_disconnected_validate_results(self):
        def respond(child, timeout):
            if reason == 'stop':
                stop.set()
            else:
                adapter.disconnect()
            if not completed:
                raise subprocess.TimeoutExpired('owned fixture still running', timeout)
            return self.read_response(child.request)

        _, helpers = self.transport(respond)
        for reason, completed in (('stop', False), ('stop', True), ('disconnect', False), ('disconnect', True)):
            with self.subTest(reason=reason, completed=completed):
                stop = threading.Event()
                adapter = WindowsUiAdapter(source_factory=self.source)
                count = len(helpers)
                with self.assertRaises(AdapterError):
                    adapter.connect(self.target, stop)
                self.assertIsNone(adapter._target)
                self.assertEqual([['go']], [child.deliveries for child in helpers[count:]])
                self.assertEqual(not completed or reason == 'disconnect', helpers[-1].killed)

    def test_reconnect_passes_stop_to_exact_discovery_for_all_supported_machines(self):
        for machine in ('M2', 'M1', 'S3'):
            with self.subTest(machine=machine):
                if machine != 'M2':
                    self.use_machine_fixture(machine)
                self.assert_stop_cancels_scoped_discovery()

    def assert_stop_cancels_scoped_discovery(self):
        stop = threading.Event()

        def respond(child, timeout):
            request = child.request
            if request['operation'] == 'discover':
                self.assertEqual((self.target.machine, self.target.image_path),
                                 (request['expected_machine'], request['expected_image_path']))
                clock.return_value += 20
                if child.polls == 2:
                    stop.set()
                raise subprocess.TimeoutExpired('owned fixture searching', timeout)
            return self.read_response(request)

        clock, helpers = self.transport(respond)
        adapter = ResilientUiAdapter(source_factory=self.source, clock=clock)
        self.addCleanup(adapter.disconnect)
        adapter.connect(self.target, stop)
        adapter.drop_transport()
        with self.assertRaises(AdapterError):
            adapter.read_snapshot(stop)
        self.assertEqual(['validate', 'discover'], [child.request['operation'] for child in helpers])
        self.assertEqual(2, helpers[-1].polls)
        self.assertEqual(['go'], helpers[-1].deliveries)
        self.assertTrue(helpers[-1].killed)

    def test_running_m2_save_hands_off_once_and_observes_until_settled(self):
        self.assert_running_save_is_reconciled_once()

    def test_running_m1_and_s3_save_hands_off_once_and_observes_until_settled(self):
        for machine in ('M1', 'S3'):
            with self.subTest(machine=machine):
                self.use_machine_fixture(machine)
                self.assert_running_save_is_reconciled_once()

    def assert_running_save_is_reconciled_once(self):
        def respond(child, timeout):
            request = child.request
            if request['operation'] == 'apply':
                self.mark_save(request)
                raise subprocess.TimeoutExpired('owned Save', timeout)
            return self.read_response(request)

        clock, helpers = self.transport(respond)
        adapter = ResilientUiAdapter(source_factory=self.source, clock=clock)
        stop = threading.Event()
        baseline = self.ready_to_apply(adapter, clock, stop)
        self.assertFalse(baseline.control_available)
        self.write_layer(2, 80)
        clock.return_value += 2
        ready = adapter.read_snapshot(stop)
        self.assertTrue(ready.control_available, ready)
        started = clock()
        with self.assertRaises(SaveConfirmationPending):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        child = helpers[-1]
        transaction = adapter._raw._pending_save
        self.assertLess(clock() - started, 5)
        self.assertIs(child, transaction['helper'])
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.assertEqual(['go'], child.deliveries)
        self.assertEqual(1, child.polls)
        self.assertFalse(child.killed)
        response = self.save_response(child.request)

        self.write_layer(3, 81)
        clock.return_value += 20
        pending = adapter.read_snapshot(stop)
        self.assertEqual((3, 81, 50), (pending.layer_index, pending.t_recoating_c, pending.heater1_setting_percent))
        self.assertFalse(pending.control_available)
        self.assertFalse(transaction['completed'])
        self.assertIs(child, helpers[-1])

        child.complete(response, drain_polls=1)
        self.write_layer(4, 82)
        clock.return_value += 20
        draining = adapter.read_snapshot(stop)
        self.assertEqual((4, 82), (draining.layer_index, draining.t_recoating_c))
        self.assertFalse(draining.control_available)
        self.assertFalse(transaction['completed'])

        self.write_layer(5, 83)
        clock.return_value += 20
        waiting = adapter.read_snapshot(stop)
        self.assertEqual((5, 83, 50), (waiting.layer_index, waiting.t_recoating_c, waiting.heater1_setting_percent))
        self.assertFalse(waiting.control_available)
        self.assertTrue(transaction['completed'])
        self.assertIs(child, helpers[-1])

        self.write_layer(6, 84)
        clock.return_value += 20
        with patch('ir_feedback.windows_ui_adapter.sequence_persistence.capture',
                   side_effect=PersistenceUnavailable('owned fixture config locked')):
            locked = adapter.read_snapshot(stop)
        self.assertEqual((6, 84), (locked.layer_index, locked.t_recoating_c))
        self.assertFalse(locked.control_available)
        self.assertIs(child, helpers[-1])

        self.save_power(child.request['power'])
        self.write_layer(7, 85)
        clock.return_value += 2
        self.assertFalse(adapter.read_snapshot(stop).control_available)
        missing = self.config.with_name('fixture-save-persistence-delayed.json')
        self.config.rename(missing)
        clock.return_value += 2
        self.assertFalse(adapter.read_snapshot(stop).control_available)
        missing.rename(self.config)
        clock.return_value += 2
        self.assertFalse(adapter.read_snapshot(stop).control_available)
        clock.return_value += 2
        resumed = adapter.read_snapshot(stop)
        self.assertTrue(resumed.control_available, resumed)
        self.assertEqual((7, 85, 45), (resumed.layer_index, resumed.t_recoating_c, resumed.heater1_setting_percent))
        self.assertEqual((transaction['nonce'], ready.run_key, ready.layer_index), resumed.save_reconciliation)
        self.assertIsNone(WindowsUiAdapter._save_barrier)
        with self.assertRaises(ControlSuspended):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        self.assertEqual(1, sum(process.request['operation'] == 'apply' for process in helpers))
        self.assertEqual(3, sum(process.request['operation'] == 'recover_control' for process in helpers))

    def test_completed_m2_save_with_late_persistence_latches_confirmed_non_ir_drift(self):
        def respond(child, _timeout):
            if child.request['operation'] == 'apply':
                self.mark_save(child.request)
                return self.save_response(child.request)
            return self.read_response(child.request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        with patch('ir_feedback.windows_ui_adapter.sequence_persistence.verify_after') as legacy_verify:
            with self.assertRaises(SaveConfirmationPending):
                adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        legacy_verify.assert_not_called()
        transaction = adapter._pending_save
        self.assertIsNone(transaction['helper'])
        self.assertFalse(transaction['completed'])
        clock.return_value += 20
        self.assertFalse(adapter.read_snapshot(stop).control_available)
        self.scale.write_text(json.dumps([dict(self.scale_entry, Value='2')]), encoding='utf-8')
        clock.return_value += 20
        with self.assertRaises(AmbiguousWriteError):
            adapter.read_snapshot(stop)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        self.assertIsNotNone(adapter._control_fault)
        self.assertEqual(1, sum(process.request['operation'] == 'apply' for process in helpers))

    def test_m2_save_with_a_third_persisted_power_is_ambiguous_immediately(self):
        def respond(child, _timeout):
            if child.request['operation'] == 'apply':
                self.mark_save(child.request)
                self.save_power('47')
                return self.save_response(child.request)
            return self.read_response(child.request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        with self.assertRaises(AmbiguousWriteError):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        self.assertIsNone(adapter._pending_save)
        self.assertIsNotNone(adapter._control_fault)
        self.assertEqual(1, sum(process.request['operation'] == 'apply' for process in helpers))

    def test_m2_immediate_save_requires_its_own_typed_receipt(self):
        self.assert_immediate_save_requires_typed_receipt()

    def test_m1_and_s3_immediate_save_require_their_own_typed_receipt(self):
        for machine in ('M1', 'S3'):
            with self.subTest(machine=machine):
                self.use_machine_fixture(machine)
                self.assert_immediate_save_requires_typed_receipt()

    def assert_immediate_save_requires_typed_receipt(self):
        def respond(child, _timeout):
            if child.request['operation'] == 'apply':
                self.mark_save(child.request)
                self.save_power(child.request['power'])
                return self.save_response(child.request, completed=1)
            return self.read_response(child.request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        with self.assertRaises(AmbiguousWriteError):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        self.assertIsNone(adapter._pending_save)
        self.assertEqual(1, sum(process.request['operation'] == 'apply' for process in helpers))

    def test_m2_stop_at_admission_sends_no_token(self):
        clock, helpers = self.transport(lambda child, timeout: self.read_response(child.request))
        adapter = WindowsUiAdapter(source_factory=self.source)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        adapter.set_apply_admission_gate(stop.set)
        with self.assertRaises(AdapterError):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        self.assertEqual([], helpers[-1].deliveries)
        self.assertTrue(helpers[-1].killed)
        self.assertIsNone(adapter._pending_save)
        self.assertEqual(50, capture(self.target).power)

    def test_m2_stop_with_save_marker_kills_the_owned_helper_and_latches_ambiguity(self):
        stop = threading.Event()

        def respond(child, timeout):
            if child.request['operation'] == 'apply':
                self.mark_save(child.request)
                stop.set()
                raise subprocess.TimeoutExpired('owned fixture Save after stop', timeout)
            return self.read_response(child.request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        ready = self.ready_to_apply(adapter, clock, stop)
        with self.assertRaises(AmbiguousWriteError):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        self.assertTrue(helpers[-1].killed)
        self.assertEqual(['go'], helpers[-1].deliveries)
        self.assertIsNone(adapter._pending_save)
        self.assertIsNotNone(adapter._control_fault)

    def test_disconnecting_a_retained_m2_save_does_not_release_its_barrier(self):
        def respond(child, timeout):
            if child.request['operation'] == 'apply':
                self.mark_save(child.request)
                raise subprocess.TimeoutExpired('owned fixture Save', timeout)
            return self.read_response(child.request)

        clock, helpers = self.transport(respond)
        adapter = WindowsUiAdapter(source_factory=self.source)
        stop = threading.Event()
        ready = self.ready_to_apply(adapter, clock, stop)
        with self.assertRaises(SaveConfirmationPending):
            adapter.apply_ir_power(1, 45, ready.observation_key, stop)
        transaction = adapter._pending_save
        adapter.disconnect()
        self.assertTrue(helpers[-1].killed)
        self.assertIs(transaction, WindowsUiAdapter._save_barrier)
        replacement = WindowsUiAdapter(source_factory=self.source)
        count = len(helpers)
        with self.assertRaises(AmbiguousWriteError):
            replacement.connect(self.target, stop)
        self.assertEqual(count, len(helpers))

    def test_m2_read_transport_and_identity_failures_retire_the_connection(self):
        self.write_layer(0, 80)
        for failure in (OSError('owned read transport lost'),
                        {'success': False, 'error_kind': 'identity', 'error': 'owned identity lost'}):
            with self.subTest(failure=failure):
                def helper(request, _stop):
                    if request['operation'] == 'validate':
                        return {'success': True, 'machine': 'M2'}
                    self.assertEqual('read_status', request['operation'])
                    if isinstance(failure, OSError):
                        raise failure
                    return failure

                def new_raw(*, source_factory):
                    return WindowsUiAdapter(runner=helper, source_factory=source_factory)

                adapter = ResilientUiAdapter(raw_factory=new_raw, source_factory=self.source, clock=lambda: 10)
                self.addCleanup(adapter.disconnect)
                stop = threading.Event()
                adapter.connect(self.target, stop)
                adapter.prepare_mode('preview', stop)
                snapshot = adapter.read_snapshot(stop)
                self.assertIsNone(adapter._raw)
                self.assertTrue(adapter.recovery_state.startswith('waiting:'))
                self.assertEqual('unknown', snapshot.machine_state)
                self.assertFalse(snapshot.control_available)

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
