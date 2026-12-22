"""Input persistence, including real close/reopen coverage for all tools."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suite_input_schema import INPUT_SCHEMAS
from suite_state import SettingsConflict, SettingsStore, capture_inputs, restore_inputs, settings_path


class StateStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='bjt-input-state-')
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'profile' / 'settings.json'

    def test_per_user_location_never_uses_exe_folder(self):
        name = 'LOCALAPPDATA' if os.name == 'nt' else 'XDG_CONFIG_HOME'
        with mock.patch.dict(os.environ, {name: self.directory.name}):
            self.assertEqual(settings_path(), Path(self.directory.name) / 'BJT_Tools' / 'settings.json')

    def test_unicode_and_unopened_tool_states_survive(self):
        first = SettingsStore(self.path)
        first.set_tool('chitu_checker', {'variables': {'gap_var': '1.25'},
                                         'inputs': {'paths': ['C:/작업/카메라.chitubox']}})
        first.set_tool('bjt', {'variables': {'workers_var': '6'}})
        first.save()
        second = SettingsStore(self.path)
        second.set_tool('bjt', {'variables': {'workers_var': '8'}})
        second.save()
        third = SettingsStore(self.path)
        self.assertEqual(third.tool_state('chitu_checker'), first.tool_state('chitu_checker'))
        self.assertEqual(third.tool_state('bjt')['variables']['workers_var'], '8')

    def test_failed_atomic_replace_leaves_previous_file_and_removes_temp(self):
        store = SettingsStore(self.path)
        store.set_tool('overlay', {'variables': {'threshold_var': '127'}})
        store.save()
        before = self.path.read_bytes()
        store.set_tool('overlay', {'variables': {'threshold_var': '128'}})
        with mock.patch('suite_settings_store.os.replace', side_effect=PermissionError('read-only')):
            with self.assertRaises(PermissionError):
                store.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(list(self.path.parent.glob('.settings-*.tmp')))

    def test_corrupt_file_defaults_and_preserves_recovery_copy(self):
        self.path.parent.mkdir()
        bad = b'{broken\xff'
        self.path.write_bytes(bad)
        store = SettingsStore(self.path)
        self.assertTrue(store.load_error)
        self.assertEqual(store.tool_state('bjt'), {})
        store.save()
        backups = list(self.path.parent.glob('settings.json.corrupt-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), bad)
        self.assertEqual(json.loads(self.path.read_text())['tools'], {})

    def test_unknown_schema_and_non_object_tools_do_not_break_start(self):
        self.path.parent.mkdir()
        for data in ({'schema_version': 999, 'tools': {}},
                     {'schema_version': 1, 'tools': []}, []):
            with self.subTest(data=data):
                self.path.write_text(json.dumps(data))
                self.assertTrue(SettingsStore(self.path).load_error)

    def test_memory_only_test_store_does_not_write(self):
        store = SettingsStore(None)
        store.set_tool('sequence_z', {'variables': {'initial_z_var': '360'}})
        with mock.patch('suite_settings_store.tempfile.NamedTemporaryFile', side_effect=AssertionError('write')):
            store.save()
        self.assertEqual(store.tool_state('sequence_z')['variables']['initial_z_var'], '360')

    def test_partial_save_keeps_other_fields_and_detects_a_later_edit_from_a_stale_view(self):
        initial = SettingsStore(self.path)
        initial.set_tool('inspection', {'variables': {'dpi_x_var': '300', 'dpi_y_var': '300'},
                                       'future': {'setting': True}})
        initial.save()
        first, stale = SettingsStore(self.path), SettingsStore(self.path)
        first.tool_state('inspection')['variables']['dpi_x_var'] = '400'
        first.save()

        stale.track_tool('inspection', {'schema_version': 1, 'variables': {'dpi_x_var': '300', 'dpi_y_var': '300'}})
        stale.set_tool('inspection', {'schema_version': 1, 'variables': {'dpi_x_var': '300', 'dpi_y_var': '500'}})
        stale.save()
        state = SettingsStore(self.path).tool_state('inspection')
        self.assertEqual(state['variables'], {'dpi_x_var': '400', 'dpi_y_var': '500'})
        self.assertEqual(state['future'], {'setting': True})

        stale.set_tool('inspection', {'schema_version': 1, 'variables': {'dpi_x_var': '600', 'dpi_y_var': '500'}})
        with self.assertRaises(SettingsConflict) as error:
            stale.save()
        self.assertEqual(error.exception.fields, (('tools', 'inspection', 'variables', 'dpi_x_var'),))
        self.assertEqual(SettingsStore(self.path).tool_state('inspection'), state)

    def test_missing_key_conflicts_with_an_explicit_null(self):
        first, second = SettingsStore(self.path), SettingsStore(self.path)
        first.data['future'] = None
        first.save()
        second.data['future'] = 'later'
        second.data['independent'] = 2
        with self.assertRaises(SettingsConflict):
            second.save()
        saved = SettingsStore(self.path).data
        self.assertIn('future', saved)
        self.assertIsNone(saved['future'])
        self.assertEqual(saved['independent'], 2)

    def test_preview_import_reads_legacy_once_and_keeps_unregistered_values(self):
        legacy = self.path.with_name('legacy-settings.json')
        seed = SettingsStore(legacy)
        seed.set_tool('future_tool', {'file_format': 'unknown'})
        seed.data['future'] = {'values': []}
        seed.save()
        first = SettingsStore(self.path, legacy_path=legacy)
        second = SettingsStore(self.path, legacy_path=legacy)
        seed.data['future']['values'] = [1]
        seed.save()
        legacy_bytes = legacy.read_bytes()

        first.track_tool('overlay', {'variables': {'threshold_var': '1'}, 'schema_version': 1})
        first.set_tool('overlay', {'variables': {'threshold_var': '2'}, 'schema_version': 1})
        first.save()
        second.set_tool('inspection', {'variables': {'dpi_y_var': '700'}})
        second.save()
        current = SettingsStore(self.path, legacy_path=legacy)
        self.assertEqual(current.tool_state('future_tool'), {'file_format': 'unknown'})
        self.assertEqual(current.data['future'], {'values': []})
        self.assertEqual(current.tool_state('overlay')['variables']['threshold_var'], '2')
        self.assertEqual(current.tool_state('inspection')['variables']['dpi_y_var'], '700')
        self.assertEqual(legacy.read_bytes(), legacy_bytes)

    def test_normalized_studio_view_keeps_hidden_values_and_default_favorites(self):
        store = SettingsStore(self.path)
        store.data['studio'] = {'profiles': {'future': {'unknown': True}},
                                'recents': [{'key': 'future_tool', 'role': 'source', 'path': 'new'}]}
        store.save()
        windows = [SettingsStore(self.path), SettingsStore(self.path)]
        for window in windows:
            studio = window.data['studio']
            studio.update(favorites=['bjt', 'nesting', 'vld4'], profiles={}, recents=[])
            window.mark_studio_view()
        windows[0].data['studio']['favorites'].remove('bjt')
        windows[0].save()
        windows[1].data['studio']['favorites'].remove('nesting')
        windows[1].data['studio']['recents'].append({'key': 'vld4', 'role': 'source', 'path': 'old'})
        windows[1].save()
        saved = SettingsStore(self.path).data['studio']
        self.assertEqual(saved['favorites'], ['vld4'])
        self.assertEqual(saved['profiles'], {'future': {'unknown': True}})
        self.assertEqual([row['key'] for row in saved['recents']], ['vld4', 'future_tool'])

    def test_inconsistent_favorite_reorders_report_a_conflict(self):
        store = SettingsStore(self.path)
        store.data['studio'] = {'favorites': ['bjt', 'nesting', 'vld4']}
        store.save()
        first, second = SettingsStore(self.path), SettingsStore(self.path)
        first.data['studio']['favorites'][:] = ['nesting', 'bjt', 'vld4']
        second.data['studio']['favorites'][:] = ['bjt', 'vld4', 'nesting', 'overlay']
        first.save()
        with self.assertRaises(SettingsConflict) as error:
            second.save()
        self.assertEqual(error.exception.fields, (('studio', 'favorites'),))
        self.assertEqual(SettingsStore(self.path).data['studio']['favorites'], ['nesting', 'bjt', 'vld4', 'overlay'])

    def test_favorite_insertion_retains_its_position_on_first_save(self):
        store = SettingsStore(self.path)
        store.data['studio'] = {'favorites': ['bjt', 'vld4']}
        store.save()
        store.data['studio']['favorites'].insert(1, 'nesting')
        store.save()
        self.assertEqual(SettingsStore(self.path).data['studio']['favorites'], ['bjt', 'nesting', 'vld4'])

    def test_unsupported_tool_schema_is_preserved_and_user_edits_reported(self):
        store = SettingsStore(self.path)
        future = {'schema_version': 999, 'new_input_fields': {'test': True}}
        store.set_tool('thermal', future)
        store.save()
        reopened = SettingsStore(self.path)
        reopened.track_tool('thermal', {'schema_version': 1, 'variables': {'nx': '5'}})
        reopened.set_tool('thermal', {'schema_version': 1, 'variables': {'nx': '5'}})
        with self.assertRaises(ValueError):
            reopened.set_tool('thermal', {'schema_version': 1, 'variables': {'nx': '6'}})
        reopened.save()
        self.assertEqual(SettingsStore(self.path).tool_state('thermal'), future)

    def test_independent_processes_merge_tools_favorites_and_recents_under_the_same_lock(self):
        seed = SettingsStore(self.path)
        seed.data['studio'] = {'favorites': ['bjt'], 'recents': []}
        seed.save()
        start = self.path.parent / 'start'
        code = '''
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path.cwd()))
from suite_state import SettingsConflict, SettingsStore

path, key, value, ready, start = sys.argv[1:]
store = SettingsStore(path)
store.set_tool(key, {'inputs': {'test': value}})
store.set_tool('overlay', {'variables': {'threshold_var': value}})
store.data['studio']['favorites'].append(key)
store.data['studio']['recents'].insert(0, {'key': key, 'role': 'source', 'path': key})
Path(ready).touch()
deadline = time.monotonic() + 10
while not Path(start).exists():
    if time.monotonic() > deadline:
        raise TimeoutError('parent did not start both writers')
    time.sleep(.01)
try:
    store.save()
    print('[]')
except SettingsConflict as exc:
    print(json.dumps(exc.fields))
'''
        processes = []
        ready_files = []
        try:
            for key, value in (('inspection', '120'), ('recoater', '130')):
                ready = self.path.parent / (key + '.ready')
                ready_files.append(ready)
                command = [sys.executable, '-B', '-X', 'utf8', '-c', code,
                           str(self.path), key, value, str(ready), str(start)]
                processes.append(subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                                  stderr=subprocess.PIPE, text=True, encoding='utf-8'))
            deadline = time.monotonic() + 8
            while not all(marker.exists() for marker in ready_files):
                if time.monotonic() >= deadline or any(process.poll() is not None for process in processes):
                    self.fail('settings subprocesses did not load the same initial snapshot')
                time.sleep(.02)
            start.touch()
            observed = []
            for process in processes:
                out, err = process.communicate(timeout=8)
                self.assertEqual(process.returncode, 0, err)
                observed.append(json.loads(out))
            self.assertCountEqual(observed, [[], [['tools', 'overlay', 'variables', 'threshold_var']]])
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=5)
        saved = SettingsStore(self.path)
        self.assertEqual(saved.tool_state('inspection')['inputs']['test'], '120')
        self.assertEqual(saved.tool_state('recoater')['inputs']['test'], '130')
        self.assertCountEqual(saved.data['studio']['favorites'], ['bjt', 'inspection', 'recoater'])
        self.assertCountEqual([row['key'] for row in saved.data['studio']['recents']], ['inspection', 'recoater'])

    def test_process_exit_releases_a_busy_settings_lock(self):
        seed = SettingsStore(self.path)
        seed.save()
        ready = self.path.with_name('locked')
        code = '''
import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path.cwd()))
from suite_settings_store import _lock_settings

with _lock_settings(Path(sys.argv[1])):
    Path(sys.argv[2]).touch()
    time.sleep(10)
'''
        command = [sys.executable, '-B', '-X', 'utf8', '-c', code, str(self.path), str(ready)]
        process = subprocess.Popen(command, cwd=ROOT)
        try:
            deadline = time.monotonic() + 8
            while not ready.exists():
                if time.monotonic() >= deadline or process.poll() is not None:
                    self.fail('settings subprocess did not acquire the lock')
                time.sleep(.02)
            seed.data['changed'] = True
            with self.assertRaises(TimeoutError):
                seed.save()
            self.assertNotIn('changed', SettingsStore(self.path).data)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        seed.save()
        self.assertTrue(SettingsStore(self.path).data['changed'])

    def test_existing_legacy_inputs_migrate_once_per_tool_without_legacy_writes(self):
        from suite_ui import SuiteApp
        for key in ('bjt', 'arrange', 'thermal'):
            with self.subTest(tool=key):
                legacy_reads, legacy_writes = [], []

                class Controller:
                    def _load_settings(self):
                        legacy_reads.append(key)
                        self.loaded_input = 'previous user value'
                        return {'canvas_width': 1234} if key == 'arrange' else True

                    def _load_saved_settings(self, silent=True):
                        return self._legacy_thermal(silent)

                    def _legacy_thermal(self, silent):
                        legacy_reads.append(key)
                        self.loaded_input = 'previous user value'
                        return True

                    def _save_settings(self, silent=True):
                        legacy_writes.append(key)

                module = SimpleNamespace(Controller=Controller)
                app = SuiteApp.__new__(SuiteApp)
                app.specs = {key: {'controller': 'Controller'}}
                app.settings_store = SettingsStore(self.path)
                # A different lazy tool may already have saved the suite file.
                app.settings_store.set_tool('unopened_other_tool', {'variables': {'x': '1'}})
                app.settings_store.save()
                app.test_mode = False
                app._configure_tool_persistence(key, module)
                instance = Controller()
                load_name = '_load_saved_settings' if key == 'thermal' else '_load_settings'
                getattr(instance, load_name)()
                self.assertEqual(instance.loaded_input, 'previous user value')
                self.assertEqual(legacy_reads, [key])
                instance._save_settings()
                self.assertEqual(legacy_writes, [])

                # Established central values have precedence, even if legacy
                # files still exist. Test mode never reads a real home profile.
                app.settings_store.set_tool(key, {'variables': {}})
                getattr(Controller(), load_name)()
                self.assertEqual(legacy_reads, [key])
                app.settings_store.data['tools'].pop(key)
                app.test_mode = True
                getattr(Controller(), load_name)()
                self.assertEqual(legacy_reads, [key])


class InputSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tcl = tk.Tcl()

    def test_every_tool_has_a_settings_schema(self):
        from suite_loader import tool_specs
        self.assertEqual(set(tool_specs()), set(INPUT_SCHEMAS))

    def test_raw_invalid_text_does_not_call_get_or_persist_progress(self):
        controller = SimpleNamespace(initial_z_var=tk.StringVar(self.tcl, value='-.'),
                                     nested={'dpi': tk.StringVar(self.tcl, value='')},
                                     status_var=tk.StringVar(self.tcl, value='RUNNING'),
                                     progress_var=tk.DoubleVar(self.tcl, value=70))
        snapshot = capture_inputs('sequence_z', controller)
        self.assertEqual(snapshot['variables'], {'initial_z_var': '-.', 'nested.dpi': ''})
        controller.initial_z_var.set('123')
        restore_inputs('sequence_z', controller, snapshot)
        self.assertEqual(controller.initial_z_var.get(), '-.')
        self.assertEqual(controller.progress_var.get(), 70)

    def test_invalid_numeric_tcl_value_is_saved_but_safe_default_restored(self):
        controller = SimpleNamespace(canvas_width_var=tk.IntVar(self.tcl, value=2000))
        controller.canvas_width_var.set('unfinished')
        snapshot = capture_inputs('other', controller)
        self.assertEqual(snapshot['variables']['canvas_width_var'], 'unfinished')
        controller.canvas_width_var.set(2000)
        warnings = restore_inputs('other', controller, snapshot)
        self.assertEqual(controller.canvas_width_var.get(), 2000)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(capture_inputs('other', controller)['variables']['canvas_width_var'], 'unfinished')
        controller.canvas_width_var.set(1234)
        self.assertEqual(capture_inputs('other', controller)['variables']['canvas_width_var'], '1234')

    def test_mode_preset_traces_cannot_overwrite_custom_fields(self):
        controller = SimpleNamespace(mode_var=tk.StringVar(self.tcl, value='싱글'),
                                     width_var=tk.StringVar(self.tcl, value='100'),
                                     dpi_x_var=tk.StringVar(self.tcl, value='400'))
        seen = []
        controller.mode_var.trace_add('write', lambda *args: (
            seen.append('preset'), controller.width_var.set('200')))
        snapshot = {'variables': {'width_var': '333', 'dpi_x_var': '501', 'mode_var': '멀티'}}
        restore_inputs('other', controller, snapshot)
        self.assertEqual(controller.width_var.get(), '333')
        self.assertEqual(controller.dpi_x_var.get(), '501')
        self.assertEqual(seen, [])
        controller.mode_var.set('싱글')
        self.assertEqual(seen, ['preset'])

    def test_chitu_display_fields_are_excluded_and_paths_are_restored(self):
        controller = SimpleNamespace(input_paths=['a.stl', 'b.stl'],
                                     input_var=tk.StringVar(self.tcl, value='summary'),
                                     gap_var=tk.StringVar(self.tcl, value='2.0'),
                                     drop_hint_var=tk.StringVar(self.tcl, value='DnD'),
                                     _refresh_actions=lambda: None)
        controller.set_inputs = lambda paths: setattr(controller, 'input_paths', paths)
        snapshot = capture_inputs('chitu_checker', controller)
        self.assertEqual(snapshot['variables'], {'gap_var': '2.0'})
        controller.input_paths = []
        restore_inputs('chitu_checker', controller, snapshot)
        self.assertEqual(controller.input_paths, ['a.stl', 'b.stl'])


GUI_AVAILABLE = os.name == 'nt' or bool(os.environ.get('DISPLAY'))


@unittest.skipUnless(GUI_AVAILABLE, 'real Tk display required for all-tool roundtrip')
class AllToolCloseReopenTests(unittest.TestCase):
    def _close_suite(self, root, app):
        app.request_close(confirm=False)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if not root.winfo_exists():
                    return
                root.update()
            except tk.TclError:
                return
            time.sleep(.01)
        self.fail('Suite did not finish asynchronous IR archive/worker shutdown')

    @unittest.skipUnless(os.environ.get('BJT_LEGACY_SETTINGS_FIXTURE'), 'optional local 1.15 profile')
    def test_local_115_profile_restores_after_thermal_widget_tree_changes(self):
        from tkinter import ttk
        from suite_ui import SuiteApp, create_root

        reference = Path(os.environ['BJT_LEGACY_SETTINGS_FIXTURE'])
        original = reference.read_bytes()
        previous = json.loads(original.decode('utf-8-sig'))
        with tempfile.TemporaryDirectory(prefix='bjt-state-legacy-') as directory:
            path = Path(directory) / 'settings.json'
            shutil.copyfile(reference, path)
            root = create_root()
            root.withdraw()
            try:
                app = SuiteApp(root, test_mode=True, settings_path=path)
                thermal = app.loader.load('thermal')
                original_build = thermal.ThermalGUI._build_gui

                def shifted_widget_tree(controller):
                    ttk.Panedwindow(controller)
                    original_build(controller)

                with mock.patch.object(thermal.ThermalGUI, '_build_gui', shifted_widget_tree):
                    heat = app.mount_tool('thermal', thermal)
                arrangement = app.mount_tool('arrange', app.loader.load('arrange'))
                self.assertNotEqual(heat.main_pane.winfo_name(), '!panedwindow')
                self.assertFalse(app.settings_warnings)
                restored_heat = capture_inputs('thermal', heat)
                self.assertTrue(restored_heat['inputs'] == previous['tools']['thermal']['inputs'],
                                'oven profile or thermocouple inputs changed')
                legacy_panel = '!panedwindow/!frame/!canvas/!frame/'
                for key, widget in {
                    'box_material': '!labelframe2/!canonicalcombobox',
                    'silicon_carbide_type': '!labelframe3/!canonicalcombobox',
                    'conductivity_mode': '!labelframe3/!canonicalcombobox2',
                    'oxygen_tortuosity_mode': '!labelframe5/!canonicalcombobox',
                }.items():
                    expected = previous['tools']['thermal']['entries'][legacy_panel + widget]
                    self.assertTrue(restored_heat['entries'][key] == expected, f'{key} was not restored')
                restored_arrange = capture_inputs('arrange', arrangement)
                self.assertTrue(restored_arrange['inputs'] == previous['tools']['arrange']['inputs'],
                                'arrangement sources or placements changed')
                self._close_suite(root, app)
                self.assertFalse(app.close_errors)
                saved = SettingsStore(path).tool_state('thermal')
                self.assertEqual(saved['schema_version'], INPUT_SCHEMAS['thermal'].version)
                self.assertTrue(saved['entries'] == restored_heat['entries'], 'canonical entries were not saved')
                self.assertTrue(reference.read_bytes() == original, 'legacy profile was modified')
            finally:
                try:
                    root.destroy()
                except tk.TclError:
                    pass

    def test_save_failure_is_recorded_and_does_not_prevent_orderly_close(self):
        from suite_ui import SuiteApp, create_root
        root = create_root()
        root.withdraw()
        app = SuiteApp(root, test_mode=True)
        try:
            with (mock.patch.object(app.settings_store, 'save', side_effect=PermissionError('read-only')),
                  mock.patch.object(app, '_write_error')):
                app.request_close(confirm=False)
            self.assertEqual(app.close_errors, ['read-only'])
            self.assertTrue(app._settings_closed_saved)
        finally:
            try:
                root.destroy()
            except tk.TclError:
                pass

    def test_all_controllers_close_and_reopen_with_input_collections(self):
        from suite_ui import SuiteApp, create_root
        from PIL import Image
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='bjt-state-gui-') as directory:
            base = Path(directory)
            path = base / 'profile' / 'settings.json'
            image = base / '한글 입력 001.png'
            Image.new('L', (4, 5), 127).save(image)
            roots = []
            callback_errors = []
            try:
                def open_suite(*, reverse=False):
                    root = create_root()
                    root.withdraw()
                    roots.append(root)
                    app = SuiteApp(root, test_mode=True, settings_path=path)
                    root.report_callback_exception = lambda kind, error, trace: callback_errors.append(str(error))
                    for key in reversed(app.specs) if reverse else app.specs:
                        app.mount_tool(key, app.loader.load(key))
                    root.update_idletasks()
                    return root, app

                root, first = open_suite()
                self.assertEqual(len(first.controllers), 16)
                c = first.controllers
                c['inspection'].source_var.set(str(base/'한글 테스트'))
                c['inspection'].dpi_y_var.set('800')
                c['inspection'].checks['compare'].set(True)
                c['sem'].restore_input_state(dict(balance=True, names=['A', 'B', 'C']))
                c['bjt'].input_var.set(str(base / '새 모델.stl'))
                c['bjt'].output_var.set(str(base / '별도 출력.stl'))
                c['bjt'].dpi_x_var.set('501')
                arrange = c['arrange']
                module = first.loader.modules['arrange']
                arrange.canvas_width_var.set(1234)
                arrange.sources = {'s1': module.SourceSet('s1', base, [image])}
                arrange.source_by_folder = {str(base): 's1'}
                arrange.placements = {'p1': module.Placement('p1', 's1', '첫 입력', 12, 34, False, 29)}
                arrange.placement_order = ['p1']
                arrange.selected_id = 'p1'
                arrange.output_folder_manual = True
                arrange.output_folder_var.set(str(base / '배치 출력'))
                c['overlay'].folders = [base]
                c['overlay'].threshold_var.set('127')
                c['exchanger'].a_folder_var.set(str(base / 'A'))
                c['exchanger'].b_folder_var.set(str(base / 'B'))
                c['exchanger'].a_start_var.set('22')
                c['alignment'].source = [str(image)]
                c['alignment'].vars['dpi'].set('501')
                c['alignment'].scan_mode.set('full')
                thermal = c['thermal']
                thermal.nx.set('6')
                # These are unbound translated Comboboxes, rather than Tk
                # variables. Their persisted value must remain canonical.
                for widget_name in ('box_mat', 'sic_type', 'k_mode', 'o2_tau_mode'):
                    widget = getattr(thermal, widget_name)
                    values = getattr(widget, '_canonical_values', ())
                    alternative = next((value for value in values if value != widget.get()), None)
                    if alternative is not None:
                        widget.set(alternative)
                if hasattr(thermal, 'language_var'):
                    thermal.language_var.set('en')
                thermal.profile_tree.delete(*thermal.profile_tree.get_children())
                for values in (('0', '23.5'), ('10.25', '600'), ('30', '25')):
                    thermal.profile_tree.insert('', 'end', values=values)
                thermal.tc_path = str(base / '측정.csv')
                thermal.tc_time_min = np.array([0., 1., 2.])
                thermal.tc_center_c = np.array([22., 25., 30.])
                c['compare'].left.set_paths([str(image)])
                c['compare'].right.set_paths([str(image)])
                c['compare'].verify_identical.set(True)
                c['number_tools'].source_var.set(str(base / '이미지001.tif'))
                c['number_tools'].dup_min_var.set('2')
                c['sequence_z'].initial_z_var.set('360.5')
                c['sequence_z'].end_var.set('200')
                c['chitu_checker'].set_inputs([str(base / '카메라.chitubox')])
                c['chitu_checker'].gap_var.set('1.5')
                c['chitu_checker'].show_all_var.set(True)
                c['ir_feedback'].target_temperature.set('71.25')
                c['ir_feedback'].maximum_ir_percent.set('79')
                c['ir_feedback'].slice_panel.radius.set('4.5')
                c['ir_feedback'].slice_panel.paths = (str(image),)
                c['recoater'].fields['layer'].set('0.125')
                c['recoater'].speed.set('12.5')
                c['recoater'].camera.set('full')
                c['vld4'].change_reference(np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
                c['vld4'].axis_enabled['Y'].set(False)
                with (mock.patch('suite_state._variables', side_effect=AssertionError('automatic variable discovery')),
                      mock.patch('suite_state._input_widgets', side_effect=AssertionError('widget path discovery'))):
                    expected = {key: capture_inputs(key, value) for key, value in c.items()}
                for key, state in expected.items():
                    self.assertEqual(state['schema_version'], INPUT_SCHEMAS[key].version)
                self._close_suite(root, first)
                self.assertFalse(first.close_errors)
                self.assertTrue(path.exists())
                root, second = open_suite(reverse=True)
                for key, controller in second.controllers.items():
                    actual = capture_inputs(key, controller)
                    with self.subTest(tool=key):
                        self.assertEqual(actual, expected[key])
                self.assertFalse(second.settings_warnings)
                self._close_suite(root, second)
                self.assertFalse(second.close_errors)
                self.assertFalse(callback_errors)
                report_path = os.environ.get('BJT_STATE_TEST_REPORT')
                if report_path:
                    report = {'passed': True, 'tool_count': len(expected),
                              'python_callback_errors': callback_errors,
                              'tools': {key: {
                                  'variable_count': len(state['variables']),
                                  'variables': sorted(state['variables']),
                                  'unbound_entry_count': len(state.get('entries', {})),
                                  'unbound_entries': sorted(state.get('entries', {})),
                                  'input_models': sorted(state['inputs']),
                              } for key, state in expected.items()}}
                    target = Path(report_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            finally:
                for root in roots:
                    try:
                        root.destroy()
                    except tk.TclError:
                        pass


if __name__ == '__main__':
    unittest.main()
