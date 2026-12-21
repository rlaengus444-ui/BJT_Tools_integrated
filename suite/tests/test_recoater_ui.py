"""Exercise recoater controls through the integrated Tk notebook."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recoater_views import chart_x_bounds
from suite_state import capture_inputs, restore_inputs
from suite_ui import SuiteApp


class RecoaterUiTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest('A Tk display is required')
        self.errors = []
        self.settings = tempfile.TemporaryDirectory()
        self.addCleanup(self.settings.cleanup)
        self.addCleanup(self._shutdown)
        self.app = SuiteApp(self.root, test_mode=True, settings_path=Path(self.settings.name) / 'settings.json')
        self.root.report_callback_exception = lambda *error: self.errors.append(str(error[1]))
        self.root.geometry('1120x780')
        self.app.select_tool('recoater')
        self._wait(lambda: 'recoater' in self.app.controllers)
        self.tool = self.app.controllers['recoater']
        self._wait(lambda: self.tool.model is not None)

    def _shutdown(self):
        try:
            if self.root.winfo_exists():
                self.app.request_close(confirm=False)
        except tk.TclError:
            pass
        self.assertFalse(self.errors)

    def _wait(self, predicate):
        deadline = time.monotonic() + 5
        self.root.update()
        while not predicate() and time.monotonic() < deadline:
            self.assertFalse(self.app.failures)
            self.assertFalse(self.errors)
            time.sleep(.01)
            self.root.update()
        self.assertTrue(predicate())

    def test_compact_tab_can_seek_and_play_real_drawings(self):
        tool = self.tool
        tool.plots.select(tool.plot_pages['height'])
        self.root.update()
        self._wait(lambda: tool.scene.winfo_height() >= 110 and tool.chart.winfo_height() >= 80)
        self.assertTrue(tool.scene.winfo_viewable())
        self.assertGreater(len(tool.scene.find_all()), 20)
        self.assertGreater(len(tool.chart.find_all()), 12)
        self.assertFalse(tool.is_playing)
        self.assertEqual(tool.fields['angle'].get(), '45')
        for name in ('test_speed', 'run_speed'):
            self.assertEqual(tool.aor_panel.fields[name].get(), '220')
        for name in ('test_outlet', 'run_outlet'):
            self.assertEqual(tool.aor_panel.fields[name].get(), '2')
        self.assertEqual([tool.fields[k].get() for k in ('spread_diameter', 'compact_diameter', 'spacing')], ['20','20','46'])
        self.assertEqual(tool.aor_panel.fields['outlet_lead'].get(), '61')
        self.assertTrue(tool.contact_button.instate(['disabled']))
        # A narrower test fixture makes contact within this bed.
        for key, value in (('compact_diameter', '10'), ('spread_diameter', '6'), ('spacing', '9')):
            tool.fields[key].set(value)
        self._wait(lambda: tool.model is not None and tool.model.contact_x <= tool.model.travel_end)
        tool.contact_button.invoke()
        self.assertAlmostEqual(tool.distance, tool.model.contact_x)
        tool.distance_entry.event_generate('<FocusOut>')
        self.root.update()
        self.assertEqual(tool.distance, tool.model.contact_x)
        self.assertTrue(tool.model.at(tool.distance).contacted)

        left, right = chart_x_bounds(tool.chart.winfo_width())
        tool.chart.event_generate('<Button-1>', x=(left+right)//2, y=35)
        self.root.update()
        start = tool.distance
        self.assertAlmostEqual(start, tool.model.travel_end * (((left+right)//2-left)/(right-left)))
        tool.play_button.invoke()
        self._wait(lambda: tool.distance > start)
        self.app.stop_current()
        self.assertFalse(tool.is_playing)
        self.assertIsNone(tool._anim)
        tool.play_button.invoke()
        self.app.notebook.select(self.app.home)
        self.root.update()
        self.assertFalse(tool.is_playing)
        self.assertIsNone(tool._anim)
        self.app.select_tool('recoater')
        tool.fields['bed_length'].set('2.5')
        self._wait(lambda: tool.model is not None and tool.model.parameters.bed_length == 2.5)
        self.assertAlmostEqual(tool.model.travel_end, 2*2.5 + tool.model.aor.lead)
        left, right = chart_x_bounds(tool.chart.winfo_width())
        tool.chart.event_generate('<Button-1>', x=right, y=40)
        self.root.update()
        self.assertAlmostEqual(tool.distance, tool.model.travel_end)

    def test_edits_pause_and_disable_invalid_conditions(self):
        tool = self.tool
        tool.play_button.invoke()
        tool.fields['angle'].set('90')
        self.assertFalse(tool.is_playing)
        self._wait(lambda: tool.model is None and tool._model_future is None and tool._edit is None)
        self.assertIn('안식각', tool.status.get())
        self.assertTrue(tool.play_button.instate(['disabled']))
        tool.fields['angle'].set('35')
        tool.spread_on.set(False)
        tool.fields['spacing'].set('')
        self._wait(lambda: tool.model is not None and not tool.model.parameters.spread_on)
        self.assertIsNone(tool.model.at(tool.model.travel_end).spreader)
        self.assertTrue(tool._entries['spacing'].instate(['disabled']))
        tool.spread_on.set(True)
        self._wait(lambda: tool.model is None and tool._model_future is None and tool._edit is None)
        self.assertIn('수평거리', tool.status.get())

    def test_physics_graphs_seek_restore_and_disable(self):
        tool = self.tool
        self.assertFalse(hasattr(tool, 'feed_mode'))
        self.assertNotIn('bed_density', tool._entries)
        self.assertNotIn('feed_ratio', tool._entries)
        self.assertFalse(tool.coefficients.winfo_ismapped())
        tool.coefficients_open.set(True)
        tool._show_coefficients()
        tool.physics_fields['spread_rpm'].set('-90')
        canvas = tool.canvases['profile']
        self._wait(lambda: tool.model and tool.model.parameters.physics.spread_rpm == -90 and tool.profile_summary.get())
        self.assertEqual(tool._chart_mode, 'profile')
        self.assertTrue(tool.coefficients.winfo_ismapped())
        self.assertTrue(all(tool.plots.tab(page, 'state') == 'normal' for page in tool.plot_pages.values()))
        self.assertIn('평균 베드밀도', tool.prediction.get())
        tool.load_button.invoke()
        self.assertAlmostEqual(tool.distance, tool.model.compact_start)
        self.assertIn('kPa', tool.status.get())
        for metric, unit in [('density','g/cm³'), ('thickness','µm'),
                             ('pressure','kPa'), ('spread_pressure','kPa')]:
            tool.distribution.set(metric)
            self._wait(lambda: canvas._profile_cache[1] == metric)
            plot = canvas._recoater_hover_plot
            self.assertEqual(plot.y_unit, unit)
            x = round(plot.bounds.screen_x(80))
            canvas.event_generate('<Motion>', x=x, y=33)
            canvas.event_generate('<Button-1>', x=x, y=33)
            self.root.update()
            pos = tool.model.at(tool.distance)
            world = pos.spread_world_x if metric == 'spread_pressure' else pos.compact_world_x
            self.assertAlmostEqual(world, plot.bounds.x_at(x))
            self.assertGreater(len(canvas.find_withtag('recoater-hover')), 0)
        saved = capture_inputs('recoater', tool)
        tool.reset_button.invoke()
        self._wait(lambda: tool.model and tool.model.parameters.physics.spread_rpm == -60)
        self.assertFalse(tool.coefficients.winfo_ismapped())
        restore_inputs('recoater', tool, saved)
        self._wait(lambda: tool.model and tool.model.parameters.physics)
        self.assertEqual(tool.model.parameters.physics.spread_rpm, -90)
        self.assertEqual(capture_inputs('recoater', tool), saved)
        tool.spread_on.set(False)
        tool.physics_fields['spread_rpm'].set('')
        self._wait(lambda: tool.model and tool.model.history.spread is None)
        self.assertEqual(tool.distribution.get(), 'pressure')
        tool.physics_fields['half_pressure'].set('0')
        self._wait(lambda: tool.model is None and tool._edit is None and tool._model_future is None)
        self.assertIn('반포화', tool.status.get())
        self.assertEqual(tool.prediction.get(), '')
        tool.reset_button.invoke()
        self._wait(lambda: tool.model and tool.model.parameters.physics.half_pressure == 40)
        self.assertTrue(tool.spread_on.get())

    def test_restore_has_no_playback_or_position(self):
        tool = self.tool
        tool.fields['layer'].set('0.125')
        tool.speed.set('12.5')
        tool.view_buttons['full'].invoke()
        self._wait(lambda: tool.model is not None and tool.model.parameters.layer == .125)
        tool.seek(180)
        tool.play_button.invoke()
        state = capture_inputs('recoater', tool)
        self.assertEqual(state['inputs']['recoater_schema'], 2)
        self.assertNotIn('feed_mode', state['inputs'])
        self.assertNotIn('distance', state['inputs'])
        self.assertNotIn('playing', state['inputs'])
        tool.fields['layer'].set('0.25')
        self.assertFalse(restore_inputs('recoater', tool, state))
        self.assertEqual(capture_inputs('recoater', tool), state)
        self._wait(lambda: tool.model is not None and math.isclose(tool.model.parameters.layer, .125))
        self.assertEqual(tool.distance, 0)
        self.assertFalse(tool.is_playing)
        self.assertIsNone(tool._anim)

    def test_sequence_selection_and_three_cursor_readouts(self):
        tool = self.tool
        self.assertEqual(tool.direction.get(), 'rear_to_front')
        separate = tool.model
        tool.seek(separate.turn_progress)
        self.assertEqual(tool.model.at(tool.distance).fed_distance, separate.parameters.bed_length)
        self.assertFalse(tool.model.at(tool.distance).compact_started)
        tool.direction.set('front_to_rear')
        self._wait(lambda: tool.model is not None and tool.model is not separate)
        model = tool.model
        self.assertEqual(tool.distance, 0)
        self.assertIsNone(model.turn_progress)
        tool.seek(model.compact_start + 20)
        at = model.at(tool.distance)
        self.assertEqual(at.phase, 'combined')
        self.assertTrue(at.feeding and at.compact_started)
        for key, unit in (('flow', 'g/s'), ('height', 'mm'), ('compare', '%')):
            tool.plots.select(tool.plot_pages[key])
            canvas = tool.canvases[key]
            self._wait(lambda: getattr(canvas, '_recoater_hover_plot', None) is not None)
            axes = canvas._recoater_hover_plot.bounds
            x, y = int((axes.left + axes.right) / 2), int((axes.top + axes.bottom) / 2)
            cursor_position = tool.distance
            canvas.event_generate('<Motion>', x=x, y=y)
            self.root.update()
            text = ' '.join(canvas.itemcget(i, 'text') for i in canvas.find_withtag('recoater-hover')
                            if canvas.type(i) == 'text')
            self.assertIn(unit, text)
            self.assertEqual(tool.distance, cursor_position)
            canvas.event_generate('<Leave>')
            self.root.update()
            self.assertFalse(canvas.find_withtag('recoater-hover'))
        tool.seek(model.feed_end)
        self.assertFalse(model.at(tool.distance).feeding)
        self.assertFalse(tool.scene.find_withtag('aor-stream'))
        tool.seek(model.travel_end)
        self.assertAlmostEqual(model.at(tool.distance).compact_world_x, 0.)

    def test_migrate_uniform_including_pre_aor_once(self):
        tool = self.tool
        for old in ({}, {'feed_mode': 'uniform', 'aor': {'baseline_pct': '4', 'run_rpm': '55'},
                          'angles': {'uniform': '47'}, 'physics': {'compact_rpm': '-37'}}):
            tool.restore_input_state(dict(old, parameters={'angle':'38.5', 'layer':'.15'},
                                          speed='22', camera='full', spread_on=True))
            self._wait(lambda: tool.model is not None)
            self.assertTrue(tool.notice_label.winfo_ismapped())
            self.assertEqual(tool.model.aor.run.wave.min, 1.)
            self.assertEqual(tool.model.aor.run.wave.max, 1.)
            self.assertEqual(tool.fields['angle'].get(), '38.5')
            self.assertEqual(tool.speed.get(), '22')
            self.assertEqual(tool.model.parameters.physics.compact_rpm, -37 if old else 60)
            tool.aor_panel.fields['baseline_pct'].set('18')
            migrated = tool.input_state()
            tool.restore_input_state(migrated)
            self._wait(lambda: tool.model is not None)
            self.assertEqual(tool.input_state(), migrated)
            self.assertFalse(tool.notice_label.winfo_ismapped())
            self.assertEqual(tool.model.parameters.aor.baseline_pct, 18)
            self.assertEqual(tool.distance, 0.)

    def test_legacy_target_is_not_used_as_a_physical_coefficient(self):
        tool = self.tool
        old = {'feed_mode':'aor', 'parameters':{'feed_ratio':'10', 'bed_density':'8'},
               'angles':{'aor':'37', 'uniform':'31'}, 'aor':{'baseline_pct':'18', 'run_rpm':'30'},
               'plot':'flow', 'direction':'front_to_rear'}
        tool.restore_input_state(old)
        self._wait(lambda: tool.model is not None)
        first = tool.model
        self.assertEqual(first.parameters.angle, 37.)
        self.assertEqual(first.parameters.aor.baseline_pct, 18.)
        self.assertEqual(first.parameters.physics.efficiency_pct, 45.)
        self.assertAlmostEqual(first.aor.run.mean_mass, 4.1257908001)
        self.assertIn('AOR', tool.migration.get())
        self.assertEqual(tool._chart_mode, 'flow')
        old['parameters'] = {'feed_ratio':'0'}
        tool.restore_input_state(old)
        self._wait(lambda: tool.model and tool.model.aor.run.stopped)
        self.assertEqual(tool.model.end.local.raw, 0)
        tool.seek(50)
        self.assertFalse(tool.scene.find_withtag('aor-stream'))
        old['feed_mode'] = 'physics'
        old['physics'] = {'compact_rpm':'-45', 'efficiency_pct':'39.5'}
        tool.restore_input_state(old)
        self._wait(lambda: tool.model and not tool.model.aor.run.stopped)
        self.assertEqual(tool.model.parameters.physics.efficiency_pct, 39.5)
        self.assertEqual(tool.migration.get(), '')

    def test_old_sheet_geometry_and_blank_values_are_never_silently_replaced(self):
        tool = self.tool
        for name, value in (('compact_diameter', '0'), ('spread_diameter', 0),
                            ('angle',''), ('layer','')):
            tool.restore_input_state({'parameters':{name:value}, 'angles':{'uniform':'40'}})
            self._wait(lambda: tool.model is None and tool._edit is None and tool._model_future is None)
            self.assertEqual(tool.fields[name].get(), str(value))
            self.assertTrue(tool.play_button.instate(['disabled']))
            self.assertTrue(tool.problem)
        tool.reset_button.invoke()
        self._wait(lambda: tool.model is not None)
        self.assertTrue(tool.play_button.instate(['!disabled']))


if __name__ == '__main__':
    unittest.main()
