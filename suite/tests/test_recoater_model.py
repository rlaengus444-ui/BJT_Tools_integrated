"""Unified recoater geometry, clamping, scheduling and mass accounting."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recoater_model import ROLLER_EXAMPLE, build_curve, make_model
from recoater_physics import Physics


REFERENCE_ROLLERS = replace(ROLLER_EXAMPLE, angle=35, compact_diameter=10, spread_diameter=6,
                            spacing=9, physics=Physics(friction=0))


class RecoaterModelTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        self.assertTrue(math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-13),
                        f'{actual!r} != {expected!r}')

    def test_invalid_sheet_geometry_cannot_select_a_different_solver(self):
        for key in ('compact_diameter', 'spread_diameter', 'clearance'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                make_model(replace(REFERENCE_ROLLERS, **{key: 0}))
        with self.assertRaises(ValueError):
            make_model(replace(REFERENCE_ROLLERS, physics=None))

    def test_roller_geometry_matches_original_javascript_at_zero_slip_coefficient(self):
        model = make_model(REFERENCE_ROLLERS)
        self.assert_close(model.contact_height, 2.734935543259514)
        self.assert_close(model.capacity, 7.697315715632244)
        self.assert_close(model.tangent_x, 7.279270690946862)
        self.assert_close(model.tangent_z, 0.7225438671330247)
        self.assert_close(model.compact_wall(0.1 + 5), 5)
        self.assert_close(model.compact_wall(0.1 + 10), 5)
        self.assertEqual(model.spread_wall(0.18), 0)
        self.assert_close(model.spread_wall(0.18 + 3), 3)
        self.assertAlmostEqual(model.at(model.compact_start).height, .18)
        self.assertNotAlmostEqual(model.passed_mean, .18)
        contact = model.at(model.contact_x)
        self.assert_close(contact.height - model.slope * (model.tangent_x - contact.peak_x),
                          model.tangent_z)
        self.assert_close(model.end.diverted_area, 9.399220783698585)

    def test_contact_is_inclusive_and_spreader_holds_its_profile_after_exit(self):
        model = make_model(REFERENCE_ROLLERS)
        self.assertFalse(model.at(math.nextafter(model.contact_x, 0)).contacted)
        contact = model.at(model.contact_x)
        self.assertTrue(contact.contacted)
        self.assert_close(contact.pile_area, model.capacity)
        self.assertGreaterEqual(contact.diverted_area, 0)
        self.assertGreater(model.end.diverted_area, 0)
        self.assertEqual(model.end.height, contact.height)
        self.assertEqual(model.end.pile_area, contact.pile_area)
        start = model.compact_start
        self.assertEqual(model.at(start).spread_distance, 9)
        self.assertGreater(model.at(start).spreader.pile_area, 0)
        self.assertEqual(model.at(start + 240).spread_distance, 249)
        self.assertEqual(model.at(start + 241).spread_distance, 250)
        self.assertEqual(model.at(start + 241).spreader, model.end.spreader)
        self.assertEqual(model.at(-10), model.at(0))
        self.assertEqual(model.at(model.travel_end + 50), model.end)
        self.assertIs(model.end, model.end)

    def test_pressurization_precedes_pile_contact_even_for_short_beds(self):
        model = make_model(REFERENCE_ROLLERS)
        self.assertEqual(model.history.first_pressure(), 0)
        self.assertGreater(model.contact_x, model.compact_start)
        self.assertFalse(model.at(model.compact_start).contacted)
        short = make_model(replace(REFERENCE_ROLLERS, bed_length=4))
        self.assertGreater(short.contact_x, short.travel_end)
        self.assertFalse(short.end.contacted)
        self.assertEqual(short.at(short.compact_start).spreader, short.end.spreader)
        self.assertEqual(short.at(short.compact_start).spread_distance, 4)

    def test_powder_balance_at_both_moving_rollers(self):
        p = REFERENCE_ROLLERS
        for settings in (p, replace(p, aor=replace(p.aor, run_rpm=15)),
                         replace(p, clearance=.07), replace(p, spread_on=False)):
            m = make_model(settings)
            if m.feed < p.layer:
                self.assertLess(m.deposit, p.layer)
                self.assertEqual(m.end.pile_area, 0)
                self.assertTrue(math.isinf(m.contact_x))
            for x in (0, 1, 60, 118.66, 241, p.bed_length):
                with self.subTest(distance=x, settings=settings):
                    state = m.at(m.compact_start + x)
                    a = state.local
                    front = m.history.at(state.spread_distance) if settings.spread_on else a
                    untouched = m.end.local.raw - front.raw
                    between = front.passed - a.passed
                    stored = front.spread_pile + state.pile_area
                    self.assert_close(untouched + between + stored + a.formed + state.diverted_area,
                                      m.end.local.raw)

    def test_curve_contains_contact_and_spreader_exit(self):
        model = make_model(REFERENCE_ROLLERS)
        curve = build_curve(model)
        distances = {x for x, _, _ in curve}
        self.assertIn(model.contact_x, distances)
        self.assertIn(model.spread_start + 250, distances)
        for distance, compact_height, spread_height in curve:
            state = model.at(distance)
            self.assertEqual(compact_height, state.height if state.compact_started else None)
            self.assertEqual(spread_height, state.spreader.height if state.spreader else None)
        no_spread = build_curve(make_model(replace(REFERENCE_ROLLERS, spread_on=False)))
        self.assertTrue(all(height is None for _, _, height in no_spread))

    def test_spreader_disabled_ignores_spreader_settings(self):
        p = replace(REFERENCE_ROLLERS, spread_on=False, spread_diameter=math.nan,
                    spacing=math.inf, clearance=-1)
        model = make_model(p)
        self.assert_close(model.passed_mean, model.end.local.raw / p.bed_length)
        self.assertEqual(model.end.local.spread_pile, 0)
        self.assertEqual(model.spread_wall(p.layer), 0)
        self.assertEqual(model.rs, 0)
        self.assertTrue(math.isinf(model.contact_x))
        self.assertFalse(model.end.contacted)
        self.assertIsNone(model.end.spreader)
        self.assertEqual(model.end.spread_distance, 0)
        self.assertEqual(model.end.diverted_area, 0)

    def test_input_validation_and_unsupported_derived_scale(self):
        for field, value, label in (
            ('layer', 0, '컴팩팅 간극'), ('loose_density', math.nan, '겉보기 밀도'),
            ('bed_length', math.inf, '베드 길이'), ('compact_diameter', -1, '컴팩팅롤러 지름'),
            ('spread_diameter', -1, '스프래딩롤러 지름'), ('spacing', -1, '롤러 축 간 수평거리'),
            ('clearance', -1, '스프래딩 하단 간극'), ('angle', 0, '안식각'), ('angle', 90, '안식각'),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, label):
                make_model(replace(REFERENCE_ROLLERS, **{field: value}))
        for p, label in (
            (replace(REFERENCE_ROLLERS, spacing=1), '외경이 겹칩니다'),
            (replace(REFERENCE_ROLLERS, compact_diameter=0, spacing=0), '컴팩팅롤러 지름'),
            (replace(REFERENCE_ROLLERS, angle=math.ulp(0.0)), '단위와 크기'),
            (replace(REFERENCE_ROLLERS, physics=Physics(compact_rpm=1e308)), '단위와 크기'),
        ):
            with self.subTest(parameters=p), self.assertRaisesRegex(ValueError, label):
                make_model(p)
        model = make_model(REFERENCE_ROLLERS)
        for distance in (math.nan, math.inf, -math.inf):
            with self.subTest(distance=distance), self.assertRaisesRegex(ValueError, '컴팩팅 진행거리'):
                model.at(distance)

    def test_no_feed_and_large_finite_bed_keep_actual_curve_endpoints(self):
        p = replace(REFERENCE_ROLLERS, spread_on=False, bed_length=1e300,
                    aor=replace(REFERENCE_ROLLERS.aor, run_rpm=0))
        model = make_model(p, feed_direction='front_to_rear')
        self.assertEqual(model.deposit, 0)
        self.assertEqual(model.end.height, 0)
        curve = build_curve(model)
        self.assertEqual(curve[0], (0, None, None))
        self.assertEqual(curve[-1], (p.bed_length, 0, None))
        self.assertTrue(all(math.isfinite(x) for x, _, _ in curve))


if __name__ == '__main__':
    unittest.main()
