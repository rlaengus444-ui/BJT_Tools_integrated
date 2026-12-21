"""Offline model checks. Example parameters are not machine calibration data."""
import math
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recoater_aor import AorParameters
from recoater_model import ROLLER_EXAMPLE, make_model
from recoater_physics import Physics, Layer, nip, roller, solve_bed
from recoater_charts import prepare_comparison
from recoater_views import _swept_cell_points


def example(cfg=Physics(), direction='rear_to_front', aor=AorParameters(), **changes):
    p = replace(ROLLER_EXAMPLE, aor=aor, physics=cfg, **changes)
    return make_model(p, feed_direction=direction)


class PhysicalTests(unittest.TestCase):
    def test_independent_runs_and_units(self):
        base = math.pi*16*2*.45*120*1.52/1000
        for rpm, outlet, speed in [(30,2,220), (60,2,220), (120,2,220), (60,1,110), (60,3,330)]:
            model = example(aor=AorParameters(run_rpm=rpm, run_outlet=outlet, run_speed=speed))
            feed = model.aor
            self.assertAlmostEqual(feed.test.mean_mass, base/2)
            self.assertAlmostEqual(feed.run.mean_mass, base*(rpm/60)*(outlet/2))
            self.assertAlmostEqual(feed.run.mean * speed * 120 * 1.52/1000, feed.run.mean_mass)
        self.assertAlmostEqual(example(aor=AorParameters(test_rpm=0)).aor.run.mean_mass,base)
        self.assertEqual(example(aor=AorParameters(test_rpm=0)).aor.pass_mass,0)
        p = example(Physics(rpm_power=.7, gap_power=1.2), aor=AorParameters(run_rpm=30, run_outlet=1))
        self.assertAlmostEqual(p.aor.run.mean_mass, base*.5**1.9)

    def test_empty_and_unsupported_values(self):
        for name in ('run_rpm', 'run_outlet'):
            m = example(aor=AorParameters(**{name: 0}))
            self.assertEqual(m.deposit, 0)
            self.assertIsNone(m.history.average_density)
            self.assertIsNone(m.history.first_pressure())
            self.assertEqual(m.end.local.raw, 0)
            self.assertTrue(all(c.formed.pressure == 0 for c in m.history.sections))
        for bad in (dict(density_limit=1.2), dict(half_pressure=0), dict(efficiency_pct=110),
                    dict(friction=-1), dict(compact_rpm=math.inf), dict(rebound_pct=105),
                    dict(exchange_length=0), dict(gap_power=math.nan), dict(mobility=0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                example(Physics(**bad))
        for bad in (dict(compact_diameter=0), dict(clearance=0), dict(aor=None)):
            with self.assertRaises(ValueError):
                example(**bad)

    def test_no_contact_and_independence_from_old_targets(self):
        cfg = Physics(efficiency_pct=100*.08*220/(math.pi*16*2))
        self.assertNotIn('feed_ratio', ROLLER_EXAMPLE.__dataclass_fields__)
        self.assertNotIn('bed_density', ROLLER_EXAMPLE.__dataclass_fields__)
        m = example(cfg, aor=AorParameters(baseline_pct=100))
        self.assertAlmostEqual(m.deposit, .08)
        self.assertAlmostEqual(m.history.average_density,1.52)
        self.assertAlmostEqual(m.end.local.formed*120*1.52/1000,3.648)
        self.assertTrue(all(c.passed.pressure == c.formed.pressure == 0 for c in m.history.sections))
        self.assertAlmostEqual(m.layer_height_at(125, 'formed'),.08)
        self.assertEqual(m.end.local.compact_pile,0)
        self.assertTrue(all(abs(y-.08)<1e-10 for x,y in _swept_cell_points(m,0,250,'formed',50)))

    def test_contact_root_residual_and_rebound(self):
        for rebound in (0,12,100):
            cfg = Physics(rebound_pct=rebound)
            roll = roller(cfg, 20, -60, 220, .1, 1.)
            for v in (.1,.10000001,.18,1.2):
                layer, pile = nip(Layer(v,v,0),0,.125,roll,cfg,1.5)
                pressure = layer.pressure
                self.assertEqual(pressure>0, v>.1)
                gain = .5*pressure/(pressure+cfg.half_pressure)
                self.assertAlmostEqual(v, .1*(1+gain)+roll.diversion*pressure)
                self.assertAlmostEqual(pile, .125*(v-layer.equivalent))
                self.assertAlmostEqual(layer.density(1.),1+gain*(1-rebound/100))
        layer, pile = nip(Layer(.12,.09,9.),0,1.,roll,cfg,1.5)
        self.assertEqual(layer,Layer(.12,.09,0.))
        self.assertEqual(pile,0)

    def test_signed_speed_and_pile_exchange(self):
        cfg = Physics()
        rolling = roller(cfg,20,60*220/(math.pi*20),220,.1,1.)
        self.assertAlmostEqual(rolling.slip,0)
        self.assertAlmostEqual(rolling.angle,45)
        a = example(cfg)
        b = example(replace(cfg,spread_rpm=60))
        c = example(replace(cfg,compact_rpm=-60))
        self.assertGreater(a.history.spread.angle,b.history.spread.angle)
        self.assertGreater(c.history.compact.angle,a.history.compact.angle)
        self.assertNotAlmostEqual(a.end.local.passed,b.end.local.passed)
        self.assertEqual(a.end.local.passed,c.end.local.passed)
        self.assertNotAlmostEqual(a.end.local.formed,c.end.local.formed)
        layer, pile = nip(Layer(0,0,0),.1,1.,rolling,cfg,1.5)
        self.assertGreater(layer.equivalent,0)
        self.assertAlmostEqual(pile+layer.equivalent,.1)

    def test_conservation_and_direction_at_multiple_positions(self):
        for direction in ('rear_to_front','front_to_rear'):
            for spread in (False, True):
                m=example(direction=direction, spread_on=spread, compact_diameter=6, spread_diameter=6,
                          spacing=6.1, aor=AorParameters(entry_phase=170, period_variation=20))
                for x in (0.,.00001,1.234,28.,60.01,239.,250.):
                    a=m.history.at(x)
                    expected=(m.aor.run.area_at(250)-m.aor.run.area_at(250-x)
                              if direction=='rear_to_front' else m.aor.run.area_at(x))
                    self.assertAlmostEqual(a.raw,expected)
                    self.assertAlmostEqual(a.raw,a.passed+a.spread_pile)
                    self.assertAlmostEqual(a.passed,a.formed+a.compact_pile+a.overflow)
                    self.assertAlmostEqual(a.formed_height,m.layer_height_at(250-x,'formed'))
                self.assertEqual(m.end.local.overflow>0,spread)
                self.assertEqual(m.end.contacted,spread)
                for c in m.history.sections:
                    self.assertLessEqual(c.formed.density(1.52),m.parameters.physics.density_limit+1e-10)
                    self.assertGreaterEqual(c.formed.density(1.52),1.52-1e-10)

    def test_short_pulses_are_resolved_in_either_direction(self):
        for reverse, spread, phase in ((True,False,0.), (False,True,.016)):
            aor=AorParameters(run_speed=22,release_tau=.001,measured_period=.4,test_rpm=60,
                              entry_phase=360*phase)
            m=example(aor=aor,spread_on=spread,direction='rear_to_front' if reverse else 'front_to_rear')
            h=m.history
            fine=solve_bed(m.aor.run,m.parameters.physics,250,1.52,h.compact,h.spread,m.capacity,reverse,
                           release_tau=aor.release_tau,entry_phase=phase,refinement=4)
            def peak(hist):
                return max((c.passed if spread else c.formed).pressure for c in hist.sections)
            self.assertLess(abs(peak(h)/peak(fine)-1),.01)
            self.assertAlmostEqual(h.ledger[-1].raw,m.aor.run.area_at(250))
        with self.assertRaisesRegex(ValueError, '격자'):
            example(aor=AorParameters(run_speed=22, release_tau=1e-7, measured_period=.01, test_rpm=60))

    def test_resolution_and_continuous_reference(self):
        m=example()
        h=m.history
        fine=solve_bed(m.aor.run, m.parameters.physics, 250,1.52,h.compact,h.spread,m.capacity,True,
                       release_tau=.075,entry_phase=0,refinement=2)
        self.assertLess(abs(fine.average_density-h.average_density),.001)
        self.assertLess(abs(fine.areas[-1][1]/250-m.deposit),1e-5)
        self.assertLess(abs(max(c.formed.pressure for c in fine.sections)/
                            max(c.formed.pressure for c in h.sections)-1),.005)
        flat=example(aor=AorParameters(baseline_pct=100))
        data=prepare_comparison(m,'formed')
        for x in (0,25,200,250):
            self.assertAlmostEqual(data.value_at(x).actual,m.layer_height_at(250-x,'formed'))
            self.assertAlmostEqual(data.value_at(x).reference,flat.layer_height_at(250-x,'formed'))
        for metric in ('feed','flow','formed'):
            self.assertTrue(all(t.difference==0 for t in prepare_comparison(flat,metric).points))
