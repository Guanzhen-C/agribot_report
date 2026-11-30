"""Properties that must remain unchanged in the phase-triggered observation comparison."""

import unittest

from .orchard_phase_gate import MAX_SIM_NS, MAX_WALL_NS, select, timely, timing_reserve, trigger


class TestPhaseGate(unittest.TestCase):
    def test_confident_action_must_still_match_phase(self):
        self.assertEqual(trigger("CLOSE", 1.), "premature_close")
        self.assertEqual(trigger("CLOSE", .03), "low_margin_close")
        self.assertEqual(trigger("RIGHT", .119), "low_margin_pregrasp")
        self.assertIsNone(trigger("RIGHT", .12))
        self.assertIsNone(trigger("ADVANCE", .12))
        self.assertIsNone(trigger("RELEASE", .05))
        with self.assertRaises(ValueError):
            trigger("ADVANCE", float("nan"))

    def test_age_uses_original_simulation_clock_and_elapsed_wall_time(self):
        start = 10_000_000_000
        self.assertTrue(timely(start, start+2_000_000_000, 1_000, 6.))
        self.assertFalse(timely(start, start+2_000_000_001, 1_000, 6.))
        self.assertFalse(timely(start, start-1, 1_000))
        self.assertFalse(timely(start, start, MAX_WALL_NS+1))
        self.assertFalse(timely(start, start+MAX_SIM_NS+1, 0))
        self.assertFalse(timely(start, start, 0, -1.))

    def test_menu_certificate_takes_precedence_over_value(self):
        menu = dict(stay=dict(admitted=True,planned_s=1.5),retreat=dict(admitted=False,planned_s=3.5))
        self.assertEqual(select("learned",menu,dict(stay=.45,retreat=.99)),"stay")
        self.assertEqual(select("retreat",menu,{}),"stop")
        self.assertEqual(select("learned",menu,dict(stay=.05,retreat=.99)),"stop")
        self.assertEqual(select("stay",menu,{}),"stay")
        with self.assertRaises(ValueError):
            select("learned",menu,dict(stay=.5,retreat=float("nan")))

    def test_conflicting_view_values_balance_the_planned_time(self):
        menu = dict(stay=dict(admitted=True,planned_s=1.5),retreat=dict(admitted=True,planned_s=3.5))
        self.assertEqual(select("learned",menu,dict(stay=.60,retreat=.70)),"stay")
        self.assertEqual(select("learned",menu,dict(stay=.60,retreat=.80)),"retreat")

    def test_test_evidence_cannot_tune_the_admission_reserve(self):
        make = lambda fold, measured: dict(fold=fold,options={k:dict(measured_s=measured,planned_s=2.,
               votes=[dict(latency_ms=100.),dict(latency_ms=100.)]) for k in ("stay","retreat")})
        dev = dict(rows=[make("train",3.),make("calibration",2.2)])
        self.assertEqual(timing_reserve(dev),dict(stay=1.5,retreat=1.5))
        self.assertEqual(timing_reserve(dev),timing_reserve(dict(rows=[*dev["rows"],make("test",99.)])))


if __name__ == "__main__":
    unittest.main()
