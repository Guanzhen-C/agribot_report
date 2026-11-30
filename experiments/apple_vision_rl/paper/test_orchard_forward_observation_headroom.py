import unittest

from . import orchard_forward_observation_headroom as analysis


class ForwardObservationTest(unittest.TestCase):
    def sample(self):
        tag = dict(tree=5, station="p", index=0, status="usable")
        a = tag | dict(contact=False, scores={analysis.scored.geometry.UNBIASED: [.86, .44]})

        def frame(ns, x):
            return dict(stamp=ns, tcp=[x, 0., 0.])

        raw = tag | dict(camera=[frame(1, 0.), frame(1_300_000_002, .026), frame(2_800_000_000, .04)],
                         short_view=frame(2, .0178), measured_baselines_m=dict(short=.0178, long=.026),
                         planned_stamp_ns=1_800_000_000, contact=False)
        return a, raw

    def test_report_keeps_unpaired_cases_and_shared_plan_time(self):
        result, raw = self.sample()
        unavailable = result | dict(index=1, scores={analysis.scored.geometry.UNBIASED: None})
        rows = list(analysis.pairs([result, unavailable], [raw, raw | dict(index=1)]))
        self.assertFalse(rows[0]["shared_plan_recorded_before_short"])
        self.assertAlmostEqual(.0082, rows[0]["tool_translation_m"])
        self.assertFalse(rows[1]["scored"])
        report = analysis.summarise(rows)
        self.assertEqual(2, report["assigned"])
        self.assertEqual(1, report["paired"])
        self.assertEqual(1, report["corrected"])
        self.assertEqual(0, report["degraded"])
        self.assertAlmostEqual(1.3, report["extra_sim_s"][1])

    def test_out_of_order_image_cannot_be_a_preclose_view(self):
        result, raw = self.sample()
        invalid = raw | dict(short_view=dict(stamp=3_000_000_000, tcp=[.0178, 0., 0.]))
        with self.assertRaisesRegex(ValueError, "pre-close order"):
            list(analysis.pairs([result], [invalid]))
