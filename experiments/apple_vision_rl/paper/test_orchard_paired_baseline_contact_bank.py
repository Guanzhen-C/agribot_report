import unittest
from unittest.mock import patch

from .orchard_paired_baseline_contact_bank import SHORT_M, bank, check_short, probes, truth
from .orchard_baseline_consistent_contact_fit import METHODS, batch, episodes, per_tree
from .orchard_paired_baseline_contact_bank import STUDY


def view(position, stamp):
    return dict(tcp=[position, 0., 0., 0., 0., 0., 1.], base=[0., 0., 0., 0., 0., 0., 1.], stamp=stamp)


class PairedBaselineTests(unittest.TestCase):
    def test_short_receipt_before_same_close_and_at_measured_pose(self):
        cameras = [view(0., 1), view(bank.MID_M, 3), view(.054, 4)]
        short = view(SHORT_M, 2)
        with patch.object(truth, "causal", return_value=short) as proof:
            _, a, b = check_short("receipt", dict(command_ns=5), cameras)
            proof.assert_called_once_with("receipt", 5)
            self.assertAlmostEqual(a, SHORT_M)
            self.assertAlmostEqual(b, bank.MID_M)
        for invalid in (view(SHORT_M, 4), view(.009, 2)):
            with patch.object(truth, "causal", return_value=invalid), self.assertRaises(ValueError):
                check_short("receipt", dict(command_ns=5), cameras)

    def test_repeatable_menu_with_both_sides_and_centred_probe(self):
        a, b = probes(53011), probes(53011)
        self.assertEqual(a, b)
        self.assertEqual([v["index"] for v in a], list(range(5)))
        self.assertEqual(sorted(r["lateral_mm"] for r in a), [-.68, -.36, 0., .36, .68])

    def test_second_view_does_not_count_as_second_physical_contact(self):
        f = dict(x=[.3] * 11, cylinder_mm=.25, pad_mm=0.)
        h = f | dict(cylinder_mm=.35)
        a = dict(key="a", tree=1, contact=True, physical_mm=.2, features=f)
        b = dict(key="b", tree=2, contact=False, physical_mm=.7, features_by_baseline=dict(short=f, long=h))
        old, added = episodes(dict(rows=[a]), dict(keys=["a"]), dict(schema=STUDY, rows=[b], paired_closures=1))
        x, geo, y, hit, w, pair = batch(old + added)
        self.assertEqual(x.shape, (2, 2, 11))
        self.assertEqual(w.tolist(), [1., 1.])
        self.assertEqual(hit.tolist(), [1., 0.])
        self.assertEqual(pair.tolist(), [False, True])
        self.assertEqual(geo[0, 0], geo[0, 1])
        self.assertNotEqual(geo[1, 0], geo[1, 1])

    def test_metrics_average_by_closure_then_tree(self):
        def row(score, center):
            obs = {method: dict(score=score, center_mm=center) for method in METHODS}
            return dict(contact=True, physical_mm=0., observations=[obs, obs])

        stats = per_tree({1: [row(1., 0.)] * 6, 2: [row(0., .2)]})
        for x in stats.values():
            self.assertEqual(x, dict(brier=.5, center_mae_mm=.1, baseline_center_gap_mm=0.))


if __name__ == "__main__":
    unittest.main()
