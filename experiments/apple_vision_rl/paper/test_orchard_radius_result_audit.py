import unittest

from . import orchard_radius_result_audit as audit


class RadiusResultAuditTests(unittest.TestCase):
    def test_decimal_station_keys_count_measured_rows_without_changing_labels(self):
        lock = dict(jobs=[dict(id="a", radius_mm=2.05), dict(id="b", radius_mm=1.55)])
        report = dict(counts={}, rows=[dict(park="a", cylinder_radius_mm=2.0500000000000003,
                                           bilateral=True, paired_features=False),
                                       dict(park="b", cylinder_radius_mm=1.55, bilateral=False, paired_features=True)])
        canonical = audit.canonicalize(report, lock)
        self.assertEqual(canonical["counts"]["by_radius"], {"1.55": {False: 1}, "2.05": {True: 1}})
        self.assertEqual(canonical["counts"]["unscorable_by_radius"], {"2.05": 1})
        self.assertTrue(canonical["rows"][0]["bilateral"])
        with self.assertRaises(ValueError):
            audit.canonicalize(report | dict(rows=[report["rows"][0] | dict(cylinder_radius_mm=2.06)]), lock)
