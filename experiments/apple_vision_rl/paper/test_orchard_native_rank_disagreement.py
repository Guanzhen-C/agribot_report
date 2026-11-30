import unittest

from .orchard_native_rank_disagreement import CONTACT, GEOMETRY, comparison, select
from .orchard_contact_calibration_diagnostic import signed_bias
from .orchard_shared_contact_residual import feature


def candidate(um, surface, contact, geometry):
    return {"um": um, "features": {"surface_mm": surface}, CONTACT: contact, GEOMETRY: geometry}


class DisagreementTests(unittest.TestCase):
    def test_nomination_requires_a_calibrated_optical_pair_and_rank_gap(self):
        low = candidate(-80, .33, .56, .99)
        far = candidate(520, -.22, .70, .79)
        edges = [candidate(440, -.17, .77, .92), candidate(560, -.371, .85, .60)]
        self.assertEqual(select([low, edges[0], far, edges[1]]), (low, far))
        self.assertIsNone(select([low, far | {CONTACT: .57}]))
        self.assertIsNone(select([low, far | {GEOMETRY: .999}]))

    def test_unactuated_examples_have_no_inferred_effect(self):
        def action(index, outcome):
            return dict(id=f"r{index}", action=index, contact=outcome,
                        shown_shadow={CONTACT: dict(option=1), GEOMETRY: dict(option=0)})

        p = dict(park="test", both_contacts_observed=True, contact_contrast=True, rows=[action(0, True), action(1, False)])
        self.assertEqual(comparison(p)["independently_paired_effect"], -1)
        p.update(both_contacts_observed=False, contact_contrast=False, rows=[action(0, True), action(1, None)])
        self.assertIsNone(comparison(p)["independently_paired_effect"])

    def test_shared_evidence_changes_only_the_signed_action_coordinate(self):
        shared = (.32, dict(x=[1., 2.], surface_mm=.012, cylinder_mm=-.22, pad_mm=.33))
        a, b = feature(shared, -.08), feature(shared, .52)
        self.assertEqual(a["x"], b["x"])
        self.assertEqual(a["pad_mm"], b["pad_mm"])
        self.assertAlmostEqual(a["cylinder_mm"] - b["cylinder_mm"], .60)
        self.assertAlmostEqual(a["surface_mm"] - b["surface_mm"], .60)
        self.assertEqual(shared[1]["cylinder_mm"], -.22)

    def test_bias_uses_physical_labels_and_equal_tree_weight(self):
        t = dict(tree=1, physical_mm=-.12, features=dict(cylinder_mm=.10, pad_mm=.10))
        u = dict(tree=2, physical_mm=.42, features=dict(cylinder_mm=.26, pad_mm=.04))
        self.assertAlmostEqual(signed_bias([t, t, t, u]), .04)
        with self.assertRaises(ValueError):
            signed_bias([t, t])


if __name__ == "__main__":
    unittest.main()
