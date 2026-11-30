import unittest

from .orchard_solver_transfer import select


class SolverTransferTest(unittest.TestCase):
    def test_best_nomination_per_tree_before_terrain_stratification(self):
        rows = [dict(tree=tree, park_id=key, nomination_order=rank, terrain_demand_rad=demand) for
                tree, key, rank, demand in ((3, "c1", 1, .01), (1, "a0", 0, .05), (2, "b0", 0, .03),
                                           (3, "c0", 0, .12), (4, "d0", 0, .2))]
        self.assertEqual([r["park_id"] for r in select(rows)], ["b0", "a0", "d0"])

    def test_same_tree_is_not_multiple_independent_slots(self):
        rows = [dict(tree=1, park_id=str(k), nomination_order=k, terrain_demand_rad=.01*k) for k in range(5)]
        with self.assertRaisesRegex(ValueError, "three different"):
            select(rows)
