"""Check that repair eligibility and the final motion gate remain independent."""

import unittest

from .orchard_endpoint_repair import FINAL_M, FINAL_RAD, REPAIR_M, REPAIR_RAD, within
from .orchard_native_census import registry


class EndpointGates(unittest.TestCase):
    def test_small_local_miss_is_repair_eligible_but_not_a_pass(self):
        for pair in ((.0032, .002),(.001, .024)):
            self.assertTrue(within(pair,REPAIR_M,REPAIR_RAD))
            self.assertFalse(within(pair,FINAL_M,FINAL_RAD))

    def test_guard_keeps_strict_pose_tolerances(self):
        self.assertTrue(within((.0015,.012),FINAL_M,FINAL_RAD))
        self.assertFalse(within((.001500001,.012),FINAL_M,FINAL_RAD))
        self.assertFalse(within((.0015,.012000001),FINAL_M,FINAL_RAD))

    def test_invalid_or_large_errors_cannot_schedule_repair(self):
        for pair in ((float("nan"),.0),(.001,float("inf")),(-.003,.0),(.007,.010),(.001,.05),(.002,)):
            self.assertFalse(within(pair,REPAIR_M,REPAIR_RAD))


class RemainingNativeCensus(unittest.TestCase):
    def test_all_prior_and_fit_tree_identities_are_excluded(self):
        cat = dict(sites=[dict(tree=t,site=f"background_{t}",socket_pose=[0.,0.,.675]) for t in range(1,10)])
        cat["sites"].append(dict(tree=9,site="background_far",socket_pose=[0.,0.,2.4]))
        prev = dict(excluded=[1,2],targets=[dict(tree=3)])
        former = dict(training_trees=[4],test_trees=[5])
        terminal = dict(fit_trees=[6],threshold_trees=[7],test_trees=[8])
        rows,excluded = registry(cat,prev,former,terminal,dict(exposure=dict(detector=[9],detector_labels=[])))
        self.assertEqual(excluded,list(range(1,9)))
        self.assertEqual([r["tree"] for r in rows],[9])
        self.assertEqual(rows[0]["stratum"],"detector_only")
        self.assertEqual([f["admissible_height"] for f in rows[0]["fruits"]],[True,False])
