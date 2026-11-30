import math
from types import SimpleNamespace
import unittest

import numpy as np

from . import mobile_harvest_search as search
from .mobile_optical_synchrony import best_joint_sample
from .mobile_harvest_trials import trajectory_cost
from .station_ik_diagnosis import diverse_seeds


class RobustMobileHarvestTest(unittest.TestCase):
    def test_fixed_tree_order_and_no_target_substitution(self):
        data = dict(cases=[dict(tree=i,site=f"fruit_{i}",audit_group="strict") for i in range(12)])
        older = dict(trials=[dict(tree=2),dict(tree=4)])
        cases = search.enroll(data,older)
        reversed_cases = search.enroll({"cases":data["cases"][::-1]},older)
        self.assertEqual(cases,reversed_cases)
        self.assertEqual([t for t,g,_ in cases if g=="diagnostic"],[2,4])
        self.assertEqual(len(cases),10)
        self.assertTrue(all(v["site"]==f"fruit_{t}" for t,_,v in cases))

    def test_parking_similarity_respects_heading_wrap(self):
        self.assertTrue(search.near_park([0.,.02,-math.pi+.01],[.03,0.,math.pi-.01]))
        self.assertFalse(search.near_park([0.,.02,0.],[.03,0.,math.pi]))

    def test_candidate_lattice_brackets_registered_pose(self):
        site = dict(socket_pose=[2.,3.,.66,0.,0.,0.],candidates=[])
        given = [1.,4.,0.]
        rows = list(search.searchable(site,[given]))
        self.assertEqual(rows[0],given)
        self.assertGreater(len(rows),100)
        self.assertTrue(any(r[0]>2 for r in rows))
        self.assertTrue(any(r[0]<2 for r in rows))

    def test_recorded_wrist_plan_cost_not_camera_distance(self):
        def p(t, q):
            first = int(t)
            return SimpleNamespace(time_from_start=SimpleNamespace(sec=first,nanosec=int(1e9*(t-first))),positions=q)
        points = [p(0.,[0.,0.]),p(1.,[.5,.1]),p(2.5,[.2,.3])]
        out = trajectory_cost(SimpleNamespace(points=points))
        self.assertAlmostEqual(out["duration_s"],2.5)
        self.assertAlmostEqual(out["path_l1_rad"],1.1)
        with self.assertRaises(ValueError):
            trajectory_cost(SimpleNamespace(points=[p(0.,[0.,np.inf])]))

    def test_opening_gate_uses_nearest_native_timestamp_and_original_tolerance(self):
        valid, bad = [.0087,.0089],[.00845,.0089]
        samples = [(90_000_000,valid),(120_000_000,bad)]
        self.assertEqual(best_joint_sample(samples,100_000_000,valid),(90_000_000,valid))
        self.assertIsNone(best_joint_sample(samples,118_000_000,valid))
        self.assertIsNone(best_joint_sample(samples,220_000_000,valid))
        self.assertIsNone(best_joint_sample(samples,100_000_000,bad))

    def test_duplicate_ik_seed_does_not_count_as_independent_search(self):
        row = [("stow",[0.]*8),("same",[0.]*8),("near",[.02]*8),("wrist",[2.]*8)]
        self.assertEqual([r[0] for r in diverse_seeds(row)],["stow","wrist"])


if __name__=="__main__":
    unittest.main()
